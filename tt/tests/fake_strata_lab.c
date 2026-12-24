/* A fake libstrata_lab.so for the lab backend's CPU tests (tt/tests/test_engine_lab.py): the C API of tt/lab/capi/strata_lab.h,
 * no device. Tokens depend only on the history (as tt/engine/engine_fake.py's), so a request repeats. Knobs, read at open:
 *   FAKE_LAB_OPEN_MS      open sleeps this long, in 10 ms steps that honour strata_lab_abort()
 *   FAKE_LAB_OPEN_FAIL    open fails (STRATA_LAB_EFATAL)
 *   FAKE_LAB_EOS_AFTER    the N+1-th generated token is <|im_end|> (248046)
 *   FAKE_LAB_FAIL_AT      decode fails (STRATA_LAB_EFATAL, as a device timeout) after N generated tokens
 *   FAKE_LAB_ROUND_MS     each decode round sleeps this long
 *   FAKE_LAB_CLOSE_ERR    close reports this error
 * A decode round makes 1 + min(mtp_k, 2) tokens (two drafts accepted of mtp_k offered); the first token comes from the prefill.
 * API version 2 (Q-L C1): opts.users slots behind submit / cancel / step (a mutex for the calls from other threads; the callbacks run
 * without it), and with opts.prefix_slots != 0 a prefix memory: a request that ends normally (or a one-user decode) saves its prompt and
 * reply (16 tokens or more); a later prompt that continues a saved entry reports those tokens as reused (plan, ADMIT, DONE, prefill).
 * A request's tokens are the same alone or beside others, in a slot or through prefill + decode. */
#define _POSIX_C_SOURCE 200809L
#include "strata_lab.h"

#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define EOS 248046
#define FAKE_QUEUE_MAX 64
#define FAKE_SAVED_MAX 16
#define FAKE_STOP_MAX 8
#define FAKE_PREFIX_MIN 16

typedef struct fake_req {
    uint64_t rid;
    int32_t *hist;              /* the prompt, then the generated tokens (n_ids + max_new) */
    uint32_t n_ids, n_hist, max_new, n_gen, n_stop;
    int32_t stops[FAKE_STOP_MAX];
    int sampled;
    uint32_t seed, mix;
    int cancel, admitted;
    int32_t next;               /* the token the next round hands on (computed at admission, then after every token) */
    strata_lab_result res;
} fake_req;

static volatile int g_abort = 0;

struct strata_lab {
    strata_lab_info info;
    strata_lab_tier_stats tier;
    int eos_after, fail_at, round_ms, ascii;
    int32_t eos;                /* API version 4: the model's end token (Qwen <|im_end|>, DeepSeek 1) */
    const char *close_err;
    int active, prefilled;
    uint32_t max_new;
    int32_t hist[300000];
    uint32_t n_hist;
    uint32_t n_gen;
    int32_t first;
    uint32_t seed;
    uint32_t samp_mix;
    int sampled;
    uint32_t reused;            /* the one-user request's restored prefix */
    uint64_t ram_cap;           /* API version 3: opts.prefix_ram_mib in bytes (the fake keeps nothing there) */
    uint64_t ssd_cap;           /* API version 3: opts.prefix_ssd_mib in bytes */
    /* API version 2 */
    int prefix_on;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    fake_req *queue[FAKE_QUEUE_MAX];
    uint32_t n_queue;
    fake_req *slots[8];
    int32_t *saved[FAKE_SAVED_MAX];
    uint32_t n_saved_len[FAKE_SAVED_MAX];
    uint32_t n_saved;
};

static int env_int(const char *k, int d) { const char *v = getenv(k); return v && *v ? atoi(v) : d; }

static void sleep_ms(int ms) {
    struct timespec ts = {ms / 1000, (long)(ms % 1000) * 1000000L};
    nanosleep(&ts, NULL);
}

static int fail(int rc, char *err, size_t n, const char *msg) {
    if (err && n) snprintf(err, n, "%s", msg);
    return rc;
}

static int32_t token_of(const struct strata_lab *e, const int32_t *hist, uint32_t n_hist, uint32_t n_gen, int sampled, uint32_t mix,
                        uint32_t seed) {
    uint32_t h = 7u;
    for (uint32_t i = 0; i < n_hist; ++i) h = h * 31u + (uint32_t)hist[i];
    if (sampled) h = h * 31u + mix;
    int32_t t = e->ascii ? (int32_t)(97u + (h % 26u)) : (int32_t)(1000u + (h % 5000u));
    if (!e->ascii && sampled) t += (int32_t)(seed % 7u) + 1;
    if (e->eos_after >= 0 && n_gen == (uint32_t)e->eos_after) t = e->eos;
    return t;
}

static int32_t next_token(struct strata_lab *e) {
    return token_of(e, e->hist, e->n_hist, e->n_gen, e->sampled, e->samp_mix, e->seed);
}

/* the prefix memory (the caller holds mu): the longest saved entry the prompt continues, always fewer tokens than the prompt */
static uint32_t saved_prefix(const struct strata_lab *e, const int32_t *ids, uint32_t n_ids) {
    uint32_t best = 0;
    if (!e->prefix_on) return 0;
    for (uint32_t i = 0; i < e->n_saved; ++i) {
        uint32_t n = e->n_saved_len[i];
        if (n < n_ids && n > best && memcmp(e->saved[i], ids, n * sizeof(int32_t)) == 0) best = n;
    }
    return best;
}

static void save_prefix(struct strata_lab *e, const int32_t *hist, uint32_t n) {
    if (!e->prefix_on || n < FAKE_PREFIX_MIN) return;
    pthread_mutex_lock(&e->mu);
    if (e->n_saved == FAKE_SAVED_MAX) { free(e->saved[FAKE_SAVED_MAX - 1]); --e->n_saved; }
    memmove(e->saved + 1, e->saved, e->n_saved * sizeof e->saved[0]);
    memmove(e->n_saved_len + 1, e->n_saved_len, e->n_saved * sizeof e->n_saved_len[0]);
    e->saved[0] = malloc(n * sizeof(int32_t));
    if (e->saved[0]) {
        memcpy(e->saved[0], hist, n * sizeof(int32_t));
        e->n_saved_len[0] = n;
        ++e->n_saved;
    } else {
        memmove(e->saved, e->saved + 1, e->n_saved * sizeof e->saved[0]);
        memmove(e->n_saved_len, e->n_saved_len + 1, e->n_saved * sizeof e->n_saved_len[0]);
    }
    pthread_mutex_unlock(&e->mu);
}

/* For the tests only: the C sizes of the header's structs, against the ctypes layouts of engine_lab.py. */
size_t fake_lab_sizeof(int which) {
    switch (which) {
    case 0: return sizeof(strata_lab_opts);
    case 1: return sizeof(strata_lab_info);
    case 2: return sizeof(strata_lab_sampler);
    case 3: return sizeof(strata_lab_result);
    case 4: return sizeof(strata_lab_tier_stats);
    case 5: return sizeof(strata_lab_request);
    case 6: return sizeof(strata_lab_event);
    case 7: return sizeof(strata_lab_prefix_stats);
    default: return 0;
    }
}

const char *strata_lab_version(void) { return "fake strata_lab"; }
uint32_t strata_lab_api_version(void) { return STRATA_LAB_API_VERSION; }
void strata_lab_abort(void) { g_abort = 1; }

int strata_lab_open(const char *model_dir, const strata_lab_opts *o, strata_lab **out, char *err, size_t n) {
    if (!out) return fail(STRATA_LAB_EINVAL, err, n, "out is NULL");
    *out = NULL;
    if (!model_dir || !o || o->struct_size < offsetof(strata_lab_opts, decode_precision))
        return fail(STRATA_LAB_EINVAL, err, n, "bad opts");
    uint32_t dec_prec =
        (o->struct_size >= offsetof(strata_lab_opts, decode_precision) + sizeof(uint32_t)) ? o->decode_precision : 0u;
    if ((dec_prec & ~STRATA_LAB_DEC_HIFI2) != 0u) return fail(STRATA_LAB_EINVAL, err, n, "decode_precision has unknown bits");
    uint32_t exp_budget =
        (o->struct_size >= offsetof(strata_lab_opts, expert_budget_pct) + sizeof(uint32_t)) ? o->expert_budget_pct : 0u;
    uint32_t exp_spares =
        (o->struct_size >= offsetof(strata_lab_opts, expert_spares) + sizeof(uint32_t)) ? o->expert_spares : 0u;
    uint32_t adapt_every =
        (o->struct_size >= offsetof(strata_lab_opts, adapt_every) + sizeof(uint32_t)) ? o->adapt_every : 0u;
    uint32_t adapt_swaps =
        (o->struct_size >= offsetof(strata_lab_opts, adapt_swaps) + sizeof(uint32_t)) ? o->adapt_swaps : 0u;
    if (exp_budget > 100u) return fail(STRATA_LAB_EINVAL, err, n, "expert_budget_pct must be in [0, 100]");
    if (exp_spares > 64u) return fail(STRATA_LAB_EINVAL, err, n, "expert_spares must be in [0, 64]");
    if (adapt_every != STRATA_LAB_ADAPT_OFF && adapt_every > 1024u)
        return fail(STRATA_LAB_EINVAL, err, n, "adapt_every must be in [0, 1024] or STRATA_LAB_ADAPT_OFF");
    if (adapt_swaps > 512u) return fail(STRATA_LAB_EINVAL, err, n, "adapt_swaps must be in [0, 512]");
    char ds_path[4096];
    snprintf(ds_path, sizeof ds_path, "%s/ds41-bfp4e-bfp8d.ttq", model_dir);
    const int ds41 = access(ds_path, F_OK) == 0;
    if (ds41) {                 /* tt-strata Q-D D4a/D4b/D4c/C3: DeepSeek-V4.1-Flash, 1..4 users, hybrid DSpark, RAM/SSD prefix */
        if (o->struct_size < offsetof(strata_lab_opts, prefill_min) + sizeof(uint32_t) || !o->pack_dir || !*o->pack_dir)
            return fail(STRATA_LAB_EINVAL, err, n, "DeepSeek needs opts.pack_dir (API version 4)");
        if (o->context < 4096u || o->context > 1048576u) return fail(STRATA_LAB_EINVAL, err, n, "DeepSeek context must be in [4096, 1048576]");
        if (o->mtp_k || o->users > 4u || o->prefix_slots) return fail(STRATA_LAB_EINVAL, err, n, "DeepSeek: 1..4 users, no MTP, no GDDR6 prefix slots");
        const uint32_t seg = (o->struct_size >= offsetof(strata_lab_opts, prefill_segment) + sizeof(uint32_t)) ? o->prefill_segment : 0u;
        if (seg > 0u && seg < 2048u) return fail(STRATA_LAB_EINVAL, err, n, "DeepSeek prefill_segment must be 0 or >= 2048");
        if (o->struct_size >= offsetof(strata_lab_opts, dspark_block) + sizeof(uint32_t) && o->dspark_path && *o->dspark_path) {
            if (o->dspark_block > 5u) return fail(STRATA_LAB_EINVAL, err, n, "dspark_block must be in [0, 5]");
        }
    } else if (o->context < 8192u || o->context > 262144u) return fail(STRATA_LAB_EINVAL, err, n, "context must be in [8192, 262144]");
    if (o->mtp_k > 4u) return fail(STRATA_LAB_EINVAL, err, n, "mtp_k must be in [0, 4]");
    uint32_t users = (o->struct_size >= offsetof(strata_lab_opts, users) + sizeof(uint32_t)) ? o->users : 0u;
    int32_t prefix_slots = (o->struct_size >= offsetof(strata_lab_opts, prefix_slots) + sizeof(int32_t)) ? o->prefix_slots : 0;
    if (users > 8u) return fail(STRATA_LAB_EINVAL, err, n, "users must be in [0, 8]");
    if (prefix_slots < -1 || prefix_slots > 48) return fail(STRATA_LAB_EINVAL, err, n, "prefix_slots must be -1, 0 or 1..48");
    g_abort = 0;
    for (int left = env_int("FAKE_LAB_OPEN_MS", 0); left > 0; left -= 10) {
        if (g_abort) return fail(STRATA_LAB_EABORTED, err, n, "open aborted");
        sleep_ms(10);
    }
    if (getenv("FAKE_LAB_OPEN_FAIL")) return fail(STRATA_LAB_EFATAL, err, n, "open: fake device failure");
    struct strata_lab *e = calloc(1, sizeof *e);
    if (!e) return fail(STRATA_LAB_EFATAL, err, n, "calloc");
    e->info.context = o->context;
    e->info.vocab = ds41 ? 129280u : 248320u;
    e->info.mtp_k = o->mtp_k;
    e->info.users = users ? users : 1u;
    e->info.dram_mib_per_chip = 22016u;
    e->info.wt_slots_mib = 21000u + 142u * e->info.users;
    {
        const uint32_t ram = (o->struct_size >= offsetof(strata_lab_opts, prefix_ram_mib) + sizeof(uint32_t)) ? o->prefix_ram_mib : 0u;
        const uint32_t ssd = (o->struct_size >= offsetof(strata_lab_opts, prefix_ssd_mib) + sizeof(uint32_t)) ? o->prefix_ssd_mib : 0u;
        e->prefix_on = ds41 ? (ram > 0u) : (prefix_slots != 0);
        e->info.prefix_snap_slots = ds41 ? 0u : (prefix_slots < 0 ? 24u : (uint32_t)prefix_slots);
        e->info.prefix_kv_pages = (!ds41 && e->prefix_on) ? 4800u : 0u;
        e->info.prefix_mib = (!ds41 && e->prefix_on) ? 5120u : 0u;
        e->ram_cap = e->prefix_on ? ((uint64_t)ram << 20) : 0u;
        e->ssd_cap = (e->prefix_on && ram > 0u) ? ((uint64_t)ssd << 20) : 0u;
    }
    pthread_mutex_init(&e->mu, NULL);
    pthread_cond_init(&e->cv, NULL);
    e->info.prefill_aiclk_mhz = (uint32_t)env_int("TT_Q38_PREFILL_AICLK", 1150);
    e->info.load_s = 0.1;
    snprintf(e->info.decode_image, sizeof e->info.decode_image, "%s", o->mtp_k ? "batch_mtp" : "decode");
    snprintf(e->info.weights, sizeof e->info.weights, "fake.ttq 1");
    snprintf(e->info.build, sizeof e->info.build, "fake strata_lab");
    e->info.ple_load_s = 0.25;
    e->info.ple_table_gib = 26.82;
    snprintf(e->info.ple_resident, sizeof e->info.ple_resident, "anon");
    snprintf(e->info.ple_format, sizeof e->info.ple_format, "bfp4");
    e->info.ttq_ahead_s = 12.5;
    e->tier.struct_size = sizeof(strata_lab_tier_stats);
    e->tier.budget_pct = (exp_budget == 0u) ? 100u : exp_budget;
    e->tier.resident_slots = (e->tier.budget_pct == 100u) ? 512u : (uint32_t)((512u * e->tier.budget_pct + 50u) / 100u);
    e->tier.spares = (e->tier.budget_pct == 100u) ? 0u : (exp_spares ? exp_spares : 4u);
    e->tier.host_arena_bytes = (e->tier.budget_pct == 100u) ? 0ull : (4ull * 16200ull * 1024ull * 1024ull);
    e->eos_after = env_int("FAKE_LAB_EOS_AFTER", -1);
    e->fail_at = env_int("FAKE_LAB_FAIL_AT", -1);
    e->round_ms = env_int("FAKE_LAB_ROUND_MS", 0);
    e->ascii = env_int("FAKE_LAB_ASCII", 0);
    e->close_err = getenv("FAKE_LAB_CLOSE_ERR");
    e->eos = ds41 ? 1 : EOS;
    snprintf(e->info.model, sizeof e->info.model, "%s", ds41 ? "deepseek-v4.1-flash" : "qwen3.8-flash-next");
    e->info.n_eos = ds41 ? 1u : 2u;
    e->info.eos_ids[0] = ds41 ? 1 : EOS;
    e->info.eos_ids[1] = ds41 ? 0 : 248044;
    e->info.max_users = e->info.users;
    e->info.prefill_min = ds41 ? (o->prefill_min ? o->prefill_min : 224u) : 0u;
    if (ds41) {
        snprintf(e->info.decode_image, sizeof e->info.decode_image, "ds41_bm");
        if (o->struct_size >= offsetof(strata_lab_opts, dspark_block) + sizeof(uint32_t) && o->dspark_path && *o->dspark_path)
            e->info.mtp_k = o->dspark_block ? o->dspark_block : 5u;
    }
    *out = e;
    return STRATA_LAB_OK;
}

int strata_lab_get_info(const strata_lab *e, strata_lab_info *out) {
    if (!e || !out) return STRATA_LAB_EINVAL;
    *out = e->info;
    return STRATA_LAB_OK;
}

int strata_lab_get_tier_stats(const strata_lab *e, strata_lab_tier_stats *out) {
    if (!e || !out || out->struct_size < sizeof(strata_lab_tier_stats)) return STRATA_LAB_EINVAL;
    *out = e->tier;
    return STRATA_LAB_OK;
}

int strata_lab_get_prefix_stats(const strata_lab *e, strata_lab_prefix_stats *out) {
    if (!e || !out || out->struct_size < sizeof(strata_lab_prefix_stats)) return STRATA_LAB_EINVAL;
    memset(out, 0, sizeof(*out));
    out->struct_size = sizeof(*out);
    out->gddr_slots = e->info.prefix_snap_slots;
    out->gddr_free_pages = e->info.prefix_kv_pages;
    out->ram_cap_bytes = e->ram_cap;
    out->ssd_cap_bytes = e->ssd_cap;
    return STRATA_LAB_OK;
}

/* API version 3 (Q-L C2-3): a session file holds the magic word and the one-user history (the fake's whole conversation state). */
int strata_lab_save_session(strata_lab *e, const char *path, uint64_t min_free, uint32_t *tok, uint64_t *bytes, double *ms, int *pub,
                            char *err, size_t n) {
    (void)min_free;
    if (pub) *pub = 0;
    if (!e || !path || !*path) return fail(STRATA_LAB_EINVAL, err, n, "engine or path missing");
    if (e->info.users > 1u || e->active) return fail(STRATA_LAB_ESTATE, err, n, "one-user engines between requests");
    if (!e->prefix_on || e->n_hist == 0u) return fail(STRATA_LAB_EINVAL, err, n, "no conversation to save");
    FILE *f = fopen(path, "wb");
    if (!f) return fail(STRATA_LAB_EIO, err, n, "cannot write the file");
    const uint32_t magic = 0x51333850u;
    fwrite(&magic, 4, 1, f);
    fwrite(&e->n_hist, 4, 1, f);
    fwrite(e->hist, 4, e->n_hist, f);
    fclose(f);
    if (pub) *pub = 1;
    if (tok) *tok = e->n_hist;
    if (bytes) *bytes = 8u + 4u * (uint64_t)e->n_hist;
    if (ms) *ms = 1.5;
    return STRATA_LAB_OK;
}

int strata_lab_restore_session(strata_lab *e, const char *path, uint32_t *tok, uint64_t *bytes, double *ms, char *err, size_t n) {
    if (!e || !path || !*path) return fail(STRATA_LAB_EINVAL, err, n, "engine or path missing");
    if (e->info.users > 1u || e->active) return fail(STRATA_LAB_ESTATE, err, n, "one-user engines between requests");
    FILE *f = fopen(path, "rb");
    if (!f) return fail(STRATA_LAB_EIO, err, n, "cannot read the file");
    uint32_t magic = 0u, cnt = 0u;
    const int ok = fread(&magic, 4, 1, f) == 1 && magic == 0x51333850u && fread(&cnt, 4, 1, f) == 1 && cnt <= 300000u &&
                   fread(e->hist, 4, cnt, f) == cnt;
    fclose(f);
    if (!ok) return fail(STRATA_LAB_EINVAL, err, n, "not a session file of this model");
    e->n_hist = cnt;
    if (tok) *tok = cnt;
    if (bytes) *bytes = 8u + 4u * (uint64_t)cnt;
    if (ms) *ms = 2.5;
    return STRATA_LAB_OK;
}

int strata_lab_reset(strata_lab *e, char *err, size_t n) {
    if (!e) return fail(STRATA_LAB_EINVAL, err, n, "engine is NULL");
    e->active = e->prefilled = 0;
    e->n_hist = e->n_gen = 0;
    return STRATA_LAB_OK;
}

int strata_lab_prefill(strata_lab *e, const int32_t *ids, uint32_t n_ids, uint32_t max_new, const strata_lab_sampler *s,
                       strata_lab_progress_fn on_progress, strata_lab_stop_fn should_stop, void *user, strata_lab_result *out,
                       char *err, size_t n) {
    if (!e || !out) return fail(STRATA_LAB_EINVAL, err, n, "engine or result is NULL");
    memset(out, 0, sizeof *out);
    out->stop_token = -1;
    if (e->info.users > 1u) return fail(STRATA_LAB_ESTATE, err, n, "one-user calls on an engine with several user slots");
    if (!ids || !n_ids) return fail(STRATA_LAB_EINVAL, err, n, "the prompt is empty");
    if (!max_new) return fail(STRATA_LAB_EINVAL, err, n, "max_new must be at least 1");
    if ((uint64_t)n_ids + max_new > e->info.context) return fail(STRATA_LAB_EINVAL, err, n, "prompt + max_new exceeds the context");
    for (uint32_t i = 0; i < n_ids; ++i)
        if (ids[i] < 0 || (uint32_t)ids[i] >= e->info.vocab) return fail(STRATA_LAB_EINVAL, err, n, "token id outside the vocabulary");
    if (s) {
        if (!isfinite(s->temperature)) return fail(STRATA_LAB_EINVAL, err, n, "sampler temperature is not finite");
        if (s->temperature > 0.0f &&
            (!isfinite(1.0f / s->temperature) || !(s->top_p > 0.0f && s->top_p <= 1.0f) ||
             !(s->min_p >= 0.0f && s->min_p <= 1.0f) ||
             !(s->repetition_penalty > 0.0f && isfinite(s->repetition_penalty) && isfinite(1.0f / s->repetition_penalty)) ||
             !isfinite(s->presence_penalty) || !isfinite(s->frequency_penalty)))
            return fail(STRATA_LAB_EINVAL, err, n, "sampler values out of range");
    }
    strata_lab_reset(e, NULL, 0);
    e->sampled = s && s->temperature > 0.0f;
    e->seed = s ? (uint32_t)s->seed : 0u;
    e->samp_mix = s ? (e->seed ^ ((uint32_t)s->top_k * 2654435761u) ^ (uint32_t)(int32_t)(s->presence_penalty * 100.0f)) : 0u;
    if (s) {
        fprintf(stderr, "fake_lab: temp=%.3f top_k=%d top_p=%.3f min_p=%.3f rep=%.3f pres=%.3f freq=%.3f seed=%llu\n",
                s->temperature, s->top_k, s->top_p, s->min_p, s->repetition_penalty, s->presence_penalty,
                s->frequency_penalty, (unsigned long long)s->seed);
        fflush(stderr);
    }
    e->max_new = max_new;
    pthread_mutex_lock(&e->mu);
    e->reused = saved_prefix(e, ids, n_ids);
    pthread_mutex_unlock(&e->mu);
    out->reused = e->reused;
    memcpy(e->hist, ids, e->reused * sizeof(int32_t));
    e->n_hist = e->reused;
    for (uint32_t done = e->reused; done < n_ids;) {
        uint32_t step = n_ids - done < 4096u ? n_ids - done : 4096u;
        memcpy(e->hist + done, ids + done, step * sizeof(int32_t));
        done += step;
        e->n_hist = done;
        if (on_progress) on_progress(user, done, n_ids);
        if (should_stop && should_stop(user)) {
            out->finish = STRATA_LAB_FINISH_CANCEL;
            strata_lab_reset(e, NULL, 0);
            return STRATA_LAB_OK;
        }
    }
    e->first = next_token(e);
    e->active = e->prefilled = 1;
    out->prompt_ms = 1.0;
    return STRATA_LAB_OK;
}

int strata_lab_decode(strata_lab *e, const int32_t *stop_ids, uint32_t n_stop, strata_lab_token_fn on_token,
                      strata_lab_stop_fn should_stop, uint32_t poll_ms, void *user, strata_lab_result *out, char *err, size_t n) {
    if (!e || !out) return fail(STRATA_LAB_EINVAL, err, n, "engine or result is NULL");
    if (!e->active || !e->prefilled) return fail(STRATA_LAB_ESTATE, err, n, "decode without a finished prefill");
    memset(out, 0, sizeof *out);
    out->stop_token = -1;
    int32_t tok = e->first;
    uint32_t k = e->info.mtp_k < 2u ? e->info.mtp_k : 2u;
    for (;;) {
        uint32_t in_round = (out->generated == 0u) ? 1u : 1u + k;     /* the prefill's token, then rounds of 1 + accepted drafts */
        if (out->generated > 0u) { out->drafts_offered += e->info.mtp_k; out->drafts_accepted += k; }
        for (uint32_t r = 0; r < in_round; ++r) {
            if (e->fail_at >= 0 && out->generated >= (uint32_t)e->fail_at) {
                e->active = 0;
                return fail(STRATA_LAB_EFATAL, err, n, "decode: fake device timeout");
            }
            for (uint32_t j = 0; j < n_stop; ++j)
                if (tok == stop_ids[j]) {
                    out->finish = STRATA_LAB_FINISH_STOP;
                    out->stop_token = tok;
                    goto done;
                }
            if (on_token) on_token(user, tok);
            e->hist[e->n_hist++] = tok;
            ++e->n_gen;
            if (++out->generated >= e->max_new) { out->finish = STRATA_LAB_FINISH_LENGTH; goto done; }
            tok = next_token(e);
        }
        if (e->round_ms) sleep_ms(e->round_ms);
        (void)poll_ms;
        if (should_stop && should_stop(user)) { out->finish = STRATA_LAB_FINISH_CANCEL; goto done; }
    }
done:
    e->active = e->prefilled = 0;
    out->decode_ms = 1.0;
    out->reused = e->reused;
    if (out->finish != STRATA_LAB_FINISH_CANCEL) save_prefix(e, e->hist, e->n_hist);
    return STRATA_LAB_OK;
}

/* ---- API version 2 ------------------------------------------------------------------------------------------------------------- */
static int sampler_bad(const strata_lab_sampler *s) {
    return !isfinite(s->temperature) ||
           (s->temperature > 0.0f &&
            (!isfinite(1.0f / s->temperature) || !(s->top_p > 0.0f && s->top_p <= 1.0f) || !(s->min_p >= 0.0f && s->min_p <= 1.0f) ||
             !(s->repetition_penalty > 0.0f && isfinite(s->repetition_penalty) && isfinite(1.0f / s->repetition_penalty)) ||
             !isfinite(s->presence_penalty) || !isfinite(s->frequency_penalty)));
}

static int rid_in_use(const struct strata_lab *e, uint64_t rid) {   /* the caller holds mu */
    for (uint32_t i = 0; i < e->n_queue; ++i)
        if (e->queue[i]->rid == rid) return 1;
    for (uint32_t s = 0; s < e->info.users; ++s)
        if (e->slots[s] && e->slots[s]->rid == rid) return 1;
    return 0;
}

int strata_lab_submit(strata_lab *e, const strata_lab_request *rq, char *err, size_t n) {
    if (!e || !rq || rq->struct_size < sizeof(strata_lab_request)) return fail(STRATA_LAB_EINVAL, err, n, "engine or request missing");
    if (!rq->ids || !rq->n_ids) return fail(STRATA_LAB_EINVAL, err, n, "the prompt is empty");
    if (!rq->max_new) return fail(STRATA_LAB_EINVAL, err, n, "max_new must be at least 1");
    if ((uint64_t)rq->n_ids + rq->max_new > e->info.context) return fail(STRATA_LAB_EINVAL, err, n, "prompt + max_new exceeds the context");
    if (rq->n_stop > FAKE_STOP_MAX || (rq->n_stop && !rq->stop_ids)) return fail(STRATA_LAB_EINVAL, err, n, "bad stop ids");
    for (uint32_t i = 0; i < rq->n_ids; ++i)
        if (rq->ids[i] < 0 || (uint32_t)rq->ids[i] >= e->info.vocab) return fail(STRATA_LAB_EINVAL, err, n, "token id outside the vocabulary");
    if (sampler_bad(&rq->sampler)) return fail(STRATA_LAB_EINVAL, err, n, "sampler values out of range");
    if (e->active) return fail(STRATA_LAB_ESTATE, err, n, "a one-user request is in progress");
    fake_req *r = calloc(1, sizeof *r);
    if (!r) return fail(STRATA_LAB_EFATAL, err, n, "calloc");
    r->hist = malloc(((size_t)rq->n_ids + rq->max_new) * sizeof(int32_t));
    if (!r->hist) { free(r); return fail(STRATA_LAB_EFATAL, err, n, "malloc"); }
    memcpy(r->hist, rq->ids, rq->n_ids * sizeof(int32_t));
    r->rid = rq->rid;
    r->n_ids = rq->n_ids;
    r->max_new = rq->max_new;
    r->n_stop = rq->n_stop;
    if (rq->n_stop) memcpy(r->stops, rq->stop_ids, rq->n_stop * sizeof(int32_t));
    r->sampled = rq->sampler.temperature > 0.0f;
    r->seed = r->sampled ? (uint32_t)rq->sampler.seed : 0u;
    r->mix = r->sampled ? (r->seed ^ ((uint32_t)rq->sampler.top_k * 2654435761u) ^ (uint32_t)(int32_t)(rq->sampler.presence_penalty * 100.0f))
                        : 0u;
    r->res.stop_token = -1;
    pthread_mutex_lock(&e->mu);
    int rc = STRATA_LAB_OK;
    if (rid_in_use(e, rq->rid)) rc = fail(STRATA_LAB_EINVAL, err, n, "rid in use");
    else if (e->n_queue == FAKE_QUEUE_MAX) rc = fail(STRATA_LAB_EINVAL, err, n, "the queue is full");
    else {
        e->queue[e->n_queue++] = r;
        pthread_cond_broadcast(&e->cv);
    }
    pthread_mutex_unlock(&e->mu);
    if (rc != STRATA_LAB_OK) { free(r->hist); free(r); }
    return rc;
}

int strata_lab_cancel(strata_lab *e, uint64_t rid) {
    if (!e) return STRATA_LAB_EINVAL;
    pthread_mutex_lock(&e->mu);
    for (uint32_t i = 0; i < e->n_queue; ++i)
        if (e->queue[i]->rid == rid) e->queue[i]->cancel = 1;
    for (uint32_t s = 0; s < e->info.users; ++s)
        if (e->slots[s] && e->slots[s]->rid == rid) e->slots[s]->cancel = 1;
    pthread_cond_broadcast(&e->cv);
    pthread_mutex_unlock(&e->mu);
    return STRATA_LAB_OK;
}

int strata_lab_plan(strata_lab *e, const int32_t *ids, uint32_t n_ids, const char *cache_key, uint32_t *reuse_out) {
    (void)cache_key;
    if (!e || !reuse_out || (n_ids && !ids)) return STRATA_LAB_EINVAL;
    pthread_mutex_lock(&e->mu);
    *reuse_out = saved_prefix(e, ids, n_ids);
    pthread_mutex_unlock(&e->mu);
    return STRATA_LAB_OK;
}

static void emit(strata_lab_event_fn fn, void *user, uint32_t kind, uint32_t slot, const fake_req *r, int32_t token, uint32_t done,
                 uint32_t total) {
    strata_lab_event ev;
    memset(&ev, 0, sizeof ev);
    ev.kind = kind;
    ev.slot = slot;
    ev.rid = r->rid;
    ev.token = token;
    ev.done = done;
    ev.total = total;
    ev.result = r->res;
    if (fn) fn(user, &ev);
}

static void end_req(strata_lab *e, strata_lab_event_fn fn, void *user, uint32_t slot, fake_req *r, uint32_t finish) {
    r->res.finish = finish;
    if (r->admitted) r->res.decode_ms = 1.0;
    if (slot != UINT32_MAX) {
        pthread_mutex_lock(&e->mu);
        e->slots[slot] = NULL;
        pthread_mutex_unlock(&e->mu);
    }
    if (finish != STRATA_LAB_FINISH_CANCEL) save_prefix(e, r->hist, r->n_hist);
    emit(fn, user, STRATA_LAB_EV_DONE, slot, r, -1, 0, 0);
    free(r->hist);
    free(r);
}

int strata_lab_step(strata_lab *e, strata_lab_event_fn on_event, void *user, uint32_t wait_ms, uint32_t *active_out,
                    uint32_t *queued_out, char *err, size_t n) {
    if (!e) return fail(STRATA_LAB_EINVAL, err, n, "engine is NULL");
    if (e->active) return fail(STRATA_LAB_ESTATE, err, n, "a one-user request is in progress");
    const uint32_t users = e->info.users;
    fake_req *gone[FAKE_QUEUE_MAX + 8];
    uint32_t gone_slot[FAKE_QUEUE_MAX + 8], n_gone = 0;
    fake_req *admit[8];
    uint32_t admit_slot[8], n_admit = 0;
    pthread_mutex_lock(&e->mu);
    int idle = e->n_queue == 0;
    for (uint32_t s = 0; s < users; ++s) idle = idle && !e->slots[s];
    if (idle && wait_ms) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += wait_ms / 1000u;
        ts.tv_nsec += (long)(wait_ms % 1000u) * 1000000L;
        if (ts.tv_nsec >= 1000000000L) { ts.tv_sec += 1; ts.tv_nsec -= 1000000000L; }
        pthread_cond_timedwait(&e->cv, &e->mu, &ts);
    }
    /* 1. cancelled requests: queued ones without a slot, then the active ones */
    for (uint32_t i = 0; i < e->n_queue;) {
        if (e->queue[i]->cancel) {
            gone[n_gone] = e->queue[i];
            gone_slot[n_gone++] = UINT32_MAX;
            memmove(e->queue + i, e->queue + i + 1, (e->n_queue - i - 1) * sizeof e->queue[0]);
            --e->n_queue;
        } else {
            ++i;
        }
    }
    for (uint32_t s = 0; s < users; ++s)
        if (e->slots[s] && e->slots[s]->cancel) { gone[n_gone] = e->slots[s]; gone_slot[n_gone++] = s; }
    pthread_mutex_unlock(&e->mu);
    for (uint32_t i = 0; i < n_gone; ++i) end_req(e, on_event, user, gone_slot[i], gone[i], STRATA_LAB_FINISH_CANCEL);
    /* 2. queued requests into free slots, oldest first */
    pthread_mutex_lock(&e->mu);
    for (uint32_t s = 0; s < users && e->n_queue; ++s) {
        if (e->slots[s]) continue;
        fake_req *r = e->queue[0];
        memmove(e->queue, e->queue + 1, (e->n_queue - 1) * sizeof e->queue[0]);
        --e->n_queue;
        e->slots[s] = r;
        r->res.reused = saved_prefix(e, r->hist, r->n_ids);
        admit[n_admit] = r;
        admit_slot[n_admit++] = s;
    }
    pthread_mutex_unlock(&e->mu);
    for (uint32_t i = 0; i < n_admit; ++i) {
        fake_req *r = admit[i];
        r->admitted = 1;
        emit(on_event, user, STRATA_LAB_EV_ADMIT, admit_slot[i], r, -1, 0, 0);
        for (uint32_t done = r->res.reused; done < r->n_ids;) {
            done += r->n_ids - done < 4096u ? r->n_ids - done : 4096u;
            emit(on_event, user, STRATA_LAB_EV_PROGRESS, admit_slot[i], r, -1, done, r->n_ids);
        }
        r->n_hist = r->n_ids;
        r->next = token_of(e, r->hist, r->n_hist, 0, r->sampled, r->mix, r->seed);
        r->res.prompt_ms = 1.0;
    }
    /* 3. one round of every active slot: the admission's token alone, then 1 + accepted drafts */
    const uint32_t k = e->info.mtp_k < 2u ? e->info.mtp_k : 2u;
    for (uint32_t s = 0; s < users; ++s) {
        fake_req *r = e->slots[s];
        if (!r || !r->admitted) continue;
        uint32_t in_round = r->n_gen == 0u ? 1u : 1u + k;
        if (r->n_gen > 0u) { r->res.drafts_offered += e->info.mtp_k; r->res.drafts_accepted += k; }
        int ended = 0;
        for (uint32_t j = 0; j < in_round && !ended; ++j) {
            if (e->fail_at >= 0 && r->n_gen >= (uint32_t)e->fail_at) return fail(STRATA_LAB_EFATAL, err, n, "step: fake device timeout");
            int32_t tok = r->next;
            for (uint32_t q = 0; q < r->n_stop; ++q)
                if (tok == r->stops[q]) {
                    r->res.stop_token = tok;
                    end_req(e, on_event, user, s, r, STRATA_LAB_FINISH_STOP);
                    ended = 1;
                    break;
                }
            if (ended) break;
            emit(on_event, user, STRATA_LAB_EV_TOKEN, s, r, tok, 0, 0);
            r->hist[r->n_hist++] = tok;
            ++r->n_gen;
            ++r->res.generated;
            if (r->n_gen >= r->max_new) { end_req(e, on_event, user, s, r, STRATA_LAB_FINISH_LENGTH); ended = 1; break; }
            r->next = token_of(e, r->hist, r->n_hist, r->n_gen, r->sampled, r->mix, r->seed);
        }
    }
    if (e->round_ms) sleep_ms(e->round_ms);
    pthread_mutex_lock(&e->mu);
    uint32_t act = 0;
    for (uint32_t s = 0; s < users; ++s) act += e->slots[s] ? 1u : 0u;
    if (active_out) *active_out = act;
    if (queued_out) *queued_out = e->n_queue;
    pthread_mutex_unlock(&e->mu);
    return STRATA_LAB_OK;
}

int strata_lab_close(strata_lab *e, char *err, size_t n) {
    if (!e) return STRATA_LAB_OK;
    const char *msg = e->close_err;
    for (uint32_t i = 0; i < e->n_queue; ++i) { free(e->queue[i]->hist); free(e->queue[i]); }
    for (uint32_t s = 0; s < 8u; ++s)
        if (e->slots[s]) { free(e->slots[s]->hist); free(e->slots[s]); }
    for (uint32_t i = 0; i < e->n_saved; ++i) free(e->saved[i]);
    pthread_mutex_destroy(&e->mu);
    pthread_cond_destroy(&e->cv);
    free(e);
    return msg ? fail(STRATA_LAB_EFATAL, err, n, msg) : STRATA_LAB_OK;
}
