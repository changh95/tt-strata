/* A fake libstrata_lab.so for the lab backend's CPU tests (tt/tests/test_engine_lab.py): the C API of tt/lab/capi/strata_lab.h,
 * no device. Tokens depend only on the history (as tt/engine/engine_fake.py's), so a request repeats. Knobs, read at open:
 *   FAKE_LAB_OPEN_MS      open sleeps this long, in 10 ms steps that honour strata_lab_abort()
 *   FAKE_LAB_OPEN_FAIL    open fails (STRATA_LAB_EFATAL)
 *   FAKE_LAB_EOS_AFTER    the N+1-th generated token is <|im_end|> (248046)
 *   FAKE_LAB_FAIL_AT      decode fails (STRATA_LAB_EFATAL, as a device timeout) after N generated tokens
 *   FAKE_LAB_ROUND_MS     each decode round sleeps this long
 *   FAKE_LAB_CLOSE_ERR    close reports this error
 * A decode round makes 1 + min(mtp_k, 2) tokens (two drafts accepted of mtp_k offered); the first token comes from the prefill. */
#define _POSIX_C_SOURCE 200809L
#include "strata_lab.h"

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define EOS 248046

static volatile int g_abort = 0;

struct strata_lab {
    strata_lab_info info;
    strata_lab_tier_stats tier;
    int eos_after, fail_at, round_ms, ascii;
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

static int32_t next_token(struct strata_lab *e) {
    uint32_t h = 7u;
    for (uint32_t i = 0; i < e->n_hist; ++i) h = h * 31u + (uint32_t)e->hist[i];
    if (e->sampled) h = h * 31u + e->samp_mix;
    int32_t t = e->ascii ? (int32_t)(97u + (h % 26u)) : (int32_t)(1000u + (h % 5000u));
    if (!e->ascii && e->sampled) t += (int32_t)(e->seed % 7u) + 1;
    if (e->eos_after >= 0 && e->n_gen == (uint32_t)e->eos_after) t = EOS;
    return t;
}

/* For the tests only: the C sizes of the header's structs, against the ctypes layouts of engine_lab.py. */
size_t fake_lab_sizeof(int which) {
    switch (which) {
    case 0: return sizeof(strata_lab_opts);
    case 1: return sizeof(strata_lab_info);
    case 2: return sizeof(strata_lab_sampler);
    case 3: return sizeof(strata_lab_result);
    case 4: return sizeof(strata_lab_tier_stats);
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
    if (o->context < 8192u || o->context > 262144u) return fail(STRATA_LAB_EINVAL, err, n, "context must be in [8192, 262144]");
    if (o->mtp_k > 4u) return fail(STRATA_LAB_EINVAL, err, n, "mtp_k must be in [0, 4]");
    g_abort = 0;
    for (int left = env_int("FAKE_LAB_OPEN_MS", 0); left > 0; left -= 10) {
        if (g_abort) return fail(STRATA_LAB_EABORTED, err, n, "open aborted");
        sleep_ms(10);
    }
    if (getenv("FAKE_LAB_OPEN_FAIL")) return fail(STRATA_LAB_EFATAL, err, n, "open: fake device failure");
    struct strata_lab *e = calloc(1, sizeof *e);
    if (!e) return fail(STRATA_LAB_EFATAL, err, n, "calloc");
    e->info.context = o->context;
    e->info.vocab = 248320u;
    e->info.mtp_k = o->mtp_k;
    e->info.users = 1u;
    e->info.dram_mib_per_chip = 22016u;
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
    if (!ids || !n_ids) return fail(STRATA_LAB_EINVAL, err, n, "the prompt is empty");
    if (!max_new) return fail(STRATA_LAB_EINVAL, err, n, "max_new must be at least 1");
    if ((uint64_t)n_ids + max_new > e->info.context) return fail(STRATA_LAB_EINVAL, err, n, "prompt + max_new exceeds the context");
    for (uint32_t i = 0; i < n_ids; ++i)
        if (ids[i] < 0 || ids[i] >= 248320) return fail(STRATA_LAB_EINVAL, err, n, "token id outside the vocabulary");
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
    for (uint32_t done = 0; done < n_ids;) {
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
    return STRATA_LAB_OK;
}

int strata_lab_close(strata_lab *e, char *err, size_t n) {
    if (!e) return STRATA_LAB_OK;
    const char *msg = e->close_err;
    free(e);
    return msg ? fail(STRATA_LAB_EFATAL, err, n, msg) : STRATA_LAB_OK;
}
