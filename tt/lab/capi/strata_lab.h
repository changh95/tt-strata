// SPDX-License-Identifier: Apache-2.0
// strata_lab.h: the C API of tt-lab's serving engine (UnifiedEngine, src/qwen38_engine.h) for Strata's engine shell
// (tt/engine/engine_lab.py, `--backend lab`; milestone Q-L item A2). Built as libstrata_lab.so by tt-lab's make (rules.py).
//
// One engine = the four chips and 1..8 user slots. Token ids in, token ids out: no HTTP, no tokenizer. Decode is tt-lab's
// batch_mtp image (Track 2/4, brisc_qwen38_batch_mtp) with MTP-K (K = min(mtp_k, 32 / B - 1) at B active users), the path
// `qwen38-pf-run --handoff t2-mtp4` measured at 231-250 tok/s for one user. The prefill is Track 3 (the prefill image) for a prompt
// suffix of 64 tokens or more, else in-band B x 1 steps of the batch_mtp image.
//
// Two ways to drive it:
//   - one user (opts.users 0 or 1): strata_lab_prefill + strata_lab_decode, one request at a time (API version 1);
//   - any users (Q-L C1, API version 2): strata_lab_submit queues requests (any thread), strata_lab_step admits them into free slots
//     and runs one round of every active slot, reporting tokens through a callback; strata_lab_cancel ends one (any thread).
//     The two ways are not mixed on one engine.
// tt-lab's prefix cache (opts.prefix_slots; GDDR6, exact token prefixes of >= 16 tokens, 128-token copy-on-write pages) restores a
// request's longest cached prefix; a request that ends normally saves its prompt and reply (a cancelled one saves nothing).
//
// Threads: one engine is driven by one thread at a time (open, prefill, decode, step, plan, close). The callbacks run on that
// thread. strata_lab_abort(), strata_lab_submit() and strata_lab_cancel() may be called from any thread.
// Errors: every call returns a strata_lab_rc and, on failure, writes a message into err (NUL-terminated, truncated to err_len).
// STRATA_LAB_EINVAL leaves the engine usable; STRATA_LAB_EFATAL means the device state is unknown (a device timeout included):
// call strata_lab_close() and end the process.
// Output: tt-lab prints its own log lines to stdout; the engine shell has moved fd 1 to stderr before loading the library.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STRATA_LAB_API_VERSION 4

#if defined(__GNUC__)
#define STRATA_LAB_EXPORT __attribute__((visibility("default")))
#else
#define STRATA_LAB_EXPORT
#endif

typedef struct strata_lab strata_lab;

enum strata_lab_rc {
    STRATA_LAB_OK = 0,
    STRATA_LAB_EINVAL = 1,   // a bad argument or request (ids out of the vocabulary, prompt + max_new past the context, ...)
    STRATA_LAB_EFATAL = 2,   // the device or the runtime failed: close and exit
    STRATA_LAB_EABORTED = 3, // strata_lab_abort() ended strata_lab_open() early: nothing to close
    STRATA_LAB_ESTATE = 4,   // a call out of order (decode without a prefill, a second open, ...): a bug in the caller
    STRATA_LAB_ESTORAGE = 5, // API version 3, session files: the disk has no room (or less than the free space asked to keep)
    STRATA_LAB_EIO = 6,      // API version 3, session files: another I/O failure (the engine is still usable)
};

enum strata_lab_finish {
    STRATA_LAB_FINISH_LENGTH = 0, // max_new tokens produced, or the context is full
    STRATA_LAB_FINISH_STOP = 1,   // a token in stop_ids was produced (returned in stop_token, not passed to on_token)
    STRATA_LAB_FINISH_CANCEL = 2, // should_stop answered non-zero
};

typedef struct strata_lab_opts {
    uint32_t struct_size;       // sizeof(strata_lab_opts)
    uint32_t context;           // prompt + generated tokens a request may hold (tt-lab --context: 8192 .. 262144)
    uint32_t mtp_k;             // 0 .. 4; 4 = MTP-4 on the batch_mtp image, 0 = Track 1 (the decode image, no drafting)
    uint32_t router_fmt;        // 0 = tt-lab's default (bfp8); 1 = bf16
    uint32_t shexp_fmt;         // 0 = tt-lab's default (bfp4); 1 = bfp8
    uint32_t decode_precision;  // opt-in decode / batch-MTP precision bit mask; 0 = tt-lab's default. An older 20-byte struct
                                // (without this field) is accepted and reads as 0.
                                //   STRATA_LAB_DEC_HIFI2 (4): BFP8 dense matvecs at HiFi2 (two fidelity phases) in batch_mtp
                                //   and Track 1 decode (projections, GDN/QSA out_proj, GR down/up, BFP8 shared expert, PLE,
                                //   LM head, MTP fc).
    // Q-L B2 budgeted GDDR6 + pinned host-RAM expert tier (appended after 24-byte layout; older 20/24-byte structs accepted):
    uint32_t expert_budget_pct; // 0 = env/default (100 = all resident); 1..100 = % of backbone experts resident in GDDR6
    uint32_t expert_spares;     // 0 = env/auto (4 when budgeted); 1..64 = spare slots per backbone layer
    uint32_t adapt_every;       // 0 = env/default (4); 0xFFFFFFFFu = off (static); 1..1024 = rounds between LFU-decay swaps
    uint32_t adapt_swaps;       // 0 = env/default (96); 1..512 = max swaps per adapt cycle across all backbone layers
    const char *expert_profile_path; // NULL or "" = env/none; path to STRP v1 profile; "none" = disable profile
    // Q-L C1 (API version 2; an older struct ending before these reads as users 1, prefix cache off):
    uint32_t users;             // 0 or 1 = one user slot; 2..8 = user slots (strata_lab_submit / strata_lab_step only)
    int32_t prefix_slots;       // tt-lab's prefix cache: 0 = off; -1 = auto (snapshot slots and KV pages from the GDDR6 left
                                // after the users' state); 1..48 = that many snapshot slots
    // Q-L C2-1 (API version 3; an older struct reads as the RAM tier off): entries the GDDR6 cache evicts are kept in host RAM
    uint32_t prefix_ram_mib;    // 0 = off; the RAM tier's bound in MiB (needs the prefix cache on)
    uint32_t prefix_spill_min;  // 0 = 2048; evicted entries shorter than this many tokens are not kept
    // Q-L C2-2 (API version 3): entries the RAM tier lets go (or that never fit it) as files on SSD
    uint32_t prefix_ssd_mib;    // 0 = off; the SSD tier's bound in MiB (needs prefix_ram_mib)
    const char *prefix_ssd_dir; // an existing directory; its *.q38pfx files are removed at open
    // Q-L C3 (API version 3): while other users decode, a long prompt is read in segments with decode rounds for them in between
    uint32_t prefill_segment;   // 0 = off (one read, the others wait); else tokens a segment (rounded down to a 4096 multiple)
    uint32_t interleave_rounds; // 0 = 2; decode rounds for the others between two segments
    // tt-strata Q-D D4a (API version 4): DeepSeek-V4.1-Flash, chosen when model_dir holds ds41-bfp4e-bfp8d.ttq. Then context is
    // 4,096 .. 131,072, users 1, and mtp_k, the formats, the expert tier and the prefix fields must be 0.
    const char *pack_dir;       // the 2.00 pack's directory (its shards and the Engram GGUF): the CPU lane's and the cold codes
    uint32_t prefill_min;       // prompts with at least this many positions before the last take the prefill (0 = 192;
                                // STRATA_LAB_PREFILL_NEVER = always decode, and no cold-expert arena is pinned)
    // tt-strata Q-D D5-v2 Wave 2-2: optional DSpark speculative drafter for DeepSeek-V4.1-Flash (struct_size-gated).
    const char *dspark_path;    // NULL or "" = off; path to dspark-*.gguf
    float dspark_conf;          // <= 0 = default (0.50f); per-draft sigmoid confidence floor
    float dspark_cum;           // <= 0 = off (0.0f); cumulative confidence product floor
    uint32_t dspark_block;      // 0 = default (5); max draft block size (1..5)
} strata_lab_opts;
#define STRATA_LAB_PREFILL_NEVER 0xFFFFFFFFu

#define STRATA_LAB_DEC_HIFI2 4u
#define STRATA_LAB_ADAPT_OFF 0xFFFFFFFFu

typedef struct strata_lab_tier_stats {
    uint32_t struct_size;       // caller sets sizeof(strata_lab_tier_stats)
    uint32_t budget_pct;        // active budget % (1..100)
    uint32_t resident_slots;    // resident backbone expert slots per layer
    uint32_t spares;            // spare slots per backbone layer
    uint64_t host_arena_bytes;  // total pinned host-RAM expert arena bytes across all chips
    uint64_t picks_hit;         // cumulative expert route picks served from GDDR6
    uint64_t picks_miss;        // cumulative expert route picks pulled from pinned host RAM
    uint64_t unique_hit;        // cumulative unique expert hits
    uint64_t unique_miss;       // cumulative unique expert misses
    uint64_t swaps_total;       // cumulative LFU-decay expert swaps published
    uint64_t adapt_cycles;      // cumulative LFU-decay adapt cycles executed
    double swap_ms_total;       // cumulative host BAR4 WC swap time (ms)
    double p2p_ms_avg;          // average PCIe P2P all-gather time per batch_mtp forward (ms)
} strata_lab_tier_stats;

typedef struct strata_lab_info {
    uint32_t context;
    uint32_t vocab;             // 248,320
    uint32_t mtp_k;
    uint32_t users;             // user slots (opts.users, 1..8)
    uint32_t dram_mib_per_chip;
    uint32_t prefill_aiclk_mhz; // the prefill clock ceiling tt-lab read from TT_Q38_PREFILL_AICLK at open; 0 = uncapped.
                                // Decode always runs uncapped (tt-lab clears the ceiling on every switch to a decode image).
    double load_s;
    char decode_image[32];      // "batch_mtp" (MTP) or "decode" (Track 1)
    char weights[128];          // the .ttq file name and size
    char build[64];             // tt-lab's source commit and this library's
    double ple_load_s;          // the PLE table's read into anonymous memory at open (tt-lab's PleTableMemory, no file mapping)
    double ple_table_gib;       // its size in memory
    char ple_resident[8];       // "anon"
    char ple_format[8];         // its rows: "bfp4" (tt-lab's own table) or "iq4_nl" (a Strata pack's, ple-table.format)
    double ttq_ahead_s;         // the .ttq read into the page cache ahead of the uploads; -1: the uploads finished first
    // API version 2 (Q-L C1): GDDR6 per chip, from tt-lab's allocator
    uint32_t wt_slots_mib;      // weights, expert slots and every user's state
    uint32_t prefix_snap_slots; // prefix cache snapshot slots (0 = off)
    uint32_t prefix_kv_pages;   // prefix cache KV pages of 128 tokens
    uint32_t prefix_mib;        // the prefix cache's GDDR6 (snapshots + pages)
    // API version 4
    char model[32];             // "qwen3.8-flash-next" or "deepseek-v4.1-flash"
    uint32_t n_eos;             // the model's end tokens (the caller's stop ids)
    int32_t eos_ids[4];
    uint32_t max_users;         // users the engine serves at once (DeepSeek: 1)
    uint32_t prefill_min;       // DeepSeek: the short-prompt threshold in use (STRATA_LAB_PREFILL_NEVER: decode only)
} strata_lab_info;

typedef struct strata_lab_sampler {
    float temperature;          // <= 0: greedy (the device's argmax; the other fields are ignored)
    int32_t top_k;              // tt-lab's semantics: <= 0 = the whole vocabulary
    float top_p;
    float min_p;
    float repetition_penalty;   // 1 = off
    float presence_penalty;     // 0 = off
    float frequency_penalty;    // 0 = off
    uint64_t seed;
} strata_lab_sampler;

typedef void (*strata_lab_progress_fn)(void *user, uint32_t done, uint32_t total); // prompt tokens read so far, of total
typedef void (*strata_lab_token_fn)(void *user, int32_t token);                    // one generated token, in order
typedef int (*strata_lab_stop_fn)(void *user);                                      // non-zero: end the request now

typedef struct strata_lab_result {
    uint32_t finish;            // enum strata_lab_finish
    int32_t stop_token;         // the stop token produced, or -1
    uint32_t generated;         // tokens passed to on_token
    uint32_t drafts_accepted;   // MTP draft tokens the verify accepted
    uint32_t drafts_offered;    // MTP draft tokens offered (rounds x K)
    double prompt_ms;           // strata_lab_prefill's time: the prompt read and the first token computed (step: admission to first token)
    double decode_ms;           // strata_lab_decode's time (step: first token to the end)
    uint32_t reused;            // API version 2: prompt tokens restored from the prefix cache (0 = read in full)
} strata_lab_result;

STRATA_LAB_EXPORT const char *strata_lab_version(void);
STRATA_LAB_EXPORT uint32_t strata_lab_api_version(void);

// Reads model_dir's PLE table whole into anonymous memory (about 28.8 GB; an allocation or read failure ends the open before the
// chips are touched), opens the four chips, loads the rest (tt-lab's .ttq bundle: model-bfp4e-bfp8d-mtp.ttq, tokenizer.json) and
// boots the decode image. *out is set only on STRATA_LAB_OK.
STRATA_LAB_EXPORT int strata_lab_open(const char *model_dir, const strata_lab_opts *opts, strata_lab **out, char *err, size_t err_len);

// Ends a strata_lab_open() in progress at its next weight block (any thread). Returns at once.
STRATA_LAB_EXPORT void strata_lab_abort(void);

STRATA_LAB_EXPORT int strata_lab_get_info(const strata_lab *e, strata_lab_info *out);
STRATA_LAB_EXPORT int strata_lab_get_tier_stats(const strata_lab *e, strata_lab_tier_stats *out);

// Drops the request in progress, if any (the slot is released; no prefix is saved). Cheap; prefill calls it first. One-user mode.
STRATA_LAB_EXPORT int strata_lab_reset(strata_lab *e, char *err, size_t err_len);

// Admits one request and reads its prompt up to the first generated token, which it keeps for strata_lab_decode.
// The sampler and max_new belong here: tt-lab chooses its prefill path from them (greedy: Track 3 computes the head on the last
// chunk; sampled: Track 3 stops one token short and the first step samples). on_progress is called after every Track 3 chunk
// (4,096 tokens) and every in-band prompt step; should_stop is polled at the same points (finish CANCEL: the request is dropped).
STRATA_LAB_EXPORT int strata_lab_prefill(strata_lab *e, const int32_t *ids, uint32_t n_ids, uint32_t max_new, const strata_lab_sampler *sampler,
                       strata_lab_progress_fn on_progress, strata_lab_stop_fn should_stop, void *user,
                       strata_lab_result *out, char *err, size_t err_len);

// Streams the request's tokens: the first token from the prefill, then one MTP round (or step) at a time. on_token is called for
// every token in order, at most max_new in all, except a token in stop_ids, which ends the request (finish STOP; tokens an MTP
// round produced after it are dropped; strata_lab_stream.h). should_stop is polled between rounds, at most poll_ms apart (0: every
// round). The request is released when decode returns (finish LENGTH, STOP or CANCEL); with the prefix cache on, LENGTH and STOP
// save its prompt and reply first.
STRATA_LAB_EXPORT int strata_lab_decode(strata_lab *e, const int32_t *stop_ids, uint32_t n_stop, strata_lab_token_fn on_token,
                      strata_lab_stop_fn should_stop, uint32_t poll_ms, void *user, strata_lab_result *out, char *err,
                      size_t err_len);

// ---- API version 2 (Q-L C1): several users ------------------------------------------------------------------------------------

typedef struct strata_lab_request {
    uint32_t struct_size;       // sizeof(strata_lab_request)
    uint32_t max_new;           // >= 1; n_ids + max_new <= context
    uint64_t rid;               // the caller's id, echoed in events; unique among the requests not yet ended
    const int32_t *ids;
    uint32_t n_ids;
    uint32_t n_stop;
    const int32_t *stop_ids;    // a produced stop id ends the request (finish STOP, stop_token; it is not reported as a token)
    strata_lab_sampler sampler; // temperature <= 0: greedy
    const char *cache_key;      // NULL or "": none (tt-lab's prompt_cache_key: prefers entries with the same key on lookup/evict)
} strata_lab_request;

enum strata_lab_event_kind {
    STRATA_LAB_EV_ADMIT = 0,    // the request has a slot and its prompt is being or has been read; result.reused is set
    STRATA_LAB_EV_PROGRESS = 1, // prompt tokens read so far: done of total
    STRATA_LAB_EV_TOKEN = 2,    // one generated token, in order
    STRATA_LAB_EV_DONE = 3,     // the request ended (finish LENGTH, STOP or CANCEL); its slot is free
};

typedef struct strata_lab_event {
    uint32_t kind;              // enum strata_lab_event_kind
    uint32_t slot;              // the user slot (UINT32_MAX for a queued request that ended before admission)
    uint64_t rid;
    int32_t token;              // TOKEN
    uint32_t done, total;       // PROGRESS
    strata_lab_result result;   // DONE (ADMIT: reused only)
} strata_lab_event;

typedef void (*strata_lab_event_fn)(void *user, const strata_lab_event *ev);

// Queues a request (any thread). It copies ids, stop_ids and cache_key: the caller's buffers may go once it returns. Checks it
// first: EINVAL (nothing queued) for a bad one or a rid already in use; ESTATE when the engine failed or is driven by the one-user
// calls.
STRATA_LAB_EXPORT int strata_lab_submit(strata_lab *e, const strata_lab_request *rq, char *err, size_t err_len);

// Ends a request (any thread): a queued one at the next step without being admitted, an admitted one at its next Track 3 chunk
// (when it is admitted alone) or round. It ends with finish CANCEL and saves no prefix. An unknown rid is ignored. It also wakes a
// step that waits for work.
STRATA_LAB_EXPORT int strata_lab_cancel(strata_lab *e, uint64_t rid);

// One scheduling round on the driving thread:
//   1. ends cancelled requests;
//   2. admits queued requests into free slots, oldest first: with no slot active and fewer requests than free slots, it first waits
//      up to 15 ms (4 ms quiet) for more to arrive, so that cold arrivals are read together (tt-lab's packed 2 x 2048 / 4 x 1024
//      prefill waves). A long prompt admitted alone stops the other slots while it is read;
//   3. runs one decode round of every active slot (tt-lab's step_active);
//   4. reports through on_event as things happen, on the driving thread: DONE of cancelled requests, PROGRESS after every Track 3
//      chunk of an admission (about every 4,096 prompt tokens, while the step runs), ADMIT (result.reused) once a request's
//      admission returns, then each slot's PROGRESS (in-band prompt steps), TOKEN and DONE events in slot order.
// When no slot is active and nothing is queued it waits up to wait_ms for a submit, then returns. *active_out / *queued_out (either
// may be NULL) are the counts after the round. EFATAL: close and exit.
STRATA_LAB_EXPORT int strata_lab_step(strata_lab *e, strata_lab_event_fn on_event, void *user, uint32_t wait_ms,
                                      uint32_t *active_out, uint32_t *queued_out, char *err, size_t err_len);

// The prompt tokens the prefix cache would restore for ids, from GDDR6 or (API version 3) the host-RAM tier (0 when it is off or nothing
// matches; always < n_ids). Driving thread.
STRATA_LAB_EXPORT int strata_lab_plan(strata_lab *e, const int32_t *ids, uint32_t n_ids, const char *cache_key, uint32_t *reuse_out);

// ---- API version 3 (Q-L C2-1): the prefix cache's host-RAM tier ----------------------------------------------------------------

typedef struct strata_lab_prefix_stats {
    uint32_t struct_size;       // caller sets sizeof(strata_lab_prefix_stats)
    uint32_t gddr_slots;        // GDDR6 snapshot slots (0 = the prefix cache is off)
    uint32_t gddr_used;         // of them, holding an entry
    uint32_t gddr_free_pages;   // free 128-token KV pages
    uint64_t gddr_evictions;
    uint64_t ram_cap_bytes;     // 0 = the RAM tier is off
    uint64_t ram_bytes;
    uint64_t ram_entries;
    uint64_t spills, spill_bytes, restores, restore_bytes, dropped, too_short;
    double spill_ms, restore_ms;
    uint64_t ssd_cap_bytes;     // Q-L C2-2: 0 = the SSD tier is off
    uint64_t ssd_bytes, ssd_entries, ssd_stored, ssd_loaded, ssd_dropped, ssd_failed;
    double ssd_store_ms, ssd_load_ms;
} strata_lab_prefix_stats;

STRATA_LAB_EXPORT int strata_lab_get_prefix_stats(const strata_lab *e, strata_lab_prefix_stats *out);

// ---- API version 3 (Q-L C2-3): session files (Strata's SAVE / RESTORE), one-user engines between requests --------------------------

// Writes the conversation the engine holds (the prefix cache's newest entry: the last request's prompt and reply, or its prompt) to
// path: first to path.tmp-<pid>, then renamed over path (*published_out = 1 once path is the new file). Refuses (ESTORAGE) when the
// directory's filesystem has less than the file plus min_free_bytes free. EINVAL: nothing to save (prefix cache off or empty) or a
// bad path; EIO: a write, flush or rename failed; ESTATE: a request in progress or a several-user engine.
STRATA_LAB_EXPORT int strata_lab_save_session(strata_lab *e, const char *path, uint64_t min_free_bytes, uint32_t *tokens_out,
                                              uint64_t *bytes_out, double *ms_out, int *published_out, char *err, size_t err_len);
// Reads a file save_session wrote (this model and layout only: EINVAL otherwise) into the prefix cache, so the next request that
// continues the conversation restores it. EIO: the file cannot be read; EINVAL: not a session file of this model, or no room;
// EFATAL: the device write failed.
STRATA_LAB_EXPORT int strata_lab_restore_session(strata_lab *e, const char *path, uint32_t *tokens_out, uint64_t *bytes_out,
                                                 double *ms_out, char *err, size_t err_len);

// Frees the device (tt-lab's shutdown: holds the cores, clears the clock ceiling). Safe on a NULL engine.
STRATA_LAB_EXPORT int strata_lab_close(strata_lab *e, char *err, size_t err_len);

#ifdef __cplusplus
}
#endif
