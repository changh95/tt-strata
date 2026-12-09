// SPDX-License-Identifier: Apache-2.0
// strata_lab.h: the C API of tt-lab's serving engine (UnifiedEngine, src/qwen38_engine.h) for Strata's engine shell
// (tt/engine/engine_lab.py, `--backend lab`; milestone Q-L item A2). Built as libstrata_lab.so by tt-lab's make (rules.py).
//
// One engine = the four chips and one user slot. Token ids in, token ids out: no HTTP, no tokenizer, no scheduler, no prefix
// cache (every request starts from position 0). Decode is tt-lab's fastest single-user path: the batch_mtp image (Track 2/4,
// brisc_qwen38_batch_mtp) at B = 1 with MTP-4, the path `qwen38-pf-run --handoff t2-mtp4` measured at 231-250 tok/s.
// The prefill is Track 3 (the prefill image) for a prompt of 64 tokens or more, else in-band B x 1 steps of the batch_mtp image.
//
// Threads: one engine is driven by one thread at a time. The callbacks run on that thread. strata_lab_abort() may be called from
// any thread (it only sets a flag).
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

#define STRATA_LAB_API_VERSION 1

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
} strata_lab_opts;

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
    uint32_t users;             // 1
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
    double prompt_ms;           // strata_lab_prefill's time: the prompt read and the first token computed
    double decode_ms;           // strata_lab_decode's time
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

// Drops the request in progress, if any (the slot is released; no prefix is saved). Cheap; prefill calls it first.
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
// round). The request is released when decode returns (finish LENGTH, STOP or CANCEL).
STRATA_LAB_EXPORT int strata_lab_decode(strata_lab *e, const int32_t *stop_ids, uint32_t n_stop, strata_lab_token_fn on_token,
                      strata_lab_stop_fn should_stop, uint32_t poll_ms, void *user, strata_lab_result *out, char *err,
                      size_t err_len);

// Frees the device (tt-lab's shutdown: holds the cores, clears the clock ceiling). Safe on a NULL engine.
STRATA_LAB_EXPORT int strata_lab_close(strata_lab *e, char *err, size_t err_len);

#ifdef __cplusplus
}
#endif
