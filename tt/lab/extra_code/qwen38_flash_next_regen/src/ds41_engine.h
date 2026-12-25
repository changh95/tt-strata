// tt-strata Q-D D3-4: the host side of the DeepSeek-V4.1-Flash engine (docs/tt/deepseek-lab.md "D3-0", "D3-4").
//   open:  the 4 chips with the DeepSeek decode image; the converted weights (ds41-bfp4e-bfp8d.ttq, tt/lab/convert/convert_ds41.py)
//          sliced per chip into the layouts the ops read (strips on channel s & 7); the per-layer misc blocks and descriptors; the
//          RoPE tables; the KV rings and compressed caches; the pack (embedding rows, the CPU lane's expert codes) and the Engram
//          table mapped.
//   step:  one token at a position: its embedding row and Engram rows into DRAM, TT_DS41_OP_FORWARD, the CPU lane served while the
//          device runs (records from chip 0's DRAM, partials into each root), the greedy token back.
#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "ds41_attn_math.h"
#include "ds41_bm_fw.h"
#include "ds41_desc.h"
#include "ds41_lane.h"
#include "ds41_mhc_math.h"
#include "ds41_moe_math.h"
#include "ds41_prefix_tier.h"
#include "ds41_sfpu_iq.h"
#include "gguf.h"
#include "qwen38_bm_rt.h"
#include "requant.h"

namespace ds41host {

// Phase S3: Lossless prompt/history suffix drafter (< 20 us CPU). Finds the most recent match of length >= min_len
// ending at virtual tail [hist, cur_tok, prefix_ext[0..n_ext-1]] inside hist and copies up to max_out continuation tokens.
inline uint32_t ds41_suffix_draft(const std::vector<int32_t> &hist, int32_t cur_tok, const uint32_t *prefix_ext,
                                  uint32_t n_ext, uint32_t *out, uint32_t max_out, uint32_t min_len = 4u) {
    if (max_out == 0u || hist.size() < min_len + 1u) return 0u;
    const size_t H = hist.size(), S_len = H + 1u + size_t(n_ext);
    auto at_S = [&](size_t idx) -> int32_t {
        if (idx < H) return hist[idx];
        if (idx == H) return cur_tok;
        return int32_t(prefix_ext[idx - H - 1u]);
    };
    const uint32_t max_pat = uint32_t(std::min<size_t>(8u, S_len));
    if (max_pat < min_len) return 0u;
    const int32_t last_t = at_S(S_len - 1u);
    const size_t lo = (H > 8192u) ? (H - 8192u) : 0u;
    uint32_t best_len = 0u;
    size_t best_end = 0u;
    for (size_t pos = H - 1u; pos > lo + min_len - 1u; --pos) {
        if (hist[pos - 1u] != last_t) continue;
        uint32_t m = 1u;
        while (m < max_pat && pos > m && hist[pos - 1u - m] == at_S(S_len - 1u - m)) ++m;
        if (m >= min_len && m > best_len) {
            best_len = m;
            best_end = pos;
            if (best_len == max_pat) break;
        }
    }
    if (best_len == 0u) return 0u;
    const uint32_t avail = uint32_t(std::min<size_t>(max_out, H - best_end));
    for (uint32_t i = 0u; i < avail; ++i) out[i] = uint32_t(hist[best_end + i]);
    return avail;
}

struct Options {
    std::string weights_dir;            // holds ds41-bfp4e-bfp8d.ttq
    std::string pack_dir;               // the 2.00 pack's shards and the Engram GGUF
    uint32_t max_ctx = 8192u;           // KV caches are sized for it
    uint32_t n_layers = TT_DS41_LAYERS;
    bool lane = true;
    uint32_t lane_threads = 14u;        // Phase 3: all 14 SMT threads on taskset -c 1-7,9-15 with AVX-512 iq512x_rows
    bool dump = false;
    bool cold_arena = false;    // D3-5b-5: pin the cold experts' IQ codes for the prefill (ds41-run --prefill)
    uint32_t adapt_every = 0u;  // Phase 3B: dynamic LFU-decay resident expert swaps every N decode steps (0 = static bit-exact)
    uint32_t adapt_swaps = 2u;  // Phase 3B: max swaps per layer per adapt round (total capped at 40/round)
    bool cold_bfp4 = false;     // Phase 4: force pre-packed BFP4 cold prefill (automatic for any non-{16,17,29} ggml type)
    std::string dspark_path;    // Wave 2-2: optional DSpark drafter GGUF path (e.g. dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf)
    uint32_t dspark_block = 5u; // Wave 2-2: max draft block size (1..5)
    float dspark_conf = 0.5f;   // Wave 2-2: per-draft sigmoid confidence floor
    float dspark_cum = 0.0f;    // Wave 2-2: cumulative confidence product floor (0 = off)
    uint32_t users = 1u;        // D4b: concurrent user slots (1 .. TT_DS41_MAX_USERS = 4)
};

// D5-0: what the engine collects with set_profile(true) (ds41_bm_fw.h "D5-0"; docs/tt/deepseek-lab.md "D5-0"): chip 0's root bins
// (cycles a (layer, stage), summed over commands), the commands' host and device times, the CPU lane's host-side split, and in the
// prefill chip 0's helper bins (the cold tasks).
struct ProfAcc {
    uint64_t n = 0u;                     // decode: tokens; prefill: chunks
    double host_ms = 0.0;                // command written -> every chip done, on the host
    uint64_t dev_cycles = 0u;            // chip 0's root: the command's cycles (its stamps at start and end)
    std::vector<uint64_t> bins = std::vector<uint64_t>(size_t(TT_DS41_PROF_ROWS) * TT_DS41_PROF_STAGES, 0u);
    uint64_t lane_records = 0u, lane_experts = 0u;
    double lane_ms = 0.0, lane_read_ms = 0.0, lane_compute_ms = 0.0, lane_write_ms = 0.0;
    std::vector<uint64_t> hbins;         // prefill: chip 0's helpers [helper][TT_DS41_PROF_HBINS]
};

struct Profile {
    static constexpr uint32_t kBuckets = 5u;                                 // decode by position: [0, 512) [512, 1K) [1K, 4K) [4K, 32K) [32K, ..)
    static constexpr uint32_t kBucketLo[kBuckets] = {0u, 512u, 1024u, 4096u, 32768u};
    ProfAcc dec[kBuckets];
    ProfAcc pf;
    static uint32_t bucket(uint32_t pos) {
        uint32_t b = 0u;
        while (b + 1u < kBuckets && pos >= kBucketLo[b + 1u]) ++b;
        return b;
    }
};

class Engine {
  public:
    ~Engine() {
        stop_swap_worker();
        for (auto &a : swap_arenas_) {
            if (a.pinned) rt_.session().unpin_host_ro(a);
        }
        for (auto &a : dspark_arenas_) {
            if (a.pinned) rt_.session().unpin_host_ro(a);
        }
        for (auto &a : arenas_) {
            if (a.pinned) rt_.session().unpin_host_ro(a);
        }
        if (lane_mbox_.pinned) rt_.session().unpin_host_ro(lane_mbox_);
        ds41_lane_pool_destroy(lane_pool_);
    }

    void open(TtFirmwareBackend backend, const uint8_t *fw, size_t fw_size, const Options &o) {
        opt_ = o;
        if (opt_.users == 0u) opt_.users = 1u;
        if (opt_.users > TT_DS41_MAX_USERS) throw std::runtime_error("ds41: users must be in [1, 4]");
        rt_.open(backend, nullptr, 4u, fw, fw_size);
        if (rt_.num_chips() != TT_DS41_CHIPS) {
            throw std::runtime_error("ds41: needs 4 chips");
        }
        ttq_ = std::make_unique<TtqFile>((o.weights_dir + "/ds41-bfp4e-bfp8d.ttq").c_str());
        open_pack();
        read_meta();
        const uint32_t lane_t = (o.adapt_every > 0u && o.lane_threads > 2u) ? (o.lane_threads - 1u) : std::max<uint32_t>(1u, o.lane_threads);
        if (!lane_pool_) lane_pool_ = ds41_lane_pool_create(lane_t);
        const auto t0 = std::chrono::steady_clock::now();
        load();
        if (!opt_.dspark_path.empty()) load_dspark();
        build_prefix_layout();
        load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    double load_seconds() const { return load_s_; }
    uint32_t eos() const { return eos_; }
    uint32_t users() const { return opt_.users; }
    uint32_t dram_used_mb() const { return rt_.dram_used_mb(); }
    double last_lane_ms() const { return lane_ms_; }
    uint32_t last_lane_records() const { return lane_records_; }
    uint64_t adapt_swaps_done() const { return adapt_swaps_done_; }
    double adapt_total_ms() const { return adapt_total_ms_; }
    double swap_pack_ms() const { return swap_pack_ms_; }
    double swap_dma_ms() const { return swap_dma_ms_; }
    double swap_slot_ms() const { return swap_slot_ms_; }
    bool has_dspark() const { return dspark_.ok; }
    uint32_t dspark_block() const { return dspark_.block_size; }
    uint32_t dspark_noise_tok() const { return dspark_.noise_tok; }

    // D5-0: the profile (on: every forward and prefill chunk asks the device for its bins; reads them after the command)
    void set_profile(bool on) { prof_on_ = on; }
    const Profile &profile() const { return prof_; }
    void reset_profile() { prof_ = Profile{}; }

    // One token: returns the greedy next token (and its logit) when head, else 0. history = the sequence so far incl. this token.
    uint32_t step(const std::vector<int32_t> &history, uint32_t pos, bool head, float *logit = nullptr, double *ms = nullptr,
                  bool bf16_logits = false, bool capture_taps = false, uint32_t slot = 0u) {
        if (pos >= opt_.max_ctx) {
            throw std::runtime_error("ds41: position past max_ctx");
        }
        if (slot >= opt_.users) {
            throw std::runtime_error("ds41: user slot out of range");
        }
        write_inputs(history, pos);
        uint32_t flags = (head ? TT_DS41_FWD_HEAD : 0u) | (opt_.lane ? TT_DS41_FWD_LANE : 0u) | (opt_.dump ? TT_DS41_FWD_DUMP : 0u) |
                         ((head && bf16_logits) ? TT_DS41_FWD_LOGITS_BF16 : 0u) |
                         ((capture_taps && step_tap_dram_ != 0u) ? TT_DS41_FWD_TAPS : 0u);
        BmStatus st{};
        const auto t0 = std::chrono::steady_clock::now();
        run_forward(pos, flags, st, slot);
        if (opt_.adapt_every > 0u && opt_.lane && (++decode_steps_ % opt_.adapt_every) == 0u) {
            adapt_experts();
        }
        if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (logit) *logit = st.top1_logit[0];
        return head ? uint32_t(st.top1_tok[0]) : 0u;
    }

    // The state after layer l of the last step (needs Options::dump): [4][5120] F32 from chip 0.
    // D4a-2: the last head step's logits, the whole vocabulary as BF16 (each chip's root holds its 32,320 F32 in vocab order).
    void read_logits(std::vector<uint16_t> &out) {
        out.resize(TT_DS41_VOCAB);
        std::vector<float> f(TT_DS41_VOCAB_CHIP);
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
            rt_.session().read_root_l1(c, TT_DS41_L1_HEAD_LOGITS_ADDR, f.data(), f.size() * 4u);
            for (uint32_t i = 0; i < TT_DS41_VOCAB_CHIP; ++i) out[c * TT_DS41_VOCAB_CHIP + i] = q38_f32_to_bf16(f[i]);
        }
    }

    // Phase 3: read BF16 logits directly (step called with bf16_logits = true -> 2x smaller PCIe readback: 64.6 KB/chip vs 129.3 KB).
    void read_logits_bf16(std::vector<uint16_t> &out) {
        out.resize(TT_DS41_VOCAB);
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
            rt_.session().read_root_l1(c, TT_DS41_L1_HEAD_LOGITS_ADDR, out.data() + c * TT_DS41_VOCAB_CHIP, TT_DS41_VOCAB_CHIP * 2u);
        }
    }

    // Wave 2-1: multi-token verify window (T = 1 .. TT_DS41_MAX_VER) starting at p0 on user slot `slot`.
    // `history` holds tokens 0 .. p0 + T - 1; writes greedy next tokens to `out_tok[0..T-1]` (and optional `out_logit`) when `head`.
    void verify_window(const std::vector<int32_t> &history, uint32_t p0, uint32_t T, uint32_t *out_tok, float *out_logit = nullptr,
                       bool backup = true, bool capture_taps = false, bool save_logits = false, bool bf16_logits = false,
                       double *ms = nullptr, bool head = true, uint32_t slot = 0u) {
        if (T == 0u || T > TT_DS41_MAX_VER) throw std::runtime_error("ds41: verify window T out of range [1, 8]");
        if (p0 + T > opt_.max_ctx) throw std::runtime_error("ds41: verify window past max_ctx");
        if (slot >= opt_.users) throw std::runtime_error("ds41: verify user slot out of range");
        if (!ver_.ok) alloc_verify();
        write_verify_inputs(history, p0, T, backup, capture_taps, head && save_logits, slot);
        const uint32_t flags = (head ? TT_DS41_FWD_HEAD : 0u) | (opt_.lane ? TT_DS41_FWD_LANE : 0u) |
                               ((head && save_logits && bf16_logits) ? TT_DS41_FWD_LOGITS_BF16 : 0u);
        BmStatus st{};
        const auto t0 = std::chrono::steady_clock::now();
        run_verify(p0, T, flags, st);
        if (opt_.adapt_every > 0u && opt_.lane) {
            commit_bg_swaps_if_ready();
            const uint64_t prev_bucket = decode_steps_ / opt_.adapt_every;
            decode_steps_ += T;
            if (decode_steps_ / opt_.adapt_every > prev_bucket) adapt_experts();
        }
        if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (head) {
            for (uint32_t t = 0u; t < T; ++t) {
                if (out_tok) out_tok[t] = uint32_t(st.top1_tok[t]);
                if (out_logit) out_logit[t] = st.top1_logit[t];
            }
        }
    }

    // D4b: batched decode of B = 1 .. TT_DS41_MAX_USERS distinct user slots in one OP_FORWARD_VERIFY (TT_DS41_VER_MULTI) pass.
    // Every `slots[i]` must be pairwise distinct and < opt_.users; `histories[i]` holds tokens 0 .. positions[i].
    void step_batch(const std::vector<int32_t> *const *histories, const uint32_t *slots, const uint32_t *positions, uint32_t B,
                    uint32_t *out_tok, float *out_logit = nullptr, bool save_logits = false, double *ms = nullptr,
                    bool capture_taps = false) {
        if (B == 0u || B > TT_DS41_MAX_USERS) throw std::runtime_error("ds41: step_batch B out of range [1, 4]");
        uint32_t seen_mask = 0u;
        for (uint32_t i = 0u; i < B; ++i) {
            if (slots[i] >= opt_.users) throw std::runtime_error("ds41: step_batch slot out of range");
            if (positions[i] >= opt_.max_ctx) throw std::runtime_error("ds41: step_batch position past max_ctx");
            const uint32_t bit = 1u << slots[i];
            if (seen_mask & bit) throw std::runtime_error("ds41: step_batch duplicate user slot");
            seen_mask |= bit;
        }
        if (!ver_.ok) alloc_verify();
        write_batch_inputs(histories, slots, positions, B, save_logits, capture_taps);
        const uint32_t flags = TT_DS41_FWD_HEAD | (opt_.lane ? TT_DS41_FWD_LANE : 0u);
        BmStatus st{};
        const auto t0 = std::chrono::steady_clock::now();
        run_verify(0u, B, flags, st);
        if (opt_.adapt_every > 0u && opt_.lane) {
            const uint64_t prev_bucket = decode_steps_ / opt_.adapt_every;
            decode_steps_ += B;
            if (decode_steps_ / opt_.adapt_every > prev_bucket) adapt_experts();
        }
        if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        for (uint32_t i = 0u; i < B; ++i) {
            if (out_tok) out_tok[i] = uint32_t(st.top1_tok[i]);
            if (out_logit) out_logit[i] = st.top1_logit[i];
        }
    }

    // Wave 2-1: restore ring slots [keep .. last_T - 1] and ratio-2 compressor state[keep - 1] across all layers (< 30 us).
    void rollback_window(uint32_t keep) {
        if (!ver_.ok) throw std::runtime_error("ds41: rollback_window called before verify_window");
        if (keep >= ver_.last_T) return;
        ++seq_;
        while (seq_ == 0u || seq_ == 0xB007B472u || seq_ == TT_BM_OP_STOP) ++seq_;
        BmCmd cmd{};
        cmd.seq = seq_;
        cmd.op = TT_DS41_OP_ROLLBACK;
        cmd.rows = 1u;
        cmd.arg0 = gdesc_;
        cmd.arg1 = ver_.desc;
        cmd.arg2 = keep;
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
            rt_.session().write_root_l1(c, TT_BM_L1_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u, sizeof(cmd) - 4u);
        }
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) rt_.session().write_root_l1_u32(c, TT_BM_L1_CMD_ADDR, cmd.seq);
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            bool done = true;
            for (size_t c = 0; c < TT_DS41_CHIPS; ++c) done = done && rt_.session().read_root_l1_u32(c, TT_BM_L1_STATUS_ADDR) == cmd.seq;
            if (done) break;
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 30.0) {
                throw std::runtime_error("ds41: rollback_window timed out");
            }
        }
    }

    // Read captured DSpark taps ([T][3][5120] F32) from chip 0 DRAM.
    void read_verify_taps(uint32_t T, std::vector<float> &out) {
        out.resize(size_t(T) * 3u * TT_DS41_DIM);
        rt_.session().read_dram(0u, 0u, ver_.tap, out.data(), out.size() * 4u);
    }

    // Read saved verify logits for token row `t` (`0 <= t < T`, full vocab BF16) across all 4 chips.
    void read_verify_logits(uint32_t t, bool bf16_logits, std::vector<uint16_t> &out) {
        out.resize(TT_DS41_VOCAB);
        if (bf16_logits) {
            for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
                rt_.session().read_dram(c, 0u, ver_.logits + t * (TT_DS41_VOCAB_CHIP * 2u),
                                        out.data() + c * TT_DS41_VOCAB_CHIP, TT_DS41_VOCAB_CHIP * 2u);
            }
        } else {
            std::vector<float> f(TT_DS41_VOCAB_CHIP);
            for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
                rt_.session().read_dram(c, 0u, ver_.logits + t * (TT_DS41_VOCAB_CHIP * 4u), f.data(), f.size() * 4u);
                for (uint32_t i = 0; i < TT_DS41_VOCAB_CHIP; ++i) out[c * TT_DS41_VOCAB_CHIP + i] = q38_f32_to_bf16(f[i]);
            }
        }
    }

    // Wave 2-2 + D4b: seed DSpark's 3 sliding-window rings on user slot `slot` from `n` (1..128) trunk taps in DRAM ch 0.
    void dspark_seed(uint32_t p0, uint32_t n, uint32_t tap_dram, double *ms = nullptr, uint32_t slot = 0u) {
        if (!dspark_.ok || n == 0u) return;
        if (n > TT_DS41_WINDOW) throw std::runtime_error("ds41: dspark_seed n > 128");
        if (slot >= opt_.users) throw std::runtime_error("ds41: dspark_seed slot out of range");
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<float> rp(size_t(n) * TT_DS41_ROPE_DIM);
        for (uint32_t i = 0u; i < n; ++i) fill_rope_row(p0 + i, false, rp.data() + size_t(i) * TT_DS41_ROPE_DIM);
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
            rt_.session().write_dram(c, 0u, dspark_.rope, rp.data(), rp.size() * 4u);
        }
        ++seq_;
        while (seq_ == 0u || seq_ == 0xB007B472u || seq_ == TT_BM_OP_STOP) ++seq_;
        BmCmd cmd{};
        cmd.seq = seq_;
        cmd.op = TT_DS41_OP_DSPARK_SEED;
        cmd.rows = 1u;
        cmd.flags = (slot & TT_DS41_CMD_SLOT_MASK) << TT_DS41_CMD_SLOT_SHIFT;
        cmd.arg0 = gdesc_;
        cmd.arg1 = dspark_.desc;
        cmd.arg2 = n;
        cmd.layer_start = p0;
        cmd.layer_end = tap_dram;
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
            rt_.session().write_root_l1(c, TT_BM_L1_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u, sizeof(cmd) - 4u);
        }
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) rt_.session().write_root_l1_u32(c, TT_BM_L1_CMD_ADDR, cmd.seq);
        for (;;) {
            bool done = true;
            for (size_t c = 0; c < TT_DS41_CHIPS; ++c) done = done && rt_.session().read_root_l1_u32(c, TT_BM_L1_STATUS_ADDR) == cmd.seq;
            if (done) break;
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 30.0) {
                throw std::runtime_error("ds41: OP_DSPARK_SEED timed out");
            }
        }
        if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    void dspark_seed_from_step(uint32_t pos, double *ms = nullptr, uint32_t slot = 0u) {
        if (dspark_.ok && step_tap_dram_ != 0u) dspark_seed(pos, 1u, step_tap_dram_, ms, slot);
    }

    void dspark_seed_from_verify(uint32_t p0, uint32_t keep, double *ms = nullptr, uint32_t slot = 0u) {
        if (dspark_.ok && ver_.ok && keep > 0u) dspark_seed(p0, keep, ver_.tap, ms, slot);
    }

    // Hybrid D4b + DSpark: upload `n` (1..128) contiguous host taps ([n][3][5120] F32) and seed slot's DSpark rings.
    void dspark_seed_from_host_taps(uint32_t p0, uint32_t n, const float *taps, double *ms = nullptr, uint32_t slot = 0u) {
        if (!dspark_.ok || n == 0u) return;
        if (n > TT_DS41_WINDOW) throw std::runtime_error("ds41: dspark_seed_from_host_taps n > 128");
        const uint32_t tap_dram = dspark_.host_tap ? dspark_.host_tap : dspark_.pf_tap;
        if (tap_dram == 0u) throw std::runtime_error("ds41: host_tap buffer not allocated");
        const size_t bytes = size_t(n) * 3u * TT_DS41_DIM * 4u;
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
            rt_.session().write_dram(c, 0u, tap_dram, taps, bytes);
        }
        dspark_seed(p0, n, tap_dram, ms, slot);
    }

    void read_step_tap(std::vector<float> &out) {
        out.resize(3u * TT_DS41_DIM);
        rt_.session().read_dram(0u, 0u, step_tap_dram_, out.data(), out.size() * 4u);
    }

    void read_pf_taps(uint32_t n, std::vector<float> &out) {
        out.resize(size_t(n) * 3u * TT_DS41_DIM);
        rt_.session().read_dram(0u, 0u, dspark_.pf_tap, out.data(), out.size() * 4u);
    }

    // Wave 2-2 + D4b: run DSpark drafter at position `p0` on user slot `slot` with anchor token `y_tok`.
    void dspark_draft(uint32_t p0, uint32_t y_tok, uint32_t T, uint32_t *out_tok, float *out_conf, double *ms = nullptr,
                      uint32_t slot = 0u) {
        if (!dspark_.ok) throw std::runtime_error("ds41: dspark_draft called without DSpark loaded");
        if (T == 0u || T > TT_DS41_DSPARK_MAX_T) throw std::runtime_error("ds41: dspark_draft T out of range [1, 5]");
        if (slot >= opt_.users) throw std::runtime_error("ds41: dspark_draft slot out of range");
        const auto t0 = std::chrono::steady_clock::now();
        constexpr uint32_t D = TT_DS41_DIM;
        if (dspark_emb_buf_.size() < size_t(T) * D) dspark_emb_buf_.resize(size_t(T) * D);
        const size_t rb = embd_rb_ ? embd_rb_ : (embd_rb_ = ds41_ggml_row_bytes(embd_->type, D));
        ds41_dequant(embd_->type, embd_->data + size_t(y_tok) * rb, dspark_emb_buf_.data(), D);
        for (uint32_t t = 1u; t < T; ++t) {
            std::memcpy(dspark_emb_buf_.data() + size_t(t) * D, dspark_noise_emb_.data(), D * 4u);
        }
        float rp[TT_DS41_DSPARK_MAX_T * TT_DS41_ROPE_DIM];
        for (uint32_t t = 0u; t < T; ++t) fill_rope_row(p0 + t, false, rp + size_t(t) * TT_DS41_ROPE_DIM);
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
            rt_.session().write_dram(c, 0u, dspark_.embed, dspark_emb_buf_.data(), size_t(T) * D * 4u);
            rt_.session().write_dram(c, 0u, dspark_.rope, rp, size_t(T) * TT_DS41_ROPE_DIM * 4u);
        }
        ++seq_;
        while (seq_ == 0u || seq_ == 0xB007B472u || seq_ == TT_BM_OP_STOP) ++seq_;
        BmCmd cmd{};
        cmd.seq = seq_;
        cmd.op = TT_DS41_OP_DSPARK_DRAFT;
        cmd.rows = T;
        cmd.flags = (slot & TT_DS41_CMD_SLOT_MASK) << TT_DS41_CMD_SLOT_SHIFT;
        cmd.arg0 = gdesc_;
        cmd.arg1 = dspark_.desc;
        cmd.arg2 = y_tok;
        cmd.layer_start = p0;
        cmd.layer_end = 0u;
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
            rt_.session().write_root_l1(c, TT_BM_L1_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u, sizeof(cmd) - 4u);
        }
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) rt_.session().write_root_l1_u32(c, TT_BM_L1_CMD_ADDR, cmd.seq);
        for (;;) {
            bool done = true;
            for (size_t c = 0; c < TT_DS41_CHIPS; ++c) done = done && rt_.session().read_root_l1_u32(c, TT_BM_L1_STATUS_ADDR) == cmd.seq;
            if (done) break;
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 30.0) {
                throw std::runtime_error("ds41: OP_DSPARK_DRAFT timed out at position " + std::to_string(p0));
            }
        }
        BmStatus st0{};
        rt_.session().read_root_l1(0u, TT_BM_L1_STATUS_ADDR, &st0, sizeof(st0));
        if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        for (uint32_t t = 0u; t < T; ++t) {
            if (out_tok) out_tok[t] = uint32_t(st0.top1_tok[t]);
            if (out_conf) out_conf[t] = st0.top1_logit[t];
        }
    }

    // Q-D D4c: prefix cache layout, model fingerprint, and 4-chip parallel save/restore of a slot's replicated KV state.
    const ds41ptier::Ds41PrefixLayout &prefix_layout() const { return prefix_lay_; }
    uint64_t prefix_fingerprint() const { return prefix_fp_; }

    void save_prefix_slot(uint32_t slot, uint32_t n_tokens, bool include_dspark, uint8_t *dst) {
        if (slot >= opt_.users) throw std::runtime_error("ds41: save_prefix_slot slot out of range");
        ds41ptier::save_blob(
            prefix_lay_, slot, n_tokens, include_dspark && dspark_.ok, dst,
            [&](uint32_t c, uint32_t ch, uint64_t addr, void *buf, size_t nbytes) {
                rt_.session().read_dram(c, ch, addr, buf, nbytes);
            });
    }

    void restore_prefix_slot(uint32_t slot, uint32_t n_tokens, bool include_dspark, const uint8_t *src) {
        if (slot >= opt_.users) throw std::runtime_error("ds41: restore_prefix_slot slot out of range");
        ds41ptier::restore_blob(
            prefix_lay_, slot, n_tokens, include_dspark && dspark_.ok, src,
            [&](uint32_t c, uint32_t ch, uint64_t addr, const void *buf, size_t nbytes) {
                rt_.session().write_dram(c, ch, addr, buf, nbytes);
            },
            [&](uint32_t c, uint32_t ch, uint64_t addr) {
                uint32_t w = 0u;
                rt_.session().read_dram(c, ch, addr, &w, sizeof(w));
            });
    }

    // Read pre-norm collapsed DSpark hidden rows [T][5120] F32 from chip 0 DRAM (for CPU oracle verification).
    void read_dspark_x(uint32_t T, std::vector<float> &out) {
        out.resize(size_t(T) * TT_DS41_DIM);
        rt_.session().read_dram(0u, 0u, dspark_.x_scr, out.data(), out.size() * 4u);
    }

    std::vector<float> dumped_state(uint32_t l) {
        std::vector<float> h(size_t(TT_DS41_HC) * TT_DS41_DIM);
        rt_.session().read_dram(0u, 0u, dump_dram_ + l * TT_DS41_HC * TT_DS41_DIM * 4u, h.data(), h.size() * 4u);
        return h;
    }

    // ------------------------------------------------------------------------------------------------ prefill (D3-5b-6)
    static constexpr uint32_t kPfChunk = 2048u;

    // The prompt's positions [p0, p0 + n) through TT_DS41_OP_FORWARD_PF (n <= kPfChunk; p0 even: every chunk but the prompt's last
    // has n even). The caches come out as decode leaves them; MISS picks contribute nothing yet (the cold experts are D3-5b-5).
    // dump_t >= 0: the state of chunk token dump_t after every layer into *dump ([layer][4][5120] F32). Returns the seconds.
    // tick (D4a-2): called about once a second while the chips work on the chunk (a long chunk takes minutes; serving keeps its
    // heartbeat alive through it)
    double prefill_chunk(const std::vector<int32_t> &hist, uint32_t p0, uint32_t n, int32_t dump_t = -1, std::vector<float> *dump = nullptr,
                         const std::function<void()> &tick = {}, uint32_t slot = 0u) {
        constexpr uint32_t D = TT_DS41_DIM, NC = TT_DS41_CHIPS;
        if (n == 0u || n > kPfChunk) throw std::runtime_error("ds41: prefill chunk of " + std::to_string(n) + " tokens");
        if (p0 + n > opt_.max_ctx) throw std::runtime_error("ds41: prefill past max_ctx");
        if (slot >= opt_.users) throw std::runtime_error("ds41: prefill user slot out of range");
        if (!pf_.ok) alloc_prefill();
        if (cold_dirty_ && !arenas_.empty()) refresh_cold_tables();
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t m_pad = (n + 31u) & ~31u, n_pass = m_pad / 32u;
        // the embedding rows: token t on channel t & 7
        {
            const size_t rb = embd_rb_ ? embd_rb_ : (embd_rb_ = ds41_ggml_row_bytes(embd_->type, D));
            std::vector<float> e(D);
            for (uint32_t t = 0; t < n; ++t) {
                ds41_dequant(embd_->type, embd_->data + size_t(uint32_t(hist.at(p0 + t))) * rb, e.data(), D);
                for (size_t c = 0; c < NC; ++c) rt_.session().write_dram(c, t & 7u, pf_.embed + (t >> 3) * (D * 4u), e.data(), D * 4u);
            }
        }
        // the Engram rows of both Engram layers, ds41_pf_mm's layout (K 6,144), pass p on channel p & 7
        {
            constexpr uint32_t K = TT_DS41_ENGRAM_IN, KT = K / 16u;
            std::vector<uint16_t> pass[2];
            pass[0].assign(size_t(32u) * K, 0u);
            pass[1].assign(size_t(32u) * K, 0u);
            std::vector<float> row(TT_DS41_ENGRAM_DIM);
            for (uint32_t t = 0; t < n; ++t) {
                const uint32_t r8 = t % 32u, g = r8 >> 3, lr = r8 & 7u;
                int64_t rows[2][TT_DS41_ENGRAM_ROWS];
                engram_rows(hist, p0 + t, rows);
                for (uint32_t L = 0; L < 2u; ++L) {
                    const size_t erb = etab_rb_[L];
                    for (uint32_t j = 0; j < TT_DS41_ENGRAM_ROWS; ++j) {
                        ds41_dequant(etab_type_[L], etab_data_[L] + size_t(rows[L][j]) * erb, row.data(), TT_DS41_ENGRAM_DIM);
                        for (uint32_t d = 0; d < TT_DS41_ENGRAM_DIM; ++d) {
                            const uint32_t k = j * TT_DS41_ENGRAM_DIM + d;
                            pass[L][((size_t(g) * KT + k / 16u) * 8u + lr) * 16u + (k & 15u)] = q38_f32_to_bf16(row[d]);
                        }
                    }
                }
                if (r8 == 31u || t + 1u == n) {
                    const uint32_t pp = t / 32u;
                    for (uint32_t L = 0; L < 2u; ++L) {
                        for (size_t c = 0; c < NC; ++c)
                            rt_.session().write_dram(c, pp & 7u, pf_.engram_x[L] + (pp >> 3) * (K * 64u), pass[L].data(), size_t(K) * 64u);
                        std::fill(pass[L].begin(), pass[L].end(), uint16_t(0));
                    }
                }
            }
        }
        // Phase 2B: chunk-relative RoPE tables (1.0 MB fixed regardless of max_ctx: plain[p0..p0+n-1], yarn[max(p0-1,0), p0..p0+n-1])
        {
            std::vector<float> rp(size_t(n) * TT_DS41_ROPE_DIM), ry(size_t(n + 1u) * TT_DS41_ROPE_DIM);
            for (uint32_t t = 0u; t < n; ++t) {
                fill_rope_row(p0 + t, false, rp.data() + size_t(t) * TT_DS41_ROPE_DIM);
            }
            fill_rope_row(p0 > 0u ? p0 - 1u : 0u, true, ry.data());
            for (uint32_t t = 0u; t < n; ++t) {
                fill_rope_row(p0 + t, true, ry.data() + size_t(t + 1u) * TT_DS41_ROPE_DIM);
            }
            for (size_t c = 0; c < NC; ++c) {
                put_strips(c, pf_.rope_plain, reinterpret_cast<const uint8_t *>(rp.data()), n, 256u, 256u);
                put_strips(c, pf_.rope_yarn, reinterpret_cast<const uint8_t *>(ry.data()), n + 1u, 256u, 256u);
            }
        }
        // pick command seq before writing descriptor so cold_tag_base matches this chunk
        ++seq_;
        while (seq_ == 0u || seq_ == 0xB007B472u || seq_ == TT_BM_OP_STOP) ++seq_;
        const uint32_t cold_tag_base = (seq_ & 0x00FFFFFFu) << 8;
        // the descriptor (Ds41PfFwd, ds41_pf.h): the pool's phases share its space
        const uint32_t att_ag = pf_.pool, qy = att_ag + 4u * 6u * m_pad * 64u, oa_ag = qy + 64u * m_pad * 64u, att_y = oa_ag + 4u * 16u * m_pad * 64u;
        const uint32_t r_out = pf_.pool, h_ag = r_out + 12u * m_pad * 64u, moe_y = h_ag + 4u * ((n + 7u) / 8u) * 8192u;
        const uint32_t tap_n = (dspark_.ok && dspark_.pf_tap != 0u) ? std::min<uint32_t>(n, TT_DS41_WINDOW) : 0u;
        const uint32_t tap_t0 = n - tap_n;
        for (size_t c = 0; c < NC; ++c) {                                // per chip: its own arena's IOVA
            uint32_t fd[64] = {};
            const uint64_t iova = arenas_.empty() ? 0u : arenas_[c].iova;
            const uint32_t vals[42] = {p0, n, pf_.embed, pf_.engram_x[0], pf_.engram_x[1], pf_.pool, pf_.gate, pf_.h, pf_.pre, pf_.par, pf_.xn,
                                       att_ag, pf_.xq, pf_.lat, pf_.ixw, qy, pf_.woa_x, oa_ag, pf_.wob_x, att_y, r_out, h_ag, moe_y, pf_.picks,
                                       dump_t >= 0 ? pf_.dump : 0u, dump_t >= 0 ? uint32_t(dump_t) : 0u,
                                       uint32_t(iova), uint32_t(iova >> 32), cold_tab_dram_, iq_tab_dram_, pf_.xr, pf_.yc, pf_.sel,
                                       pf_.rope_plain, pf_.rope_yarn, uint32_t(cold_slot_stride_), uint32_t(cold_slot_stride_ >> 32),
                                       cold_tag_base, tap_n ? dspark_.pf_tap : 0u, tap_t0, tap_n, pf_.hist};
            std::memcpy(fd, vals, sizeof(vals));
            rt_.session().write_dram(c, 0u, pf_.desc, fd, sizeof(fd));
        }
        (void)n_pass;
        // Phase 2B: prime slot 0 with layer 0's cold experts before launching FORWARD_PF
        if (!arenas_.empty()) {
            for (size_t c = 0; c < NC; ++c) {
                rt_.session().write_root_l1_u32(c, TT_DS41_L1_PF_COLD_DONE_ADDR, 0u);
                rt_.session().write_root_l1_u32(c, TT_DS41_L1_PF_COLD_RDY_ADDR, 0u);
            }
            fill_cold_slot(0u, 0u);
            for (size_t c = 0; c < NC; ++c) {
                rt_.session().write_root_l1_u32(c, TT_DS41_L1_PF_COLD_RDY_ADDR, cold_tag_base | 0u);
            }
        }
        // TT_DS41_OP_FORWARD_PF
        BmCmd cmd{};
        cmd.seq = seq_;
        cmd.op = TT_DS41_OP_FORWARD_PF;
        cmd.rows = 1u;
        cmd.flags = (prof_on_ ? TT_DS41_CMD_PROF : 0u) | ((slot & TT_DS41_CMD_SLOT_MASK) << TT_DS41_CMD_SLOT_SHIFT);
        cmd.arg0 = gdesc_;
        cmd.arg1 = pf_.desc;
        for (size_t c = 0; c < NC; ++c)
            rt_.session().write_root_l1(c, TT_BM_L1_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u, sizeof(cmd) - 4u);
        for (size_t c = 0; c < NC; ++c) rt_.session().write_root_l1_u32(c, TT_BM_L1_CMD_ADDR, cmd.seq);
        const auto tc = std::chrono::steady_clock::now();
        auto last_tick = tc;
        uint32_t next_fill = 1u;
        const uint32_t nl = n_layers();
        for (;;) {
            if (!arenas_.empty() && next_fill < nl) {
                bool can_fill = (next_fill == 1u);
                if (!can_fill) {
                    can_fill = true;
                    for (size_t c = 0; c < NC; ++c) {
                        const uint32_t v = rt_.session().read_root_l1_u32(c, TT_DS41_L1_PF_COLD_DONE_ADDR);
                        if ((v & 0xFFFFFF00u) != cold_tag_base || (v & 0xFFu) < next_fill - 2u) {
                            can_fill = false;
                            break;
                        }
                    }
                }
                if (can_fill) {
                    fill_cold_slot(next_fill, next_fill & 1u);
                    for (size_t c = 0; c < NC; ++c) {
                        rt_.session().write_root_l1_u32(c, TT_DS41_L1_PF_COLD_RDY_ADDR, cold_tag_base | next_fill);
                    }
                    ++next_fill;
                }
            }
            bool done = true;
            for (size_t c = 0; c < NC; ++c) done = done && rt_.session().read_root_l1_u32(c, TT_BM_L1_STATUS_ADDR) == cmd.seq;
            if (done) break;
            if (tick && std::chrono::duration<double>(std::chrono::steady_clock::now() - last_tick).count() >= 1.0) {
                last_tick = std::chrono::steady_clock::now();
                tick();
            }
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - tc).count() > 900.0 + 0.01 * double(p0)) {
                for (size_t c = 0; c < NC; ++c) {                        // the phase markers (ds41_pf_mark) of every chip
                    std::vector<uint32_t> mk(4u * 113u);
                    rt_.session().read_root_l1(c, TT_DS41_L1_ATT_HEADS_DBG_ADDR, mk.data(), mk.size() * 4u);
                    std::map<uint32_t, uint32_t> marks;
                    for (uint32_t hh = 0; hh < 112u; ++hh) ++marks[mk[4u * (hh + 1u)]];
                    std::fprintf(stderr, "[ds41] FORWARD_PF timeout, chip %zu: root 0x%05x; helpers:", c, mk[0]);
                    for (const auto &kv : marks) std::fprintf(stderr, " 0x%05x x%u", kv.first, kv.second);
                    std::fprintf(stderr, "\n");
                }
                throw std::runtime_error("ds41: FORWARD_PF timed out");
            }
        }
        if (prof_on_) prof_collect(prof_.pf, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count(), true);
        if (dump_t >= 0 && dump) {
            dump->assign(size_t(n_layers()) * TT_DS41_HC * D, 0.0f);
            rt_.session().read_dram(0u, 0u, pf_.dump, dump->data(), dump->size() * 4u);
        }
        if (tap_n > 0u) {
            dspark_seed(p0 + tap_t0, tap_n, dspark_.pf_tap, nullptr, slot);
            last_pf_tap_p0_ = p0 + tap_t0;
            last_pf_tap_n_ = tap_n;
        }
        // Phase S3-C: Prefill-warmed expert cache (only when adaptive cache enabled so adapt_every=0 stays 100% static bit-exact!)
        if (opt_.adapt_every > 0u && opt_.lane && pf_.hist != 0u && n >= 64u) {
            uint32_t max_pw = 160u;
            if (const char *epw = std::getenv("TT_DS41_PREFILL_WARM")) max_pw = uint32_t(std::max(0, std::atoi(epw)));
            if (max_pw > 0u) {
                std::vector<uint32_t> hcnt(size_t(n_layers()) * TT_DS41_EXPERTS, 0u);
                rt_.session().read_dram(0u, 0u, pf_.hist, hcnt.data(), hcnt.size() * 4u);
                warm_from_prefill(hcnt, max_pw);
            }
        }
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    uint32_t last_pf_tap_p0() const { return last_pf_tap_p0_; }
    uint32_t last_pf_tap_n() const { return last_pf_tap_n_; }

    uint32_t n_layers() const { return opt_.n_layers ? opt_.n_layers : TT_DS41_LAYERS; }

  private:
    // ------------------------------------------------------------------------------------------------ the pack
    void open_pack() {
        DIR *d = opendir(opt_.pack_dir.c_str());
        if (!d) throw std::runtime_error("ds41: cannot open " + opt_.pack_dir);
        std::vector<std::string> names;
        while (dirent *e = readdir(d)) {
            const std::string n = e->d_name;
            if (n.size() > 5 && n.substr(n.size() - 5) == ".gguf") names.push_back(n);
        }
        closedir(d);
        std::sort(names.begin(), names.end());
        pack_files_.clear();
        for (const auto &n : names) {
            std::string nl = n;
            for (char &ch : nl) ch = char(std::tolower(static_cast<unsigned char>(ch)));
            if (nl.find("dspark") != std::string::npos || nl.find("mmproj") != std::string::npos) continue;
            const std::string full = opt_.pack_dir + "/" + n;
            std::error_code ec;
            pack_files_.emplace_back(n, uint64_t(std::filesystem::file_size(full, ec)));
            auto f = std::make_unique<GgufFile>(full.c_str());
            const bool has_arch = f->find("general.architecture") != nullptr;
            const bool is_ds41 = has_arch && f->string("general.architecture") == "deepseek41";
            if (nl.find("engram") != std::string::npos || (!has_arch && f->tensor("per_layer_token_embd.weight") != nullptr)) {
                engram_ = std::move(f);
            } else {
                if (is_ds41) meta_ = f.get();
                shards_.push_back(std::move(f));
            }
        }
        if (!meta_) throw std::runtime_error("ds41: the pack's shard 1 (general.architecture == deepseek41) is missing");
    }

    const GgufTensor *find_engram_tensor(const std::string &name) const {
        if (engram_) {
            if (const GgufTensor *t = engram_->tensor(name)) return t;
        }
        for (const auto &f : shards_) {
            if (const GgufTensor *t = f->tensor(name)) return t;
        }
        return nullptr;
    }

    const GgufTensor &pack_tensor(const std::string &name) const {
        for (const auto &f : shards_) {
            if (const GgufTensor *t = f->tensor(name)) return *t;
        }
        throw std::runtime_error("ds41: " + name + " not in the pack");
    }

    template<typename T>
    std::vector<T> meta_array(const std::string &key) const {
        const GgufValue *v = meta_->find(key);
        if (!v || v->type != GgufType::array) throw std::runtime_error("ds41: metadata " + key + " missing");
        std::vector<T> out(v->count);
        for (uint64_t i = 0; i < v->count; ++i) {
            if (v->element_type == GgufType::i32) {
                int32_t x;
                std::memcpy(&x, v->data + i * 4, 4);
                out[i] = T(x);
            } else if (v->element_type == GgufType::f32) {
                float x;
                std::memcpy(&x, v->data + i * 4, 4);
                out[i] = T(x);
            } else if (v->element_type == GgufType::u32) {
                uint32_t x;
                std::memcpy(&x, v->data + i * 4, 4);
                out[i] = T(x);
            } else if (v->element_type == GgufType::i64) {
                int64_t x;
                std::memcpy(&x, v->data + i * 8, 8);
                out[i] = T(x);
            } else if (v->element_type == GgufType::u64) {
                uint64_t x;
                std::memcpy(&x, v->data + i * 8, 8);
                out[i] = T(x);
            } else {
                throw std::runtime_error("ds41: metadata " + key + " element type");
            }
        }
        return out;
    }

    template<typename T>
    std::vector<T> meta_array_any(const std::string &k1, const std::string &k2) const {
        return meta_->find(k1) ? meta_array<T>(k1) : meta_array<T>(k2);
    }

    uint64_t meta_int_any(const std::string &k1, const std::string &k2) const {
        return meta_->find(k1) ? meta_->integer(k1) : meta_->integer(k2);
    }

    void read_meta() {
        const std::string A = "deepseek41.";
        ratios_ = meta_array<int32_t>(A + "attention.compress_ratios");
        kv_src_ = meta_array_any<int32_t>(A + "kv_source_layer_ids", A + "attention.kv_source_layers");
        ix_src_ = meta_array_any<int32_t>(A + "index_source_layer_ids", A + "attention.indexer.source_layers");
        clamp_ = meta_array<float>(A + "swiglu_clamp_exp");
        cand_src_ = int32_t(meta_int_any(A + "attention.candidate_source_layer_id", A + "attention.indexer.candidate_source_layer"));
        if (meta_int_any(A + "attention.candidate_topk_blocks", A + "attention.indexer.candidate_top_k_blocks") != TT_DS41_CAND_BLOCKS ||
            meta_int_any(A + "attention.candidate_block_size", A + "attention.indexer.candidate_block_size") != TT_DS41_CAND_BLOCK) {
            throw std::runtime_error("ds41: the pack's candidate blocks differ from the firmware's (2,048 blocks of 8)");
        }
        clamp_sh_ = meta_array<float>(A + "swiglu_clamp_shexp");
        const auto el = meta_array_any<int32_t>(A + "engram.layer_ids", A + "ple.layers");
        engram_layers_[0] = uint32_t(el.at(0));
        engram_layers_[1] = uint32_t(el.at(1));
        eps_ = float(meta_->number(A + "attention.layer_norm_rms_epsilon"));
        hc_eps_ = float(meta_->number(A + "hyper_connection.epsilon"));
        hc_iters_ = uint32_t(meta_->integer(A + "hyper_connection.sinkhorn_iterations"));
        theta_ = meta_->number(A + "rope.freq_base");
        cmp_theta_ = meta_->number(A + "attention.compress_rope_freq_base");
        factor_ = meta_->number(A + "rope.scaling.factor");
        beta_fast_ = meta_->number(A + "rope.scaling.yarn_beta_fast");
        beta_slow_ = meta_->number(A + "rope.scaling.yarn_beta_slow");
        orig_ctx_ = double(meta_->integer(A + "rope.scaling.original_context_length"));
        ngram_ = uint32_t(meta_int_any(A + "engram_max_ngram_size", A + "ple.ngram_size"));
        eheads_ = uint32_t(meta_int_any(A + "engram_n_heads", A + "ple.heads_per_ngram"));
        pad_id_ = uint32_t(meta_int_any(A + "engram_pad_token_id", A + "engram.pad_token_id"));
        eos_ = meta_->find("tokenizer.ggml.eos_token_id") ? uint32_t(meta_->integer("tokenizer.ggml.eos_token_id")) : 1u;
        if (meta_->integer(A + "embedding_length") != TT_DS41_DIM || meta_->integer(A + "expert_count") != TT_DS41_EXPERTS ||
            meta_->integer(A + "expert_used_count") != TT_DS41_TOP_K || eheads_ * (ngram_ - 1u) != TT_DS41_ENGRAM_ROWS) {
            throw std::runtime_error("ds41: the pack's geometry is not the firmware's");
        }
    }

    bool in(const std::vector<int32_t> &v, uint32_t l) const {
        return std::find(v.begin(), v.end(), int32_t(l)) != v.end();
    }

    // ------------------------------------------------------------------------------------------------ uploads
    const TtqRecord &rec(const std::string &name) const { return ttq_->require(name); }
    const uint8_t *bytes(const TtqRecord &r) const { return reinterpret_cast<const uint8_t *>(ttq_->data(r)); }

    // n strips of raw_sb bytes (contiguous at src) to chip c: strip s on channel s & 7 at base + (s >> 3) * sb.
    void put_strips(size_t c, uint32_t base, const uint8_t *src, uint32_t n, uint32_t raw_sb, uint32_t sb) {
        const uint32_t per_ch = (n + 7u) / 8u;
        std::vector<uint8_t> buf(size_t(per_ch) * sb);
        for (uint32_t ch = 0; ch < 8u; ++ch) {
            std::fill(buf.begin(), buf.end(), 0u);
            uint32_t q = 0;
            for (; q < per_ch && q * 8u + ch < n; ++q) {
                std::memcpy(buf.data() + size_t(q) * sb, src + size_t(q * 8u + ch) * raw_sb, raw_sb);
            }
            if (q) rt_.session().write_dram(c, ch, base, buf.data(), size_t(q) * sb);
        }
    }

    uint32_t alloc_strips(uint32_t n, uint32_t sb) { return rt_.alloc_dram_all_ch(((n + 7u) / 8u) * sb); }

    // A BFP strip matrix (format 3 / 8): chip c's strips [first_c, first_c + n) of record r with K columns.
    uint32_t load_bfp(const TtqRecord &r, uint32_t k, uint32_t per_chip, bool split, uint32_t bytes_per_col) {
        const uint32_t raw = k * bytes_per_col, sb = q38bm_rt::align64(raw);
        const uint32_t base = alloc_strips(per_chip, sb);
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
            put_strips(c, base, bytes(r) + size_t(split ? c * per_chip : 0u) * raw, per_chip, raw, sb);
        }
        ttq_->drop_record_cache(r);
        return base;
    }

    // BF16 rows (format 1, [rows][k]) as tensix strips: chip c's rows [first_c, first_c + 16 n).
    std::vector<uint8_t> bf16_strips(const TtqRecord &r, uint32_t k, uint32_t first_row, uint32_t n) {
        std::vector<uint8_t> out(size_t(n) * k * 32u);
        const auto *rows = reinterpret_cast<const uint16_t *>(bytes(r));
        for (uint32_t s = 0; s < n; ++s) {
            pack_bf16_tensix_rows(rows + (size_t(first_row) + size_t(s) * 16u) * k, k, out.data() + size_t(s) * k * 32u);
        }
        return out;
    }

    uint32_t put_ch0(const void *src, uint32_t n_bytes) {
        const uint32_t a = rt_.alloc_dram_ch0(std::max<uint32_t>(n_bytes, 64u));
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) rt_.session().write_dram(c, 0u, a, src, n_bytes);
        return a;
    }

    std::vector<float> f32(const std::string &name) const {
        const TtqRecord &r = rec(name);
        std::vector<float> v(r.size / 4u);
        std::memcpy(v.data(), bytes(r), r.size);
        return v;
    }

    // Phase 2B: precompute only the 32 FP32 inverse frequencies for plain & YaRN RoPE; rows are generated on host per decode step
    // (768 B) and per prefill chunk (1.0 MB), eliminating up to 537 MB/chip of DRAM tables at 1M context while staying 100% bit-exact.
    void init_rope_freqs() {
        constexpr uint32_t R = TT_DS41_ROPE_DIM;
        for (uint32_t yarn = 0u; yarn < 2u; ++yarn) {
            const double base = yarn ? cmp_theta_ : theta_;
            float *fr = yarn ? rope_fr_yarn_ : rope_fr_plain_;
            for (uint32_t i = 0; i < R / 2u; ++i) fr[i] = float(1.0 / std::pow(base, double(2u * i) / double(R)));
            if (yarn) {
                auto corr = [&](double rot) { return double(R) * std::log(orig_ctx_ / (rot * 2.0 * M_PI)) / (2.0 * std::log(base)); };
                const double low = std::max(std::floor(corr(beta_fast_)), 0.0), high = std::min(std::ceil(corr(beta_slow_)), double(R - 1u));
                for (uint32_t i = 0; i < R / 2u; ++i) {
                    const float ramp = float(std::clamp((double(i) - low) / std::max(high - low, 1e-3), 0.0, 1.0));
                    const float smooth = 1.0f - ramp;
                    fr[i] = fr[i] / float(factor_) * (1.0f - smooth) + fr[i] * smooth;
                }
            }
        }
    }

    void fill_rope_row(uint32_t pos, bool yarn, float *out) const {
        constexpr uint32_t R = TT_DS41_ROPE_DIM;
        const float *fr = yarn ? rope_fr_yarn_ : rope_fr_plain_;
        for (uint32_t i = 0u; i < R / 2u; ++i) {
            const float ang = float(pos) * fr[i];
            out[2u * i] = float(std::cos(double(ang)));
            out[2u * i + 1u] = float(std::sin(double(ang)));
        }
    }

    void load() {
        constexpr uint32_t D = TT_DS41_DIM, NC = TT_DS41_CHIPS;
        const uint32_t L = opt_.n_layers;
        init_rope_freqs();
        std::vector<Ds41LayerDesc> ld(L);
        std::vector<uint32_t> ckv(L, 0u), ik(L, 0u);
        uint32_t cmp_src = 0xFFFFFFFFu;
        // Phase 2B: index scores & sorted u32[2048] candidate blocks (8 KB fixed; pf_cand_scr_ eliminated via L1 running top-2048).
        {
            if (opt_.max_ctx > TT_DS41_MAX_CMP_ROWS) {
                throw std::runtime_error("ds41: max_ctx " + std::to_string(opt_.max_ctx) + " above 1M bound");
            }
            const uint32_t q_rows = std::max<uint32_t>(opt_.max_ctx / TT_DS41_CHIPS + 256u, 4096u);
            const uint32_t q_blocks = q_rows / TT_DS41_CAND_BLOCK + 16u;
            auto ch_bytes = [](uint32_t values) { return ((values + 16u * 64u - 1u) / (16u * 64u)) * 512u; };
            score_ch_bytes_ = ch_bytes(q_rows);
            score_dram_ = rt_.alloc_dram_all_ch(score_ch_bytes_);
            cand_sh_ = ch_bytes(q_blocks);
            cand_dram_ = rt_.alloc_dram_all_ch(TT_DS41_CHIPS * cand_sh_);
            cmask_dram_ = rt_.alloc_dram_ch0(TT_DS41_CAND_BLOCKS * 4u);    // 8 KB fixed: sorted u32[2048] block IDs
            pf_cand_q_ = 0u;
            pf_cand_scr_ = 0u;
            if (opt_.cold_arena) {                                         // prefill candidate blocks: 8 KB/query = 16 MB fixed to 1M+
                pf_cmask_dram_ = rt_.alloc_dram_all_ch(TT_DS41_CHIPS * (((kPfChunk + 7u) / 8u + 3u) / 4u) * 8192u);
            }
        }
        // Phase 2B + D4b: dynamic resident expert trimming so ANY max_ctx up to 1M and users 1..4 fit within 31.0 GiB/chip.
        const uint32_t U = opt_.users;
        const uint32_t rows_r1 = opt_.max_ctx + 8u, rows_r2 = opt_.max_ctx / 2u + 8u;
        const uint32_t slot_ckv_r1 = ((rows_r1 + 7u) / 8u) * 1024u, slot_ckv_r2 = ((rows_r2 + 7u) / 8u) * 1024u;
        const uint32_t slot_ik_r1 = ((rows_r1 + 7u) / 8u) * 256u, slot_ik_r2 = ((rows_r2 + 7u) / 8u) * 256u;
        constexpr uint32_t slot_ring_stride = 16u * 1024u, slot_state_stride = TT_DS41_CMP_STATE_BYTES;
        std::vector<uint32_t> plan_res(L, 0u), use_res(L, 0u);
        uint32_t total_plan_res = 0u;
        uint64_t kv_bytes_chip = uint64_t(U - 1u) * uint64_t(L) * (uint64_t(slot_ring_stride) * 8ull);
        for (uint32_t l = 0u; l < L; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            plan_res[l] = uint32_t(rec(b + "ffn_exps.ids").size / 8u);
            use_res[l] = plan_res[l];
            total_plan_res += plan_res[l];
            const uint32_t ratio = uint32_t(ratios_.at(l));
            if (ratio && in(kv_src_, l)) {
                const uint32_t rows = opt_.max_ctx / ratio + 8u;
                kv_bytes_chip += uint64_t(U) * uint64_t((rows + 7u) / 8u) * (1024ull + 256ull) * 8ull;
            }
        }
        // Phase S2: 2-tier resident budget (Hot BFP4 + Warm SFPU-IQ) within 31.0 GiB/chip.
        // Controlled via env: TT_DS41_WARM_TIER=0 disables Warm tier (baseline BFP4), TT_DS41_HOT_EXPERTS=N sets Hot BFP4 count (default 1800).
        bool warm_tier = true;
        if (const char *ew = std::getenv("TT_DS41_WARM_TIER")) warm_tier = (std::atoi(ew) != 0);
        uint32_t hot_target = 1000u;
        if (const char *eh = std::getenv("TT_DS41_HOT_EXPERTS")) hot_target = uint32_t(std::max(0, std::atoi(eh)));

        auto native_iq = [](uint32_t ty) { return ty == 16u || ty == 17u || ty == 29u; };
        std::vector<uint32_t> lay_gt(L, 0u), lay_ut(L, 0u), lay_dt(L, 0u);
        std::vector<bool> lay_warm_ok(L, false);
        std::vector<double> lay_warm_mb(L, 4.7461);
        for (uint32_t l = 0u; l < L; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            lay_gt[l] = pack_tensor(b + "ffn_gate_exps.weight").type;
            lay_ut[l] = pack_tensor(b + "ffn_up_exps.weight").type;
            lay_dt[l] = pack_tensor(b + "ffn_down_exps.weight").type;
            lay_warm_ok[l] = warm_tier && (lay_gt[l] == lay_ut[l]) && native_iq(lay_gt[l]) && native_iq(lay_dt[l]);
            if (lay_warm_ok[l]) {
                const uint32_t wgu = ds41_siq_strip_bytes(lay_gt[l], D);
                const uint32_t wdn = ds41_siq_strip_bytes(lay_dt[l], TT_DS41_MOE_INTER);
                lay_warm_mb[l] = double(9ull * wgu + 10ull * wdn) * 8.0 / (1024.0 * 1024.0);
            }
        }
        bool any_warm_ok = false;
        for (uint32_t l = 0u; l < L; ++l) any_warm_ok |= lay_warm_ok[l];

        // Load profile-2.00.bin (43 x 384 u32 counts) for optimal per-MB Warm expert ranking if available
        std::vector<std::vector<double>> prof_score(L, std::vector<double>(TT_DS41_EXPERTS, 0.0));
        bool have_prof = false;
        {
            std::vector<std::string> prof_cands;
            if (const char *ep = std::getenv("TT_DS41_PROFILE")) prof_cands.push_back(ep);
            prof_cands.push_back("data/dsv41/profile-2.00.bin");
            prof_cands.push_back("/home/ttuser/experiments/strata/tt-strata/data/dsv41/profile-2.00.bin");
            for (const auto &pp : prof_cands) {
                if (FILE *fp = std::fopen(pp.c_str(), "rb")) {
                    std::vector<uint32_t> buf(size_t(L) * TT_DS41_EXPERTS, 0u);
                    if (std::fread(buf.data(), 4u, buf.size(), fp) == buf.size()) {
                        for (uint32_t l = 0u; l < L; ++l)
                            for (uint32_t e = 0u; e < TT_DS41_EXPERTS; ++e)
                                prof_score[l][e] = double(buf[size_t(l) * TT_DS41_EXPERTS + e]) + 1.0;
                        have_prof = true;
                    }
                    std::fclose(fp);
                    if (have_prof) break;
                }
            }
            if (!have_prof) {
                for (uint32_t l = 0u; l < L; ++l) {
                    const std::string b = "blk." + std::to_string(l) + ".";
                    const auto bias = f32(b + "exp_probs_b.bias");
                    for (uint32_t e = 0u; e < TT_DS41_EXPERTS; ++e) prof_score[l][e] = double(bias[e]) + 100.0;
                    const TtqRecord &ids = rec(b + "ffn_exps.ids");
                    const auto *idp = reinterpret_cast<const int64_t *>(bytes(ids));
                    for (uint32_t q = 0u; q < plan_res[l]; ++q) prof_score[l][size_t(idp[q])] += 10000.0 - double(q);
                }
            }
        }

        std::vector<std::vector<uint32_t>> warm_ids(L);
        {
            const uint32_t kv_mb = uint32_t((kv_bytes_chip + (1ull << 20) - 1ull) >> 20);
            const uint32_t fixed_mb = 2320u;                               // attn + mHC + shared + router + Engram + head + misc
            const uint32_t pf_mb = opt_.cold_arena ? 680u : 20u;           // prefill scratch + 16 MB pf_cmask + 1 MB chunk RoPE
            const uint32_t dump_mb = opt_.dump ? 16u : 0u;
            const uint32_t dspark_mb = opt_.dspark_path.empty() ? 0u : 2060u; // S1-4: DSpark dense + markov_w2 BFP8 + 128/128 GDDR6 experts (0 PCIe pulls!)
            const uint32_t reserve_mb = 100u;                              // headroom below 31,744 MiB (31.0 GiB) ceiling
            const uint32_t non_exp_mb = fixed_mb + kv_mb + pf_mb + dump_mb + dspark_mb + reserve_mb;
            const uint32_t exp_budget_mb = (31744u > non_exp_mb) ? (31744u - non_exp_mb) : 0u;
            // 1 Hot BFP4 expert = (9 * align64(5120*9) + 10 * align64(2304*9)) * 8 = 4,976,640 B = 4.74609375 MiB/chip
            const uint32_t max_bfp4 = uint32_t(double(exp_budget_mb) / 4.7461);
            if (!any_warm_ok) {
                if (total_plan_res > max_bfp4) {
                    uint32_t kept = 0u;
                    for (uint32_t l = 0u; l < L; ++l) {
                        use_res[l] = uint32_t((uint64_t(plan_res[l]) * uint64_t(max_bfp4)) / uint64_t(total_plan_res));
                        if (plan_res[l] > 0u && use_res[l] == 0u) use_res[l] = 1u;
                        kept += use_res[l];
                    }
                    std::fprintf(stderr, "[ds41] max_ctx %u x %u users: KV ~%u MB -> keeping %u / %u resident experts (trimmed experts run on cold path)\n",
                                 opt_.max_ctx, U, kv_mb, kept, total_plan_res);
                }
            } else {
                // Phase S2 2-tier split: allocate H Hot BFP4 experts (from .ttq plan_res), then greedily pack W Warm SFPU-IQ experts by score/MB!
                const uint32_t hot_cap = std::min(hot_target, std::min(total_plan_res, max_bfp4));
                uint32_t tot_hot = 0u;
                std::vector<std::vector<uint8_t>> is_hot(L, std::vector<uint8_t>(TT_DS41_EXPERTS, 0u));
                for (uint32_t l = 0u; l < L; ++l) {
                    use_res[l] = (hot_cap == 0u || total_plan_res == 0u)
                                     ? 0u
                                     : std::min(plan_res[l], uint32_t((uint64_t(plan_res[l]) * uint64_t(hot_cap)) / uint64_t(total_plan_res)));
                    tot_hot += use_res[l];
                    const TtqRecord &ids = rec("blk." + std::to_string(l) + ".ffn_exps.ids");
                    const auto *idp = reinterpret_cast<const int64_t *>(bytes(ids));
                    for (uint32_t q = 0u; q < use_res[l]; ++q) is_hot[l][size_t(idp[q])] = 1u;
                }
                double rem_mb = double(exp_budget_mb) - double(tot_hot) * 4.74609375;
                struct WarmCand { double ratio; uint32_t l, e; double mb; };
                std::vector<WarmCand> wc;
                wc.reserve(size_t(L) * TT_DS41_EXPERTS);
                for (uint32_t l = 0u; l < L; ++l) {
                    if (!lay_warm_ok[l]) continue;
                    for (uint32_t e = 0u; e < TT_DS41_EXPERTS; ++e) {
                        if (!is_hot[l][e]) wc.push_back({prof_score[l][e] / lay_warm_mb[l], l, e, lay_warm_mb[l]});
                    }
                }
                std::sort(wc.begin(), wc.end(), [](const WarmCand &a, const WarmCand &b) {
                    if (a.ratio != b.ratio) return a.ratio > b.ratio;
                    return (a.l != b.l) ? (a.l < b.l) : (a.e < b.e);
                });
                uint32_t tot_warm = 0u;
                for (const auto &c : wc) {
                    if (c.mb <= rem_mb) {
                        warm_ids[c.l].push_back(c.e);
                        rem_mb -= c.mb;
                        ++tot_warm;
                    }
                }
                std::fprintf(stderr,
                             "[ds41] Phase S2 2-tier (max_ctx %u x %u, KV ~%u MB, budget %u MB, prof=%s): %u Hot BFP4 + %u Warm SFPU-IQ = %u / %u resident (%.1f MB free)\n",
                             opt_.max_ctx, U, kv_mb, exp_budget_mb, have_prof ? "profile-2.00" : "bias",
                             tot_hot, tot_warm, tot_hot + tot_warm, L * TT_DS41_EXPERTS, rem_mb);
            }
        }
        // Build ggml IQ tables once for Warm SFPU-IQ packing (load + dynamic swaps)
        iq_raw_tab_.assign(23680u, 0u);
        ds41_iq_tables_blob(iq_raw_tab_.data());
        iq_tables_ = Ds41IqTables{
            reinterpret_cast<const uint32_t *>(iq_raw_tab_.data()),
            reinterpret_cast<const uint32_t *>(iq_raw_tab_.data() + 2048u),
            reinterpret_cast<const uint32_t *>(iq_raw_tab_.data() + 6144u),
            iq_raw_tab_.data() + 23552u,
            reinterpret_cast<const uint32_t *>(iq_raw_tab_.data() + 22528u),
        };
        slots_.assign(L, std::vector<uint16_t>(TT_DS41_EXPERTS, uint16_t(TT_DS41_SLOT_MISS)));
        for (uint32_t l = 0; l < L; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            const uint32_t ratio = uint32_t(ratios_.at(l));
            const bool kv_s = ratio && in(kv_src_, l), ix_s = ratio && in(ix_src_, l);
            // attention strips
            std::vector<uint8_t> wa;
            const TtqRecord &qa = rec(b + "attn_q_a.weight"), &kvw = rec(b + "attn_kv.weight");
            const uint32_t sbA = q38bm_rt::align64(D * 17u), dA = alloc_strips(28u, sbA);
            for (size_t c = 0; c < NC; ++c) {
                wa.assign(bytes(qa) + size_t(c) * 20u * D * 17u, bytes(qa) + size_t(c + 1u) * 20u * D * 17u);
                wa.insert(wa.end(), bytes(kvw) + size_t(c) * 8u * D * 17u, bytes(kvw) + size_t(c + 1u) * 8u * D * 17u);
                put_strips(c, dA, wa.data(), 28u, D * 17u, sbA);
            }
            const uint32_t dB = load_bfp(rec(b + "attn_q_b.weight"), TT_DS41_Q_LORA, 512u, true, 17u);
            const uint32_t dC = load_bfp(rec(b + "attn_output_a.weight"), 4096u, 128u, true, 17u);
            const uint32_t dD = load_bfp(rec(b + "attn_output_b.weight"), 8192u, 80u, true, 17u);
            uint32_t dCmp = 0, dIxp = 0, dIxq = 0, dIxk = 0, dState = 0;
            const uint32_t sb16 = q38bm_rt::align64(D * 32u), sbIxq = q38bm_rt::align64(TT_DS41_Q_LORA * 32u);
            if (kv_s) {
                dCmp = alloc_strips(16u, sb16);
                for (size_t c = 0; c < NC; ++c) {
                    auto s = bf16_strips(rec(b + "attn_compressor_kv.weight"), D, uint32_t(c) * 128u, 8u);
                    if (ratio == 2u) {
                        const auto g = bf16_strips(rec(b + "attn_compressor_gate.weight"), D, uint32_t(c) * 128u, 8u);
                        s.insert(s.end(), g.begin(), g.end());
                    }
                    put_strips(c, dCmp, s.data(), ratio == 2u ? 16u : 8u, D * 32u, sb16);
                }
                ckv[l] = rt_.alloc_dram_all_ch(U * (ratio == 2u ? slot_ckv_r2 : slot_ckv_r1));
                ik[l] = rt_.alloc_dram_all_ch(U * (ratio == 2u ? slot_ik_r2 : slot_ik_r1)); // Phase 2B: BF16 index keys (256 B/row)
                dState = rt_.alloc_dram_ch0(U * slot_state_stride);
                if (ix_s) {
                    const TtqRecord &r = rec(b + "indexer.attn_k.weight");
                    dIxk = put_ch0(bytes(r), uint32_t(r.size));
                }
                cmp_src = l;
            }
            if (ix_s) {
                dIxp = alloc_strips(2u, sb16);
                const auto p = bf16_strips(rec(b + "indexer.proj.weight"), D, 0u, 2u);
                put_strips(0u, dIxp, p.data(), 2u, D * 32u, sb16);
                dIxq = alloc_strips(64u, sbIxq);
                for (size_t c = 0; c < NC; ++c) {
                    const auto q = bf16_strips(rec(b + "indexer.attn_q_b.weight"), TT_DS41_Q_LORA, uint32_t(c) * 1024u, 64u);
                    put_strips(c, dIxq, q.data(), 64u, TT_DS41_Q_LORA * 32u, sbIxq);
                }
            }
            const uint32_t dRing = rt_.alloc_dram_all_ch(U * slot_ring_stride);
            ring_dram_[l] = dRing;
            ckv_dram_[l] = kv_s ? ckv[l] : 0u;
            ik_dram_[l] = (kv_s && ix_s) ? ik[l] : 0u;
            state_dram_[l] = (kv_s && ratio == 2u) ? dState : 0u;
            // the misc block (each chip its own: ix_proj's strips are chip 0's)
            const uint32_t src_l = ratio ? cmp_src : l;
            const uint32_t key_l = kv_s ? l : (ix_s ? last_kv_with_keys_ : 0u);
            if (ratio && (uint32_t(ratios_.at(src_l)) != ratio || (key_l && uint32_t(ratios_.at(key_l)) != ratio))) {
                throw std::runtime_error("ds41: shared KV/index source layer ratio mismatch");
            }
            if (kv_s && ix_s) last_kv_with_keys_ = l;
            const uint32_t misc_d = rt_.alloc_dram_ch0(16384u);
            for (size_t c = 0; c < NC; ++c) {
                std::vector<uint32_t> misc(4096u, 0u);
                Ds41AttnDesc ad{};
                ad.wa_dram = dA; ad.wa_sb = sbA; ad.wqb_dram = dB; ad.wqb_sb = q38bm_rt::align64(TT_DS41_Q_LORA * 17u);
                ad.woa_dram = dC; ad.woa_sb = q38bm_rt::align64(4096u * 17u); ad.wob_dram = dD; ad.wob_sb = q38bm_rt::align64(8192u * 17u);
                ad.ring_dram = dRing; ad.pos = 0u;
                ad.flags = (ratio ? TT_DS41_ATT_COMPRESSED : 0u) | (kv_s ? TT_DS41_ATT_KV_SOURCE : 0u) | (ix_s ? TT_DS41_ATT_INDEX_SOURCE : 0u) |
                           ((ix_s && int32_t(l) == cand_src_) ? TT_DS41_ATT_CAND_SOURCE : 0u) |
                           ((ix_s && cand_src_ >= 0 && int32_t(l) > cand_src_) ? TT_DS41_ATT_CAND_FILTER : 0u);
                ad.score_dram = score_dram_; ad.cand_dram = cand_dram_; ad.cand_sh = cand_sh_; ad.cmask_dram = cmask_dram_;
                ad.pf_cand_scr = pf_cand_scr_; ad.pf_cand_q = pf_cand_q_; ad.pf_cmask_dram = pf_cmask_dram_;
                ad.ratio = ratio;
                ad.cmp_dram = dCmp; ad.cmp_sb = sb16; ad.cmp_n = ratio == 2u ? 16u : 8u;
                ad.ixp_dram = dIxp; ad.ixp_sb = sb16; ad.ixp_n = (c == 0u) ? 2u : 0u;
                ad.ixq_dram = dIxq; ad.ixq_sb = sbIxq; ad.ixk_dram = dIxk; ad.state_dram = dState;
                ad.ckv_dram = ratio ? ckv[src_l] : 0u;
                ad.ik_dram = ratio ? ik[key_l] : 0u;
                std::memcpy(misc.data(), &ad, sizeof(ad));
                auto put = [&](uint32_t off, const std::vector<float> &v) { std::memcpy(misc.data() + off, v.data(), v.size() * 4u); };
                put(TT_DS41_ATT_MISC_QN, f32(b + "attn_q_a_norm.weight"));
                put(TT_DS41_ATT_MISC_KVN, f32(b + "attn_kv_a_norm.weight"));
                if (kv_s) put(TT_DS41_ATT_MISC_CMPN, f32(b + "attn_compressor_norm.weight"));
                if (kv_s && ix_s) put(TT_DS41_ATT_MISC_IXKN, f32(b + "indexer.k_norm.weight"));
                put(TT_DS41_ATT_MISC_SINK, f32(b + "attn_sinks.weight"));
                rt_.session().write_dram(c, 0u, misc_d, misc.data(), 16384u);
            }
            ld[l].attn_misc_dram = misc_d;
            // mHC (Phase 1-C: each owner's [24][256] hc_fn padded to [32][256] and packed as 2 BF16 tensix strips = 16 KB)
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                const std::string hb = b + (sub ? "hc_ffn_" : "hc_attn_");
                const auto fn = f32(hb + "fn.weight");                       // [24][4 * 5120]
                constexpr uint32_t kK = TT_DS41_HC * TT_DS41_MHC_DIMS;       // 256
                std::vector<uint8_t> own(size_t(TT_DS41_MHC_OWNERS) * TT_DS41_MHC_FN_BYTES, 0u);
                std::vector<uint16_t> rows(32u * kK, 0u);
                for (uint32_t o = 0; o < TT_DS41_MHC_OWNERS; ++o) {
                    std::fill(rows.begin(), rows.end(), uint16_t(0));
                    for (uint32_t i = 0; i < TT_DS41_HC_MIX; ++i)
                        for (uint32_t j = 0; j < TT_DS41_HC; ++j)
                            for (uint32_t d = 0; d < TT_DS41_MHC_DIMS; ++d)
                                rows[i * kK + j * TT_DS41_MHC_DIMS + d] =
                                    q38_f32_to_bf16(fn[size_t(i) * TT_DS41_HC * D + j * D + o * TT_DS41_MHC_DIMS + d]);
                    uint8_t *dst = own.data() + size_t(o) * TT_DS41_MHC_FN_BYTES;
                    pack_bf16_tensix_rows(rows.data(), kK, dst);
                    pack_bf16_tensix_rows(rows.data() + 16u * kK, kK, dst + 8192u);
                }
                const uint32_t blk = TT_DS41_MHC_FN_BYTES;
                const uint32_t dFn = rt_.alloc_dram_all_ch(((TT_DS41_MHC_OWNERS + 7u) / 8u) * blk);
                for (size_t c = 0; c < NC; ++c) put_strips(c, dFn, own.data(), TT_DS41_MHC_OWNERS, blk, blk);
                std::vector<float> bs(32u, 0.0f);
                const auto base = f32(hb + "base.weight"), scale = f32(hb + "scale.weight");
                std::copy(base.begin(), base.end(), bs.begin());
                std::copy(scale.begin(), scale.end(), bs.begin() + TT_DS41_HC_MIX);
                const uint32_t dMhc = put_ch0(bs.data(), 128u);
                const auto norm = f32(b + (sub ? "ffn_norm.weight" : "attn_norm.weight"));
                const uint32_t dNorm = put_ch0(norm.data(), D * 4u);
                if (sub) { ld[l].fn_ffn_dram = dFn; ld[l].mhc_ffn_dram = dMhc; ld[l].ffn_norm_dram = dNorm; }
                else { ld[l].fn_attn_dram = dFn; ld[l].mhc_attn_dram = dMhc; ld[l].attn_norm_dram = dNorm; }
            }
            // MoE
            const uint32_t dR = alloc_strips(24u, sb16);
            const auto rs = bf16_strips(rec(b + "ffn_gate_inp.weight"), D, 0u, 24u);
            for (size_t c = 0; c < NC; ++c) put_strips(c, dR, rs.data(), 24u, D * 32u, sb16);
            const uint32_t sbSh = q38bm_rt::align64(D * 17u), dShGu = alloc_strips(72u, sbSh);
            const TtqRecord &sg = rec(b + "ffn_gate_shexp.weight"), &su = rec(b + "ffn_up_shexp.weight");
            for (size_t c = 0; c < NC; ++c) {
                std::vector<uint8_t> s(bytes(sg) + size_t(c) * 36u * D * 17u, bytes(sg) + size_t(c + 1u) * 36u * D * 17u);
                s.insert(s.end(), bytes(su) + size_t(c) * 36u * D * 17u, bytes(su) + size_t(c + 1u) * 36u * D * 17u);
                put_strips(c, dShGu, s.data(), 72u, D * 17u, sbSh);
            }
            const uint32_t dShDn = load_bfp(rec(b + "ffn_down_shexp.weight"), TT_DS41_MOE_INTER, 80u, true, 17u);
            const TtqRecord &ids = rec(b + "ffn_exps.ids");
            const uint32_t n_res = use_res[l];
            const auto *idp = reinterpret_cast<const int64_t *>(bytes(ids));
            for (uint32_t q = 0; q < n_res; ++q) slots_[l][size_t(idp[q])] = uint16_t(q);
            const uint32_t sbGu = q38bm_rt::align64(D * 9u), sbDn = q38bm_rt::align64(TT_DS41_MOE_INTER * 9u);
            const uint32_t dGu = n_res ? rt_.alloc_dram_all_ch(n_res * 9u * sbGu) : 0u;
            const uint32_t dDn = n_res ? rt_.alloc_dram_all_ch(n_res * 10u * sbDn) : 0u;
            const TtqRecord &eg = rec(b + "ffn_gate_exps.weight"), &eu = rec(b + "ffn_up_exps.weight"), &ed = rec(b + "ffn_down_exps.weight");
            if (n_res > 0u) {
                for (size_t c = 0; c < NC; ++c) {
                    for (uint32_t ch = 0; ch < 8u; ++ch) {                        // one write a channel: slot q's strips at (q * 9 + t / 8)
                        std::vector<uint8_t> bg(size_t(n_res) * 9u * sbGu, 0u), bd(size_t(n_res) * 10u * sbDn, 0u);
                        for (uint32_t q = 0; q < n_res; ++q) {
                            for (uint32_t t = ch; t < 72u; t += 8u) {
                                const TtqRecord &r = t < 36u ? eg : eu;
                                const size_t strip = size_t(q) * 144u + c * 36u + (t % 36u);
                                std::memcpy(bg.data() + (size_t(q) * 9u + t / 8u) * sbGu, bytes(r) + strip * D * 9u, D * 9u);
                            }
                            for (uint32_t s = ch; s < 80u; s += 8u) {
                                const size_t strip = size_t(q) * 320u + c * 80u + s;
                                std::memcpy(bd.data() + (size_t(q) * 10u + s / 8u) * sbDn, bytes(ed) + strip * TT_DS41_MOE_INTER * 9u,
                                            TT_DS41_MOE_INTER * 9u);
                            }
                        }
                        rt_.session().write_dram(c, ch, dGu, bg.data(), bg.size());
                        rt_.session().write_dram(c, ch, dDn, bd.data(), bd.size());
                    }
                }
            }
            // Drop this layer's ~2.9 GiB .ttq expert pages right away so the 81.6 GB cold GGUF shards stay hot in Linux page cache
            ttq_->drop_record_cache(eg);
            ttq_->drop_record_cache(eu);
            ttq_->drop_record_cache(ed);

            // the lane's expert rows in the pack (needed now for Warm SFPU-IQ packing!)
            lane_[l] = {&pack_tensor(b + "ffn_gate_exps.weight"), &pack_tensor(b + "ffn_up_exps.weight"),
                        &pack_tensor(b + "ffn_down_exps.weight")};

            // Phase S2: Pack & upload Warm SFPU-IQ slots in parallel on lane_pool_ directly from mmap'd GGUF shards!
            const uint32_t gt = lay_gt[l], dt = lay_dt[l];
            const uint32_t n_warm = uint32_t(warm_ids[l].size());
            Ds41WarmDesc wd{};
            if (n_warm > 0u) {
                const uint32_t wgu_sb = ds41_siq_strip_bytes(gt, D);
                const uint32_t wdn_sb = ds41_siq_strip_bytes(dt, TT_DS41_MOE_INTER);
                const uint32_t dWgu = rt_.alloc_dram_all_ch(n_warm * 9u * wgu_sb);
                const uint32_t dWdn = rt_.alloc_dram_all_ch(n_warm * 10u * wdn_sb);
                for (uint32_t w = 0u; w < n_warm; ++w) slots_[l][warm_ids[l][w]] = uint16_t(TT_DS41_SLOT_WARM | w);

                const size_t r13 = ds41_ggml_row_bytes(gt, D);
                const size_t r2 = ds41_ggml_row_bytes(dt, TT_DS41_MOE_INTER);
                std::vector<uint8_t> wbg(size_t(NC) * 8u * size_t(n_warm) * 9u * wgu_sb, 0u);
                std::vector<uint8_t> wbd(size_t(NC) * 8u * size_t(n_warm) * 10u * wdn_sb, 0u);
                struct WarmPackCtx {
                    const uint32_t *eids;
                    uint32_t n_warm, gt, dt, wgu_sb, wdn_sb;
                    const uint8_t *g_all, *u_all, *d_all;
                    size_t r13, r2;
                    const Ds41IqTables *tabs;
                    uint8_t *wbg, *wbd;
                } wp{warm_ids[l].data(), n_warm, gt, dt, wgu_sb, wdn_sb,
                     reinterpret_cast<const uint8_t *>(lane_[l].g->data),
                     reinterpret_cast<const uint8_t *>(lane_[l].u->data),
                     reinterpret_cast<const uint8_t *>(lane_[l].d->data),
                     r13, r2, &iq_tables_, wbg.data(), wbd.data()};
                ds41_lane_pool_run(lane_pool_, [](uint32_t tid, uint32_t nt, void *p) {
                    const auto &c = *static_cast<const WarmPackCtx *>(p);
                    constexpr uint32_t kI = TT_DS41_MOE_INTER, kD = TT_DS41_DIM;
                    const uint32_t w0 = (c.n_warm * tid) / nt, w1 = (c.n_warm * (tid + 1u)) / nt;
                    std::vector<uint8_t> scratch(16u * kD);
                    const uint8_t *rptr[16];
                    for (uint32_t w = w0; w < w1; ++w) {
                        const uint32_t e = c.eids[w];
                        const uint8_t *gb = c.g_all + size_t(e) * kI * c.r13;
                        const uint8_t *ub = c.u_all + size_t(e) * kI * c.r13;
                        const uint8_t *db = c.d_all + size_t(e) * kD * c.r2;
                        for (uint32_t chip = 0u; chip < NC; ++chip) {
                            for (uint32_t t = 0u; t < 72u; ++t) {
                                const bool is_up = t >= 36u;
                                const uint32_t ls = chip * 36u + (t % 36u);
                                const uint8_t *src = is_up ? ub : gb;
                                for (uint32_t r = 0u; r < 16u; ++r) rptr[r] = src + (size_t(ls) * 16u + r) * c.r13;
                                uint8_t *dst = c.wbg + (((size_t(chip) * 8u + (t & 7u)) * c.n_warm + w) * 9u + (t >> 3)) * c.wgu_sb;
                                ds41siq::pack_strip(c.gt, rptr, kD, dst, *c.tabs, scratch.data());
                            }
                            for (uint32_t s = 0u; s < 80u; ++s) {
                                const uint32_t ls = chip * 80u + s;
                                for (uint32_t r = 0u; r < 16u; ++r) rptr[r] = db + (size_t(ls) * 16u + r) * c.r2;
                                uint8_t *dst = c.wbd + (((size_t(chip) * 8u + (s & 7u)) * c.n_warm + w) * 10u + (s >> 3)) * c.wdn_sb;
                                ds41siq::pack_strip(c.dt, rptr, kI, dst, *c.tabs, scratch.data());
                            }
                        }
                    }
                }, &wp);
                struct WarmWrCtx {
                    Engine *self;
                    uint32_t dWgu, dWdn, n_warm, wgu_sb, wdn_sb;
                    const uint8_t *wbg, *wbd;
                } ww{this, dWgu, dWdn, n_warm, wgu_sb, wdn_sb, wbg.data(), wbd.data()};
                ds41_lane_pool_run(lane_pool_, [](uint32_t tid, uint32_t /*nt*/, void *p) {
                    if (tid >= NC) return;
                    auto &w = *static_cast<WarmWrCtx *>(p);
                    const size_t c = tid;
                    const size_t g_ch_sz = size_t(w.n_warm) * 9u * w.wgu_sb;
                    const size_t d_ch_sz = size_t(w.n_warm) * 10u * w.wdn_sb;
                    for (uint32_t ch = 0u; ch < 8u; ++ch) {
                        w.self->rt_.session().write_dram(c, ch, w.dWgu, w.wbg + (c * 8u + ch) * g_ch_sz, g_ch_sz);
                        w.self->rt_.session().write_dram(c, ch, w.dWdn, w.wbd + (c * 8u + ch) * d_ch_sz, d_ch_sz);
                    }
                }, &ww);
                wd.wgu_dram = dWgu; wd.wgu_sb = wgu_sb;
                wd.wdn_dram = dWdn; wd.wdn_sb = wdn_sb;
                wd.gu_fmt = gt; wd.dn_fmt = dt;
                wgu_dram_[l] = dWgu; wdn_dram_[l] = dWdn;
                wgu_sb_[l] = wgu_sb; wdn_sb_[l] = wdn_sb;
                wgu_fmt_[l] = gt; wdn_fmt_[l] = dt;
            }
            n_warm_[l] = n_warm;

            const uint32_t dSlot = put_ch0(slots_[l].data(), TT_DS41_EXPERTS * 2u);
            gu_dram_[l] = dGu;
            dn_dram_[l] = dDn;
            slot_dram_[l] = dSlot;
            n_res_[l] = n_res;
            sb_gu_ = sbGu;
            sb_dn_ = sbDn;
            for (uint32_t e = 0u; e < TT_DS41_EXPERTS; ++e) {
                lfu_[l][e] = (slots_[l][e] & TT_DS41_SLOT_MISS) ? 0.0f : ((slots_[l][e] & TT_DS41_SLOT_WARM) ? 1.0f : 4.0f);
            }
            cold_gu_bfp4_[l] = opt_.cold_bfp4 || !native_iq(gt);
            cold_dn_bfp4_[l] = opt_.cold_bfp4 || !native_iq(dt);
            std::vector<uint32_t> mm(1024u, 0u);
            Ds41MoeDesc md{};
            md.rtr_dram = dR; md.rtr_sb = sb16; md.shgu_dram = dShGu; md.shgu_sb = sbSh;
            md.shdn_dram = dShDn; md.shdn_sb = q38bm_rt::align64(TT_DS41_MOE_INTER * 17u);
            md.gu_dram = dGu; md.gu_sb = sbGu; md.dn_dram = dDn; md.dn_sb = sbDn; md.slot_dram = dSlot;
            md.lim = clamp_.at(l); md.lim_sh = clamp_sh_.at(l);
            md.pad[0] = (cold_gu_bfp4_[l] ? TT_DS41_COLD_BFP4 : gt) | ((cold_dn_bfp4_[l] ? TT_DS41_COLD_BFP4 : dt) << 8);
            std::memcpy(mm.data(), &md, sizeof(md));
            const auto bias = f32(b + "exp_probs_b.bias");
            std::memcpy(mm.data() + TT_DS41_MOE_MISC_BIAS, bias.data(), bias.size() * 4u);
            std::memcpy(mm.data() + TT_DS41_MOE_MISC_WARM, &wd, sizeof(wd));
            ld[l].moe_misc_dram = put_ch0(mm.data(), 4096u);
            std::fprintf(stderr, "[ds41] layer %u loaded (%u Hot + %u Warm experts, DRAM %u MB a channel used)\n",
                         l, n_res, n_warm, rt_.dram_used_mb() / 8u);
        }
        // Engram, head, RoPE, inputs, lane record, dump
        Ds41GlobalDesc gd{};
        gd.n_layers = L;
        gd.hc_iters = hc_iters_;
        gd.eps = eps_;
        gd.hc_eps = hc_eps_;
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t l = engram_layers_[k];
            gd.engram_layer[k] = l < L ? l : 0xFFFFFFFFu;
            if (l >= L) continue;
            const std::string b = "blk." + std::to_string(l) + ".";
            Ds41TailDesc ed{};
            ed.wkv_dram = load_bfp(rec(b + "engram_wkv.weight"), TT_DS41_ENGRAM_IN, 400u, true, 17u);
            ed.wkv_sb = q38bm_rt::align64(TT_DS41_ENGRAM_IN * 17u);
            const auto qk = f32(b + "engram_qk.weight");
            ed.qk_dram = put_ch0(qk.data(), uint32_t(qk.size() * 4u));
            ed.eps = eps_;
            gd.engram_misc_dram[k] = put_ch0(&ed, sizeof(ed));
        }
        Ds41TailDesc td{};
        td.head_dram = load_bfp(rec("output.weight"), D, TT_DS41_VOCAB_CHIP / 16u, true, 17u);
        td.head_sb = q38bm_rt::align64(D * 17u);
        const auto on = f32("output_norm.weight");
        td.onorm_dram = put_ch0(on.data(), D * 4u);
        td.eps = eps_;
        gd.tail_misc_dram = put_ch0(&td, sizeof(td));
        // Phase 2B: 768 B per-step host-computed RoPE on ch0 (yarn == 0 signals ds41_forward to read 768 B directly)
        rope_in_ = rt_.alloc_dram_ch0(768u);
        gd.rope_plain_dram = rope_in_;
        gd.rope_yarn_dram = 0u;
        gd.embed_in_dram = embed_in_ = rt_.alloc_dram_ch0(D * 4u);
        gd.engram_in_dram = engram_in_ = rt_.alloc_dram_ch0(2u * TT_DS41_ENGRAM_IN * 2u);
        gd.lane_rec_dram = lane_rec_ = rt_.alloc_dram_ch0(1024u + (D / 16u) * 256u);
        swap_desc_dram_ = rt_.alloc_dram_ch0(1024u);
        // Phase 3: pinned device-writable 2 MiB host mailbox on chip 0 (eliminates BAR MMIO polling & 10 KB read_dram per layer)
        if (opt_.lane && !lane_mbox_.pinned) {
            lane_mbox_ = rt_.session().alloc_host_arena(0u, 2u << 20);
            rt_.session().pin_host_arena_rw(lane_mbox_);
            if (lane_mbox_.pinned && lane_mbox_.iova != 0u) {
                gd.lane_rec_host_lo = uint32_t(lane_mbox_.iova);
                gd.lane_rec_host_hi = uint32_t(lane_mbox_.iova >> 32);
                std::fprintf(stderr, "[ds41] CPU lane mailbox: pinned 2 MiB host RAM (IOVA 0x%llx, %u threads, AVX-512)\n",
                             (unsigned long long)lane_mbox_.iova, opt_.lane_threads);
            }
        }
        gd.dump_dram = dump_dram_ = opt_.dump ? rt_.alloc_dram_ch0(L * TT_DS41_HC * D * 4u) : 0u;
        gd.tap_dram = step_tap_dram_ = !opt_.dspark_path.empty() ? rt_.alloc_dram_ch0(3u * D * 4u) : 0u;
        gd.slot_ring_stride = slot_ring_stride_ = slot_ring_stride;
        gd.slot_state_stride = slot_state_stride_ = slot_state_stride;
        gd.slot_ckv_r1 = slot_ckv_r1_ = slot_ckv_r1;
        gd.slot_ckv_r2 = slot_ckv_r2_ = slot_ckv_r2;
        gd.slot_ik_r1 = slot_ik_r1_ = slot_ik_r1;
        gd.slot_ik_r2 = slot_ik_r2_ = slot_ik_r2;
        std::vector<uint8_t> desc(TT_DS41_FWD_DESC_BYTES, 0u);
        std::memcpy(desc.data(), &gd, sizeof(gd));
        std::memcpy(desc.data() + 256u, ld.data(), ld.size() * sizeof(Ds41LayerDesc));
        gdesc_ = put_ch0(desc.data(), uint32_t(desc.size()));
        const uint32_t zero[16] = {};
        rt_.session().write_dram(0u, 0u, lane_rec_, zero, 64u);
        // the Engram hash tables (I64 records)
        tmap_ = i64("engram_token_map.weight");
        mult_ = i64("engram_multipliers.weight");
        primes_ = i64("engram_primes.weight");
        offs_ = i64("engram_offsets.weight");
        embd_ = &pack_tensor("token_embd.weight");
        embd_rb_ = ds41_ggml_row_bytes(embd_->type, D);
        const GgufTensor *comb_ple = find_engram_tensor("per_layer_token_embd.weight");
        uint64_t ple_layer_off[2] = {0ull, 0ull};
        if (comb_ple != nullptr) {
            if (meta_->find("deepseek41.ple.head_offsets")) {
                const auto ho = meta_array<uint64_t>("deepseek41.ple.head_offsets");
                if (ho.size() >= 2u * TT_DS41_ENGRAM_ROWS) {
                    ple_layer_off[0] = ho[0];
                    ple_layer_off[1] = ho[TT_DS41_ENGRAM_ROWS];
                }
            } else if (meta_->find("deepseek41.engram.num_embeddings")) {
                const auto ne = meta_array<uint64_t>("deepseek41.engram.num_embeddings");
                if (!ne.empty()) ple_layer_off[1] = ne[0];
            }
        }
        for (uint32_t k = 0; k < 2u; ++k) {
            const GgufTensor *t = find_engram_tensor("blk." + std::to_string(engram_layers_[k]) + ".engram_embd.weight");
            if (t != nullptr) {
                etab_[k] = t;
                etab_type_[k] = t->type;
                etab_rb_[k] = ds41_ggml_row_bytes(t->type, TT_DS41_ENGRAM_DIM);
                etab_data_[k] = reinterpret_cast<const uint8_t *>(t->data);
            } else if (comb_ple != nullptr) {
                etab_[k] = comb_ple;
                etab_type_[k] = comb_ple->type;
                etab_rb_[k] = ds41_ggml_row_bytes(comb_ple->type, TT_DS41_ENGRAM_DIM);
                etab_data_[k] = reinterpret_cast<const uint8_t *>(comb_ple->data) + size_t(ple_layer_off[k]) * etab_rb_[k];
            } else {
                throw std::runtime_error("ds41: Engram table missing");
            }
        }
        // the TTQ is not read after the load: release its remaining page cache
        ttq_->drop_cache();
        if (opt_.cold_arena) build_cold_staging();
    }

    void build_prefix_layout() {
        prefix_lay_ = ds41ptier::Ds41PrefixLayout{};
        const uint32_t L = n_layers();
        prefix_lay_.n_layers = L;
        prefix_lay_.n_dspark_blocks = dspark_.ok ? TT_DS41_DSPARK_BLOCKS : 0u;
        prefix_lay_.slot_ring_stride = slot_ring_stride_;
        prefix_lay_.slot_state_stride = slot_state_stride_;
        prefix_lay_.slot_ckv_r1 = slot_ckv_r1_;
        prefix_lay_.slot_ckv_r2 = slot_ckv_r2_;
        prefix_lay_.slot_ik_r1 = slot_ik_r1_;
        prefix_lay_.slot_ik_r2 = slot_ik_r2_;
        prefix_lay_.ring_dram.assign(ring_dram_, ring_dram_ + L);
        prefix_lay_.kv_srcs.clear();
        for (uint32_t l = 0u; l < L; ++l) {
            if (ckv_dram_[l] != 0u) {
                ds41ptier::Ds41PrefixLayout::KvSrc ks{};
                ks.layer = l;
                ks.ratio = uint32_t(ratios_.at(l));
                ks.ckv_dram = ckv_dram_[l];
                ks.ik_dram = ik_dram_[l];
                ks.state_dram = state_dram_[l];
                ks.has_ik = ik_dram_[l] != 0u;
                prefix_lay_.kv_srcs.push_back(ks);
            }
        }
        for (uint32_t b = 0u; b < TT_DS41_DSPARK_BLOCKS; ++b) prefix_lay_.dspark_ring_dram[b] = dspark_.ring_dram[b];
        // Model & weights identity string (excludes max_ctx, users, prefill_min, adapt_every, parent paths)
        std::error_code ec;
        std::string mid = "ds41-ttq:";
        const std::string ttq_path = opt_.weights_dir + "/ds41-bfp4e-bfp8d.ttq";
        mid += std::to_string(uint64_t(std::filesystem::file_size(ttq_path, ec)));
        for (const auto &[fn, sz] : pack_files_) {
            mid += "|";
            mid += fn;
            mid += ":";
            mid += std::to_string(sz);
        }
        if (dspark_.ok && !opt_.dspark_path.empty()) {
            mid += "|dspark:";
            mid += std::filesystem::path(opt_.dspark_path).filename().string();
            mid += ":";
            mid += std::to_string(uint64_t(std::filesystem::file_size(opt_.dspark_path, ec)));
        }
        prefix_fp_ = ds41ptier::ds41_prefix_fingerprint(prefix_lay_, mid);
    }

    struct ColdEnt { uint32_t e; uint64_t off, r13, r2; };

    uint64_t build_cold_layer_table(std::vector<uint32_t> &tab, size_t &total_ents) {
        constexpr uint32_t E = TT_DS41_EXPERTS;
        tab.assign(size_t(TT_DS41_LAYERS) * E, 0xFFFFFFFFu);
        layer_ents_.assign(opt_.n_layers, {});
        uint64_t max_layer_bytes = 0ull;
        total_ents = 0u;
        for (uint32_t l = 0; l < opt_.n_layers; ++l) {
            const auto &le = lane_[l];
            const uint64_t r13 = ds41_ggml_row_bytes(le.g->type, int64_t(le.g->shape[0]));
            const uint64_t r2 = ds41_ggml_row_bytes(le.d->type, int64_t(le.d->shape[0]));
            const uint64_t gu_sz = cold_gu_bfp4_[l] ? (72ull * sb_gu_) : (2ull * TT_DS41_INTER_CHIP * r13);
            const uint64_t dn_sz = cold_dn_bfp4_[l] ? (80ull * sb_dn_) : (uint64_t(TT_DS41_DIM_CHIP) * r2);
            uint64_t loff = 0ull;
            for (uint32_t e = 0; e < E; ++e) {
                if (!(slots_[l][e] & (TT_DS41_SLOT_MISS | TT_DS41_SLOT_WARM))) continue;
                tab[size_t(l) * E + e] = uint32_t(loff / 64u);
                layer_ents_[l].push_back({e, loff, r13, r2});
                loff += gu_sz + dn_sz;
                ++total_ents;
            }
            if (loff > max_layer_bytes) max_layer_bytes = loff;
        }
        return max_layer_bytes;
    }

    // Phase 2B / 4: ping-pong 2-slot layer-streaming cold staging (native IQ for 16/17/29, or universal pre-packed BFP4 for ANY ggml type).
    void build_cold_staging() {
        constexpr uint32_t NC = TT_DS41_CHIPS;
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<uint32_t> tab;
        size_t total_ents = 0u;
        const uint64_t max_layer_bytes = build_cold_layer_table(tab, total_ents);
        constexpr uint64_t kAlign2M = 2ull << 20;
        cold_slot_stride_ = std::max<uint64_t>(kAlign2M, (max_layer_bytes + kAlign2M - 1ull) & ~(kAlign2M - 1ull));
        const size_t arena_bytes = size_t(2ull * cold_slot_stride_);
        arenas_.resize(NC);
        for (size_t c = 0; c < NC; ++c) {
            arenas_[c] = rt_.session().alloc_host_arena(c, arena_bytes, size_t(NC - c) * arena_bytes);
            rt_.session().pin_host_arena_ro(arenas_[c], true);           // host-writable, device read-only (no seal_host_ro)
        }
        cold_tab_dram_ = put_ch0(tab.data(), uint32_t(tab.size() * 4u));
        cold_tab_ = std::move(tab);
        std::vector<uint8_t> blob(23680u);
        ds41_iq_tables_blob(blob.data());
        iq_tab_dram_ = put_ch0(blob.data(), uint32_t(blob.size()));
        cold_dirty_ = false;
        std::fprintf(stderr, "[ds41] cold staging (%s): %zu experts across %u layers, 2 x %.3f GB = %.3f GB a chip pinned (IOVA chip 0 0x%llx), %.2f s\n",
                     opt_.cold_bfp4 ? "BFP4" : "auto", total_ents, opt_.n_layers, double(cold_slot_stride_) / 1e9, double(arena_bytes) / 1e9,
                     (unsigned long long)arenas_[0].iova, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }

    // Refresh cold offset table after dynamic LFU swaps (total cold count per layer is invariant, so cold_slot_stride_ never grows).
    void refresh_cold_tables() {
        std::vector<uint32_t> tab;
        size_t total_ents = 0u;
        (void)build_cold_layer_table(tab, total_ents);
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
            rt_.session().write_dram(c, 0u, cold_tab_dram_, tab.data(), tab.size() * 4u);
        }
        cold_tab_ = std::move(tab);
        cold_dirty_ = false;
    }

    // Copy (or pack to BFP4 for non-{16,17,29} / --cold-bfp4) layer l's cold experts into pinned staging slot (0 or 1) on warm pool.
    void fill_cold_slot(uint32_t l, uint32_t slot) {
        constexpr uint32_t NC = TT_DS41_CHIPS;
        const auto &ents = layer_ents_.at(l);
        if (ents.empty()) return;
        const auto &le = lane_[l];
        const uint64_t slot_off = uint64_t(slot) * cold_slot_stride_;
        const bool drop_pages = TtQb2Session::mem_available_kib() < (36ull << 20);
        const bool gu_bfp4 = cold_gu_bfp4_[l], dn_bfp4 = cold_dn_bfp4_[l];
        std::atomic<size_t> next{0};
        struct FillCtx {
            const Engine *self;
            const std::vector<ColdEnt> *ents;
            const LaneTensors *le;
            uint64_t slot_off;
            bool drop_pages, gu_bfp4, dn_bfp4;
            std::atomic<size_t> *next;
        } ctx{this, &ents, &le, slot_off, drop_pages, gu_bfp4, dn_bfp4, &next};
        auto work = [](uint32_t /*t*/, uint32_t /*nt*/, void *p) {
            const auto &f = *static_cast<const FillCtx *>(p);
            const auto &ents_ = *f.ents;
            const auto &le_ = *f.le;
            std::vector<float> rows16;
            if (f.gu_bfp4 || f.dn_bfp4) rows16.resize(16u * TT_DS41_DIM);
            for (size_t i; (i = f.next->fetch_add(1u, std::memory_order_relaxed)) < ents_.size();) {
                const ColdEnt &en = ents_[i];
                const uint64_t gu = uint64_t(TT_DS41_INTER_CHIP) * en.r13, dn = uint64_t(TT_DS41_DIM_CHIP) * en.r2;
                const auto *g = reinterpret_cast<const uint8_t *>(le_.g->data) + uint64_t(en.e) * TT_DS41_MOE_INTER * en.r13;
                const auto *u = reinterpret_cast<const uint8_t *>(le_.u->data) + uint64_t(en.e) * TT_DS41_MOE_INTER * en.r13;
                const auto *d = reinterpret_cast<const uint8_t *>(le_.d->data) + uint64_t(en.e) * TT_DS41_DIM * en.r2;
                const uint64_t gu_dst_bytes = f.gu_bfp4 ? (72ull * f.self->sb_gu_) : (2ull * gu);
                for (size_t c = 0; c < NC; ++c) {
                    uint8_t *va = f.self->arenas_[c].va + f.slot_off + en.off;
                    if (f.gu_bfp4) {
                        for (uint32_t s = 0u; s < 36u; ++s) {
                            const size_t r0 = c * TT_DS41_INTER_CHIP + s * 16u;
                            for (uint32_t r = 0u; r < 16u; ++r) ds41_dequant(le_.g->type, g + (r0 + r) * en.r13, rows16.data() + r * TT_DS41_DIM, TT_DS41_DIM);
                            pack_bfp4_strip(rows16.data(), TT_DS41_DIM, va + size_t(s) * f.self->sb_gu_);
                            for (uint32_t r = 0u; r < 16u; ++r) ds41_dequant(le_.u->type, u + (r0 + r) * en.r13, rows16.data() + r * TT_DS41_DIM, TT_DS41_DIM);
                            pack_bfp4_strip(rows16.data(), TT_DS41_DIM, va + size_t(36u + s) * f.self->sb_gu_);
                        }
                    } else {
                        std::memcpy(va, g + c * gu, gu);
                        std::memcpy(va + gu, u + c * gu, gu);
                    }
                    if (f.dn_bfp4) {
                        for (uint32_t s = 0u; s < 80u; ++s) {
                            const size_t r0 = c * TT_DS41_DIM_CHIP + s * 16u;
                            for (uint32_t r = 0u; r < 16u; ++r) ds41_dequant(le_.d->type, d + (r0 + r) * en.r2, rows16.data() + r * TT_DS41_MOE_INTER, TT_DS41_MOE_INTER);
                            pack_bfp4_strip(rows16.data(), TT_DS41_MOE_INTER, va + gu_dst_bytes + size_t(s) * f.self->sb_dn_);
                        }
                    } else {
                        std::memcpy(va + gu_dst_bytes, d + c * dn, dn);
                    }
                }
                if (f.drop_pages) {
                    for (const auto &sh : f.self->shards_) {
                        sh->drop_range(g, NC * gu);
                        sh->drop_range(u, NC * gu);
                        sh->drop_range(d, NC * dn);
                    }
                }
            }
        };
        ds41_lane_pool_run(lane_pool_, work, &ctx);
        std::atomic_thread_fence(std::memory_order_release);
    }

    // Speed Wave 2 + Phase S2: 14-thread parallel BFP4 or Warm SFPU-IQ swap + 4-chip parallel BAR4 WC upload.
    void swap_expert_parallel(uint32_t l, uint32_t e_in, uint32_t e_out) {
        constexpr uint32_t D = TT_DS41_DIM, I = TT_DS41_MOE_INTER, NC = TT_DS41_CHIPS;
        if (!(slots_[l][e_in] & TT_DS41_SLOT_MISS) || (slots_[l][e_out] & TT_DS41_SLOT_MISS)) return;
        const auto &le = lane_[l];
        const size_t r13 = ds41_ggml_row_bytes(le.g->type, D);
        const size_t r2 = ds41_ggml_row_bytes(le.d->type, I);
        const auto *g_base = reinterpret_cast<const uint8_t *>(le.g->data) + size_t(e_in) * I * r13;
        const auto *u_base = reinterpret_cast<const uint8_t *>(le.u->data) + size_t(e_in) * I * r13;
        const auto *d_base = reinterpret_cast<const uint8_t *>(le.d->data) + size_t(e_in) * D * r2;
        const bool is_warm = (slots_[l][e_out] & TT_DS41_SLOT_WARM) != 0u;
        const uint32_t sb_g = is_warm ? wgu_sb_[l] : sb_gu_;
        const uint32_t sb_d = is_warm ? wdn_sb_[l] : sb_dn_;
        const size_t bg_bytes = size_t(NC) * 8u * 9u * sb_g;
        const size_t bd_bytes = size_t(NC) * 8u * 10u * sb_d;
        if (swap_bg_.size() < bg_bytes) swap_bg_.resize(bg_bytes);
        if (swap_bd_.size() < bd_bytes) swap_bd_.resize(bd_bytes);
        struct PackCtx {
            const uint8_t *g_base, *u_base, *d_base;
            uint32_t ty_g, ty_u, ty_d, sb_gu, sb_dn;
            size_t r13, r2;
            bool is_warm;
            const Ds41IqTables *tabs;
            uint8_t *bg, *bd;
        } pctx{g_base, u_base, d_base, le.g->type, le.u->type, le.d->type, sb_g, sb_d, r13, r2, is_warm, &iq_tables_,
               swap_bg_.data(), swap_bd_.data()};
        ds41_lane_pool_run(lane_pool_, [](uint32_t tid, uint32_t nt, void *p) {
            const auto &c = *static_cast<const PackCtx *>(p);
            constexpr uint32_t kTotal = 144u + 144u + 320u;
            const uint32_t s0 = (kTotal * tid) / nt;
            const uint32_t s1 = (kTotal * (tid + 1u)) / nt;
            if (c.is_warm) {
                std::vector<uint8_t> scratch(16u * D);
                const uint8_t *rptr[16];
                for (uint32_t st = s0; st < s1; ++st) {
                    if (st < 288u) {
                        const bool is_up = st >= 144u;
                        const uint32_t ls = is_up ? (st - 144u) : st;
                        const uint32_t chip = ls / 36u, t = (is_up ? 36u : 0u) + (ls % 36u), ch = t & 7u, sl = t / 8u;
                        const uint8_t *src = is_up ? c.u_base : c.g_base;
                        for (uint32_t r = 0u; r < 16u; ++r) rptr[r] = src + (size_t(ls) * 16u + r) * c.r13;
                        uint8_t *dst = c.bg + ((size_t(chip) * 8u + ch) * 9u + sl) * c.sb_gu;
                        ds41siq::pack_strip(c.ty_g, rptr, D, dst, *c.tabs, scratch.data());
                    } else {
                        const uint32_t ls = st - 288u;
                        const uint32_t chip = ls / 80u, ds = ls % 80u, ch = ds & 7u, sl = ds / 8u;
                        for (uint32_t r = 0u; r < 16u; ++r) rptr[r] = c.d_base + (size_t(ls) * 16u + r) * c.r2;
                        uint8_t *dst = c.bd + ((size_t(chip) * 8u + ch) * 10u + sl) * c.sb_dn;
                        ds41siq::pack_strip(c.ty_d, rptr, I, dst, *c.tabs, scratch.data());
                    }
                }
            } else {
                std::vector<float> rows16(16u * D);
                for (uint32_t st = s0; st < s1; ++st) {
                    if (st < 288u) {
                        const bool is_up = st >= 144u;
                        const uint32_t ls = is_up ? (st - 144u) : st;
                        const uint32_t chip = ls / 36u, t = (is_up ? 36u : 0u) + (ls % 36u), ch = t & 7u, sl = t / 8u;
                        const uint8_t *src = is_up ? c.u_base : c.g_base;
                        const uint32_t ty = is_up ? c.ty_u : c.ty_g;
                        for (uint32_t r = 0u; r < 16u; ++r) {
                            ds41_dequant(ty, src + (size_t(ls) * 16u + r) * c.r13, rows16.data() + r * D, D);
                        }
                        uint8_t *dst = c.bg + ((size_t(chip) * 8u + ch) * 9u + sl) * c.sb_gu;
                        pack_bfp4_strip(rows16.data(), D, dst);
                    } else {
                        const uint32_t ls = st - 288u;
                        const uint32_t chip = ls / 80u, ds = ls % 80u, ch = ds & 7u, sl = ds / 8u;
                        for (uint32_t r = 0u; r < 16u; ++r) {
                            ds41_dequant(c.ty_d, c.d_base + (size_t(ls) * 16u + r) * c.r2, rows16.data() + r * I, I);
                        }
                        uint8_t *dst = c.bd + ((size_t(chip) * 8u + ch) * 10u + sl) * c.sb_dn;
                        pack_bfp4_strip(rows16.data(), I, dst);
                    }
                }
            }
        }, &pctx);
        const uint16_t entry = slots_[l][e_out];
        const uint16_t q = uint16_t(entry & TT_DS41_SLOT_MASK);
        slots_[l][e_out] = uint16_t(TT_DS41_SLOT_MISS);
        slots_[l][e_in] = entry;
        struct WrCtx {
            Engine *self;
            uint32_t l, gu_base, dn_base, sb_g, sb_d;
            uint16_t q;
            const uint8_t *bg, *bd;
        } wctx{this, l, is_warm ? wgu_dram_[l] : gu_dram_[l], is_warm ? wdn_dram_[l] : dn_dram_[l], sb_g, sb_d, q,
               swap_bg_.data(), swap_bd_.data()};
        ds41_lane_pool_run(lane_pool_, [](uint32_t tid, uint32_t /*nt*/, void *p) {
            if (tid >= NC) return;
            auto &w = *static_cast<WrCtx *>(p);
            const size_t c = tid;
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                w.self->rt_.session().write_dram(c, ch, w.gu_base + uint64_t(w.q) * 9u * w.sb_g,
                                                 w.bg + (c * 8u + ch) * 9u * w.sb_g, size_t(9u) * w.sb_g);
                w.self->rt_.session().write_dram(c, ch, w.dn_base + uint64_t(w.q) * 10u * w.sb_d,
                                                 w.bd + (c * 8u + ch) * 10u * w.sb_d, size_t(10u) * w.sb_d);
            }
            w.self->rt_.session().write_dram(c, 0u, w.self->slot_dram_[w.l], w.self->slots_[w.l].data(), TT_DS41_EXPERTS * 2u);
        }, &wctx);
        cold_dirty_ = true;
        ++adapt_swaps_done_;
    }

    // Phase S3-B: Zero-stall asynchronous background expert packer + 0.53 ms/swap 112-helper PCIe DMA commit!
    static constexpr size_t kSwapSlotBytes = 5ull << 20;
    static constexpr size_t kSwapBatchMax = 6u;
    enum BgSwapState : int { BG_IDLE = 0, BG_PACKING = 1, BG_READY = 2 };
    struct BgSwapItem {
        uint32_t l, e_in, e_out, q, ty_g, ty_u, ty_d, sb_g, sb_d, gu_dram, dn_dram;
        uint16_t orig_entry;
        bool is_warm;
        const uint8_t *g_base, *u_base, *d_base;
        size_t r13, r2;
    };

    void stop_swap_worker() {
        if (swap_worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(bg_mu_);
                bg_stop_ = true;
            }
            bg_cv_.notify_all();
            swap_worker_.join();
        }
    }

    void init_swap_dma() {
        if (!swap_arenas_.empty()) return;
        constexpr size_t NC = TT_DS41_CHIPS;
        const size_t bytes = 32ull << 20;
        swap_arenas_.resize(NC);
        for (size_t c = 0u; c < NC; ++c) {
            swap_arenas_[c] = rt_.session().alloc_host_arena(c, bytes, size_t(NC - c) * bytes);
            rt_.session().pin_host_arena_ro(swap_arenas_[c], true);
        }
        if (!swap_worker_.joinable()) {
            bg_stop_ = false;
            swap_worker_ = std::thread([this]() {
                constexpr uint32_t D = TT_DS41_DIM, I = TT_DS41_MOE_INTER;
                std::vector<uint8_t> scratch(16u * D);
                std::vector<float> rows16;
                const uint8_t *rptr[16];
                for (;;) {
                    std::vector<BgSwapItem> work;
                    {
                        std::unique_lock<std::mutex> lk(bg_mu_);
                        bg_cv_.wait(lk, [&]() { return bg_stop_ || bg_state_.load(std::memory_order_acquire) == BG_PACKING; });
                        if (bg_stop_) break;
                        work = bg_items_;
                    }
                    for (size_t bi = 0u; bi < work.size(); ++bi) {
                        const BgSwapItem &it = work[bi];
                        for (uint32_t st = 0u; st < 288u; ++st) {
                            const bool is_up = st >= 144u;
                            const uint32_t ls = is_up ? (st - 144u) : st;
                            const uint32_t chip = ls / 36u, t = (is_up ? 36u : 0u) + (ls % 36u), ch = t & 7u, sl = t / 8u;
                            const uint8_t *src = is_up ? it.u_base : it.g_base;
                            uint8_t *dst = swap_arenas_[chip].va + size_t(bi) * kSwapSlotBytes + size_t(ch * 9u + sl) * it.sb_g;
                            if (it.is_warm) {
                                for (uint32_t r = 0u; r < 16u; ++r) rptr[r] = src + (size_t(ls) * 16u + r) * it.r13;
                                ds41siq::pack_strip(it.ty_g, rptr, D, dst, iq_tables_, scratch.data());
                            } else {
                                if (rows16.size() < 16u * D) rows16.resize(16u * D);
                                const uint32_t ty = is_up ? it.ty_u : it.ty_g;
                                for (uint32_t r = 0u; r < 16u; ++r)
                                    ds41_dequant(ty, src + (size_t(ls) * 16u + r) * it.r13, rows16.data() + r * D, D);
                                pack_bfp4_strip(rows16.data(), D, dst);
                            }
                        }
                        for (uint32_t ls = 0u; ls < 320u; ++ls) {
                            const uint32_t chip = ls / 80u, ds = ls % 80u, ch = ds & 7u, sl = ds / 8u;
                            uint8_t *dst = swap_arenas_[chip].va + size_t(bi) * kSwapSlotBytes + size_t(72u) * it.sb_g +
                                           size_t(ch * 10u + sl) * it.sb_d;
                            if (it.is_warm) {
                                for (uint32_t r = 0u; r < 16u; ++r) rptr[r] = it.d_base + (size_t(ls) * 16u + r) * it.r2;
                                ds41siq::pack_strip(it.ty_d, rptr, I, dst, iq_tables_, scratch.data());
                            } else {
                                if (rows16.size() < 16u * I) rows16.resize(16u * I);
                                for (uint32_t r = 0u; r < 16u; ++r)
                                    ds41_dequant(it.ty_d, it.d_base + (size_t(ls) * 16u + r) * it.r2, rows16.data() + r * I, I);
                                pack_bfp4_strip(rows16.data(), I, dst);
                            }
                        }
                    }
                    std::atomic_thread_fence(std::memory_order_release);
                    bg_state_.store(BG_READY, std::memory_order_release);
                }
            });
        }
    }

    // Commits background-packed experts via 112-helper PCIe DMA (~0.53 ms/swap, 0.00 ms pack stall!).
    void commit_bg_swaps_if_ready() {
        if (bg_state_.load(std::memory_order_acquire) != BG_READY) return;
        constexpr size_t NC = TT_DS41_CHIPS;
        const auto ts0 = std::chrono::steady_clock::now();
        std::vector<Ds41WarmSwapOp> valid_ops[NC];
        std::vector<BgSwapItem> committed;
        for (size_t bi = 0u; bi < bg_items_.size(); ++bi) {
            const auto &it = bg_items_[bi];
            if (!(slots_[it.l][it.e_in] & TT_DS41_SLOT_MISS) || slots_[it.l][it.e_out] != it.orig_entry) continue;
            for (size_t c = 0u; c < NC; ++c) {
                const uint64_t hiova = swap_arenas_[c].iova + uint64_t(bi) * kSwapSlotBytes;
                valid_ops[c].push_back(Ds41WarmSwapOp{it.gu_dram, it.sb_g, it.dn_dram, it.sb_d,
                                                      it.q, uint32_t(hiova), uint32_t(hiova >> 32), {}});
            }
            committed.push_back(it);
        }
        if (!committed.empty()) {
            for (size_t c = 0u; c < NC; ++c) {
                rt_.session().write_dram(c, 0u, swap_desc_dram_, valid_ops[c].data(),
                                         valid_ops[c].size() * sizeof(Ds41WarmSwapOp));
            }
            BmCmd cmd{};
            cmd.seq = ++seq_;
            cmd.op = TT_DS41_OP_WARM_SWAP;
            cmd.arg0 = swap_desc_dram_;
            cmd.arg1 = uint32_t(committed.size());
            std::vector<BmStatus> sts;
            rt_.run_cmd(cmd, sts);
            const auto ts1 = std::chrono::steady_clock::now();
            std::vector<uint8_t> touched(n_layers(), 0u);
            for (const auto &it : committed) {
                slots_[it.l][it.e_out] = uint16_t(TT_DS41_SLOT_MISS);
                slots_[it.l][it.e_in] = it.orig_entry;
                touched[it.l] = 1u;
                ++adapt_swaps_done_;
            }
            for (uint32_t l = 0u; l < n_layers(); ++l) {
                if (!touched[l]) continue;
                for (size_t c = 0u; c < NC; ++c) {
                    rt_.session().write_dram(c, 0u, slot_dram_[l], slots_[l].data(), TT_DS41_EXPERTS * 2u);
                }
            }
            const auto ts2 = std::chrono::steady_clock::now();
            swap_dma_ms_ += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            swap_slot_ms_ += std::chrono::duration<double, std::milli>(ts2 - ts1).count();
            adapt_total_ms_ += std::chrono::duration<double, std::milli>(ts2 - ts0).count();
            cold_dirty_ = true;
        }
        bg_items_.clear();
        bg_state_.store(BG_IDLE, std::memory_order_release);
    }

    // Phase 3B + Phase S3-B: Non-blocking LFU-decay adaptive swapping (background pack -> 0.53 ms PCIe DMA commit).
    void adapt_experts() {
        commit_bg_swaps_if_ready();
        if (bg_state_.load(std::memory_order_acquire) != BG_IDLE) return;
        init_swap_dma();
        constexpr uint32_t D = TT_DS41_DIM, I = TT_DS41_MOE_INTER;
        bool dma_ok = swap_arenas_.size() == TT_DS41_CHIPS;
        for (size_t c = 0u; dma_ok && c < TT_DS41_CHIPS; ++c) dma_ok = swap_arenas_[c].pinned && swap_arenas_[c].iova != 0u;
        if (!dma_ok) return;
        const uint32_t L = n_layers(), max_per_l = std::max<uint32_t>(1u, opt_.adapt_swaps);
        const size_t max_total = std::min<size_t>(2u, size_t(max_per_l) * 2u);
        struct Cand {
            float gain;
            uint32_t l, e_in, e_out;
        };
        std::vector<Cand> cands;
        cands.reserve(size_t(L) * max_per_l);
        for (uint32_t l = 0; l < L; ++l) {
            for (uint32_t e = 0u; e < TT_DS41_EXPERTS; ++e) lfu_[l][e] *= 0.90f;
            if (n_res_[l] + n_warm_[l] == 0u) continue;
            const bool prefer_warm = n_warm_[l] > 0u;
            uint32_t used_in[4] = {}, used_out[4] = {};
            const uint32_t lim_k = std::min<uint32_t>(max_per_l, 4u);
            for (uint32_t k = 0u; k < lim_k; ++k) {
                uint32_t best_cold = TT_DS41_EXPERTS, worst_res = TT_DS41_EXPERTS;
                float best_cf = -1.0f, worst_rf = 1e30f;
                for (uint32_t e = 0u; e < TT_DS41_EXPERTS; ++e) {
                    const float f = lfu_[l][e];
                    if (slots_[l][e] & TT_DS41_SLOT_MISS) {
                        bool skip = false;
                        for (uint32_t j = 0u; j < k; ++j) if (used_in[j] == e) { skip = true; break; }
                        if (!skip && f > best_cf) { best_cf = f; best_cold = e; }
                    } else if (!prefer_warm || (slots_[l][e] & TT_DS41_SLOT_WARM)) {
                        bool skip = false;
                        for (uint32_t j = 0u; j < k; ++j) if (used_out[j] == e) { skip = true; break; }
                        if (!skip && f < worst_rf) { worst_rf = f; worst_res = e; }
                    }
                }
                if (best_cold >= TT_DS41_EXPERTS || worst_res >= TT_DS41_EXPERTS) break;
                if (best_cf <= worst_rf * 1.5f + 1.0f) break;
                used_in[k] = best_cold;
                used_out[k] = worst_res;
                cands.push_back({best_cf - worst_rf, l, best_cold, worst_res});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) { return a.gain > b.gain; });
        const size_t n_do = std::min<size_t>(cands.size(), max_total);
        if (n_do == 0u) return;
        {
            std::lock_guard<std::mutex> lk(bg_mu_);
            bg_items_.clear();
            bg_items_.reserve(n_do);
            for (size_t i = 0u; i < n_do; ++i) {
                const auto &c = cands[i];
                const auto &le = lane_[c.l];
                const size_t r13 = ds41_ggml_row_bytes(le.g->type, D);
                const size_t r2 = ds41_ggml_row_bytes(le.d->type, I);
                const uint16_t entry = slots_[c.l][c.e_out];
                const bool is_warm = (entry & TT_DS41_SLOT_WARM) != 0u;
                bg_items_.push_back(BgSwapItem{
                    c.l, c.e_in, c.e_out, uint32_t(entry & TT_DS41_SLOT_MASK),
                    le.g->type, le.u->type, le.d->type,
                    is_warm ? wgu_sb_[c.l] : sb_gu_, is_warm ? wdn_sb_[c.l] : sb_dn_,
                    is_warm ? wgu_dram_[c.l] : gu_dram_[c.l], is_warm ? wdn_dram_[c.l] : dn_dram_[c.l],
                    entry, is_warm,
                    reinterpret_cast<const uint8_t *>(le.g->data) + size_t(c.e_in) * I * r13,
                    reinterpret_cast<const uint8_t *>(le.u->data) + size_t(c.e_in) * I * r13,
                    reinterpret_cast<const uint8_t *>(le.d->data) + size_t(c.e_in) * D * r2,
                    r13, r2,
                });
            }
            bg_state_.store(BG_PACKING, std::memory_order_release);
        }
        bg_cv_.notify_one();
    }

    // Phase S3-C: Promote the prompt's hottest Cold experts (from prefill's [40][384] histogram) into unused Warm/Hot GDDR6 slots!
    void warm_from_prefill(const std::vector<uint32_t> &hcnt, uint32_t max_swaps) {
        while (bg_state_.load(std::memory_order_acquire) == BG_PACKING) std::this_thread::yield();
        commit_bg_swaps_if_ready();
        init_swap_dma();
        constexpr uint32_t D = TT_DS41_DIM, I = TT_DS41_MOE_INTER, NC = TT_DS41_CHIPS;
        if (swap_arenas_.size() != NC || !swap_arenas_[0].pinned || swap_arenas_[0].iova == 0u) return;
        const auto tw0 = std::chrono::steady_clock::now();
        const uint32_t L = n_layers();
        struct Cand { uint32_t cnt, l, e_in, e_out; };
        std::vector<Cand> cands;
        cands.reserve(size_t(L) * 8u);
        for (uint32_t l = 0u; l < L; ++l) {
            const uint32_t *hc = hcnt.data() + size_t(l) * TT_DS41_EXPERTS;
            for (uint32_t e = 0u; e < TT_DS41_EXPERTS; ++e) lfu_[l][e] = lfu_[l][e] * 0.25f + float(hc[e]);
            if (n_res_[l] + n_warm_[l] == 0u) continue;
            // Collect cold experts with >= 3 prompt hits (sorted desc) and unused Warm/Hot slots (sorted asc by count)
            std::vector<std::pair<uint32_t, uint32_t>> colds, warms, hots;
            for (uint32_t e = 0u; e < TT_DS41_EXPERTS; ++e) {
                const uint16_t sl = slots_[l][e];
                if (sl & TT_DS41_SLOT_MISS) {
                    if (hc[e] >= 3u) colds.emplace_back(hc[e], e);
                } else if (sl & TT_DS41_SLOT_WARM) {
                    warms.emplace_back(hc[e], e);
                } else {
                    hots.emplace_back(hc[e], e);
                }
            }
            std::sort(colds.begin(), colds.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
            std::sort(warms.begin(), warms.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
            std::sort(hots.begin(), hots.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
            size_t wi = 0u, hi = 0u;
            for (size_t ci = 0u; ci < colds.size() && ci < 8u; ++ci) {
                const uint32_t cnt = colds[ci].first, e_in = colds[ci].second;
                if (cnt >= 12u && hi < hots.size() && hots[hi].first == 0u) {
                    cands.push_back({cnt, l, e_in, hots[hi++].second});
                } else if (wi < warms.size() && cnt > warms[wi].first * 3u + 2u) {
                    cands.push_back({cnt, l, e_in, warms[wi++].second});
                }
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) { return a.cnt > b.cnt; });
        const size_t n_do = std::min<size_t>(cands.size(), size_t(max_swaps));
        if (n_do == 0u) return;
        double pack_ms = 0.0, dma_ms = 0.0;
        for (size_t base = 0u; base < n_do; base += kSwapBatchMax) {
            const size_t nb = std::min<size_t>(kSwapBatchMax, n_do - base);
            std::vector<BgSwapItem> items;
            items.reserve(nb);
            for (size_t i = 0u; i < nb; ++i) {
                const auto &c = cands[base + i];
                if (!(slots_[c.l][c.e_in] & TT_DS41_SLOT_MISS) || (slots_[c.l][c.e_out] & TT_DS41_SLOT_MISS)) continue;
                const auto &le = lane_[c.l];
                const size_t r13 = ds41_ggml_row_bytes(le.g->type, D);
                const size_t r2 = ds41_ggml_row_bytes(le.d->type, I);
                const uint16_t entry = slots_[c.l][c.e_out];
                const bool is_warm = (entry & TT_DS41_SLOT_WARM) != 0u;
                items.push_back(BgSwapItem{
                    c.l, c.e_in, c.e_out, uint32_t(entry & TT_DS41_SLOT_MASK),
                    le.g->type, le.u->type, le.d->type,
                    is_warm ? wgu_sb_[c.l] : sb_gu_, is_warm ? wdn_sb_[c.l] : sb_dn_,
                    is_warm ? wgu_dram_[c.l] : gu_dram_[c.l], is_warm ? wdn_dram_[c.l] : dn_dram_[c.l],
                    entry, is_warm,
                    reinterpret_cast<const uint8_t *>(le.g->data) + size_t(c.e_in) * I * r13,
                    reinterpret_cast<const uint8_t *>(le.u->data) + size_t(c.e_in) * I * r13,
                    reinterpret_cast<const uint8_t *>(le.d->data) + size_t(c.e_in) * D * r2,
                    r13, r2,
                });
            }
            if (items.empty()) continue;
            const auto t0 = std::chrono::steady_clock::now();
            struct PwCtx {
                const std::vector<BgSwapItem> *items;
                const Ds41IqTables *tabs;
                PinnedHostArena *arenas;
            } ctx{&items, &iq_tables_, swap_arenas_.data()};
            ds41_lane_pool_run(lane_pool_, [](uint32_t tid, uint32_t nt, void *p) {
                const auto &c = *static_cast<const PwCtx *>(p);
                constexpr uint32_t kPerExp = 144u + 144u + 320u;
                const uint32_t total = uint32_t(c.items->size()) * kPerExp;
                const uint32_t s0 = (total * tid) / nt, s1 = (total * (tid + 1u)) / nt;
                std::vector<uint8_t> scratch(16u * D);
                std::vector<float> rows16;
                const uint8_t *rptr[16];
                for (uint32_t idx = s0; idx < s1; ++idx) {
                    const uint32_t bi = idx / kPerExp, st = idx % kPerExp;
                    const BgSwapItem &it = (*c.items)[bi];
                    if (st < 288u) {
                        const bool is_up = st >= 144u;
                        const uint32_t ls = is_up ? (st - 144u) : st;
                        const uint32_t chip = ls / 36u, t = (is_up ? 36u : 0u) + (ls % 36u), ch = t & 7u, sl = t / 8u;
                        const uint8_t *src = is_up ? it.u_base : it.g_base;
                        uint8_t *dst = c.arenas[chip].va + size_t(bi) * kSwapSlotBytes + size_t(ch * 9u + sl) * it.sb_g;
                        if (it.is_warm) {
                            for (uint32_t r = 0u; r < 16u; ++r) rptr[r] = src + (size_t(ls) * 16u + r) * it.r13;
                            ds41siq::pack_strip(it.ty_g, rptr, D, dst, *c.tabs, scratch.data());
                        } else {
                            if (rows16.size() < 16u * D) rows16.resize(16u * D);
                            const uint32_t ty = is_up ? it.ty_u : it.ty_g;
                            for (uint32_t r = 0u; r < 16u; ++r)
                                ds41_dequant(ty, src + (size_t(ls) * 16u + r) * it.r13, rows16.data() + r * D, D);
                            pack_bfp4_strip(rows16.data(), D, dst);
                        }
                    } else {
                        const uint32_t ls = st - 288u;
                        const uint32_t chip = ls / 80u, ds = ls % 80u, ch = ds & 7u, sl = ds / 8u;
                        uint8_t *dst = c.arenas[chip].va + size_t(bi) * kSwapSlotBytes + size_t(72u) * it.sb_g +
                                       size_t(ch * 10u + sl) * it.sb_d;
                        if (it.is_warm) {
                            for (uint32_t r = 0u; r < 16u; ++r) rptr[r] = it.d_base + (size_t(ls) * 16u + r) * it.r2;
                            ds41siq::pack_strip(it.ty_d, rptr, I, dst, *c.tabs, scratch.data());
                        } else {
                            if (rows16.size() < 16u * I) rows16.resize(16u * I);
                            for (uint32_t r = 0u; r < 16u; ++r)
                                ds41_dequant(it.ty_d, it.d_base + (size_t(ls) * 16u + r) * it.r2, rows16.data() + r * I, I);
                            pack_bfp4_strip(rows16.data(), I, dst);
                        }
                    }
                }
            }, &ctx);
            std::atomic_thread_fence(std::memory_order_release);
            const auto t1 = std::chrono::steady_clock::now();
            for (size_t c = 0u; c < NC; ++c) {
                std::vector<Ds41WarmSwapOp> ops(items.size());
                for (size_t bi = 0u; bi < items.size(); ++bi) {
                    const uint64_t hiova = swap_arenas_[c].iova + uint64_t(bi) * kSwapSlotBytes;
                    ops[bi] = Ds41WarmSwapOp{items[bi].gu_dram, items[bi].sb_g, items[bi].dn_dram, items[bi].sb_d,
                                             items[bi].q, uint32_t(hiova), uint32_t(hiova >> 32), {}};
                }
                rt_.session().write_dram(c, 0u, swap_desc_dram_, ops.data(), ops.size() * sizeof(Ds41WarmSwapOp));
            }
            BmCmd cmd{};
            cmd.seq = ++seq_;
            cmd.op = TT_DS41_OP_WARM_SWAP;
            cmd.arg0 = swap_desc_dram_;
            cmd.arg1 = uint32_t(items.size());
            std::vector<BmStatus> sts;
            rt_.run_cmd(cmd, sts);
            std::vector<uint8_t> touched(L, 0u);
            for (const auto &it : items) {
                slots_[it.l][it.e_out] = uint16_t(TT_DS41_SLOT_MISS);
                slots_[it.l][it.e_in] = it.orig_entry;
                touched[it.l] = 1u;
            }
            for (uint32_t l = 0u; l < L; ++l) {
                if (!touched[l]) continue;
                for (size_t c = 0u; c < NC; ++c) rt_.session().write_dram(c, 0u, slot_dram_[l], slots_[l].data(), TT_DS41_EXPERTS * 2u);
            }
            const auto t2 = std::chrono::steady_clock::now();
            pack_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            dma_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
            cold_dirty_ = true;
        }
        const double tot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        std::fprintf(stderr, "[ds41-pf-warm] %zu swaps in %.1f ms (pack %.1f, dma %.1f)\n", n_do, tot, pack_ms, dma_ms);
    }

    // The prefill buffers (D3-5b-6), sized for kPfChunk tokens, after the decode weights:
    // the states, one pool shared by the Engram's / attention's / MoE's gathered buffers (never live together), the
    // pass-interleaved ds41_pf_mm inputs, the embedding rows (token-interleaved), the window latents; small arrays on channel 0.
    struct PfBufs {
        uint32_t h = 0, pool = 0, xn = 0, xq = 0, woa_x = 0, wob_x = 0, engram_x[2] = {0, 0}, embed = 0, lat = 0;
        uint32_t pre = 0, par = 0, gate = 0, ixw = 0, picks = 0, dump = 0, desc = 0, xr = 0, yc = 0, sel = 0;
        uint32_t rope_plain = 0, rope_yarn = 0, hist = 0;
        bool ok = false;
    } pf_;

    void alloc_prefill() {
        constexpr uint32_t C = kPfChunk, D = TT_DS41_DIM, ppc = (C / 32u + 7u) / 8u;   // passes a channel
        pf_.h = rt_.alloc_dram_all_ch(10u * C * 1024u);
        const uint32_t eng = 4u * 50u * C * 64u;
        const uint32_t att = (4u * 6u + 64u + 4u * 16u + 4u * 10u) * C * 64u;
        const uint32_t moe = 12u * C * 64u + 4u * (C / 8u) * 8192u + 4u * 10u * C * 64u;
        pf_.pool = rt_.alloc_dram_all_ch(std::max(eng, std::max(att, moe)));
        pf_.xn = rt_.alloc_dram_all_ch(ppc * D * 64u);
        pf_.xq = rt_.alloc_dram_all_ch(ppc * TT_DS41_Q_LORA * 64u);
        pf_.woa_x = rt_.alloc_dram_all_ch(2u * ppc * 4096u * 64u);
        pf_.wob_x = rt_.alloc_dram_all_ch(ppc * 8192u * 64u);
        for (uint32_t k = 0; k < 2u; ++k) pf_.engram_x[k] = rt_.alloc_dram_all_ch(ppc * TT_DS41_ENGRAM_IN * 64u);
        pf_.embed = rt_.alloc_dram_all_ch((C / 8u) * D * 4u);
        pf_.lat = rt_.alloc_dram_all_ch(((127u + C + 7u) / 8u) * 1024u);
        pf_.xr = rt_.alloc_dram_all_ch((C / 8u) * D * 2u);                // the cold stages' token rows, token-interleaved
        pf_.yc = rt_.alloc_dram_all_ch((C / 8u) * 6u * 5120u);           // each cold pick's down output
        pf_.sel = rt_.alloc_dram_all_ch(4u * (((C + 7u) / 8u + 3u) / 4u) * 2048u);   // the selections (ds41_pf_sel_shard), gathered
        pf_.rope_plain = rt_.alloc_dram_all_ch(((C + 7u) / 8u) * 256u);  // Phase 2B: chunk-relative RoPE (1 MB fixed to 1M+)
        pf_.rope_yarn = rt_.alloc_dram_all_ch(((C + 1u + 7u) / 8u) * 256u);
        pf_.pre = rt_.alloc_dram_ch0(C * 16u);
        pf_.par = rt_.alloc_dram_ch0(C * 128u);
        pf_.gate = rt_.alloc_dram_ch0(C * 16u);
        pf_.ixw = rt_.alloc_dram_ch0(C * 128u);
        pf_.picks = rt_.alloc_dram_ch0(C * 128u);
        pf_.dump = rt_.alloc_dram_ch0(TT_DS41_LAYERS * TT_DS41_HC * D * 4u);
        pf_.hist = rt_.alloc_dram_ch0(TT_DS41_LAYERS * TT_DS41_EXPERTS * 4u);
        pf_.desc = rt_.alloc_dram_ch0(256u);
        pf_.ok = true;
        std::fprintf(stderr, "[ds41] prefill buffers for %u tokens: DRAM %u MB a chip used\n", C, rt_.dram_used_mb());
    }

    std::vector<int64_t> i64(const std::string &name) const {
        const TtqRecord &r = rec(name);
        std::vector<int64_t> v(r.size / 8u);
        std::memcpy(v.data(), bytes(r), r.size);
        return v;
    }

    // ------------------------------------------------------------------------------------------------ per token
    // ds_ref.EngramHasher.ids for one position: the table rows [2][24] of the n-grams ending at pos.
    void engram_rows(const std::vector<int32_t> &hist, uint32_t pos, int64_t rows[2][TT_DS41_ENGRAM_ROWS]) const {
        const int64_t pad = tmap_.at(pad_id_);
        std::vector<int64_t> toks(ngram_);
        for (uint32_t s = 0; s < ngram_; ++s) toks[s] = (pos >= s) ? tmap_.at(size_t(hist.at(pos - s))) : pad;
        for (uint32_t L = 0; L < 2u; ++L) {
            uint64_t rolling = uint64_t(toks[0]) * uint64_t(mult_[L * ngram_]);
            for (uint32_t k = 1; k < ngram_; ++k) {
                rolling ^= uint64_t(toks[k]) * uint64_t(mult_[L * ngram_ + k]);
                for (uint32_t h = 0; h < eheads_; ++h) {
                    const uint32_t col = (k - 1u) * eheads_ + h;
                    const int64_t p = primes_[L * (ngram_ - 1u) * eheads_ + col];
                    int64_t r = int64_t(rolling) % p;
                    if (r < 0) r += p;
                    rows[L][col] = r + offs_[L * (ngram_ - 1u) * eheads_ + col];
                }
            }
        }
    }

    void write_inputs(const std::vector<int32_t> &hist, uint32_t pos) {
        constexpr uint32_t D = TT_DS41_DIM;
        const uint32_t tok = uint32_t(hist.at(pos));
        const size_t rb = embd_rb_ ? embd_rb_ : (embd_rb_ = ds41_ggml_row_bytes(embd_->type, D));
        if (emb_buf_.size() != D) emb_buf_.resize(D);
        if (eng_buf_.size() != 2u * TT_DS41_ENGRAM_IN) eng_buf_.resize(2u * TT_DS41_ENGRAM_IN);
        int64_t rows[2][TT_DS41_ENGRAM_ROWS];
        engram_rows(hist, pos, rows);
        // Phase 3: parallelize embedding + 48 Engram dequants across the warm lock-free pool (zero mallocs, < 0.1 ms)
        struct InCtx {
            const Engine *self;
            uint32_t tok;
            size_t rb;
            const int64_t (*rows)[TT_DS41_ENGRAM_ROWS];
            float *emb;
            uint16_t *eng;
        } ctx{this, tok, rb, rows, emb_buf_.data(), eng_buf_.data()};
        ds41_lane_pool_run(lane_pool_, [](uint32_t t, uint32_t nt, void *p) {
            const auto &c = *static_cast<const InCtx *>(p);
            if (t == 0u) {
                ds41_dequant(c.self->embd_->type, c.self->embd_->data + size_t(c.tok) * c.rb, c.emb, TT_DS41_DIM);
            }
            constexpr uint32_t kTot = 2u * TT_DS41_ENGRAM_ROWS;            // 48 Engram rows
            float row[TT_DS41_ENGRAM_DIM];
            const uint32_t i0 = kTot * t / nt, i1 = kTot * (t + 1u) / nt;
            for (uint32_t idx = i0; idx < i1; ++idx) {
                const uint32_t L = idx / TT_DS41_ENGRAM_ROWS, j = idx % TT_DS41_ENGRAM_ROWS;
                ds41_dequant(c.self->etab_type_[L], c.self->etab_data_[L] + size_t(c.rows[L][j]) * c.self->etab_rb_[L], row, TT_DS41_ENGRAM_DIM);
                uint16_t *dst = c.eng + L * TT_DS41_ENGRAM_IN + j * TT_DS41_ENGRAM_DIM;
                for (uint32_t d = 0u; d < TT_DS41_ENGRAM_DIM; ++d) dst[d] = q38_f32_to_bf16(row[d]);
            }
        }, &ctx);
        float rope3[3u * TT_DS41_ROPE_DIM];
        fill_rope_row(pos, false, rope3);
        fill_rope_row(pos, true, rope3 + TT_DS41_ROPE_DIM);
        fill_rope_row(pos > 0u ? pos - 1u : 0u, true, rope3 + 2u * TT_DS41_ROPE_DIM);
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
            rt_.session().write_dram(c, 0u, embed_in_, emb_buf_.data(), D * 4u);
            rt_.session().write_dram(c, 0u, engram_in_, eng_buf_.data(), eng_buf_.size() * 2u);
            rt_.session().write_dram(c, 0u, rope_in_, rope3, sizeof(rope3));
        }
    }

    // TT_DS41_OP_FORWARD with the CPU lane served while it runs.
    void run_forward(uint32_t pos, uint32_t flags, BmStatus &st0, uint32_t slot = 0u) {
        ++seq_;
        while (seq_ == 0u || seq_ == 0xB007B472u || seq_ == TT_BM_OP_STOP) ++seq_;
        BmCmd cmd{};
        cmd.seq = seq_;
        cmd.op = TT_DS41_OP_FORWARD;
        cmd.rows = 1u;
        cmd.arg0 = gdesc_;
        cmd.arg1 = pos;
        cmd.arg2 = flags;
        cmd.flags = (prof_on_ ? TT_DS41_CMD_PROF : 0u) | ((slot & TT_DS41_CMD_SLOT_MASK) << TT_DS41_CMD_SLOT_SHIFT);
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
            rt_.session().write_root_l1(c, TT_BM_L1_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u, sizeof(cmd) - 4u);
        }
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) rt_.session().write_root_l1_u32(c, TT_BM_L1_CMD_ADDR, cmd.seq);
        lane_ms_ = 0.0;
        lane_records_ = 0u;
        lane_experts_ = 0u;
        lane_read_ms_ = lane_compute_ms_ = lane_write_ms_ = 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t poll_i = 0u;
        const bool fast_mbox = (flags & TT_DS41_FWD_LANE) != 0u && lane_mbox_.pinned && lane_mbox_.iova != 0u;
        for (;;) {
            if (flags & TT_DS41_FWD_LANE) serve_lane(cmd.seq);
            // Phase 3: when polling pinned host mailbox in CPU cache, throttle BAR STATUS checks (~1 us) to keep PCIe bus quiet
            if (!fast_mbox || (++poll_i & 127u) == 0u) {
                if (rt_.session().read_root_l1_u32(0u, TT_BM_L1_STATUS_ADDR) == cmd.seq) {
                    bool done = true;
                    for (size_t c = 1; c < TT_DS41_CHIPS; ++c) done = done && rt_.session().read_root_l1_u32(c, TT_BM_L1_STATUS_ADDR) == cmd.seq;
                    if (done) break;
                }
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 120.0) {
                    throw std::runtime_error("ds41: forward timed out at position " + std::to_string(pos));
                }
            }
        }
        const double fwd_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        rt_.session().read_root_l1(0u, TT_BM_L1_STATUS_ADDR, &st0, sizeof(st0));
        if (prof_on_) {
            ProfAcc &a = prof_.dec[Profile::bucket(pos)];
            prof_collect(a, fwd_ms, false);
            a.lane_records += lane_records_;
            a.lane_experts += lane_experts_;
            a.lane_ms += lane_ms_;
            a.lane_read_ms += lane_read_ms_;
            a.lane_compute_ms += lane_compute_ms_;
            a.lane_write_ms += lane_write_ms_;
        }
    }

    // D5-0: chip 0's root bins (and in the prefill its helpers' bins) into a, with the command's host time
    void prof_collect(ProfAcc &a, double host_ms, bool helpers) {
        std::vector<uint64_t> raw(TT_DS41_PROF_BYTES / 8u);
        rt_.session().read_root_l1(0u, TT_DS41_L1_PROF_ADDR, raw.data(), TT_DS41_PROF_BYTES);
        ++a.n;
        a.host_ms += host_ms;
        a.dev_cycles += raw[1] - raw[0];
        for (size_t i = 0; i < a.bins.size(); ++i) a.bins[i] += raw[TT_DS41_PROF_BINS_OFF / 8u + i];
        if (helpers) {
            const uint32_t nh = rt_.num_helpers();
            a.hbins.resize(size_t(nh) * TT_DS41_PROF_HBINS, 0u);
            uint64_t hb[TT_DS41_PROF_HBINS];
            for (uint32_t h = 0; h < nh; ++h) {
                rt_.session().read_l1(0u, rt_.helper_coord(0u, h), TT_DS41_L1_PROF_ADDR, hb, sizeof(hb));
                for (uint32_t i = 0; i < TT_DS41_PROF_HBINS; ++i) a.hbins[size_t(h) * TT_DS41_PROF_HBINS + i] += hb[i];
            }
        }
    }

    void serve_lane(uint32_t seq) {
        uint32_t hdr[16];
        const bool use_mbox = lane_mbox_.pinned && lane_mbox_.iova != 0u;
        if (use_mbox) {
            const uint32_t raw = *reinterpret_cast<const volatile uint32_t *>(lane_mbox_.va);
            const bool is_b = (raw & 0x80000000u) != 0u;
            const uint32_t t = raw & 0x7FFFFFFFu;
            if (raw == last_tag_ || (t >> 6) != (seq & (is_b ? 0x01FFFFFFu : 0x03FFFFFFu))) return;
            std::atomic_thread_fence(std::memory_order_acquire);
            std::memcpy(hdr, lane_mbox_.va, 64u);
        } else {
            rt_.session().read_dram(0u, 0u, lane_rec_, hdr, 64u);
            const uint32_t raw = hdr[0];
            const bool is_b = (raw & 0x80000000u) != 0u;
            const uint32_t t = raw & 0x7FFFFFFFu;
            if (raw == last_tag_ || (t >> 6) != (seq & (is_b ? 0x01FFFFFFu : 0x03FFFFFFu))) return;
        }
        const uint32_t raw_tag = hdr[0];
        const bool is_batch = (raw_tag & 0x80000000u) != 0u;
        const uint32_t tag = raw_tag & 0x7FFFFFFFu;
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t layer = hdr[1];
        if (layer >= TT_DS41_LAYERS) throw std::runtime_error("ds41: lane record for layer " + std::to_string(layer));
        const auto &le = lane_[layer];
        const size_t row13 = ds41_ggml_row_bytes(le.g->type, int64_t(le.g->shape[0]));
        const size_t row2 = ds41_ggml_row_bytes(le.d->type, int64_t(le.d->shape[0]));

        if (is_batch) {
            const uint32_t T = hdr[2];
            if (T == 0u || T > TT_DS41_MAX_VER) throw std::runtime_error("ds41: batch lane T out of range");
            uint32_t pks[TT_DS41_MAX_VER * 16u];
            constexpr size_t kXActB = size_t(TT_DS41_DIM / 16u) * 256u;  // 81,920 B: [320 kt][8][16] BF16
            if (lane_xb_.size() < kXActB / 2u) lane_xb_.resize(kXActB / 2u);
            if (lane_x_.size() < size_t(T) * TT_DS41_DIM) lane_x_.resize(size_t(T) * TT_DS41_DIM);
            if (lane_y_.size() < size_t(T) * TT_DS41_DIM) lane_y_.resize(size_t(T) * TT_DS41_DIM);
            if (use_mbox) {
                std::memcpy(pks, lane_mbox_.va + 64u, size_t(T) * 64u);
                std::memcpy(lane_xb_.data(), lane_mbox_.va + 1024u, kXActB);
            } else {
                rt_.session().read_dram(0u, 0u, lane_rec_ + 64u, pks, size_t(T) * 64u);
                rt_.session().read_dram(0u, 0u, lane_rec_ + 1024u, lane_xb_.data(), kXActB);
            }
            const float *xs[TT_DS41_MAX_VER];
            float *ys[TT_DS41_MAX_VER];
            for (uint32_t t = 0u; t < T; ++t) {
                float *xt = lane_x_.data() + size_t(t) * TT_DS41_DIM;
                float *yt = lane_y_.data() + size_t(t) * TT_DS41_DIM;
                xs[t] = xt;
                ys[t] = yt;
                for (uint32_t kt = 0u; kt < TT_DS41_DIM / 16u; ++kt) {
                    const uint16_t *src = lane_xb_.data() + (kt * 8u + t) * 16u;
                    for (uint32_t d = 0u; d < 16u; ++d) {
                        xt[kt * 16u + d] = q38_bf16_to_f32(src[d]);
                        yt[kt * 16u + d] = 0.0f;
                    }
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            // Build ascending unique missed experts across all T tokens
            Ds41LaneBatchExpert uniq[TT_DS41_TOP_K * TT_DS41_MAX_VER];
            uint32_t uniq_id[TT_DS41_TOP_K * TT_DS41_MAX_VER];
            uint32_t nu = 0u, n_picks = 0u;
            for (uint32_t t = 0u; t < T; ++t) {
                const uint32_t *r = pks + t * 16u;
                for (uint32_t q = 0u; q < TT_DS41_TOP_K; ++q) {
                    const uint32_t e = r[1u + q];
                    if (opt_.adapt_every > 0u && e < TT_DS41_EXPERTS) lfu_[layer][e] += 1.0f;
                    if (!(slots_[layer][e] & TT_DS41_SLOT_MISS)) continue;
                    float w = 0.0f;
                    std::memcpy(&w, &r[7u + q], 4u);
                    ++n_picks;
                    uint32_t pos = 0u;
                    while (pos < nu && uniq_id[pos] < e) ++pos;
                    if (pos < nu && uniq_id[pos] == e) {
                        const uint32_t k = uniq[pos].tok_count++;
                        uniq[pos].tok_idx[k] = t;
                        uniq[pos].tok_wt[k] = w;
                    } else {
                        for (uint32_t j = nu; j > pos; --j) {
                            uniq[j] = uniq[j - 1u];
                            uniq_id[j] = uniq_id[j - 1u];
                        }
                        uniq_id[pos] = e;
                        uniq[pos].exp = Ds41LaneExpert{
                            reinterpret_cast<const uint8_t *>(le.g->data) + size_t(e) * TT_DS41_MOE_INTER * row13,
                            reinterpret_cast<const uint8_t *>(le.u->data) + size_t(e) * TT_DS41_MOE_INTER * row13,
                            reinterpret_cast<const uint8_t *>(le.d->data) + size_t(e) * TT_DS41_DIM * row2, le.g->type, le.d->type, nullptr};
                        uniq[pos].tok_count = 1u;
                        uniq[pos].tok_idx[0] = t;
                        uniq[pos].tok_wt[0] = w;
                        ++nu;
                    }
                }
            }
            ds41_lane_layer_batch(lane_pool_, uniq, nu, xs, T, clamp_.at(layer), ys);
            lane_experts_ += n_picks;
            const auto t2 = std::chrono::steady_clock::now();
            // Pack chip-major [4 chips][T][1280] F32 and write to each chip's ver_.lane_out + LANE_SEQ in parallel across 4 chips
            if (ver_lane_tx_.size() < size_t(TT_DS41_CHIPS) * T * TT_DS41_DIM_CHIP) {
                ver_lane_tx_.resize(size_t(TT_DS41_CHIPS) * T * TT_DS41_DIM_CHIP);
            }
            for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
                for (uint32_t t = 0u; t < T; ++t) {
                    std::memcpy(ver_lane_tx_.data() + (c * T + t) * TT_DS41_DIM_CHIP,
                                ys[t] + c * TT_DS41_DIM_CHIP, TT_DS41_DIM_CHIP * 4u);
                }
            }
            struct TxCtx {
                Engine *self;
                uint32_t T, tag;
            } txc{this, T, tag};
            ds41_lane_pool_run(lane_pool_, [](uint32_t tid, uint32_t /*nt*/, void *p) {
                if (tid >= TT_DS41_CHIPS) return;
                auto &x = *static_cast<TxCtx *>(p);
                const size_t c = tid;
                x.self->rt_.session().write_dram(c, 0u, x.self->ver_.lane_out,
                                                 x.self->ver_lane_tx_.data() + c * x.T * TT_DS41_DIM_CHIP,
                                                 size_t(x.T) * TT_DS41_DIM_CHIP * 4u);
                x.self->rt_.session().write_root_l1_u32(c, TT_DS41_L1_LANE_SEQ_ADDR, x.tag);
            }, &txc);
            last_tag_ = raw_tag;
            ++lane_records_;
            const auto t3 = std::chrono::steady_clock::now();
            lane_ms_ += std::chrono::duration<double, std::milli>(t3 - t0).count();
            lane_read_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
            lane_compute_ms_ += std::chrono::duration<double, std::milli>(t2 - t1).count();
            lane_write_ms_ += std::chrono::duration<double, std::milli>(t3 - t2).count();
            return;
        }

        if (lane_xb_.size() < TT_DS41_DIM) lane_xb_.resize(TT_DS41_DIM);
        if (lane_x_.size() < TT_DS41_DIM) lane_x_.resize(TT_DS41_DIM);
        if (lane_y_.size() < TT_DS41_DIM) lane_y_.resize(TT_DS41_DIM);
        if (use_mbox) {
            std::memcpy(lane_xb_.data(), lane_mbox_.va + 64u, TT_DS41_DIM * 2u);
        } else {
            rt_.session().read_dram(0u, 0u, lane_rec_ + 64u, lane_xb_.data(), TT_DS41_DIM * 2u);
        }
        for (uint32_t i = 0; i < TT_DS41_DIM; ++i) {
            lane_x_[i] = q38_bf16_to_f32(lane_xb_[i]);
            lane_y_[i] = 0.0f;
        }
        const auto t1 = std::chrono::steady_clock::now();
        // D5-2 / Phase 3: the record's missed experts (ascending id) on the warm AVX-512 lock-free pool
        Ds41LaneExpert exs[TT_DS41_TOP_K];
        float wts[TT_DS41_TOP_K];
        uint32_t nx = 0u;
        for (uint32_t j = 0; j < TT_DS41_TOP_K; ++j) {
            const uint32_t e = hdr[3 + j];
            if (opt_.adapt_every > 0u && e < TT_DS41_EXPERTS) lfu_[layer][e] += 1.0f;   // Phase 3B: track all 6 routed experts (hits + misses)
            if (!(slots_[layer][e] & TT_DS41_SLOT_MISS)) continue;
            std::memcpy(&wts[nx], &hdr[9 + j], 4);
            // Phase 2B: arenas_ is the 2-slot prefill staging buffer, so decode CPU lane reads directly from mmap'd pack pages
            Ds41LaneExpert ex{reinterpret_cast<const uint8_t *>(le.g->data) + size_t(e) * TT_DS41_MOE_INTER * row13,
                              reinterpret_cast<const uint8_t *>(le.u->data) + size_t(e) * TT_DS41_MOE_INTER * row13,
                              reinterpret_cast<const uint8_t *>(le.d->data) + size_t(e) * TT_DS41_DIM * row2, le.g->type, le.d->type, nullptr};
            exs[nx++] = ex;
        }
        ds41_lane_layer(lane_pool_, exs, wts, nx, lane_x_.data(), clamp_.at(layer), lane_y_.data());
        lane_experts_ += nx;
        const auto t2 = std::chrono::steady_clock::now();
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
            rt_.session().write_root_l1(c, TT_DS41_L1_LANE_P3_ADDR, lane_y_.data() + c * TT_DS41_DIM_CHIP, TT_DS41_DIM_CHIP * 4u);
            rt_.session().write_root_l1_u32(c, TT_DS41_L1_LANE_SEQ_ADDR, tag);
        }
        last_tag_ = raw_tag;
        ++lane_records_;
        const auto t3 = std::chrono::steady_clock::now();
        lane_ms_ += std::chrono::duration<double, std::milli>(t3 - t0).count();
        lane_read_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
        lane_compute_ms_ += std::chrono::duration<double, std::milli>(t2 - t1).count();
        lane_write_ms_ += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }

    // Wave 2-1: multi-token verify DRAM scratch (~3.9 MB/chip on ch 0, allocated lazily on first verify_window call).
    struct VerBufs {
        uint32_t desc = 0, embed = 0, engram = 0, rope = 0, ring_bak = 0, cmp_snap = 0;
        uint32_t tap = 0, logits = 0, q_scr = 0, o_scr = 0, cmask = 0, lane_out = 0, ixq_scr = 0, score_scr = 0;
        uint32_t last_T = 0;
        bool ok = false;
    } ver_;

    void alloc_verify() {
        constexpr uint32_t V = TT_DS41_MAX_VER;
        ver_.desc = rt_.alloc_dram_ch0(sizeof(Ds41VerifyDesc));
        ver_.embed = rt_.alloc_dram_ch0(V * TT_DS41_DIM * 4u);
        ver_.engram = rt_.alloc_dram_ch0(2u * V * TT_DS41_ENGRAM_IN * 2u);
        ver_.rope = rt_.alloc_dram_ch0(V * 3u * TT_DS41_ROPE_DIM * 4u);
        ver_.ring_bak = rt_.alloc_dram_ch0(TT_DS41_LAYERS * V * 1024u);
        ver_.cmp_snap = rt_.alloc_dram_ch0(TT_DS41_LAYERS * V * TT_DS41_CMP_STATE_BYTES);
        ver_.tap = rt_.alloc_dram_ch0(V * 3u * TT_DS41_DIM * 4u);
        ver_.logits = rt_.alloc_dram_ch0(V * TT_DS41_VOCAB_CHIP * 4u);
        ver_.q_scr = rt_.alloc_dram_ch0(V * TT_DS41_HEADS_CHIP * TT_DS41_HEAD_DIM * 4u);
        ver_.o_scr = rt_.alloc_dram_all_ch(2u * 7u * V * 2048u);           // 8-ch PV partials: [2 slices/ch][<=7 blks][V][2 KB] (1.31 MiB)
        ver_.cmask = rt_.alloc_dram_ch0(V * TT_DS41_CAND_BLOCKS * 4u);
        ver_.lane_out = rt_.alloc_dram_ch0(V * TT_DS41_DIM_CHIP * 4u);
        ver_.ixq_scr = rt_.alloc_dram_ch0(V * 16384u);
        ver_.score_scr = rt_.alloc_dram_all_ch(V * score_ch_bytes_);
        ver_.ok = true;
    }

    void write_verify_inputs(const std::vector<int32_t> &hist, uint32_t p0, uint32_t T, bool backup, bool capture_taps, bool save_logits,
                             uint32_t slot = 0u) {
        constexpr uint32_t D = TT_DS41_DIM;
        const size_t rb = embd_rb_ ? embd_rb_ : (embd_rb_ = ds41_ggml_row_bytes(embd_->type, D));
        if (ver_emb_buf_.size() < size_t(T) * D) ver_emb_buf_.resize(size_t(T) * D);
        if (ver_eng_buf_.size() < 2u * size_t(T) * TT_DS41_ENGRAM_IN) ver_eng_buf_.resize(2u * size_t(T) * TT_DS41_ENGRAM_IN);
        int64_t rows[TT_DS41_MAX_VER][2][TT_DS41_ENGRAM_ROWS];
        for (uint32_t t = 0u; t < T; ++t) engram_rows(hist, p0 + t, rows[t]);
        struct VInCtx {
            const Engine *self;
            const std::vector<int32_t> *hist;
            uint32_t p0, T;
            size_t rb;
            const int64_t (*rows)[2][TT_DS41_ENGRAM_ROWS];
            float *emb;
            uint16_t *eng;
        } ctx{this, &hist, p0, T, rb, rows, ver_emb_buf_.data(), ver_eng_buf_.data()};
        ds41_lane_pool_run(lane_pool_, [](uint32_t tid, uint32_t nt, void *p) {
            const auto &c = *static_cast<const VInCtx *>(p);
            const uint32_t total_jobs = c.T + c.T * 2u * TT_DS41_ENGRAM_ROWS;
            const uint32_t j0 = total_jobs * tid / nt, j1 = total_jobs * (tid + 1u) / nt;
            float row[TT_DS41_ENGRAM_DIM];
            for (uint32_t j = j0; j < j1; ++j) {
                if (j < c.T) {
                    const uint32_t tok = uint32_t(c.hist->at(c.p0 + j));
                    ds41_dequant(c.self->embd_->type, c.self->embd_->data + size_t(tok) * c.rb, c.emb + size_t(j) * TT_DS41_DIM,
                                 TT_DS41_DIM);
                } else {
                    const uint32_t idx = j - c.T;
                    const uint32_t t = idx / (2u * TT_DS41_ENGRAM_ROWS);
                    const uint32_t rem = idx % (2u * TT_DS41_ENGRAM_ROWS);
                    const uint32_t L = rem / TT_DS41_ENGRAM_ROWS, r = rem % TT_DS41_ENGRAM_ROWS;
                    ds41_dequant(c.self->etab_type_[L], c.self->etab_data_[L] + size_t(c.rows[t][L][r]) * c.self->etab_rb_[L], row,
                                 TT_DS41_ENGRAM_DIM);
                    uint16_t *dst = c.eng + (size_t(L) * c.T + t) * TT_DS41_ENGRAM_IN + r * TT_DS41_ENGRAM_DIM;
                    for (uint32_t d = 0u; d < TT_DS41_ENGRAM_DIM; ++d) dst[d] = q38_f32_to_bf16(row[d]);
                }
            }
        }, &ctx);
        float rope_all[TT_DS41_MAX_VER * 3u * TT_DS41_ROPE_DIM];
        for (uint32_t t = 0u; t < T; ++t) {
            const uint32_t pos = p0 + t;
            float *rp = rope_all + t * 3u * TT_DS41_ROPE_DIM;
            fill_rope_row(pos, false, rp);
            fill_rope_row(pos, true, rp + TT_DS41_ROPE_DIM);
            fill_rope_row(pos > 0u ? pos - 1u : 0u, true, rp + 2u * TT_DS41_ROPE_DIM);
        }
        Ds41VerifyDesc vd{};
        vd.p0 = p0;
        vd.T = T;
        vd.ver_flags = (backup ? TT_DS41_VER_BACKUP : 0u) | (capture_taps ? TT_DS41_VER_TAPS : 0u) |
                       (save_logits ? TT_DS41_VER_SAVE_LOGITS : 0u);
        vd.n_layers = n_layers();
        vd.embed_dram = ver_.embed;
        vd.engram_dram = ver_.engram;
        vd.rope_dram = ver_.rope;
        vd.ring_bak_dram = ver_.ring_bak;
        vd.cmp_snap_dram = ver_.cmp_snap;
        vd.tap_dram = ver_.tap;
        vd.logits_dram = ver_.logits;
        vd.q_scr_dram = ver_.q_scr;
        vd.o_scr_dram = ver_.o_scr;
        vd.cmask_ver_dram = ver_.cmask;
        vd.lane_out_dram = ver_.lane_out;
        vd.ixq_scr_dram = ver_.ixq_scr;
        vd.base_slot = slot;
        vd.score_ver_dram = ver_.score_scr;
        vd.score_ver_stride = score_ch_bytes_;
        ver_.last_T = T;
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
            rt_.session().write_dram(c, 0u, ver_.embed, ver_emb_buf_.data(), size_t(T) * D * 4u);
            rt_.session().write_dram(c, 0u, ver_.engram, ver_eng_buf_.data(), 2u * size_t(T) * TT_DS41_ENGRAM_IN * 2u);
            rt_.session().write_dram(c, 0u, ver_.rope, rope_all, size_t(T) * 3u * TT_DS41_ROPE_DIM * 4u);
            rt_.session().write_dram(c, 0u, ver_.desc, &vd, sizeof(vd));
        }
    }

    // D4b: prepare per-user embeddings, Engram rows, RoPE, and multi-slot Ds41VerifyDesc for B = 1..4 distinct user slots.
    void write_batch_inputs(const std::vector<int32_t> *const *hists, const uint32_t *slots, const uint32_t *positions, uint32_t B,
                            bool save_logits, bool capture_taps = false) {
        constexpr uint32_t D = TT_DS41_DIM;
        const size_t rb = embd_rb_ ? embd_rb_ : (embd_rb_ = ds41_ggml_row_bytes(embd_->type, D));
        if (ver_emb_buf_.size() < size_t(B) * D) ver_emb_buf_.resize(size_t(B) * D);
        if (ver_eng_buf_.size() < 2u * size_t(B) * TT_DS41_ENGRAM_IN) ver_eng_buf_.resize(2u * size_t(B) * TT_DS41_ENGRAM_IN);
        int64_t rows[TT_DS41_MAX_VER][2][TT_DS41_ENGRAM_ROWS];
        for (uint32_t t = 0u; t < B; ++t) engram_rows(*hists[t], positions[t], rows[t]);
        struct BInCtx {
            const Engine *self;
            const std::vector<int32_t> *const *hists;
            const uint32_t *positions;
            uint32_t B;
            size_t rb;
            const int64_t (*rows)[2][TT_DS41_ENGRAM_ROWS];
            float *emb;
            uint16_t *eng;
        } ctx{this, hists, positions, B, rb, rows, ver_emb_buf_.data(), ver_eng_buf_.data()};
        ds41_lane_pool_run(lane_pool_, [](uint32_t tid, uint32_t nt, void *p) {
            const auto &c = *static_cast<const BInCtx *>(p);
            const uint32_t total_jobs = c.B + c.B * 2u * TT_DS41_ENGRAM_ROWS;
            const uint32_t j0 = total_jobs * tid / nt, j1 = total_jobs * (tid + 1u) / nt;
            float row[TT_DS41_ENGRAM_DIM];
            for (uint32_t j = j0; j < j1; ++j) {
                if (j < c.B) {
                    const uint32_t tok = uint32_t(c.hists[j]->at(c.positions[j]));
                    ds41_dequant(c.self->embd_->type, c.self->embd_->data + size_t(tok) * c.rb, c.emb + size_t(j) * TT_DS41_DIM,
                                 TT_DS41_DIM);
                } else {
                    const uint32_t idx = j - c.B;
                    const uint32_t t = idx / (2u * TT_DS41_ENGRAM_ROWS);
                    const uint32_t rem = idx % (2u * TT_DS41_ENGRAM_ROWS);
                    const uint32_t L = rem / TT_DS41_ENGRAM_ROWS, r = rem % TT_DS41_ENGRAM_ROWS;
                    ds41_dequant(c.self->etab_type_[L], c.self->etab_data_[L] + size_t(c.rows[t][L][r]) * c.self->etab_rb_[L], row,
                                 TT_DS41_ENGRAM_DIM);
                    uint16_t *dst = c.eng + (size_t(L) * c.B + t) * TT_DS41_ENGRAM_IN + r * TT_DS41_ENGRAM_DIM;
                    for (uint32_t d = 0u; d < TT_DS41_ENGRAM_DIM; ++d) dst[d] = q38_f32_to_bf16(row[d]);
                }
            }
        }, &ctx);
        float rope_all[TT_DS41_MAX_VER * 3u * TT_DS41_ROPE_DIM];
        for (uint32_t t = 0u; t < B; ++t) {
            const uint32_t pos = positions[t];
            float *rp = rope_all + t * 3u * TT_DS41_ROPE_DIM;
            fill_rope_row(pos, false, rp);
            fill_rope_row(pos, true, rp + TT_DS41_ROPE_DIM);
            fill_rope_row(pos > 0u ? pos - 1u : 0u, true, rp + 2u * TT_DS41_ROPE_DIM);
        }
        Ds41VerifyDesc vd{};
        vd.p0 = 0u;
        vd.T = B;
        vd.ver_flags = TT_DS41_VER_MULTI | (save_logits ? TT_DS41_VER_SAVE_LOGITS : 0u) |
                       (capture_taps ? TT_DS41_VER_TAPS : 0u);
        vd.n_layers = n_layers();
        vd.embed_dram = ver_.embed;
        vd.engram_dram = ver_.engram;
        vd.rope_dram = ver_.rope;
        vd.ring_bak_dram = ver_.ring_bak;
        vd.cmp_snap_dram = ver_.cmp_snap;
        vd.tap_dram = ver_.tap;
        vd.logits_dram = ver_.logits;
        vd.q_scr_dram = ver_.q_scr;
        vd.o_scr_dram = ver_.o_scr;
        vd.cmask_ver_dram = ver_.cmask;
        vd.lane_out_dram = ver_.lane_out;
        vd.ixq_scr_dram = ver_.ixq_scr;
        for (uint32_t t = 0u; t < B; ++t) {
            vd.tok_pos[t] = positions[t];
            vd.tok_slot[t] = slots[t];
        }
        ver_.last_T = B;
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
            rt_.session().write_dram(c, 0u, ver_.embed, ver_emb_buf_.data(), size_t(B) * D * 4u);
            rt_.session().write_dram(c, 0u, ver_.engram, ver_eng_buf_.data(), 2u * size_t(B) * TT_DS41_ENGRAM_IN * 2u);
            rt_.session().write_dram(c, 0u, ver_.rope, rope_all, size_t(B) * 3u * TT_DS41_ROPE_DIM * 4u);
            rt_.session().write_dram(c, 0u, ver_.desc, &vd, sizeof(vd));
        }
    }

    void run_verify(uint32_t p0, uint32_t T, uint32_t flags, BmStatus &st0) {
        ++seq_;
        while (seq_ == 0u || seq_ == 0xB007B472u || seq_ == TT_BM_OP_STOP) ++seq_;
        BmCmd cmd{};
        cmd.seq = seq_;
        cmd.op = TT_DS41_OP_FORWARD_VERIFY;
        cmd.rows = T;
        cmd.arg0 = gdesc_;
        cmd.arg1 = ver_.desc;
        cmd.arg2 = flags;
        cmd.flags = prof_on_ ? TT_DS41_CMD_PROF : 0u;
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
            rt_.session().write_root_l1(c, TT_BM_L1_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u, sizeof(cmd) - 4u);
        }
        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) rt_.session().write_root_l1_u32(c, TT_BM_L1_CMD_ADDR, cmd.seq);
        lane_ms_ = 0.0;
        lane_records_ = 0u;
        lane_experts_ = 0u;
        lane_read_ms_ = lane_compute_ms_ = lane_write_ms_ = 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t poll_i = 0u;
        const bool fast_mbox = (flags & TT_DS41_FWD_LANE) != 0u && lane_mbox_.pinned && lane_mbox_.iova != 0u;
        for (;;) {
            if (flags & TT_DS41_FWD_LANE) serve_lane(cmd.seq);
            if (!fast_mbox || (++poll_i & 127u) == 0u) {
                if (rt_.session().read_root_l1_u32(0u, TT_BM_L1_STATUS_ADDR) == cmd.seq) {
                    bool done = true;
                    for (size_t c = 1; c < TT_DS41_CHIPS; ++c) done = done && rt_.session().read_root_l1_u32(c, TT_BM_L1_STATUS_ADDR) == cmd.seq;
                    if (done) break;
                }
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 120.0) {
                    throw std::runtime_error("ds41: verify timed out at position " + std::to_string(p0));
                }
            }
        }
        const double fwd_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        rt_.session().read_root_l1(0u, TT_BM_L1_STATUS_ADDR, &st0, sizeof(st0));
        if (prof_on_) {
            ProfAcc &a = prof_.dec[Profile::bucket(p0)];
            prof_collect(a, fwd_ms, false);
            a.lane_records += lane_records_;
            a.lane_experts += lane_experts_;
            a.lane_ms += lane_ms_;
            a.lane_read_ms += lane_read_ms_;
            a.lane_compute_ms += lane_compute_ms_;
            a.lane_write_ms += lane_write_ms_;
        }
    }

    // Wave 2-2: DSpark drafter DRAM scratch & GGUF loader (dense + markov_w2 in GDDR6 ~195 MB/chip; 384 experts + markov_w1 in pinned RAM).
    struct DsparkBufs {
        uint32_t desc = 0, embed = 0, rope = 0, logits = 0, x_scr = 0, q_scr = 0, o_scr = 0, pf_tap = 0, host_tap = 0;
        uint32_t ring_dram[TT_DS41_DSPARK_BLOCKS] = {};
        uint32_t block_size = TT_DS41_DSPARK_MAX_T, noise_tok = TT_DS41_DSPARK_NOISE_TOK;
        bool ok = false;
    } dspark_;

    void load_dspark() {
        constexpr uint32_t D = TT_DS41_DIM, I = TT_DS41_MOE_INTER, NC = TT_DS41_CHIPS;
        const auto t0 = std::chrono::steady_clock::now();
        GgufFile gf(opt_.dspark_path.c_str());
        auto req = [&](const std::string &name) -> const GgufTensor & {
            const GgufTensor *t = gf.tensor(name);
            if (!t) throw std::runtime_error("ds41-dspark: missing tensor " + name);
            return *t;
        };
        auto read_f32 = [&](const std::string &name, size_t n) {
            const GgufTensor &t = req(name);
            std::vector<float> out(n);
            if (t.type == 0u) {
                std::memcpy(out.data(), t.data, n * 4u);
            } else {
                ds41_dequant(t.type, t.data, out.data(), int64_t(n));
            }
            return out;
        };
        if (gf.integer("dflash.block_count") != TT_DS41_DSPARK_BLOCKS ||
            gf.integer("dflash.expert_count") != TT_DS41_DSPARK_EXPERTS ||
            gf.integer("dflash.expert_used_count") != TT_DS41_DSPARK_TOPK ||
            gf.integer("dflash.embedding_length") != D || gf.integer("dflash.feed_forward_length") != I) {
            throw std::runtime_error("ds41-dspark: GGUF geometry does not match firmware");
        }
        const uint32_t gf_blk = uint32_t(gf.integer("dflash.block_size"));
        dspark_.block_size = std::max<uint32_t>(1u, std::min<uint32_t>(TT_DS41_DSPARK_MAX_T, std::min<uint32_t>(opt_.dspark_block, gf_blk)));
        dspark_.noise_tok = gf.find("tokenizer.ggml.mask_token_id") ? uint32_t(gf.integer("tokenizer.ggml.mask_token_id")) : TT_DS41_DSPARK_NOISE_TOK;
        const float d_eps = float(gf.number("dflash.attention.layer_norm_rms_epsilon"));
        const float d_hc_eps = float(gf.number("dflash.hyper_connection.epsilon"));
        const uint32_t d_hc_iters = uint32_t(gf.integer("dflash.hyper_connection.sinkhorn_iterations"));
        // Cache noise token's trunk embedding row
        dspark_noise_emb_.resize(D);
        const size_t erb = embd_rb_ ? embd_rb_ : (embd_rb_ = ds41_ggml_row_bytes(embd_->type, D));
        ds41_dequant(embd_->type, embd_->data + size_t(dspark_.noise_tok) * erb, dspark_noise_emb_.data(), D);

        // Parallel BFP8 strip packer for a GGUF matrix [N_total, K] split evenly across 4 chips (per_chip strips each)
        auto load_gguf_bfp8 = [&](const GgufTensor &t, uint32_t k, uint32_t per_chip) -> uint32_t {
            const uint32_t raw = k * 17u, sb = q38bm_rt::align64(raw);
            const size_t rb = ds41_ggml_row_bytes(t.type, k);
            const uint32_t total_s = NC * per_chip;
            std::vector<uint8_t> packed(size_t(total_s) * raw);
            struct Ctx { const GgufTensor *t; uint32_t k, total_s, raw; size_t rb; uint8_t *dst; } ctx{&t, k, total_s, raw, rb, packed.data()};
            ds41_lane_pool_run(lane_pool_, [](uint32_t tid, uint32_t nt, void *p) {
                const auto &c = *static_cast<const Ctx *>(p);
                std::vector<float> rows16(16u * c.k);
                const uint32_t s0 = c.total_s * tid / nt, s1 = c.total_s * (tid + 1u) / nt;
                for (uint32_t s = s0; s < s1; ++s) {
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        ds41_dequant(c.t->type, c.t->data + (size_t(s) * 16u + r) * c.rb, rows16.data() + r * c.k, c.k);
                    }
                    pack_bfp8_qstrip(rows16.data(), c.k, c.dst + size_t(s) * c.raw);
                }
            }, &ctx);
            const uint32_t base = alloc_strips(per_chip, sb);
            for (size_t c = 0; c < NC; ++c) put_strips(c, base, packed.data() + c * per_chip * raw, per_chip, raw, sb);
            return base;
        };

        // Pack 2 GGUF matrices concatenated per chip: [n0 strips from ta] + [n1 strips from tb]
        auto load_gguf_bfp8_pair = [&](const GgufTensor &ta, uint32_t n0, const GgufTensor &tb, uint32_t n1, uint32_t k) -> uint32_t {
            const uint32_t raw = k * 17u, sb = q38bm_rt::align64(raw), per = n0 + n1;
            const size_t rb0 = ds41_ggml_row_bytes(ta.type, k), rb1 = ds41_ggml_row_bytes(tb.type, k);
            std::vector<uint8_t> packed(size_t(NC) * per * raw);
            struct Ctx {
                const GgufTensor *t0, *t1;
                uint32_t n0, n1, k, raw, per;
                size_t rb0, rb1;
                uint8_t *dst;
            } ctx{&ta, &tb, n0, n1, k, raw, per, rb0, rb1, packed.data()};
            ds41_lane_pool_run(lane_pool_, [](uint32_t tid, uint32_t nt, void *p) {
                const auto &c = *static_cast<const Ctx *>(p);
                std::vector<float> rows16(16u * c.k);
                const uint32_t tot = TT_DS41_CHIPS * c.per;
                const uint32_t j0 = tot * tid / nt, j1 = tot * (tid + 1u) / nt;
                for (uint32_t j = j0; j < j1; ++j) {
                    const uint32_t ch = j / c.per, ls = j % c.per;
                    const bool is1 = ls >= c.n0;
                    const GgufTensor *tt = is1 ? c.t1 : c.t0;
                    const size_t rb = is1 ? c.rb1 : c.rb0;
                    const size_t s_src = size_t(ch) * (is1 ? c.n1 : c.n0) + (is1 ? (ls - c.n0) : ls);
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        ds41_dequant(tt->type, tt->data + (s_src * 16u + r) * rb, rows16.data() + r * c.k, c.k);
                    }
                    pack_bfp8_qstrip(rows16.data(), c.k, c.dst + size_t(j) * c.raw);
                }
            }, &ctx);
            const uint32_t base = alloc_strips(per, sb);
            for (size_t c = 0; c < NC; ++c) put_strips(c, base, packed.data() + c * per * raw, per, raw, sb);
            return base;
        };

        // 1: fc.weight [15360, 5120] split into 3 x [5120, 5120] (80 strips/chip BFP8 each)
        Ds41DsparkDesc dd{};
        dd.fc_sb = q38bm_rt::align64(D * 17u);
        {
            const GgufTensor &fc = req("fc.weight");
            const size_t rbf = ds41_ggml_row_bytes(fc.type, 3u * D);
            const uint32_t raw = D * 17u;
            std::vector<uint8_t> pf[3];
            for (uint32_t j = 0; j < 3u; ++j) pf[j].resize(size_t(NC) * 80u * raw);
            struct FcCtx { const GgufTensor *fc; size_t rbf; uint32_t raw; uint8_t *dst[3]; } ctx{&fc, rbf, raw, {pf[0].data(), pf[1].data(), pf[2].data()}};
            ds41_lane_pool_run(lane_pool_, [](uint32_t tid, uint32_t nt, void *p) {
                const auto &c = *static_cast<const FcCtx *>(p);
                constexpr uint32_t kTot = TT_DS41_CHIPS * 80u;
                std::vector<float> full(3u * TT_DS41_DIM), slice[3];
                for (uint32_t j = 0; j < 3u; ++j) slice[j].resize(16u * TT_DS41_DIM);
                const uint32_t s0 = kTot * tid / nt, s1 = kTot * (tid + 1u) / nt;
                for (uint32_t s = s0; s < s1; ++s) {
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        ds41_dequant(c.fc->type, c.fc->data + (size_t(s) * 16u + r) * c.rbf, full.data(), 3u * TT_DS41_DIM);
                        for (uint32_t j = 0; j < 3u; ++j) {
                            std::memcpy(slice[j].data() + r * TT_DS41_DIM, full.data() + j * TT_DS41_DIM, TT_DS41_DIM * 4u);
                        }
                    }
                    for (uint32_t j = 0; j < 3u; ++j) pack_bfp8_qstrip(slice[j].data(), TT_DS41_DIM, c.dst[j] + size_t(s) * c.raw);
                }
            }, &ctx);
            for (uint32_t j = 0; j < 3u; ++j) {
                dd.fc_dram[j] = alloc_strips(80u, dd.fc_sb);
                for (size_t c = 0; c < NC; ++c) put_strips(c, dd.fc_dram[j], pf[j].data() + c * 80u * raw, 80u, raw, dd.fc_sb);
            }
        }
        {
            const auto en = read_f32("enc.output_norm.weight", D);
            const auto on = read_f32("output_norm.weight", D);
            const auto cp = read_f32("conf_proj.weight", D + TT_DS41_DSPARK_RANK);
            dd.enc_norm_dram = put_ch0(en.data(), D * 4u);
            dd.out_norm_dram = put_ch0(on.data(), D * 4u);
            dd.conf_proj_dram = put_ch0(cp.data(), uint32_t(cp.size() * 4u));
        }

        // 2: markov_w2 [256, 129280] -> 2,020 strips/chip BFP8 K=256 (4,352 B/strip, 2x smaller & 2x faster LoFi FPU!)
        {
            const GgufTensor &mw2 = req("markov_w2.weight");
            constexpr uint32_t kPer = TT_DS41_VOCAB_CHIP / 16u;
            dd.mk_w2_sb = q38bm_rt::align64(TT_DS41_DSPARK_RANK * 17u);
            dd.mk_w2_dram = load_gguf_bfp8(mw2, TT_DS41_DSPARK_RANK, kPer);
        }

        // 3: Dense weights of the 3 DSpark blocks
        const uint32_t sbGu = q38bm_rt::align64(D * 9u), sbDn = q38bm_rt::align64(I * 9u);
        const uint32_t sb16 = q38bm_rt::align64(D * 32u);
        const std::vector<uint8_t> ring_zero(size_t(opt_.users) * 16u * 1024u, 0u);
        for (uint32_t b = 0u; b < TT_DS41_DSPARK_BLOCKS; ++b) {
            const std::string p = "blk." + std::to_string(b) + ".";
            Ds41DsparkBlockDesc &bd = dd.blk[b];
            const uint32_t dA = load_gguf_bfp8_pair(req(p + "attn_q_a.weight"), 20u, req(p + "attn_kv.weight"), 8u, D);
            const uint32_t dB = load_gguf_bfp8(req(p + "attn_q_b.weight"), TT_DS41_Q_LORA, 512u);
            const uint32_t dC = load_gguf_bfp8(req(p + "attn_output_a.weight"), 4096u, 128u);
            const uint32_t dD = load_gguf_bfp8(req(p + "attn_output_b.weight"), 8192u, 80u);
            const uint32_t dRing = rt_.alloc_dram_all_ch(opt_.users * 16u * 1024u);
            dspark_.ring_dram[b] = dRing;
            for (size_t c = 0; c < NC; ++c) {
                for (uint32_t ch = 0u; ch < 8u; ++ch) rt_.session().write_dram(c, ch, dRing, ring_zero.data(), ring_zero.size());
            }
            std::vector<uint32_t> misc(4096u, 0u);
            Ds41AttnDesc ad{};
            ad.wa_dram = dA; ad.wa_sb = q38bm_rt::align64(D * 17u);
            ad.wqb_dram = dB; ad.wqb_sb = q38bm_rt::align64(TT_DS41_Q_LORA * 17u);
            ad.woa_dram = dC; ad.woa_sb = q38bm_rt::align64(4096u * 17u);
            ad.wob_dram = dD; ad.wob_sb = q38bm_rt::align64(8192u * 17u);
            ad.ring_dram = dRing;
            std::memcpy(misc.data(), &ad, sizeof(ad));
            const auto qn = read_f32(p + "attn_q_a_norm.weight", TT_DS41_Q_LORA);
            const auto kvn = read_f32(p + "attn_kv_a_norm.weight", TT_DS41_HEAD_DIM);
            const auto sink = read_f32(p + "attn_sinks.weight", 64u);
            std::memcpy(misc.data() + TT_DS41_ATT_MISC_QN, qn.data(), qn.size() * 4u);
            std::memcpy(misc.data() + TT_DS41_ATT_MISC_KVN, kvn.data(), kvn.size() * 4u);
            std::memcpy(misc.data() + TT_DS41_ATT_MISC_SINK, sink.data(), sink.size() * 4u);
            bd.attn_misc_dram = put_ch0(misc.data(), 16384u);

            // mHC (attn & ffn)
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const std::string hb = p + (sub ? "hc_ffn_" : "hc_attn_");
                const auto fn = read_f32(hb + "fn.weight", size_t(TT_DS41_HC_MIX) * TT_DS41_HC * D);
                constexpr uint32_t kK = TT_DS41_HC * TT_DS41_MHC_DIMS;
                std::vector<uint8_t> own(size_t(TT_DS41_MHC_OWNERS) * TT_DS41_MHC_FN_BYTES, 0u);
                std::vector<uint16_t> rows(32u * kK, 0u);
                for (uint32_t o = 0u; o < TT_DS41_MHC_OWNERS; ++o) {
                    std::fill(rows.begin(), rows.end(), uint16_t(0));
                    for (uint32_t i = 0u; i < TT_DS41_HC_MIX; ++i)
                        for (uint32_t j = 0u; j < TT_DS41_HC; ++j)
                            for (uint32_t d = 0u; d < TT_DS41_MHC_DIMS; ++d)
                                rows[i * kK + j * TT_DS41_MHC_DIMS + d] =
                                    q38_f32_to_bf16(fn[size_t(i) * TT_DS41_HC * D + j * D + o * TT_DS41_MHC_DIMS + d]);
                    uint8_t *dst = own.data() + size_t(o) * TT_DS41_MHC_FN_BYTES;
                    pack_bf16_tensix_rows(rows.data(), kK, dst);
                    pack_bf16_tensix_rows(rows.data() + 16u * kK, kK, dst + 8192u);
                }
                const uint32_t blk_b = TT_DS41_MHC_FN_BYTES;
                const uint32_t dFn = rt_.alloc_dram_all_ch(((TT_DS41_MHC_OWNERS + 7u) / 8u) * blk_b);
                for (size_t c = 0; c < NC; ++c) put_strips(c, dFn, own.data(), TT_DS41_MHC_OWNERS, blk_b, blk_b);
                std::vector<float> bs(32u, 0.0f);
                const auto base = read_f32(hb + "base.weight", TT_DS41_HC_MIX);
                const auto scale = read_f32(hb + "scale.weight", 3u);
                std::copy(base.begin(), base.end(), bs.begin());
                std::copy(scale.begin(), scale.end(), bs.begin() + TT_DS41_HC_MIX);
                const uint32_t dMhc = put_ch0(bs.data(), 128u);
                const auto norm = read_f32(p + (sub ? "ffn_norm.weight" : "attn_norm.weight"), D);
                const uint32_t dNorm = put_ch0(norm.data(), D * 4u);
                if (sub) { bd.fn_ffn_dram = dFn; bd.mhc_ffn_dram = dMhc; bd.ffn_norm_dram = dNorm; }
                else { bd.fn_attn_dram = dFn; bd.mhc_attn_dram = dMhc; bd.attn_norm_dram = dNorm; }
            }

            // Router (8 BF16 strips replicated) + bias + shared expert (BFP8)
            {
                const auto rtr_f = read_f32(p + "ffn_gate_inp.weight", size_t(TT_DS41_DSPARK_EXPERTS) * D);
                std::vector<uint16_t> rtr_b(rtr_f.size());
                for (size_t i = 0; i < rtr_f.size(); ++i) rtr_b[i] = q38_f32_to_bf16(rtr_f[i]);
                std::vector<uint8_t> rs(8u * D * 32u);
                for (uint32_t s = 0u; s < 8u; ++s) pack_bf16_tensix_rows(rtr_b.data() + size_t(s) * 16u * D, D, rs.data() + size_t(s) * D * 32u);
                bd.rtr_sb = sb16;
                bd.rtr_dram = alloc_strips(8u, sb16);
                for (size_t c = 0; c < NC; ++c) put_strips(c, bd.rtr_dram, rs.data(), 8u, D * 32u, sb16);
                const auto bias = read_f32(p + "exp_probs_b.bias", TT_DS41_DSPARK_EXPERTS);
                bd.rtr_bias_dram = put_ch0(bias.data(), TT_DS41_DSPARK_EXPERTS * 4u);
            }
            bd.shgu_sb = q38bm_rt::align64(D * 17u);
            bd.shgu_dram = load_gguf_bfp8_pair(req(p + "ffn_gate_shexp.weight"), 36u, req(p + "ffn_up_shexp.weight"), 36u, D);
            bd.shdn_sb = q38bm_rt::align64(I * 17u);
            bd.shdn_dram = load_gguf_bfp8(req(p + "ffn_down_shexp.weight"), I, 80u);
            bd.gu_sb = sbGu;
            bd.dn_sb = sbDn;
            bd.lim = 10.0f;
            bd.lim_sh = 10.0f;
        }

        // 4: Scratch DRAM buffers first so free GDDR6 budget is exact
        constexpr uint32_t kMaxT = TT_DS41_DSPARK_MAX_T;
        constexpr uint32_t kStripsPerCh = ((TT_DS41_VOCAB_CHIP / 16u) + 7u) / 8u;
        dspark_.desc = rt_.alloc_dram_ch0(sizeof(Ds41DsparkDesc));
        dspark_.embed = rt_.alloc_dram_ch0(kMaxT * D * 4u);
        dspark_.rope = rt_.alloc_dram_ch0(TT_DS41_WINDOW * TT_DS41_ROPE_DIM * 4u);
        dspark_.logits = rt_.alloc_dram_all_ch(kMaxT * kStripsPerCh * 64u);
        dspark_.x_scr = rt_.alloc_dram_ch0(kMaxT * D * 4u);
        dspark_.q_scr = rt_.alloc_dram_ch0(kMaxT * TT_DS41_HEADS_CHIP * TT_DS41_HEAD_DIM * 4u);
        dspark_.o_scr = rt_.alloc_dram_ch0(kMaxT * TT_DS41_HEADS_CHIP * TT_DS41_HEAD_DIM * 2u);
        dspark_.pf_tap = (opt_.cold_arena || opt_.users > 1u) ? rt_.alloc_dram_ch0(TT_DS41_WINDOW * 3u * D * 4u) : 0u;
        dspark_.host_tap = dspark_.pf_tap;
        dd.embed_dram = dspark_.embed;
        dd.rope_dram = dspark_.rope;
        dd.logits_dram = dspark_.logits;
        dd.x_scr_dram = dspark_.x_scr;
        dd.q_scr_dram = dspark_.q_scr;
        dd.o_scr_dram = dspark_.o_scr;
        dd.hc_iters = d_hc_iters;
        dd.eps = d_eps;
        dd.hc_eps = d_hc_eps;

        // 5: Hybrid GDDR6 + pinned host RAM for the 3 x 128 MXFP4 DSpark experts (strictly below Qwen38BmRuntime's 31.0 GiB = 31,744 MiB ceiling)
        const uint32_t used_mb = rt_.dram_used_mb();
        const uint32_t future_mb = ((opt_.cold_arena && !pf_.ok) ? 672u : 0u) + (!ver_.ok ? 48u : 0u);
        constexpr uint32_t kCeilMb = 31680u;
        const uint32_t avail_mb = (kCeilMb > used_mb + future_mb) ? (kCeilMb - used_mb - future_mb) : 0u;
        const uint32_t n_dram_exp = std::min<uint32_t>(TT_DS41_DSPARK_EXPERTS, uint32_t(double(avail_mb) / (3.0 * 4.7461)));
        const uint32_t n_host_exp = TT_DS41_DSPARK_EXPERTS - n_dram_exp;
        const uint64_t exp_stride = 72ull * sbGu + 80ull * sbDn;
        const uint64_t host_blk_bytes = uint64_t(n_host_exp) * exp_stride;
        const uint64_t mk_w1_off = uint64_t(TT_DS41_DSPARK_BLOCKS) * host_blk_bytes;
        const uint64_t mk_w1_bytes = uint64_t(TT_DS41_VOCAB) * TT_DS41_DSPARK_RANK * 2ull;
        constexpr uint64_t kAlign2M = 2ull << 20;
        const size_t arena_bytes = size_t((mk_w1_off + mk_w1_bytes + kAlign2M - 1ull) & ~(kAlign2M - 1ull));
        dspark_arenas_.resize(NC);
        for (size_t c = 0; c < NC; ++c) {
            dspark_arenas_[c] = rt_.session().alloc_host_arena(c, arena_bytes, size_t(NC - c) * arena_bytes);
        }
        const GgufTensor *eg[3], *eu[3], *ed[3];
        size_t er13[3], er2[3];
        for (uint32_t b = 0u; b < TT_DS41_DSPARK_BLOCKS; ++b) {
            const std::string p = "blk." + std::to_string(b) + ".";
            eg[b] = &req(p + "ffn_gate_exps.weight");
            eu[b] = &req(p + "ffn_up_exps.weight");
            ed[b] = &req(p + "ffn_down_exps.weight");
            er13[b] = ds41_ggml_row_bytes(eg[b]->type, D);
            er2[b] = ds41_ggml_row_bytes(ed[b]->type, I);
            dd.blk[b].n_dram_exp = n_dram_exp;
            if (n_dram_exp > 0u) {
                dd.blk[b].exp_dram_gu = rt_.alloc_dram_all_ch(n_dram_exp * 9u * sbGu);
                dd.blk[b].exp_dram_dn = rt_.alloc_dram_all_ch(n_dram_exp * 10u * sbDn);
            }
        }
        // Pack and upload GDDR6-resident DSpark experts one block at a time (14-thread AVX-512 pack + 4-chip parallel BAR4 WC write)
        if (n_dram_exp > 0u) {
            std::vector<uint8_t> bg(size_t(NC) * 8u * size_t(n_dram_exp) * 9u * sbGu, 0u);
            std::vector<uint8_t> bd(size_t(NC) * 8u * size_t(n_dram_exp) * 10u * sbDn, 0u);
            for (uint32_t b = 0u; b < TT_DS41_DSPARK_BLOCKS; ++b) {
                std::atomic<uint32_t> next_e{0u};
                struct DramExpCtx {
                    const GgufTensor *eg, *eu, *ed;
                    size_t r13, r2;
                    uint32_t n_exp, sb_gu, sb_dn;
                    uint8_t *bg, *bd;
                    std::atomic<uint32_t> *next;
                } dctx{eg[b], eu[b], ed[b], er13[b], er2[b], n_dram_exp, sbGu, sbDn, bg.data(), bd.data(), &next_e};
                ds41_lane_pool_run(lane_pool_, [](uint32_t /*tid*/, uint32_t /*nt*/, void *p) {
                    const auto &x = *static_cast<const DramExpCtx *>(p);
                    std::vector<float> rows16(16u * TT_DS41_DIM);
                    for (uint32_t e; (e = x.next->fetch_add(1u, std::memory_order_relaxed)) < x.n_exp;) {
                        const uint8_t *gb = reinterpret_cast<const uint8_t *>(x.eg->data) + size_t(e) * TT_DS41_MOE_INTER * x.r13;
                        const uint8_t *ub = reinterpret_cast<const uint8_t *>(x.eu->data) + size_t(e) * TT_DS41_MOE_INTER * x.r13;
                        const uint8_t *db = reinterpret_cast<const uint8_t *>(x.ed->data) + size_t(e) * TT_DS41_DIM * x.r2;
                        for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
                            for (uint32_t s = 0u; s < 36u; ++s) {
                                const size_t r0 = c * TT_DS41_INTER_CHIP + s * 16u;
                                for (uint32_t r = 0u; r < 16u; ++r) ds41_dequant(x.eg->type, gb + (r0 + r) * x.r13, rows16.data() + r * TT_DS41_DIM, TT_DS41_DIM);
                                pack_bfp4_strip(rows16.data(), TT_DS41_DIM,
                                                x.bg + (((c * 8u + (s & 7u)) * x.n_exp + e) * 9u + (s >> 3)) * x.sb_gu);
                                const uint32_t su = 36u + s;
                                for (uint32_t r = 0u; r < 16u; ++r) ds41_dequant(x.eu->type, ub + (r0 + r) * x.r13, rows16.data() + r * TT_DS41_DIM, TT_DS41_DIM);
                                pack_bfp4_strip(rows16.data(), TT_DS41_DIM,
                                                x.bg + (((c * 8u + (su & 7u)) * x.n_exp + e) * 9u + (su >> 3)) * x.sb_gu);
                            }
                            for (uint32_t s = 0u; s < 80u; ++s) {
                                const size_t r0 = c * TT_DS41_DIM_CHIP + s * 16u;
                                for (uint32_t r = 0u; r < 16u; ++r) ds41_dequant(x.ed->type, db + (r0 + r) * x.r2, rows16.data() + r * TT_DS41_MOE_INTER, TT_DS41_MOE_INTER);
                                pack_bfp4_strip(rows16.data(), TT_DS41_MOE_INTER,
                                                x.bd + (((c * 8u + (s & 7u)) * x.n_exp + e) * 10u + (s >> 3)) * x.sb_dn);
                            }
                        }
                    }
                }, &dctx);
                struct WrCtx {
                    Engine *self;
                    uint32_t dGu, dDn, n_exp, sb_gu, sb_dn;
                    const uint8_t *bg, *bd;
                } wctx{this, dd.blk[b].exp_dram_gu, dd.blk[b].exp_dram_dn, n_dram_exp, sbGu, sbDn, bg.data(), bd.data()};
                ds41_lane_pool_run(lane_pool_, [](uint32_t tid, uint32_t /*nt*/, void *p) {
                    if (tid >= TT_DS41_CHIPS) return;
                    auto &w = *static_cast<WrCtx *>(p);
                    const size_t c = tid;
                    const size_t ch_gu = size_t(w.n_exp) * 9u * w.sb_gu, ch_dn = size_t(w.n_exp) * 10u * w.sb_dn;
                    for (uint32_t ch = 0u; ch < 8u; ++ch) {
                        w.self->rt_.session().write_dram(c, ch, w.dGu, w.bg + (c * 8u + ch) * ch_gu, ch_gu);
                        w.self->rt_.session().write_dram(c, ch, w.dDn, w.bd + (c * 8u + ch) * ch_dn, ch_dn);
                    }
                }, &wctx);
            }
        }
        // Pack overflow experts [n_dram_exp..127] into pinned host RAM arenas
        if (n_host_exp > 0u) {
            std::atomic<uint32_t> next_job{0u};
            struct ExpCtx {
                const GgufTensor *const *eg, *const *eu, *const *ed;
                const size_t *er13, *er2;
                uint32_t n_dram, n_host, sb_gu, sb_dn;
                uint64_t exp_stride, blk_bytes;
                PinnedHostArena *arenas;
                std::atomic<uint32_t> *next;
            } ectx{eg, eu, ed, er13, er2, n_dram_exp, n_host_exp, sbGu, sbDn, exp_stride, host_blk_bytes, dspark_arenas_.data(), &next_job};
            ds41_lane_pool_run(lane_pool_, [](uint32_t /*tid*/, uint32_t /*nt*/, void *p) {
                const auto &x = *static_cast<const ExpCtx *>(p);
                std::vector<float> rows16(16u * TT_DS41_DIM);
                const uint32_t kTotal = TT_DS41_DSPARK_BLOCKS * x.n_host;
                for (uint32_t job; (job = x.next->fetch_add(1u, std::memory_order_relaxed)) < kTotal;) {
                    const uint32_t b = job / x.n_host, he = job % x.n_host, e = x.n_dram + he;
                    const uint8_t *gb = reinterpret_cast<const uint8_t *>(x.eg[b]->data) + size_t(e) * TT_DS41_MOE_INTER * x.er13[b];
                    const uint8_t *ub = reinterpret_cast<const uint8_t *>(x.eu[b]->data) + size_t(e) * TT_DS41_MOE_INTER * x.er13[b];
                    const uint8_t *db = reinterpret_cast<const uint8_t *>(x.ed[b]->data) + size_t(e) * TT_DS41_DIM * x.er2[b];
                    for (size_t c = 0; c < TT_DS41_CHIPS; ++c) {
                        uint8_t *va = x.arenas[c].va + uint64_t(b) * x.blk_bytes + uint64_t(he) * x.exp_stride;
                        for (uint32_t s = 0u; s < 36u; ++s) {
                            const size_t r0 = c * TT_DS41_INTER_CHIP + s * 16u;
                            for (uint32_t r = 0u; r < 16u; ++r) ds41_dequant(x.eg[b]->type, gb + (r0 + r) * x.er13[b], rows16.data() + r * TT_DS41_DIM, TT_DS41_DIM);
                            pack_bfp4_strip(rows16.data(), TT_DS41_DIM, va + size_t(s) * x.sb_gu);
                            for (uint32_t r = 0u; r < 16u; ++r) ds41_dequant(x.eu[b]->type, ub + (r0 + r) * x.er13[b], rows16.data() + r * TT_DS41_DIM, TT_DS41_DIM);
                            pack_bfp4_strip(rows16.data(), TT_DS41_DIM, va + size_t(36u + s) * x.sb_gu);
                        }
                        uint8_t *v2 = va + 72ull * x.sb_gu;
                        for (uint32_t s = 0u; s < 80u; ++s) {
                            const size_t r0 = c * TT_DS41_DIM_CHIP + s * 16u;
                            for (uint32_t r = 0u; r < 16u; ++r) ds41_dequant(x.ed[b]->type, db + (r0 + r) * x.er2[b], rows16.data() + r * TT_DS41_MOE_INTER, TT_DS41_MOE_INTER);
                            pack_bfp4_strip(rows16.data(), TT_DS41_MOE_INTER, v2 + size_t(s) * x.sb_dn);
                        }
                    }
                }
            }, &ectx);
        }
        // Copy markov_w1 (BF16 [129280][256]) into each chip's pinned arena and pin read-only
        const GgufTensor &mw1 = req("markov_w1.weight");
        if (mw1.type != 30u) throw std::runtime_error("ds41-dspark: markov_w1 must be BF16");
        for (size_t c = 0; c < NC; ++c) {
            std::memcpy(dspark_arenas_[c].va + mk_w1_off, mw1.data, size_t(mk_w1_bytes));
            rt_.session().pin_host_arena_ro(dspark_arenas_[c], false);
        }
        for (size_t c = 0; c < NC; ++c) {
            Ds41DsparkDesc dc = dd;
            const uint64_t base_iova = dspark_arenas_[c].iova;
            const uint64_t mk_iova = base_iova + mk_w1_off;
            dc.mk_w1_host_lo = uint32_t(mk_iova);
            dc.mk_w1_host_hi = uint32_t(mk_iova >> 32);
            for (uint32_t b = 0u; b < TT_DS41_DSPARK_BLOCKS; ++b) {
                const uint64_t biova = n_host_exp ? (base_iova + uint64_t(b) * host_blk_bytes) : 0ull;
                dc.blk[b].exp_host_lo = uint32_t(biova);
                dc.blk[b].exp_host_hi = uint32_t(biova >> 32);
            }
            rt_.session().write_dram(c, 0u, dspark_.desc, &dc, sizeof(dc));
        }
        dspark_.ok = true;
        std::fprintf(stderr, "[ds41] DSpark loaded in %.2f s: 3 blocks (T=%u, %u/128 exp/blk in GDDR6), DRAM %u MB/chip, pinned %.2f GB/chip (IOVA chip 0 0x%llx)\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), dspark_.block_size, n_dram_exp,
                     rt_.dram_used_mb(), double(arena_bytes) / 1e9, (unsigned long long)dspark_arenas_[0].iova);
    }

    struct LaneTensors {
        const GgufTensor *g = nullptr, *u = nullptr, *d = nullptr;
    };

    Options opt_;
    q38bm_rt::Qwen38BmRuntime rt_;
    std::unique_ptr<TtqFile> ttq_;
    std::vector<std::unique_ptr<GgufFile>> shards_;
    std::unique_ptr<GgufFile> engram_;
    GgufFile *meta_ = nullptr;
    std::vector<int32_t> ratios_, kv_src_, ix_src_;
    std::vector<float> clamp_, clamp_sh_;
    uint32_t engram_layers_[2] = {1u, 14u};
    float eps_ = 1e-20f, hc_eps_ = 1e-6f;
    uint32_t hc_iters_ = 20u, ngram_ = 4u, eheads_ = 8u, pad_id_ = 2u, eos_ = 1u;
    double theta_ = 10000.0, cmp_theta_ = 160000.0, factor_ = 16.0, beta_fast_ = 32.0, beta_slow_ = 1.0, orig_ctx_ = 65536.0;
    std::vector<std::vector<uint16_t>> slots_;
    LaneTensors lane_[TT_DS41_LAYERS];
    uint32_t gu_dram_[TT_DS41_LAYERS] = {}, dn_dram_[TT_DS41_LAYERS] = {}, slot_dram_[TT_DS41_LAYERS] = {}, n_res_[TT_DS41_LAYERS] = {};
    uint32_t wgu_dram_[TT_DS41_LAYERS] = {}, wdn_dram_[TT_DS41_LAYERS] = {}, wgu_sb_[TT_DS41_LAYERS] = {}, wdn_sb_[TT_DS41_LAYERS] = {};
    uint32_t wgu_fmt_[TT_DS41_LAYERS] = {}, wdn_fmt_[TT_DS41_LAYERS] = {}, n_warm_[TT_DS41_LAYERS] = {};
    std::vector<uint8_t> iq_raw_tab_;
    Ds41IqTables iq_tables_{};
    uint32_t sb_gu_ = 0u, sb_dn_ = 0u;
    bool cold_gu_bfp4_[TT_DS41_LAYERS] = {}, cold_dn_bfp4_[TT_DS41_LAYERS] = {};
    float lfu_[TT_DS41_LAYERS][TT_DS41_EXPERTS] = {};
    uint64_t decode_steps_ = 0ull, adapt_swaps_done_ = 0ull;
    double adapt_total_ms_ = 0.0, swap_pack_ms_ = 0.0, swap_dma_ms_ = 0.0, swap_slot_ms_ = 0.0;
    bool cold_dirty_ = false;
    std::vector<uint8_t> swap_bg_, swap_bd_;
    uint32_t ring_dram_[TT_DS41_LAYERS] = {}, ckv_dram_[TT_DS41_LAYERS] = {}, ik_dram_[TT_DS41_LAYERS] = {}, state_dram_[TT_DS41_LAYERS] = {};
    uint32_t slot_ring_stride_ = 0u, slot_state_stride_ = 0u, slot_ckv_r1_ = 0u, slot_ckv_r2_ = 0u, slot_ik_r1_ = 0u, slot_ik_r2_ = 0u;
    std::vector<std::pair<std::string, uint64_t>> pack_files_;
    ds41ptier::Ds41PrefixLayout prefix_lay_{};
    uint64_t prefix_fp_ = 0ull;
    uint32_t last_kv_with_keys_ = 0u;
    std::vector<int64_t> tmap_, mult_, primes_, offs_;
    const GgufTensor *embd_ = nullptr;
    size_t embd_rb_ = 0, etab_rb_[2] = {0, 0};
    const GgufTensor *etab_[2] = {nullptr, nullptr};
    const uint8_t *etab_data_[2] = {nullptr, nullptr};
    uint32_t etab_type_[2] = {0u, 0u};
    uint32_t gdesc_ = 0, embed_in_ = 0, engram_in_ = 0, rope_in_ = 0, lane_rec_ = 0, swap_desc_dram_ = 0, dump_dram_ = 0, step_tap_dram_ = 0;
    uint32_t last_pf_tap_p0_ = 0, last_pf_tap_n_ = 0;
    float rope_fr_plain_[TT_DS41_ROPE_DIM / 2u] = {}, rope_fr_yarn_[TT_DS41_ROPE_DIM / 2u] = {};
    uint32_t seq_ = 0x00100000u, last_tag_ = 0u, lane_records_ = 0u, lane_experts_ = 0u;
    double lane_read_ms_ = 0.0, lane_compute_ms_ = 0.0, lane_write_ms_ = 0.0;
    bool prof_on_ = false;
    Profile prof_;
    Ds41LanePool *lane_pool_ = nullptr;
    PinnedHostArena lane_mbox_{};
    std::vector<float> emb_buf_, lane_x_, lane_y_, ver_emb_buf_, ver_lane_tx_, dspark_emb_buf_, dspark_noise_emb_;
    std::vector<uint16_t> eng_buf_, lane_xb_, ver_eng_buf_;
    std::vector<PinnedHostArena> arenas_, dspark_arenas_, swap_arenas_;
    std::mutex bg_mu_;
    std::condition_variable bg_cv_;
    std::thread swap_worker_;
    std::atomic<int> bg_state_{BG_IDLE};
    bool bg_stop_ = false;
    std::vector<BgSwapItem> bg_items_;
    uint64_t cold_slot_stride_ = 0ull;
    std::vector<std::vector<ColdEnt>> layer_ents_;
    int32_t cand_src_ = -1;
    uint32_t score_dram_ = 0u, score_ch_bytes_ = 0u, cand_dram_ = 0u, cand_sh_ = 0u, cmask_dram_ = 0u, pf_cand_scr_ = 0u, pf_cand_q_ = 0u, pf_cmask_dram_ = 0u;
    std::vector<uint32_t> cold_tab_;                                     // offset / 64 in the arenas, [layer][384]
    uint32_t cold_tab_dram_ = 0, iq_tab_dram_ = 0;
    double lane_ms_ = 0.0, load_s_ = 0.0;
};

} // namespace ds41host
