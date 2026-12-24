// SPDX-FileCopyrightText: 2026 the tt-strata authors
// SPDX-License-Identifier: Apache-2.0

// tt-strata Q-D D4c: DeepSeek-V4.1-Flash host-RAM and SSD prefix cache tiers + SAVE / RESTORE session files.
// All 4 Blackhole chips hold identical replicated MQA KV/ring/state, so:
//   - save_blob stripes channel reads across all 4 chips in parallel (chip c reads channels 2*c and 2*c+1; chip 0 also
//     reads ratio-2 compressor state_dram on channel 0) directly into disjoint byte offsets of one single host blob;
//   - restore_blob broadcasts that single blob to all 4 chips in parallel (all 8 channels of ring/ckv/ik/dspark_ring +
//     ch 0 state_dram at base + slot * stride), then calls fence_dram(c, ch, last_word_addr) on every channel written.
// Because ring_dram holds [L - 128 .. L - 1] and ratio-2 state_dram holds the compressor state at position L, an entry
// of even length L (L >= 16, L % 2 == 0) can only be restored at its exact saved length L as a strict prefix of a query
// (L < n_ids so at least one token remains for the head).
#pragma once

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace ds41ptier {

inline constexpr uint32_t kChips = 4u;
inline constexpr uint32_t kChannels = 8u;
inline constexpr uint32_t kRingChBytes = 16384u;      // 16 rows/ch * 1024 B/row (128-token BF16[512] sliding window)
inline constexpr uint32_t kCkvRowBytes = 1024u;       // BF16[512] compressed KV latent row
inline constexpr uint32_t kIkRowBytes = 256u;         // BF16[128] compressed index key row
inline constexpr uint32_t kStateBytes = 8192u;        // ratio-2 compressor state: ks[2][512] + ss[2][512] FP32
inline constexpr uint32_t kMaxDsparkBlocks = 3u;
inline constexpr uint32_t kMinPrefixTokens = 16u;
inline constexpr uint32_t kMaxContextHard = 1048576u; // native 1M context ceiling
inline constexpr uint32_t kMaxKeyBytes = 65536u;
inline constexpr size_t kMaxFileEntries = 8u;

inline constexpr uint64_t kFileMagic = 0x3158465031345344ull; // "DS41PFX1" (little-endian)
inline constexpr uint32_t kFileVersion = 1u;
inline constexpr uint32_t kFlagHasDspark = 1u;
inline constexpr size_t kFileAlign = 4096u;
inline constexpr size_t kFileStageBytes = 64ull << 20;

// Clean status codes aligned numerically with strata_lab.h (0=OK, 1=EINVAL, 2=EIO, 5=ESTORAGE),
// avoiding <cerrno> macro name collisions (EINVAL, EIO).
enum class FileStatus : int {
    OK = 0,
    ERR_INVAL = 1,
    ERR_IO = 2,
    ESTORAGE = 5,
};

// Standard 64-bit FNV-1a checksum.
inline uint64_t ds41_fnv1a64(const void *data, size_t n, uint64_t seed = 14695981039346656037ull) noexcept {
    const auto *b = static_cast<const uint8_t *>(data);
    uint64_t h = seed;
    for (size_t i = 0u; i < n; ++i) {
        h ^= uint64_t(b[i]);
        h *= 1099511628211ull;
    }
    return h;
}

// ---- 1. DRAM Layout & Parallel Blob Save / Restore ---------------------------------------------------------

struct Ds41PrefixLayout {
    struct KvSrc {
        uint32_t layer = 0u;
        uint32_t ratio = 0u;
        uint32_t ckv_dram = 0u;
        uint32_t ik_dram = 0u;
        uint32_t state_dram = 0u;
        bool has_ik = false;
    };

    uint32_t n_layers = 40u;
    uint32_t n_dspark_blocks = 0u; // 3 when DSpark is enabled, else 0
    uint32_t slot_ring_stride = kRingChBytes;
    uint32_t slot_state_stride = kStateBytes;
    uint32_t slot_ckv_r1 = 0u;
    uint32_t slot_ckv_r2 = 0u;
    uint32_t slot_ik_r1 = 0u;
    uint32_t slot_ik_r2 = 0u;
    std::vector<uint32_t> ring_dram;
    std::vector<KvSrc> kv_srcs;
    uint32_t dspark_ring_dram[kMaxDsparkBlocks] = {};

    static constexpr uint32_t rows_ch(uint32_t total_rows, uint32_t ch) noexcept {
        return (total_rows > ch) ? ((total_rows - 1u - ch) / kChannels + 1u) : 0u;
    }

    uint64_t blob_bytes(uint32_t n_tokens, bool include_dspark) const {
        if (n_dspark_blocks > kMaxDsparkBlocks) {
            throw std::invalid_argument("ds41ptier: n_dspark_blocks exceeds 3");
        }
        // A. ring_dram: n_layers * 8 * 16384
        uint64_t total = uint64_t(n_layers) * uint64_t(kChannels) * uint64_t(kRingChBytes);
        // B. ckv_dram + ik_dram across kv_srcs
        for (const KvSrc &ks : kv_srcs) {
            if (ks.ratio == 0u) throw std::invalid_argument("ds41ptier: kv_src ratio is 0");
            const uint32_t total_rows = n_tokens / ks.ratio;
            const uint64_t row_b = uint64_t(kCkvRowBytes) + (ks.has_ik ? uint64_t(kIkRowBytes) : 0ull);
            for (uint32_t ch = 0u; ch < kChannels; ++ch) {
                total += uint64_t(rows_ch(total_rows, ch)) * row_b;
            }
        }
        // C. state_dram: ratio-2 kv_srcs with state_dram != 0
        for (const KvSrc &ks : kv_srcs) {
            if (ks.ratio == 2u && ks.state_dram != 0u) {
                total += uint64_t(kStateBytes);
            }
        }
        // D. dspark_ring_dram (when requested and enabled)
        if (include_dspark && n_dspark_blocks > 0u) {
            total += uint64_t(n_dspark_blocks) * uint64_t(kChannels) * uint64_t(kRingChBytes);
        }
        return total;
    }
};

// Model + structural blob-shape fingerprint (independent of runtime DRAM addresses so sessions stay portable
// across max_ctx/users changes as long as the model and KV/DSpark structure match).
inline uint64_t ds41_prefix_fingerprint(const Ds41PrefixLayout &lay, const std::string &model_id) {
    uint64_t h = ds41_fnv1a64(model_id.data(), model_id.size());
    const uint32_t head[3] = {kFileVersion, lay.n_layers, lay.n_dspark_blocks};
    h = ds41_fnv1a64(head, sizeof(head), h);
    const uint32_t n_src = static_cast<uint32_t>(lay.kv_srcs.size());
    h = ds41_fnv1a64(&n_src, sizeof(n_src), h);
    for (const Ds41PrefixLayout::KvSrc &ks : lay.kv_srcs) {
        const uint32_t rec[4] = {
            ks.layer,
            ks.ratio,
            ks.has_ik ? 1u : 0u,
            (ks.ratio == 2u && ks.state_dram != 0u) ? 1u : 0u,
        };
        h = ds41_fnv1a64(rec, sizeof(rec), h);
    }
    return h;
}

// Runs fn(c) for c = 0..3 concurrently (c = 1..3 on worker threads, c = 0 on the caller thread).
template <class Fn>
inline void run_4chips_parallel(Fn &&fn) {
    std::thread th[kChips - 1u];
    std::exception_ptr err[kChips];
    uint32_t started = 0u;
    try {
        for (uint32_t c = 1u; c < kChips; ++c) {
            th[c - 1u] = std::thread([&fn, &err, c]() {
                try {
                    fn(c);
                } catch (...) {
                    err[c] = std::current_exception();
                }
            });
            started = c;
        }
    } catch (...) {
        for (uint32_t j = 0u; j < started; ++j) {
            if (th[j].joinable()) th[j].join();
        }
        throw;
    }
    try {
        fn(0u);
    } catch (...) {
        err[0] = std::current_exception();
    }
    for (uint32_t j = 0u; j < kChips - 1u; ++j) {
        if (th[j].joinable()) th[j].join();
    }
    for (uint32_t j = 0u; j < kChips; ++j) {
        if (err[j]) std::rethrow_exception(err[j]);
    }
}

struct DefaultRun4 {
    template <class Fn>
    void operator()(Fn &&fn) const {
        run_4chips_parallel(std::forward<Fn>(fn));
    }
};

struct SerialRun4 {
    template <class Fn>
    void operator()(Fn &&fn) const {
        for (uint32_t c = 0u; c < kChips; ++c) fn(c);
    }
};

namespace detail {

struct BlobPlan {
    struct KvOffsets {
        uint64_t ckv_off[kChannels] = {};
        uint64_t ckv_bytes[kChannels] = {};
        uint64_t ik_off[kChannels] = {};
        uint64_t ik_bytes[kChannels] = {};
        uint64_t ckv_stride = 0u;
        uint64_t ik_stride = 0u;
        uint64_t state_off = 0u;
        bool has_state = false;
    };

    uint64_t off_ring = 0u;
    uint64_t off_dspark = 0u;
    uint64_t total_bytes = 0u;
    bool use_dspark = false;
    std::vector<KvOffsets> kv;

    static BlobPlan build(const Ds41PrefixLayout &lay, uint32_t n_tokens, bool include_dspark) {
        if (lay.ring_dram.size() != lay.n_layers) {
            throw std::invalid_argument("ds41ptier: ring_dram size does not match n_layers");
        }
        if (lay.n_dspark_blocks > kMaxDsparkBlocks) {
            throw std::invalid_argument("ds41ptier: n_dspark_blocks exceeds 3");
        }
        BlobPlan bp{};
        bp.off_ring = 0u;
        uint64_t cursor = uint64_t(lay.n_layers) * uint64_t(kChannels) * uint64_t(kRingChBytes);

        // Section B: per-kv_src, per-channel ckv + ik
        bp.kv.resize(lay.kv_srcs.size());
        for (size_t k = 0u; k < lay.kv_srcs.size(); ++k) {
            const Ds41PrefixLayout::KvSrc &ks = lay.kv_srcs[k];
            if (ks.ratio != 1u && ks.ratio != 2u) {
                throw std::invalid_argument("ds41ptier: kv_src ratio must be 1 or 2");
            }
            KvOffsets &ko = bp.kv[k];
            ko.ckv_stride = (ks.ratio == 2u) ? uint64_t(lay.slot_ckv_r2) : uint64_t(lay.slot_ckv_r1);
            ko.ik_stride = (ks.ratio == 2u) ? uint64_t(lay.slot_ik_r2) : uint64_t(lay.slot_ik_r1);
            const uint32_t total_rows = n_tokens / ks.ratio;
            for (uint32_t ch = 0u; ch < kChannels; ++ch) {
                const uint32_t r = Ds41PrefixLayout::rows_ch(total_rows, ch);
                ko.ckv_off[ch] = cursor;
                ko.ckv_bytes[ch] = uint64_t(r) * uint64_t(kCkvRowBytes);
                cursor += ko.ckv_bytes[ch];
                ko.ik_off[ch] = cursor;
                ko.ik_bytes[ch] = ks.has_ik ? (uint64_t(r) * uint64_t(kIkRowBytes)) : 0ull;
                cursor += ko.ik_bytes[ch];
            }
        }

        // Section C: ratio-2 compressor state_dram on ch 0
        for (size_t k = 0u; k < lay.kv_srcs.size(); ++k) {
            const Ds41PrefixLayout::KvSrc &ks = lay.kv_srcs[k];
            if (ks.ratio == 2u && ks.state_dram != 0u) {
                bp.kv[k].has_state = true;
                bp.kv[k].state_off = cursor;
                cursor += uint64_t(kStateBytes);
            }
        }

        // Section D: DSpark sliding-window rings
        bp.use_dspark = include_dspark && lay.n_dspark_blocks > 0u;
        bp.off_dspark = cursor;
        if (bp.use_dspark) {
            cursor += uint64_t(lay.n_dspark_blocks) * uint64_t(kChannels) * uint64_t(kRingChBytes);
        }
        bp.total_bytes = cursor;
        return bp;
    }

    static uint64_t ring_offset(uint32_t n_layers, uint32_t layer, uint32_t ch) noexcept {
        return (uint64_t(ch) * uint64_t(n_layers) + uint64_t(layer)) * uint64_t(kRingChBytes);
    }

    uint64_t dspark_offset(uint32_t n_blocks, uint32_t blk, uint32_t ch) const noexcept {
        return off_dspark + (uint64_t(ch) * uint64_t(n_blocks) + uint64_t(blk)) * uint64_t(kRingChBytes);
    }
};

} // namespace detail

// Striped 4-chip save: chip c reads channels 2*c and 2*c+1 (plus chip 0 reads state_dram on ch 0) directly into
// disjoint byte slices of dst (size lay.blob_bytes(n_tokens, include_dspark)).
// read_dram signature: void(uint32_t chip, uint32_t ch, uint64_t dram_addr, void *dst_ptr, size_t n_bytes)
template <class ReadFn, class Run4Fn = DefaultRun4>
inline void save_blob(const Ds41PrefixLayout &lay, uint32_t slot, uint32_t n_tokens, bool include_dspark, uint8_t *dst,
                      ReadFn &&read_dram, Run4Fn &&run4 = DefaultRun4{}) {
    const detail::BlobPlan bp = detail::BlobPlan::build(lay, n_tokens, include_dspark);
    if (bp.total_bytes > 0u && dst == nullptr) {
        throw std::invalid_argument("ds41ptier: save_blob dst is null");
    }
    const uint64_t slot_u64 = uint64_t(slot);
    const uint64_t ring_slot_off = slot_u64 * uint64_t(lay.slot_ring_stride);
    const uint64_t state_slot_off = slot_u64 * uint64_t(lay.slot_state_stride);

    run4([&](uint32_t chip) {
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t ch = chip * 2u + sub;
            // A. ring_dram
            for (uint32_t l = 0u; l < lay.n_layers; ++l) {
                const uint64_t addr = uint64_t(lay.ring_dram[l]) + ring_slot_off;
                const uint64_t off = detail::BlobPlan::ring_offset(lay.n_layers, l, ch);
                read_dram(chip, ch, addr, dst + off, size_t(kRingChBytes));
            }
            // B. ckv_dram + ik_dram
            for (size_t k = 0u; k < lay.kv_srcs.size(); ++k) {
                const Ds41PrefixLayout::KvSrc &ks = lay.kv_srcs[k];
                const detail::BlobPlan::KvOffsets &ko = bp.kv[k];
                if (ko.ckv_bytes[ch] > 0u) {
                    const uint64_t addr = uint64_t(ks.ckv_dram) + slot_u64 * ko.ckv_stride;
                    read_dram(chip, ch, addr, dst + ko.ckv_off[ch], size_t(ko.ckv_bytes[ch]));
                }
                if (ko.ik_bytes[ch] > 0u) {
                    const uint64_t addr = uint64_t(ks.ik_dram) + slot_u64 * ko.ik_stride;
                    read_dram(chip, ch, addr, dst + ko.ik_off[ch], size_t(ko.ik_bytes[ch]));
                }
            }
            // D. dspark_ring_dram
            if (bp.use_dspark) {
                for (uint32_t b = 0u; b < lay.n_dspark_blocks; ++b) {
                    const uint64_t addr = uint64_t(lay.dspark_ring_dram[b]) + ring_slot_off;
                    const uint64_t off = bp.dspark_offset(lay.n_dspark_blocks, b, ch);
                    read_dram(chip, ch, addr, dst + off, size_t(kRingChBytes));
                }
            }
        }
        // C. state_dram on chip 0, channel 0
        if (chip == 0u) {
            for (size_t k = 0u; k < lay.kv_srcs.size(); ++k) {
                if (bp.kv[k].has_state) {
                    const uint64_t addr = uint64_t(lay.kv_srcs[k].state_dram) + state_slot_off;
                    read_dram(0u, 0u, addr, dst + bp.kv[k].state_off, size_t(kStateBytes));
                }
            }
        }
    });
}

// Parallel 4-chip broadcast restore: every chip c = 0..3 writes all 8 channels of ring/ckv/ik/dspark_ring + ch 0
// state_dram to base + slot * stride, then calls fence_dram(c, ch, last_word_addr) on every channel written.
// write_dram signature: void(uint32_t chip, uint32_t ch, uint64_t dram_addr, const void *src_ptr, size_t n_bytes)
// fence_dram signature: void(uint32_t chip, uint32_t ch, uint64_t dram_addr)
template <class WriteFn, class FenceFn, class Run4Fn = DefaultRun4>
inline void restore_blob(const Ds41PrefixLayout &lay, uint32_t slot, uint32_t n_tokens, bool include_dspark,
                         const uint8_t *src, WriteFn &&write_dram, FenceFn &&fence_dram,
                         Run4Fn &&run4 = DefaultRun4{}) {
    const detail::BlobPlan bp = detail::BlobPlan::build(lay, n_tokens, include_dspark);
    if (bp.total_bytes > 0u && src == nullptr) {
        throw std::invalid_argument("ds41ptier: restore_blob src is null");
    }
    const uint64_t slot_u64 = uint64_t(slot);
    const uint64_t ring_slot_off = slot_u64 * uint64_t(lay.slot_ring_stride);
    const uint64_t state_slot_off = slot_u64 * uint64_t(lay.slot_state_stride);

    run4([&](uint32_t chip) {
        bool wrote[kChannels] = {};
        uint64_t last_addr[kChannels] = {};
        auto put = [&](uint32_t ch, uint64_t addr, const uint8_t *ptr, uint64_t bytes) {
            write_dram(chip, ch, addr, ptr, size_t(bytes));
            wrote[ch] = true;
            last_addr[ch] = addr + bytes - 4u;
        };
        for (uint32_t ch = 0u; ch < kChannels; ++ch) {
            // A. ring_dram
            for (uint32_t l = 0u; l < lay.n_layers; ++l) {
                const uint64_t addr = uint64_t(lay.ring_dram[l]) + ring_slot_off;
                const uint64_t off = detail::BlobPlan::ring_offset(lay.n_layers, l, ch);
                put(ch, addr, src + off, uint64_t(kRingChBytes));
            }
            // B. ckv_dram + ik_dram
            for (size_t k = 0u; k < lay.kv_srcs.size(); ++k) {
                const Ds41PrefixLayout::KvSrc &ks = lay.kv_srcs[k];
                const detail::BlobPlan::KvOffsets &ko = bp.kv[k];
                if (ko.ckv_bytes[ch] > 0u) {
                    const uint64_t addr = uint64_t(ks.ckv_dram) + slot_u64 * ko.ckv_stride;
                    put(ch, addr, src + ko.ckv_off[ch], ko.ckv_bytes[ch]);
                }
                if (ko.ik_bytes[ch] > 0u) {
                    const uint64_t addr = uint64_t(ks.ik_dram) + slot_u64 * ko.ik_stride;
                    put(ch, addr, src + ko.ik_off[ch], ko.ik_bytes[ch]);
                }
            }
            // C. state_dram on ch 0
            if (ch == 0u) {
                for (size_t k = 0u; k < lay.kv_srcs.size(); ++k) {
                    if (bp.kv[k].has_state) {
                        const uint64_t addr = uint64_t(lay.kv_srcs[k].state_dram) + state_slot_off;
                        put(0u, addr, src + bp.kv[k].state_off, uint64_t(kStateBytes));
                    }
                }
            }
            // D. dspark_ring_dram
            if (bp.use_dspark) {
                for (uint32_t b = 0u; b < lay.n_dspark_blocks; ++b) {
                    const uint64_t addr = uint64_t(lay.dspark_ring_dram[b]) + ring_slot_off;
                    const uint64_t off = bp.dspark_offset(lay.n_dspark_blocks, b, ch);
                    put(ch, addr, src + off, uint64_t(kRingChBytes));
                }
            }
        }
        // Flush posted BAR4 writes on every written channel before returning.
        for (uint32_t ch = 0u; ch < kChannels; ++ch) {
            if (wrote[ch]) fence_dram(chip, ch, last_addr[ch]);
        }
    });
}

// ---- 2. Entry & Host-RAM Prefix Tier -----------------------------------------------------------------------

struct Ds41PrefixEntry {
    uint64_t id = 0u;
    uint64_t stamp = 0u;
    uint32_t n_tokens = 0u;
    bool has_dspark = false;
    std::vector<int32_t> tokens;
    std::string cache_key;
    std::vector<uint8_t> blob;
};

using Entry = Ds41PrefixEntry;

namespace detail {

inline bool is_valid_prefix_len(uint32_t n_tokens) noexcept {
    return n_tokens >= kMinPrefixTokens && (n_tokens & 1u) == 0u;
}

inline bool is_better_match(uint32_t len, bool key_match, uint64_t stamp, uint32_t best_len, bool best_km,
                            uint64_t best_stamp) noexcept {
    if (len != best_len) return len > best_len;
    if (key_match != best_km) return key_match;
    return stamp > best_stamp;
}

inline bool tokens_strict_prefix(const std::vector<int32_t> &entry_toks, uint32_t entry_len, const int32_t *ids,
                                 uint32_t n_ids) noexcept {
    if (ids == nullptr || !is_valid_prefix_len(entry_len) || entry_len >= n_ids) return false;
    if (entry_toks.size() != entry_len) return false;
    return std::equal(entry_toks.begin(), entry_toks.end(), ids);
}

} // namespace detail

class Ds41PrefixRamTier {
  public:
    using Entry = Ds41PrefixEntry;

    // Matches strata_lab_prefix_stats RAM fields.
    struct Stats {
        uint64_t cap_bytes = 0u;
        uint64_t bytes = 0u;
        uint64_t entries = 0u;
        uint64_t spills = 0u;
        uint64_t spill_bytes = 0u;
        uint64_t restores = 0u;
        uint64_t restore_bytes = 0u;
        uint64_t dropped = 0u;
        uint64_t too_short = 0u;
        double spill_ms = 0.0;
        double restore_ms = 0.0;
    };

    void configure(uint64_t cap_bytes, uint32_t spill_min = kMinPrefixTokens) {
        cap_bytes_ = cap_bytes;
        spill_min_ = std::max<uint32_t>(spill_min, kMinPrefixTokens);
        entries_.clear();
        bytes_ = 0u;
        clock_ = 0u;
        next_id_ = 0u;
        stats_ = Stats{};
        stats_.cap_bytes = cap_bytes_;
    }

    void clear() {
        entries_.clear();
        bytes_ = 0u;
    }

    bool enabled() const noexcept { return cap_bytes_ > 0u; }
    uint64_t capacity() const noexcept { return cap_bytes_; }
    uint32_t spill_min() const noexcept { return spill_min_; }
    size_t size() const noexcept { return entries_.size(); }
    uint64_t bytes() const noexcept { return bytes_; }

    void add_spill_ms(double ms) noexcept { stats_.spill_ms += ms; }
    void add_restore_ms(double ms) noexcept { stats_.restore_ms += ms; }

    Stats stats() const noexcept {
        Stats s = stats_;
        s.cap_bytes = cap_bytes_;
        s.bytes = bytes_;
        s.entries = uint64_t(entries_.size());
        return s;
    }

    bool put(Entry e) {
        return put_impl(std::move(e), nullptr);
    }

    template <class EvictFn>
    bool put(Entry e, EvictFn &&on_evict) {
        return put_impl(std::move(e), std::forward<EvictFn>(on_evict));
    }

    // Exact longest-prefix lookup (even length >= 16, < n_ids). Keeps entry in RAM so concurrent users sharing a
    // prefix all hit; bumps stamp, restores, and restore_bytes.
    const Entry *lookup(const int32_t *ids, uint32_t n_ids, const std::string &cache_key) {
        const ptrdiff_t idx = find_match_idx(ids, n_ids, cache_key);
        if (idx < 0) return nullptr;
        Entry &hit = *entries_[size_t(idx)];
        hit.stamp = ++clock_;
        ++stats_.restores;
        stats_.restore_bytes += uint64_t(hit.blob.size());
        return &hit;
    }

    // Side-effect-free query returning the matched prefix length in tokens (0 if none).
    uint32_t plan(const int32_t *ids, uint32_t n_ids, const std::string &cache_key) const {
        const ptrdiff_t idx = find_match_idx(ids, n_ids, cache_key);
        return idx < 0 ? 0u : entries_[size_t(idx)]->n_tokens;
    }

    // Exact length match for SAVE (breaks ties by most recent stamp).
    const Entry *find_exact(const std::vector<int32_t> &tokens, uint32_t len) const {
        if (len == 0u || len > tokens.size()) return nullptr;
        const Entry *best = nullptr;
        for (const auto &ep : entries_) {
            const Entry &e = *ep;
            if (e.n_tokens != len || e.tokens.size() != len) continue;
            if (!std::equal(e.tokens.begin(), e.tokens.end(), tokens.begin())) continue;
            if (best == nullptr || e.stamp > best->stamp) best = &e;
        }
        return best;
    }

    // Most recently inserted / accessed entry (for SAVE).
    const Entry *newest() const noexcept {
        const Entry *best = nullptr;
        for (const auto &ep : entries_) {
            if (best == nullptr || ep->stamp > best->stamp) best = ep.get();
        }
        return best;
    }

  private:
    template <class EvictFn>
    void emit_evict(Entry &&victim, EvictFn &&on_evict) {
        using Decayed = std::decay_t<EvictFn>;
        if constexpr (std::is_same_v<Decayed, std::nullptr_t>) {
            (void)victim;
            ++stats_.dropped;
        } else if constexpr (std::is_same_v<Decayed, std::function<void(Entry &&)>>) {
            if (on_evict) on_evict(std::move(victim));
            else ++stats_.dropped;
        } else {
            on_evict(std::move(victim));
        }
    }

    template <class EvictFn>
    bool put_impl(Entry e, EvictFn &&on_evict) {
        if (e.n_tokens == 0u && !e.tokens.empty()) {
            e.n_tokens = static_cast<uint32_t>(e.tokens.size());
        }
        if (e.tokens.size() != e.n_tokens) {
            throw std::invalid_argument("ds41ptier: entry n_tokens does not match tokens.size()");
        }
        if (e.n_tokens < spill_min_ || !detail::is_valid_prefix_len(e.n_tokens)) {
            ++stats_.too_short;
            return false;
        }
        const uint64_t need = uint64_t(e.blob.size());
        if (cap_bytes_ == 0u || need > cap_bytes_) {
            emit_evict(std::move(e), std::forward<EvictFn>(on_evict));
            return false;
        }

        // Deduplicate exact (tokens, cache_key): locate existing entry first so updating in-place never evicts
        // an unrelated entry unnecessarily or evicts itself.
        ptrdiff_t dup = -1;
        for (size_t i = 0u; i < entries_.size(); ++i) {
            if (entries_[i]->tokens == e.tokens && entries_[i]->cache_key == e.cache_key) {
                dup = static_cast<ptrdiff_t>(i);
                break;
            }
        }
        const uint64_t dup_old_bytes = (dup >= 0) ? uint64_t(entries_[size_t(dup)]->blob.size()) : 0u;

        // Evict LRU entries (preferring non-matching cache_key when e.cache_key is non-empty, else oldest stamp).
        while ((bytes_ - dup_old_bytes) + need > cap_bytes_) {
            ptrdiff_t victim = -1;
            bool victim_same_key = true;
            uint64_t victim_stamp = UINT64_MAX;
            for (size_t i = 0u; i < entries_.size(); ++i) {
                if (static_cast<ptrdiff_t>(i) == dup) continue;
                const Entry &cand = *entries_[i];
                const bool same_key = !e.cache_key.empty() && cand.cache_key == e.cache_key;
                if (victim < 0 || (!same_key && victim_same_key) ||
                    (same_key == victim_same_key && cand.stamp < victim_stamp)) {
                    victim = static_cast<ptrdiff_t>(i);
                    victim_same_key = same_key;
                    victim_stamp = cand.stamp;
                }
            }
            if (victim < 0) break;
            std::unique_ptr<Entry> out = std::move(entries_[size_t(victim)]);
            bytes_ -= uint64_t(out->blob.size());
            entries_.erase(entries_.begin() + victim);
            if (dup > victim) --dup;
            emit_evict(std::move(*out), std::forward<EvictFn>(on_evict));
        }

        e.stamp = ++clock_;
        if (dup >= 0) {
            if (e.id == 0u) e.id = entries_[size_t(dup)]->id;
            *entries_[size_t(dup)] = std::move(e);
            bytes_ = (bytes_ - dup_old_bytes) + need;
        } else {
            if (e.id == 0u) e.id = ++next_id_;
            entries_.push_back(std::make_unique<Entry>(std::move(e)));
            bytes_ += need;
        }
        ++stats_.spills;
        stats_.spill_bytes += need;
        return true;
    }

    ptrdiff_t find_match_idx(const int32_t *ids, uint32_t n_ids, const std::string &cache_key) const noexcept {
        ptrdiff_t best = -1;
        uint32_t best_len = 0u;
        bool best_km = false;
        uint64_t best_stamp = 0u;
        for (size_t i = 0u; i < entries_.size(); ++i) {
            const Entry &e = *entries_[i];
            if (e.n_tokens < best_len) continue;
            if (!detail::tokens_strict_prefix(e.tokens, e.n_tokens, ids, n_ids)) continue;
            const bool km = !cache_key.empty() && e.cache_key == cache_key;
            if (best < 0 || detail::is_better_match(e.n_tokens, km, e.stamp, best_len, best_km, best_stamp)) {
                best = static_cast<ptrdiff_t>(i);
                best_len = e.n_tokens;
                best_km = km;
                best_stamp = e.stamp;
            }
        }
        return best;
    }

    std::vector<std::unique_ptr<Entry>> entries_;
    uint64_t cap_bytes_ = 0u;
    uint64_t bytes_ = 0u;
    uint64_t clock_ = 0u;
    uint64_t next_id_ = 0u;
    uint32_t spill_min_ = kMinPrefixTokens;
    Stats stats_{};
};

// ---- 3. Prefix File Format & O_DIRECT Session I/O ----------------------------------------------------------

struct Ds41PrefixFileHeader {
    uint64_t magic = 0u;       // kFileMagic ("DS41PFX1")
    uint64_t fingerprint = 0u; // model + layout fingerprint
    uint32_t version = 0u;     // kFileVersion (1)
    uint32_t flags = 0u;       // bit 0 = kFlagHasDspark
    uint32_t n_tokens = 0u;    // even token count >= 16
    uint32_t key_bytes = 0u;   // cache_key length in bytes
    uint64_t blob_bytes = 0u;  // exact blob length in bytes
    uint64_t blob_fnv1a = 0u;  // ds41_fnv1a64(blob)
    uint64_t reserved[2] = {}; // zero-filled
};
static_assert(sizeof(Ds41PrefixFileHeader) == 64u);

namespace detail {

struct FileError : std::runtime_error {
    FileStatus status;
    int errnum;
    FileError(FileStatus st, const std::string &msg, int en = 0)
        : std::runtime_error(msg), status(st), errnum(en) {}
};

inline constexpr size_t pad4k(size_t n) noexcept {
    return (n + kFileAlign - 1u) & ~(kFileAlign - 1u);
}

inline constexpr uint64_t pad4k_u64(uint64_t n) noexcept {
    return (n + uint64_t(kFileAlign) - 1u) & ~(uint64_t(kFileAlign) - 1u);
}

inline uint64_t entry_file_bytes(const Ds41PrefixEntry &e) noexcept {
    return uint64_t(kFileAlign) + pad4k_u64(uint64_t(e.tokens.size()) * sizeof(int32_t)) +
           pad4k_u64(uint64_t(e.cache_key.size())) + pad4k_u64(uint64_t(e.blob.size()));
}

struct AlignedBuf {
    void *ptr = nullptr;
    size_t cap = 0u;
    explicit AlignedBuf(size_t n) : cap(pad4k(std::max<size_t>(n, kFileAlign))) {
        if (::posix_memalign(&ptr, kFileAlign, cap) != 0) {
            ptr = nullptr;
            throw std::bad_alloc();
        }
    }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf &operator=(const AlignedBuf &) = delete;
    ~AlignedBuf() { std::free(ptr); }
    uint8_t *data() const noexcept { return static_cast<uint8_t *>(ptr); }
};

struct Fd {
    int fd = -1;
    Fd() = default;
    explicit Fd(int f) noexcept : fd(f) {}
    Fd(const Fd &) = delete;
    Fd &operator=(const Fd &) = delete;
    ~Fd() {
        if (fd >= 0) ::close(fd);
    }
};

// O_DIRECT when supported (ext4, xfs, nvme); falls back to buffered I/O when open returns EINVAL (e.g. tmpfs).
inline int open_direct(const std::string &path, int flags, mode_t mode = 0600) {
#ifdef O_DIRECT
    int fd = ::open(path.c_str(), flags | O_DIRECT | O_CLOEXEC, mode);
    if (fd < 0 && errno == EINVAL) {
        fd = ::open(path.c_str(), flags | O_CLOEXEC, mode);
    }
    return fd;
#else
    return ::open(path.c_str(), flags | O_CLOEXEC, mode);
#endif
}

struct DirectWriter {
    int fd = -1;
    AlignedBuf &buf;
    size_t fill = 0u;
    uint64_t written = 0u;

    void write_all(const uint8_t *p, size_t n) {
        while (n > 0u) {
            const ssize_t w = ::write(fd, p, n);
            if (w < 0) {
                if (errno == EINTR) continue;
                const int en = errno;
                const FileStatus st = (en == ENOSPC) ? FileStatus::ESTORAGE : FileStatus::ERR_IO;
                throw FileError(st, std::string("ds41 prefix file write: ") + std::strerror(en), en);
            }
            if (w == 0) {
                throw FileError(FileStatus::ERR_IO, "ds41 prefix file write: zero bytes written");
            }
            const size_t got = static_cast<size_t>(w);
            p += got;
            n -= got;
            written += uint64_t(got);
        }
    }

    void flush_full() {
        write_all(buf.data(), buf.cap);
        fill = 0u;
    }

    void put(const void *src, size_t n) {
        const auto *b = static_cast<const uint8_t *>(src);
        while (n > 0u) {
            const size_t take = std::min(n, buf.cap - fill);
            std::memcpy(buf.data() + fill, b, take);
            fill += take;
            b += take;
            n -= take;
            if (fill == buf.cap) flush_full();
        }
    }

    void align() {
        const size_t target = pad4k(fill);
        if (target > fill) {
            std::memset(buf.data() + fill, 0, target - fill);
            fill = target;
        }
        if (fill == buf.cap) flush_full();
    }

    void finish() {
        align();
        if (fill > 0u) {
            write_all(buf.data(), fill);
            fill = 0u;
        }
    }
};

struct DirectReader {
    int fd = -1;
    AlignedBuf &buf;
    size_t pos = 0u;
    size_t have = 0u;
    uint64_t consumed = 0u;

    void refill() {
        for (;;) {
            const ssize_t r = ::read(fd, buf.data(), buf.cap);
            if (r < 0) {
                if (errno == EINTR) continue;
                const int en = errno;
                throw FileError(FileStatus::ERR_IO, std::string("ds41 prefix file read: ") + std::strerror(en), en);
            }
            if (r == 0) {
                throw FileError(FileStatus::ERR_IO, "ds41 prefix file read: unexpected EOF (short file)");
            }
            have = static_cast<size_t>(r);
            pos = 0u;
            return;
        }
    }

    void get(void *dst, size_t n) {
        auto *b = static_cast<uint8_t *>(dst);
        while (n > 0u) {
            if (pos == have) refill();
            const size_t take = std::min(n, have - pos);
            std::memcpy(b, buf.data() + pos, take);
            pos += take;
            consumed += uint64_t(take);
            b += take;
            n -= take;
        }
    }

    void skip(size_t n) {
        while (n > 0u) {
            if (pos == have) refill();
            const size_t take = std::min(n, have - pos);
            pos += take;
            consumed += uint64_t(take);
            n -= take;
        }
    }

    void align() {
        const size_t rem = static_cast<size_t>(consumed & uint64_t(kFileAlign - 1u));
        if (rem != 0u) skip(kFileAlign - rem);
    }
};

inline Ds41PrefixEntry read_one_entry(DirectReader &r, const std::string &path, uint64_t expected_fingerprint,
                                      uint64_t file_size, const Ds41PrefixLayout *layout, uint32_t max_context,
                                      const bool *expect_dspark) {
    Ds41PrefixFileHeader hd{};
    r.get(&hd, sizeof(hd));
    if (hd.magic != kFileMagic) {
        throw FileError(FileStatus::ERR_INVAL, "ds41 prefix file " + path + ": wrong magic (not a DS41PFX1 file)");
    }
    if (hd.version != kFileVersion) {
        throw FileError(FileStatus::ERR_INVAL,
                        "ds41 prefix file " + path + ": unsupported version " + std::to_string(hd.version));
    }
    if ((hd.flags & ~kFlagHasDspark) != 0u) {
        throw FileError(FileStatus::ERR_INVAL, "ds41 prefix file " + path + ": unknown header flags");
    }
    if (hd.fingerprint != expected_fingerprint) {
        throw FileError(FileStatus::ERR_INVAL,
                        "ds41 prefix file " + path + ": fingerprint mismatch (another model or layout)");
    }
    if (!is_valid_prefix_len(hd.n_tokens)) {
        throw FileError(FileStatus::ERR_INVAL,
                        "ds41 prefix file " + path + ": invalid n_tokens " + std::to_string(hd.n_tokens) +
                            " (must be even and >= 16)");
    }
    if (hd.n_tokens >= max_context) {
        throw FileError(FileStatus::ERR_INVAL,
                        "ds41 prefix file " + path + ": n_tokens " + std::to_string(hd.n_tokens) +
                            " >= context " + std::to_string(max_context));
    }
    if (hd.key_bytes > kMaxKeyBytes) {
        throw FileError(FileStatus::ERR_INVAL, "ds41 prefix file " + path + ": cache_key length out of range");
    }
    const bool file_has_dspark = (hd.flags & kFlagHasDspark) != 0u;
    if (expect_dspark != nullptr && file_has_dspark != *expect_dspark) {
        throw FileError(FileStatus::ERR_INVAL,
                        "ds41 prefix file " + path + ": DSpark state mismatch (file has_dspark=" +
                            std::to_string(file_has_dspark ? 1 : 0) + ")");
    }
    if (layout != nullptr) {
        const uint64_t want_bytes = layout->blob_bytes(hd.n_tokens, file_has_dspark);
        if (hd.blob_bytes != want_bytes) {
            throw FileError(FileStatus::ERR_INVAL,
                            "ds41 prefix file " + path + ": blob_bytes " + std::to_string(hd.blob_bytes) +
                                " != expected " + std::to_string(want_bytes));
        }
    } else if (hd.blob_bytes == 0u) {
        throw FileError(FileStatus::ERR_INVAL, "ds41 prefix file " + path + ": blob_bytes is 0");
    }

    // Check remaining file size before allocating buffers so a malformed header cannot overflow or OOM.
    if (hd.blob_bytes > file_size) {
        throw FileError(FileStatus::ERR_IO, "ds41 prefix file " + path + ": truncated file (blob_bytes > file size)");
    }
    const uint64_t entry_start = r.consumed - sizeof(hd);
    const uint64_t need_bytes = uint64_t(kFileAlign) + pad4k_u64(uint64_t(hd.n_tokens) * sizeof(int32_t)) +
                                pad4k_u64(uint64_t(hd.key_bytes)) + pad4k_u64(hd.blob_bytes);
    if (entry_start + need_bytes > file_size) {
        throw FileError(FileStatus::ERR_IO, "ds41 prefix file " + path + ": truncated file");
    }

    Ds41PrefixEntry e{};
    e.n_tokens = hd.n_tokens;
    e.has_dspark = file_has_dspark;

    r.align(); // end of 4096-B header section
    e.tokens.resize(hd.n_tokens);
    r.get(e.tokens.data(), e.tokens.size() * sizeof(int32_t));
    r.align(); // end of tokens section

    e.cache_key.assign(hd.key_bytes, '\0');
    if (hd.key_bytes > 0u) {
        r.get(e.cache_key.data(), e.cache_key.size());
        r.align(); // end of cache_key section
    }

    e.blob.resize(static_cast<size_t>(hd.blob_bytes));
    r.get(e.blob.data(), e.blob.size());
    r.align(); // end of blob section

    const uint64_t got_hash = ds41_fnv1a64(e.blob.data(), e.blob.size());
    if (got_hash != hd.blob_fnv1a) {
        throw FileError(FileStatus::ERR_IO, "ds41 prefix file " + path + ": blob_fnv1a checksum mismatch (corrupted)");
    }
    return e;
}

inline std::vector<Ds41PrefixEntry> read_entries_impl(const std::string &path, uint64_t expected_fingerprint,
                                                      const Ds41PrefixLayout *layout, uint32_t max_context,
                                                      const bool *expect_dspark, uint64_t *file_bytes_out) {
    Fd f(open_direct(path, O_RDONLY));
    if (f.fd < 0) {
        const int en = errno;
        throw FileError(FileStatus::ERR_IO, "ds41 prefix file " + path + ": " + std::strerror(en), en);
    }
    struct stat sb{};
    if (::fstat(f.fd, &sb) != 0) {
        const int en = errno;
        throw FileError(FileStatus::ERR_IO, "ds41 prefix file " + path + ": fstat: " + std::strerror(en), en);
    }
    if (sb.st_size <= 0) {
        throw FileError(FileStatus::ERR_IO, "ds41 prefix file " + path + ": empty file");
    }
    const uint64_t fsize = static_cast<uint64_t>(sb.st_size);
    if (file_bytes_out != nullptr) *file_bytes_out = fsize;

    const size_t stage_sz = static_cast<size_t>(std::min<uint64_t>(uint64_t(kFileStageBytes), pad4k_u64(fsize)));
    AlignedBuf st(stage_sz);
    DirectReader r{f.fd, st};

    std::vector<Ds41PrefixEntry> out;
    while (r.consumed < fsize) {
        if (out.size() >= kMaxFileEntries) {
            throw FileError(FileStatus::ERR_INVAL, "ds41 prefix file " + path + ": too many entries");
        }
        out.push_back(read_one_entry(r, path, expected_fingerprint, fsize, layout, max_context, expect_dspark));
    }
    if (out.empty()) {
        throw FileError(FileStatus::ERR_IO, "ds41 prefix file " + path + ": no entries");
    }
    return out;
}

} // namespace detail

// Writes one or more entries back-to-back into path using O_DIRECT (falling back to buffered I/O on EINVAL),
// fdatasyncs, and returns exact file bytes written. Unlinks partial file on failure.
inline uint64_t write_entries(const std::string &path, uint64_t fingerprint,
                              const std::vector<const Ds41PrefixEntry *> &entries) {
    if (path.empty()) {
        throw detail::FileError(FileStatus::ERR_INVAL, "ds41 prefix file: empty path");
    }
    if (entries.empty()) {
        throw detail::FileError(FileStatus::ERR_INVAL, "ds41 prefix file: no entries to write");
    }
    if (entries.size() > kMaxFileEntries) {
        throw detail::FileError(FileStatus::ERR_INVAL, "ds41 prefix file: too many entries");
    }
    uint64_t total_est = 0u;
    for (const Ds41PrefixEntry *ep : entries) {
        if (ep == nullptr) {
            throw detail::FileError(FileStatus::ERR_INVAL, "ds41 prefix file: null entry pointer");
        }
        const Ds41PrefixEntry &e = *ep;
        if (!detail::is_valid_prefix_len(e.n_tokens) || e.tokens.size() != e.n_tokens) {
            throw detail::FileError(FileStatus::ERR_INVAL, "ds41 prefix file: invalid entry token count");
        }
        if (e.cache_key.size() > kMaxKeyBytes) {
            throw detail::FileError(FileStatus::ERR_INVAL, "ds41 prefix file: cache_key too large");
        }
        if (e.blob.empty()) {
            throw detail::FileError(FileStatus::ERR_INVAL, "ds41 prefix file: empty blob");
        }
        total_est += detail::entry_file_bytes(e);
    }

    const size_t stage_sz = static_cast<size_t>(std::min<uint64_t>(uint64_t(kFileStageBytes), total_est));
    detail::AlignedBuf st(stage_sz);
    detail::Fd f(detail::open_direct(path, O_WRONLY | O_CREAT | O_TRUNC));
    if (f.fd < 0) {
        const int en = errno;
        const FileStatus fs = (en == ENOSPC) ? FileStatus::ESTORAGE : FileStatus::ERR_IO;
        throw detail::FileError(fs, "ds41 prefix file " + path + ": " + std::strerror(en), en);
    }
    try {
        detail::DirectWriter w{f.fd, st};
        for (const Ds41PrefixEntry *ep : entries) {
            const Ds41PrefixEntry &e = *ep;
            Ds41PrefixFileHeader hd{};
            hd.magic = kFileMagic;
            hd.fingerprint = fingerprint;
            hd.version = kFileVersion;
            hd.flags = e.has_dspark ? kFlagHasDspark : 0u;
            hd.n_tokens = e.n_tokens;
            hd.key_bytes = static_cast<uint32_t>(e.cache_key.size());
            hd.blob_bytes = uint64_t(e.blob.size());
            hd.blob_fnv1a = ds41_fnv1a64(e.blob.data(), e.blob.size());

            // 1. header (64 B zero-padded to 4096 B)
            w.put(&hd, sizeof(hd));
            w.align();
            // 2. tokens (4096-B aligned)
            w.put(e.tokens.data(), e.tokens.size() * sizeof(int32_t));
            w.align();
            // 3. cache_key (4096-B aligned)
            if (!e.cache_key.empty()) {
                w.put(e.cache_key.data(), e.cache_key.size());
                w.align();
            }
            // 4. blob (4096-B aligned)
            w.put(e.blob.data(), e.blob.size());
            w.align();
        }
        w.finish();
        while (::fdatasync(f.fd) != 0) {
            if (errno == EINTR) continue;
            const int en = errno;
            const FileStatus fs = (en == ENOSPC) ? FileStatus::ESTORAGE : FileStatus::ERR_IO;
            throw detail::FileError(fs, std::string("ds41 prefix file fdatasync: ") + std::strerror(en), en);
        }
        return w.written;
    } catch (...) {
        ::unlink(path.c_str());
        throw;
    }
}

inline uint64_t write_entry(const std::string &path, uint64_t fingerprint, const Ds41PrefixEntry &entry) {
    return write_entries(path, fingerprint, {&entry});
}

// Reads all entries written by write_entries; checks magic, version, fingerprint, even n_tokens >= 16, and blob_fnv1a.
inline std::vector<Ds41PrefixEntry> read_entries(const std::string &path, uint64_t expected_fingerprint,
                                                 uint64_t *file_bytes_out = nullptr) {
    return detail::read_entries_impl(path, expected_fingerprint, nullptr, kMaxContextHard, nullptr, file_bytes_out);
}

// Atomic session SAVE: statvfs free-space check (ESTORAGE), write <path>.tmp-<pid>, fdatasync, rename, fsync(parent).
inline FileStatus save_session_file(const std::string &path, uint64_t min_free_bytes, uint64_t fingerprint,
                                    const std::vector<const Ds41PrefixEntry *> &entries, bool *published_out,
                                    std::string *err_out, uint64_t *bytes_out = nullptr) {
    if (published_out != nullptr) *published_out = false;
    if (bytes_out != nullptr) *bytes_out = 0u;
    if (err_out != nullptr) err_out->clear();

    if (path.empty()) {
        if (err_out != nullptr) *err_out = "save: path is empty";
        return FileStatus::ERR_INVAL;
    }
    if (entries.empty() || entries.size() > kMaxFileEntries) {
        if (err_out != nullptr) *err_out = "save: invalid entry count";
        return FileStatus::ERR_INVAL;
    }
    uint64_t need_file = 0u;
    for (const Ds41PrefixEntry *ep : entries) {
        if (ep == nullptr || !detail::is_valid_prefix_len(ep->n_tokens) || ep->tokens.size() != ep->n_tokens ||
            ep->cache_key.size() > kMaxKeyBytes || ep->blob.empty()) {
            if (err_out != nullptr) *err_out = "save: invalid prefix entry";
            return FileStatus::ERR_INVAL;
        }
        need_file += detail::entry_file_bytes(*ep);
    }

    const std::filesystem::path p(path);
    const std::filesystem::path dir = p.has_parent_path() ? p.parent_path() : std::filesystem::path(".");
    struct statvfs vs{};
    if (::statvfs(dir.c_str(), &vs) != 0) {
        if (err_out != nullptr) {
            *err_out = "save: cannot statvfs " + dir.string() + ": " + std::strerror(errno);
        }
        return FileStatus::ERR_IO;
    }
    const uint64_t avail = uint64_t(vs.f_bavail) * uint64_t(vs.f_frsize);
    if (avail < need_file || (avail - need_file) < min_free_bytes) {
        if (err_out != nullptr) {
            *err_out = "save: " + std::to_string(avail >> 20) + " MiB free, file needs " +
                       std::to_string((need_file + (1ull << 20) - 1ull) >> 20) + " MiB plus " +
                       std::to_string(min_free_bytes >> 20) + " MiB kept free";
        }
        return FileStatus::ESTORAGE;
    }

    const std::string tmp = path + ".tmp-" + std::to_string(::getpid());
    uint64_t written = 0u;
    try {
        written = write_entries(tmp, fingerprint, entries);
    } catch (const detail::FileError &fe) {
        ::unlink(tmp.c_str());
        if (err_out != nullptr) *err_out = std::string("save: ") + fe.what();
        return fe.status;
    } catch (const std::exception &ex) {
        ::unlink(tmp.c_str());
        if (err_out != nullptr) *err_out = std::string("save: ") + ex.what();
        return FileStatus::ERR_IO;
    }

    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        const int en = errno;
        ::unlink(tmp.c_str());
        if (err_out != nullptr) *err_out = std::string("save: rename: ") + std::strerror(en);
        return FileStatus::ERR_IO;
    }
    if (published_out != nullptr) *published_out = true;

    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    bool synced = false;
    int sync_err = 0;
    if (dfd >= 0) {
        for (;;) {
            if (::fsync(dfd) == 0) {
                synced = true;
                break;
            }
            if (errno == EINTR) continue;
            sync_err = errno;
            break;
        }
        ::close(dfd);
    } else {
        sync_err = errno;
    }
    if (!synced) {
        if (err_out != nullptr) {
            *err_out = std::string("save: parent directory fsync failed (new file is in place): ") +
                       std::strerror(sync_err);
        }
        return FileStatus::ERR_IO;
    }
    if (bytes_out != nullptr) *bytes_out = written;
    return FileStatus::OK;
}

// Session RESTORE reader: validates magic, version, fingerprint, even n_tokens in [16, max_context),
// DSpark flag, exact layout blob_bytes, and blob_fnv1a checksum.
inline FileStatus read_session_file(const std::string &path, uint64_t expected_fingerprint,
                                    const Ds41PrefixLayout &layout, uint32_t max_context, bool expect_dspark,
                                    std::vector<Ds41PrefixEntry> *entries_out, std::string *err_out,
                                    uint64_t *file_bytes_out = nullptr) {
    if (entries_out != nullptr) entries_out->clear();
    if (err_out != nullptr) err_out->clear();
    if (file_bytes_out != nullptr) *file_bytes_out = 0u;

    if (path.empty() || entries_out == nullptr) {
        if (err_out != nullptr) *err_out = "restore: path or entries_out is null/empty";
        return FileStatus::ERR_INVAL;
    }
    if (expect_dspark && layout.n_dspark_blocks == 0u) {
        if (err_out != nullptr) *err_out = "restore: expect_dspark set with layout.n_dspark_blocks == 0";
        return FileStatus::ERR_INVAL;
    }
    try {
        std::vector<Ds41PrefixEntry> loaded =
            detail::read_entries_impl(path, expected_fingerprint, &layout, max_context, &expect_dspark, file_bytes_out);
        *entries_out = std::move(loaded);
        return FileStatus::OK;
    } catch (const detail::FileError &fe) {
        if (err_out != nullptr) *err_out = std::string("restore: ") + fe.what();
        return fe.status;
    } catch (const std::bad_alloc &) {
        if (err_out != nullptr) *err_out = "restore: out of memory reading session file";
        return FileStatus::ERR_IO;
    } catch (const std::exception &ex) {
        if (err_out != nullptr) *err_out = std::string("restore: ") + ex.what();
        return FileStatus::ERR_IO;
    }
}

// ---- 4. SSD Prefix Tier (*.ds41pfx) ------------------------------------------------------------------------

class Ds41PrefixSsdTier {
  public:
    using Entry = Ds41PrefixEntry;

    struct Meta {
        std::string path;
        uint32_t n_tokens = 0u;
        bool has_dspark = false;
        std::vector<int32_t> tokens;
        std::string cache_key;
        uint64_t blob_bytes = 0u;
        uint64_t file_bytes = 0u;
        uint64_t stamp = 0u;
    };

    // Matches strata_lab_prefix_stats SSD fields.
    struct Stats {
        uint64_t cap_bytes = 0u;
        uint64_t bytes = 0u;
        uint64_t entries = 0u;
        uint64_t stored = 0u;
        uint64_t stored_bytes = 0u;
        uint64_t loaded = 0u;
        uint64_t loaded_bytes = 0u;
        uint64_t dropped = 0u;
        uint64_t failed = 0u;
        double store_ms = 0.0;
        double load_ms = 0.0;
    };

    Ds41PrefixSsdTier() = default;
    Ds41PrefixSsdTier(const Ds41PrefixSsdTier &) = delete;
    Ds41PrefixSsdTier &operator=(const Ds41PrefixSsdTier &) = delete;
    ~Ds41PrefixSsdTier() {
        if (cap_bytes_ > 0u) wipe();
    }

    // Configures the SSD directory (must exist when cap_bytes > 0) and wipes stale *.ds41pfx files only.
    void configure(const std::string &dir, uint64_t cap_bytes, uint64_t fingerprint) {
        if (cap_bytes_ > 0u && !dir_.empty()) wipe();
        dir_ = dir;
        cap_bytes_ = cap_bytes;
        fp_ = fingerprint;
        index_.clear();
        bytes_ = 0u;
        clock_ = 0u;
        seq_ = 0u;
        stats_ = Stats{};
        stats_.cap_bytes = cap_bytes_;
        if (cap_bytes_ == 0u) return;
        struct stat sb{};
        if (::stat(dir_.c_str(), &sb) != 0 || !S_ISDIR(sb.st_mode)) {
            cap_bytes_ = 0u;
            stats_.cap_bytes = 0u;
            throw std::runtime_error("ds41ptier SSD: " + dir_ + " is not a directory");
        }
        wipe();
    }

    void init(const std::string &dir, uint64_t cap_bytes, uint64_t fingerprint) {
        configure(dir, cap_bytes, fingerprint);
    }

    bool enabled() const noexcept { return cap_bytes_ > 0u; }
    uint64_t capacity() const noexcept { return cap_bytes_; }
    size_t size() const noexcept { return index_.size(); }
    uint64_t bytes() const noexcept { return bytes_; }

    Stats stats() const noexcept {
        Stats s = stats_;
        s.cap_bytes = cap_bytes_;
        s.bytes = bytes_;
        s.entries = uint64_t(index_.size());
        return s;
    }

    // Removes ONLY *.ds41pfx files in dir_ (never touches *.q38pfx or other files).
    void wipe() const {
        if (dir_.empty()) return;
        std::unique_ptr<DIR, int (*)(DIR *)> d(::opendir(dir_.c_str()), ::closedir);
        if (!d) return;
        static constexpr const char kExt[] = ".ds41pfx";
        static constexpr size_t kExtLen = sizeof(kExt) - 1u;
        while (dirent *de = ::readdir(d.get())) {
            const std::string name = de->d_name;
            if (name.size() > kExtLen && name.compare(name.size() - kExtLen, kExtLen, kExt) == 0) {
                ::unlink((dir_ + "/" + name).c_str());
            }
        }
    }

    // Stores an evicted/oversized entry as <dir>/<pid>-<seq>.ds41pfx. Never throws.
    bool store(Entry &&e) noexcept {
        if (!enabled()) return false;
        try {
            const auto t0 = std::chrono::steady_clock::now();
            if (e.n_tokens == 0u && !e.tokens.empty()) {
                e.n_tokens = static_cast<uint32_t>(e.tokens.size());
            }
            if (!detail::is_valid_prefix_len(e.n_tokens) || e.tokens.size() != e.n_tokens ||
                e.cache_key.size() > kMaxKeyBytes || e.blob.empty()) {
                ++stats_.dropped;
                return false;
            }
            const uint64_t need = detail::entry_file_bytes(e);
            if (need > cap_bytes_) {
                ++stats_.dropped;
                return false;
            }

            // Deduplicate exact (tokens, cache_key) before LRU eviction.
            for (size_t i = 0u; i < index_.size(); ++i) {
                if (index_[i].tokens == e.tokens && index_[i].cache_key == e.cache_key) {
                    drop(i);
                    break;
                }
            }
            while (bytes_ + need > cap_bytes_ && !index_.empty()) {
                size_t victim = 0u;
                bool victim_same_key = !e.cache_key.empty() && index_[0].cache_key == e.cache_key;
                for (size_t i = 1u; i < index_.size(); ++i) {
                    const bool sk = !e.cache_key.empty() && index_[i].cache_key == e.cache_key;
                    if ((!sk && victim_same_key) || (sk == victim_same_key && index_[i].stamp < index_[victim].stamp)) {
                        victim = i;
                        victim_same_key = sk;
                    }
                }
                drop(victim);
                ++stats_.dropped;
            }

            Meta m{};
            m.path = dir_ + "/" + std::to_string(::getpid()) + "-" + std::to_string(++seq_) + ".ds41pfx";
            m.file_bytes = write_entry(m.path, fp_, e);
            m.n_tokens = e.n_tokens;
            m.has_dspark = e.has_dspark;
            m.blob_bytes = uint64_t(e.blob.size());
            m.tokens = std::move(e.tokens);
            m.cache_key = std::move(e.cache_key);
            m.stamp = ++clock_;

            bytes_ += m.file_bytes;
            ++stats_.stored;
            stats_.stored_bytes += m.file_bytes;
            index_.push_back(std::move(m));
            stats_.store_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return true;
        } catch (...) {
            ++stats_.failed;
            ++stats_.dropped;
            return false;
        }
    }

    // Side-effect-free lookup returning matched prefix token count (0 if none), and optional blob size.
    uint32_t plan(const int32_t *ids, uint32_t n_ids, const std::string &cache_key,
                  uint64_t *blob_bytes_out = nullptr) const noexcept {
        const ptrdiff_t idx = find_match_idx(ids, n_ids, cache_key);
        if (idx < 0) {
            if (blob_bytes_out != nullptr) *blob_bytes_out = 0u;
            return 0u;
        }
        const Meta &m = index_[size_t(idx)];
        if (blob_bytes_out != nullptr) *blob_bytes_out = m.blob_bytes;
        return m.n_tokens;
    }

    // Loads best matching prefix entry from SSD into out. When remove_file is true, deletes the file and drops
    // the index entry (for promotion back into RAM); when false (e.g. entry > ram_cap), keeps it on SSD and
    // refreshes its LRU stamp.
    bool load(const int32_t *ids, uint32_t n_ids, const std::string &cache_key, bool remove_file, Entry &out) {
        const ptrdiff_t idx = find_match_idx(ids, n_ids, cache_key);
        if (idx < 0) return false;
        return load_idx(size_t(idx), remove_file, out);
    }

    // Non-destructive exact-length load for SAVE.
    bool find_exact(const std::vector<int32_t> &tokens, uint32_t len, Entry &out) {
        if (len == 0u || len > tokens.size()) return false;
        ptrdiff_t best = -1;
        for (size_t i = 0u; i < index_.size(); ++i) {
            const Meta &m = index_[i];
            if (m.n_tokens != len || m.tokens.size() != len) continue;
            if (!std::equal(m.tokens.begin(), m.tokens.end(), tokens.begin())) continue;
            if (best < 0 || m.stamp > index_[size_t(best)].stamp) best = static_cast<ptrdiff_t>(i);
        }
        if (best < 0) return false;
        return load_idx(size_t(best), /*remove_file=*/false, out);
    }

    // Non-destructive newest-entry load for SAVE.
    bool newest(Entry &out) {
        if (index_.empty()) return false;
        size_t best = 0u;
        for (size_t i = 1u; i < index_.size(); ++i) {
            if (index_[i].stamp > index_[best].stamp) best = i;
        }
        return load_idx(best, /*remove_file=*/false, out);
    }

  private:
    void drop(size_t i) noexcept {
        ::unlink(index_[i].path.c_str());
        bytes_ -= index_[i].file_bytes;
        index_.erase(index_.begin() + static_cast<ptrdiff_t>(i));
    }

    ptrdiff_t find_match_idx(const int32_t *ids, uint32_t n_ids, const std::string &cache_key) const noexcept {
        ptrdiff_t best = -1;
        uint32_t best_len = 0u;
        bool best_km = false;
        uint64_t best_stamp = 0u;
        for (size_t i = 0u; i < index_.size(); ++i) {
            const Meta &m = index_[i];
            if (m.n_tokens < best_len) continue;
            if (!detail::tokens_strict_prefix(m.tokens, m.n_tokens, ids, n_ids)) continue;
            const bool km = !cache_key.empty() && m.cache_key == cache_key;
            if (best < 0 || detail::is_better_match(m.n_tokens, km, m.stamp, best_len, best_km, best_stamp)) {
                best = static_cast<ptrdiff_t>(i);
                best_len = m.n_tokens;
                best_km = km;
                best_stamp = m.stamp;
            }
        }
        return best;
    }

    bool load_idx(size_t idx, bool remove_file, Entry &out) {
        const auto t0 = std::chrono::steady_clock::now();
        const std::string path = index_[idx].path;
        const uint64_t fbytes = index_[idx].file_bytes;
        try {
            std::vector<Entry> es = read_entries(path, fp_);
            if (es.empty()) throw detail::FileError(FileStatus::ERR_IO, "ds41ptier SSD: empty file");
            out = std::move(es.front());
        } catch (...) {
            // Broken/missing file: remove it from index and disk so it cannot fail repeatedly.
            drop(idx);
            ++stats_.failed;
            return false;
        }
        if (remove_file) {
            drop(idx);
        } else {
            index_[idx].stamp = ++clock_;
        }
        ++stats_.loaded;
        stats_.loaded_bytes += fbytes;
        stats_.load_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    std::string dir_;
    uint64_t cap_bytes_ = 0u;
    uint64_t fp_ = 0u;
    uint64_t bytes_ = 0u;
    uint64_t clock_ = 0u;
    uint64_t seq_ = 0u;
    std::vector<Meta> index_;
    Stats stats_{};
};

} // namespace ds41ptier
