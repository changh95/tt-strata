// SPDX-FileCopyrightText: 2026 the tt-strata authors
// SPDX-License-Identifier: Apache-2.0

// tt-strata Q-L C2-1: a host-RAM tier under tt-lab's GDDR6 prefix cache (qwen38_prefix_cache.h). An entry the GDDR6 cache evicts
// (PagedPrefixCache::take_evicted) is copied, before the device overwrites its slot or pages, from GDDR6 into anonymous host memory
// through the host's BAR4 path (C2-0, queue294: 1.4-1.7 GB/s a chip read, 5.3-5.7 GB/s a chip write, one thread a chip). On admission
// a host entry longer than the GDDR6 match is written back into a GDDR6 snapshot slot and pages that prepare_save plans, and the normal
// restore follows. The bytes are the cache firmware's own (qwen38_bm_cache.h, Q38CacheCopyDesc): per chip, for channels 0..7 the
// snapshot's GDN state [gdn_l][98,304 B] and conv [gdn_l][3,840 B]; the QSA tails [qsa_l][10,240 B] (one channel: snap & 7, row
// snap >> 3); for channels 0..3 the PLE history (46,080 B) and H_res (10,240 B); then per KV page, for channels 0..7, the KV
// [qsa_l][4 x kv_blk] and idx_k [qsa_l][1,024 B] rows. A blob does not depend on the slot or page numbers it came from.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "qwen38_prefix_cache.h"

namespace q38srv {

struct PrefixPoolLayout {
    uint32_t gdn_state = 0u, gdn_conv = 0u, qsa_tail = 0u, ple_hist = 0u, hres = 0u, kv_pages = 0u, ik_pages = 0u;
    uint32_t gdn_l = 0u, qsa_l = 0u, kv_blk = 0u;

    static constexpr uint32_t kChannels = 8u;
    static constexpr uint32_t kGdnStateLayer = 98304u, kGdnConvLayer = 3840u, kQsaTail = 10240u, kPleHist = 46080u, kHres = 10240u;
    static constexpr uint32_t kIkRow = 1024u;

    uint64_t snap_bytes() const { // one chip
        return uint64_t(kChannels) * gdn_l * (kGdnStateLayer + kGdnConvLayer) + uint64_t(qsa_l) * kQsaTail + 4ull * (kPleHist + kHres);
    }
    uint64_t page_bytes() const { // one chip
        return uint64_t(kChannels) * qsa_l * (4ull * kv_blk + kIkRow);
    }
};

// One copy between a chip's pool and a contiguous blob (read: pool -> blob; write: blob -> pool). Io has
// read_dram(chip, ch, offset, ptr, bytes) and write_dram(chip, ch, offset, ptr, bytes).
template <class Io>
void prefix_pool_copy(Io &io, size_t chip, const PrefixPoolLayout &L, uint32_t snap, const uint16_t *pids, size_t n_pages,
                      uint8_t *blob, bool to_blob) {
    auto xfer = [&](uint32_t ch, uint64_t off, uint64_t bytes) {
        if (to_blob) io.read_dram(chip, ch, off, blob, bytes);
        else io.write_dram(chip, ch, off, blob, bytes);
        blob += bytes;
    };
    const uint64_t st = uint64_t(L.gdn_l) * PrefixPoolLayout::kGdnStateLayer, cv = uint64_t(L.gdn_l) * PrefixPoolLayout::kGdnConvLayer;
    for (uint32_t ch = 0u; ch < PrefixPoolLayout::kChannels; ++ch) {
        xfer(ch, L.gdn_state + uint64_t(snap) * st, st);
        xfer(ch, L.gdn_conv + uint64_t(snap) * cv, cv);
    }
    const uint64_t tl = uint64_t(L.qsa_l) * PrefixPoolLayout::kQsaTail;
    xfer(snap & 7u, L.qsa_tail + uint64_t(snap >> 3) * tl, tl);
    for (uint32_t ch = 0u; ch < 4u; ++ch) {
        xfer(ch, L.ple_hist + uint64_t(snap) * PrefixPoolLayout::kPleHist, PrefixPoolLayout::kPleHist);
        xfer(ch, L.hres + uint64_t(snap) * PrefixPoolLayout::kHres, PrefixPoolLayout::kHres);
    }
    const uint64_t kv = uint64_t(L.qsa_l) * 4u * L.kv_blk, ik = uint64_t(L.qsa_l) * PrefixPoolLayout::kIkRow;
    for (size_t p = 0u; p < n_pages; ++p) {
        for (uint32_t ch = 0u; ch < PrefixPoolLayout::kChannels; ++ch) {
            xfer(ch, L.kv_pages + uint64_t(pids[p]) * kv, kv);
            xfer(ch, L.ik_pages + uint64_t(pids[p]) * ik, ik);
        }
    }
}

class PrefixHostTier {
  public:
    struct HEntry {
        std::vector<int32_t> tokens;
        PagedPrefixCache::MediaKeys media_keys;
        std::string cache_key;
        uint64_t ple_prev[2]{0u, 0u};
        bool has_hres = false;
        uint32_t n_pages = 0u;
        std::vector<std::vector<uint8_t>> chip_blob; // one blob a chip: the snapshot, then n_pages pages
        uint64_t bytes = 0u;
        uint64_t last_used = 0u;
    };

    struct Stats {
        uint64_t spills = 0u, spill_bytes = 0u, restores = 0u, restore_bytes = 0u, dropped = 0u, too_short = 0u, failed = 0u;
        double spill_ms = 0.0, restore_ms = 0.0;
        uint64_t entries = 0u, bytes = 0u;
    };

    void init(uint64_t cap_bytes, uint32_t spill_min_tokens, uint32_t restore_min_tokens) {
        cap_ = cap_bytes;
        spill_min_ = spill_min_tokens;
        restore_min_ = restore_min_tokens;
        entries_.clear();
        bytes_ = 0u;
        clock_ = 0u;
        stats_ = Stats{};
    }
    bool enabled() const { return cap_ > 0u; }
    // tt-strata Q-L C2-2: where entries go that leave RAM (LRU) or never fit it; unset: they are dropped.
    std::function<void(HEntry &&)> overflow;
    void set_parallel(bool on) { parallel_ = on; } // one thread a chip (silicon); off: the chips one after the other (the simulator)
    uint32_t spill_min() const { return spill_min_; }
    uint32_t restore_min() const { return restore_min_; }
    uint64_t capacity() const { return cap_; }
    Stats stats() const {
        Stats s = stats_;
        s.entries = entries_.size();
        s.bytes = bytes_;
        return s;
    }

    // The longest host entry whose tokens are a strict prefix of `tokens` (the GDDR6 lookup's rule, allow_exact = false).
    int find(const std::vector<int32_t> &tokens, const PagedPrefixCache::MediaKeys &media, const std::string &key,
             size_t &matched) const {
        matched = 0u;
        int best = -1;
        bool best_km = false;
        for (size_t i = 0u; i < entries_.size(); ++i) {
            const HEntry &e = entries_[i];
            if (e.tokens.size() >= tokens.size() || e.tokens.size() < matched) continue;
            const bool km = !key.empty() && e.cache_key == key;
            if (e.tokens.size() == matched && (best_km || !km)) continue;
            if (!std::equal(e.tokens.begin(), e.tokens.end(), tokens.begin())) continue;
            if (!PagedPrefixCache::media_keys_match_prefix(e.media_keys, media, e.tokens.size())) continue;
            matched = e.tokens.size();
            best = int(i);
            best_km = km;
        }
        return best;
    }

    HEntry take(int idx) {
        HEntry e = std::move(entries_.at(size_t(idx)));
        bytes_ -= e.bytes;
        entries_.erase(entries_.begin() + idx);
        return e;
    }

    // Keeps e (the newest), dropping the least recently used entries to stay within the capacity; an entry larger than it is dropped.
    void put(HEntry &&e) {
        if (e.bytes > cap_) {
            if (overflow) overflow(std::move(e));
            else ++stats_.dropped;
            return;
        }
        for (size_t i = 0u; i < entries_.size(); ++i) { // the same prefix again: keep the newer copy only
            if (entries_[i].tokens == e.tokens && entries_[i].media_keys == e.media_keys) {
                bytes_ -= entries_[i].bytes;
                entries_.erase(entries_.begin() + ptrdiff_t(i));
                break;
            }
        }
        while (bytes_ + e.bytes > cap_ && !entries_.empty()) {
            size_t lru = 0u;
            for (size_t i = 1u; i < entries_.size(); ++i)
                if (entries_[i].last_used < entries_[lru].last_used) lru = i;
            bytes_ -= entries_[lru].bytes;
            HEntry out = std::move(entries_[lru]);
            entries_.erase(entries_.begin() + ptrdiff_t(lru));
            if (overflow) overflow(std::move(out));
            else ++stats_.dropped;
        }
        e.last_used = ++clock_;
        bytes_ += e.bytes;
        entries_.push_back(std::move(e));
    }

    // Copies an evicted GDDR6 entry (snapshot slot `snap`, its pages) into host memory, one thread a chip. False when it is shorter
    // than spill_min (nothing copied).
    // Never throws: a copy that fails (memory, threads, the BAR path) drops the entry, so the GDDR6 cache never depends on this tier.
    template <class Io>
    bool spill(Io &io, size_t n_chips, const PrefixPoolLayout &L, uint32_t snap, const PagedPrefixCache::Entry &ge) noexcept {
        try {
            return spill_impl(io, n_chips, L, snap, ge);
        } catch (...) {
            ++stats_.dropped;
            ++stats_.failed;
            return false;
        }
    }

    template <class Io>
    bool spill_impl(Io &io, size_t n_chips, const PrefixPoolLayout &L, uint32_t snap, const PagedPrefixCache::Entry &ge) {
        if (!enabled()) return false;
        if (ge.tokens.size() < spill_min_) {
            ++stats_.too_short;
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        HEntry h{};
        h.tokens = ge.tokens;
        h.media_keys = ge.media_keys;
        h.cache_key = ge.cache_key;
        h.ple_prev[0] = ge.ple_prev[0];
        h.ple_prev[1] = ge.ple_prev[1];
        h.has_hres = ge.has_hres;
        h.n_pages = uint32_t(ge.kv_pages.size());
        const uint64_t per_chip = L.snap_bytes() + uint64_t(h.n_pages) * L.page_bytes();
        if (per_chip * n_chips > cap_ && !overflow) {
            ++stats_.dropped;
            return false;
        }
        h.chip_blob.assign(n_chips, std::vector<uint8_t>(per_chip));
        run_per_chip(n_chips, [&](size_t c) {
            prefix_pool_copy(io, c, L, snap, ge.kv_pages.data(), ge.kv_pages.size(), h.chip_blob[c].data(), true);
        });
        h.bytes = per_chip * n_chips;
        stats_.spill_bytes += h.bytes;
        ++stats_.spills;
        put(std::move(h));
        stats_.spill_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    // Writes a host entry into GDDR6 snapshot slot `snap` and pages pids[first_page .. n_pages) (pages before first_page are shared with
    // a GDDR6 donor that already holds them), one thread a chip.
    template <class Io>
    void write_back(Io &io, size_t n_chips, const PrefixPoolLayout &L, uint32_t snap, const std::vector<uint16_t> &pids,
                    uint32_t first_page, const HEntry &h) {
        const auto t0 = std::chrono::steady_clock::now();
        if (pids.size() != h.n_pages || h.chip_blob.size() != n_chips) throw std::logic_error("prefix host tier: entry shape");
        run_per_chip(n_chips, [&](size_t c) {
            // the snapshot (first_page = 0 pages), then the pages the donor does not hold
            uint8_t *blob = const_cast<uint8_t *>(h.chip_blob[c].data());
            prefix_pool_copy(io, c, L, snap, pids.data(), 0u, blob, false);
            const uint64_t skip = L.snap_bytes() + uint64_t(first_page) * L.page_bytes();
            prefix_pool_copy_pages(io, c, L, pids.data() + first_page, h.n_pages - first_page, blob + skip);
            // The writes are posted: read one word back from the last block written on every channel, so they have all landed before
            // the device's RESTORE reads them (run_cache_copy reads back its own descriptor writes the same way).
            uint32_t word = 0u;
            const uint64_t cv = uint64_t(L.gdn_l) * PrefixPoolLayout::kGdnConvLayer, ik = uint64_t(L.qsa_l) * PrefixPoolLayout::kIkRow;
            for (uint32_t ch = 0u; ch < PrefixPoolLayout::kChannels; ++ch) {
                if (h.n_pages > first_page) io.read_dram(c, ch, L.ik_pages + uint64_t(pids[h.n_pages - 1u]) * ik + ik - 4u, &word, 4u);
                else io.read_dram(c, ch, L.gdn_conv + uint64_t(snap) * cv + cv - 4u, &word, 4u);
            }
        });
        ++stats_.restores;
        stats_.restore_bytes += (L.snap_bytes() + uint64_t(h.n_pages - first_page) * L.page_bytes()) * n_chips;
        stats_.restore_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

  private:
    template <class Io>
    static void prefix_pool_copy_pages(Io &io, size_t chip, const PrefixPoolLayout &L, const uint16_t *pids, size_t n, uint8_t *blob) {
        const uint64_t kv = uint64_t(L.qsa_l) * 4u * L.kv_blk, ik = uint64_t(L.qsa_l) * PrefixPoolLayout::kIkRow;
        for (size_t p = 0u; p < n; ++p) {
            for (uint32_t ch = 0u; ch < PrefixPoolLayout::kChannels; ++ch) {
                io.write_dram(chip, ch, L.kv_pages + uint64_t(pids[p]) * kv, blob, kv);
                blob += kv;
                io.write_dram(chip, ch, L.ik_pages + uint64_t(pids[p]) * ik, blob, ik);
                blob += ik;
            }
        }
    }

    template <class F>
    void run_per_chip(size_t n_chips, F &&f) const {
        if (!parallel_ || n_chips < 2u) {
            for (size_t c = 0u; c < n_chips; ++c) f(c);
            return;
        }
        std::vector<std::thread> th;
        std::vector<std::exception_ptr> err(n_chips);
        th.reserve(n_chips);
        try {
            for (size_t c = 0u; c < n_chips; ++c) {
                th.emplace_back([&, c]() {
                    try {
                        f(c);
                    } catch (...) {
                        err[c] = std::current_exception();
                    }
                });
            }
        } catch (...) { // a thread that could not start: join the ones that did, then report it
            for (auto &t : th) t.join();
            throw;
        }
        for (auto &t : th) t.join();
        for (auto &e : err)
            if (e) std::rethrow_exception(e);
    }

    std::vector<HEntry> entries_;
    uint64_t cap_ = 0u, bytes_ = 0u, clock_ = 0u;
    uint32_t spill_min_ = 2048u, restore_min_ = 256u;
    bool parallel_ = true;
    Stats stats_{};
};

} // namespace q38srv
