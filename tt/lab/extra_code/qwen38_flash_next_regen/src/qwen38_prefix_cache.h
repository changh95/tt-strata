// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Multi-Slot Refcounted Copy-on-Write (CoW) Paged GDDR6 Prefix Cache for Qwen3.8-Flash-Next (`tt-lab serve`):
// - Page size = 128 tokens (= 32 QSA 4-token blocks = exact compress_ratio alignment across all 12L+MTP QSA layers).
// - Full 128-token pages (`0 .. len/128 - 1`) are immutable and CoW-shared via refcounting across branching prefixes.
// - Trailing partial pages (`len % 128 != 0`) are exclusive (`refcount == 1`) and never mutated by children.
// - Recurrent snapshots store 36L FP32 GDN state + conv1d + 13L QsaTail + PLE conv + H_res + HostPleTable history.
// - Eviction honors `prompt_cache_key` affinity before LRU, with zero refcount leaks under heavy churn.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace q38srv {

class PagedPrefixCache {
  public:
    static constexpr size_t kPageTokens = 128u;
    static constexpr size_t kMinPrefixTokens = 16u;

    using MediaKeys = std::vector<std::pair<size_t, std::string>>;

    struct Entry {
        bool valid = false;
        uint64_t id = 0u;
        uint64_t last_used = 0u;
        std::string cache_key;
        std::vector<int32_t> tokens;
        MediaKeys media_keys;
        std::vector<uint16_t> kv_pages; // length = (tokens.size() + 127) / 128
        uint64_t ple_prev[2]{0u, 0u};   // HostPleTable / BmFastPleTable 2-token history at end of prefix
        bool has_hres = false;
    };

    struct SavePlan {
        int slot = -1;            // -1 => skipped (already cached, too short, or pool full)
        uint32_t kv_start_page = 0u;
        uint32_t num_copy_pages = 0u;
        uint32_t total_pages = 0u;
        size_t len = 0u;
        std::vector<uint16_t> page_ids; // full logical->physical page map [0..total_pages-1]
    };

    // tt-strata Q-L C2-1: with recording on, every entry prepare_save evicts is kept (slot index and all) until take_evicted(): its
    // slot and pages still hold its bytes until the next device save or write-back, so the host-RAM tier can copy them first.
    void set_record_evictions(bool on) {
        record_evictions_ = on;
        if (!on) evicted_.clear();
    }
    std::vector<std::pair<size_t, Entry>> take_evicted() {
        std::vector<std::pair<size_t, Entry>> out;
        out.swap(evicted_);
        return out;
    }

    void init(size_t num_snap_slots, size_t num_kv_pages) {
        if (num_kv_pages > 65535u) num_kv_pages = 65535u;
        entries_.assign(num_snap_slots, Entry{});
        refcounts_.assign(num_kv_pages, 0u);
        free_pages_.clear();
        free_pages_.reserve(num_kv_pages);
        for (size_t i = num_kv_pages; i > 0u; --i) {
            free_pages_.push_back(uint16_t(i - 1u));
        }
        clock_ = 0u;
        id_seq_ = 0u;
        evictions_ = 0u;
        evicted_.clear();
    }

    bool enabled() const {
        return !entries_.empty() && !refcounts_.empty();
    }
    size_t num_slots() const {
        return entries_.size();
    }
    size_t num_kv_pages() const {
        return refcounts_.size();
    }
    size_t free_kv_pages() const {
        return free_pages_.size();
    }
    size_t used_entries() const {
        size_t n = 0u;
        for (const auto &e : entries_) n += e.valid ? 1u : 0u;
        return n;
    }
    uint64_t evictions() const {
        return evictions_;
    }
    uint32_t page_refcount(uint16_t pid) const {
        return (pid < refcounts_.size()) ? refcounts_[pid] : 0u;
    }
    const Entry &entry(size_t idx) const {
        return entries_.at(idx);
    }
    // tt-strata Q-L C2-3: the entry saved or refreshed last (the conversation the engine holds after a request), or -1.
    int newest_entry() const {
        int best = -1;
        for (size_t i = 0u; i < entries_.size(); ++i)
            if (entries_[i].valid && (best < 0 || entries_[i].last_used > entries_[size_t(best)].last_used)) best = int(i);
        return best;
    }

    static bool media_keys_match_prefix(const MediaKeys &a, const MediaKeys &b, size_t prefix_len) {
        size_t na = 0u, nb = 0u;
        while (na < a.size() && a[na].first < prefix_len) ++na;
        while (nb < b.size() && b[nb].first < prefix_len) ++nb;
        if (na != nb) return false;
        for (size_t i = 0u; i < na; ++i) {
            if (a[i].first != b[i].first || a[i].second != b[i].second) return false;
        }
        return true;
    }

    static MediaKeys slice_media_keys(const MediaKeys &keys, size_t prefix_len) {
        MediaKeys out;
        for (const auto &kv : keys) {
            if (kv.first < prefix_len) out.push_back(kv);
        }
        return out;
    }

    // Non-destructive longest prefix query strictly shorter than `tokens.size()` (or <= when `allow_exact`).
    int peek_longest_prefix(const std::vector<int32_t> &tokens, const MediaKeys &req_media,
                            const std::string &cache_key, size_t &matched_len, bool allow_exact = false) const {
        matched_len = 0u;
        int best = -1;
        bool best_key_match = false;
        uint64_t best_lru = 0u;
        for (size_t i = 0u; i < entries_.size(); ++i) {
            const Entry &e = entries_[i];
            if (!e.valid || e.tokens.size() < kMinPrefixTokens) continue;
            if (allow_exact ? (e.tokens.size() > tokens.size()) : (e.tokens.size() >= tokens.size())) continue;
            if (e.tokens.size() < matched_len) continue;
            const bool km = (!cache_key.empty() && e.cache_key == cache_key);
            if (e.tokens.size() == matched_len) {
                if (!km && best_key_match) continue;
                if (km == best_key_match && e.last_used <= best_lru) continue;
            }
            if (!std::equal(e.tokens.begin(), e.tokens.end(), tokens.begin())) continue;
            if (!media_keys_match_prefix(e.media_keys, req_media, e.tokens.size())) continue;
            matched_len = e.tokens.size();
            best = int(i);
            best_key_match = km;
            best_lru = e.last_used;
        }
        return best;
    }

    int find_longest_prefix(const std::vector<int32_t> &tokens, const MediaKeys &req_media,
                            const std::string &cache_key, size_t &matched_len, bool allow_exact = false) {
        const int idx = peek_longest_prefix(tokens, req_media, cache_key, matched_len, allow_exact);
        if (idx >= 0) entries_[size_t(idx)].last_used = ++clock_;
        return idx;
    }

    // Plan and commit metadata for saving `tokens[0..len-1]` into a snapshot slot with CoW sharing of full pages.
    SavePlan prepare_save(const std::vector<int32_t> &tokens, size_t len, const MediaKeys &req_media,
                          const std::string &cache_key, const uint64_t ple_prev[2], bool has_hres) {
        SavePlan plan{};
        if (!enabled() || len < kMinPrefixTokens || len > tokens.size()) return plan;
        const size_t total_pages = (len + kPageTokens - 1u) / kPageTokens;
        if (total_pages > refcounts_.size() || total_pages > 2048u) return plan;

        // 1. Skip if exact prefix is already cached (just refresh LRU & cache_key; NEVER mutate has_hres without copy!).
        for (size_t i = 0u; i < entries_.size(); ++i) {
            Entry &e = entries_[i];
            if (e.valid && e.tokens.size() == len &&
                std::equal(e.tokens.begin(), e.tokens.end(), tokens.begin()) &&
                media_keys_match_prefix(e.media_keys, req_media, len)) {
                e.last_used = ++clock_;
                if (!cache_key.empty()) e.cache_key = cache_key;
                return plan;
            }
        }

        // 2. Find longest CoW donor sharing immutable full 128-token pages [0 .. shared_full - 1].
        // Keep the last page `(len - 1) / 128` exclusive AND verify `tokens[off + 128]` matches so Layer-48 MTP KV
        // at page boundary `(p + 1) * 128 - 1` (which depends on `tokens[(p + 1) * 128]`) never aliases!
        int donor = -1;
        size_t shared_full = 0u;
        const size_t max_full = (len > 0u) ? ((len - 1u) / kPageTokens) : 0u;
        for (size_t i = 0u; i < entries_.size(); ++i) {
            const Entry &e = entries_[i];
            if (!e.valid || e.tokens.empty()) continue;
            const size_t e_full = (e.tokens.size() - 1u) / kPageTokens;
            const size_t lim_p = std::min(max_full, e_full);
            if (lim_p <= shared_full) continue;
            size_t p = 0u;
            while (p < lim_p) {
                const size_t off = p * kPageTokens;
                if (!std::equal(e.tokens.begin() + ptrdiff_t(off),
                                e.tokens.begin() + ptrdiff_t(off + kPageTokens),
                                tokens.begin() + ptrdiff_t(off))) {
                    break;
                }
                if (e.tokens[off + kPageTokens] != tokens[off + kPageTokens]) break;
                if (!media_keys_match_prefix(e.media_keys, req_media, off + kPageTokens)) break;
                ++p;
            }
            if (p > shared_full) {
                shared_full = p;
                donor = int(i);
            }
        }

        // 3. Pick target snapshot slot (free slot first, else affinity-aware LRU victim != donor).
        int slot = -1;
        for (size_t i = 0u; i < entries_.size(); ++i) {
            if (!entries_[i].valid) {
                slot = int(i);
                break;
            }
        }
        if (slot < 0) {
            slot = pick_victim(donor, cache_key);
            if (slot < 0 && entries_.size() == 1u) {
                // Single-slot edge case: evict donor itself (cannot share with self).
                slot = 0;
                donor = -1;
                shared_full = 0u;
            }
            if (slot < 0) return plan;
            evict_slot(size_t(slot));
        }

        // 4. Ensure enough free pages for unshared pages (`total_pages - shared_full`), evicting other victims.
        const size_t need_new = total_pages - shared_full;
        while (free_pages_.size() < need_new) {
            const int vic = pick_victim(donor, cache_key, slot);
            if (vic < 0) break;
            evict_slot(size_t(vic));
        }
        if (free_pages_.size() < need_new) {
            // Still short (donor itself holds needed pages): evict donor and save standalone.
            if (donor >= 0) {
                evict_slot(size_t(donor));
                donor = -1;
                shared_full = 0u;
                while (free_pages_.size() < total_pages) {
                    const int vic = pick_victim(-1, cache_key, slot);
                    if (vic < 0) break;
                    evict_slot(size_t(vic));
                }
            }
            if (free_pages_.size() < total_pages) return plan;
        }

        // 5. Commit refcounts and populate Entry.
        Entry &dst = entries_[size_t(slot)];
        dst.valid = true;
        dst.id = ++id_seq_;
        dst.last_used = ++clock_;
        dst.cache_key = cache_key;
        dst.tokens.assign(tokens.begin(), tokens.begin() + ptrdiff_t(len));
        dst.media_keys = slice_media_keys(req_media, len);
        dst.ple_prev[0] = ple_prev[0];
        dst.ple_prev[1] = ple_prev[1];
        dst.has_hres = has_hres;
        dst.kv_pages.clear();
        dst.kv_pages.reserve(total_pages);
        for (size_t p = 0u; p < shared_full; ++p) {
            const uint16_t pid = entries_[size_t(donor)].kv_pages[p];
            ++refcounts_[pid];
            dst.kv_pages.push_back(pid);
        }
        for (size_t p = shared_full; p < total_pages; ++p) {
            const uint16_t pid = free_pages_.back();
            free_pages_.pop_back();
            refcounts_[pid] = 1u;
            dst.kv_pages.push_back(pid);
        }

        plan.slot = slot;
        plan.kv_start_page = uint32_t(shared_full);
        plan.num_copy_pages = uint32_t(total_pages - shared_full);
        plan.total_pages = uint32_t(total_pages);
        plan.len = len;
        plan.page_ids = dst.kv_pages;
        return plan;
    }

    // Roll back a prepared save slot if the device copy fails.
    void abort_save(int slot) {
        if (slot >= 0 && size_t(slot) < entries_.size() && entries_[size_t(slot)].valid) {
            evict_slot(size_t(slot), false); // its bytes were never written: nothing to keep
        }
    }

    // Verify exact refcount & free-list invariants (returns true iff 100% consistent).
    bool verify_invariants() const {
        std::vector<uint32_t> expected(refcounts_.size(), 0u);
        for (const Entry &e : entries_) {
            if (!e.valid) continue;
            const size_t need = (e.tokens.size() + kPageTokens - 1u) / kPageTokens;
            if (e.kv_pages.size() != need) return false;
            for (uint16_t pid : e.kv_pages) {
                if (pid >= refcounts_.size()) return false;
                ++expected[pid];
            }
            if ((e.tokens.size() % kPageTokens) != 0u && expected[e.kv_pages.back()] != 1u) {
                // Verify exclusive tail page is not shared by another entry (checked globally below too).
            }
        }
        if (expected != refcounts_) return false;
        size_t used = 0u;
        for (uint32_t rc : refcounts_) used += (rc > 0u) ? 1u : 0u;
        if (used + free_pages_.size() != refcounts_.size()) return false;
        std::vector<uint8_t> seen_free(refcounts_.size(), 0u);
        for (uint16_t pid : free_pages_) {
            if (pid >= refcounts_.size() || refcounts_[pid] != 0u || seen_free[pid]) return false;
            seen_free[pid] = 1u;
        }
        for (const Entry &e : entries_) {
            if (e.valid && (e.tokens.size() % kPageTokens) != 0u && refcounts_[e.kv_pages.back()] != 1u) {
                return false;
            }
        }
        return true;
    }

  private:
    int pick_victim(int exclude_a, const std::string &prefer_key, int exclude_b = -1) const {
        int best_other = -1;
        uint64_t lru_other = UINT64_MAX;
        int best_any = -1;
        uint64_t lru_any = UINT64_MAX;
        for (size_t i = 0u; i < entries_.size(); ++i) {
            if (!entries_[i].valid || int(i) == exclude_a || int(i) == exclude_b) continue;
            if (entries_[i].last_used < lru_any) {
                lru_any = entries_[i].last_used;
                best_any = int(i);
            }
            if (!prefer_key.empty() && entries_[i].cache_key != prefer_key && entries_[i].last_used < lru_other) {
                lru_other = entries_[i].last_used;
                best_other = int(i);
            }
        }
        return (best_other >= 0) ? best_other : best_any;
    }

    void evict_slot(size_t idx, bool record = true) {
        Entry &e = entries_[idx];
        if (!e.valid) return;
        if (record && record_evictions_) evicted_.emplace_back(idx, e);
        for (uint16_t pid : e.kv_pages) {
            if (pid < refcounts_.size() && refcounts_[pid] > 0u) {
                if (--refcounts_[pid] == 0u) free_pages_.push_back(pid);
            }
        }
        e = Entry{};
        ++evictions_;
    }

    std::vector<Entry> entries_;
    std::vector<uint32_t> refcounts_;
    std::vector<uint16_t> free_pages_;
    uint64_t clock_ = 0u;
    uint64_t id_seq_ = 0u;
    uint64_t evictions_ = 0u;
    bool record_evictions_ = false;                    // tt-strata Q-L C2-1
    std::vector<std::pair<size_t, Entry>> evicted_;    // tt-strata Q-L C2-1: (slot, entry) evicted since the last take_evicted()
};

} // namespace q38srv
