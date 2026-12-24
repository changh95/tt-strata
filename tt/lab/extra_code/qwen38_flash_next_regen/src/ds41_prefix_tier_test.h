// SPDX-FileCopyrightText: 2026 the tt-strata authors
// SPDX-License-Identifier: Apache-2.0

// Self-contained host tests for DeepSeek-V4.1-Flash prefix cache tiers and session files (ds41_prefix_tier.h):
//   (a) exact blob_bytes at L = 16, 18, 1024, 4096, 32768, 131072 (trunk-only and +DSpark);
//   (b) 4-chip striped save_blob from slot 2 -> parallel broadcast restore_blob to slot 3 on fake 4-chip x 8-ch DRAM
//       at L = 18, 26, 1024 (exact bytes, untouched sibling slots, untouched rows >= L/ratio, 4x8 fence calls);
//   (c) RAM LRU eviction -> SSD *.ds41pfx spill -> SSD reload, entry > ram_cap read-without-delete, *.q38pfx untouched;
//   (d) 2-entry SAVE/RESTORE round-trip, ESTORAGE, wrong magic ("Q38PFX1"), wrong fingerprint, odd n_tokens,
//       oversized n_tokens >= context, DSpark mismatch, and 1-bit blob corruption caught by blob_fnv1a.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "ds41_prefix_tier.h"

namespace ds41ptier_test {

inline void need(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("ds41 prefix tier test: " + what);
}

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string &tag) {
        namespace fs = std::filesystem;
        const std::string name = "ds41_ptier_" + tag + "_" + std::to_string(::getpid());
        if (fs::is_directory("_out")) {
            path = fs::path("_out") / name;
        } else {
            path = fs::temp_directory_path() / name;
        }
        fs::remove_all(path);
        fs::create_directories(path);
    }
    TempDir(const TempDir &) = delete;
    TempDir &operator=(const TempDir &) = delete;
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// Builds the canonical 40-layer DS41 layout with KV sources {2(r2), 8(r2), 14(r2), 20(r1)} and 3 DSpark blocks,
// tightly laid out for `n_slots` concurrent slots and `max_ctx` context length.
inline ds41ptier::Ds41PrefixLayout make_ds41_layout(uint32_t n_layers, uint32_t n_slots, uint32_t max_ctx,
                                                    uint32_t n_dspark_blocks, uint32_t &end_addr_out) {
    ds41ptier::Ds41PrefixLayout lay{};
    lay.n_layers = n_layers;
    lay.n_dspark_blocks = n_dspark_blocks;
    lay.slot_ring_stride = ds41ptier::kRingChBytes;
    lay.slot_state_stride = ds41ptier::kStateBytes;
    const uint32_t rows_r1 = max_ctx + 8u;
    const uint32_t rows_r2 = max_ctx / 2u + 8u;
    lay.slot_ckv_r1 = ((rows_r1 + 7u) / 8u) * ds41ptier::kCkvRowBytes;
    lay.slot_ckv_r2 = ((rows_r2 + 7u) / 8u) * ds41ptier::kCkvRowBytes;
    lay.slot_ik_r1 = ((rows_r1 + 7u) / 8u) * ds41ptier::kIkRowBytes;
    lay.slot_ik_r2 = ((rows_r2 + 7u) / 8u) * ds41ptier::kIkRowBytes;

    uint32_t cur = 0x1000u; // non-zero base so state_dram != 0
    lay.ring_dram.resize(n_layers);
    for (uint32_t l = 0u; l < n_layers; ++l) {
        lay.ring_dram[l] = cur;
        cur += n_slots * lay.slot_ring_stride;
    }

    auto add_kv = [&](uint32_t layer, uint32_t ratio, bool has_ik) {
        ds41ptier::Ds41PrefixLayout::KvSrc ks{};
        ks.layer = layer;
        ks.ratio = ratio;
        ks.has_ik = has_ik;
        ks.ckv_dram = cur;
        cur += n_slots * (ratio == 2u ? lay.slot_ckv_r2 : lay.slot_ckv_r1);
        if (has_ik) {
            ks.ik_dram = cur;
            cur += n_slots * (ratio == 2u ? lay.slot_ik_r2 : lay.slot_ik_r1);
        }
        if (ratio == 2u) {
            ks.state_dram = cur;
            cur += n_slots * lay.slot_state_stride;
        }
        lay.kv_srcs.push_back(ks);
    };

    if (n_layers >= 21u) {
        add_kv(2u, 2u, true);
        add_kv(8u, 2u, true);
        add_kv(14u, 2u, true);
        add_kv(20u, 1u, true);
    } else {
        add_kv(1u, 2u, true);
        add_kv(2u, 1u, true);
    }

    for (uint32_t b = 0u; b < n_dspark_blocks; ++b) {
        lay.dspark_ring_dram[b] = cur;
        cur += n_slots * lay.slot_ring_stride;
    }
    end_addr_out = cur + 4096u;
    return lay;
}

// (a) Exact byte counts at L = 16, 18, 1024, 4096, 32768, 131072 (trunk-only and +DSpark).
inline void test_blob_bytes() {
    using ds41ptier::Ds41PrefixLayout;

    // rows_ch corner cases
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        need(Ds41PrefixLayout::rows_ch(0u, ch) == 0u, "rows_ch(0)");
        need(Ds41PrefixLayout::rows_ch(1u, ch) == (ch == 0u ? 1u : 0u), "rows_ch(1)");
        need(Ds41PrefixLayout::rows_ch(9u, ch) == (ch == 0u ? 2u : 1u), "rows_ch(9)");
        need(Ds41PrefixLayout::rows_ch(13u, ch) == (ch < 5u ? 2u : 1u), "rows_ch(13)");
        need(Ds41PrefixLayout::rows_ch(18u, ch) == (ch < 2u ? 3u : 2u), "rows_ch(18)");
    }

    uint32_t end_addr = 0u;
    const Ds41PrefixLayout lay = make_ds41_layout(40u, 1u, 131072u, 3u, end_addr);
    constexpr uint64_t kDsparkBytes = 3ull * 8ull * 16384ull; // 393,216 B

    struct Case {
        uint32_t L;
        uint64_t trunk;
    };
    const Case cases[] = {
        {16u, 5318656ull},
        {18u, 5325056ull},
        {1024u, 8544256ull},
        {4096u, 18374656ull},
        {32768u, 110125056ull},
        {131072u, 424697856ull},
    };
    for (const Case &tc : cases) {
        const uint64_t got_trunk = lay.blob_bytes(tc.L, false);
        const uint64_t got_ds = lay.blob_bytes(tc.L, true);
        need(got_trunk == tc.trunk, "trunk blob_bytes at L=" + std::to_string(tc.L) + " got=" +
                                        std::to_string(got_trunk) + " want=" + std::to_string(tc.trunk));
        need(got_ds == tc.trunk + kDsparkBytes,
             "+DSpark blob_bytes at L=" + std::to_string(tc.L) + " got=" + std::to_string(got_ds));
    }
    need(lay.blob_bytes(1024u, true) == 8937472ull, "L=1024 +DSpark exact 8,937,472");

    // Disabled DSpark ignores include_dspark=true; has_ik=false and state_dram=0 reduce exact byte count.
    Ds41PrefixLayout lay_no_ds = lay;
    lay_no_ds.n_dspark_blocks = 0u;
    need(lay_no_ds.blob_bytes(1024u, true) == 8544256ull, "n_dspark_blocks=0 ignores include_dspark");

    Ds41PrefixLayout lay_trim = lay_no_ds;
    lay_trim.kv_srcs[0].has_ik = false;    // drops 512 * 256 = 131,072 B at L=1024
    lay_trim.kv_srcs[1].state_dram = 0u;   // drops 8,192 B
    need(lay_trim.blob_bytes(1024u, false) == 8544256ull - 131072ull - 8192ull, "has_ik=false & state_dram=0");
}

// Fake 4-chip x 8-channel DRAM: every chip starts with identical replicated bytes that vary by (ch, offset)
// so any wrong channel, wrong slot stride, or wrong offset immediately fails byte equality.
struct FakeDram4 {
    uint32_t bytes_per_ch = 0u;
    std::vector<std::vector<uint8_t>> mem; // [chip * 8 + ch]

    explicit FakeDram4(uint32_t bpc) : bytes_per_ch(bpc), mem(32u, std::vector<uint8_t>(bpc)) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            for (uint32_t o = 0u; o < bpc; ++o) {
                const uint8_t v = static_cast<uint8_t>(((o * 131u) ^ (o >> 7) ^ (o >> 15) ^ (ch * 37u) ^ 0xA5u) & 0xFFu);
                for (uint32_t c = 0u; c < 4u; ++c) mem[c * 8u + ch][o] = v;
            }
        }
    }

    void read(uint32_t chip, uint32_t ch, uint64_t addr, void *dst, size_t n) const {
        need(chip < 4u && ch < 8u && addr + n <= uint64_t(bytes_per_ch), "fake read out of range");
        std::memcpy(dst, mem[chip * 8u + ch].data() + addr, n);
    }

    void write(uint32_t chip, uint32_t ch, uint64_t addr, const void *src, size_t n) {
        need(chip < 4u && ch < 8u && addr + n <= uint64_t(bytes_per_ch), "fake write out of range");
        std::memcpy(mem[chip * 8u + ch].data() + addr, src, n);
    }
};

// (b) 4-chip striped save_blob from slot 2 -> parallel broadcast restore_blob to slot 3 at L = 18, 26, 1024.
inline void test_save_and_restore_blob() {
    uint32_t end_addr = 0u;
    const ds41ptier::Ds41PrefixLayout lay = make_ds41_layout(40u, 4u, 1088u, 3u, end_addr);

    struct Case {
        uint32_t L;
        bool include_dspark;
    };
    const Case cases[] = {
        {18u, true},
        {26u, false},
        {1024u, true},
    };

    for (const Case &tc : cases) {
        FakeDram4 dram(end_addr);
        // Distinct per-slot tag XORed into every slot's memory so slot 2 != slot 3 everywhere.
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint8_t tag = static_cast<uint8_t>((s + 1u) * 0x33u);
            auto xor_slot = [&](uint32_t base, uint32_t stride, uint32_t ch_lo, uint32_t ch_hi) {
                const uint32_t off = base + s * stride;
                for (uint32_t c = 0u; c < 4u; ++c) {
                    for (uint32_t ch = ch_lo; ch < ch_hi; ++ch) {
                        uint8_t *p = dram.mem[c * 8u + ch].data() + off;
                        for (uint32_t k = 0u; k < stride; ++k) p[k] ^= tag;
                    }
                }
            };
            for (uint32_t l = 0u; l < lay.n_layers; ++l) xor_slot(lay.ring_dram[l], lay.slot_ring_stride, 0u, 8u);
            for (const auto &ks : lay.kv_srcs) {
                xor_slot(ks.ckv_dram, ks.ratio == 2u ? lay.slot_ckv_r2 : lay.slot_ckv_r1, 0u, 8u);
                if (ks.has_ik) xor_slot(ks.ik_dram, ks.ratio == 2u ? lay.slot_ik_r2 : lay.slot_ik_r1, 0u, 8u);
                if (ks.ratio == 2u && ks.state_dram != 0u) xor_slot(ks.state_dram, lay.slot_state_stride, 0u, 1u);
            }
            for (uint32_t b = 0u; b < lay.n_dspark_blocks; ++b) {
                xor_slot(lay.dspark_ring_dram[b], lay.slot_ring_stride, 0u, 8u);
            }
        }

        const uint64_t expected_sz = lay.blob_bytes(tc.L, tc.include_dspark);
        std::vector<uint8_t> blob(size_t(expected_sz), 0xCCu);
        std::atomic<uint64_t> total_read_bytes{0u};
        std::atomic<uint32_t> chip_ch_reads[4][8] = {};

        ds41ptier::save_blob(
            lay, /*slot=*/2u, tc.L, tc.include_dspark, blob.data(),
            [&](uint32_t chip, uint32_t ch, uint64_t addr, void *dst, size_t n) {
                // Verify strict 4-chip striping: chip c only reads channels 2*c and 2*c+1.
                need(ch == chip * 2u || ch == chip * 2u + 1u, "save_blob violated 4-chip channel striping");
                dram.read(chip, ch, addr, dst, n);
                total_read_bytes.fetch_add(uint64_t(n), std::memory_order_relaxed);
                chip_ch_reads[chip][ch].fetch_add(1u, std::memory_order_relaxed);
            });

        need(total_read_bytes.load() == expected_sz, "save_blob total read bytes mismatch at L=" + std::to_string(tc.L));
        for (uint32_t c = 0u; c < 4u; ++c) {
            need(chip_ch_reads[c][2u * c].load() > 0u && chip_ch_reads[c][2u * c + 1u].load() > 0u,
                 "save_blob chip did not read both striped channels");
        }

        // Snapshot DRAM before restoring into slot 3.
        const FakeDram4 before = dram;
        std::atomic<uint32_t> fence_calls[4][8] = {};

        ds41ptier::restore_blob(
            lay, /*slot=*/3u, tc.L, tc.include_dspark, blob.data(),
            [&](uint32_t chip, uint32_t ch, uint64_t addr, const void *src, size_t n) {
                dram.write(chip, ch, addr, src, n);
            },
            [&](uint32_t chip, uint32_t ch, uint64_t addr) {
                need((addr & 3u) == 0u, "fence_dram addr not 4-byte aligned");
                uint32_t word = 0u;
                dram.read(chip, ch, addr, &word, sizeof(word));
                fence_calls[chip][ch].fetch_add(1u, std::memory_order_relaxed);
            });

        // 1) Every chip x channel must have been fenced exactly once (4 x 8 = 32 calls).
        for (uint32_t c = 0u; c < 4u; ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                need(fence_calls[c][ch].load() == 1u,
                     "restore_blob missing fence on chip=" + std::to_string(c) + " ch=" + std::to_string(ch));
            }
        }

        // 2) Build expected post-restore DRAM by copying ONLY slot 2's active prefix regions into slot 3 on `before`.
        FakeDram4 want = before;
        for (uint32_t c = 0u; c < 4u; ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                auto copy_reg = [&](uint32_t base, uint32_t stride, uint32_t len) {
                    if (len == 0u) return;
                    std::memcpy(want.mem[c * 8u + ch].data() + base + 3u * stride,
                                before.mem[c * 8u + ch].data() + base + 2u * stride, len);
                };
                for (uint32_t l = 0u; l < lay.n_layers; ++l) {
                    copy_reg(lay.ring_dram[l], lay.slot_ring_stride, ds41ptier::kRingChBytes);
                }
                for (const auto &ks : lay.kv_srcs) {
                    const uint32_t r = ds41ptier::Ds41PrefixLayout::rows_ch(tc.L / ks.ratio, ch);
                    copy_reg(ks.ckv_dram, ks.ratio == 2u ? lay.slot_ckv_r2 : lay.slot_ckv_r1,
                             r * ds41ptier::kCkvRowBytes);
                    if (ks.has_ik) {
                        copy_reg(ks.ik_dram, ks.ratio == 2u ? lay.slot_ik_r2 : lay.slot_ik_r1,
                                 r * ds41ptier::kIkRowBytes);
                    }
                    if (ch == 0u && ks.ratio == 2u && ks.state_dram != 0u) {
                        copy_reg(ks.state_dram, lay.slot_state_stride, ds41ptier::kStateBytes);
                    }
                }
                if (tc.include_dspark) {
                    for (uint32_t b = 0u; b < lay.n_dspark_blocks; ++b) {
                        copy_reg(lay.dspark_ring_dram[b], lay.slot_ring_stride, ds41ptier::kRingChBytes);
                    }
                }
            }
        }

        // Exact byte-for-byte check across ALL 4 chips x 8 channels (covers slot 3 active bytes, untouched rows
        // >= L/ratio, untouched DSpark when include_dspark=false, and untouched sibling slots 0, 1, 2!).
        for (uint32_t c = 0u; c < 4u; ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                need(dram.mem[c * 8u + ch] == want.mem[c * 8u + ch],
                     "restore_blob DRAM mismatch at L=" + std::to_string(tc.L) + " chip=" + std::to_string(c) +
                         " ch=" + std::to_string(ch));
            }
        }
    }
}

inline ds41ptier::Ds41PrefixEntry make_entry(int32_t tok_seed, uint32_t n_tokens, size_t blob_len,
                                             const std::string &key, bool has_dspark = false) {
    ds41ptier::Ds41PrefixEntry e{};
    e.n_tokens = n_tokens;
    e.has_dspark = has_dspark;
    e.cache_key = key;
    e.tokens.resize(n_tokens);
    for (uint32_t i = 0u; i < n_tokens; ++i) {
        e.tokens[i] = tok_seed * 1000 + static_cast<int32_t>(i);
    }
    e.blob.resize(blob_len);
    for (size_t i = 0u; i < blob_len; ++i) {
        e.blob[i] = static_cast<uint8_t>(((i * 73u) ^ uint64_t(tok_seed * 17) ^ (i >> 6)) & 0xFFu);
    }
    return e;
}

// (c) RAM LRU eviction -> SSD *.ds41pfx spill -> SSD reload, entry > ram_cap read-without-delete, *.q38pfx untouched.
inline void test_ram_and_ssd_tiers() {
    namespace fs = std::filesystem;
    TempDir td("tiers");
    const fs::path q38_sentinel = td.path / "keep_me.q38pfx";
    const fs::path stale_ds41 = td.path / "999999-1.ds41pfx";
    {
        std::ofstream(q38_sentinel) << "qwen38-prefix";
        std::ofstream(stale_ds41) << "stale-ds41";
    }

    constexpr uint64_t kFp = 0x123456789ABCDEF0ull;
    ds41ptier::Ds41PrefixSsdTier ssd;
    // Enough room for 4 files (~28 KiB each for 16 KiB blobs, plus a 64 KiB entry = ~80 KiB file).
    ssd.configure(td.path.string(), 256ull * 1024ull, kFp);
    need(!fs::exists(stale_ds41), "ssd.configure did not wipe stale *.ds41pfx");
    need(fs::exists(q38_sentinel), "ssd.configure must NOT touch *.q38pfx");

    ds41ptier::Ds41PrefixRamTier ram;
    ram.configure(4096u, 4u);
    need(ram.spill_min() == 16u, "spill_min must be enforced >= 16");

    // RAM matching rules: strict prefix, even length >= 16, longest wins, tie -> cache_key -> stamp, dedup in-place.
    ram.configure(128ull * 1024ull, 16u);
    need(!ram.put(make_entry(1, 14u, 4096u, "k")), "n_tokens < 16 rejected");
    need(!ram.put(make_entry(1, 17u, 4096u, "k")), "odd n_tokens rejected");
    need(ram.stats().too_short == 2u, "too_short counter");

    auto a32 = make_entry(10, 32u, 4096u, "userA");
    auto b32 = make_entry(10, 32u, 4096u, "userB"); // same tokens, different cache_key
    auto a48 = make_entry(10, 48u, 4096u, "userA"); // longer prefix sharing first 32 tokens
    need(ram.put(a32) && ram.put(b32) && ram.put(a48), "put 3 matching entries");
    need(ram.stats().entries == 3u, "3 entries in RAM");

    // Exact length query (32 tokens) must NOT match 32-token entry (need >= 1 token left for head).
    need(ram.plan(a32.tokens.data(), 32u, "userA") == 0u, "exact-length query must not match");
    need(ram.lookup(a32.tokens.data(), 32u, "userA") == nullptr, "lookup exact-length must return null");

    // 40-token query matches 32-token entries; cache_key tie-break picks "userB" over "userA".
    std::vector<int32_t> q40(a48.tokens.begin(), a48.tokens.begin() + 40);
    const auto *hit_b = ram.lookup(q40.data(), 40u, "userB");
    need(hit_b != nullptr && hit_b->n_tokens == 32u && hit_b->cache_key == "userB", "cache_key tie-break");
    // Multiple concurrent users hit the same RAM entry (kept in RAM).
    const auto *hit_b2 = ram.lookup(q40.data(), 40u, "userB");
    need(hit_b2 != nullptr && hit_b2->id == hit_b->id && ram.stats().restores == 2u && ram.stats().entries == 3u,
         "entry stays in RAM across repeated lookups");

    // 60-token query prefers longest (48 tokens) even when cache_key matches shorter entry.
    std::vector<int32_t> q60 = a48.tokens;
    q60.resize(60u, 999);
    const auto *hit_48 = ram.lookup(q60.data(), 60u, "userB");
    need(hit_48 != nullptr && hit_48->n_tokens == 48u && hit_48->cache_key == "userA", "longest prefix wins");

    // Deduplicate exact (tokens, cache_key) in-place.
    auto b32_v2 = b32;
    b32_v2.blob[0] ^= 0xFFu;
    need(ram.put(b32_v2), "dedup update");
    need(ram.stats().entries == 3u, "dedup did not grow entry count");
    const auto *hit_b3 = ram.lookup(q40.data(), 40u, "userB");
    need(hit_b3 != nullptr && hit_b3->blob[0] == b32_v2.blob[0], "dedup updated blob in-place");

    // RAM LRU eviction -> SSD spill (room for 2 x 16 KiB entries = 36 KiB).
    ram.configure(36ull * 1024ull, 16u);
    auto on_evict = [&](ds41ptier::Entry &&ev) { (void)ssd.store(std::move(ev)); };
    auto e1 = make_entry(1, 32u, 16384u, "key1", false);
    auto e2 = make_entry(2, 32u, 16384u, "key2", false);
    auto e3 = make_entry(3, 32u, 16384u, "key1", false); // shares "key1" -> prefers evicting e2 ("key2") over e1!
    need(ram.put(e1, on_evict) && ram.put(e2, on_evict), "put e1, e2");
    need(ram.stats().entries == 2u && ssd.stats().entries == 0u, "both in RAM");
    need(ram.put(e3, on_evict), "put e3 evicts non-matching cache_key e2");
    need(ram.stats().entries == 2u && ssd.stats().entries == 1u, "e2 spilled to SSD");

    std::vector<int32_t> q1 = e1.tokens;
    q1.push_back(77);
    std::vector<int32_t> q2 = e2.tokens;
    q2.push_back(77);
    need(ram.plan(q1.data(), uint32_t(q1.size()), "key1") == 32u, "e1 kept in RAM (matching cache_key)");
    need(ram.plan(q2.data(), uint32_t(q2.size()), "key2") == 0u, "e2 evicted from RAM");
    need(ssd.plan(q2.data(), uint32_t(q2.size()), "key2") == 32u, "e2 found on SSD");

    // Reload e2 from SSD with remove_file=true -> deletes *.ds41pfx file.
    ds41ptier::Entry loaded_e2{};
    need(ssd.load(q2.data(), uint32_t(q2.size()), "key2", /*remove_file=*/true, loaded_e2), "ssd load remove=true");
    need(loaded_e2.tokens == e2.tokens && loaded_e2.cache_key == "key2" && loaded_e2.blob == e2.blob,
         "ssd reloaded e2 bytes");
    need(ssd.stats().entries == 0u && ssd.stats().loaded == 1u, "ssd stats after remove_file=true");

    // Entry larger than ram_cap (64 KiB > 36 KiB) overflows directly to SSD, and reads WITHOUT deleting!
    auto big = make_entry(9, 64u, 65536u, "bigkey", true);
    need(!ram.put(big, on_evict), "entry > ram_cap returns false and overflows to SSD");
    need(ram.stats().entries == 2u && ssd.stats().entries == 1u, "RAM untouched, big on SSD");

    std::vector<int32_t> qbig = big.tokens;
    qbig.push_back(42);
    uint64_t big_blob_bytes = 0u;
    need(ssd.plan(qbig.data(), uint32_t(qbig.size()), "bigkey", &big_blob_bytes) == 64u &&
             big_blob_bytes == 65536u && big_blob_bytes > ram.capacity(),
         "ssd.plan reports blob_bytes > ram_cap");

    ds41ptier::Entry big_back1{}, big_back2{};
    need(ssd.load(qbig.data(), uint32_t(qbig.size()), "bigkey", /*remove_file=*/false, big_back1),
         "ssd read-without-delete #1");
    need(big_back1.tokens == big.tokens && big_back1.has_dspark && big_back1.blob == big.blob, "big blob #1");
    need(ssd.stats().entries == 1u, "big stays indexed on SSD");
    need(ssd.load(qbig.data(), uint32_t(qbig.size()), "bigkey", /*remove_file=*/false, big_back2),
         "ssd read-without-delete #2");
    need(big_back2.blob == big.blob && ssd.stats().loaded == 3u, "big blob #2");

    // find_exact & newest on both RAM and SSD (non-destructive).
    need(ram.find_exact(e1.tokens, 32u) != nullptr && ram.newest() != nullptr, "ram find_exact & newest");
    ds41ptier::Entry exact_big{}, newest_ssd{};
    need(ssd.find_exact(big.tokens, 64u, exact_big) && exact_big.blob == big.blob, "ssd find_exact");
    need(ssd.newest(newest_ssd) && newest_ssd.tokens == big.tokens, "ssd newest");

    // Verify at least one *.ds41pfx file exists now, then wipe() removes ONLY *.ds41pfx and keeps *.q38pfx!
    size_t ds41_count = 0u;
    for (const auto &de : fs::directory_iterator(td.path)) {
        if (de.path().extension() == ".ds41pfx") ++ds41_count;
    }
    need(ds41_count == 1u, "expected 1 *.ds41pfx file before wipe");
    ssd.wipe();
    ds41_count = 0u;
    for (const auto &de : fs::directory_iterator(td.path)) {
        if (de.path().extension() == ".ds41pfx") ++ds41_count;
    }
    need(ds41_count == 0u, "wipe removed all *.ds41pfx files");
    need(fs::exists(q38_sentinel), "wipe left *.q38pfx completely untouched");
}

// Helper to copy a file and patch bytes at a given offset (for corruption / bad-header tests).
inline void copy_and_patch(const std::filesystem::path &src, const std::filesystem::path &dst, size_t offset,
                           const void *patch, size_t patch_len) {
    std::ifstream in(src, std::ios::binary);
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    need(offset + patch_len <= buf.size(), "patch offset out of range");
    std::memcpy(buf.data() + offset, patch, patch_len);
    std::ofstream out(dst, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
    need(out.good(), "write patched file");
}

// (d) 2-entry SAVE/RESTORE round-trip, ESTORAGE, wrong magic ("Q38PFX1"), wrong fingerprint, odd n_tokens,
//     oversized n_tokens >= context, DSpark mismatch, and 1-bit blob corruption caught by blob_fnv1a.
inline void test_session_files_and_validation() {
    namespace fs = std::filesystem;
    TempDir td("session");

    uint32_t end_addr = 0u;
    const ds41ptier::Ds41PrefixLayout lay = make_ds41_layout(4u, 1u, 128u, 3u, end_addr);
    const uint64_t fp = ds41ptier::ds41_prefix_fingerprint(lay, "deepseek-v4.1-flash-unit-test");

    const auto e_end = make_entry(5, 64u, size_t(lay.blob_bytes(64u, true)), "conv-end", true);
    const auto e_turn = make_entry(6, 32u, size_t(lay.blob_bytes(32u, true)), "turn-ckpt", true);

    const fs::path sess = td.path / "session.ds41pfx";
    bool published = false;
    std::string err;
    uint64_t written = 0u;
    auto st = ds41ptier::save_session_file(sess.string(), 0u, fp, {&e_end, &e_turn}, &published, &err, &written);
    need(st == ds41ptier::FileStatus::OK && published && written > 0u && (written % 4096u) == 0u,
         "2-entry save_session_file failed: " + err);
    need(!fs::exists(sess.string() + ".tmp-" + std::to_string(::getpid())), "tmp file left behind after rename");

    // 1) Round-trip 2 entries
    std::vector<ds41ptier::Entry> got;
    uint64_t fbytes = 0u;
    st = ds41ptier::read_session_file(sess.string(), fp, lay, /*max_context=*/4096u, /*expect_dspark=*/true, &got, &err,
                                      &fbytes);
    need(st == ds41ptier::FileStatus::OK && fbytes == written && got.size() == 2u, "2-entry restore failed: " + err);
    need(got[0].n_tokens == 64u && got[0].has_dspark && got[0].cache_key == "conv-end" &&
             got[0].tokens == e_end.tokens && got[0].blob == e_end.blob,
         "entry 0 round-trip mismatch");
    need(got[1].n_tokens == 32u && got[1].has_dspark && got[1].cache_key == "turn-ckpt" &&
             got[1].tokens == e_turn.tokens && got[1].blob == e_turn.blob,
         "entry 1 round-trip mismatch");

    // 2) ESTORAGE via min_free_bytes = UINT64_MAX
    const fs::path no_room = td.path / "no_room.ds41pfx";
    published = true;
    st = ds41ptier::save_session_file(no_room.string(), UINT64_MAX, fp, {&e_end}, &published, &err);
    need(st == ds41ptier::FileStatus::ESTORAGE && !published && !fs::exists(no_room), "ESTORAGE check");

    // 3) Wrong magic ("Q38PFX1\0")
    const fs::path bad_magic = td.path / "bad_magic.ds41pfx";
    const uint64_t q38_magic = 0x0031584650383351ull; // "Q38PFX1\0"
    copy_and_patch(sess, bad_magic, 0u, &q38_magic, sizeof(q38_magic));
    st = ds41ptier::read_session_file(bad_magic.string(), fp, lay, 4096u, true, &got, &err);
    need(st == ds41ptier::FileStatus::ERR_INVAL && got.empty(), "wrong magic must return ERR_INVAL");

    // 4) Wrong fingerprint
    st = ds41ptier::read_session_file(sess.string(), fp ^ 0x42ull, lay, 4096u, true, &got, &err);
    need(st == ds41ptier::FileStatus::ERR_INVAL && got.empty(), "wrong fingerprint must return ERR_INVAL");

    // 5) Odd n_tokens in header (offsetof(Ds41PrefixFileHeader, n_tokens) == 24)
    const fs::path odd_tok = td.path / "odd_tok.ds41pfx";
    const uint32_t odd_n = 63u;
    copy_and_patch(sess, odd_tok, offsetof(ds41ptier::Ds41PrefixFileHeader, n_tokens), &odd_n, sizeof(odd_n));
    st = ds41ptier::read_session_file(odd_tok.string(), fp, lay, 4096u, true, &got, &err);
    need(st == ds41ptier::FileStatus::ERR_INVAL && got.empty(), "odd n_tokens must return ERR_INVAL");

    // 6) Oversized n_tokens >= context (e_end has 64 tokens: context=64 must fail, context=65 must pass)
    st = ds41ptier::read_session_file(sess.string(), fp, lay, /*max_context=*/64u, true, &got, &err);
    need(st == ds41ptier::FileStatus::ERR_INVAL && got.empty(), "n_tokens >= context must return ERR_INVAL");
    st = ds41ptier::read_session_file(sess.string(), fp, lay, /*max_context=*/65u, true, &got, &err);
    need(st == ds41ptier::FileStatus::OK && got.size() == 2u, "n_tokens < context (64 < 65) must pass");

    // 7) DSpark expectation mismatch
    ds41ptier::Ds41PrefixLayout lay_no_ds = lay;
    lay_no_ds.n_dspark_blocks = 0u;
    st = ds41ptier::read_session_file(sess.string(), fp, lay_no_ds, 4096u, /*expect_dspark=*/false, &got, &err);
    need(st == ds41ptier::FileStatus::ERR_INVAL && got.empty(), "DSpark mismatch must return ERR_INVAL");

    // 8) 1-bit blob corruption caught by blob_fnv1a
    // Entry 0 layout: 4096 (header) + 4096 (64 int32 tokens) + 4096 ("conv-end" cache_key) = blob starts at 12288.
    const fs::path bad_bit = td.path / "bad_bit.ds41pfx";
    {
        std::ifstream in(sess, std::ios::binary);
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const size_t flip_off = 3u * 4096u + 137u;
        need(flip_off < raw.size(), "flip offset in range");
        raw[flip_off] ^= 0x01u;
        std::ofstream out(bad_bit, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(raw.data()), static_cast<std::streamsize>(raw.size()));
    }
    st = ds41ptier::read_session_file(bad_bit.string(), fp, lay, 4096u, true, &got, &err);
    need(st == ds41ptier::FileStatus::ERR_IO && got.empty() && err.find("checksum") != std::string::npos,
         "1-bit blob corruption must be caught by blob_fnv1a, got err=" + err);

    // 9) Truncated file caught as ERR_IO
    const fs::path trunc_f = td.path / "trunc.ds41pfx";
    {
        std::ifstream in(sess, std::ios::binary);
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        need(raw.size() > 8192u, "raw size");
        raw.resize(raw.size() - 4096u);
        std::ofstream out(trunc_f, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(raw.data()), static_cast<std::streamsize>(raw.size()));
    }
    st = ds41ptier::read_session_file(trunc_f.string(), fp, lay, 4096u, true, &got, &err);
    need(st == ds41ptier::FileStatus::ERR_IO && got.empty(), "truncated file must return ERR_IO");

    // 10) Non-4K-multiple blob (L=18) + empty cache_key 2-entry round-trip
    {
        const auto e_unaligned = make_entry(7, 18u, size_t(lay.blob_bytes(18u, true)), "", true);
        need((e_unaligned.blob.size() % 4096u) != 0u, "L=18 blob should be non-4K-multiple");
        const fs::path ua_path = td.path / "unaligned.ds41pfx";
        bool pub2 = false;
        uint64_t w2 = 0u;
        st = ds41ptier::save_session_file(ua_path.string(), 0u, fp, {&e_unaligned, &e_turn}, &pub2, &err, &w2);
        need(st == ds41ptier::FileStatus::OK && pub2 && (w2 % 4096u) == 0u, "unaligned save failed: " + err);
        st = ds41ptier::read_session_file(ua_path.string(), fp, lay, 4096u, true, &got, &err);
        need(st == ds41ptier::FileStatus::OK && got.size() == 2u && got[0].cache_key.empty() &&
                 got[0].blob == e_unaligned.blob && got[1].blob == e_turn.blob,
             "unaligned + empty cache_key round-trip failed: " + err);
    }
}

inline void run_all() {
    test_blob_bytes();
    test_save_and_restore_blob();
    test_ram_and_ssd_tiers();
    test_session_files_and_validation();
    std::printf("ds41 prefix tier: blob_bytes, 4-chip save/restore, RAM+SSD tiers, session SAVE/RESTORE: pass\n");
}

} // namespace ds41ptier_test
