// SPDX-FileCopyrightText: 2026 the tt-strata authors
// SPDX-License-Identifier: Apache-2.0

// Host tests of the Q-L C2-1 prefix host tier (qwen38_prefix_host_tier.h) and PagedPrefixCache's eviction record, on a fake GDDR6
// (per chip and channel, a byte array addressed like the device's pool):
// - every byte the cache firmware's layout names for a slot and its pages goes to the blob, and nothing else;
// - spill from slot a / pages P, write back into slot b / pages Q: slot b and Q then hold exactly slot a's and P's old bytes, with the
//   QSA tails on the right channel row for each slot; pages a donor shares are left alone;
// - prepare_save's evictions are recorded (slot and entry), abort_save's are not; the RAM tier's LRU bound, lookup and replacement.
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "qwen38_prefix_file.h"
#include "qwen38_prefix_host_tier.h"

#include <filesystem>

namespace q38ptier_test {

inline void need(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("prefix host tier: " + what);
}

// A fake GDDR6: chip x channel byte arrays, every byte initially a function of (chip, channel, offset).
struct FakeDram {
    size_t chips, bytes;
    std::vector<std::vector<uint8_t>> mem; // [chip * 8 + ch]
    uint64_t reads = 0u, writes = 0u;
    FakeDram(size_t c, size_t b) : chips(c), bytes(b), mem(c * 8u, std::vector<uint8_t>(b)) {
        for (size_t i = 0; i < mem.size(); ++i)
            for (size_t o = 0; o < b; ++o) mem[i][o] = uint8_t((o * 131u) ^ (i * 29u) ^ (o >> 8));
    }
    void read_dram(size_t chip, uint32_t ch, uint64_t off, void *p, uint64_t n) {
        need(off + n <= bytes && chip < chips && ch < 8u, "fake read out of range");
        std::memcpy(p, mem[chip * 8u + ch].data() + off, n);
        reads += n;
    }
    void write_dram(size_t chip, uint32_t ch, uint64_t off, const void *p, uint64_t n) {
        need(off + n <= bytes && chip < chips && ch < 8u, "fake write out of range");
        std::memcpy(mem[chip * 8u + ch].data() + off, p, n);
        writes += n;
    }
};

// A small layout (2 GDN layers, 3 QSA layers, kv_blk 64) with 10 snapshot slots and 12 pages, regions apart.
inline q38srv::PrefixPoolLayout small_layout() {
    q38srv::PrefixPoolLayout L{};
    L.gdn_l = 2u;
    L.qsa_l = 3u;
    L.kv_blk = 64u;
    L.gdn_state = 0x0u;
    L.gdn_conv = L.gdn_state + 10u * L.gdn_l * q38srv::PrefixPoolLayout::kGdnStateLayer;
    L.qsa_tail = L.gdn_conv + 10u * L.gdn_l * q38srv::PrefixPoolLayout::kGdnConvLayer;
    L.ple_hist = L.qsa_tail + 2u * L.qsa_l * q38srv::PrefixPoolLayout::kQsaTail;
    L.hres = L.ple_hist + 10u * q38srv::PrefixPoolLayout::kPleHist;
    L.kv_pages = L.hres + 10u * q38srv::PrefixPoolLayout::kHres;
    L.ik_pages = L.kv_pages + 12u * L.qsa_l * 4u * L.kv_blk;
    return L;
}

inline size_t pool_end(const q38srv::PrefixPoolLayout &L) {
    return L.ik_pages + 12u * L.qsa_l * q38srv::PrefixPoolLayout::kIkRow;
}

// The bytes slot s and pages pids hold on one chip, in the blob order (the reference the copy must match).
inline std::vector<uint8_t> expected_blob(const FakeDram &d, size_t chip, const q38srv::PrefixPoolLayout &L, uint32_t s,
                                          const std::vector<uint16_t> &pids) {
    std::vector<uint8_t> out;
    auto take = [&](uint32_t ch, uint64_t off, uint64_t n) {
        const auto &m = d.mem[chip * 8u + ch];
        out.insert(out.end(), m.begin() + ptrdiff_t(off), m.begin() + ptrdiff_t(off + n));
    };
    const uint64_t st = uint64_t(L.gdn_l) * 98304u, cv = uint64_t(L.gdn_l) * 3840u, tl = uint64_t(L.qsa_l) * 10240u;
    for (uint32_t ch = 0; ch < 8u; ++ch) {
        take(ch, L.gdn_state + s * st, st);
        take(ch, L.gdn_conv + s * cv, cv);
    }
    take(s & 7u, L.qsa_tail + (s >> 3) * tl, tl);
    for (uint32_t ch = 0; ch < 4u; ++ch) {
        take(ch, L.ple_hist + s * 46080u, 46080u);
        take(ch, L.hres + s * 10240u, 10240u);
    }
    const uint64_t kv = uint64_t(L.qsa_l) * 4u * L.kv_blk, ik = uint64_t(L.qsa_l) * 1024u;
    for (uint16_t p : pids)
        for (uint32_t ch = 0; ch < 8u; ++ch) {
            take(ch, L.kv_pages + p * kv, kv);
            take(ch, L.ik_pages + p * ik, ik);
        }
    return out;
}

inline void test_spill_and_write_back() {
    const auto L = small_layout();
    FakeDram d(4u, pool_end(L));
    q38srv::PagedPrefixCache::Entry ge{};
    ge.valid = true;
    ge.tokens.assign(300u, 7);
    ge.kv_pages = {5u, 2u, 9u};
    ge.ple_prev[0] = 11u;
    ge.ple_prev[1] = 12u;
    ge.has_hres = true;
    const uint32_t a = 9u; // row 1 of channel 1's QSA tails
    std::vector<std::vector<uint8_t>> ref(4u);
    for (size_t c = 0; c < 4u; ++c) ref[c] = expected_blob(d, c, L, a, ge.kv_pages);
    need(ref[0].size() == L.snap_bytes() + 3u * L.page_bytes(), "blob size formula");

    q38srv::PrefixHostTier t;
    t.init(64ull << 20, 256u, 64u);
    need(t.spill(d, 4u, L, a, ge), "spill");
    size_t m = 0u;
    std::vector<int32_t> prompt(400u, 7);
    const int hi = t.find(prompt, {}, "", m);
    need(hi == 0 && m == 300u, "lookup after spill");
    auto he = t.take(hi);
    need(he.chip_blob.size() == 4u && he.chip_blob[2] == ref[2] && he.n_pages == 3u && he.ple_prev[1] == 12u && he.has_hres, "blob bytes");

    // Write back into slot 2 (row 0 of channel 2's tails) and pages {7, 0, 4}, the first shared with a donor (left alone).
    const std::vector<uint16_t> q = {7u, 0u, 4u};
    const auto before_p7 = expected_blob(d, 1u, L, 0u, {7u}); // whatever page 7 holds now (snapshot part ignored)
    t.write_back(d, 4u, L, 2u, q, 1u, he);
    for (size_t c = 0; c < 4u; ++c) {
        const auto now = expected_blob(d, c, L, 2u, {0u, 4u});
        std::vector<uint8_t> want(ref[c].begin(), ref[c].begin() + ptrdiff_t(L.snap_bytes()));
        want.insert(want.end(), ref[c].begin() + ptrdiff_t(L.snap_bytes() + L.page_bytes()), ref[c].end());
        need(now == want, "slot 2 and pages 0, 4 hold the spilled bytes on chip " + std::to_string(c));
    }
    need(expected_blob(d, 1u, L, 0u, {7u}) == before_p7, "the donor's page 7 was written");
    const auto st = t.stats();
    need(st.spills == 1u && st.restores == 1u && st.entries == 0u && st.bytes == 0u, "stats");
}

inline void test_eviction_record_and_lru() {
    using q38srv::PagedPrefixCache;
    PagedPrefixCache pc;
    pc.init(2u, 64u);
    pc.set_record_evictions(true);
    const uint64_t ple[2] = {0u, 0u};
    std::vector<int32_t> a(200u, 1), b(200u, 2), c(200u, 3);
    need(pc.prepare_save(a, a.size(), {}, "", ple, false).slot >= 0, "save a");
    need(pc.prepare_save(b, b.size(), {}, "", ple, false).slot >= 0, "save b");
    need(pc.take_evicted().empty(), "no eviction yet");
    const auto sc = pc.prepare_save(c, c.size(), {}, "", ple, false); // evicts a (LRU)
    auto ev = pc.take_evicted();
    need(sc.slot >= 0 && ev.size() == 1u && ev[0].second.tokens == a && ev[0].second.kv_pages.size() == 2u, "a recorded");
    pc.abort_save(sc.slot);
    need(pc.take_evicted().empty(), "abort_save is not recorded");
    need(pc.verify_invariants(), "invariants");

    q38srv::PrefixHostTier t;
    const auto L = small_layout();
    FakeDram d(1u, pool_end(L));
    const uint64_t one = L.snap_bytes() + 2u * L.page_bytes();
    t.init(2u * one + one / 2u, 100u, 10u); // room for two 2-page entries
    auto mk = [&](int v) {
        PagedPrefixCache::Entry e{};
        e.valid = true;
        e.tokens.assign(200u, v);
        e.kv_pages = {1u, 3u};
        return e;
    };
    need(t.spill(d, 1u, L, 1u, mk(1)) && t.spill(d, 1u, L, 1u, mk(2)) && t.spill(d, 1u, L, 1u, mk(3)), "three spills");
    size_t m = 0u;
    std::vector<int32_t> p1(300u, 1), p3(300u, 3);
    need(t.find(p1, {}, "", m) < 0, "the oldest was dropped");
    need(t.find(p3, {}, "", m) >= 0 && m == 200u, "the newest is there");
    need(t.stats().entries == 2u && t.stats().dropped == 1u, "two kept, one dropped");
    auto shorter = mk(4);
    shorter.tokens.resize(50u);
    need(!t.spill(d, 1u, L, 1u, shorter) && t.stats().too_short == 1u, "shorter than spill_min is not kept");
    need(t.spill(d, 1u, L, 1u, mk(3)) && t.stats().entries == 2u, "the same prefix again replaces the old copy");
}

// tt-strata Q-L C2-2: an entry through a file and back (every byte, keys, media), a foreign fingerprint refused, the SSD tier's index,
// LRU bound and wipe, and the RAM tier's overflow into it. Files go to _out/test_prefix_files (the build's disk; O_DIRECT where it can).
inline void test_files_and_ssd_tier() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::path("_out") / "test_prefix_files";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const auto L = small_layout();
    FakeDram d(2u, pool_end(L));
    auto mk = [&](int v, size_t n_tok) {
        q38srv::PagedPrefixCache::Entry e{};
        e.valid = true;
        e.tokens.assign(n_tok, v);
        e.kv_pages = {2u, 6u};
        e.cache_key = "k" + std::to_string(v);
        e.media_keys = {{3u, "img-a"}, {9u, "img-b"}};
        e.ple_prev[0] = 5u;
        e.has_hres = true;
        return e;
    };
    q38srv::PrefixHostTier ram;
    ram.init(1ull << 30, 16u, 8u);
    ram.set_parallel(false);
    need(ram.spill(d, 2u, L, 3u, mk(1, 300)), "spill for the file test");
    size_t m = 0u;
    std::vector<int32_t> p1(400u, 1);
    auto h = ram.take(ram.find(p1, {{3u, "img-a"}, {9u, "img-b"}}, "", m));
    const uint64_t fp = q38srv::prefix_file_fingerprint(L, 2u, "model-x");
    const std::string f1 = (dir / "one.q38pfx").string();
    const uint64_t fb = q38srv::write_prefix_file(f1, fp, h);
    need(fb % 4096u == 0u && fb >= h.bytes, "file size");
    auto back = q38srv::read_prefix_file(f1, fp);
    need(back.tokens == h.tokens && back.media_keys == h.media_keys && back.cache_key == "k1" && back.ple_prev[0] == 5u && back.has_hres &&
             back.n_pages == 2u && back.chip_blob == h.chip_blob && back.bytes == h.bytes,
         "file round trip");
    { // a session file: two entries back to back (the end state and the turn checkpoint)
        auto h2 = h;
        h2.tokens.resize(150u);
        h2.cache_key = "turn";
        for (auto &b : h2.chip_blob)
            for (size_t i = 0; i < b.size(); i += 97u) b[i] ^= 0x5Au;
        const std::string f2 = (dir / "two.q38pfx").string();
        (void)q38srv::write_prefix_entries(f2, fp, {&h, &h2});
        const auto both = q38srv::read_prefix_entries(f2, fp);
        need(both.size() == 2u && both[0].tokens == h.tokens && both[0].chip_blob == h.chip_blob && both[1].tokens == h2.tokens &&
                 both[1].cache_key == "turn" && both[1].chip_blob == h2.chip_blob,
             "two entries in one file");
        need(q38srv::read_prefix_entries(f1, fp).size() == 1u, "one entry in one file");
    }
    bool refused = false;
    try {
        (void)q38srv::read_prefix_file(f1, q38srv::prefix_file_fingerprint(L, 2u, "model-y"));
    } catch (const std::runtime_error &) {
        refused = true;
    }
    need(refused, "another model's file is refused");

    q38srv::PrefixSsdTier ssd;
    ssd.init(dir.string(), 3u * (h.bytes + (1ull << 20)) + 4096u, fp); // room for three entries
    need(!fs::exists(f1), "init removes earlier *.q38pfx files");
    q38srv::PrefixHostTier ram2;
    ram2.init(h.bytes + h.bytes / 2u, 16u, 8u); // room for one entry: the rest overflow to the SSD tier
    ram2.set_parallel(false);
    ram2.overflow = [&](q38srv::PrefixHostTier::HEntry &&x) { ssd.store(std::move(x)); };
    for (int v = 1; v <= 5; ++v) need(ram2.spill(d, 2u, L, 1u, mk(v, 300)), "spill " + std::to_string(v));
    need(ram2.stats().entries == 1u && ssd.stats().entries == 3u && ssd.stats().dropped == 1u, "RAM keeps 1, SSD 3, one dropped");
    std::vector<int32_t> p1b(400u, 1), p2(400u, 2), p4(400u, 4);
    need(ssd.find(p1b, {{3u, "img-a"}, {9u, "img-b"}}, "", m) < 0, "the oldest (entry 1) left the SSD tier");
    need(ssd.find(p2, {{3u, "img-a"}, {9u, "img-b"}}, "", m) >= 0, "entry 2 is on SSD");
    const int i4 = ssd.find(p4, {{3u, "img-a"}, {9u, "img-b"}}, "", m);
    need(i4 >= 0 && m == 300u, "entry 4 on SSD");
    auto h4 = ssd.take(i4);
    need(h4.cache_key == "k4" && h4.chip_blob.size() == 2u && ssd.stats().entries == 2u && ssd.stats().loaded == 1u, "read back from SSD");
    size_t files = 0u;
    for (const auto &e : fs::directory_iterator(dir)) files += e.path().extension() == ".q38pfx" ? 1u : 0u;
    need(files == 2u, "a read-back entry's file is deleted");
    fs::remove_all(dir);
}

inline void run_all() {
    test_spill_and_write_back();
    test_eviction_record_and_lru();
    test_files_and_ssd_tier();
}

} // namespace q38ptier_test
