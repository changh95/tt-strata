// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host tests of the expert slot tables (Strata milestone Q-L B1; qwen38_expert_slots.h, qwen38_expert_slots_host.h):
// - the layout parser and the seeded maps;
// - the table manager: admit, replace with spares, the generation flip, the deferred free, bounds and misses;
// - slot -> DRAM offsets against the firmware's address forms, and a simulated permuted upload;
// - the three lookups: the shared functions the firmware calls (q38_map_slots, q38_slot_of, q38_slot_row_identity), inside host
//   models of the code around them (decode routes, the batch union, the prefill tasks);
// - the dev tools' refusal of a non-identity layout.
#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "qwen38_host_tier.h"

namespace q38slots_test {

using namespace q38slots;

inline void need(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("expert slots: " + what);
}

template <typename Fn> inline bool throws(Fn &&fn) {
    try {
        fn();
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

// Sets an environment variable for one scope, then puts the old value back.
struct ScopedEnv {
    std::string name, old;
    bool had = false;
    ScopedEnv(const char *n, const char *v) : name(n) {
        const char *o = std::getenv(n);
        had = (o != nullptr);
        if (had) old = o;
        if (v) setenv(n, v, 1);
        else unsetenv(n);
    }
    ~ScopedEnv() {
        if (had) setenv(name.c_str(), old.c_str(), 1);
        else unsetenv(name.c_str());
    }
};

inline std::vector<uint16_t> full_row(const std::vector<uint16_t> &table) {
    std::vector<uint16_t> row(TT_Q38_SLOT_ROW_ENTRIES, uint16_t(TT_Q38_SLOT_MISS));
    for (size_t e = 0u; e < table.size(); ++e) row[e] = table[e];
    return row;
}

inline void test_layout_parse_and_maps() {
    need(parse_slot_layout(nullptr, nullptr).mode == SlotMode::identity, "unset layout is identity");
    need(parse_slot_layout("", "").mode == SlotMode::identity, "empty layout is identity");
    need(parse_slot_layout("off", nullptr).mode == SlotMode::off, "off");
    const SlotLayoutOpts p = parse_slot_layout("permuted:77", "3");
    need(p.mode == SlotMode::permuted && p.seed == 77u && p.spares == 3u, "permuted:77 with 3 spares");
    need(parse_slot_layout("table-only:5", nullptr).mode == SlotMode::table_only, "table-only:5");
    need(throws([] { parse_slot_layout("permute", nullptr); }), "unknown layout refused");
    need(throws([] { parse_slot_layout("permuted:x", nullptr); }), "bad seed refused");
    need(throws([] { parse_slot_layout("permuted:", nullptr); }), "empty seed refused");
    need(throws([] { parse_slot_layout("identity:3", nullptr); }), "identity takes no seed");
    need(throws([] { parse_slot_layout("identity", "65"); }), "too many spares refused");
    need(throws([] { parse_slot_layout("identity", "2x"); }), "bad spares refused");
    need(throws([] { parse_slot_layout("off", "1"); }), "spares without a table refused");

    for (uint32_t spares : {0u, 7u}) {
        const uint32_t n_slots = TT_Q38_NUM_EXPERTS + spares;
        const std::vector<uint16_t> a = seeded_slot_map(9u, 3u, TT_Q38_NUM_EXPERTS, n_slots);
        const std::vector<uint16_t> b = seeded_slot_map(9u, 3u, TT_Q38_NUM_EXPERTS, n_slots);
        const std::vector<uint16_t> c = seeded_slot_map(9u, 4u, TT_Q38_NUM_EXPERTS, n_slots);
        const std::vector<uint16_t> d = seeded_slot_map(10u, 3u, TT_Q38_NUM_EXPERTS, n_slots);
        need(a == b, "the seeded map is deterministic");
        need(a != c && a != d, "layers and seeds get different maps");
        std::vector<uint8_t> seen(n_slots, 0u);
        uint32_t fixed = 0u;
        for (uint32_t e = 0u; e < TT_Q38_NUM_EXPERTS; ++e) {
            need(a[e] < n_slots && !seen[a[e]], "the seeded map is injective and in range");
            seen[a[e]] = 1u;
            fixed += (a[e] == e) ? 1u : 0u;
        }
        need(fixed < 16u, "the seeded map moves almost every expert");
    }
    const LayerSlots id = layer_slots(parse_slot_layout("identity", nullptr), 5u, TT_Q38_NUM_EXPERTS);
    const LayerSlots pm = layer_slots(parse_slot_layout("permuted:4", "2"), 5u, TT_Q38_NUM_EXPERTS);
    const LayerSlots to = layer_slots(parse_slot_layout("table-only:4", nullptr), 5u, TT_Q38_NUM_EXPERTS);
    need(id.placement == id.table && id.table[17] == 17u, "identity: the bytes and the table at e");
    need(pm.placement == pm.table && pm.table != id.table, "permuted: the bytes go where the table says");
    need(to.placement == id.placement && to.table != id.table, "table-only: the bytes at e, the table permuted");
}

inline void test_table_manager() {
    ExpertSlotTable t;
    need(throws([&] { t.init(2u, 8u, 16385u); }), "more than 16384 slots refused");
    need(throws([&] { t.init(2u, 513u, 600u); }), "more than 512 experts refused");
    t.init(3u, 8u, 10u); // 3 layers, 8 experts, 10 slots a layer
    std::vector<uint16_t> id(8u);
    for (uint32_t e = 0u; e < 8u; ++e) id[e] = uint16_t(e);
    const uint16_t M = uint16_t(TT_Q38_SLOT_MISS);
    t.set_layer(0u, id);
    t.set_layer(1u, std::vector<uint16_t>{0, 1, 2, 3, 4, 5, M, M}); // experts 6 and 7 not resident
    t.set_layer(2u, id);
    need(throws([&] { t.set_layer(0u, std::vector<uint16_t>{0, 1, 2, 3, 4, 5, 6, 6}); }), "a slot named twice refused");
    need(throws([&] { t.set_layer(0u, std::vector<uint16_t>{0, 1, 2, 3, 4, 5, 6, 10}); }), "a slot out of range refused");
    t.set_layer(0u, id);
    t.validate(0u);
    t.validate(1u);
    need(t.active_gen() == 0u && t.slot_of(0u, 5u) == 5 && t.slot_of(1u, 6u) == -1, "the load layout reads back");
    need(t.entry(0u, 1u, 8u) == TT_Q38_SLOT_MISS && t.entry(1u, 1u, 511u) == TT_Q38_SLOT_MISS,
         "entries past the expert count are misses");
    need(std::memcmp(t.gen_bytes(1u) + 1u * TT_Q38_SLOT_ROW_BYTES, t.row(1u, 1u), TT_Q38_SLOT_ROW_BYTES) == 0 &&
             t.gen_size_bytes() == 3u * TT_Q38_SLOT_ROW_BYTES,
         "a generation is its rows, 1 KB each, in layer order");
    need(t.free_slots(0u) == 2u && t.free_slots(1u) == 4u, "free slots counted");
    need(throws([&] { t.admit(1u, 6u); }) && throws([&] { t.replace(1u, 2u, 7u); }) && throws([&] { t.publish(1u); }),
         "admit, replace and publish need stage()");

    // One change set: admit 6 into a free slot, replace 2 by 7 through a spare. The active generation is never written.
    t.stage();
    need(throws([&] { t.stage(); }), "one change set at a time");
    const std::vector<uint8_t> active0(t.gen_bytes(0u), t.gen_bytes(0u) + t.gen_size_bytes());
    need(throws([&] { t.admit(1u, 3u); }), "admit of a resident expert refused");
    need(t.admit(1u, 6u) == 6, "admit takes the lowest free slot");
    need(throws([&] { t.replace(1u, 7u, 6u); }), "replace needs old resident and new missing");
    need(t.replace(1u, 2u, 7u) == 7, "replace puts the new expert in a spare");
    need(std::memcmp(active0.data(), t.gen_bytes(0u), active0.size()) == 0, "the active generation is untouched");
    need(t.slot_of(1u, 2u) == 2 && t.slot_of(1u, 7u) == -1, "the device still sees the old table");
    need(t.staged_dirty_layers() == std::vector<uint32_t>{1u}, "only layer 1's row must be written");
    need(t.entry(1u, 1u, 2u) == TT_Q38_SLOT_MISS && t.entry(1u, 1u, 7u) == 7u && t.entry(1u, 1u, 6u) == 6u,
         "the staged row");
    need(t.publish(100u) == 1u && t.active_gen() == 1u, "publish flips the generation");
    need(t.slot_of(1u, 2u) == -1 && t.slot_of(1u, 7u) == 7 && t.slot_of(1u, 6u) == 6, "the new table is active");
    need(t.pending_frees() == 1u && !t.slot_is_free(1u, 2u) && t.free_slots(1u) == 2u,
         "the old slot waits for a command on the new generation");
    need(t.on_done(99u) == 0u && !t.slot_is_free(1u, 2u), "a command before the flip frees nothing");
    need(t.on_done(100u) == 1u && t.slot_is_free(1u, 2u) && t.pending_frees() == 0u, "the first command on it frees the slot");

    // The second change set reuses the freed slot; the sequence numbers wrap.
    t.stage();
    need(std::memcmp(t.row(0u, 1u), t.row(1u, 1u), TT_Q38_SLOT_ROW_BYTES) == 0, "stage starts from the active rows");
    need(t.replace(1u, 0u, 2u) == 2, "replace reuses the freed slot");
    need(t.publish(0xFFFFFFF0u) == 0u, "publish flips back");
    need(t.on_done(0xFFFFFFEFu) == 0u && t.on_done(5u) == 1u && t.slot_is_free(1u, 0u), "the free survives a seq wrap");
    t.validate(0u);
    t.validate(1u);

    // No free slot: admit never evicts, replace needs a spare; nothing changes.
    ExpertSlotTable f;
    f.init(1u, 8u, 6u); // fewer slots than experts (B2/B3)
    f.set_layer(0u, std::vector<uint16_t>{0, 1, 2, 3, 4, 5, M, M});
    f.stage();
    need(f.admit(0u, 6u) == -1 && f.replace(0u, 0u, 7u) == -1, "admit never evicts; replace needs a spare");
    need(f.staged_dirty_layers().empty(), "a refused admit or replace leaves the rows as they were");
    need(f.publish(1u) == 1u && f.pending_frees() == 0u, "an empty change set publishes nothing to free");
}

inline void test_offsets_against_firmware_forms() {
    for (uint32_t n_slots : {512u, 520u}) {
        const SlotLayout lay{n_slots, 5u, 5760u};
        // The descriptors as upload_uni_moe sets them.
        const uint32_t gu = 0x01000000u, half = gu + uint32_t(lay.half_off(0u)), dn = 0x09000000u;
        need(lay.half_off(0u) == uint64_t(n_slots) * 46080u, "the half-K region starts after n_slots pairs");
        need(lay.gu_region_bytes() == uint64_t(n_slots) * 57600u && lay.dn_region_bytes() == uint64_t(n_slots) * 5u * 5760u,
             "region sizes");
        for (uint32_t s : {0u, 1u, 300u, n_slots - 1u}) {
            // qwen38_dec_moe.h: gu + e * kPairBytes, half + e * kGuHalfSb, dn + (e * blk_per_ch + (blk >> 3)) * dn_bfp4_sb;
            // qwen38_bm_moe.h and qwen38_pf_moe.h use the same three forms.
            need(gu + lay.pair_off(s) == gu + uint64_t(s) * 46080u, "pair offset");
            need(gu + lay.half_off(s) == half + uint64_t(s) * 11520u, "half-K offset");
            for (uint32_t blk : {0u, 7u, 8u, 39u})
                need(dn + lay.dn_off(s, blk) == dn + (uint64_t(s) * 5u + (blk >> 3)) * 5760u, "down offset");
            need(lay.pair_off(s) + 46080u <= lay.half_off(0u) && lay.half_off(s) + 11520u <= lay.gu_region_bytes() &&
                     lay.dn_off(s, 39u) + 5760u <= lay.dn_region_bytes(),
                 "a slot's pieces stay inside the region");
        }
    }
}

// Expert e's bytes are found at slot pi(e) on every chip and channel: a permuted fill against the identity fill.
inline void test_simulated_permuted_upload() {
    constexpr uint32_t nc = 4u, E = 16u, S = 20u, kGuSb = SlotLayout::kGuSb, dn_raw = 640u * 9u;
    const SlotLayout lay{S, 5u, 5760u};
    std::vector<uint8_t> egu(size_t(E) * nc * 20u * kGuSb), edn(size_t(E) * 160u * dn_raw);
    uint64_t x = 12345u;
    for (auto &b : egu) b = uint8_t(splitmix64(x));
    for (auto &b : edn) b = uint8_t(splitmix64(x));
    const std::vector<uint16_t> pi = seeded_slot_map(3u, 0u, E, S);
    std::vector<uint8_t> gi, di, gp, dp;
    uint32_t pieces = 0u;
    for (uint32_t c = 0u; c < nc; ++c) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            fill_expert_channel(lay, E, nullptr, egu.data(), edn.data(), nc, c, ch, dn_raw, gi, di);
            fill_expert_channel(lay, E, pi.data(), egu.data(), edn.data(), nc, c, ch, dn_raw, gp, dp);
            std::vector<uint8_t> used(S, 0u);
            for (uint32_t e = 0u; e < E; ++e) {
                const uint32_t s = pi[e];
                used[s] = 1u;
                // The identity image is the source: gate strip c x 10 + ch, then up strip c x 10 + ch; down block c x 5 + b.
                need(std::memcmp(gi.data() + lay.pair_off(e), egu.data() + (size_t(e) * nc * 20u + c * 10u + ch) * kGuSb,
                                 kGuSb) == 0 &&
                         std::memcmp(gi.data() + lay.pair_off(e) + kGuSb,
                                     egu.data() + (size_t(e) * nc * 20u + nc * 10u + c * 10u + ch) * kGuSb, kGuSb) == 0,
                     "the identity image holds the source pair");
                need(std::memcmp(di.data() + lay.dn_off(e, ch), edn.data() + (size_t(e) * 160u + c * 40u + ch) * dn_raw,
                                 dn_raw) == 0,
                     "the identity image holds the source down block");
                // What the firmware reads with the permuted table equals what it reads with the identity one.
                need(std::memcmp(gp.data() + lay.pair_off(s), gi.data() + lay.pair_off(e), SlotLayout::kPairBytes) == 0,
                     "pair of expert " + std::to_string(e) + " at slot " + std::to_string(s));
                need(std::memcmp(gp.data() + lay.half_off(s), gi.data() + lay.half_off(e), SlotLayout::kHalfBytes) == 0,
                     "half-K piece at the slot");
                for (uint32_t b = ch; b < 40u; b += 8u)
                    need(std::memcmp(dp.data() + lay.dn_off(s, b), di.data() + lay.dn_off(e, b), 5760u) == 0,
                         "down block at the slot");
                pieces += 3u;
            }
            for (uint32_t s = 0u; s < S; ++s) {
                if (used[s]) continue;
                bool zero = true;
                for (uint64_t i = 0u; i < SlotLayout::kPairBytes; ++i) zero = zero && gp[size_t(lay.pair_off(s) + i)] == 0u;
                for (uint64_t i = 0u; i < SlotLayout::kHalfBytes; ++i) zero = zero && gp[size_t(lay.half_off(s) + i)] == 0u;
                for (uint64_t i = 0u; i < 5u * 5760u; ++i) zero = zero && dp[size_t(lay.dn_off(s, 0u) + i)] == 0u;
                need(zero, "a slot no expert uses stays zero");
            }
        }
    }
    need(pieces == nc * 8u * E * 3u, "every chip and channel checked");
    need(throws([&] {
             std::vector<uint16_t> bad(E, uint16_t(S));
             fill_expert_channel(lay, E, bad.data(), egu.data(), edn.data(), nc, 0u, 0u, dn_raw, gp, dp);
         }),
         "a placement out of the region refused");
}

// The batch root's union, as moe_root_collect_and_build_union builds it (qwen38_bm_moe_rtr.h), with the slot lookup.
struct UnionModel {
    uint32_t nu = 0u;
    std::vector<uint16_t> exp_id, row_off, rk_dst;
    std::vector<uint8_t> route_row, gmask;
};

inline UnionModel union_model(const std::vector<std::array<uint16_t, TT_Q38_TOP_K>> &te, const uint16_t *slot_row) {
    const uint32_t rows = uint32_t(te.size());
    UnionModel u;
    std::vector<uint32_t> emask(TT_Q38_NUM_EXPERTS / 32u, 0u);
    std::vector<uint16_t> e_info(TT_Q38_NUM_EXPERTS, 0u), rk_e(rows * TT_Q38_TOP_K), cur;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint16_t gbit = uint16_t(1u << ((r >> 3) + 8u));
        for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
            const uint32_t e = te[r][k], w = e >> 5, b = 1u << (e & 31u);
            if (!(emask[w] & b)) {
                emask[w] |= b;
                e_info[e] = uint16_t(gbit | 1u);
            } else {
                e_info[e] = uint16_t((e_info[e] + 1u) | gbit);
            }
            rk_e[r * TT_Q38_TOP_K + k] = uint16_t(e);
        }
    }
    uint16_t off = 0u;
    for (uint32_t w = 0u; w < TT_Q38_NUM_EXPERTS / 32u; ++w) {
        uint32_t m = emask[w];
        while (m != 0u) {
            const uint32_t bit = uint32_t(__builtin_ctz(m));
            m &= m - 1u;
            const uint32_t e = (w << 5) | bit;
            const uint16_t info = e_info[e];
            e_info[e] = uint16_t(u.nu);
            u.exp_id.push_back(uint16_t(slot_row ? q38_slot_of(slot_row, e) : e));
            u.gmask.push_back(uint8_t(info >> 8));
            u.row_off.push_back(off);
            cur.push_back(off);
            off = uint16_t(off + (info & 0xFFu));
            ++u.nu;
        }
    }
    u.row_off.push_back(off);
    u.route_row.assign(rows * TT_Q38_TOP_K, 0u);
    u.rk_dst.assign(rows * TT_Q38_TOP_K, 0u);
    for (uint32_t i = 0u; i < rows * TT_Q38_TOP_K; ++i) {
        const uint16_t dst = cur[e_info[rk_e[i]]]++;
        u.route_row[dst] = uint8_t(i / TT_Q38_TOP_K);
        u.rk_dst[i] = dst;
    }
    return u;
}

inline void test_lookups() {
    // Row addresses.
    need(q38_slot_row_addr(0u, 50176u, 1u) == 0u, "no table, no row");
    need(q38_slot_row_addr(0x2000u, 50176u, 0u) == 0x2000u && q38_slot_row_addr(0x2000u, 50176u, 1u) == 0x2000u + 50176u &&
             q38_slot_row_addr(0x2000u, 50176u, 3u) == 0x2000u + 50176u,
         "generation 0 / 1 rows");
    const std::vector<uint16_t> pi = seeded_slot_map(11u, 7u, TT_Q38_NUM_EXPERTS, TT_Q38_NUM_EXPERTS + 4u);
    const std::vector<uint16_t> row = full_row(pi);
    std::vector<uint16_t> idr(TT_Q38_SLOT_ROW_ENTRIES, 0xFFFFu);
    q38_slot_row_identity(idr.data());
    for (uint32_t e = 0u; e < TT_Q38_SLOT_ROW_ENTRIES; ++e) need(idr[e] == e && q38_slot_of(idr.data(), e) == e, "identity row");
    uint64_t x = 99u;

    // Decode: the Root maps DecMoeRoutes::top_experts in place; DecStatus keeps the ids (out_top).
    for (uint32_t trial = 0u; trial < 200u; ++trial) {
        uint32_t top[TT_Q38_TOP_K], out_top[TT_Q38_TOP_K];
        for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) top[k] = out_top[k] = uint32_t(splitmix64(x) % TT_Q38_NUM_EXPERTS);
        q38_map_slots(top, TT_Q38_TOP_K, row.data());
        for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) need(top[k] == pi[out_top[k]], "decode route k maps to its slot");
        q38_map_slots(out_top, TT_Q38_TOP_K, idr.data());
        for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) need(pi[out_top[k]] == top[k], "the identity row maps nothing");
    }

    // Batch: the union with a slot row has the same order, row_off, route_row, gmask and rk_dst; only exp_id becomes slots.
    for (uint32_t rows : {1u, 5u, 17u, 32u}) {
        std::vector<std::array<uint16_t, TT_Q38_TOP_K>> te(rows);
        for (auto &r : te) {
            for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                uint16_t e;
                bool dup;
                do { // a row's top-10 are distinct experts; draw from 64 so rows share experts
                    e = uint16_t(splitmix64(x) % 64u * 8u + (k & 7u));
                    dup = false;
                    for (uint32_t j = 0u; j < k; ++j) dup = dup || r[j] == e;
                } while (dup);
                r[k] = e;
            }
        }
        const UnionModel a = union_model(te, nullptr), b = union_model(te, row.data());
        need(a.nu == b.nu && a.row_off == b.row_off && a.route_row == b.route_row && a.gmask == b.gmask && a.rk_dst == b.rk_dst,
             "the union keeps its order, offsets, rows and masks");
        for (uint32_t u = 0u; u < a.nu; ++u) {
            need(b.exp_id[u] == pi[a.exp_id[u]], "union entry u holds its expert's slot");
            need(u == 0u || a.exp_id[u] > a.exp_id[u - 1u], "the union stays in expert-id order");
        }
        need(a.row_off[a.nu] == rows * TT_Q38_TOP_K, "every route counted");
    }

    // Prefill: the planner's tasks stay by expert id; a worker's chunk takes the slot from PfMoeMeta::slot.
    for (uint32_t trial = 0u; trial < 100u; ++trial) {
        const uint32_t e = uint32_t(splitmix64(x) % TT_Q38_NUM_EXPERTS), sub = uint32_t(splitmix64(x) % 8u), nt = 1u + trial % 128u;
        const uint32_t pk = (e << 16) | (sub << 8) | nt; // pf_moe_root_snake_lpt's task word
        const uint32_t te = pk >> 16;
        need(te == e && q38_slot_of(row.data(), te) == pi[e] && q38_slot_of(idr.data(), te) == e,
             "a prefill task's chunk reads its expert's slot");
    }
}

inline void test_dev_tools_refuse() {
    {
        ScopedEnv a("TT_Q38_EXPERT_LAYOUT", "permuted:3"), b("TT_Q38_EXPERT_SPARES", nullptr);
        need(throws([] { require_identity_experts("upload_dec_moe (Track 1)"); }), "a Track 1 tool refuses a permuted layout");
    }
    {
        ScopedEnv a("TT_Q38_EXPERT_LAYOUT", "table-only:3"), b("TT_Q38_EXPERT_SPARES", nullptr);
        need(throws([] { require_identity_experts("upload_pf_moe (Track 1)"); }), "and the negative control");
    }
    {
        ScopedEnv a("TT_Q38_EXPERT_LAYOUT", "identity"), b("TT_Q38_EXPERT_SPARES", "2");
        need(throws([] { require_identity_experts("upload_bm_moe"); }), "and spares");
    }
    for (const char *ok : {"identity", "off"}) {
        ScopedEnv a("TT_Q38_EXPERT_LAYOUT", ok), b("TT_Q38_EXPERT_SPARES", nullptr);
        need(!throws([] { require_identity_experts("upload_dec_moe (Track 1)"); }), std::string("a Track 1 tool runs with ") + ok);
        need(throws([] { require_identity_experts("upload_dec_moe (Track 1)", 0x4000u); }),
             "a Track 1 tool refuses a descriptor that carries a table");
    }
    {
        ScopedEnv a("TT_Q38_EXPERT_LAYOUT", nullptr), b("TT_Q38_EXPERT_SPARES", nullptr);
        need(!throws([] { require_identity_experts("upload_dec_moe (Track 1)"); }), "a Track 1 tool runs with nothing set");
        need(slot_layout_from_env().mode == SlotMode::identity, "the serving default is an identity table");
    }
}

inline void test_b2_host_tier_and_miss_encoding() {
    // 0. Q-L B3: the P2P+pull stress helper is opt-in (make.py --env TT_BM_PULL_STRESS=1); without it the env is refused.
    {
        ScopedEnv a("TT_Q38_P2P_PULL_STRESS", "1");
#if TT_BM_WITH_PULL_STRESS
        need(host_tier_opts_from_env().p2p_pull_stress, "pull stress accepted by a pull-stress build");
#else
        need(throws([] { (void)host_tier_opts_from_env(); }), "pull stress refused without the helper");
#endif
    }
    {
        ScopedEnv a("TT_Q38_P2P_PULL_STRESS", "0");
        need(!host_tier_opts_from_env().p2p_pull_stress, "pull stress off");
    }
    // 1. q38_slot_of miss preservation (TT_Q38_SLOT_MISS | e) & route log packing
    {
        std::vector<uint16_t> row(TT_Q38_SLOT_ROW_ENTRIES, uint16_t(TT_Q38_SLOT_MISS));
        row[7] = 13u;
        row[511] = 0u;
        const uint32_t hit7 = q38_slot_of(row.data(), 7u);
        const uint32_t miss42 = q38_slot_of(row.data(), 42u);
        const uint32_t miss510 = q38_slot_of(row.data(), 510u);
        need(!q38_slot_is_miss(hit7) && q38_slot_index(hit7) == 13u, "resident q38_slot_of");
        need(q38_slot_is_miss(miss42) && q38_slot_index(miss42) == 42u, "missed q38_slot_of preserves e=42");
        need(q38_slot_is_miss(miss510) && q38_slot_index(miss510) == 510u, "missed q38_slot_of preserves e=510");

        uint16_t bm_ids[3] = {7u, 42u, 511u};
        q38_map_slots(bm_ids, 3u, row.data());
        need(bm_ids[0] == 13u && bm_ids[1] == (TT_Q38_SLOT_MISS | 42u) && bm_ids[2] == 0u,
             "q38_map_slots preserves miss+eid in uint16_t");

        const uint16_t rl_hit = q38_rlog_pack(511u, 0u, 32u);
        const uint16_t rl_miss = q38_rlog_pack(123u, 1u, 1u);
        need(q38_rlog_eid(rl_hit) == 511u && !q38_rlog_miss(rl_hit) && q38_rlog_cnt(rl_hit) == 32u, "rlog hit unpack");
        need(q38_rlog_eid(rl_miss) == 123u && q38_rlog_miss(rl_miss) && q38_rlog_cnt(rl_miss) == 1u, "rlog miss unpack");
    }

    // 2. HostExpertLayout + fill_host_expert_quarter byte-exact parity against fill_expert_channel (TP4 & 1-chip)
    for (uint32_t nc : {4u, 1u}) {
        const uint32_t E = 8u, blks = 160u / nc, bpc = (blks + 7u) / 8u;
        const uint32_t dn_raw = (nc == 4u) ? (640u * 9u) : (160u * 9u);
        const uint32_t dn_sb = (dn_raw + 63u) & ~63u;
        const SlotLayout lay{E, bpc, dn_sb};
        const HostExpertLayout hlay{bpc, dn_sb};
        if (nc == 4u) {
            need(hlay.exp_stride() == 691200u, "TP4 host_exp_stride == 691,200 B");
            need(48ull * hlay.layer_bytes(512u) == 16200ull * 1024ull * 1024ull,
                 "48 backbone layers == exact 16,200 MiB/chip");
        } else {
            need(hlay.exp_stride() == 696320u, "1-chip host_exp_stride == 696,320 B");
        }
        std::vector<uint8_t> egu(size_t(E) * nc * 20u * SlotLayout::kGuSb);
        std::vector<uint8_t> edn(size_t(E) * 160u * dn_raw);
        uint64_t x = 987654321ull + nc;
        for (auto &b : egu) b = uint8_t(splitmix64(x));
        for (auto &b : edn) b = uint8_t(splitmix64(x));

        std::vector<uint8_t> hbuf(size_t(hlay.layer_bytes(E)), 0xAAu);
        std::vector<uint8_t> guc, dnc;
        for (uint32_t c = 0u; c < nc; ++c) {
            fill_host_expert_quarter(hlay, E, egu.data(), edn.data(), nc, c, dn_raw, hbuf.data());
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                fill_expert_channel(lay, E, nullptr, egu.data(), edn.data(), nc, c, ch, dn_raw, guc, dnc);
                for (uint32_t e = 0u; e < E; ++e) {
                    const uint8_t *eb = hbuf.data() + uint64_t(e) * hlay.exp_stride();
                    need(std::memcmp(eb + hlay.pair_off(ch), guc.data() + lay.pair_off(e), SlotLayout::kPairBytes) == 0,
                         "host quarter pair parity");
                    need(std::memcmp(eb + hlay.half_off(ch), guc.data() + lay.half_off(e), SlotLayout::kHalfBytes) == 0,
                         "host quarter half parity");
                    for (uint32_t b_ch = 0u; b_ch < bpc; ++b_ch) {
                        const uint32_t blk = ch + b_ch * 8u;
                        need(std::memcmp(eb + hlay.dn_blk_off(ch, b_ch), dnc.data() + lay.dn_off(e, blk), dn_sb) == 0,
                             "host quarter dn blk parity");
                    }
                }
            }
        }
    }

    // 3. ExpertSlotTable::init_per_layer (48 budgeted + layer 48 full 512)
    {
        std::vector<uint32_t> per_l(49u, 199u);
        per_l[48] = 512u;
        ExpertSlotTable t;
        t.init_per_layer(49u, 512u, per_l);
        need(t.n_slots(0u) == 199u && t.n_slots(48u) == 512u && t.n_slots() == 512u, "per-layer n_slots");
        std::vector<uint16_t> id512(512u);
        for (uint32_t e = 0u; e < 512u; ++e) id512[e] = uint16_t(e);
        t.set_layer(48u, id512);
        need(throws([&] { t.set_layer(0u, id512); }), "layer 0 refuses slot >= 199");
        std::vector<uint16_t> b0(512u, uint16_t(TT_Q38_SLOT_MISS));
        for (uint32_t e = 0u; e < 195u; ++e) b0[e] = uint16_t(e);
        t.set_layer(0u, b0);
        need(t.free_slots(0u) == 4u && t.free_slots(48u) == 0u, "per-layer free slots");
        t.validate(0u);
    }

    // 4. STRP v1 reader + validation + build_budgeted_plan
    {
        const std::string p = "_out/test_b2_profile.bin";
        auto write_strp = [&](const char *magic, uint32_t ver, uint32_t nl, uint32_t ne, uint32_t slots,
                              const std::vector<std::pair<uint16_t, uint16_t>> &pairs) {
            std::FILE *f = std::fopen(p.c_str(), "wb");
            need(f != nullptr, "open temp STRP");
            const uint32_t hdr[5] = {ver, nl, ne, slots, uint32_t(pairs.size())};
            std::fwrite(magic, 1, 4, f);
            std::fwrite(hdr, 4, 5, f);
            for (const auto &[l, e] : pairs) {
                uint16_t pair[2] = {l, e};
                std::fwrite(pair, 2, 2, f);
            }
            std::fclose(f);
        };
        write_strp("STRP", 1u, 4u, 16u, 64u, {{0u, 15u}, {0u, 14u}, {1u, 10u}, {2u, 3u}, {0u, 15u}});
        std::vector<std::pair<uint32_t, uint32_t>> ranked;
        uint32_t pslots = 0u;
        std::string err;
        need(read_strp_v1(p, 4u, 16u, ranked, pslots, err) && ranked.size() == 5u && pslots == 64u, "valid STRP v1");
        HostTierOpts hopts{};
        hopts.budget_pct = 50u;
        hopts.spares = 4u;
        hopts.profile_path = p;
        const BudgetedPlan bp = build_budgeted_plan(hopts, SlotLayoutOpts{}, 5u, 4u, 16u);
        need(bp.host_tier && bp.resident_slots == 8u && bp.spares == 4u && bp.used_profile, "budgeted plan 50%");
        need(bp.n_slots[0] == 12u && bp.n_slots[4] == 16u, "backbone 12 slots, MTP layer 4 full 16");
        need(bp.layers[0].table[15] == 0u && bp.layers[0].table[14] == 1u && bp.layers[0].table[0] == 2u,
             "STRP hot experts placed first without duplicate slot");
        need(bp.layers[4].table[15] == 15u, "MTP layer 100% resident identity");

        // Error cases
        write_strp("BAD!", 1u, 4u, 16u, 64u, {});
        need(!read_strp_v1(p, 4u, 16u, ranked, pslots, err), "bad magic refused");
        write_strp("STRP", 2u, 4u, 16u, 64u, {});
        need(!read_strp_v1(p, 4u, 16u, ranked, pslots, err), "version != 1 refused");
        write_strp("STRP", 1u, 48u, 512u, 24576u, {});
        need(!read_strp_v1(p, 4u, 16u, ranked, pslots, err), "dim mismatch refused");
        write_strp("STRP", 1u, 4u, 16u, 64u, {{4u, 0u}});
        need(!read_strp_v1(p, 4u, 16u, ranked, pslots, err), "out-of-range layer refused");
        std::remove(p.c_str());
    }

    // 5. Strata LFU-decay policy (adapt_decay_checked, route log, swap selection, free-slot bound, decay, pf hist)
    {
        need(adapt_decay_checked(0.7) == 0.7f && adapt_decay_checked(0.0) == 0.0f && adapt_decay_checked(1.0) == 1.0f,
             "valid adapt_decay kept");
        need(adapt_decay_checked(-0.1) == 0.7f && adapt_decay_checked(1.1) == 0.7f &&
                 adapt_decay_checked(std::numeric_limits<double>::quiet_NaN()) == 0.7f,
             "invalid adapt_decay falls back to 0.7");

        ExpertSlotTable slots;
        slots.init(2u, 8u, 6u); // 4 resident + 2 spares per layer
        const uint16_t M = uint16_t(TT_Q38_SLOT_MISS);
        slots.set_layer(0u, {0, 1, 2, 3, M, M, M, M});
        slots.set_layer(1u, {0, 1, 2, 3, M, M, M, M});

        HostTierOpts hopts{};
        hopts.budget_pct = 50u;
        hopts.spares = 2u;
        hopts.adapt_every = 4u;
        hopts.adapt_swaps = 96u;
        HostExpertTier tier;
        tier.init(hopts, 2u, 8u, 4u, 2u, 1024u);

        // Build a synthetic 2-layer compact route log: layer 0 misses on experts 4(cnt=5), 5(cnt=3), 6(cnt=1<2.0),
        // hits on expert 0(cnt=4) and 1(cnt=1), while experts 2 and 3 have 0 usage!
        std::vector<uint8_t> rlog(2u * TT_Q38_RLOG_STRIDE_SMALL, 0u);
        auto *l0 = (uint16_t *)rlog.data();
        l0[0] = 5u; // n_unique
        l0[1] = 3u; // n_misses
        l0[2] = q38_rlog_pack(0u, 0u, 4u);
        l0[3] = q38_rlog_pack(1u, 0u, 1u);
        l0[4] = q38_rlog_pack(4u, 1u, 5u);
        l0[5] = q38_rlog_pack(5u, 1u, 3u);
        l0[6] = q38_rlog_pack(6u, 1u, 1u); // below adapt_min_cand=2.0 -> ignored!
        auto *l1 = (uint16_t *)(rlog.data() + TT_Q38_RLOG_STRIDE_SMALL);
        l1[0] = 1u;
        l1[1] = 1u;
        l1[2] = q38_rlog_pack(7u, 1u, 4u);

        tier.record_route_log(rlog.data(), TT_Q38_RLOG_STRIDE_SMALL);
        need(tier.stats().picks_hit == 5u && tier.stats().picks_miss == 13u &&
                 tier.stats().unique_hit == 2u && tier.stats().unique_miss == 4u,
             "route log telemetry exact");

        const auto swaps = tier.select_swaps(slots);
        // Layer 0: 4->3 (gain 5.0), 5->2 (gain 3.0); Layer 1: 7->3 (gain 4.0). Sorted by gain desc: 5.0, 4.0, 3.0!
        need(swaps.size() == 3u, "expected 3 swaps");
        need(swaps[0].layer == 0u && swaps[0].in_e == 4u && swaps[0].out_e == 3u && swaps[0].gain == 5.0f, "swap 0");
        need(swaps[1].layer == 1u && swaps[1].in_e == 7u && swaps[1].out_e == 3u && swaps[1].gain == 4.0f, "swap 1");
        need(swaps[2].layer == 0u && swaps[2].in_e == 5u && swaps[2].out_e == 2u && swaps[2].gain == 3.0f, "swap 2");

        // Apply swaps through ExpertSlotTable 2-gen publish and confirm spare exhaustion + on_done reclamation.
        slots.stage();
        for (const auto &sw : swaps) need(slots.replace(sw.layer, sw.out_e, sw.in_e) >= 0, "replace succeeds");
        need(slots.free_slots(0u) == 0u && slots.free_slots(1u) == 1u, "spares consumed");
        slots.publish(10u);
        need(tier.select_swaps(slots).size() <= 1u, "layer 0 with 0 free slots skipped until on_done");
        slots.on_done(10u);
        need(slots.free_slots(0u) == 2u && slots.free_slots(1u) == 2u, "on_done frees old slots");

        // Verify adapt_every cadence and decay.
        need(!tier.step_adapt_due() && !tier.step_adapt_due() && !tier.step_adapt_due() && tier.step_adapt_due(),
             "adapt_every == 4 fires on round 4");
        tier.decay_usage();
        need(std::fabs(tier.usage()[4] - 3.5f) < 1e-5f && std::fabs(tier.heat()[4] - 5.0) < 1e-5,
             "decay multiplies usage by 0.7 and accumulates heat");

        // Verify prefill histogram ingestion caps per expert at 64.
        std::vector<uint16_t> pf_hist(2u * TT_Q38_SLOT_ROW_ENTRIES, 0u);
        pf_hist[6] = 200u;
        tier.record_pf_hist(pf_hist.data(), &slots, 64u);
        need(std::fabs(tier.usage()[6] - (0.7f + 64.0f)) < 1e-4f, "pf_hist capped at 64");
    }

    // 6. Full 4-chip parallel run_adapt_cycle() simulation (BAR4 writes, verify_swaps, dirty slot rows, gen flip)
    {
        struct MockSession {
            size_t nc = 4u;
            std::vector<std::vector<std::vector<uint8_t>>> dram; // [c][ch][bytes]
            size_t num_chips() const { return nc; }
            void write_dram(size_t r, uint32_t ch, uint64_t offset, const void *data, size_t bytes) {
                auto &buf = dram.at(r).at(ch);
                if (offset + bytes > buf.size()) throw std::runtime_error("mock write_dram OOB");
                std::memcpy(buf.data() + offset, data, bytes);
            }
            void read_dram(size_t r, uint32_t ch, uint64_t offset, void *data, size_t bytes) {
                const auto &buf = dram.at(r).at(ch);
                if (offset + bytes > buf.size()) throw std::runtime_error("mock read_dram OOB");
                std::memcpy(data, buf.data() + offset, bytes);
            }
        };

        constexpr uint32_t L = 2u, E = 8u, S = 6u;
        const HostExpertLayout hlay{5u, 5760u};
        const uint32_t slot_tab_addr = 0x00100000u;
        const uint32_t slot_gen_stride = L * TT_Q38_SLOT_ROW_BYTES;
        const uint32_t layer_dram_bytes = S * (SlotLayout::kPairBytes + SlotLayout::kHalfBytes + hlay.dn_ch_bytes());

        MockSession sess;
        sess.dram.assign(4u, std::vector<std::vector<uint8_t>>(8u, std::vector<uint8_t>(0x00300000u, 0u)));
        std::vector<LayerDramAddrs> laddrs(L);
        for (uint32_t l = 0u; l < L; ++l) {
            const uint32_t base = 0x00110000u + l * layer_dram_bytes;
            laddrs[l] = {base, base + S * SlotLayout::kPairBytes,
                         base + S * (SlotLayout::kPairBytes + SlotLayout::kHalfBytes)};
        }

        // Fill deterministic distinct host arenas for 4 chips.
        std::vector<std::vector<uint8_t>> arena_mem(4u, std::vector<uint8_t>(size_t(L * hlay.layer_bytes(E))));
        std::vector<PinnedHostArena> arenas(4u);
        uint64_t rng = 0xBEEF1234ull;
        for (size_t c = 0u; c < 4u; ++c) {
            for (size_t i = 0u; i < arena_mem[c].size(); i += 64u) {
                const uint64_t v = splitmix64(rng);
                std::memcpy(arena_mem[c].data() + i, &v, 8u);
            }
            arenas[c].chip_r = c;
            arenas[c].va = arena_mem[c].data();
            arenas[c].requested_bytes = arena_mem[c].size();
            arenas[c].mapped_bytes = arena_mem[c].size();
        }

        ExpertSlotTable slots;
        slots.init(L, E, S);
        const uint16_t M = uint16_t(TT_Q38_SLOT_MISS);
        slots.set_layer(0u, {0, 1, 2, 3, M, M, M, M});
        slots.set_layer(1u, {0, 1, 2, 3, M, M, M, M});

        HostTierOpts hopts{};
        hopts.budget_pct = 50u;
        hopts.spares = 2u;
        hopts.adapt_every = 1u;
        hopts.adapt_swaps = 8u;
        hopts.verify_swaps = true;
        HostExpertTier tier;
        tier.init(hopts, L, E, 4u, 2u, 4ull * arena_mem[0].size());
        tier.start_workers(4u);

        std::vector<uint8_t> rlog(L * TT_Q38_RLOG_STRIDE_SMALL, 0u);
        auto *l0 = (uint16_t *)rlog.data();
        l0[0] = 1u;
        l0[1] = 1u;
        l0[2] = q38_rlog_pack(5u, 1u, 6u); // hot miss e=5 on layer 0 -> replaces e=3 into spare slot 4
        tier.record_route_log(rlog.data(), TT_Q38_RLOG_STRIDE_SMALL);

        uint32_t new_gen = 0u;
        const uint32_t nsw = tier.run_adapt_cycle(sess, slots, hlay, arenas, laddrs, slot_tab_addr, slot_gen_stride,
                                                  42u, new_gen);
        need(nsw == 1u && new_gen == 1u && slots.active_gen() == 1u, "run_adapt_cycle published 1 swap on gen 1");
        need(slots.slot_of(0u, 5u) == 4 && slots.slot_of(0u, 3u) == -1, "slot table updated");
        need(tier.stats().swaps_total == 1u && tier.stats().verify_checks == 1u * 4u * 8u * 3u, "verify_swaps counted");
        // Verify DRAM bytes on all 4 chips x 8 channels match arena expert 5 and DRAM ch 0 gen 1 slot row matches!
        for (size_t c = 0u; c < 4u; ++c) {
            const uint8_t *eb = arenas[c].va + uint64_t(5u) * hlay.exp_stride();
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                need(std::memcmp(sess.dram[c][ch].data() + laddrs[0].gu_addr + 4ull * SlotLayout::kPairBytes,
                                 eb + hlay.pair_off(ch), SlotLayout::kPairBytes) == 0,
                     "mock swapped pair bytes");
                need(std::memcmp(sess.dram[c][ch].data() + laddrs[0].half_addr + 4ull * SlotLayout::kHalfBytes,
                                 eb + hlay.half_off(ch), SlotLayout::kHalfBytes) == 0,
                     "mock swapped half bytes");
                need(std::memcmp(sess.dram[c][ch].data() + laddrs[0].dn_addr + 4ull * hlay.dn_ch_bytes(),
                                 eb + hlay.dn_ch_off(ch), hlay.dn_ch_bytes()) == 0,
                     "mock swapped dn bytes");
            }
            const auto *gen1_row0 =
                (const uint16_t *)(sess.dram[c][0].data() + slot_tab_addr + slot_gen_stride);
            need(gen1_row0[5] == 4u && gen1_row0[3] == TT_Q38_SLOT_MISS, "mock DRAM gen 1 slot row");
        }
        slots.on_done(42u);
        need(slots.free_slots(0u) == 2u, "on_done reclaimed old slot 3");

        // Multi-cycle cross-layer 2-gen ping-pong regression test (Critical #1):
        // Cycle 1 modified Layer 0 in DRAM[gen 1] (leaving DRAM[gen 0] Layer 0 stale!).
        // Cycle 2 modifies ONLY Layer 1 and flips back to DRAM[gen 0]: DRAM[gen 0] MUST receive BOTH Layer 0's
        // Cycle-1 update AND Layer 1's Cycle-2 update!
        std::fill(rlog.begin(), rlog.end(), 0u);
        auto *l1 = (uint16_t *)(rlog.data() + TT_Q38_RLOG_STRIDE_SMALL);
        l1[0] = 1u;
        l1[1] = 1u;
        l1[2] = q38_rlog_pack(6u, 1u, 10u); // hot miss e=6 on layer 1 -> replaces e=3 into spare slot 4
        tier.record_route_log(rlog.data(), TT_Q38_RLOG_STRIDE_SMALL);
        const uint32_t nsw2 = tier.run_adapt_cycle(sess, slots, hlay, arenas, laddrs, slot_tab_addr, slot_gen_stride,
                                                   43u, new_gen);
        need(nsw2 == 1u && new_gen == 0u && slots.active_gen() == 0u, "cycle 2 flips back to gen 0");
        for (size_t c = 0u; c < 4u; ++c) {
            const auto *gen0_row0 = (const uint16_t *)(sess.dram[c][0].data() + slot_tab_addr);
            const auto *gen0_row1 =
                (const uint16_t *)(sess.dram[c][0].data() + slot_tab_addr + TT_Q38_SLOT_ROW_BYTES);
            need(gen0_row0[5] == 4u && gen0_row0[3] == TT_Q38_SLOT_MISS,
                 "DRAM gen 0 Layer 0 synced with Cycle 1 update!");
            need(gen0_row1[6] == 4u && gen0_row1[3] == TT_Q38_SLOT_MISS,
                 "DRAM gen 0 Layer 1 synced with Cycle 2 update!");
        }
        slots.on_done(43u);

        // Cycle 3: swap e=7 into Layer 0 (reusing reclaimed slot 3!) flipping to DRAM[gen 1] -> MUST also sync Layer 1!
        std::fill(rlog.begin(), rlog.end(), 0u);
        l0[0] = 1u;
        l0[1] = 1u;
        l0[2] = q38_rlog_pack(7u, 1u, 12u);
        tier.record_route_log(rlog.data(), TT_Q38_RLOG_STRIDE_SMALL);
        const uint32_t nsw3 = tier.run_adapt_cycle(sess, slots, hlay, arenas, laddrs, slot_tab_addr, slot_gen_stride,
                                                   44u, new_gen);
        need(nsw3 == 1u && new_gen == 1u && slots.active_gen() == 1u, "cycle 3 flips to gen 1");
        for (size_t c = 0u; c < 4u; ++c) {
            const auto *gen1_row0 = (const uint16_t *)(sess.dram[c][0].data() + slot_tab_addr + slot_gen_stride);
            const auto *gen1_row1 = (const uint16_t *)(sess.dram[c][0].data() + slot_tab_addr + slot_gen_stride +
                                                       TT_Q38_SLOT_ROW_BYTES);
            need(gen1_row0[7] == 3u && gen1_row0[5] == 4u, "DRAM gen 1 Layer 0 reused freed slot 3");
            need(gen1_row1[6] == 4u && gen1_row1[3] == TT_Q38_SLOT_MISS,
                 "DRAM gen 1 Layer 1 synced with Cycle 2 update!");
        }
        tier.stop_workers();
    }
}

// Q-L B1b: runtime expert count E and top-k K (moe_ek = E | K << 16), per-layer E in the slot tables, the planner and the host tier.
inline void test_moe_ek_pack_and_bounds() {
    uint32_t n_ok = 0u;
    for (uint32_t e = 64u; e <= 512u; e += 64u) {
        for (uint32_t k = 1u; k <= 10u; ++k) {
            const uint32_t ek = q38_pack_moe_ek(e, k);
            need(ek == (e | (k << 16)), "moe_ek packs E | K << 16");
            need(q38_moe_n_experts(ek) == e && q38_moe_top_k(ek) == k, "moe_ek round trip");
            need(q38_moe_ek_valid(e, k), "valid (E, K)");
            ++n_ok;
        }
    }
    need(n_ok == 80u, "80 valid (E, K) pairs");
    need(q38_pack_moe_ek(512u, 10u) == (TT_Q38_NUM_EXPERTS | (TT_Q38_TOP_K << 16)), "(512, 10) is B1's descriptor value");
    need(q38_moe_n_experts(0u) == 512u && q38_moe_top_k(0u) == 10u, "moe_ek 0 means (512, 10)");
    need(q38_moe_n_experts(8u << 16) == 512u && q38_moe_top_k(8u << 16) == 8u, "zero E field alone means 512");
    need(q38_moe_n_experts(256u) == 256u && q38_moe_top_k(256u) == 10u, "zero K field alone means 10");
    for (uint32_t e : {0u, 32u, 63u, 96u, 100u, 520u, 576u, 1024u}) need(!q38_moe_ek_valid(e, 8u), "bad E refused");
    for (uint32_t k : {0u, 11u, 16u}) need(!q38_moe_ek_valid(256u, k), "bad K refused");
    need(TT_Q38_MAX_EXPERTS == TT_Q38_NUM_EXPERTS && TT_Q38_MAX_TOP_K == TT_Q38_TOP_K &&
             TT_Q38_SLOT_ROW_ENTRIES == TT_Q38_MAX_EXPERTS,
         "runtime maxima are the compile-time capacities");
}

inline void test_b1b_per_layer_experts() {
    const uint16_t M = uint16_t(TT_Q38_SLOT_MISS);
    // 1. Slot tables: a Coder pack's 48 x 256-expert backbone (+4 spares) and the checkpoint's 512-expert MTP layer (+1 spare).
    {
        std::vector<uint32_t> le(49u, 256u), ls(49u, 260u);
        le[48] = 512u;
        ls[48] = 513u;
        ExpertSlotTable t;
        t.init_per_layer(le, ls);
        need(t.n_layers() == 49u && t.n_experts() == 512u && t.n_experts(0u) == 256u && t.n_experts(48u) == 512u &&
                 t.n_slots(0u) == 260u && t.n_slots(48u) == 513u && t.n_slots() == 513u,
             "per-layer expert and slot counts");
        std::vector<uint16_t> id256(256u), id512(512u);
        for (uint32_t e = 0u; e < 256u; ++e) id256[e] = uint16_t(e);
        for (uint32_t e = 0u; e < 512u; ++e) id512[e] = uint16_t(e);
        id512[511] = M; // expert 511 of the MTP layer starts host-only, to be admitted below
        for (uint32_t l = 0u; l < 48u; ++l) t.set_layer(l, id256);
        t.set_layer(48u, id512);
        need(throws([&] { t.set_layer(0u, id512); }), "a 256-expert layer refuses a 512-entry table");
        need(throws([&] { t.set_layer(48u, id256); }), "the 512-expert layer refuses a 256-entry table");
        for (uint32_t g = 0u; g < 2u; ++g) {
            t.validate(g);
            const uint16_t *r0 = t.row(g, 0u);
            for (uint32_t e = 256u; e < TT_Q38_SLOT_ROW_ENTRIES; ++e) need(r0[e] == M, "backbone entries 256..511 are misses");
        }
        need(t.free_slots(0u) == 4u && t.free_slots(48u) == 2u, "spares per layer");
        t.stage();
        need(throws([&] { t.admit(0u, 256u); }), "admit refuses expert 256 on a 256-expert layer");
        need(throws([&] { t.admit(0u, 300u); }), "admit refuses expert 300 on a 256-expert layer");
        need(throws([&] { t.replace(0u, 3u, 400u); }), "replace refuses expert 400 on a 256-expert layer");
        need(t.admit(48u, 511u) >= 0, "admit takes expert 511 on the 512-expert layer");
        t.publish(1u); // validate() inside: 511 resident on layer 48 is fine, nothing past 255 on the backbone
        need(t.slot_of(48u, 511u) >= 0 && t.slot_of(0u, 255u) == 255 && t.slot_of(0u, 256u) == -1, "after publish");
        need(throws([&] {
                 ExpertSlotTable bad;
                 bad.init_per_layer(std::vector<uint32_t>{256u, 0u}, std::vector<uint32_t>{256u, 256u});
             }),
             "an expert count of 0 is refused");
        need(throws([&] {
                 ExpertSlotTable bad;
                 bad.init_per_layer(std::vector<uint32_t>{256u, 513u}, std::vector<uint32_t>{256u, 513u});
             }),
             "an expert count past the row is refused");
    }

    // 2. The read-back sample: B1's formula at 512, inside the layer's ids at 256 and 64.
    for (uint32_t l = 0u; l < 49u; ++l) {
        for (uint32_t i = 0u; i < 3u; ++i) {
            need(verify_expert_id(l, i, 512u) == (l * 131u + i * 197u + (i == 2u ? 511u : 0u)) % 512u, "verify id at 512");
            need(verify_expert_id(l, i, 256u) < 256u && verify_expert_id(l, i, 64u) < 64u, "verify id inside the layer");
        }
    }
    need(verify_expert_id(0u, 2u, 256u) == (394u + 255u) % 256u, "verify id 2 reaches the layer's last expert");

    // 3. The planner with per-layer counts.
    {
        std::vector<uint32_t> le(49u, 256u);
        le[48] = 512u;
        SlotLayoutOpts so{};
        so.spares = 2u;
        const BudgetedPlan p100 = build_budgeted_plan(HostTierOpts{}, so, 49u, 48u, le);
        need(!p100.host_tier && p100.n_experts == 256u && p100.layer_experts == le, "100%: counts kept");
        need(p100.n_slots[0] == 258u && p100.n_slots[47] == 258u && p100.n_slots[48] == 514u, "100%: E + spares a layer");
        need(p100.layers[0].table.size() == 256u && p100.layers[48].table.size() == 512u &&
                 p100.layers[0].table[255] == 255u && p100.layers[48].table[511] == 511u,
             "100%: identity tables of each layer's size");
        // The 512 uniform overload is the vector form with 512 everywhere.
        const BudgetedPlan pu = build_budgeted_plan(HostTierOpts{}, so, 49u, 48u, 512u);
        const BudgetedPlan pv = build_budgeted_plan(HostTierOpts{}, so, 49u, 48u, std::vector<uint32_t>(49u, 512u));
        need(pu.n_slots == pv.n_slots && pu.layers[7].table == pv.layers[7].table && pu.n_experts == 512u, "uniform overload");

        HostTierOpts h50{};
        h50.budget_pct = 50u;
        h50.spares = 4u;
        const BudgetedPlan p50 = build_budgeted_plan(h50, SlotLayoutOpts{}, 49u, 48u, le);
        need(p50.host_tier && p50.resident_slots == 128u && p50.spares == 4u && p50.n_slots[0] == 132u, "50% of 256");
        need(p50.n_slots[48] == 512u && p50.layers[48].table.size() == 512u && p50.layers[48].table[511] == 511u,
             "the 512-expert MTP layer stays whole and resident");
        uint32_t resident = 0u;
        for (uint16_t v : p50.layers[0].table) resident += (v & TT_Q38_SLOT_MISS) ? 0u : 1u;
        need(p50.layers[0].table.size() == 256u && resident == 128u, "backbone table: 128 of 256 resident");

        std::vector<uint32_t> mixed = le;
        mixed[5] = 128u;
        need(throws([&] { build_budgeted_plan(h50, SlotLayoutOpts{}, 49u, 48u, mixed); }),
             "the host tier refuses backbone layers of different counts");
        need(!throws([&] { build_budgeted_plan(HostTierOpts{}, SlotLayoutOpts{}, 49u, 48u, mixed); }),
             "all-resident loads take any per-layer counts");
        need(throws([&] { build_budgeted_plan(h50, SlotLayoutOpts{}, 49u, 48u, std::vector<uint32_t>(48u, 256u)); }),
             "a count list of the wrong length is refused");

        // A 48 x 256 STRP profile (the Coder's data/expert-profile-coder.bin shape) is read against the backbone count.
        const std::string p = "_out/test_b1b_profile.bin";
        std::FILE *f = std::fopen(p.c_str(), "wb");
        need(f != nullptr, "open temp STRP");
        const uint32_t hdr[5] = {1u, 48u, 256u, 2u, 2u};
        const uint16_t pairs[4] = {0u, 255u, 0u, 200u};
        std::fwrite("STRP", 1, 4, f);
        std::fwrite(hdr, 4, 5, f);
        std::fwrite(pairs, 2, 4, f);
        std::fclose(f);
        HostTierOpts hp = h50;
        hp.profile_path = p;
        const BudgetedPlan pp = build_budgeted_plan(hp, SlotLayoutOpts{}, 49u, 48u, le);
        need(pp.used_profile && pp.layers[0].table[255] == 0u && pp.layers[0].table[200] == 1u, "256-expert profile placed");
        need(throws([&] { build_budgeted_plan(hp, SlotLayoutOpts{}, 49u, 48u, 512u); }),
             "a 256-expert profile is refused for a 512-expert backbone");
        std::remove(p.c_str());
    }

    // 4. The host tier on a 256-expert backbone: route log and prefill histogram entries past E are ignored, swaps stay inside E,
    //    and the expert-major arena is E experts a layer.
    {
        const HostExpertLayout hlay{5u, 5760u};
        need(hlay.exp_stride() == 691200u && hlay.layer_bytes(256u) == 256ull * 691200ull &&
                 48ull * hlay.layer_bytes(256u) == 8493465600ull,
             "a 256-expert backbone arena is 48 x 256 x 691,200 B a chip");
        constexpr uint32_t L = 2u, E = 256u;
        ExpertSlotTable slots;
        slots.init(L, E, 132u);
        std::vector<uint16_t> tab(E, M);
        for (uint32_t e = 0u; e < 128u; ++e) tab[e] = uint16_t(e);
        slots.set_layer(0u, tab);
        slots.set_layer(1u, tab);
        HostTierOpts ho{};
        ho.budget_pct = 50u;
        ho.adapt_swaps = 8u;
        HostExpertTier tier;
        tier.init(ho, L, E, 128u, 4u, 0u);
        std::vector<uint8_t> rlog(L * TT_Q38_RLOG_STRIDE_SMALL, 0u);
        auto *w = (uint16_t *)rlog.data();
        w[0] = 3u;
        w[1] = 2u;
        w[2] = q38_rlog_pack(200u, 1u, 9u); // a hot miss inside E
        w[3] = q38_rlog_pack(300u, 1u, 9u); // past E: ignored
        w[4] = q38_rlog_pack(5u, 0u, 1u);
        tier.record_route_log(rlog.data(), TT_Q38_RLOG_STRIDE_SMALL);
        need(tier.usage()[200] == 9.0f && tier.usage()[5] == 1.0f && tier.stats().picks_miss == 9u &&
                 tier.stats().picks_hit == 1u,
             "route log entries past E are ignored");
        std::vector<uint16_t> hist(size_t(TT_Q38_RLOG_LAYERS) * TT_Q38_SLOT_ROW_ENTRIES, 0u);
        hist[size_t(1u) * TT_Q38_SLOT_ROW_ENTRIES + 250u] = 7u;
        hist[size_t(1u) * TT_Q38_SLOT_ROW_ENTRIES + 400u] = 7u; // past E: ignored
        tier.record_pf_hist(hist.data(), &slots, 64u);
        need(tier.usage()[size_t(1u) * E + 250u] == 7.0f, "prefill histogram inside E counted");
        const std::vector<ExpertSwap> sw = tier.select_swaps(slots);
        need(!sw.empty(), "a hot miss proposes a swap");
        for (const auto &x : sw) need(x.in_e < E && x.out_e < E, "swaps stay inside E");
    }
}

inline void run_all() {
    test_layout_parse_and_maps();
    test_table_manager();
    test_offsets_against_firmware_forms();
    test_simulated_permuted_upload();
    test_lookups();
    test_dev_tools_refuse();
    test_b2_host_tier_and_miss_encoding();
    test_moe_ek_pack_and_bounds();
    test_b1b_per_layer_experts();
    std::printf("expert slots: layout, table manager, offsets, permuted upload, lookups, dev-tool refusal, b2 host tier, "
                "b1b runtime E/K: pass\n");
}

} // namespace q38slots_test
