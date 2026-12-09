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
#include <stdexcept>
#include <string>
#include <vector>

#include "qwen38_expert_slots_host.h"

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

inline void run_all() {
    test_layout_parse_and_maps();
    test_table_manager();
    test_offsets_against_firmware_forms();
    test_simulated_permuted_upload();
    test_lookups();
    test_dev_tools_refuse();
    std::printf("expert slots: layout, table manager, offsets, permuted upload, lookups, dev-tool refusal: pass\n");
}

} // namespace q38slots_test
