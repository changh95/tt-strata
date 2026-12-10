// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host side of the expert slot tables (qwen38_expert_slots.h, Strata milestone Q-L B1):
// - SlotLayout: where a slot's bytes sit in a layer's expert region (one function for the upload, the read-back and the tests).
// - ExpertSlotTable: the rows of every layer in two generations, with the semantics of Strata's ExpertCache
//   (include/strata/core/expert_cache.hpp): admit never evicts, replace moves an expert into a spare slot, slots never change layer.
// - The load-time layout (TT_Q38_EXPERT_LAYOUT, TT_Q38_EXPERT_SPARES) and the dev tools' refusal of anything but identity.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "qwen38_fw.h"

namespace q38slots {

// One layer's expert region on one DRAM channel of one chip, in the serving layout (qwen38_unified_wt.h upload_uni_moe). The
// firmware reads the same places with the slot where it used the expert id:
//   gate|up pair  moe_gu_dram_addr + s x kPairBytes, on channel s' = 0..7 (each channel holds its own pair of every slot)
//   half-K piece  moe_gu_half_addr + s x kHalfBytes, with moe_gu_half_addr = moe_gu_dram_addr + n_slots x kPairBytes
//   down block b  moe_dn_dram_addr + (s x bpc + (b >> 3)) x dn_sb, on channel b & 7
struct SlotLayout {
    static constexpr uint32_t kGuSb = TT_Q38_DIM * 9u;   // one K=2560 BFP4 strip
    static constexpr uint32_t kPairBytes = 2u * kGuSb;   // gate + up: 46,080 B
    static constexpr uint32_t kHalfBytes = kGuSb / 2u;   // 11,520 B
    uint32_t n_slots = TT_Q38_NUM_EXPERTS;
    uint32_t bpc = 5u;      // down blocks a channel (40 a chip on 4 chips)
    uint32_t dn_sb = 5760u; // one down block (K = 640 BFP4, 64 B aligned)

    uint64_t gu_region_bytes() const { return uint64_t(n_slots) * (kPairBytes + kHalfBytes); }
    uint64_t dn_region_bytes() const { return uint64_t(n_slots) * bpc * dn_sb; }
    uint64_t pair_off(uint32_t s) const { return uint64_t(s) * kPairBytes; }
    uint64_t half_off(uint32_t s) const { return uint64_t(n_slots) * kPairBytes + uint64_t(s) * kHalfBytes; }
    uint64_t dn_off(uint32_t s, uint32_t b) const { return (uint64_t(s) * bpc + (b >> 3)) * dn_sb; }
};

// Pack one expert `e`'s pieces for chip `c`, DRAM channel `ch` directly into caller buffers:
//   dst_pair: 46,080 B (gate strip c*10+ch || up strip c*10+ch)
//   dst_half: 11,520 B (half-K piece of strip 8+(ch>>2), gate/up by ch&2, lo/hi by ch&1)
//   dst_dn  : bpc * dn_sb bytes (down blocks b = ch, ch+8, ..., ch+(bpc-1)*8, padded to dn_sb if dn_sb > dn_raw)
inline void pack_expert_channel_piece(const SlotLayout &lay, const uint8_t *egu, const uint8_t *edn, uint32_t nc,
                                      uint32_t c, uint32_t ch, uint32_t dn_raw, uint32_t e, uint8_t *dst_pair,
                                      uint8_t *dst_half, uint8_t *dst_dn) {
    constexpr uint32_t kGuSb = SlotLayout::kGuSb;
    const uint32_t src_es = nc * 20u, src_h = nc * 10u, blks = 160u / nc;
    const uint32_t s_h = 8u + (ch >> 2), up_o = (ch & 2u) ? src_h : 0u;
    std::memcpy(dst_pair, egu + (size_t(e) * src_es + c * 10u + ch) * kGuSb, kGuSb);
    std::memcpy(dst_pair + kGuSb, egu + (size_t(e) * src_es + src_h + c * 10u + ch) * kGuSb, kGuSb);
    const uint8_t *hs = egu + (size_t(e) * src_es + up_o + c * 10u + s_h) * kGuSb;
    if ((ch & 1u) == 0u) {
        std::memcpy(dst_half, hs, 1280u);
        std::memcpy(dst_half + 1280u, hs + 2048u, 10240u);
    } else {
        std::memcpy(dst_half, hs + 1280u, 768u);
        std::memcpy(dst_half + 768u, hs + 18432u, 512u);
        std::memcpy(dst_half + 1280u, hs + 12288u, 6144u);
        std::memcpy(dst_half + 7424u, hs + 18944u, 4096u);
    }
    if (lay.dn_sb > dn_raw) {
        std::memset(dst_dn, 0, size_t(lay.bpc) * lay.dn_sb);
    }
    for (uint32_t b = ch; b < blks; b += 8u) {
        std::memcpy(dst_dn + size_t(b >> 3) * lay.dn_sb, edn + (size_t(e) * 160u + c * blks + b) * dn_raw, dn_raw);
    }
}

// Expert-major pinned host-RAM layout for one chip's expert quarter (Q-L B2):
//   [e_base + 0       .. +368,639]: gu_pair[ch = 0..7] (46,080 B each)
//   [e_base + 368,640 .. +460,799]: gu_half[ch = 0..7] (11,520 B each)
//   [e_base + 460,800 .. +stride ): dn_blk[ch = 0..7][b_ch = 0..bpc-1] (dn_sb each)
// Exact 64 B alignment on every region: TP4 stride = 691,200 B (10,800 x 64 B); 1-chip stride = 696,320 B.
struct HostExpertLayout {
    static constexpr uint32_t kGuPairOff = 0u;
    static constexpr uint32_t kGuHalfOff = 8u * SlotLayout::kPairBytes;                        // 368,640 B
    static constexpr uint32_t kDnOff = kGuHalfOff + 8u * SlotLayout::kHalfBytes;               // 460,800 B
    uint32_t bpc = 5u;
    uint32_t dn_sb = 5760u;

    uint32_t dn_ch_bytes() const { return bpc * dn_sb; }
    uint32_t exp_stride() const { return kDnOff + 8u * dn_ch_bytes(); }
    uint64_t layer_bytes(uint32_t n_experts) const { return uint64_t(n_experts) * exp_stride(); }
    uint64_t pair_off(uint32_t ch) const { return kGuPairOff + uint64_t(ch) * SlotLayout::kPairBytes; }
    uint64_t half_off(uint32_t ch) const { return kGuHalfOff + uint64_t(ch) * SlotLayout::kHalfBytes; }
    uint64_t dn_ch_off(uint32_t ch) const { return kDnOff + uint64_t(ch) * dn_ch_bytes(); }
    uint64_t dn_blk_off(uint32_t ch, uint32_t b_ch) const {
        return kDnOff + (uint64_t(ch) * bpc + b_ch) * dn_sb;
    }
};

// Fill one layer's expert-major host arena slice for chip `c` (`dst_layer` has `hlay.layer_bytes(n_experts)` bytes).
inline void fill_host_expert_quarter(const HostExpertLayout &hlay, uint32_t n_experts, const uint8_t *egu,
                                     const uint8_t *edn, uint32_t nc, uint32_t c, uint32_t dn_raw, uint8_t *dst_layer) {
    const SlotLayout lay{n_experts, hlay.bpc, hlay.dn_sb};
    const uint64_t stride = hlay.exp_stride();
    for (uint32_t e = 0u; e < n_experts; ++e) {
        uint8_t *eb = dst_layer + uint64_t(e) * stride;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            pack_expert_channel_piece(lay, egu, edn, nc, c, ch, dn_raw, e, eb + hlay.pair_off(ch),
                                      eb + hlay.half_off(ch), eb + hlay.dn_ch_off(ch));
        }
    }
}

// One chip's and one DRAM channel's expert region as the serving upload writes it (upload_uni_moe): expert e's pieces at slot
// placement[e] (nullptr: e; TT_Q38_SLOT_MISS: skipped); slots no expert uses stay zero. Sources, tt-lab's .ttq BFP4 tensors:
//   egu [E][2][nc x 10 strips of kGuSb]: gate then up, chip c's ten K=2560 strips at c x 10
//   edn [E][160 blocks of dn_raw bytes]: chip c's blocks at c x (160 / nc)
// Channel ch gets: the pair (gate strip c x 10 + ch, up strip c x 10 + ch) for ch < 8; the half-K piece of strip 8 + (ch >> 2) of
// gate (ch & 2 == 0) or up, cut in two by ch & 1 (the firmware's 12-slice read); the down blocks b = ch, ch + 8, ...
inline void fill_expert_channel(const SlotLayout &lay, uint32_t n_experts, const uint16_t *placement, const uint8_t *egu,
                                const uint8_t *edn, uint32_t nc, uint32_t c, uint32_t ch, uint32_t dn_raw,
                                std::vector<uint8_t> &guc, std::vector<uint8_t> &dnc) {
    guc.assign(size_t(lay.gu_region_bytes()), 0u);
    dnc.assign(size_t(lay.dn_region_bytes()), 0u);
    for (uint32_t e = 0u; e < n_experts; ++e) {
        const uint32_t raw = placement ? uint32_t(placement[e]) : e;
        if (raw & TT_Q38_SLOT_MISS) continue;
        const uint32_t s = raw & TT_Q38_SLOT_MASK;
        if (s >= lay.n_slots) throw std::runtime_error("fill_expert_channel: slot out of range");
        pack_expert_channel_piece(lay, egu, edn, nc, c, ch, dn_raw, e, guc.data() + lay.pair_off(s),
                                  guc.data() + lay.half_off(s), dnc.data() + lay.dn_off(s, ch));
    }
}

// The experts the serving upload reads back (Strata's verify_slot; q38uni::uni_moe_verify_expert): three a layer, spread over the
// layer's n_experts ids (the formula of B1 at 512).
inline uint32_t verify_expert_id(uint32_t layer, uint32_t i, uint32_t n_experts) {
    return (layer * 131u + i * 197u + (i == 2u ? (n_experts - 1u) : 0u)) % n_experts;
}

// ---- load-time layout -------------------------------------------------------------------------------------------------------------

enum class SlotMode {
    off,        // no table: the descriptors' moe_slot_tab_addr = 0, the firmware uses the expert id (tt-lab as it was)
    identity,   // a table with slot = expert id (the default)
    permuted,   // expert e's bytes go to slot pi(e) and the table says pi(e): must give the identity run's tokens bit for bit
    table_only, // the negative control: the bytes stay at slot e, the table says pi(e): the tokens must differ
};

struct SlotLayoutOpts {
    SlotMode mode = SlotMode::identity;
    uint64_t seed = 1u;
    uint32_t spares = 0u; // extra slots a layer, beyond the expert count (replace() needs at least one)
};

// TT_Q38_EXPERT_LAYOUT = off | identity | permuted[:SEED] | table-only[:SEED]; TT_Q38_EXPERT_SPARES = N (0..64).
inline SlotLayoutOpts parse_slot_layout(const char *layout, const char *spares) {
    SlotLayoutOpts o;
    const std::string v = layout ? layout : "";
    const size_t colon = v.find(':');
    const std::string name = v.substr(0, colon);
    if (colon != std::string::npos) {
        const std::string seed = v.substr(colon + 1u);
        char *end = nullptr;
        o.seed = std::strtoull(seed.c_str(), &end, 10);
        if (seed.empty() || end == nullptr || *end != '\0') {
            throw std::runtime_error("TT_Q38_EXPERT_LAYOUT: bad seed in '" + v + "'");
        }
    }
    if (name.empty() || name == "identity") {
        o.mode = SlotMode::identity;
    } else if (name == "off") {
        o.mode = SlotMode::off;
    } else if (name == "permuted") {
        o.mode = SlotMode::permuted;
    } else if (name == "table-only") {
        o.mode = SlotMode::table_only;
    } else {
        throw std::runtime_error("TT_Q38_EXPERT_LAYOUT: '" + v + "' is not off, identity, permuted[:SEED] or table-only[:SEED]");
    }
    if ((o.mode == SlotMode::off || o.mode == SlotMode::identity) && colon != std::string::npos) {
        throw std::runtime_error("TT_Q38_EXPERT_LAYOUT: '" + name + "' takes no seed");
    }
    if (spares != nullptr && *spares != '\0') {
        char *end = nullptr;
        const unsigned long n = std::strtoul(spares, &end, 10);
        if (end == nullptr || *end != '\0' || n > 64ul) {
            throw std::runtime_error(std::string("TT_Q38_EXPERT_SPARES: '") + spares + "' is not 0..64");
        }
        o.spares = uint32_t(n);
    }
    if (o.mode == SlotMode::off && o.spares != 0u) {
        throw std::runtime_error("TT_Q38_EXPERT_SPARES needs a table (TT_Q38_EXPERT_LAYOUT is off)");
    }
    return o;
}

inline SlotLayoutOpts slot_layout_from_env() {
    return parse_slot_layout(std::getenv("TT_Q38_EXPERT_LAYOUT"), std::getenv("TT_Q38_EXPERT_SPARES"));
}

inline const char *slot_mode_name(SlotMode m) {
    switch (m) {
    case SlotMode::off: return "off";
    case SlotMode::identity: return "identity";
    case SlotMode::permuted: return "permuted";
    case SlotMode::table_only: return "table-only";
    }
    return "?";
}

inline uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// The seeded map of one layer: n_experts distinct slots out of n_slots (a Fisher-Yates shuffle of the slots, its first n_experts).
inline std::vector<uint16_t> seeded_slot_map(uint64_t seed, uint32_t layer, uint32_t n_experts, uint32_t n_slots) {
    if (n_experts > n_slots || n_slots > TT_Q38_SLOT_MASK + 1u) throw std::runtime_error("seeded_slot_map: bad sizes");
    std::vector<uint16_t> s(n_slots);
    for (uint32_t i = 0u; i < n_slots; ++i) s[i] = uint16_t(i);
    uint64_t x = seed * 0x100000001B3ull + layer;
    for (uint32_t i = n_slots - 1u; i > 0u; --i) {
        const uint32_t j = uint32_t(splitmix64(x) % (uint64_t(i) + 1u));
        std::swap(s[i], s[j]);
    }
    s.resize(n_experts);
    return s;
}

// Where expert e's bytes go (placement) and what the table says (table), for one layer.
struct LayerSlots {
    std::vector<uint16_t> placement;
    std::vector<uint16_t> table;
};

inline LayerSlots layer_slots(const SlotLayoutOpts &o, uint32_t layer, uint32_t n_experts) {
    const uint32_t n_slots = n_experts + o.spares;
    LayerSlots ls;
    ls.placement.resize(n_experts);
    for (uint32_t e = 0u; e < n_experts; ++e) ls.placement[e] = uint16_t(e);
    ls.table = ls.placement;
    if (o.mode == SlotMode::permuted || o.mode == SlotMode::table_only) {
        ls.table = seeded_slot_map(o.seed, layer, n_experts, n_slots);
        if (o.mode == SlotMode::permuted) ls.placement = ls.table;
    }
    return ls;
}

// The dev tools' own uploaders (Track 1 for qwen38-dec-run / -bm-run / -pf-run, and the pf-run tool's Track 2 copy) put expert e at
// e and set no table. They refuse a layout they would silently ignore, and a descriptor that carries a table.
inline void require_identity_experts(const char *who, uint32_t moe_slot_tab_addr = 0u) {
    const SlotLayoutOpts o = slot_layout_from_env();
    if (o.mode == SlotMode::permuted || o.mode == SlotMode::table_only || o.spares != 0u) {
        throw std::runtime_error(std::string(who) + ": TT_Q38_EXPERT_LAYOUT=" + slot_mode_name(o.mode) +
                                 " (or TT_Q38_EXPERT_SPARES) needs the serving loader (load_unified_model); this tool places "
                                 "expert e at slot e");
    }
    if (moe_slot_tab_addr != 0u) {
        throw std::runtime_error(std::string(who) + ": the layer descriptor carries an expert slot table; this tool places "
                                 "expert e at slot e");
    }
}

// ---- the table manager ------------------------------------------------------------------------------------------------------------

// Every layer's row in two generations. The device reads the generation its command names (expert_gen), so the host only writes the
// other one. A change set:
//   1. stage(): the inactive generation starts as a copy of the active one.
//   2. admit() / replace(): edit the staged rows and return the slot to fill. The caller writes the expert's quarter into that slot on
//      every chip and reads it back (Strata's verify_slot) before step 3.
//   3. publish(first_seq): the staged generation becomes the active one. The caller writes its rows (staged_dirty_layers() before
//      publish, or the whole generation), reads the last word back so the posted writes have landed, then sends the command with
//      seq first_seq and expert_gen = active_gen().
//   4. on_done(done_seq): a slot that replace() released becomes free once the device has finished a command on the generation that
//      no longer names it (done_seq at or after first_seq).
// A layer may have fewer slots than experts (B2/B3: not every expert resident); the serving upload of B1 makes every expert resident.
// Each layer has its own expert count (Q-L B1b: e.g. a Coder pack's 256-expert backbone with the checkpoint's 512-expert MTP layer);
// row entries at or past a layer's expert count stay TT_Q38_SLOT_MISS.
class ExpertSlotTable {
public:
    void init(uint32_t n_layers, uint32_t n_experts, uint32_t n_slots) {
        std::vector<uint32_t> per_layer(n_layers, n_slots);
        init_per_layer(n_layers, n_experts, per_layer);
    }

    // Per-layer slot counts (Q-L B2: e.g. 48 backbone layers with resident+spares slots, MTP layer 48 with 512 slots).
    void init_per_layer(uint32_t n_layers, uint32_t n_experts, const std::vector<uint32_t> &n_slots_per_layer) {
        if (n_slots_per_layer.size() != n_layers) {
            throw std::runtime_error("ExpertSlotTable: bad sizes");
        }
        init_per_layer(std::vector<uint32_t>(n_layers, n_experts), n_slots_per_layer);
    }

    // Per-layer expert and slot counts (Q-L B1b).
    void init_per_layer(const std::vector<uint32_t> &n_experts_per_layer, const std::vector<uint32_t> &n_slots_per_layer) {
        const size_t n_layers = n_experts_per_layer.size();
        if (n_layers == 0u || n_slots_per_layer.size() != n_layers) {
            throw std::runtime_error("ExpertSlotTable: bad sizes");
        }
        uint32_t max_e = 0u, max_s = 0u;
        for (size_t l = 0u; l < n_layers; ++l) {
            const uint32_t e = n_experts_per_layer[l], s = n_slots_per_layer[l];
            if (e == 0u || e > TT_Q38_SLOT_ROW_ENTRIES || s == 0u || s > TT_Q38_SLOT_MASK + 1u) {
                throw std::runtime_error("ExpertSlotTable: bad sizes");
            }
            max_e = std::max(max_e, e);
            max_s = std::max(max_s, s);
        }
        L_ = uint32_t(n_layers);
        E_ = max_e;
        S_ = max_s;
        layer_experts_ = n_experts_per_layer;
        layer_slots_ = n_slots_per_layer;
        active_ = 0u;
        staged_ = false;
        for (auto &g : rows_) g.assign(size_t(L_) * TT_Q38_SLOT_ROW_ENTRIES, uint16_t(TT_Q38_SLOT_MISS));
        state_.assign(size_t(L_) * S_, kFree);
        pending_.clear();
        releases_.clear();
    }

    uint32_t n_layers() const { return L_; }
    uint32_t n_experts() const { return E_; } // the largest layer's expert count
    uint32_t n_experts(uint32_t layer) const { return layer_experts_.at(layer); }
    uint32_t n_slots() const { return S_; }
    uint32_t n_slots(uint32_t layer) const { return layer_slots_.at(layer); }
    uint32_t active_gen() const { return active_; }
    bool staged() const { return staged_; }

    uint16_t entry(uint32_t gen, uint32_t layer, uint32_t e) const { return rows_[gen & 1u][idx(layer, e)]; }
    const uint16_t *row(uint32_t gen, uint32_t layer) const { return rows_[gen & 1u].data() + idx(layer, 0u); }
    const uint8_t *gen_bytes(uint32_t gen) const { return (const uint8_t *)rows_[gen & 1u].data(); }
    size_t gen_size_bytes() const { return size_t(L_) * TT_Q38_SLOT_ROW_BYTES; }

    // The active generation's slot of expert e, or -1 when it is not resident.
    int32_t slot_of(uint32_t layer, uint32_t e) const {
        const uint16_t v = entry(active_, layer, e);
        return (v & TT_Q38_SLOT_MISS) ? -1 : int32_t(v & TT_Q38_SLOT_MASK);
    }
    uint32_t free_slots(uint32_t layer) const {
        const uint32_t lim = layer_slots_[layer];
        uint32_t n = 0u;
        for (uint32_t s = 0u; s < lim; ++s) n += (state_[size_t(layer) * S_ + s] == kFree) ? 1u : 0u;
        return n;
    }
    bool slot_is_free(uint32_t layer, uint32_t s) const {
        return s < layer_slots_[layer] && state_[size_t(layer) * S_ + s] == kFree;
    }

    // A load-time layout: both generations name slot table[e] for every expert of the layer (TT_Q38_SLOT_MISS: not resident).
    // Throws on a repeated or out-of-range slot.
    void set_layer(uint32_t layer, const std::vector<uint16_t> &table) {
        if (layer >= L_ || table.size() != layer_experts_[layer] || staged_) {
            throw std::runtime_error("ExpertSlotTable::set_layer: bad call");
        }
        const uint32_t lim = layer_slots_[layer], n_e = layer_experts_[layer];
        for (uint32_t s = 0u; s < S_; ++s) state_[size_t(layer) * S_ + s] = kFree;
        for (uint32_t e = 0u; e < n_e; ++e) {
            if (table[e] == TT_Q38_SLOT_MISS) continue;
            const uint32_t s = table[e];
            if (s >= lim || state_[size_t(layer) * S_ + s] != kFree) {
                throw std::runtime_error("ExpertSlotTable::set_layer: layer " + std::to_string(layer) + " names slot " +
                                         std::to_string(s) + " twice or out of range");
            }
            state_[size_t(layer) * S_ + s] = kUsed;
        }
        for (auto &g : rows_) {
            for (uint32_t e = 0u; e < n_e; ++e) g[idx(layer, e)] = table[e];
        }
    }

    void stage() {
        if (staged_) throw std::runtime_error("ExpertSlotTable::stage: a change set is open");
        if (L_ == 0u) throw std::runtime_error("ExpertSlotTable::stage: not initialised");
        rows_[active_ ^ 1u] = rows_[active_];
        releases_.clear();
        staged_ = true;
    }

    // Abort an empty staged change set without flipping active_ (keeps host active_gen in lockstep with device).
    void discard_stage() {
        need_staged("discard_stage");
        if (!releases_.empty() || !staged_dirty_layers().empty()) {
            throw std::runtime_error("ExpertSlotTable::discard_stage: cannot discard non-empty change set");
        }
        releases_.clear();
        staged_ = false;
    }

    // Strata's admit: a free slot for a missing expert, or -1 (it never evicts).
    int32_t admit(uint32_t layer, uint32_t e) {
        need_staged("admit");
        if (layer >= L_ || e >= layer_experts_[layer]) throw std::runtime_error("ExpertSlotTable::admit: out of range");
        uint16_t &v = rows_[active_ ^ 1u][idx(layer, e)];
        if (!(v & TT_Q38_SLOT_MISS)) throw std::runtime_error("ExpertSlotTable::admit: the expert is resident");
        const int32_t s = take_free(layer);
        if (s >= 0) v = uint16_t(s);
        return s;
    }

    // Strata's replace(layer, old, new): `new_e` goes into a spare slot, `old_e` leaves the table; old_e's slot is released when
    // a command on the new generation has finished (on_done). -1 when the layer has no spare.
    int32_t replace(uint32_t layer, uint32_t old_e, uint32_t new_e) {
        need_staged("replace");
        if (layer >= L_) throw std::runtime_error("ExpertSlotTable::replace: out of range");
        uint16_t *r = rows_[active_ ^ 1u].data() + idx(layer, 0u);
        const uint32_t n_e = layer_experts_[layer];
        if (old_e >= n_e || new_e >= n_e || (r[old_e] & TT_Q38_SLOT_MISS) || !(r[new_e] & TT_Q38_SLOT_MISS)) {
            throw std::runtime_error("ExpertSlotTable::replace: old must be resident and new missing");
        }
        const int32_t s = take_free(layer);
        if (s < 0) return -1;
        releases_.push_back({0u, layer, uint16_t(r[old_e] & TT_Q38_SLOT_MASK)});
        r[new_e] = uint16_t(s);
        r[old_e] = uint16_t(TT_Q38_SLOT_MISS);
        return s;
    }

    // The layers whose staged row differs from the active one (the rows the caller must write before publish).
    std::vector<uint32_t> staged_dirty_layers() const {
        std::vector<uint32_t> out;
        if (!staged_) return out;
        for (uint32_t l = 0u; l < L_; ++l) {
            if (std::memcmp(row(active_ ^ 1u, l), row(active_, l), TT_Q38_SLOT_ROW_BYTES) != 0) out.push_back(l);
        }
        return out;
    }

    uint32_t publish(uint32_t first_seq) {
        need_staged("publish");
        validate(active_ ^ 1u);
        for (auto &p : releases_) {
            p.first_seq = first_seq;
            state_[size_t(p.layer) * S_ + p.slot] = kPending;
            pending_.push_back(p);
        }
        releases_.clear();
        active_ ^= 1u;
        staged_ = false;
        return active_;
    }

    // Free the released slots whose new generation has run a command to its end. Returns how many it freed.
    uint32_t on_done(uint32_t done_seq) {
        uint32_t n = 0u;
        for (size_t i = 0u; i < pending_.size();) {
            if (int32_t(done_seq - pending_[i].first_seq) >= 0) {
                state_[size_t(pending_[i].layer) * S_ + pending_[i].slot] = kFree;
                pending_[i] = pending_.back();
                pending_.pop_back();
                ++n;
            } else {
                ++i;
            }
        }
        return n;
    }
    size_t pending_frees() const { return pending_.size(); }

    // Every resident entry names a slot below layer_slots_[l], at most once a row; entries past the layer's expert count are misses.
    void validate(uint32_t gen) const {
        std::vector<uint8_t> seen(S_);
        for (uint32_t l = 0u; l < L_; ++l) {
            const uint32_t lim = layer_slots_[l], n_e = layer_experts_[l];
            std::fill(seen.begin(), seen.begin() + ptrdiff_t(lim), 0u);
            const uint16_t *r = row(gen, l);
            for (uint32_t e = 0u; e < TT_Q38_SLOT_ROW_ENTRIES; ++e) {
                if (r[e] & TT_Q38_SLOT_MISS) continue;
                const uint32_t s = r[e] & TT_Q38_SLOT_MASK;
                if (e >= n_e || (r[e] & TT_Q38_SLOT_STAGED) || s >= lim || seen[s]) {
                    throw std::runtime_error("ExpertSlotTable: generation " + std::to_string(gen) + " layer " +
                                             std::to_string(l) + " expert " + std::to_string(e) + " has a bad entry");
                }
                seen[s] = 1u;
            }
        }
    }

private:
    static constexpr uint8_t kFree = 0u, kUsed = 1u, kPending = 2u;
    struct Release {
        uint32_t first_seq;
        uint32_t layer;
        uint16_t slot;
    };
    size_t idx(uint32_t layer, uint32_t e) const { return size_t(layer) * TT_Q38_SLOT_ROW_ENTRIES + e; }
    void need_staged(const char *what) const {
        if (!staged_) throw std::runtime_error(std::string("ExpertSlotTable::") + what + ": call stage() first");
    }
    int32_t take_free(uint32_t layer) {
        const uint32_t lim = layer_slots_[layer];
        for (uint32_t s = 0u; s < lim; ++s) {
            uint8_t &st = state_[size_t(layer) * S_ + s];
            if (st == kFree) {
                st = kUsed;
                return int32_t(s);
            }
        }
        return -1;
    }

    uint32_t L_ = 0u, E_ = 0u, S_ = 0u, active_ = 0u;
    bool staged_ = false;
    std::vector<uint32_t> layer_experts_, layer_slots_;
    std::vector<uint16_t> rows_[2];
    std::vector<uint8_t> state_;
    std::vector<Release> pending_, releases_;
};

} // namespace q38slots
