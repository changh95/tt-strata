// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full Single-Copy Model Loader, 31.0 GiB/Chip Budget Guard, Prefix-Cache Pool Allocator,
// and Dynamic Prefill-Slot Descriptor Binder for `Qwen38UnifiedRuntime`.
#pragma once

#include "qwen38_cpu_lane.h"
#include "qwen38_host_tier.h"
#include "qwen38_unified_wt.h"

namespace q38uni {

struct UnifiedLoadConfig {
    uint32_t max_users = 8u;
    uint32_t max_seq_len = 32768u;
    uint32_t max_layers = TT_Q38_LAYERS;
    uint32_t mtp_k = 4u;
    uint32_t chunk_size = 4096u;
    uint32_t router_wfmt = TT_Q38_WFMT_BFP8;
    uint32_t sh_wfmt = TT_Q38_WFMT_BFP4;
    bool kv_bfp4 = false;
    int prefix_cache_slots = -1; // -1 = auto, 0 = disabled, >0 = explicit
    uint32_t reserve_vision_mb = 0u; // ~450 MiB if VisionTower will be loaded next
    q38slots::SlotLayoutOpts expert_slots{}; // expert slot tables (default: an identity table; q38slots::slot_layout_from_env)
    q38slots::HostTierOpts host_tier{};      // Q-L B2: budgeted GDDR6 + pinned host-RAM expert tier & LFU-decay swaps
    q38lane::CpuLaneOpts cpu_lane{};         // Q-L B3: CPU expert lane (TT_Q38_CPU_LANE*)
    uint32_t top_k_override = 0u;            // Q-L B1b: routed top-k for every layer (1..10); 0 = the .ttq header's (10 if unset)
};

struct DramBudgetBreakdown {
    uint32_t weights_and_slots_mb = 0u;
    uint32_t pf_scratch_mb = 0u;
    uint32_t vision_mb = 0u;
    uint32_t prefix_gdn_mb = 0u;
    uint32_t prefix_kv_mb = 0u;
    uint32_t total_mb = 0u;
    uint32_t snap_slots = 0u;
    uint32_t kv_pages = 0u;
};

struct UnifiedModelDesc {
    std::vector<PfLayerDesc> pf_layers;
    PfGlobalDesc pf_gd{};
    PfPleDesc pf_ple{};
    PfScratchDesc pf_sc{};

    std::vector<DecLayerDesc> dec_layers;
    DecGlobalDesc dec_gd{};
    DecPleDesc dec_ple{};

    std::vector<BmLayerDesc> bm_layers;
    BmGlobalDesc bm_gd{};
    BmPleDesc bm_ple{};

    PrefixPoolAddrs pool{};
    DramBudgetBreakdown budget{};
    uint32_t bound_pf_slot = 0xFFFFFFFFu;

    // Expert slot tables (qwen38_expert_slots.h): both generations of every layer's row in DRAM ch 0 of every chip.
    q38slots::SlotLayoutOpts slot_opts{};
    q38slots::ExpertSlotTable slots;
    uint32_t slot_tab_addr = 0u;   // generation 0's rows (0 = no table)
    uint32_t slot_gen_stride = 0u; // generation 1's rows = slot_tab_addr + slot_gen_stride
    uint32_t slot_verify_checked = 0u, slot_verify_bad = 0u;

    // Q-L B2: pinned anonymous host-RAM expert tier (48 backbone layers, expert-major HostExpertLayout) + route logs.
    q38slots::HostTierOpts host_tier_opts{};
    q38slots::HostExpertLayout host_lay{};
    std::vector<PinnedHostArena> host_arenas;
    std::vector<q38slots::LayerDramAddrs> moe_layer_addrs; // [0..47] GDDR6 addresses for between-step BAR4 WC swaps
    uint32_t route_log_dram_addr = 0u;                     // DRAM ch 0 (Chip 0): 48 x (128 or 640 B)
    uint32_t pf_hist_dram_addr = 0u;                       // DRAM ch 0 (Chip 0): 48 x 1,024 B
    uint32_t resident_slots = TT_Q38_NUM_EXPERTS;
    uint32_t backbone_spares = 0u;
    uint64_t host_arena_bytes_total = 0u;

    // Q-L B3: CPU expert lane: per-layer lane rows (2 generations x 128 B, every chip), chip 0's record (DRAM ch 0 copy) and
    // the pinned device-writable record buffer (chip 0; unpinned by TtQb2Session::close).
    q38lane::CpuLaneOpts lane_opts{};
    uint32_t lane_rows_addr = 0u;
    uint32_t lane_rec_dram_addr = 0u;
    PinnedHostArena lane_host{};

    // Q-L B1b: per-layer routed-expert counts (49 entries) and the routed top-k of every layer (moe_ek = E | K << 16).
    std::vector<uint32_t> layer_experts;
    uint32_t backbone_experts = TT_Q38_NUM_EXPERTS; // layer 0's count (the host tier's, one for every backbone layer)
    uint32_t top_k = TT_Q38_TOP_K;
};

// Write one generation of the expert slot rows to every chip and read it back whole.
inline void write_slot_generation(Qwen38UnifiedRuntime &rt, const UnifiedModelDesc &md, uint32_t gen) {
    const uint32_t addr = md.slot_tab_addr + (gen & 1u) * md.slot_gen_stride;
    const size_t n = md.slots.gen_size_bytes();
    std::vector<uint8_t> rb(n);
    for (size_t c = 0; c < rt.num_chips(); ++c) rt.session().write_dram(c, 0u, addr, md.slots.gen_bytes(gen), n);
    for (size_t c = 0; c < rt.num_chips(); ++c) {
        rt.session().read_dram(c, 0u, addr, rb.data(), n);
        if (std::memcmp(rb.data(), md.slots.gen_bytes(gen), n) != 0)
            throw std::runtime_error("expert slot table: chip " + std::to_string(c) + " generation " + std::to_string(gen) +
                                     " read back differs");
    }
}

inline void upload_uni_gdn_qsa_layer(Qwen38UnifiedRuntime &rt, const TtqFile &ttq, const std::string &pfx, bool is_qsa,
                                     uint32_t max_seq, uint32_t max_batch, bool kv_bfp4, bool alloc_ckpt,
                                     bool upload_pf, BmLayerDesc &bl, PfLayerDesc &pl, bool kv_only_pf = false) {
    const size_t nc = rt.num_chips();
    constexpr uint32_t kSb = TT_Q38_DIM * 17u;
    if (!is_qsa) {
        const auto *qkv_b = (const uint8_t *)ttq.data(ttq.require(pfx + "linear_attn.in_proj_qkv.weight"));
        const auto *z_b = (const uint8_t *)ttq.data(ttq.require(pfx + "linear_attn.in_proj_z.weight"));
        const auto *a_b = (const uint8_t *)ttq.data(ttq.require(pfx + "linear_attn.in_proj_a.weight"));
        const auto *b_b = (const uint8_t *)ttq.data(ttq.require(pfx + "linear_attn.in_proj_b.weight"));
        const auto *o_b = (const uint8_t *)ttq.data(ttq.require(pfx + "linear_attn.out_proj.weight"));
        bl.proj_strips = 258u;
        const uint32_t ppc = (258u + 7u) / 8u;
        bl.proj_dram_addr = rt.alloc_dram_all_ch(ppc * kSb);
        std::vector<std::vector<uint8_t>> ab_pk(nc, std::vector<uint8_t>(2u * kSb));
        std::vector<std::vector<const uint8_t *>> pf_p(nc, std::vector<const uint8_t *>(260u, nullptr));
        std::vector<uint8_t> pc(258u * kSb), cb(ppc * kSb, 0u);
        std::vector<float> ba(16u * TT_Q38_DIM), bb(16u * TT_Q38_DIM);
        for (size_t c = 0; c < nc; ++c) {
            std::memcpy(pc.data() + 0u * kSb, qkv_b + c * 32u * kSb, 32u * kSb);
            std::memcpy(pc.data() + 32u * kSb, qkv_b + (128u + c * 32u) * kSb, 32u * kSb);
            std::memcpy(pc.data() + 64u * kSb, qkv_b + (256u + c * 96u) * kSb, 96u * kSb);
            std::memcpy(pc.data() + 160u * kSb, z_b + c * 96u * kSb, 96u * kSb);
            std::fill(ba.begin(), ba.end(), 0.0f);
            std::fill(bb.begin(), bb.end(), 0.0f);
            for (uint32_t vh = 0u; vh < 12u; ++vh) {
                const uint32_t gvh = uint32_t(c) * 12u + vh;
                q38wt::unpack_bfp8_strip_row(a_b + (gvh / 16u) * kSb, TT_Q38_DIM, gvh % 16u, ba.data() + vh * TT_Q38_DIM);
                q38wt::unpack_bfp8_strip_row(b_b + (gvh / 16u) * kSb, TT_Q38_DIM, gvh % 16u, bb.data() + vh * TT_Q38_DIM);
            }
            pack_bfp8_qstrip(ba.data(), TT_Q38_DIM, ab_pk[c].data());
            pack_bfp8_qstrip(bb.data(), TT_Q38_DIM, ab_pk[c].data() + kSb);
            std::memcpy(pc.data() + 256u * kSb, ab_pk[c].data(), 2u * kSb);
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                std::fill(cb.begin(), cb.end(), 0u);
                for (uint32_t s = ch; s < 258u; s += 8u)
                    std::memcpy(cb.data() + size_t(s >> 3) * kSb, pc.data() + size_t(s) * kSb, kSb);
                rt.session().write_dram(c, ch, bl.proj_dram_addr, cb.data(), cb.size());
            }
            if (upload_pf) {
                for (uint32_t s = 0u; s < 32u; ++s) {
                    pf_p[c][s] = qkv_b + size_t(c * 32u + s) * kSb;
                    pf_p[c][32u + s] = qkv_b + size_t(128u + c * 32u + s) * kSb;
                }
                for (uint32_t s = 0u; s < 96u; ++s) {
                    pf_p[c][64u + s] = qkv_b + size_t(256u + c * 96u + s) * kSb;
                    pf_p[c][160u + s] = z_b + size_t(c * 96u + s) * kSb;
                }
                pf_p[c][256] = ab_pk[c].data();
                pf_p[c][257] = ab_pk[c].data() + kSb;
            }
        }
        if (upload_pf) {
            pl.proj_n_blocks = 65u;
            pl.proj_mm_addr = upload_mm64_uni(rt, pf_p, TT_Q38_DIM, 16u, TT_MM_FMT_BFP8);
        }
        upload_uni_out_proj(rt, o_b, TT_Q38_GDN_V_DIM, upload_pf, bl.out_dram_addr, pl.out_mm_addr);
        const auto &ral = ttq.require(pfx + "linear_attn.A_log"), &rdb = ttq.require(pfx + "linear_attn.dt_bias");
        const auto &rnw = ttq.require(pfx + "linear_attn.norm.weight");
        const auto *cwf = (const uint16_t *)ttq.data(ttq.require(pfx + "linear_attn.conv1d.weight"));
        bl.param0_addr = pl.param0_addr = rt.alloc_dram_ch0(384u);
        bl.gdn_conv_w_addr = pl.gdn_conv_w_addr = rt.alloc_dram_all_ch(20u * 128u);
        bl.state_slot_stride = TT_Q38_GDN_V_HEADS * 8192u;
        bl.aux_slot_stride = 20u * 192u;
        bl.state_addr = pl.state_addr = rt.alloc_dram_all_ch(max_batch * bl.state_slot_stride);
        bl.aux_state_addr = pl.aux_state_addr = rt.alloc_dram_all_ch(max_batch * bl.aux_slot_stride);
        if (alloc_ckpt) {
            bl.state_ckpt_addr = rt.alloc_dram_all_ch(max_batch * 4u * bl.state_slot_stride);
            bl.aux_ckpt_addr = rt.alloc_dram_all_ch(max_batch * 4u * bl.aux_slot_stride);
        }
        uint16_t nw[128]{};
        q38wt::read_ttq_bf16_slice(ttq, rnw, 0u, 128u, nw);
        std::vector<uint8_t> cwb(20u * 128u, 0u), zs(max_batch * bl.state_slot_stride, 0u),
            za(max_batch * bl.aux_slot_stride, 0u);
        std::vector<uint16_t> cwc(TT_Q38_GDN_QKV_DIM * 4u);
        for (size_t c = 0; c < nc; ++c) {
            uint8_t p0[384]{};
            float al[12], db[12];
            q38wt::read_ttq_f32_slice(ttq, ral, c * 12u, 12u, al);
            q38wt::read_ttq_f32_slice(ttq, rdb, c * 12u, 12u, db);
            std::memcpy(p0, al, 48u); std::memcpy(p0 + 48u, db, 48u); std::memcpy(p0 + 96u, nw, 256u);
            rt.session().write_dram(c, 0u, bl.param0_addr, p0, 384u);
            std::memcpy(cwc.data(), cwf + c * 512u * 4u, 512u * 8u);
            std::memcpy(cwc.data() + 512u * 4u, cwf + (2048u + c * 512u) * 4u, 512u * 8u);
            std::memcpy(cwc.data() + 1024u * 4u, cwf + (4096u + c * 1536u) * 4u, 1536u * 8u);
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                for (uint32_t s = ch; s < 160u; s += 8u)
                    std::memcpy(cwb.data() + (s >> 3) * 128u, cwc.data() + s * 64u, 128u);
                rt.session().write_dram(c, ch, bl.gdn_conv_w_addr, cwb.data(), cwb.size());
                rt.session().write_dram(c, ch, bl.state_addr, zs.data(), zs.size());
                rt.session().write_dram(c, ch, bl.aux_state_addr, za.data(), za.size());
            }
        }
    } else {
        const auto *qb = (const uint8_t *)ttq.data(ttq.require(pfx + "self_attn.q_proj.weight"));
        const auto *kb = (const uint8_t *)ttq.data(ttq.require(pfx + "self_attn.k_proj.weight"));
        const auto *vb = (const uint8_t *)ttq.data(ttq.require(pfx + "self_attn.v_proj.weight"));
        const auto *iq = (const uint8_t *)ttq.data(ttq.require(pfx + "self_attn.indexer.index_qk_proj.weight"));
        const auto *ob = (const uint8_t *)ttq.data(ttq.require(pfx + "self_attn.o_proj.weight"));
        bl.proj_strips = 264u;
        const uint32_t ppc = (264u + 7u) / 8u;
        bl.proj_dram_addr = rt.alloc_dram_all_ch(ppc * kSb);
        std::vector<std::vector<const uint8_t *>> pf_p(nc, std::vector<const uint8_t *>(kv_only_pf ? 40u : 264u, nullptr));
        std::vector<uint8_t> pc(264u * kSb), cb(ppc * kSb, 0u);
        for (size_t c = 0; c < nc; ++c) {
            for (uint32_t lh = 0u; lh < 6u; ++lh) {
                const uint32_t gh = uint32_t(c) * 6u + lh;
                std::memcpy(pc.data() + lh * 16u * kSb, qb + gh * 32u * kSb, 16u * kSb);
                std::memcpy(pc.data() + (96u + lh * 16u) * kSb, qb + (gh * 32u + 16u) * kSb, 16u * kSb);
                if (upload_pf && !kv_only_pf) {
                    for (uint32_t s = 0u; s < 16u; ++s) {
                        pf_p[c][lh * 16u + s] = qb + size_t(gh * 32u + s) * kSb;
                        pf_p[c][96u + lh * 16u + s] = qb + size_t(gh * 32u + 16u + s) * kSb;
                    }
                }
            }
            const uint32_t kvh = (c < 2u) ? 0u : 1u;
            std::memcpy(pc.data() + 192u * kSb, kb + kvh * 16u * kSb, 16u * kSb);
            std::memcpy(pc.data() + 208u * kSb, vb + kvh * 16u * kSb, 16u * kSb);
            std::memcpy(pc.data() + 224u * kSb, iq, 40u * kSb);
            if (upload_pf) {
                if (kv_only_pf) {
                    for (uint32_t s = 0u; s < 16u; ++s) {
                        pf_p[c][0u + s] = kb + size_t(kvh * 16u + s) * kSb;
                        pf_p[c][16u + s] = vb + size_t(kvh * 16u + s) * kSb;
                    }
                    for (uint32_t s = 0u; s < 8u; ++s) pf_p[c][32u + s] = iq + size_t(32u + s) * kSb;
                } else {
                    for (uint32_t s = 0u; s < 16u; ++s) {
                        pf_p[c][192u + s] = kb + size_t(kvh * 16u + s) * kSb;
                        pf_p[c][208u + s] = vb + size_t(kvh * 16u + s) * kSb;
                    }
                    for (uint32_t s = 0u; s < 40u; ++s) pf_p[c][224u + s] = iq + size_t(s) * kSb;
                }
            }
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                std::fill(cb.begin(), cb.end(), 0u);
                for (uint32_t s = ch; s < 264u; s += 8u)
                    std::memcpy(cb.data() + size_t(s >> 3) * kSb, pc.data() + size_t(s) * kSb, kSb);
                rt.session().write_dram(c, ch, bl.proj_dram_addr, cb.data(), cb.size());
            }
        }
        if (upload_pf) {
            pl.proj_n_blocks = kv_only_pf ? 10u : 66u;
            pl.proj_mm_addr = upload_mm64_uni(rt, pf_p, TT_Q38_DIM, 16u, TT_MM_FMT_BFP8);
        }
        upload_uni_out_proj(rt, ob, TT_Q38_QSA_Q_DIM, upload_pf && !kv_only_pf, bl.out_dram_addr, pl.out_mm_addr);
        uint8_t p0[1536]{};
        std::memcpy(p0, ttq.data(ttq.require(pfx + "self_attn.q_norm.weight")), 512u);
        std::memcpy(p0 + 512u, ttq.data(ttq.require(pfx + "self_attn.k_norm.weight")), 512u);
        std::memcpy(p0 + 1024u, ttq.data(ttq.require(pfx + "self_attn.indexer.q_layernorm.weight")), 256u);
        std::memcpy(p0 + 1280u, ttq.data(ttq.require(pfx + "self_attn.indexer.k_layernorm.weight")), 256u);
        bl.param0_addr = pl.param0_addr = rt.alloc_dram_ch0(1536u);
        const uint32_t tpc = (max_batch + 7u) / 8u;
        bl.aux_state_addr = pl.aux_state_addr = rt.alloc_dram_all_ch(tpc * 10240u);
        if (alloc_ckpt) bl.aux_ckpt_addr = rt.alloc_dram_all_ch(tpc * 4u * 10240u);
        const uint32_t max_b = (max_seq + 3u) / 4u, bpc = (((max_b + 7u) / 8u) + 15u) & ~15u;
        const uint32_t blk_b = kv_bfp4 ? TT_Q38_KV_BFP4_BLK_BYTES : TT_Q38_KV_BFP8_BLK_BYTES;
        bl.state_slot_stride = u_align64(bpc * blk_b);
        bl.aux_slot_stride = u_align64(bpc * 256u);
        bl.state_addr = pl.state_addr = rt.alloc_dram_all_ch(max_batch * bl.state_slot_stride);
        bl.idx_k_addr = pl.idx_k_addr = rt.alloc_dram_all_ch(max_batch * bl.aux_slot_stride);
        std::vector<uint8_t> zt(tpc * 10240u, 0u), zik(bl.aux_slot_stride, 0u);
        for (size_t c = 0; c < nc; ++c) {
            rt.session().write_dram(c, 0u, bl.param0_addr, p0, 1536u);
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                rt.session().write_dram(c, ch, bl.aux_state_addr, zt.data(), zt.size());
                for (uint32_t u = 0u; u < max_batch; ++u)
                    rt.session().write_dram(c, ch, bl.idx_k_addr + u * bl.aux_slot_stride, zik.data(), zik.size());
            }
        }
    }
}

} // namespace q38uni
