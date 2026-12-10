// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full Single-Copy Model Loader, 31.0 GiB/chip Auto-Sizing Prefix-Cache Pool Allocator,
// and Dynamic Prefill-Slot Descriptor Binder for `Qwen38UnifiedRuntime`.
#pragma once

#include "qwen38_unified_wt2.h"

#include <atomic>
#include <stdexcept>

namespace q38uni {

// Strata (tt/lab/capi): set from any thread to end load_unified_model at its next backbone layer.
inline std::atomic<bool> g_load_abort{false};

struct LoadAborted : std::runtime_error {
    LoadAborted() : std::runtime_error("model load aborted") {}
};

inline void bind_pf_slot(Qwen38UnifiedRuntime &rt, UnifiedModelDesc &md, uint32_t uslot) {
    if (md.bound_pf_slot == uslot) return;
    const uint32_t n_l = uint32_t(md.pf_layers.size());
    for (uint32_t l = 0u; l < n_l; ++l) {
        const BmLayerDesc &bl = md.bm_layers[l];
        PfLayerDesc &pl = md.pf_layers[l];
        if (bl.state_addr == 0u) continue;
        pl.state_addr = bl.state_addr + uslot * bl.state_slot_stride;
        if (!bl.is_qsa) {
            pl.aux_state_addr = bl.aux_state_addr + uslot * bl.aux_slot_stride;
        } else {
            pl.idx_k_addr = bl.idx_k_addr + uslot * bl.aux_slot_stride;
            pl.aux_state_addr = bl.aux_state_addr + (uslot >> 3) * 10240u;
        }
    }
    if (md.bm_ple.enabled) md.pf_ple.conv_hist_addr = md.bm_ple.conv_hist_addr + uslot * 46080u;
    md.pf_gd.handoff_hres_addr = md.pool.handoff_hres_base + uslot * 10240u;
    rt.write_pf_descriptors(md.pf_layers.data(), md.pf_gd, md.pf_ple, md.pf_sc);
    md.bound_pf_slot = uslot;
}

inline void allocate_prefix_cache_pool(Qwen38UnifiedRuntime &rt, const UnifiedLoadConfig &cfg, UnifiedModelDesc &md) {
    const uint32_t gdn_l = (cfg.max_layers > 0u) ? ((cfg.max_layers * 3u + 3u) / 4u) : 36u;
    const bool has_mtp = (cfg.mtp_k > 0u && cfg.max_layers >= TT_Q38_LAYERS);
    const uint32_t qsa_l = (cfg.max_layers / 4u) + (has_mtp ? 1u : 0u);
    const uint32_t kv_blk_b = cfg.kv_bfp4 ? TT_Q38_KV_BFP4_BLK_BYTES : TT_Q38_KV_BFP8_BLK_BYTES;
    md.pool.gdn_layer_cnt = gdn_l;
    md.pool.qsa_layer_cnt = qsa_l;
    md.pool.kv_blk_bytes = kv_blk_b;

    if (cfg.prefix_cache_slots == 0 || qsa_l == 0u || gdn_l == 0u) {
        md.pool.num_snap_slots = 0u;
        md.pool.num_kv_pages = 0u;
        return;
    }

    const uint32_t vis_res = (cfg.reserve_vision_mb > 0u && rt.num_chips() > 0u)
                                 ? uint32_t((uint64_t(cfg.reserve_vision_mb) * 4ull + rt.num_chips() - 1ull) /
                                            rt.num_chips())
                                 : 0u;
    const uint64_t reserve_ch = (uint64_t(vis_res) + 192ull) * (1024ull * 1024ull) / 8ull;
    const uint64_t free_ch = rt.dram_free_bytes_per_ch();
    if (free_ch <= reserve_ch) {
        if (cfg.prefix_cache_slots > 0) {
            throw std::runtime_error("no free GDDR6 under 31.0 GiB/chip for --prefix-cache-slots " +
                                     std::to_string(cfg.prefix_cache_slots) +
                                     " — reduce --users, --context, or --prefix-cache-slots");
        }
        return;
    }
    const uint64_t avail_ch = free_ch - reserve_ch;
    const uint64_t gdn_per_snap_ch = uint64_t(gdn_l) * (98304ull + 3840ull) + 46080ull + 10240ull +
                                     (uint64_t(qsa_l) * 10240ull + 7ull) / 8ull;
    const uint64_t kv_per_page_ch = uint64_t(qsa_l) * (4ull * kv_blk_b + 1024ull);

    uint32_t n_snap = 0u;
    if (cfg.prefix_cache_slots > 0) {
        n_snap = uint32_t(cfg.prefix_cache_slots);
    } else {
        // Auto-size: allocate ~15% of free GDDR6 to recurrent snapshots (clamped [4..48]), ~85% to 128-tok KV pages!
        const uint64_t est = (avail_ch * 15ull / 100ull) / std::max<uint64_t>(1ull, gdn_per_snap_ch);
        n_snap = uint32_t(std::clamp<uint64_t>(est, 4ull, 48ull));
        if (uint64_t(n_snap) * gdn_per_snap_ch >= avail_ch) {
            n_snap = uint32_t(avail_ch / (2ull * gdn_per_snap_ch));
        }
    }
    if (n_snap == 0u) return;

    const uint32_t tail_ch_slots = (n_snap + 7u) / 8u;
    const uint64_t snap_bytes_ch = uint64_t(n_snap) * (uint64_t(gdn_l) * 98304ull + uint64_t(gdn_l) * 3840ull + 46080ull +
                                                       10240ull) +
                                   uint64_t(tail_ch_slots) * uint64_t(qsa_l) * 10240ull + 4096ull;
    if (snap_bytes_ch + kv_per_page_ch > avail_ch) {
        if (cfg.prefix_cache_slots > 0) {
            throw std::runtime_error("--prefix-cache-slots " + std::to_string(cfg.prefix_cache_slots) +
                                     " exceeds 31.0 GiB/chip safe cap — reduce --users, --context, or "
                                     "--prefix-cache-slots");
        }
        return;
    }
    const uint64_t rem_ch = avail_ch - snap_bytes_ch;
    const uint32_t n_pages = uint32_t(std::min<uint64_t>(65000ull, rem_ch / kv_per_page_ch));
    if (n_pages < 4u) {
        if (cfg.prefix_cache_slots > 0) {
            throw std::runtime_error("--prefix-cache-slots " + std::to_string(cfg.prefix_cache_slots) +
                                     " leaves insufficient GDDR6 for KV pages under 31.0 GiB/chip");
        }
        return;
    }

    const uint32_t mb_before_gdn = rt.dram_used_mb();
    md.pool.num_snap_slots = n_snap;
    md.pool.num_kv_pages = n_pages;
    md.pool.pool_gdn_state = rt.alloc_dram_all_ch(uint32_t(uint64_t(n_snap) * gdn_l * 98304ull));
    md.pool.pool_gdn_conv = rt.alloc_dram_all_ch(uint32_t(uint64_t(n_snap) * gdn_l * 3840ull));
    md.pool.pool_qsa_tail = rt.alloc_dram_all_ch(tail_ch_slots * qsa_l * 10240u);
    md.pool.pool_ple_hist = rt.alloc_dram_all_ch(n_snap * 46080u);
    md.pool.pool_hres = rt.alloc_dram_all_ch(n_snap * 10240u);
    const uint32_t mb_before_kv = rt.dram_used_mb();
    md.pool.pool_kv_pages = rt.alloc_dram_all_ch(uint32_t(uint64_t(n_pages) * qsa_l * 4ull * kv_blk_b));
    md.pool.pool_ik_pages = rt.alloc_dram_all_ch(uint32_t(uint64_t(n_pages) * qsa_l * 1024ull));

    md.budget.prefix_gdn_mb = mb_before_kv - mb_before_gdn;
    md.budget.prefix_kv_mb = rt.dram_used_mb() - mb_before_kv;
    md.budget.snap_slots = n_snap;
    md.budget.kv_pages = n_pages;
}

inline void load_unified_model(Qwen38UnifiedRuntime &rt, const TtqFile &ttq, const UnifiedLoadConfig &cfg,
                               UnifiedModelDesc &md) {
    if (cfg.max_users < 1u || cfg.max_users > TT_BM_MAX_BATCH)
        throw std::runtime_error("--users must be in [1, 8]");
    if (cfg.max_seq_len < 1024u || cfg.max_seq_len > 262144u)
        throw std::runtime_error("--context must be in [1024, 262144]");

    const size_t nc = rt.num_chips();
    const bool load_mtp = (cfg.mtp_k > 0u && cfg.max_layers >= TT_Q38_LAYERS);
    const bool alloc_ckpt = load_mtp;
    const bool use_fused_gr = (nc == 4u && rt.pf_num_cores() == TT_PF_MAX_CORES && cfg.chunk_size <= 4096u);

    md = {};
    md.pf_layers.assign(TT_Q38_TOTAL_LAYERS, PfLayerDesc{});
    md.dec_layers.assign(TT_Q38_TOTAL_LAYERS, DecLayerDesc{});
    md.bm_layers.assign(TT_Q38_TOTAL_LAYERS, BmLayerDesc{});

    // Q-L B1b: each layer's routed-expert count E from its router's rows (mlp.gate.weight [E, 2560]), and one top-k K for every
    // layer from the .ttq header (reserved & 0xFF; 0 = 10) or cfg.top_k_override. Layers this load skips take layer 0's E (their
    // rows stay in the slot tables but nothing reads them); the MTP layer has its own E (a Coder pack keeps the checkpoint's 512).
    const auto router_rows = [&](const std::string &pfx) -> uint32_t {
        const TtqRecord *r = ttq.find(pfx + "mlp.gate.weight");
        return (r != nullptr && r->rank == 2u) ? uint32_t(r->shape[0]) : 0u;
    };
    md.layer_experts.assign(TT_Q38_TOTAL_LAYERS, 0u);
    for (uint32_t l = 0u; l < cfg.max_layers && l < TT_Q38_LAYERS; ++l) {
        md.layer_experts[l] = router_rows("model.language_model.layers." + std::to_string(l) + ".");
    }
    const uint32_t e0 = (cfg.max_layers > 0u) ? md.layer_experts[0] : router_rows("model.language_model.layers.0.");
    for (uint32_t l = cfg.max_layers; l < TT_Q38_LAYERS; ++l) md.layer_experts[l] = e0;
    const uint32_t e_mtp = router_rows("mtp.layers.0.");
    md.layer_experts[TT_Q38_LAYERS] = load_mtp ? e_mtp : ((e_mtp != 0u) ? e_mtp : e0);
    md.backbone_experts = e0;
    md.top_k = (cfg.top_k_override != 0u) ? cfg.top_k_override : ttq_header_top_k(ttq.header());
    for (uint32_t l = 0u; l < TT_Q38_TOTAL_LAYERS; ++l) {
        if (!q38_moe_ek_valid(md.layer_experts[l], md.top_k)) {
            throw std::runtime_error("load_unified_model: layer " + std::to_string(l) + ": " +
                                     std::to_string(md.layer_experts[l]) + " routed experts and top-k " +
                                     std::to_string(md.top_k) +
                                     " (need a multiple of 64 in 64..512 experts and top-k in 1..10)");
        }
    }
    for (uint32_t l = 1u; l < cfg.max_layers && l < TT_Q38_LAYERS; ++l) {
        if (md.layer_experts[l] != e0) {
            throw std::runtime_error("load_unified_model: backbone layer " + std::to_string(l) + " has " +
                                     std::to_string(md.layer_experts[l]) + " routed experts, layer 0 has " +
                                     std::to_string(e0) + " (one count for every backbone layer)");
        }
    }

    // Expert slot tables & Q-L B2 budgeted host-RAM expert tier (backbone 0..max_layers-1 budgeted; MTP L48 resident).
    md.slot_opts = cfg.expert_slots;
    md.host_tier_opts = cfg.host_tier;
    const uint32_t h_blks = 160u / uint32_t(nc), h_bpc = (h_blks + 7u) / 8u;
    const uint32_t dn_k = uint32_t(nc) * TT_Q38_MOE_INTER_CHIP, dn_sb = u_align64(dn_k * 9u);
    md.host_lay = q38slots::HostExpertLayout{h_bpc, dn_sb};
    const uint64_t host_layer_bytes = md.host_lay.layer_bytes(md.backbone_experts);

    const q38slots::BudgetedPlan bp = q38slots::build_budgeted_plan(
        md.host_tier_opts, md.slot_opts, TT_Q38_TOTAL_LAYERS, cfg.max_layers, md.layer_experts);
    md.resident_slots = bp.resident_slots;
    md.backbone_spares = bp.spares;
    md.slots.init_per_layer(md.layer_experts, bp.n_slots);
    for (uint32_t l = 0u; l < TT_Q38_TOTAL_LAYERS; ++l) {
        md.slots.set_layer(l, bp.layers[l].table);
    }
    for (size_t c = 0u; c < 4u; ++c) rt.set_host_arena_iova(c, 0u);

    if ((bp.host_tier || md.host_tier_opts.p2p_pull_stress) && !rt.is_silicon()) {
        throw std::runtime_error("load_unified_model: pinned host expert tier / P2P pull stress requires silicon");
    }

    if (bp.host_tier) {
        const size_t arena_bytes = size_t(uint64_t(cfg.max_layers) * host_layer_bytes);
        constexpr size_t kAlign2M = 2ull << 20;
        const size_t mapped_bytes = (arena_bytes + kAlign2M - 1u) & ~(kAlign2M - 1u);
        md.host_arenas.resize(nc);
        try {
            for (size_t c = 0u; c < nc; ++c) {
                md.host_arenas[c] = rt.session().alloc_host_arena(c, arena_bytes, (nc - c) * mapped_bytes);
            }
        } catch (...) {
            rt.session().unpin_host_ro(md.host_arenas);
            throw;
        }
        md.host_arena_bytes_total = uint64_t(nc) * uint64_t(md.host_arenas[0].mapped_bytes);
    }

    auto moe_slots = [&](uint32_t l) {
        UniMoeSlots u{};
        u.layer = l;
        u.n_experts = md.layer_experts[l];
        u.n_slots = bp.n_slots[l];
        u.placement = bp.layers[l].placement.data();
        u.table = bp.layers[l].table.data();
        u.host_lay = md.host_lay;
        if (bp.host_tier && l < cfg.max_layers) {
            for (size_t c = 0u; c < nc; ++c) {
                u.host_arena_layer[c] = md.host_arenas[c].va + uint64_t(l) * host_layer_bytes;
            }
        }
        return u;
    };
    auto moe_verified = [&](const UniMoeSlots &u) {
        md.slot_verify_checked += u.verify_checked;
        md.slot_verify_bad += u.verify_bad;
        if (u.verify_bad != 0u && md.slot_opts.mode != q38slots::SlotMode::table_only)
            throw std::runtime_error("expert slots: layer " + std::to_string(u.layer) + ": " + std::to_string(u.verify_bad) +
                                     " of " + std::to_string(u.verify_checked) +
                                     " read-backs did not find the expert in the slot its table names");
    };

    // 1. Shared Global: embeddings, RoPE, LM head, ShardedStripMask, top32, handoff_hres[max_users], term_gr!
    md.bm_gd.max_seq_len = md.pf_gd.max_seq_len = md.dec_gd.max_seq_len = cfg.max_seq_len;
    md.bm_gd.max_batch = cfg.max_users;
    if (rt.bm_num_leads() < 8u) {
        md.bm_gd.ttsim_hres_addr = rt.alloc_dram_all_ch(TT_BM_MAX_GROUPS * 2u * 40960u);
        md.bm_gd.ttsim_norm_addr = rt.alloc_dram_all_ch(TT_BM_MAX_GROUPS * 2u * 20480u);
    }
    const auto *emb = (const uint8_t *)ttq.data(ttq.require("model.language_model.embed_tokens.weight"));
    constexpr uint32_t kRowB = TT_Q38_DIM * 2u, kRowsCh = TT_Q38_VOCAB / 8u;
    const uint32_t emb_a = rt.alloc_dram_all_ch(kRowsCh * kRowB);
    std::vector<uint8_t> ebuf(size_t(kRowsCh) * kRowB);
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        for (uint32_t i = 0u; i < kRowsCh; ++i)
            std::memcpy(ebuf.data() + size_t(i) * kRowB, emb + size_t(i * 8u + ch) * kRowB, kRowB);
        for (size_t c = 0; c < nc; ++c) rt.session().write_dram(c, ch, emb_a, ebuf.data(), ebuf.size());
    }
    md.bm_gd.embed_dram_addr = md.pf_gd.embed_dram_addr = md.dec_gd.embed_dram_addr = emb_a;

    std::vector<float> rope(size_t(cfg.max_seq_len) * 64u, 0.0f);
    for (uint32_t p = 0u; p < cfg.max_seq_len; ++p)
        for (uint32_t i = 0u; i < 32u; ++i) {
            const double ang = double(p) / std::pow(1e7, double(2u * i) / 64.0);
            rope[size_t(p) * 64u + i] = float(std::cos(ang));
            rope[size_t(p) * 64u + 32u + i] = float(std::sin(ang));
        }
    const uint32_t rope_a = rt.alloc_dram_ch0(uint32_t(rope.size() * 4u));
    for (size_t c = 0; c < nc; ++c) rt.session().write_dram(c, 0u, rope_a, rope.data(), rope.size() * 4u);
    md.bm_gd.rope_addr = md.pf_gd.rope_addr = md.dec_gd.rope_addr = rope_a;

    constexpr uint32_t kSb = TT_Q38_DIM * 17u, kSb4 = TT_Q38_DIM * 9u;
    const uint32_t spc = (TT_Q38_VOCAB / uint32_t(nc)) / 16u, hpc = (spc + 7u) / 8u;
    const uint32_t head_a = rt.alloc_dram_all_ch(hpc * kSb);
    const auto *hb = (const uint8_t *)ttq.data(ttq.require("lm_head.weight"));
    std::vector<uint8_t> hbuf(hpc * kSb, 0u);
    for (size_t c = 0; c < nc; ++c)
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(hbuf.begin(), hbuf.end(), 0u);
            for (uint32_t s = ch; s < spc; s += 8u)
                std::memcpy(hbuf.data() + size_t(s >> 3) * kSb, hb + (c * spc + s) * kSb, kSb);
            rt.session().write_dram(c, ch, head_a, hbuf.data(), hbuf.size());
        }
    md.bm_gd.lm_head_addr = md.pf_gd.lm_head_addr = md.dec_gd.lm_head_addr = head_a;
    md.bm_gd.lm_head_draft_bfp8_addr = 0u;
    md.bm_gd.lm_head_draft_addr = 0u;
    if (nc == 4u && spc == 3880u) {
        constexpr uint32_t kHotLow = TT_BM_DRAFT_HOT_LOW, kHot = TT_BM_DRAFT_HOT, kCold = TT_BM_DRAFT_COLD;
        constexpr uint32_t kHotPc = (kHot + 7u) / 8u, kColdPc = (kCold + 7u) / 8u;
        md.bm_gd.lm_head_draft_bfp8_addr = rt.alloc_dram_all_ch(kHotPc * kSb);
        md.bm_gd.lm_head_draft_addr = rt.alloc_dram_all_ch(kColdPc * kSb4);
        std::vector<uint8_t> cold4;
        q38dec_wt::requant_bfp8_to_bfp4(hb + size_t(kHotLow * 4u) * kSb, kCold * 4u, TT_Q38_DIM, cold4);
        std::vector<uint8_t> hb8(kHotPc * kSb, 0u), cb4(kColdPc * kSb4, 0u);
        for (size_t c = 0; c < 4u; ++c)
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                std::fill(hb8.begin(), hb8.end(), 0u);
                for (uint32_t s = ch; s < kHot; s += 8u) {
                    const uint32_t gs = ((s < kHotLow) ? s : (s + kCold)) * 4u + uint32_t(c);
                    std::memcpy(hb8.data() + size_t(s >> 3) * kSb, hb + size_t(gs) * kSb, kSb);
                }
                rt.session().write_dram(c, ch, md.bm_gd.lm_head_draft_bfp8_addr, hb8.data(), hb8.size());
                std::fill(cb4.begin(), cb4.end(), 0u);
                for (uint32_t s = ch; s < kCold; s += 8u) {
                    const uint32_t loc = s * 4u + uint32_t(c);
                    std::memcpy(cb4.data() + size_t(s >> 3) * kSb4, cold4.data() + size_t(loc) * kSb4, kSb4);
                }
                rt.session().write_dram(c, ch, md.bm_gd.lm_head_draft_addr, cb4.data(), cb4.size());
            }
    }
    md.bm_gd.lm_head_strips = md.pf_gd.lm_head_strips = md.dec_gd.lm_head_strips = spc;

    const uint32_t mask_ch_b = (((spc + 7u) / 8u + 31u) & ~31u) * 2u;
    md.bm_gd.gen_mask_dram_addr = md.dec_gd.gen_mask_dram_addr = rt.alloc_dram_all_ch(cfg.max_users * mask_ch_b);
    md.bm_gd.ctx_mask_dram_addr = md.dec_gd.ctx_mask_dram_addr = rt.alloc_dram_all_ch(cfg.max_users * mask_ch_b);
    md.bm_gd.grammar_mask_dram_addr = md.dec_gd.grammar_mask_dram_addr = rt.alloc_dram_all_ch(TT_BM_MAX_ROWS * mask_ch_b);
    md.bm_gd.top32_dram_addr = rt.alloc_dram_ch0(16384u);
    std::vector<uint8_t> zm(size_t(TT_BM_MAX_ROWS) * mask_ch_b, 0u);
    for (size_t c = 0; c < nc; ++c)
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            rt.session().write_dram(c, ch, md.bm_gd.gen_mask_dram_addr, zm.data(), size_t(cfg.max_users) * mask_ch_b);
            rt.session().write_dram(c, ch, md.bm_gd.ctx_mask_dram_addr, zm.data(), size_t(cfg.max_users) * mask_ch_b);
            rt.session().write_dram(c, ch, md.bm_gd.grammar_mask_dram_addr, zm.data(), zm.size());
        }

    md.pool.handoff_hres_base = rt.alloc_dram_all_ch(cfg.max_users * 10240u);
    md.pf_gd.handoff_hres_addr = md.pool.handoff_hres_base;
    upload_uni_gr(rt, ttq, "model.language_model.hyper_connection_mixer.", false, true, false, md.bm_gd.term_gr,
                  md.pf_gd.term_gr);

    // 2. Shared PLE (Layer 1)
    if (cfg.max_layers > TT_Q38_PLE_LAYER) {
        const std::string pp = "model.language_model.layers.1.ple.";
        const auto *nk = (const uint16_t *)ttq.data(ttq.require(pp + "norm_key.weight"));
        const auto *nq = (const uint16_t *)ttq.data(ttq.require(pp + "norm_query.weight"));
        const auto *ncv = (const uint16_t *)ttq.data(ttq.require(pp + "norm_conv.weight"));
        const auto *cw = (const uint16_t *)ttq.data(ttq.require(pp + "conv1d.weight"));
        const auto *kp = (const uint8_t *)ttq.data(ttq.require(pp + "key_proj.weight"));
        const auto *vp = (const uint8_t *)ttq.data(ttq.require(pp + "value_proj.weight"));
        md.bm_ple.enabled = md.pf_ple.enabled = md.dec_ple.enabled = 1u;
        md.bm_ple.norm_key_addr = md.pf_ple.norm_key_addr = md.dec_ple.norm_key_addr = rt.alloc_dram_all_ch(5120u);
        md.bm_ple.norm_query_addr = md.pf_ple.norm_query_addr = md.dec_ple.norm_query_addr = rt.alloc_dram_all_ch(5120u);
        md.bm_ple.norm_conv_addr = md.pf_ple.norm_conv_addr = md.dec_ple.norm_conv_addr = rt.alloc_dram_all_ch(5120u);
        md.bm_ple.conv_w_addr = md.pf_ple.conv_w_addr = md.dec_ple.conv_w_addr = rt.alloc_dram_all_ch(20480u);
        md.bm_ple.conv_hist_addr = md.pf_ple.conv_hist_addr = md.dec_ple.conv_hist_addr =
            rt.alloc_dram_all_ch(cfg.max_users * 46080u);
        if (alloc_ckpt) md.bm_ple.ple_ckpt_addr = rt.alloc_dram_all_ch(cfg.max_users * 4u * 46080u);
        std::vector<uint8_t> zh(cfg.max_users * 46080u, 0u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            std::vector<uint16_t> cwt(4u * TT_Q38_DIM);
            for (uint32_t i = 0u; i < TT_Q38_DIM; ++i)
                for (uint32_t tp = 0u; tp < 4u; ++tp) cwt[tp * TT_Q38_DIM + i] = cw[(s * TT_Q38_DIM + i) * 4u + tp];
            for (size_t c = 0; c < nc; ++c) {
                rt.session().write_dram(c, s, md.bm_ple.norm_key_addr, nk + s * TT_Q38_DIM, 5120u);
                rt.session().write_dram(c, s, md.bm_ple.norm_query_addr, nq + s * TT_Q38_DIM, 5120u);
                rt.session().write_dram(c, s, md.bm_ple.norm_conv_addr, ncv + s * TT_Q38_DIM, 5120u);
                rt.session().write_dram(c, s, md.bm_ple.conv_w_addr, cwt.data(), 20480u);
                rt.session().write_dram(c, s, md.bm_ple.conv_hist_addr, zh.data(), zh.size());
            }
        }
        const uint32_t ks = 640u / uint32_t(nc), vs = 160u / uint32_t(nc);
        const uint32_t kpc = (ks + 7u) / 8u, vpc = (vs + 7u) / 8u;
        md.bm_ple.key_proj_addr = md.dec_ple.key_proj_addr = rt.alloc_dram_all_ch(kpc * kSb);
        md.bm_ple.val_proj_addr = md.dec_ple.val_proj_addr = rt.alloc_dram_all_ch(vpc * kSb);
        std::vector<uint8_t> kb(kpc * kSb, 0u), vb(vpc * kSb, 0u);
        for (size_t c = 0; c < nc; ++c)
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                std::fill(kb.begin(), kb.end(), 0u);
                for (uint32_t s = ch; s < ks; s += 8u)
                    std::memcpy(kb.data() + size_t(s >> 3) * kSb, kp + (c * ks + s) * kSb, kSb);
                rt.session().write_dram(c, ch, md.bm_ple.key_proj_addr, kb.data(), kb.size());
                std::fill(vb.begin(), vb.end(), 0u);
                for (uint32_t s = ch; s < vs; s += 8u)
                    std::memcpy(vb.data() + size_t(s >> 3) * kSb, vp + (c * vs + s) * kSb, kSb);
                rt.session().write_dram(c, ch, md.bm_ple.val_proj_addr, vb.data(), vb.size());
            }
        std::vector<const uint8_t *> ksp(640u), vsp(160u);
        for (uint32_t s = 0u; s < 640u; ++s) ksp[s] = kp + size_t(s) * kSb;
        for (uint32_t s = 0u; s < 160u; ++s) vsp[s] = vp + size_t(s) * kSb;
        md.pf_ple.key_mm_addr = upload_mm64_rep_uni(rt, ksp, TT_Q38_DIM, 16u, TT_MM_FMT_BFP8);
        md.pf_ple.val_mm_addr = upload_mm64_rep_uni(rt, vsp, TT_Q38_DIM, 16u, TT_MM_FMT_BFP8);
    }

    // 3. 48 Backbone Layers (SINGLE COPY across Track 1, Track 2/4, and Track 3!)
    uint32_t gi = 0u, qi = 0u;
    for (uint32_t l = 0u; l < cfg.max_layers; ++l) {
        if (g_load_abort.load(std::memory_order_relaxed)) throw LoadAborted();
        const std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
        BmLayerDesc &bl = md.bm_layers[l];
        PfLayerDesc &pl = md.pf_layers[l];
        bl.is_qsa = pl.is_qsa = ((l % 4u) == 3u) ? 1u : 0u;
        bl.sub_idx = pl.sub_idx = bl.is_qsa ? (qi++) : (gi++);
        upload_uni_gr(rt, ttq, pfx + "attn_hyper_connection.", true, true, use_fused_gr, bl.attn_gr, pl.attn_gr);
        upload_uni_gr(rt, ttq, pfx + "mlp_hyper_connection.", true, true, use_fused_gr, bl.mlp_gr, pl.mlp_gr);
        upload_uni_gdn_qsa_layer(rt, ttq, pfx, bl.is_qsa != 0u, cfg.max_seq_len, cfg.max_users, cfg.kv_bfp4, alloc_ckpt,
                                 true, bl, pl);
        pl.state_slot_stride = bl.state_slot_stride;
        pl.aux_slot_stride = bl.aux_slot_stride;
        UniMoeSlots us = moe_slots(l);
        if (bp.host_tier && l + 1u < cfg.max_layers) {
            const std::string npfx = "model.language_model.layers." + std::to_string(l + 1u) + ".";
            if (const TtqRecord *r1 = ttq.find(npfx + "mlp.experts.gate_up_proj")) ttq.willneed_record(*r1);
            if (const TtqRecord *r2 = ttq.find(npfx + "mlp.experts.down_proj")) ttq.willneed_record(*r2);
        }
        upload_uni_moe(rt, ttq, pfx, cfg.router_wfmt, cfg.sh_wfmt, true, bl, pl, us);
        moe_verified(us);
    }
    if (bp.host_tier) {
        ttq.drop_cache();
    }

    // 4. Layer 48 MTP (shared single copy between Track 2/4 draft AND Track 3 MTP prefill!)
    if (load_mtp) {
        upload_uni_gr(rt, ttq, "mtp.hyper_connection_mixer.", false, false, false, md.bm_gd.mtp_term_gr,
                      md.pf_gd.mtp_term_gr);
        md.bm_gd.mtp_pre_norm_emb = md.pf_gd.mtp_pre_norm_emb = rt.alloc_dram_ch0(5120u);
        md.bm_gd.mtp_pre_norm_hid = md.pf_gd.mtp_pre_norm_hid = rt.alloc_dram_all_ch(5120u);
        const auto *pne = (const uint16_t *)ttq.data(ttq.require("mtp.pre_fc_norm_embedding.weight"));
        const auto *pnh = (const uint16_t *)ttq.data(ttq.require("mtp.pre_fc_norm_hidden.weight"));
        for (size_t c = 0; c < nc; ++c) {
            rt.session().write_dram(c, 0u, md.bm_gd.mtp_pre_norm_emb, pne, 5120u);
            for (uint32_t s = 0u; s < 4u; ++s)
                rt.session().write_dram(c, s, md.bm_gd.mtp_pre_norm_hid, pnh + s * TT_Q38_DIM, 5120u);
        }
        auto up_sh2560 = [&](const uint8_t *mat, uint32_t &bm_a, uint32_t &pf_a) {
            const uint32_t blks = 160u / uint32_t(nc), bpc = (blks + 7u) / 8u;
            bm_a = rt.alloc_dram_all_ch(bpc * kSb);
            std::vector<uint8_t> buf(bpc * kSb, 0u);
            for (size_t c = 0; c < nc; ++c)
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    std::fill(buf.begin(), buf.end(), 0u);
                    for (uint32_t b = ch; b < blks; b += 8u)
                        std::memcpy(buf.data() + size_t(b >> 3) * kSb, mat + size_t(c * blks + b) * kSb, kSb);
                    rt.session().write_dram(c, ch, bm_a, buf.data(), buf.size());
                }
            std::vector<const uint8_t *> ps(160u);
            for (uint32_t s = 0u; s < 160u; ++s) ps[s] = mat + size_t(s) * kSb;
            pf_a = upload_mm64_rep_uni(rt, ps, TT_Q38_DIM, 16u, TT_MM_FMT_BFP8);
        };
        up_sh2560((const uint8_t *)ttq.data(ttq.require("mtp.fc_embedding.weight")), md.bm_gd.mtp_fc_emb_addr,
                  md.pf_gd.mtp_fc_emb_mm);
        up_sh2560((const uint8_t *)ttq.data(ttq.require("mtp.fc_hidden.weight")), md.bm_gd.mtp_fc_hid_addr,
                  md.pf_gd.mtp_fc_hid_mm);
        BmLayerDesc &ml = md.bm_layers[48];
        PfLayerDesc &pml = md.pf_layers[48];
        ml.is_qsa = pml.is_qsa = 1u;
        ml.sub_idx = pml.sub_idx = 12u;
        upload_uni_gr(rt, ttq, "mtp.layers.0.attn_hyper_connection.", true, true, use_fused_gr, ml.attn_gr, pml.attn_gr);
        upload_uni_gr(rt, ttq, "mtp.layers.0.mlp_hyper_connection.", true, false, false, ml.mlp_gr, pml.mlp_gr);
        upload_uni_gdn_qsa_layer(rt, ttq, "mtp.layers.0.", true, cfg.max_seq_len, cfg.max_users, cfg.kv_bfp4, true,
                                 true, ml, pml, true);
        pml.state_slot_stride = ml.state_slot_stride;
        pml.aux_slot_stride = ml.aux_slot_stride;
        UniMoeSlots us = moe_slots(48u);
        upload_uni_moe(rt, ttq, "mtp.layers.0.", cfg.router_wfmt, cfg.sh_wfmt, false, ml, pml, us);
        moe_verified(us);
    }

    // 4b. Pin populated host-RAM expert arenas (Q-L B2) + allocate Chip 0 route log / prefill histogram + upload slot tables.
    if (bp.host_tier) {
        double pin_ms_max = 0.0;
        long thp_min = -1;
        for (size_t c = 0u; c < nc; ++c) {
            rt.session().pin_host_arena_ro(md.host_arenas[c], false);
            rt.session().seal_host_ro(md.host_arenas[c]);
            rt.set_host_arena_iova(c, md.host_arenas[c].iova);
            if (rt.is_silicon() && md.host_arenas[c].iova == 0u) {
                throw std::runtime_error("load_unified_model: chip " + std::to_string(c) + " pinned host arena IOVA is 0");
            }
            pin_ms_max = std::max(pin_ms_max, md.host_arenas[c].pin_ms);
            thp_min = (c == 0u) ? md.host_arenas[c].thp_kib : std::min(thp_min, md.host_arenas[c].thp_kib);
        }
        md.route_log_dram_addr = rt.alloc_dram_ch0(TT_Q38_RLOG_TOTAL_BYTES);
        md.pf_hist_dram_addr = rt.alloc_dram_ch0(TT_Q38_PF_HIST_BYTES);
        std::vector<uint8_t> zrl(std::max<uint32_t>(TT_Q38_RLOG_TOTAL_BYTES, TT_Q38_PF_HIST_BYTES), 0u);
        rt.session().write_dram(0u, 0u, md.route_log_dram_addr, zrl.data(), TT_Q38_RLOG_TOTAL_BYTES);
        rt.session().write_dram(0u, 0u, md.pf_hist_dram_addr, zrl.data(), TT_Q38_PF_HIST_BYTES);
        std::printf("[serve] Host tier: budget=%u%% resident=%u+%u spares/L profile=%s adapt_every=%u adapt_swaps=%u "
                    "arena=%zu x %.2f GiB (%.2f GiB total, pin_max=%.1f ms, thp_min=%ld MiB)\n",
                    bp.budget_pct, bp.resident_slots, bp.spares, bp.used_profile ? "strp" : "none",
                    md.host_tier_opts.adapt_every, md.host_tier_opts.adapt_swaps, nc,
                    double(md.host_arenas[0].mapped_bytes) / double(1ull << 30),
                    double(md.host_arena_bytes_total) / double(1ull << 30), pin_ms_max,
                    thp_min >= 0 ? (thp_min >> 10) : -1L);
        std::fflush(stdout);
    } else if (md.host_tier_opts.p2p_pull_stress) {
        // B0 P2P+pull worst-case stress at budget=100%: pin 256 MiB/chip read-only so helper 55 saturates PCIe Gen4 x4.
        md.host_arenas = rt.session().pin_host_ro(256ull << 20);
        for (size_t c = 0u; c < nc; ++c) {
            rt.session().seal_host_ro(md.host_arenas[c]);
            rt.set_host_arena_iova(c, md.host_arenas[c].iova);
        }
        md.host_arena_bytes_total = uint64_t(nc) * uint64_t(md.host_arenas[0].mapped_bytes);
        std::printf("[serve] B0 P2P+pull stress arena pinned: %zu x 256 MiB (TT_BM_FLAG_P2P_PULL_STRESS active)\n", nc);
        std::fflush(stdout);
    }

    md.bm_gd.host_exp_stride = md.pf_gd.host_exp_stride = md.dec_gd.host_exp_stride = md.host_lay.exp_stride();
    md.bm_gd.route_log_dram_addr = md.dec_gd.route_log_dram_addr = md.route_log_dram_addr;
    md.pf_gd.pf_hist_dram_addr = md.pf_hist_dram_addr;

    md.moe_layer_addrs.resize(cfg.max_layers);
    for (uint32_t l = 0u; l < cfg.max_layers; ++l) {
        md.moe_layer_addrs[l] = {md.bm_layers[l].moe_gu_dram_addr, md.bm_layers[l].moe_gu_half_addr,
                                 md.bm_layers[l].moe_dn_dram_addr};
    }

    if (md.slot_opts.mode != q38slots::SlotMode::off) {
        md.slot_gen_stride = uint32_t(md.slots.gen_size_bytes());
        md.slot_tab_addr = rt.alloc_dram_ch0(2u * md.slot_gen_stride);
        md.slots.validate(0u);
        md.slots.validate(1u);
        write_slot_generation(rt, md, 0u);
        write_slot_generation(rt, md, 1u);
    }
    for (uint32_t l = 0u; l < TT_Q38_TOTAL_LAYERS; ++l) {
        BmLayerDesc &bl = md.bm_layers[l];
        PfLayerDesc &pl = md.pf_layers[l];
        bl.moe_slot_tab_addr = pl.moe_slot_tab_addr = md.slot_tab_addr ? (md.slot_tab_addr + l * TT_Q38_SLOT_ROW_BYTES) : 0u;
        bl.moe_slot_gen_stride = pl.moe_slot_gen_stride = md.slot_gen_stride;
        bl.moe_ek = pl.moe_ek = q38_pack_moe_ek(md.layer_experts[l], md.top_k);
        bl.moe_n_slots = pl.moe_n_slots = bp.n_slots[l];
        bl.host_layer_off64 = pl.host_layer_off64 =
            (bp.host_tier && l < cfg.max_layers) ? uint32_t((uint64_t(l) * host_layer_bytes) >> 6) : 0xFFFFFFFFu;
    }
    // Q-L B3: the CPU expert lane's rows, record and host buffer (backbone layers only; the MTP layer never uses the lane).
    md.lane_opts = cfg.cpu_lane;
    if (md.lane_opts.enabled) {
        constexpr uint32_t kRow = TT_BM_LANE_ROW_BYTES;
        md.lane_rows_addr = rt.alloc_dram_ch0(cfg.max_layers * 2u * kRow);
        std::vector<uint8_t> rows(size_t(cfg.max_layers) * 2u * kRow, 0u);
        uint8_t row[kRow];
        q38lane::make_lane_row(md.lane_opts.cpu_per_layer, md.lane_opts.force, row);
        for (uint32_t i = 0u; i < cfg.max_layers * 2u; ++i) std::memcpy(rows.data() + size_t(i) * kRow, row, kRow);
        for (size_t c = 0u; c < nc; ++c) rt.session().write_dram(c, 0u, md.lane_rows_addr, rows.data(), rows.size());
        md.lane_rec_dram_addr = rt.alloc_dram_ch0(TT_BM_LANE_REC_BYTES);
        std::vector<uint8_t> zr(TT_BM_LANE_REC_BYTES, 0u);
        rt.session().write_dram(0u, 0u, md.lane_rec_dram_addr, zr.data(), zr.size());
        md.bm_gd.lane_rec_dram_addr = md.lane_rec_dram_addr;
        if (!md.lane_opts.dram_record && rt.is_silicon()) {
            md.lane_host = rt.session().alloc_host_arena(0u, 2u << 20);
            rt.session().pin_host_arena_rw(md.lane_host);
            if (md.lane_host.iova == 0u) // the firmware takes IOVA 0 as "no host buffer" and would write the record to DRAM
                throw std::runtime_error("CPU lane: the device-writable pin returned IOVA 0");
            md.bm_gd.lane_rec_host_lo = uint32_t(md.lane_host.iova);
            md.bm_gd.lane_rec_host_hi = uint32_t(md.lane_host.iova >> 32);
        }
        for (uint32_t l = 0u; l < cfg.max_layers && l < TT_Q38_LAYERS; ++l)
            md.bm_layers[l].lane_pick_addr = md.lane_rows_addr + l * 2u * kRow;
        std::printf("[serve] CPU lane: %u CPU expert(s)/layer, %zu forced, record %s (%u B)\n",
                    md.lane_opts.cpu_per_layer, md.lane_opts.force.size(),
                    md.lane_host.pinned ? "in a pinned device-writable host buffer" : "in DRAM ch 0 (BAR reads)",
                    TT_BM_LANE_REC_BYTES);
        std::fflush(stdout);
    }
    rt.set_expert_gen(md.slots.active_gen());
    std::printf("[serve] Expert slots: layout=%s seed=%llu spares=%u slots/layer=%u(mtp=%u) table=%s | read-back: %u of %u sampled slots "
                "hold the expert their table names | experts=%u(mtp=%u) top_k=%u\n",
                q38slots::slot_mode_name(md.slot_opts.mode), (unsigned long long)md.slot_opts.seed, bp.spares,
                bp.n_slots[0], bp.n_slots[TT_Q38_TOTAL_LAYERS - 1u], md.slot_tab_addr ? "DRAM ch0" : "none",
                md.slot_verify_checked - md.slot_verify_bad, md.slot_verify_checked, md.backbone_experts,
                md.layer_experts[TT_Q38_TOTAL_LAYERS - 1u], md.top_k);
    std::fflush(stdout);

    md.budget.weights_and_slots_mb = rt.dram_used_mb();

    // 5. Track 3 Reusable Prefill Scratch Arena
    const uint32_t mb_before_sc = rt.dram_used_mb();
    const uint32_t m_b = cfg.chunk_size >> 6, t_loc = cfg.chunk_size / uint32_t(nc), sm = t_loc >> 6;
    const uint32_t cs = (sm + 7u) >> 3, mpc = (m_b + 7u) >> 3;
    auto &sc = md.pf_sc;
    sc.tokens_dram_addr = rt.alloc_dram_ch0((cfg.chunk_size + 16u) * 4u);
    sc.ple_emb_addr = rt.alloc_dram_all_ch(cs * 40u * 8192u);
    sc.ple_emb_addr_alt = rt.alloc_dram_all_ch(cs * 40u * 8192u);
    sc.hres_addr = rt.alloc_dram_all_ch(cs * 160u * 8192u);
    sc.norm_res_addr = rt.alloc_dram_all_ch(cs * 160u * 8192u);
    sc.gr_ctrl_addr = rt.alloc_dram_all_ch(std::max(0x180000u, cs * 40u * 8192u));
    sc.gr_up_addr = rt.alloc_dram_all_ch(cs * 160u * 8192u);
    sc.x_act_addr = rt.alloc_dram_all_ch(uint32_t(nc) * cs * 40u * 8192u);
    sc.x_tok_addr = rt.alloc_dram_all_ch(((cfg.chunk_size + 7u) >> 3) * 5120u);
    sc.proj_out_addr = rt.alloc_dram_all_ch(mpc * 66u * 8192u);
    sc.sub_in_addr = rt.alloc_dram_all_ch(mpc * 24u * 8192u);
    sc.rs_src_addr = rt.alloc_dram_all_ch(uint32_t(nc) * cs * 40u * 8192u);
    sc.rs_dst_addr = rt.alloc_dram_all_ch(std::max(uint32_t(nc) * cs * 40u * 8192u,
                                                   uint32_t(nc) * mpc * (40u / uint32_t(nc)) * 8192u));
    sc.aux_work_bytes = (nc == 1u && cfg.chunk_size > 2048u) ? (38u * 1024u * 1024u) : (24u * 1024u * 1024u);
    sc.aux_work_addr = rt.alloc_dram_all_ch(sc.aux_work_bytes);
    md.budget.pf_scratch_mb = rt.dram_used_mb() - mb_before_sc;

    // 6. Mirror Track 1 DecLayerDesc / DecGlobalDesc (ZERO extra DRAM — shares Track 2 slot 0 + single-copy weights!)
    auto to_dec_gr = [](const BmGrDesc &g) -> DecGrDesc {
        return DecGrDesc{g.hc_norm_addr, g.down_dram_addr, g.down_strips, g.up_dram_addr};
    };
    md.dec_gd.term_gr = to_dec_gr(md.bm_gd.term_gr);
    for (uint32_t l = 0u; l < cfg.max_layers; ++l) {
        const BmLayerDesc &bl = md.bm_layers[l];
        DecLayerDesc &dl = md.dec_layers[l];
        dl.is_qsa = bl.is_qsa;
        dl.sub_idx = bl.sub_idx;
        dl.attn_gr = to_dec_gr(bl.attn_gr);
        dl.mlp_gr = to_dec_gr(bl.mlp_gr);
        dl.proj_dram_addr = bl.proj_dram_addr;
        dl.proj_strips = bl.proj_strips;
        dl.out_dram_addr = bl.out_dram_addr;
        dl.param0_addr = bl.param0_addr;
        dl.gdn_conv_w_addr = bl.gdn_conv_w_addr;
        dl.state_addr = bl.state_addr;
        dl.aux_state_addr = bl.aux_state_addr;
        dl.idx_k_addr = bl.idx_k_addr;
        dl.router_dram_addr = bl.router_dram_addr;
        dl.router_wfmt = bl.router_wfmt;
        dl.router_half_bytes = bl.router_half_bytes;
        dl.sh_gu_dram_addr = bl.sh_gu_dram_addr;
        dl.sh_gu_wfmt = bl.sh_gu_wfmt;
        dl.sh_gu_strip_bytes = bl.sh_gu_strip_bytes;
        dl.sh_dn_dram_addr = bl.sh_dn_dram_addr;
        dl.sh_dn_wfmt = bl.sh_dn_wfmt;
        dl.sh_dn_strip_bytes = bl.sh_dn_strip_bytes;
        dl.moe_gu_dram_addr = bl.moe_gu_dram_addr;
        dl.moe_dn_dram_addr = bl.moe_dn_dram_addr;
        dl.moe_gu_half_addr = bl.moe_gu_half_addr;
        dl.out_is_2seg = (nc == 4u) ? 1u : 0u;
        dl.moe_slot_tab_addr = bl.moe_slot_tab_addr;
        dl.moe_slot_gen_stride = bl.moe_slot_gen_stride;
        dl.moe_ek = bl.moe_ek;
        dl.moe_n_slots = bl.moe_n_slots;
        dl.host_layer_off64 = bl.host_layer_off64;
    }

    // 7. Auto-sized CoW Paged Prefix Cache Pool strictly under 31.0 GiB/chip!
    allocate_prefix_cache_pool(rt, cfg, md);
    md.budget.total_mb = rt.dram_used_mb();

    rt.write_dec_descriptors(md.dec_layers.data(), md.dec_gd, md.dec_ple);
    rt.write_bm_descriptors(md.bm_layers.data(), md.bm_gd, md.bm_ple);
    md.bound_pf_slot = 0xFFFFFFFFu;
    bind_pf_slot(rt, md, 0u);
}

} // namespace q38uni
