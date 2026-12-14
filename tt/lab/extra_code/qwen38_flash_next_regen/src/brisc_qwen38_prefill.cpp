// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dedicated Track 3 Single-Copy TP4 Prefill Firmware (`_out/brisc_qwen38_prefill.inc`):
// Co-resident 3-TRISC 2D-multicast `trisc_mm` (TT_MM_Q27_LAYOUT @ 0x170000..0x17E000),
// 8-channel striped ERISC1 `DRAM8-RS`/`DRAM8-AG`, and 120-worker grouped MoE!
#include "qwen38_pf_mtp.h"
#include "qwen38_switch_fw.h"

extern "C" void *memset(void *dst, int v, size_t n) {
    auto *p = (uint8_t *)dst;
    const uint8_t b = uint8_t(v);
    for (size_t i = 0u; i < n; ++i) {
        p[i] = b;
    }
    return dst;
}

extern "C" void *memcpy(void *dst, const void *src, size_t n) {
    auto *d = (uint8_t *)dst;
    const auto *s = (const uint8_t *)src;
    for (size_t i = 0u; i < n; ++i) {
        d[i] = s[i];
    }
    return dst;
}

namespace q38pf {

static constexpr uint32_t kLayersBytes = kPfLayersBytes;
static constexpr uint32_t kGlobalOff = kPfGlobalOff;
static constexpr uint32_t kPleOff = kPfPleOff;
static constexpr uint32_t kScratchOff = kPfScratchOff;
static_assert(kScratchOff + sizeof(PfScratchDesc) <= 0xC000u);

static inline void pf_load_descriptors() {
    if (g_cfg.is_root) {
        if (g_cfg.layers_dram_addr != 0u) {
            noc_read_sync(g_cfg.dram_noc0[0], g_cfg.layers_dram_addr, TT_PF_L1_LAYERS_ADDR,
                          (kLayersBytes + 63u) & ~63u);
        }
        if (g_cfg.global_dram_addr != 0u) {
            noc_read_sync(g_cfg.dram_noc0[0], g_cfg.global_dram_addr, TT_PF_L1_LAYERS_ADDR + kGlobalOff,
                          (sizeof(PfGlobalDesc) + 63u) & ~63u);
        }
        if (g_cfg.ple_dram_addr != 0u) {
            noc_read_sync(g_cfg.dram_noc0[0], g_cfg.ple_dram_addr, TT_PF_L1_LAYERS_ADDR + kPleOff,
                          (sizeof(PfPleDesc) + 63u) & ~63u);
        }
        if (g_cfg.scratch_dram_addr != 0u) {
            noc_read_sync(g_cfg.dram_noc0[0], g_cfg.scratch_dram_addr, TT_PF_L1_LAYERS_ADDR + kScratchOff,
                          (sizeof(PfScratchDesc) + 63u) & ~63u);
        }
        mcast_all(TT_PF_L1_LAYERS_ADDR, TT_PF_L1_LAYERS_ADDR, (kScratchOff + sizeof(PfScratchDesc) + 63u) & ~63u);
    }
    pf_sync_chip();
}

// Step 1 Micro-Gate A: Co-resident 3-TRISC `trisc_mm` benchmark & verifier (BF16/BFP8/BFP4, row_striped/RS, a_bfp8/o_bfp8).
// arg0=m_blocks, arg1=k_faces, arg2=n_blocks, arg3=(step_faces | (w_format<<8) | (phases<<16) | (out_mode<<24)),
// arg4=a_dram, arg5=w_dram, arg6=o_dram, arg7=iters.
[[gnu::noinline, gnu::optimize("Os")]] static void run_bench_mm(const PfCmd &cmd, volatile PfStatus &st) {
    const uint32_t m_blocks = cmd.arg0;
    const uint32_t k_faces = cmd.arg1;
    const uint32_t n_blocks = cmd.arg2;
    const uint32_t step_faces = cmd.arg3 & 0xFFu;
    const uint32_t w_format = (cmd.arg3 >> 8) & 0xFFu;
    const uint32_t phases = (cmd.arg3 >> 16) & 0xFFu;
    const uint32_t out_mode = (cmd.arg3 >> 24) & 0xFFu;
    const uint32_t iters = cmd.arg7 ? cmd.arg7 : 1u;

    pf_sync_chip();
    const uint32_t t0 = wall_clock_lo();
    for (uint32_t it = 0u; it < iters; ++it) {
        pf_run_trisc_mm(m_blocks, k_faces, n_blocks, step_faces, w_format, phases, cmd.arg4, cmd.arg5, cmd.arg6,
                        out_mode, true, g_brisc_tensix_dirty);
        g_brisc_tensix_dirty = false;
    }
    const uint32_t elapsed = wall_clock_lo() - t0;
    if (g_cfg.is_root) {
        st.total_cycles = elapsed;
    }
}

// Step 1 Micro-Gate B: 8-channel striped ERISC1 `DRAM8-RS` / `DRAM8-AG` benchmark & verifier.
// arg0=src_addr, arg1=dst_base, arg2=ch_shard, arg3=is_rs(0/1), arg4=iters.
[[gnu::noinline, gnu::optimize("Os")]] static void run_bench_rs(const PfCmd &cmd, volatile PfStatus &st) {
    const uint32_t src_addr = cmd.arg0;
    const uint32_t dst_base = cmd.arg1;
    const uint32_t ch_shard = cmd.arg2;
    const bool is_rs = (cmd.arg3 != 0u);
    const uint32_t iters = cmd.arg4 ? cmd.arg4 : 1u;

    pf_sync_chip();
    const uint32_t t0 = wall_clock_lo();
    for (uint32_t it = 0u; it < iters; ++it) {
        pf_eth_dram8_sync(src_addr, dst_base, ch_shard, is_rs);
    }
    const uint32_t elapsed = wall_clock_lo() - t0;
    if (g_cfg.is_root) {
        st.total_cycles = elapsed;
    }
}

// Step 1 Micro-Gate C: Single-layer 120-worker Grouped MoE (router + parallel hist/LPT + 4-wave gate_up/AG + down_proj).
[[gnu::noinline, gnu::optimize("Os")]] static void run_bench_moe(const PfCmd &cmd, volatile PfStatus &st) {
    const auto &ld = ((const PfLayerDesc *)TT_PF_L1_LAYERS_ADDR)[cmd.layer_start];
    const auto &sc = *(const PfScratchDesc *)(TT_PF_L1_LAYERS_ADDR + kScratchOff);
    const uint32_t seq_len = cmd.seq_len;
    const uint32_t valid_len = cmd.valid_len;
    const uint32_t m_blocks = seq_len >> 6;

    pf_sync_chip();
    const uint32_t t_all = wall_clock_lo();
    // arg0 bit 0: the serving MoE layer itself (router, shared expert, routed experts scattered by (tok, k), combine and the
    // 4-chip reduce-scatter into sc.rs_dst_addr), for pf-check's moe-full case; bit 1 = BFP8 x_act, bit 2 = FP8 SwiGLU.
    if ((cmd.arg0 & 1u) != 0u) {
        pf_run_moe_full_layer(ld, sc, seq_len, valid_len, (cmd.arg0 & 2u) != 0u, (cmd.arg0 & 4u) != 0u);
        if (g_cfg.is_root) st.total_cycles = wall_clock_lo() - t_all;
        return;
    }

    // 1. Batched Router + Shared Gate via 3-TRISC `trisc_mm` (`[T, 2560] x [2560, E + 64]` -> row_striped BF16)!
    const uint32_t tr0 = wall_clock_lo();
    const uint32_t rtr_sf = (ld.router_wfmt == TT_MM_FMT_BF16) ? 8u : 16u;
    const uint32_t rtr_ph = (ld.router_wfmt == TT_MM_FMT_BF16) ? 2u : 1u;
    const bool shard_rtr = (g_cfg.num_chips == 4u) && (m_blocks >= 32u) && ((m_blocks & 31u) == 0u) && (valid_len == seq_len);
    const uint32_t rtr_mb = shard_rtr ? (m_blocks >> 2) : m_blocks;
    const uint32_t rtr_a = shard_rtr ? (sc.x_act_addr + g_cfg.chip_idx * ((rtr_mb >> 3) * 40u * 8192u)) : sc.x_act_addr;
    const uint32_t rtr_n_blocks = (q38_moe_n_experts(ld.moe_ek) >> 6) + 1u; // E/64 expert blocks + the shared-gate block
    pf_run_trisc_mm(rtr_mb, TT_Q38_DIM / 16u, rtr_n_blocks, rtr_sf, ld.router_wfmt, rtr_ph, rtr_a, ld.router_mm_addr,
                    sc.aux_work_addr + kMoeRtrOutOff, 1u, true, g_brisc_tensix_dirty);
    g_brisc_tensix_dirty = false;
    const uint32_t tr_mm = wall_clock_lo();
    // 2. Parallel X_act -> X_tok + Parallel Top-10 + Parallel Histogram + LPT + Route Scatter!
    pf_xact_to_xtok(seq_len, valid_len, sc.x_act_addr, sc.x_tok_addr);
    const uint32_t tr_xt = wall_clock_lo();
    pf_moe_route_and_group(seq_len, valid_len, sc.aux_work_addr,
                           q38_slot_row_addr(ld.moe_slot_tab_addr, ld.moe_slot_gen_stride, g_expert_gen), ld.moe_ek);
    const uint32_t tr1 = wall_clock_lo();

    g_moe_diag = {};
    uint32_t c_gu = 0u, c_dn = 0u;
    pf_run_moe_routed_4wave(ld, seq_len, valid_len, sc.x_tok_addr, sc.aux_work_addr, c_gu, c_dn);

    const uint32_t elapsed = wall_clock_lo() - t_all;
    if (g_cfg.is_root) {
        st.total_cycles = elapsed;
        st.stage_cycles[0] = tr_mm - tr0;
        st.stage_cycles[1] = tr_xt - tr_mm;
        st.stage_cycles[2] = tr1 - tr_xt;
        st.stage_cycles[3] = g_moe_diag.c_ext;
        st.stage_cycles[4] = g_moe_diag.c_gath;
        st.stage_cycles[5] = g_moe_diag.c_wait_w;
        st.stage_cycles[6] = c_gu;
        st.stage_cycles[7] = c_dn;
        st.stage_cycles[8] = g_moe_diag.c_comp;
        st.stage_cycles[9] = g_moe_diag.c_tr_wr;
        st.stage_cycles[10] = g_moe_diag.c_dn_gath;
        st.stage_cycles[11] = g_moe_diag.c_dn_comp;
        st.diag1 = g_moe_diag.c_dn_wr;
        st.diag0 = ((const PfMoeMeta *)TT_PF_L1_SHARED_ADDR)->exp_off[TT_Q38_NUM_EXPERTS];
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_gr_test(const PfCmd &cmd, volatile PfStatus &st) {
    const auto &ld = ((const PfLayerDesc *)TT_PF_L1_LAYERS_ADDR)[cmd.layer_start];
    const auto &sc = *(const PfScratchDesc *)(TT_PF_L1_LAYERS_ADDR + kScratchOff);
    const bool has_prev = (cmd.arg0 != 0u);
    const uint32_t inj_addr = sc.gr_ctrl_addr + kGrInjOff;
    const uint32_t coeff_addr = sc.gr_ctrl_addr + kGrCoeffOff;
    pf_sync_chip();
    if ((ld.attn_gr.down_n_blocks & 0x100u) != 0u) {
        uint32_t sub[5]{};
        const uint32_t t0 = wall_clock_lo();
        pf_run_gr_fused(ld.attn_gr, sc, cmd.seq_len, cmd.valid_len, has_prev, has_prev, false, coeff_addr, coeff_addr,
                        false, false, inj_addr, sub);
        const uint32_t t5 = wall_clock_lo();
        if (g_cfg.is_root) {
            st.total_cycles = t5 - t0;
            for (uint32_t k = 0u; k < 5u; ++k) st.stage_cycles[k] = sub[k];
        }
        return;
    }
    const uint32_t sm = (cmd.seq_len / g_cfg.num_chips) >> 6;
    const uint32_t t0 = wall_clock_lo();
    pf_gr_phase1_write_norm(ld.attn_gr, sc, cmd.seq_len, cmd.valid_len, has_prev, has_prev, false, coeff_addr);
    const uint32_t t1 = wall_clock_lo();
    pf_run_trisc_mm(sm, 640u, ld.attn_gr.down_n_blocks, 40u, TT_MM_FMT_BFP8, 1u, sc.norm_res_addr,
                    ld.attn_gr.down_mm_addr, sc.gr_ctrl_addr, 1u | 8u, true, g_brisc_tensix_dirty);
    g_brisc_tensix_dirty = false;
    const uint32_t t2 = wall_clock_lo();
    pf_gr_phase3_ctrl_silu(ld.attn_gr, sc, cmd.seq_len, inj_addr, coeff_addr);
    const uint32_t t3 = wall_clock_lo();
    pf_run_trisc_mm(sm, 20u, 160u, 20u, TT_MM_FMT_BFP8, 1u, sc.gr_ctrl_addr + kGrActInOff, ld.attn_gr.up_mm_addr,
                    sc.gr_up_addr, 1u | 16u, true, g_brisc_tensix_dirty);
    g_brisc_tensix_dirty = false;
    const uint32_t t4 = wall_clock_lo();
    pf_gr_phase5_mix_ag(sc, cmd.seq_len, cmd.valid_len, false);
    const uint32_t t5 = wall_clock_lo();
    if (g_cfg.is_root) {
        st.total_cycles = t5 - t0;
        st.stage_cycles[0] = t1 - t0;
        st.stage_cycles[1] = t2 - t1;
        st.stage_cycles[2] = t3 - t2;
        st.stage_cycles[3] = t4 - t3;
        st.stage_cycles[4] = t5 - t4;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_gdn_test(const PfCmd &cmd, volatile PfStatus &st) {
    const auto &ld = ((const PfLayerDesc *)TT_PF_L1_LAYERS_ADDR)[cmd.layer_start];
    const auto &sc = *(const PfScratchDesc *)(TT_PF_L1_LAYERS_ADDR + kScratchOff);
    const bool rst = (cmd.flags & TT_PF_FLAG_RESET_STATE) != 0u;
    const uint32_t m_blocks = cmd.seq_len >> 6;
    const uint32_t a_mode = pf_xact_a_mode(cmd.seq_len);
    pf_sync_chip();
    const uint32_t t0 = wall_clock_lo();
    pf_run_trisc_mm(m_blocks, TT_Q38_DIM / 16u, 65u, 16u, TT_MM_FMT_BFP8, 1u, sc.x_act_addr, ld.proj_mm_addr,
                    sc.proj_out_addr, 1u | a_mode | 16u | 64u, true, g_brisc_tensix_dirty);
    g_brisc_tensix_dirty = false;
    const uint32_t t1 = wall_clock_lo();
    pf_gdn_conv_gb_qk(ld, sc, cmd.seq_len, cmd.valid_len, rst, true);
    const uint32_t t2 = wall_clock_lo();
    pf_gdn_wy_prep(cmd.seq_len, sc.aux_work_addr);
    const uint32_t t3 = wall_clock_lo();
    pf_gdn_wy_recur(ld, cmd.seq_len, sc.aux_work_addr, rst);
    const uint32_t t4 = wall_clock_lo();
    pf_gdn_gated_norm(ld, sc, cmd.seq_len, true, true);
    const uint32_t t5 = wall_clock_lo();
    const uint32_t out_mode = ((g_cfg.num_chips == 4u) ? 2u : 1u) | 8u;
    pf_run_trisc_mm(m_blocks, TT_Q38_GDN_V_DIM / 16u, 40u, 16u, TT_MM_FMT_BFP8, 1u, sc.sub_in_addr, ld.out_mm_addr,
                    sc.rs_src_addr, out_mode, true, g_brisc_tensix_dirty);
    g_brisc_tensix_dirty = false;
    if (g_cfg.num_chips == 4u) {
        const uint32_t sm = m_blocks >> 2, ch_slots = (sm + 7u) >> 3;
        pf_eth_dram8_sync(sc.rs_src_addr, sc.rs_dst_addr, ch_slots * 40u * TT_MM_BF16_BLOCK_BYTES, true);
    }
    const uint32_t t6 = wall_clock_lo();
    if (g_cfg.is_root) {
        st.total_cycles = t6 - t0;
        st.stage_cycles[0] = t1 - t0; // in_proj
        st.stage_cycles[1] = t2 - t1; // conv+gb+qk
        st.stage_cycles[2] = t3 - t2; // wy_prep
        st.stage_cycles[3] = t4 - t3; // wy_recur
        st.stage_cycles[4] = t5 - t4; // gated_norm
        st.stage_cycles[5] = t6 - t5; // out_proj+RS
        st.stage_cycles[6] = g_gdn_diag.c_rd_kt;
        st.stage_cycles[7] = g_gdn_diag.c_qkt;
        st.stage_cycles[8] = g_gdn_diag.c_diff_sm;
        st.stage_cycles[9] = g_gdn_diag.c_qkbk;
        st.stage_cycles[10] = g_gdn_diag.c_inv_w;
        st.stage_cycles[11] = g_gdn_diag.c_wr;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_qsa_test(const PfCmd &cmd, volatile PfStatus &st) {
    const auto &ld = ((const PfLayerDesc *)TT_PF_L1_LAYERS_ADDR)[cmd.layer_start];
    const auto &gd = *(const PfGlobalDesc *)(TT_PF_L1_LAYERS_ADDR + kGlobalOff);
    const auto &sc = *(const PfScratchDesc *)(TT_PF_L1_LAYERS_ADDR + kScratchOff);
    const bool rst = (cmd.flags & TT_PF_FLAG_RESET_STATE) != 0u;
    const uint32_t m_blocks = cmd.seq_len >> 6;
    const uint32_t a_mode = pf_xact_a_mode(cmd.seq_len);
    pf_sync_chip();
    const uint32_t t0 = wall_clock_lo();
    pf_run_trisc_mm(m_blocks, TT_Q38_DIM / 16u, 66u, 16u, TT_MM_FMT_BFP8, 1u, sc.x_act_addr, ld.proj_mm_addr,
                    sc.proj_out_addr, 1u | a_mode, true, g_brisc_tensix_dirty);
    g_brisc_tensix_dirty = false;
    const uint32_t t1 = wall_clock_lo();
    pf_qsa_prep_kv_q(ld, gd, sc, cmd.pos0, cmd.seq_len, cmd.valid_len, rst);
    const uint32_t t2 = wall_clock_lo();
    pf_qsa_sparse_indexer(ld, sc, cmd.pos0, cmd.seq_len, cmd.valid_len);
    const uint32_t t3 = wall_clock_lo();
    pf_qsa_flash_sdpa(ld, sc, cmd.pos0, cmd.seq_len, cmd.valid_len);
    const uint32_t t4 = wall_clock_lo();
    const uint32_t out_mode = (g_cfg.num_chips == 4u) ? 2u : 1u;
    pf_run_trisc_mm(m_blocks, TT_Q38_QSA_Q_DIM / 16u, 40u, 16u, TT_MM_FMT_BFP8, 1u, sc.sub_in_addr, ld.out_mm_addr,
                    sc.rs_src_addr, out_mode, true, g_brisc_tensix_dirty);
    g_brisc_tensix_dirty = false;
    if (g_cfg.num_chips == 4u) {
        const uint32_t sm = m_blocks >> 2, ch_slots = (sm + 7u) >> 3;
        pf_eth_dram8_sync(sc.rs_src_addr, sc.rs_dst_addr, ch_slots * 40u * TT_MM_BF16_BLOCK_BYTES, true);
    }
    const uint32_t t5 = wall_clock_lo();
    if (g_cfg.is_root) {
        st.total_cycles = t5 - t0;
        st.stage_cycles[0] = t1 - t0; // proj
        st.stage_cycles[1] = t2 - t1; // prep+kv+idx_k
        st.stage_cycles[2] = t3 - t2; // sparse_idx
        st.stage_cycles[3] = t4 - t3; // flash_sdpa
        st.stage_cycles[4] = t5 - t4; // out+rs
        st.stage_cycles[5] = g_qsa_diag.c_kv_w;
        st.stage_cycles[6] = g_qsa_diag.c_unp;
        st.stage_cycles[7] = g_qsa_diag.c_tr;
        st.stage_cycles[8] = g_qsa_diag.c_qk;
        st.stage_cycles[9] = g_qsa_diag.c_sm;
        st.stage_cycles[10] = g_qsa_diag.c_pv;
        st.stage_cycles[11] = g_qsa_diag.c_acc;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_ple_test(const PfCmd &cmd, volatile PfStatus &st) {
    const auto &ple = *(const PfPleDesc *)(TT_PF_L1_LAYERS_ADDR + kPleOff);
    const auto &sc = *(const PfScratchDesc *)(TT_PF_L1_LAYERS_ADDR + kScratchOff);
    const bool rst = (cmd.flags & TT_PF_FLAG_RESET_STATE) != 0u;
    pf_sync_chip();
    const uint32_t t0 = wall_clock_lo();
    pf_run_ple_prefill(ple, sc, cmd.pos0, cmd.seq_len, cmd.valid_len, rst);
    const uint32_t elapsed = wall_clock_lo() - t0;
    if (g_cfg.is_root)
        st.total_cycles = elapsed;
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_mtp_test(const PfCmd &cmd, volatile PfStatus &st) {
    const auto &gd = *(const PfGlobalDesc *)(TT_PF_L1_LAYERS_ADDR + kGlobalOff);
    const auto &sc = *(const PfScratchDesc *)(TT_PF_L1_LAYERS_ADDR + kScratchOff);
    pf_sync_chip();
    const uint32_t t0 = wall_clock_lo();
    if (cmd.arg0 == 0u) {
        pf_run_mtp_input_fusion(gd, sc, cmd.seq_len, cmd.valid_len);
    } else {
        const int32_t top1 = pf_run_term_gr_and_lm_head(gd, sc, cmd.seq_len, cmd.valid_len,
                                                        (cmd.flags & TT_PF_FLAG_DUMP_LOGITS) != 0u);
        if (g_cfg.is_root)
            st.top1_tok = top1;
    }
    const uint32_t elapsed = wall_clock_lo() - t0;
    if (g_cfg.is_root)
        st.total_cycles = elapsed;
}

// Full 48-layer + PLE + Handoff + Term GR/LM Head + Layer-48 MTP prefill chunk!
[[gnu::noinline]] static void run_forward_chunk(const PfCmd &cmd, volatile PfStatus &st) {
    const auto *layers = (const PfLayerDesc *)TT_PF_L1_LAYERS_ADDR;
    const auto &gd = *(const PfGlobalDesc *)(TT_PF_L1_LAYERS_ADDR + kGlobalOff);
    const auto &ple = *(const PfPleDesc *)(TT_PF_L1_LAYERS_ADDR + kPleOff);
    const auto &sc = *(const PfScratchDesc *)(TT_PF_L1_LAYERS_ADDR + kScratchOff);
    const bool rst = (cmd.flags & TT_PF_FLAG_RESET_STATE) != 0u;
    const uint32_t coeff_addr = sc.gr_ctrl_addr + kGrCoeffOff;
    g_pack = {};
    if ((cmd.n_segs == 2u || cmd.n_segs == 4u) && g_cfg.num_chips >= cmd.n_segs &&
        (g_cfg.num_chips % cmd.n_segs) == 0u && (cmd.pos0 & 63u) == 0u && cmd.valid_len == cmd.seq_len &&
        (cmd.seq_len & 255u) == 0u && cmd.seq_len >= 256u) {
        g_pack.active = true;
        g_pack.n_segs = cmd.n_segs;
        g_pack.seg_len = cmd.seq_len / cmd.n_segs;
        for (uint32_t i = 0u; i < cmd.n_segs; ++i) {
            g_pack.uslot[i] = cmd.seg_uslot[i];
            g_pack.next_tok[i] = cmd.seg_next_tok[i];
        }
    } else {
        g_pack.n_segs = 1u;
        g_pack.seg_len = cmd.seq_len;
        g_pack.uslot[0] = cmd.arg0 & 7u;
    }

    pf_sync_chip();
    const uint32_t t_all = wall_clock_lo();
    uint32_t c_emb = 0u, c_gr = 0u, c_gdn = 0u, c_qsa = 0u, c_moe = 0u, c_ple = 0u, c_head = 0u, c_mtp = 0u;
    g_gr_diag = {};
    g_moe_diag = {};
    for (uint32_t i = 0u; i < 11u; ++i) { g_moe_sub[i] = 0u; g_gq_sub[i] = 0u; }
#if defined(TT_PF_WITH_FLASH_PROBE)
    g_flash_probe_layer = 0u; // tt-strata Q-L U2-0: this command's QSA layers start at record 0
    for (uint32_t i = 0u; i < TT_PF_FLASH_PROBE_LAYERS * 4u; ++i) PHYS_WR32(TT_PF_FLASH_PROBE_ADDR + i * 4u, 0u);
#endif

    const uint32_t te0 = wall_clock_lo();
    pf_gr_init_hres_from_embed(gd, sc, cmd.seq_len, cmd.valid_len);
    c_emb = wall_clock_lo() - te0;

    bool has_moe_prev = false;
    uint32_t moe_rs_seq = 0u;
    bool wait_moe_rs = false;
    const uint32_t l_end = (cmd.layer_end < 48u) ? cmd.layer_end : 48u;
    for (uint32_t l = cmd.layer_start; l < l_end; ++l) {
        const auto &ld = layers[l];
        uint32_t t0 = wall_clock_lo();
        pf_run_gr_step(ld.attn_gr, sc, cmd.seq_len, cmd.valid_len, has_moe_prev, false, has_moe_prev, coeff_addr,
                       coeff_addr, true, has_moe_prev, nullptr, moe_rs_seq, wait_moe_rs);
        moe_rs_seq = 0u;
        wait_moe_rs = false;
        c_gr += wall_clock_lo() - t0;

        // Keep GDN/QSA out_rs & MoE comb_rs synchronous so 120-core GR DRAM bursts never overlap ERISC1 RS (OCP-safe!).
        const bool async_sub_rs = false;
        uint32_t sub_rs_seq = 0u;
        t0 = wall_clock_lo();
        if (ld.is_qsa) {
            pf_run_qsa_layer(ld, gd, sc, cmd.pos0, cmd.seq_len, cmd.valid_len, rst, true, true, true,
                             async_sub_rs ? &sub_rs_seq : nullptr, cmd.arg0 & 7u);
            c_qsa += wall_clock_lo() - t0;
        } else {
            pf_run_gdn_layer(ld, sc, cmd.seq_len, cmd.valid_len, rst, true, true, true,
                             async_sub_rs ? &sub_rs_seq : nullptr, true);
            c_gdn += wall_clock_lo() - t0;
        }

        const bool async_gr_ag = (g_cfg.num_chips == 4u) && ((cmd.seq_len >> 6) >= 32u) &&
                                 (((cmd.seq_len >> 6) & 31u) == 0u) &&
                                 (cmd.valid_len == cmd.seq_len) && ((ld.mlp_gr.down_n_blocks & 0x100u) != 0u);
        uint32_t gr_ag_seq = 0u;
        t0 = wall_clock_lo();
        pf_run_gr_step(ld.mlp_gr, sc, cmd.seq_len, cmd.valid_len, true, true, false, coeff_addr, coeff_addr, true,
                       true, async_gr_ag ? &gr_ag_seq : nullptr, sub_rs_seq, async_sub_rs);
        c_gr += wall_clock_lo() - t0;

        const bool do_ple_now = (l == 0u && (cmd.flags & TT_PF_FLAG_RUN_PLE) && ple.enabled);
        const bool async_moe_rs = false;
        t0 = wall_clock_lo();
        // Native unbiased RTN-FP8-E4M3 swiglu_wave on layers l >= 1 (Layer 0 needs BF16 range; l>=1 -> 2x smaller AG!).
        pf_run_moe_full_layer(ld, sc, cmd.seq_len, cmd.valid_len, true, l >= 1u, gr_ag_seq, async_gr_ag,
                              async_moe_rs ? &moe_rs_seq : nullptr);
        wait_moe_rs = async_moe_rs;
        c_moe += wall_clock_lo() - t0;
        has_moe_prev = true;

        if (do_ple_now) {
            t0 = wall_clock_lo();
            pf_gr_write_only_moe(sc, cmd.seq_len, cmd.valid_len, coeff_addr, true);
            if ((cmd.flags & TT_PF_FLAG_PLE_ASYNC) != 0u) {
                if (g_cfg.is_root) {
                    while (PHYS_RD32(TT_PF_L1_PLE_READY_ADDR) != cmd.seq) FENCE();
                }
                pf_sync_chip();
            }
            pf_run_ple_prefill(ple, sc, cmd.pos0, cmd.seq_len, cmd.valid_len, rst,
                               (cmd.flags & TT_PF_FLAG_PLE_ALT) != 0u);
            c_ple += wall_clock_lo() - t0;
            has_moe_prev = false;
        }
    }
    if (has_moe_prev) {
        const uint32_t t0 = wall_clock_lo();
        pf_gr_write_only_moe(sc, cmd.seq_len, cmd.valid_len, coeff_addr, true);
        c_gr += wall_clock_lo() - t0;
    }
    pf_save_handoff_hres(gd, sc, cmd.seq_len, cmd.valid_len);

    int32_t top1 = 0;
    if (cmd.flags & TT_PF_FLAG_COMPUTE_HEAD) {
        const uint32_t t0 = wall_clock_lo();
        top1 = pf_run_term_gr_and_lm_head(gd, sc, cmd.seq_len, cmd.valid_len,
                                          (cmd.flags & TT_PF_FLAG_DUMP_LOGITS) != 0u);
        c_head = wall_clock_lo() - t0;
    }
    if (cmd.flags & TT_PF_FLAG_MTP_PREFILL) {
        const bool has_next = (cmd.flags & TT_PF_FLAG_MTP_HAS_NEXT) != 0u;
        const uint32_t mtp_n =
            has_next ? cmd.valid_len : ((!g_pack.active && cmd.valid_len >= 2u) ? (cmd.valid_len - 1u) : 0u);
        if (mtp_n > 0u) {
            const uint32_t t0 = wall_clock_lo();
            pf_run_mtp_input_fusion(gd, sc, cmd.seq_len, cmd.valid_len, has_next);
            pf_run_gr_step(layers[48].attn_gr, sc, cmd.seq_len, mtp_n, false, false, false, 0u, 0u, true);
            pf_run_qsa_layer(layers[48], gd, sc, cmd.pos0, cmd.seq_len, mtp_n, rst, false, true, false, nullptr,
                             cmd.arg0 & 7u, true);
            c_mtp = wall_clock_lo() - t0;
        }
    }
    const uint32_t elapsed = wall_clock_lo() - t_all;
    if (g_cfg.is_root) {
        st.total_cycles = elapsed;
        st.top1_tok = top1;
        if (g_cfg.chip_idx == 1u) {
            for (uint32_t i = 0u; i < 11u; ++i) st.stage_cycles[i] = g_moe_sub[i];
            st.stage_cycles[11] = g_moe_diag.c_ext;
            st.diag0 = g_moe_diag.c_gath;
            st.diag1 = g_moe_diag.c_wait_w;
        } else if (g_cfg.chip_idx == 2u) {
            for (uint32_t i = 0u; i < 10u; ++i) st.stage_cycles[i] = g_gr_diag.sub[i];
            st.stage_cycles[10] = g_moe_diag.c_comp;
            st.stage_cycles[11] = g_moe_diag.c_tr_wr;
            st.diag0 = g_moe_diag.c_dn_gath;
            st.diag1 = g_moe_diag.c_dn_comp;
        } else if (g_cfg.chip_idx == 3u) {
            for (uint32_t i = 0u; i < 11u; ++i) st.stage_cycles[i] = g_gq_sub[i];
            st.stage_cycles[11] = g_moe_diag.c_dn_wr;
        } else {
            st.stage_cycles[0] = c_emb;
            st.stage_cycles[1] = c_gr;
            st.stage_cycles[2] = c_gdn;
            st.stage_cycles[3] = c_qsa;
            st.stage_cycles[4] = c_moe;
            st.stage_cycles[5] = c_ple;
            st.stage_cycles[6] = c_head;
            st.stage_cycles[7] = c_mtp;
            st.stage_cycles[8] = g_gr_diag.c_p1;
            st.stage_cycles[9] = g_gr_diag.c_mm;
            st.stage_cycles[10] = g_gr_diag.c_p5_sf;
            st.stage_cycles[11] = g_gr_diag.c_p5_ag;
        }
    }
}

static void dispatch_cmd(const PfCmd &cmd, volatile PfStatus &st) {
    if (cmd.flags & TT_PF_FLAG_RELOAD_DESC) {
        pf_load_descriptors();
    }
    if (g_cfg.is_root) {
        st.total_cycles = 0u;
        st.bench_errors = 0u;
        st.diag0 = 0u;
        st.diag1 = 0u;
        for (uint32_t i = 0u; i < 12u; ++i) {
            st.stage_cycles[i] = 0u;
        }
    }
    if (cmd.op == TT_PF_OP_PING) {
        pf_sync_chip();
        if (g_cfg.is_root) {
            st.top1_tok = int32_t(g_cfg.num_cores);
        }
    } else if (cmd.op == TT_PF_OP_BENCH_MM) {
        run_bench_mm(cmd, st);
    } else if (cmd.op == TT_PF_OP_BENCH_RS) {
        run_bench_rs(cmd, st);
    } else if (cmd.op == TT_PF_OP_BENCH_MOE) {
        run_bench_moe(cmd, st);
    } else if (cmd.op == TT_PF_OP_GR_TEST) {
        run_gr_test(cmd, st);
    } else if (cmd.op == TT_PF_OP_GDN_TEST) {
        run_gdn_test(cmd, st);
    } else if (cmd.op == TT_PF_OP_QSA_TEST) {
        run_qsa_test(cmd, st);
    } else if (cmd.op == TT_PF_OP_PLE_TEST) {
        run_ple_test(cmd, st);
    } else if (cmd.op == TT_PF_OP_MTP_TEST) {
        run_mtp_test(cmd, st);
    } else if (cmd.op == TT_PF_OP_FORWARD_CHUNK) {
        run_forward_chunk(cmd, st);
    }
}

} // namespace q38pf

extern "C" void brisc_main() {
    using namespace q38pf;
    const auto *src = (const volatile uint32_t *)TT_PF_L1_CONFIG_ADDR;
    auto *dst = (uint32_t *)&g_cfg;
    for (uint32_t i = 0u; i < sizeof(PfConfig) / 4u; ++i) {
        dst[i] = src[i];
    }
    g_my_noc0 = PHYS_RD32(NOC0_BASE + NOC_ID_LOGICAL) & 0xFFFu;
    g_my_noc1 = PHYS_RD32(NOC1_BASE + NOC_ID_LOGICAL) & 0xFFFu;
    g_phase = 0u;
    g_eth_seq = 0u;
    g_mm_run_seq = 1u;
    g_brisc_tensix_dirty = false;

    pf_trisc_hw_init_and_start();
    pf_sync_chip();

    volatile PfCmd &cmd_l1 = *(volatile PfCmd *)TT_PF_L1_CMD_ADDR;
    volatile PfStatus &st_l1 = *(volatile PfStatus *)TT_PF_L1_STATUS_ADDR;
    if (g_cfg.is_root) {
        FENCE();
        st_l1.done_seq = 0xB0079F01u;
        FENCE();
    }

    uint32_t seen_seq = 0u;
    for (;;) {
        if (g_cfg.is_root) {
            for (;;) {
                FENCE();
                const uint32_t seq = cmd_l1.seq;
                if (seq != seen_seq) {
                    break;
                }
            }
            mcast_all(TT_PF_L1_CMD_ADDR, TT_PF_L1_CMD_ADDR, sizeof(PfCmd));
        }
        pf_sync_chip();

        PfCmd cmd{};
        const auto *cs = (const volatile uint32_t *)TT_PF_L1_CMD_ADDR;
        auto *cd = (uint32_t *)&cmd;
        for (uint32_t i = 0u; i < sizeof(PfCmd) / 4u; ++i) {
            cd[i] = cs[i];
        }
        seen_seq = cmd.seq;
        g_expert_gen = cmd.expert_gen;

        if (cmd.op == TT_PF_OP_STOP) {
            // Cleanly park TRISC0/1/2 and idle Tensix BEFORE exiting so firmware switch to Track 1/2 is 100% clean!
            pf_trisc_park_all();
            pf_sync_chip();
            if (g_cfg.is_root) {
                FENCE();
                st_l1.done_seq = TT_PF_OP_STOP;
                FENCE();
            }
            for (;;) {
            }
        }
        if (cmd.op == TT_UNI_OP_SWITCH_IMAGE) {
            pf_trisc_park_all();
            if (g_cfg.is_root) {
                *(volatile uint32_t *)TT_UNI_SWITCH_BARR_ADDR = 0u;
                mcast_all(TT_UNI_SWITCH_DESC_ADDR, TT_UNI_SWITCH_DESC_ADDR, sizeof(UniSwitchDesc));
            }
            pf_sync_chip();
            using StubFn = void (*)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
            ((StubFn)TT_UNI_SWITCH_STUB_ADDR)(g_cfg.is_root, g_cfg.root_noc0, g_cfg.dram_noc0[0], g_cfg.mcast_rect[0],
                                              g_cfg.mcast_rect[1], g_cfg.num_cores);
        }

        dispatch_cmd(cmd, st_l1);
        pf_sync_chip();
        if (g_cfg.is_root) {
            FENCE_L1();
            st_l1.done_seq = seen_seq;
            FENCE();
        }
    }
}
