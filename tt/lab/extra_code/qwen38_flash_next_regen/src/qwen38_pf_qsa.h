// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// QSA Prefill Orchestrator (`src/qwen38_pf_qsa.h`):
// - `proj` (`trisc_mm`) -> `pf_qsa_prep_kv_q` -> `pf_qsa_sparse_indexer` (multicast + SFPU ReLU+sum4)
//   -> `pf_qsa_flash_sdpa` (GQA 6:1 shared B_kv=64 + 32-lane SFPU softmax/acc) -> `out_proj` + `DRAM8-RS`!
#pragma once

#include "qwen38_pf_qsa_flash.h"

namespace q38pf {

[[maybe_unused, gnu::noinline]] static void pf_run_qsa_layer(const PfLayerDesc &ld, const PfGlobalDesc &gd,
                                                             const PfScratchDesc &sc, uint32_t pos0, uint32_t seq_len,
                                                             uint32_t valid_len, bool reset_state, bool do_rs = true,
                                                             bool a_bfp8 = false, bool o_bfp8 = false,
                                                             uint32_t *async_rs_seq = nullptr, uint32_t tail_ch = 0u,
                                                             bool kv_only = false) {
    const uint32_t m_blocks = seq_len >> 6;
    const uint32_t a_mode = pf_xact_a_mode(seq_len) | (a_bfp8 ? 8u : 0u);
    const uint32_t proj_nb = (kv_only && ld.proj_n_blocks == 10u) ? 10u : 66u;
    const uint32_t t0 = wall_clock_lo();
    pf_run_trisc_mm(m_blocks, TT_Q38_DIM / 16u, proj_nb, 16u, TT_MM_FMT_BFP8, 1u, sc.x_act_addr, ld.proj_mm_addr,
                    sc.proj_out_addr, 1u | a_mode, true, g_brisc_tensix_dirty);
    g_brisc_tensix_dirty = false;
    const uint32_t t1 = wall_clock_lo();
    pf_qsa_prep_kv_q(ld, gd, sc, pos0, seq_len, valid_len, reset_state, tail_ch, kv_only);
    if (kv_only) return;
    const uint32_t t2 = wall_clock_lo();
    pf_qsa_sparse_indexer(ld, sc, pos0, seq_len, valid_len);
    const uint32_t t3 = wall_clock_lo();
    pf_qsa_flash_sdpa(ld, sc, pos0, seq_len, valid_len, tail_ch);
    const uint32_t t4 = wall_clock_lo();
    const uint32_t out_mode = ((g_cfg.num_chips == 4u && do_rs) ? 2u : 1u) | (o_bfp8 ? 16u : 0u);
    pf_run_trisc_mm(m_blocks, TT_Q38_QSA_Q_DIM / 16u, 40u, 16u, TT_MM_FMT_BFP8, 1u, sc.sub_in_addr, ld.out_mm_addr,
                    sc.rs_src_addr, out_mode, true, g_brisc_tensix_dirty);
    g_brisc_tensix_dirty = false;
    if (g_cfg.num_chips == 4u && do_rs) {
        const uint32_t sm = m_blocks >> 2, ch_slots = (sm + 7u) >> 3;
        const uint32_t rs_b = ch_slots * 40u * (o_bfp8 ? 4352u : TT_MM_BF16_BLOCK_BYTES);
        if (async_rs_seq != nullptr) *async_rs_seq = pf_eth_dram8_start(sc.rs_src_addr, sc.rs_dst_addr, rs_b, true);
        else pf_eth_dram8_sync(sc.rs_src_addr, sc.rs_dst_addr, rs_b, true);
    }
    if (g_cfg.is_root) {
        g_gq_sub[6] += t1 - t0; g_gq_sub[7] += t2 - t1; g_gq_sub[8] += t3 - t2;
        g_gq_sub[9] += t4 - t3; g_gq_sub[10] += wall_clock_lo() - t4;
    }
}

} // namespace q38pf
