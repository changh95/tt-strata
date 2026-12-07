// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Runtime Handoff Executor: Cleanly parks Track 3 TRISCs -> hot-swaps Track 1 (`t1`) or Track 2 (`t2` / `t2-mtp4`)
// on the SAME live `TtQb2Session` (ZERO weight/state re-upload!) and decodes `max_tokens` tokens!
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <vector>

#include "qwen38_bm_dev_util.h"
#include "qwen38_pf_handoff_t2.h"

namespace q38pf_ho {

// tt-strata Q-L B3-0: what each Track 2 hand-off command reported (BmStatus, read back after every command), kept per command kind
// for the HANDOFF-DIAG lines of qwen38-pf-run. This header is part of the tt-lab binary only (qwen38_pf_dev.cpp), not of
// libstrata_lab.so. With TT_LAB_B3_DIAG_CSV=<file> every command is also one CSV line there.
struct HandoffCmdDiag {
    std::vector<uint32_t> total_cycles;            // BmStatus.total_cycles (chip 0 root, AICLK cycles)
    std::vector<uint32_t> moe_cycles;              // stage_cycles[3]
    std::vector<uint32_t> unique_experts;          // moe_unique_experts, summed over the command's layers
    std::vector<double> host_us;                   // host: command posted to status read
    std::array<uint64_t, 8> stage_sum{};           // stage_cycles[0..7] summed over the commands
};

struct HandoffDiag {
    uint32_t layers = 0;                           // layers a full forward runs (layer_end)
    HandoffCmdDiag forward;                        // FORWARD_FULL: rows 1 (t2) or the R = K + 1 verify (t2-mtp4)
    HandoffCmdDiag draft;                          // MTP_DRAFT (t2-mtp4)
    HandoffCmdDiag other;                          // ROLLBACK_CKPT and MTP_PREFILL (t2-mtp4)
    std::FILE *csv = nullptr;

    void open_csv() {
        if (const char *path = std::getenv("TT_LAB_B3_DIAG_CSV")) {
            csv = std::fopen(path, "w");
            if (csv != nullptr)
                std::fprintf(csv, "kind,rows,total_cycles,gr,gdn,qsa,moe,ple,eth,head,mtp,unique_experts,host_us\n");
        }
    }
    void close_csv() {
        if (csv != nullptr) {
            std::fclose(csv);
            csv = nullptr;
        }
    }
    void add(HandoffCmdDiag &d, const char *kind, uint32_t rows, const BmStatus &st, double host_us) {
        d.total_cycles.push_back(st.total_cycles);
        d.moe_cycles.push_back(st.stage_cycles[3]);
        d.unique_experts.push_back(st.moe_unique_experts);
        d.host_us.push_back(host_us);
        for (size_t i = 0; i < 8u; ++i)
            d.stage_sum[i] += st.stage_cycles[i];
        if (csv != nullptr) {
            std::fprintf(csv, "%s,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%.1f\n", kind, rows, st.total_cycles, st.stage_cycles[0],
                         st.stage_cycles[1], st.stage_cycles[2], st.stage_cycles[3], st.stage_cycles[4], st.stage_cycles[5],
                         st.stage_cycles[6], st.stage_cycles[7], st.moe_unique_experts, host_us);
        }
    }
};

template <typename T> inline double handoff_pct(std::vector<T> v, double p) {
    if (v.empty())
        return 0.0;
    std::sort(v.begin(), v.end());
    const size_t i = size_t(p * double(v.size() - 1u) + 0.5);
    return double(v[i]);
}

// One HANDOFF-DIAG line per command kind (the first command of each kind, which loads state, is left out of the statistics).
inline void print_handoff_diag(const char *mode, const char *label, const HandoffCmdDiag &d, uint32_t layers) {
    const size_t n = d.total_cycles.size();
    if (n < 2u)
        return;
    auto tail = [](const auto &v) { return std::vector<typename std::decay_t<decltype(v)>::value_type>(v.begin() + 1, v.end()); };
    const auto tot = tail(d.total_cycles), moe = tail(d.moe_cycles), uni = tail(d.unique_experts);
    const auto host = tail(d.host_us);
    const double l = (layers > 0u) ? double(layers) : 1.0;
    std::printf("HANDOFF-DIAG(%s) %s: cmds=%zu dev1350_ms(p50)=%.3f host_ms(p50)=%.3f moe_ms(p10/p50/p90)=%.3f/%.3f/%.3f "
                "moe_us_per_layer(p50)=%.2f uniq_per_layer(p10/p50/p90)=%.2f/%.2f/%.2f stage_ms_mean=[gr=%.3f gdn=%.3f qsa=%.3f "
                "moe=%.3f ple=%.3f eth=%.3f head=%.3f mtp=%.3f]\n",
                mode, label, n - 1u, handoff_pct(tot, 0.5) / 1350e3, handoff_pct(host, 0.5) / 1000.0,
                handoff_pct(moe, 0.1) / 1350e3, handoff_pct(moe, 0.5) / 1350e3, handoff_pct(moe, 0.9) / 1350e3,
                handoff_pct(moe, 0.5) / 1350.0 / l, handoff_pct(uni, 0.1) / l, handoff_pct(uni, 0.5) / l, handoff_pct(uni, 0.9) / l,
                double(d.stage_sum[0]) / double(n) / 1350e3, double(d.stage_sum[1]) / double(n) / 1350e3,
                double(d.stage_sum[2]) / double(n) / 1350e3, double(d.stage_sum[3]) / double(n) / 1350e3,
                double(d.stage_sum[4]) / double(n) / 1350e3, double(d.stage_sum[5]) / double(n) / 1350e3,
                double(d.stage_sum[6]) / double(n) / 1350e3, double(d.stage_sum[7]) / double(n) / 1350e3);
}

struct HandoffResult {
    std::vector<int32_t> gen_toks;
    double switch_ms = 0.0;
    double decode_ms = 0.0;
    double tok_s = 0.0;
    double mtp_accept_pct = 0.0;
    double mtp_tok_per_round = 0.0;
    HandoffDiag diag; // tt-strata Q-L B3-0 (Track 2 hand-offs only)
};

inline HandoffResult run_handoff_t1(q38pf_rt::Qwen38PfRuntime &pf_rt, const uint8_t *dec_fw, size_t dec_fw_len,
                                    const std::vector<DecLayerDesc> &dec_layers, const DecGlobalDesc &dec_gd,
                                    const DecPleDesc &dec_ple, uint32_t max_layers, uint32_t prompt_len,
                                    int32_t first_tok, size_t max_tokens, q38wt::HostPleTable &ple_table) {
    HandoffResult res{};
    res.gen_toks.push_back(first_tok);
    const auto ts0 = std::chrono::steady_clock::now();
    pf_rt.park_prefill_image(true);
    q38dec_rt::Qwen38DecRuntime dec_rt;
    dec_rt.open_attached(pf_rt.session(), pf_rt.dram_cursor_all(), pf_rt.dram_cursor_ch0(), dec_fw, dec_fw_len);
    for (size_t c = 0; c < dec_rt.num_chips(); ++c)
        dec_rt.write_descriptors(c, dec_layers.data(), dec_gd, dec_ple);
    res.switch_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

    uint32_t pos = prompt_len;
    int32_t cur_tok = first_tok;
    bool first = true;
    const auto td0 = std::chrono::steady_clock::now();
    for (size_t step = 1u; step < max_tokens; ++step) {
        const bool async_ple = (dec_ple.enabled && max_layers > TT_Q38_PLE_LAYER);
        DecCmd cmd{};
        cmd.op = TT_DEC_OP_FORWARD_FULL;
        cmd.pos = pos++;
        cmd.layer_start = 0u;
        cmd.layer_end = max_layers;
        cmd.token_id = cur_tok;
        cmd.flags = (first ? (TT_DEC_FLAG_RELOAD_DESC | TT_DEC_FLAG_LOAD_STATE) : 0u) |
                    (dec_ple.enabled ? TT_DEC_FLAG_RUN_PLE : 0u) | (async_ple ? TT_DEC_FLAG_PLE_ASYNC : 0u) |
                    TT_DEC_FLAG_COMPUTE_HEAD;
        first = false;
        DecStatus st{};
        dec_rt.run_cmd_fast(
            cmd, st,
            [&](uint32_t seq) {
                if (async_ple) {
                    uint16_t ple_vec[TT_Q38_DIM];
                    ple_table.lookup_token(uint64_t(cur_tok), ple_vec);
                    dec_rt.session().write_root_l1(0u, TT_DEC_L1_PLE_EMB_ADDR, ple_vec, TT_Q38_DIM * sizeof(uint16_t));
                    dec_rt.session().write_root_l1_u32(0u, TT_DEC_L1_PLE_SEQ_ADDR, seq);
                }
            },
            30.0);
        cur_tok = st.top1_tok;
        res.gen_toks.push_back(cur_tok);
    }
    res.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    res.tok_s = (res.gen_toks.size() > 1u && res.decode_ms > 0.0)
                    ? (double(res.gen_toks.size() - 1u) * 1000.0 / res.decode_ms)
                    : 0.0;
    dec_rt.detach(pf_rt.session());
    return res;
}

inline HandoffResult run_handoff_t2(q38pf_rt::Qwen38PfRuntime &pf_rt, const uint8_t *bm_fw, size_t bm_fw_len,
                                    const std::vector<BmLayerDesc> &bm_layers, const BmGlobalDesc &bm_gd,
                                    const BmPleDesc &bm_ple, uint32_t handoff_hres_addr, uint32_t max_layers,
                                    uint32_t prompt_len, int32_t first_tok, size_t max_tokens, bool use_mtp4,
                                    q38wt::HostPleTable &ple_table) {
    HandoffResult res{};
    res.gen_toks.push_back(first_tok);
    const auto ts0 = std::chrono::steady_clock::now();
    pf_rt.park_prefill_image(true);
    q38bm_rt::Qwen38BmRuntime bm_rt;
    bm_rt.open_attached(pf_rt.session(), pf_rt.dram_cursor_all(), pf_rt.dram_cursor_ch0(), bm_fw, bm_fw_len);
    for (size_t c = 0; c < bm_rt.num_chips(); ++c)
        bm_rt.write_descriptors(c, bm_layers.data(), bm_gd, bm_ple);
    res.switch_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
    res.diag.layers = max_layers;
    res.diag.open_csv();

    const bool use_l1_gdn = bm_rt.session().is_silicon();
    const uint32_t l1_flag = use_l1_gdn ? TT_BM_FLAG_L1_GDN : 0u;
    uint32_t pos = prompt_len;
    int32_t cur_tok = first_tok;

    if (!use_mtp4) {
        bool first = true;
        const auto td0 = std::chrono::steady_clock::now();
        for (size_t step = 1u; step < max_tokens; ++step) {
            BmCmd cmd{};
            cmd.op = TT_BM_OP_FORWARD_FULL;
            cmd.rows = 1u;
            cmd.batch_size = 1u;
            cmd.rows_per_u = 1u;
            cmd.layer_start = 0u;
            cmd.layer_end = max_layers;
            cmd.user_slot[0] = 0u;
            cmd.user_pos[0] = pos++;
            cmd.token_ids[0] = cur_tok;
            cmd.arg2 = first ? handoff_hres_addr : 0u;
            cmd.flags = (first ? (TT_BM_FLAG_RELOAD_DESC | TT_BM_FLAG_LOAD_STATE) : 0u) |
                        (bm_ple.enabled ? (TT_BM_FLAG_RUN_PLE | TT_BM_FLAG_PLE_ASYNC) : 0u) | l1_flag |
                        TT_BM_FLAG_COMPUTE_HEAD;
            first = false;
            BmStatus st{};
            const auto th0 = std::chrono::steady_clock::now();
            bm_rt.run_cmd_fast(
                cmd, st,
                [&](uint32_t seq) {
                    if (bm_ple.enabled) {
                        uint16_t pv[TT_Q38_DIM];
                        ple_table.lookup_token(uint64_t(cur_tok), pv);
                        bm_rt.session().write_root_l1(0u, TT_BM_L1_PLE_EMB_ADDR, pv, TT_Q38_DIM * sizeof(uint16_t));
                        bm_rt.session().write_root_l1_u32(0u, TT_BM_L1_PLE_SEQ_ADDR, seq);
                    }
                },
                30.0);
            res.diag.add(res.diag.forward, "forward", 1u, st,
                         std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - th0).count());
            cur_tok = st.top1_tok[0];
            res.gen_toks.push_back(cur_tok);
        }
        res.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        res.tok_s = (res.gen_toks.size() > 1u && res.decode_ms > 0.0)
                        ? (double(res.gen_toks.size() - 1u) * 1000.0 / res.decode_ms)
                        : 0.0;
        res.diag.close_csv();
        bm_rt.detach(pf_rt.session());
        return res;
    }

    // Track 2 1x5 MTP-4 autonomous draft + verify loop (starts at full accept on token 0 via prefilled Layer-48 KV!)
    constexpr uint32_t K = 4u, R_u = 5u;
    uint32_t prev_rows = 1u, h_row = 0u;
    bool first = true;
    uint64_t drafted = 0u, accepted = 0u, emitted = 0u, rounds = 0u;
    std::vector<uint16_t> ple_flat(R_u * TT_Q38_DIM), ple_tiled;
    const auto td0 = std::chrono::steady_clock::now();
    while (res.gen_toks.size() < max_tokens) {
        BmCmd dcmd{};
        dcmd.op = TT_BM_OP_MTP_DRAFT;
        dcmd.rows = 1u;
        dcmd.batch_size = 1u;
        dcmd.rows_per_u = 1u;
        dcmd.arg0 = K;
        dcmd.arg1 = prev_rows;
        dcmd.arg2 = first ? handoff_hres_addr : 0u;
        dcmd.layer_end = max_layers;
        dcmd.flags = (first ? (TT_BM_FLAG_RELOAD_DESC | TT_BM_FLAG_LOAD_STATE) : 0u) | l1_flag;
        dcmd.user_slot[0] = 0u;
        dcmd.user_pos[0] = pos - 1u;
        dcmd.user_rb_slot[0] = h_row;
        dcmd.token_ids[0] = cur_tok;
        first = false;
        BmStatus dst{};
        const auto tdr0 = std::chrono::steady_clock::now();
        bm_rt.run_cmd_fast(dcmd, dst, [](uint32_t) {}, 30.0);
        res.diag.add(res.diag.draft, "draft", 1u, dst,
                     std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tdr0).count());

        int32_t vtoks[R_u];
        vtoks[0] = cur_tok;
        for (uint32_t k = 0u; k < K; ++k)
            vtoks[1u + k] = dst.top1_tok[k];

        BmCmd vcmd{};
        vcmd.op = TT_BM_OP_FORWARD_FULL;
        vcmd.rows = R_u;
        vcmd.batch_size = 1u;
        vcmd.rows_per_u = R_u;
        vcmd.layer_start = 0u;
        vcmd.layer_end = max_layers;
        vcmd.user_slot[0] = 0u;
        vcmd.user_pos[0] = pos;
        for (uint32_t r = 0u; r < R_u; ++r)
            vcmd.token_ids[r] = vtoks[r];
        vcmd.flags = (bm_ple.enabled ? (TT_BM_FLAG_RUN_PLE | TT_BM_FLAG_PLE_ASYNC) : 0u) | l1_flag |
                     TT_BM_FLAG_COMPUTE_HEAD | TT_BM_FLAG_SAVE_CKPT;
        BmStatus vst{};
        const auto tv0 = std::chrono::steady_clock::now();
        bm_rt.run_cmd_fast(
            vcmd, vst,
            [&](uint32_t seq) {
                if (bm_ple.enabled) {
                    uint64_t saved[2]{};
                    ple_table.save_history(saved);
                    for (uint32_t r = 0u; r < R_u; ++r)
                        ple_table.lookup_token(uint64_t(vtoks[r]), ple_flat.data() + r * TT_Q38_DIM);
                    ple_table.restore_history(saved);
                    q38bm_dev::pack_ple_tiled_rows(ple_flat, R_u, ple_tiled);
                    bm_rt.session().write_root_l1(0u, TT_BM_L1_PLE_EMB_ADDR, ple_tiled.data(),
                                                  ple_tiled.size() * sizeof(uint16_t));
                    bm_rt.session().write_root_l1_u32(0u, TT_BM_L1_PLE_SEQ_ADDR, seq);
                }
            },
            30.0);
        res.diag.add(res.diag.forward, "verify", R_u, vst,
                     std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tv0).count());

        uint32_t m = 0u;
        while (m < K && vst.top1_tok[m] == vtoks[1u + m])
            ++m;
        const uint32_t acc = m + 1u;
        if (bm_ple.enabled) {
            uint16_t dummy[TT_Q38_DIM];
            for (uint32_t r = 0u; r < acc; ++r)
                ple_table.lookup_token(uint64_t(vtoks[r]), dummy);
        }
        for (uint32_t k = 0u; k < m && res.gen_toks.size() < max_tokens; ++k)
            res.gen_toks.push_back(vtoks[1u + k]);
        if (res.gen_toks.size() < max_tokens)
            res.gen_toks.push_back(vst.top1_tok[m]);
        cur_tok = vst.top1_tok[m];
        pos += acc;
        h_row = m;
        prev_rows = R_u;
        drafted += K;
        accepted += m;
        emitted += acc;
        ++rounds;
        if (res.gen_toks.size() >= max_tokens)
            break;

        if (acc < R_u) {
            BmCmd rcmd{};
            rcmd.op = TT_BM_OP_ROLLBACK_CKPT;
            rcmd.rows = 1u;
            rcmd.batch_size = 1u;
            rcmd.rows_per_u = 1u;
            rcmd.layer_end = max_layers;
            rcmd.arg1 = 1u;
            rcmd.flags = l1_flag;
            rcmd.user_slot[0] = 0u;
            rcmd.user_rb_slot[0] = m;
            BmStatus rst{};
            const auto tr0 = std::chrono::steady_clock::now();
            bm_rt.run_cmd_fast(rcmd, rst, [](uint32_t) {}, 30.0);
            res.diag.add(res.diag.other, "rollback", 1u, rst,
                         std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tr0).count());
        } else {
            BmCmd mpc{};
            mpc.op = TT_BM_OP_MTP_PREFILL;
            mpc.rows = 1u;
            mpc.batch_size = 1u;
            mpc.rows_per_u = 1u;
            mpc.arg0 = prev_rows;
            mpc.arg1 = 1u;
            mpc.arg2 = h_row & 0xFFu;
            mpc.user_slot[0] = 0u;
            mpc.user_pos[0] = pos - 2u;
            mpc.user_rb_slot[0] = K - 1u;
            mpc.token_ids[0] = vtoks[K];
            BmStatus mst{};
            const auto tm0 = std::chrono::steady_clock::now();
            bm_rt.run_cmd_fast(mpc, mst, [](uint32_t) {}, 30.0);
            res.diag.add(res.diag.other, "mtp_prefill", 1u, mst,
                         std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tm0).count());
            prev_rows = 1u;
            h_row = 0u;
        }
    }
    res.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    res.tok_s = (emitted > 0u && res.decode_ms > 0.0) ? (double(emitted) * 1000.0 / res.decode_ms) : 0.0;
    res.mtp_accept_pct = (drafted > 0u) ? (100.0 * double(accepted) / double(drafted)) : 0.0;
    res.mtp_tok_per_round = (rounds > 0u) ? (double(emitted) / double(rounds)) : 0.0;
    res.diag.close_csv();
    bm_rt.detach(pf_rt.session());
    return res;
}

} // namespace q38pf_ho
