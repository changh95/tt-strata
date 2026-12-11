// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Real-weight 48-layer + Layer-48 MTP Track 2 runner (`qwen38-bm-run`):
// Supports B = 1..8 plain & speculative MTP-3/4 (`1x4`, `1x5`, `8x1`, `4x5`, `8x4`) with
// 8 genuinely distinct prompts OR identical-prompt parity verification!
#include "qwen38_bm_dev.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "qwen38_bm_check.h"
#include "qwen38_bm_dev_util.h"
#include "qwen38_bm_fw.h"
#include "qwen38_bm_rt.h"
#include "qwen38_bm_sample_rt.h"
#include "qwen38_bm_weights_ttq.h"
#include "qwen38_weights.h"
#include "requant.h"

namespace {
// Run the serving batch_mtp image (without component-test ops) in qwen38-bm-run.
const uint8_t kBmServeProgram[] = {
#include "brisc_qwen38_batch_mtp.inc"
};

// Strata (Q-L C1): with identical prompts, which users differ from user 0 and from which generated token on ("eq": none).
void print_row_divergence(const std::vector<std::vector<int32_t>> &gens, size_t max_tokens) {
    if (gens.size() < 2u) return;
    std::printf("Track2 rows vs u0:");
    for (size_t u = 1u; u < gens.size(); ++u) {
        const size_t n = std::min({gens[0].size(), gens[u].size(), max_tokens});
        size_t d = 0u;
        while (d < n && gens[u][d] == gens[0][d]) ++d;
        if (d == n) std::printf(" u%zu=eq", u);
        else std::printf(" u%zu=%zu", u, d);
    }
    std::printf("\n");
}
} // namespace

bool run_qwen38_bm_device(TtFirmwareBackend backend, const char *sim_path, const char *model_dir, const char *prompt,
                          size_t max_tokens, size_t batch_size, size_t mtp_k, bool distinct_prompts, bool kv_bfp4,
                          uint32_t max_seq_len, uint32_t max_layers, uint32_t router_wfmt, uint32_t sh_wfmt,
                          const q38::SamplerParams &sampler_params) {
    const uint32_t B = std::clamp<uint32_t>(uint32_t(batch_size), 1u, TT_BM_MAX_BATCH);
    const uint32_t K = std::min<uint32_t>(uint32_t(mtp_k), TT_BM_MAX_MTP_K);
    if (B * (K + 1u) > TT_BM_MAX_ROWS) {
        throw std::runtime_error("Track 2 batch_mtp requires B * (mtp_k + 1) <= 32");
    }
    max_tokens = std::max<size_t>(1u, max_tokens);
    const std::string dir(model_dir);

    // Build/parse prompts FIRST so max_seq_len accounts for prompt length + worst-case MTP min_gen() divergence!
    std::vector<std::vector<int32_t>> prompts;
    if (distinct_prompts && B > 1u) {
        prompts = q38bm_dev::build_distinct_prompts(dir, B);
    } else {
        const std::vector<int32_t> p0 = q38bm_dev::parse_token_csv(prompt);
        prompts.assign(B, p0);
    }
    if (prompts.empty() || prompts[0].empty()) {
        throw std::runtime_error("Track 2 requires a non-empty prompt");
    }
    const size_t P = prompts[0].size();

    const uint32_t env_start_pos =
        std::getenv("TT_LAB_START_POS") ? uint32_t(std::strtoul(std::getenv("TT_LAB_START_POS"), nullptr, 10)) : 0u;
    const bool env_trace = std::getenv("TT_LAB_TRACE") && std::getenv("TT_LAB_TRACE")[0] == '1';
    const uint64_t worst_gen = (K > 0u && B > 1u) ? (uint64_t(K + 1u) * max_tokens + K) : (uint64_t(max_tokens) + K);
    const uint64_t need_seq = uint64_t(env_start_pos) + uint64_t(P) + worst_gen + 16u;
    if (need_seq > 262144ull) {
        throw std::runtime_error("Track 2 requires pos < 262144 (uint16_t QSA block IDs)");
    }
    if (need_seq > max_seq_len)
        max_seq_len = uint32_t(need_seq);
    if (max_seq_len > 262144u)
        max_seq_len = 262144u;

    const auto t_load0 = std::chrono::steady_clock::now();
    TtqFile ttq((dir + "/model-bfp4e-bfp8d-mtp.ttq").c_str());
    q38bm_dev::BmFastPleTable ple_table;
    ple_table.open_table(dir + "/ple-table.bin");

    q38bm_rt::Qwen38BmRuntime rt;
    rt.open(backend, sim_path, 4u, kBmServeProgram, sizeof(kBmServeProgram));

    std::vector<BmLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(BmLayerDesc));
    BmGlobalDesc gd{};
    BmPleDesc ple{};

    const bool load_mtp = (K > 0u && max_layers >= TT_Q38_LAYERS);
    const bool alloc_ckpt = (K > 0u);
    q38bm_wt::upload_bm_global_and_mtp(rt, ttq, max_seq_len, B, kv_bfp4, load_mtp, router_wfmt, sh_wfmt, layers.data(),
                                       gd);
    if (max_layers > TT_Q38_PLE_LAYER)
        ple = q38bm_wt::upload_bm_ple(rt, ttq, B, alloc_ckpt);

    uint32_t gdn_idx = 0u, qsa_idx = 0u;
    for (uint32_t l = 0u; l < max_layers && l < TT_Q38_LAYERS; ++l) {
        const std::string prefix = "model.language_model.layers." + std::to_string(l) + ".";
        BmLayerDesc &ld = layers[l];
        ld.is_qsa = ((l % 4u) == 3u) ? 1u : 0u;
        ld.sub_idx = ld.is_qsa ? qsa_idx++ : gdn_idx++;
        ld.attn_gr = q38bm_wt::upload_bm_gr(rt, ttq, prefix + "attn_hyper_connection.", true);
        ld.mlp_gr = q38bm_wt::upload_bm_gr(rt, ttq, prefix + "mlp_hyper_connection.", true);
        if (ld.is_qsa)
            q38bm_wt::upload_bm_qsa(rt, ttq, prefix, max_seq_len, B, kv_bfp4, alloc_ckpt, ld);
        else
            q38bm_wt::upload_bm_gdn(rt, ttq, prefix, B, alloc_ckpt, ld);
        q38bm_wt::upload_bm_moe(rt, ttq, prefix, router_wfmt, sh_wfmt, ld);
    }
    for (size_t c = 0; c < rt.num_chips(); ++c)
        rt.write_descriptors(c, layers.data(), gd, ple);

    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    std::printf(
        "Track2 Batch/MTP Loaded %uL%s (B=%u K=%u %s rtr=%s sh=%s kv=%s max_seq=%u) in %.2f s (DRAM: %u MiB/chip)\n",
        max_layers, load_mtp ? "+MTP" : "", B, K, distinct_prompts ? "distinct" : "identical",
        q38bm_dev::wfmt_name(router_wfmt), q38bm_dev::wfmt_name(sh_wfmt), kv_bfp4 ? "bfp4" : "bfp8", max_seq_len,
        load_s, rt.dram_used_mb());
    std::fflush(stdout);

    uint64_t slot_ple_prev[TT_BM_MAX_BATCH][2];
    uint32_t user_pos[TT_BM_MAX_BATCH]{};
    auto reset_slot_state = [&]() {
        for (uint32_t u = 0u; u < B; ++u) {
            slot_ple_prev[u][0] = qwen38::kEosTokenId;
            slot_ple_prev[u][1] = qwen38::kEosTokenId;
            user_pos[u] = env_start_pos;
        }
    };
    reset_slot_state();

    q38bm_dev::BmSamplerSession samp;
    samp.init(rt, gd, B, sampler_params);
    const bool greedy_exact = samp.greedy_exact;

    const bool use_l1_gdn = (B == 1u);
    bool first_cmd = true;
    bool reset_dev_next = true;
    std::vector<uint16_t> ple_flat_buf(size_t(TT_BM_MAX_ROWS) * TT_Q38_DIM);
    std::vector<uint16_t> ple_tiled_buf(size_t((TT_BM_MAX_ROWS + 7u) >> 3) * 160u * 128u);
    auto run_forward = [&](const std::vector<int32_t> &toks, uint32_t R_u, bool compute_head, bool save_ckpt,
                           bool advance_ple, bool trace_this, BmStatus &st0, double &wall_ms) {
        const uint32_t rows = B * R_u;
        const bool async_ple = (ple.enabled && max_layers > TT_Q38_PLE_LAYER);
        const auto t0 = std::chrono::steady_clock::now();
        BmCmd cmd{};
        cmd.op = TT_BM_OP_FORWARD_FULL;
        cmd.rows = rows;
        cmd.batch_size = B;
        cmd.rows_per_u = R_u;
        cmd.layer_start = 0u;
        cmd.layer_end = max_layers;
        cmd.flags = (first_cmd ? TT_BM_FLAG_RELOAD_DESC : 0u) | (reset_dev_next ? TT_BM_FLAG_RESET_STATE : 0u) |
                    (ple.enabled ? TT_BM_FLAG_RUN_PLE : 0u) | (async_ple ? TT_BM_FLAG_PLE_ASYNC : 0u) |
                    (compute_head ? TT_BM_FLAG_COMPUTE_HEAD : 0u) | (save_ckpt ? TT_BM_FLAG_SAVE_CKPT : 0u) |
                    (kv_bfp4 ? TT_BM_FLAG_KV_BFP4 : 0u) | (use_l1_gdn ? TT_BM_FLAG_L1_GDN : 0u) |
                    (trace_this ? TT_BM_FLAG_TRACE : 0u);
        samp.fill_cmd_penalties(cmd, compute_head);
        for (uint32_t u = 0u; u < B; ++u) {
            cmd.user_slot[u] = u;
            cmd.user_pos[u] = user_pos[u];
        }
        for (uint32_t r = 0u; r < rows; ++r)
            cmd.token_ids[r] = toks[r];
        first_cmd = false;
        reset_dev_next = false;

        rt.run_cmd_fast(
            cmd, st0,
            [&](uint32_t seq) {
                if (!async_ple)
                    return;
                ple_table.lookup_batch(toks.data(), B, R_u, slot_ple_prev, advance_ple, ple_flat_buf.data());
                q38bm_dev::pack_ple_tiled_rows(ple_flat_buf, rows, ple_tiled_buf);
                rt.session().write_root_l1(0u, TT_BM_L1_PLE_EMB_ADDR, ple_tiled_buf.data(),
                                           ple_tiled_buf.size() * sizeof(uint16_t));
                rt.session().write_root_l1_u32(0u, TT_BM_L1_PLE_SEQ_ADDR, seq);
            },
            45.0);
        wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    // Optional B=1 batch eval mode (TT_LAB_EVAL_FILE=<path>: GSM8K & STEM parity under greedy & sampled MTP-4!).
    if (const char *eval_path = std::getenv("TT_LAB_EVAL_FILE"); eval_path && *eval_path && B == 1u) {
        q38tok::HfBpeTokenizer tok;
        tok.load(dir + "/tokenizer.json");
        FILE *ef = std::fopen(eval_path, "r");
        if (!ef)
            throw std::runtime_error(std::string("cannot open TT_LAB_EVAL_FILE: ") + eval_path);
        std::vector<char> line(262144u);
        while (std::fgets(line.data(), int(line.size()), ef)) {
            char *t1 = std::strchr(line.data(), '\t');
            if (!t1)
                continue;
            *t1++ = '\0';
            char *t2 = std::strchr(t1, '\t');
            if (!t2)
                continue;
            *t2++ = '\0';
            const size_t mt = size_t(std::strtoul(t1, nullptr, 10));
            std::string raw(t2);
            while (!raw.empty() && (raw.back() == '\n' || raw.back() == '\r'))
                raw.pop_back();
            std::string unesc;
            for (size_t i = 0; i < raw.size(); ++i) {
                if (raw[i] == '\\' && i + 1u < raw.size() && raw[i + 1u] == 'n') {
                    unesc.push_back('\n');
                    ++i;
                } else {
                    unesc.push_back(raw[i]);
                }
            }
            std::vector<int32_t> ptoks = {248045, 846, 198};
            const std::vector<int32_t> body = tok.encode(unesc);
            ptoks.insert(ptoks.end(), body.begin(), body.end());
            ptoks.insert(ptoks.end(), {248046, 198, 248045, 74455, 198});
            reset_slot_state();
            if (ple.enabled && ple.conv_hist_addr != 0u) {
                static const std::vector<uint8_t> z_ple(46080u, 0u);
                for (size_t c = 0; c < rt.num_chips(); ++c)
                    for (uint32_t s = 0u; s < 4u; ++s)
                        rt.session().write_dram(c, s, ple.conv_hist_addr, z_ple.data(), z_ple.size());
            }
            reset_dev_next = true;
            std::vector<std::vector<int32_t>> ep = {ptoks};
            if (!greedy_exact)
                samp.reset_prompts(rt, gd, ep);
            BmStatus st{};
            double dms = 0.0;
            for (size_t i = 0; i < ptoks.size(); ++i) {
                const bool is_last = (i + 1u == ptoks.size());
                run_forward({ptoks[i]}, 1u, is_last, false, true, false, st, dms);
                if (load_mtp && !is_last) {
                    BmCmd mpc{};
                    mpc.op = TT_BM_OP_MTP_PREFILL;
                    mpc.rows = 1u;
                    mpc.batch_size = 1u;
                    mpc.rows_per_u = 1u;
                    mpc.arg0 = 1u;
                    mpc.flags = kv_bfp4 ? TT_BM_FLAG_KV_BFP4 : 0u;
                    mpc.user_slot[0] = 0u;
                    mpc.user_pos[0] = user_pos[0];
                    mpc.user_rb_slot[0] = 0u;
                    mpc.token_ids[0] = ptoks[i + 1u];
                    BmStatus mst{};
                    rt.run_cmd_fast(mpc, mst, [](uint32_t) {}, 30.0);
                }
                ++user_pos[0];
            }
            std::vector<int32_t> cur(1, st.top1_tok[0]);
            if (!greedy_exact)
                samp.sample_plain_rows(rt, gd, 1u, cur);
            std::vector<int32_t> out_ids;
            uint32_t ev_prev_rows = 1u, ev_hrow[TT_BM_MAX_BATCH]{0u};
            auto push_if_live = [&](int32_t tk) -> bool {
                if (tk == 248046 || tk == 248044 || out_ids.size() >= mt)
                    return false;
                out_ids.push_back(tk);
                return out_ids.size() < mt;
            };
            bool alive = push_if_live(cur[0]);
            while (alive) {
                if (!load_mtp) {
                    run_forward(cur, 1u, true, false, true, false, st, dms);
                    ++user_pos[0];
                    if (greedy_exact)
                        cur[0] = st.top1_tok[0];
                    else
                        samp.sample_plain_rows(rt, gd, 1u, cur);
                    alive = push_if_live(cur[0]);
                } else {
                    const uint32_t R_u = K + 1u;
                    std::vector<int32_t> draft_t(K), vtoks(R_u);
                    q38::FilteredDist qd[TT_BM_MAX_BATCH][TT_BM_MAX_MTP_K]{};
                    if (greedy_exact) {
                        BmCmd dcmd{};
                        dcmd.op = TT_BM_OP_MTP_DRAFT;
                        dcmd.rows = 1u;
                        dcmd.batch_size = 1u;
                        dcmd.rows_per_u = 1u;
                        dcmd.arg0 = K;
                        dcmd.arg1 = ev_prev_rows;
                        dcmd.flags = kv_bfp4 ? TT_BM_FLAG_KV_BFP4 : 0u;
                        dcmd.user_slot[0] = 0u;
                        dcmd.user_pos[0] = user_pos[0] - 1u;
                        dcmd.user_rb_slot[0] = ev_hrow[0];
                        dcmd.token_ids[0] = cur[0];
                        BmStatus dst{};
                        rt.run_cmd_fast(dcmd, dst, [](uint32_t) {}, 30.0);
                        for (uint32_t k = 0u; k < K; ++k)
                            draft_t[k] = dst.top1_tok[k];
                    } else {
                        samp.run_sampled_draft(rt, gd, 1u, K, ev_prev_rows, user_pos, ev_hrow, cur, kv_bfp4, draft_t,
                                               qd);
                    }
                    vtoks[0] = cur[0];
                    for (uint32_t k = 0u; k < K; ++k)
                        vtoks[1u + k] = draft_t[k];
                    run_forward(vtoks, R_u, true, true, false, false, st, dms);
                    uint32_t m_arr[TT_BM_MAX_BATCH]{};
                    std::vector<int32_t> fin(1, 0);
                    if (greedy_exact) {
                        uint32_t m = 0u;
                        while (m < K && st.top1_tok[m] == draft_t[m])
                            ++m;
                        m_arr[0] = m;
                        fin[0] = st.top1_tok[m];
                    } else {
                        samp.verify_and_accept_mtp(rt, gd, 1u, K, draft_t, qd, m_arr, fin);
                    }
                    const uint32_t m = m_arr[0], acc = m + 1u;
                    if (ple.enabled)
                        for (uint32_t r = 0u; r < acc; ++r)
                            ple_table.advance_history(uint64_t(vtoks[r]), slot_ple_prev[0]);
                    for (uint32_t k = 0u; k < m && alive; ++k)
                        alive = push_if_live(draft_t[k]);
                    if (alive)
                        alive = push_if_live(fin[0]);
                    cur[0] = fin[0];
                    user_pos[0] += acc;
                    ev_hrow[0] = m;
                    ev_prev_rows = R_u;
                    if (!alive)
                        break;
                    if (acc < R_u) {
                        BmCmd rcmd{};
                        rcmd.op = TT_BM_OP_ROLLBACK_CKPT;
                        rcmd.rows = 1u;
                        rcmd.batch_size = 1u;
                        rcmd.rows_per_u = 1u;
                        rcmd.layer_end = max_layers;
                        rcmd.arg1 = 1u;
                        rcmd.flags = use_l1_gdn ? TT_BM_FLAG_L1_GDN : 0u;
                        rcmd.user_slot[0] = 0u;
                        rcmd.user_rb_slot[0] = m;
                        BmStatus rst{};
                        rt.run_cmd_fast(rcmd, rst, [](uint32_t) {}, 30.0);
                    } else {
                        BmCmd mpc{};
                        mpc.op = TT_BM_OP_MTP_PREFILL;
                        mpc.rows = 1u;
                        mpc.batch_size = 1u;
                        mpc.rows_per_u = 1u;
                        mpc.arg0 = ev_prev_rows;
                        mpc.arg1 = 1u;
                        mpc.arg2 = ev_hrow[0] & 0xFFu;
                        mpc.flags = kv_bfp4 ? TT_BM_FLAG_KV_BFP4 : 0u;
                        mpc.user_slot[0] = 0u;
                        mpc.user_pos[0] = user_pos[0] - 2u;
                        mpc.user_rb_slot[0] = K - 1u;
                        mpc.token_ids[0] = vtoks[K];
                        BmStatus mst{};
                        rt.run_cmd_fast(mpc, mst, [](uint32_t) {}, 30.0);
                        ev_prev_rows = 1u;
                        ev_hrow[0] = 0u;
                    }
                }
            }
            std::string dec = tok.decode(out_ids);
            std::printf("EVAL\t%s\t%zu\t", line.data(), out_ids.size());
            for (char ch : dec) {
                if (ch == '\n')
                    std::fputs("\\n", stdout);
                else if (ch == '\t')
                    std::fputc(' ', stdout);
                else if (ch != '\r')
                    std::fputc(ch, stdout);
            }
            std::printf("\n");
            std::fflush(stdout);
        }
        std::fclose(ef);
        return true;
    }

    if (!greedy_exact)
        samp.reset_prompts(rt, gd, prompts);

    // 1. Prompt prefill (B x 1 steps, keeping Layer 48 MTP QSA KV cache synced for K > 0!).
    BmStatus st0{};
    double dummy_ms = 0.0;
    std::vector<int32_t> step_toks(B);
    for (size_t i = 0; i < P; ++i) {
        for (uint32_t u = 0u; u < B; ++u)
            step_toks[u] = prompts[u][i];
        const bool is_last = (i + 1u == P);
        run_forward(step_toks, 1u, is_last, false, true, false, st0, dummy_ms);
        if (load_mtp && !is_last) {
            BmCmd mpc{};
            mpc.op = TT_BM_OP_MTP_PREFILL;
            mpc.rows = B;
            mpc.batch_size = B;
            mpc.rows_per_u = 1u;
            mpc.arg0 = B;
            mpc.flags = kv_bfp4 ? TT_BM_FLAG_KV_BFP4 : 0u;
            for (uint32_t u = 0u; u < B; ++u) {
                mpc.user_slot[u] = u;
                mpc.user_pos[u] = user_pos[u];
                mpc.user_rb_slot[u] = u;
                mpc.token_ids[u] = prompts[u][i + 1u];
            }
            BmStatus mst{};
            rt.run_cmd_fast(mpc, mst, [](uint32_t) {}, 30.0);
        }
        for (uint32_t u = 0u; u < B; ++u)
            ++user_pos[u];
    }

    std::vector<std::vector<int32_t>> slot_gens(B);
    std::vector<int32_t> cur_tok(B);
    if (greedy_exact) {
        for (uint32_t u = 0u; u < B; ++u)
            cur_tok[u] = st0.top1_tok[u];
    } else {
        samp.sample_plain_rows(rt, gd, B, cur_tok);
    }
    for (uint32_t u = 0u; u < B; ++u) {
        slot_gens[u].push_back(cur_tok[u]);
    }

    // 2A. Plain Batched Decode (K == 0): B x 1!
    if (!load_mtp) {
        double sum_ms = 0.0;
        uint64_t sum_cyc = 0u, s_gr = 0u, s_gdn = 0u, s_qsa = 0u, s_moe = 0u, s_ple = 0u, s_hd = 0u, s_uniq = 0u;
        for (size_t s = 1; s < max_tokens; ++s) {
            double wms = 0.0;
            const bool tr = env_trace && (s + 1u == max_tokens);
            const auto ts0 = std::chrono::steady_clock::now();
            run_forward(cur_tok, 1u, true, false, true, tr, st0, wms);
            if (greedy_exact) {
                for (uint32_t u = 0u; u < B; ++u)
                    cur_tok[u] = st0.top1_tok[u];
            } else {
                samp.sample_plain_rows(rt, gd, B, cur_tok);
                wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            }
            sum_ms += wms;
            sum_cyc += st0.total_cycles;
            s_gr += st0.stage_cycles[0];
            s_gdn += st0.stage_cycles[1];
            s_qsa += st0.stage_cycles[2];
            s_moe += st0.stage_cycles[3];
            s_ple += st0.stage_cycles[4];
            s_hd += st0.stage_cycles[6];
            s_uniq += st0.moe_unique_experts;
            for (uint32_t u = 0u; u < B; ++u) {
                ++user_pos[u];
                slot_gens[u].push_back(cur_tok[u]);
            }
        }
        if (env_trace)
            q38bm_dev::dump_bm_trace(rt, "/tmp/qwen38_bm_trace.txt");
        const double n = double(std::max<size_t>(1u, max_tokens - 1u));
        const double avg_ms = sum_ms / n;
        const double dev_ms = (double(sum_cyc) / n) / 1350000.0;
        const uint64_t h0 = q38bm_dev::fnv1a_u64(slot_gens[0].data(), slot_gens[0].size() * sizeof(int32_t));
        uint64_t hall = 14695981039346656037ull;
        bool all_eq = true;
        for (uint32_t u = 0u; u < B; ++u) {
            const uint64_t hu = q38bm_dev::fnv1a_u64(slot_gens[u].data(), slot_gens[u].size() * sizeof(int32_t));
            if (hu != h0)
                all_eq = false;
            hall = q38bm_dev::fnv1a_u64(&hu, sizeof(hu)) ^ (hall * 1099511628211ull);
        }
        std::printf(
            "Track2 Plain B=%u (%zu steps, pos=%u, %s): wall=%.2f ms/step (%.2f tok/s/u | %.2f agg tok/s) | "
            "dev=%.2f ms (%.2f agg @1350MHz: gr=%.2f gdn=%.2f qsa=%.2f moe=%.2f[uniq=%.1f/L] ple=%.2f head=%.2f ms) | "
            "fnv64=%016llx all64=%016llx (all_eq=%s)\n",
            B, max_tokens - 1u, env_start_pos, distinct_prompts ? "distinct" : "identical", avg_ms, 1000.0 / avg_ms,
            1000.0 * double(B) / avg_ms, dev_ms, 1000.0 * double(B) / dev_ms, (double(s_gr) / n) / 1350000.0,
            (double(s_gdn) / n) / 1350000.0, (double(s_qsa) / n) / 1350000.0, (double(s_moe) / n) / 1350000.0,
            double(s_uniq) / (n * double(max_layers)), (double(s_ple) / n) / 1350000.0, (double(s_hd) / n) / 1350000.0,
            (unsigned long long)h0, (unsigned long long)hall, all_eq ? "YES" : "NO");
        if (!distinct_prompts) print_row_divergence(slot_gens, max_tokens);
        return (distinct_prompts || !greedy_exact) ? true : all_eq;
    }

    // 2B. Autonomous On-Device MTP-K Speculative Decode (B = 1..8, R = B*(K+1) <= 32)!
    uint32_t prev_rows = B;
    uint32_t h_row[TT_BM_MAX_BATCH]{};
    for (uint32_t u = 0u; u < B; ++u)
        h_row[u] = u;
    const uint32_t R_u = K + 1u;
    uint64_t total_drafted = 0u, total_accepted_drafts = 0u, total_emitted = 0u, rounds = 0u;
    double sum_draft_ms = 0.0, sum_verify_ms = 0.0, sum_rb_ms = 0.0;
    uint64_t sum_v_cyc = 0u, s_gr = 0u, s_gdn = 0u, s_qsa = 0u, s_moe = 0u, s_ple = 0u, s_hd = 0u, s_uniq = 0u;
    const auto t_mtp0 = std::chrono::steady_clock::now();

    auto min_gen = [&]() {
        size_t m = slot_gens[0].size();
        for (uint32_t u = 1u; u < B; ++u)
            m = std::min(m, slot_gens[u].size());
        return m;
    };

    while (min_gen() < max_tokens) {
        // 1. Batched K-step draft on Layer 48 (autonomous on-device if greedy, host-sampled with exact penalties if
        // T>0)!
        const auto td0 = std::chrono::steady_clock::now();
        std::vector<int32_t> draft_toks(size_t(B) * K);
        q38::FilteredDist q_draft[TT_BM_MAX_BATCH][TT_BM_MAX_MTP_K]{};
        if (greedy_exact) {
            BmCmd dcmd{};
            dcmd.op = TT_BM_OP_MTP_DRAFT;
            dcmd.rows = B;
            dcmd.batch_size = B;
            dcmd.rows_per_u = 1u;
            dcmd.arg0 = K;
            dcmd.arg1 = prev_rows;
            dcmd.flags = kv_bfp4 ? TT_BM_FLAG_KV_BFP4 : 0u;
            for (uint32_t u = 0u; u < B; ++u) {
                dcmd.user_slot[u] = u;
                dcmd.user_pos[u] = user_pos[u] - 1u;
                dcmd.user_rb_slot[u] = h_row[u];
                dcmd.token_ids[u] = cur_tok[u];
            }
            BmStatus dst{};
            rt.run_cmd_fast(dcmd, dst, [](uint32_t) {}, 30.0);
            for (uint32_t u = 0u; u < B; ++u)
                for (uint32_t k = 0u; k < K; ++k)
                    draft_toks[u * K + k] = dst.top1_tok[u * K + k];
        } else {
            samp.run_sampled_draft(rt, gd, B, K, prev_rows, user_pos, h_row, cur_tok, kv_bfp4, draft_toks, q_draft);
        }
        sum_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

        std::vector<int32_t> verify_toks(B * R_u);
        for (uint32_t u = 0u; u < B; ++u) {
            verify_toks[u * R_u + 0u] = cur_tok[u];
            for (uint32_t k = 0u; k < K; ++k)
                verify_toks[u * R_u + 1u + k] = draft_toks[u * K + k];
        }

        // 2. Batched 48-layer Verify (R = B * (K+1) <= 32) with checkpoints!
        double vms = 0.0;
        const bool tr = env_trace && (rounds == 2u);
        run_forward(verify_toks, R_u, true, true, false, tr, st0, vms);
        sum_verify_ms += vms;
        sum_v_cyc += st0.total_cycles;
        s_gr += st0.stage_cycles[0];
        s_gdn += st0.stage_cycles[1];
        s_qsa += st0.stage_cycles[2];
        s_moe += st0.stage_cycles[3];
        s_ple += st0.stage_cycles[4];
        s_hd += st0.stage_cycles[6];
        s_uniq += st0.moe_unique_experts;

        // 3. Per-user exact greedy OR lossless Leviathan/Chen speculative rejection sampling!
        uint32_t matched[TT_BM_MAX_BATCH]{}, rb_mask = 0u, n_bonus = 0u;
        uint32_t bonus_users[TT_BM_MAX_BATCH]{};
        std::vector<int32_t> final_tok(B, 0);
        if (greedy_exact) {
            for (uint32_t u = 0u; u < B; ++u) {
                uint32_t m = 0u;
                while (m < K && st0.top1_tok[u * R_u + m] == verify_toks[u * R_u + 1u + m])
                    ++m;
                matched[u] = m;
                final_tok[u] = st0.top1_tok[u * R_u + m];
            }
        } else {
            samp.verify_and_accept_mtp(rt, gd, B, K, draft_toks, q_draft, matched, final_tok);
        }
        for (uint32_t u = 0u; u < B; ++u) {
            const uint32_t m = matched[u];
            const uint32_t acc = m + 1u;
            if (ple.enabled) {
                for (uint32_t r = 0u; r < acc; ++r)
                    ple_table.advance_history(uint64_t(verify_toks[u * R_u + r]), slot_ple_prev[u]);
            }
            for (uint32_t k = 0u; k < m; ++k)
                slot_gens[u].push_back(verify_toks[u * R_u + 1u + k]);
            slot_gens[u].push_back(final_tok[u]);
            cur_tok[u] = final_tok[u];
            user_pos[u] += acc;
            h_row[u] = u * R_u + m;
            total_drafted += K;
            total_accepted_drafts += m;
            total_emitted += acc;
            if (acc < R_u)
                rb_mask |= (1u << u);
            else
                bonus_users[n_bonus++] = u;
        }
        prev_rows = B * R_u;
        ++rounds;

        if (min_gen() >= max_tokens)
            break;

        const auto tr0 = std::chrono::steady_clock::now();
        if (rb_mask != 0u) {
            BmCmd rcmd{};
            rcmd.op = TT_BM_OP_ROLLBACK_CKPT;
            rcmd.rows = 1u;
            rcmd.batch_size = B;
            rcmd.rows_per_u = 1u;
            rcmd.layer_end = max_layers;
            rcmd.arg1 = rb_mask;
            rcmd.flags = use_l1_gdn ? TT_BM_FLAG_L1_GDN : 0u;
            for (uint32_t u = 0u; u < B; ++u) {
                rcmd.user_slot[u] = u;
                rcmd.user_rb_slot[u] = (rb_mask & (1u << u)) ? matched[u] : 0xFFFFFFFFu;
            }
            BmStatus rst{};
            rt.run_cmd_fast(rcmd, rst, [](uint32_t) {}, 30.0);
        }
        if (n_bonus > 0u) {
            BmCmd mpc{};
            mpc.op = TT_BM_OP_MTP_PREFILL;
            mpc.rows = n_bonus;
            mpc.batch_size = n_bonus;
            mpc.rows_per_u = 1u;
            mpc.arg0 = prev_rows;
            mpc.arg1 = B; // save & restore ALL B users' h_row[u] into compact rows 0..B-1!
            mpc.arg2 = 0u;
            mpc.arg3 = 0u;
            for (uint32_t u = 0u; u < B; ++u) {
                if (u < 4u)
                    mpc.arg2 |= (h_row[u] & 0xFFu) << (u * 8u);
                else
                    mpc.arg3 |= (h_row[u] & 0xFFu) << ((u - 4u) * 8u);
            }
            mpc.flags = kv_bfp4 ? TT_BM_FLAG_KV_BFP4 : 0u;
            for (uint32_t bi = 0u; bi < n_bonus; ++bi) {
                const uint32_t u = bonus_users[bi];
                mpc.user_slot[bi] = u;
                mpc.user_pos[bi] = user_pos[u] - 2u;
                mpc.user_rb_slot[bi] = u * R_u + (K - 1u);
                mpc.token_ids[bi] = verify_toks[u * R_u + K];
            }
            BmStatus mst{};
            rt.run_cmd_fast(mpc, mst, [](uint32_t) {}, 30.0);
            prev_rows = B;
            for (uint32_t u = 0u; u < B; ++u)
                h_row[u] = u;
        }
        sum_rb_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
    }

    const double mtp_wall_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mtp0).count();
    if (env_trace)
        q38bm_dev::dump_bm_trace(rt, "/tmp/qwen38_bm_trace.txt");

    // Hash first `max_tokens` tokens of slot 0 (exact match vs Track 1 B=1 when B=1!) AND all B users!
    const size_t hash_n = std::min(slot_gens[0].size(), max_tokens);
    const uint64_t h0 = q38bm_dev::fnv1a_u64(slot_gens[0].data(), hash_n * sizeof(int32_t));
    uint64_t hall = 14695981039346656037ull;
    bool all_eq = true;
    for (uint32_t u = 0u; u < B; ++u) {
        const size_t un = std::min(slot_gens[u].size(), max_tokens);
        const uint64_t hu = q38bm_dev::fnv1a_u64(slot_gens[u].data(), un * sizeof(int32_t));
        if (un != hash_n || hu != h0)
            all_eq = false;
        hall = q38bm_dev::fnv1a_u64(&hu, sizeof(hu)) ^ (hall * 1099511628211ull);
    }
    if (B == 1u) {
        std::printf("Generated %zu tokens (fnv64=%016llx): [", hash_n, (unsigned long long)h0);
        for (size_t i = 0; i < hash_n; ++i)
            std::printf("%s%d", i ? ", " : "", slot_gens[0][i]);
        std::printf("]\n");
    }
    const double rn = double(std::max<uint64_t>(1u, rounds));
    const double agg_tps = 1000.0 * double(total_emitted) / mtp_wall_ms;
    const double v_dev_ms = (double(sum_v_cyc) / rn) / 1350000.0;
    std::printf("Track2 MTP-%u B=%u (%llu emitted in %llu rounds, pos=%u, %s): wall=%.2f ms/rnd (%.2f tok/s/u | "
                "%.2f agg tok/s) | accept=%.2f%% (%.2f tok/rnd/u) | draft=%.2f verify=%.2f[dev=%.2f: gr=%.2f gdn=%.2f "
                "qsa=%.2f moe=%.2f(u=%.1f) ple=%.2f head=%.2f] rb=%.2f ms | fnv64=%016llx all64=%016llx (all_eq=%s)\n",
                K, B, (unsigned long long)total_emitted, (unsigned long long)rounds, env_start_pos,
                distinct_prompts ? "distinct" : "identical", mtp_wall_ms / rn, agg_tps / double(B), agg_tps,
                100.0 * double(total_accepted_drafts) / double(std::max<uint64_t>(1u, total_drafted)),
                double(total_emitted) / (rn * double(B)), sum_draft_ms / rn, sum_verify_ms / rn, v_dev_ms,
                (double(s_gr) / rn) / 1350000.0, (double(s_gdn) / rn) / 1350000.0, (double(s_qsa) / rn) / 1350000.0,
                (double(s_moe) / rn) / 1350000.0, double(s_uniq) / (rn * double(max_layers)),
                (double(s_ple) / rn) / 1350000.0, (double(s_hd) / rn) / 1350000.0, sum_rb_ms / rn,
                (unsigned long long)h0, (unsigned long long)hall, all_eq ? "YES" : "NO");
    if (!distinct_prompts) print_row_divergence(slot_gens, max_tokens);
    return (distinct_prompts || !greedy_exact) ? true : all_eq;
}
