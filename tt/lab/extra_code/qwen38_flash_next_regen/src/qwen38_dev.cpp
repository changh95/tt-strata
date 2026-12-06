// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Real-weight Qwen3.8-Flash-Next device runner (loads TTQ + host PLE table onto 4-chip QB2 or ttsim).
#include "qwen38_dev.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "qwen38_fw.h"
#include "qwen38_math.h"
#include "qwen38_proxy.h"
#include "qwen38_runtime.h"
#include "qwen38_weights_layers.h"
#include "requant.h"

namespace q38dev {
const uint8_t brisc_qwen38_program[] = {
#include "brisc_qwen38.inc"
};
const size_t brisc_qwen38_program_size = sizeof(brisc_qwen38_program);
} // namespace q38dev

namespace {

using q38dev::brisc_qwen38_program;

uint64_t fnv1a_u64(const void *data, size_t bytes) {
    uint64_t h = 14695981039346656037ull;
    const auto *p = (const uint8_t *)data;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

std::vector<float> build_rope_table(uint32_t max_seq_len) {
    std::vector<float> tab(size_t(max_seq_len) * 64u, 0.0f);
    for (uint32_t p = 0u; p < max_seq_len; ++p) {
        for (uint32_t i = 0u; i < 32u; ++i) {
            const double inv_f = 1.0 / std::pow(1e7, double(2u * i) / 64.0);
            const double ang = double(p) * inv_f;
            tab[size_t(p) * 64u + i] = float(std::cos(ang));
            tab[size_t(p) * 64u + 32u + i] = float(std::sin(ang));
        }
    }
    return tab;
}

void upload_embeddings(q38rt::Qwen38Runtime &rt, const TtqFile &ttq, Qwen38GlobalDesc &gd) {
    const auto &re = ttq.require("model.language_model.embed_tokens.weight");
    const auto *emb = (const uint8_t *)ttq.data(re);
    constexpr uint32_t kRowBytes = TT_Q38_DIM * 2u;
    constexpr uint32_t kRowsPerCh = TT_Q38_VOCAB / 8u; // 31040
    gd.embed_dram_addr = rt.alloc_dram_all_ch(kRowsPerCh * kRowBytes);
    std::vector<uint8_t> ch_buf(size_t(kRowsPerCh) * kRowBytes);
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        for (uint32_t i = 0u; i < kRowsPerCh; ++i) {
            const uint32_t tok = i * 8u + ch;
            std::memcpy(ch_buf.data() + size_t(i) * kRowBytes, emb + size_t(tok) * kRowBytes, kRowBytes);
        }
        for (size_t c = 0; c < rt.num_chips(); ++c) {
            rt.session().write_dram(c, ch, gd.embed_dram_addr, ch_buf.data(), ch_buf.size());
        }
    }
}

void upload_global_and_mtp(q38rt::Qwen38Runtime &rt, const TtqFile &ttq, uint32_t max_seq_len, bool kv_bfp4,
                           bool load_mtp, Qwen38LayerDesc *layers, Qwen38GlobalDesc &gd) {
    const size_t nc = rt.num_chips();
    gd.max_seq_len = max_seq_len;
    gd.max_batch = 1u;
    const auto rope = build_rope_table(max_seq_len);
    gd.rope_addr = rt.alloc_dram_ch0(uint32_t(rope.size() * sizeof(float)));
    for (size_t c = 0; c < nc; ++c) {
        rt.session().write_dram(c, 0u, gd.rope_addr, rope.data(), rope.size() * sizeof(float));
    }

    gd.term_gr = q38wt::upload_gr(rt, ttq, "model.language_model.hyper_connection_mixer.", false);

    // LM head: 248320 rows = 15520 strips -> 3880 strips/chip!
    const auto &rh = ttq.require("lm_head.weight");
    const auto *hb = (const uint8_t *)ttq.data(rh);
    constexpr uint32_t kChipStrips = TT_Q38_VOCAB_PER_CHIP / 16u; // 3880
    std::vector<const uint8_t *> hp(nc);
    for (size_t c = 0; c < nc; ++c) {
        hp[c] = hb + c * kChipStrips * TT_Q38_DIM * 17u;
    }
    gd.lm_head = rt.upload_mat_strips(TT_Q38_DIM, kChipStrips, TT_Q38_WFMT_BFP8, hp);

    if (load_mtp) {
        gd.mtp_term_gr = q38wt::upload_gr(rt, ttq, "mtp.hyper_connection_mixer.", false);
        gd.mtp_pre_norm_emb = rt.alloc_dram_ch0(5120u);
        gd.mtp_pre_norm_hid = rt.alloc_dram_ch0(5120u);
        const auto *pne = (const uint16_t *)ttq.data(ttq.require("mtp.pre_fc_norm_embedding.weight"));
        const auto *pnh = (const uint16_t *)ttq.data(ttq.require("mtp.pre_fc_norm_hidden.weight"));
        for (size_t c = 0; c < nc; ++c) {
            rt.session().write_dram(c, 0u, gd.mtp_pre_norm_emb, pne, 5120u);
            rt.session().write_dram(c, 0u, gd.mtp_pre_norm_hid, pnh + c * TT_Q38_DIM, 5120u);
        }
        const auto *fce = (const uint8_t *)ttq.data(ttq.require("mtp.fc_embedding.weight"));
        const auto *fch = (const uint8_t *)ttq.data(ttq.require("mtp.fc_hidden.weight"));
        std::vector<const uint8_t *> fce_p(nc, fce), fch_p(nc, fch);
        gd.mtp_fc_emb = rt.upload_mat_strips(TT_Q38_DIM, 160u, TT_Q38_WFMT_BFP8, fce_p);
        gd.mtp_fc_hid = rt.upload_mat_strips(TT_Q38_DIM, 160u, TT_Q38_WFMT_BFP8, fch_p);

        Qwen38LayerDesc &ml = layers[48];
        ml.is_qsa = 1u;
        ml.sub_idx = 12u;
        ml.attn_gr = q38wt::upload_gr(rt, ttq, "mtp.layers.0.attn_hyper_connection.", true);
        ml.mlp_gr = q38wt::upload_gr(rt, ttq, "mtp.layers.0.mlp_hyper_connection.", true);
        q38wt::upload_qsa_weights(rt, ttq, "mtp.layers.0.", max_seq_len, kv_bfp4, ml);
        q38wt::upload_moe_weights(rt, ttq, "mtp.layers.0.", ml);
    }
}

std::vector<int32_t> parse_token_csv(const char *s) {
    std::vector<int32_t> toks;
    if (!s || !*s) {
        // Real Qwen3.8-Flash-Next chat tokens for "<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n".
        return {248045, 846, 198, 9419, 0, 248046, 198, 248045, 74455, 198};
    }
    const char *p = s;
    while (*p) {
        char *end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) {
            break;
        }
        toks.push_back(int32_t(v));
        p = (*end == ',') ? (end + 1) : end;
    }
    return toks;
}

} // namespace

bool run_qwen38_device(TtFirmwareBackend backend, const char *sim_path, const char *model_dir, const char *prompt,
                       size_t max_tokens, bool kv_bfp4, bool trace_rms, size_t bench_iters, uint32_t max_seq_len,
                       uint32_t max_layers) {
    const uint32_t env_start_pos =
        std::getenv("TT_LAB_START_POS") ? uint32_t(std::strtoul(std::getenv("TT_LAB_START_POS"), nullptr, 10)) : 0u;
    const uint32_t env_batch =
        std::getenv("TT_LAB_BATCH") ? std::clamp<uint32_t>(uint32_t(std::strtoul(std::getenv("TT_LAB_BATCH"), nullptr, 10)),
                                                           1u, TT_Q38_MAX_ROWS)
                                    : 1u;
    if (env_start_pos + uint32_t(max_tokens) + 64u > max_seq_len) {
        max_seq_len = env_start_pos + uint32_t(max_tokens) + 64u;
    }
    const std::string dir(model_dir);
    const std::string ttq_path = dir + "/model-bfp4e-bfp8d-mtp.ttq";
    const std::string ple_path = dir + "/ple-table.bin";

    const auto t_load0 = std::chrono::steady_clock::now();
    TtqFile ttq(ttq_path.c_str());
    q38wt::HostPleTable ple_table;
    ple_table.open_table(ple_path);

    q38rt::Qwen38Runtime rt;
    rt.open(backend, sim_path, 4u, brisc_qwen38_program, sizeof(brisc_qwen38_program));

    std::vector<Qwen38LayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    Qwen38GlobalDesc gd{};
    Qwen38PleDesc ple{};
    std::memset(layers.data(), 0, layers.size() * sizeof(Qwen38LayerDesc));

    upload_embeddings(rt, ttq, gd);
    const bool load_full = (max_layers >= TT_Q38_LAYERS);
    upload_global_and_mtp(rt, ttq, max_seq_len, kv_bfp4, load_full, layers.data(), gd);
    gd.max_batch = env_batch;
    if (max_layers > TT_Q38_PLE_LAYER) {
        ple = q38wt::upload_ple_weights(rt, ttq, env_batch);
    }

    uint32_t gdn_idx = 0u, qsa_idx = 0u;
    for (uint32_t l = 0u; l < max_layers && l < TT_Q38_LAYERS; ++l) {
        const std::string prefix = "model.language_model.layers." + std::to_string(l) + ".";
        Qwen38LayerDesc &ld = layers[l];
        ld.is_qsa = ((l % 4u) == 3u) ? 1u : 0u;
        ld.sub_idx = ld.is_qsa ? qsa_idx++ : gdn_idx++;
        ld.attn_gr = q38wt::upload_gr(rt, ttq, prefix + "attn_hyper_connection.", true);
        ld.mlp_gr = q38wt::upload_gr(rt, ttq, prefix + "mlp_hyper_connection.", true);
        if (ld.is_qsa) {
            q38wt::upload_qsa_weights(rt, ttq, prefix, max_seq_len, kv_bfp4, ld, env_batch);
        } else {
            q38wt::upload_gdn_weights(rt, ttq, prefix, ld, env_batch);
        }
        q38wt::upload_moe_weights(rt, ttq, prefix, ld);
    }

    for (size_t c = 0; c < rt.num_chips(); ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
    }
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    std::printf("Loaded %u layers + PLE + %s onto 4 chips in %.2f s (DRAM used: %u MiB/chip)\n", max_layers,
                load_full ? "MTP + LM head" : "LM head", load_s, rt.dram_used_mb());
    std::fflush(stdout);

    const std::vector<int32_t> prompt_toks = parse_token_csv(prompt);
    std::vector<int32_t> gen_toks;
    std::vector<float> gen_logits;
    uint32_t pos = 0u;
    bool first_cmd = true;
    std::vector<Qwen38Status> statuses(rt.num_chips());

    const bool env_lofi = std::getenv("TT_LAB_BFP8_LOFI") && std::getenv("TT_LAB_BFP8_LOFI")[0] == '1';
    const bool env_ag_bf16 = std::getenv("TT_LAB_AG_BF16") && std::getenv("TT_LAB_AG_BF16")[0] == '1';
    if (env_start_pos > 0u) {
        pos = env_start_pos;
    }
    const uint32_t extra_flags = (env_lofi ? TT_Q38_FLAG_BFP8_LOFI : 0u) | (env_ag_bf16 ? TT_Q38_FLAG_AG_BF16 : 0u);
    const auto step_chunk = [&](const int32_t *toks, uint32_t R, bool compute_head, double &wall_ms, double &ple_ms,
                                Qwen38Status &st0, bool save_ckpt = false) -> int32_t {
        const auto t_step0 = std::chrono::steady_clock::now();
        if (ple.enabled) {
            if (R == 1u) {
                uint16_t ple_vec[TT_Q38_DIM];
                ple_table.lookup_token(uint64_t(toks[0]), ple_vec);
                rt.session().write_l1(0u, rt.coord_noc(0u), TT_Q38_L1_PLE_EMB_ADDR, ple_vec,
                                      TT_Q38_DIM * sizeof(uint16_t));
            } else {
                std::vector<uint16_t> ple_tiled(160u * 8u * 16u, 0u);
                uint16_t row_vec[TT_Q38_DIM];
                for (uint32_t r = 0u; r < R; ++r) {
                    ple_table.lookup_token(uint64_t(toks[r]), row_vec);
                    for (uint32_t s = 0u; s < 160u; ++s) {
                        std::memcpy(ple_tiled.data() + (s * 8u + r) * 16u, row_vec + s * 16u, 32u);
                    }
                }
                rt.session().write_l1(0u, rt.coord_noc(0u), TT_Q38_L1_PLE_EMB_ADDR, ple_tiled.data(),
                                      ple_tiled.size() * sizeof(uint16_t));
            }
        }
        const auto t_ple1 = std::chrono::steady_clock::now();
        ple_ms = std::chrono::duration<double, std::milli>(t_ple1 - t_step0).count();
        Qwen38Cmd cmd{};
        cmd.op = TT_Q38_OP_FORWARD_FULL;
        cmd.rows = R;
        cmd.pos = pos;
        pos += R;
        cmd.layer_start = 0u;
        cmd.layer_end = max_layers;
        cmd.flags = (first_cmd ? TT_Q38_FLAG_RELOAD_DESC : 0u) | (ple.enabled ? TT_Q38_FLAG_RUN_PLE : 0u) |
                    (compute_head ? TT_Q38_FLAG_COMPUTE_HEAD : 0u) | (save_ckpt ? TT_Q38_FLAG_SAVE_CKPT : 0u) |
                    (kv_bfp4 ? TT_Q38_FLAG_KV_BFP4 : 0u) | (trace_rms ? TT_Q38_FLAG_TRACE_RMS : 0u) | extra_flags;
        for (uint32_t r = 0u; r < R; ++r) {
            cmd.token_ids[r] = toks[r];
        }
        first_cmd = false;

        rt.run_cmd(cmd, statuses, 30.0);
        wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
        st0 = statuses[0];
        return st0.top1_tok[R - 1u];
    };
    const auto step_token = [&](int32_t tok, bool compute_head, double &wall_ms, double &ple_ms,
                                Qwen38Status &st0) -> int32_t {
        return step_chunk(&tok, 1u, compute_head, wall_ms, ple_ms, st0);
    };

    const bool prefill_exact = std::getenv("TT_LAB_PREFILL_EXACT") && std::getenv("TT_LAB_PREFILL_EXACT")[0] == '1';
    const uint32_t mtp_k =
        std::getenv("TT_LAB_MTP") ? uint32_t(std::strtoul(std::getenv("TT_LAB_MTP"), nullptr, 10)) : 0u;
    uint32_t prefill_chunk = prefill_exact ? 1u : 8u;
    if (!prefill_exact && std::getenv("TT_LAB_PREFILL_CHUNK")) {
        const uint32_t v = uint32_t(std::strtoul(std::getenv("TT_LAB_PREFILL_CHUNK"), nullptr, 10));
        if (v >= 1u && v <= TT_Q38_MAX_ROWS) {
            prefill_chunk = v;
        }
    }

    const size_t total_steps = std::max(max_tokens, bench_iters);
    if (env_batch > 1u) {
        // Concurrent Batched Decode B=2..8 (independent per-slot GDN/QSA/PLE state, n-gram history & positions)!
        std::vector<int32_t> cur_toks(env_batch, prompt_toks[0]);
        std::vector<uint32_t> slot_pos(env_batch, env_start_pos);
        uint64_t slot_ple_prev[TT_Q38_MAX_BATCH][2];
        for (uint32_t r = 0u; r < env_batch; ++r) {
            slot_ple_prev[r][0] = qwen38::kEosTokenId;
            slot_ple_prev[r][1] = qwen38::kEosTokenId;
        }
        std::vector<std::vector<int32_t>> slot_gens(env_batch);
        std::vector<uint16_t> ple_tiled(160u * 8u * 16u, 0u);
        uint16_t row_vec[TT_Q38_DIM];
        const auto run_batch_step = [&](const std::vector<int32_t> &toks, bool compute_head, double &ms) {
            const auto tb0 = std::chrono::steady_clock::now();
            if (ple.enabled) {
                std::fill(ple_tiled.begin(), ple_tiled.end(), 0u);
                for (uint32_t r = 0u; r < env_batch; ++r) {
                    ple_table.lookup_token_with_prev(uint64_t(toks[r]), slot_ple_prev[r], row_vec);
                    for (uint32_t s = 0u; s < 160u; ++s) {
                        std::memcpy(ple_tiled.data() + (s * 8u + r) * 16u, row_vec + s * 16u, 32u);
                    }
                }
                rt.session().write_l1(0u, rt.coord_noc(0u), TT_Q38_L1_PLE_EMB_ADDR, ple_tiled.data(),
                                      ple_tiled.size() * sizeof(uint16_t));
            }
            Qwen38Cmd bcmd{};
            bcmd.op = TT_Q38_OP_FORWARD_FULL;
            bcmd.rows = env_batch;
            bcmd.pos = slot_pos[0];
            bcmd.layer_start = 0u;
            bcmd.layer_end = max_layers;
            bcmd.flags = (first_cmd ? TT_Q38_FLAG_RELOAD_DESC : 0u) | (ple.enabled ? TT_Q38_FLAG_RUN_PLE : 0u) |
                         (compute_head ? TT_Q38_FLAG_COMPUTE_HEAD : 0u) | TT_Q38_FLAG_BATCHED |
                         (kv_bfp4 ? TT_Q38_FLAG_KV_BFP4 : 0u) | extra_flags;
            for (uint32_t r = 0u; r < env_batch; ++r) {
                bcmd.token_ids[r] = toks[r];
                bcmd.batch_pos[r] = slot_pos[r]++;
                bcmd.batch_slot[r] = r;
            }
            first_cmd = false;
            rt.run_cmd(bcmd, statuses, 30.0);
            ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
        };
        double step_ms = 0.0;
        for (size_t i = 0; i < prompt_toks.size(); ++i) {
            std::fill(cur_toks.begin(), cur_toks.end(), prompt_toks[i]);
            run_batch_step(cur_toks, i + 1u == prompt_toks.size(), step_ms);
        }
        for (uint32_t r = 0u; r < env_batch; ++r) {
            cur_toks[r] = statuses[0].top1_tok[r];
            slot_gens[r].push_back(cur_toks[r]);
        }
        double sum_b_ms = 0.0;
        for (size_t s = 1; s < total_steps; ++s) {
            run_batch_step(cur_toks, true, step_ms);
            sum_b_ms += step_ms;
            for (uint32_t r = 0u; r < env_batch; ++r) {
                cur_toks[r] = statuses[0].top1_tok[r];
                slot_gens[r].push_back(cur_toks[r]);
            }
        }
        const uint64_t h0 = fnv1a_u64(slot_gens[0].data(), slot_gens[0].size() * sizeof(int32_t));
        bool all_agree = true;
        for (uint32_t r = 1u; r < env_batch; ++r) {
            const uint64_t hr = fnv1a_u64(slot_gens[r].data(), slot_gens[r].size() * sizeof(int32_t));
            if (hr != h0) {
                all_agree = false;
                size_t first_diff = 0;
                while (first_diff < slot_gens[0].size() && slot_gens[0][first_diff] == slot_gens[r][first_diff]) {
                    ++first_diff;
                }
                std::printf("  slot %u hash=%016llx first_diff=%zu (s0=%d s%u=%d)\n", r, (unsigned long long)hr,
                            first_diff, first_diff < slot_gens[0].size() ? slot_gens[0][first_diff] : -1, r,
                            first_diff < slot_gens[r].size() ? slot_gens[r][first_diff] : -1);
            }
        }
        const double avg_step_ms = sum_b_ms / double(std::max<size_t>(1u, total_steps - 1u));
        const double user_tps = 1000.0 / avg_step_ms;
        const double agg_tps = double(env_batch) * user_tps;
        std::printf("Batched Decode B=%u (%zu steps): %.2f ms/step | %.2f tok/s/user | %.2f agg tok/s | "
                    "fnv64=%016llx (all_slots_identical=%s)\n",
                    env_batch, total_steps - 1u, avg_step_ms, user_tps, agg_tps, (unsigned long long)h0,
                    all_agree ? "YES" : "NO");
        return all_agree;
    }

    int32_t cur_tok = 0;
    double prefill_ms = 0.0, dummy_ms = 0.0, dummy_ple = 0.0;
    Qwen38Status last_st{};
    uint32_t last_r = 1u;
    for (size_t i = 0; i < prompt_toks.size();) {
        const uint32_t R = uint32_t(std::min<size_t>(prefill_chunk, prompt_toks.size() - i));
        const bool is_last = (i + R == prompt_toks.size());
        const uint32_t chunk_pos = pos;
        cur_tok = step_chunk(&prompt_toks[i], R, is_last, dummy_ms, dummy_ple, last_st, is_last && mtp_k > 0u);
        prefill_ms += dummy_ms;
        // Prefill Layer 48 MTP QSA KV cache with (H[chunk_pos + r], emb(tok[i + r + 1])) at pos = chunk_pos + r!
        if (mtp_k > 0u && load_full) {
            const uint32_t n_mtp = is_last ? (R > 1u ? R - 1u : 0u) : R;
            if (n_mtp > 0u) {
                Qwen38Cmd mpcmd{};
                mpcmd.op = TT_Q38_OP_MTP_PREFILL;
                mpcmd.rows = n_mtp;
                mpcmd.pos = chunk_pos;
                mpcmd.layer_end = R;
                mpcmd.flags = (kv_bfp4 ? TT_Q38_FLAG_KV_BFP4 : 0u) | extra_flags;
                for (uint32_t r = 0u; r < n_mtp; ++r) {
                    mpcmd.token_ids[r] = prompt_toks[i + r + 1u];
                }
                rt.run_cmd(mpcmd, statuses, 30.0);
                if (is_last) {
                    // run_mtp_prefill restored final prompt token's H_RES into flat row 0!
                    last_r = 1u;
                }
            } else {
                last_r = R;
            }
        } else {
            last_r = R;
        }
        i += R;
    }
    if (prompt_toks.size() > 1u) {
        std::printf("Prefill (%zu toks, chunk=%u): %.2f ms (%.1f tok/s) | top1=%d logit=%.4f\n", prompt_toks.size(),
                    prefill_chunk, prefill_ms, 1000.0 * double(prompt_toks.size()) / prefill_ms, cur_tok,
                    last_st.top1_logit[(prompt_toks.size() - 1u) % prefill_chunk]);
    }

    if (mtp_k >= 1u && mtp_k <= 4u && load_full) {
        // On-Device Autonomous MTP-K Speculative Decode Loop (exact greedy verification + rollback)!
        uint32_t h_row = (last_r > 1u) ? (last_r - 1u) : 0u;
        uint32_t prev_rows = last_r;
        gen_toks.push_back(cur_tok);
        gen_logits.push_back(last_st.top1_logit[(prompt_toks.size() - 1u) % prefill_chunk]);
        uint64_t total_drafted = 0u, total_accepted_drafts = 0u, mtp_rounds = 0u;
        double sum_draft_ms = 0.0, sum_verify_ms = 0.0, sum_rb_ms = 0.0;
        const auto t_mtp0 = std::chrono::steady_clock::now();
        while (gen_toks.size() < total_steps) {
            const uint32_t rem = uint32_t(total_steps - gen_toks.size());
            const uint32_t K = std::min(mtp_k, rem > 1u ? (rem - 1u) : 1u);
            // 1. Autonomous K-step on-device MTP draft on Layer 48 starting at mtp_pos = pos - 1!
            const auto td0 = std::chrono::steady_clock::now();
            Qwen38Cmd dcmd{};
            dcmd.op = TT_Q38_OP_MTP_DRAFT;
            dcmd.rows = K;
            dcmd.pos = pos - 1u;
            dcmd.layer_start = h_row;
            dcmd.layer_end = prev_rows;
            dcmd.flags = (kv_bfp4 ? TT_Q38_FLAG_KV_BFP4 : 0u) | extra_flags;
            dcmd.token_ids[0] = cur_tok;
            rt.run_cmd(dcmd, statuses, 30.0);
            sum_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

            int32_t verify_toks[8]{};
            verify_toks[0] = cur_tok;
            for (uint32_t k = 0u; k < K; ++k) {
                verify_toks[1u + k] = statuses[0].top1_tok[k];
            }

            // 2. Verify all R = K + 1 tokens in ONE 48-layer forward pass (with recurrent checkpoints)!
            const uint32_t R = K + 1u;
            const auto tv0 = std::chrono::steady_clock::now();
            if (ple.enabled) {
                std::vector<uint16_t> ple_tiled(160u * 8u * 16u, 0u);
                uint64_t ple_saved[2];
                ple_table.save_history(ple_saved);
                uint16_t row_vec[TT_Q38_DIM];
                for (uint32_t r = 0u; r < R; ++r) {
                    ple_table.lookup_token(uint64_t(verify_toks[r]), row_vec);
                    for (uint32_t s = 0u; s < 160u; ++s) {
                        std::memcpy(ple_tiled.data() + (s * 8u + r) * 16u, row_vec + s * 16u, 32u);
                    }
                }
                // Restore pre-verify PLE n-gram history so we advance ONLY by the accepted tokens below!
                ple_table.restore_history(ple_saved);
                rt.session().write_l1(0u, rt.coord_noc(0u), TT_Q38_L1_PLE_EMB_ADDR, ple_tiled.data(),
                                      ple_tiled.size() * sizeof(uint16_t));
            }
            Qwen38Cmd vcmd{};
            vcmd.op = TT_Q38_OP_FORWARD_FULL;
            vcmd.rows = R;
            vcmd.pos = pos;
            vcmd.layer_start = 0u;
            vcmd.layer_end = max_layers;
            vcmd.flags = (ple.enabled ? TT_Q38_FLAG_RUN_PLE : 0u) | TT_Q38_FLAG_COMPUTE_HEAD |
                         TT_Q38_FLAG_SAVE_CKPT | (kv_bfp4 ? TT_Q38_FLAG_KV_BFP4 : 0u) | extra_flags;
            for (uint32_t r = 0u; r < R; ++r) {
                vcmd.token_ids[r] = verify_toks[r];
            }
            rt.run_cmd(vcmd, statuses, 30.0);
            sum_verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();

            // 3. Exact greedy acceptance check & rollback if accept <= K!
            uint32_t matched = 0u;
            while (matched < K && statuses[0].top1_tok[matched] == verify_toks[1u + matched]) {
                ++matched;
            }
            if (trace_rms && mtp_rounds < 4u) {
                std::printf("  [MTP r%llu pos=%u] draft=[%d,%d,%d] verify=[%d,%d,%d,%d] matched=%u\n",
                            (unsigned long long)mtp_rounds, pos, verify_toks[1], verify_toks[2], verify_toks[3],
                            statuses[0].top1_tok[0], statuses[0].top1_tok[1], statuses[0].top1_tok[2],
                            statuses[0].top1_tok[3], matched);
            }
            const uint32_t accept = matched + 1u; // [d_1..d_matched, v_matched]
            if (ple.enabled) {
                uint16_t adv_ple[TT_Q38_DIM];
                for (uint32_t r = 0u; r < accept; ++r) {
                    ple_table.lookup_token(uint64_t(verify_toks[r]), adv_ple);
                }
            }
            for (uint32_t k = 0u; k < matched && gen_toks.size() < total_steps; ++k) {
                gen_toks.push_back(verify_toks[1u + k]);
                gen_logits.push_back(statuses[0].top1_logit[k]);
            }
            if (gen_toks.size() < total_steps) {
                gen_toks.push_back(statuses[0].top1_tok[matched]);
                gen_logits.push_back(statuses[0].top1_logit[matched]);
            }
            cur_tok = statuses[0].top1_tok[matched];
            pos += accept;
            h_row = matched;
            prev_rows = R;
            total_drafted += K;
            total_accepted_drafts += matched;
            ++mtp_rounds;

            if (accept < R && gen_toks.size() < total_steps) {
                const auto tr0 = std::chrono::steady_clock::now();
                Qwen38Cmd rcmd{};
                rcmd.op = TT_Q38_OP_ROLLBACK_CKPT;
                rcmd.rows = 1u;
                rcmd.layer_start = matched; // restore post-row `matched` state!
                rcmd.layer_end = max_layers;
                rcmd.test_cols = matched;   // restore Layer 48 MTP tail to draft step `matched`!
                rt.run_cmd(rcmd, statuses, 30.0);
                sum_rb_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
            } else if (accept == R && gen_toks.size() < total_steps) {
                // All K drafts matched (+ bonus token)! Advance Layer 48 MTP KV by 1 step at `pos - 2`
                // with (H_backbone[row = K - 1], emb(verify_toks[K])) so Layer 48 has zero KV gap on next round!
                const auto tr0 = std::chrono::steady_clock::now();
                Qwen38Cmd mpcmd{};
                mpcmd.op = TT_Q38_OP_MTP_PREFILL;
                mpcmd.rows = 1u;
                mpcmd.pos = pos - 2u;
                mpcmd.layer_start = K - 1u; // source row of H_RES to feed into Layer 48!
                mpcmd.layer_end = R;        // prev_rows -> preserves final row `R - 1` into flat H_RES!
                mpcmd.flags = (kv_bfp4 ? TT_Q38_FLAG_KV_BFP4 : 0u) | extra_flags;
                mpcmd.token_ids[0] = verify_toks[K];
                rt.run_cmd(mpcmd, statuses, 30.0);
                h_row = 0u;
                prev_rows = 1u;
                sum_rb_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
            }
        }
        const double mtp_wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mtp0).count();
        const uint64_t tok_hash = fnv1a_u64(gen_toks.data(), gen_toks.size() * sizeof(int32_t));
        std::printf("Generated %zu tokens (fnv64=%016llx): [", gen_toks.size(), (unsigned long long)tok_hash);
        for (size_t i = 0; i < gen_toks.size(); ++i) {
            std::printf("%s%d", i ? ", " : "", gen_toks[i]);
        }
        std::printf("]\n");
        const double gen_n = double(gen_toks.size() - 1u);
        std::printf("Decode MTP-%u (%zu toks in %llu rounds): %.2f ms/tok (%.2f tok/s) | accept=%.2f%% (%.2f tok/round) "
                    "| draft=%.2f verify=%.2f rb=%.2f ms/round\n",
                    mtp_k, gen_toks.size() - 1u, (unsigned long long)mtp_rounds, mtp_wall_ms / gen_n,
                    1000.0 * gen_n / mtp_wall_ms, 100.0 * double(total_accepted_drafts) / double(total_drafted),
                    gen_n / double(mtp_rounds), sum_draft_ms / double(mtp_rounds), sum_verify_ms / double(mtp_rounds),
                    sum_rb_ms / double(mtp_rounds));
        return true;
    }

    double sum_decode_ms = 0.0, sum_ple_ms = 0.0;
    uint64_t sum_cyc = 0u, sum_gdn = 0u, sum_qsa = 0u, sum_moe = 0u, sum_ple = 0u, sum_head = 0u;
    for (size_t s = 0; s < total_steps; ++s) {
        gen_toks.push_back(cur_tok);
        gen_logits.push_back(last_st.top1_logit[0]);
        if (s + 1u == total_steps) {
            break;
        }
        double step_ms = 0.0, step_ple = 0.0;
        cur_tok = step_token(cur_tok, true, step_ms, step_ple, last_st);
        sum_decode_ms += step_ms;
        sum_ple_ms += step_ple;
        sum_cyc += last_st.total_cycles;
        sum_gdn += last_st.stage_cycles[1];
        sum_qsa += last_st.stage_cycles[2];
        sum_moe += last_st.stage_cycles[3];
        sum_ple += last_st.stage_cycles[4];
        sum_head += last_st.stage_cycles[6];
    }

    const uint64_t tok_hash = fnv1a_u64(gen_toks.data(), gen_toks.size() * sizeof(int32_t));
    std::printf("Generated %zu tokens (fnv64=%016llx): [", gen_toks.size(), (unsigned long long)tok_hash);
    for (size_t i = 0; i < gen_toks.size(); ++i) {
        std::printf("%s%d", i ? ", " : "", gen_toks[i]);
    }
    std::printf("]\n");
    if (total_steps > 1u) {
        const double n = double(total_steps - 1u);
        const double avg_ms = sum_decode_ms / n;
        const double tps = 1000.0 / avg_ms;
        constexpr double kMHz = 1350.0;
        std::printf("Decode B=1 (%zu steps): %.2f ms/tok (%.2f tok/s, host_ple=%.2f ms) | dev=%.2f ms (gdn=%.2f "
                    "qsa=%.2f moe=%.2f ple=%.2f head=%.2f ms @1350MHz)\n",
                    total_steps - 1u, avg_ms, tps, sum_ple_ms / n, (double(sum_cyc) / n) / (kMHz * 1000.0),
                    (double(sum_gdn) / n) / (kMHz * 1000.0), (double(sum_qsa) / n) / (kMHz * 1000.0),
                    (double(sum_moe) / n) / (kMHz * 1000.0), (double(sum_ple) / n) / (kMHz * 1000.0),
                    (double(sum_head) / n) / (kMHz * 1000.0));
    }
    if (trace_rms) {
        static constexpr const char *kSubNames[16] = {
            "gr_read", "gdn_mats", "gdn_rec", "gdn_norm", "gdn_out", "qsa_mats", "qsa_prep", "qsa_attn",
            "qsa_red", "qsa_gate", "moe_rtr", "moe_sh",   "moe_gu",  "moe_swi",  "moe_dn",   "moe_ar"};
        std::printf("Sub-stage ms @1350MHz:");
        for (uint32_t i = 0u; i < 16u; ++i) {
            std::printf(" %s=%.2f", kSubNames[i], last_st.trace_rms[i]);
        }
        std::printf("\n");
    }
    return true;
}
