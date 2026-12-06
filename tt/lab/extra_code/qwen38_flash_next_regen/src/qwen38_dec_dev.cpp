// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Real-weight 48-layer Qwen3.8-Flash-Next Track 1 B=1 decode runner (`qwen38-dec-run`).
#include "qwen38_dec_dev.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "qwen38_dec_check.h"
#include "qwen38_dec_fw.h"
#include "qwen38_dec_rt.h"
#include "qwen38_dec_weights_ttq.h"
#include "qwen38_hf_tok.h"
#include "qwen38_sampler.h"
#include "qwen38_strip_mask.h"
#include "qwen38_weights.h"
#include "requant.h"

namespace {

uint64_t fnv1a_u64(const void *data, size_t bytes) {
    uint64_t h = 14695981039346656037ull;
    const auto *p = (const uint8_t *)data;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

std::vector<int32_t> parse_token_csv(const char *s) {
    if (!s || !*s) {
        return {248045, 846, 198, 9419, 0, 248046, 198, 248045, 74455, 198};
    }
    std::vector<int32_t> toks;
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

const char *wfmt_name(uint32_t wfmt) {
    if (wfmt == TT_Q38_WFMT_BFP4)
        return "bfp4";
    if (wfmt == TT_Q38_WFMT_BFP8)
        return "bfp8";
    return "bf16";
}

void dump_dec_trace(q38dec_rt::Qwen38DecRuntime &rt, const char *path) {
    FILE *f = std::fopen(path, "w");
    if (!f) {
        std::fprintf(stderr, "warning: cannot open trace output %s\n", path);
        return;
    }
    std::fprintf(f, "chip core tag arg cyc_lo cyc_hi\n");
    std::vector<uint8_t> buf(TT_DEC_L1_TRACE_BYTES);
    for (size_t c = 0; c < rt.num_chips(); ++c) {
        // Dump Root (lead 0) + leads 1..3 + helpers 0..15 (chip 0) or Root only on chips 1..3 for fast dump.
        const uint32_t n_leads = (c == 0u) ? std::min(4u, rt.num_leads()) : 1u;
        const uint32_t n_helpers = (c == 0u) ? rt.num_helpers() : 0u;
        auto dump_core = [&](uint32_t coord, uint32_t core_id) {
            DecTraceHeader hdr{};
            rt.session().read_l1(c, coord, TT_DEC_L1_TRACE_ADDR, &hdr, sizeof(hdr));
            const uint32_t cnt = std::min(hdr.count, TT_DEC_TRACE_MAX_EVENTS);
            if (cnt == 0u)
                return;
            std::vector<DecTraceEvent> evs(cnt);
            rt.session().read_l1(c, coord, TT_DEC_L1_TRACE_ADDR + sizeof(DecTraceHeader), evs.data(),
                                 cnt * sizeof(DecTraceEvent));
            for (const auto &e : evs) {
                std::fprintf(f, "%zu %u %u %u %u %u\n", c, core_id, e.tag, e.arg, e.cyc_lo, e.cyc_hi);
            }
        };
        for (uint32_t l = 0u; l < n_leads; ++l) {
            dump_core(rt.lead_coord(c, l), l);
        }
        for (uint32_t h = 0u; h < n_helpers; ++h) {
            dump_core(rt.helper_coord(c, h), rt.num_leads() + h);
        }
    }
    std::fclose(f);
    std::printf("Wrote per-core TT_LAB_TRACE to %s\n", path);
}

} // namespace

bool run_qwen38_dec_device(TtFirmwareBackend backend, const char *sim_path, const char *model_dir, const char *prompt,
                           size_t max_tokens, bool kv_bfp4, size_t bench_iters, uint32_t max_seq_len,
                           uint32_t max_layers, uint32_t router_wfmt, uint32_t sh_wfmt,
                           const q38::SamplerParams &sampler_params) {
    const uint32_t env_start_pos =
        std::getenv("TT_LAB_START_POS") ? uint32_t(std::strtoul(std::getenv("TT_LAB_START_POS"), nullptr, 10)) : 0u;
    const bool env_trace = std::getenv("TT_LAB_TRACE") && std::getenv("TT_LAB_TRACE")[0] == '1';
    const char *dump_logits_path = std::getenv("TT_LAB_DUMP_LOGITS");
    if (env_start_pos + uint32_t(max_tokens) + 64u > max_seq_len) {
        max_seq_len = env_start_pos + uint32_t(max_tokens) + 64u;
    }
    if (env_start_pos + uint32_t(max_tokens) + 16u > 262144u) {
        throw std::runtime_error("Track 1 decode requires pos < 262144 (uint16_t QSA block IDs; max 65536 blocks)");
    }
    if (max_seq_len > 262144u) {
        max_seq_len = 262144u;
    }

    const std::string dir(model_dir);
    const std::string ttq_path = dir + "/model-bfp4e-bfp8d-mtp.ttq";
    const std::string ple_path = dir + "/ple-table.bin";

    const auto t_load0 = std::chrono::steady_clock::now();
    TtqFile ttq(ttq_path.c_str());
    q38wt::HostPleTable ple_table;
    ple_table.open_table(ple_path);

    q38dec_rt::Qwen38DecRuntime rt;
    rt.open(backend, sim_path, 4u, q38dec_host::brisc_qwen38_decode_program,
            q38dec_host::brisc_qwen38_decode_program_size);

    std::vector<DecLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(DecLayerDesc));
    DecGlobalDesc gd{};
    DecPleDesc ple{};

    q38dec_wt::upload_dec_global(rt, ttq, max_seq_len, gd);
    if (dump_logits_path && *dump_logits_path) {
        const uint32_t per_ch = (gd.lm_head_strips + 7u) / 8u;
        gd.logits_dram_addr = rt.alloc_dram_all_ch(per_ch * 64u);
    }
    if (max_layers > TT_Q38_PLE_LAYER) {
        ple = q38dec_wt::upload_dec_ple(rt, ttq);
    }

    uint32_t gdn_idx = 0u, qsa_idx = 0u;
    for (uint32_t l = 0u; l < max_layers && l < TT_Q38_LAYERS; ++l) {
        const std::string prefix = "model.language_model.layers." + std::to_string(l) + ".";
        DecLayerDesc &ld = layers[l];
        ld.is_qsa = ((l % 4u) == 3u) ? 1u : 0u;
        ld.sub_idx = ld.is_qsa ? qsa_idx++ : gdn_idx++;
        ld.attn_gr = q38dec_wt::upload_dec_gr(rt, ttq, prefix + "attn_hyper_connection.", true);
        ld.mlp_gr = q38dec_wt::upload_dec_gr(rt, ttq, prefix + "mlp_hyper_connection.", true);
        if (ld.is_qsa) {
            q38dec_wt::upload_dec_qsa(rt, ttq, prefix, max_seq_len, kv_bfp4, ld);
        } else {
            q38dec_wt::upload_dec_gdn(rt, ttq, prefix, ld);
        }
        q38dec_wt::upload_dec_moe(rt, ttq, prefix, router_wfmt, sh_wfmt, ld);
    }

    for (size_t c = 0; c < rt.num_chips(); ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple);
    }
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    std::printf("Track1 Decode Loaded %uL + PLE + LM head (rtr=%s sh=%s kv=%s) in %.2f s (DRAM: %u MiB/chip)\n",
                max_layers, wfmt_name(router_wfmt), wfmt_name(sh_wfmt), kv_bfp4 ? "bfp4" : "bfp8", load_s,
                rt.dram_used_mb());
    std::fflush(stdout);

    const std::vector<int32_t> prompt_toks = parse_token_csv(prompt);
    const bool greedy_exact = sampler_params.is_greedy_exact();
    const bool use_pres = (sampler_params.presence_penalty != 0.0f);
    const bool use_rep = (sampler_params.repetition_penalty != 1.0f && sampler_params.repetition_penalty > 0.0f);
    const bool need_lse = sampler_params.needs_full_vocab_lse();
    const uint32_t pres_bits = q38_f32_to_u32(sampler_params.presence_penalty);
    const uint32_t rep_bits = q38_f32_to_u32(sampler_params.repetition_penalty);
    const uint32_t inv_rep_bits = q38_f32_to_u32(use_rep ? (1.0f / sampler_params.repetition_penalty) : 1.0f);
    const uint32_t inv_t_bits = q38_f32_to_u32(need_lse ? (1.0f / sampler_params.temperature) : 1.0f);

    q38::TokenSampler sampler(sampler_params);
    q38::ShardedStripMask gen_mask, ctx_mask;
    if (use_pres || use_rep) {
        gen_mask.init(rt.num_chips(), gd.lm_head_strips, 1u);
        ctx_mask.init(rt.num_chips(), gd.lm_head_strips, 1u);
    }
    uint32_t dirty_gen[4]{}, dirty_ctx[4]{};
    int32_t pending_mask_tok = -1;

    auto reset_sampling_state = [&](const std::vector<int32_t> &ptoks) {
        sampler.reset(sampler_params.seed ? sampler_params.seed : 0x9E3779B97F4A7C15ULL);
        pending_mask_tok = -1;
        std::memset(dirty_gen, 0, sizeof(dirty_gen));
        std::memset(dirty_ctx, 0, sizeof(dirty_ctx));
        if (use_pres) {
            gen_mask.clear_and_upload_all(rt.session(), gd.gen_mask_dram_addr);
        }
        if (use_rep) {
            ctx_mask.clear_and_upload_all(rt.session(), gd.ctx_mask_dram_addr);
        }
        for (int32_t pt : ptoks) {
            sampler.observe_prompt(pt);
            if (use_rep) {
                ctx_mask.set_and_write(rt.session(), gd.ctx_mask_dram_addr, 0u, pt, dirty_ctx);
            }
        }
        if (use_rep) {
            ctx_mask.flush_dirty(rt.session(), gd.ctx_mask_dram_addr, dirty_ctx);
        }
    };

    std::vector<int32_t> gen_toks;
    uint32_t pos = env_start_pos;
    bool reset_next = true;
    bool reload_next = true;
    auto step_token = [&](int32_t tok, bool compute_head, bool trace_this, bool dump_this, double &wall_ms,
                          double &ple_ms, DecStatus &st0) -> int32_t {
        const auto t0 = std::chrono::steady_clock::now();
        const bool async_ple = (ple.enabled && max_layers > TT_Q38_PLE_LAYER);
        auto flush_pending_mask = [&]() {
            if (pending_mask_tok >= 0) {
                if (use_pres) {
                    gen_mask.set_and_write(rt.session(), gd.gen_mask_dram_addr, 0u, pending_mask_tok, dirty_gen);
                    gen_mask.flush_dirty(rt.session(), gd.gen_mask_dram_addr, dirty_gen);
                }
                if (use_rep) {
                    ctx_mask.set_and_write(rt.session(), gd.ctx_mask_dram_addr, 0u, pending_mask_tok, dirty_ctx);
                    ctx_mask.flush_dirty(rt.session(), gd.ctx_mask_dram_addr, dirty_ctx);
                }
                pending_mask_tok = -1;
            }
        };
        if (!async_ple) {
            flush_pending_mask();
        }
        DecCmd cmd{};
        cmd.op = TT_DEC_OP_FORWARD_FULL;
        cmd.pos = pos++;
        cmd.layer_start = 0u;
        cmd.layer_end = max_layers;
        cmd.token_id = tok;
        cmd.flags = (reload_next ? TT_DEC_FLAG_RELOAD_DESC : 0u) | (reset_next ? TT_DEC_FLAG_RESET_STATE : 0u) |
                    (ple.enabled ? TT_DEC_FLAG_RUN_PLE : 0u) | (async_ple ? TT_DEC_FLAG_PLE_ASYNC : 0u) |
                    (compute_head ? TT_DEC_FLAG_COMPUTE_HEAD : 0u) | (kv_bfp4 ? TT_DEC_FLAG_KV_BFP4 : 0u) |
                    (trace_this ? TT_DEC_FLAG_TRACE : 0u) | (dump_this ? TT_DEC_FLAG_DUMP_LOGITS : 0u) |
                    ((compute_head && !greedy_exact) ? TT_DEC_FLAG_NEED_TOP32 : 0u) |
                    ((compute_head && use_pres) ? TT_DEC_FLAG_PEN_PRESENCE : 0u) |
                    ((compute_head && use_rep) ? TT_DEC_FLAG_PEN_REPETITION : 0u) |
                    ((compute_head && need_lse) ? TT_DEC_FLAG_NEED_LSE : 0u);
        cmd.arg0 = pres_bits;
        cmd.arg1 = rep_bits;
        cmd.arg2 = inv_rep_bits;
        cmd.arg3 = inv_t_bits;
        reload_next = false;
        reset_next = false;
        ple_ms = 0.0;
        rt.run_cmd_fast(
            cmd, st0,
            [&](uint32_t seq) {
                if (async_ple) {
                    const auto tp0 = std::chrono::steady_clock::now();
                    flush_pending_mask(); // Happens-before Layer 1 PLE_SEQ_ADDR -> guaranteed visible before LM Head!
                    uint16_t ple_vec[TT_Q38_DIM];
                    ple_table.lookup_token(uint64_t(tok), ple_vec);
                    rt.session().write_root_l1(0u, TT_DEC_L1_PLE_EMB_ADDR, ple_vec, TT_Q38_DIM * sizeof(uint16_t));
                    rt.session().write_root_l1_u32(0u, TT_DEC_L1_PLE_SEQ_ADDR, seq);
                    ple_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                }
            },
            30.0);
        int32_t out_tok = st0.top1_tok;
        if (compute_head && !greedy_exact) {
            const q38::LsePair lse{need_lse && st0.lse_s > 0.0f, st0.lse_m, st0.lse_s};
            out_tok = sampler.sample(st0.top32, lse, use_pres || use_rep);
            if (use_pres || use_rep) {
                pending_mask_tok = out_tok;
            }
        }
        wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return out_tok;
    };

    auto read_dumped_logits = [&](std::vector<float> &out) {
        const uint32_t strips_ch = (gd.lm_head_strips + 7u) / 8u;
        out.assign(TT_Q38_VOCAB, 0.0f);
        std::vector<float> ch_buf(strips_ch * 16u);
        for (size_t c = 0; c < rt.num_chips(); ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                rt.session().read_dram(c, ch, gd.logits_dram_addr, ch_buf.data(), ch_buf.size() * sizeof(float));
                for (uint32_t q = 0u; q < strips_ch; ++q) {
                    const uint32_t s = q * 8u + ch;
                    if (s < gd.lm_head_strips) {
                        std::memcpy(out.data() + (c * gd.lm_head_strips + s) * 16u, ch_buf.data() + q * 16u, 64u);
                    }
                }
            }
        }
    };

    // Optional batch eval mode (TT_LAB_EVAL_FILE=<path>: lines of "<id>\t<max_toks>\t<prompt_text_with_\\n>").
    if (const char *eval_path = std::getenv("TT_LAB_EVAL_FILE"); eval_path && *eval_path) {
        q38tok::HfBpeTokenizer tok;
        tok.load(dir + "/tokenizer.json");
        FILE *ef = std::fopen(eval_path, "r");
        if (!ef) {
            throw std::runtime_error(std::string("cannot open TT_LAB_EVAL_FILE: ") + eval_path);
        }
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
            pos = 0u;
            reset_next = true;
            ple_table.reset_history();
            if (!greedy_exact) {
                reset_sampling_state(ptoks);
            }
            double dms = 0.0, dpms = 0.0;
            DecStatus st{};
            int32_t cur = 0;
            for (size_t i = 0; i < ptoks.size(); ++i) {
                cur = step_token(ptoks[i], i + 1u == ptoks.size(), false, false, dms, dpms, st);
            }
            std::vector<int32_t> out_ids;
            for (size_t s = 0; s < mt; ++s) {
                if (cur == 248046 || cur == 248044)
                    break;
                out_ids.push_back(cur);
                if (s + 1u == mt)
                    break;
                cur = step_token(cur, true, false, false, dms, dpms, st);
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

    // Optional teacher-forced multi-token logit dump (TT_LAB_DUMP_TEACHER_TOKS=<csv>).
    if (const char *tf_csv = std::getenv("TT_LAB_DUMP_TEACHER_TOKS");
        tf_csv && *tf_csv && dump_logits_path && *dump_logits_path && gd.logits_dram_addr != 0u) {
        const std::vector<int32_t> tf_toks = parse_token_csv(tf_csv);
        FILE *lf = std::fopen(dump_logits_path, "wb");
        if (!lf)
            throw std::runtime_error("cannot open TT_LAB_DUMP_LOGITS");
        double dms = 0.0, dpms = 0.0;
        DecStatus st{};
        std::vector<float> lbuf;
        for (size_t i = 0; i < prompt_toks.size(); ++i) {
            const bool is_last = (i + 1u == prompt_toks.size());
            (void)step_token(prompt_toks[i], is_last, false, is_last, dms, dpms, st);
        }
        read_dumped_logits(lbuf);
        std::fwrite(lbuf.data(), sizeof(float), lbuf.size(), lf);
        for (size_t i = 0; i < tf_toks.size(); ++i) {
            (void)step_token(tf_toks[i], true, false, true, dms, dpms, st);
            read_dumped_logits(lbuf);
            std::fwrite(lbuf.data(), sizeof(float), lbuf.size(), lf);
        }
        std::fclose(lf);
        std::printf("Dumped %zu x %u teacher-forced FP32 logits to %s\n", tf_toks.size() + 1u, TT_Q38_VOCAB,
                    dump_logits_path);
        return true;
    }

    if (!greedy_exact) {
        reset_sampling_state(prompt_toks);
    }
    int32_t cur_tok = 0;
    double dummy_ms = 0.0, dummy_ple = 0.0;
    DecStatus last_st{};
    for (size_t i = 0; i < prompt_toks.size(); ++i) {
        const bool is_last = (i + 1u == prompt_toks.size());
        cur_tok = step_token(prompt_toks[i], is_last, false, is_last && dump_logits_path && *dump_logits_path, dummy_ms,
                             dummy_ple, last_st);
    }
    if (dump_logits_path && *dump_logits_path && gd.logits_dram_addr != 0u) {
        std::vector<float> full_logits;
        read_dumped_logits(full_logits);
        if (FILE *lf = std::fopen(dump_logits_path, "wb")) {
            std::fwrite(full_logits.data(), sizeof(float), full_logits.size(), lf);
            std::fclose(lf);
            std::printf("Dumped %zu FP32 logits to %s (top1=%d logit=%.6f)\n", full_logits.size(), dump_logits_path,
                        last_st.top1_tok, last_st.top1_logit);
        }
    }

    const size_t total_steps = std::max(max_tokens, bench_iters);
    double sum_ms = 0.0, sum_ple = 0.0;
    uint64_t sum_cyc = 0u, sum_gr = 0u, sum_gdn = 0u, sum_qsa = 0u, sum_moe = 0u, sum_ple_c = 0u, sum_head = 0u;
    for (size_t s = 0; s < total_steps; ++s) {
        gen_toks.push_back(cur_tok);
        if (s + 1u == total_steps) {
            break;
        }
        const bool trace_this = env_trace && (s + 2u == total_steps);
        double wms = 0.0, pms = 0.0;
        cur_tok = step_token(cur_tok, true, trace_this, false, wms, pms, last_st);
        sum_ms += wms;
        sum_ple += pms;
        sum_cyc += last_st.total_cycles;
        sum_gr += last_st.stage_cycles[0];
        sum_gdn += last_st.stage_cycles[1];
        sum_qsa += last_st.stage_cycles[2];
        sum_moe += last_st.stage_cycles[3];
        sum_ple_c += last_st.stage_cycles[4];
        sum_head += last_st.stage_cycles[6];
    }

    if (env_trace) {
        dump_dec_trace(rt, "/tmp/qwen38_dec_trace.txt");
    }

    const uint64_t tok_hash = fnv1a_u64(gen_toks.data(), gen_toks.size() * sizeof(int32_t));
    std::printf("Generated %zu tokens (fnv64=%016llx): [", gen_toks.size(), (unsigned long long)tok_hash);
    for (size_t i = 0; i < gen_toks.size(); ++i) {
        std::printf("%s%d", i ? ", " : "", gen_toks[i]);
    }
    std::printf("]\n");
    if (total_steps > 1u) {
        const double n = double(total_steps - 1u);
        const double avg_ms = sum_ms / n;
        const double dev_ms = (double(sum_cyc) / n) / 1350000.0;
        std::printf("Track1 Decode B=1 (%zu steps, pos=%u): wall=%.2f ms/tok (%.2f tok/s, host_ple=%.2f ms) | "
                    "dev=%.2f ms (%.2f tok/s @1350MHz: gr=%.2f gdn=%.2f qsa=%.2f moe=%.2f ple=%.2f head=%.2f ms)\n",
                    total_steps - 1u, env_start_pos, avg_ms, 1000.0 / avg_ms, sum_ple / n, dev_ms, 1000.0 / dev_ms,
                    (double(sum_gr) / n) / 1350000.0, (double(sum_gdn) / n) / 1350000.0,
                    (double(sum_qsa) / n) / 1350000.0, (double(sum_moe) / n) / 1350000.0,
                    (double(sum_ple_c) / n) / 1350000.0, (double(sum_head) / n) / 1350000.0);
    }
    return true;
}
