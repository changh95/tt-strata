// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dedicated Track 3 Single-Copy TP4 Prefill CLI (`qwen38-pf-run`):
// - Loads ONE single copy of the 17.0 GB/chip BFP4 routed experts + 64-row BFP8/BFP4 dense weights from TTQ
// - Runs chunked (`T=2048` or `4096`) 48-layer + PLE + LM Head + optional Layer-48 MTP prefill on 480c Blackhole QB2
// - Supports seamless zero-copy handoff into Track 1 (`t1`) and Track 2 (`t2`, `t2-mtp4`), multi-run medians,
//   full 248,320-vocab logits dump (for exact KLD check), and 5-needle recall up to 128K!
#include "qwen38_pf_dev.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "qwen38_hf_tok.h"
#include "qwen38_pf_handoff_run.h"

namespace {

static const uint8_t kPfBriscBin[] = {
#include "brisc_qwen38_prefill.inc"
};
static const uint8_t kPfTrisc0Bin[] = {
#include "trisc0_pf.inc"
};
static const uint8_t kPfTrisc1Bin[] = {
#include "trisc1_pf.inc"
};
static const uint8_t kPfTrisc2Bin[] = {
#include "trisc2_pf.inc"
};
static const uint8_t kT1DecBin[] = {
#include "brisc_qwen38_decode.inc"
};
static const uint8_t kT2BmBin[] = {
#include "brisc_qwen38_batch_mtp.inc"
};

std::vector<int32_t> parse_csv_tokens(const char *csv) {
    std::vector<int32_t> out;
    const char *p = csv;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\t' || *p == '\n')
            ++p;
        if (!*p)
            break;
        char *end = nullptr;
        long v = std::strtol(p, &end, 10);
        if (end == p)
            break;
        out.push_back(int32_t(v));
        p = end;
    }
    return out;
}

// Build a realistic 5-needle haystack of exact target token count (`target_toks >= 512`) using the same 5 passcodes
// as Track 1's eval (`ALPHA=7492, BRAVO=3185, CHARLIE=9041, DELTA=6273, ECHO=5841`), placed at 10/30/50/70/90%!
std::vector<int32_t> build_5needle_prompt(const q38tok::HfBpeTokenizer &tok, uint32_t target_toks) {
    static const char *kNeedles[5] = {
        "\n[ARCHIVE RECORD] Secret verification code ALPHA is 7492.\n",
        "\n[ARCHIVE RECORD] Secret verification code BRAVO is 3185.\n",
        "\n[ARCHIVE RECORD] Secret verification code CHARLIE is 9041.\n",
        "\n[ARCHIVE RECORD] Secret verification code DELTA is 6273.\n",
        "\n[ARCHIVE RECORD] Secret verification code ECHO is 5841.\n",
    };
    static const char *kFiller =
        "The alpine meteorological station logged steady barometric readings across the northern ridge while "
        "maintenance engineers inspected telemetry relays, solar inverters, and backup lithium packs for winter. ";
    const std::string hdr =
        "<|im_start|>user\nRead the following archive notes carefully and remember the five secret verification codes "
        "(ALPHA, BRAVO, CHARLIE, DELTA, ECHO).\n";
    const std::string q =
        "\nList all five secret verification codes in exact format ALPHA=XXXX, BRAVO=XXXX, CHARLIE=XXXX, DELTA=XXXX, "
        "ECHO=XXXX.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";

    const auto hdr_t = tok.encode(hdr);
    const auto q_t = tok.encode(q);
    const auto fil_t = tok.encode(kFiller);
    std::vector<int32_t> n_t[5];
    size_t n_sum = 0u;
    for (int i = 0; i < 5; ++i) {
        n_t[i] = tok.encode(kNeedles[i]);
        n_sum += n_t[i].size();
    }
    const size_t fixed = hdr_t.size() + q_t.size() + n_sum;
    const size_t fill_tot = (target_toks > fixed) ? (size_t(target_toks) - fixed) : 0u;
    const size_t seg[6] = {fill_tot / 10u, fill_tot / 5u, fill_tot / 5u, fill_tot / 5u, fill_tot / 5u,
                           fill_tot - (fill_tot / 10u) - 4u * (fill_tot / 5u)};
    std::vector<int32_t> out;
    out.reserve(fixed + fill_tot + 64u);
    auto append = [&](const std::vector<int32_t> &v) { out.insert(out.end(), v.begin(), v.end()); };
    auto append_fill = [&](size_t cnt) {
        while (cnt > 0u) {
            const size_t take = std::min(cnt, fil_t.size());
            out.insert(out.end(), fil_t.begin(), fil_t.begin() + ptrdiff_t(take));
            cnt -= take;
        }
    };
    append(hdr_t);
    for (int i = 0; i < 5; ++i) {
        append_fill(seg[i]);
        append(n_t[i]);
    }
    append_fill(seg[5]);
    append(q_t);
    return out;
}

struct PfPlePrepBuf {
    std::vector<uint16_t> flat;
    std::vector<uint8_t> cbs[4][8];
    size_t ch_bytes = 0u;
};

// Zero-copy direct-to-tiled persistent 16-thread `BmFastPleTable` lookup (ZERO 20 MB flat copy, ZERO thread spawn!).
void prepare_chunk_ple_emb(size_t nc, uint32_t seq_len, uint32_t valid_len, const int32_t *chunk_toks,
                           q38bm_dev::BmFastPleTable &fast_ple, uint64_t ple_prev[2], PfPlePrepBuf &buf) {
    const uint32_t t_loc = seq_len / uint32_t(nc), sm = t_loc >> 6, ch_slots = (sm + 7u) >> 3;
    buf.ch_bytes = size_t(ch_slots) * 40u * TT_MM_BF16_BLOCK_BYTES;
    uint8_t *cbs[4][8]{};
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            auto &cb = buf.cbs[c][ch];
            if (cb.size() != buf.ch_bytes)
                cb.assign(buf.ch_bytes, 0u);
            cbs[c][ch] = cb.data();
        }
    }
    fast_ple.lookup_seq_tiled(chunk_toks, valid_len, seq_len, nc, ple_prev, cbs);
}

// 4-chip parallel BAR4 WC DRAM upload of prepared PLE chunk embeddings + PCIe WC flush + L1 ready signal!
void write_chunk_ple_emb(q38pf_rt::Qwen38PfRuntime &rt, const PfScratchDesc &sc, const PfPlePrepBuf &buf,
                         uint32_t ready_seq = 0u) {
    const size_t nc = rt.num_chips();
    auto do_chip = [&](size_t c) {
        for (uint32_t ch = 0u; ch < 8u; ++ch)
            rt.session().write_dram(c, ch, sc.ple_emb_addr, buf.cbs[c][ch].data(), buf.ch_bytes);
        if (ready_seq != 0u && buf.ch_bytes >= 4u) {
            uint32_t dummy = 0u;
            for (uint32_t ch = 0u; ch < 8u; ++ch)
                rt.session().read_dram(c, ch, sc.ple_emb_addr + buf.ch_bytes - 4u, &dummy, 4u); // Flush ALL 8 BAR4 WC channels!
        }
    };
    if (nc == 1u || !rt.is_silicon()) {
        for (size_t c = 0; c < nc; ++c)
            do_chip(c);
    } else {
        std::vector<std::thread> ths;
        std::vector<std::exception_ptr> excs(nc);
        ths.reserve(nc);
        for (size_t c = 0; c < nc; ++c)
            ths.emplace_back([&, c]() {
                try {
                    do_chip(c);
                } catch (...) {
                    excs[c] = std::current_exception();
                }
            });
        for (auto &t : ths)
            t.join();
        for (size_t c = 0; c < nc; ++c)
            if (excs[c])
                std::rethrow_exception(excs[c]);
    }
    if (ready_seq != 0u) {
        for (size_t c = 0; c < nc; ++c)
            rt.session().write_root_l1_u32(c, TT_PF_L1_PLE_READY_ADDR, ready_seq);
    }
}

} // namespace

bool run_qwen38_pf_device(const Qwen38PfRunOpts &opts) {
    if (!opts.model_dir || !*opts.model_dir)
        throw std::runtime_error("qwen38-pf-run requires --model-dir DIR");
    const std::string dir(opts.model_dir);
    const std::string ho(opts.handoff ? opts.handoff : "none");
    const bool use_t2 = (ho == "t2" || ho == "t2-mtp4");
    const bool use_mtp4 = (ho == "t2-mtp4");
    const bool use_t1 = (ho == "t1");
    const uint32_t chunk_sz = (opts.chunk_size == 4096u) ? 4096u : 2048u;

    q38tok::HfBpeTokenizer tok;
    tok.load(dir + "/tokenizer.json");
    std::vector<int32_t> prompt_toks;
    if (opts.needle_test) {
        prompt_toks = build_5needle_prompt(tok, opts.prompt_tokens ? opts.prompt_tokens : 2600u);
    } else if (opts.tokens_csv && *opts.tokens_csv) {
        prompt_toks = parse_csv_tokens(opts.tokens_csv);
    } else if (opts.prompt_file && *opts.prompt_file) {
        std::ifstream ifs(opts.prompt_file);
        std::ostringstream oss;
        oss << ifs.rdbuf();
        prompt_toks = tok.encode(oss.str());
    } else if (opts.prompt && *opts.prompt) {
        prompt_toks = tok.encode(opts.prompt);
    } else {
        const std::string seed =
            "Tenstorrent Blackhole QuietBox2 runs four 120-core chips with 8 GDDR6 channels per chip and 128 GB "
            "total memory. Dedicated single-copy TP4 prefill shares routed BFP4 experts with Track 1 and Track 2. ";
        const auto base = tok.encode(seed);
        const uint32_t target = opts.prompt_tokens ? opts.prompt_tokens : 2048u;
        prompt_toks.reserve(target);
        while (prompt_toks.size() < target)
            prompt_toks.push_back(base[prompt_toks.size() % base.size()]);
    }
    if (prompt_toks.empty())
        throw std::runtime_error("empty prompt");

    const uint32_t prompt_len = uint32_t(prompt_toks.size());
    const uint32_t need_seq = prompt_len + uint32_t(opts.max_tokens);
    if (need_seq > 262140u)
        throw std::runtime_error("prompt_len + max_tokens exceeds uint16 KV block limit (262140)");
    const uint32_t max_seq =
        opts.max_seq_len ? opts.max_seq_len : std::min(262140u, std::max(4096u, ((need_seq + 255u) & ~255u)));
    if (max_seq < need_seq || max_seq > 262140u)
        throw std::runtime_error("--max-seq-len must be in [prompt_len + max_tokens, 262140]");
    const uint32_t max_layers = std::min(opts.max_layers, uint32_t(TT_Q38_LAYERS));

    const auto t_load0 = std::chrono::steady_clock::now();
    TtqFile ttq((dir + "/model-bfp4e-bfp8d-mtp.ttq").c_str());
    q38wt::HostPleTable ple_table;
    if (use_t1 || use_t2)
        ple_table.open_table(dir + "/ple-table.bin");
    q38bm_dev::BmFastPleTable fast_ple;
    fast_ple.open_table(dir + "/ple-table.bin", 16u);

    q38pf_rt::Qwen38PfRuntime rt;
    rt.open(opts.backend, opts.sim_path, (opts.backend == TtFirmwareBackend::silicon) ? 4u : 1u, kPfBriscBin,
            sizeof(kPfBriscBin), kPfTrisc0Bin, sizeof(kPfTrisc0Bin), kPfTrisc1Bin, sizeof(kPfTrisc1Bin), kPfTrisc2Bin,
            sizeof(kPfTrisc2Bin));

    const bool use_fused_gr =
        (rt.num_chips() == 4u && rt.num_cores() == TT_PF_MAX_CORES && chunk_sz <= 4096u) ||
        (chunk_sz <= 64u && rt.num_cores() >= 8u);
    std::vector<PfLayerDesc> pf_layers(TT_Q38_TOTAL_LAYERS);
    std::memset(pf_layers.data(), 0, pf_layers.size() * sizeof(PfLayerDesc));
    uint32_t gdn_i = 0u, qsa_i = 0u;
    for (uint32_t l = 0u; l < max_layers; ++l) {
        const std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
        PfLayerDesc &ld = pf_layers[l];
        ld.is_qsa = ((l % 4u) == 3u) ? 1u : 0u;
        ld.sub_idx = ld.is_qsa ? (qsa_i++) : (gdn_i++);
        ld.attn_gr = q38pf_wt::upload_pf_gr(rt, ttq, pfx + "attn_hyper_connection.", true, 0u, use_fused_gr);
        ld.mlp_gr = q38pf_wt::upload_pf_gr(rt, ttq, pfx + "mlp_hyper_connection.", true, 0u, use_fused_gr);
        if (ld.is_qsa)
            q38pf_wt::upload_pf_qsa(rt, ttq, pfx, max_seq, ld, true);
        else
            q38pf_wt::upload_pf_gdn(rt, ttq, pfx, ld, true);
        q38pf_wt::upload_pf_moe(rt, ttq, pfx, TT_Q38_WFMT_BFP8, TT_Q38_WFMT_BFP4, ld, true, use_t2);
    }
    PfGlobalDesc pf_gd{};
    PfPleDesc pf_ple = q38pf_wt::upload_pf_ple(rt, ttq);
    q38pf_wt::upload_pf_global_and_mtp(rt, ttq, max_seq, use_mtp4, pf_gd, pf_layers[48]);
    if (opts.dump_logits && *opts.dump_logits) {
        const uint32_t per_ch = (pf_gd.lm_head_strips + 7u) >> 3;
        pf_gd.logits_dram_addr = rt.alloc_dram_all_ch(per_ch * 64u);
    }
    PfScratchDesc pf_sc = q38pf_wt::alloc_pf_scratch(rt, chunk_sz);

    // Optional zero-copy handoff descriptors (uploads dense strips ONLY — ZERO routed-expert duplication!).
    std::vector<DecLayerDesc> dec_layers;
    DecGlobalDesc dec_gd{};
    DecPleDesc dec_ple{};
    std::vector<BmLayerDesc> bm_layers;
    BmGlobalDesc bm_gd{};
    BmPleDesc bm_ple{};
    if (use_t1)
        q38pf_ho::populate_t1_from_pf(rt, ttq, max_layers, max_seq, pf_layers, pf_gd, pf_ple, dec_layers, dec_gd, dec_ple);
    else if (use_t2)
        q38pf_ho::populate_t2_from_pf(rt, ttq, max_layers, max_seq, use_mtp4, pf_layers, pf_gd, pf_ple, pf_layers[48],
                                      bm_layers, bm_gd, bm_ple);

    for (size_t c = 0; c < rt.num_chips(); ++c)
        rt.write_descriptors(c, pf_layers.data(), pf_gd, pf_ple, pf_sc);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    std::printf("Track3 Prefill Loaded %uL (handoff=%s chunk=%u max_seq=%u) in %.2f s (DRAM: %u MiB/chip = %.2f GiB)\n",
                max_layers, ho.c_str(), chunk_sz, max_seq, load_s, rt.dram_used_mb(),
                double(rt.dram_used_mb()) / 1024.0);
    std::fflush(stdout);

    std::vector<double> wall_runs, dev_runs, ple_up_runs;
    int32_t last_top1 = 0;
        std::vector<std::array<uint64_t, 12>> run_st, run_c1, run_c2, run_c3;
        std::vector<std::array<uint64_t, 8>> run_md;
        std::array<uint64_t, 12> sum_st{}, sum_c1{}, sum_c2{}, sum_c3{};
        std::array<uint64_t, 8> sum_md{};
    const size_t n_runs = std::max<size_t>(1u, opts.runs);
    uint64_t ple_prev[2]{qwen38::kEosTokenId, qwen38::kEosTokenId};
    PfPlePrepBuf ple_bufs[2];
    bool reload_desc = true;
    const uint32_t align_t = 256u;
    auto chunk_seq = [&](uint32_t pos) {
        const uint32_t vl = std::min(chunk_sz, prompt_len - pos);
        return std::max(align_t, ((vl + align_t - 1u) / align_t) * align_t);
    };
    for (size_t run = 0; run < n_runs; ++run) {
        ple_prev[0] = qwen38::kEosTokenId;
        ple_prev[1] = qwen38::kEosTokenId;
        double run_ple_ms = 0.0;
        uint64_t run_cyc = 0u;
        sum_st.fill(0u);
        sum_c1.fill(0u);
        sum_c2.fill(0u);
        sum_c3.fill(0u);
        sum_md.fill(0u);
        const auto tw0 = std::chrono::steady_clock::now();
        std::thread next_ple_th;
        std::exception_ptr next_ple_exc;
        auto join_next_ple = [&]() {
            if (next_ple_th.joinable())
                next_ple_th.join();
        };
        uint32_t cur_slot = 0u;
        const bool async_ple = (rt.num_chips() >= 1u) && (max_layers > 0u);
        bool cmd_waiting_ple = false;
        try {
            for (uint32_t pos0 = 0u; pos0 < prompt_len; pos0 += chunk_sz) {
                const uint32_t valid_len = std::min(chunk_sz, prompt_len - pos0);
                const uint32_t seq_len = chunk_seq(pos0);
                const bool is_first = (pos0 == 0u), is_last = (pos0 + valid_len >= prompt_len);
                std::vector<uint32_t> tk(seq_len + 16u, 0u);
                for (uint32_t i = 0u; i < valid_len; ++i)
                    tk[i] = uint32_t(prompt_toks[pos0 + i]);
                if (!is_last)
                    tk[valid_len] = uint32_t(prompt_toks[pos0 + valid_len]);
                for (size_t c = 0; c < rt.num_chips(); ++c) {
                    rt.session().write_dram(c, 0u, pf_sc.tokens_dram_addr, tk.data(), tk.size() * 4u);
                    uint32_t dummy = 0u;
                    rt.session().read_dram(c, 0u, pf_sc.tokens_dram_addr + (tk.size() - 1u) * 4u, &dummy, 4u); // Flush BAR4 WC before BAR0 start_cmd!
                }

                PfCmd cmd{};
                cmd.op = TT_PF_OP_FORWARD_CHUNK;
                cmd.pos0 = pos0;
                cmd.seq_len = seq_len;
                cmd.valid_len = valid_len;
                cmd.layer_start = 0u;
                cmd.layer_end = max_layers;
                cmd.flags = (reload_desc ? TT_PF_FLAG_RELOAD_DESC : 0u) | (is_first ? TT_PF_FLAG_RESET_STATE : 0u) |
                            TT_PF_FLAG_RUN_PLE | (async_ple ? TT_PF_FLAG_PLE_ASYNC : 0u) |
                            (is_last ? TT_PF_FLAG_COMPUTE_HEAD : 0u) |
                            ((is_last && opts.dump_logits && *opts.dump_logits) ? TT_PF_FLAG_DUMP_LOGITS : 0u) |
                            (use_mtp4 ? TT_PF_FLAG_MTP_PREFILL : 0u) |
                            ((use_mtp4 && !is_last) ? TT_PF_FLAG_MTP_HAS_NEXT : 0u);
                reload_desc = false;

                // Clear stale L1 ready flag from any prior process/run before launching Layer 0!
                if (async_ple) {
                    for (size_t c = 0; c < rt.num_chips(); ++c)
                        rt.session().write_root_l1_u32(c, TT_PF_L1_PLE_READY_ADDR, 0u);
                }
                // Start silicon Layer 0 IMMEDIATELY (`t = 0.05 ms`!), then prepare+upload PLE while Layer 0 runs (~4-6 ms)!
                const uint32_t cmd_seq = rt.start_cmd(cmd);
                cmd_waiting_ple = async_ple;
                const auto tp0 = std::chrono::steady_clock::now();
                if (is_first) {
                    prepare_chunk_ple_emb(rt.num_chips(), seq_len, valid_len, prompt_toks.data(), fast_ple, ple_prev,
                                          ple_bufs[cur_slot]);
                } else {
                    join_next_ple();
                    if (next_ple_exc) std::rethrow_exception(next_ple_exc);
                }
                write_chunk_ple_emb(rt, pf_sc, ple_bufs[cur_slot], async_ple ? cmd_seq : 0u);
                cmd_waiting_ple = false;
                run_ple_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

                // Overlap NEXT chunk's CPU PLE lookup + face-tiling with THIS chunk's silicon execution!
                const uint32_t next_pos = pos0 + chunk_sz;
                const uint32_t next_slot = cur_slot ^ 1u;
                if (next_pos < prompt_len) {
                    const uint32_t nvl = std::min(chunk_sz, prompt_len - next_pos);
                    const uint32_t nseq = chunk_seq(next_pos);
                    next_ple_exc = nullptr;
                    next_ple_th = std::thread([&, next_pos, nvl, nseq, next_slot]() {
                        try {
                            prepare_chunk_ple_emb(rt.num_chips(), nseq, nvl, prompt_toks.data() + next_pos, fast_ple,
                                                  ple_prev, ple_bufs[next_slot]);
                        } catch (...) {
                            next_ple_exc = std::current_exception();
                        }
                    });
                }

                std::vector<PfStatus> st;
                rt.wait_cmd(cmd_seq, cmd.op, st, 30.0);
#if defined(TT_PF_WITH_FLASH_PROBE)
                // tt-strata Q-L U2-0: every core's flash counters for this chunk's QSA layers -> CSV (TT_PF_FLASH_PROBE_OUT).
                if (const char *fp_out = std::getenv("TT_PF_FLASH_PROBE_OUT"); fp_out && *fp_out) {
                    static FILE *fp_csv = nullptr;
                    if (!fp_csv) {
                        fp_csv = std::fopen(fp_out, "w");
                        if (!fp_csv) throw std::runtime_error(std::string("cannot write ") + fp_out);
                        std::fprintf(fp_csv, "pos0,valid_len,chip,worker,layer,busy,union_blks,kv_wait,tiles\n");
                    }
                    for (size_t c = 0; c < rt.num_chips(); ++c) {
                        const TtQb2ChipGrid &g = rt.session().grid(c);
                        const uint32_t g_cols = uint32_t(g.cols.size());
                        for (uint32_t ci = 0u; ci < rt.num_cores(); ++ci) {
                            const uint32_t coord = g.cols[ci % g_cols] | (g.rows[ci / g_cols] << 6);
                            uint32_t rec[12u * 4u]{};
                            rt.session().read_l1(c, coord, TT_PF_L1_STATUS_ADDR + 0x200u, rec, sizeof(rec));
                            for (uint32_t l = 0u; l < 12u; ++l)
                                if (rec[l * 4u] != 0u)
                                    std::fprintf(fp_csv, "%u,%u,%zu,%u,%u,%u,%u,%u,%u\n", pos0, valid_len, c, ci, l, rec[l * 4u],
                                                 rec[l * 4u + 1u], rec[l * 4u + 2u], rec[l * 4u + 3u]);
                        }
                    }
                    std::fflush(fp_csv);
                }
#endif
                uint32_t max_c = 0u;
                for (const auto &s : st)
                    if (s.total_cycles > max_c) max_c = s.total_cycles;
                run_cyc += max_c;
                for (int k = 0; k < 12; ++k) {
                    sum_st[k] += st[0].stage_cycles[k];
                    if (st.size() >= 4u) {
                        sum_c1[k] += st[1].stage_cycles[k];
                        sum_c2[k] += st[2].stage_cycles[k];
                        sum_c3[k] += st[3].stage_cycles[k];
                    }
                }
                if (st.size() >= 4u) {
                    sum_md[0] += st[1].stage_cycles[11]; // ext
                    sum_md[1] += st[1].diag0;            // gath
                    sum_md[2] += st[1].diag1;            // wait_w
                    sum_md[3] += st[2].stage_cycles[10]; // comp
                    sum_md[4] += st[2].stage_cycles[11]; // tr_wr
                    sum_md[5] += st[2].diag0;            // dn_gath
                    sum_md[6] += st[2].diag1;            // dn_comp
                    sum_md[7] += st[3].stage_cycles[11]; // dn_wr
                }
                if (is_last)
                    last_top1 = st[0].top1_tok;
                cur_slot = next_slot;
            }
            join_next_ple();
            if (next_ple_exc) std::rethrow_exception(next_ple_exc);
        } catch (...) {
            join_next_ple();
            if (cmd_waiting_ple) {
                rt.session().hold_all_brisc();
            }
            throw;
        }
        const double w_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        wall_runs.push_back(w_ms);
        dev_runs.push_back(double(run_cyc) / 1350e3);
        ple_up_runs.push_back(run_ple_ms);
        run_st.push_back(sum_st);
        run_c1.push_back(sum_c1);
        run_c2.push_back(sum_c2);
        run_c3.push_back(sum_c3);
        run_md.push_back(sum_md);
        std::printf("  run %zu/%zu: prompt=%u wall=%.2f ms (%.1f tok/s) dev1350=%.2f ms (ple_host_ovl=%.2f ms) top1=%d "
                    "[gr=%.1f gdn=%.1f qsa=%.1f moe=%.1f]\n",
                    run + 1u, n_runs, prompt_len, w_ms, double(prompt_len) * 1000.0 / w_ms, double(run_cyc) / 1350e3,
                    run_ple_ms, last_top1, double(sum_st[1]) / 1350e3, double(sum_st[2]) / 1350e3,
                    double(sum_st[3]) / 1350e3, double(sum_st[4]) / 1350e3);
        std::fflush(stdout);
    }
    std::vector<size_t> ord(n_runs);
    for (size_t i = 0; i < n_runs; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return wall_runs[a] < wall_runs[b]; });
    const size_t mi = ord[n_runs / 2u];
    const double med_w = wall_runs[mi], med_d = dev_runs[mi];
    const auto &mst = run_st[mi], &mc1 = run_c1[mi], &mc2 = run_c2[mi], &mc3 = run_c3[mi];
    const auto &mmd = run_md[mi];
    std::printf("MEDIAN prompt=%u chunk=%u: wall=%.2f ms (%.1f tok/s) dev1350=%.2f ms (%.1f tok/s) ple_host_ovl=%.2f ms "
                "[emb=%.2f gr=%.2f(p1=%.2f mm=%.2f sf=%.2f ag=%.2f) gdn=%.2f qsa=%.2f moe=%.2f ple=%.2f head=%.2f mtp=%.2f]\n",
                prompt_len, chunk_sz, med_w, double(prompt_len) * 1000.0 / med_w, med_d,
                double(prompt_len) * 1000.0 / med_d, ple_up_runs[mi], double(mst[0]) / 1350e3,
                double(mst[1]) / 1350e3, double(mst[8]) / 1350e3, double(mst[9]) / 1350e3,
                double(mst[10]) / 1350e3, double(mst[11]) / 1350e3, double(mst[2]) / 1350e3,
                double(mst[3]) / 1350e3, double(mst[4]) / 1350e3, double(mst[5]) / 1350e3,
                double(mst[6]) / 1350e3, double(mst[7]) / 1350e3);
    if (rt.num_chips() >= 4u) {
        std::printf("  SUB MoE: rtr=%.1f xt=%.1f grp=%.1f sh(gu=%.1f sf+ag=%.1f dn=%.1f) gu=%.1f gu_ag=%.1f dn=%.1f comb=%.1f comb_ag=%.1f\n",
                    double(mc1[0]) / 1350e3, double(mc1[1]) / 1350e3, double(mc1[2]) / 1350e3,
                    double(mc1[3]) / 1350e3, double(mc1[4]) / 1350e3, double(mc1[5]) / 1350e3,
                    double(mc1[6]) / 1350e3, double(mc1[7]) / 1350e3, double(mc1[8]) / 1350e3,
                    double(mc1[9]) / 1350e3, double(mc1[10]) / 1350e3);
        std::printf("  SUB GR : hc=%.1f p1=%.1f inv=%.1f p2=%.1f dn=%.1f p3=%.1f mc=%.1f up=%.1f p5=%.1f ag=%.1f\n",
                    double(mc2[0]) / 1350e3, double(mc2[1]) / 1350e3, double(mc2[2]) / 1350e3,
                    double(mc2[3]) / 1350e3, double(mc2[4]) / 1350e3, double(mc2[5]) / 1350e3,
                    double(mc2[6]) / 1350e3, double(mc2[7]) / 1350e3, double(mc2[8]) / 1350e3,
                    double(mc2[9]) / 1350e3);
        std::printf("  SUB GDN: proj=%.1f conv=%.1f prep=%.1f rec=%.1f norm=%.1f out+rs=%.1f | QSA: proj=%.1f prep=%.1f idx=%.1f flash=%.1f out+rs=%.1f\n",
                    double(mc3[0]) / 1350e3, double(mc3[1]) / 1350e3, double(mc3[2]) / 1350e3,
                    double(mc3[3]) / 1350e3, double(mc3[4]) / 1350e3, double(mc3[5]) / 1350e3,
                    double(mc3[6]) / 1350e3, double(mc3[7]) / 1350e3, double(mc3[8]) / 1350e3,
                    double(mc3[9]) / 1350e3, double(mc3[10]) / 1350e3);
        std::printf("  DIAG MoE(root): ext=%.1f gath=%.1f wtW=%.1f comp=%.1f trWr=%.1f | dg=%.1f dc=%.1f dw=%.1f\n",
                    double(mmd[0]) / 1350e3, double(mmd[1]) / 1350e3, double(mmd[2]) / 1350e3,
                    double(mmd[3]) / 1350e3, double(mmd[4]) / 1350e3, double(mmd[5]) / 1350e3,
                    double(mmd[6]) / 1350e3, double(mmd[7]) / 1350e3);
    }

    if (opts.dump_logits && *opts.dump_logits && pf_gd.logits_dram_addr != 0u) {
        const uint32_t per_ch = (pf_gd.lm_head_strips + 7u) >> 3;
        std::vector<float> full(TT_Q38_VOCAB, 0.0f), cb(per_ch * 16u);
        for (size_t c = 0; c < rt.num_chips(); ++c)
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                rt.session().read_dram(c, ch, pf_gd.logits_dram_addr, cb.data(), cb.size() * 4u);
                for (uint32_t q = 0u; q < per_ch; ++q) {
                    const uint32_t s = q * 8u + ch;
                    if (s < pf_gd.lm_head_strips)
                        std::memcpy(full.data() + (c * pf_gd.lm_head_strips + s) * 16u, cb.data() + q * 16u, 64u);
                }
            }
        if (FILE *lf = std::fopen(opts.dump_logits, "wb")) {
            std::fwrite(full.data(), sizeof(float), full.size(), lf);
            std::fclose(lf);
            std::printf("Dumped %zu FP32 logits to %s (top1=%d logit=%.6f)\n", full.size(), opts.dump_logits,
                        last_top1, full[size_t(last_top1)]);
        }
    }

    if (use_t1 || use_t2) {
        ple_table.restore_history(ple_prev);
        q38pf_ho::HandoffResult hr =
            use_t1 ? q38pf_ho::run_handoff_t1(rt, kT1DecBin, sizeof(kT1DecBin), dec_layers, dec_gd, dec_ple, max_layers,
                                              prompt_len, last_top1, opts.max_tokens, ple_table)
                   : q38pf_ho::run_handoff_t2(rt, kT2BmBin, sizeof(kT2BmBin), bm_layers, bm_gd, bm_ple,
                                              pf_gd.handoff_hres_addr, max_layers, prompt_len, last_top1,
                                              opts.max_tokens, use_mtp4, ple_table);
        const std::string out_text = tok.decode(hr.gen_toks);
        std::printf("HANDOFF(%s): switch=%.2f ms decode=%.2f ms (%.2f tok/s, toks=%zu", ho.c_str(), hr.switch_ms,
                    hr.decode_ms, hr.tok_s, hr.gen_toks.size());
        if (use_mtp4)
            std::printf(", accept=%.1f%%, %.2f tok/rnd", hr.mtp_accept_pct, hr.mtp_tok_per_round);
        std::printf(")\n");
        if (use_t2) { // tt-strata Q-L B3-0: the hand-off commands' device status
            q38pf_ho::print_handoff_diag(ho.c_str(), use_mtp4 ? "verify" : "forward", hr.diag.forward, hr.diag.layers);
            q38pf_ho::print_handoff_diag(ho.c_str(), "draft", hr.diag.draft, 4u); // per draft step (K = 4)
            q38pf_ho::print_handoff_diag(ho.c_str(), "rollback+mtp_prefill", hr.diag.other, 1u);
        }
        std::printf("OUTPUT: %s\n", out_text.c_str());
        if (opts.needle_test) {
            static const char *kCodes[5] = {"7492", "3185", "9041", "6273", "5841"};
            int found = 0;
            for (int i = 0; i < 5; ++i)
                if (out_text.find(kCodes[i]) != std::string::npos)
                    ++found;
            std::printf("5-NEEDLE RECALL (prompt=%u, handoff=%s): %d/5 %s\n", prompt_len, ho.c_str(), found,
                        (found == 5) ? "PASS" : "FAIL");
            return found == 5;
        }
    }
    return true;
}
