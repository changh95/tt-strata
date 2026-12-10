// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// `qwen38-pf-check --only moe-full`: the serving prefill MoE layer (`pf_run_moe_full_layer`: router, shared expert, routed
// experts scattered by (tok, k), the K-way combine and the 4-chip reduce-scatter into `sc.rs_dst_addr`) on random BFP4
// experts, every expert's strips different on every chip and channel, against a float host reference per sampled token.
// The reference routes from the device's own router logits (host top-k + softmax). Each route's weight enters linearly, so
// the check also scores a reference whose weights are rotated by one rank: it must miss by far more than the bound, or
// the case could not see a weight that is not its own. Tokens 0..15's routed partials are also read from L1 before the
// combine and checked per (token, k, chip, half).
// Included by qwen38_pf_check.cpp inside its anonymous namespace (PfLcg, pack_and_upload_a/w, unpack_bfp4_val/unpack_bfp8_val).
#pragma once

struct MoeFullCase {
    const char *label;
    uint32_t e, k, t, valid, rtr_fmt;
    bool swi_fp8;
    bool x_bf16 = false;       // BF16 x_act (the layer's a_bfp8 = false form; serving uses BFP8)
    bool zero_experts = false; // every routed expert all zero: the output must be exactly zero
};

static inline uint64_t mf_mix(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// One BFP4 strip (16 rows x cols, 2048-column chunks of [ct*16 exponents][ct*16 rows x 8 B]): random nibbles, exponents
// 121..122 (|w| rms ~0.025, so x @ W has std ~0.75, the range real activations take, inside the FP8 SwiGLU's x64 range).
// No sign-only zero nibble (0x8): the device decodes it as inf (queue270: random nibbles gave inf partials, odd nibbles exact
// ones), and the packers never write one (requant.cpp pack_bfp_value returns 0 for a zero magnitude).
static void mf_fill_bfp4_strip(uint8_t *st, uint32_t cols, uint64_t seed) {
    uint64_t ctr = mf_mix(seed);
    for (uint32_t k0 = 0u; k0 < cols; k0 += 2048u) {
        const uint32_t ct = std::min(2048u, cols - k0) / 16u;
        uint8_t *ck = st + size_t(k0) * 9u;
        for (uint32_t i = 0u; i < ct * 16u; ++i)
            ck[i] = uint8_t(121u + uint32_t(mf_mix(ctr++) % 2u));
        uint8_t *dat = ck + ct * 16u;
        for (uint32_t i = 0u; i < ct * 128u; i += 8u) {
            const uint64_t r = mf_mix(ctr++);
            const uint64_t mag = r & 0x7777777777777777ull, sgn = r & 0x8888888888888888ull;
            const uint64_t nz = (mag | (mag >> 1) | (mag >> 2)) & 0x1111111111111111ull; // per nibble: magnitude != 0
            const uint64_t v = mag | (sgn & (nz << 3));                                  // keep the sign only there
            std::memcpy(dat + i, &v, 8u);
        }
    }
}

static void mf_unpack_bfp4_strip(const uint8_t *st, uint32_t cols, float *out16) {
    for (uint32_t k0 = 0u; k0 < cols; k0 += 2048u) {
        const uint32_t ct = std::min(2048u, cols - k0) / 16u;
        const uint8_t *ck = st + size_t(k0) * 9u;
        const uint8_t *exps = ck, *dat = ck + ct * 16u;
        for (uint32_t t = 0u; t < ct; ++t)
            for (uint32_t row = 0u; row < 16u; ++row) {
                const uint8_t e = exps[t * 16u + row];
                const uint8_t *rd = dat + (t * 16u + row) * 8u;
                for (uint32_t col = 0u; col < 16u; ++col) {
                    const uint8_t nib = (col & 1u) ? (rd[col >> 1] >> 4) : (rd[col >> 1] & 0xFu);
                    out16[size_t(row) * cols + k0 + t * 16u + col] = unpack_bfp4_val(nib, e);
                }
            }
    }
}

bool check_moe_full(q38pf_rt::Qwen38PfRuntime &rt, const MoeFullCase &mc) {
    const size_t nc = rt.num_chips();
    if (!rt.is_silicon() || nc != 4u) {
        std::printf("  [SKIP] pf-moe-full %s: needs 4 silicon chips\n", mc.label);
        return true;
    }
    const uint32_t E = mc.e, K = mc.k, T = mc.t, V = mc.valid;
    const uint32_t m_blocks = T >> 6, sm = m_blocks / 4u;
    const bool shard = (m_blocks >= 32u) && ((m_blocks & 31u) == 0u) && (V == T);
    const uint32_t rtr_nb = (E >> 6) + 1u, rtr_rows = rtr_nb * 64u;
    const uint32_t rtr_step = (mc.rtr_fmt == TT_MM_FMT_BF16) ? 8u : 16u;
    constexpr uint32_t kGuSb = TT_Q38_DIM * 9u, kPairB = 2u * kGuSb;
    const uint32_t blocks = 40u, blk_per_ch = 5u, dn_k = 640u, dn_raw = dn_k * 9u, dn_sb = q38pf_rt::align64(dn_raw);
    const uint32_t pairs_per_ch = ((E + 7u) / 8u) * 10u;

    std::vector<PfLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(PfLayerDesc));
    PfGlobalDesc gd{};
    PfPleDesc ple{};
    PfScratchDesc sc{};
    sc.x_act_addr = rt.alloc_dram_all_ch(8u << 20);
    sc.x_tok_addr = rt.alloc_dram_all_ch(4u << 20);
    sc.sub_in_addr = rt.alloc_dram_all_ch(4u << 20);
    sc.rs_src_addr = rt.alloc_dram_all_ch(4u << 20);
    sc.rs_dst_addr = rt.alloc_dram_all_ch(4u << 20);
    sc.aux_work_addr = rt.alloc_dram_all_ch(24u << 20);
    sc.aux_work_bytes = 24u << 20;
    PfLayerDesc &ld = layers[0];
    ld.router_wfmt = mc.rtr_fmt;
    ld.moe_ek = q38_pack_moe_ek(E, K);
    ld.router_mm_addr = rt.alloc_dram_all_ch(2u << 20);
    ld.sh_wfmt = TT_MM_FMT_BFP8; // zero shared expert: SiLU(0) * 0 = 0, so the output is the routed sum alone
    ld.sh_gu_mm_addr = rt.alloc_dram_all_ch(2u << 20);
    ld.sh_dn_mm_addr = rt.alloc_dram_all_ch(2u << 20);
    ld.moe_gu_dram_addr = rt.alloc_dram_all_ch(pairs_per_ch * kPairB);
    ld.moe_dn_dram_addr = rt.alloc_dram_all_ch(E * blk_per_ch * dn_sb);
    ld.host_layer_off64 = 0xFFFFFFFFu;

    // Inputs (PfLcg::next_f32 is U[-0.5, 0.5)): x ~ U[-1, 1) (BFP8 x_act, as serving), router rows ~ U[-0.12, 0.12) (logit
    // std ~2, as real router logits; queue267's std ~10 put shared-gate logits near +-40).
    PfLcg rng;
    rng.s ^= uint64_t(E) * 0x9E37u + uint64_t(K) * 0x85EBu + uint64_t(T) * 0xC2B2u + uint64_t(V);
    std::vector<float> af(size_t(T) * TT_Q38_DIM), rwf(size_t(rtr_rows) * TT_Q38_DIM, 0.0f), aq, rq;
    for (float &v : af)
        v = rng.next_f32() * 2.0f;
    for (uint32_t e = 0u; e <= E; ++e)
        for (uint32_t k = 0u; k < TT_Q38_DIM; ++k)
            rwf[size_t(e) * TT_Q38_DIM + k] = rng.next_f32() * 0.24f;
    pack_and_upload_a(rt, sc.x_act_addr, af, T, TT_Q38_DIM, 16u, !mc.x_bf16, aq);
    pack_and_upload_w(rt, ld.router_mm_addr, rwf, rtr_rows, TT_Q38_DIM, rtr_step, mc.rtr_fmt, rq);

    // Experts in the uploader's source order (qwen38_dec_weights_moe.h): gate strip c*10+s, up strip 40+c*10+s (rows
    // c*160+s*16+o), down block c*40+b (rows c*640+b*16+o, K = 640 = the 4 chips' 160 intermediate columns).
    std::vector<uint8_t> egu(size_t(E) * 80u * kGuSb), edn(size_t(E) * 160u * dn_raw);
    const uint64_t seed0 = (uint64_t(E) << 40) ^ (uint64_t(K) << 32) ^ (uint64_t(T) << 8) ^ (mc.swi_fp8 ? 1u : 0u);
    for (uint32_t e = 0u; e < E && !mc.zero_experts; ++e) {
        for (uint32_t s = 0u; s < 80u; ++s)
            mf_fill_bfp4_strip(egu.data() + (size_t(e) * 80u + s) * kGuSb, TT_Q38_DIM, seed0 ^ (uint64_t(e) << 16) ^ s);
        for (uint32_t b = 0u; b < 160u; ++b)
            mf_fill_bfp4_strip(edn.data() + (size_t(e) * 160u + b) * dn_raw, dn_k,
                               seed0 ^ (uint64_t(e) << 16) ^ (0x8000u + b));
    }
    {
        std::vector<uint8_t> gu_ch(pairs_per_ch * kPairB), dn_ch(size_t(E) * blk_per_ch * dn_sb), zero(2u << 20, 0u);
        for (uint32_t c = 0u; c < 4u; ++c) {
            rt.write_descriptors(c, layers.data(), gd, ple, sc);
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                std::fill(gu_ch.begin(), gu_ch.end(), 0u);
                for (uint32_t e = 0u; e < E; ++e) {
                    const uint32_t r = e & 7u, s0 = (ch - r * 3u) & 7u, base = (e >> 3) * 10u;
                    auto store_pair = [&](uint32_t s, uint32_t slot) {
                        uint8_t *dst = gu_ch.data() + size_t(slot) * kPairB;
                        std::memcpy(dst, egu.data() + (size_t(e) * 80u + c * 10u + s) * kGuSb, kGuSb);
                        std::memcpy(dst + kGuSb, egu.data() + (size_t(e) * 80u + 40u + c * 10u + s) * kGuSb, kGuSb);
                    };
                    store_pair(s0, base + r);
                    if (s0 == 0u) store_pair(8u, base + 8u);
                    else if (s0 == 1u) store_pair(9u, base + 9u);
                }
                std::fill(dn_ch.begin(), dn_ch.end(), 0u);
                for (uint32_t e = 0u; e < E; ++e)
                    for (uint32_t b = ch; b < blocks; b += 8u)
                        std::memcpy(dn_ch.data() + (size_t(e) * blk_per_ch + (b >> 3)) * dn_sb,
                                    edn.data() + (size_t(e) * 160u + c * 40u + b) * dn_raw, dn_raw);
                rt.session().write_dram(c, ch, ld.moe_gu_dram_addr, gu_ch.data(), gu_ch.size());
                rt.session().write_dram(c, ch, ld.moe_dn_dram_addr, dn_ch.data(), dn_ch.size());
                rt.session().write_dram(c, ch, ld.sh_gu_mm_addr, zero.data(), zero.size());
                rt.session().write_dram(c, ch, ld.sh_dn_mm_addr, zero.data(), zero.size());
            }
        }
    }

    PfCmd cmd{};
    cmd.op = TT_PF_OP_BENCH_MOE;
    cmd.seq_len = T;
    cmd.valid_len = V;
    cmd.layer_start = 0u;
    cmd.flags = TT_PF_FLAG_RELOAD_DESC;
    cmd.arg0 = 1u | (mc.x_bf16 ? 0u : 2u) | (mc.swi_fp8 ? 4u : 0u);
    std::vector<PfStatus> sts;
    rt.run_cmd(cmd, sts, 120.0);

    // The routed partials before the combine (use_l1_parts): core h (h = 0, 1) of every chip holds tokens 0..63's (lr, k)
    // outputs for its columns h * 320 .. h * 320 + 319 at ARENA + 0x84000 + (lr * 10 + k) * 640 B (BF16), as
    // pf_moe_wave_down_proj scatters them (tk_id = gm * 2 + h owns them). Tokens 0..15 here.
    constexpr uint32_t kPt = 16u;
    std::vector<uint16_t> parts(size_t(4u) * 2u * kPt * 10u * 320u);
    for (uint32_t c = 0u; c < 4u; ++c)
        for (uint32_t h = 0u; h < 2u; ++h)
            rt.session().read_l1(c, rt.session().grid(c).coords[h], TT_PF_L1_ARENA_ADDR + 0x84000u,
                                 parts.data() + (size_t(c) * 2u + h) * kPt * 10u * 320u, kPt * 10u * 640u);
    uint8_t raw0[24]{};
    rt.session().read_dram(0u, 0u, sc.rs_dst_addr, raw0, 8u);           // token 0..7's face-0 exponents (chip 0, slice 0)
    rt.session().read_dram(0u, 0u, sc.rs_dst_addr + 256u, raw0 + 8u, 16u); // token 0's first 16 face-0 values

    // The shared expert's intermediates on chip 0 (all zero with zero weights): BF16 words that are non-zero / non-finite.
    std::string inter;
    {
        auto scan = [&](const char *name, uint32_t addr, uint32_t bytes) {
            uint64_t nz = 0u, nf = 0u;
            std::vector<uint16_t> b(bytes / 2u);
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                rt.session().read_dram(0u, ch, addr, b.data(), bytes);
                for (uint16_t v : b) {
                    nz += ((v & 0x7FFFu) != 0u) ? 1u : 0u;
                    nf += ((v & 0x7F80u) == 0x7F80u) ? 1u : 0u;
                }
            }
            char buf[128];
            std::snprintf(buf, sizeof(buf), " %s %llu/%llu", name, (unsigned long long)nz, (unsigned long long)nf);
            inter += buf;
        };
        const uint32_t mpc = (m_blocks + 7u) >> 3;
        scan("sh_gu", sc.aux_work_addr + 0x110000u, mpc * 5u * 8192u);
        scan("sh_swi", sc.sub_in_addr, 4u * mpc * 10u * 2048u);
        scan("sh_dn", sc.rs_src_addr, mpc * 10u * 8192u);
    }

    // Sampled tokens: the edges, then a spread over [0, V); tokens >= V (if any) must come out zero.
    std::vector<uint32_t> toks = {0u, 1u, 63u, 64u, V - 1u};
    for (uint32_t i = 0u; toks.size() < 48u && i < 4096u; ++i) {
        const uint32_t t = uint32_t((uint64_t(i) * 2654435761ull + 977u) % V);
        if (std::find(toks.begin(), toks.end(), t) == toks.end()) toks.push_back(t);
    }
    // Rows of a fully padded 64-token block are zeroed by the combine (a partial block's tail rows are not, and need not be).
    std::vector<uint32_t> pad_toks;
    const uint32_t v64 = (V + 63u) & ~63u;
    if (v64 < T) pad_toks = {v64, T - 1u};

    // Device output rows: chip q = token quarter holds region c = chip c's 640 columns, BFP8 64x64 blocks
    // [256 B exponents (4 faces x 64 rows)][4096 B data], block ((lgm >> 3) * 10 + cb) on channel lgm & 7.
    const uint32_t sh_rs_moe = ((sm + 7u) >> 3) * 10u * 4352u;
    auto read_out = [&](uint32_t t, std::vector<float> &row) {
        row.assign(TT_Q38_DIM, 0.0f);
        const uint32_t gm = t >> 6, lr = t & 63u, q = gm / sm, lgm = gm - q * sm;
        std::vector<uint8_t> blk(4352u);
        for (uint32_t c = 0u; c < 4u; ++c)
            for (uint32_t cb = 0u; cb < 10u; ++cb) {
                rt.session().read_dram(q, lgm & 7u, sc.rs_dst_addr + c * sh_rs_moe + ((lgm >> 3) * 10u + cb) * 4352u,
                                       blk.data(), 4352u);
                for (uint32_t fc = 0u; fc < 4u; ++fc)
                    for (uint32_t cc = 0u; cc < 16u; ++cc)
                        row[c * 640u + cb * 64u + fc * 16u + cc] =
                            unpack_bfp8_val(blk[256u + (fc * 64u + lr) * 16u + cc], blk[fc * 64u + lr]);
            }
    };
    std::vector<std::vector<float>> dev(toks.size());
    for (size_t i = 0; i < toks.size(); ++i)
        read_out(toks[i], dev[i]);
    float pad_max = 0.0f;
    for (uint32_t t : pad_toks) {
        std::vector<float> r;
        read_out(t, r);
        for (float v : r) pad_max = std::max(pad_max, std::fabs(v));
    }
    // A second run (no descriptor reload) must give the same bits.
    cmd.flags = 0u;
    std::vector<PfStatus> sts2;
    rt.run_cmd(cmd, sts2, 60.0);
    bool determ = true;
    for (size_t i = 0; i < toks.size(); ++i) {
        std::vector<float> r;
        read_out(toks[i], r);
        determ = determ && (std::memcmp(r.data(), dev[i].data(), r.size() * sizeof(float)) == 0);
    }

    // Host routes from the device's router logits (shard: chip q's local blocks; else chip 0, all T rows) and, when the
    // router is sharded, the device's gathered route rows (aux + 0xA0000 + q * ch_b, 1/8 of the quarter per channel).
    auto logits_of = [&](uint32_t t, std::vector<float> &lg) {
        lg.assign(E, 0.0f);
        const uint32_t q = shard ? (t / (T / 4u)) : 0u, lt = shard ? (t - q * (T / 4u)) : t;
        const uint32_t gm = lt >> 6, lr = lt & 63u;
        std::vector<uint16_t> b(4096u);
        for (uint32_t gn = 0u; gn < E / 64u; ++gn) {
            rt.session().read_dram(q, gm & 7u, sc.aux_work_addr + ((gm >> 3) * rtr_nb + gn) * 8192u, b.data(), 8192u);
            for (uint32_t fc = 0u; fc < 4u; ++fc)
                for (uint32_t c = 0u; c < 16u; ++c)
                    lg[gn * 64u + fc * 16u + c] = q38_bf16_to_f32(b[(fc * 64u + lr) * 16u + c]);
        }
    };
    struct Route {
        uint32_t e;
        float w;
    };
    std::vector<std::vector<Route>> rts_h(toks.size()), rts_d(toks.size());
    uint32_t route_diff = 0u;
    float lg_max = 0.0f, w_top = 0.0f;
    for (size_t i = 0; i < toks.size(); ++i) {
        std::vector<float> lg;
        logits_of(toks[i], lg);
        for (float v : lg) lg_max = std::max(lg_max, std::fabs(v));
        std::vector<uint32_t> idx(E);
        for (uint32_t e = 0u; e < E; ++e) idx[e] = e;
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                          [&](uint32_t a, uint32_t b) { return (lg[a] > lg[b]) || (lg[a] == lg[b] && a < b); });
        float ew[10]{}, sum = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            ew[k] = q38_expf(lg[idx[k]] - lg[idx[0]]);
            sum += ew[k];
        }
        for (uint32_t k = 0u; k < K; ++k)
            rts_h[i].push_back({idx[k], q38_bf16_to_f32(q38_f32_to_bf16(ew[k] / sum))});
        w_top += rts_h[i][0].w / float(toks.size());
        if (shard) {
            const uint32_t t_loc = T / 4u, per = t_loc / 8u, ch_b = per * 48u + 128u;
            const uint32_t q = toks[i] / t_loc, within = toks[i] % t_loc;
            uint16_t row[24]{};
            rt.session().read_dram(0u, within / per, sc.aux_work_addr + 0x0A0000u + q * ch_b + (within % per) * 48u, row,
                                   48u);
            bool same = true;
            for (uint32_t k = 0u; k < K; ++k) {
                rts_d[i].push_back({row[k], q38_bf16_to_f32(row[10u + k])});
                const float wd = q38_bf16_to_f32(row[10u + k]), wh = rts_h[i][k].w;
                same = same && (row[k] == rts_h[i][k].e) && (std::fabs(wd - wh) <= 0.0078125f * wh + 1e-6f); // 1 BF16 ulp
            }
            route_diff += same ? 0u : 1u;
        }
    }

    // base(t, e) = down(SiLU(x_t Wg_e) * (x_t Wu_e)): a route's output before its weight (the weight enters linearly).
    auto bases_for = [&](const std::vector<std::pair<uint32_t, uint32_t>> &te, std::vector<std::vector<double>> &out) {
        out.assign(te.size(), std::vector<double>(TT_Q38_DIM, 0.0));
        std::vector<std::vector<uint32_t>> by_e(E);
        for (size_t i = 0; i < te.size(); ++i)
            if (te[i].second < E) by_e[te[i].second].push_back(uint32_t(i));
        std::vector<float> wg(size_t(40u) * 16u * TT_Q38_DIM), wu(wg.size()), wd(size_t(160u) * 16u * dn_k);
        std::vector<double> swi(dn_k);
        for (uint32_t e = 0u; e < E; ++e) {
            if (by_e[e].empty()) continue;
            for (uint32_t s = 0u; s < 40u; ++s) {
                mf_unpack_bfp4_strip(egu.data() + (size_t(e) * 80u + s) * kGuSb, TT_Q38_DIM,
                                     wg.data() + size_t(s) * 16u * TT_Q38_DIM);
                mf_unpack_bfp4_strip(egu.data() + (size_t(e) * 80u + 40u + s) * kGuSb, TT_Q38_DIM,
                                     wu.data() + size_t(s) * 16u * TT_Q38_DIM);
            }
            for (uint32_t b = 0u; b < 160u; ++b)
                mf_unpack_bfp4_strip(edn.data() + (size_t(e) * 160u + b) * dn_raw, dn_k, wd.data() + size_t(b) * 16u * dn_k);
            for (uint32_t i : by_e[e]) {
                const float *x = aq.data() + size_t(te[i].first) * TT_Q38_DIM;
                for (uint32_t j = 0u; j < dn_k; ++j) {
                    const float *g = wg.data() + size_t(j) * TT_Q38_DIM, *u = wu.data() + size_t(j) * TT_Q38_DIM;
                    double ga = 0.0, ua = 0.0;
                    for (uint32_t k = 0u; k < TT_Q38_DIM; ++k) {
                        ga += double(x[k]) * g[k];
                        ua += double(x[k]) * u[k];
                    }
                    swi[j] = ga / (1.0 + std::exp(-ga)) * ua;
                }
                for (uint32_t o = 0u; o < TT_Q38_DIM; ++o) {
                    const float *d = wd.data() + size_t(o) * dn_k;
                    double acc = 0.0;
                    for (uint32_t j = 0u; j < dn_k; ++j) acc += swi[j] * d[j];
                    out[i][o] = acc;
                }
            }
        }
    };
    auto refs_for = [&](const std::vector<std::vector<Route>> &rts, std::vector<std::vector<double>> &own,
                        std::vector<std::vector<double>> &rot) {
        own.assign(toks.size(), std::vector<double>(TT_Q38_DIM, 0.0));
        rot.assign(toks.size(), std::vector<double>(TT_Q38_DIM, 0.0));
        std::vector<std::pair<uint32_t, uint32_t>> te;
        std::vector<std::pair<uint32_t, uint32_t>> ik;
        for (size_t i = 0; i < toks.size(); ++i)
            for (uint32_t k = 0u; k < rts[i].size(); ++k) {
                te.push_back({toks[i], rts[i][k].e});
                ik.push_back({uint32_t(i), k});
            }
        std::vector<std::vector<double>> b;
        bases_for(te, b);
        for (size_t n = 0; n < te.size(); ++n) {
            const auto &rr = rts[ik[n].first];
            const double w_own = rr[ik[n].second].w, w_rot = rr[(ik[n].second + 1u) % rr.size()].w;
            for (uint32_t o = 0u; o < TT_Q38_DIM; ++o) {
                own[ik[n].first][o] += w_own * b[n][o];
                rot[ik[n].first][o] += w_rot * b[n][o];
            }
        }
    };
    auto rel_of = [&](const std::vector<float> &d, const std::vector<double> &r) {
        double e2 = 0.0, r2 = 0.0;
        for (size_t o = 0; o < r.size(); ++o) {
            e2 += (double(d[o]) - r[o]) * (double(d[o]) - r[o]);
            r2 += r[o] * r[o];
        }
        return std::sqrt(e2 / std::max(r2, 1e-30));
    };
    std::string diag;
    auto score = [&](const std::vector<std::vector<Route>> &rts, double &mx, uint32_t &worst, double &rot_med) {
        std::vector<std::vector<double>> own, rot;
        refs_for(rts, own, rot);
        mx = 0.0;
        worst = 0u;
        size_t wi = 0u;
        std::vector<double> rr;
        for (size_t i = 0; i < toks.size(); ++i) {
            const double r = rel_of(dev[i], own[i]);
            if (!(r <= mx)) { mx = r; worst = toks[i]; wi = i; }
            rr.push_back(rel_of(dev[i], rot[i]));
        }
        // The worst token: non-finite outputs, cosine and norm ratio against the reference, rel per chip slice.
        uint32_t n_nf = 0u;
        double dd = 0.0, rr2 = 0.0, dr = 0.0, rc[4]{}, ec[4]{};
        for (uint32_t o = 0u; o < TT_Q38_DIM; ++o) {
            const double d = dev[wi][o], r = own[wi][o];
            if (!std::isfinite(d)) { ++n_nf; continue; }
            dd += d * d; rr2 += r * r; dr += d * r;
            rc[o / 640u] += r * r; ec[o / 640u] += (d - r) * (d - r);
        }
        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      "        worst token %u: %u non-finite, cos %.5f, |dev|/|ref| %.4f, |ref| rms %.3e, slice rel %.2e %.2e %.2e %.2e\n",
                      worst, n_nf, dr / std::sqrt(std::max(dd * rr2, 1e-300)), std::sqrt(dd / std::max(rr2, 1e-300)),
                      std::sqrt(rr2 / TT_Q38_DIM), std::sqrt(ec[0] / std::max(rc[0], 1e-300)),
                      std::sqrt(ec[1] / std::max(rc[1], 1e-300)), std::sqrt(ec[2] / std::max(rc[2], 1e-300)),
                      std::sqrt(ec[3] / std::max(rc[3], 1e-300)));
        diag += buf;
        std::nth_element(rr.begin(), rr.begin() + rr.size() / 2, rr.end());
        rot_med = rr[rr.size() / 2];
    };
    const double bound = mc.swi_fp8 ? 0.06 : 0.02;
    // The partials of tokens 0..15: each (t, k, chip, half) against w_k * base(t, e_k) (x 64 with the FP8 SwiGLU, whose 2^-6
    // the combine undoes); a miss is also scored with a free scale (a weight that is not its own) and against the token's
    // other routes' bases (an expert that is not its own).
    std::string pdiag;
    bool parts_ok = false;
    {
        const double pscale = mc.swi_fp8 ? 64.0 : 1.0;
        std::vector<std::pair<uint32_t, uint32_t>> te;
        std::vector<float> wts;
        for (uint32_t t = 0u; t < kPt; ++t) {
            std::vector<float> lg;
            logits_of(t, lg);
            std::vector<uint32_t> idx(E);
            for (uint32_t e = 0u; e < E; ++e) idx[e] = e;
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                              [&](uint32_t a, uint32_t b) { return (lg[a] > lg[b]) || (lg[a] == lg[b] && a < b); });
            float ew[10]{}, sum = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) { ew[k] = q38_expf(lg[idx[k]] - lg[idx[0]]); sum += ew[k]; }
            for (uint32_t k = 0u; k < K; ++k) {
                te.push_back({t, idx[k]});
                wts.push_back(q38_bf16_to_f32(q38_f32_to_bf16(ew[k] / sum)));
            }
        }
        std::vector<std::vector<double>> b;
        bases_for(te, b);
        uint32_t n_ok = 0u, n_all = 0u, n_nf = 0u, n_wt = 0u, n_ex = 0u;
        double worst = 0.0, worst_sc = 0.0, worst_scale = 0.0;
        uint32_t wt_ = 0u, wk = 0u, wc = 0u, wh = 0u;
        for (uint32_t t = 0u; t < kPt; ++t)
            for (uint32_t k = 0u; k < K; ++k)
                for (uint32_t c = 0u; c < 4u; ++c)
                    for (uint32_t h = 0u; h < 2u; ++h) {
                        const uint16_t *pp = parts.data() + ((size_t(c) * 2u + h) * kPt * 10u + t * 10u + k) * 320u;
                        const double *bb = b[t * K + k].data() + c * 640u + h * 320u;
                        const double w = pscale * wts[t * K + k];
                        double e2 = 0.0, r2 = 0.0, pb = 0.0, b2 = 0.0;
                        bool fin = true;
                        for (uint32_t j = 0u; j < 320u; ++j) {
                            const double d = q38_bf16_to_f32(pp[j]);
                            if (!std::isfinite(d)) { fin = false; break; }
                            e2 += (d - w * bb[j]) * (d - w * bb[j]);
                            r2 += w * w * bb[j] * bb[j];
                            pb += d * bb[j];
                            b2 += bb[j] * bb[j];
                        }
                        ++n_all;
                        if (!fin) { ++n_nf; continue; }
                        const double rel = std::sqrt(e2 / std::max(r2, 1e-300));
                        if (rel < bound) { ++n_ok; continue; }
                        const double scale = pb / std::max(b2, 1e-300);
                        double es = 0.0;
                        for (uint32_t j = 0u; j < 320u; ++j) {
                            const double d = q38_bf16_to_f32(pp[j]) - scale * bb[j];
                            es += d * d;
                        }
                        const double rel_sc = std::sqrt(es / std::max(scale * scale * b2, 1e-300));
                        if (rel_sc < bound) ++n_wt;
                        for (uint32_t k2 = 0u; k2 < K; ++k2) {
                            if (k2 == k) continue;
                            const double *b2p = b[t * K + k2].data() + c * 640u + h * 320u;
                            double x2 = 0.0, y2 = 0.0;
                            for (uint32_t j = 0u; j < 320u; ++j) {
                                const double w2 = pscale * wts[t * K + k2];
                                const double d = q38_bf16_to_f32(pp[j]) - w2 * b2p[j];
                                x2 += d * d;
                                y2 += w2 * w2 * b2p[j] * b2p[j];
                            }
                            if (std::sqrt(x2 / std::max(y2, 1e-300)) < bound) { ++n_ex; break; }
                        }
                        if (rel > worst) { worst = rel; worst_sc = rel_sc; worst_scale = scale / std::max(w, 1e-30); wt_ = t; wk = k; wc = c; wh = h; }
                    }
        char buf[400];
        std::snprintf(buf, sizeof(buf),
                      "        partials t 0..15: %u/%u within bound, %u non-finite; misses fit by another weight %u, by another "
                      "route %u; worst rel %.3e (t %u k %u chip %u half %u; free-scale rel %.3e, scale/w %.4f)\n"
                      "        raw out chip 0 slice 0: exps t0..7 %u %u %u %u %u %u %u %u, t0 data %02x %02x %02x %02x %02x %02x %02x %02x\n",
                      n_ok, n_all, n_nf, n_wt, n_ex, worst, wt_, wk, wc, wh, worst_sc, worst_scale, raw0[0], raw0[1], raw0[2],
                      raw0[3], raw0[4], raw0[5], raw0[6], raw0[7], raw0[8], raw0[9], raw0[10], raw0[11], raw0[12], raw0[13],
                      raw0[14], raw0[15]);
        pdiag = buf;
        parts_ok = (n_ok == n_all);
    }
    double mx_h = 0.0, rot_h = 0.0, mx_d = 0.0, rot_d = 0.0;
    uint32_t worst_h = 0u, worst_d = 0u;
    score(rts_h, mx_h, worst_h, rot_h);
    if (shard && route_diff) score(rts_d, mx_d, worst_d, rot_d);
    const bool sees_wt = (K == 1u) || mc.zero_experts || (rot_h > 3.0 * bound);
    float out_max = 0.0f;
    for (const auto &r : dev)
        for (float v : r) out_max = std::max(out_max, std::isfinite(v) ? std::fabs(v) : INFINITY);
    const bool math_ok = mc.zero_experts ? (out_max == 0.0f) : (mx_h < bound);
    const bool pass = (route_diff == 0u) && math_ok && parts_ok && sees_wt && determ && (pad_max == 0.0f);
    uint32_t mcyc = 0u;
    for (const auto &s : sts2) mcyc = std::max(mcyc, s.total_cycles);
    if (mc.zero_experts) std::printf("        zero experts: max |out| %.3e (must be 0)\n", double(out_max));
    std::printf("  [%s] pf-moe-full %s: %zu tokens, max rel %.3e (token %u, bound %.2f), rotated-weight ref median rel "
                "%.3e%s | partials t 0..15 %s | route rows %s | repeat %s | pad rows %s | %.3f ms\n",
                pass ? "PASS" : "FAIL", mc.label, toks.size(), mx_h, worst_h, bound, rot_h, sees_wt ? "" : " (too close)",
                parts_ok ? "within bound" : "MISS",
                shard ? (route_diff ? "DIFF" : "exact") : "n/a", determ ? "bit-identical" : "DIFF",
                pad_toks.empty() ? "n/a" : (pad_max == 0.0f ? "zero" : "NONZERO"), double(mcyc) / 1350000.0);
    std::printf("%s%s        router logits max |l| %.3f, mean top-1 weight %.3f | chip 0 non-zero/non-finite BF16:%s\n",
                diag.c_str(), pdiag.c_str(), lg_max, w_top, inter.c_str());
    if (shard && route_diff)
        std::printf("        with the device's route rows: max rel %.3e (token %u), rotated median %.3e; %u/%zu rows differ\n",
                    mx_d, worst_d, rot_d, route_diff, toks.size());
    std::fflush(stdout);
    return pass;
}
