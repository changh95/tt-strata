// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Step 2 Component Verification Gates for `qwen38-pf-check` (`pf-gr`, `pf-gdn`):
// - `pf-gr`: sequence-sharded GR Write (from 4-shard RS) + RMSNorm + down + SiLU + up + Mix + DRAM8-AG
// - `pf-gdn`: chunked WY (`C=32`) HiFi3 TF32 GDN vs exact sequential FP32 `expm1` decode ref + `conv_hist` + padding!
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "qwen38_math.h"
#include "qwen38_pf_weights.h"

namespace q38pf_chk {

// Shared packing helpers declared in `qwen38_pf_check.cpp` (passed via lambdas/templates so zero header duplication).
template <typename Rng, typename PackA, typename PackW>
bool check_gr_gate(q38pf_rt::Qwen38PfRuntime &rt, PackA pack_a, PackW pack_w) {
    const bool sil = rt.is_silicon();
    const size_t nc = rt.num_chips();
    // On 4-chip sim: T=256 (T_loc=64 = 1 M-block/chip); on 1-chip sim: T=64; on silicon: T=2048 (T_loc=512)!
    const uint32_t T = sil ? 2048u : uint32_t(nc) * 64u;
    const uint32_t valid_len = T - 5u; // Exercise non-multiple-of-64 padding mask!
    const uint32_t t_loc = T / uint32_t(nc);
    const uint32_t sm = t_loc >> 6;
    const uint32_t ch_slots = (sm + 7u) >> 3;

    std::vector<PfLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(PfLayerDesc));
    PfGlobalDesc gd{};
    PfPleDesc ple{};
    PfScratchDesc sc{};
    sc.hres_addr = rt.alloc_dram_all_ch(ch_slots * 160u * 8192u);
    sc.norm_res_addr = rt.alloc_dram_all_ch(ch_slots * 160u * 8192u);
    sc.gr_ctrl_addr = rt.alloc_dram_all_ch(0x140000u);
    sc.gr_up_addr = rt.alloc_dram_all_ch(ch_slots * 160u * 8192u);
    sc.x_act_addr = rt.alloc_dram_all_ch(uint32_t(nc) * ch_slots * 40u * 8192u);
    sc.rs_src_addr = rt.alloc_dram_all_ch(uint32_t(nc) * ch_slots * 40u * 8192u);
    sc.rs_dst_addr = rt.alloc_dram_all_ch(uint32_t(nc) * ch_slots * 40u * 8192u);

    const bool use_fused = (nc == 4u && rt.num_cores() == TT_PF_MAX_CORES && sm <= 16u) ||
                           (sm <= 1u && rt.num_cores() >= 8u);
    PfGrDesc &gr = layers[0].attn_gr;
    gr.hc_norm_addr = rt.alloc_dram_all_ch(5120u);
    gr.down_n_blocks = 6u | (use_fused ? 0x100u : 0u);
    gr.down_mm_addr = rt.alloc_dram_all_ch(6u * 640u * 1088u);

    Rng rng;
    std::vector<uint16_t> hc_w(4u * TT_Q38_DIM);
    for (auto &v : hc_w)
        v = q38_f32_to_bf16(rng.next_f32() * 0.2f);
    std::vector<float> down_f(384u * 10240u, 0.0f), up_f(10240u * 320u, 0.0f), dq, uq;
    for (uint32_t r = 0u; r < 324u; ++r)
        for (uint32_t k = 0u; k < 10240u; ++k)
            down_f[size_t(r) * 10240u + k] = rng.next_f32() * 0.04f;
    for (float &v : up_f)
        v = rng.next_f32() * 0.12f;
    pack_w(rt, gr.down_mm_addr, down_f, 384u, 10240u, 40u, TT_MM_FMT_BFP8, dq);
    if (use_fused) {
        std::vector<std::vector<uint8_t>> up_raw(640u, std::vector<uint8_t>(320u * 17u));
        std::vector<const uint8_t *> up_p(640u);
        for (uint32_t st = 0u; st < 640u; ++st) {
            pack_bfp8_qstrip(up_f.data() + size_t(st) * 16u * 320u, 320u, up_raw[st].data());
            up_p[st] = up_raw[st].data();
        }
        uq = up_f;
        gr.up_mm_addr = q38pf_wt::upload_gr_fused_up(rt, up_p);
    } else {
        gr.up_mm_addr = rt.alloc_dram_all_ch(20u * 20u * 1088u);
        pack_w(rt, gr.up_mm_addr, up_f, 10240u, 320u, 20u, TT_MM_FMT_BFP8, uq);
    }

    // Upload H_res[4][T][2560] FP32 sequence-sharded across chips!
    std::vector<float> hres(4u * size_t(T) * TT_Q38_DIM);
    for (float &v : hres)
        v = rng.next_f32() * 0.6f;
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple, sc);
        std::vector<uint16_t> hblk_bf(4096u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            rt.session().write_dram(c, s, gr.hc_norm_addr, hc_w.data() + s * TT_Q38_DIM, 5120u);
            for (uint32_t lgm = 0u; lgm < sm; ++lgm) {
                for (uint32_t gn = 0u; gn < 40u; ++gn) {
                    for (uint32_t fc = 0u; fc < 4u; ++fc)
                        for (uint32_t r = 0u; r < 64u; ++r) {
                            const uint32_t tg = uint32_t(c) * t_loc + (lgm << 6) + r;
                            const float *sp = hres.data() + (size_t(s) * T + tg) * TT_Q38_DIM + (gn * 4u + fc) * 16u;
                            uint16_t *dp = hblk_bf.data() + (fc * 64u + r) * 16u;
                            for (uint32_t l = 0u; l < 16u; ++l) dp[l] = q38_f32_to_bf16(sp[l]);
                        }
                    rt.session().write_dram(c, lgm & 7u,
                                            sc.hres_addr + (((lgm >> 3) * 160u) + s * 40u + gn) * 8192u, hblk_bf.data(),
                                            8192u);
                }
            }
        }
    }

    PfCmd cmd{};
    cmd.op = TT_PF_OP_GR_TEST;
    cmd.seq_len = T;
    cmd.valid_len = valid_len;
    cmd.layer_start = 0u;
    cmd.arg0 = 0u;
    cmd.flags = TT_PF_FLAG_RELOAD_DESC;
    std::vector<PfStatus> sts;
    rt.run_cmd(cmd, sts, 60.0);
    if (sil) {
        cmd.flags = 0u;
        rt.run_cmd(cmd, sts, 60.0);
    }
    uint32_t mc = 0u;
    for (const auto &s : sts)
        mc = std::max(mc, s.total_cycles);
    const double ms = double(mc) / 1350000.0;

    // Verify 4 sampled tokens across all chips (including valid_len-1 and padded token valid_len!) against exact CPU ref!
    const uint32_t check_toks[4] = {0u, t_loc - 1u, valid_len - 1u, T - 1u};
    const uint32_t x_ch_sh = ch_slots * 40u * 8192u;
    double sq_err = 0.0, sq_ref = 0.0, inj_err = 0.0, inj_ref_sq = 0.0;
    for (uint32_t tg : check_toks) {
        std::vector<float> nrm(10240u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            const float *hr = hres.data() + (size_t(s) * T + tg) * TT_Q38_DIM;
            double sq = 0.0;
            for (uint32_t d = 0u; d < TT_Q38_DIM; ++d)
                sq += double(hr[d]) * double(hr[d]);
            const float ir = float(1.0 / std::sqrt(sq / double(TT_Q38_DIM) + 1e-6));
            for (uint32_t d = 0u; d < TT_Q38_DIM; ++d)
                nrm[s * TT_Q38_DIM + d] =
                    q38_bf16_to_f32(q38_f32_to_bf16(hr[d] * ir * (1.0f + q38_bf16_to_f32(hc_w[s * TT_Q38_DIM + d]))));
        }
        std::vector<float> ctrl(320u, 0.0f), up(10240u, 0.0f);
        float inj_r[4]{};
        for (uint32_t r = 0u; r < 324u; ++r) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < 10240u; ++k)
                acc += double(nrm[k]) * double(dq[size_t(r) * 10240u + k]);
            if (r < 320u) {
                const float v = float(acc) * 0.25f;
                ctrl[r] = q38_bf16_to_f32(q38_f32_to_bf16(v * q38_sigmoid(v)));
            } else {
                inj_r[r - 320u] = float(acc);
            }
        }
        for (uint32_t r = 0u; r < 10240u; ++r) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < 320u; ++k)
                acc += double(ctrl[k]) * double(uq[size_t(r) * 320u + k]);
            up[r] = float(acc);
        }
        const uint32_t sc_i = tg / t_loc, tl = tg - sc_i * t_loc, lgm = tl >> 6, lr = tl & 63u;
        // Read replicated `x_act` from chip 0 (verifies DRAM8-AG replicated chip `sc_i`'s shard to chip 0!)
        for (uint32_t gn = 0u; gn < 40u; ++gn) {
            uint16_t blk[64 * 64];
            rt.session().read_dram(0u, lgm & 7u, sc.x_act_addr + sc_i * x_ch_sh + ((lgm >> 3) * 40u + gn) * 8192u, blk,
                                   8192u);
            for (uint32_t fc = 0u; fc < 4u; ++fc) {
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const uint32_t d = gn * 64u + fc * 16u + c;
                    double ref = 0.0;
                    if (tg < valid_len) {
                        for (uint32_t s = 0u; s < 4u; ++s)
                            ref += double(q38_sigmoid(up[s * TT_Q38_DIM + d])) * double(nrm[s * TT_Q38_DIM + d]);
                        ref *= 0.25;
                    }
                    const double got = double(q38_bf16_to_f32(blk[(fc * 64u + lr) * 16u + c]));
                    sq_err += (got - ref) * (got - ref);
                    sq_ref += ref * ref;
                }
            }
        }
        float inj_g[4]{};
        const uint32_t inj_off = ((lgm >> 3) * 16u + (lr >> 2)) * 64u + (lr & 3u) * 16u;
        rt.session().read_dram(sc_i, lgm & 7u, sc.gr_ctrl_addr + 0x100000u + inj_off, inj_g, 16u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            inj_err += double(inj_g[s] - inj_r[s]) * double(inj_g[s] - inj_r[s]);
            inj_ref_sq += double(inj_r[s]) * double(inj_r[s]);
        }
    }
    const double rel = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
    const double irel = std::sqrt(inj_err / std::max(inj_ref_sq, 1e-12));
    const bool pass = (rel < 0.03) && (irel < 0.045);
    std::printf("  [%s] pf-gr  T=%u valid=%u rel_rms=%.4e inj_rel=%.4e | %.3f ms/step (p1=%.3f dn=%.3f p3=%.3f up=%.3f p5=%.3f) | proj96=%.1f ms\n",
                pass ? "PASS" : "FAIL", T, valid_len, rel, irel, ms, double(sts[0].stage_cycles[0]) / 1350e3,
                double(sts[0].stage_cycles[1]) / 1350e3, double(sts[0].stage_cycles[2]) / 1350e3,
                double(sts[0].stage_cycles[3]) / 1350e3, double(sts[0].stage_cycles[4]) / 1350e3, ms * 96.0);
    std::fflush(stdout);
    (void)pack_a;
    return pass;
}

template <typename Rng, typename PackA, typename PackW>
bool check_gdn_gate(q38pf_rt::Qwen38PfRuntime &rt, PackA pack_a, PackW pack_w) {
    const bool sil = rt.is_silicon();
    const size_t nc = rt.num_chips();
    const uint32_t T = sil ? 2048u : (nc == 4u ? 256u : 64u);
    const uint32_t valid_len = T - 7u; // Exercise padding mask (`g=0, beta=0` for `t >= valid_len`!)
    const uint32_t m_blocks = T >> 6;
    const uint32_t sm = m_blocks / uint32_t(nc);
    const uint32_t ch_slots = (sm + 7u) >> 3;

    std::vector<PfLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(PfLayerDesc));
    PfGlobalDesc gd{};
    PfPleDesc ple{};
    PfScratchDesc sc{};
    sc.x_act_addr = rt.alloc_dram_all_ch(4u * 1024u * 1024u);
    sc.proj_out_addr = rt.alloc_dram_all_ch(((m_blocks + 7u) >> 3) * 65u * 8192u);
    sc.sub_in_addr = rt.alloc_dram_all_ch(((m_blocks + 7u) >> 3) * 24u * 8192u);
    sc.rs_src_addr = rt.alloc_dram_all_ch(uint32_t(nc) * ch_slots * 40u * 8192u);
    sc.rs_dst_addr = rt.alloc_dram_all_ch(uint32_t(nc) * ch_slots * 40u * 8192u);
    sc.aux_work_addr = rt.alloc_dram_all_ch(24u * 1024u * 1024u);
    sc.aux_work_bytes = 24u * 1024u * 1024u;

    PfLayerDesc &ld = layers[0];
    ld.proj_n_blocks = 65u;
    ld.proj_mm_addr = rt.alloc_dram_all_ch(65u * 160u * 1088u);
    ld.out_mm_addr = rt.alloc_dram_all_ch(40u * 96u * 1088u);
    ld.param0_addr = rt.alloc_dram_ch0(384u);
    ld.gdn_conv_w_addr = rt.alloc_dram_all_ch(20u * 128u);
    ld.state_addr = rt.alloc_dram_all_ch(TT_Q38_GDN_V_HEADS * 8192u);
    ld.aux_state_addr = rt.alloc_dram_all_ch(20u * 192u);

    Rng rng;
    std::vector<float> af(size_t(T) * TT_Q38_DIM), pf(4160u * TT_Q38_DIM, 0.0f), of(2560u * 1536u, 0.0f), aq, pq, oq;
    for (float &v : af)
        v = rng.next_f32() * 0.4f;
    for (uint32_t r = 0u; r < 4128u; ++r)
        for (uint32_t k = 0u; k < TT_Q38_DIM; ++k)
            pf[size_t(r) * TT_Q38_DIM + k] = rng.next_f32() * 0.08f;
    for (float &v : of)
        v = rng.next_f32() * 0.08f;
    // Upload A in standard row_striped (or 4-shard on 4ch sim where sm < 8!):
    pack_a(rt, sc.x_act_addr, af, T, TT_Q38_DIM, 16u, false, aq);
    if (nc == 4u && (sm & 7u) != 0u) {
        // Replicate into 4-shard A slots (`sc_i * ch_slots * 40 * 8192`) matching `pf_xact_a_mode(T)`!
        std::vector<uint8_t> blk(40u * 8192u);
        for (uint32_t gm = 0u; gm < m_blocks; ++gm) {
            rt.session().read_dram(0u, gm & 7u, sc.x_act_addr + (gm >> 3) * 40u * 8192u, blk.data(), blk.size());
            const uint32_t s = gm / sm, lgm = gm - s * sm;
            for (size_t c = 0; c < nc; ++c)
                rt.session().write_dram(c, lgm & 7u, sc.x_act_addr + (s * ch_slots + (lgm >> 3)) * 40u * 8192u,
                                        blk.data(), blk.size());
        }
    }
    pack_w(rt, ld.proj_mm_addr, pf, 4160u, TT_Q38_DIM, 16u, TT_MM_FMT_BFP8, pq);
    pack_w(rt, ld.out_mm_addr, of, 2560u, 1536u, 16u, TT_MM_FMT_BFP8, oq);

    // GDN params: include near-zero decay (`A_log = -8.0` -> `g ~ -0.0003`) to exercise FP32 `expm1`!
    uint8_t p0[384]{};
    float al[12], db[12];
    uint16_t nw[128];
    for (uint32_t vh = 0u; vh < 12u; ++vh) {
        al[vh] = (vh == 0u) ? -8.0f : (-2.5f - 0.3f * float(vh));
        db[vh] = -0.5f + 0.1f * float(vh);
    }
    for (uint32_t d = 0u; d < 128u; ++d)
        nw[d] = q38_f32_to_bf16(0.8f + rng.next_f32() * 0.2f);
    std::memcpy(p0, al, 48u);
    std::memcpy(p0 + 48u, db, 48u);
    std::memcpy(p0 + 96u, nw, 256u);

    std::vector<uint16_t> cw(2560u * 4u);
    for (auto &v : cw)
        v = q38_f32_to_bf16(rng.next_f32() * 0.4f);
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple, sc);
        rt.session().write_dram(c, 0u, ld.param0_addr, p0, 384u);
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::vector<uint8_t> cwb(20u * 128u, 0u);
            for (uint32_t s = ch; s < 160u; s += 8u)
                std::memcpy(cwb.data() + (s >> 3) * 128u, cw.data() + s * 64u, 128u);
            rt.session().write_dram(c, ch, ld.gdn_conv_w_addr, cwb.data(), cwb.size());
        }
    }

    PfCmd cmd{};
    cmd.op = TT_PF_OP_GDN_TEST;
    cmd.seq_len = T;
    cmd.valid_len = valid_len;
    cmd.layer_start = 0u;
    cmd.flags = TT_PF_FLAG_RELOAD_DESC | TT_PF_FLAG_RESET_STATE;
    std::vector<PfStatus> sts;
    rt.run_cmd(cmd, sts, 120.0);
    if (sil) {
        cmd.flags = TT_PF_FLAG_RESET_STATE;
        rt.run_cmd(cmd, sts, 120.0);
    }
    uint32_t mc = 0u;
    for (const auto &s : sts)
        mc = std::max(mc, s.total_cycles);
    const double ms = double(mc) / 1350000.0;

    // Exact sequential FP32 decode reference using device's actual BFP8 `proj_out` (isolates WY GDN drift <= 1e-3!).
    auto decode_bfp8 = [](uint8_t byte, uint8_t exp) -> float {
        if (exp == 0u || (byte & 0x7Fu) == 0u) return 0.0f;
        const float v = std::ldexp(float(byte & 0x7Fu), int(exp) - 127 - 6);
        return (byte & 0x80u) ? -v : v;
    };
    std::vector<uint16_t> proj_tok(size_t(valid_len) * 4128u);
    for (uint32_t gm = 0u; gm < m_blocks; ++gm) {
        const uint32_t t0 = gm << 6;
        if (t0 >= valid_len)
            break;
        const uint32_t nr = std::min(64u, valid_len - t0);
        const uint32_t gm_stride = 64u * 4352u + 8192u;
        std::vector<uint8_t> mbuf(gm_stride);
        rt.session().read_dram(0u, gm & 7u, sc.proj_out_addr + (gm >> 3) * gm_stride, mbuf.data(), mbuf.size());
        for (uint32_t r = 0u; r < nr; ++r) {
            for (uint32_t s = 0u; s < 258u; ++s) {
                const uint32_t gn = s >> 2, fc = s & 3u;
                if (gn == 64u) {
                    const auto *bf = (const uint16_t *)(mbuf.data() + 64u * 4352u + fc * 2048u + r * 32u);
                    for (uint32_t l = 0u; l < 16u; ++l) proj_tok[size_t(t0 + r) * 4128u + s * 16u + l] = bf[l];
                } else {
                    const uint8_t *blk = mbuf.data() + gn * 4352u;
                    const uint8_t exp = blk[fc * 64u + r];
                    const uint8_t *dat = blk + 256u + (fc * 64u + r) * 16u;
                    for (uint32_t l = 0u; l < 16u; ++l)
                        proj_tok[size_t(t0 + r) * 4128u + s * 16u + l] = q38_f32_to_bf16(decode_bfp8(dat[l], exp));
                }
            }
        }
    }
    std::vector<float> chist(2560u * 3u, 0.0f), S_ref(12u * 128u * 128u, 0.0f);
    std::vector<uint16_t> sub_ref(size_t(valid_len) * 1536u);
    for (uint32_t t = 0u; t < valid_len; ++t) {
        const uint16_t *pt = proj_tok.data() + size_t(t) * 4128u;
        uint16_t qkv_out[2560];
        for (uint32_t c = 0u; c < 2560u; ++c) {
            float *h = chist.data() + c * 3u;
            const float x3 = q38_bf16_to_f32(pt[c]);
            const float acc = h[0] * q38_bf16_to_f32(cw[c * 4u + 0u]) + h[1] * q38_bf16_to_f32(cw[c * 4u + 1u]) +
                              h[2] * q38_bf16_to_f32(cw[c * 4u + 2u]) + x3 * q38_bf16_to_f32(cw[c * 4u + 3u]);
            qkv_out[c] = q38_f32_to_bf16(acc * q38_sigmoid(acc));
            h[0] = h[1]; h[1] = h[2]; h[2] = x3;
        }
        for (uint32_t vh = 0u; vh < 12u; ++vh) {
            const uint32_t qkh = vh / 3u;
            float qv[128], kv[128], vv[128], qsq = 0.0f, ksq = 0.0f;
            for (uint32_t d = 0u; d < 128u; ++d) {
                qv[d] = q38_bf16_to_f32(qkv_out[qkh * 128u + d]);
                kv[d] = q38_bf16_to_f32(qkv_out[512u + qkh * 128u + d]);
                vv[d] = q38_bf16_to_f32(qkv_out[1024u + vh * 128u + d]);
                qsq += qv[d] * qv[d];
                ksq += kv[d] * kv[d];
            }
            const float iq = q38_rsqrtf(qsq + 1e-6f) * 0.08838834764831845f;
            const float ik = q38_rsqrtf(ksq + 1e-6f);
            for (uint32_t d = 0u; d < 128u; ++d) {
                qv[d] *= iq; kv[d] *= ik;
            }
            const float g = -q38_expf(al[vh]) * q38_softplus(q38_bf16_to_f32(pt[4096u + vh]) + db[vh]);
            const float am1 = q38_expm1f(g);
            const float beta = q38_sigmoid(q38_bf16_to_f32(pt[4112u + vh]));
            float *S = S_ref.data() + size_t(vh) * 16384u;
            float ov[128]{}, osq = 0.0f;
            for (uint32_t vc = 0u; vc < 128u; ++vc) {
                float pred = 0.0f;
                for (uint32_t kr = 0u; kr < 128u; ++kr) {
                    float &sv = S[kr * 128u + vc];
                    sv = sv + am1 * sv;
                    pred += kv[kr] * sv;
                }
                const float del = (vv[vc] - pred) * beta;
                float o = 0.0f;
                for (uint32_t kr = 0u; kr < 128u; ++kr) {
                    float &sv = S[kr * 128u + vc];
                    sv += kv[kr] * del;
                    o += qv[kr] * sv;
                }
                ov[vc] = o;
                osq += o * o;
            }
            const float ir = q38_rsqrtf(osq / 128.0f + 1e-6f);
            for (uint32_t d = 0u; d < 128u; ++d) {
                const float n = ov[d] * ir * q38_bf16_to_f32(nw[d]);
                sub_ref[size_t(t) * 1536u + vh * 128u + d] =
                    q38_f32_to_bf16(n * q38_sigmoid(q38_bf16_to_f32(pt[2560u + vh * 128u + d])));
            }
        }
    }
    // Check 1: Final FP32 State `S` drift across all 12 V-heads on ALL chips (MUST be <= 1e-3 on EVERY chip!)
    double s_rel_max = 0.0;
    for (size_t c = 0; c < nc; ++c) {
        double s_err = 0.0, s_sq = 0.0;
        for (uint32_t vh = 0u; vh < 12u; ++vh) {
            for (uint32_t cb = 0u; cb < 8u; ++cb) {
                float sg[2048];
                rt.session().read_dram(c, cb, ld.state_addr + vh * 8192u, sg, 8192u);
                const float *sr = S_ref.data() + size_t(vh) * 16384u;
                for (uint32_t kr = 0u; kr < 128u; ++kr) {
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        const double d = double(sg[l * 128u + kr]) - double(sr[kr * 128u + cb * 16u + l]);
                        s_err += d * d;
                        s_sq += double(sr[kr * 128u + cb * 16u + l]) * double(sr[kr * 128u + cb * 16u + l]);
                    }
                }
            }
        }
        const double cr = std::sqrt(s_err / std::max(s_sq, 1e-12));
        if (cr > s_rel_max) s_rel_max = cr;
    }
    // Check 2: Exact `conv_hist` across all 160 strips!
    double h_err = 0.0;
    for (uint32_t s = 0u; s < 160u; ++s) {
        float hg[48];
        rt.session().read_dram(0u, s & 7u, ld.aux_state_addr + (s >> 3) * 192u, hg, 192u);
        for (uint32_t tap = 0u; tap < 3u; ++tap)
            for (uint32_t l = 0u; l < 16u; ++l) {
                const double d = double(hg[tap * 16u + l]) - double(chist[(s * 16u + l) * 3u + tap]);
                h_err += d * d;
            }
    }
    // Check 3: Gated norm BFP8 `sub_in` on final valid token!
    double o_err = 0.0, o_sq = 0.0;
    const uint32_t t_chk = valid_len - 1u, gm_c = t_chk >> 6, lr_c = t_chk & 63u;
    std::vector<uint8_t> sb_got(24u * 4352u);
    rt.session().read_dram(0u, gm_c & 7u, sc.sub_in_addr + (gm_c >> 3) * 24u * 4352u, sb_got.data(), sb_got.size());
    for (uint32_t st = 0u; st < 96u; ++st) {
        const uint8_t *blk = sb_got.data() + (st >> 2) * 4352u;
        const uint32_t fc = st & 3u;
        const uint8_t exp = blk[fc * 64u + lr_c];
        const uint8_t *dat = blk + 256u + (fc * 64u + lr_c) * 16u;
        for (uint32_t l = 0u; l < 16u; ++l) {
            const double got = double(decode_bfp8(dat[l], exp));
            const double ref = double(q38_bf16_to_f32(sub_ref[size_t(t_chk) * 1536u + st * 16u + l]));
            o_err += (got - ref) * (got - ref);
            o_sq += ref * ref;
        }
    }
    const double s_rel = s_rel_max;
    const double o_rel = std::sqrt(o_err / std::max(o_sq, 1e-12));
    const bool pass = (s_rel <= 1e-3) && (h_err < 1e-6) && (o_rel < 0.02);
    std::printf("  [%s] pf-gdn T=%u valid=%u S_drift=%.3e conv_err=%.2e out_rel=%.3e | total=%.3f ms "
                "(proj=%.3f conv=%.3f prep=%.3f [rdKt=%.3f qkt=%.3f dSm=%.3f qkbk=%.3f invW=%.3f wr=%.3f] rec=%.3f norm=%.3f out+rs=%.3f) | proj36L=%.1f ms\n",
                pass ? "PASS" : "FAIL", T, valid_len, s_rel, std::sqrt(h_err), o_rel, ms,
                double(sts[0].stage_cycles[0]) / 1350000.0, double(sts[0].stage_cycles[1]) / 1350000.0,
                double(sts[0].stage_cycles[2]) / 1350000.0, double(sts[0].stage_cycles[6]) / 1350000.0,
                double(sts[0].stage_cycles[7]) / 1350000.0, double(sts[0].stage_cycles[8]) / 1350000.0,
                double(sts[0].stage_cycles[9]) / 1350000.0, double(sts[0].stage_cycles[10]) / 1350000.0,
                double(sts[0].stage_cycles[11]) / 1350000.0, double(sts[0].stage_cycles[3]) / 1350000.0,
                double(sts[0].stage_cycles[4]) / 1350000.0, double(sts[0].stage_cycles[5]) / 1350000.0, ms * 36.0);
    std::fflush(stdout);
    return pass;
}

} // namespace q38pf_chk
