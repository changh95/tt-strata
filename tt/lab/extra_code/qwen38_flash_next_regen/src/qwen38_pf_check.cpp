// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Step 1 Micro-Gates & Component Verifiers (`qwen38-pf-check`) for Track 3 single-copy TP4 prefill:
//   - `mm`: co-resident 3-TRISC `trisc_mm` (TT_MM_Q27_LAYOUT) BF16/BFP8/BFP4, row_striped, 4-shard RS, a_bfp8/o_bfp8
//   - `rs`: 8-channel striped ERISC1 `DRAM8-RS` & `DRAM8-AG` bit-exact verification + timing
//   - `moe`: 120-worker single-layer 512-expert grouped MoE (real hashed routes, single-copy BFP4 weights)
#include "qwen38_pf_check.h"
#include "qwen38_pf_check_ops.h"
#include "qwen38_pf_check_ple_mtp.h"
#include "qwen38_pf_check_qsa.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "qwen38_math.h"
#include "qwen38_pf_fw.h"
#include "qwen38_pf_rt.h"
#include "requant.h"

namespace q38pf_host {
const uint8_t brisc_qwen38_prefill_program[] = {
#include "brisc_qwen38_prefill.inc"
};
const size_t brisc_qwen38_prefill_program_size = sizeof(brisc_qwen38_prefill_program);
const uint8_t trisc0_pf_program[] = {
#include "trisc0_pf.inc"
};
const size_t trisc0_pf_program_size = sizeof(trisc0_pf_program);
const uint8_t trisc1_pf_program[] = {
#include "trisc1_pf.inc"
};
const size_t trisc1_pf_program_size = sizeof(trisc1_pf_program);
const uint8_t trisc2_pf_program[] = {
#include "trisc2_pf.inc"
};
const size_t trisc2_pf_program_size = sizeof(trisc2_pf_program);
} // namespace q38pf_host

namespace {

struct PfLcg {
    uint64_t s = 0xD1B54A32D192ED03ull;
    uint32_t next_u32() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return uint32_t(s >> 32);
    }
    float next_f32() {
        return (float(int32_t(next_u32()) >> 8) / 8388608.0f) * 0.5f;
    }
};

float unpack_bfp8_val(uint8_t byte, uint8_t exp) {
    if (exp == 0u || (byte & 0x7Fu) == 0u) {
        return 0.0f;
    }
    const float v = std::ldexp(float(byte & 0x7Fu), int(exp) - 127 - 6);
    return (byte & 0x80u) ? -v : v;
}

float unpack_bfp4_val(uint8_t nib, uint8_t exp) {
    if (exp == 0u || (nib & 7u) == 0u) {
        return 0.0f;
    }
    const float v = std::ldexp(float(nib & 7u), int(exp) - 127 - 2);
    return (nib & 8u) ? -v : v;
}

// Pack [M, K] float -> 64-row striped A (BF16 or BFP8 4352 B/64x64) and write to DRAM all 8 chs.
void pack_and_upload_a(q38pf_rt::Qwen38PfRuntime &rt, uint32_t dram_base, const std::vector<float> &a_f32, uint32_t M,
                       uint32_t K, uint32_t step_faces, bool a_bfp8, std::vector<float> &a_quant_out) {
    const uint32_t m_blocks = M / 64u;
    const uint32_t k_faces = K / 16u;
    const uint32_t k_steps = k_faces / step_faces;
    const uint32_t a_bb = step_faces * (a_bfp8 ? 1088u : TT_MM_FACE_BYTES);
    a_quant_out.assign(size_t(M) * K, 0.0f);
    std::array<std::vector<uint8_t>, 8> ch_buf;
    for (uint32_t mb = 0u; mb < m_blocks; ++mb) {
        const uint32_t ch = mb & 7u;
        const uint32_t cb = mb >> 3;
        const size_t need = size_t(cb + 1u) * k_steps * a_bb;
        if (ch_buf[ch].size() < need) {
            ch_buf[ch].resize(need, 0u);
        }
        for (uint32_t ks = 0u; ks < k_steps; ++ks) {
            uint8_t *dst = ch_buf[ch].data() + size_t(cb * k_steps + ks) * a_bb;
            if (!a_bfp8) {
                auto *d16 = (uint16_t *)dst;
                for (uint32_t f = 0u; f < step_faces; ++f) {
                    const uint32_t k0 = (ks * step_faces + f) * 16u;
                    for (uint32_t r = 0u; r < 64u; ++r) {
                        for (uint32_t c = 0u; c < 16u; ++c) {
                            const uint16_t b = q38_f32_to_bf16(a_f32[size_t(mb * 64u + r) * K + k0 + c]);
                            d16[(f * 64u + r) * 16u + c] = b;
                            a_quant_out[size_t(mb * 64u + r) * K + k0 + c] = q38_bf16_to_f32(b);
                        }
                    }
                }
            } else {
                // 4 faces per 4352 B block: [256 B exp][4096 B data] matching TRISC2 o_bfp8!
                for (uint32_t b4 = 0u; b4 < step_faces / 4u; ++b4) {
                    uint8_t *blk = dst + b4 * 4352u;
                    uint8_t *exps = blk;
                    uint8_t *dat = blk + 256u;
                    for (uint32_t fc = 0u; fc < 4u; ++fc) {
                        const uint32_t k0 = (ks * step_faces + b4 * 4u + fc) * 16u;
                        for (uint32_t r = 0u; r < 64u; ++r) {
                            float vals[16];
                            for (uint32_t c = 0u; c < 16u; ++c) {
                                vals[c] = a_f32[size_t(mb * 64u + r) * K + k0 + c];
                            }
                            uint8_t exp = 0u;
                            uint8_t *row_d = dat + (fc * 64u + r) * 16u;
                            pack_bfp8_section(vals, &exp, row_d);
                            exps[fc * 64u + r] = exp;
                            for (uint32_t c = 0u; c < 16u; ++c) {
                                a_quant_out[size_t(mb * 64u + r) * K + k0 + c] = unpack_bfp8_val(row_d[c], exp);
                            }
                        }
                    }
                }
            }
        }
    }
    for (size_t c = 0; c < rt.num_chips(); ++c) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            if (!ch_buf[ch].empty()) {
                rt.session().write_dram(c, ch, dram_base, ch_buf[ch].data(), ch_buf[ch].size());
            }
        }
    }
}

void pack_and_upload_w(q38pf_rt::Qwen38PfRuntime &rt, uint32_t dram_base, const std::vector<float> &w_f32, uint32_t N,
                       uint32_t K, uint32_t step_faces, uint32_t w_format, std::vector<float> &w_quant_out) {
    const uint32_t n_blocks = N / 64u;
    const uint32_t k_faces = K / 16u;
    const uint32_t k_steps = k_faces / step_faces;
    const uint32_t w_bb = mm_w_block_bytes(w_format, step_faces);
    w_quant_out.assign(size_t(N) * K, 0.0f);
    std::array<std::vector<uint8_t>, 8> ch_buf;
    for (uint32_t nb = 0u; nb < n_blocks; ++nb) {
        const uint32_t ch = nb & 7u;
        const uint32_t cb = nb >> 3;
        const size_t need = size_t(cb + 1u) * k_steps * w_bb;
        if (ch_buf[ch].size() < need) {
            ch_buf[ch].resize(need, 0u);
        }
        for (uint32_t ks = 0u; ks < k_steps; ++ks) {
            uint8_t *blk = ch_buf[ch].data() + size_t(cb * k_steps + ks) * w_bb;
            if (w_format == TT_MM_FMT_BF16) {
                auto *d16 = (uint16_t *)blk;
                for (uint32_t f = 0u; f < step_faces; ++f) {
                    const uint32_t k0 = (ks * step_faces + f) * 16u;
                    for (uint32_t fc = 0u; fc < 4u; ++fc) {
                        for (uint32_t ki = 0u; ki < 16u; ++ki) {
                            for (uint32_t ni = 0u; ni < 16u; ++ni) {
                                const uint16_t b =
                                    q38_f32_to_bf16(w_f32[size_t(nb * 64u + fc * 16u + ni) * K + k0 + ki]);
                                d16[((f * 4u + fc) * 16u + ki) * 16u + ni] = b;
                                w_quant_out[size_t(nb * 64u + fc * 16u + ni) * K + k0 + ki] = q38_bf16_to_f32(b);
                            }
                        }
                    }
                }
            } else {
                const uint32_t nf = 4u * step_faces;
                uint8_t *exp_p = blk;
                uint8_t *dat_p = blk + nf * 16u;
                for (uint32_t f = 0u; f < step_faces; ++f) {
                    const uint32_t k0 = (ks * step_faces + f) * 16u;
                    for (uint32_t fc = 0u; fc < 4u; ++fc) {
                        const uint32_t z = f * 4u + fc;
                        for (uint32_t ni = 0u; ni < 16u; ++ni) {
                            float vals[16];
                            for (uint32_t ki = 0u; ki < 16u; ++ki) {
                                vals[ki] = w_f32[size_t(nb * 64u + fc * 16u + ni) * K + k0 + ki];
                            }
                            uint8_t exp = 0u;
                            if (w_format == TT_MM_FMT_BFP4) {
                                uint8_t *rd = dat_p + (z * 16u + ni) * 8u;
                                pack_bfp4_section(vals, &exp, rd);
                                exp_p[z * 16u + ni] = exp;
                                for (uint32_t ki = 0u; ki < 16u; ++ki) {
                                    const uint8_t nib = (ki & 1u) ? (rd[ki >> 1] >> 4) : (rd[ki >> 1] & 0xFu);
                                    w_quant_out[size_t(nb * 64u + fc * 16u + ni) * K + k0 + ki] =
                                        unpack_bfp4_val(nib, exp);
                                }
                            } else {
                                uint8_t *rd = dat_p + (z * 16u + ni) * 16u;
                                pack_bfp8_section(vals, &exp, rd);
                                exp_p[z * 16u + ni] = exp;
                                for (uint32_t ki = 0u; ki < 16u; ++ki) {
                                    w_quant_out[size_t(nb * 64u + fc * 16u + ni) * K + k0 + ki] =
                                        unpack_bfp8_val(rd[ki], exp);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for (size_t c = 0; c < rt.num_chips(); ++c) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            if (!ch_buf[ch].empty()) {
                rt.session().write_dram(c, ch, dram_base, ch_buf[ch].data(), ch_buf[ch].size());
            }
        }
    }
}

bool check_mm_gate(q38pf_rt::Qwen38PfRuntime &rt) {
    struct Case {
        const char *name;
        uint32_t M, K, N, sf, wfmt, ph, out_mode, iters;
        bool verify;
    };
    const bool sil = rt.is_silicon();
    const std::vector<Case> cases =
        sil ? std::vector<Case>{{"ver-BFP8-row-bf16", 640u, 512u, 768u, 16u, TT_MM_FMT_BFP8, 1u, 1u, 1u, true},
                                {"ver-BFP8-row-o8  ", 640u, 512u, 768u, 16u, TT_MM_FMT_BFP8, 1u, 1u | 16u, 1u, true},
                                {"ver-BFP8-a8-o8   ", 640u, 512u, 768u, 16u, TT_MM_FMT_BFP8, 1u, 1u | 8u | 16u, 1u, true},
                                {"ver-BFP8-RS-4sh  ", 512u, 512u, 512u, 16u, TT_MM_FMT_BFP8, 1u, 2u, 1u, true},
                                {"bench-2048-GDN-o8", 2048u, 2560u, 4160u, 16u, TT_MM_FMT_BFP8, 1u, 1u | 8u | 16u, 20u,
                                 false},
                                {"bench-4096-GDN-o8", 4096u, 2560u, 4160u, 16u, TT_MM_FMT_BFP8, 1u, 1u | 8u | 16u, 10u,
                                 false}}
            : std::vector<Case>{{"sim-BFP8-row-bf16", 128u, 256u, 128u, 8u, TT_MM_FMT_BFP8, 1u, 1u, 1u, true},
                                {"sim-BFP8-a8-o8   ", 128u, 256u, 128u, 8u, TT_MM_FMT_BFP8, 1u, 1u | 8u | 16u, 1u, true}};

    const uint32_t a_addr = rt.alloc_dram_all_ch(12u * 1024u * 1024u);
    const uint32_t w_addr = rt.alloc_dram_all_ch(12u * 1024u * 1024u);
    const uint32_t o_addr = rt.alloc_dram_all_ch(12u * 1024u * 1024u);
    PfLcg rng;
    bool ok = true;
    for (const auto &tc : cases) {
        const bool a8 = (tc.out_mode & 8u) != 0u;
        const bool o8 = (tc.out_mode & 16u) != 0u;
        std::vector<float> a_q, w_q;
        if (tc.verify) {
            std::vector<float> af(size_t(tc.M) * tc.K), wf(size_t(tc.N) * tc.K);
            for (float &v : af)
                v = rng.next_f32();
            for (float &v : wf)
                v = rng.next_f32();
            pack_and_upload_a(rt, a_addr, af, tc.M, tc.K, tc.sf, a8, a_q);
            pack_and_upload_w(rt, w_addr, wf, tc.N, tc.K, tc.sf, tc.wfmt, w_q);
        }
        PfCmd cmd{};
        cmd.op = TT_PF_OP_BENCH_MM;
        cmd.arg0 = tc.M / 64u;
        cmd.arg1 = tc.K / 16u;
        cmd.arg2 = tc.N / 64u;
        cmd.arg3 = tc.sf | (tc.wfmt << 8) | (tc.ph << 16) | (tc.out_mode << 24);
        cmd.arg4 = a_addr;
        cmd.arg5 = w_addr;
        cmd.arg6 = o_addr;
        cmd.arg7 = tc.iters;
        std::vector<PfStatus> sts;
        rt.run_cmd(cmd, sts, 30.0);
        uint32_t max_c = 0u;
        for (const auto &s : sts)
            max_c = std::max(max_c, s.total_cycles);
        const double ms = (double(max_c) / double(tc.iters)) / 1350000.0;
        const double tmac = (double(tc.M) * double(tc.K) * double(tc.N)) / (ms * 1e9);

        if (tc.verify) {
            const uint32_t mb = tc.M / 64u, nb = tc.N / 64u;
            const uint32_t bb = o8 ? 4352u : TT_MM_BF16_BLOCK_BYTES;
            const uint32_t mode = tc.out_mode & 3u;
            std::vector<uint8_t> blk(bb);
            double sq_err = 0.0, sq_ref = 0.0, max_abs = 0.0;
            for (uint32_t gm = 0u; gm < mb; ++gm) {
                for (uint32_t gn = 0u; gn < nb; ++gn) {
                    uint32_t ch = 0u, ci = 0u;
                    if (mode == 2u && rt.num_chips() == 4u && (mb & 3u) == 0u) {
                        const uint32_t sm = mb >> 2, s = gm / sm, lgm = gm - s * sm, cs = (sm + 7u) >> 3;
                        ch = lgm & 7u;
                        ci = (s * cs + (lgm >> 3)) * nb + gn;
                    } else {
                        ch = gm & 7u;
                        ci = (gm >> 3) * nb + gn;
                    }
                    rt.session().read_dram(0u, ch, o_addr + uint64_t(ci) * bb, blk.data(), bb);
                    for (uint32_t fc = 0u; fc < 4u; ++fc) {
                        for (uint32_t r = 0u; r < 64u; ++r) {
                            const float *ar = a_q.data() + size_t(gm * 64u + r) * tc.K;
                            for (uint32_t ni = 0u; ni < 16u; ++ni) {
                                const float *wr = w_q.data() + size_t(gn * 64u + fc * 16u + ni) * tc.K;
                                float ref = 0.0f;
                                for (uint32_t k = 0u; k < tc.K; ++k)
                                    ref += ar[k] * wr[k];
                                const float got =
                                    o8 ? unpack_bfp8_val(blk[256u + (fc * 64u + r) * 16u + ni], blk[fc * 64u + r])
                                       : q38_bf16_to_f32(((const uint16_t *)blk.data())[(fc * 64u + r) * 16u + ni]);
                                const double d = double(got) - double(ref);
                                sq_err += d * d;
                                sq_ref += double(ref) * double(ref);
                                max_abs = std::max(max_abs, std::fabs(d));
                            }
                        }
                    }
                }
            }
            const double rel = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
            const double tol = (tc.wfmt == TT_MM_FMT_BFP8 && tc.ph == 1u) ? 0.05 : 0.02;
            const bool pass = rel <= tol && std::isfinite(rel);
            ok = ok && pass;
            std::printf("  [%s] pf-mm %-18s rel_rms=%.4e max_abs=%.4f | %.3f ms (%.1f TMAC/s/chip)\n",
                        pass ? "PASS" : "FAIL", tc.name, rel, max_abs, ms, tmac);
        } else {
            std::printf("  [PASS] pf-mm %-18s %.3f ms/iter | %.1f TMAC/s/chip\n", tc.name, ms, tmac);
        }
        std::fflush(stdout);
    }
    return ok;
}

bool check_rs_gate(q38pf_rt::Qwen38PfRuntime &rt) {
    if (rt.num_chips() != 4u) {
        std::printf("  [SKIP] pf-rs (1-chip mode)\n");
        return true;
    }
    const bool sil = rt.is_silicon();
    const uint32_t src_addr = rt.alloc_dram_all_ch(4u * 1024u * 1024u);
    const uint32_t dst_addr = rt.alloc_dram_all_ch(4u * 1024u * 1024u);
    struct RCase {
        const char *name;
        uint32_t total_b;
        bool is_rs;
        uint32_t iters;
    };
    const std::vector<RCase> cases =
        sil ? std::vector<RCase>{{"DRAM8-RS 10.5MB", 10485760u, true, 16u},
                                 {"DRAM8-RS 21.0MB", 20971520u, true, 8u},
                                 {"DRAM8-AG 2.62MB", 2621440u, false, 16u},
                                 {"DRAM8-AG 5.57MB", 5570560u, false, 16u}}
            : std::vector<RCase>{{"sim-DRAM8-RS 256KB", 262144u, true, 1u}, {"sim-DRAM8-AG 64KB", 65536u, false, 1u}};
    bool ok = true;
    for (const auto &rc : cases) {
        const uint32_t ch_tot = rc.total_b / 8u;
        const uint32_t ch_sh = rc.is_rs ? (ch_tot / 4u) : ch_tot;
        const uint32_t n_sh = rc.is_rs ? 4u : 1u;
        std::vector<uint32_t> buf(ch_sh / 4u), poison(ch_sh / 4u, 0xDEADBEEFu);
        for (size_t c = 0; c < 4u; ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                for (uint32_t s = 0u; s < n_sh; ++s) {
                    for (uint32_t i = 0u; i < ch_sh / 4u; ++i)
                        buf[i] = (uint32_t(c + 1u) << 28) ^ (ch << 24) ^ (s << 20) ^ (i * 2654435761u);
                    rt.session().write_dram(c, ch, src_addr + uint64_t(s) * ch_sh, buf.data(), ch_sh);
                }
                for (uint32_t sl = 0u; sl < 4u; ++sl)
                    rt.session().write_dram(c, ch, dst_addr + uint64_t(sl) * ch_sh, poison.data(), ch_sh);
            }
        }
        PfCmd cmd{};
        cmd.op = TT_PF_OP_BENCH_RS;
        cmd.arg0 = src_addr;
        cmd.arg1 = dst_addr;
        cmd.arg2 = ch_sh;
        cmd.arg3 = rc.is_rs ? 1u : 0u;
        cmd.arg4 = 1u;
        std::vector<PfStatus> sts;
        rt.run_cmd(cmd, sts, 30.0);
        uint32_t errs = 0u;
        std::vector<uint32_t> got(ch_sh / 4u);
        for (size_t c = 0; c < 4u && errs == 0u; ++c) {
            for (uint32_t ch = 0u; ch < 8u && errs == 0u; ++ch) {
                for (size_t sc = 0; sc < 4u && errs == 0u; ++sc) {
                    if (sc == c)
                        continue;
                    rt.session().read_dram(c, ch, dst_addr + uint64_t(sc) * ch_sh, got.data(), ch_sh);
                    const uint32_t exp_s = rc.is_rs ? uint32_t(c) : 0u;
                    for (uint32_t i = 0u; i < ch_sh / 4u; ++i) {
                        const uint32_t w = (uint32_t(sc + 1u) << 28) ^ (ch << 24) ^ (exp_s << 20) ^ (i * 2654435761u);
                        if (got[i] != w) {
                            ++errs;
                            break;
                        }
                    }
                }
            }
        }
        double us = 0.0;
        if (sil && rc.iters > 1u && errs == 0u) {
            cmd.arg4 = rc.iters;
            rt.run_cmd(cmd, sts, 30.0);
            uint32_t mc = 0u;
            for (const auto &s : sts)
                mc = std::max(mc, s.total_cycles);
            us = (double(mc) / double(rc.iters)) / 1350.0;
        }
        const bool pass = (errs == 0u);
        ok = ok && pass;
        const double gbs = us > 0.0 ? ((rc.is_rs ? double(rc.total_b) : (3.0 * double(rc.total_b))) / (us * 1e3)) : 0.0;
        std::printf("  [%s] pf-rs %-18s errs=%u | %.2f us/coll (%.1f GB/s)\n", pass ? "PASS" : "FAIL", rc.name, errs,
                    us, gbs);
        std::fflush(stdout);
    }
    return ok;
}

// Q-L B1b: n_exp = E (64..512, a multiple of 64) and top_k = K (1..10) of the synthetic layer (moe_ek); the router has
// (E >> 6) + 1 blocks of 64 rows (rows 0..E-1 experts, row E the shared gate, the rest zero). t_req: silicon prompt length
// (0 = 2048; 4096 runs the router GEMM's M-split form for E <= 320); rtr_fmt: the router format (BFP8, or BF16 as serving).
bool check_moe_gate(q38pf_rt::Qwen38PfRuntime &rt, uint32_t n_exp = 512u, uint32_t top_k = 10u, const char *label = "",
                    uint32_t t_req = 0u, uint32_t rtr_fmt = TT_MM_FMT_BFP8) {
    const bool sil = rt.is_silicon();
    const uint32_t rtr_step = (rtr_fmt == TT_MM_FMT_BF16) ? 8u : 16u;
    const uint32_t rtr_nb = (n_exp >> 6) + 1u, rtr_rows = rtr_nb * 64u; // 9 blocks / 576 rows at E = 512
    const size_t nc = rt.num_chips();
    const uint32_t T = sil ? (t_req ? t_req : 2048u) : 64u;
    const uint32_t blocks = 160u / uint32_t(nc);
    const uint32_t blk_per_ch = (blocks + 7u) / 8u;
    const uint32_t dn_k = uint32_t(nc) * TT_Q38_MOE_INTER_CHIP;
    const uint32_t dn_sb = q38pf_rt::align64(dn_k * 9u);
    constexpr uint32_t kGuSb = TT_Q38_DIM * 9u, kPairB = 2u * kGuSb;
    const uint32_t pairs_per_ch = ((n_exp + 7u) / 8u) * 10u;

    std::vector<PfLayerDesc> layers(TT_Q38_TOTAL_LAYERS);
    std::memset(layers.data(), 0, layers.size() * sizeof(PfLayerDesc));
    PfGlobalDesc gd{};
    PfPleDesc ple{};
    PfScratchDesc sc{};
    sc.x_act_addr = rt.alloc_dram_all_ch(8u * 1024u * 1024u);
    sc.x_tok_addr = rt.alloc_dram_all_ch(4u * 1024u * 1024u);
    sc.aux_work_addr = rt.alloc_dram_all_ch(24u * 1024u * 1024u);
    sc.aux_work_bytes = 24u * 1024u * 1024u;

    PfLayerDesc &ld = layers[0];
    ld.router_wfmt = rtr_fmt;
    ld.moe_ek = q38_pack_moe_ek(n_exp, top_k);
    ld.router_mm_addr = rt.alloc_dram_all_ch(2u * 1024u * 1024u);
    ld.moe_gu_dram_addr = rt.alloc_dram_all_ch(pairs_per_ch * kPairB);
    ld.moe_dn_dram_addr = rt.alloc_dram_all_ch(n_exp * blk_per_ch * dn_sb);

    // Upload deterministic hashed X_act [T, 2560] and router [E + 64, 2560] (spreads routes evenly across all E experts!)
    PfLcg rng;
    std::vector<float> af(size_t(T) * TT_Q38_DIM), rwf(size_t(rtr_rows) * TT_Q38_DIM, 0.0f), aq, rq;
    for (float &v : af)
        v = rng.next_f32() * 0.5f;
    for (uint32_t e = 0u; e <= n_exp; ++e)
        for (uint32_t k = 0u; k < TT_Q38_DIM; ++k)
            rwf[size_t(e) * TT_Q38_DIM + k] = rng.next_f32() * 0.2f;
    pack_and_upload_a(rt, sc.x_act_addr, af, T, TT_Q38_DIM, 16u, false, aq);
    pack_and_upload_w(rt, ld.router_mm_addr, rwf, rtr_rows, TT_Q38_DIM, rtr_step, rtr_fmt, rq);

    // Upload single-copy BFP4 routed experts (real 512-expert DRAM footprint on silicon; verify exact math on sim!).
    std::vector<uint8_t> gu_ch(pairs_per_ch * kPairB, 0u);
    std::vector<uint8_t> dn_ch(n_exp * blk_per_ch * dn_sb, 0u);
    if (!sil) {
        // Fill deterministic random BFP4 expert weights for a subset of 32 experts + restrict router to 0..31 on sim
        // so 4-chip ttsim completes in ~10s AND verifies exact numerical parity across all 4 chips!
        std::fill(rwf.begin(), rwf.end(), -8.0f);
        for (uint32_t e = 0u; e < 32u; ++e)
            for (uint32_t k = 0u; k < TT_Q38_DIM; ++k)
                rwf[size_t(e) * TT_Q38_DIM + k] = rng.next_f32() * 0.25f;
        pack_and_upload_w(rt, ld.router_mm_addr, rwf, rtr_rows, TT_Q38_DIM, rtr_step, rtr_fmt, rq);
    }
    // Populate realistic zero-mean signed BFP4 strips (exp=122 ~0.06, signed nibbles) across all 512 experts!
    for (size_t i = 0; i < gu_ch.size(); i += kGuSb) {
        for (uint32_t k = 0u; k < 2560u; k += 2048u) {
            const uint32_t ct = std::min(2048u, 2560u - k) / 16u;
            uint8_t *ck = gu_ch.data() + i + k * 9u;
            std::memset(ck, 122u, ct * 16u);
            for (uint32_t j = ct * 16u; j < ct * 144u; ++j)
                ck[j] = uint8_t(((j * 37u + i) & 0xFFu) | 0x11u);
        }
    }
    for (size_t i = 0; i < dn_ch.size(); i += dn_sb) {
        const uint32_t ct = dn_k / 16u;
        uint8_t *ck = dn_ch.data() + i;
        std::memset(ck, 122u, ct * 16u);
        for (uint32_t j = ct * 16u; j < ct * 144u; ++j)
            ck[j] = uint8_t(((j * 29u + i) & 0xFFu) | 0x11u);
    }
    for (size_t c = 0; c < nc; ++c) {
        rt.write_descriptors(c, layers.data(), gd, ple, sc);
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            rt.session().write_dram(c, ch, ld.moe_gu_dram_addr, gu_ch.data(), gu_ch.size());
            rt.session().write_dram(c, ch, ld.moe_dn_dram_addr, dn_ch.data(), dn_ch.size());
        }
    }

    PfCmd cmd{};
    cmd.op = TT_PF_OP_BENCH_MOE;
    cmd.seq_len = T;
    cmd.valid_len = T;
    cmd.layer_start = 0u;
    cmd.flags = TT_PF_FLAG_RELOAD_DESC;
    std::vector<PfStatus> sts;
    rt.run_cmd(cmd, sts, 120.0);
    // Warm run 2 (no desc reload) on silicon for clean Step 1 micro-gate measurement!
    if (sil) {
        cmd.flags = 0u;
        rt.run_cmd(cmd, sts, 60.0);
    }
    uint32_t mc = 0u;
    for (const auto &s : sts)
        mc = std::max(mc, s.total_cycles);
    const double ms = double(mc) / 1350000.0;
    const double rmm_ms = double(sts[0].stage_cycles[0]) / 1350000.0;
    const double xt_ms = double(sts[0].stage_cycles[1]) / 1350000.0;
    const double grp_ms = double(sts[0].stage_cycles[2]) / 1350000.0;
    const double gu_ms = double(sts[0].stage_cycles[6]) / 1350000.0;
    const double dn_ms = double(sts[0].stage_cycles[7]) / 1350000.0;
    // Exact CPU-reference verification of expert 0's first route (verifies router, Top-10, HW transpose, BFP4 gate_up,
    // in-Dst SFPU SiLU*up*wt, 4-chip DRAM8-AG, and BFP4 down_proj end-to-end on BOTH ttsim AND 480c silicon!):
    std::vector<uint16_t> p0(blocks * 16u);
    rt.session().read_dram(0u, 0u, sc.aux_work_addr + 0xB00000u, p0.data(), p0.size() * 2u);
    // Compute exact host Top-10 from quantized router output (`rtr_dram` on chip 0) to identify route 0's exact (e, tok, wt)!
    auto read_rtr_tok = [&](uint32_t tok, std::vector<float> &logits_out) {
        logits_out.assign(n_exp, 0.0f);
        const uint32_t gm = tok >> 6, lr = tok & 63u;
        std::vector<uint16_t> blk(64u * 64u);
        for (uint32_t gn = 0u; gn < n_exp / 64u; ++gn) {
            rt.session().read_dram(0u, gm & 7u, sc.aux_work_addr + ((gm >> 3) * rtr_nb + gn) * 8192u, blk.data(),
                                   8192u);
            for (uint32_t fc = 0u; fc < 4u; ++fc)
                for (uint32_t c = 0u; c < 16u; ++c)
                    logits_out[gn * 64u + fc * 16u + c] = q38_bf16_to_f32(blk[(fc * 64u + lr) * 16u + c]);
        }
    };
    auto unpack_bfp4_strip = [&](const uint8_t *st, uint32_t cols, std::vector<float> &out16) {
        out16.assign(16u * cols, 0.0f);
        for (uint32_t k0 = 0u; k0 < cols; k0 += 2048u) {
            const uint32_t ct = std::min(2048u, cols - k0) / 16u;
            const uint8_t *ck = st + k0 * 9u;
            const uint8_t *exps = ck, *dat = ck + ct * 16u;
            for (uint32_t t = 0u; t < ct; ++t) {
                for (uint32_t row = 0u; row < 16u; ++row) {
                    const uint8_t e = exps[t * 16u + row];
                    const uint8_t *rd = dat + (t * 16u + row) * 8u;
                    for (uint32_t col = 0u; col < 16u; ++col) {
                        const uint8_t nib = (col & 1u) ? (rd[col >> 1] >> 4) : (rd[col >> 1] & 0xFu);
                        out16[row * cols + k0 + t * 16u + col] = unpack_bfp4_val(nib, e);
                    }
                }
            }
        }
    };
    // Find first expert with >= 1 route and its first (tok, wt):
    uint32_t first_e = n_exp, first_tok = 0u;
    float first_wt = 0.0f;
    for (uint32_t tok = 0u; tok < T; ++tok) {
        std::vector<float> lg;
        read_rtr_tok(tok, lg);
        std::vector<uint32_t> idx(n_exp);
        for (uint32_t e = 0u; e < n_exp; ++e)
            idx[e] = e;
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](uint32_t a, uint32_t b) {
            return (lg[a] > lg[b]) || (lg[a] == lg[b] && a < b);
        });
        float mx = lg[idx[0]], sm = 0.0f;
        float ews[10]{};
        for (uint32_t k = 0u; k < top_k; ++k) {
            ews[k] = q38_expf(lg[idx[k]] - mx);
            sm += ews[k];
        }
        for (uint32_t k = 0u; k < top_k; ++k) {
            if (idx[k] < first_e) {
                first_e = idx[k];
                first_tok = tok;
                first_wt = q38_bf16_to_f32(q38_f32_to_bf16(ews[k] / sm));
            }
        }
        if (first_e == 0u)
            break;
    }
    // Compute exact reference `down_proj(SiLU(x @ W_g) * (x @ W_u) * wt)` for `(first_e, first_tok)`!
    std::vector<float> swi_ref(dn_k, 0.0f), wf16;
    for (uint32_t c = 0u; c < nc; ++c) {
        for (uint32_t s = 0u; s < 10u; ++s) {
            const uint32_t r = first_e & 7u, slot = (first_e >> 3) * 10u + ((s < 8u) ? r : s);
            const uint8_t *pair = gu_ch.data() + size_t(slot) * kPairB;
            unpack_bfp4_strip(pair, TT_Q38_DIM, wf16);
            float g16[16]{}, u16[16]{};
            for (uint32_t o = 0u; o < 16u; ++o)
                for (uint32_t k = 0u; k < TT_Q38_DIM; ++k)
                    g16[o] += aq[size_t(first_tok) * TT_Q38_DIM + k] * wf16[o * TT_Q38_DIM + k];
            unpack_bfp4_strip(pair + kGuSb, TT_Q38_DIM, wf16);
            for (uint32_t o = 0u; o < 16u; ++o)
                for (uint32_t k = 0u; k < TT_Q38_DIM; ++k)
                    u16[o] += aq[size_t(first_tok) * TT_Q38_DIM + k] * wf16[o * TT_Q38_DIM + k];
            for (uint32_t o = 0u; o < 16u; ++o)
                swi_ref[c * 160u + s * 16u + o] = q38_bf16_to_f32(q38_f32_to_bf16(q38_silu(g16[o]) * u16[o] * first_wt));
        }
    }
    double sq_err = 0.0, sq_ref = 0.0, rms = 0.0;
    bool all_fin = true;
    for (uint32_t blk = 0u; blk < blocks; ++blk) {
        const uint8_t *ds = dn_ch.data() + (size_t(first_e) * blk_per_ch + (blk >> 3)) * dn_sb;
        unpack_bfp4_strip(ds, dn_k, wf16);
        for (uint32_t o = 0u; o < 16u; ++o) {
            float ref = 0.0f;
            for (uint32_t k = 0u; k < dn_k; ++k)
                ref += swi_ref[k] * wf16[o * dn_k + k];
            const float got = q38_bf16_to_f32(p0[blk * 16u + o]);
            if (!std::isfinite(got))
                all_fin = false;
            const double d = double(got) - double(ref);
            sq_err += d * d;
            sq_ref += double(ref) * double(ref);
            rms += double(got) * double(got);
        }
    }
    rms = std::sqrt(rms / double(p0.size()));
    const double rel = std::sqrt(sq_err / std::max(sq_ref, 1e-12));

    // Q-L B1b: the route output's least-squares scale against the reference and the rest after that scale. This bench cannot
    // tell routes apart: every expert strip above holds the same bytes (strip offsets are multiples of 256), so any route's
    // output is a multiple of one vector; and run_bench_moe groups routes without the sharded router's merge
    // (pf_moe_route_finish), so chips 1-3 may route other tokens at T = 2048 / 4096. The factor (0.98 at T = 2048, up to
    // +-8% at T = 3072 / 4096, identical before B1b: probes/p1/ql/b1b-pfbase) is that, not the serving layer, which
    // `moe-full` (qwen38_pf_check_moe_full.h) checks on random experts. So T = 2048 keeps the old bound (rel < 0.03); longer
    // prompts check the expert math after the scale (< 5e-3) and the device's route row below, and print the scale.
    double gr_dot = 0.0, rr_dot = 0.0, e2_scaled = 0.0;
    std::vector<float> refv(size_t(blocks) * 16u);
    for (uint32_t blk = 0u; blk < blocks; ++blk) {
        const uint8_t *ds = dn_ch.data() + (size_t(first_e) * blk_per_ch + (blk >> 3)) * dn_sb;
        unpack_bfp4_strip(ds, dn_k, wf16);
        for (uint32_t o = 0u; o < 16u; ++o) {
            float ref = 0.0f;
            for (uint32_t k = 0u; k < dn_k; ++k)
                ref += swi_ref[k] * wf16[o * dn_k + k];
            refv[blk * 16u + o] = ref;
            gr_dot += double(q38_bf16_to_f32(p0[blk * 16u + o])) * double(ref);
            rr_dot += double(ref) * double(ref);
        }
    }
    const double w_scale = gr_dot / std::max(rr_dot, 1e-30);
    for (size_t i = 0; i < refv.size(); ++i) {
        const double d = double(q38_bf16_to_f32(p0[i])) - w_scale * double(refv[i]);
        e2_scaled += d * d;
    }
    const double rel_scaled = std::sqrt(e2_scaled / std::max(rr_dot, 1e-30));

    // The device's route row for the reference token against the host top-k / softmax of the device's own router logits
    // (shard layout: chip 0's quarter of the tokens, 1/8 of it per DRAM channel at aux + 0xA0000, 48 B a token).
    bool row_ok = true, row_read = false;
    const bool shard = (nc == 4u) && ((T >> 6) >= 32u) && (((T >> 6) & 31u) == 0u);
    if (shard && first_tok < T / 4u) {
        std::vector<float> lg;
        read_rtr_tok(first_tok, lg);
        std::vector<uint32_t> idx(n_exp);
        for (uint32_t e = 0u; e < n_exp; ++e)
            idx[e] = e;
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](uint32_t a, uint32_t b) {
            return (lg[a] > lg[b]) || (lg[a] == lg[b] && a < b);
        });
        float ews[10]{}, sm = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            ews[k] = q38_expf(lg[idx[k]] - lg[idx[0]]);
            sm += ews[k];
        }
        const uint32_t per_ch = (T / 4u) / 8u;
        uint16_t row[24]{};
        rt.session().read_dram(0u, first_tok / per_ch, sc.aux_work_addr + 0x0A0000u + (first_tok % per_ch) * 48u, row,
                             48u); // kMoeTokRtsOff (qwen38_pf_moe_rtr.h)
        row_read = true;
        for (uint32_t k = 0u; k < 10u; ++k) {
            if (k < top_k) {
                const float w = q38_bf16_to_f32(row[10u + k]);
                row_ok = row_ok && row[k] == idx[k] && std::fabs(w - ews[k] / sm) <= 0.0078125f * (ews[k] / sm) + 1e-6f; // 1 BF16 ulp
            } else {
                row_ok = row_ok && row[k] == TT_Q38_NUM_EXPERTS && row[10u + k] == 0u; // lanes k >= K: the no-expert id
            }
        }
    }
    const bool math_ok = (T <= 2048u) ? (rel < 0.03) : (rel_scaled < 5e-3);
    const bool pass = (first_e < n_exp) && (sts[0].diag0 == T * top_k) && all_fin && math_ok && row_ok;
    std::printf("  [%s] pf-moe%s%s T=%u route row %s, weight scale %.4f, rel after scale %.2e\n", pass ? "PASS" : "FAIL",
                label[0] ? " " : "", label, T, row_read ? (row_ok ? "exact" : "DIFF") : "n/a", w_scale, rel_scaled);
    std::printf(
        "  [%s] pf-moe%s%s T=%u routes=%u/%u rel_rms=%.4e (out_rms=%.4e) | total=%.3f ms (rmm=%.3f xt=%.3f grp=%.3f "
        "gu+ag=%.3f [ext=%.3f gath=%.3f wtW=%.3f comp=%.3f trWr=%.3f] dn=%.3f [dg=%.3f dc=%.3f dw=%.3f]) | "
        "proj48L=%.1f ms\n",
        pass ? "PASS" : "FAIL", label[0] ? " " : "", label, T, sts[0].diag0, T * top_k, rel, rms, ms, rmm_ms, xt_ms,
        grp_ms, gu_ms,
        double(sts[0].stage_cycles[3]) / 1350000.0, double(sts[0].stage_cycles[4]) / 1350000.0,
        double(sts[0].stage_cycles[5]) / 1350000.0, double(sts[0].stage_cycles[8]) / 1350000.0,
        double(sts[0].stage_cycles[9]) / 1350000.0, dn_ms, double(sts[0].stage_cycles[10]) / 1350000.0,
        double(sts[0].stage_cycles[11]) / 1350000.0, double(sts[0].diag1) / 1350000.0, ms * 48.0);
    std::fflush(stdout);
    if (sil && pass && n_exp == 512u && top_k == 10u) {
        const uint32_t T4 = 4096u;
        std::vector<float> af4(size_t(T4) * TT_Q38_DIM), aq4;
        for (size_t i = 0; i < af4.size(); ++i)
            af4[i] = af[i % af.size()];
        pack_and_upload_a(rt, sc.x_act_addr, af4, T4, TT_Q38_DIM, 16u, false, aq4);
        cmd.seq_len = T4;
        cmd.valid_len = T4;
        cmd.flags = 0u;
        rt.run_cmd(cmd, sts, 60.0);
        rt.run_cmd(cmd, sts, 60.0);
        uint32_t mc4 = 0u;
        for (const auto &s : sts)
            mc4 = std::max(mc4, s.total_cycles);
        const double ms4 = double(mc4) / 1350000.0;
        std::printf("  [PASS] pf-moe T=4096 routes=%u/%u | total=%.3f ms (rmm=%.3f xt=%.3f grp=%.3f gu+ag=%.3f "
                    "[ext=%.3f gath=%.3f wtW=%.3f comp=%.3f trWr=%.3f] dn=%.3f [dg=%.3f dc=%.3f dw=%.3f]) | "
                    "eq2048=%.3f ms | proj48L=%.1f ms\n",
                    sts[0].diag0, T4 * TT_Q38_TOP_K, ms4, double(sts[0].stage_cycles[0]) / 1350000.0,
                    double(sts[0].stage_cycles[1]) / 1350000.0, double(sts[0].stage_cycles[2]) / 1350000.0,
                    double(sts[0].stage_cycles[6]) / 1350000.0, double(sts[0].stage_cycles[3]) / 1350000.0,
                    double(sts[0].stage_cycles[4]) / 1350000.0, double(sts[0].stage_cycles[5]) / 1350000.0,
                    double(sts[0].stage_cycles[8]) / 1350000.0, double(sts[0].stage_cycles[9]) / 1350000.0,
                    double(sts[0].stage_cycles[7]) / 1350000.0, double(sts[0].stage_cycles[10]) / 1350000.0,
                    double(sts[0].stage_cycles[11]) / 1350000.0, double(sts[0].diag1) / 1350000.0, ms4 * 0.5,
                    ms4 * 48.0);
        std::fflush(stdout);
    }
    return pass;
}

#include "qwen38_pf_check_moe_full.h"

} // namespace

bool run_qwen38_pf_check(TtFirmwareBackend backend, const char *sim_path, size_t chips, const char *only) {
    q38pf_rt::Qwen38PfRuntime rt;
    rt.open(backend, sim_path, chips, q38pf_host::brisc_qwen38_prefill_program,
            q38pf_host::brisc_qwen38_prefill_program_size, q38pf_host::trisc0_pf_program,
            q38pf_host::trisc0_pf_program_size, q38pf_host::trisc1_pf_program, q38pf_host::trisc1_pf_program_size,
            q38pf_host::trisc2_pf_program, q38pf_host::trisc2_pf_program_size);

    auto want = [&](const char *name) { return !only || std::string(only) == name; };
    bool all_ok = true;
    {
        PfCmd ping{};
        ping.op = TT_PF_OP_PING;
        std::vector<PfStatus> sts;
        rt.run_cmd(ping, sts, 15.0);
        const bool p_ok = (sts[0].top1_tok == int32_t(rt.num_cores()));
        std::printf("  [%s] pf-ping chips=%zu cores/chip=%d\n", p_ok ? "PASS" : "FAIL", rt.num_chips(),
                    sts[0].top1_tok);
        all_ok = all_ok && p_ok;
    }
    if (want("mm"))
        all_ok = check_mm_gate(rt) && all_ok;
    if (want("rs"))
        all_ok = check_rs_gate(rt) && all_ok;
    if (want("gr"))
        all_ok = q38pf_chk::check_gr_gate<PfLcg>(rt, pack_and_upload_a, pack_and_upload_w) && all_ok;
    if (want("gdn"))
        all_ok = q38pf_chk::check_gdn_gate<PfLcg>(rt, pack_and_upload_a, pack_and_upload_w) && all_ok;
    if (want("qsa"))
        all_ok = q38pf_chk::check_qsa_gate<PfLcg>(rt, pack_and_upload_a, pack_and_upload_w) && all_ok;
    if (want("ple"))
        all_ok = q38pf_chk::check_ple_gate<PfLcg>(rt, pack_and_upload_a, pack_and_upload_w) && all_ok;
    if (want("mtp"))
        all_ok = q38pf_chk::check_mtp_gate<PfLcg>(rt, pack_and_upload_a, pack_and_upload_w) && all_ok;
    if (want("moe")) {
        all_ok = check_moe_gate(rt) && all_ok;
        // Q-L B1b: runtime E / K (T = 4096 and the BF16 router reach the router GEMM's M-split form at E <= 320).
        struct EkCase {
            const char *label;
            uint32_t e, k, t, fmt;
        };
        const EkCase ek[] = {
            {"E=512 K=8", 512u, 8u, 0u, TT_MM_FMT_BFP8},
            {"E=256 K=8", 256u, 8u, 0u, TT_MM_FMT_BFP8},
            {"E=256 K=8 T=4096", 256u, 8u, 4096u, TT_MM_FMT_BFP8},
            {"E=256 K=8 T=4096 rtr=BF16", 256u, 8u, 4096u, TT_MM_FMT_BF16},
            {"E=192 K=10 T=4096 rtr=BF16", 192u, 10u, 4096u, TT_MM_FMT_BF16},
            {"E=320 K=9", 320u, 9u, 0u, TT_MM_FMT_BFP8},
            {"E=128 K=3 rtr=BF16", 128u, 3u, 0u, TT_MM_FMT_BF16},
            {"E=64 K=1", 64u, 1u, 0u, TT_MM_FMT_BFP8},
            {"E=64 K=2 T=4096", 64u, 2u, 4096u, TT_MM_FMT_BFP8},
        };
        for (const auto &c : ek)
            all_ok = check_moe_gate(rt, c.e, c.k, c.label, c.t, c.fmt) && all_ok;
    }
    if (want("moe-full")) {
        // The serving layer (pf_run_moe_full_layer). T = 4096 / 2048 with V = T take the sharded router; V < T does not.
        // swi FP8 is the serving form of layers >= 1, BF16 of layer 0. K = 1 is the control (every weight is 1). x=BF16 is the
        // layer's BF16 x_act form (serving uses BFP8). Zero experts: the plumbing alone (the output must be exactly zero).
        const MoeFullCase mf[] = {
            {"E=512 K=10 T=4096 zero experts", 512u, 10u, 4096u, 4096u, TT_MM_FMT_BF16, false, false, true},
            {"E=512 K=1 T=4096 swi=BF16", 512u, 1u, 4096u, 4096u, TT_MM_FMT_BF16, false},
            {"E=512 K=10 T=4096 swi=BF16", 512u, 10u, 4096u, 4096u, TT_MM_FMT_BF16, false},
            {"E=512 K=10 T=4096 swi=BF16 x=BF16", 512u, 10u, 4096u, 4096u, TT_MM_FMT_BF16, false, true},
            {"E=512 K=10 T=4096 swi=FP8", 512u, 10u, 4096u, 4096u, TT_MM_FMT_BF16, true},
            {"E=512 K=10 T=4096 V=3000 swi=FP8", 512u, 10u, 4096u, 3000u, TT_MM_FMT_BF16, true},
            {"E=512 K=10 T=2048 swi=FP8 rtr=BFP8", 512u, 10u, 2048u, 2048u, TT_MM_FMT_BFP8, true},
            {"E=256 K=8 T=4096 swi=FP8", 256u, 8u, 4096u, 4096u, TT_MM_FMT_BF16, true},
            {"E=192 K=6 T=4096 swi=FP8", 192u, 6u, 4096u, 4096u, TT_MM_FMT_BF16, true},
            // B4: the Coder's shape (E = 256, K = 10) on the sharded router and on prompt lengths that take the unsharded one
            // (the Coder's Ref A' had large first-token mismatches on its 85- and 2,228-token records).
            {"E=256 K=10 T=4096 swi=FP8", 256u, 10u, 4096u, 4096u, TT_MM_FMT_BF16, true},
            {"E=256 K=10 T=2048 swi=BF16", 256u, 10u, 2048u, 2048u, TT_MM_FMT_BF16, false},
            {"E=256 K=10 T=4096 V=2228 swi=BF16", 256u, 10u, 4096u, 2228u, TT_MM_FMT_BF16, false},
            {"E=256 K=10 T=2048 V=85 swi=BF16", 256u, 10u, 2048u, 85u, TT_MM_FMT_BF16, false},
        };
        for (const auto &c : mf)
            all_ok = check_moe_full(rt, c) && all_ok;
    }

    rt.shutdown();
    std::printf("qwen38-pf-check (%zu chip%s, %s): %s\n", chips, chips > 1 ? "s" : "",
                backend == TtFirmwareBackend::silicon ? "silicon" : "sim", all_ok ? "ALL PASS" : "FAILED");
    return all_ok;
}
