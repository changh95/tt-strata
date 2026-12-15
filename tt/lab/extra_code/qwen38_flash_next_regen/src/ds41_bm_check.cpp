// tt-strata Q-D D3: `tt-lab ds41-bm-check [--only ping|mvmul|mhc|attn]`: the DeepSeek decode test image (brisc_ds41_bm_test, TT_DS41_TEST=1)
// on the chips, each op against its host proxy (docs/tt/deepseek-lab.md "D3-0", D3-3). The image is booted with batch_mtp's runtime
// (Qwen38BmRuntime: same config, command block and status); qwen38_proxy.h is the bit-exact model of the Tensix MVMUL.
//   mvmul (D3-3 a): DeepSeek's matvec shapes through the 160 KB staging slots: K 512 (indexer wk), 1280 (wq_b, indexer wq_b),
//   2304 (expert and shared down), 4096 (wo_a), 5120 (wq_a, wkv, w1 / w3, router, head), 6144 (Engram wkv), 8192 (wo_b), in the
//   formats the converter writes (BFP8 qstrips LoFi and HiFi2, BFP4 strips, BF16 tensix rows), R = 1 and 4; every output bit-equal
//   to the proxy. The bandwidth cases time strips of the per-chip counts at R = 1.
//   mhc (D3-3 b): one mHC sub-block (80 owners, root Sinkhorn): the normed pre-mix (BF16), the parameter block and the state after
//   hc_post, bit-equal to ds41_mhc_math.h run on the host in the device's order; and within float tolerance of a double-precision
//   implementation of ds_ref's formulas (hc_mixes, hc_split_sinkhorn, hc_pre, rms_norm, hc_post), the meaning check.
//   attn (D3-3 c): one window-attention sub-block (wq_a + wkv, q / kv norms, RoPE, the ring, wq_b, 7 helpers a head, the merger with
//   the sink and the inverse RoPE, wo_a, wo_b) at positions 0, 9 and 300 (the ring wrapped): this position's latent, the 16 heads'
//   outputs a chip and y bit-equal to the host proxy (qwen38_proxy.h matvecs + ds41_attn_math.h), and close to ds_ref's formulas in
//   double on the unquantized weights (the BFP8 weights and BF16 activations are the difference).
#include "ds41_bm_check.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "ds41_bm_fw.h"
#include "ds41_mhc_math.h"
#include "ds41_attn_math.h"
#include "qwen38_bm_rt.h"
#include "qwen38_math.h"
#include "qwen38_proxy.h"
#include "requant.h"

namespace ds41bm_host {
const uint8_t brisc_ds41_bm_test_program[] = {
#include "brisc_ds41_bm_test.inc"
};
const size_t brisc_ds41_bm_test_program_size = sizeof(brisc_ds41_bm_test_program);
} // namespace ds41bm_host

namespace {

struct Lcg {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    uint32_t next_u32() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return uint32_t(s >> 32);
    }
    float next_f32() {
        return (float(int32_t(next_u32()) >> 8) / 8388608.0f) * 0.5f;
    }
};

bool check_ping(q38bm_rt::Qwen38BmRuntime &rt) {
    BmCmd cmd{};
    cmd.op = TT_DS41_OP_PING;
    std::vector<BmStatus> st;
    rt.run_cmd(cmd, st, 20.0);
    bool ok = true;
    for (size_t c = 0; c < rt.num_chips(); ++c) {
        ok = ok && uint32_t(st[c].top1_tok[0]) == rt.num_helpers();
    }
    std::printf("  [ds41-ping] %s (%zu chips, %u leads + %u helpers/chip)\n", ok ? "PASS" : "FAIL", rt.num_chips(), rt.num_leads(),
                rt.num_helpers());
    return ok;
}

struct MatCase {
    const char *name;
    uint32_t rows;
    uint32_t cols;
    uint32_t strips;
    uint32_t wfmt;
    bool hifi2;
};

uint32_t raw_strip_bytes(uint32_t wfmt, uint32_t cols) {
    return wfmt == TT_Q38_WFMT_BFP4 ? cols * 9u : (wfmt == TT_Q38_WFMT_BFP8 ? cols * 17u : cols * 32u);
}

bool check_mvmul(q38bm_rt::Qwen38BmRuntime &rt) {
    const std::vector<MatCase> cases = {
        {"R1-BF16-512 ix_wk", 1u, 512u, 16u, TT_Q38_WFMT_BF16, true},
        {"R1-BFP8-1280 wq_b", 1u, 1280u, 32u, TT_Q38_WFMT_BFP8, true},
        {"R1-BF16-1280 ix_wq_b", 1u, 1280u, 16u, TT_Q38_WFMT_BF16, true},
        {"R1-BFP4-2304 down", 1u, 2304u, 32u, TT_Q38_WFMT_BFP4, false},
        {"R1-BFP8-2304 sh_down", 1u, 2304u, 16u, TT_Q38_WFMT_BFP8, true},
        {"R1-BFP8-4096 wo_a", 1u, 4096u, 16u, TT_Q38_WFMT_BFP8, true},
        {"R1-BFP4-5120 w1/w3", 1u, 5120u, 32u, TT_Q38_WFMT_BFP4, false},
        {"R1-BFP8-5120 wq_a", 1u, 5120u, 16u, TT_Q38_WFMT_BFP8, true},
        {"R1-BFP8-5120 LoFi", 1u, 5120u, 16u, TT_Q38_WFMT_BFP8, false},
        {"R1-BF16-5120 router", 1u, 5120u, 16u, TT_Q38_WFMT_BF16, true},
        {"R1-BFP8-6144 eg_wkv", 1u, 6144u, 16u, TT_Q38_WFMT_BFP8, true},
        {"R1-BFP8-8192 wo_b", 1u, 8192u, 16u, TT_Q38_WFMT_BFP8, true},
        {"R4-BFP8-8192 wo_b", 4u, 8192u, 16u, TT_Q38_WFMT_BFP8, true},
        {"R4-BFP4-5120 w1/w3", 4u, 5120u, 16u, TT_Q38_WFMT_BFP4, false},
        {"R4-BF16-5120 router", 4u, 5120u, 8u, TT_Q38_WFMT_BF16, true},
        {"R1-BFP4-tail-2320", 1u, 2320u, 8u, TT_Q38_WFMT_BFP4, false},
        {"bw-R1-BFP8-8192x80 wo_b", 1u, 8192u, 80u, TT_Q38_WFMT_BFP8, true},
        {"bw-R1-BFP8-1280x512 wq_b", 1u, 1280u, 512u, TT_Q38_WFMT_BFP8, true},
        {"bw-R1-BFP4-5120x36 w1", 1u, 5120u, 36u, TT_Q38_WFMT_BFP4, false},
        {"bw-R1-BF16-5120x24 router", 1u, 5120u, 24u, TT_Q38_WFMT_BF16, true},
        {"bw-R1-BFP8-5120x2020 head", 1u, 5120u, 2020u, TT_Q38_WFMT_BFP8, true},
    };
    Lcg rng;
    bool all_ok = true;
    for (const auto &tc : cases) {
        const uint32_t raw_sb = raw_strip_bytes(tc.wfmt, tc.cols);
        const uint32_t sb = q38bm_rt::align64(raw_sb);
        const uint32_t per_ch = (tc.strips + 7u) / 8u;
        const uint32_t dram_addr = rt.alloc_dram_all_ch(per_ch * sb);
        const uint32_t k_tiles = tc.cols / 16u;
        const bool row1 = (tc.rows == 1u);
        const uint32_t ng = row1 ? 1u : ((tc.rows + 7u) >> 3);

        std::vector<uint16_t> x_rowmajor(size_t(tc.rows) * tc.cols);
        for (uint16_t &v : x_rowmajor) {
            v = q38_f32_to_bf16(rng.next_f32());
        }
        std::vector<uint16_t> x_dev;
        if (row1) {
            x_dev = x_rowmajor;
        } else {
            x_dev.assign(size_t(ng) * k_tiles * 128u, 0u);                     // [G][k_tiles][8][16], unused rows zero
            for (uint32_t r = 0u; r < tc.rows; ++r) {
                const uint32_t g = r >> 3, lr = r & 7u;
                for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                    std::memcpy(x_dev.data() + ((size_t(g) * k_tiles + kt) * 8u + lr) * 16u,
                                x_rowmajor.data() + size_t(r) * tc.cols + kt * 16u, 32u);
                }
            }
        }
        const bool do_verify = (tc.strips <= 32u);
        std::vector<uint8_t> packed_all(size_t(tc.strips) * raw_sb, 0u);
        if (do_verify) {
            std::vector<float> rows_f32(16u * tc.cols);
            std::vector<uint16_t> rows_bf16(16u * tc.cols);
            for (uint32_t s = 0u; s < tc.strips; ++s) {
                for (size_t i = 0; i < rows_f32.size(); ++i) {
                    rows_f32[i] = rng.next_f32();
                    rows_bf16[i] = q38_f32_to_bf16(rows_f32[i]);
                }
                if (tc.wfmt == TT_Q38_WFMT_BFP4) {
                    pack_bfp4_strip(rows_f32.data(), tc.cols, packed_all.data() + size_t(s) * raw_sb);
                } else if (tc.wfmt == TT_Q38_WFMT_BFP8) {
                    pack_bfp8_qstrip(rows_f32.data(), tc.cols, packed_all.data() + size_t(s) * raw_sb);
                } else {
                    pack_bf16_tensix_rows(rows_bf16.data(), tc.cols, packed_all.data() + size_t(s) * raw_sb);
                }
            }
        } else {
            for (size_t i = 0; i < packed_all.size(); i += 4u) {
                packed_all[i] = 0x7Fu;
            }
        }
        std::vector<uint8_t> ch_buf(size_t(per_ch) * sb, 0u);
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            std::fill(ch_buf.begin(), ch_buf.end(), 0u);
            for (uint32_t q = 0u; q < per_ch; ++q) {
                const uint32_t s = q * 8u + ch;
                if (s < tc.strips) {
                    std::memcpy(ch_buf.data() + size_t(q) * sb, packed_all.data() + size_t(s) * raw_sb, raw_sb);
                }
            }
            for (size_t c = 0; c < rt.num_chips(); ++c) {
                rt.session().write_dram(c, ch, dram_addr, ch_buf.data(), ch_buf.size());
            }
        }
        for (size_t c = 0; c < rt.num_chips(); ++c) {
            rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, x_dev.data(), x_dev.size() * sizeof(uint16_t));
        }
        BmCmd cmd{};
        cmd.op = TT_DS41_OP_BENCH_MVMUL;
        cmd.rows = tc.rows;
        cmd.arg0 = dram_addr;
        cmd.arg1 = tc.cols;
        cmd.arg2 = tc.strips;
        cmd.arg3 = tc.wfmt;
        cmd.arg4 = sb;
        cmd.flags = tc.hifi2 ? TT_BM_FLAG_BENCH_HIFI2 : 0u;
        std::vector<BmStatus> st;
        rt.run_cmd(cmd, st, 30.0);
        uint32_t max_cyc = 0u, errs = 0u;
        for (size_t c = 0; c < rt.num_chips(); ++c) {
            max_cyc = std::max(max_cyc, st[c].total_cycles);
            errs += st[c].bench_errors;
        }
        const double us = double(max_cyc) / 1350.0;
        const double bw = (double(tc.strips) * double(sb)) / (us * 1e3);
        uint32_t bit_diffs = 0u;
        if (do_verify) {
            const uint32_t out_gstride = row1 ? 64u : 512u;
            std::vector<float> got(size_t(tc.strips) * ng * (out_gstride / 4u));
            float ref_g[8u * 16u]{};
            for (size_t c = 0; c < rt.num_chips(); ++c) {                      // every chip computed the same strips
                rt.session().read_root_l1(c, TT_BM_L1_SUB_BUF_ADDR, got.data(), got.size() * sizeof(float));
                for (uint32_t s = 0u; s < tc.strips; ++s) {
                    for (uint32_t g = 0u; g < ng; ++g) {
                        const uint32_t ar = std::min(8u, tc.rows - g * 8u);
                        q38proxy::proxy_mvmul_strip(packed_all.data() + size_t(s) * raw_sb, tc.cols, tc.wfmt,
                                                    x_rowmajor.data() + size_t(g * 8u) * tc.cols, ar, ref_g, !tc.hifi2);
                        const float *gp = got.data() + (size_t(s) * ng + g) * (out_gstride / 4u);
                        for (uint32_t r = 0u; r < ar; ++r) {
                            for (uint32_t l = 0u; l < 16u; ++l) {
                                bit_diffs += std::bit_cast<uint32_t>(gp[r * 16u + l]) != std::bit_cast<uint32_t>(ref_g[r * 16u + l]);
                            }
                        }
                    }
                }
            }
        }
        const bool ok = bit_diffs == 0u && errs == 0u;
        all_ok = all_ok && ok;
        std::printf("  [ds41-mvmul %-27s] %s  R=%u  strip=%6u B  lat=%8.2f us  eff_bw=%6.1f GB/s/chip  bit_diffs=%u%s\n", tc.name,
                    ok ? "PASS" : "FAIL", tc.rows, raw_sb, us, bw, bit_diffs, do_verify ? "" : " (timing only)");
    }
    return all_ok;
}

struct MhcCase {
    const char *name;
    float h_scale;
    float fn_scale;
    bool one_hot_pre;
};

bool check_mhc(q38bm_rt::Qwen38BmRuntime &rt) {
    constexpr uint32_t D = TT_DS41_DIM, HC = TT_DS41_HC, NO = TT_DS41_MHC_OWNERS, ND = TT_DS41_MHC_DIMS;
    constexpr uint32_t kW = 81920u, kY = 102400u, kMisc = 122880u, kBlk = kMisc + 256u;
    const float eps = 1e-20f, hc_eps = 1e-6f;
    const uint32_t iters = TT_DS41_HC_ITERS;
    const MhcCase cases[] = {{"one-hot pre, unit state", 1.0f, 0.02f, true}, {"mixed pre, large state", 30.0f, 0.005f, false},
                             {"mixed pre, small state", 1e-3f, 0.05f, false}};
    Lcg rng;
    const uint32_t fn_dram = rt.alloc_dram_all_ch(10u * TT_DS41_MHC_FN_FLOATS * 4u);
    const uint32_t blk_dram = rt.alloc_dram_all_ch(kBlk);
    bool all_ok = true;
    for (const auto &tc : cases) {
        std::vector<float> h(size_t(HC) * D), fn(size_t(TT_DS41_HC_MIX) * HC * D), w(D), y(D), misc(64, 0.0f);
        for (float &v : h) v = rng.next_f32() * 2.0f * tc.h_scale;
        for (float &v : fn) v = rng.next_f32() * 2.0f * tc.fn_scale;
        for (float &v : w) v = 1.0f + rng.next_f32();
        for (float &v : y) v = rng.next_f32() * 4.0f;
        float *base = misc.data(), *scale = misc.data() + 24;
        for (uint32_t i = 0; i < 24u; ++i) base[i] = rng.next_f32() * 2.0f;
        scale[0] = 0.5f + rng.next_f32();
        scale[1] = 0.5f + rng.next_f32();
        scale[2] = 1.0f + rng.next_f32() * 2.0f;
        misc[27] = eps;
        misc[28] = hc_eps;
        float *pre_in = misc.data() + 32;
        if (tc.one_hot_pre) {
            pre_in[0] = 1.0f;
        } else {
            pre_in[0] = 0.55f; pre_in[1] = 0.35f; pre_in[2] = 0.8f; pre_in[3] = 0.15f;
        }
        // owner-major hc_fn: block o = [24][4][64], fn[i][j * D + 64 o + d]
        std::vector<float> fn_own(size_t(NO) * TT_DS41_MHC_FN_FLOATS);
        for (uint32_t o = 0; o < NO; ++o)
            for (uint32_t i = 0; i < TT_DS41_HC_MIX; ++i)
                for (uint32_t j = 0; j < HC; ++j)
                    for (uint32_t d = 0; d < ND; ++d)
                        fn_own[size_t(o) * TT_DS41_MHC_FN_FLOATS + (i * HC + j) * ND + d] = fn[size_t(i) * HC * D + j * D + o * ND + d];
        for (uint32_t ch = 0; ch < 8u; ++ch) {
            std::vector<float> buf(size_t(10) * TT_DS41_MHC_FN_FLOATS, 0.0f);
            for (uint32_t q = 0; q < 10u; ++q) {
                const uint32_t o = q * 8u + ch;
                std::memcpy(buf.data() + size_t(q) * TT_DS41_MHC_FN_FLOATS, fn_own.data() + size_t(o) * TT_DS41_MHC_FN_FLOATS,
                            TT_DS41_MHC_FN_FLOATS * 4u);
            }
            for (size_t c = 0; c < rt.num_chips(); ++c) rt.session().write_dram(c, ch, fn_dram, buf.data(), buf.size() * 4u);
        }
        std::vector<uint8_t> blk(kBlk, 0u);
        std::memcpy(blk.data(), h.data(), h.size() * 4u);
        std::memcpy(blk.data() + kW, w.data(), D * 4u);
        std::memcpy(blk.data() + kY, y.data(), D * 4u);
        std::memcpy(blk.data() + kMisc, misc.data(), 256u);
        for (size_t c = 0; c < rt.num_chips(); ++c) rt.session().write_dram(c, 0u, blk_dram, blk.data(), blk.size());

        BmCmd cmd{};
        cmd.op = TT_DS41_OP_MHC_TEST;
        cmd.rows = 1u;
        cmd.arg0 = fn_dram;
        cmd.arg1 = blk_dram;
        cmd.arg2 = iters;
        std::vector<BmStatus> st;
        rt.run_cmd(cmd, st, 30.0);

        // the proxy: the device's own arithmetic, in its order
        std::vector<float> parts(size_t(NO) * TT_DS41_MHC_PART_FLOATS), xs(size_t(NO) * ND);
        std::vector<float> hown(size_t(NO) * HC * ND);
        for (uint32_t o = 0; o < NO; ++o) {
            for (uint32_t j = 0; j < HC; ++j)
                std::memcpy(hown.data() + (size_t(o) * HC + j) * ND, h.data() + size_t(j) * D + o * ND, ND * 4u);
            ds41_mhc_owner_partials(fn_own.data() + size_t(o) * TT_DS41_MHC_FN_FLOATS, hown.data() + size_t(o) * HC * ND, pre_in,
                                    parts.data() + size_t(o) * TT_DS41_MHC_PART_FLOATS, xs.data() + size_t(o) * ND);
        }
        Ds41MhcParams want_p{};
        ds41_mhc_root(parts.data(), NO, scale, base, eps, hc_eps, iters, want_p);
        std::vector<uint16_t> want_xn(D);
        std::vector<float> want_h(size_t(HC) * D);
        for (uint32_t o = 0; o < NO; ++o) {
            ds41_mhc_owner_norm(xs.data() + size_t(o) * ND, want_p.r_x, w.data() + o * ND, want_xn.data() + o * ND);
            ds41_mhc_owner_post(hown.data() + size_t(o) * HC * ND, y.data() + o * ND, want_p);
            for (uint32_t j = 0; j < HC; ++j)
                std::memcpy(want_h.data() + size_t(j) * D + o * ND, hown.data() + (size_t(o) * HC + j) * ND, ND * 4u);
        }
        // the meaning: ds_ref's formulas in double
        double ss = 0.0;
        for (float v : h) ss += double(v) * v;
        const double r = 1.0 / std::sqrt(ss / double(HC * D) + double(eps));
        double mix[24];
        for (uint32_t i = 0; i < 24u; ++i) {
            double a = 0.0;
            for (size_t k = 0; k < size_t(HC) * D; ++k) a += double(fn[size_t(i) * HC * D + k]) * h[k];
            mix[i] = a * r;
        }
        auto sig = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
        double dpre[4], dpost[4], dc[16];
        for (uint32_t j = 0; j < 4u; ++j) {
            dpre[j] = sig(mix[j] * scale[0] + base[j]) + hc_eps;
            dpost[j] = 2.0 * sig(mix[4 + j] * scale[1] + base[4 + j]);
        }
        for (uint32_t j = 0; j < 4u; ++j) {
            double row[4], m = -1e300, s = 0.0;
            for (uint32_t k = 0; k < 4u; ++k) { row[k] = mix[8 + j * 4 + k] * scale[2] + base[8 + j * 4 + k]; m = std::max(m, row[k]); }
            for (uint32_t k = 0; k < 4u; ++k) { row[k] = std::exp(row[k] - m); s += row[k]; }
            for (uint32_t k = 0; k < 4u; ++k) dc[j * 4 + k] = row[k] / s + hc_eps;
        }
        auto colnorm = [&]() { for (uint32_t k = 0; k < 4u; ++k) { double s = 0; for (uint32_t j = 0; j < 4u; ++j) s += dc[j * 4 + k];
                                   for (uint32_t j = 0; j < 4u; ++j) dc[j * 4 + k] /= (s + hc_eps); } };
        colnorm();
        for (uint32_t it = 1; it < iters; ++it) {
            for (uint32_t j = 0; j < 4u; ++j) { double s = 0; for (uint32_t k = 0; k < 4u; ++k) s += dc[j * 4 + k];
                                                for (uint32_t k = 0; k < 4u; ++k) dc[j * 4 + k] /= (s + hc_eps); }
            colnorm();
        }
        std::vector<double> dx(D);
        double sx = 0.0;
        for (uint32_t d = 0; d < D; ++d) {
            double a = 0.0;
            for (uint32_t j = 0; j < 4u; ++j) a += double(pre_in[j]) * h[size_t(j) * D + d];
            dx[d] = a;
            sx += a * a;
        }
        const double rx = 1.0 / std::sqrt(sx / double(D) + double(eps));
        double err_p = 0.0, err_x = 0.0, err_h = 0.0;
        for (uint32_t j = 0; j < 4u; ++j) {
            err_p = std::max(err_p, std::fabs(want_p.pre[j] - dpre[j]) / std::fabs(dpre[j]));
            err_p = std::max(err_p, std::fabs(want_p.post[j] - dpost[j]) / std::fabs(dpost[j]));
        }
        for (uint32_t i = 0; i < 16u; ++i) err_p = std::max(err_p, std::fabs(want_p.comb[i] - dc[i]) / std::fabs(dc[i]));
        for (uint32_t d = 0; d < D; ++d) {
            const double xv = dx[d] * rx * w[d];
            err_x = std::max(err_x, std::fabs(double(q38_bf16_to_f32(want_xn[d])) - xv) / (std::fabs(xv) + 1e-30));
            for (uint32_t k = 0; k < 4u; ++k) {                                // error relative to the terms' magnitude (they cancel)
                double a = dpost[k] * y[d], mag = std::fabs(dpost[k] * y[d]);
                for (uint32_t j = 0; j < 4u; ++j) {
                    a += dc[j * 4 + k] * h[size_t(j) * D + d];
                    mag += std::fabs(dc[j * 4 + k] * h[size_t(j) * D + d]);
                }
                err_h = std::max(err_h, std::fabs(want_h[size_t(k) * D + d] - a) / (mag + 1e-30));
            }
        }
        const bool meaning_ok = err_p < 1e-4 && err_x < 1.0 / 128.0 && err_h < 1e-5;   // fp32 rounding; BF16 x_n: half an ulp

        uint32_t diffs = 0u, max_cyc = 0u;
        for (size_t c = 0; c < rt.num_chips(); ++c) {
            std::vector<uint16_t> got_xn(D);
            std::vector<float> got_h(size_t(HC) * D);
            Ds41MhcParams got_p{};
            rt.session().read_root_l1(c, TT_BM_L1_X_ACT_ADDR, got_xn.data(), D * 2u);
            rt.session().read_root_l1(c, TT_DS41_L1_MHC_PSRC_ADDR, &got_p, sizeof(got_p));
            rt.session().read_root_l1(c, TT_BM_L1_SUB_BUF_ADDR, got_h.data(), got_h.size() * 4u);
            for (uint32_t d = 0; d < D; ++d) diffs += got_xn[d] != want_xn[d];
            const float *gp = &got_p.pre[0], *wp = &want_p.pre[0];
            for (uint32_t i = 0; i < 25u; ++i) diffs += std::bit_cast<uint32_t>(gp[i]) != std::bit_cast<uint32_t>(wp[i]);
            for (size_t i = 0; i < got_h.size(); ++i) diffs += std::bit_cast<uint32_t>(got_h[i]) != std::bit_cast<uint32_t>(want_h[i]);
            max_cyc = std::max(max_cyc, st[c].total_cycles);
        }
        const bool ok = diffs == 0u && meaning_ok;
        all_ok = all_ok && ok;
        std::printf("  [ds41-mhc %-26s] %s  bit_diffs=%u (x_n, params, state; 4 chips)  vs ds_ref formulas: params %.2e x_n %.2e "
                    "state %.2e  lat=%.2f us\n", tc.name, ok ? "PASS" : "FAIL", diffs, err_p, err_x, err_h, double(max_cyc) / 1350.0);
    }
    return all_ok;
}

// A global [rows][k] float matrix's 16-row strips [first, first + n) packed as BFP8 qstrips.
std::vector<uint8_t> pack_rows_bfp8(const std::vector<float> &m, uint32_t k, uint32_t first_row, uint32_t n_strips) {
    std::vector<uint8_t> out(size_t(n_strips) * k * 17u);
    for (uint32_t s = 0; s < n_strips; ++s) {
        pack_bfp8_qstrip(m.data() + (size_t(first_row) + size_t(s) * 16u) * k, k, out.data() + size_t(s) * k * 17u);
    }
    return out;
}

// Upload strips (raw_sb bytes each) to every chip's channels: strip s on channel s & 7 at dram + (s >> 3) * sb.
void upload_strips(q38bm_rt::Qwen38BmRuntime &rt, size_t chip, uint32_t dram, const std::vector<uint8_t> &strips, uint32_t n,
                   uint32_t raw_sb, uint32_t sb) {
    const uint32_t per_ch = (n + 7u) / 8u;
    std::vector<uint8_t> buf(size_t(per_ch) * sb);
    for (uint32_t ch = 0; ch < 8u; ++ch) {
        std::fill(buf.begin(), buf.end(), 0u);
        for (uint32_t q = 0; q < per_ch; ++q) {
            const uint32_t s = q * 8u + ch;
            if (s < n) {
                std::memcpy(buf.data() + size_t(q) * sb, strips.data() + size_t(s) * raw_sb, raw_sb);
            }
        }
        rt.session().write_dram(chip, ch, dram, buf.data(), buf.size());
    }
}

// The proxy's R = 1 matvec of n strips (HiFi2 BFP8) with x -> n * 16 FP32.
void proxy_mv(const std::vector<uint8_t> &strips, uint32_t k, uint32_t n, const uint16_t *x, float *out) {
    for (uint32_t s = 0; s < n; ++s) {
        q38proxy::proxy_mvmul_strip(strips.data() + size_t(s) * k * 17u, k, TT_Q38_WFMT_BFP8, x, 1u, out + size_t(s) * 16u, false);
    }
}

double rel_l2(const std::vector<double> &want, const std::vector<float> &got) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        num += (double(got[i]) - want[i]) * (double(got[i]) - want[i]);
        den += want[i] * want[i];
    }
    return std::sqrt(num / (den + 1e-300));
}

bool check_attn_win(q38bm_rt::Qwen38BmRuntime &rt) {
    constexpr uint32_t D = TT_DS41_DIM, NC = TT_DS41_CHIPS, HD = TT_DS41_HEAD_DIM, QL = TT_DS41_Q_LORA, OL = TT_DS41_O_LORA;
    constexpr uint32_t NOA = TT_DS41_O_GROUPS * OL;                                 // 8,192
    constexpr uint32_t QB = TT_DS41_HEADS * HD;                                     // 32,768
    if (rt.num_chips() != NC) {
        std::printf("  [ds41-attn] needs 4 chips\n");
        return false;
    }
    Lcg rng;
    auto fill = [&](std::vector<float> &v, float sc) { for (float &e : v) e = rng.next_f32() * sc; };
    std::vector<float> wqa(size_t(QL) * D), wkv(size_t(HD) * D), wqb(size_t(QB) * QL), woa(size_t(NOA) * 4096u), wob(size_t(D) * NOA);
    fill(wqa, 2.0f / std::sqrt(float(D)));
    fill(wkv, 2.0f / std::sqrt(float(D)));
    fill(wqb, 2.0f / std::sqrt(float(QL)));
    fill(woa, 2.0f / std::sqrt(4096.0f));
    fill(wob, 2.0f / std::sqrt(float(NOA)));
    const uint32_t sbA = q38bm_rt::align64(D * 17u), sbB = q38bm_rt::align64(QL * 17u), sbC = q38bm_rt::align64(4096u * 17u),
                   sbD = q38bm_rt::align64(NOA * 17u);
    const uint32_t dA = rt.alloc_dram_all_ch(4u * sbA), dB = rt.alloc_dram_all_ch(64u * sbB), dC = rt.alloc_dram_all_ch(16u * sbC),
                   dD = rt.alloc_dram_all_ch(10u * sbD), dRing = rt.alloc_dram_all_ch(16u * 1024u), dMisc = rt.alloc_dram_all_ch(8192u);
    std::vector<std::vector<uint8_t>> sA(NC), sB(NC), sC(NC), sDm(NC);
    for (uint32_t c = 0; c < NC; ++c) {
        sA[c] = pack_rows_bfp8(wqa, D, c * TT_DS41_Q_LORA_CHIP, 20u);
        const auto kvs = pack_rows_bfp8(wkv, D, c * TT_DS41_KV_CHIP, 8u);
        sA[c].insert(sA[c].end(), kvs.begin(), kvs.end());
        sB[c] = pack_rows_bfp8(wqb, QL, c * TT_DS41_HEADS_CHIP * HD, 512u);
        sC[c] = pack_rows_bfp8(woa, 4096u, c * TT_DS41_O_GROUPS_CHIP * OL, 128u);
        sDm[c] = pack_rows_bfp8(wob, NOA, c * TT_DS41_DIM_CHIP, 80u);
        upload_strips(rt, c, dA, sA[c], 28u, D * 17u, sbA);
        upload_strips(rt, c, dB, sB[c], 512u, QL * 17u, sbB);
        upload_strips(rt, c, dC, sC[c], 128u, 4096u * 17u, sbC);
        upload_strips(rt, c, dD, sDm[c], 80u, NOA * 17u, sbD);
    }
    std::vector<float> qn(QL), kvn(HD), sinks(TT_DS41_HEADS);
    for (float &v : qn) v = 1.0f + rng.next_f32();
    for (float &v : kvn) v = 1.0f + rng.next_f32();
    for (float &v : sinks) v = rng.next_f32() * 4.0f;
    const float eps = 1e-20f;
    constexpr float kScale = 0.044194173824159216f;
    const uint32_t positions[] = {0u, 9u, 300u};
    bool all_ok = true;
    for (uint32_t pos : positions) {
        std::vector<uint16_t> x(D);
        for (uint16_t &v : x) v = q38_f32_to_bf16(rng.next_f32() * 3.0f);
        std::vector<float> cs(TT_DS41_ROPE_DIM);
        for (uint32_t i = 0; i < TT_DS41_ROPE_DIM / 2u; ++i) {
            const double ang = double(pos) * std::pow(10000.0, -2.0 * double(i) / double(TT_DS41_ROPE_DIM));
            cs[2u * i] = float(std::cos(ang));
            cs[2u * i + 1u] = float(std::sin(ang));
        }
        std::vector<uint16_t> ring(size_t(TT_DS41_WINDOW) * HD, 0u);                  // earlier positions' latents
        for (uint32_t p = (pos >= TT_DS41_WINDOW ? pos - TT_DS41_WINDOW + 1u : 0u); p < pos; ++p) {
            for (uint32_t d = 0; d < HD; ++d) ring[size_t(p % TT_DS41_WINDOW) * HD + d] = q38_f32_to_bf16(rng.next_f32() * 2.0f);
        }
        // misc: desc + floats
        std::vector<uint32_t> misc(2048u, 0u);
        const uint32_t desc[10] = {dA, sbA, dB, sbB, dC, sbC, dD, sbD, dRing, pos};
        std::memcpy(misc.data(), desc, sizeof(desc));
        auto put = [&](uint32_t off, const float *v, uint32_t n) { std::memcpy(misc.data() + off, v, n * 4u); };
        put(TT_DS41_ATT_MISC_QN, qn.data(), QL);
        put(TT_DS41_ATT_MISC_KVN, kvn.data(), HD);
        put(TT_DS41_ATT_MISC_SINK, sinks.data(), TT_DS41_HEADS);
        put(TT_DS41_ATT_MISC_CS, cs.data(), TT_DS41_ROPE_DIM);
        put(TT_DS41_ATT_MISC_EPS, &eps, 1u);
        for (size_t c = 0; c < NC; ++c) {
            rt.session().write_dram(c, 0u, dMisc, misc.data(), 8192u);
            for (uint32_t ch = 0; ch < 8u; ++ch) {
                std::vector<uint16_t> rb(16u * HD);
                for (uint32_t q = 0; q < 16u; ++q) std::memcpy(rb.data() + size_t(q) * HD, ring.data() + size_t(q * 8u + ch) * HD, HD * 2u);
                rt.session().write_dram(c, ch, dRing, rb.data(), rb.size() * 2u);
            }
            rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, x.data(), D * 2u);
        }
        BmCmd cmd{};
        cmd.op = TT_DS41_OP_ATTN_WIN_TEST;
        cmd.rows = 1u;
        cmd.arg0 = dMisc;
        std::vector<BmStatus> st;
        rt.run_cmd(cmd, st, 60.0);

        // the proxy
        std::vector<float> ag(size_t(NC) * 28u * 16u);
        for (uint32_t c = 0; c < NC; ++c) proxy_mv(sA[c], D, 28u, x.data(), ag.data() + size_t(c) * 28u * 16u);
        std::vector<float> qa(QL), kv(HD);
        for (uint32_t c = 0; c < NC; ++c)
            for (uint32_t s2 = 0; s2 < 28u; ++s2)
                for (uint32_t l = 0; l < 16u; ++l) {
                    const float v = ag[(size_t(c) * 28u + s2) * 16u + l];
                    if (s2 < 20u) qa[c * 320u + s2 * 16u + l] = v; else kv[c * 128u + (s2 - 20u) * 16u + l] = v;
                }
        const float rq = ds41_rms_scale(qa.data(), QL, 1.0f / float(QL), eps);
        std::vector<uint16_t> xq(QL);
        for (uint32_t i = 0; i < QL; ++i) xq[i] = q38_f32_to_bf16(qa[i] * rq * qn[i]);
        const float rk = ds41_rms_scale(kv.data(), HD, 1.0f / float(HD), eps);
        for (uint32_t i = 0; i < HD; ++i) kv[i] = kv[i] * rk * kvn[i];
        ds41_rope_tail(kv.data(), cs.data(), false);
        std::vector<uint16_t> want_ring(HD);
        for (uint32_t i = 0; i < HD; ++i) want_ring[i] = q38_f32_to_bf16(kv[i]);
        std::vector<uint16_t> ring2 = ring;
        std::memcpy(ring2.data() + size_t(pos % TT_DS41_WINDOW) * HD, want_ring.data(), HD * 2u);
        uint32_t slots[TT_DS41_WINDOW];
        const uint32_t nrows = ds41_window_slots(pos, slots);
        std::vector<std::vector<uint16_t>> heads(NC, std::vector<uint16_t>(size_t(TT_DS41_HEADS_CHIP) * HD));
        std::vector<float> qall(size_t(NC) * TT_DS41_HEADS_CHIP * HD);
        for (uint32_t c = 0; c < NC; ++c) {
            float *qc = qall.data() + size_t(c) * TT_DS41_HEADS_CHIP * HD;
            proxy_mv(sB[c], QL, 512u, xq.data(), qc);
            for (uint32_t h = 0; h < TT_DS41_HEADS_CHIP; ++h) {
                std::vector<float> parts(size_t(TT_DS41_ATTN_PARTS) * TT_DS41_ATTN_PART_STRIDE, 0.0f);
                for (uint32_t p = 0; p < TT_DS41_ATTN_PARTS; ++p) {
                    std::vector<float> q(qc + size_t(h) * HD, qc + size_t(h + 1u) * HD);
                    ds41_rope_tail(q.data(), cs.data(), false);
                    uint32_t first = 0, count = 0;
                    ds41_attn_part_rows(nrows, p, first, count);
                    std::vector<uint16_t> rows(size_t(count) * HD);
                    for (uint32_t j = 0; j < count; ++j)
                        std::memcpy(rows.data() + size_t(j) * HD, ring2.data() + size_t(slots[first + j]) * HD, HD * 2u);
                    ds41_attn_partial(q.data(), rows.data(), count, kScale, parts.data() + size_t(p) * TT_DS41_ATTN_PART_STRIDE);
                }
                std::vector<float> o(HD);
                ds41_attn_merge(parts.data(), TT_DS41_ATTN_PARTS, sinks[c * TT_DS41_HEADS_CHIP + h], cs.data(), o.data());
                for (uint32_t d = 0; d < HD; ++d) heads[c][size_t(h) * HD + d] = q38_f32_to_bf16(o[d]);
            }
        }
        std::vector<float> oa(NOA);
        for (uint32_t c = 0; c < NC; ++c) {
            std::vector<uint8_t> g0(sC[c].begin(), sC[c].begin() + 64 * 4096 * 17), g1(sC[c].begin() + 64 * 4096 * 17, sC[c].end());
            proxy_mv(g0, 4096u, 64u, heads[c].data(), oa.data() + size_t(c) * 2048u);
            proxy_mv(g1, 4096u, 64u, heads[c].data() + 8u * HD, oa.data() + size_t(c) * 2048u + 1024u);
        }
        std::vector<uint16_t> oab(NOA);
        for (uint32_t i = 0; i < NOA; ++i) oab[i] = q38_f32_to_bf16(oa[i]);
        std::vector<float> want_y(D);
        for (uint32_t c = 0; c < NC; ++c) proxy_mv(sDm[c], NOA, 80u, oab.data(), want_y.data() + size_t(c) * TT_DS41_DIM_CHIP);

        // the meaning: ds_ref's formulas in double on the unquantized weights
        auto mv_d = [](const std::vector<float> &w, uint32_t k, uint32_t row0, uint32_t n, const std::vector<double> &v) {
            std::vector<double> o(n);
            for (uint32_t r = 0; r < n; ++r) {
                double a = 0.0;
                const float *wr = w.data() + (size_t(row0) + r) * k;
                for (uint32_t i = 0; i < k; ++i) a += double(wr[i]) * v[i];
                o[r] = a;
            }
            return o;
        };
        auto rope_d = [&](double *t, bool inv) {
            double *u = t + (HD - TT_DS41_ROPE_DIM);
            for (uint32_t i = 0; i < TT_DS41_ROPE_DIM / 2u; ++i) {
                const double cc = cs[2u * i], ss = inv ? -double(cs[2u * i + 1u]) : double(cs[2u * i + 1u]);
                const double a0 = u[2u * i], b0 = u[2u * i + 1u];
                u[2u * i] = a0 * cc - b0 * ss;
                u[2u * i + 1u] = a0 * ss + b0 * cc;
            }
        };
        auto rms_d = [&](std::vector<double> &v, const std::vector<float> &w) {
            double ss = 0.0;
            for (double e : v) ss += e * e;
            const double r = 1.0 / std::sqrt(ss / double(v.size()) + double(eps));
            for (size_t i = 0; i < v.size(); ++i) v[i] = v[i] * r * w[i];
        };
        std::vector<double> xd(D);
        for (uint32_t i = 0; i < D; ++i) xd[i] = q38_bf16_to_f32(x[i]);
        auto qad = mv_d(wqa, D, 0u, QL, xd);
        auto kvd = mv_d(wkv, D, 0u, HD, xd);
        rms_d(qad, qn);
        rms_d(kvd, kvn);
        rope_d(kvd.data(), false);
        auto qd = mv_d(wqb, QL, 0u, QB, qad);
        std::vector<double> od(QB);
        for (uint32_t hg = 0; hg < TT_DS41_HEADS; ++hg) {
            double *qh = qd.data() + size_t(hg) * HD;
            rope_d(qh, false);
            std::vector<double> sc(nrows);
            double m = sinks[hg];
            for (uint32_t j = 0; j < nrows; ++j) {
                double a = 0.0;
                for (uint32_t d = 0; d < HD; ++d)
                    a += qh[d] * (slots[j] == pos % TT_DS41_WINDOW ? kvd[d] : double(q38_bf16_to_f32(ring[size_t(slots[j]) * HD + d])));
                sc[j] = a * double(kScale);
                m = std::max(m, sc[j]);
            }
            double den = std::exp(double(sinks[hg]) - m);
            double *oh = od.data() + size_t(hg) * HD;
            for (uint32_t j = 0; j < nrows; ++j) {
                const double e = std::exp(sc[j] - m);
                den += e;
                for (uint32_t d = 0; d < HD; ++d)
                    oh[d] += e * (slots[j] == pos % TT_DS41_WINDOW ? kvd[d] : double(q38_bf16_to_f32(ring[size_t(slots[j]) * HD + d])));
            }
            for (uint32_t d = 0; d < HD; ++d) oh[d] /= den;
            rope_d(oh, true);
        }
        std::vector<double> oad(NOA);
        for (uint32_t g = 0; g < TT_DS41_O_GROUPS; ++g) {
            std::vector<double> in(od.begin() + long(g) * 4096, od.begin() + long(g + 1u) * 4096);
            auto r = mv_d(woa, 4096u, g * OL, OL, in);
            std::copy(r.begin(), r.end(), oad.begin() + long(g) * OL);
        }
        auto yd = mv_d(wob, NOA, 0u, D, oad);

        uint32_t diffs = 0u, max_cyc = 0u, d_lat = 0u, d_heads = 0u, d_y = 0u;
        double err_heads = 0.0, err_y = 0.0;
        for (size_t c = 0; c < NC; ++c) {
            std::vector<float> got_y(D);
            std::vector<uint16_t> got_heads(size_t(TT_DS41_HEADS_CHIP) * HD), got_ring(HD);
            rt.session().read_root_l1(c, TT_BM_L1_SUB_BUF_ADDR, got_y.data(), D * 4u);
            rt.session().read_root_l1(c, TT_DS41_L1_ATT_HEADS_DBG_ADDR, got_heads.data(), got_heads.size() * 2u);
            const uint32_t slot = pos % TT_DS41_WINDOW;
            rt.session().read_dram(c, slot & 7u, dRing + (slot >> 3) * 1024u, got_ring.data(), 1024u);
            for (uint32_t i = 0; i < HD; ++i) d_lat += got_ring[i] != want_ring[i];
            for (size_t i = 0; i < got_heads.size(); ++i) d_heads += got_heads[i] != heads[c][i];
            for (uint32_t i = 0; i < D; ++i) d_y += std::bit_cast<uint32_t>(got_y[i]) != std::bit_cast<uint32_t>(want_y[i]);
            std::vector<double> hd(od.begin() + long(c) * TT_DS41_HEADS_CHIP * HD, od.begin() + long(c + 1u) * TT_DS41_HEADS_CHIP * HD);
            std::vector<float> hf(got_heads.size());
            for (size_t i = 0; i < hf.size(); ++i) hf[i] = q38_bf16_to_f32(got_heads[i]);
            err_heads = std::max(err_heads, rel_l2(hd, hf));
            err_y = std::max(err_y, rel_l2(yd, got_y));
            max_cyc = std::max(max_cyc, st[c].total_cycles);
        }
        diffs = d_lat + d_heads + d_y;
        const bool ok = diffs == 0u && err_heads < 3e-2 && err_y < 3e-2;
        all_ok = all_ok && ok;
        std::printf("  [ds41-attn pos %3u, %3u rows] %s  bit_diffs latent %u heads %u y %u (4 chips)  vs ds_ref formulas (rel L2): "
                    "heads %.2e y %.2e  lat=%.2f us\n", pos, nrows, ok ? "PASS" : "FAIL", d_lat, d_heads, d_y, err_heads, err_y,
                    double(max_cyc) / 1350.0);
    }
    return all_ok;
}

} // namespace

bool run_ds41_bm_check(TtFirmwareBackend backend, const char *sim_path, size_t num_chips, const char *only) {
    const std::string filt = only ? std::string(only) : std::string();
    auto want = [&](const char *name) { return filt.empty() || filt == name; };
    q38bm_rt::Qwen38BmRuntime rt;
    rt.open(backend, sim_path, num_chips, ds41bm_host::brisc_ds41_bm_test_program, ds41bm_host::brisc_ds41_bm_test_program_size);
    const bool is_sil = (backend == TtFirmwareBackend::silicon);
    bool ok = true;
    if (want("ping")) {
        ok &= check_ping(rt);
    }
    if (want("mvmul")) {
        ok &= check_mvmul(rt);
    }
    if (want("mhc")) {
        ok &= check_mhc(rt);
    }
    if (want("attn")) {
        ok &= check_attn_win(rt);
    }
    std::printf("ds41-bm-check (%zu chip, %s): %s\n", num_chips, is_sil ? "silicon" : "sim", ok ? "PASS" : "FAIL");
    return ok;
}
