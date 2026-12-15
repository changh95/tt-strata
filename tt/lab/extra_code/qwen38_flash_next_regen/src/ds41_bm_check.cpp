// tt-strata Q-D D3: `tt-lab ds41-bm-check [--only ping|mvmul|mhc]`: the DeepSeek decode test image (brisc_ds41_bm_test, TT_DS41_TEST=1)
// on the chips, each op against its host proxy (docs/tt/deepseek-lab.md "D3-0", D3-3). The image is booted with batch_mtp's runtime
// (Qwen38BmRuntime: same config, command block and status); qwen38_proxy.h is the bit-exact model of the Tensix MVMUL.
//   mvmul (D3-3 a): DeepSeek's matvec shapes through the 160 KB staging slots: K 512 (indexer wk), 1280 (wq_b, indexer wq_b),
//   2304 (expert and shared down), 4096 (wo_a), 5120 (wq_a, wkv, w1 / w3, router, head), 6144 (Engram wkv), 8192 (wo_b), in the
//   formats the converter writes (BFP8 qstrips LoFi and HiFi2, BFP4 strips, BF16 tensix rows), R = 1 and 4; every output bit-equal
//   to the proxy. The bandwidth cases time strips of the per-chip counts at R = 1.
//   mhc (D3-3 b): one mHC sub-block (80 owners, root Sinkhorn): the normed pre-mix (BF16), the parameter block and the state after
//   hc_post, bit-equal to ds41_mhc_math.h run on the host in the device's order; and within float tolerance of a double-precision
//   implementation of ds_ref's formulas (hc_mixes, hc_split_sinkhorn, hc_pre, rms_norm, hc_post), the meaning check.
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
    std::printf("ds41-bm-check (%zu chip, %s): %s\n", num_chips, is_sil ? "silicon" : "sim", ok ? "PASS" : "FAIL");
    return ok;
}
