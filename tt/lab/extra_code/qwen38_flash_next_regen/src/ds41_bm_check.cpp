// tt-strata Q-D D3: `tt-lab ds41-bm-check [--only ping|mvmul|pfmm|pfmhc|pfkv|pfattn|pfmoe|pfcold|mhc|attn|moe|tail]`: the DeepSeek decode test image (brisc_ds41_bm_test, TT_DS41_TEST=1)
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
//   engram / head (D3-3f, g): the Engram add (wkv gathered, owner partials, root gates) and the final collapse + head + greedy
//   token, bit-equal to the proxy and close to ds_ref's formulas in double on the decoded weights.
//   moe (D3-3e): one MoE sub-block (the router, 8 resident BFP4 experts in slots, the shared expert, the SwiGLU clamps): the picks
//   and y bit-equal to the proxy; against ds_ref's MoE in double on the decoded device weights; a case with a non-resident pick.
#include "ds41_bm_check.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <tuple>
#include <utility>
#include <string>
#include <map>
#include <vector>

#include "ds41_bm_fw.h"
#include "ds41_mhc_math.h"
#include "ds41_attn_math.h"
#include "ds41_moe_math.h"
#include "qwen38_bm_rt.h"
#include "qwen38_math.h"
#include "qwen38_proxy.h"
#include "requant.h"

#include "ds41_iqdec.h"
#include "ds41_sfpu_iq.h"
#include "ds41_lane.h"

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

// D5-0: cycles per multiply-add of a scalar dot product with 1, 2, 4, 8 independent chains (the root of every chip; a measurement,
// it fails only when a chip reports nothing).
bool check_ilp(q38bm_rt::Qwen38BmRuntime &rt) {
    BmCmd cmd{};
    cmd.op = TT_DS41_OP_ILP_TEST;
    cmd.arg0 = 64u;
    std::vector<BmStatus> st;
    rt.run_cmd(cmd, st, 30.0);
    bool ok = true;
    for (size_t c = 0; c < rt.num_chips(); ++c) {
        const double fma = double(st[c].total_cycles);
        ok = ok && fma > 0.0 && st[c].stage_cycles[0] != 0u;
        static const uint32_t kChains[4] = {1u, 2u, 4u, 8u};
        std::printf("  [ds41-ilp] chip %zu: cycles a multiply-add with", c);
        for (uint32_t k = 0; k < 4u; ++k) {
            std::printf(" %u chain%s %.2f%s", kChains[k], kChains[k] == 1u ? "" : "s",
                        fma > 0.0 ? double(st[c].stage_cycles[k]) / (fma * kChains[k]) : 0.0, k + 1u < 4u ? "," : "");
        }
        std::printf("\n");
    }
    std::printf("  [ds41-ilp] %s (%u multiply-adds a chain, n 1,024)\n", ok ? "PASS" : "FAIL", st.empty() ? 0u : st[0].total_cycles);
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

// Prefill buffers in ds41_pf_mm's layout are pass-interleaved: pass p on channel p & 7 at base + (p >> 3) * pass_bytes.
uint32_t alloc_x(q38bm_rt::Qwen38BmRuntime &rt, uint32_t n_pass, uint32_t pass_bytes) {
    return rt.alloc_dram_all_ch(((n_pass + 7u) / 8u) * pass_bytes);
}
void write_x(q38bm_rt::Qwen38BmRuntime &rt, uint32_t base, const void *data, uint32_t n_pass, uint32_t pass_bytes) {
    for (size_t c = 0; c < rt.num_chips(); ++c)
        for (uint32_t p = 0; p < n_pass; ++p)
            rt.session().write_dram(c, p & 7u, base + (p >> 3) * pass_bytes, static_cast<const uint8_t *>(data) + size_t(p) * pass_bytes, pass_bytes);
}
void read_x(q38bm_rt::Qwen38BmRuntime &rt, size_t c, uint32_t base, void *data, uint32_t n_pass, uint32_t pass_bytes) {
    for (uint32_t p = 0; p < n_pass; ++p)
        rt.session().read_dram(c, p & 7u, base + (p >> 3) * pass_bytes, static_cast<uint8_t *>(data) + size_t(p) * pass_bytes, pass_bytes);
}

// D3-5b-1: the prefill strip matmul (ds41_pf_mm) over m tokens, 32 a pass, against proxy_mvmul_strip per strip and 8-row group.
struct PfCase {
    const char *name;
    uint32_t k;
    uint32_t strips;
    uint32_t wfmt;
    uint32_t m;
    bool verify;
};

bool check_pfmm(q38bm_rt::Qwen38BmRuntime &rt) {
    const std::vector<PfCase> cases = {
        {"pf-BFP8-5120 wq_a m96", 5120u, 24u, TT_Q38_WFMT_BFP8, 96u, true},
        {"pf-BFP8-5120 m33", 5120u, 16u, TT_Q38_WFMT_BFP8, 33u, true},
        {"pf-BFP4-5120 w1 m200", 5120u, 36u, TT_Q38_WFMT_BFP4, 200u, true},
        {"pf-BFP4-576 down m64", 576u, 320u, TT_Q38_WFMT_BFP4, 64u, true},
        {"pf-BF16-5120 router m64", 5120u, 24u, TT_Q38_WFMT_BF16, 64u, true},
        {"pf-BFP8-8192 wo_b m40", 8192u, 16u, TT_Q38_WFMT_BFP8, 40u, true},
        {"pf-BFP8-2304 sh_down m7", 2304u, 16u, TT_Q38_WFMT_BFP8, 7u, true},
        {"pf-bw-BFP8-5120x448 m256", 5120u, 448u, TT_Q38_WFMT_BFP8, 256u, false},
        {"pf-bw-BFP4-5120x448 m256", 5120u, 448u, TT_Q38_WFMT_BFP4, 256u, false},
    };
    Lcg rng;
    bool all_ok = true;
    for (const auto &tc : cases) {
        const uint32_t raw_sb = raw_strip_bytes(tc.wfmt, tc.k);
        const uint32_t sb = q38bm_rt::align64(raw_sb);
        const uint32_t per_ch = (tc.strips + 7u) / 8u;
        const uint32_t k_tiles = tc.k / 16u;
        const uint32_t m_pad = (tc.m + 31u) & ~31u, n_pass = m_pad / 32u;
        const uint32_t w_dram = rt.alloc_dram_all_ch(per_ch * sb);
        const uint32_t x_dram = alloc_x(rt, n_pass, tc.k * 64u);
        const uint32_t y_dram = rt.alloc_dram_all_ch(per_ch * m_pad * 64u);
        std::vector<uint16_t> x_rowmajor(size_t(tc.m) * tc.k);
        for (uint16_t &v : x_rowmajor) {
            v = q38_f32_to_bf16(rng.next_f32());
        }
        std::vector<uint16_t> x_dev(size_t(n_pass) * tc.k * 32u, 0u);   // pass p: [4][k_tiles][8][16]
        for (uint32_t t = 0u; t < tc.m; ++t) {
            const uint32_t p = t / 32u, r = t % 32u, g = r >> 3, lr = r & 7u;
            for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                std::memcpy(x_dev.data() + size_t(p) * tc.k * 32u + ((size_t(g) * k_tiles + kt) * 8u + lr) * 16u,
                            x_rowmajor.data() + size_t(t) * tc.k + kt * 16u, 32u);
            }
        }
        std::vector<uint8_t> packed_all(size_t(tc.strips) * raw_sb, 0u);
        if (tc.verify) {
            std::vector<float> rows_f32(16u * tc.k);
            std::vector<uint16_t> rows_bf16(16u * tc.k);
            for (uint32_t s = 0u; s < tc.strips; ++s) {
                for (size_t i = 0; i < rows_f32.size(); ++i) {
                    rows_f32[i] = rng.next_f32();
                    rows_bf16[i] = q38_f32_to_bf16(rows_f32[i]);
                }
                if (tc.wfmt == TT_Q38_WFMT_BFP4) {
                    pack_bfp4_strip(rows_f32.data(), tc.k, packed_all.data() + size_t(s) * raw_sb);
                } else if (tc.wfmt == TT_Q38_WFMT_BFP8) {
                    pack_bfp8_qstrip(rows_f32.data(), tc.k, packed_all.data() + size_t(s) * raw_sb);
                } else {
                    pack_bf16_tensix_rows(rows_bf16.data(), tc.k, packed_all.data() + size_t(s) * raw_sb);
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
                rt.session().write_dram(c, ch, w_dram, ch_buf.data(), ch_buf.size());
            }
        }
        write_x(rt, x_dram, x_dev.data(), n_pass, tc.k * 64u);
        BmCmd cmd{};
        cmd.op = TT_DS41_OP_PF_MM_TEST;
        cmd.rows = tc.m;
        cmd.arg0 = w_dram;
        cmd.arg1 = tc.k;
        cmd.arg2 = tc.strips;
        cmd.arg3 = tc.wfmt;
        cmd.arg4 = sb;
        cmd.layer_start = x_dram;
        cmd.layer_end = y_dram;
        std::vector<BmStatus> st;
        rt.run_cmd(cmd, st, 60.0);
        uint32_t max_cyc = 0u, errs = 0u;
        for (size_t c = 0; c < rt.num_chips(); ++c) {
            max_cyc = std::max(max_cyc, st[c].total_cycles);
            errs += st[c].bench_errors;
        }
        const double us = double(max_cyc) / 1350.0;
        const double tmac = double(tc.strips) * 16.0 * tc.k * tc.m / (us * 1e6);
        const double bw = double(n_pass) * tc.strips * sb / (us * 1e3);
        uint64_t bit_diffs = 0u;
        if (tc.verify) {
            std::vector<float> ref(size_t(tc.strips) * tc.m * 16u);
            float ref_g[8u * 16u]{};
            for (uint32_t s = 0u; s < tc.strips; ++s) {
                for (uint32_t g0 = 0u; g0 < tc.m; g0 += 8u) {
                    const uint32_t ar = std::min(8u, tc.m - g0);
                    q38proxy::proxy_mvmul_strip(packed_all.data() + size_t(s) * raw_sb, tc.k, tc.wfmt, x_rowmajor.data() + size_t(g0) * tc.k,
                                                ar, ref_g, tc.wfmt == TT_Q38_WFMT_BFP4);
                    std::memcpy(ref.data() + (size_t(s) * tc.m + g0) * 16u, ref_g, size_t(ar) * 64u);
                }
            }
            std::vector<float> got(size_t(tc.m) * 16u);
            for (size_t c = 0; c < rt.num_chips(); ++c) {
                for (uint32_t s = 0u; s < tc.strips; ++s) {
                    rt.session().read_dram(c, s & 7u, y_dram + (s >> 3) * m_pad * 64u, got.data(), got.size() * sizeof(float));
                    for (size_t i = 0; i < got.size(); ++i) {
                        bit_diffs += std::bit_cast<uint32_t>(got[i]) != std::bit_cast<uint32_t>(ref[size_t(s) * tc.m * 16u + i]);
                    }
                }
            }
        }
        const bool ok = bit_diffs == 0u && errs == 0u;
        all_ok = all_ok && ok;
        std::printf("  [ds41-pfmm %-26s] %s  m=%3u  %3u passes  lat=%9.2f us  %6.2f TMAC/s/chip  weights %6.1f GB/s/chip  bit_diffs=%llu%s\n",
                    tc.name, ok ? "PASS" : "FAIL", tc.m, n_pass, us, tmac, bw, (unsigned long long)bit_diffs, tc.verify ? "" : " (timing only)");
    }
    return all_ok;
}

// D3-5b-2: mHC pre + post over n tokens (ds41_pf_mhc_pre / _post) against decode's arithmetic per token (the D3-3b proxy).
bool check_pfmhc(q38bm_rt::Qwen38BmRuntime &rt) {
    constexpr uint32_t D = TT_DS41_DIM, HC = TT_DS41_HC, NO = TT_DS41_MHC_OWNERS, ND = TT_DS41_MHC_DIMS;
    const float eps = 1e-20f, hc_eps = 1e-6f;
    const uint32_t iters = TT_DS41_HC_ITERS;
    const uint32_t ns[] = {37u, 112u, 200u, 2048u};
    Lcg rng;
    bool all_ok = true;
    for (uint32_t n : ns) {
        const uint32_t n_pass = (n + 31u) / 32u;
        std::vector<float> h(size_t(n) * HC * D), fn(size_t(TT_DS41_HC_MIX) * HC * D), w(D), y(size_t(n) * D), misc(32, 0.0f), pre(size_t(n) * HC);
        for (size_t i = 0; i < h.size(); ++i) h[i] = rng.next_f32() * 2.0f * (1.0f + float((i / (HC * D)) % 7u));
        for (float &v : fn) v = rng.next_f32() * 0.04f;
        for (float &v : w) v = 1.0f + rng.next_f32();
        for (float &v : y) v = rng.next_f32() * 4.0f;
        for (float &v : pre) v = 0.1f + rng.next_f32() * 0.4f + 0.5f;
        float *base = misc.data(), *scale = misc.data() + 24;
        for (uint32_t i = 0; i < 24u; ++i) base[i] = rng.next_f32() * 2.0f;
        scale[0] = 0.5f + rng.next_f32();
        scale[1] = 0.5f + rng.next_f32();
        scale[2] = 1.0f + rng.next_f32() * 2.0f;
        std::vector<float> fn_own(size_t(NO) * TT_DS41_MHC_FN_FLOATS);
        for (uint32_t o = 0; o < NO; ++o)
            for (uint32_t i = 0; i < TT_DS41_HC_MIX; ++i)
                for (uint32_t j = 0; j < HC; ++j)
                    for (uint32_t d = 0; d < ND; ++d)
                        fn_own[size_t(o) * TT_DS41_MHC_FN_FLOATS + (i * HC + j) * ND + d] = fn[size_t(i) * HC * D + j * D + o * ND + d];
        // owner-major state: owner o's [n][4][64] on channel o & 7 at (o >> 3) * n KB
        std::vector<float> h_own(size_t(NO) * n * HC * ND);
        for (uint32_t o = 0; o < NO; ++o)
            for (uint32_t t = 0; t < n; ++t)
                for (uint32_t j = 0; j < HC; ++j)
                    std::memcpy(h_own.data() + ((size_t(o) * n + t) * HC + j) * ND, h.data() + (size_t(t) * HC + j) * D + o * ND, ND * 4u);
        // Phase 1-C: owner-major hc_fn packed as 2 BF16 tensix strips (K=256, 16 KB) per owner
        constexpr uint32_t kK = HC * ND;
        std::vector<uint8_t> fn_strips(size_t(NO) * TT_DS41_MHC_FN_BYTES, 0u);
        {
            std::vector<uint16_t> rows(32u * kK, 0u);
            for (uint32_t o = 0; o < NO; ++o) {
                std::fill(rows.begin(), rows.end(), uint16_t(0));
                for (uint32_t i = 0; i < TT_DS41_HC_MIX; ++i)
                    for (uint32_t k = 0; k < kK; ++k)
                        rows[i * kK + k] = q38_f32_to_bf16(fn_own[size_t(o) * TT_DS41_MHC_FN_FLOATS + i * kK + k]);
                uint8_t *dst = fn_strips.data() + size_t(o) * TT_DS41_MHC_FN_BYTES;
                pack_bf16_tensix_rows(rows.data(), kK, dst);
                pack_bf16_tensix_rows(rows.data() + 16u * kK, kK, dst + 8192u);
            }
        }
        const uint32_t fn_dram = rt.alloc_dram_all_ch(10u * TT_DS41_MHC_FN_BYTES);
        const uint32_t h_dram = rt.alloc_dram_all_ch(10u * n * 1024u);
        const uint32_t w_dram = rt.alloc_dram_ch0(D * 4u), misc_dram = rt.alloc_dram_ch0(128u);
        const uint32_t pre_dram = rt.alloc_dram_ch0(n * 16u), par_dram = rt.alloc_dram_ch0(n * 128u);
        const uint32_t xn_dram = alloc_x(rt, n_pass, D * 64u), y_dram = rt.alloc_dram_ch0(n * D * 4u);
        const uint32_t desc_dram = rt.alloc_dram_ch0(64u);
        for (uint32_t ch = 0; ch < 8u; ++ch) {
            std::vector<uint8_t> fb(size_t(10) * TT_DS41_MHC_FN_BYTES, 0u);
            std::vector<float> hb(size_t(10) * n * HC * ND, 0.0f);
            for (uint32_t q = 0; q < 10u; ++q) {
                const uint32_t o = q * 8u + ch;
                std::memcpy(fb.data() + size_t(q) * TT_DS41_MHC_FN_BYTES, fn_strips.data() + size_t(o) * TT_DS41_MHC_FN_BYTES, TT_DS41_MHC_FN_BYTES);
                std::memcpy(hb.data() + size_t(q) * n * HC * ND, h_own.data() + size_t(o) * n * HC * ND, size_t(n) * HC * ND * 4u);
            }
            for (size_t c = 0; c < rt.num_chips(); ++c) {
                rt.session().write_dram(c, ch, fn_dram, fb.data(), fb.size());
                rt.session().write_dram(c, ch, h_dram, hb.data(), hb.size() * 4u);
            }
        }
        struct {
            uint32_t fn_dram, w_dram, misc_dram, n, h_dram, pre_dram, par_dram, xn_dram, y_dram;
            float eps, hc_eps;
            uint32_t iters;
            uint32_t pad[4];
        } desc{fn_dram, w_dram, misc_dram, n, h_dram, pre_dram, par_dram, xn_dram, y_dram, eps, hc_eps, iters, {}};
        static_assert(sizeof(desc) == 64u);
        std::vector<uint8_t> zero_xn(size_t(n_pass) * D * 64u, 0xFFu);   // padding must not matter: fill with NaN-ish bytes
        write_x(rt, xn_dram, zero_xn.data(), n_pass, D * 64u);
        for (size_t c = 0; c < rt.num_chips(); ++c) {
            rt.session().write_dram(c, 0u, w_dram, w.data(), D * 4u);
            rt.session().write_dram(c, 0u, misc_dram, misc.data(), 128u);
            rt.session().write_dram(c, 0u, pre_dram, pre.data(), n * 16u);
            rt.session().write_dram(c, 0u, y_dram, y.data(), size_t(n) * D * 4u);
            rt.session().write_dram(c, 0u, desc_dram, &desc, 64u);
        }
        BmCmd cmd{};
        cmd.op = TT_DS41_OP_PF_MHC_TEST;
        cmd.rows = 1u;
        cmd.arg0 = desc_dram;
        std::vector<BmStatus> st;
        rt.run_cmd(cmd, st, 120.0);
        uint32_t max_cyc = 0u, pre_cyc = 0u;
        for (size_t c = 0; c < rt.num_chips(); ++c) {
            max_cyc = std::max(max_cyc, st[c].total_cycles);
            pre_cyc = std::max(pre_cyc, st[c].stage_cycles[0]);
        }
        // the proxy, token by token (Phase 1-C: BF16 HiFi2 FPU hc_fn @ h)
        std::vector<uint8_t> want_par(size_t(n) * 128u, 0u);
        std::vector<float> want_pre(size_t(n) * HC), want_h_own = h_own;
        std::vector<uint16_t> want_xn_rows(size_t(n) * D);
        std::vector<float> parts(size_t(NO) * TT_DS41_MHC_PART_FLOATS), xs(size_t(NO) * ND);
        std::vector<uint16_t> hx(kK);
        float mv_out[32];
        for (uint32_t t = 0; t < n; ++t) {
            for (uint32_t o = 0; o < NO; ++o) {
                const float *ho = h_own.data() + (size_t(o) * n + t) * HC * ND;
                float *po = parts.data() + size_t(o) * TT_DS41_MHC_PART_FLOATS;
                ds41_mhc_owner_ss_x(ho, pre.data() + size_t(t) * HC, po, xs.data() + size_t(o) * ND);
                for (uint32_t k = 0; k < kK; ++k) hx[k] = q38_f32_to_bf16(ho[k]);
                const uint8_t *fs = fn_strips.data() + size_t(o) * TT_DS41_MHC_FN_BYTES;
                q38proxy::proxy_mvmul_strip(fs, kK, TT_Q38_WFMT_BF16, hx.data(), 1u, mv_out, false);
                q38proxy::proxy_mvmul_strip(fs + 8192u, kK, TT_Q38_WFMT_BF16, hx.data(), 1u, mv_out + 16u, false);
                for (uint32_t m = 0; m < TT_DS41_HC_MIX; ++m) po[1u + m] = mv_out[m];
            }
            Ds41MhcParams p{};
            ds41_mhc_root(parts.data(), NO, scale, base, eps, hc_eps, iters, p);
            std::memcpy(want_par.data() + size_t(t) * 128u, &p, 128u);
            std::memcpy(want_pre.data() + size_t(t) * HC, p.pre, HC * 4u);
            for (uint32_t o = 0; o < NO; ++o) {
                ds41_mhc_owner_norm(xs.data() + size_t(o) * ND, p.r_x, w.data() + o * ND, want_xn_rows.data() + size_t(t) * D + o * ND);
                ds41_mhc_owner_post(want_h_own.data() + (size_t(o) * n + t) * HC * ND, y.data() + size_t(t) * D + o * ND, p);
            }
        }
        // read back and compare
        std::vector<uint8_t> got_par(size_t(n) * 128u);
        std::vector<float> got_pre(size_t(n) * HC);
        std::vector<uint16_t> got_xn(size_t(n_pass) * D * 32u);
        rt.session().read_dram(0u, 0u, par_dram, got_par.data(), got_par.size());
        rt.session().read_dram(0u, 0u, pre_dram, got_pre.data(), got_pre.size() * 4u);
        read_x(rt, 0u, xn_dram, got_xn.data(), n_pass, D * 64u);
        uint64_t d_par = 0, d_pre = 0, d_xn = 0, d_h = 0;
        for (size_t i = 0; i < got_par.size(); ++i) d_par += got_par[i] != want_par[i];
        for (size_t i = 0; i < got_pre.size(); ++i) d_pre += std::bit_cast<uint32_t>(got_pre[i]) != std::bit_cast<uint32_t>(want_pre[i]);
        for (uint32_t t = 0; t < n; ++t) {
            const uint32_t p = t / 32u, g = (t % 32u) >> 3, lr = t & 7u;
            for (uint32_t kt = 0; kt < D / 16u; ++kt)
                for (uint32_t c = 0; c < 16u; ++c)
                    d_xn += got_xn[size_t(p) * D * 32u + ((size_t(g) * (D / 16u) + kt) * 8u + lr) * 16u + c] != want_xn_rows[size_t(t) * D + kt * 16u + c];
        }
        for (uint32_t ch = 0; ch < 8u; ++ch) {
            std::vector<float> hb(size_t(10) * n * HC * ND);
            rt.session().read_dram(0u, ch, h_dram, hb.data(), hb.size() * 4u);
            for (uint32_t q = 0; q < 10u; ++q) {
                const uint32_t o = q * 8u + ch;
                for (size_t i = 0; i < size_t(n) * HC * ND; ++i)
                    d_h += std::bit_cast<uint32_t>(hb[size_t(q) * n * HC * ND + i]) != std::bit_cast<uint32_t>(want_h_own[size_t(o) * n * HC * ND + i]);
            }
        }
        const bool ok = d_par == 0 && d_pre == 0 && d_xn == 0 && d_h == 0;
        all_ok = all_ok && ok;
        std::printf("  [ds41-pfmhc n=%4u] %s  pre %9.1f us  pre+post %9.1f us (%6.2f us a token)  diffs: params %llu pre %llu xn %llu state %llu\n", n,
                    ok ? "PASS" : "FAIL", pre_cyc / 1350.0, max_cyc / 1350.0, max_cyc / 1350.0 / n, (unsigned long long)d_par,
                    (unsigned long long)d_pre, (unsigned long long)d_xn, (unsigned long long)d_h);
    }
    return all_ok;
}

// D3-5b-5a: IQ strips pulled from a small pinned arena, decoded on the helpers into BF16 strips and multiplied (ds41_pf_cold_test),
// against the same decoders on the host (ds41_iqdec.h) + proxy_mvmul_strip. Real pack blocks from $TT_DS41_IQDEC_DIR (D2-a's files).
std::vector<uint8_t> read_all(const std::string &path) {
    std::vector<uint8_t> v;
    if (FILE *f = std::fopen(path.c_str(), "rb")) {
        std::fseek(f, 0, SEEK_END);
        const long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        v.resize(size_t(n > 0 ? n : 0));
        if (!v.empty() && std::fread(v.data(), 1, v.size(), f) != v.size()) v.clear();
        std::fclose(f);
    }
    return v;
}

bool check_pfcold(q38bm_rt::Qwen38BmRuntime &rt) {
    const char *dir = std::getenv("TT_DS41_IQDEC_DIR");
    if (!dir) {
        std::printf("  [ds41-pfcold] FAIL: TT_DS41_IQDEC_DIR is not set\n");
        return false;
    }
    const std::vector<uint8_t> tab = read_all(std::string(dir) + "/tables.bin");
    if (tab.size() != 23680u) {
        std::printf("  [ds41-pfcold] FAIL: tables.bin has %zu bytes\n", tab.size());
        return false;
    }
    const Ds41IqTables t{(const uint32_t *)tab.data(), (const uint32_t *)(tab.data() + 2048), (const uint32_t *)(tab.data() + 6144),
                         tab.data() + 23552, (const uint32_t *)(tab.data() + 22528)};
    const uint32_t dTab = rt.alloc_dram_ch0(23680u), dDesc = rt.alloc_dram_ch0(64u);
    for (size_t c = 0; c < rt.num_chips(); ++c) rt.session().write_dram(c, 0u, dTab, tab.data(), tab.size());
    struct Fmt { uint32_t type; const char *name; uint32_t bb; };
    const Fmt fmts[] = {{16u, "IQ2_XXS", 66u}, {17u, "IQ2_XS", 74u}, {29u, "IQ1_M", 56u}};
    Lcg rng;
    bool all_ok = true;
    for (const Fmt &fm : fmts) {
        const std::vector<uint8_t> blocks = read_all(std::string(dir) + "/blocks-" + fm.name + ".bin");
        for (uint32_t k : {5120u, 2304u}) {
            const uint32_t n_strips = 8u, m = 40u, n_pass = (m + 31u) / 32u, m_pad = n_pass * 32u;
            const uint32_t nb = k / 256u, rb = nb * fm.bb, bytes = n_strips * 16u * rb;
            if (blocks.size() < bytes) {
                std::printf("  [ds41-pfcold %s] FAIL: blocks file too short\n", fm.name);
                return false;
            }
            std::vector<PinnedHostArena> arenas;
            for (size_t c = 0; c < rt.num_chips(); ++c) {
                arenas.push_back(rt.session().alloc_host_arena(c, bytes));
                std::memcpy(arenas.back().va, blocks.data(), bytes);
                rt.session().pin_host_arena_ro(arenas.back(), false);
            }
            std::vector<uint16_t> x_rowmajor(size_t(m) * k);
            for (uint16_t &v : x_rowmajor) v = q38_f32_to_bf16(rng.next_f32());
            std::vector<uint16_t> x_dev(size_t(n_pass) * k * 32u, 0u);
            for (uint32_t tt = 0; tt < m; ++tt) {
                const uint32_t pp = tt / 32u, r = tt % 32u, g = r >> 3, lr = r & 7u;
                for (uint32_t kt = 0; kt < k / 16u; ++kt)
                    std::memcpy(x_dev.data() + size_t(pp) * k * 32u + ((size_t(g) * (k / 16u) + kt) * 8u + lr) * 16u, x_rowmajor.data() + size_t(tt) * k + kt * 16u, 32u);
            }
            const uint32_t dX = alloc_x(rt, n_pass, k * 64u), dY = rt.alloc_dram_all_ch(((n_strips + 7u) / 8u) * m_pad * 64u);
            write_x(rt, dX, x_dev.data(), n_pass, k * 64u);
            uint64_t diffs = 0;
            uint32_t max_cyc = 0;
            for (size_t c = 0; c < rt.num_chips(); ++c) {                    // each chip its own arena (its own IOVA)
                const uint32_t desc[16] = {uint32_t(arenas[c].iova), uint32_t(arenas[c].iova >> 32), fm.type, k, n_strips, dX, m, dY, dTab, 0, 0, 0, 0, 0, 0, 0};
                rt.session().write_dram(c, 0u, dDesc, desc, 64u);
            }
            BmCmd cmd{};
            cmd.op = TT_DS41_OP_PF_COLD_TEST;
            cmd.rows = 1u;
            cmd.arg0 = dDesc;
            std::vector<BmStatus> st;
            rt.run_cmd(cmd, st, 60.0);
            for (size_t c = 0; c < rt.num_chips(); ++c) max_cyc = std::max(max_cyc, st[c].total_cycles);
            // the proxy
            std::vector<float> rowsf(size_t(16) * k);
            std::vector<uint16_t> rowsb(size_t(16) * k);
            std::vector<uint8_t> strip(size_t(k) * 32u);
            float ref_g[8u * 16u];
            for (uint32_t s2 = 0; s2 < n_strips; ++s2) {
                for (uint32_t r = 0; r < 16u; ++r)
                    for (uint32_t b = 0; b < nb; ++b) {
                        const uint8_t *blk = blocks.data() + (size_t(s2) * 16u + r) * rb + size_t(b) * fm.bb;
                        float *dst = rowsf.data() + size_t(r) * k + b * 256u;
                        if (fm.type == 16u) ds41_iq2_xxs_to_f32(blk, dst, t);
                        else if (fm.type == 17u) ds41_iq2_xs_to_f32(blk, dst, t);
                        else ds41_iq1_m_to_f32(blk, dst, t);
                    }
                for (size_t i = 0; i < rowsf.size(); ++i) rowsb[i] = q38_f32_to_bf16(rowsf[i]);
                pack_bf16_tensix_rows(rowsb.data(), k, strip.data());
                std::vector<float> got(size_t(m_pad) * 16u);
                for (size_t c = 0; c < rt.num_chips(); ++c) {
                    rt.session().read_dram(c, s2 & 7u, dY + (s2 >> 3) * m_pad * 64u, got.data(), got.size() * 4u);
                    for (uint32_t g0 = 0; g0 < m; g0 += 8u) {
                        const uint32_t ar = std::min(8u, m - g0);
                        q38proxy::proxy_mvmul_strip(strip.data(), k, TT_Q38_WFMT_BF16, x_rowmajor.data() + size_t(g0) * k, ar, ref_g, false);
                        for (uint32_t r = 0; r < ar; ++r)
                            for (uint32_t l = 0; l < 16u; ++l)
                                diffs += std::bit_cast<uint32_t>(got[(g0 + r) * 16u + l]) != std::bit_cast<uint32_t>(ref_g[r * 16u + l]);
                    }
                }
            }
            for (auto &a : arenas) rt.session().unpin_host_ro(a);
            const bool ok = diffs == 0u;
            all_ok = all_ok && ok;
            std::printf("  [ds41-pfcold %-7s K=%4u %u strips m=%u] %s  bit diffs (4 chips) %llu  %.1f us (decode + matvec, %u strips on %u helpers)\n",
                        fm.name, k, n_strips, m, ok ? "PASS" : "FAIL", (unsigned long long)diffs, max_cyc / 1350.0, n_strips, n_strips);
        }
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
    const uint32_t fn_dram = rt.alloc_dram_all_ch(10u * TT_DS41_MHC_FN_BYTES);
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
        // Phase 1-C: owner-major hc_fn packed as 2 BF16 tensix strips (K=256, 16 KB) per owner
        constexpr uint32_t kK = HC * ND;
        std::vector<uint8_t> fn_strips(size_t(NO) * TT_DS41_MHC_FN_BYTES, 0u);
        {
            std::vector<uint16_t> rows(32u * kK, 0u);
            for (uint32_t o = 0; o < NO; ++o) {
                std::fill(rows.begin(), rows.end(), uint16_t(0));
                for (uint32_t i = 0; i < TT_DS41_HC_MIX; ++i)
                    for (uint32_t j = 0; j < HC; ++j)
                        for (uint32_t d = 0; d < ND; ++d)
                            rows[i * kK + j * ND + d] = q38_f32_to_bf16(fn[size_t(i) * HC * D + j * D + o * ND + d]);
                uint8_t *dst = fn_strips.data() + size_t(o) * TT_DS41_MHC_FN_BYTES;
                pack_bf16_tensix_rows(rows.data(), kK, dst);
                pack_bf16_tensix_rows(rows.data() + 16u * kK, kK, dst + 8192u);
            }
        }
        for (uint32_t ch = 0; ch < 8u; ++ch) {
            std::vector<uint8_t> buf(size_t(10) * TT_DS41_MHC_FN_BYTES, 0u);
            for (uint32_t q = 0; q < 10u; ++q) {
                const uint32_t o = q * 8u + ch;
                std::memcpy(buf.data() + size_t(q) * TT_DS41_MHC_FN_BYTES, fn_strips.data() + size_t(o) * TT_DS41_MHC_FN_BYTES,
                            TT_DS41_MHC_FN_BYTES);
            }
            for (size_t c = 0; c < rt.num_chips(); ++c) rt.session().write_dram(c, ch, fn_dram, buf.data(), buf.size());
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

        // the proxy: the device's own arithmetic, in its order (Phase 1-C: BF16 HiFi2 FPU hc_fn @ h)
        std::vector<float> parts(size_t(NO) * TT_DS41_MHC_PART_FLOATS), xs(size_t(NO) * ND);
        std::vector<float> hown(size_t(NO) * HC * ND);
        std::vector<uint16_t> hx(kK);
        float mv_out[32];
        for (uint32_t o = 0; o < NO; ++o) {
            float *ho = hown.data() + size_t(o) * HC * ND;
            for (uint32_t j = 0; j < HC; ++j)
                std::memcpy(ho + size_t(j) * ND, h.data() + size_t(j) * D + o * ND, ND * 4u);
            float *po = parts.data() + size_t(o) * TT_DS41_MHC_PART_FLOATS;
            ds41_mhc_owner_ss_x(ho, pre_in, po, xs.data() + size_t(o) * ND);
            for (uint32_t k = 0; k < kK; ++k) hx[k] = q38_f32_to_bf16(ho[k]);
            const uint8_t *fs = fn_strips.data() + size_t(o) * TT_DS41_MHC_FN_BYTES;
            q38proxy::proxy_mvmul_strip(fs, kK, TT_Q38_WFMT_BF16, hx.data(), 1u, mv_out, false);
            q38proxy::proxy_mvmul_strip(fs + 8192u, kK, TT_Q38_WFMT_BF16, hx.data(), 1u, mv_out + 16u, false);
            for (uint32_t m = 0; m < TT_DS41_HC_MIX; ++m) po[1u + m] = mv_out[m];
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
        const bool meaning_ok = err_p < 6e-2 && err_x < 1.0 / 128.0 && err_h < 1.5e-2; // Phase 1-C: BF16 hc_fn @ h on FPU (bit_diffs == 0 vs FPU proxy)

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

// A global [rows][k] float matrix's 16-row strips [first, first + n) packed as BFP8 qstrips (fmt 8) or BF16 tensix rows.
std::vector<uint8_t> pack_rows(const std::vector<float> &m, uint32_t k, uint32_t first_row, uint32_t n_strips, uint32_t wfmt) {
    const uint32_t per = raw_strip_bytes(wfmt, k);
    std::vector<uint8_t> out(size_t(n_strips) * per);
    std::vector<uint16_t> b(16u * size_t(k));
    for (uint32_t s = 0; s < n_strips; ++s) {
        const float *src = m.data() + (size_t(first_row) + size_t(s) * 16u) * k;
        if (wfmt == TT_Q38_WFMT_BFP8) {
            pack_bfp8_qstrip(src, k, out.data() + size_t(s) * per);
        } else {
            for (size_t i = 0; i < b.size(); ++i) b[i] = q38_f32_to_bf16(src[i]);
            pack_bf16_tensix_rows(b.data(), k, out.data() + size_t(s) * per);
        }
    }
    return out;
}

// Upload strips (raw_sb bytes each) to a chip's channels: strip s on channel s & 7 at dram + (s >> 3) * sb.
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

// Rows of a DRAM row store (row r on channel r & 7 at base + (r >> 3) * rb) written from rows [0, n) of a host array.
void upload_rows(q38bm_rt::Qwen38BmRuntime &rt, uint32_t base, const uint8_t *rows, uint32_t n, uint32_t rb) {
    const uint32_t per_ch = (n + 7u) / 8u;
    std::vector<uint8_t> buf(size_t(per_ch) * rb);
    for (uint32_t ch = 0; ch < 8u; ++ch) {
        std::fill(buf.begin(), buf.end(), 0u);
        for (uint32_t q = 0; q < per_ch; ++q) {
            const uint32_t r = q * 8u + ch;
            if (r < n) std::memcpy(buf.data() + size_t(q) * rb, rows + size_t(r) * rb, rb);
        }
        for (size_t c = 0; c < rt.num_chips(); ++c) rt.session().write_dram(c, ch, base, buf.data(), buf.size());
    }
}

// The proxy's R = 1 matvec of n strips (HiFi2) with x -> n * 16 FP32.
void proxy_mv(const std::vector<uint8_t> &strips, size_t first, uint32_t k, uint32_t n, uint32_t wfmt, const uint16_t *x, float *out) {
    const uint32_t per = raw_strip_bytes(wfmt, k);
    for (uint32_t s = 0; s < n; ++s) {
        q38proxy::proxy_mvmul_strip(strips.data() + (first + s) * per, k, wfmt, x, 1u, out + size_t(s) * 16u, false);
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

constexpr uint32_t kD = TT_DS41_DIM, kNC = TT_DS41_CHIPS, kHD = TT_DS41_HEAD_DIM, kQL = TT_DS41_Q_LORA, kOL = TT_DS41_O_LORA;
constexpr uint32_t kNOA = TT_DS41_O_GROUPS * kOL, kQB = TT_DS41_HEADS * kHD, kIXQ = TT_DS41_INDEX_HEADS * TT_DS41_INDEX_DIM;
constexpr float kAttScale = 0.044194173824159216f;

// One attention layer's synthetic weights (float originals for the meaning check), packed strips per chip and DRAM addresses.
struct AttnW {
    std::vector<float> wqa, wkv, wqb, woa, wob, cwkv, cwg, ixp, ixq, ixk;   // [out][in]
    std::vector<float> qn, kvn, cmpn, ixkn, sinks;
    std::vector<uint8_t> sA[kNC], sB[kNC], sC[kNC], sD[kNC], sCmp[kNC], sIxq[kNC], sIxp;
    std::vector<uint16_t> ixk_bf;
    uint32_t dA = 0, dB = 0, dC = 0, dD = 0, dCmp = 0, dIxp = 0, dIxq = 0, dIxk = 0;
    uint32_t sbA = 0, sbB = 0, sbC = 0, sbD = 0, sbCmp = 0, sbIx = 0, sbIxq = 0;
};

void make_attn_w(q38bm_rt::Qwen38BmRuntime &rt, Lcg &rng, AttnW &w) {
    auto mat = [&](std::vector<float> &v, size_t n, float sc) { v.resize(n); for (float &e : v) e = rng.next_f32() * sc; };
    auto bf = [](std::vector<float> &v) { for (float &e : v) e = q38_bf16_to_f32(q38_f32_to_bf16(e)); };   // BF16 tensors are exact
    mat(w.wqa, size_t(kQL) * kD, 2.0f / std::sqrt(float(kD)));
    mat(w.wkv, size_t(kHD) * kD, 2.0f / std::sqrt(float(kD)));
    mat(w.wqb, size_t(kQB) * kQL, 2.0f / std::sqrt(float(kQL)));
    mat(w.woa, size_t(kNOA) * 4096u, 2.0f / 64.0f);
    mat(w.wob, size_t(kD) * kNOA, 2.0f / std::sqrt(float(kNOA)));
    mat(w.cwkv, size_t(kHD) * kD, 2.0f / std::sqrt(float(kD)));
    mat(w.cwg, size_t(kHD) * kD, 4.0f / std::sqrt(float(kD)));
    mat(w.ixp, size_t(TT_DS41_INDEX_HEADS) * kD, 2.0f / std::sqrt(float(kD)));
    mat(w.ixq, size_t(kIXQ) * kQL, 2.0f / std::sqrt(float(kQL)));
    mat(w.ixk, size_t(TT_DS41_INDEX_DIM) * kHD, 2.0f / std::sqrt(float(kHD)));
    bf(w.cwkv); bf(w.cwg); bf(w.ixp); bf(w.ixq); bf(w.ixk);
    w.qn.resize(kQL); w.kvn.resize(kHD); w.cmpn.resize(kHD); w.ixkn.resize(TT_DS41_INDEX_DIM); w.sinks.resize(TT_DS41_HEADS);
    for (float &v : w.qn) v = 1.0f + rng.next_f32();
    for (float &v : w.kvn) v = 1.0f + rng.next_f32();
    for (float &v : w.cmpn) v = 1.0f + rng.next_f32();
    for (float &v : w.ixkn) v = 1.0f + rng.next_f32();
    for (float &v : w.sinks) v = rng.next_f32() * 4.0f;
    w.sbA = q38bm_rt::align64(kD * 17u); w.sbB = q38bm_rt::align64(kQL * 17u); w.sbC = q38bm_rt::align64(4096u * 17u);
    w.sbD = q38bm_rt::align64(kNOA * 17u); w.sbCmp = q38bm_rt::align64(kD * 32u); w.sbIx = w.sbCmp; w.sbIxq = q38bm_rt::align64(kQL * 32u);
    w.dA = rt.alloc_dram_all_ch(4u * w.sbA); w.dB = rt.alloc_dram_all_ch(64u * w.sbB); w.dC = rt.alloc_dram_all_ch(16u * w.sbC);
    w.dD = rt.alloc_dram_all_ch(10u * w.sbD); w.dCmp = rt.alloc_dram_all_ch(2u * w.sbCmp); w.dIxp = rt.alloc_dram_all_ch(w.sbIx);
    w.dIxq = rt.alloc_dram_all_ch(8u * w.sbIxq); w.dIxk = rt.alloc_dram_all_ch(kHD * TT_DS41_INDEX_DIM * 2u);
    for (uint32_t c = 0; c < kNC; ++c) {
        w.sA[c] = pack_rows(w.wqa, kD, c * TT_DS41_Q_LORA_CHIP, 20u, TT_Q38_WFMT_BFP8);
        const auto kvs = pack_rows(w.wkv, kD, c * TT_DS41_KV_CHIP, 8u, TT_Q38_WFMT_BFP8);
        w.sA[c].insert(w.sA[c].end(), kvs.begin(), kvs.end());
        w.sB[c] = pack_rows(w.wqb, kQL, c * TT_DS41_HEADS_CHIP * kHD, 512u, TT_Q38_WFMT_BFP8);
        w.sC[c] = pack_rows(w.woa, 4096u, c * TT_DS41_O_GROUPS_CHIP * kOL, 128u, TT_Q38_WFMT_BFP8);
        w.sD[c] = pack_rows(w.wob, kNOA, c * TT_DS41_DIM_CHIP, 80u, TT_Q38_WFMT_BFP8);
        w.sCmp[c] = pack_rows(w.cwkv, kD, c * 128u, 8u, TT_Q38_WFMT_BF16);
        const auto gs = pack_rows(w.cwg, kD, c * 128u, 8u, TT_Q38_WFMT_BF16);
        w.sCmp[c].insert(w.sCmp[c].end(), gs.begin(), gs.end());
        w.sIxq[c] = pack_rows(w.ixq, kQL, c * 1024u, 64u, TT_Q38_WFMT_BF16);
        upload_strips(rt, c, w.dA, w.sA[c], 28u, kD * 17u, w.sbA);
        upload_strips(rt, c, w.dB, w.sB[c], 512u, kQL * 17u, w.sbB);
        upload_strips(rt, c, w.dC, w.sC[c], 128u, 4096u * 17u, w.sbC);
        upload_strips(rt, c, w.dD, w.sD[c], 80u, kNOA * 17u, w.sbD);
        upload_strips(rt, c, w.dCmp, w.sCmp[c], 16u, kD * 32u, w.sbCmp);
        upload_strips(rt, c, w.dIxq, w.sIxq[c], 64u, kQL * 32u, w.sbIxq);
    }
    w.sIxp = pack_rows(w.ixp, kD, 0u, 2u, TT_Q38_WFMT_BF16);
    upload_strips(rt, 0u, w.dIxp, w.sIxp, 2u, kD * 32u, w.sbIx);
    w.ixk_bf.resize(w.ixk.size());
    for (size_t i = 0; i < w.ixk.size(); ++i) w.ixk_bf[i] = q38_f32_to_bf16(w.ixk[i]);
    for (size_t c = 0; c < kNC; ++c) rt.session().write_dram(c, 0u, w.dIxk, w.ixk_bf.data(), w.ixk_bf.size() * 2u);
}

// One layer's per-sequence state as the device holds it (host copies), and its DRAM homes.
struct AttnState {
    std::vector<uint16_t> ring = std::vector<uint16_t>(size_t(TT_DS41_WINDOW) * kHD, 0u);
    std::vector<uint16_t> ckv;                 // [rows][512] BF16
    std::vector<uint16_t> ik;                  // Phase 2B: [rows][128] BF16 (256 B/row)
    std::vector<float> cst = std::vector<float>(4u * kHD, 0.0f);   // ks [2][512], ss [2][512]
    uint32_t dRing = 0, dCkv = 0, dIk = 0, dState = 0;
};

struct AttnStep {
    uint32_t pos, flags, ratio;
    AttnState *own;                            // ring (and caches / state when a kv source)
    AttnState *src;                            // the caches attended and scored (own for kv sources)
    std::vector<float> csp, csg;               // RoPE at pos (the layer's table) and YaRN at the group position
};

std::vector<float> cs_table(double pos, double theta, bool yarn) {
    std::vector<float> cs(TT_DS41_ROPE_DIM);
    for (uint32_t i = 0; i < TT_DS41_ROPE_DIM / 2u; ++i) {
        double f = std::pow(theta, -2.0 * double(i) / double(TT_DS41_ROPE_DIM));
        if (yarn) f = f / (1.0 + double(i) / 8.0);                   // any smooth per-pair change: the device takes the table as given
        cs[2u * i] = float(std::cos(pos * f));
        cs[2u * i + 1u] = float(std::sin(pos * f));
    }
    return cs;
}

std::vector<uint8_t> g_cand_keep;                    // D4a-1: the reference's candidate blocks of the last candidate source

struct AttnOut {
    std::vector<uint16_t> lat_win, lat_cmp, key, heads[kNC];
    std::vector<float> y;
    std::vector<uint32_t> topk;
    bool new_row = false;
    std::vector<double> y_d, heads_d;
    double sel_overlap = 1.0;
};

// The proxy: one step exactly as the device computes it, updating the host copies of the state; and the double-precision meaning.
AttnOut attn_proxy(const AttnW &w, AttnStep &st, const std::vector<uint16_t> &x, const float eps, std::vector<uint32_t> &topk_persist) {
    AttnOut out;
    const bool compressed = st.flags & TT_DS41_ATT_COMPRESSED, kv_src = st.flags & TT_DS41_ATT_KV_SOURCE,
               ix_src = st.flags & TT_DS41_ATT_INDEX_SOURCE;
    const uint32_t n_cmp = compressed ? (st.pos + 1u) / st.ratio : 0u;
    // step 1
    std::vector<float> qa(kQL), kv(kHD), ckv(kHD), csc(kHD), wix(TT_DS41_INDEX_HEADS);
    for (uint32_t c = 0; c < kNC; ++c) {
        std::vector<float> o(28u * 16u);
        proxy_mv(w.sA[c], 0u, kD, 28u, TT_Q38_WFMT_BFP8, x.data(), o.data());
        for (uint32_t s = 0; s < 28u; ++s)
            for (uint32_t l = 0; l < 16u; ++l) {
                if (s < 20u) qa[c * 320u + s * 16u + l] = o[s * 16u + l]; else kv[c * 128u + (s - 20u) * 16u + l] = o[s * 16u + l];
            }
        if (kv_src) {
            const uint32_t ns = st.ratio == 2u ? 16u : 8u;
            std::vector<float> oc(ns * 16u);
            proxy_mv(w.sCmp[c], 0u, kD, ns, TT_Q38_WFMT_BF16, x.data(), oc.data());
            for (uint32_t s = 0; s < ns; ++s)
                for (uint32_t l = 0; l < 16u; ++l) (s < 8u ? ckv[c * 128u + s * 16u + l] : csc[c * 128u + (s - 8u) * 16u + l]) = oc[s * 16u + l];
        }
    }
    if (ix_src) {
        std::vector<float> o(32u);
        proxy_mv(w.sIxp, 0u, kD, 2u, TT_Q38_WFMT_BF16, x.data(), o.data());
        for (uint32_t i = 0; i < 32u; ++i) wix[i] = o[i] * 0.015625f;
    }
    // step 2
    const float rq = ds41_rms_scale(qa.data(), kQL, 1.0f / float(kQL), eps);
    std::vector<uint16_t> xq(kQL);
    for (uint32_t i = 0; i < kQL; ++i) xq[i] = q38_f32_to_bf16(qa[i] * rq * w.qn[i]);
    const float rk = ds41_rms_scale(kv.data(), kHD, 1.0f / float(kHD), eps);
    for (uint32_t i = 0; i < kHD; ++i) kv[i] = kv[i] * rk * w.kvn[i];
    ds41_rope_tail(kv.data(), st.csp.data(), false);
    out.lat_win.resize(kHD);
    for (uint32_t i = 0; i < kHD; ++i) out.lat_win[i] = q38_f32_to_bf16(kv[i]);
    std::memcpy(st.own->ring.data() + size_t(st.pos % TT_DS41_WINDOW) * kHD, out.lat_win.data(), kHD * 2u);
    if (kv_src) {
        std::vector<float> lat(kHD);
        bool done = true;
        if (st.ratio == 2u) {
            const uint32_t slot = st.pos & 1u;
            std::memcpy(st.own->cst.data() + slot * kHD, ckv.data(), kHD * 4u);
            std::memcpy(st.own->cst.data() + 2u * kHD + slot * kHD, csc.data(), kHD * 4u);
            done = slot == 1u;
            if (done) ds41_cmp_pool2(st.own->cst.data(), st.own->cst.data() + 2u * kHD, lat.data());
        } else {
            lat = ckv;
        }
        if (done) {
            const float r = ds41_rms_scale(lat.data(), kHD, 1.0f / float(kHD), eps);
            for (uint32_t d = 0; d < kHD; ++d) lat[d] = lat[d] * r * w.cmpn[d];
            const uint32_t row = st.pos / st.ratio;
            if (ix_src) {
                std::vector<float> key(TT_DS41_INDEX_DIM);
                for (uint32_t i = 0; i < TT_DS41_INDEX_DIM; ++i) {
                    float acc = 0.0f;
                    for (uint32_t d = 0; d < kHD; ++d) acc = acc + lat[d] * q38_bf16_to_f32(w.ixk_bf[size_t(i) * kHD + d]);
                    key[i] = acc;
                }
                const float rk2 = ds41_rms_scale(key.data(), TT_DS41_INDEX_DIM, 1.0f / float(TT_DS41_INDEX_DIM), eps);
                for (uint32_t i = 0; i < TT_DS41_INDEX_DIM; ++i) key[i] = key[i] * rk2 * w.ixkn[i];
                ds41_rope_tail128(key.data(), st.csg.data());
                std::vector<uint16_t> keyb(TT_DS41_INDEX_DIM);
                for (uint32_t i = 0; i < TT_DS41_INDEX_DIM; ++i) keyb[i] = q38_f32_to_bf16(key[i]);
                if (st.own->ik.size() < size_t(row + 1u) * 128u) st.own->ik.resize(size_t(row + 1u) * 128u);
                std::memcpy(st.own->ik.data() + size_t(row) * 128u, keyb.data(), 256u);
                out.key = std::move(keyb);
            }
            ds41_rope_tail(lat.data(), st.csg.data(), false);
            out.lat_cmp.resize(kHD);
            for (uint32_t d = 0; d < kHD; ++d) out.lat_cmp[d] = q38_f32_to_bf16(lat[d]);
            if (st.own->ckv.size() < size_t(row + 1u) * kHD) st.own->ckv.resize(size_t(row + 1u) * kHD);
            std::memcpy(st.own->ckv.data() + size_t(row) * kHD, out.lat_cmp.data(), kHD * 2u);
            out.new_row = true;
        }
    }
    // the selection
    std::vector<float> qix(kIXQ);
    if (ix_src) {
        if (n_cmp <= TT_DS41_INDEX_TOPK) {
            topk_persist.resize(n_cmp);
            for (uint32_t r = 0; r < n_cmp; ++r) topk_persist[r] = r;
        } else {
            for (uint32_t c = 0; c < kNC; ++c) proxy_mv(w.sIxq[c], 0u, kQL, 64u, TT_Q38_WFMT_BF16, xq.data(), qix.data() + size_t(c) * 1024u);
            for (uint32_t h = 0; h < TT_DS41_INDEX_HEADS; ++h) ds41_rope_tail128(qix.data() + size_t(h) * 128u, st.csp.data());
            // Phase 1-B / 2B: FPU BF16 HiFi2 indexer scoring on BF16 ik
            std::vector<uint8_t> qix_s(2u * 4096u, 0u);
            {
                std::vector<uint16_t> qb(32u * 128u);
                for (size_t i = 0; i < qb.size(); ++i) qb[i] = q38_f32_to_bf16(qix[i]);
                pack_bf16_tensix_rows(qb.data(), 128u, qix_s.data());
                pack_bf16_tensix_rows(qb.data() + 16u * 128u, 128u, qix_s.data() + 4096u);
            }
            std::vector<Ds41ScoreRow> all(n_cmp);
            std::vector<float> scv(n_cmp);
            float d0[16], d1[16];
            for (uint32_t r = 0; r < n_cmp; ++r) {
                const uint16_t *kb = st.src->ik.data() + size_t(r) * 128u;
                q38proxy::proxy_mvmul_strip(qix_s.data(), 128u, TT_Q38_WFMT_BF16, kb, 1u, d0, false);
                q38proxy::proxy_mvmul_strip(qix_s.data() + 4096u, 128u, TT_Q38_WFMT_BF16, kb, 1u, d1, false);
                float s = 0.0f;
                for (uint32_t hh = 0; hh < 16u; ++hh) s = s + (d0[hh] > 0.0f ? d0[hh] : 0.0f) * wix[hh];
                for (uint32_t hh = 0; hh < 16u; ++hh) s = s + (d1[hh] > 0.0f ? d1[hh] : 0.0f) * wix[16u + hh];
                scv[r] = s;
            }
            if ((st.flags & TT_DS41_ATT_CAND_SOURCE) && n_cmp > TT_DS41_CAND_ROWS) {          // D4a-1: layer 20's candidate blocks
                g_cand_keep.assign((n_cmp + TT_DS41_CAND_BLOCK - 1u) / TT_DS41_CAND_BLOCK, 0u);
                ds41_cand_blocks_ref(scv.data(), n_cmp, g_cand_keep.data());
            }
            if ((st.flags & TT_DS41_ATT_CAND_FILTER) && n_cmp > TT_DS41_CAND_ROWS) {
                for (uint32_t r = 0; r < n_cmp; ++r) if (!g_cand_keep.at(r / TT_DS41_CAND_BLOCK)) scv[r] = TT_DS41_ATTN_NEG_INF;
            }
            for (uint32_t r = 0; r < n_cmp; ++r) all[r] = {scv[r], r};
            std::sort(all.begin(), all.end(), [](const Ds41ScoreRow &a, const Ds41ScoreRow &b) { return ds41_sr_before(a, b); });
            topk_persist.clear();
            for (uint32_t i = 0; i < TT_DS41_INDEX_TOPK; ++i) topk_persist.push_back(all[i].row);
            std::sort(topk_persist.begin(), topk_persist.end());
        }
    }
    out.topk = topk_persist;
    // step 3 + 4 + 5 (Phase 1-A: MQA-shared FPU QK + exact global softmax + FPU PV in 128-row blocks)
    uint32_t slots[TT_DS41_WINDOW];
    const uint32_t nw = ds41_window_slots(st.pos, slots);
    const uint32_t nk = compressed ? uint32_t(topk_persist.size()) : 0u;
    const uint32_t n_tot = nw + nk;
    const uint32_t n_pv_blk = (n_tot + 127u) / 128u;
    auto row_of = [&](uint32_t idx) -> const uint16_t * {
        return idx < nw ? st.own->ring.data() + size_t(slots[idx]) * kHD : st.src->ckv.data() + size_t(topk_persist[idx - nw]) * kHD;
    };
    std::vector<float> qall(size_t(kNC) * TT_DS41_HEADS_CHIP * kHD);
    for (uint32_t c = 0; c < kNC; ++c) {
        float *qc = qall.data() + size_t(c) * TT_DS41_HEADS_CHIP * kHD;
        proxy_mv(w.sB[c], 0u, kQL, 512u, TT_Q38_WFMT_BFP8, xq.data(), qc);
        std::vector<uint16_t> qbf(TT_DS41_HEADS_CHIP * kHD);
        for (uint32_t h = 0; h < TT_DS41_HEADS_CHIP; ++h) {
            std::vector<float> q(qc + size_t(h) * kHD, qc + size_t(h + 1u) * kHD);
            ds41_rope_tail(q.data(), st.csp.data(), false);
            for (uint32_t d = 0; d < kHD; ++d) qbf[size_t(h) * kHD + d] = q38_f32_to_bf16(q[d]);
        }
        std::vector<uint8_t> q_strip(16u * kHD * 2u);
        pack_bf16_tensix_rows(qbf.data(), kHD, q_strip.data());
        // 4a: FPU QK
        std::vector<float> sc_all(size_t(n_tot) * 16u);
        for (uint32_t r = 0; r < n_tot; ++r)
            q38proxy::proxy_mvmul_strip(q_strip.data(), kHD, TT_Q38_WFMT_BF16, row_of(r), 1u, sc_all.data() + size_t(r) * 16u, false);
        // 4b: exact global softmax + sink
        const uint32_t n_pad = n_pv_blk * 128u;
        std::vector<uint16_t> p_all(size_t(TT_DS41_HEADS_CHIP) * n_pad, 0u);
        std::vector<float> rden(TT_DS41_HEADS_CHIP);
        for (uint32_t h = 0; h < TT_DS41_HEADS_CHIP; ++h) {
            const float sink = w.sinks[c * TT_DS41_HEADS_CHIP + h];
            std::vector<float> sv(n_tot);
            float m = sink;
            for (uint32_t r = 0; r < n_tot; ++r) {
                sv[r] = sc_all[size_t(r) * 16u + h] * kAttScale;
                m = sv[r] > m ? sv[r] : m;
            }
            float den = q38_expf(sink - m);
            for (uint32_t r = 0; r < n_tot; ++r) {
                const uint16_t pb = q38_f32_to_bf16(q38_expf(sv[r] - m));
                p_all[size_t(h) * n_pad + r] = pb;
                den = den + q38_bf16_to_f32(pb);
            }
            rden[h] = q38_recipf(den);
        }
        // 4c + 4d: FPU PV (128-row blocks, 8 dim-slices x 4 strips), sum over blocks, scale, inv-RoPE, BF16
        out.heads[c].resize(size_t(TT_DS41_HEADS_CHIP) * kHD);
        std::vector<float> pv_acc(size_t(TT_DS41_HEADS_CHIP) * kHD, 0.0f);
        std::vector<uint16_t> vt_rows(16u * 128u), p_blk(128u);
        std::vector<uint8_t> vt_strip(16u * 128u * 2u);
        float pv_o[16];
        for (uint32_t blk = 0; blk < n_pv_blk; ++blk) {
            const uint32_t r0 = blk * 128u, cn = std::min(128u, n_tot - r0);
            for (uint32_t ds = 0; ds < 32u; ++ds) {
                std::fill(vt_rows.begin(), vt_rows.end(), uint16_t(0));
                for (uint32_t k = 0; k < cn; ++k) {
                    const uint16_t *vrk = row_of(r0 + k) + ds * 16u;
                    for (uint32_t e = 0; e < 16u; ++e) vt_rows[size_t(e) * 128u + k] = vrk[e];
                }
                pack_bf16_tensix_rows(vt_rows.data(), 128u, vt_strip.data());
                for (uint32_t h = 0; h < TT_DS41_HEADS_CHIP; ++h) {
                    std::memcpy(p_blk.data(), p_all.data() + size_t(h) * n_pad + r0, 128u * 2u);
                    q38proxy::proxy_mvmul_strip(vt_strip.data(), 128u, TT_Q38_WFMT_BF16, p_blk.data(), 1u, pv_o, false);
                    for (uint32_t e = 0; e < 16u; ++e) {
                        const size_t idx = size_t(h) * kHD + ds * 16u + e;
                        pv_acc[idx] = (blk == 0u) ? pv_o[e] : (pv_acc[idx] + pv_o[e]);
                    }
                }
            }
        }
        for (uint32_t h = 0; h < TT_DS41_HEADS_CHIP; ++h) {
            std::vector<float> o(kHD);
            for (uint32_t d = 0; d < kHD; ++d) o[d] = pv_acc[size_t(h) * kHD + d] * rden[h];
            ds41_rope_tail(o.data(), st.csp.data(), true);
            for (uint32_t d = 0; d < kHD; ++d) out.heads[c][size_t(h) * kHD + d] = q38_f32_to_bf16(o[d]);
        }
    }
    // step 6 - 8
    std::vector<float> oa(kNOA);
    for (uint32_t c = 0; c < kNC; ++c) {
        proxy_mv(w.sC[c], 0u, 4096u, 64u, TT_Q38_WFMT_BFP8, out.heads[c].data(), oa.data() + size_t(c) * 2048u);
        proxy_mv(w.sC[c], 64u, 4096u, 64u, TT_Q38_WFMT_BFP8, out.heads[c].data() + 8u * kHD, oa.data() + size_t(c) * 2048u + 1024u);
    }
    std::vector<uint16_t> oab(kNOA);
    for (uint32_t i = 0; i < kNOA; ++i) oab[i] = q38_f32_to_bf16(oa[i]);
    out.y.resize(kD);
    for (uint32_t c = 0; c < kNC; ++c) proxy_mv(w.sD[c], 0u, kNOA, 80u, TT_Q38_WFMT_BFP8, oab.data(), out.y.data() + size_t(c) * TT_DS41_DIM_CHIP);

    // the meaning: ds_ref's formulas in double on the float weights, attending the rows the proxy selected (the window rows as the
    // device holds them; this position's latents in double)
    auto mv_d = [](const std::vector<float> &m, uint32_t k, uint32_t row0, uint32_t n, const std::vector<double> &v) {
        std::vector<double> o(n);
        for (uint32_t r = 0; r < n; ++r) {
            double a = 0.0;
            const float *wr = m.data() + (size_t(row0) + r) * k;
            for (uint32_t i = 0; i < k; ++i) a += double(wr[i]) * v[i];
            o[r] = a;
        }
        return o;
    };
    auto rope_d = [](double *t, const std::vector<float> &cs, uint32_t width, bool inv) {
        double *u = t + (width - TT_DS41_ROPE_DIM);
        for (uint32_t i = 0; i < TT_DS41_ROPE_DIM / 2u; ++i) {
            const double cc = cs[2u * i], ss = inv ? -double(cs[2u * i + 1u]) : double(cs[2u * i + 1u]);
            const double a0 = u[2u * i], b0 = u[2u * i + 1u];
            u[2u * i] = a0 * cc - b0 * ss;
            u[2u * i + 1u] = a0 * ss + b0 * cc;
        }
    };
    auto rms_d = [&](std::vector<double> &v, const std::vector<float> &g) {
        double ss = 0.0;
        for (double e : v) ss += e * e;
        const double r = 1.0 / std::sqrt(ss / double(v.size()) + double(eps));
        for (size_t i = 0; i < v.size(); ++i) v[i] = v[i] * r * g[i];
    };
    std::vector<double> xd(kD);
    for (uint32_t i = 0; i < kD; ++i) xd[i] = q38_bf16_to_f32(x[i]);
    auto qad = mv_d(w.wqa, kD, 0u, kQL, xd);
    auto kvd = mv_d(w.wkv, kD, 0u, kHD, xd);
    rms_d(qad, w.qn);
    rms_d(kvd, w.kvn);
    rope_d(kvd.data(), st.csp, kHD, false);
    std::vector<double> latd;
    if (out.new_row) {                                       // this token's compressed latent in double (state slots as the device held them)
        auto ckd = mv_d(w.cwkv, kD, 0u, kHD, xd);
        if (st.ratio == 2u) {
            auto csd = mv_d(w.cwg, kD, 0u, kHD, xd);
            latd.resize(kHD);
            for (uint32_t d = 0; d < kHD; ++d) {
                const double s0 = st.own->cst[2u * kHD + d], s1 = csd[d];
                const double m = std::max(s0, s1), e0 = std::exp(s0 - m), e1 = std::exp(s1 - m);
                latd[d] = (double(st.own->cst[d]) * e0 + ckd[d] * e1) / (e0 + e1);
            }
        } else {
            latd = ckd;
        }
        rms_d(latd, w.cmpn);
        rope_d(latd.data(), st.csg, kHD, false);
    }
    if (ix_src && n_cmp > TT_DS41_INDEX_TOPK) {              // the selection's agreement with double scores (near-ties may differ)
        auto qixd = mv_d(w.ixq, kQL, 0u, kIXQ, qad);
        for (uint32_t h = 0; h < TT_DS41_INDEX_HEADS; ++h) rope_d(qixd.data() + size_t(h) * 128u, st.csp, 128u, false);
        auto wd = mv_d(w.ixp, kD, 0u, TT_DS41_INDEX_HEADS, xd);
        std::vector<std::pair<double, uint32_t>> sc(n_cmp);
        for (uint32_t r = 0; r < n_cmp; ++r) {
            double s = 0.0;
            for (uint32_t h = 0; h < TT_DS41_INDEX_HEADS; ++h) {
                double dot = 0.0;
                for (uint32_t d = 0; d < 128u; ++d) dot += qixd[size_t(h) * 128u + d] * double(q38_bf16_to_f32(st.src->ik[size_t(r) * 128u + d]));
                s += std::max(dot, 0.0) * wd[h] / 64.0;
            }
            const bool cut = (st.flags & TT_DS41_ATT_CAND_FILTER) && n_cmp > TT_DS41_CAND_ROWS && !g_cand_keep.at(r / TT_DS41_CAND_BLOCK);
            sc[r] = {cut ? 1e300 : -s, r};
        }
        std::sort(sc.begin(), sc.end());
        std::vector<char> in(n_cmp, 0);
        for (uint32_t i = 0; i < TT_DS41_INDEX_TOPK; ++i) in[sc[i].second] = 1;
        uint32_t same = 0;
        for (uint32_t r : topk_persist) same += in[r];
        out.sel_overlap = double(same) / double(TT_DS41_INDEX_TOPK);
    }
    auto qd = mv_d(w.wqb, kQL, 0u, kQB, qad);
    out.heads_d.assign(kQB, 0.0);
    for (uint32_t hg = 0; hg < TT_DS41_HEADS; ++hg) {
        double *qh = qd.data() + size_t(hg) * kHD;
        rope_d(qh, st.csp, kHD, false);
        std::vector<double> sc(nw + nk);
        double m = w.sinks[hg];
        auto row_d = [&](uint32_t j, uint32_t d) -> double {
            if (j < nw && slots[j] == st.pos % TT_DS41_WINDOW) return kvd[d];
            if (j >= nw && out.new_row && topk_persist[j - nw] == st.pos / st.ratio && st.src == st.own) return latd[d];
            return q38_bf16_to_f32(row_of(j)[d]);
        };
        for (uint32_t j = 0; j < nw + nk; ++j) {
            double a = 0.0;
            for (uint32_t d = 0; d < kHD; ++d) a += qh[d] * row_d(j, d);
            sc[j] = a * double(kAttScale);
            m = std::max(m, sc[j]);
        }
        double den = std::exp(double(w.sinks[hg]) - m);
        double *oh = out.heads_d.data() + size_t(hg) * kHD;
        for (uint32_t j = 0; j < nw + nk; ++j) {
            const double e = std::exp(sc[j] - m);
            den += e;
            for (uint32_t d = 0; d < kHD; ++d) oh[d] += e * row_d(j, d);
        }
        for (uint32_t d = 0; d < kHD; ++d) oh[d] /= den;
        rope_d(oh, st.csp, kHD, true);
    }
    std::vector<double> oad(kNOA);
    for (uint32_t g = 0; g < TT_DS41_O_GROUPS; ++g) {
        std::vector<double> in(out.heads_d.begin() + long(g) * 4096, out.heads_d.begin() + long(g + 1u) * 4096);
        auto r = mv_d(w.woa, 4096u, g * kOL, kOL, in);
        std::copy(r.begin(), r.end(), oad.begin() + long(g) * kOL);
    }
    out.y_d = mv_d(w.wob, kNOA, 0u, kD, oad);
    return out;
}

// Run one step on the device and compare with the proxy. Returns pass.
// D4a-1: the index selection's DRAM buffers (ds41_attn.h: the chip's scores, the candidate source's block scores gathered, its
// bits), shared by every attention check, sized for 81,920 ratio-1 rows; misc words 24..27 of an attention desc.
constexpr uint32_t kSelRows = 81920u;
void set_sel_bufs(q38bm_rt::Qwen38BmRuntime &rt, std::vector<uint32_t> &misc) {
    static uint32_t bufs[7] = {0u, 0u, 0u, 0u, 0u, 0u, 0u};
    static const void *owner = nullptr;
    if (owner != &rt) {
        const uint32_t q_rows = kSelRows / kNC + 256u, q_blocks = q_rows / TT_DS41_CAND_BLOCK + 16u;
        auto ch_bytes = [](uint32_t values) { return ((values + 1023u) / 1024u) * 512u; };
        bufs[0] = rt.alloc_dram_all_ch(ch_bytes(q_rows));
        bufs[2] = ch_bytes(q_blocks);
        bufs[1] = rt.alloc_dram_all_ch(kNC * bufs[2]);
        bufs[3] = rt.alloc_dram_ch0(TT_DS41_CAND_BLOCKS * 4u);             // Phase 2B: sorted u32[2048] block IDs (8 KB fixed)
        bufs[5] = 0u;
        bufs[4] = 0u;
        bufs[6] = rt.alloc_dram_all_ch(kNC * 64u * 8192u);                 // every query's 2,048 candidate block IDs (chunks up to 2,048)
        owner = &rt;
    }
    for (uint32_t i = 0; i < 7u; ++i) misc[24u + i] = bufs[i];
}
bool attn_step(q38bm_rt::Qwen38BmRuntime &rt, const AttnW &w, AttnStep &st, const char *label, Lcg &rng, uint32_t dMisc,
               std::vector<uint32_t> &topk_persist) {
    const float eps = 1e-20f;
    std::vector<uint16_t> x(kD);
    for (uint16_t &v : x) v = q38_f32_to_bf16(rng.next_f32() * 3.0f);
    std::vector<uint32_t> misc(4096u, 0u);
    const uint32_t ns = st.ratio == 2u ? 16u : 8u;
    const uint32_t desc[24] = {w.dA, w.sbA, w.dB, w.sbB, w.dC, w.sbC, w.dD, w.sbD, st.own->dRing, st.pos, st.flags, st.ratio,
                               w.dCmp, w.sbCmp, ns, w.dIxp, w.sbIx, 0u, w.dIxq, w.sbIxq, w.dIxk, st.own->dState,
                               st.src ? st.src->dCkv : 0u, st.src ? st.src->dIk : 0u};
    std::memcpy(misc.data(), desc, sizeof(desc));
    set_sel_bufs(rt, misc);
    auto put = [&](uint32_t off, const float *v, uint32_t n) { std::memcpy(misc.data() + off, v, n * 4u); };
    put(TT_DS41_ATT_MISC_QN, w.qn.data(), kQL);
    put(TT_DS41_ATT_MISC_KVN, w.kvn.data(), kHD);
    put(TT_DS41_ATT_MISC_CMPN, w.cmpn.data(), kHD);
    put(TT_DS41_ATT_MISC_IXKN, w.ixkn.data(), TT_DS41_INDEX_DIM);
    put(TT_DS41_ATT_MISC_SINK, w.sinks.data(), TT_DS41_HEADS);
    put(TT_DS41_ATT_MISC_CSP, st.csp.data(), TT_DS41_ROPE_DIM);
    put(TT_DS41_ATT_MISC_CSG, st.csg.data(), TT_DS41_ROPE_DIM);
    put(TT_DS41_ATT_MISC_EPS, &eps, 1u);
    for (size_t c = 0; c < kNC; ++c) {
        std::vector<uint32_t> mc = misc;
        mc[17] = c == 0u ? 2u : 0u;                                       // ixp_n: ix_proj's 2 strips on chip 0 only
        rt.session().write_dram(c, 0u, dMisc, mc.data(), 16384u);
        rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, x.data(), kD * 2u);
    }
    BmCmd cmd{};
    cmd.op = TT_DS41_OP_ATTN_WIN_TEST;
    cmd.rows = 1u;
    cmd.arg0 = dMisc;
    std::vector<BmStatus> sts;
    rt.run_cmd(cmd, sts, 60.0);
    AttnOut want = attn_proxy(w, st, x, eps, topk_persist);
    uint32_t d_lat = 0, d_cmp = 0, d_key = 0, d_tk = 0, d_heads = 0, d_y = 0, max_cyc = 0;
    double err_heads = 0.0, err_y = 0.0;
    for (size_t c = 0; c < kNC; ++c) {
        std::vector<uint16_t> lat(kHD), heads(size_t(TT_DS41_HEADS_CHIP) * kHD);
        std::vector<float> y(kD);
        const uint32_t slot = st.pos % TT_DS41_WINDOW;
        rt.session().read_dram(c, slot & 7u, st.own->dRing + (slot >> 3) * 1024u, lat.data(), 1024u);
        for (uint32_t i = 0; i < kHD; ++i) d_lat += lat[i] != want.lat_win[i];
        if (want.new_row) {
            const uint32_t row = st.pos / st.ratio;
            std::vector<uint16_t> cl(kHD);
            rt.session().read_dram(c, row & 7u, st.own->dCkv + (row >> 3) * 1024u, cl.data(), 1024u);
            for (uint32_t i = 0; i < kHD; ++i) d_cmp += cl[i] != want.lat_cmp[i];
            if (!want.key.empty()) {
                std::vector<uint16_t> k(128);
                rt.session().read_dram(c, row & 7u, st.own->dIk + (row >> 3) * 256u, k.data(), 256u);
                for (uint32_t i = 0; i < 128u; ++i) d_key += k[i] != want.key[i];
            }
        }
        if (st.flags & TT_DS41_ATT_COMPRESSED) {
            std::vector<uint32_t> tk(1u + TT_DS41_INDEX_TOPK);
            rt.session().read_root_l1(c, TT_DS41_L1_ATT_TOPK_ADDR, tk.data(), tk.size() * 4u);
            d_tk += tk[0] != want.topk.size();
            for (size_t i = 0; i < want.topk.size() && i < TT_DS41_INDEX_TOPK; ++i) d_tk += tk[1u + i] != want.topk[i];
        }
        rt.session().read_root_l1(c, TT_DS41_L1_ATT_HEADS_DBG_ADDR, heads.data(), heads.size() * 2u);
        rt.session().read_root_l1(c, TT_BM_L1_SUB_BUF_ADDR, y.data(), kD * 4u);
        for (size_t i = 0; i < heads.size(); ++i) d_heads += heads[i] != want.heads[c][i];
        for (uint32_t i = 0; i < kD; ++i) d_y += std::bit_cast<uint32_t>(y[i]) != std::bit_cast<uint32_t>(want.y[i]);
        std::vector<double> hd(want.heads_d.begin() + long(c) * TT_DS41_HEADS_CHIP * kHD,
                               want.heads_d.begin() + long(c + 1u) * TT_DS41_HEADS_CHIP * kHD);
        std::vector<float> hf(heads.size());
        for (size_t i = 0; i < hf.size(); ++i) hf[i] = q38_bf16_to_f32(heads[i]);
        err_heads = std::max(err_heads, rel_l2(hd, hf));
        err_y = std::max(err_y, rel_l2(want.y_d, y));
        max_cyc = std::max(max_cyc, sts[c].total_cycles);
    }
    const uint32_t diffs = d_lat + d_cmp + d_key + d_tk + d_heads + d_y;
    const bool ok = diffs == 0u && err_heads < 3e-2 && err_y < 3e-2 && want.sel_overlap >= 0.98;
    std::printf("  [ds41-attn %-24s pos %4u rows %3zu+%3zu] %s  bit_diffs win %u cmp %u key %u topk %u heads %u y %u  vs ds_ref (rel L2) "
                "heads %.2e y %.2e sel %.3f  lat=%.1f us\n", label, st.pos, size_t(std::min(st.pos + 1u, TT_DS41_WINDOW)),
                want.topk.size() * size_t((st.flags & TT_DS41_ATT_COMPRESSED) ? 1u : 0u), ok ? "PASS" : "FAIL", d_lat, d_cmp, d_key,
                d_tk, d_heads, d_y, err_heads, err_y, want.sel_overlap, double(max_cyc) / 1350.0);
    return ok;
}

// A state's ring prefilled for the positions before pos; its caches prefilled with `rows` random rows; a ratio-2 state's slot 0
// holding position pos - 1's compressor inputs (pos odd). Uploaded to the device.
void prefill_state(q38bm_rt::Qwen38BmRuntime &rt, AttnState &s, uint32_t pos, uint32_t rows, Lcg &rng) {
    std::fill(s.ring.begin(), s.ring.end(), uint16_t(0));
    for (uint32_t p = (pos >= TT_DS41_WINDOW ? pos - TT_DS41_WINDOW + 1u : 0u); p < pos; ++p)
        for (uint32_t d = 0; d < kHD; ++d) s.ring[size_t(p % TT_DS41_WINDOW) * kHD + d] = q38_f32_to_bf16(rng.next_f32() * 2.0f);
    s.ckv.assign(size_t(rows) * kHD, 0u);
    for (uint16_t &v : s.ckv) v = q38_f32_to_bf16(rng.next_f32() * 2.0f);
    s.ik.assign(size_t(rows) * 128u, 0u);
    for (uint16_t &v : s.ik) v = q38_f32_to_bf16(rng.next_f32() * 2.0f);
    for (float &v : s.cst) v = rng.next_f32() * 2.0f;
    upload_rows(rt, s.dRing, reinterpret_cast<const uint8_t *>(s.ring.data()), TT_DS41_WINDOW, 1024u);
    if (rows) {
        upload_rows(rt, s.dCkv, reinterpret_cast<const uint8_t *>(s.ckv.data()), rows, 1024u);
        upload_rows(rt, s.dIk, reinterpret_cast<const uint8_t *>(s.ik.data()), rows, 256u);
    }
    for (size_t c = 0; c < rt.num_chips(); ++c) rt.session().write_dram(c, 0u, s.dState, s.cst.data(), s.cst.size() * 4u);
}

bool check_attn(q38bm_rt::Qwen38BmRuntime &rt) {
    if (rt.num_chips() != kNC) {
        std::printf("  [ds41-attn] needs 4 chips\n");
        return false;
    }
    Lcg rng;
    AttnW w;
    make_attn_w(rt, rng, w);
    const uint32_t dMisc = rt.alloc_dram_all_ch(16384u);
    AttnState sa, sc2;
    for (AttnState *s : {&sa, &sc2}) {
        s->dRing = rt.alloc_dram_all_ch(16u * 1024u);
        s->dCkv = rt.alloc_dram_all_ch(1024u * 1024u);                    // up to 8,192 rows
        s->dIk = rt.alloc_dram_all_ch(1024u * 256u);
        s->dState = rt.alloc_dram_all_ch(TT_DS41_CMP_STATE_BYTES);
    }
    std::vector<uint32_t> topk;
    bool ok = true;
    // window-only layers (ratio 0, plain table)
    for (uint32_t pos : {0u, 9u, 300u}) {
        prefill_state(rt, sa, pos, 0u, rng);
        AttnStep st{pos, 0u, 0u, &sa, nullptr, cs_table(pos, 10000.0, false), {}};
        st.csg = st.csp;
        ok &= attn_step(rt, w, st, "window-only", rng, dMisc, topk);
    }
    const uint32_t kv_ix = TT_DS41_ATT_COMPRESSED | TT_DS41_ATT_KV_SOURCE | TT_DS41_ATT_INDEX_SOURCE;
    // ratio-2 kv + index source (as layer 2): the first group (pos 1), a position with no new row (pos 2), the indexer (pos 1101)
    // then a consumer layer (as layer 3) at the same position, attending the same selection and cache
    for (uint32_t pos : {1u, 2u, 1101u}) {
        prefill_state(rt, sa, pos, pos / 2u, rng);
        AttnStep st{pos, kv_ix, 2u, &sa, &sa, cs_table(pos, 160000.0, true), cs_table(double(pos) - 1.0, 160000.0, true)};
        ok &= attn_step(rt, w, st, "ratio-2 kv+index source", rng, dMisc, topk);
        if (pos == 1101u) {
            prefill_state(rt, sc2, pos, 0u, rng);                         // the consumer's own ring
            AttnStep sb{pos, TT_DS41_ATT_COMPRESSED, 2u, &sc2, &sa, cs_table(pos, 160000.0, true), {}};
            sb.csg = sb.csp;
            ok &= attn_step(rt, w, sb, "ratio-2 consumer", rng, dMisc, topk);
        }
    }
    // ratio-1 kv + index source (as layer 20) at pos 700 (the indexer), then an index-only layer (as layer 24) reading its keys
    prefill_state(rt, sa, 700u, 700u, rng);
    AttnStep s20{700u, kv_ix, 1u, &sa, &sa, cs_table(700.0, 160000.0, true), cs_table(700.0, 160000.0, true)};
    ok &= attn_step(rt, w, s20, "ratio-1 kv+index source", rng, dMisc, topk);
    prefill_state(rt, sc2, 700u, 0u, rng);
    AttnStep s24{700u, TT_DS41_ATT_COMPRESSED | TT_DS41_ATT_INDEX_SOURCE, 1u, &sc2, &sa, cs_table(700.0, 160000.0, true), {}};
    s24.csg = s24.csp;
    ok &= attn_step(rt, w, s24, "ratio-1 index-only", rng, dMisc, topk);
    // D4a-1: past 16,384 rows layer 20 picks candidate blocks and the index sources after it keep to them; past 65,536 rows a chip's
    // quarter outgrows the old L1 score buffer. A ratio-1 kv + index source as layer 20, then an index-only layer as layer 24.
    AttnState sl, sl2;
    for (AttnState *s : {&sl, &sl2}) {
        s->dRing = rt.alloc_dram_all_ch(16u * 1024u);
        s->dCkv = rt.alloc_dram_all_ch((kSelRows / 8u + 1u) * 1024u);
        s->dIk = rt.alloc_dram_all_ch((kSelRows / 8u + 1u) * 256u);
        s->dState = rt.alloc_dram_all_ch(TT_DS41_CMP_STATE_BYTES);
    }
    for (uint32_t pos : {20000u, 70000u}) {
        prefill_state(rt, sl, pos, pos, rng);
        AttnStep s20b{pos, kv_ix | TT_DS41_ATT_CAND_SOURCE, 1u, &sl, &sl, cs_table(double(pos), 160000.0, true),
                      cs_table(double(pos), 160000.0, true)};
        ok &= attn_step(rt, w, s20b, pos == 20000u ? "ratio-1 cand source 20K" : "ratio-1 cand source 70K", rng, dMisc, topk);
        prefill_state(rt, sl2, pos, 0u, rng);
        AttnStep s24b{pos, TT_DS41_ATT_COMPRESSED | TT_DS41_ATT_INDEX_SOURCE | TT_DS41_ATT_CAND_FILTER, 1u, &sl2, &sl,
                      cs_table(double(pos), 160000.0, true), {}};
        s24b.csg = s24b.csp;
        ok &= attn_step(rt, w, s24b, pos == 20000u ? "ratio-1 cand filter 20K" : "ratio-1 cand filter 70K", rng, dMisc, topk);
    }
    return ok;
}

// D3-5b-3a: the prefill KV step (ds41_pf_attn_kv) against the device's own decode path: decode's attention op run token by
// token, then the prefill over the same tokens in two chunks on a fresh state; ring, compressed rows, index keys and compressor
// state compared bit for bit.
bool check_pfkv(q38bm_rt::Qwen38BmRuntime &rt) {
    if (rt.num_chips() != kNC) {
        std::printf("  [ds41-pfkv] needs 4 chips\n");
        return false;
    }
    Lcg rng;
    AttnW w;
    make_attn_w(rt, rng, w);
    const float eps = 1e-20f;
    const uint32_t N = 85u, chunks[2][2] = {{0u, 48u}, {48u, 37u}};
    const uint32_t dMisc = rt.alloc_dram_all_ch(16384u), dDesc = rt.alloc_dram_ch0(64u);
    const uint32_t per_ch_rope = (N + 7u) / 8u * 256u;
    const uint32_t dPlain = rt.alloc_dram_all_ch(per_ch_rope), dYarn = rt.alloc_dram_all_ch(per_ch_rope);
    std::vector<std::vector<float>> plain(N), yarn(N);
    {
        std::vector<float> tp(size_t(N) * 64u), ty(size_t(N) * 64u);
        for (uint32_t pos = 0; pos < N; ++pos) {
            plain[pos] = cs_table(pos, 10000.0, false);
            yarn[pos] = cs_table(pos, 160000.0, true);
            std::memcpy(tp.data() + size_t(pos) * 64u, plain[pos].data(), 256u);
            std::memcpy(ty.data() + size_t(pos) * 64u, yarn[pos].data(), 256u);
        }
        upload_rows(rt, dPlain, reinterpret_cast<const uint8_t *>(tp.data()), N, 256u);
        upload_rows(rt, dYarn, reinterpret_cast<const uint8_t *>(ty.data()), N, 256u);
    }
    std::vector<std::vector<uint16_t>> xs(N, std::vector<uint16_t>(kD));
    for (auto &x : xs) for (uint16_t &v : x) v = q38_f32_to_bf16(rng.next_f32() * 3.0f);
    const uint32_t kv_ix = TT_DS41_ATT_COMPRESSED | TT_DS41_ATT_KV_SOURCE | TT_DS41_ATT_INDEX_SOURCE;
    struct Kind { const char *name; uint32_t flags, ratio; };
    const Kind kinds[] = {{"window-only", 0u, 0u}, {"ratio-2 kv source", TT_DS41_ATT_COMPRESSED | TT_DS41_ATT_KV_SOURCE, 2u},
                          {"ratio-2 kv+index source", kv_ix, 2u}, {"ratio-1 kv+index source", kv_ix, 1u}};
    auto misc_for = [&](const AttnState &own, uint32_t pos, uint32_t flags, uint32_t ratio, std::vector<uint32_t> &misc) {
        misc.assign(4096u, 0u);
        const uint32_t ns = ratio == 2u ? 16u : 8u;
        const uint32_t desc[24] = {w.dA, w.sbA, w.dB, w.sbB, w.dC, w.sbC, w.dD, w.sbD, own.dRing, pos, flags, ratio,
                                   w.dCmp, w.sbCmp, ns, w.dIxp, w.sbIx, 0u, w.dIxq, w.sbIxq, w.dIxk, own.dState, own.dCkv, own.dIk};
        std::memcpy(misc.data(), desc, sizeof(desc));
        set_sel_bufs(rt, misc);
        auto put = [&](uint32_t off, const float *v, uint32_t n) { std::memcpy(misc.data() + off, v, n * 4u); };
        put(TT_DS41_ATT_MISC_QN, w.qn.data(), kQL);
        put(TT_DS41_ATT_MISC_KVN, w.kvn.data(), kHD);
        put(TT_DS41_ATT_MISC_CMPN, w.cmpn.data(), kHD);
        put(TT_DS41_ATT_MISC_IXKN, w.ixkn.data(), TT_DS41_INDEX_DIM);
        put(TT_DS41_ATT_MISC_SINK, w.sinks.data(), TT_DS41_HEADS);
        const bool cmp = (flags & TT_DS41_ATT_COMPRESSED) != 0u;
        put(TT_DS41_ATT_MISC_CSP, (cmp ? yarn[pos] : plain[pos]).data(), TT_DS41_ROPE_DIM);
        put(TT_DS41_ATT_MISC_CSG, yarn[(ratio == 2u && pos > 0u) ? pos - 1u : pos].data(), TT_DS41_ROPE_DIM);
        put(TT_DS41_ATT_MISC_EPS, &eps, 1u);
    };
    auto write_misc = [&](const std::vector<uint32_t> &misc) {
        for (size_t c = 0; c < kNC; ++c) {
            std::vector<uint32_t> mc = misc;
            mc[17] = c == 0u ? 2u : 0u;                                       // ixp_n: chip 0 only
            rt.session().write_dram(c, 0u, dMisc, mc.data(), 16384u);
        }
    };
    bool all_ok = true;
    for (const Kind &kd : kinds) {
        AttnState sa, sb;
        for (AttnState *s : {&sa, &sb}) {
            s->dRing = rt.alloc_dram_all_ch(16u * 1024u);
            s->dCkv = rt.alloc_dram_all_ch(16u * 1024u);
            s->dIk = rt.alloc_dram_all_ch(16u * 256u);
            s->dState = rt.alloc_dram_all_ch(TT_DS41_CMP_STATE_BYTES);
            prefill_state(rt, *s, 0u, 0u, rng);
        }
        // decode, token by token
        std::vector<uint32_t> misc;
        for (uint32_t pos = 0; pos < N; ++pos) {
            misc_for(sa, pos, kd.flags, kd.ratio, misc);
            write_misc(misc);
            for (size_t c = 0; c < kNC; ++c) rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, xs[pos].data(), kD * 2u);
            BmCmd cmd{};
            cmd.op = TT_DS41_OP_ATTN_WIN_TEST;
            cmd.rows = 1u;
            cmd.arg0 = dMisc;
            std::vector<BmStatus> sts;
            rt.run_cmd(cmd, sts, 60.0);
        }
        // prefill, two chunks
        double pf_us = 0.0;
        for (const auto &ch : chunks) {
            const uint32_t p0 = ch[0], n = ch[1], n_pass = (n + 31u) / 32u, m_pad = n_pass * 32u;
            const uint32_t dXn = alloc_x(rt, n_pass, kD * 64u), dAg = rt.alloc_dram_all_ch(4u * 6u * m_pad * 64u);
            const uint32_t dXq = alloc_x(rt, n_pass, kQL * 64u), dLat = rt.alloc_dram_all_ch((127u + n + 7u) / 8u * 1024u);
            const uint32_t dIxw = rt.alloc_dram_ch0(n * 128u);
            std::vector<uint16_t> xn(size_t(n_pass) * kD * 32u, 0u);
            for (uint32_t t = 0; t < n; ++t) {
                const uint32_t pp = t / 32u, g = (t % 32u) >> 3, lr = t & 7u;
                for (uint32_t kt = 0; kt < kD / 16u; ++kt)
                    std::memcpy(xn.data() + size_t(pp) * kD * 32u + ((size_t(g) * (kD / 16u) + kt) * 8u + lr) * 16u, xs[p0 + t].data() + kt * 16u, 32u);
            }
            const uint32_t pd[16] = {p0, n, dXn, dAg, dXq, dLat, dIxw, dPlain, dYarn, 0, 0, 0, 0, 0, 0, 0};
            misc_for(sb, p0, kd.flags, kd.ratio, misc);
            write_x(rt, dXn, xn.data(), n_pass, kD * 64u);
            write_misc(misc);
            for (size_t c = 0; c < kNC; ++c) {
                rt.session().write_dram(c, 0u, dDesc, pd, 64u);
            }
            BmCmd cmd{};
            cmd.op = TT_DS41_OP_PF_KV_TEST;
            cmd.rows = 1u;
            cmd.arg0 = dDesc;
            cmd.arg1 = dMisc;
            std::vector<BmStatus> sts;
            try {
                rt.run_cmd(cmd, sts, 120.0);
            } catch (const std::exception &e) {                              // the phase markers (ds41_pf_mark) of every chip
                std::printf("  [ds41-pfkv %-24s chunk p0 %u] TIMEOUT: %s\n", kd.name, p0, e.what());
                for (size_t c = 0; c < kNC; ++c) {
                    std::vector<uint32_t> mk(4u * 113u);
                    rt.session().read_root_l1(c, TT_DS41_L1_ATT_HEADS_DBG_ADDR, mk.data(), mk.size() * 4u);
                    std::map<uint32_t, uint32_t> hist;
                    for (uint32_t hh = 0; hh < 112u; ++hh) ++hist[mk[4u * (hh + 1u)]];
                    std::printf("    chip %zu: root 0x%05x; helpers:", c, mk[0]);
                    for (const auto &kv2 : hist) std::printf(" 0x%05x x%u", kv2.first, kv2.second);
                    std::printf("\n");
                }
                return false;
            }
            uint32_t mc = 0u;
            for (size_t c = 0; c < kNC; ++c) mc = std::max(mc, sts[c].total_cycles);
            pf_us += mc / 1350.0;
        }
        // compare (every chip against decode on chip 0)
        uint64_t d_ring = 0, d_ckv = 0, d_ik = 0, d_st = 0;
        const uint32_t rows = kd.ratio ? N / kd.ratio : 0u;
        const bool ix = (kd.flags & TT_DS41_ATT_INDEX_SOURCE) && (kd.flags & TT_DS41_ATT_KV_SOURCE);
        auto read_rows = [&](size_t c, uint32_t base, uint32_t n, uint32_t rb, std::vector<uint8_t> &out) {
            out.assign(size_t(n) * rb, 0u);
            for (uint32_t r = 0; r < n; ++r) rt.session().read_dram(c, r & 7u, base + (r >> 3) * rb, out.data() + size_t(r) * rb, rb);
        };
        std::vector<uint8_t> ra, rb2, ca, cb, ia, ib;
        std::vector<uint8_t> sta(TT_DS41_CMP_STATE_BYTES), stb(TT_DS41_CMP_STATE_BYTES);
        read_rows(0u, sa.dRing, TT_DS41_WINDOW, 1024u, ra);
        if (rows) read_rows(0u, sa.dCkv, rows, 1024u, ca);
        if (rows && ix) read_rows(0u, sa.dIk, rows, 256u, ia);
        rt.session().read_dram(0u, 0u, sa.dState, sta.data(), sta.size());
        for (size_t c = 0; c < kNC; ++c) {
            read_rows(c, sb.dRing, TT_DS41_WINDOW, 1024u, rb2);
            for (size_t i = 0; i < ra.size(); ++i) d_ring += ra[i] != rb2[i];
            if (rows) { read_rows(c, sb.dCkv, rows, 1024u, cb); for (size_t i = 0; i < ca.size(); ++i) d_ckv += ca[i] != cb[i]; }
            if (rows && ix) { read_rows(c, sb.dIk, rows, 256u, ib); for (size_t i = 0; i < ia.size(); ++i) d_ik += ia[i] != ib[i]; }
            if (kd.ratio == 2u) {
                rt.session().read_dram(c, 0u, sb.dState, stb.data(), stb.size());
                for (size_t i = 0; i < sta.size(); ++i) d_st += sta[i] != stb[i];
            }
        }
        const bool ok = d_ring == 0 && d_ckv == 0 && d_ik == 0 && d_st == 0;
        all_ok = all_ok && ok;
        std::printf("  [ds41-pfkv %-24s %u tokens in chunks 48 + 37] %s  byte diffs vs decode: ring %llu rows %llu keys %llu state %llu"
                    "  prefill %.1f us\n", kd.name, N, ok ? "PASS" : "FAIL", (unsigned long long)d_ring, (unsigned long long)d_ckv,
                    (unsigned long long)d_ik, (unsigned long long)d_st, pf_us);
    }
    return all_ok;
}

bool check_pfattn(q38bm_rt::Qwen38BmRuntime &rt) {
    if (rt.num_chips() != kNC) {
        std::printf("  [ds41-pfattn] needs 4 chips\n");
        return false;
    }
    Lcg rng;
    AttnW w;
    make_attn_w(rt, rng, w);
    const float eps = 1e-20f;
    const uint32_t N = 85u, chunks[2][2] = {{0u, 48u}, {48u, 37u}}, P = 20160u;   // P: table positions (selection kinds start at 560 / 1100)
    const uint32_t dMisc = rt.alloc_dram_all_ch(16384u), dDesc = rt.alloc_dram_ch0(64u);
    const uint32_t per_ch_rope = (P + 7u) / 8u * 256u;
    const uint32_t dPlain = rt.alloc_dram_all_ch(per_ch_rope), dYarn = rt.alloc_dram_all_ch(per_ch_rope);
    std::vector<std::vector<float>> plain(P), yarn(P);
    {
        std::vector<float> tp(size_t(P) * 64u), ty(size_t(P) * 64u);
        for (uint32_t pos = 0; pos < P; ++pos) {
            plain[pos] = cs_table(pos, 10000.0, false);
            yarn[pos] = cs_table(pos, 160000.0, true);
            std::memcpy(tp.data() + size_t(pos) * 64u, plain[pos].data(), 256u);
            std::memcpy(ty.data() + size_t(pos) * 64u, yarn[pos].data(), 256u);
        }
        upload_rows(rt, dPlain, reinterpret_cast<const uint8_t *>(tp.data()), P, 256u);
        upload_rows(rt, dYarn, reinterpret_cast<const uint8_t *>(ty.data()), P, 256u);
    }
    std::vector<std::vector<uint16_t>> xs(N, std::vector<uint16_t>(kD));
    for (auto &x : xs) for (uint16_t &v : x) v = q38_f32_to_bf16(rng.next_f32() * 3.0f);
    const uint32_t kv_ix = TT_DS41_ATT_COMPRESSED | TT_DS41_ATT_KV_SOURCE | TT_DS41_ATT_INDEX_SOURCE;
    struct Kind { const char *name; uint32_t flags, ratio, base, filter; };   // base: the first position (caches prefilled before it)
    // no ratio-2 kv-only case here: in decode a compressed layer that is not an index source attends to the selection an index
    // source left in L1 (stale in a lone test; the model's kv sources are all index sources), so it is no reference (queue336)
    // the selection kinds (D3-5b-3c): every query has more than 512 compressed rows, so prefill's ds41_pf_attn_sel and decode's
    // step 3b both select (both states prefilled with the same rows)
    // D4a-1, the candidate pair: a ratio-1 kv + index source as layer 20 (candidate source) then an index-only layer as layer 24
    // (candidate filter, reading the source's caches), each token / chunk through both; the filter layer's outputs are compared
    const uint32_t cand_flt = TT_DS41_ATT_COMPRESSED | TT_DS41_ATT_INDEX_SOURCE | TT_DS41_ATT_CAND_FILTER;
    const Kind kinds[] = {{"window-only", 0u, 0u, 0u, 0u}, {"ratio-2 kv+index source", kv_ix, 2u, 0u, 0u},
                          {"ratio-1 kv+index source", kv_ix, 1u, 0u, 0u}, {"ratio-1 kv+index, select", kv_ix, 1u, 560u, 0u},
                          {"ratio-2 kv+index, select", kv_ix, 2u, 1100u, 0u},
                          {"ratio-1 cand pair (filter)", kv_ix | TT_DS41_ATT_CAND_SOURCE, 1u, 20000u, cand_flt}};
    auto misc_for = [&](const AttnState &own, const AttnState &src, uint32_t pos, uint32_t flags, uint32_t ratio,
                        std::vector<uint32_t> &misc) {
        misc.assign(4096u, 0u);
        const uint32_t ns = ratio == 2u ? 16u : 8u;
        const uint32_t desc[24] = {w.dA, w.sbA, w.dB, w.sbB, w.dC, w.sbC, w.dD, w.sbD, own.dRing, pos, flags, ratio,
                                   w.dCmp, w.sbCmp, ns, w.dIxp, w.sbIx, 0u, w.dIxq, w.sbIxq, w.dIxk, own.dState, src.dCkv, src.dIk};
        std::memcpy(misc.data(), desc, sizeof(desc));
        set_sel_bufs(rt, misc);
        auto put = [&](uint32_t off, const float *v, uint32_t n) { std::memcpy(misc.data() + off, v, n * 4u); };
        put(TT_DS41_ATT_MISC_QN, w.qn.data(), kQL);
        put(TT_DS41_ATT_MISC_KVN, w.kvn.data(), kHD);
        put(TT_DS41_ATT_MISC_CMPN, w.cmpn.data(), kHD);
        put(TT_DS41_ATT_MISC_IXKN, w.ixkn.data(), TT_DS41_INDEX_DIM);
        put(TT_DS41_ATT_MISC_SINK, w.sinks.data(), TT_DS41_HEADS);
        const bool cmp = (flags & TT_DS41_ATT_COMPRESSED) != 0u;
        put(TT_DS41_ATT_MISC_CSP, (cmp ? yarn[pos] : plain[pos]).data(), TT_DS41_ROPE_DIM);
        put(TT_DS41_ATT_MISC_CSG, yarn[(ratio == 2u && pos > 0u) ? pos - 1u : pos].data(), TT_DS41_ROPE_DIM);
        put(TT_DS41_ATT_MISC_EPS, &eps, 1u);
    };
    auto write_misc = [&](const std::vector<uint32_t> &misc) {
        for (size_t c = 0; c < kNC; ++c) {
            std::vector<uint32_t> mc = misc;
            mc[17] = c == 0u ? 2u : 0u;                                       // ixp_n: chip 0 only
            rt.session().write_dram(c, 0u, dMisc, mc.data(), 16384u);
        }
    };
    bool all_ok = true;
    for (const Kind &kd : kinds) {
        AttnState sa, sb;
        const uint32_t B = kd.base, rows0 = kd.ratio ? B / kd.ratio : 0u;
        for (AttnState *s : {&sa, &sb}) {
            s->dRing = rt.alloc_dram_all_ch(16u * 1024u);
            s->dCkv = rt.alloc_dram_all_ch(B ? ((B + 1024u) / 8u) * 1024u : 16u * 1024u);
            s->dIk = rt.alloc_dram_all_ch(B ? ((B + 1024u) / 8u) * 256u : 16u * 256u);
            s->dState = rt.alloc_dram_all_ch(TT_DS41_CMP_STATE_BYTES);
            if (B == 0u) prefill_state(rt, *s, 0u, 0u, rng);
        }
        if (B != 0u) {                                                  // the same ring / caches / compressor state in both
            prefill_state(rt, sa, B, rows0, rng);
            sb.ring = sa.ring;
            sb.ckv = sa.ckv;
            sb.ik = sa.ik;
            sb.cst = sa.cst;
            upload_rows(rt, sb.dRing, reinterpret_cast<const uint8_t *>(sb.ring.data()), TT_DS41_WINDOW, 1024u);
            upload_rows(rt, sb.dCkv, reinterpret_cast<const uint8_t *>(sb.ckv.data()), rows0, 1024u);
            upload_rows(rt, sb.dIk, reinterpret_cast<const uint8_t *>(sb.ik.data()), rows0, 256u);
            for (size_t c = 0; c < kNC; ++c) rt.session().write_dram(c, 0u, sb.dState, sb.cst.data(), sb.cst.size() * 4u);
        }
        AttnState fa, fb;                                               // the filter layer's own rings (the same in both)
        if (kd.filter != 0u) {
            for (AttnState *s : {&fa, &fb}) {
                s->dRing = rt.alloc_dram_all_ch(16u * 1024u);
                s->dState = rt.alloc_dram_all_ch(TT_DS41_CMP_STATE_BYTES);
            }
            prefill_state(rt, fa, B, 0u, rng);
            fb.ring = fa.ring;
            fb.cst = fa.cst;
            upload_rows(rt, fb.dRing, reinterpret_cast<const uint8_t *>(fb.ring.data()), TT_DS41_WINDOW, 1024u);
            for (size_t c = 0; c < kNC; ++c) rt.session().write_dram(c, 0u, fb.dState, fb.cst.data(), fb.cst.size() * 4u);
        }
        std::vector<uint16_t> heads_ref(size_t(N) * kNC * TT_DS41_HEADS_CHIP * kHD), heads_pf(heads_ref.size());
        std::vector<float> y_ref(size_t(N) * kD), y_pf(size_t(N) * kD);
        // decode, token by token
        std::vector<uint32_t> misc;
        for (uint32_t t = 0; t < N; ++t) {
            const uint32_t pos = B + t;
            for (uint32_t pass = 0; pass < (kd.filter ? 2u : 1u); ++pass) {
                if (pass == 0u) misc_for(sa, sa, pos, kd.flags, kd.ratio, misc);
                else misc_for(fa, sa, pos, kd.filter, kd.ratio, misc);
                write_misc(misc);
                for (size_t c = 0; c < kNC; ++c) rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, xs[t].data(), kD * 2u);
                BmCmd cmd{};
                cmd.op = TT_DS41_OP_ATTN_WIN_TEST;
                cmd.rows = 1u;
                cmd.arg0 = dMisc;
                std::vector<BmStatus> sts;
                rt.run_cmd(cmd, sts, 60.0);
            }
            for (size_t c = 0; c < kNC; ++c)
                rt.session().read_root_l1(c, TT_DS41_L1_ATT_HEADS_DBG_ADDR, heads_ref.data() + (size_t(t) * kNC + c) * TT_DS41_HEADS_CHIP * kHD,
                                          size_t(TT_DS41_HEADS_CHIP) * kHD * 2u);
            rt.session().read_root_l1(0u, TT_BM_L1_SUB_BUF_ADDR, y_ref.data() + size_t(t) * kD, kD * 4u);
        }
        // prefill, two chunks
        double pf_us = 0.0;
        for (const auto &ch : chunks) {
            const uint32_t c0 = ch[0], p0 = B + c0, n = ch[1], n_pass = (n + 31u) / 32u, m_pad = n_pass * 32u;
            const uint32_t dXn = alloc_x(rt, n_pass, kD * 64u), dAg = rt.alloc_dram_all_ch(4u * 6u * m_pad * 64u);
            const uint32_t dXq = alloc_x(rt, n_pass, kQL * 64u), dLat = rt.alloc_dram_all_ch((127u + n + 7u) / 8u * 1024u);
            const uint32_t dIxw = rt.alloc_dram_ch0(n * 128u);
            std::vector<uint16_t> xn(size_t(n_pass) * kD * 32u, 0u);
            for (uint32_t t = 0; t < n; ++t) {
                const uint32_t pp = t / 32u, g = (t % 32u) >> 3, lr = t & 7u;
                for (uint32_t kt = 0; kt < kD / 16u; ++kt)
                    std::memcpy(xn.data() + size_t(pp) * kD * 32u + ((size_t(g) * (kD / 16u) + kt) * 8u + lr) * 16u, xs[c0 + t].data() + kt * 16u, 32u);
            }
            const uint32_t dQy = rt.alloc_dram_all_ch(64u * m_pad * 64u), dWoa = alloc_x(rt, 2u * ((n_pass + 7u) / 8u) * 8u, 262144u);
            const uint32_t dOa = rt.alloc_dram_all_ch(4u * 16u * m_pad * 64u), dWobx = alloc_x(rt, n_pass, 8192u * 64u);
            const uint32_t dYag = rt.alloc_dram_all_ch(4u * 10u * m_pad * 64u);
            const uint32_t dSel = rt.alloc_dram_all_ch(4u * (((n + 7u) / 8u + 3u) / 4u) * 2048u);
            const uint32_t pd[16] = {p0, n, dXn, dAg, dXq, dLat, dIxw, dPlain, dYarn, dQy, dWoa, dOa, dWobx, dYag, dSel, 0};
            std::vector<BmStatus> sts;
            for (uint32_t pass = 0; pass < (kd.filter ? 2u : 1u); ++pass) {
                write_x(rt, dXn, xn.data(), n_pass, kD * 64u);
                if (pass == 0u) misc_for(sb, sb, p0, kd.flags, kd.ratio, misc);
                else misc_for(fb, sb, p0, kd.filter, kd.ratio, misc);
                write_misc(misc);
                for (size_t c = 0; c < kNC; ++c) {
                    rt.session().write_dram(c, 0u, dDesc, pd, 64u);
                }
                BmCmd cmd{};
                cmd.op = TT_DS41_OP_PF_ATTN_TEST;
                cmd.rows = 1u;
                cmd.arg0 = dDesc;
                cmd.arg1 = dMisc;
                try {
                    rt.run_cmd(cmd, sts, 120.0);
                } catch (const std::exception &e) {                              // the phase markers (ds41_pf_mark) of every chip
                    std::printf("  [ds41-pfattn %-24s chunk p0 %u] TIMEOUT: %s\n", kd.name, p0, e.what());
                    for (size_t c = 0; c < kNC; ++c) {
                        std::vector<uint32_t> mk(4u * 113u);
                        rt.session().read_root_l1(c, TT_DS41_L1_ATT_HEADS_DBG_ADDR, mk.data(), mk.size() * 4u);
                        std::map<uint32_t, uint32_t> hist;
                        for (uint32_t hh = 0; hh < 112u; ++hh) ++hist[mk[4u * (hh + 1u)]];
                        std::printf("    chip %zu: root 0x%05x; helpers:", c, mk[0]);
                        for (const auto &kv2 : hist) std::printf(" 0x%05x x%u", kv2.first, kv2.second);
                        std::printf("\n");
                    }
                    return false;
                }
            }
            uint32_t mc = 0u;
            for (size_t c = 0; c < kNC; ++c) mc = std::max(mc, sts[c].total_cycles);
            pf_us += mc / 1350.0;
            for (uint32_t t = 0; t < n; ++t)                                    // y (chip 0): global strip g = dims 16 g ..
                for (uint32_t g = 0; g < kD / 16u; ++g) {
                    const uint32_t cc = g / 80u, sl = g % 80u;
                    rt.session().read_dram(0u, sl & 7u, dYag + cc * (10u * m_pad * 64u) + (sl >> 3) * m_pad * 64u + t * 64u,
                                           y_pf.data() + size_t(c0 + t) * kD + g * 16u, 64u);
                }
            for (size_t c = 0; c < kNC; ++c) {                                // wo_a's inputs -> [token][chip][16 heads][512]
                std::vector<uint16_t> wx(size_t(2) * n_pass * 131072u);
                for (uint32_t g = 0; g < 2u; ++g)
                    read_x(rt, c, dWoa + g * ((n_pass + 7u) / 8u) * 262144u, wx.data() + size_t(g) * n_pass * 131072u, n_pass, 262144u);
                for (uint32_t t = 0; t < n; ++t)
                    for (uint32_t hl = 0; hl < TT_DS41_HEADS_CHIP; ++hl)
                        for (uint32_t d = 0; d < kHD; ++d) {
                            const uint32_t g = hl / 8u, j = hl % 8u, b = t / 32u, g8 = (t % 32u) >> 3, r = t & 7u, kt = 32u * j + d / 16u;
                            heads_pf[((size_t(c0 + t) * kNC + c) * TT_DS41_HEADS_CHIP + hl) * kHD + d] =
                                wx[(size_t(g) * n_pass + b) * 131072u + ((size_t(g8) * 256u + kt) * 8u + r) * 16u + (d & 15u)];
                        }
            }
        }
        // the heads' outputs: rel L2 per (token, chip, head), prefill (FPU) vs decode (scalar)
        double worst = 0.0, sum = 0.0;
        uint32_t cnt = 0, worst_t = 0;
        for (uint32_t t = 0; t < N; ++t)
            for (size_t c = 0; c < kNC; ++c)
                for (uint32_t hl = 0; hl < TT_DS41_HEADS_CHIP; ++hl) {
                    double num = 0.0, den = 0.0;
                    const size_t o = ((size_t(t) * kNC + c) * TT_DS41_HEADS_CHIP + hl) * kHD;
                    for (uint32_t d = 0; d < kHD; ++d) {
                        const double a1 = q38_bf16_to_f32(heads_pf[o + d]), b1 = q38_bf16_to_f32(heads_ref[o + d]);
                        num += (a1 - b1) * (a1 - b1);
                        den += b1 * b1;
                    }
                    const double e = std::sqrt(num / std::max(den, 1e-30));
                    sum += e;
                    ++cnt;
                    if (e > worst) { worst = e; worst_t = t; }
                }
        double yw = 0.0, ys = 0.0;
        for (uint32_t t = 0; t < N; ++t) {
            double num = 0.0, den = 0.0;
            for (uint32_t d = 0; d < kD; ++d) {
                const double a1 = y_pf[size_t(t) * kD + d], b1 = y_ref[size_t(t) * kD + d];
                num += (a1 - b1) * (a1 - b1);
                den += b1 * b1;
            }
            const double e = std::sqrt(num / std::max(den, 1e-30));
            ys += e;
            yw = std::max(yw, e);
        }
        const bool ok = worst < 2e-2 && std::isfinite(worst) && yw < 2e-2 && std::isfinite(yw);
        all_ok = all_ok && ok;
        std::printf("  [ds41-pfattn %-24s %u tokens from %u in chunks 48 + 37] %s  heads vs decode: rel L2 mean %.2e max %.2e (token %u); y: mean %.2e max %.2e  prefill %.1f us\n",
                    kd.name, N, B, ok ? "PASS" : "FAIL", sum / cnt, worst, worst_t, ys / N, yw, pf_us);
    }
    return all_ok;
}

// The values a packed strip holds: BFP4 strips (requant.cpp pack_bfp4_strip) and BFP8 qstrips (pack_bfp8_qstrip) -> [16][k] float.
void decode_strip(const uint8_t *strip, uint32_t k, uint32_t wfmt, float *rows) {
    for (uint32_t first = 0; first < k; first += 2048u) {
        const uint32_t count = std::min(2048u, k - first);
        if (wfmt == TT_Q38_WFMT_BFP4) {
            const uint8_t *chunk = strip + size_t(first) * 9u;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t col = (i / 16u) * 16u, row = i % 16u;
                const int e = int(chunk[i]);
                const uint8_t *data = chunk + count + col * 8u + row * 8u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint32_t nib = (data[j / 2u] >> (4u * (j & 1u))) & 0xFu;
                    const float mag = std::ldexp(float(nib & 7u), e - 129);
                    rows[size_t(row) * k + first + col + j] = (nib & 8u) ? -mag : mag;
                }
            }
        } else {
            const uint8_t *chunk = strip + size_t(first) * 17u;
            for (uint32_t t = 0; t < count / 16u; ++t) {
                for (uint32_t row = 0; row < 16u; ++row) {
                    const int e = int(chunk[t * 16u + row]);
                    const uint8_t *data = chunk + count + t * 256u + row * 16u;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const float mag = std::ldexp(float(data[j] & 0x7Fu), e - 133);
                        rows[size_t(row) * k + first + t * 16u + j] = (data[j] & 0x80u) ? -mag : mag;
                    }
                }
            }
        }
    }
}

// pack a global [rows][k] matrix's 16-row strips [first, first + n) in BFP4 strips
std::vector<uint8_t> pack_rows_bfp4(const std::vector<float> &m, uint32_t k, uint32_t first_row, uint32_t n_strips) {
    std::vector<uint8_t> out(size_t(n_strips) * k * 9u);
    for (uint32_t s = 0; s < n_strips; ++s) {
        pack_bfp4_strip(m.data() + (size_t(first_row) + size_t(s) * 16u) * k, k, out.data() + size_t(s) * k * 9u);
    }
    return out;
}

// strips of one slot into a chip's DRAM: strip t on channel t & 7 at base + (slot * per_ch + (t >> 3)) * sb
void upload_slot(q38bm_rt::Qwen38BmRuntime &rt, size_t chip, uint32_t base, uint32_t slot, uint32_t per_ch, const std::vector<uint8_t> &strips,
                 uint32_t n, uint32_t raw_sb, uint32_t sb) {
    for (uint32_t t = 0; t < n; ++t) {
        rt.session().write_dram(chip, t & 7u, base + (slot * per_ch + (t >> 3)) * sb, strips.data() + size_t(t) * raw_sb, raw_sb);
    }
}

bool check_pfmoe(q38bm_rt::Qwen38BmRuntime &rt) {
    if (rt.num_chips() != kNC) {
        std::printf("  [ds41-pfmoe] needs 4 chips\n");
        return false;
    }
    constexpr uint32_t I = TT_DS41_MOE_INTER, IC = TT_DS41_INTER_CHIP, E = TT_DS41_EXPERTS, NR = 8u;
    const uint32_t resident[NR] = {3u, 17u, 50u, 101u, 150u, 222u, 300u, 383u};
    Lcg rng;
    auto mat = [&](std::vector<float> &v, size_t n, float sc) { v.resize(n); for (float &e : v) e = rng.next_f32() * sc; };
    std::vector<float> wr, shw1, shw3, shw2;
    mat(wr, size_t(E) * kD, 2.0f / std::sqrt(float(kD)));
    for (float &v : wr) v = q38_bf16_to_f32(q38_f32_to_bf16(v));
    mat(shw1, size_t(I) * kD, 4.0f / std::sqrt(float(kD)));
    mat(shw3, size_t(I) * kD, 4.0f / std::sqrt(float(kD)));
    mat(shw2, size_t(kD) * I, 2.0f / std::sqrt(float(I)));
    std::vector<std::vector<float>> w1(NR), w3(NR), w2(NR);
    for (uint32_t q = 0; q < NR; ++q) {
        mat(w1[q], size_t(I) * kD, 4.0f / std::sqrt(float(kD)));
        mat(w3[q], size_t(I) * kD, 4.0f / std::sqrt(float(kD)));
        mat(w2[q], size_t(kD) * I, 2.0f / std::sqrt(float(I)));
    }
    const uint32_t sbR = q38bm_rt::align64(kD * 32u), sbShGu = q38bm_rt::align64(kD * 17u), sbShDn = q38bm_rt::align64(I * 17u),
                   sbGu = q38bm_rt::align64(kD * 9u), sbDn = q38bm_rt::align64(I * 9u);
    const uint32_t dR = rt.alloc_dram_all_ch(3u * sbR), dShGu = rt.alloc_dram_all_ch(9u * sbShGu), dShDn = rt.alloc_dram_all_ch(10u * sbShDn),
                   dGu = rt.alloc_dram_all_ch(NR * 9u * sbGu), dDn = rt.alloc_dram_all_ch(NR * 10u * sbDn), dSlot = rt.alloc_dram_all_ch(1024u),
                   dMisc = rt.alloc_dram_all_ch(4096u);
    const auto sR = pack_rows(wr, kD, 0u, 24u, TT_Q38_WFMT_BF16);
    std::vector<uint8_t> sShGu[kNC], sShDn[kNC];
    std::vector<std::vector<uint8_t>> sGu(size_t(kNC) * NR), sDn(size_t(kNC) * NR);
    for (uint32_t c = 0; c < kNC; ++c) {
        upload_strips(rt, c, dR, sR, 24u, kD * 32u, sbR);
        sShGu[c] = pack_rows(shw1, kD, c * IC, 36u, TT_Q38_WFMT_BFP8);
        const auto t3 = pack_rows(shw3, kD, c * IC, 36u, TT_Q38_WFMT_BFP8);
        sShGu[c].insert(sShGu[c].end(), t3.begin(), t3.end());
        sShDn[c] = pack_rows(shw2, I, c * TT_DS41_DIM_CHIP, 80u, TT_Q38_WFMT_BFP8);
        upload_strips(rt, c, dShGu, sShGu[c], 72u, kD * 17u, sbShGu);
        upload_strips(rt, c, dShDn, sShDn[c], 80u, I * 17u, sbShDn);
        for (uint32_t q = 0; q < NR; ++q) {
            auto &g = sGu[size_t(c) * NR + q];
            g = pack_rows_bfp4(w1[q], kD, c * IC, 36u);
            const auto u3 = pack_rows_bfp4(w3[q], kD, c * IC, 36u);
            g.insert(g.end(), u3.begin(), u3.end());
            sDn[size_t(c) * NR + q] = pack_rows_bfp4(w2[q], I, c * TT_DS41_DIM_CHIP, 80u);
            upload_slot(rt, c, dGu, q, 9u, g, 72u, kD * 9u, sbGu);
            upload_slot(rt, c, dDn, q, 10u, sDn[size_t(c) * NR + q], 80u, I * 9u, sbDn);
        }
    }
    std::vector<uint16_t> slot_tab(E, uint16_t(TT_DS41_SLOT_MISS));
    for (uint32_t q = 0; q < NR; ++q) slot_tab[resident[q]] = uint16_t(q);
    for (size_t c = 0; c < kNC; ++c) rt.session().write_dram(c, 0u, dSlot, slot_tab.data(), E * 2u);
    // N tokens: decode's MoE op token by token (y on every root), then the prefill over the same tokens; y compared bit for bit
    const uint32_t N = 85u, n_pass = (N + 31u) / 32u, m_pad = n_pass * 32u;
    std::vector<std::vector<uint16_t>> xs(N, std::vector<uint16_t>(kD));
    for (auto &x : xs) for (uint16_t &v : x) v = q38_f32_to_bf16(rng.next_f32() * 3.0f);
    std::vector<float> bias(E);
    for (float &v : bias) v = rng.next_f32() * 0.2f;
    for (uint32_t q = 0; q < NR; ++q) bias[resident[q]] += 50.0f + 0.01f * float(q);
    bias[7] += 49.9f;                                                    // a non-resident expert near the top: some tokens miss
    const float lim = 2.0f, lim_sh = 3.0f;
    std::vector<uint32_t> misc(1024u, 0u);
    const uint32_t desc[11] = {dR, sbR, dShGu, sbShGu, dShDn, sbShDn, dGu, sbGu, dDn, sbDn, dSlot};
    std::memcpy(misc.data(), desc, sizeof(desc));
    std::memcpy(misc.data() + 11, &lim, 4u);
    std::memcpy(misc.data() + 12, &lim_sh, 4u);
    std::memcpy(misc.data() + TT_DS41_MOE_MISC_BIAS, bias.data(), E * 4u);
    for (size_t c = 0; c < kNC; ++c) rt.session().write_dram(c, 0u, dMisc, misc.data(), 4096u);
    std::vector<float> y_ref(size_t(N) * kD), y_pf(size_t(N) * kD);
    uint32_t misses = 0;
    for (uint32_t t = 0; t < N; ++t) {
        for (size_t c = 0; c < kNC; ++c) rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, xs[t].data(), kD * 2u);
        BmCmd cmd{};
        cmd.op = TT_DS41_OP_MOE_TEST;
        cmd.rows = 1u;
        cmd.arg0 = dMisc;
        std::vector<BmStatus> sts;
        rt.run_cmd(cmd, sts, 30.0);
        rt.session().read_root_l1(0u, TT_BM_L1_SUB_BUF_ADDR, y_ref.data() + size_t(t) * kD, kD * 4u);
    }
    const uint32_t dXn = alloc_x(rt, n_pass, kD * 64u), dRo = rt.alloc_dram_all_ch(12u * m_pad * 64u);
    const uint32_t sh_h = (N + 7u) / 8u * 8192u, sh_y = 10u * m_pad * 64u;
    const uint32_t dHag = rt.alloc_dram_all_ch(4u * sh_h), dYag = rt.alloc_dram_all_ch(4u * sh_y), dPk = rt.alloc_dram_ch0(N * 128u);
    const uint32_t dDesc = rt.alloc_dram_ch0(64u);
    std::vector<uint16_t> xn(size_t(n_pass) * kD * 32u, 0u);
    for (uint32_t t = 0; t < N; ++t) {
        const uint32_t pp = t / 32u, g = (t % 32u) >> 3, lr = t & 7u;
        for (uint32_t kt = 0; kt < kD / 16u; ++kt)
            std::memcpy(xn.data() + size_t(pp) * kD * 32u + ((size_t(g) * (kD / 16u) + kt) * 8u + lr) * 16u, xs[t].data() + kt * 16u, 32u);
    }
    const uint32_t pd[16] = {N, dXn, dRo, dHag, dYag, dPk, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    write_x(rt, dXn, xn.data(), n_pass, kD * 64u);
    for (size_t c = 0; c < kNC; ++c) {
        rt.session().write_dram(c, 0u, dDesc, pd, 64u);
    }
    BmCmd cmd{};
    cmd.op = TT_DS41_OP_PF_MOE_TEST;
    cmd.rows = 1u;
    cmd.arg0 = dDesc;
    cmd.arg1 = dMisc;
    std::vector<BmStatus> sts;
    try {
        rt.run_cmd(cmd, sts, 120.0);
    } catch (const std::exception &e) {
        std::printf("  [ds41-pfmoe] TIMEOUT: %s\n", e.what());
        for (size_t c = 0; c < kNC; ++c) {
            std::vector<uint32_t> mk(4u * 113u);
            rt.session().read_root_l1(c, TT_DS41_L1_ATT_HEADS_DBG_ADDR, mk.data(), mk.size() * 4u);
            std::map<uint32_t, uint32_t> hist;
            for (uint32_t hh = 0; hh < 112u; ++hh) ++hist[mk[4u * (hh + 1u)]];
            std::printf("    chip %zu: root 0x%05x; helpers:", c, mk[0]);
            for (const auto &kv2 : hist) std::printf(" 0x%05x x%u", kv2.first, kv2.second);
            std::printf("\n");
        }
        return false;
    }
    uint32_t mc = 0u;
    for (size_t c = 0; c < kNC; ++c) mc = std::max(mc, sts[c].total_cycles);
    std::vector<uint8_t> pk(size_t(N) * 128u);
    rt.session().read_dram(0u, 0u, dPk, pk.data(), pk.size());
    for (uint32_t t = 0; t < N; ++t) {                                   // Ds41MoePicks::n_miss at byte 72 (after ids, slots, wts)
        uint32_t nm = 0;
        std::memcpy(&nm, pk.data() + size_t(t) * 128u + 72u, 4u);
        misses += nm > 0u ? 1u : 0u;
    }
    uint64_t diffs = 0;
    for (size_t c = 0; c < kNC; ++c) {
        for (uint32_t g = 0; g < kD / 16u; ++g) {                          // global strip g = chip g / 80's strip g % 80
            const uint32_t cc = g / 80u, sl = g % 80u;
            std::vector<float> col(m_pad * 16u);
            rt.session().read_dram(c, sl & 7u, dYag + cc * sh_y + (sl >> 3) * m_pad * 64u, col.data(), col.size() * 4u);
            for (uint32_t t = 0; t < N; ++t)
                for (uint32_t l = 0; l < 16u; ++l) {
                    if (c == 0u) y_pf[size_t(t) * kD + g * 16u + l] = col[t * 16u + l];
                    diffs += std::bit_cast<uint32_t>(col[t * 16u + l]) != std::bit_cast<uint32_t>(y_ref[size_t(t) * kD + g * 16u + l]);
                }
        }
    }
    const bool ok = diffs == 0u;
    std::printf("  [ds41-pfmoe %u tokens, %u with a MISS] %s  y bit diffs vs decode (4 chips): %llu  prefill %.1f us (%.1f us a token)\n", N, misses,
                ok ? "PASS" : "FAIL", (unsigned long long)diffs, mc / 1350.0, mc / 1350.0 / N);
    return ok;
}

bool check_moe(q38bm_rt::Qwen38BmRuntime &rt) {
    if (rt.num_chips() != kNC) {
        std::printf("  [ds41-moe] needs 4 chips\n");
        return false;
    }
    constexpr uint32_t I = TT_DS41_MOE_INTER, IC = TT_DS41_INTER_CHIP, E = TT_DS41_EXPERTS, NR = 8u;
    const uint32_t resident[NR] = {3u, 17u, 50u, 101u, 150u, 222u, 300u, 383u};
    Lcg rng;
    auto mat = [&](std::vector<float> &v, size_t n, float sc) { v.resize(n); for (float &e : v) e = rng.next_f32() * sc; };
    std::vector<float> wr, shw1, shw3, shw2;
    mat(wr, size_t(E) * kD, 2.0f / std::sqrt(float(kD)));
    for (float &v : wr) v = q38_bf16_to_f32(q38_f32_to_bf16(v));
    mat(shw1, size_t(I) * kD, 4.0f / std::sqrt(float(kD)));
    mat(shw3, size_t(I) * kD, 4.0f / std::sqrt(float(kD)));
    mat(shw2, size_t(kD) * I, 2.0f / std::sqrt(float(I)));
    std::vector<std::vector<float>> w1(NR), w3(NR), w2(NR);
    for (uint32_t q = 0; q < NR; ++q) {
        mat(w1[q], size_t(I) * kD, 4.0f / std::sqrt(float(kD)));
        mat(w3[q], size_t(I) * kD, 4.0f / std::sqrt(float(kD)));
        mat(w2[q], size_t(kD) * I, 2.0f / std::sqrt(float(I)));
    }
    const uint32_t sbR = q38bm_rt::align64(kD * 32u), sbShGu = q38bm_rt::align64(kD * 17u), sbShDn = q38bm_rt::align64(I * 17u),
                   sbGu = q38bm_rt::align64(kD * 9u), sbDn = q38bm_rt::align64(I * 9u);
    const uint32_t dR = rt.alloc_dram_all_ch(3u * sbR), dShGu = rt.alloc_dram_all_ch(9u * sbShGu), dShDn = rt.alloc_dram_all_ch(10u * sbShDn),
                   dGu = rt.alloc_dram_all_ch(NR * 9u * sbGu), dDn = rt.alloc_dram_all_ch(NR * 10u * sbDn), dSlot = rt.alloc_dram_all_ch(1024u),
                   dMisc = rt.alloc_dram_all_ch(4096u);
    const auto sR = pack_rows(wr, kD, 0u, 24u, TT_Q38_WFMT_BF16);
    std::vector<uint8_t> sShGu[kNC], sShDn[kNC];
    std::vector<std::vector<uint8_t>> sGu(size_t(kNC) * NR), sDn(size_t(kNC) * NR);
    for (uint32_t c = 0; c < kNC; ++c) {
        upload_strips(rt, c, dR, sR, 24u, kD * 32u, sbR);
        sShGu[c] = pack_rows(shw1, kD, c * IC, 36u, TT_Q38_WFMT_BFP8);
        const auto t3 = pack_rows(shw3, kD, c * IC, 36u, TT_Q38_WFMT_BFP8);
        sShGu[c].insert(sShGu[c].end(), t3.begin(), t3.end());
        sShDn[c] = pack_rows(shw2, I, c * TT_DS41_DIM_CHIP, 80u, TT_Q38_WFMT_BFP8);
        upload_strips(rt, c, dShGu, sShGu[c], 72u, kD * 17u, sbShGu);
        upload_strips(rt, c, dShDn, sShDn[c], 80u, I * 17u, sbShDn);
        for (uint32_t q = 0; q < NR; ++q) {
            auto &g = sGu[size_t(c) * NR + q];
            g = pack_rows_bfp4(w1[q], kD, c * IC, 36u);
            const auto u3 = pack_rows_bfp4(w3[q], kD, c * IC, 36u);
            g.insert(g.end(), u3.begin(), u3.end());
            sDn[size_t(c) * NR + q] = pack_rows_bfp4(w2[q], I, c * TT_DS41_DIM_CHIP, 80u);
            upload_slot(rt, c, dGu, q, 9u, g, 72u, kD * 9u, sbGu);
            upload_slot(rt, c, dDn, q, 10u, sDn[size_t(c) * NR + q], 80u, I * 9u, sbDn);
        }
    }
    std::vector<uint16_t> slot_tab(E, uint16_t(TT_DS41_SLOT_MISS));
    for (uint32_t q = 0; q < NR; ++q) slot_tab[resident[q]] = uint16_t(q);
    for (size_t c = 0; c < kNC; ++c) rt.session().write_dram(c, 0u, dSlot, slot_tab.data(), E * 2u);
    // double-precision weights as the device holds them
    auto decoded = [&](const std::vector<uint8_t> &strips, uint32_t k, uint32_t n, uint32_t wfmt) {
        std::vector<float> m(size_t(n) * 16u * k);
        for (uint32_t s2 = 0; s2 < n; ++s2) decode_strip(strips.data() + size_t(s2) * raw_strip_bytes(wfmt, k), k, wfmt, m.data() + size_t(s2) * 16u * k);
        return m;
    };
    bool all_ok = true;
    for (uint32_t cs = 0; cs < 2u; ++cs) {
        std::vector<uint16_t> x(kD);
        for (uint16_t &v : x) v = q38_f32_to_bf16(rng.next_f32() * 3.0f);
        std::vector<float> bias(E);
        for (float &v : bias) v = rng.next_f32() * 0.2f;
        for (uint32_t q = 0; q < NR; ++q) bias[resident[q]] += 50.0f;
        if (cs == 1u) bias[7] += 100.0f;                                 // a non-resident expert always picked: the lane's work
        const float lim = 2.0f, lim_sh = 3.0f;                            // low enough that the clamps bind sometimes
        std::vector<uint32_t> misc(1024u, 0u);
        const uint32_t desc[11] = {dR, sbR, dShGu, sbShGu, dShDn, sbShDn, dGu, sbGu, dDn, sbDn, dSlot};
        std::memcpy(misc.data(), desc, sizeof(desc));
        std::memcpy(misc.data() + 11, &lim, 4u);
        std::memcpy(misc.data() + 12, &lim_sh, 4u);
        std::memcpy(misc.data() + TT_DS41_MOE_MISC_BIAS, bias.data(), E * 4u);
        for (size_t c = 0; c < kNC; ++c) {
            rt.session().write_dram(c, 0u, dMisc, misc.data(), 4096u);
            rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, x.data(), kD * 2u);
        }
        BmCmd cmd{};
        cmd.op = TT_DS41_OP_MOE_TEST;
        cmd.rows = 1u;
        cmd.arg0 = dMisc;
        std::vector<BmStatus> sts;
        rt.run_cmd(cmd, sts, 60.0);

        // the proxy
        std::vector<float> logits(E), sh(2u * IC * kNC);
        proxy_mv(sR, 0u, kD, 24u, TT_Q38_WFMT_BF16, x.data(), logits.data());
        uint32_t ids[TT_DS41_TOP_K];
        float wts[TT_DS41_TOP_K];
        ds41_route(logits.data(), bias.data(), ids, wts);
        std::vector<uint16_t> h(size_t(TT_DS41_MOE_GROUPS) * I);
        uint32_t n_miss = 0;
        for (uint32_t c = 0; c < kNC; ++c) {
            std::vector<float> shc(72u * 16u);
            proxy_mv(sShGu[c], 0u, kD, 72u, TT_Q38_WFMT_BFP8, x.data(), shc.data());
            for (uint32_t pi = 0; pi < TT_DS41_MOE_GROUPS; ++pi) {
                const bool shared = pi == TT_DS41_TOP_K;
                const uint32_t slot = shared ? 0u : slot_tab[ids[pi]];
                const bool miss = !shared && (slot & TT_DS41_SLOT_MISS);
                std::vector<float> g(72u * 16u);
                if (shared) g = shc; else if (!miss) proxy_mv(sGu[size_t(c) * NR + slot], 0u, kD, 72u, TT_Q38_WFMT_BFP4, x.data(), g.data());
                for (uint32_t i = 0; i < IC; ++i) {
                    float v = 0.0f;
                    if (!miss) {
                        v = ds41_swiglu(g[i], g[IC + i], shared ? lim_sh : lim);
                        if (!shared) v = v * wts[pi];
                    }
                    h[size_t(pi) * I + c * IC + i] = q38_f32_to_bf16(v);
                }
            }
        }
        for (uint32_t pi = 0; pi < TT_DS41_TOP_K; ++pi) n_miss += (slot_tab[ids[pi]] & TT_DS41_SLOT_MISS) ? 1u : 0u;
        std::vector<float> want_y(kD);
        for (uint32_t c = 0; c < kNC; ++c) {
            for (uint32_t s2 = 0; s2 < 80u; ++s2) {
                float acc[16] = {};
                for (uint32_t pi = 0; pi < TT_DS41_MOE_GROUPS; ++pi) {
                    const bool shared = pi == TT_DS41_TOP_K;
                    const uint32_t slot = shared ? 0u : slot_tab[ids[pi]];
                    if (!shared && (slot & TT_DS41_SLOT_MISS)) continue;
                    float o[16];
                    if (shared) proxy_mv(sShDn[c], s2, I, 1u, TT_Q38_WFMT_BFP8, h.data() + size_t(pi) * I, o);
                    else proxy_mv(sDn[size_t(c) * NR + slot], s2, I, 1u, TT_Q38_WFMT_BFP4, h.data() + size_t(pi) * I, o);
                    for (uint32_t l = 0; l < 16u; ++l) acc[l] = acc[l] + o[l];
                }
                for (uint32_t l = 0; l < 16u; ++l) want_y[c * TT_DS41_DIM_CHIP + s2 * 16u + l] = acc[l];
            }
        }
        // the meaning: ds_ref's route and MoE in double on the decoded device weights (picks compared as sets)
        std::vector<double> xd(kD);
        for (uint32_t i = 0; i < kD; ++i) xd[i] = q38_bf16_to_f32(x[i]);
        std::vector<std::pair<double, uint32_t>> sd(E);
        std::vector<double> sc(E);
        for (uint32_t e = 0; e < E; ++e) {
            double a = 0.0;
            for (uint32_t i = 0; i < kD; ++i) a += double(wr[size_t(e) * kD + i]) * xd[i];
            sc[e] = std::sqrt(std::log1p(std::exp(a)));
            sd[e] = {-(sc[e] + double(bias[e])), e};
        }
        std::sort(sd.begin(), sd.end());
        std::vector<uint32_t> pd(TT_DS41_TOP_K);
        double ssum = 0.0;
        for (uint32_t j = 0; j < TT_DS41_TOP_K; ++j) { pd[j] = sd[j].second; ssum += sc[pd[j]]; }
        std::sort(pd.begin(), pd.end());
        bool picks_same = true;
        for (uint32_t j = 0; j < TT_DS41_TOP_K; ++j) picks_same = picks_same && pd[j] == ids[j];
        std::vector<double> yd(kD, 0.0);
        auto expert_d = [&](const std::vector<float> &g1, const std::vector<float> &g3, const std::vector<float> &g2, double wgt, float lm) {
            std::vector<double> hh(I);
            for (uint32_t i = 0; i < I; ++i) {
                double gg = 0.0, uu = 0.0;
                for (uint32_t k2 = 0; k2 < kD; ++k2) { gg += double(g1[size_t(i) * kD + k2]) * xd[k2]; uu += double(g3[size_t(i) * kD + k2]) * xd[k2]; }
                uu = std::min(std::max(uu, -double(lm)), double(lm));
                gg = std::min(gg, double(lm));
                hh[i] = gg / (1.0 + std::exp(-gg)) * uu * wgt;
            }
            for (uint32_t r = 0; r < kD; ++r) {
                double a = 0.0;
                for (uint32_t i = 0; i < I; ++i) a += double(g2[size_t(r) * I + i]) * hh[i];
                yd[r] += a;
            }
        };
        auto full = [&](const std::vector<std::vector<uint8_t>> *per_chip_gu, const std::vector<uint8_t> *gu, const std::vector<uint8_t> *dn,
                        uint32_t wfmt, uint32_t q, bool is_shared) {
            std::vector<float> g1(size_t(I) * kD), g3(size_t(I) * kD), g2(size_t(kD) * I);
            for (uint32_t c = 0; c < kNC; ++c) {
                const auto &gs = is_shared ? gu[c] : (*per_chip_gu)[size_t(c) * NR + q];
                const auto dm = decoded(gs, kD, 72u, wfmt);
                std::copy(dm.begin(), dm.begin() + long(IC) * kD, g1.begin() + long(c) * IC * kD);
                std::copy(dm.begin() + long(IC) * kD, dm.end(), g3.begin() + long(c) * IC * kD);
                const auto dd = decoded(is_shared ? dn[c] : sDn[size_t(c) * NR + q], I, 80u, wfmt);
                std::copy(dd.begin(), dd.end(), g2.begin() + long(c) * TT_DS41_DIM_CHIP * I);
            }
            return std::make_tuple(g1, g3, g2);
        };
        for (uint32_t j = 0; j < TT_DS41_TOP_K; ++j) {
            const uint32_t e = pd[j];
            if (slot_tab[e] & TT_DS41_SLOT_MISS) continue;                    // the lane's (D3-4)
            auto [g1, g3, g2] = full(&sGu, nullptr, nullptr, TT_Q38_WFMT_BFP4, slot_tab[e], false);
            expert_d(g1, g3, g2, sc[e] / (ssum + 1e-20) * 1.5, lim);
        }
        {
            auto [g1, g3, g2] = full(nullptr, sShGu, sShDn, TT_Q38_WFMT_BFP8, 0u, true);
            expert_d(g1, g3, g2, 1.0, lim_sh);
        }
        uint32_t d_y = 0, d_pick = 0, max_cyc = 0;
        double err_y = 0.0;
        for (size_t c = 0; c < kNC; ++c) {
            std::vector<float> y(kD);
            uint32_t pk[32];
            rt.session().read_root_l1(c, TT_BM_L1_SUB_BUF_ADDR, y.data(), kD * 4u);
            rt.session().read_root_l1(c, TT_DS41_L1_MOE_PICKS_ADDR, pk, 128u);
            for (uint32_t j = 0; j < TT_DS41_TOP_K; ++j) {
                d_pick += pk[j] != ids[j];
                d_pick += std::bit_cast<uint32_t>(std::bit_cast<float>(pk[12u + j])) != std::bit_cast<uint32_t>(wts[j]);
            }
            d_pick += pk[18] != n_miss;
            for (uint32_t i = 0; i < kD; ++i) d_y += std::bit_cast<uint32_t>(y[i]) != std::bit_cast<uint32_t>(want_y[i]);
            err_y = std::max(err_y, rel_l2(yd, y));
            max_cyc = std::max(max_cyc, sts[c].total_cycles);
        }
        const bool ok = d_y == 0u && d_pick == 0u && picks_same && err_y < 2e-2;
        all_ok = all_ok && ok;
        std::printf("  [ds41-moe case %u: %u resident picks, %u miss] %s  bit_diffs picks %u y %u (4 chips)  vs ds_ref (double, device weights): "
                    "picks %s y %.2e  lat=%.1f us\n", cs, TT_DS41_TOP_K - n_miss, n_miss, ok ? "PASS" : "FAIL", d_pick, d_y,
                    picks_same ? "same" : "DIFFER", err_y, double(max_cyc) / 1350.0);
    }
    return all_ok;
}

// The owners' state block for the tail tests: [h 4 x 5120 F32][pre 4 F32] on channel 0.
uint32_t upload_state_block(q38bm_rt::Qwen38BmRuntime &rt, const std::vector<float> &h, const float *pre) {
    const uint32_t d = rt.alloc_dram_all_ch(TT_DS41_HC * kD * 4u + 64u);
    std::vector<float> blk(size_t(TT_DS41_HC) * kD + 16u, 0.0f);
    std::memcpy(blk.data(), h.data(), h.size() * 4u);
    std::memcpy(blk.data() + size_t(TT_DS41_HC) * kD, pre, 16u);
    for (size_t c = 0; c < rt.num_chips(); ++c) rt.session().write_dram(c, 0u, d, blk.data(), blk.size() * 4u);
    return d;
}

bool check_engram(q38bm_rt::Qwen38BmRuntime &rt) {
    constexpr uint32_t KIN = TT_DS41_ENGRAM_IN, KOUT = TT_DS41_ENGRAM_OUT, NS = KOUT / kNC / 16u;   // 6144, 25600, 400
    Lcg rng;
    std::vector<float> wkv(size_t(KOUT) * KIN), qk(size_t(TT_DS41_HC) * kD), h(size_t(TT_DS41_HC) * kD);
    for (float &v : wkv) v = rng.next_f32() * 2.0f / std::sqrt(float(KIN));
    for (float &v : qk) v = rng.next_f32() * 4.0f;
    for (float &v : h) v = rng.next_f32() * 2.0f;
    const float pre[4] = {1.0f, 0.0f, 0.0f, 0.0f}, eps = 1e-20f;
    const uint32_t sb = q38bm_rt::align64(KIN * 17u);
    const uint32_t dW = rt.alloc_dram_all_ch(((NS + 7u) / 8u) * sb), dQk = rt.alloc_dram_all_ch(TT_DS41_HC * kD * 4u),
                   dMisc = rt.alloc_dram_all_ch(64u);
    std::vector<uint8_t> sW[kNC];
    for (uint32_t c = 0; c < kNC; ++c) {
        sW[c] = pack_rows(wkv, KIN, c * NS * 16u, NS, TT_Q38_WFMT_BFP8);
        upload_strips(rt, c, dW, sW[c], NS, KIN * 17u, sb);
    }
    for (size_t c = 0; c < kNC; ++c) rt.session().write_dram(c, 0u, dQk, qk.data(), qk.size() * 4u);
    const uint32_t dState = upload_state_block(rt, h, pre);
    const uint32_t desc[7] = {dW, sb, dQk, 0u, 0u, 0u, 0u};
    std::vector<uint32_t> misc(16u, 0u);
    std::memcpy(misc.data(), desc, sizeof(desc));
    std::memcpy(misc.data() + 6, &eps, 4u);
    std::vector<uint16_t> e(KIN);
    for (uint16_t &v : e) v = q38_f32_to_bf16(rng.next_f32() * 2.0f);
    for (size_t c = 0; c < kNC; ++c) {
        rt.session().write_dram(c, 0u, dMisc, misc.data(), 64u);
        rt.session().write_root_l1(c, TT_BM_L1_X_ACT_ADDR, e.data(), KIN * 2u);
    }
    BmCmd cmd{};
    cmd.op = TT_DS41_OP_TAIL_TEST;
    cmd.rows = 1u;
    cmd.arg0 = dMisc;
    cmd.arg1 = 0u;
    cmd.arg2 = dState;
    std::vector<BmStatus> sts;
    rt.run_cmd(cmd, sts, 60.0);
    // the proxy
    std::vector<float> kv(KOUT);
    for (uint32_t c = 0; c < kNC; ++c) proxy_mv(sW[c], 0u, KIN, NS, TT_Q38_WFMT_BFP8, e.data(), kv.data() + size_t(c) * NS * 16u);
    constexpr uint32_t NO = TT_DS41_MHC_OWNERS, ND = TT_DS41_MHC_DIMS;
    std::vector<float> parts(size_t(NO) * TT_DS41_MHC_PART_FLOATS), hown(size_t(NO) * TT_DS41_HC * ND), want_h(h.size());
    for (uint32_t o = 0; o < NO; ++o) {
        std::vector<float> key(TT_DS41_HC * ND), q(TT_DS41_HC * ND);
        for (uint32_t j = 0; j < TT_DS41_HC; ++j)
            for (uint32_t d = 0; d < ND; ++d) {
                hown[(size_t(o) * TT_DS41_HC + j) * ND + d] = h[size_t(j) * kD + o * ND + d];
                key[j * ND + d] = kv[size_t(j) * kD + o * ND + d];
                q[j * ND + d] = qk[size_t(j) * kD + o * ND + d];
            }
        ds41_engram_owner_partials(hown.data() + size_t(o) * TT_DS41_HC * ND, key.data(), q.data(), parts.data() + size_t(o) * TT_DS41_MHC_PART_FLOATS);
    }
    float gate[4];
    ds41_engram_gates(parts.data(), NO, eps, gate);
    for (uint32_t o = 0; o < NO; ++o) {
        ds41_engram_owner_add(hown.data() + size_t(o) * TT_DS41_HC * ND, kv.data() + size_t(TT_DS41_HC) * kD + o * ND, gate);
        for (uint32_t j = 0; j < TT_DS41_HC; ++j)
            for (uint32_t d = 0; d < ND; ++d) want_h[size_t(j) * kD + o * ND + d] = hown[(size_t(o) * TT_DS41_HC + j) * ND + d];
    }
    // the meaning: ds_ref.engram_gate in double on the decoded wkv
    std::vector<double> kvd(KOUT);
    for (uint32_t c = 0; c < kNC; ++c) {
        std::vector<float> m(size_t(16u) * KIN);
        for (uint32_t s2 = 0; s2 < NS; ++s2) {
            decode_strip(sW[c].data() + size_t(s2) * KIN * 17u, KIN, TT_Q38_WFMT_BFP8, m.data());
            for (uint32_t r = 0; r < 16u; ++r) {
                double a = 0.0;
                for (uint32_t i = 0; i < KIN; ++i) a += double(m[size_t(r) * KIN + i]) * q38_bf16_to_f32(e[i]);
                kvd[size_t(c) * NS * 16u + s2 * 16u + r] = a;
            }
        }
    }
    double gd[4], err_g = 0.0;
    for (uint32_t j = 0; j < 4u; ++j) {
        double sh = 0, sk = 0, dt = 0;
        for (uint32_t d = 0; d < kD; ++d) {
            const double hv = h[size_t(j) * kD + d], kvv = kvd[size_t(j) * kD + d];
            sh += hv * hv; sk += kvv * kvv; dt += hv * qk[size_t(j) * kD + d] * kvv;
        }
        const double dot = dt / std::sqrt(sh / kD + eps) / std::sqrt(sk / kD + eps) / std::sqrt(double(kD));
        gd[j] = 1.0 / (1.0 + std::exp(-std::copysign(std::sqrt(std::max(std::fabs(dot), 1e-6)), dot)));
        err_g = std::max(err_g, std::fabs(gate[j] - gd[j]) / gd[j]);
    }
    double num = 0.0, den = 0.0;
    for (uint32_t j = 0; j < 4u; ++j)
        for (uint32_t d = 0; d < kD; ++d) {
            const double add = gd[j] * kvd[size_t(TT_DS41_HC) * kD + d];
            const double w = h[size_t(j) * kD + d] + add;
            num += (want_h[size_t(j) * kD + d] - w) * (want_h[size_t(j) * kD + d] - w);
            den += add * add;
        }
    const double err_add = std::sqrt(num / den);
    uint32_t d_h = 0, d_g = 0, max_cyc = 0;
    for (size_t c = 0; c < kNC; ++c) {
        std::vector<float> got(h.size());
        float gg[4];
        rt.session().read_root_l1(c, TT_BM_L1_SUB_BUF_ADDR + 0x20000u, got.data(), got.size() * 4u);
        rt.session().read_root_l1(c, TT_DS41_L1_MHC_PSRC_ADDR, gg, 16u);
        for (size_t i = 0; i < got.size(); ++i) d_h += std::bit_cast<uint32_t>(got[i]) != std::bit_cast<uint32_t>(want_h[i]);
        for (uint32_t j = 0; j < 4u; ++j) d_g += std::bit_cast<uint32_t>(gg[j]) != std::bit_cast<uint32_t>(gate[j]);
        max_cyc = std::max(max_cyc, sts[c].total_cycles);
    }
    const bool ok = d_h == 0u && d_g == 0u && err_g < 1e-2 && err_add < 2e-2;   // the FPU's HiFi2 matvec is ~1e-3 from double
    std::printf("  [ds41-engram] %s  bit_diffs state %u gates %u (4 chips)  vs ds_ref (double, decoded wkv): gates %.2e added %.2e  "
                "lat=%.1f us\n", ok ? "PASS" : "FAIL", d_h, d_g, err_g, err_add, double(max_cyc) / 1350.0);
    return ok;
}

bool check_head(q38bm_rt::Qwen38BmRuntime &rt) {
    constexpr uint32_t V = TT_DS41_VOCAB, VC = TT_DS41_VOCAB_CHIP, NS = VC / 16u;
    Lcg rng;
    std::vector<float> head(size_t(V) * kD), onorm(kD), h(size_t(TT_DS41_HC) * kD);
    for (float &v : head) v = rng.next_f32() * 2.0f / std::sqrt(float(kD));
    for (float &v : onorm) v = 1.0f + rng.next_f32();
    for (float &v : h) v = rng.next_f32() * 3.0f;
    const float pre[4] = {0.4f, 0.3f, 0.2f, 0.6f}, eps = 1e-20f;
    const uint32_t sb = q38bm_rt::align64(kD * 17u);
    const uint32_t dH = rt.alloc_dram_all_ch(((NS + 7u) / 8u) * sb), dN = rt.alloc_dram_all_ch(kD * 4u), dMisc = rt.alloc_dram_all_ch(64u);
    std::vector<uint8_t> sH[kNC];
    for (uint32_t c = 0; c < kNC; ++c) {
        sH[c] = pack_rows(head, kD, c * VC, NS, TT_Q38_WFMT_BFP8);
        upload_strips(rt, c, dH, sH[c], NS, kD * 17u, sb);
    }
    for (size_t c = 0; c < kNC; ++c) rt.session().write_dram(c, 0u, dN, onorm.data(), kD * 4u);
    const uint32_t dState = upload_state_block(rt, h, pre);
    const uint32_t desc[6] = {0u, 0u, 0u, dH, sb, dN};
    std::vector<uint32_t> misc(16u, 0u);
    std::memcpy(misc.data(), desc, sizeof(desc));
    std::memcpy(misc.data() + 6, &eps, 4u);
    for (size_t c = 0; c < kNC; ++c) rt.session().write_dram(c, 0u, dMisc, misc.data(), 64u);
    BmCmd cmd{};
    cmd.op = TT_DS41_OP_TAIL_TEST;
    cmd.rows = 1u;
    cmd.arg0 = dMisc;
    cmd.arg1 = 1u;
    cmd.arg2 = dState;
    std::vector<BmStatus> sts;
    rt.run_cmd(cmd, sts, 60.0);
    // the proxy
    constexpr uint32_t NO = TT_DS41_MHC_OWNERS, ND = TT_DS41_MHC_DIMS;
    std::vector<float> parts(size_t(NO) * TT_DS41_MHC_PART_FLOATS), xs(size_t(NO) * ND);
    for (uint32_t o = 0; o < NO; ++o) {
        std::vector<float> hown(TT_DS41_HC * ND);
        for (uint32_t j = 0; j < TT_DS41_HC; ++j)
            for (uint32_t d = 0; d < ND; ++d) hown[j * ND + d] = h[size_t(j) * kD + o * ND + d];
        ds41_collapse_owner(hown.data(), pre, xs.data() + size_t(o) * ND, parts.data() + size_t(o) * TT_DS41_MHC_PART_FLOATS);
    }
    const float r = ds41_collapse_scale(parts.data(), NO, eps);
    std::vector<uint16_t> xn(kD);
    for (uint32_t o = 0; o < NO; ++o) ds41_mhc_owner_norm(xs.data() + size_t(o) * ND, r, onorm.data() + o * ND, xn.data() + o * ND);
    std::vector<float> logits(V);
    for (uint32_t c = 0; c < kNC; ++c) proxy_mv(sH[c], 0u, kD, NS, TT_Q38_WFMT_BFP8, xn.data(), logits.data() + size_t(c) * VC);
    float want_best = 0.0f;
    const uint32_t want_tok = ds41_argmax(logits.data(), V, want_best);
    // the meaning: final norm and head in double on the decoded head
    std::vector<double> xd(kD);
    double ss = 0.0;
    for (uint32_t d = 0; d < kD; ++d) {
        double a = 0.0;
        for (uint32_t j = 0; j < 4u; ++j) a += double(pre[j]) * h[size_t(j) * kD + d];
        xd[d] = a;
        ss += a * a;
    }
    const double rd = 1.0 / std::sqrt(ss / kD + eps);
    for (uint32_t d = 0; d < kD; ++d) xd[d] = xd[d] * rd * onorm[d];
    std::vector<double> ld(V);
    std::vector<float> m(size_t(16u) * kD);
    for (uint32_t c = 0; c < kNC; ++c)
        for (uint32_t s2 = 0; s2 < NS; ++s2) {
            decode_strip(sH[c].data() + size_t(s2) * kD * 17u, kD, TT_Q38_WFMT_BFP8, m.data());
            for (uint32_t rr = 0; rr < 16u; ++rr) {
                double a = 0.0;
                for (uint32_t i = 0; i < kD; ++i) a += double(m[size_t(rr) * kD + i]) * xd[i];
                ld[size_t(c) * VC + s2 * 16u + rr] = a;
            }
        }
    const uint32_t tok_d = uint32_t(std::max_element(ld.begin(), ld.end()) - ld.begin());
    uint32_t d_l = 0, d_tok = 0, max_cyc = 0;
    double err_l = 0.0;
    for (size_t c = 0; c < kNC; ++c) {
        std::vector<float> got(VC);
        rt.session().read_root_l1(c, TT_DS41_L1_HEAD_LOGITS_ADDR, got.data(), VC * 4u);
        for (uint32_t i = 0; i < VC; ++i) d_l += std::bit_cast<uint32_t>(got[i]) != std::bit_cast<uint32_t>(logits[size_t(c) * VC + i]);
        std::vector<double> wd(ld.begin() + long(c) * VC, ld.begin() + long(c + 1u) * VC);
        err_l = std::max(err_l, rel_l2(wd, got));
        d_tok += uint32_t(sts[c].top1_tok[0]) != want_tok;
        d_tok += std::bit_cast<uint32_t>(sts[c].top1_logit[0]) != std::bit_cast<uint32_t>(want_best);
        max_cyc = std::max(max_cyc, sts[c].total_cycles);
    }
    const bool ok = d_l == 0u && d_tok == 0u && err_l < 1e-2 && tok_d == want_tok;
    std::printf("  [ds41-head] %s  token %u (double: %u)  bit_diffs logits %u token %u (4 chips)  vs ds_ref (double, decoded head): "
                "logits %.2e  lat=%.1f us\n", ok ? "PASS" : "FAIL", want_tok, tok_d, d_l, d_tok, err_l, double(max_cyc) / 1350.0);
    return ok;
}

// Phase S2-0b: 32-lane Blackhole SFPU unpack microbenchmark (2-bit, 3-bit, base-6 3-in-8b IQ2_*, base-3 5-in-8b IQ1_M) -> BF16 strip + FPU!
bool check_sfpuiq(q38bm_rt::Qwen38BmRuntime &rt) {
    const size_t nc = rt.num_chips();
    constexpr uint32_t kRows = 5u, kMaxK = 5120u;
    Lcg rng;
    std::vector<uint16_t> x_rm(kRows * kMaxK);
    for (size_t i = 0; i < x_rm.size(); ++i) x_rm[i] = q38_f32_to_bf16(rng.next_f32());
    std::vector<uint16_t> x_tiled((kMaxK / 16u) * 8u * 16u, 0u);
    for (uint32_t kt = 0u; kt < kMaxK / 16u; ++kt)
        for (uint32_t r = 0u; r < kRows; ++r)
            for (uint32_t d = 0u; d < 16u; ++d)
                x_tiled[(kt * 8u + r) * 16u + d] = x_rm[r * kMaxK + kt * 16u + d];
    const uint32_t x_dram = rt.alloc_dram_ch0(uint32_t(x_tiled.size() * 2u));
    for (size_t c = 0; c < nc; ++c) rt.session().write_dram(c, 0u, x_dram, x_tiled.data(), x_tiled.size() * 2u);

    struct Case { const char *name; uint32_t mode, cols, n_strips; };
    const Case cases[] = {
        {"SFPU 2-bit  K=5120 (gu 20e)", 0u, 5120u, 1440u},
        {"SFPU base-3 K=5120 (gu 20e)", 3u, 5120u, 1440u},
        {"SFPU base-6 K=5120 (gu 20e)", 2u, 5120u, 1440u},
        {"SFPU 3-bit  K=5120 (gu 20e)", 1u, 5120u, 1440u},
        {"SFPU 2-bit  K=2304 (dn 20e)", 0u, 2304u, 1600u},
        {"SFPU base-3 K=2304 (dn 20e)", 3u, 2304u, 1600u},
        {"SFPU base-6 K=2304 (dn 20e)", 2u, 2304u, 1600u},
    };
    bool ok = true;
    for (const auto &tc : cases) {
        const uint32_t n_tiles = tc.cols / 16u;
        const uint32_t k_vecs = (tc.mode == 0u) ? 16u : (tc.mode == 1u ? 8u : (tc.mode == 2u ? 12u : 20u));
        const uint32_t n_half_vecs = n_tiles * 4u;
        const uint32_t n_chunks = (n_half_vecs + k_vecs - 1u) / k_vecs;
        const uint32_t strip_in_bytes = n_chunks * 768u;
        const uint32_t out_bf16_bytes = n_tiles * 512u;
        const uint32_t per_ch = (tc.n_strips + 7u) / 8u;

        // Build strip0 compressed input (3 blocks = 768 B per chunk: codes[64], scale[64], offset[64]) + exact BF16 output
        std::vector<uint8_t> strip0(strip_in_bytes, 0u);
        std::vector<uint16_t> want_bf16(out_bf16_bytes / 2u, 0u);
        uint32_t hv_done = 0u;
        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            const uint32_t rem = n_half_vecs - hv_done;
            const uint32_t nv = (rem < k_vecs) ? rem : k_vecs;
            auto *codes = reinterpret_cast<uint32_t *>(strip0.data() + size_t(ch) * 768u);
            auto *scale = reinterpret_cast<float *>(strip0.data() + size_t(ch) * 768u + 256u);
            auto *off   = reinterpret_cast<float *>(strip0.data() + size_t(ch) * 768u + 512u);
            for (uint32_t idx = 0u; idx < 64u; ++idx) {
                scale[idx] = 0.05f + 0.01f * float(idx & 7u);
                off[idx] = -0.15f + 0.005f * float(idx & 3u);
                uint32_t cw = 0u;
                uint32_t digits[20] = {};
                if (tc.mode == 0u) {
                    for (uint32_t v = 0u; v < 16u; ++v) { digits[v] = rng.next_u32() % 3u; cw |= (digits[v] << (v * 2u)); }
                } else if (tc.mode == 1u) {
                    for (uint32_t v = 0u; v < 8u; ++v) { digits[v] = rng.next_u32() % 6u; cw |= (digits[v] << (v * 3u)); }
                } else if (tc.mode == 2u) {
                    for (uint32_t by = 0u; by < 4u; ++by) {
                        uint32_t d0 = rng.next_u32() % 6u, d1 = rng.next_u32() % 6u, d2 = rng.next_u32() % 6u;
                        digits[by * 3u + 0u] = d0; digits[by * 3u + 1u] = d1; digits[by * 3u + 2u] = d2;
                        cw |= ((d0 + 6u * (d1 + 6u * d2)) << (by * 8u));
                    }
                } else {
                    for (uint32_t by = 0u; by < 4u; ++by) {
                        uint32_t bv = 0u, mul = 1u;
                        for (uint32_t dg = 0u; dg < 5u; ++dg) {
                            uint32_t dd = rng.next_u32() % 3u;
                            digits[by * 5u + dg] = dd;
                            bv += dd * mul; mul *= 3u;
                        }
                        cw |= (bv << (by * 8u));
                    }
                }
                codes[idx] = cw;
                for (uint32_t v = 0u; v < nv; ++v) {
                    const float val = float(digits[v]) * scale[idx] + off[idx];
                    want_bf16[size_t(hv_done + v) * 64u + idx] = q38_f32_to_bf16(val);
                }
            }
            hv_done += nv;
        }
        std::vector<uint8_t> ch_buf(size_t(per_ch) * strip_in_bytes);
        for (uint32_t i = 0u; i < per_ch; ++i) std::memcpy(ch_buf.data() + size_t(i) * strip_in_bytes, strip0.data(), strip_in_bytes);
        const uint32_t dram = rt.alloc_dram_all_ch(per_ch * strip_in_bytes);
        for (size_t c = 0; c < nc; ++c)
            for (uint32_t ch = 0u; ch < 8u; ++ch)
                rt.session().write_dram(c, ch, dram, ch_buf.data(), ch_buf.size());

        double us[2] = {};
        uint32_t max_ulp = 0u, mismatch = 0u;
        for (uint32_t fm = 0u; fm < 2u; ++fm) {
            BmCmd cmd{};
            cmd.op = TT_DS41_OP_SFPU_IQ_TEST;
            cmd.rows = kRows;
            cmd.arg0 = dram;
            cmd.arg1 = tc.mode;
            cmd.arg2 = tc.cols;
            cmd.arg3 = tc.n_strips;
            cmd.arg4 = fm;
            cmd.layer_end = x_dram;
            std::vector<BmStatus> sts;
            rt.run_cmd(cmd, sts);
            uint32_t mc = 0u;
            for (const auto &s : sts) mc = std::max(mc, s.total_cycles);
            us[fm] = double(mc) / 1350.0;
            if (fm == 0u) {
                std::vector<uint16_t> got_bf16(out_bf16_bytes / 2u);
                rt.session().read_root_l1(0u, TT_BM_L1_SUB_BUF_ADDR, got_bf16.data(), out_bf16_bytes);
                uint32_t printed = 0u;
                for (size_t i = 0; i < got_bf16.size(); ++i) {
                    const float a = q38_bf16_to_f32(got_bf16[i]), b = q38_bf16_to_f32(want_bf16[i]);
                    if (std::fabs(a - b) > 1e-2f) {
                        if (printed < 12u) {
                            std::printf("    mis[%zu blk=%zu idx=%zu] got=%04x(%.4f) want=%04x(%.4f)\n",
                                        i, i / 64u, i % 64u, got_bf16[i], a, want_bf16[i], b);
                            ++printed;
                        }
                        ++mismatch;
                    }
                    if (std::fabs(a) > 1e-5f || std::fabs(b) > 1e-5f) {
                        const uint32_t d = (got_bf16[i] > want_bf16[i]) ? (got_bf16[i] - want_bf16[i]) : (want_bf16[i] - got_bf16[i]);
                        if (d > max_ulp) max_ulp = d;
                    }
                }
                if (mismatch > 0u) {
                    std::printf("    first 8 got vs want: ");
                    for (uint32_t j = 0u; j < 8u; ++j)
                        std::printf("(%04x/%04x %.3f/%.3f) ", got_bf16[j], want_bf16[j], q38_bf16_to_f32(got_bf16[j]), q38_bf16_to_f32(want_bf16[j]));
                    std::printf("\n");
                }
            }
        }
        const bool pass = (mismatch == 0u && max_ulp <= 1u);
        ok &= pass;
        std::printf("  [ds41-sfpuiq %-27s] %s  mismatch=%u max_ulp=%u  unpack=%.1fus (40L=%.1fms)  unpack+BF16FPU(T5)=%.1fus (40L=%.1fms)\n",
                    tc.name, pass ? "PASS" : "FAIL", mismatch, max_ulp, us[0], us[0] * 40.0 / 1000.0, us[1], us[1] * 40.0 / 1000.0);
    }
    return ok;
}

// Phase S2-1: Real DeepSeek-V4.1-Flash-1214 GGUF IQ1_M / IQ2_XXS / IQ2_XS -> SFPU-IQ (2.10 / 2.93 / 3.17 bpw)
// end-to-end silicon accuracy (cos vs exact GGUF FP32 weights + T=5 FPU matmul rel_L2) & 40-layer throughput gate!
bool check_sfpu_real(q38bm_rt::Qwen38BmRuntime &rt) {
    const size_t nc = rt.num_chips();
    std::vector<uint8_t> raw_tab(23680u, 0u);
    ds41_iq_tables_blob(raw_tab.data());
    const Ds41IqTables raw_t{
        reinterpret_cast<const uint32_t *>(raw_tab.data()),
        reinterpret_cast<const uint32_t *>(raw_tab.data() + 2048u),
        reinterpret_cast<const uint32_t *>(raw_tab.data() + 6144u),
        raw_tab.data() + 23552u,
        reinterpret_cast<const uint32_t *>(raw_tab.data() + 22528u),
    };
    constexpr uint32_t kRows = 5u, kMaxK = 5120u;
    Lcg rng;
    std::vector<uint16_t> x_rm(kRows * kMaxK);
    for (size_t i = 0; i < x_rm.size(); ++i) x_rm[i] = q38_f32_to_bf16(rng.next_f32());
    std::vector<uint16_t> x_tiled((kMaxK / 16u) * 8u * 16u, 0u);
    for (uint32_t kt = 0u; kt < kMaxK / 16u; ++kt)
        for (uint32_t r = 0u; r < kRows; ++r)
            for (uint32_t d = 0u; d < 16u; ++d)
                x_tiled[(kt * 8u + r) * 16u + d] = x_rm[r * kMaxK + kt * 16u + d];
    const uint32_t x_dram = rt.alloc_dram_ch0(uint32_t(x_tiled.size() * 2u));
    for (size_t c = 0; c < nc; ++c) rt.session().write_dram(c, 0u, x_dram, x_tiled.data(), x_tiled.size() * 2u);

    struct Case { const char *name; const char *path; uint32_t fmt, blk_b, cols, n_strips; };
    const char *kDir = "/home/ttuser/experiments/strata/strata-data/ref/ds/iqdec-inputs";
    const Case cases[] = {
        {"IQ1_M   K=5120 (gu 20e)", "blocks-IQ1_M.bin",   TT_DS41_SIQ_IQ1_M,   56u, 5120u, 1440u},
        {"IQ2_XXS K=5120 (gu 20e)", "blocks-IQ2_XXS.bin", TT_DS41_SIQ_IQ2_XXS, 66u, 5120u, 1440u},
        {"IQ2_XS  K=5120 (gu 20e)", "blocks-IQ2_XS.bin",  TT_DS41_SIQ_IQ2_XS,  74u, 5120u, 1440u},
        {"IQ1_M   K=2304 (dn 20e)", "blocks-IQ1_M.bin",   TT_DS41_SIQ_IQ1_M,   56u, 2304u, 1600u},
        {"IQ2_XXS K=2304 (dn 20e)", "blocks-IQ2_XXS.bin", TT_DS41_SIQ_IQ2_XXS, 66u, 2304u, 1600u},
        {"IQ2_XS  K=2304 (dn 20e)", "blocks-IQ2_XS.bin",  TT_DS41_SIQ_IQ2_XS,  74u, 2304u, 1600u},
    };
    bool ok = true;
    for (const auto &tc : cases) {
        const uint32_t n_sb = tc.cols / 256u;
        const uint32_t row_bytes = n_sb * tc.blk_b;
        std::vector<uint8_t> raw_rows(size_t(16u) * row_bytes);
        const std::string fp = std::string(kDir) + "/" + tc.path;
        FILE *f = std::fopen(fp.c_str(), "rb");
        if (!f || std::fread(raw_rows.data(), 1u, raw_rows.size(), f) != raw_rows.size()) {
            if (f) std::fclose(f);
            std::printf("  [ds41-sfpu-real %s] FAIL: could not read %s\n", tc.name, fp.c_str());
            return false;
        }
        std::fclose(f);
        const uint8_t *rptr[16];
        for (uint32_t n = 0u; n < 16u; ++n) rptr[n] = raw_rows.data() + size_t(n) * row_bytes;

        const uint32_t siq_sb = ds41_siq_strip_bytes(tc.fmt, tc.cols);
        std::vector<uint8_t> strip0(siq_sb, 0u);
        ds41siq::pack_strip(tc.fmt, rptr, tc.cols, strip0.data(), raw_t);

        // Exact FP32 reference weights from GGUF blocks + exact double matmul reference (T=5)
        std::vector<float> exact_w(16u * tc.cols);
        for (uint32_t n = 0u; n < 16u; ++n) {
            for (uint32_t sb = 0u; sb < n_sb; ++sb) {
                const uint8_t *bp = rptr[n] + size_t(sb) * tc.blk_b;
                float *yp = exact_w.data() + size_t(n) * tc.cols + size_t(sb) * 256u;
                if (tc.fmt == TT_DS41_SIQ_IQ1_M) ds41_iq1_m_to_f32(bp, yp, raw_t);
                else if (tc.fmt == TT_DS41_SIQ_IQ2_XXS) ds41_iq2_xxs_to_f32(bp, yp, raw_t);
                else ds41_iq2_xs_to_f32(bp, yp, raw_t);
            }
        }
        std::vector<double> ref_y(kRows * 16u, 0.0);
        for (uint32_t r = 0u; r < kRows; ++r)
            for (uint32_t n = 0u; n < 16u; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < tc.cols; ++k)
                    acc += double(q38_bf16_to_f32(x_rm[r * kMaxK + k])) * double(exact_w[size_t(n) * tc.cols + k]);
                ref_y[r * 16u + n] = acc;
            }

        const uint32_t per_ch = (tc.n_strips + 7u) / 8u;
        std::vector<uint8_t> ch_buf(size_t(per_ch) * siq_sb);
        for (uint32_t i = 0u; i < per_ch; ++i) std::memcpy(ch_buf.data() + size_t(i) * siq_sb, strip0.data(), siq_sb);
        const uint32_t dram = rt.alloc_dram_all_ch(per_ch * siq_sb);
        for (size_t c = 0; c < nc; ++c)
            for (uint32_t ch = 0u; ch < 8u; ++ch)
                rt.session().write_dram(c, ch, dram, ch_buf.data(), ch_buf.size());

        const uint32_t out_bf16_bytes = (tc.cols / 16u) * 512u;
        double us[2] = {};
        double cos_w = 0.0, rel_w = 0.0, rel_y = 0.0;
        for (uint32_t fm = 0u; fm < 2u; ++fm) {
            BmCmd cmd{};
            cmd.op = TT_DS41_OP_SFPU_IQ_TEST;
            cmd.rows = kRows;
            cmd.arg0 = dram;
            cmd.arg1 = tc.fmt;
            cmd.arg2 = tc.cols;
            cmd.arg3 = tc.n_strips;
            cmd.arg4 = 2u | fm; // bit 1 = real SFPU-IQ, bit 0 = do_fpu
            cmd.layer_end = x_dram;
            std::vector<BmStatus> sts;
            rt.run_cmd(cmd, sts);
            uint32_t mc = 0u;
            for (const auto &s : sts) mc = std::max(mc, s.total_cycles);
            us[fm] = double(mc) / 1350.0;
            if (fm == 0u) {
                std::vector<uint16_t> got_bf16(out_bf16_bytes / 2u);
                rt.session().read_root_l1(0u, TT_BM_L1_SUB_BUF_ADDR, got_bf16.data(), out_bf16_bytes);
                double dot = 0.0, n0 = 0.0, n1 = 0.0, d2 = 0.0;
                for (uint32_t kt = 0u; kt < tc.cols / 16u; ++kt) {
                    const uint16_t *tile = got_bf16.data() + size_t(kt) * 256u;
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        for (uint32_t n = 0u; n < 16u; ++n) {
                            const double a = double(exact_w[size_t(n) * tc.cols + kt * 16u + i]);
                            const double b = double(q38_bf16_to_f32(tile[i * 16u + n]));
                            dot += a * b; n0 += a * a; n1 += b * b; d2 += (a - b) * (a - b);
                        }
                    }
                }
                cos_w = dot / std::sqrt(std::max(n0 * n1, 1e-30));
                rel_w = std::sqrt(d2 / std::max(n0, 1e-30));
                if (cos_w < 0.999) {
                    uint32_t bad = 0u, first_k = 0xFFFFFFFFu;
                    uint32_t bad_by_mod16[16] = {};
                    for (uint32_t kt = 0u; kt < tc.cols / 16u; ++kt) {
                        const uint16_t *tile = got_bf16.data() + size_t(kt) * 256u;
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            for (uint32_t n = 0u; n < 16u; ++n) {
                                const double a = double(exact_w[size_t(n) * tc.cols + kt * 16u + i]);
                                const double b = double(q38_bf16_to_f32(tile[i * 16u + n]));
                                if (std::fabs(a - b) > 0.005) {
                                    ++bad;
                                    ++bad_by_mod16[(kt * 16u + i) & 15u];
                                    if (first_k == 0xFFFFFFFFu) {
                                        first_k = kt * 16u + i;
                                        std::printf("    FIRST BAD: k=%u (blk=%u sb=%u) n=%u got=%.5f want=%.5f\n",
                                                    first_k, first_k / 4u, first_k / 256u, n, b, a);
                                    }
                                }
                            }
                        }
                    }
                    std::printf("    bad=%u/%u  by k%%16:", bad, 16u * tc.cols);
                    for (uint32_t j = 0u; j < 16u; ++j) std::printf(" %u", bad_by_mod16[j]);
                    std::printf("\n");
                }
            } else {
                std::vector<float> got_y(kRows * 16u);
                rt.session().read_root_l1(0u, TT_BM_L1_SUB_BUF_ADDR + 0x30000u, got_y.data(), kRows * 64u);
                rel_y = rel_l2(ref_y, got_y);
            }
        }
        const double bpw = double(siq_sb) * 8.0 / double(16u * tc.cols);
        const bool pass = (cos_w >= 0.9997) && (rel_y < 0.035);
        ok &= pass;
        std::printf("  [ds41-sfpu-real %-23s] %s  bpw=%.2f (%5uB)  cos_w=%.6f rel_w=%.4f rel_y=%.4f  unpack=%.1fus (40L=%.1fms)  +FPU(T5)=%.1fus (40L=%.1fms)\n",
                    tc.name, pass ? "PASS" : "FAIL", bpw, siq_sb, cos_w, rel_w, rel_y,
                    us[0], us[0] * 40.0 / 1000.0, us[1], us[1] * 40.0 / 1000.0);
    }
    return ok;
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
    if (want("pfmm")) {
        ok &= check_pfmm(rt);
    }
    if (want("pfmhc")) {
        ok &= check_pfmhc(rt);
    }
    if (want("pfkv")) {
        ok &= check_pfkv(rt);
    }
    if (want("pfattn")) {
        ok &= check_pfattn(rt);
    }
    if (want("pfmoe")) {
        ok &= check_pfmoe(rt);
    }
    if (want("pfcold")) {
        ok &= check_pfcold(rt);
    }
    if (want("attn")) {
        ok &= check_attn(rt);
    }
    if (want("moe")) {
        ok &= check_moe(rt);
    }
    if (want("tail")) {
        ok &= check_engram(rt);
        ok &= check_head(rt);
    }
    if (filt == "ilp") {                                                  // D5-0: a measurement, only when asked
        ok &= check_ilp(rt);
    }
    if (filt == "sfpuiq") {                                               // Phase S2-0b: 32-lane SFPU unpack + BF16 FPU bench
        ok &= check_sfpuiq(rt);
    }
    if (filt == "sfpu_real") {                                            // Phase S2-1: real 1214 GGUF IQ1_M/IQ2_XXS/IQ2_XS SFPU-IQ gate
        ok &= check_sfpu_real(rt);
    }
    std::printf("ds41-bm-check (%zu chip, %s): %s\n", num_chips, is_sil ? "silicon" : "sim", ok ? "PASS" : "FAIL");
    return ok;
}
