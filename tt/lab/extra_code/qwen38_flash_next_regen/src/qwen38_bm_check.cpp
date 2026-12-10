// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Step 1 Micro-Gate & Step 2 Component Verification for Track 2 `brisc_qwen38_batch_mtp.cpp`.
#include "qwen38_bm_check.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "qwen38_bm_check_moe.h"
#include "qwen38_bm_fw.h"
#include "qwen38_bm_rt.h"
#include "qwen38_math.h"
#include "qwen38_proxy.h"
#include "requant.h"

namespace q38bm_host {
const uint8_t brisc_qwen38_batch_mtp_program[] = {
#include "brisc_qwen38_batch_mtp_test.inc"
};
const size_t brisc_qwen38_batch_mtp_program_size = sizeof(brisc_qwen38_batch_mtp_program);
} // namespace q38bm_host

namespace {

using q38bm_host::brisc_qwen38_batch_mtp_program;
using q38bm_host::brisc_qwen38_batch_mtp_program_size;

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
    cmd.op = TT_BM_OP_PING;
    std::vector<BmStatus> st;
    rt.run_cmd(cmd, st, 20.0);
    bool ok = true;
    for (size_t c = 0; c < rt.num_chips(); ++c) {
        if (uint32_t(st[c].top1_tok[0]) != rt.num_helpers()) {
            ok = false;
        }
    }
    std::printf("  [bm-ping] %s (%zu chips, %u leads + %u helpers/chip)\n", ok ? "PASS" : "FAIL", rt.num_chips(),
                rt.num_leads(), rt.num_helpers());
    return ok;
}

bool check_eth_ring(q38bm_rt::Qwen38BmRuntime &rt, bool is_silicon) {
    struct EthCase {
        const char *name;
        uint32_t slice_per_chip;
        uint32_t repeats;
        uint32_t verify;
        uint32_t full_round;
    };
    const std::vector<EthCase> cases = is_silicon ? std::vector<EthCase>{{"verify-25KB(1x5)", 6400u, 20u, 1u, 1u},
                                                                         {"verify-40KB(8x1)", 10240u, 20u, 1u, 1u},
                                                                         {"verify-160KB(8x4)", 40960u, 10u, 1u, 1u},
                                                                         {"verify-384KB(heads32)", 98304u, 5u, 1u, 1u},
                                                                         {"eth-only-5KB(1x1)", 1280u, 500u, 0u, 0u},
                                                                         {"eth-only-25KB(1x5)", 6400u, 500u, 0u, 0u},
                                                                         {"eth-only-40KB(8x1)", 10240u, 500u, 0u, 0u},
                                                                         {"eth-only-100KB(4x5)", 25600u, 500u, 0u, 0u},
                                                                         {"eth-only-160KB(8x4)", 40960u, 500u, 0u, 0u},
                                                                         {"full-rnd-40KB(8x1)", 10240u, 200u, 0u, 1u},
                                                                         {"full-rnd-160KB(8x4)", 40960u, 200u, 0u, 1u}}
                                                  : std::vector<EthCase>{{"verify-25KB(1x5)", 6400u, 4u, 1u, 1u},
                                                                         {"verify-40KB(8x1)", 10240u, 4u, 1u, 1u},
                                                                         {"verify-160KB(8x4)", 40960u, 2u, 1u, 1u}};
    bool all_ok = true;
    for (const auto &tc : cases) {
        BmCmd cmd{};
        cmd.op = TT_BM_OP_BENCH_ETH;
        cmd.arg0 = tc.slice_per_chip;
        cmd.arg1 = tc.repeats;
        cmd.arg2 = tc.verify;
        cmd.arg3 = tc.full_round;
        std::vector<BmStatus> st;
        rt.run_cmd(cmd, st, 30.0);
        uint32_t max_cyc = 0u, errs = 0u;
        for (size_t c = 0; c < rt.num_chips(); ++c) {
            max_cyc = std::max(max_cyc, st[c].total_cycles);
            errs += st[c].bench_errors;
        }
        const double us = double(max_cyc) / double(tc.repeats) / 1350.0;
        const bool ok = (errs == 0u);
        if (!ok) {
            all_ok = false;
        }
        std::printf("  [bm-eth %-22s] %s  tot=%6.1fKB  lat=%6.2f us  errs=%u\n", tc.name, ok ? "PASS" : "FAIL",
                    double(tc.slice_per_chip * rt.num_chips()) / 1024.0, us, errs);
    }
    return all_ok;
}

bool check_mvmul_multirow(q38bm_rt::Qwen38BmRuntime &rt, bool is_silicon) {
    struct MatCase {
        const char *name;
        uint32_t rows;
        uint32_t cols;
        uint32_t strips;
        uint32_t wfmt;
    };
    const std::vector<MatCase> cases =
        is_silicon ? std::vector<MatCase>{{"R1-BFP8-LoFi-2560", 1u, 2560u, 16u, TT_Q38_WFMT_BFP8},
                                          {"R4-BFP8-LoFi-2560", 4u, 2560u, 16u, TT_Q38_WFMT_BFP8},
                                          {"R8-BFP4-LoFi-2560", 8u, 2560u, 16u, TT_Q38_WFMT_BFP4},
                                          {"R8-BF16-HiFi2-1280", 8u, 1280u, 16u, TT_Q38_WFMT_BF16},
                                          {"R20-BFP8-LoFi-2560", 20u, 2560u, 16u, TT_Q38_WFMT_BFP8},
                                          {"R32-BFP4-LoFi-2560", 32u, 2560u, 16u, TT_Q38_WFMT_BFP4},
                                          {"R4-BFP4-tail1-144", 4u, 144u, 4u, TT_Q38_WFMT_BFP4},
                                          {"R8-BFP4-tail2-160", 8u, 160u, 4u, TT_Q38_WFMT_BFP4},
                                          {"R20-BFP4-tail3-176", 20u, 176u, 4u, TT_Q38_WFMT_BFP4},
                                          {"R32-BFP8-tail3-176", 32u, 176u, 4u, TT_Q38_WFMT_BFP8},
                                          {"bw-R4-BFP8-3880s", 4u, 2560u, 3880u, TT_Q38_WFMT_BFP8},
                                          {"bw-R8-BFP8-3880s", 8u, 2560u, 3880u, TT_Q38_WFMT_BFP8},
                                          {"bw-R32-BFP8-3880s", 32u, 2560u, 3880u, TT_Q38_WFMT_BFP8},
                                          {"bw-R8-BFP4-1792s", 8u, 2560u, 1792u, TT_Q38_WFMT_BFP4}}
                   : std::vector<MatCase>{{"R1-BFP8-LoFi-2560", 1u, 2560u, 8u, TT_Q38_WFMT_BFP8},
                                          {"R4-BFP8-LoFi-2560", 4u, 2560u, 8u, TT_Q38_WFMT_BFP8},
                                          {"R8-BFP4-LoFi-2560", 8u, 2560u, 8u, TT_Q38_WFMT_BFP4},
                                          {"R20-BFP8-LoFi-2560", 20u, 2560u, 8u, TT_Q38_WFMT_BFP8},
                                          {"R32-BFP4-LoFi-2560", 32u, 2560u, 8u, TT_Q38_WFMT_BFP4},
                                          {"R4-BFP4-tail1-144", 4u, 144u, 4u, TT_Q38_WFMT_BFP4},
                                          {"R8-BFP4-tail2-160", 8u, 160u, 4u, TT_Q38_WFMT_BFP4},
                                          {"R20-BFP4-tail3-176", 20u, 176u, 4u, TT_Q38_WFMT_BFP4},
                                          {"R32-BFP8-tail3-176", 32u, 176u, 4u, TT_Q38_WFMT_BFP8}};
    Lcg rng;
    bool all_ok = true;
    for (const auto &tc : cases) {
        const uint32_t raw_sb = (tc.wfmt == TT_Q38_WFMT_BFP4)   ? (tc.cols * 9u)
                                : (tc.wfmt == TT_Q38_WFMT_BFP8) ? (tc.cols * 17u)
                                                                : (tc.cols * 32u);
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
            // Pack [G][k_tiles][8][16] BF16 with unused rows STRICTLY ZEROED!
            x_dev.assign(size_t(ng) * k_tiles * 128u, 0u);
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
        cmd.op = TT_BM_OP_BENCH_MVMUL;
        cmd.rows = tc.rows;
        cmd.arg0 = dram_addr;
        cmd.arg1 = tc.cols;
        cmd.arg2 = tc.strips;
        cmd.arg3 = tc.wfmt;
        cmd.arg4 = sb;
        std::vector<BmStatus> st;
        rt.run_cmd(cmd, st, 30.0);

        uint32_t max_cyc = 0u;
        for (size_t c = 0; c < rt.num_chips(); ++c) {
            max_cyc = std::max(max_cyc, st[c].total_cycles);
        }
        const double us = double(max_cyc) / 1350.0;
        const double bw = (double(tc.strips) * double(sb)) / (us * 1e3);

        uint32_t bit_diffs = 0u;
        if (do_verify) {
            const uint32_t out_gstride = row1 ? 64u : 512u;
            std::vector<float> got(size_t(tc.strips) * ng * (out_gstride / 4u));
            rt.session().read_root_l1(0u, TT_BM_L1_SUB_BUF_ADDR, got.data(), got.size() * sizeof(float));
            float ref_g[8u * 16u]{};
            for (uint32_t s = 0u; s < tc.strips; ++s) {
                for (uint32_t g = 0u; g < ng; ++g) {
                    const uint32_t ar = std::min(8u, tc.rows - g * 8u);
                    q38proxy::proxy_mvmul_strip(packed_all.data() + size_t(s) * raw_sb, tc.cols, tc.wfmt,
                                                x_rowmajor.data() + size_t(g * 8u) * tc.cols, ar, ref_g, true);
                    const float *gp = got.data() + (size_t(s) * ng + g) * (out_gstride / 4u);
                    for (uint32_t r = 0u; r < ar; ++r) {
                        for (uint32_t l = 0u; l < 16u; ++l) {
                            if (std::bit_cast<uint32_t>(gp[r * 16u + l]) !=
                                std::bit_cast<uint32_t>(ref_g[r * 16u + l])) {
                                ++bit_diffs;
                            }
                        }
                    }
                }
            }
        }
        const bool ok = (bit_diffs == 0u);
        if (!ok) {
            all_ok = false;
        }
        std::printf("  [bm-mvmul %-20s] %s  R=%2u  lat=%7.2f us  eff_bw=%6.1f GB/s/chp  bit_diffs=%u\n", tc.name,
                    ok ? "PASS" : "FAIL", tc.rows, us, bw, bit_diffs);
    }
    return all_ok;
}

} // namespace

bool run_qwen38_bm_check(TtFirmwareBackend backend, const char *sim_path, size_t num_chips, const char *only) {
    const std::string filt = only ? std::string(only) : std::string();
    auto want = [&](const char *name) { return filt.empty() || filt == name; };

    q38bm_rt::Qwen38BmRuntime rt;
    rt.open(backend, sim_path, num_chips, brisc_qwen38_batch_mtp_program, brisc_qwen38_batch_mtp_program_size);
    const bool is_sil = (backend == TtFirmwareBackend::silicon);

    bool ok = true;
    if (want("ping")) {
        ok &= check_ping(rt);
    }
    if (want("eth") && num_chips == 4u) {
        ok &= check_eth_ring(rt, is_sil);
    }
    if (want("mvmul")) {
        ok &= check_mvmul_multirow(rt, is_sil);
    }
    if (want("gr")) {
        const std::vector<uint32_t> rc =
            is_sil ? std::vector<uint32_t>{1u, 4u, 8u, 20u, 32u} : std::vector<uint32_t>{1u, 4u, 8u, 20u};
        ok &= q38bm_chk::check_gr_multirow(rt, rc);
    }
    if (want("gdn")) {
        ok &= q38bm_chk::check_gdn_batched(rt, is_sil);
    }
    if (want("qsa")) {
        ok &= q38bm_chk::check_qsa_batched(rt, is_sil);
    }
    if (want("moe")) {
        ok &= q38bm_chk::check_moe_union(rt, is_sil);
        // Q-L B1b: runtime E / K (silicon gives every expert weights so the routes spread over all E experts).
        struct EkCase {
            const char *label;
            uint32_t e, k;
        };
        const EkCase ek[] = {{"E=512 K=8", 512u, 8u}, {"E=256 K=8", 256u, 8u}, {"E=192 K=10", 192u, 10u},
                             {"E=320 K=9", 320u, 9u}, {"E=128 K=3", 128u, 3u}, {"E=256 K=2", 256u, 2u},
                             {"E=64 K=1", 64u, 1u}};
        for (const auto &c : ek) {
            const uint32_t n_wt = (is_sil && c.e < 512u) ? c.e : 64u;
            ok &= q38bm_chk::check_moe_union(rt, is_sil, c.e, c.k, n_wt, c.label);
        }
    }
    if (want("head")) {
        ok &= q38bm_chk::check_head_batched(rt, is_sil);
    }
    std::printf("qwen38-bm-check (%zu chip, %s): %s\n", num_chips, is_sil ? "silicon" : "sim", ok ? "PASS" : "FAIL");
    return ok;
}
