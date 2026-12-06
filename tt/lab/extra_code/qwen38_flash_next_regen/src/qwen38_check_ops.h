// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Deterministic synthetic fixtures and bit-exact host proxies for `qwen38_check.cpp`.
// Compiled with `-ffp-contract=off` (matching `brisc_qwen38.cpp`) for 0-ULP bit-exact verification.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "qwen38_fw.h"
#include "qwen38_math.h"
#include "qwen38_proxy.h"
#include "requant.h"

namespace q38chk {

struct SplitRng {
    uint64_t s;
    explicit SplitRng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    // Wide-exponent, full-mantissa synthetic float in [-scale, +scale].
    float next_f32(float scale = 1.0f) {
        const uint32_t u = uint32_t(next_u64() >> 40);
        const float v = (float(int32_t(u) - 0x800000) / float(0x800000));
        return v * scale;
    }
    uint16_t next_bf16(float scale = 1.0f) {
        return q38_f32_to_bf16(next_f32(scale));
    }
};

inline std::vector<uint8_t> make_synth_strips(SplitRng &rng, uint32_t total_strips, uint32_t cols, uint32_t wfmt,
                                              float scale) {
    const uint32_t sb =
        (wfmt == TT_Q38_WFMT_BFP4) ? (cols * 9u) : (wfmt == TT_Q38_WFMT_BFP8 ? (cols * 17u) : (cols * 32u));
    std::vector<uint8_t> out(size_t(total_strips) * sb, 0u);
    std::vector<float> frows(16u * cols);
    std::vector<uint16_t> brows(16u * cols);
    for (uint32_t s = 0u; s < total_strips; ++s) {
        for (size_t i = 0; i < frows.size(); ++i) {
            frows[i] = rng.next_f32(scale);
            brows[i] = q38_f32_to_bf16(frows[i]);
        }
        uint8_t *dst = out.data() + size_t(s) * sb;
        if (wfmt == TT_Q38_WFMT_BFP4) {
            pack_bfp4_strip(frows.data(), cols, dst);
        } else if (wfmt == TT_Q38_WFMT_BFP8) {
            pack_bfp8_qstrip(frows.data(), cols, dst);
        } else {
            pack_bf16_tensix_rows(brows.data(), cols, dst);
        }
    }
    return out;
}

inline std::vector<uint16_t> make_synth_bf16(SplitRng &rng, size_t n, float scale) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = rng.next_bf16(scale);
    }
    return v;
}

inline std::vector<float> make_rope_table(uint32_t max_pos) {
    std::vector<float> tab(size_t(max_pos) * 64u, 0.0f);
    for (uint32_t p = 0u; p < max_pos; ++p) {
        for (uint32_t i = 0u; i < 32u; ++i) {
            const double inv_f = 1.0 / std::pow(1e7, double(2u * i) / 64.0);
            const double ang = double(p) * inv_f;
            tab[size_t(p) * 64u + i] = float(std::cos(ang));
            tab[size_t(p) * 64u + 32u + i] = float(std::sin(ang));
        }
    }
    return tab;
}

// Bit-exact worker-order zero-centered RMSNorm proxy matching `rms_norm_tiled` in `qwen38_brisc_gr_ple.h`.
inline void proxy_rms_norm_bf16(const std::vector<std::vector<uint16_t>> &in_chips,
                                const std::vector<std::vector<uint16_t>> &w_chips, uint32_t rows, uint32_t num_workers,
                                bool global_4chip, std::vector<std::vector<uint16_t>> &out_chips) {
    const size_t nc = in_chips.size();
    out_chips.assign(nc, std::vector<uint16_t>(size_t(rows) * TT_Q38_DIM, 0u));
    std::vector<std::vector<float>> chip_sq(nc, std::vector<float>(rows, 0.0f));
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t w = 0u; w < num_workers; ++w) {
            uint32_t s0 = 0u;
            uint32_t s1 = 0u;
            q38_strip_range(160u, w, num_workers, s0, s1);
            std::vector<float> loc(rows, 0.0f);
            for (uint32_t s = s0; s < s1; ++s) {
                for (uint32_t r = 0u; r < rows; ++r) {
                    float acc = loc[r];
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        const float v = q38_bf16_to_f32(in_chips[c][size_t(r) * TT_Q38_DIM + s * 16u + l]);
                        acc += v * v;
                    }
                    loc[r] = acc;
                }
            }
            for (uint32_t r = 0u; r < rows; ++r) {
                chip_sq[c][r] += loc[r];
            }
        }
    }
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t r = 0u; r < rows; ++r) {
            float sq = chip_sq[c][r];
            if (global_4chip && nc > 1u) {
                sq = 0.0f;
                for (size_t cc = 0; cc < nc; ++cc) {
                    sq += chip_sq[cc][r];
                }
            }
            const float inv_w = global_4chip ? (1.0f / float(TT_Q38_DIM * nc)) : (1.0f / float(TT_Q38_DIM));
            const float ir = q38_rsqrtf(sq * inv_w + 1e-6f);
            for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                const float v = q38_bf16_to_f32(in_chips[c][size_t(r) * TT_Q38_DIM + i]);
                const float w = 1.0f + q38_bf16_to_f32(w_chips[c][i]);
                out_chips[c][size_t(r) * TT_Q38_DIM + i] = q38_f32_to_bf16(v * ir * w);
            }
        }
    }
}

// Bit-exact GR Read + GR Write proxy (matching `run_gr_read` & `run_gr_write` in `qwen38_brisc_gr_ple.h`).
inline void proxy_gr_read(const std::vector<std::vector<uint16_t>> &res_chips,
                          const std::vector<std::vector<uint16_t>> &hc_norm,
                          const std::vector<std::vector<uint16_t>> &inject_w,
                          const std::vector<std::vector<uint8_t>> &down_s,
                          const std::vector<std::vector<uint8_t>> &up_s, uint32_t rows, uint32_t num_workers,
                          std::vector<uint16_t> &x_out, std::vector<std::vector<float>> &inj_out) {
    const size_t nc = res_chips.size();
    std::vector<std::vector<uint16_t>> norm_c;
    proxy_rms_norm_bf16(res_chips, hc_norm, rows, num_workers, false, norm_c);

    std::vector<std::vector<float>> lr_c(nc);
    std::vector<std::vector<float>> inj_c(nc, std::vector<float>(rows * 4u, 0.0f));
    for (size_t c = 0; c < nc; ++c) {
        q38proxy::proxy_matmul(down_s[c].data(), 20u, TT_Q38_DIM, TT_Q38_WFMT_BFP8, norm_c[c].data(), rows, lr_c[c]);
        if (!inject_w.empty() && !inject_w[c].empty()) {
            for (uint32_t w = 0u; w < num_workers; ++w) {
                uint32_t s0 = 0u;
                uint32_t s1 = 0u;
                q38_strip_range(160u, w, num_workers, s0, s1);
                float loc[8][4] = {};
                for (uint32_t k = 0u; k < 4u; ++k) {
                    for (uint32_t s = s0; s < s1; ++s) {
                        for (uint32_t r = 0u; r < rows; ++r) {
                            float acc = loc[r][k];
                            for (uint32_t l = 0u; l < 16u; ++l) {
                                const uint32_t idx = s * 16u + l;
                                acc += q38_bf16_to_f32(inject_w[c][k * TT_Q38_DIM + idx]) *
                                       q38_bf16_to_f32(norm_c[c][r * TT_Q38_DIM + idx]);
                            }
                            loc[r][k] = acc;
                        }
                    }
                }
                for (uint32_t r = 0u; r < rows; ++r) {
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        inj_c[c][r * 4u + k] += loc[r][k];
                    }
                }
            }
        }
    }

    std::vector<uint16_t> act_bf16(size_t(rows) * TT_Q38_GR_RANK, 0u);
    inj_out.assign(nc, std::vector<float>(rows, 0.0f));
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t i = 0u; i < TT_Q38_GR_RANK; ++i) {
            float sum = 0.0f;
            for (size_t c = 0; c < nc; ++c) {
                sum += lr_c[c][r * TT_Q38_GR_RANK + i];
            }
            act_bf16[r * TT_Q38_GR_RANK + i] = q38_f32_to_bf16(q38_silu(sum * 0.25f));
        }
        for (size_t c = 0; c < nc; ++c) {
            float isum = 0.0f;
            for (size_t src = 0; src < nc; ++src) {
                isum += inj_c[src][r * 4u + c];
            }
            inj_out[c][r] = isum;
        }
    }

    std::vector<std::vector<float>> bi_c(nc);
    for (size_t c = 0; c < nc; ++c) {
        q38proxy::proxy_matmul(up_s[c].data(), 160u, TT_Q38_GR_RANK, TT_Q38_WFMT_BFP8, act_bf16.data(), rows, bi_c[c]);
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                const uint32_t idx = r * TT_Q38_DIM + i;
                bi_c[c][idx] = 0.25f * q38_sigmoid(bi_c[c][idx]) * q38_bf16_to_f32(norm_c[c][idx]);
            }
        }
    }

    x_out.assign(size_t(rows) * TT_Q38_DIM, 0u);
    for (size_t i = 0; i < x_out.size(); ++i) {
        float acc = 0.0f;
        for (size_t c = 0; c < nc; ++c) {
            acc += bi_c[c][i];
        }
        x_out[i] = q38_f32_to_bf16(acc);
    }
}

inline void proxy_gr_write(const std::vector<uint16_t> &blk_out, const std::vector<std::vector<float>> &inj_out,
                           uint32_t rows, std::vector<std::vector<uint16_t>> &res_chips) {
    for (size_t c = 0; c < res_chips.size(); ++c) {
        for (uint32_t r = 0u; r < rows; ++r) {
            const float coeff = 2.0f * q38_sigmoid(0.25f * inj_out[c][r]);
            for (uint32_t i = 0u; i < TT_Q38_DIM; ++i) {
                const uint32_t idx = r * TT_Q38_DIM + i;
                res_chips[c][idx] =
                    q38_f32_to_bf16(q38_bf16_to_f32(res_chips[c][idx]) + coeff * q38_bf16_to_f32(blk_out[idx]));
            }
        }
    }
}

inline bool check_bf16_exact(const char *label, const uint16_t *got, const uint16_t *exp, size_t n) {
    size_t diffs = 0u;
    size_t first_i = 0u;
    for (size_t i = 0; i < n; ++i) {
        if (got[i] != exp[i]) {
            if (diffs == 0u) {
                first_i = i;
            }
            ++diffs;
        }
    }
    if (diffs != 0u) {
        std::printf("FAIL [%s]: %zu / %zu BF16 bit diffs (first idx=%zu got=0x%04x(%.6g) exp=0x%04x(%.6g))\n", label,
                    diffs, n, first_i, got[first_i], q38_bf16_to_f32(got[first_i]), exp[first_i],
                    q38_bf16_to_f32(exp[first_i]));
        return false;
    }
    std::printf("PASS [%s]: %zu / %zu BF16 BIT-EXACT (0 diffs)\n", label, n, n);
    return true;
}

inline bool check_f32_exact(const char *label, const float *got, const float *exp, size_t n) {
    size_t diffs = 0u;
    size_t first_i = 0u;
    for (size_t i = 0; i < n; ++i) {
        if (q38_f32_to_u32(got[i]) != q38_f32_to_u32(exp[i])) {
            if (diffs == 0u) {
                first_i = i;
            }
            ++diffs;
        }
    }
    if (diffs != 0u) {
        std::printf("FAIL [%s]: %zu / %zu F32 bit diffs (first idx=%zu got=0x%08x(%.7g) exp=0x%08x(%.7g))\n", label,
                    diffs, n, first_i, q38_f32_to_u32(got[first_i]), got[first_i], q38_f32_to_u32(exp[first_i]),
                    exp[first_i]);
        return false;
    }
    std::printf("PASS [%s]: %zu / %zu F32 BIT-EXACT (0 diffs)\n", label, n, n);
    return true;
}

} // namespace q38chk
