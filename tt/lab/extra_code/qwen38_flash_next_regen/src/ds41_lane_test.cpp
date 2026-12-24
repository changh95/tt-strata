// tt-strata Q-D D5-2: `_out/test-ds41-lane [records]`: the pooled lane path (ds41_lane_layer) against one ds41_lane_expert call an
// expert (D3-4's path), bit for bit, on random IQ codes of the pack's expert types (IQ2_XXS / IQ2_XS / IQ1_M with sane scales), with
// and without the cold arenas' per-chip layout (`part`); then the time of both on the same data. Host only (no device).
#include "ds41_lane.h"

#include "ds41_fw.h"
#include "ds41_moe_math.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr uint32_t D = TT_DS41_DIM, I = TT_DS41_MOE_INTER;

size_t block_bytes(uint32_t type) { return type == 16u ? 66u : (type == 17u ? 74u : 56u); }

// random codes; the block scale set to a small fp16 (0x211F, about 0.01) so every value is finite
void fill_rows(std::vector<uint8_t> &buf, uint32_t type, size_t rows, size_t k, std::mt19937 &rng) {
    const size_t bb = block_bytes(type), nb = k / 256u;
    buf.resize(rows * nb * bb);
    for (auto &b : buf) b = uint8_t(rng());
    const uint16_t v = 0x211Fu;
    for (size_t blk = 0; blk < rows * nb; ++blk) {
        uint8_t *p = buf.data() + blk * bb;
        if (type == 16u || type == 17u) {
            std::memcpy(p, &v, 2);
        } else {                                                          // IQ1_M: the fp16 scale in the top nibbles of scales[4]
            uint16_t sc[4];
            std::memcpy(sc, p + 48, 8);
            sc[0] = uint16_t((sc[0] & 0x0FFFu) | ((v & 0x000Fu) << 12));
            sc[1] = uint16_t((sc[1] & 0x0FFFu) | ((v & 0x00F0u) << 8));
            sc[2] = uint16_t((sc[2] & 0x0FFFu) | ((v & 0x0F00u) << 4));
            sc[3] = uint16_t((sc[3] & 0x0FFFu) | (v & 0xF000u));
            std::memcpy(p + 48, sc, 8);
        }
    }
}

struct Expert {
    std::vector<uint8_t> w1, w3, w2, part[TT_DS41_CHIPS];
    const uint8_t *pp[TT_DS41_CHIPS];
};

// chip c's arena entry: its 576 w1 rows from 576 c, its 576 w3 rows, its 1,280 w2 rows from 1,280 c (Ds41LaneExpert::part)
void make_parts(Expert &x, uint32_t t13, uint32_t t2) {
    const size_t r13 = D / 256u * block_bytes(t13), r2 = I / 256u * block_bytes(t2);
    for (uint32_t c = 0; c < TT_DS41_CHIPS; ++c) {
        auto &p = x.part[c];
        p.clear();
        p.insert(p.end(), x.w1.begin() + long(c * TT_DS41_INTER_CHIP * r13), x.w1.begin() + long((c + 1u) * TT_DS41_INTER_CHIP * r13));
        p.insert(p.end(), x.w3.begin() + long(c * TT_DS41_INTER_CHIP * r13), x.w3.begin() + long((c + 1u) * TT_DS41_INTER_CHIP * r13));
        p.insert(p.end(), x.w2.begin() + long(c * TT_DS41_DIM_CHIP * r2), x.w2.begin() + long((c + 1u) * TT_DS41_DIM_CHIP * r2));
        x.pp[c] = p.data();
    }
}

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

} // namespace

int main(int argc, char **argv) {
    const uint32_t records = argc > 1 ? uint32_t(std::atoi(argv[1])) : 20u;
    const uint32_t threads = argc > 2 ? uint32_t(std::atoi(argv[2])) : 7u;
    std::mt19937 rng(12345u);
    Ds41LanePool *pool = ds41_lane_pool_create(threads);
    bool ok = true;
    const uint32_t types[3][2] = {{16u, 17u}, {17u, 16u}, {29u, 29u}};
    for (const auto &ty : types) {
        const uint32_t t13 = ty[0], t2 = ty[1];
        constexpr uint32_t kN = 4u;                                        // a record with 4 missed experts
        std::vector<Expert> ex(kN);
        for (auto &x : ex) {
            fill_rows(x.w1, t13, I, D, rng);
            fill_rows(x.w3, t13, I, D, rng);
            fill_rows(x.w2, t2, D, I, rng);
            make_parts(x, t13, t2);
        }
        std::vector<float> xin(D), wt(kN);
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for (auto &v : xin) v = u(rng);
        for (auto &v : wt) v = 0.1f + 0.2f * (u(rng) + 1.0f);
        const float lim = 10.0f;
        for (uint32_t n = 1u; n <= kN; ++n) {
            for (int use_part = 0; use_part < 2; ++use_part) {
                std::vector<Ds41LaneExpert> le(n);
                for (uint32_t j = 0; j < n; ++j) {
                    le[j] = Ds41LaneExpert{ex[j].w1.data(), ex[j].w3.data(), ex[j].w2.data(), t13, t2, use_part ? ex[j].pp : nullptr};
                }
                std::vector<float> y0(D), y1(D);
                for (uint32_t i = 0; i < D; ++i) y0[i] = y1[i] = 0.001f * float(int(i % 17u) - 8);
                for (uint32_t j = 0; j < n; ++j) ds41_lane_expert(le[j], xin.data(), wt[j], lim, y0.data(), 7u);
                ds41_lane_layer(pool, le.data(), wt.data(), n, xin.data(), lim, y1.data());
                uint32_t diff = 0u;
                for (uint32_t i = 0; i < D; ++i) diff += std::memcmp(&y0[i], &y1[i], 4) != 0;
                const bool good = diff == 0u;
                ok = ok && good;
                std::printf("  [ds41-lane] types %u/%u, %u expert%s, %s: %s (%u of %u values differ; y[0] %.6g)\n", t13, t2, n,
                            n == 1u ? "" : "s", use_part ? "arena parts" : "pack rows", good ? "PASS" : "FAIL", diff, D, double(y1[0]));
            }
        }
        // time: `records` records of 3 experts each way
        std::vector<Ds41LaneExpert> le(3);
        for (uint32_t j = 0; j < 3u; ++j) le[j] = Ds41LaneExpert{ex[j].w1.data(), ex[j].w3.data(), ex[j].w2.data(), t13, t2, ex[j].pp};
        std::vector<float> y(D, 0.0f);
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t r = 0; r < records; ++r)
            for (uint32_t j = 0; j < 3u; ++j) ds41_lane_expert(le[j], xin.data(), wt[j], lim, y.data(), 7u);
        const double old_ms = ms_since(t0) / records;
        t0 = std::chrono::steady_clock::now();
        for (uint32_t r = 0; r < records; ++r) ds41_lane_layer(pool, le.data(), wt.data(), 3u, xin.data(), lim, y.data());
        const double new_ms = ms_since(t0) / records;
        std::printf("  [ds41-lane] types %u/%u, a record of 3 experts: %.3f ms an expert call each (D3-4), %.3f ms pooled (%.2fx)\n", t13,
                    t2, old_ms, new_ms, old_ms / new_ms);

        // Wave 2-1: multi-token batch lane (T = 6 tokens, overlapping experts) bit-identical to T sequential ds41_lane_layer calls
        constexpr uint32_t kT = 6u;
        std::vector<std::vector<float>> xs_v(kT, std::vector<float>(D));
        std::vector<std::vector<float>> y_ref(kT, std::vector<float>(D)), y_got(kT, std::vector<float>(D));
        const float *xs_p[kT];
        float *yg_p[kT];
        for (uint32_t t = 0u; t < kT; ++t) {
            for (auto &v : xs_v[t]) v = u(rng);
            for (uint32_t i = 0u; i < D; ++i) y_ref[t][i] = y_got[t][i] = 0.001f * float(int((i + t * 5u) % 19u) - 9);
            xs_p[t] = xs_v[t].data();
            yg_p[t] = y_got[t].data();
        }
        // Assign overlapping subsets of the kN=4 experts to the 6 tokens (ascending expert order)
        const uint32_t tok_mask[kN] = {0b111111u, 0b101011u, 0b011100u, 0b110010u};
        float tok_wt[kT][kN] = {};
        for (uint32_t t = 0u; t < kT; ++t) {
            std::vector<Ds41LaneExpert> le_t;
            std::vector<float> wt_t;
            for (uint32_t j = 0u; j < kN; ++j) {
                if ((tok_mask[j] >> t) & 1u) {
                    tok_wt[t][j] = 0.1f + 0.2f * (u(rng) + 1.0f);
                    le_t.push_back(Ds41LaneExpert{ex[j].w1.data(), ex[j].w3.data(), ex[j].w2.data(), t13, t2, nullptr});
                    wt_t.push_back(tok_wt[t][j]);
                }
            }
            ds41_lane_layer(pool, le_t.data(), wt_t.data(), uint32_t(le_t.size()), xs_v[t].data(), lim, y_ref[t].data());
        }
        std::vector<Ds41LaneBatchExpert> batch(kN);
        for (uint32_t j = 0u; j < kN; ++j) {
            batch[j].exp = Ds41LaneExpert{ex[j].w1.data(), ex[j].w3.data(), ex[j].w2.data(), t13, t2, nullptr};
            batch[j].tok_count = 0u;
            for (uint32_t t = 0u; t < kT; ++t) {
                if ((tok_mask[j] >> t) & 1u) {
                    const uint32_t k = batch[j].tok_count++;
                    batch[j].tok_idx[k] = t;
                    batch[j].tok_wt[k] = tok_wt[t][j];
                }
            }
        }
        ds41_lane_layer_batch(pool, batch.data(), kN, xs_p, kT, lim, yg_p);
        uint32_t bdiff = 0u;
        for (uint32_t t = 0u; t < kT; ++t) {
            for (uint32_t i = 0u; i < D; ++i) bdiff += std::memcmp(&y_ref[t][i], &y_got[t][i], 4) != 0;
        }
        const bool bgood = bdiff == 0u;
        ok = ok && bgood;
        t0 = std::chrono::steady_clock::now();
        for (uint32_t r = 0u; r < records; ++r) ds41_lane_layer_batch(pool, batch.data(), kN, xs_p, kT, lim, yg_p);
        const double batch_ms = ms_since(t0) / records;
        const double win_mb = double(kN) * double(ex[0].w1.size() + ex[0].w3.size() + ex[0].w2.size()) / 1e6;
        std::printf("  [ds41-lane-batch] types %u/%u, T=%u (4 uniq / 16 picks): %s (%u diffs), %.3f ms/window (%.3f ms/tok, %.2f GB/s)\n",
                    t13, t2, kT, bgood ? "PASS" : "FAIL", bdiff, batch_ms, batch_ms / kT, win_mb / batch_ms);
    }

    // Lever #1 parity: direct check of ds41_iq1m_rows_nt (via ds41_lane_layer_batch) against upstream iq512x_rows(29, ...)
    // for nt = 1..8 on both pack rows and arena parts, plus mixed IQ1_M/IQ2_XXS layer types (16/29, 29/16).
    {
        namespace scpu = strata::kernels::cpu;
        ggml_cpu_init();
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        const float lim = 10.0f;
        Expert ex29;
        fill_rows(ex29.w1, 29u, I, D, rng);
        fill_rows(ex29.w3, 29u, I, D, rng);
        fill_rows(ex29.w2, 29u, D, I, rng);
        make_parts(ex29, 29u, 29u);
        const size_t r13 = ds41_ggml_row_bytes(29u, D), r2 = ds41_ggml_row_bytes(29u, I);
        const size_t xq_b = ds41_ggml_row_bytes(uint32_t(GGML_TYPE_Q8_K), D);
        const size_t hq_b = ds41_ggml_row_bytes(uint32_t(GGML_TYPE_Q8_K), I);
        const bool have_512 = scpu::cpu_avx512_ok() && scpu::iq512x_supported(29);
        for (uint32_t nt = 1u; nt <= 8u; ++nt) {
            std::vector<std::vector<float>> xs_v(nt, std::vector<float>(D));
            std::vector<std::vector<float>> y_ref(nt, std::vector<float>(D));
            std::vector<std::vector<float>> y_got_pack(nt, std::vector<float>(D));
            std::vector<std::vector<float>> y_got_part(nt, std::vector<float>(D));
            const float *xs_p[8];
            float *yp_pack[8], *yp_part[8];
            Ds41LaneBatchExpert be_pack{}, be_part{};
            be_pack.exp = Ds41LaneExpert{ex29.w1.data(), ex29.w3.data(), ex29.w2.data(), 29u, 29u, nullptr};
            be_part.exp = Ds41LaneExpert{ex29.w1.data(), ex29.w3.data(), ex29.w2.data(), 29u, 29u, ex29.pp};
            be_pack.tok_count = be_part.tok_count = nt;
            for (uint32_t t = 0u; t < nt; ++t) {
                for (auto &v : xs_v[t]) v = u(rng);
                for (uint32_t i = 0u; i < D; ++i) {
                    const float base = 0.001f * float(int((i + t * 3u) % 17u) - 8);
                    y_ref[t][i] = y_got_pack[t][i] = y_got_part[t][i] = base;
                }
                xs_p[t] = xs_v[t].data();
                yp_pack[t] = y_got_pack[t].data();
                yp_part[t] = y_got_part[t].data();
                be_pack.tok_idx[t] = be_part.tok_idx[t] = t;
                be_pack.tok_wt[t] = be_part.tok_wt[t] = 0.1f + 0.2f * (u(rng) + 1.0f);
            }
            // Reference computed directly with upstream scpu::iq512x_rows(29, ...) (or ds41_lane_expert if no AVX-512)
            if (have_512) {
                std::vector<uint8_t> xq(size_t(nt) * xq_b), hq(size_t(nt) * hq_b);
                const void *xacts[8], *hacts[8];
                std::vector<std::vector<float>> g_v(nt, std::vector<float>(I)), u_v(nt, std::vector<float>(I));
                std::vector<std::vector<float>> o_v(nt, std::vector<float>(D));
                float *gp[8], *up[8], *op[8];
                for (uint32_t t = 0u; t < nt; ++t) {
                    scpu::q8k_quant_avx2(xs_v[t].data(), xq.data() + size_t(t) * xq_b, D);
                    xacts[t] = xq.data() + size_t(t) * xq_b;
                    gp[t] = g_v[t].data();
                    up[t] = u_v[t].data();
                    op[t] = o_v[t].data();
                }
                scpu::iq512x_rows(29, ex29.w1.data(), r13, int(D), xacts, int(nt), gp, 0, int(I));
                scpu::iq512x_rows(29, ex29.w3.data(), r13, int(D), xacts, int(nt), up, 0, int(I));
                for (uint32_t t = 0u; t < nt; ++t) {
                    std::vector<float> hv(I);
                    for (uint32_t i = 0u; i < I; ++i) hv[i] = ds41_swiglu(g_v[t][i], u_v[t][i], lim) * be_pack.tok_wt[t];
                    scpu::q8k_quant_avx2(hv.data(), hq.data() + size_t(t) * hq_b, I);
                    hacts[t] = hq.data() + size_t(t) * hq_b;
                }
                scpu::iq512x_rows(29, ex29.w2.data(), r2, int(I), hacts, int(nt), op, 0, int(D));
                for (uint32_t t = 0u; t < nt; ++t) {
                    for (uint32_t i = 0u; i < D; ++i) y_ref[t][i] = y_ref[t][i] + o_v[t][i];
                }
            } else {
                for (uint32_t t = 0u; t < nt; ++t) {
                    ds41_lane_expert(be_pack.exp, xs_v[t].data(), be_pack.tok_wt[t], lim, y_ref[t].data(), 1u);
                }
            }
            ds41_lane_layer_batch(pool, &be_pack, 1u, xs_p, nt, lim, yp_pack);
            ds41_lane_layer_batch(pool, &be_part, 1u, xs_p, nt, lim, yp_part);
            uint32_t bdiff_pack = 0u, bdiff_part = 0u;
            double max_abs = 0.0, max_rel = 0.0;
            for (uint32_t t = 0u; t < nt; ++t) {
                for (uint32_t i = 0u; i < D; ++i) {
                    bdiff_pack += std::memcmp(&y_ref[t][i], &y_got_pack[t][i], 4) != 0;
                    bdiff_part += std::memcmp(&y_ref[t][i], &y_got_part[t][i], 4) != 0;
                    const double ad = std::fabs(double(y_ref[t][i]) - double(y_got_pack[t][i]));
                    const double rd = ad / std::max(1e-6, std::fabs(double(y_ref[t][i])));
                    if (ad > max_abs) max_abs = ad;
                    if (rd > max_rel) max_rel = rd;
                }
            }
            const bool good = (bdiff_pack == 0u && bdiff_part == 0u && max_abs <= 1e-5 && max_rel <= 1e-5);
            ok = ok && good;
            std::printf("  [ds41-iq1m-parity] nt=%u vs upstream iq512x_rows(29): %s (pack_diffs=%u part_diffs=%u max_abs=%.3g max_rel=%.3g)\n",
                        nt, good ? "PASS" : "FAIL", bdiff_pack, bdiff_part, max_abs, max_rel);
        }
        // Mixed IQ1_M / IQ2_XXS layer types (16/29 and 29/16) in batch mode
        const uint32_t mixed[2][2] = {{16u, 29u}, {29u, 16u}};
        for (const auto &mt : mixed) {
            Expert mx;
            fill_rows(mx.w1, mt[0], I, D, rng);
            fill_rows(mx.w3, mt[0], I, D, rng);
            fill_rows(mx.w2, mt[1], D, I, rng);
            make_parts(mx, mt[0], mt[1]);
            constexpr uint32_t kMT = 4u;
            std::vector<std::vector<float>> xs_v(kMT, std::vector<float>(D));
            std::vector<std::vector<float>> y_ref(kMT, std::vector<float>(D)), y_got(kMT, std::vector<float>(D));
            const float *xs_p[kMT];
            float *yg_p[kMT];
            Ds41LaneBatchExpert be{};
            be.exp = Ds41LaneExpert{mx.w1.data(), mx.w3.data(), mx.w2.data(), mt[0], mt[1], mx.pp};
            be.tok_count = kMT;
            for (uint32_t t = 0u; t < kMT; ++t) {
                for (auto &v : xs_v[t]) v = u(rng);
                for (uint32_t i = 0u; i < D; ++i) y_ref[t][i] = y_got[t][i] = 0.0f;
                xs_p[t] = xs_v[t].data();
                yg_p[t] = y_got[t].data();
                be.tok_idx[t] = t;
                be.tok_wt[t] = 0.25f;
                ds41_lane_layer(pool, &be.exp, &be.tok_wt[t], 1u, xs_v[t].data(), lim, y_ref[t].data());
            }
            ds41_lane_layer_batch(pool, &be, 1u, xs_p, kMT, lim, yg_p);
            uint32_t mdiff = 0u;
            for (uint32_t t = 0u; t < kMT; ++t) {
                for (uint32_t i = 0u; i < D; ++i) mdiff += std::memcmp(&y_ref[t][i], &y_got[t][i], 4) != 0;
            }
            const bool mgood = mdiff == 0u;
            ok = ok && mgood;
            std::printf("  [ds41-lane-batch-mixed] types %u/%u (arena parts, T=%u): %s (%u diffs)\n",
                        mt[0], mt[1], kMT, mgood ? "PASS" : "FAIL", mdiff);
        }
    }
    ds41_lane_pool_destroy(pool);
    std::printf("test-ds41-lane: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
