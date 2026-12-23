// tt-strata Q-D D5-2: `_out/test-ds41-lane [records]`: the pooled lane path (ds41_lane_layer) against one ds41_lane_expert call an
// expert (D3-4's path), bit for bit, on random IQ codes of the pack's expert types (IQ2_XXS / IQ2_XS / IQ1_M with sane scales), with
// and without the cold arenas' per-chip layout (`part`); then the time of both on the same data. Host only (no device).
#include "ds41_lane.h"

#include "ds41_fw.h"

#include <chrono>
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
        std::printf("  [ds41-lane-batch] types %u/%u, T=%u (4 uniq / 16 picks): %s (%u diffs), %.3f ms/window (%.3f ms/tok)\n",
                    t13, t2, kT, bgood ? "PASS" : "FAIL", bdiff, batch_ms, batch_ms / kT);
    }
    ds41_lane_pool_destroy(pool);
    std::printf("test-ds41-lane: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
