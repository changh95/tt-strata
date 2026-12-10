// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host tests of the Q-L B3 CPU expert lane (qwen38_cpu_lane.h, qwen38_cpu_lane_shared.h):
// - the selection rule the firmware runs (shared code): forced experts first, then the fewest-route misses past pick[n],
//   the cap, and that one expert always stays on the device;
// - the lane row (pick + force mask) and TT_Q38_CPU_LANE_FORCE parsing;
// - the record -> job: the route weights bit-equal to moe_root_finish_route_wt's formula, the CPU routes, X_ACT untiling
//   (R = 1 row-major and the [g][160][8][16] tiles), and the per-chip p3 split ([40 blk][R][16], chip c's columns);
// - an end-to-end host pass with a float reference compute: record bytes -> routes + x -> out -> p3 of 4 chips, against a
//   direct dense computation.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "qwen38_cpu_lane.h"

namespace q38lane_test {

inline void need(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("cpu lane: " + what);
}

inline void test_select() {
    uint8_t row[TT_BM_LANE_ROW_BYTES];
    q38lane::make_lane_row(1u, {}, row);
    need(row[0] == 0u && row[1] == 0u && row[2] == 1u && row[5] == 4u && row[63] == 62u, "pick row for 1 CPU expert a layer");
    // misses 3 (2 routes), 7 (1), 9 (1): pull 2, the CPU takes the fewest-route miss with the highest id: 9.
    {
        uint16_t me[3] = {3u, 7u, 9u}, cpu[16];
        uint8_t mc[3] = {2u, 1u, 1u};
        const uint32_t n = q38_lane_pick_cpu(me, mc, 3u, nullptr, 0u, 30u, row, 16u, cpu);
        need(n == 1u && cpu[0] == 9u, "one CPU expert: the fewest routes, highest id");
    }
    // 2 CPU experts a layer: 9 and 7 (count 1, ids descending).
    {
        q38lane::make_lane_row(2u, {}, row);
        uint16_t me[3] = {3u, 7u, 9u}, cpu[16];
        uint8_t mc[3] = {2u, 1u, 1u};
        const uint32_t n = q38_lane_pick_cpu(me, mc, 3u, nullptr, 0u, 30u, row, 16u, cpu);
        need(n == 2u && cpu[0] == 9u && cpu[1] == 7u, "two CPU experts");
    }
    // Forced experts first; the cap; never every unique expert.
    {
        q38lane::make_lane_row(1u, {}, row);
        uint16_t me[2] = {40u, 41u}, fe[3] = {1u, 2u, 5u}, cpu[16];
        uint8_t mc[2] = {1u, 3u};
        uint32_t n = q38_lane_pick_cpu(me, mc, 2u, fe, 3u, 30u, row, 16u, cpu);
        need(n == 4u && cpu[0] == 1u && cpu[1] == 2u && cpu[2] == 5u && cpu[3] == 40u, "forced then a miss");
        n = q38_lane_pick_cpu(me, mc, 2u, fe, 3u, 30u, row, 2u, cpu);
        need(n == 2u && cpu[0] == 1u && cpu[1] == 2u, "the cap");
        n = q38_lane_pick_cpu(me, mc, 0u, fe, 3u, 3u, row, 16u, cpu);
        need(n == 2u, "one expert stays on the device");
        n = q38_lane_pick_cpu(me, mc, 0u, fe, 0u, 0u, row, 16u, cpu);
        need(n == 0u, "empty union");
    }
    // No misses beyond the pull count: nothing for the CPU.
    {
        q38lane::make_lane_row(0u, {}, row);
        uint16_t me[3] = {3u, 7u, 9u}, cpu[16];
        uint8_t mc[3] = {2u, 1u, 1u};
        need(q38_lane_pick_cpu(me, mc, 3u, nullptr, 0u, 30u, row, 16u, cpu) == 0u, "0 CPU experts a layer");
    }
    q38lane::make_lane_row(1u, {0u, 7u, 8u, 511u}, row);
    need(q38_lane_forced(row, 0u) && q38_lane_forced(row, 7u) && q38_lane_forced(row, 8u) && q38_lane_forced(row, 511u) &&
             !q38_lane_forced(row, 1u) && !q38_lane_forced(row, 510u),
         "force mask");
    const auto set = q38lane::parse_expert_set("0-3,10,500-501");
    need(set.size() == 7u && set[0] == 0u && set[3] == 3u && set[4] == 10u && set[6] == 501u, "TT_Q38_CPU_LANE_FORCE parse");
    bool threw = false;
    try {
        (void)q38lane::parse_expert_set("5-2");
    } catch (const std::exception &) {
        threw = true;
    }
    need(threw, "a bad range is refused");
}

// moe_root_finish_route_wt's arithmetic, copied (qwen38_bm_moe_rtr.h).
inline void device_weights(const float *tv, uint32_t top_k, float *out) {
    const float max_l = tv[0];
    float sum = 0.0f;
    float ws[TT_Q38_TOP_K];
    for (uint32_t k = 0u; k < top_k; ++k) {
        ws[k] = q38_expf(tv[k] - max_l);
        sum += ws[k];
    }
    const float inv = q38_recipf(sum);
    for (uint32_t k = 0u; k < top_k; ++k) out[k] = ws[k] * inv;
}

// The firmware's X_ACT tile layout (written independently of untile_x: element (r, j) of group r / 8).
inline void tile_x(const std::vector<uint16_t> &rm, uint32_t rows, std::vector<uint16_t> &rec) {
    rec.assign(q38lane::rec_x_bytes(rows) / 2u, 0u);
    if (rows == 1u) {
        std::memcpy(rec.data(), rm.data(), TT_Q38_DIM * 2u);
        return;
    }
    for (uint32_t r = 0u; r < rows; ++r)
        for (uint32_t j = 0u; j < TT_Q38_DIM; ++j)
            rec[size_t(r >> 3) * (TT_BM_X_GROUP_STRIDE / 2u) + (size_t(j >> 4) * 8u + (r & 7u)) * 16u + (j & 15u)] =
                rm[size_t(r) * TT_Q38_DIM + j];
}

inline void test_record_and_e2e() {
    std::mt19937 rng(7u);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    for (uint32_t rows : {1u, 5u, 9u, 16u}) {
        const uint32_t top_k = (rows == 9u) ? 8u : 10u;
        // Rows' routes: distinct experts out of 64, raw logits sorted descending (as the device's top-k is).
        std::vector<q38lane::LaneRowRoute> rr(rows);
        for (uint32_t r = 0u; r < rows; ++r) {
            std::memset(&rr[r], 0, sizeof(rr[r]));
            float l = 4.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                rr[r].top_exp[k] = uint16_t((r * 7u + k * 5u) % 64u);
                l -= 0.25f + 0.5f * std::fabs(U(rng));
                rr[r].top_wt[k] = l;
            }
        }
        // Weights bit-equal to the device's formula.
        for (uint32_t r = 0u; r < rows; ++r) {
            float a[TT_Q38_TOP_K], b[TT_Q38_TOP_K];
            q38lane::route_weights(rr[r], top_k, a);
            device_weights(rr[r].top_wt, top_k, b);
            need(std::memcmp(a, b, top_k * sizeof(float)) == 0, "route weights bit-equal to the device's");
        }
        BmLaneHdr hdr{};
        hdr.rows = rows;
        hdr.top_k = top_k;
        hdr.layer = 3u;
        uint16_t ids[32]{};
        hdr.n_cpu = 3u;
        ids[0] = rr[0].top_exp[1];
        ids[1] = rr[rows - 1u].top_exp[top_k - 1u];
        ids[2] = 63u;
        std::vector<q38lane::CpuLaneRoute> routes;
        q38lane::build_routes(hdr, ids, rr.data(), routes);
        uint32_t want = 0u;
        for (uint32_t r = 0u; r < rows; ++r)
            for (uint32_t k = 0u; k < top_k; ++k)
                want += (rr[r].top_exp[k] == ids[0] || rr[r].top_exp[k] == ids[1] || rr[r].top_exp[k] == ids[2]) ? 1u : 0u;
        need(routes.size() == want && want >= 2u, "CPU routes from the record");
        // X_ACT through the record and back.
        std::vector<uint16_t> x_rm(size_t(rows) * TT_Q38_DIM), rec, x_back(size_t(rows) * TT_Q38_DIM);
        for (auto &v : x_rm) v = q38_f32_to_bf16(U(rng));
        tile_x(x_rm, rows, rec);
        q38lane::untile_x(rec.data(), rows, x_back.data());
        need(x_back == x_rm, "X_ACT untiling (rows " + std::to_string(rows) + ")");
        // A float reference compute over dense random experts (64 x [640 x 2560] gate/up and [2560 x 640] down would be large:
        // use 4-wide rank-1 experts, out[r][o] = w * a_e[o] * silu(<x, g_e>) * <x, u_e>).
        std::vector<float> g(64u * TT_Q38_DIM), u(64u * TT_Q38_DIM), a(64u * TT_Q38_DIM);
        for (auto &v : g) v = U(rng) * 0.05f;
        for (auto &v : u) v = U(rng) * 0.05f;
        for (auto &v : a) v = U(rng);
        q38lane::CpuLaneCompute ref = [&](const q38lane::CpuLaneJob &job, float *out) {
            for (uint32_t i = 0u; i < job.n_routes; ++i) {
                const auto &rt = job.routes[i];
                const uint16_t *x = job.x_bf16 + size_t(rt.row) * TT_Q38_DIM;
                double gd = 0.0, ud = 0.0;
                for (uint32_t j = 0u; j < TT_Q38_DIM; ++j) {
                    gd += double(q38_bf16_to_f32(x[j])) * g[size_t(rt.expert) * TT_Q38_DIM + j];
                    ud += double(q38_bf16_to_f32(x[j])) * u[size_t(rt.expert) * TT_Q38_DIM + j];
                }
                const double s = gd / (1.0 + std::exp(-gd)) * ud * rt.weight;
                for (uint32_t o = 0u; o < TT_Q38_DIM; ++o)
                    out[size_t(rt.row) * TT_Q38_DIM + o] += float(s * a[size_t(rt.expert) * TT_Q38_DIM + o]);
            }
        };
        std::vector<float> out(size_t(rows) * TT_Q38_DIM, 0.0f);
        const q38lane::CpuLaneJob job{hdr.layer, rows, x_back.data(), routes.data(), uint32_t(routes.size())};
        ref(job, out.data());
        // Direct dense computation over (row, k) for the same CPU set.
        std::vector<float> want_out(size_t(rows) * TT_Q38_DIM, 0.0f);
        for (uint32_t r = 0u; r < rows; ++r) {
            float w[TT_Q38_TOP_K];
            device_weights(rr[r].top_wt, top_k, w);
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint16_t e = rr[r].top_exp[k];
                if (e != ids[0] && e != ids[1] && e != ids[2]) continue;
                double gd = 0.0, ud = 0.0;
                for (uint32_t j = 0u; j < TT_Q38_DIM; ++j) {
                    gd += double(q38_bf16_to_f32(x_rm[size_t(r) * TT_Q38_DIM + j])) * g[size_t(e) * TT_Q38_DIM + j];
                    ud += double(q38_bf16_to_f32(x_rm[size_t(r) * TT_Q38_DIM + j])) * u[size_t(e) * TT_Q38_DIM + j];
                }
                const double s = gd / (1.0 + std::exp(-gd)) * ud * w[k];
                for (uint32_t o = 0u; o < TT_Q38_DIM; ++o)
                    want_out[size_t(r) * TT_Q38_DIM + o] += float(s * a[size_t(e) * TT_Q38_DIM + o]);
            }
        }
        need(out == want_out, "end-to-end output (rows " + std::to_string(rows) + ")");
        // p3 per chip: [40 blk][rows][16] of chip c's columns, and back.
        std::vector<float> p3(size_t(rows) * 640u), back(size_t(rows) * TT_Q38_DIM, -1.0f);
        for (uint32_t c = 0u; c < 4u; ++c) {
            q38lane::split_p3(out.data(), rows, c, p3.data());
            for (uint32_t blk = 0u; blk < 40u; ++blk)
                for (uint32_t r = 0u; r < rows; ++r)
                    for (uint32_t l = 0u; l < 16u; ++l)
                        back[size_t(r) * TT_Q38_DIM + (c * 40u + blk) * 16u + l] = p3[(size_t(blk) * rows + r) * 16u + l];
        }
        need(back == out, "p3 split covers every column once (rows " + std::to_string(rows) + ")");
    }
    // A malformed header is refused (the runtime answers it with zeros).
    BmLaneHdr bad{};
    bad.rows = 17u;
    bad.top_k = 10u;
    bool threw = false;
    try {
        std::vector<q38lane::CpuLaneRoute> r;
        q38lane::build_routes(bad, nullptr, nullptr, r);
    } catch (const std::exception &) {
        threw = true;
    }
    need(threw, "rows > 16 refused");
}

inline void run_all() {
    test_select();
    test_record_and_e2e();
}

} // namespace q38lane_test
