// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// tt-strata Q-L B3: the host side of the CPU expert lane (TT_BM_FLAG_CPU_LANE; firmware in qwen38_bm_moe.h /
// qwen38_bm_moe_rtr.h, the selection rule in qwen38_cpu_lane_shared.h, the layout in qwen38_bm_fw.h).
// Per layer with CPU experts, chip 0's root writes a record (X_ACT at the MoE stage's start, then the rows' routes, the CPU
// ids and the header last) into a pinned device-writable host buffer (or a DRAM ch 0 copy read over BAR). The runtime
// (qwen38_unified_rt.h lane_serve) turns it into a CpuLaneJob, calls the registered compute, and writes each chip's FP32
// partial p3 ([40 blk][R][16], the chip's 640 hidden columns) into that chip's root L1 and then the sequence word (= the
// record's tag). Every record that counts CPU experts gets an answer (zeros when the compute fails): the device's wait has
// no timeout.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "qwen38_bm_fw.h"
#include "qwen38_cpu_lane_shared.h"
#include "qwen38_math.h"

namespace q38lane {

struct CpuLaneRoute {
    uint16_t expert; // expert id in the layer (0..E-1)
    uint16_t row;    // row r of the command (0..rows-1)
    float weight;    // the route's softmax weight (the device's formula, qwen38_math.h)
};

struct CpuLaneJob {
    uint32_t layer, rows;
    const uint16_t *x_bf16;      // [rows][2560] BF16 row-major: the MoE input (X_ACT)
    const CpuLaneRoute *routes;  // n_routes routes of the layer's CPU experts
    uint32_t n_routes;
};

// out[rows][2560] FP32 = sum over the job's routes of weight * expert(x_row) (no shared expert: the device adds its own).
using CpuLaneCompute = std::function<void(const CpuLaneJob &, float *)>;

// The engine registers the lane's compute here (Strata's ExpertPool on the pack's experts); empty = the lane cannot start.
inline CpuLaneCompute &compute_slot() {
    static CpuLaneCompute fn;
    return fn;
}

// The device's BmRowRoute (qwen38_bm_moe_rtr.h): top-k expert ids and raw top-k logits of a row (the weights are computed
// from these, as moe_root_finish_route_wt does).
struct LaneRowRoute {
    uint16_t top_exp[TT_Q38_TOP_K];
    uint16_t pad0[2];
    float top_wt[TT_Q38_TOP_K];
    float sh_gate;
    uint32_t pad1[3];
};
static_assert(sizeof(LaneRowRoute) == 80u);

// The route weights of a row, exactly as the device computes them (moe_root_finish_route_wt: the softmax over the first
// top_k raw logits, one reciprocal). The firmware and this file both build with -ffp-contract=off.
inline void route_weights(const LaneRowRoute &rr, uint32_t top_k, float *w) {
    const float max_l = rr.top_wt[0];
    float sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        w[k] = q38_expf(rr.top_wt[k] - max_l);
        sum += w[k];
    }
    const float inv = q38_recipf(sum);
    for (uint32_t k = 0u; k < top_k; ++k) w[k] = w[k] * inv;
}

// X_ACT as staged in the record -> [rows][2560] row-major. R = 1: already row-major; else [g][160][8][16] (40 KB a group).
inline void untile_x(const uint16_t *rec_x, uint32_t rows, uint16_t *out) {
    if (rows == 1u) {
        std::memcpy(out, rec_x, TT_Q38_DIM * sizeof(uint16_t));
        return;
    }
    constexpr uint32_t kt_tot = TT_Q38_DIM / 16u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t g = r >> 3, lr = r & 7u;
        for (uint32_t kt = 0u; kt < kt_tot; ++kt)
            std::memcpy(out + size_t(r) * TT_Q38_DIM + kt * 16u, rec_x + ((size_t(g) * kt_tot + kt) * 8u + lr) * 16u, 32u);
    }
}

inline uint32_t rec_x_bytes(uint32_t rows) {
    return (rows == 1u) ? TT_Q38_DIM * 2u : ((rows + 7u) / 8u) * TT_BM_X_GROUP_STRIDE;
}

// The layer's CPU routes from the record: every (row, k) whose expert is one of the CPU ids, with the device's weight.
inline void build_routes(const BmLaneHdr &hdr, const uint16_t *ids, const LaneRowRoute *rr, std::vector<CpuLaneRoute> &out) {
    out.clear();
    if (hdr.top_k == 0u || hdr.top_k > TT_Q38_TOP_K || hdr.rows == 0u || hdr.rows > TT_BM_LANE_MAX_ROWS ||
        hdr.n_cpu > TT_BM_LANE_MAX_CPU) {
        throw std::runtime_error("CPU lane: a malformed record header (rows " + std::to_string(hdr.rows) + ", top_k " +
                                 std::to_string(hdr.top_k) + ", n_cpu " + std::to_string(hdr.n_cpu) + ")");
    }
    for (uint32_t r = 0u; r < hdr.rows; ++r) {
        float w[TT_Q38_TOP_K];
        route_weights(rr[r], hdr.top_k, w);
        for (uint32_t k = 0u; k < hdr.top_k; ++k) {
            const uint16_t e = rr[r].top_exp[k];
            for (uint32_t i = 0u; i < hdr.n_cpu; ++i)
                if (ids[i] == e) {
                    out.push_back({e, uint16_t(r), w[k]});
                    break;
                }
        }
    }
}

// Chip c's p3: [40 blk][rows][16] FP32 from out[rows][2560] (chip c holds hidden columns (c * 40 + blk) * 16 + l).
inline void split_p3(const float *out, uint32_t rows, uint32_t chip, float *p3) {
    for (uint32_t blk = 0u; blk < 40u; ++blk)
        for (uint32_t r = 0u; r < rows; ++r)
            std::memcpy(p3 + (size_t(blk) * rows + r) * 16u, out + size_t(r) * TT_Q38_DIM + (chip * 40u + blk) * 16u,
                        16u * sizeof(float));
}

// A layer's lane row (TT_BM_LANE_ROW_BYTES): pick[n] = misses the device pulls when it has n (here n - cpu_per_layer, at
// least 0) and the forced experts' mask.
inline void make_lane_row(uint32_t cpu_per_layer, const std::vector<uint16_t> &force, uint8_t row[TT_BM_LANE_ROW_BYTES]) {
    std::memset(row, 0, TT_BM_LANE_ROW_BYTES);
    for (uint32_t n = 0u; n < Q38_LANE_PICK_ENTRIES; ++n) row[n] = uint8_t((n > cpu_per_layer) ? (n - cpu_per_layer) : 0u);
    for (uint16_t e : force)
        if (e < TT_Q38_NUM_EXPERTS) row[Q38_LANE_FORCE_OFF + (e >> 3)] |= uint8_t(1u << (e & 7u));
}

struct CpuLaneOpts {
    bool cpu_from_env = false; // TT_Q38_CPU_LANE_CPU was given (else the engine picks N from the host-tier budget)
    bool enabled = false;           // TT_Q38_CPU_LANE=1
    uint32_t cpu_per_layer = 1u;    // TT_Q38_CPU_LANE_CPU: misses a layer hands to the CPU (B3-0: about one fits the window)
    std::vector<uint16_t> force;    // TT_Q38_CPU_LANE_FORCE="0-63,100": always the CPU's (the plumbing check)
    bool dram_record = false;       // TT_Q38_CPU_LANE_DRAM=1: the record in DRAM ch 0 read over BAR, no pinned host buffer
};

inline std::vector<uint16_t> parse_expert_set(const char *s) {
    std::vector<uint16_t> out;
    if (s == nullptr) return out;
    std::string t(s);
    size_t pos = 0u;
    while (pos < t.size()) {
        const size_t comma = t.find(',', pos);
        const std::string item = t.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        pos = (comma == std::string::npos) ? t.size() : comma + 1u;
        if (item.empty()) continue;
        const size_t dash = item.find('-');
        char *end = nullptr;
        const unsigned long a = std::strtoul(item.c_str(), &end, 10);
        unsigned long b = a;
        if (dash != std::string::npos) b = std::strtoul(item.c_str() + dash + 1u, &end, 10);
        if (end == nullptr || *end != '\0' || a > b || b >= TT_Q38_NUM_EXPERTS)
            throw std::runtime_error("TT_Q38_CPU_LANE_FORCE: bad item '" + item + "' (want e or a-b, 0..511)");
        for (unsigned long e = a; e <= b; ++e) out.push_back(uint16_t(e));
    }
    return out;
}

inline CpuLaneOpts opts_from_env() {
    CpuLaneOpts o{};
    const char *en = std::getenv("TT_Q38_CPU_LANE");
    o.enabled = en != nullptr && std::strcmp(en, "1") == 0;
    if (const char *c = std::getenv("TT_Q38_CPU_LANE_CPU")) {
        char *end = nullptr;
        const unsigned long v = std::strtoul(c, &end, 10);
        if (end == c || *end != '\0' || v > TT_BM_LANE_MAX_CPU)
            throw std::runtime_error("TT_Q38_CPU_LANE_CPU: want 0.." + std::to_string(TT_BM_LANE_MAX_CPU));
        o.cpu_per_layer = uint32_t(v);
        o.cpu_from_env = true;
    }
    o.force = parse_expert_set(std::getenv("TT_Q38_CPU_LANE_FORCE"));
    const char *dr = std::getenv("TT_Q38_CPU_LANE_DRAM");
    o.dram_record = dr != nullptr && std::strcmp(dr, "1") == 0;
    return o;
}

struct CpuLaneStats {
    uint64_t layers = 0u, routes = 0u, cpu_experts = 0u, failures = 0u;
    double host_us = 0.0;    // record seen -> p3 sequence word written
    double compute_us = 0.0; // inside the compute
};

} // namespace q38lane
