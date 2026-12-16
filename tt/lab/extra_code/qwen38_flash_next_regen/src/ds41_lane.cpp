// tt-strata Q-D D3-4: see ds41_lane.h. ggml's headers are system headers here (rules.py), so tt-lab's warnings stay on for this file.
#include "ds41_lane.h"

#include "ggml-cpu.h"
#include "ggml.h"

#include "ds41_fw.h"
#include "ds41_moe_math.h"

#include <stdexcept>
#include <thread>
#include <vector>

void ds41_dequant(uint32_t type, const void *src, float *dst, int64_t n) {
    const auto *tr = ggml_get_type_traits(ggml_type(type));
    if (tr == nullptr || tr->to_float == nullptr) {
        throw std::runtime_error("ds41_dequant: no to_float for ggml type " + std::to_string(type));
    }
    tr->to_float(src, dst, n);
}

namespace {

// rows [r0, r1) of a [rows][k] quantized matrix dotted with the quantized vector q
template<typename Fn>
void parallel_rows(uint32_t rows, uint32_t threads, const Fn &fn) {
    const uint32_t nt = threads == 0u ? 1u : threads;
    std::vector<std::thread> ts;
    for (uint32_t t = 0; t < nt; ++t) {
        const uint32_t r0 = rows * t / nt, r1 = rows * (t + 1u) / nt;
        ts.emplace_back([&fn, r0, r1]() { fn(r0, r1); });
    }
    for (auto &t : ts) {
        t.join();
    }
}

} // namespace

void ds41_lane_expert(const Ds41LaneExpert &e, const float *x, float wt, float lim, float *y, uint32_t threads) {
    constexpr int64_t D = TT_DS41_DIM, I = TT_DS41_MOE_INTER;
    ggml_cpu_init();
    const auto *t13 = ggml_get_type_traits_cpu(ggml_type(e.t13));
    const auto *t2 = ggml_get_type_traits_cpu(ggml_type(e.t2));
    if (t13 == nullptr || t13->vec_dot == nullptr || t2 == nullptr || t2->vec_dot == nullptr) {
        throw std::runtime_error("ds41_lane_expert: no vec_dot for an expert type");
    }
    const size_t row13 = ggml_row_size(ggml_type(e.t13), D), row2 = ggml_row_size(ggml_type(e.t2), I);
    std::vector<uint8_t> xq(ggml_row_size(t13->vec_dot_type, D));
    ggml_get_type_traits_cpu(t13->vec_dot_type)->from_float(x, xq.data(), D);
    std::vector<float> h(I);
    parallel_rows(uint32_t(I), threads, [&](uint32_t r0, uint32_t r1) {
        for (uint32_t r = r0; r < r1; ++r) {
            float g = 0.0f, u = 0.0f;
            const uint8_t *p1 = e.w1 + r * row13, *p3 = e.w3 + r * row13;
            if (e.part) {
                p1 = e.part[r / TT_DS41_INTER_CHIP] + (r % TT_DS41_INTER_CHIP) * row13;
                p3 = p1 + TT_DS41_INTER_CHIP * row13;
            }
            t13->vec_dot(int(D), &g, 0, p1, 0, xq.data(), 0, 1);
            t13->vec_dot(int(D), &u, 0, p3, 0, xq.data(), 0, 1);
            h[r] = ds41_swiglu(g, u, lim) * wt;
        }
    });
    std::vector<uint8_t> hq(ggml_row_size(t2->vec_dot_type, I));
    ggml_get_type_traits_cpu(t2->vec_dot_type)->from_float(h.data(), hq.data(), I);
    parallel_rows(uint32_t(D), threads, [&](uint32_t r0, uint32_t r1) {
        for (uint32_t r = r0; r < r1; ++r) {
            float o = 0.0f;
            const uint8_t *p2 = e.part ? e.part[r / TT_DS41_DIM_CHIP] + 2u * TT_DS41_INTER_CHIP * row13 + (r % TT_DS41_DIM_CHIP) * row2
                                       : e.w2 + r * row2;
            t2->vec_dot(int(I), &o, 0, p2, 0, hq.data(), 0, 1);
            y[r] = y[r] + o;
        }
    });
}
