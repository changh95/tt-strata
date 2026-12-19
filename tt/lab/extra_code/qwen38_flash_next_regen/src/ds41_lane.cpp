// tt-strata Q-D D3-4: see ds41_lane.h. ggml's headers are system headers here (rules.py), so tt-lab's warnings stay on for this file.
#include "ds41_lane.h"

#include "ggml-cpu.h"
#include "ggml.h"

#include "ds41_fw.h"
#include "ds41_moe_math.h"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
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

// ------------------------------------------------------------------------------------------------------------------- D5-2: the pool
struct Ds41LanePool {
    uint32_t nt = 1u;                               // compute threads in all (the caller is thread 0)
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<uint64_t> gen{0u};                   // a new job's generation
    std::atomic<uint32_t> done{0u};                  // workers done with the current job
    std::atomic<bool> quit{false};
    const std::function<void(uint32_t, uint32_t)> *job = nullptr;   // (thread, threads)

    void worker(uint32_t t) {
        uint64_t seen = 0u;
        for (;;) {
            uint64_t g = gen.load(std::memory_order_acquire);
            for (uint32_t spin = 0u; g == seen && spin < 20000u; ++spin) {   // about 50-100 us of spinning, then sleep
                g = gen.load(std::memory_order_acquire);
            }
            if (g == seen) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return gen.load(std::memory_order_acquire) != seen || quit.load(); });
                g = gen.load(std::memory_order_acquire);
            }
            if (quit.load()) return;
            seen = g;
            (*job)(t, nt);
            done.fetch_add(1u, std::memory_order_acq_rel);
        }
    }

    // fn(t, nt) on every thread (the caller runs t = 0); returns when all are done
    void run(const std::function<void(uint32_t, uint32_t)> &fn) {
        if (nt == 1u) {
            fn(0u, 1u);
            return;
        }
        job = &fn;
        done.store(0u, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
            gen.fetch_add(1u, std::memory_order_acq_rel);
        }
        cv.notify_all();
        fn(0u, nt);
        while (done.load(std::memory_order_acquire) != nt - 1u) {
        }
        job = nullptr;
    }
};

Ds41LanePool *ds41_lane_pool_create(uint32_t threads) {
    auto *p = new Ds41LanePool();
    p->nt = threads == 0u ? 1u : threads;
    for (uint32_t t = 1u; t < p->nt; ++t) p->workers.emplace_back([p, t] { p->worker(t); });
    return p;
}

void ds41_lane_pool_destroy(Ds41LanePool *pool) {
    if (!pool) return;
    {
        std::lock_guard<std::mutex> lk(pool->mu);
        pool->quit.store(true);
    }
    pool->cv.notify_all();
    for (auto &w : pool->workers) w.join();
    delete pool;
}

void ds41_lane_layer(Ds41LanePool *pool, const Ds41LaneExpert *e, const float *wt, uint32_t n, const float *x, float lim, float *y) {
    constexpr int64_t D = TT_DS41_DIM, I = TT_DS41_MOE_INTER;
    if (n == 0u) return;
    static std::once_flag init;
    std::call_once(init, [] { ggml_cpu_init(); });
    const auto *t13 = ggml_get_type_traits_cpu(ggml_type(e[0].t13));
    const auto *t2 = ggml_get_type_traits_cpu(ggml_type(e[0].t2));
    for (uint32_t i = 0; i < n; ++i) {
        if (e[i].t13 != e[0].t13 || e[i].t2 != e[0].t2) throw std::runtime_error("ds41_lane_layer: experts of one layer differ in type");
    }
    if (t13 == nullptr || t13->vec_dot == nullptr || t2 == nullptr || t2->vec_dot == nullptr) {
        throw std::runtime_error("ds41_lane_layer: no vec_dot for an expert type");
    }
    const size_t row13 = ggml_row_size(ggml_type(e[0].t13), D), row2 = ggml_row_size(ggml_type(e[0].t2), I);
    const size_t xq_b = ggml_row_size(t13->vec_dot_type, D), hq_b = ggml_row_size(t2->vec_dot_type, I);
    thread_local std::vector<uint8_t> xq, hq;
    thread_local std::vector<float> h;
    xq.resize(xq_b);
    hq.resize(size_t(n) * hq_b);
    h.resize(size_t(n) * I);
    ggml_get_type_traits_cpu(t13->vec_dot_type)->from_float(x, xq.data(), D);
    const uint8_t *xqp = xq.data();
    float *hp = h.data();
    const uint32_t rows_a = n * uint32_t(I);
    const std::function<void(uint32_t, uint32_t)> phase_a = [&](uint32_t t, uint32_t nt) {      // w1 / w3 rows of all n experts
        const uint32_t r0 = rows_a * t / nt, r1 = rows_a * (t + 1u) / nt;
        for (uint32_t q = r0; q < r1; ++q) {
            const uint32_t j = q / uint32_t(I), r = q % uint32_t(I);
            const Ds41LaneExpert &ex = e[j];
            float g = 0.0f, u = 0.0f;
            const uint8_t *p1 = ex.w1 + r * row13, *p3 = ex.w3 + r * row13;
            if (ex.part) {
                p1 = ex.part[r / TT_DS41_INTER_CHIP] + (r % TT_DS41_INTER_CHIP) * row13;
                p3 = p1 + TT_DS41_INTER_CHIP * row13;
            }
            t13->vec_dot(int(D), &g, 0, p1, 0, xqp, 0, 1);
            t13->vec_dot(int(D), &u, 0, p3, 0, xqp, 0, 1);
            hp[size_t(j) * I + r] = ds41_swiglu(g, u, lim) * wt[j];
        }
    };
    pool->run(phase_a);
    const auto *qh = ggml_get_type_traits_cpu(t2->vec_dot_type);
    for (uint32_t j = 0; j < n; ++j) qh->from_float(hp + size_t(j) * I, hq.data() + size_t(j) * hq_b, I);
    const uint8_t *hqp = hq.data();
    const std::function<void(uint32_t, uint32_t)> phase_b = [&](uint32_t t, uint32_t nt) {      // w2 rows, each summing n terms in order
        const uint32_t r0 = uint32_t(D) * t / nt, r1 = uint32_t(D) * (t + 1u) / nt;
        for (uint32_t r = r0; r < r1; ++r) {
            for (uint32_t j = 0; j < n; ++j) {
                const Ds41LaneExpert &ex = e[j];
                float o = 0.0f;
                const uint8_t *p2 = ex.part ? ex.part[r / TT_DS41_DIM_CHIP] + 2u * TT_DS41_INTER_CHIP * row13 + (r % TT_DS41_DIM_CHIP) * row2
                                            : ex.w2 + r * row2;
                t2->vec_dot(int(I), &o, 0, p2, 0, hqp + size_t(j) * hq_b, 0, 1);
                y[r] = y[r] + o;
            }
        }
    };
    pool->run(phase_b);
}
