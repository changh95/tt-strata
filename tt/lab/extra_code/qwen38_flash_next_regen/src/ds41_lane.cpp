// tt-strata Q-D D3-4: see ds41_lane.h. ggml's headers are system headers here (rules.py), so tt-lab's warnings stay on for this file.
#include "ds41_lane.h"

#include "ggml-cpu.h"
#include "ggml.h"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"

#include "ds41_fw.h"
#include "ds41_moe_math.h"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
static inline void ds41_cpu_pause() { _mm_pause(); }
static inline void ds41_prefetch_r(const void *p) { _mm_prefetch(reinterpret_cast<const char *>(p), _MM_HINT_T0); }
#else
static inline void ds41_cpu_pause() {}
static inline void ds41_prefetch_r(const void *) {}
#endif

void ds41_dequant(uint32_t type, const void *src, float *dst, int64_t n) {
    const auto *tr = ggml_get_type_traits(ggml_type(type));
    if (tr == nullptr || tr->to_float == nullptr) {
        throw std::runtime_error("ds41_dequant: no to_float for ggml type " + std::to_string(type));
    }
    tr->to_float(src, dst, n);
}

size_t ds41_ggml_row_bytes(uint32_t type, int64_t n) {
    const auto *tr = ggml_get_type_traits(ggml_type(type));
    if (tr == nullptr || tr->blck_size <= 0 || tr->type_size == 0u) {
        throw std::runtime_error("ds41_ggml_row_bytes: unsupported ggml type " + std::to_string(type));
    }
    return ggml_row_size(ggml_type(type), n);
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

// ------------------------------------------------------------------------------------------------------------------- D5-2 / Phase 3: lock-free spin pool
struct Ds41LanePool {
    uint32_t nt = 1u;                               // compute threads in all (the caller is thread 0)
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv;
    alignas(64) std::atomic<uint64_t> gen{0u};       // a new job's generation
    alignas(64) std::atomic<uint32_t> done{0u};      // workers done with the current job
    alignas(64) std::atomic<uint32_t> sleeping{0u};  // workers currently asleep on cv (seq_cst Dekker handoff)
    std::atomic<bool> quit{false};
    void (*fn_ptr)(uint32_t, uint32_t, void *) = nullptr;
    void *fn_ctx = nullptr;

    void worker(uint32_t t) {
        uint64_t seen = 0u;
        for (;;) {
            uint64_t g = gen.load(std::memory_order_acquire);
            for (uint32_t spin = 0u; g == seen && spin < 200000u; ++spin) {   // ~1 ms lock-free spin across all 40 layers of a token
                ds41_cpu_pause();
                g = gen.load(std::memory_order_acquire);
            }
            if (g == seen) {
                std::unique_lock<std::mutex> lk(mu);
                sleeping.fetch_add(1u, std::memory_order_seq_cst);
                cv.wait(lk, [&] { return gen.load(std::memory_order_seq_cst) != seen || quit.load(std::memory_order_acquire); });
                sleeping.fetch_sub(1u, std::memory_order_seq_cst);
                g = gen.load(std::memory_order_acquire);
            }
            if (quit.load(std::memory_order_acquire)) return;
            seen = g;
            fn_ptr(t, nt, fn_ctx);
            done.fetch_add(1u, std::memory_order_release);
        }
    }

    // fn(t, nt, ctx) on every thread (the caller runs t = 0); lock-free dispatch while workers are warm
    void run_raw(void (*fn)(uint32_t, uint32_t, void *), void *ctx) {
        if (nt == 1u) {
            fn(0u, 1u, ctx);
            return;
        }
        fn_ptr = fn;
        fn_ctx = ctx;
        done.store(0u, std::memory_order_relaxed);
        gen.fetch_add(1u, std::memory_order_seq_cst);
        if (sleeping.load(std::memory_order_seq_cst) != 0u) {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_all();
        }
        fn(0u, nt, ctx);
        while (done.load(std::memory_order_acquire) != nt - 1u) {
            ds41_cpu_pause();
        }
        fn_ptr = nullptr;
        fn_ctx = nullptr;
    }

    template<typename Fn>
    void run(const Fn &fn) {
        run_raw([](uint32_t t, uint32_t n, void *c) { (*static_cast<const Fn *>(c))(t, n); }, const_cast<void *>(static_cast<const void *>(&fn)));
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
        pool->quit.store(true, std::memory_order_release);
    }
    pool->cv.notify_all();
    for (auto &w : pool->workers) w.join();
    delete pool;
}

void ds41_lane_pool_run(Ds41LanePool *pool, void (*fn)(uint32_t t, uint32_t nt, void *ctx), void *ctx) {
    if (!pool) {
        fn(0u, 1u, ctx);
        return;
    }
    pool->run_raw(fn, ctx);
}

void ds41_lane_layer(Ds41LanePool *pool, const Ds41LaneExpert *e, const float *wt, uint32_t n, const float *x, float lim, float *y) {
    namespace scpu = strata::kernels::cpu;
    constexpr int64_t D = TT_DS41_DIM, I = TT_DS41_MOE_INTER;
    if (n == 0u) return;
    static std::once_flag init;
    std::call_once(init, [] { ggml_cpu_init(); });
    const int ty13 = int(e[0].t13), ty2 = int(e[0].t2);
    const auto *t13 = ggml_get_type_traits_cpu(ggml_type(ty13));
    const auto *t2 = ggml_get_type_traits_cpu(ggml_type(ty2));
    for (uint32_t i = 0; i < n; ++i) {
        if (e[i].t13 != e[0].t13 || e[i].t2 != e[0].t2) throw std::runtime_error("ds41_lane_layer: experts of one layer differ in type");
    }
    if (t13 == nullptr || t13->vec_dot == nullptr || t2 == nullptr || t2->vec_dot == nullptr) {
        throw std::runtime_error("ds41_lane_layer: no vec_dot for an expert type");
    }
    const bool avx512 = scpu::cpu_avx512_ok();
    const bool avx2 = scpu::cpu_avx2_ok();
    const int isa13 = (avx512 && scpu::iq512x_supported(ty13)) ? 512 : ((avx2 && scpu::iq256x_supported(ty13)) ? 256 : 0);
    const int isa2 = (avx512 && scpu::iq512x_supported(ty2)) ? 512 : ((avx2 && scpu::iq256x_supported(ty2)) ? 256 : 0);
    const size_t row13 = ggml_row_size(ggml_type(ty13), D), row2 = ggml_row_size(ggml_type(ty2), I);
    const size_t xq_b = ggml_row_size(t13->vec_dot_type, D), hq_b = ggml_row_size(t2->vec_dot_type, I);
    thread_local std::vector<uint8_t> xq, hq;
    thread_local std::vector<float> h;
    if (xq.size() < xq_b) xq.resize(xq_b);
    if (hq.size() < size_t(n) * hq_b) hq.resize(size_t(n) * hq_b);
    if (h.size() < size_t(n) * I) h.resize(size_t(n) * I);
    if (avx2 && t13->vec_dot_type == GGML_TYPE_Q8_K) {
        scpu::q8k_quant_avx2(x, xq.data(), D);
    } else {
        ggml_get_type_traits_cpu(t13->vec_dot_type)->from_float(x, xq.data(), D);
    }
    const void *xqp = xq.data();
    float *hp = h.data();
    auto dot_span = [&](int isa, int ty, const auto *tr, const uint8_t *w, size_t rb, int k, const void *act, float *out, int cnt) {
        if (isa == 512) {
            scpu::iq512x_rows(ty, w, rb, k, &act, 1, &out, 0, cnt);
        } else if (isa == 256) {
            scpu::iq256x_rows(ty, w, rb, k, &act, 1, &out, 0, cnt);
        } else {
            for (int i = 0; i < cnt; ++i) {
                tr->vec_dot(k, &out[i], 0, w + size_t(i) * rb, 0, act, 0, 1);
            }
        }
    };
    const uint32_t rows_a = n * uint32_t(I);
    auto phase_a = [&](uint32_t t, uint32_t nt) {      // w1 / w3 rows of all n experts via AVX-512 iq512x_rows (bit-exact to ggml vec_dot)
        const uint32_t q0 = rows_a * t / nt, q1 = rows_a * (t + 1u) / nt;
        float gbuf[256], ubuf[256];
        uint32_t q = q0;
        while (q < q1) {
            const uint32_t j = q / uint32_t(I), r = q % uint32_t(I);
            const Ds41LaneExpert &ex = e[j];
            uint32_t lim_r = std::min<uint32_t>(uint32_t(I), r + (q1 - q));
            if (ex.part) {
                const uint32_t c_end = (r / TT_DS41_INTER_CHIP + 1u) * TT_DS41_INTER_CHIP;
                lim_r = std::min(lim_r, c_end);
            }
            const uint32_t cnt = std::min<uint32_t>(256u, lim_r - r);
            const uint8_t *p1 = ex.part ? (ex.part[r / TT_DS41_INTER_CHIP] + (r % TT_DS41_INTER_CHIP) * row13) : (ex.w1 + r * row13);
            const uint8_t *p3 = ex.part ? (p1 + TT_DS41_INTER_CHIP * row13) : (ex.w3 + r * row13);
            dot_span(isa13, ty13, t13, p1, row13, int(D), xqp, gbuf, int(cnt));
            dot_span(isa13, ty13, t13, p3, row13, int(D), xqp, ubuf, int(cnt));
            float *dst = hp + size_t(j) * I + r;
            const float wj = wt[j];
            for (uint32_t k = 0u; k < cnt; ++k) {
                dst[k] = ds41_swiglu(gbuf[k], ubuf[k], lim) * wj;
            }
            q += cnt;
        }
    };
    pool->run(phase_a);
    const auto *qh = ggml_get_type_traits_cpu(t2->vec_dot_type);
    for (uint32_t j = 0; j < n; ++j) {
        if (avx2 && t2->vec_dot_type == GGML_TYPE_Q8_K) {
            scpu::q8k_quant_avx2(hp + size_t(j) * I, hq.data() + size_t(j) * hq_b, I);
        } else {
            qh->from_float(hp + size_t(j) * I, hq.data() + size_t(j) * hq_b, I);
        }
    }
    const uint8_t *hqp = hq.data();
    // Phase 3: j-outer, r-inner via AVX-512 iq512x_rows; exact same addition order on y[r] (bit-exact to ggml vec_dot)
    auto phase_b = [&](uint32_t t, uint32_t nt) {
        const uint32_t r0 = uint32_t(D) * t / nt, r1 = uint32_t(D) * (t + 1u) / nt;
        float obuf[256];
        for (uint32_t j = 0u; j < n; ++j) {
            const Ds41LaneExpert &ex = e[j];
            const void *hj = hqp + size_t(j) * hq_b;
            uint32_t r = r0;
            while (r < r1) {
                uint32_t lim_r = r1;
                if (ex.part) {
                    const uint32_t c_end = (r / TT_DS41_DIM_CHIP + 1u) * TT_DS41_DIM_CHIP;
                    lim_r = std::min(lim_r, c_end);
                }
                const uint32_t cnt = std::min<uint32_t>(256u, lim_r - r);
                const uint8_t *p2 = ex.part
                                        ? (ex.part[r / TT_DS41_DIM_CHIP] + 2u * TT_DS41_INTER_CHIP * row13 + (r % TT_DS41_DIM_CHIP) * row2)
                                        : (ex.w2 + r * row2);
                dot_span(isa2, ty2, t2, p2, row2, int(I), hj, obuf, int(cnt));
                for (uint32_t k = 0u; k < cnt; ++k) {
                    y[r + k] = y[r + k] + obuf[k];
                }
                r += cnt;
            }
        }
    };
    pool->run(phase_b);
}
