// tt-strata Q-D D3-4: see ds41_lane.h. ggml's headers are system headers here (rules.py), so tt-lab's warnings stay on for this file.
#include "ds41_lane.h"

#include "ggml-cpu.h"
#include "ggml.h"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"

#include "ds41_fw.h"
#include "ds41_moe_math.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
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

constexpr uint32_t kDs41QkK = 256u;
constexpr uint32_t kDs41Iq1mPreStride = 64u;   // int16_t 4-element sums per 256-element Q8_K block (128 B = 2 cache lines)
constexpr uint32_t kDs41CacheLineFloats = 16u; // 64 bytes / sizeof(float)

static_assert(TT_DS41_MOE_INTER % kDs41QkK == 0u);
static_assert(TT_DS41_DIM % kDs41QkK == 0u);
static_assert(TT_DS41_DIM % kDs41CacheLineFloats == 0u);

#if defined(__x86_64__) || defined(_M_X64)
#define DS41_AVX512_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,bmi2,f16c,fma,tune=znver4")))

struct Ds41BlockQ8K {
    float   d;
    int8_t  qs[kDs41QkK];
    int16_t bsums[kDs41QkK / 16u];
};
static_assert(sizeof(Ds41BlockQ8K) == 292u);

alignas(64) uint64_t g_iq1s_grid[2048];

alignas(64) constexpr int16_t kIq1mSidx[4][32] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4,  8,  8,  8,  8,  8,  8,  8,  8, 12, 12, 12, 12, 12, 12, 12, 12},
    {1, 1, 1, 1, 1, 1, 1, 1, 5, 5, 5, 5, 5, 5, 5, 5,  9,  9,  9,  9,  9,  9,  9,  9, 13, 13, 13, 13, 13, 13, 13, 13},
    {2, 2, 2, 2, 2, 2, 2, 2, 6, 6, 6, 6, 6, 6, 6, 6, 10, 10, 10, 10, 10, 10, 10, 10, 14, 14, 14, 14, 14, 14, 14, 14},
    {3, 3, 3, 3, 3, 3, 3, 3, 7, 7, 7, 7, 7, 7, 7, 7, 11, 11, 11, 11, 11, 11, 11, 11, 15, 15, 15, 15, 15, 15, 15, 15},
};

// Permute tables mapping the 16 decoded block scales `sctab` into the interleaved (l, l+8) layout for
// deferred delta-dot accumulation (it=0,1 in kIq1mS2Idx[0]; it=2,3 in kIq1mS2Idx[1]).
alignas(64) constexpr int16_t kIq1mS2Idx[2][32] = {
    {0,  8, 0,  8, 0,  8, 0,  8, 4, 12, 4, 12, 4, 12, 4, 12,
     1,  9, 1,  9, 1,  9, 1,  9, 5, 13, 5, 13, 5, 13, 5, 13},
    {2, 10, 2, 10, 2, 10, 2, 10, 6, 14, 6, 14, 6, 14, 6, 14,
     3, 11, 3, 11, 3, 11, 3, 11, 7, 15, 7, 15, 7, 15, 7, 15},
};

const int g_iq1m_prefetch = [] {
    const char *v = std::getenv("STRATA_IQ_PREFETCH");
    return v != nullptr ? std::atoi(v) : 2048;
}();

DS41_AVX512_TARGET __attribute__((always_inline)) inline uint32_t ds41_u32(const uint8_t *p) {
    uint32_t v;
    std::memcpy(&v, p, 4u);
    return v;
}

DS41_AVX512_TARGET __attribute__((always_inline)) inline uint64_t ds41_u64(const uint8_t *p) {
    uint64_t v;
    std::memcpy(&v, p, 8u);
    return v;
}

inline int16_t *ds41_align64_i16(std::vector<int16_t> &buf, size_t count) {
    const size_t need = count + 32u;
    if (buf.size() < need) buf.resize(need);
    const uintptr_t raw = reinterpret_cast<uintptr_t>(buf.data());
    const uintptr_t aligned = (raw + 63u) & ~uintptr_t(63u);
    return reinterpret_cast<int16_t *>(aligned);
}

DS41_AVX512_TARGET __attribute__((always_inline)) inline float ds41_h2f(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

DS41_AVX512_TARGET __attribute__((always_inline)) inline __m256i ds41_fold256(__m512i a) {
    return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
}

DS41_AVX512_TARGET __attribute__((always_inline)) inline float ds41_hsum8_ggml(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// Precompute 64 interleaved 4-element int16 sums (128 B) for one 256-element Q8_K block:
// for each 64-weight chunk it=0..3, stores (S4(it, l), S4(it, l+8)) for l=0..7 so the
// block's delta dot folds to ggml's exact 8 int32 lanes in just 2 vpdpwssd instructions.
DS41_AVX512_TARGET void ds41_iq1m_pre_block_avx512(const Ds41BlockQ8K *blk, int16_t *dst) {
    const __m512i one8 = _mm512_set1_epi8(1);
    const __m512i one16 = _mm512_set1_epi16(1);
    for (int it = 0; it < 4; ++it) {
        const __m512i q8 = _mm512_loadu_epi8(static_cast<const void *>(blk->qs + 64 * it));
        const __m512i p2 = _mm512_maddubs_epi16(one8, q8);
        const __m256i s4 = _mm512_cvtepi32_epi16(_mm512_madd_epi16(p2, one16));
        const __m128i lo = _mm256_castsi256_si128(s4);
        const __m128i hi = _mm256_extracti128_si256(s4, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + 16 * it), _mm_unpacklo_epi16(lo, hi));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + 16 * it + 8), _mm_unpackhi_epi16(lo, hi));
    }
}

DS41_AVX512_TARGET void ds41_iq1m_pre_avx512(const void *xq_void, int nb, int16_t *dst) {
    const auto *y = static_cast<const Ds41BlockQ8K *>(xq_void);
    for (int i = 0; i < nb; ++i) {
        ds41_iq1m_pre_block_avx512(&y[i], dst + static_cast<size_t>(i) * kDs41Iq1mPreStride);
    }
}

// Extract the 32-bit delta-sign mask for two consecutive 64-weight chunks (64 bits of qh) in interleaved (l, l+8) order.
DS41_AVX512_TARGET __attribute__((always_inline)) inline __mmask32 ds41_iq1m_s2_dneg(uint64_t qh64) {
    const uint32_t sb = static_cast<uint32_t>(_pext_u64(qh64, 0x8888888888888888ULL));
    const uint32_t lo_g = (sb & 0x0Fu) | ((sb >> 4) & 0xF0u);
    const uint32_t hi_g = ((sb >> 4) & 0x0Fu) | ((sb >> 8) & 0xF0u);
    return static_cast<__mmask32>((_pdep_u32(lo_g, 0x11111111u) * 5u) | (_pdep_u32(hi_g, 0x11111111u) * 10u));
}

// Spill-free AVX-512 IQ1_M (type 29) multi-token dot for NT in {1, 2, 3} (row-outer; y + P + grid <= 41 KiB < 48 KiB L1d).
// Bit-for-bit identical to ggml's vec_dot_iq1_m_q8_K and upstream iq512x_rows(29, ...):
//   - Precomputed 4-element sums `P` (128 B/block, read-only across threads) defer the delta dot `s2`
//     until after the 4 grid-decode steps, removing `NT` ZMM accumulators from the inner loop.
//   - Live ZMMs stay <= 3*NT + 6 (<= 15 for NT <= 3) -> literally ZERO vector stack ops!
template<int NT, bool DoPrefetch>
__attribute__((noinline)) DS41_AVX512_TARGET void ds41_iq1m_rows_core(
    const uint8_t *__restrict w, size_t rb, int nb,
    const Ds41BlockQ8K *const *__restrict y, const int16_t *const *__restrict P,
    float *const *__restrict out, int r0, int r1, int pf) {
    const __m256i mask = _mm256_set1_epi16(0x7);
    const __m256i mone = _mm256_set1_epi16(1);
    const __m256i scales_shift = _mm256_set_epi64x(9, 6, 3, 0);
    const __m512i zero = _mm512_setzero_si512();

    const Ds41BlockQ8K *const y0 = y[0];
    const Ds41BlockQ8K *const y1 = NT > 1 ? y[1] : nullptr;
    const Ds41BlockQ8K *const y2 = NT > 2 ? y[2] : nullptr;
    const int16_t *const p0 = P[0];
    const int16_t *const p1 = NT > 1 ? P[1] : nullptr;
    const int16_t *const p2 = NT > 2 ? P[2] : nullptr;
    float *const o0 = out[0];
    float *const o1 = NT > 1 ? out[1] : nullptr;
    float *const o2 = NT > 2 ? out[2] : nullptr;

    for (int r = r0; r < r1; ++r) {
        __m256 a1[NT], a2[NT];
        for (int t = 0; t < NT; ++t) {
            a1[t] = _mm256_setzero_ps();
            a2[t] = _mm256_setzero_ps();
        }
        const uint8_t *row = w + static_cast<size_t>(r) * rb;
        for (int i = 0; i < nb; ++i) {
            const uint8_t *blk = row + static_cast<size_t>(i) * 56u;
            const uint8_t *qs = blk;
            const uint8_t *qh = blk + 32;
            const uint8_t *scb = blk + 48;
            if constexpr (DoPrefetch) {
                _mm_prefetch(reinterpret_cast<const char *>(blk + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(blk + pf + 64), _MM_HINT_T0);
            }
            const uint64_t sc64 = ds41_u64(scb);
            const uint16_t d16 = static_cast<uint16_t>(_pext_u64(sc64, 0xf000f000f000f000ULL));
            __m256i scales = _mm256_set1_epi64x(static_cast<long long>(sc64));
            scales = _mm256_srlv_epi64(scales, scales_shift);
            scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);
            const __m512i sctab = _mm512_castsi256_si512(scales);

            __m512i s1[NT];
            for (int t = 0; t < NT; ++t) s1[t] = zero;

            auto step_it = [&](int it) __attribute__((always_inline)) {
                const uint32_t qh32 = ds41_u32(qh + 4 * it);
                const uint64_t idx_lo = _pdep_u64(ds41_u32(qs + 8 * it), 0x00ff00ff00ff00ffULL) |
                                        _pdep_u64(qh32 & 0x7777u, 0x0f000f000f000f00ULL);
                const __m256i g_lo = _mm256_set_epi64x(
                    static_cast<long long>(g_iq1s_grid[idx_lo >> 48]),
                    static_cast<long long>(g_iq1s_grid[(idx_lo >> 32) & 0xFFFFu]),
                    static_cast<long long>(g_iq1s_grid[(idx_lo >> 16) & 0xFFFFu]),
                    static_cast<long long>(g_iq1s_grid[idx_lo & 0xFFFFu]));
                const uint64_t idx_hi = _pdep_u64(ds41_u32(qs + 8 * it + 4), 0x00ff00ff00ff00ffULL) |
                                        _pdep_u64((qh32 >> 16) & 0x7777u, 0x0f000f000f000f00ULL);
                const __m256i g_hi = _mm256_set_epi64x(
                    static_cast<long long>(g_iq1s_grid[idx_hi >> 48]),
                    static_cast<long long>(g_iq1s_grid[(idx_hi >> 32) & 0xFFFFu]),
                    static_cast<long long>(g_iq1s_grid[(idx_hi >> 16) & 0xFFFFu]),
                    static_cast<long long>(g_iq1s_grid[idx_hi & 0xFFFFu]));
                const __m512i g = _mm512_inserti64x4(_mm512_castsi256_si512(g_lo), g_hi, 1);
                const __m512i sidx_it = _mm512_load_si512(static_cast<const void *>(kIq1mSidx[it]));
                const __m512i sc = _mm512_permutexvar_epi16(sidx_it, sctab);
                const __m512i ag = _mm512_abs_epi8(g);
                const __mmask64 gneg = _mm512_movepi8_mask(g);
                auto acc_tok = [&](const Ds41BlockQ8K *yt_ptr, __m512i &s1_acc) __attribute__((always_inline)) {
                    const __m512i q8 = _mm512_loadu_epi8(static_cast<const void *>(yt_ptr[i].qs + 64 * it));
                    const __m512i ys = _mm512_mask_sub_epi8(q8, gneg, zero, q8);
                    s1_acc = _mm512_dpwssd_epi32(s1_acc, _mm512_maddubs_epi16(ag, ys), sc);
                };
                acc_tok(y0, s1[0]);
                if constexpr (NT > 1) acc_tok(y1, s1[1]);
                if constexpr (NT > 2) acc_tok(y2, s1[2]);
            };
            step_it(0);
            step_it(1);
            step_it(2);
            step_it(3);

            // Deferred delta dot: build signed scales for (it=0,1) and (it=2,3) once, then 2 fused vpdpwssd per token.
            const __m512i sc0 = _mm512_permutexvar_epi16(_mm512_load_si512(static_cast<const void *>(kIq1mS2Idx[0])), sctab);
            const __m512i sc1 = _mm512_permutexvar_epi16(_mm512_load_si512(static_cast<const void *>(kIq1mS2Idx[1])), sctab);
            const __m512i ssc0 = _mm512_mask_sub_epi16(sc0, ds41_iq1m_s2_dneg(ds41_u64(qh)), zero, sc0);
            const __m512i ssc1 = _mm512_mask_sub_epi16(sc1, ds41_iq1m_s2_dneg(ds41_u64(qh + 8)), zero, sc1);
            const float dx = ds41_h2f(d16);
            const size_t p_off = static_cast<size_t>(i) * kDs41Iq1mPreStride;

            auto finish_tok = [&](const Ds41BlockQ8K *yt_ptr, const int16_t *pt_ptr,
                                  __m512i s1_acc, __m256 &a1_acc, __m256 &a2_acc) __attribute__((always_inline)) {
                __m512i s2_acc = _mm512_dpwssd_epi32(zero, ssc0, _mm512_loadu_epi32(static_cast<const void *>(pt_ptr + p_off)));
                s2_acc = _mm512_dpwssd_epi32(s2_acc, ssc1, _mm512_loadu_epi32(static_cast<const void *>(pt_ptr + p_off + 32u)));
                const __m256 d = _mm256_set1_ps(yt_ptr[i].d * dx);
                a1_acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(ds41_fold256(s1_acc)), a1_acc);
                a2_acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(ds41_fold256(s2_acc)), a2_acc);
            };
            finish_tok(y0, p0, s1[0], a1[0], a2[0]);
            if constexpr (NT > 1) finish_tok(y1, p1, s1[1], a1[1], a2[1]);
            if constexpr (NT > 2) finish_tok(y2, p2, s1[2], a1[2], a2[2]);
        }
        o0[r] = std::fmaf(0.125f, ds41_hsum8_ggml(a2[0]), ds41_hsum8_ggml(a1[0]));
        if constexpr (NT > 1) o1[r] = std::fmaf(0.125f, ds41_hsum8_ggml(a2[1]), ds41_hsum8_ggml(a1[1]));
        if constexpr (NT > 2) o2[r] = std::fmaf(0.125f, ds41_hsum8_ggml(a2[2]), ds41_hsum8_ggml(a1[2]));
    }
}

// L1d-resident K-block-outer IQ1_M multi-token dot for NT in {4..8}:
// Processes kRows=8 rows per K-block `i` so only ONE block of activations (`NT * (292 + 128) <= 3.3 KiB`)
// + `g_iq1s_grid` (16 KiB) + `acc` (<= 4 KiB) stays hot in L1d (<= 23 KiB << 48 KiB L1d even under 2-way SMT!).
// Live ZMMs in the inner grid loop stay <= NT + 6 (<= 14 even at NT=8) -> ZERO ZMM register spills!
// Processes blocks i=0..nb-1 in exact ascending order -> 100% bit-for-bit identical to ggml's vec_dot_iq1_m_q8_K.
template<int NT, bool DoPrefetch>
__attribute__((noinline)) DS41_AVX512_TARGET void ds41_iq1m_rows_core_wide(
    const uint8_t *__restrict w, size_t rb, int nb,
    const Ds41BlockQ8K *const *__restrict y, const int16_t *const *__restrict P,
    float *const *__restrict out, int r0, int r1) {
    constexpr int kRows = 8;
    const __m256i mask = _mm256_set1_epi16(0x7);
    const __m256i mone = _mm256_set1_epi16(1);
    const __m256i scales_shift = _mm256_set_epi64x(9, 6, 3, 0);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i sidx0 = _mm512_load_si512(static_cast<const void *>(kIq1mSidx[0]));
    const __m512i sidx1 = _mm512_load_si512(static_cast<const void *>(kIq1mSidx[1]));
    const __m512i sidx2 = _mm512_load_si512(static_cast<const void *>(kIq1mSidx[2]));
    const __m512i sidx3 = _mm512_load_si512(static_cast<const void *>(kIq1mSidx[3]));
    const __m512i s2idx0 = _mm512_load_si512(static_cast<const void *>(kIq1mS2Idx[0]));
    const __m512i s2idx1 = _mm512_load_si512(static_cast<const void *>(kIq1mS2Idx[1]));

    alignas(64) float acc1[kRows][NT][8];
    alignas(64) float acc2[kRows][NT][8];
    for (int rg = r0; rg < r1; rg += kRows) {
        const int rr = (rg + kRows < r1) ? kRows : (r1 - rg);
        for (int q = 0; q < rr; ++q) {
            for (int t = 0; t < NT; ++t) {
                _mm256_store_ps(acc1[q][t], _mm256_setzero_ps());
                _mm256_store_ps(acc2[q][t], _mm256_setzero_ps());
            }
        }
        const uint8_t *wbase = w + static_cast<size_t>(rg) * rb;
        if constexpr (DoPrefetch) {
            const uint8_t *wnext = wbase + static_cast<size_t>(kRows) * rb;
            for (int q = 0; q < rr; ++q) {
                _mm_prefetch(reinterpret_cast<const char *>(wnext + static_cast<size_t>(q) * rb), _MM_HINT_T0);
            }
        }
        for (int i = 0; i < nb; ++i) {
            const int8_t *qs_i[NT];
            const int16_t *pre_i[NT];
            float yd_i[NT];
            const size_t p_off = static_cast<size_t>(i) * kDs41Iq1mPreStride;
            for (int t = 0; t < NT; ++t) {
                qs_i[t] = y[t][i].qs;
                pre_i[t] = P[t] + p_off;
                yd_i[t] = y[t][i].d;
            }
            const size_t blk_off = static_cast<size_t>(i) * 56u;
            for (int q = 0; q < rr; ++q) {
                const uint8_t *blk = wbase + static_cast<size_t>(q) * rb + blk_off;
                const uint8_t *qs = blk;
                const uint8_t *qh = blk + 32;
                const uint8_t *scb = blk + 48;
                if constexpr (DoPrefetch) {
                    _mm_prefetch(reinterpret_cast<const char *>(blk + 224), _MM_HINT_T0);
                }
                const uint64_t sc64 = ds41_u64(scb);
                const uint16_t d16 = static_cast<uint16_t>(_pext_u64(sc64, 0xf000f000f000f000ULL));
                __m256i scales = _mm256_set1_epi64x(static_cast<long long>(sc64));
                scales = _mm256_srlv_epi64(scales, scales_shift);
                scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);
                const __m512i sctab = _mm512_castsi256_si512(scales);

                __m512i s1[NT];
                for (int t = 0; t < NT; ++t) s1[t] = zero;

                auto step_it = [&](int it, __m512i sidx_it) __attribute__((always_inline)) {
                    const uint32_t qh32 = ds41_u32(qh + 4 * it);
                    const uint64_t idx_lo = _pdep_u64(ds41_u32(qs + 8 * it), 0x00ff00ff00ff00ffULL) |
                                            _pdep_u64(qh32 & 0x7777u, 0x0f000f000f000f00ULL);
                    const __m256i g_lo = _mm256_set_epi64x(
                        static_cast<long long>(g_iq1s_grid[idx_lo >> 48]),
                        static_cast<long long>(g_iq1s_grid[(idx_lo >> 32) & 0xFFFFu]),
                        static_cast<long long>(g_iq1s_grid[(idx_lo >> 16) & 0xFFFFu]),
                        static_cast<long long>(g_iq1s_grid[idx_lo & 0xFFFFu]));
                    const uint64_t idx_hi = _pdep_u64(ds41_u32(qs + 8 * it + 4), 0x00ff00ff00ff00ffULL) |
                                            _pdep_u64((qh32 >> 16) & 0x7777u, 0x0f000f000f000f00ULL);
                    const __m256i g_hi = _mm256_set_epi64x(
                        static_cast<long long>(g_iq1s_grid[idx_hi >> 48]),
                        static_cast<long long>(g_iq1s_grid[(idx_hi >> 32) & 0xFFFFu]),
                        static_cast<long long>(g_iq1s_grid[(idx_hi >> 16) & 0xFFFFu]),
                        static_cast<long long>(g_iq1s_grid[idx_hi & 0xFFFFu]));
                    const __m512i g = _mm512_inserti64x4(_mm512_castsi256_si512(g_lo), g_hi, 1);
                    const __m512i sc = _mm512_permutexvar_epi16(sidx_it, sctab);
                    const __m512i ag = _mm512_abs_epi8(g);
                    const __mmask64 gneg = _mm512_movepi8_mask(g);
                    for (int t = 0; t < NT; ++t) {
                        const __m512i q8 = _mm512_loadu_epi8(static_cast<const void *>(qs_i[t] + 64 * it));
                        const __m512i ys = _mm512_mask_sub_epi8(q8, gneg, zero, q8);
                        s1[t] = _mm512_dpwssd_epi32(s1[t], _mm512_maddubs_epi16(ag, ys), sc);
                    }
                };
                step_it(0, sidx0);
                step_it(1, sidx1);
                step_it(2, sidx2);
                step_it(3, sidx3);

                const __m512i sc0 = _mm512_permutexvar_epi16(s2idx0, sctab);
                const __m512i sc1 = _mm512_permutexvar_epi16(s2idx1, sctab);
                const __m512i ssc0 = _mm512_mask_sub_epi16(sc0, ds41_iq1m_s2_dneg(ds41_u64(qh)), zero, sc0);
                const __m512i ssc1 = _mm512_mask_sub_epi16(sc1, ds41_iq1m_s2_dneg(ds41_u64(qh + 8)), zero, sc1);
                const float dx = ds41_h2f(d16);
                for (int t = 0; t < NT; ++t) {
                    const int16_t *pp = pre_i[t];
                    __asm__("" : "+r"(pp));
                    __m512i s2_acc = _mm512_dpwssd_epi32(zero, ssc0, _mm512_loadu_epi32(static_cast<const void *>(pp)));
                    s2_acc = _mm512_dpwssd_epi32(s2_acc, ssc1, _mm512_loadu_epi32(static_cast<const void *>(pp + 32u)));
                    const __m256 d = _mm256_set1_ps(yd_i[t] * dx);
                    _mm256_store_ps(acc1[q][t], _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(ds41_fold256(s1[t])), _mm256_load_ps(acc1[q][t])));
                    _mm256_store_ps(acc2[q][t], _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(ds41_fold256(s2_acc)), _mm256_load_ps(acc2[q][t])));
                }
            }
        }
        for (int q = 0; q < rr; ++q) {
            for (int t = 0; t < NT; ++t) {
                out[t][rg + q] = std::fmaf(0.125f, ds41_hsum8_ggml(_mm256_load_ps(acc2[q][t])),
                                           ds41_hsum8_ggml(_mm256_load_ps(acc1[q][t])));
            }
        }
    }
}

void ds41_iq1m_rows_nt(const uint8_t *w, size_t rb, int n,
                       const void *const *act, const int16_t *const *pre, int nt,
                       float *const *out, int r0, int r1, bool smt) {
    const int nb = n / static_cast<int>(kDs41QkK);
    const int pf = g_iq1m_prefetch;
    const Ds41BlockQ8K *y[8];
    for (int t = 0; t < nt; ++t) y[t] = static_cast<const Ds41BlockQ8K *>(act[t]);
    if (pf > 0) {
        switch (nt) {
            case 1: ds41_iq1m_rows_core<1, true>(w, rb, nb, y, pre, out, r0, r1, pf); break;
            case 2:
                if (smt) ds41_iq1m_rows_core_wide<2, true>(w, rb, nb, y, pre, out, r0, r1);
                else ds41_iq1m_rows_core<2, true>(w, rb, nb, y, pre, out, r0, r1, pf);
                break;
            case 3:
                if (smt) ds41_iq1m_rows_core_wide<3, true>(w, rb, nb, y, pre, out, r0, r1);
                else ds41_iq1m_rows_core<3, true>(w, rb, nb, y, pre, out, r0, r1, pf);
                break;
            case 4: ds41_iq1m_rows_core_wide<4, true>(w, rb, nb, y, pre, out, r0, r1); break;
            case 5: ds41_iq1m_rows_core_wide<5, true>(w, rb, nb, y, pre, out, r0, r1); break;
            case 6: ds41_iq1m_rows_core_wide<6, true>(w, rb, nb, y, pre, out, r0, r1); break;
            case 7: ds41_iq1m_rows_core_wide<7, true>(w, rb, nb, y, pre, out, r0, r1); break;
            default: ds41_iq1m_rows_core_wide<8, true>(w, rb, nb, y, pre, out, r0, r1); break;
        }
    } else {
        switch (nt) {
            case 1: ds41_iq1m_rows_core<1, false>(w, rb, nb, y, pre, out, r0, r1, 0); break;
            case 2:
                if (smt) ds41_iq1m_rows_core_wide<2, false>(w, rb, nb, y, pre, out, r0, r1);
                else ds41_iq1m_rows_core<2, false>(w, rb, nb, y, pre, out, r0, r1, 0);
                break;
            case 3:
                if (smt) ds41_iq1m_rows_core_wide<3, false>(w, rb, nb, y, pre, out, r0, r1);
                else ds41_iq1m_rows_core<3, false>(w, rb, nb, y, pre, out, r0, r1, 0);
                break;
            case 4: ds41_iq1m_rows_core_wide<4, false>(w, rb, nb, y, pre, out, r0, r1); break;
            case 5: ds41_iq1m_rows_core_wide<5, false>(w, rb, nb, y, pre, out, r0, r1); break;
            case 6: ds41_iq1m_rows_core_wide<6, false>(w, rb, nb, y, pre, out, r0, r1); break;
            case 7: ds41_iq1m_rows_core_wide<7, false>(w, rb, nb, y, pre, out, r0, r1); break;
            default: ds41_iq1m_rows_core_wide<8, false>(w, rb, nb, y, pre, out, r0, r1); break;
        }
    }
}
#endif // __x86_64__

void ds41_init_once() {
    static std::once_flag init;
    std::call_once(init, [] {
        ggml_cpu_init();
#if defined(__x86_64__) || defined(_M_X64)
        // Reconstruct ggml's 2048-entry iq1s_grid (8 signed bytes each) directly from linked ggml's IQ1_M dequantizer
        // with d = 1.0f (fp16 0x3C00), all 3-bit sub-block scales = 0 (dl = 1.0f), and all delta signs = 0 (+0.125f).
        const auto *tr = ggml_get_type_traits(GGML_TYPE_IQ1_M);
        if (tr != nullptr && tr->to_float != nullptr) {
            constexpr uint32_t kBlks = 64u;
            uint8_t raw[kBlks * 56u] = {};
            const uint16_t sc[4] = {0x0000u, 0x0000u, 0xC000u, 0x3000u};
            for (uint32_t b = 0u; b < kBlks; ++b) {
                uint8_t *blk = raw + size_t(b) * 56u;
                for (uint32_t g = 0u; g < 32u; ++g) {
                    const uint32_t idx = b * 32u + g;
                    blk[g] = static_cast<uint8_t>(idx & 0xFFu);
                    const uint8_t hi = static_cast<uint8_t>((idx >> 8) & 0x7u);
                    blk[32u + (g >> 1)] |= static_cast<uint8_t>((g & 1u) ? (hi << 4) : hi);
                }
                std::memcpy(blk + 48u, sc, 8u);
            }
            std::vector<float> vals(size_t(kBlks) * 256u);
            tr->to_float(raw, vals.data(), static_cast<int64_t>(kBlks) * 256);
            for (uint32_t idx = 0u; idx < 2048u; ++idx) {
                int8_t gbytes[8];
                for (uint32_t j = 0u; j < 8u; ++j) {
                    gbytes[j] = static_cast<int8_t>(vals[size_t(idx) * 8u + j] - 0.125f);
                }
                std::memcpy(&g_iq1s_grid[idx], gbytes, 8u);
            }
        }
#endif
    });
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
    constexpr uint32_t kNBlksI = uint32_t(I) / kDs41QkK;
    constexpr uint32_t kDCL = uint32_t(D) / kDs41CacheLineFloats;
    if (n == 0u) return;
    ds41_init_once();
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
#if defined(__x86_64__) || defined(_M_X64)
    const bool iq1m_13 = (isa13 == 512 && ty13 == int(GGML_TYPE_IQ1_M));
    const bool iq1m_2 = (isa2 == 512 && ty2 == int(GGML_TYPE_IQ1_M));
#else
    const bool iq1m_13 = false;
    const bool iq1m_2 = false;
#endif
    const size_t row13 = ggml_row_size(ggml_type(ty13), D), row2 = ggml_row_size(ggml_type(ty2), I);
    const size_t xq_b = ggml_row_size(t13->vec_dot_type, D), hq_b = ggml_row_size(t2->vec_dot_type, I);
    const size_t hq_blk_b = ggml_row_size(t2->vec_dot_type, int64_t(kDs41QkK));
    thread_local std::vector<uint8_t> xq, hq;
    if (xq.size() < xq_b) xq.resize(xq_b);
    if (hq.size() < size_t(n) * hq_b) hq.resize(size_t(n) * hq_b);
    if (avx2 && t13->vec_dot_type == GGML_TYPE_Q8_K) {
        scpu::q8k_quant_avx2(x, xq.data(), D);
    } else {
        ggml_get_type_traits_cpu(t13->vec_dot_type)->from_float(x, xq.data(), D);
    }
    const size_t xpre_stride = size_t(D / int64_t(kDs41QkK)) * kDs41Iq1mPreStride;
    const size_t hpre_stride = size_t(kNBlksI) * kDs41Iq1mPreStride;
    int16_t *xpre_p = nullptr;
    int16_t *hpre_p = nullptr;
#if defined(__x86_64__) || defined(_M_X64)
    thread_local std::vector<int16_t> xpre_buf, hpre_buf;
    if (iq1m_13) {
        xpre_p = ds41_align64_i16(xpre_buf, xpre_stride);
        ds41_iq1m_pre_avx512(xq.data(), int(D / int64_t(kDs41QkK)), xpre_p);
    }
    if (iq1m_2) {
        hpre_p = ds41_align64_i16(hpre_buf, size_t(n) * hpre_stride);
    }
#endif
    (void) xpre_stride;
    const void *xqp = xq.data();
    const auto *qh = ggml_get_type_traits_cpu(t2->vec_dot_type);
    uint8_t *hqp_mut = hq.data();
    auto dot_span = [&](int isa, int ty, const auto *tr, const uint8_t *w, size_t rb, int k,
                        const void *act, const int16_t *pre, float *out, int cnt) {
#if defined(__x86_64__) || defined(_M_X64)
        if (isa == 512 && ty == int(GGML_TYPE_IQ1_M) && pre != nullptr) {
            ds41_iq1m_rows_nt(w, rb, k, &act, &pre, 1, &out, 0, cnt, false);
            return;
        }
#else
        (void) pre;
#endif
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
    const uint32_t n_items = n * kNBlksI;
    auto phase_a = [&](uint32_t tid, uint32_t nt_pool) {
        const uint32_t k0 = n_items * tid / nt_pool, k1 = n_items * (tid + 1u) / nt_pool;
        alignas(64) float gbuf[kDs41QkK], ubuf[kDs41QkK], h_blk[kDs41QkK];
        for (uint32_t item = k0; item < k1; ++item) {
            const uint32_t j = item / kNBlksI, blk = item % kNBlksI;
            const Ds41LaneExpert &ex = e[j];
            const uint32_t r_base = blk * kDs41QkK;
            uint32_t off = 0u;
            while (off < kDs41QkK) {
                const uint32_t r = r_base + off;
                uint32_t lim_r = r_base + kDs41QkK;
                if (ex.part) {
                    const uint32_t c_end = (r / TT_DS41_INTER_CHIP + 1u) * TT_DS41_INTER_CHIP;
                    lim_r = std::min(lim_r, c_end);
                }
                const uint32_t cnt = lim_r - r;
                const uint8_t *p1 = ex.part ? (ex.part[r / TT_DS41_INTER_CHIP] + (r % TT_DS41_INTER_CHIP) * row13) : (ex.w1 + r * row13);
                const uint8_t *p3 = ex.part ? (p1 + TT_DS41_INTER_CHIP * row13) : (ex.w3 + r * row13);
                dot_span(isa13, ty13, t13, p1, row13, int(D), xqp, iq1m_13 ? xpre_p : nullptr, gbuf + off, int(cnt));
                dot_span(isa13, ty13, t13, p3, row13, int(D), xqp, iq1m_13 ? xpre_p : nullptr, ubuf + off, int(cnt));
                off += cnt;
            }
            const float wj = wt[j];
            for (uint32_t k = 0u; k < kDs41QkK; ++k) {
                h_blk[k] = ds41_swiglu(gbuf[k], ubuf[k], lim) * wj;
            }
            uint8_t *hq_dst = hqp_mut + size_t(j) * hq_b + size_t(blk) * hq_blk_b;
            if (avx2 && t2->vec_dot_type == GGML_TYPE_Q8_K) {
                scpu::q8k_quant_avx2(h_blk, hq_dst, int64_t(kDs41QkK));
            } else {
                qh->from_float(h_blk, hq_dst, int64_t(kDs41QkK));
            }
#if defined(__x86_64__) || defined(_M_X64)
            if (iq1m_2) {
                ds41_iq1m_pre_block_avx512(
                    reinterpret_cast<const Ds41BlockQ8K *>(hq_dst),
                    hpre_p + size_t(j) * hpre_stride + size_t(blk) * kDs41Iq1mPreStride);
            }
#endif
        }
    };
    pool->run(phase_a);
    const uint8_t *hqp = hqp_mut;
    const int16_t *hpre_ro = hpre_p;
    // j-outer, r-inner with 64-byte-aligned output partitions; exact same addition order on y[r] (bit-exact to ggml vec_dot)
    auto phase_b = [&](uint32_t tid, uint32_t nt_pool) {
        const uint32_t r0 = (kDCL * tid / nt_pool) * kDs41CacheLineFloats;
        const uint32_t r1 = (kDCL * (tid + 1u) / nt_pool) * kDs41CacheLineFloats;
        alignas(64) float obuf[kDs41QkK];
        for (uint32_t j = 0u; j < n; ++j) {
            const Ds41LaneExpert &ex = e[j];
            const void *hj = hqp + size_t(j) * hq_b;
            const int16_t *hpj = iq1m_2 ? (hpre_ro + size_t(j) * hpre_stride) : nullptr;
            uint32_t r = r0;
            while (r < r1) {
                uint32_t lim_r = r1;
                if (ex.part) {
                    const uint32_t c_end = (r / TT_DS41_DIM_CHIP + 1u) * TT_DS41_DIM_CHIP;
                    lim_r = std::min(lim_r, c_end);
                }
                const uint32_t cnt = std::min<uint32_t>(kDs41QkK, lim_r - r);
                const uint8_t *p2 = ex.part
                                        ? (ex.part[r / TT_DS41_DIM_CHIP] + 2u * TT_DS41_INTER_CHIP * row13 + (r % TT_DS41_DIM_CHIP) * row2)
                                        : (ex.w2 + r * row2);
                dot_span(isa2, ty2, t2, p2, row2, int(I), hj, hpj, obuf, int(cnt));
                for (uint32_t k = 0u; k < cnt; ++k) {
                    y[r + k] = y[r + k] + obuf[k];
                }
                r += cnt;
            }
        }
    };
    pool->run(phase_b);
}

void ds41_lane_layer_batch(Ds41LanePool *pool, const Ds41LaneBatchExpert *uniq, uint32_t n_uniq,
                           const float *const *xs, uint32_t T, float lim, float *const *ys) {
    namespace scpu = strata::kernels::cpu;
    constexpr int64_t D = TT_DS41_DIM, I = TT_DS41_MOE_INTER;
    constexpr uint32_t kNBlksI = uint32_t(I) / kDs41QkK;
    constexpr uint32_t kDCL = uint32_t(D) / kDs41CacheLineFloats;
    if (n_uniq == 0u || T == 0u) return;
    if (T > 8u) throw std::runtime_error("ds41_lane_layer_batch: T > 8 unsupported");
    ds41_init_once();
    const int ty13 = int(uniq[0].exp.t13), ty2 = int(uniq[0].exp.t2);
    const auto *t13 = ggml_get_type_traits_cpu(ggml_type(ty13));
    const auto *t2 = ggml_get_type_traits_cpu(ggml_type(ty2));
    uint32_t tot_h = 0u;
    uint32_t h_off[TT_DS41_TOP_K * 8u];
    if (n_uniq > TT_DS41_TOP_K * 8u) throw std::runtime_error("ds41_lane_layer_batch: n_uniq overflow");
    for (uint32_t u = 0u; u < n_uniq; ++u) {
        if (uniq[u].exp.t13 != uniq[0].exp.t13 || uniq[u].exp.t2 != uniq[0].exp.t2) {
            throw std::runtime_error("ds41_lane_layer_batch: experts of one layer differ in type");
        }
        if (uniq[u].tok_count == 0u || uniq[u].tok_count > T) {
            throw std::runtime_error("ds41_lane_layer_batch: bad tok_count");
        }
        h_off[u] = tot_h;
        tot_h += uniq[u].tok_count;
    }
    if (t13 == nullptr || t13->vec_dot == nullptr || t2 == nullptr || t2->vec_dot == nullptr) {
        throw std::runtime_error("ds41_lane_layer_batch: no vec_dot for an expert type");
    }
    const bool avx512 = scpu::cpu_avx512_ok();
    const bool avx2 = scpu::cpu_avx2_ok();
    const int isa13 = (avx512 && scpu::iq512x_supported(ty13)) ? 512 : ((avx2 && scpu::iq256x_supported(ty13)) ? 256 : 0);
    const int isa2 = (avx512 && scpu::iq512x_supported(ty2)) ? 512 : ((avx2 && scpu::iq256x_supported(ty2)) ? 256 : 0);
#if defined(__x86_64__) || defined(_M_X64)
    const bool iq1m_13 = (isa13 == 512 && ty13 == int(GGML_TYPE_IQ1_M));
    const bool iq1m_2 = (isa2 == 512 && ty2 == int(GGML_TYPE_IQ1_M));
#else
    const bool iq1m_13 = false;
    const bool iq1m_2 = false;
#endif
    const size_t row13 = ggml_row_size(ggml_type(ty13), D), row2 = ggml_row_size(ggml_type(ty2), I);
    const size_t xq_b = ggml_row_size(t13->vec_dot_type, D), hq_b = ggml_row_size(t2->vec_dot_type, I);
    const size_t hq_blk_b = ggml_row_size(t2->vec_dot_type, int64_t(kDs41QkK));
    const size_t xpre_stride = size_t(D / int64_t(kDs41QkK)) * kDs41Iq1mPreStride;
    const size_t hpre_stride = size_t(kNBlksI) * kDs41Iq1mPreStride;
    thread_local std::vector<uint8_t> xq, hq;
    if (xq.size() < size_t(T) * xq_b) xq.resize(size_t(T) * xq_b);
    if (hq.size() < size_t(tot_h) * hq_b) hq.resize(size_t(tot_h) * hq_b);
    int16_t *xpre_p = nullptr;
    int16_t *hpre_p = nullptr;
#if defined(__x86_64__) || defined(_M_X64)
    thread_local std::vector<int16_t> xpre_buf, hpre_buf;
    if (iq1m_13) xpre_p = ds41_align64_i16(xpre_buf, size_t(T) * xpre_stride);
    if (iq1m_2) hpre_p = ds41_align64_i16(hpre_buf, size_t(tot_h) * hpre_stride);
#endif
    const auto *qx = ggml_get_type_traits_cpu(t13->vec_dot_type);
    for (uint32_t t = 0u; t < T; ++t) {
        uint8_t *dst = xq.data() + size_t(t) * xq_b;
        if (avx2 && t13->vec_dot_type == GGML_TYPE_Q8_K) {
            scpu::q8k_quant_avx2(xs[t], dst, D);
        } else {
            qx->from_float(xs[t], dst, D);
        }
#if defined(__x86_64__) || defined(_M_X64)
        if (iq1m_13) {
            ds41_iq1m_pre_avx512(dst, int(D / int64_t(kDs41QkK)), xpre_p + size_t(t) * xpre_stride);
        }
#endif
    }
    const uint8_t *xqp = xq.data();
    const int16_t *xpre_ro = xpre_p;
    const auto *qh = ggml_get_type_traits_cpu(t2->vec_dot_type);
    uint8_t *hqp_mut = hq.data();
    const uint32_t hw_cores = std::max(1u, std::thread::hardware_concurrency() / 2u);
    const bool smt_active = (pool != nullptr && pool->nt > hw_cores);
    auto dot_span_nt = [&](int isa, int ty, const auto *tr, const uint8_t *w, size_t rb, int k,
                           const void *const *acts, const int16_t *const *pres, int nt, float *const *outs, int cnt) {
#if defined(__x86_64__) || defined(_M_X64)
        if (isa == 512 && ty == int(GGML_TYPE_IQ1_M) && pres != nullptr) {
            ds41_iq1m_rows_nt(w, rb, k, acts, pres, nt, outs, 0, cnt, smt_active);
            return;
        }
#else
        (void) pres;
        (void) smt_active;
#endif
        if (isa == 512) {
            scpu::iq512x_rows(ty, w, rb, k, acts, nt, outs, 0, cnt);
        } else if (isa == 256) {
            scpu::iq256x_rows(ty, w, rb, k, acts, nt, outs, 0, cnt);
        } else {
            for (int m = 0; m < nt; ++m) {
                for (int i = 0; i < cnt; ++i) {
                    tr->vec_dot(k, &outs[m][i], 0, w + size_t(i) * rb, 0, acts[m], 0, 1);
                }
            }
        }
    };

    // LPT-ordered (tok_count descending) dynamic 256-row-block work queue for phase_a:
    // dispatches heavy multi-token experts first and fills tail slots with lighter blocks,
    // eliminating both tok_count imbalance and SMT/OS stragglers while fusing quant_h.
    uint32_t u_ord[TT_DS41_TOP_K * 8u];
    for (uint32_t u = 0u; u < n_uniq; ++u) u_ord[u] = u;
    for (uint32_t i = 1u; i < n_uniq; ++i) {
        const uint32_t key = u_ord[i];
        const uint32_t key_tc = uniq[key].tok_count;
        uint32_t j = i;
        while (j > 0u && uniq[u_ord[j - 1u]].tok_count < key_tc) {
            u_ord[j] = u_ord[j - 1u];
            --j;
        }
        u_ord[j] = key;
    }
    const uint32_t n_items = n_uniq * kNBlksI;
    alignas(64) std::atomic<uint32_t> next_item{0u};

    auto phase_a = [&](uint32_t /*tid*/, uint32_t /*nt_pool*/) {
        alignas(64) float gbuf[8][kDs41QkK], ubuf[8][kDs41QkK], h_blk[kDs41QkK];
        const void *acts[8];
        const int16_t *xpres[8];
        float *gouts[8], *uouts[8];
        for (;;) {
            const uint32_t item = next_item.fetch_add(1u, std::memory_order_relaxed);
            if (item >= n_items) break;
            const uint32_t u = u_ord[item / kNBlksI], blk = item % kNBlksI;
            const Ds41LaneBatchExpert &be = uniq[u];
            const Ds41LaneExpert &ex = be.exp;
            const uint32_t r_base = blk * kDs41QkK;
            for (uint32_t m = 0u; m < be.tok_count; ++m) {
                acts[m] = xqp + size_t(be.tok_idx[m]) * xq_b;
                if (iq1m_13) xpres[m] = xpre_ro + size_t(be.tok_idx[m]) * xpre_stride;
            }
            uint32_t off = 0u;
            while (off < kDs41QkK) {
                const uint32_t r = r_base + off;
                uint32_t lim_r = r_base + kDs41QkK;
                if (ex.part) {
                    const uint32_t c_end = (r / TT_DS41_INTER_CHIP + 1u) * TT_DS41_INTER_CHIP;
                    lim_r = std::min(lim_r, c_end);
                }
                const uint32_t cnt = lim_r - r;
                const uint8_t *p1 = ex.part ? (ex.part[r / TT_DS41_INTER_CHIP] + (r % TT_DS41_INTER_CHIP) * row13) : (ex.w1 + r * row13);
                const uint8_t *p3 = ex.part ? (p1 + TT_DS41_INTER_CHIP * row13) : (ex.w3 + r * row13);
                for (uint32_t m = 0u; m < be.tok_count; ++m) {
                    gouts[m] = gbuf[m] + off;
                    uouts[m] = ubuf[m] + off;
                }
                dot_span_nt(isa13, ty13, t13, p1, row13, int(D), acts, iq1m_13 ? xpres : nullptr, int(be.tok_count), gouts, int(cnt));
                dot_span_nt(isa13, ty13, t13, p3, row13, int(D), acts, iq1m_13 ? xpres : nullptr, int(be.tok_count), uouts, int(cnt));
                off += cnt;
            }
            for (uint32_t m = 0u; m < be.tok_count; ++m) {
                const float wm = be.tok_wt[m];
                for (uint32_t k = 0u; k < kDs41QkK; ++k) {
                    h_blk[k] = ds41_swiglu(gbuf[m][k], ubuf[m][k], lim) * wm;
                }
                const size_t h_idx = size_t(h_off[u] + m);
                uint8_t *hq_dst = hqp_mut + h_idx * hq_b + size_t(blk) * hq_blk_b;
                if (avx2 && t2->vec_dot_type == GGML_TYPE_Q8_K) {
                    scpu::q8k_quant_avx2(h_blk, hq_dst, int64_t(kDs41QkK));
                } else {
                    qh->from_float(h_blk, hq_dst, int64_t(kDs41QkK));
                }
#if defined(__x86_64__) || defined(_M_X64)
                if (iq1m_2) {
                    ds41_iq1m_pre_block_avx512(
                        reinterpret_cast<const Ds41BlockQ8K *>(hq_dst),
                        hpre_p + h_idx * hpre_stride + size_t(blk) * kDs41Iq1mPreStride);
                }
#endif
            }
        }
    };
    pool->run(phase_a);
    const uint8_t *hqp = hqp_mut;
    const int16_t *hpre_ro = hpre_p;
    // u-outer, r-inner with 64-byte-aligned output partitions: every ys[t][r] receives its missed experts
    // in ascending expert-id order (bit-exact to ds41_lane_layer) with zero cross-thread false sharing.
    auto phase_b = [&](uint32_t tid, uint32_t nt_pool) {
        const uint32_t r0 = (kDCL * tid / nt_pool) * kDs41CacheLineFloats;
        const uint32_t r1 = (kDCL * (tid + 1u) / nt_pool) * kDs41CacheLineFloats;
        alignas(64) float obuf[8][kDs41QkK];
        const void *acts[8];
        const int16_t *hpres[8];
        float *outs[8];
        for (uint32_t m = 0u; m < 8u; ++m) outs[m] = obuf[m];
        for (uint32_t u = 0u; u < n_uniq; ++u) {
            const Ds41LaneBatchExpert &be = uniq[u];
            const Ds41LaneExpert &ex = be.exp;
            for (uint32_t m = 0u; m < be.tok_count; ++m) {
                acts[m] = hqp + size_t(h_off[u] + m) * hq_b;
                if (iq1m_2) hpres[m] = hpre_ro + size_t(h_off[u] + m) * hpre_stride;
            }
            uint32_t r = r0;
            while (r < r1) {
                uint32_t lim_r = r1;
                if (ex.part) {
                    const uint32_t c_end = (r / TT_DS41_DIM_CHIP + 1u) * TT_DS41_DIM_CHIP;
                    lim_r = std::min(lim_r, c_end);
                }
                const uint32_t cnt = std::min<uint32_t>(kDs41QkK, lim_r - r);
                const uint8_t *p2 = ex.part
                                        ? (ex.part[r / TT_DS41_DIM_CHIP] + 2u * TT_DS41_INTER_CHIP * row13 + (r % TT_DS41_DIM_CHIP) * row2)
                                        : (ex.w2 + r * row2);
                dot_span_nt(isa2, ty2, t2, p2, row2, int(I), acts, iq1m_2 ? hpres : nullptr, int(be.tok_count), outs, int(cnt));
                for (uint32_t m = 0u; m < be.tok_count; ++m) {
                    float *yt = ys[be.tok_idx[m]] + r;
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        yt[k] = yt[k] + obuf[m][k];
                    }
                }
                r += cnt;
            }
        }
    };
    pool->run(phase_b);
}
