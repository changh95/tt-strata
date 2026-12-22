// tt-strata Q-D D3-3c: the scalar arithmetic of DeepSeek-V4.1-Flash's attention (model.py Attention.forward; tt/ref/ds_ref.py
// attention, rope_tail, sparse_attn, rms_norm), written once for the firmware (ds41_attn.h) and the host proxy (ds41_bm_check.cpp),
// compiled with -ffp-contract=off on both sides so the device and the proxy compute the same bits. Matvecs are not here: they run on
// the Tensix FPU (qwen38_proxy.h models them).
#pragma once

#include <stdint.h>

#include "ds41_fw.h"
#include "qwen38_math.h"

#if !defined(__riscv)
#include <algorithm>
#include <utility>
#include <vector>
#endif

#define TT_DS41_ATTN_PARTS 7u                                    // helpers a head: 16 heads x 7 = 112 helpers a chip
#define TT_DS41_ATTN_PART_FLOATS (2u + TT_DS41_HEAD_DIM)         // m, l, o[512]
#define TT_DS41_ATTN_PART_STRIDE 528u                            // floats a partial occupies: 2,112 B, a 64-byte multiple (NOC)
#define TT_DS41_ATTN_NEG_INF (-3.0e38f)
#define TT_DS41_ATT_COMPRESSED 1u      // ratio > 0: compressed rows are attended (YaRN RoPE tables)
#define TT_DS41_ATT_KV_SOURCE 2u       // the layer compresses (appends to ckv / ik)
#define TT_DS41_ATT_INDEX_SOURCE 4u    // the layer selects the compressed rows (else it reuses the last selection)
// D4a-1, layer 20's candidate blocks (model.py:584-611): the candidate source keeps the best TT_DS41_CAND_BLOCKS blocks of
// TT_DS41_CAND_BLOCK rows (a block's score = its best row; the block holding the newest row pinned); the index sources after it
// score only rows inside those blocks. Nothing changes until a query has more than TT_DS41_CAND_ROWS rows.
#define TT_DS41_ATT_CAND_SOURCE 8u     // the layer picks the candidate blocks (layer 20)
#define TT_DS41_ATT_CAND_FILTER 16u    // an index source after it (layers 24, 28, 32, 36): its scores keep to the candidates
#define TT_DS41_CAND_BLOCK 8u
#define TT_DS41_CAND_BLOCKS 2048u
#define TT_DS41_CAND_ROWS (TT_DS41_CAND_BLOCK * TT_DS41_CAND_BLOCKS)

static_assert(TT_DS41_HEADS_CHIP * TT_DS41_ATTN_PARTS == 112u);

// The misc block every core holds at TT_DS41_L1_ATT_MISC_ADDR (16 KB; float offsets after the 128-byte Ds41AttnDesc).
#define TT_DS41_ATT_MISC_QN 32u                                          // q_norm weight [1280]
#define TT_DS41_ATT_MISC_KVN (TT_DS41_ATT_MISC_QN + TT_DS41_Q_LORA)      // kv_norm weight [512]
#define TT_DS41_ATT_MISC_CMPN (TT_DS41_ATT_MISC_KVN + TT_DS41_HEAD_DIM)  // the compressor's norm weight [512] (kv sources)
#define TT_DS41_ATT_MISC_IXKN (TT_DS41_ATT_MISC_CMPN + TT_DS41_HEAD_DIM) // the indexer's k_norm weight [128] (kv + index sources)
#define TT_DS41_ATT_MISC_SINK (TT_DS41_ATT_MISC_IXKN + TT_DS41_INDEX_DIM) // sinks of all 64 heads
#define TT_DS41_ATT_MISC_CSP (TT_DS41_ATT_MISC_SINK + TT_DS41_HEADS)      // cos / sin pairs at the position (the layer's table) [64]
#define TT_DS41_ATT_MISC_CSG (TT_DS41_ATT_MISC_CSP + TT_DS41_ROPE_DIM)    // YaRN cos / sin at the group's position (kv sources) [64]
#define TT_DS41_ATT_MISC_EPS (TT_DS41_ATT_MISC_CSG + TT_DS41_ROPE_DIM)    // eps
#define TT_DS41_ATT_MISC_W (TT_DS41_ATT_MISC_EPS + 4u)                   // the indexer's head weights [32] (the root fills them)
#define TT_DS41_ATT_MISC_FLOATS (TT_DS41_ATT_MISC_W + TT_DS41_INDEX_HEADS)
static_assert(TT_DS41_ATT_MISC_FLOATS * 4u <= 16384u && TT_DS41_ATT_MISC_W % 4u == 0u);

// BF16 tensix rows (requant.cpp pack_bf16_tensix_rows): in a strip of 16 rows, element (row, col) of tile col / 16.
static inline uint32_t ds41_bf16_strip_idx(uint32_t row, uint32_t col) {
    const uint32_t i = col & 15u;
    return (col >> 4) * 256u + (i >> 1) * 32u + (i & 1u) * 16u + row;
}

// rms_norm (ds_ref.rms_norm): squares summed in index order, r = rsqrt(ss * (1 / n) + eps), out = x * r * w.
static inline float ds41_rms_scale(const float *x, uint32_t n, float inv_n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        ss = ss + x[i] * x[i];
    }
    return q38_rsqrtf(ss * inv_n + eps);
}

// RoPE on the last TT_DS41_ROPE_DIM values of a 512-wide vector, adjacent pairs (x[2i], x[2i+1]) times (cos_i + j sin_i)
// (ds_ref.rope_tail; inverse = the conjugate). cs = [cos_0, sin_0, cos_1, sin_1, ...] for the position.
static inline void ds41_rope_tail(float *x, const float *cs, bool inverse) {
    float *t = x + (TT_DS41_HEAD_DIM - TT_DS41_ROPE_DIM);
    for (uint32_t i = 0u; i < TT_DS41_ROPE_DIM / 2u; ++i) {
        const float a = t[2u * i], b = t[2u * i + 1u];
        const float c = cs[2u * i], s = inverse ? -cs[2u * i + 1u] : cs[2u * i + 1u];
        t[2u * i] = a * c - b * s;
        t[2u * i + 1u] = a * s + b * c;
    }
}

// One helper's flash-style partial over its rows, taken in chunks (online softmax): part = [m, l, o[512], pad] starts at
// ds41_attn_part_init; each chunk of BF16 latent rows (K = V) adds s_j = (q . kv_j) * scale (d ascending): m' = max(m, s_j),
// l and o rescaled by exp(m - m'), then l += exp(s_j - m'), o += exp(s_j - m') kv_j (j ascending). With one chunk this is the
// plain partial (the rescale multiplies zeros).
static inline void ds41_attn_part_init(float *part) {
    part[0] = TT_DS41_ATTN_NEG_INF;
    part[1] = 0.0f;
    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
        part[2u + d] = 0.0f;
    }
}

#define TT_DS41_ATTN_CHUNK 32u                                   // latent rows a chunk (32 KB of BF16)

static inline void ds41_attn_part_add(const float *q, const uint16_t *kv, uint32_t n_rows, float scale, float *part) {
    float *o = part + 2;
    float s_row[TT_DS41_ATTN_CHUNK];
    float m = part[0];
    for (uint32_t j = 0u; j < n_rows; ++j) {
        const uint16_t *r = kv + j * TT_DS41_HEAD_DIM;
        float acc = 0.0f;
        for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
            acc = acc + q[d] * q38_bf16_to_f32(r[d]);
        }
        s_row[j] = acc * scale;
        m = s_row[j] > m ? s_row[j] : m;
    }
    const float f = q38_expf(part[0] - m);
    float l = part[1] * f;
    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
        o[d] = o[d] * f;
    }
    for (uint32_t j = 0u; j < n_rows; ++j) {
        const float e = q38_expf(s_row[j] - m);
        l = l + e;
        const uint16_t *r = kv + j * TT_DS41_HEAD_DIM;
        for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
            o[d] = o[d] + e * q38_bf16_to_f32(r[d]);
        }
    }
    part[0] = m;
    part[1] = l;
}

// A head's output from its parts (TT_DS41_ATTN_PART_STRIDE floats apart) and its sink (sparse_attn's denominator with exp(sink - M)), M = max(m_p, sink), parts in order;
// then the inverse RoPE (model.py:782). out[512] FP32.
static inline void ds41_attn_merge(const float *parts, uint32_t n_parts, float sink, const float *cs, float *out) {
    float mx = sink;
    for (uint32_t p = 0u; p < n_parts; ++p) {
        const float m = parts[p * TT_DS41_ATTN_PART_STRIDE];
        mx = m > mx ? m : mx;
    }
    float den = 0.0f;
    float w[TT_DS41_ATTN_PARTS];
    for (uint32_t p = 0u; p < n_parts; ++p) {
        const float *pp = parts + p * TT_DS41_ATTN_PART_STRIDE;
        w[p] = pp[1] > 0.0f ? q38_expf(pp[0] - mx) : 0.0f;
        den = den + pp[1] * w[p];
    }
    den = den + q38_expf(sink - mx);
    const float rden = q38_recipf(den);
    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
        float acc = 0.0f;
        for (uint32_t p = 0u; p < n_parts; ++p) {
            acc = acc + parts[p * TT_DS41_ATTN_PART_STRIDE + 2u + d] * w[p];
        }
        out[d] = acc * rden;
    }
    ds41_rope_tail(out, cs, true);
}

// The decode window's rows in ds_ref.window_indices order (oldest first) for position pos: ring slots (pos % W + 1 + i) % W for
// i = 0..W-1, keeping the ones <= pos. Fills slots[] and returns their count (min(pos + 1, W)).
static inline uint32_t ds41_window_slots(uint32_t pos, uint32_t *slots) {
    const uint32_t w = TT_DS41_WINDOW;
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < w; ++i) {
        const uint32_t s = (pos % w + 1u + i) % w;
        if (s <= pos) {
            slots[n++] = s;
        }
    }
    return n;
}

// Part p of TT_DS41_ATTN_PARTS gets rows [first, first + count) of n (19, 19, 18, 18, 18, 18, 18 for 128).
static inline void ds41_attn_part_rows(uint32_t n, uint32_t p, uint32_t &first, uint32_t &count) {
    const uint32_t base = n / TT_DS41_ATTN_PARTS, extra = n % TT_DS41_ATTN_PARTS;
    first = p * base + (p < extra ? p : extra);
    count = base + (p < extra ? 1u : 0u);
}

// The compressor of a ratio-2 kv source (ds_ref.compress, decode): the two slots' kv and score, softmax over the slots per dim,
// pooled[d] = ks0[d] sm0 + ks1[d] sm1.
static inline void ds41_cmp_pool2(const float *ks, const float *ss, float *pooled) {
    for (uint32_t d = 0u; d < TT_DS41_HEAD_DIM; ++d) {
        const float s0 = ss[d], s1 = ss[TT_DS41_HEAD_DIM + d];
        const float mx = s0 > s1 ? s0 : s1;
        const float e0 = q38_expf(s0 - mx), e1 = q38_expf(s1 - mx);
        const float r = q38_recipf(e0 + e1);
        pooled[d] = ks[d] * (e0 * r) + ks[TT_DS41_HEAD_DIM + d] * (e1 * r);
    }
}

// The indexer's score of one compressed row (ds_ref.indexer): sum_h relu(q_h . k) w_h, h ascending, d ascending. q [32][128] with
// RoPE applied, w [32] with the 128^-0.5 * 32^-0.5 scale applied, k [128] (the row's index key, RoPE applied).
static inline float ds41_index_score(const float *q, const float *w, const float *k) {
    float s = 0.0f;
    for (uint32_t h = 0u; h < TT_DS41_INDEX_HEADS; ++h) {
        const float *qh = q + h * TT_DS41_INDEX_DIM;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < TT_DS41_INDEX_DIM; ++d) {
            dot = dot + qh[d] * k[d];
        }
        s = s + (dot > 0.0f ? dot : 0.0f) * w[h];
    }
    return s;
}

// RoPE on the last 64 values of a 128-wide index vector (the same adjacent pairs).
static inline void ds41_rope_tail128(float *x, const float *cs) {
    float *t = x + (TT_DS41_INDEX_DIM - TT_DS41_ROPE_DIM);
    for (uint32_t i = 0u; i < TT_DS41_ROPE_DIM / 2u; ++i) {
        const float a = t[2u * i], b = t[2u * i + 1u];
        const float c = cs[2u * i], s = cs[2u * i + 1u];
        t[2u * i] = a * c - b * s;
        t[2u * i + 1u] = a * s + b * c;
    }
}

// A (score, row) pair; the top-k order is score descending, then row ascending (a total order, so every chip and the proxy agree).
struct Ds41ScoreRow {
    float score;
    uint32_t row;
};

static inline bool ds41_sr_before(const Ds41ScoreRow &a, const Ds41ScoreRow &b) {
    return a.score > b.score || (a.score == b.score && a.row < b.row);
}

// An order-preserving key of a float score: a larger score has a larger key (the radix selection compares keys).
static inline uint32_t ds41_fkey(float f) {
    const uint32_t u = q38_f32_to_u32(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The first row of chip c's quarter of n compressed rows (c = 4: n). Quarters start on 128-row multiples, so candidate blocks never
// straddle chips and a chip's 16-value groups of block scores line up; any split of the same total order selects the same rows.
static inline uint32_t ds41_quarter_lo(uint32_t n, uint32_t c) {
    return c >= TT_DS41_CHIPS ? n : ((c * n / TT_DS41_CHIPS) & ~127u);
}

// Host reference of the candidate blocks: scores of rows 0..n-1 -> keep[ceil(n / 8)] (1 = kept): block score = its best row, the
// newest block pinned, the best TT_DS41_CAND_BLOCKS blocks (score descending, then block ascending). Every block kept when there
// are no more than that many.
#if !defined(__riscv)
static inline void ds41_cand_blocks_ref(const float *score, uint32_t n, uint8_t *keep) {
    const uint32_t nb = (n + TT_DS41_CAND_BLOCK - 1u) / TT_DS41_CAND_BLOCK;
    std::vector<std::pair<uint32_t, uint32_t>> bk(nb);                     // (key, block)
    for (uint32_t b = 0u; b < nb; ++b) {
        float m = score[b * TT_DS41_CAND_BLOCK];
        for (uint32_t r = b * TT_DS41_CAND_BLOCK + 1u; r < n && r < (b + 1u) * TT_DS41_CAND_BLOCK; ++r) m = score[r] > m ? score[r] : m;
        bk[b] = {b + 1u == nb ? 0xFFFFFFFFu : ds41_fkey(m), b};
        keep[b] = 0u;
    }
    std::sort(bk.begin(), bk.end(), [](const std::pair<uint32_t, uint32_t> &x, const std::pair<uint32_t, uint32_t> &y) {
        return x.first > y.first || (x.first == y.first && x.second < y.second);
    });
    for (uint32_t i = 0u; i < nb && i < TT_DS41_CAND_BLOCKS; ++i) keep[bk[i].second] = 1u;
}
#endif

// The k best of n pairs into best[0..k) (any order): a running selection that keeps the current worst at the end (O(n k) worst
// case, fine for the root's n <= a few thousand). Returns the count (min(k, n)).
static inline uint32_t ds41_topk_pairs(const Ds41ScoreRow *in, uint32_t n, uint32_t k, Ds41ScoreRow *best) {
    uint32_t m = 0u, worst = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        if (m < k) {
            best[m] = in[i];
            if (m == 0u || ds41_sr_before(best[worst], in[i])) {
                worst = m;
            }
            ++m;
            continue;
        }
        if (ds41_sr_before(in[i], best[worst])) {
            best[worst] = in[i];
            worst = 0u;
            for (uint32_t j = 1u; j < m; ++j) {
                if (ds41_sr_before(best[worst], best[j])) {
                    worst = j;
                }
            }
        }
    }
    return m;
}

// The selected rows ascending (ds_ref sorts the top-k indices): in-place Shell sort on <= 512 distinct uint32_t rows (D5-v2 Phase 2:
// removes the 20 KB bitmap and its 163,839-row cap, supporting full 1M+ context; `n_rows` and `bits` kept for caller compatibility).
static inline uint32_t ds41_rows_ascending(const Ds41ScoreRow *sel, uint32_t k, uint32_t /*n_rows*/, uint32_t * /*bits*/, uint32_t *rows) {
    for (uint32_t i = 0u; i < k; ++i) {
        rows[i] = sel[i].row;
    }
    for (uint32_t gap = k >> 1; gap > 0u; gap >>= 1) {
        for (uint32_t i = gap; i < k; ++i) {
            const uint32_t v = rows[i];
            uint32_t j = i;
            while (j >= gap && rows[j - gap] > v) {
                rows[j] = rows[j - gap];
                j -= gap;
            }
            rows[j] = v;
        }
    }
    return k;
}
