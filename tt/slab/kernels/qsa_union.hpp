// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP3a slab QSA attention: a query tile's union of selected tokens and each row's membership (docs/tt/prefill-rp3-qsa.md
// §4). Plain C++ on uint32 arrays (no tt-metal calls): the reader kernel runs it on its RISC-V, and tt/tests/test_slab_qsa_union.py
// compiles it on the host (tt/tests/slab_qsa_union_harness.cpp, also under AddressSanitizer) against tt/slab/qsa_stats.py.
//
// A row's index list (demo ttnn/qsa.py:1007-1035, checked on device data by slab_check qsa: blocks_whole, own_in_tail) is the whole
// 4-token blocks the top-k picked, then the row's own incomplete block up to itself, then 0xFFFFFFFF. So per 4-token block one word
// says which of the tile's rows picked it (bit r), and row r takes token u when its bit is set and u <= P_r (its own position): the
// causal limit removes the own block's tokens past the row, and every other block is whole. The union is the blocks with a nonzero
// word, in order; it is streamed in key chunks, each key with its column word (the rows that take it).
#pragma once

#include <stdint.h>

namespace slab {
namespace qsa {

constexpr uint32_t kMasked = 0xFFFFFFFFu;
constexpr uint32_t kCompress = 4;                 // tokens per block (demo COMPRESS_RATIO)
constexpr uint32_t kTileRows = 32;
constexpr uint16_t kMaskNeg = 0xCE6Eu;            // bf16 -1.0e9: added to a score the row does not take (finite, so a row with no
                                                  // key in a chunk does not turn the running max into -inf; the correction of the
                                                  // next chunk with a real key zeroes what it summed: exp((-1e9 - m) * scale) = 0)

struct Range {
    uint32_t lo, hi;                              // the blocks [lo, hi) touched by the tile's rows
};

// Row r's list into the block words (words[b] |= 1 << r for each valid id's block), widening `rg`; `top` its largest id. The list's
// valid ids are a prefix (the sentinel tail); returns how many there were. An id at or past `limit` (the allocated context: the word
// array's end) is passed over, so no input can write outside the words or make the reader read outside the cache.
template <typename P>
inline uint32_t mark_row(const P* ids, uint32_t cap, uint32_t limit, uint32_t r, uint32_t* words, Range& rg, uint32_t& top) {
    uint32_t n = 0;
    const uint32_t bit = 1u << r;
    top = 0;
    // whole blocks first: the demo expands each selected block b into the 4 adjacent ids 4b .. 4b + 3 (demo ttnn/qsa.py:276-279,
    // rep_index and block_offsets), so one word update per 4 ids; anything else (the row's own incomplete block, the sentinels, an
    // out-of-pattern id) goes one id at a time below, with the same result
    for (; n + kCompress <= cap; n += kCompress) {
        const uint32_t u = ids[n];
        if ((u & (kCompress - 1)) != 0 || u >= limit || ids[n + 1] != u + 1 || ids[n + 2] != u + 2 || ids[n + 3] != u + 3) {
            break;
        }
        const uint32_t b = u / kCompress;
        words[b] |= bit;
        top = u + 3 > top ? u + 3 : top;
        rg.lo = b < rg.lo ? b : rg.lo;
        rg.hi = b + 1 > rg.hi ? b + 1 : rg.hi;
    }
    for (; n < cap; n++) {
        const uint32_t u = ids[n];
        if (u == kMasked) {
            break;
        }
        if (u >= limit) {
            continue;
        }
        const uint32_t b = u / kCompress;
        words[b] |= bit;
        top = u > top ? u : top;
        rg.lo = b < rg.lo ? b : rg.lo;
        rg.hi = b + 1 > rg.hi ? b + 1 : rg.hi;
    }
    return n;
}

// The same row from its top-k block ids instead of its expanded list (the `blocks` select, docs/tt/prefill-rp3-qsa.md §8): row r at
// position p. The demo expands a row's ids as tt/slab/indexer_stats.py closed_form (the selection's chain, qsa.py:1626-1655 and
// :5800-5811; tt/slab/kernels/idx_expand.cpp computes it): the first min(complete, topk) ids' whole blocks, complete = (p + 1) / 4,
// then the row's own incomplete block's tokens 4 complete .. p when (p + 1) % 4 != 0, then sentinels. mark_row on that list sets
// exactly these words, this range and this top: a whole block b when 4 b < limit (its 4 ids then all are), the own block when its
// first token is (then p, its last, is too: limit is whole blocks), the top the largest id kept. So the union, the masks and the
// chunks are the expanded rows' bit for bit (tt/tests/test_slab_qsa_union.py checks both markers on the same rows). The ids are
// top-k indices into the scored blocks (< 2^30: 4 b does not wrap, as it would in the demo's shift).
template <typename P>
inline void mark_blocks(const P* ids, uint32_t topk, uint32_t p, uint32_t limit, uint32_t r, uint32_t* words, Range& rg,
                        uint32_t& top) {
    const uint32_t bit = 1u << r;
    const uint32_t nblocks = limit / kCompress;
    const uint32_t complete = (p + 1) / kCompress;
    const uint32_t n = complete < topk ? complete : topk;
    top = 0;
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t b = ids[k];
        if (b >= nblocks) {
            continue;
        }
        words[b] |= bit;
        top = b * kCompress + 3 > top ? b * kCompress + 3 : top;
        rg.lo = b < rg.lo ? b : rg.lo;
        rg.hi = b + 1 > rg.hi ? b + 1 : rg.hi;
    }
    if (((p + 1) & (kCompress - 1)) != 0 && complete < nblocks) {
        words[complete] |= bit;
        top = p > top ? p : top;
        rg.lo = complete < rg.lo ? complete : rg.lo;
        rg.hi = complete + 1 > rg.hi ? complete + 1 : rg.hi;
    }
}

// The tile's base position (its row 0's position P + 32 t): max over the rows of (largest id - r). A row whose own token is in its list
// gives it exactly (3 rows of 4: the causal tail); one whose complete own block the top-k skipped gives less.
inline uint32_t tile_base(const uint32_t* tops, uint32_t rows) {
    uint32_t base = 0;
    for (uint32_t r = 0; r < rows; r++) {
        const uint32_t b = tops[r] >= r ? tops[r] - r : 0;
        base = b > base ? b : base;
    }
    return base;
}

// The rows of the tile that may take token u by the causal limit: rows r with P_r = base + r >= u.
inline uint32_t causal_rows(uint32_t u, uint32_t base) {
    if (u <= base) {
        return 0xFFFFFFFFu;
    }
    const uint32_t d = u - base;
    return d >= kTileRows ? 0u : (0xFFFFFFFFu << d);
}

struct Cursor {
    uint32_t block, token;                        // the next block to visit, and the token within it (0..3)
};

// The next chunk of up to n_max union keys from `cur` on: keys[k] the token ids, cols[k] the rows that take them (never 0: a token no
// row takes is skipped). Returns the count (0: the union is done).
inline uint32_t next_chunk(const uint32_t* words, Range rg, uint32_t base, Cursor& cur, uint32_t* keys, uint32_t* cols, uint32_t n_max) {
    uint32_t n = 0;
    if (cur.block < rg.lo) {
        cur.block = rg.lo;
        cur.token = 0;
    }
    while (n < n_max && cur.block < rg.hi) {
        const uint32_t w = words[cur.block];
        if (w == 0) {
            cur.block++;
            cur.token = 0;
            continue;
        }
        for (; cur.token < kCompress && n < n_max; cur.token++) {
            const uint32_t u = cur.block * kCompress + cur.token;
            const uint32_t c = w & causal_rows(u, base);
            if (c != 0) {
                keys[n] = u;
                cols[n] = c;
                n++;
            }
        }
        if (cur.token == kCompress) {
            cur.block++;
            cur.token = 0;
        }
    }
    return n;
}

// The reader's chunk count for `nkeys` union keys: at least one, so the compute and the writer see every work item. A tile none of
// whose rows has a key (padding rows may have none) gets one chunk of key 0, fully masked: finite values in rows nobody reads.
inline uint32_t chunk_count(uint32_t nkeys, uint32_t chunk) { return nkeys == 0 ? 1u : (nkeys + chunk - 1) / chunk; }

// The token to read for slot k of a chunk of n keys: the chunk's padding repeats its last key; an empty chunk reads token 0.
inline uint32_t chunk_key(const uint32_t* keys, uint32_t n, uint32_t k) { return n == 0 ? 0u : keys[k < n ? k : n - 1]; }

// The union's key count (the keys next_chunk will give).
inline uint32_t count_keys(const uint32_t* words, Range rg, uint32_t base) {
    uint32_t n = 0;
    for (uint32_t b = rg.lo; b < rg.hi; b++) {
        const uint32_t w = words[b];
        if (w == 0) {
            continue;
        }
        for (uint32_t i = 0; i < kCompress; i++) {
            n += (w & causal_rows(b * kCompress + i, base)) != 0;
        }
    }
    return n;
}

// One 32 x 32 bf16 mask tile in the tile layout (four 16 x 16 faces, row-major inside a face: face (r / 16) * 2 + j / 16, element
// (r % 16) * 16 + j % 16) for the keys cols[0 .. n): value (r, j) 0 when row r takes key j, else kMaskNeg; keys j >= n (the chunk's
// padding) kMaskNeg for every row.
template <typename T>
inline void mask_tile(const uint32_t* cols, uint32_t n, T* tile) {
    for (uint32_t j = 0; j < 32; j++) {
        const uint32_t c = j < n ? cols[j] : 0u;
        const uint32_t jf = (j / 16), jj = j % 16;
        for (uint32_t r = 0; r < 32; r++) {
            tile[((r / 16) * 2 + jf) * 256 + (r % 16) * 16 + jj] = ((c >> r) & 1u) ? 0 : kMaskNeg;
        }
    }
}

// The same tile as mask_tile, faster: the key columns transposed into row words (bit j of rows[r]: row r takes key j), then per face
// row two keys per 32-bit store from a 4-entry table (512 stores a tile instead of 1,024 16-bit ones with per-element arithmetic).
inline void transpose32(uint32_t* a) {
    // a 32 x 32 bit matrix in place, bit j of a[i] <-> bit i of a[j]: swap the off-diagonal halves, then quarters, .. (Hacker's
    // Delight's transpose32 by blocks, for bit 0 as column 0)
    uint32_t m = 0x0000FFFFu;
    for (uint32_t j = 16; j != 0; j >>= 1, m ^= m << j) {
        for (uint32_t k = 0; k < 32; k = (k + j + 1) & ~j) {
            const uint32_t t = ((a[k] >> j) ^ a[k + j]) & m;
            a[k] ^= t << j;
            a[k + j] ^= t;
        }
    }
}

template <typename C, typename W>
inline void mask_tile32(const C* cols, uint32_t n, uint32_t* rows, W* tile) {
    for (uint32_t j = 0; j < 32; j++) {
        rows[j] = j < n ? cols[j] : 0u;
    }
    transpose32(rows);
    constexpr uint32_t neg = kMaskNeg;
    const uint32_t lut[4] = {neg | (neg << 16), neg << 16, neg, 0u};     // index: bit (key 2k) | bit (key 2k + 1) << 1; set = taken
    for (uint32_t r = 0; r < 32; r++) {
        const uint32_t bits = rows[r];
        for (uint32_t h = 0; h < 2; h++) {                               // face column half: keys 16 h .. 16 h + 15
            const uint32_t half = bits >> (16 * h);
            const uint32_t base = (((r / 16) * 2 + h) * 256 + (r % 16) * 16) / 2;
            for (uint32_t k = 0; k < 8; k++) {
                tile[base + k] = lut[(half >> (2 * k)) & 3u];
            }
        }
    }
}

// Whether a 32-key group needs no mask: every row takes every key (and there are 32 keys).
inline bool full_tile(const uint32_t* cols, uint32_t n) {
    if (n < 32) {
        return false;
    }
    uint32_t a = 0xFFFFFFFFu;
    for (uint32_t j = 0; j < 32; j++) {
        a &= cols[j];
    }
    return a == 0xFFFFFFFFu;
}

// Clears the words the tile's rows touched (the next tile starts from zero words).
inline void clear_words(uint32_t* words, Range rg) {
    for (uint32_t b = rg.lo; b < rg.hi; b++) {
        words[b] = 0;
    }
}

}  // namespace qsa
}  // namespace slab
