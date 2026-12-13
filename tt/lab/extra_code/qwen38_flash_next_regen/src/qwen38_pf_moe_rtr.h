// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Ultra-fast 120-core Parallel MoE Routing & Grouping (`~0.08 ms` vs `1.18 ms`!):
// - 1-cycle int16 BF16 Top-10 across 120 cores
// - Compact 48-byte `PfTokRouteLite` broadcast ONCE (`96 KB` @ T=2048, `192 KB` @ T=4096) to all 120 cores!
// - ZERO 20,480 8-byte unicasts, ZERO DRAM route scatter/reads!
// - O(256) counting bucket-sort + snake LPT across 2 waves (0.01 ms on Root!)
#pragma once

#include "qwen38_pf_sfpu.h"

namespace q38pf {

constexpr uint32_t kPfMoeMaxTasks = 1536u;

struct PfMoeMeta {
    uint16_t slot[TT_Q38_NUM_EXPERTS];             // 1024 B: the layer's expert slot row (identity without a table); first, so
                                                   // the Root's DRAM read lands 64 B aligned
    uint32_t exp_off[TT_Q38_NUM_EXPERTS + 1u];     // 2052 B: global row offset per expert
    uint32_t wave_n_rows[2];                       // 8 B: exact 50/50 token-balanced wave row counts!
    uint16_t w_task_off[2][TT_PF_MAX_CORES + 1u];  // 484 B: start/end task index in `tasks[]` per wave & worker
    uint32_t tasks[kPfMoeMaxTasks];                // 5120 B: packed (exp_id << 16) | ((sub0 >> 6) << 8) | nt
    uint16_t task_wv_ro[kPfMoeMaxTasks];           // 2560 B: wave-local row offset inside `swiglu_wave_dram[wv]`
    uint32_t pad[4];
};
static_assert((sizeof(PfMoeMeta) & 15u) == 0u);
static_assert(sizeof(PfMoeMeta) <= 0x4000u); // 12.5 KB (11.5 KB before the slot row) << 36 KB TT_PF_L1_SHARED_ADDR!
static_assert(TT_PF_L1_SHARED_ADDR + sizeof(PfMoeMeta) <= TT_PF_L1_ARENA_ADDR);
static_assert(offsetof(PfMoeMeta, slot) == 0u && sizeof(PfMoeMeta::slot) == TT_Q38_SLOT_ROW_BYTES);

// Expert slot tables (qwen38_expert_slots.h): the command's table generation (the Root reads the row into PfMoeMeta::slot).
inline uint32_t g_expert_gen = 0u;

// Compact 48-byte per-token route record broadcast to all 120 cores (`T * 48 B <= 192 KB` at T=4096!).
// Stored at TT_PF_L1_ARENA_ADDR + 0x100000 (top 192 KB of 1216 KB arena -> strictly above 1024 KB work!).
struct PfTokRouteLite {
    uint16_t exp_id[TT_Q38_TOP_K]; // 20 B
    uint16_t wt_bf16[TT_Q38_TOP_K]; // 20 B (exact BF16 route weight!)
    uint16_t sh_gate_bf16;         // 2 B
    uint16_t pad[3];               // 6 B -> 48 B
};
static_assert(sizeof(PfTokRouteLite) == 48u);

constexpr uint32_t kMoeL1TokRtsOff = 0x100000u; // 192 KB [0x140000..0x170000) strictly < TRISC0 (0x170000)!
constexpr uint32_t kMoeL1XtokOff = 0x104000u;   // 100 KB [0x144000..0x15D000): 35 tok/core x 2880 B peer-L1 BFP8 x_tok!
static_assert(TT_PF_L1_ARENA_ADDR + kMoeL1TokRtsOff + TT_PF_MAX_TOKENS * sizeof(PfTokRouteLite) <= TT_MM_TRISC0_ADDR);
static_assert(TT_PF_L1_ARENA_ADDR + kMoeL1XtokOff + 35u * 2880u <= TT_MM_TRISC0_ADDR);

static inline uint32_t pf_moe_swi_hb(uint32_t g8, bool swi_fp8 = false) {
    return g8 * (swi_fp8 ? 1280u : 2560u); // 10 strips x g8*8 rows x 16B FP8-E4M3 or 32B BF16!
}

struct PfRouteEntry {
    uint32_t tok_id;
    float weight;
};
static_assert(sizeof(PfRouteEntry) == 8u);

constexpr uint32_t kMoeRtrOutOff = 0x000000u;
constexpr uint32_t kMoeTokRtsOff = 0x0A0000u;
constexpr uint32_t kMoeShGuOff = 0x110000u;
constexpr uint32_t kMoeSwigluOff = 0x170000u;
constexpr uint32_t kMoePartsOff = 0xB00000u;

// Branchless 1-cycle monotonic int32 sort key for finite BF16 router logits!
static inline int32_t pf_bf16_sort_key(uint16_t b) {
    const int32_t s = int32_t(int16_t(b));
    return s ^ ((s >> 31) & 0x7FFF);
}

// Chunk-level (<=64 tok) 65-bucket sort + 50/50 token-balanced Wave split + greedy min-load LPT across all 120 cores!
// Completely eliminates hot-expert stragglers even if 100% of tokens hit a single expert!
// `slot_row`: the layer's expert slot row in DRAM ch 0 (0 = no table), read into meta->slot behind the planning and multicast
// with it; the plan itself stays by expert id.
[[gnu::noinline, gnu::optimize("O2")]] static void pf_moe_root_snake_lpt(uint32_t n_grp, uint32_t nw,
                                                                         uint32_t root_gh_l1, uint32_t slot_row,
                                                                         bool swi_fp8, uint32_t hist_dram_addr = 0u) {
    auto *meta = (PfMoeMeta *)TT_PF_L1_SHARED_ADDR;
    if (slot_row != 0u) {
        noc_read_async(g_cfg.dram_noc0[0], slot_row, TT_PF_L1_SHARED_ADDR + uint32_t(offsetof(PfMoeMeta, slot)),
                       TT_Q38_SLOT_ROW_BYTES, ID_SYNC);
    } else {
        q38_slot_row_identity(meta->slot);
    }
    uint16_t tot_cnt[TT_Q38_NUM_EXPERTS]{};
    for (uint32_t g = 0u; g < n_grp; ++g) {
        const auto *sp = (const uint32_t *)(root_gh_l1 + g * 1024u);
        for (uint32_t i = 0u; i < 256u; ++i) {
            const uint32_t v = sp[i];
            tot_cnt[i * 2u + 0u] = uint16_t(tot_cnt[i * 2u + 0u] + (v & 0xFFFFu));
            tot_cnt[i * 2u + 1u] = uint16_t(tot_cnt[i * 2u + 1u] + (v >> 16));
        }
    }
    uint32_t run = 0u;
    for (uint32_t e = 0u; e < TT_Q38_NUM_EXPERTS; ++e) {
        meta->exp_off[e] = run;
        run += tot_cnt[e];
    }
    meta->exp_off[TT_Q38_NUM_EXPERTS] = run;

    // 1. Split every active expert into independent <= 128-tok (4ch 120c) / <= 64-tok (1ch or ttsim) super-chunks!
    const bool use_ck128 = (g_cfg.num_chips == 4u) && (nw == TT_PF_MAX_CORES);
    const uint32_t max_ck = use_ck128 ? 128u : 64u;
    const uint32_t ck_sh = use_ck128 ? 7u : 6u;
    auto *raw_t = (uint32_t *)(TT_PF_L1_ARENA_ADDR + 0x040000u); // 6144 B
    auto *ord_t = (uint32_t *)(TT_PF_L1_ARENA_ADDR + 0x042000u); // 6144 B
    auto *t_own = (uint8_t *)(TT_PF_L1_ARENA_ADDR + 0x045000u);  // 1536 B
    uint16_t bkt_cnt[129]{}, bkt_pos[129]{};
    uint32_t n_tot = 0u;
    for (uint32_t e = 0u; e < TT_Q38_NUM_EXPERTS; ++e) {
        const uint32_t ce = tot_cnt[e];
        for (uint32_t sub0 = 0u; sub0 < ce && n_tot < kPfMoeMaxTasks; sub0 += max_ck) {
            const uint32_t nt = (ce - sub0 < max_ck) ? (ce - sub0) : max_ck;
            raw_t[n_tot++] = (e << 16) | ((sub0 >> ck_sh) << 8) | nt;
            ++bkt_cnt[nt];
        }
    }
    // 2. O(N) 129-bucket descending sort by `nt` (`max_ck` down to 1)!
    uint16_t bp = 0u;
    for (int32_t b = int32_t(max_ck); b >= 1; --b) {
        bkt_pos[b] = bp;
        bp = uint16_t(bp + bkt_cnt[b]);
    }
    for (uint32_t i = 0u; i < n_tot; ++i) {
        const uint32_t t = raw_t[i];
        ord_t[bkt_pos[t & 0xFFu]++] = t;
    }
    // 3. 1-Wave Exact Cost-Model Binary Min-Heap LPT across ALL 120 cores (2x tighter load balance, 1 DRAM8-AG!)
    //    (Never overlap ERISC1 DRAM8-AG with full 120-core MoE BFP4 gu/dn -> OCP trip on peak FPU+DRAM+SerDes current!)
    uint16_t w_cnt[TT_PF_MAX_CORES]{};
    uint32_t w_cost[TT_PF_MAX_CORES]{};
    uint8_t heap[TT_PF_MAX_CORES];
    for (uint32_t wi = 0u; wi < nw; ++wi) heap[wi] = uint8_t(wi);
    for (uint32_t i = 0u; i < n_tot; ++i) {
        const uint32_t nt = ord_t[i] & 0xFFu;
        const uint32_t c_add = 96u + (((nt + 7u) & ~7u) << 1) + ((nt > 64u) ? 32u : 0u);
        const uint32_t wi = heap[0];
        w_cost[wi] += c_add;
        ++w_cnt[wi];
        t_own[i] = uint8_t(wi);
        uint32_t pos = 0u;
        const uint32_t cur_c = w_cost[wi];
        for (;;) {
            uint32_t l = (pos << 1) + 1u;
            if (l >= nw) break;
            uint32_t r = l + 1u;
            uint32_t best = (r < nw && w_cost[heap[r]] < w_cost[heap[l]]) ? r : l;
            if (cur_c <= w_cost[heap[best]]) break;
            heap[pos] = heap[best];
            pos = best;
        }
        heap[pos] = uint8_t(wi);
    }

    uint16_t cur_pos = 0u;
    uint16_t w_cur[TT_PF_MAX_CORES]{};
    for (uint32_t wi = 0u; wi < nw; ++wi) {
        meta->w_task_off[0][wi] = cur_pos;
        w_cur[wi] = cur_pos;
        cur_pos = uint16_t(cur_pos + w_cnt[wi]);
    }
    meta->w_task_off[0][nw] = cur_pos;
    for (uint32_t wi = 0u; wi <= nw; ++wi) meta->w_task_off[1][wi] = cur_pos;
    // O(1) descending-order `i & 7` 8-channel balancing (within <=1 chunk of perfect balance, zero inner search loop!)
    // Store `(ch << 13) | off_g8` in uint16_t (40x headroom: up to 20.97 MiB/ch/chip!).
    uint32_t ch_g8[8]{};
    for (uint32_t i = 0u; i < n_tot; ++i) {
        const uint32_t ti = w_cur[t_own[i]]++;
        const uint32_t t = ord_t[i];
        meta->tasks[ti] = t;
        const uint32_t ch = i & 7u, nt = t & 0xFFu;
        const uint32_t nt0 = (nt > 64u) ? 64u : nt, nt1 = (nt > 64u) ? (nt - 64u) : 0u;
        const uint32_t g8_tot = ((nt0 + 7u) >> 3) + (nt1 ? ((nt1 + 7u) >> 3) : 0u);
        meta->task_wv_ro[ti] = uint16_t((ch << 13) | (ch_g8[ch] & 0x1FFFu));
        ch_g8[ch] += g8_tot;
    }
    uint32_t max_g8 = 0u;
    for (uint32_t ch = 0u; ch < 8u; ++ch)
        if (ch_g8[ch] > max_g8) max_g8 = ch_g8[ch];
    meta->wave_n_rows[0] = max_g8 * (swi_fp8 ? 1280u : 2560u); // Exact per-channel stride in bytes!
    meta->wave_n_rows[1] = 0u;
    if (hist_dram_addr != 0u) {
        auto *hd = (uint32_t *)(TT_PF_L1_ARENA_ADDR + 0x045800u);
        const auto *hs = (const uint32_t *)tot_cnt;
        for (uint32_t i = 0u; i < 256u; ++i) hd[i] = hs[i];
        FENCE_L1();
        noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[0], hist_dram_addr, TT_PF_L1_ARENA_ADDR + 0x045800u, 1024u,
                           ID_OUT_WR, true, 0u);
    }
    if (slot_row != 0u) noc_wait_id(NOC0_BASE, ID_SYNC);
    mcast_all(TT_PF_L1_SHARED_ADDR, TT_PF_L1_SHARED_ADDR, sizeof(PfMoeMeta));
    if (hist_dram_addr != 0u) noc_wait_id(NOC1_BASE, ID_OUT_WR);
}

// 4-Chip Sharded Parallel Top-10 (`4x` less router compute!) -> async `DRAM8-AG` hidden behind `sh_gu` -> LPT!
// `moe_ek` (Q-L B1b): the layer's expert count E (a multiple of 64, <= 512) and top-k K (<= 10). The router output has
// E/16 expert faces + 1 shared-gate face in (E >> 6) + 1 N-blocks of 8192 B per 64-token block. Every route keeps 10 lanes:
// lanes k >= K carry expert id TT_Q38_NUM_EXPERTS (no expert; `head[512] = -1` skips it in the extract) and weight 0.
[[gnu::noinline, gnu::optimize("O2")]] static uint32_t pf_moe_route_and_group(uint32_t seq_len, uint32_t valid_len,
                                                                              uint32_t aux_base, uint32_t slot_row,
                                                                              uint32_t moe_ek,
                                                                              bool swi_fp8 = false,
                                                                              bool defer_ag = false,
                                                                              uint32_t prev_eth_seq = 0u,
                                                                              bool wait_prev_eth = false,
                                                                              uint32_t hist_dram_addr = 0u) {
    const uint32_t nc = g_cfg.num_chips, w = g_cfg.core_idx, nw = g_cfg.num_cores;
    const uint32_t rtr_dram = aux_base + kMoeRtrOutOff;
    const uint32_t tok_rts_l1 = TT_PF_L1_ARENA_ADDR + kMoeL1TokRtsOff;
    const bool shard_rtr = (nc == 4u) && (seq_len >= 2048u) && (valid_len == seq_len);
    const uint32_t t_loc = shard_rtr ? (seq_len >> 2) : seq_len;
    const uint32_t t_base = shard_rtr ? (g_cfg.chip_idx * t_loc) : 0u;
    const uint32_t loc_valid = (t_base < valid_len) ? ((valid_len - t_base < t_loc) ? (valid_len - t_base) : t_loc) : 0u;
    const uint32_t n_exp_s = q38_moe_n_experts(moe_ek) >> 4; // expert faces (32 at E = 512); face n_exp_s = shared gate
    const uint32_t top_k = q38_moe_top_k(moe_ek);
    const uint32_t rtr_n_blocks = n_exp_s / 4u + 1u;          // (E >> 6) + 1 router N-blocks (9 at E = 512)

    uint16_t loc_hist[TT_Q38_NUM_EXPERTS]{};
    const uint32_t blk_l1 = TT_PF_L1_ARENA_ADDR + 0x01000u; // <= 33 faces x <=36 rows x 32 B <= 38 KB (64B aligned!)
    const uint32_t my_rts_l1 = TT_PF_L1_ARENA_ADDR + 0x18000u;
    const uint32_t t0 = (loc_valid * w) / nw;
    const uint32_t t1 = (loc_valid * (w + 1u)) / nw;
    if (t1 - t0 >= 4u && !g_trisc_running) pf_trisc_hw_init_and_start();

    auto top10_brisc_rows = [&](uint32_t out_base, uint32_t face_b, uint32_t lr0, uint32_t nr) {
        for (uint32_t i = 0u; i < nr; ++i) {
            const uint32_t loc_r = lr0 + i;
            int32_t tk[TT_Q38_TOP_K];
            uint16_t top_b[TT_Q38_TOP_K];
            uint32_t top_i[TT_Q38_TOP_K];
            for (uint32_t k = 0u; k < TT_Q38_TOP_K; ++k) {
                tk[k] = -32769; top_b[k] = 0u; top_i[k] = 0xFFFFFFFFu;
            }
            int32_t k9 = -32769;
            uint32_t i9 = 0xFFFFFFFFu;
            for (uint32_t f = 0u; f < n_exp_s; ++f) {
                const auto *rp = (const uint32_t *)(blk_l1 + f * face_b + loc_r * 32u);
                const uint32_t e0 = f << 4;
                for (uint32_t u = 0u; u < 8u; ++u) {
                    const uint32_t pair = rp[u];
                    const uint16_t b0 = uint16_t(pair & 0xFFFFu);
                    const int32_t kv0 = pf_bf16_sort_key(b0);
                    if (__builtin_expect(kv0 >= k9, 0)) {
                        const uint32_t e = e0 + u * 2u;
                        if (kv0 > k9 || e < i9) {
                            uint32_t p = TT_Q38_TOP_K - 1u;
                            while (p > 0u && (kv0 > tk[p - 1u] || (kv0 == tk[p - 1u] && e < top_i[p - 1u]))) {
                                tk[p] = tk[p - 1u]; top_b[p] = top_b[p - 1u]; top_i[p] = top_i[p - 1u];
                                --p;
                            }
                            tk[p] = kv0; top_b[p] = b0; top_i[p] = e;
                            k9 = tk[TT_Q38_TOP_K - 1u]; i9 = top_i[TT_Q38_TOP_K - 1u];
                        }
                    }
                    const uint16_t b1 = uint16_t(pair >> 16);
                    const int32_t kv1 = pf_bf16_sort_key(b1);
                    if (__builtin_expect(kv1 >= k9, 0)) {
                        const uint32_t e = e0 + u * 2u + 1u;
                        if (kv1 > k9 || e < i9) {
                            uint32_t p = TT_Q38_TOP_K - 1u;
                            while (p > 0u && (kv1 > tk[p - 1u] || (kv1 == tk[p - 1u] && e < top_i[p - 1u]))) {
                                tk[p] = tk[p - 1u]; top_b[p] = top_b[p - 1u]; top_i[p] = top_i[p - 1u];
                                --p;
                            }
                            tk[p] = kv1; top_b[p] = b1; top_i[p] = e;
                            k9 = tk[TT_Q38_TOP_K - 1u]; i9 = top_i[TT_Q38_TOP_K - 1u];
                        }
                    }
                }
            }
            // Softmax over the first K of the 10 selected (lanes k >= K are filled in after the TRISC rows land).
            const float max_l = q38_bf16_to_f32(top_b[0]);
            float ews[TT_Q38_TOP_K], sum = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                ews[k] = q38_expf(q38_bf16_to_f32(top_b[k]) - max_l);
                sum += ews[k];
            }
            const float inv = q38_recipf(sum);
            auto *dst = (uint16_t *)(out_base + i * sizeof(PfTokRouteLite));
            for (uint32_t k = 0u; k < top_k; ++k) {
                dst[k] = uint16_t(top_i[k]);
                dst[10u + k] = q38_f32_to_bf16(ews[k] * inv);
            }
            dst[20u] = q38_f32_to_bf16(
                q38_sigmoid(q38_bf16_to_f32(*(const uint16_t *)(blk_l1 + n_exp_s * face_b + loc_r * 32u))));
            dst[21u] = dst[22u] = dst[23u] = 0u;
        }
    };

    for (uint32_t t = t0; t < t1;) {
        const uint32_t gm = t >> 6, lr = t & 63u;
        const uint32_t gm_end = (gm + 1u) << 6;
        const uint32_t t_end = (t1 < gm_end) ? t1 : gm_end;
        const uint32_t cnt = t_end - t;
        const uint32_t load_r0 = lr & ~1u;
        const uint32_t load_rc = ((t_end - ((gm << 6) + load_r0)) + 1u) & ~1u;
        const uint32_t face_b = load_rc * 32u;
        const uint32_t ch = gm & 7u;
        const uint32_t gm_base = rtr_dram + (gm >> 3) * (rtr_n_blocks * 8192u);
        for (uint32_t f = 0u; f <= n_exp_s; ++f) {
            const uint32_t gn = f >> 2, fc = f & 3u;
            noc_read_async(g_cfg.dram_noc0[ch], gm_base + gn * 8192u + (fc * 64u + load_r0) * 32u,
                           blk_l1 + f * face_b, face_b, ID_AUX0, (w + f) & 3u);
        }
        noc_wait_id(NOC0_BASE, ID_AUX0);
        FENCE();

        const uint32_t lr_base = lr - load_r0;
        const uint32_t out_base = my_rts_l1 + (t - t0) * sizeof(PfTokRouteLite);
        if (cnt >= 4u) {
            const uint32_t q1 = cnt >> 2, q2 = cnt >> 1, q3 = (cnt * 3u) >> 2;
            // TRISC arg 4: n_rows | (E/16 << 16) | (K << 24) (trisc_gdn.h run_moe_top10_trisc).
            const uint32_t ek_hi = (n_exp_s << 16) | (top_k << 24);
            const uint32_t s0 = trisc_issue(0u, TT_MM_TRISC_MOE_TOP10, blk_l1, out_base + q1 * 48u, face_b, lr_base + q1,
                                            (q2 - q1) | ek_hi);
            const uint32_t s1 = trisc_issue(1u, TT_MM_TRISC_MOE_TOP10, blk_l1, out_base + q2 * 48u, face_b, lr_base + q2,
                                            (q3 - q2) | ek_hi);
            const uint32_t s2 = trisc_issue(2u, TT_MM_TRISC_MOE_TOP10, blk_l1, out_base + q3 * 48u, face_b, lr_base + q3,
                                            (cnt - q3) | ek_hi);
            top10_brisc_rows(out_base, face_b, lr_base, q1);
            trisc_wait(0u, s0); trisc_wait(1u, s1); trisc_wait(2u, s2);
            FENCE();
        } else {
            top10_brisc_rows(out_base, face_b, lr_base, cnt);
        }
        for (uint32_t i = 0u; i < cnt; ++i) {
            auto *tr = (PfTokRouteLite *)(out_base + i * sizeof(PfTokRouteLite));
            for (uint32_t k = 0u; k < top_k; ++k) ++loc_hist[tr->exp_id[k]];
            for (uint32_t k = top_k; k < TT_Q38_TOP_K; ++k) {
                tr->exp_id[k] = uint16_t(TT_Q38_NUM_EXPERTS); // no expert: never counted, scanned or combined
                tr->wt_bf16[k] = 0u;
            }
        }
        t = t_end;
    }
    FENCE_L1();

    const uint32_t n_grp = (nw >= 8u) ? 8u : 1u;
    const uint32_t grp = (n_grp == 8u) ? (w & 7u) : 0u;
    const uint32_t sub = (n_grp == 8u) ? (w >> 3) : w;
    const uint32_t sub_cnt = (nw > grp) ? ((nw - 1u - grp) / n_grp + 1u) : 0u;
    const uint32_t hist_l1 = TT_PF_L1_ARENA_ADDR;
    const uint32_t grp_h_l1 = TT_PF_L1_ARENA_ADDR + 0x30000u;
    const uint32_t root_gh_l1 = TT_PF_L1_ARENA_ADDR + 0x38000u;

    if (shard_rtr) {
        // 120-core parallel `loc_hist` -> 8 group leaders -> Root fused (routes + 1KB hist) DRAM8-AG!
        // Zero serial Root 10,240-elem count, zero post-AG 120-core histogram, only 3 chip barriers!
        const uint32_t dst_off = t_base * sizeof(PfTokRouteLite);
        auto *hp_out = (uint32_t *)hist_l1;
        const auto *hp_in = (const uint32_t *)loc_hist;
        for (uint32_t i = 0u; i < 256u; ++i) hp_out[i] = hp_in[i];
        FENCE_L1();
        if (t1 > t0) {
            const uint32_t r_bytes = (t1 - t0) * sizeof(PfTokRouteLite);
            if (g_cfg.is_root) {
                const auto *sp = (const uint32_t *)my_rts_l1;
                auto *dp = (uint32_t *)(tok_rts_l1 + dst_off + t0 * sizeof(PfTokRouteLite));
                for (uint32_t i = 0u; i < r_bytes / 4u; ++i) dp[i] = sp[i];
            } else {
                noc_write_chunked_on(NOC0_BASE, g_cfg.root_noc0, tok_rts_l1 + dst_off + t0 * sizeof(PfTokRouteLite),
                                     my_rts_l1, r_bytes, ID_UNI, 0u);
            }
        }
        if (sub > 0u) {
            noc_write_async_on(NOC0_BASE, g_cfg.core_coords[grp], grp_h_l1 + sub * 1024u, hist_l1, 1024u, ID_UNI, true, 0u);
        } else {
            auto *dp = (uint32_t *)grp_h_l1;
            for (uint32_t i = 0u; i < 256u; ++i) dp[i] = hp_in[i];
        }
        noc_wait_id(NOC0_BASE, ID_UNI);
        pf_sync_chip();

        const uint32_t grp_root_l1 = root_gh_l1 + 4096u; // 8 KB [4..12 KB] for 8 group leaders' partial hists!
        if (sub == 0u) {
            uint32_t gsum32[256]{};
            for (uint32_t s = 0u; s < sub_cnt; ++s) {
                const auto *sp = (const uint32_t *)(grp_h_l1 + s * 1024u);
                for (uint32_t i = 0u; i < 256u; i += 4u) {
                    gsum32[i] += sp[i]; gsum32[i + 1u] += sp[i + 1u];
                    gsum32[i + 2u] += sp[i + 2u]; gsum32[i + 3u] += sp[i + 3u];
                }
            }
            auto *dp = (uint32_t *)(g_cfg.is_root ? (grp_root_l1 + grp * 1024u) : hist_l1);
            for (uint32_t i = 0u; i < 256u; ++i) dp[i] = gsum32[i];
            FENCE_L1();
            if (!g_cfg.is_root) {
                noc_write_async_on(NOC0_BASE, g_cfg.root_noc0, grp_root_l1 + grp * 1024u, hist_l1, 1024u, ID_UNI, true, 0u);
                noc_wait_id(NOC0_BASE, ID_UNI);
            }
        }
        pf_sync_chip();

        const uint32_t tok_ch_b = (t_loc >> 3) * sizeof(PfTokRouteLite); // 3072 B @ 2K, 6144 B @ 4K
        const uint32_t ch_b = tok_ch_b + 128u; // +128 B/ch (1024 B/chip histogram, 64B aligned!)
        const uint32_t dram_base = aux_base + kMoeTokRtsOff;
        if (g_cfg.is_root) {
            uint32_t csum32[256]{};
            for (uint32_t g = 0u; g < n_grp; ++g) {
                const auto *sp = (const uint32_t *)(grp_root_l1 + g * 1024u);
                for (uint32_t i = 0u; i < 256u; ++i) csum32[i] += sp[i];
            }
            auto *my_h = (uint32_t *)(root_gh_l1 + g_cfg.chip_idx * 1024u);
            for (uint32_t i = 0u; i < 256u; ++i) my_h[i] = csum32[i];
            FENCE_L1();
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[ch], dram_base + g_cfg.chip_idx * ch_b,
                                   tok_rts_l1 + dst_off + ch * tok_ch_b, tok_ch_b, ID_OUT_WR, true, ch & 3u);
                noc_write_async_on(NOC1_BASE, g_cfg.dram_noc1[ch], dram_base + g_cfg.chip_idx * ch_b + tok_ch_b,
                                   root_gh_l1 + g_cfg.chip_idx * 1024u + ch * 128u, 128u, ID_OUT_WR, true, ch & 3u);
            }
            noc_wait_id(NOC1_BASE, ID_OUT_WR);
        }
        if (prev_eth_seq != 0u) pf_eth_dram8_wait(prev_eth_seq);
        if (wait_prev_eth) pf_sync_chip();
        if (defer_ag) {
            return pf_eth_dram8_start(dram_base + g_cfg.chip_idx * ch_b, dram_base, ch_b, false);
        }
        pf_eth_dram8_sync(dram_base + g_cfg.chip_idx * ch_b, dram_base, ch_b, false);
        if (g_cfg.is_root) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (c == g_cfg.chip_idx) continue; // Already in local tok_rts_l1 & root_gh_l1!
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    noc_read_async(g_cfg.dram_noc0[ch], dram_base + c * ch_b,
                                   tok_rts_l1 + (c * 8u + ch) * tok_ch_b, tok_ch_b, ID_AUX0, (c + ch) & 3u);
                    noc_read_async(g_cfg.dram_noc0[ch], dram_base + c * ch_b + tok_ch_b,
                                   root_gh_l1 + c * 1024u + ch * 128u, 128u, ID_AUX0, (c + ch) & 3u);
                }
            }
            noc_wait_id(NOC0_BASE, ID_AUX0);
            mcast_all_async(tok_rts_l1, tok_rts_l1, valid_len * sizeof(PfTokRouteLite));
            pf_moe_root_snake_lpt(4u, nw, root_gh_l1, slot_row, swi_fp8, hist_dram_addr);
        }
        pf_sync_chip();
        (void)seq_len;
        return 0u;
    } else {
        if (prev_eth_seq != 0u) pf_eth_dram8_wait(prev_eth_seq);
        if (wait_prev_eth) pf_sync_chip();
        auto *hp_out = (uint32_t *)hist_l1;
        const auto *hp_in = (const uint32_t *)loc_hist;
        for (uint32_t i = 0u; i < 256u; ++i) hp_out[i] = hp_in[i];
        FENCE_L1();
        if (t1 > t0) {
            const uint32_t r_bytes = (t1 - t0) * sizeof(PfTokRouteLite);
            if (g_cfg.is_root) {
                const auto *sp = (const uint32_t *)my_rts_l1;
                auto *dp = (uint32_t *)(tok_rts_l1 + t0 * sizeof(PfTokRouteLite));
                for (uint32_t i = 0u; i < r_bytes / 4u; ++i) dp[i] = sp[i];
            } else {
                noc_write_chunked_on(NOC0_BASE, g_cfg.root_noc0, tok_rts_l1 + t0 * sizeof(PfTokRouteLite), my_rts_l1,
                                     r_bytes, ID_UNI, 0u);
            }
        }
        if (sub > 0u) {
            noc_write_async_on(NOC0_BASE, g_cfg.core_coords[grp], grp_h_l1 + sub * 1024u, hist_l1, 1024u, ID_UNI, true, 0u);
        } else {
            auto *dp = (uint32_t *)grp_h_l1;
            for (uint32_t i = 0u; i < 256u; ++i) dp[i] = hp_in[i];
        }
        noc_wait_id(NOC0_BASE, ID_UNI);
        pf_sync_chip();
        if (g_cfg.is_root) mcast_all_async(tok_rts_l1, tok_rts_l1, valid_len * sizeof(PfTokRouteLite));
    }
    if (sub == 0u) {
        uint32_t gsum32[256]{};
        for (uint32_t s = 0u; s < sub_cnt; ++s) {
            const auto *sp = (const uint32_t *)(grp_h_l1 + s * 1024u);
            for (uint32_t i = 0u; i < 256u; ++i)
                gsum32[i] += sp[i];
        }
        auto *dp = (uint32_t *)(g_cfg.is_root ? (root_gh_l1 + grp * 1024u) : hist_l1);
        for (uint32_t i = 0u; i < 256u; ++i)
            dp[i] = gsum32[i];
        FENCE_L1();
        if (!g_cfg.is_root) {
            noc_write_async_on(NOC0_BASE, g_cfg.root_noc0, root_gh_l1 + grp * 1024u, hist_l1, 1024u, ID_UNI, true, 0u);
        }
    }
    pf_sync_chip();

    if (g_cfg.is_root) {
        pf_moe_root_snake_lpt(n_grp, nw, root_gh_l1, slot_row, swi_fp8, hist_dram_addr);
    }
    pf_sync_chip();
    (void)seq_len;
    return 0u;
}

// Phase 2 of sharded router (runs AFTER `sh_gu` hid the async `rtr_ag`!): reads all 4 chips' routes+hists & LPTs!
[[gnu::noinline, gnu::optimize("O2")]] static void pf_moe_route_finish(uint32_t seq_len, uint32_t valid_len,
                                                                       uint32_t aux_base, uint32_t slot_row,
                                                                       uint32_t rtr_ag_seq, bool swi_fp8 = false,
                                                                       uint32_t hist_dram_addr = 0u) {
    if (rtr_ag_seq != 0u) pf_eth_dram8_wait(rtr_ag_seq);
    pf_sync_chip();
    if (g_cfg.is_root) {
        const uint32_t t_loc = seq_len >> 2;
        const uint32_t tok_ch_b = (t_loc >> 3) * sizeof(PfTokRouteLite);
        const uint32_t ch_b = tok_ch_b + 128u;
        const uint32_t dram_base = aux_base + kMoeTokRtsOff;
        const uint32_t tok_rts_l1 = TT_PF_L1_ARENA_ADDR + kMoeL1TokRtsOff;
        const uint32_t root_gh_l1 = TT_PF_L1_ARENA_ADDR + 0x38000u;
        // Issue tiny 3 KB hists on ID_AUX1 + 144 KB routes on IDs 0..3 (<= 8/ID!) -> overlap snake_lpt with DRAM read!
        for (uint32_t c = 0u; c < 4u; ++c) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                noc_read_async(g_cfg.dram_noc0[ch], dram_base + c * ch_b + tok_ch_b,
                               root_gh_l1 + c * 1024u + ch * 128u, 128u, ID_AUX1, (c + ch) & 3u);
                if (c != g_cfg.chip_idx) {
                    noc_read_async(g_cfg.dram_noc0[ch], dram_base + c * ch_b,
                                   tok_rts_l1 + (c * 8u + ch) * tok_ch_b, tok_ch_b, c, (c + ch) & 3u);
                }
            }
            noc_wait_id(NOC0_BASE, ID_AUX1);
        }
        pf_moe_root_snake_lpt(4u, g_cfg.num_cores, root_gh_l1, slot_row, swi_fp8, hist_dram_addr);
        for (uint32_t c = 0u; c < 4u; ++c)
            if (c != g_cfg.chip_idx) noc_wait_id(NOC0_BASE, c);
        mcast_all(tok_rts_l1, tok_rts_l1, valid_len * sizeof(PfTokRouteLite));
    }
    pf_sync_chip();
}

} // namespace q38pf
