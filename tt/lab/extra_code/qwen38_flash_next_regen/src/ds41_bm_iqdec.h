// SPDX-License-Identifier: Apache-2.0
// tt-strata Q-D D2-a step 1: IQ decode bench op for the batch_mtp test image (opt-in build: `make.py --env TT_BM_IQDEC=1`, which
// defines TT_BM_WITH_IQDEC_TEST; its test image sets DS41_IQDEC_OP and drops the other component-test ops to make room).
// Included by brisc_qwen38_batch_mtp.cpp, which includes ds41_iqdec.h first (at global scope).
//
// TT_BM_OP_IQDEC_TEST. The host puts the codebook blob (DS41_IQDEC_TABLES_BYTES, ds41_iqdec_check.py `tables`) in the root's L1 at
// DS41_IQDEC_TABLES_ADDR; the root multicasts it to every core. Then each active helper h streams its chunks of IQ blocks from DRAM
// channel h & 7 (chunk i at arg0 + ((h >> 3) * arg2 + i) * stride, stride = 64-aligned chunk bytes) into two W_STAGE slots and
// decodes each into SCRATCH with ds41_iqdec.h.
//   arg1 mode: 0 IQ2_XXS fp32, 1 IQ2_XS fp32, 2 IQ1_M fp32, 3 IQ2_XXS bytes + scales, 4 read only (no decode)
//   arg2 chunks per helper, arg3 blocks per chunk (<= 64)
//   arg4 flags: bit 0 L1 only (read chunk 0 once, decode it arg2 times), bit 1 helper 0 only
// Out: st.total_cycles = wall cycles of the whole decode phase (root barrier); helper 0's last decoded chunk is copied to the root's
// SUB_BUF (fp32: 1 KB a block; bytes: 256 B a block, then 8 floats a block).
#pragma once

#if defined(DS41_IQDEC_OP)

#define DS41_IQDEC_TABLES_ADDR TT_BM_L1_W_PREFETCH_ADDR
#define DS41_IQDEC_TABLES_BYTES 23680u // iq2xxs 2048 + iq2xs 4096 + iq1s 16384 + sign8 1024 + ksigns 128

static inline Ds41IqTables ds41_tables_l1() {
    const uint32_t b = DS41_IQDEC_TABLES_ADDR;
    return Ds41IqTables{(const uint32_t *)b, (const uint32_t *)(b + 2048u), (const uint32_t *)(b + 6144u),
                        (const uint8_t *)(b + 23552u), (const uint32_t *)(b + 22528u)};
}

static inline uint32_t ds41_block_bytes(uint32_t mode) { return mode == 1u ? 74u : (mode == 2u ? 56u : 66u); }

[[gnu::noinline, gnu::optimize("O2")]] static void ds41_decode_chunk(uint32_t mode, const uint8_t *src, uint32_t nblk,
                                                                     uint8_t *dst, const Ds41IqTables &t) {
    if (mode == 0u) {
        for (uint32_t b = 0u; b < nblk; ++b) {
            ds41_iq2_xxs_to_f32(src + b * 66u, (float *)dst + b * 256u, t);
        }
    } else if (mode == 1u) {
        for (uint32_t b = 0u; b < nblk; ++b) {
            ds41_iq2_xs_to_f32(src + b * 74u, (float *)dst + b * 256u, t);
        }
    } else if (mode == 2u) {
        for (uint32_t b = 0u; b < nblk; ++b) {
            ds41_iq1_m_to_f32(src + b * 56u, (float *)dst + b * 256u, t);
        }
    } else if (mode == 3u) {
        for (uint32_t b = 0u; b < nblk; ++b) {
            ds41_iq2_xxs_to_i8(src + b * 66u, (uint32_t *)dst + b * 64u, (float *)(dst + nblk * 256u) + b * 8u, t);
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_iqdec_test(const BmCmd &cmd, volatile BmStatus &st) {
    const uint32_t mode = cmd.arg1, nchunks = cmd.arg2, nblk = cmd.arg3, flags = cmd.arg4;
    const uint32_t cbytes = nblk * ds41_block_bytes(mode);
    const uint32_t cstride = (cbytes + 63u) & ~63u;

    ++g_round;
    if (g_cfg.core_idx == 0u) {
        mcast_all_src_dst(DS41_IQDEC_TABLES_ADDR, DS41_IQDEC_TABLES_ADDR, DS41_IQDEC_TABLES_BYTES);
        round_barrier_all(g_cfg.num_helpers, g_round);
    } else if (!g_cfg.is_lead) {
        round_contribute(0u, 0u, 0u, g_cfg.helper_idx, g_round);
        wait_round(g_round);
    } else {
        wait_round(g_round);
    }

    const uint32_t t0 = wall_clock_lo();
    ++g_round;
    const uint32_t seq = g_round;
    if (!g_cfg.is_lead) {
        const uint32_t h = g_cfg.helper_idx;
        const bool active = (nchunks > 0u) && (nblk > 0u) && (nblk <= 64u) && (((flags & 2u) == 0u) || h == 0u);
        if (active) {
            const Ds41IqTables t = ds41_tables_l1();
            const uint32_t coord = g_cfg.dram_coord[h & 7u];
            const uint32_t base = cmd.arg0 + (h >> 3) * nchunks * cstride;
            uint8_t *out = (uint8_t *)TT_BM_L1_SCRATCH_ADDR;
            if (flags & 1u) {
                noc_read_async(coord, base, TT_BM_L1_W_STAGE_ADDR, cbytes, 0u);
                noc_wait_id(NOC0_BASE, 0u);
                for (uint32_t i = 0u; i < nchunks; ++i) {
                    ds41_decode_chunk(mode, (const uint8_t *)TT_BM_L1_W_STAGE_ADDR, nblk, out, t);
                }
            } else {
                for (uint32_t i = 0u; i < 2u && i < nchunks; ++i) {
                    noc_read_async(coord, base + i * cstride, TT_BM_L1_W_STAGE_ADDR + i * TT_BM_W_SLOT_STRIDE, cbytes, i);
                }
                for (uint32_t i = 0u; i < nchunks; ++i) {
                    const uint32_t slot = i & 1u;
                    const uint32_t stage = TT_BM_L1_W_STAGE_ADDR + slot * TT_BM_W_SLOT_STRIDE;
                    noc_wait_id(NOC0_BASE, slot);
                    ds41_decode_chunk(mode, (const uint8_t *)stage, nblk, out, t);
                    if (i + 2u < nchunks) {
                        noc_read_async(coord, base + (i + 2u) * cstride, stage, cbytes, slot);
                    }
                }
            }
            if (h == 0u && mode < 4u) {
                const uint32_t ob = (mode == 3u) ? nblk * 288u : nblk * 1024u;
                FENCE_L1();
                for (uint32_t off = 0u; off < ob; off += 16384u) {
                    const uint32_t len = (ob - off < 16384u) ? (ob - off) : 16384u;
                    noc_write_async(g_cfg.root_noc0, TT_BM_L1_SUB_BUF_ADDR + off, TT_BM_L1_SCRATCH_ADDR + off, len, ID_SYNC);
                    noc_wait_id(NOC0_BASE, ID_SYNC);
                }
            }
        }
        round_contribute(0u, 0u, 0u, h, seq);
        wait_round(seq);
    } else if (g_cfg.core_idx == 0u) {
        round_barrier_all(g_cfg.num_helpers, seq);
        st.total_cycles = wall_clock_lo() - t0;
    } else {
        wait_round(seq);
    }
}
#endif
