// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared on-device `OP_CACHE_COPY` descriptor for CoW Paged GDDR6 Prefix Cache save/restore/zero/L1-sync
// across both Track 1 (`brisc_qwen38_decode`) and Track 2 (`brisc_qwen38_batch_mtp`).
#pragma once

#include <stdint.h>

#define TT_Q38_CC_MODE_SAVE 0u      // active slot -> cache snapshot + new CoW KV/idx_k pages
#define TT_Q38_CC_MODE_RESTORE 1u   // cache snapshot + CoW KV/idx_k pages -> active slot
#define TT_Q38_CC_MODE_ZERO_SLOT 2u // zero active slot recurrent state (+ optional L1 sync)
#define TT_Q38_CC_MODE_SYNC_L1 3u   // flush L1 -> DRAM active slot and/or load DRAM active slot -> L1

#define TT_Q38_CC_FLAG_FLUSH_L1 (1u << 0)     // flush active L1 GDN/conv/QSA-tail/PLE -> DRAM slot before op
#define TT_Q38_CC_FLAG_LOAD_L1 (1u << 1)      // load DRAM slot -> active L1 GDN/conv/QSA-tail/PLE after op
#define TT_Q38_CC_FLAG_SYNC_B8_CONV (1u << 2) // sync Track 2 B>1 L1 conv_b8 (`TT_BM_L1_GDN_CONV_B8_ADDR`)
#define TT_Q38_CC_FLAG_COPY_HRES (1u << 3)    // copy active_hres_addr <-> pool_hres (10,240 B on ch 0..3)

#define TT_Q38_CC_MAX_PAGES 2048u // 2048 * 128 tokens = 262,144 max context!

struct Q38CacheCopyDesc {
    uint32_t mode;
    uint32_t flags;
    uint32_t uslot;            // active user slot (0..7)
    uint32_t snap_slot;        // prefix cache recurrent snapshot slot (0..N_snap-1)
    uint32_t num_layers;       // backbone layers (48)
    uint32_t has_mtp;          // 1 if Layer 48 MTP QSA layer is present
    uint32_t kv_start_page;    // SAVE: starting logical page to copy (shared full pages skipped)
    uint32_t num_copy_pages;   // SAVE: pages to copy; RESTORE: total pages [0..num_copy_pages)
    uint32_t prefix_len;       // exact token count (for zeroing unused idx_k rows beyond prefix_len>>2)
    uint32_t kv_blk_bytes;     // 2176 (BFP8) or 1152 (BFP4)
    uint32_t active_hres_addr; // DRAM ch 0..3: active slot handoff_hres (10,240 B)
    uint32_t pool_gdn_state;   // DRAM all 8 chs: [N_snap][gdn_layers][12 * 8192 B]
    uint32_t pool_gdn_conv;    // DRAM all 8 chs: [N_snap][gdn_layers][20 * 192 B]
    uint32_t pool_qsa_tail;    // DRAM all 8 chs (ch = snap_slot & 7): [ceil(N_snap/8)][qsa_layers][10240 B]
    uint32_t pool_ple_hist;    // DRAM ch 0..3: [N_snap][46080 B]
    uint32_t pool_hres;        // DRAM ch 0..3: [N_snap][10240 B]
    uint32_t pool_kv_pages;    // DRAM all 8 chs: [N_pages][qsa_layers][4 * kv_blk_bytes]
    uint32_t pool_ik_pages;    // DRAM all 8 chs: [N_pages][qsa_layers][4 * 256 B]
    uint32_t page_ids_dram;    // DRAM ch 0: uint16_t[2048] mapping logical page p -> physical pool pid
    uint32_t qsa_layer_cnt;    // 12 or 13 (12 backbone + optional Layer 48 MTP)
    uint32_t gdn_layer_cnt;    // 36
    uint32_t pad[3];
};
static_assert(sizeof(Q38CacheCopyDesc) == 96u);
