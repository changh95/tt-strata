// tt-strata Q-D D3: the descriptors the host writes and the DeepSeek firmware reads (ds41_attn.h, ds41_moe.h, ds41_tail.h,
// ds41_forward.h; the host: ds41_engine.h, ds41_bm_check.cpp). Plain data only, so both sides include it.
#pragma once

#include <stdint.h>

#include "ds41_fw.h"

// One layer's attention inputs (all DRAM addresses; strips on all 8 channels, the rest on channel 0). 128 B: the start of the misc
// block every core holds at TT_DS41_L1_ATT_MISC_ADDR.
struct Ds41AttnDesc {
    uint32_t wa_dram, wa_sb;            // wq_a (20 strips) + wkv (8) of this chip, K 5120, BFP8
    uint32_t wqb_dram, wqb_sb;          // wq_b: this chip's 16 heads, 512 strips, K 1280, BFP8
    uint32_t woa_dram, woa_sb;          // wo_a: this chip's 2 groups, 128 strips, K 4096, BFP8
    uint32_t wob_dram, wob_sb;          // wo_b: this chip's 1,280 rows, 80 strips, K 8192, BFP8
    uint32_t ring_dram;                 // the window ring: slot s on channel s & 7 at ring + (s >> 3) * 1024, BF16 [512]
    uint32_t pos;                       // this token's position
    uint32_t flags;                     // TT_DS41_ATT_*
    uint32_t ratio;                     // 0, 1 or 2
    uint32_t cmp_dram, cmp_sb, cmp_n;   // kv sources: cmp_wkv (8 strips) [+ cmp_wgate (8) at ratio 2] of this chip, BF16 K 5120
    uint32_t ixp_dram, ixp_sb, ixp_n;   // index sources: ix_proj [32][5120] BF16, its 2 strips on chip 0 (ixp_n = 2 there, else 0)
    uint32_t ixq_dram, ixq_sb;          // index sources: ix_wq_b, this chip's 1,024 rows (64 strips), BF16 K 1280
    uint32_t ixk_dram;                  // kv sources: ix_wk [128][512] BF16, channel 0
    uint32_t state_dram;                // ratio-2 kv sources: ks [2][512], ss [2][512] FP32, channel 0
    uint32_t ckv_dram;                  // the compressed latents attended / appended: row r on ch r & 7 at + (r >> 3) * 1024, BF16 [512]
    uint32_t ik_dram;                   // the index keys read / appended: row r on ch r & 7 at + (r >> 3) * 512, FP32 [128]
    // D4a-1 (index sources; shared by all layers): this chip's index scores, value i of its quarter in 16-value groups G = i / 16
    // on channel (G >> 3) & 7 at + (G >> 6) * 512 + (G & 7) * 64; the candidate source's block scores gathered over the chips
    // (4 shards of cand_sh bytes a channel, the same layout inside a shard); the candidate blocks as bits (channel 0)
    uint32_t score_dram, cand_dram, cand_sh, cmask_dram;
    // the prefill's candidate blocks (ds41_pf_attn_sel): each helper's 8 queries' block scores (scratch, [helper][8] regions of
    // pf_cand_q bytes a channel, the score layout inside) and every query's bits, gathered as SEL (2 KB a query)
    uint32_t pf_cand_scr, pf_cand_q, pf_cmask_dram;
    uint32_t pad[1];
};
static_assert(sizeof(Ds41AttnDesc) == 128u);

struct Ds41MoeDesc {
    uint32_t rtr_dram, rtr_sb;          // router [384][5120] BF16: 24 strips, the same on every chip
    uint32_t shgu_dram, shgu_sb;        // shared w1 (36 strips) then w3 (36) of this chip, BFP8 K 5120
    uint32_t shdn_dram, shdn_sb;        // shared w2, this chip's 80 strips, BFP8 K 2304
    uint32_t gu_dram, gu_sb;            // routed w1 / w3 slots (Hot BFP4 K 5120)
    uint32_t dn_dram, dn_sb;            // routed w2 slots (Hot BFP4 K 2304)
    uint32_t slot_dram;                 // the layer's slot table: [384] u16 on channel 0 (Hot slot, WARM|slot, or MISS)
    float lim, lim_sh;                  // SwiGLU clamps (routed, shared)
    uint32_t pad[3];
};
static_assert(sizeof(Ds41MoeDesc) == 64u);

// Phase S2: Warm SFPU-IQ tier descriptor stored at word TT_DS41_MOE_MISC_WARM (400) inside the 4 KB moe_misc_dram block.
struct Ds41WarmDesc {
    uint32_t wgu_dram, wgu_sb;          // Warm SFPU-IQ gate/up slots (9 strips/ch/slot, 8-ch striped)
    uint32_t wdn_dram, wdn_sb;          // Warm SFPU-IQ down slots    (10 strips/ch/slot, 8-ch striped)
    uint32_t gu_fmt;                    // TT_DS41_SIQ_IQ1_M (29) / IQ2_XXS (16) / IQ2_XS (17), 0 = disabled
    uint32_t dn_fmt;                    // TT_DS41_SIQ_IQ1_M (29) / IQ2_XXS (16) / IQ2_XS (17), 0 = disabled
    uint32_t pad[2];
};
static_assert(sizeof(Ds41WarmDesc) == 32u);

// Phase S3: Device-DMA expert swap op (64 B each, up to 16 ops in DRAM ch0 batch for TT_DS41_OP_WARM_SWAP).
struct Ds41WarmSwapOp {
    uint32_t gu_dram, gu_sb;            // destination gate/up DRAM base + strip bytes (9 strips/ch)
    uint32_t dn_dram, dn_sb;            // destination down DRAM base + strip bytes (10 strips/ch)
    uint32_t q;                         // destination slot index (0 .. n_slots-1)
    uint32_t host_lo, host_hi;          // this chip's pinned host staging IOVA: [72 gu strips][80 dn strips]
    uint32_t pad[9];
};
static_assert(sizeof(Ds41WarmSwapOp) == 64u);

struct Ds41MoePicks {
    uint32_t ids[TT_DS41_TOP_K];        // ascending expert id
    uint32_t slots[TT_DS41_TOP_K];      // slot or TT_DS41_SLOT_MISS
    float wts[TT_DS41_TOP_K];
    uint32_t n_miss;
    uint32_t pad[13];
};
static_assert(sizeof(Ds41MoePicks) == 128u);

struct Ds41TailDesc {
    uint32_t wkv_dram, wkv_sb;          // Engram wkv [25600][6144], this chip's 6,400 rows (400 strips), BFP8
    uint32_t qk_dram;                   // Engram q * k [4][5120] F32, channel 0
    uint32_t head_dram, head_sb;        // the head [129280][5120], this chip's 32,320 rows (2,020 strips), BFP8
    uint32_t onorm_dram;                // output_norm [5120] F32, channel 0
    float eps;
    uint32_t pad[9];
};
static_assert(sizeof(Ds41TailDesc) == 64u);

#define TT_DS41_FWD_HEAD 1u            // compute the head and the token (prompt tokens before the last skip it)
#define TT_DS41_FWD_LANE 2u            // the CPU lane is on (else a missed expert contributes nothing)
#define TT_DS41_FWD_DUMP 4u            // owners write the state after every layer to dump_dram ([layer][4][5120] F32, channel 0)
#define TT_DS41_FWD_LOGITS_BF16 8u     // Phase 3: helpers convert chip's 32,320 logits to BF16 in-place (2x faster non-greedy readback)
#define TT_DS41_FWD_TAPS 16u           // Wave 2-2: capture hc_mean(h) entering layers 37, 38, 39 -> g.tap_dram ([1][3][5120] F32)
#define TT_DS41_COLD_BFP4 0xFEu        // Phase 4: pre-packed BFP4 strip in cold staging (supports ANY ggml type + skips BRISC IQ decode)
#define TT_DS41_MAX_USERS 4u           // D4b: max concurrent user slots (1..4)
#define TT_DS41_CMD_SLOT_SHIFT 20u     // D4b: BmCmd::flags bits [23:20] select user slot for OP_FORWARD / OP_FORWARD_PF
#define TT_DS41_CMD_SLOT_MASK 0xFu

struct Ds41GlobalDesc {                // 256 B, then n_layers Ds41LayerDesc
    uint32_t n_layers;
    uint32_t pos;                      // the command's position (arg1) replaces it
    uint32_t flags;                    // the command's flags (arg2) replace it
    uint32_t rope_plain_dram;          // cos / sin of every position, plain theta: row p on channel p & 7 at + (p >> 3) * 256
    uint32_t rope_yarn_dram;           // the same with the compressed layers' YaRN theta
    uint32_t embed_in_dram;            // the token's embedding row, F32 [5120], channel 0 (the host writes it)
    uint32_t engram_in_dram;           // the token's Engram rows, BF16 [2][6144], channel 0 (the host writes them)
    uint32_t engram_layer[2];          // 1, 14
    uint32_t engram_misc_dram[2];      // Ds41TailDesc (wkv, qk, eps) of each Engram layer, channel 0
    uint32_t tail_misc_dram;           // Ds41TailDesc (head, output_norm, eps), channel 0
    uint32_t lane_rec_dram;            // the CPU lane's record (chip 0's DRAM channel 0)
    uint32_t dump_dram;                // TT_DS41_FWD_DUMP's target
    uint32_t hc_iters;
    float eps, hc_eps;
    uint32_t lane_rec_host_lo;         // Phase 3: pinned device-writable host mailbox IOVA (0:0 = fall back to lane_rec_dram)
    uint32_t lane_rec_host_hi;
    uint32_t tap_dram;                 // Wave 2-2: TT_DS41_FWD_TAPS target ([1][3][5120] F32, ch 0)
    uint32_t slot_ring_stride;         // D4b: per-user-slot DRAM offset for ring_dram (16 KB/ch)
    uint32_t slot_state_stride;        // D4b: per-user-slot DRAM offset for state_dram (8 KB, ch 0)
    uint32_t slot_ckv_r1, slot_ckv_r2; // D4b: per-user-slot DRAM offset for ckv_dram (ratio 1 / ratio 2)
    uint32_t slot_ik_r1, slot_ik_r2;   // D4b: per-user-slot DRAM offset for ik_dram (ratio 1 / ratio 2)
    uint32_t pad[38];
};
static_assert(sizeof(Ds41GlobalDesc) == 256u);

struct Ds41LayerDesc {                 // 64 B
    uint32_t attn_misc_dram;           // 16 KB: Ds41AttnDesc + its floats (TT_DS41_ATT_MISC_*); pos and the cos / sin are patched here
    uint32_t moe_misc_dram;            // Ds41MoeDesc + the router bias
    uint32_t fn_attn_dram, fn_ffn_dram;     // hc_fn owner-major (ds41_mhc_owner_load)
    uint32_t attn_norm_dram, ffn_norm_dram; // F32 [5120], channel 0
    uint32_t mhc_attn_dram, mhc_ffn_dram;   // base [24], scale [3], channel 0 (128 B)
    uint32_t pad[8];
};
static_assert(sizeof(Ds41LayerDesc) == 64u);
#define TT_DS41_FWD_DESC_BYTES (256u + TT_DS41_LAYERS * 64u)
static_assert(TT_DS41_FWD_DESC_BYTES <= 0x6000u);                     // the L1 layer-descriptor region (24 KB)

// Wave 2-1 / Phase S3 (DSpark + Hybrid verify & D4b multi-user): multi-token verify window descriptor (256 B on DRAM ch 0).
#define TT_DS41_MAX_VER 8u
#define TT_DS41_VER_TAPS 1u            // capture hc_mean(h) entering layers 37, 38, 39 -> tap_dram ([T][3][5120] F32)
#define TT_DS41_VER_SAVE_LOGITS 2u     // write chip's logits [T][32320] F32 (or BF16 if LOGITS_BF16) -> logits_dram
#define TT_DS41_VER_BACKUP 4u          // save overwritten ring slots -> ring_bak_dram & ratio-2 state -> cmp_snap_dram
#define TT_DS41_VER_MULTI 8u           // D4b: distinct user slots tok_slot[t] at independent positions tok_pos[t]

struct Ds41VerifyDesc {                // 256 B
    uint32_t p0;                       // first token's position (when !MULTI)
    uint32_t T;                        // verify window / batch length (1 .. TT_DS41_MAX_VER)
    uint32_t ver_flags;                // TT_DS41_VER_*
    uint32_t n_layers;                 // <= TT_DS41_LAYERS (0: use g.n_layers)
    uint32_t embed_dram;               // [T][5120] F32, ch 0
    uint32_t engram_dram;              // [2][T][6144] BF16, ch 0
    uint32_t rope_dram;                // [T][3][64] F32: plain(pos_t), yarn(pos_t), yarn(max(pos_t-1,0)), ch 0
    uint32_t ring_bak_dram;            // [40][TT_DS41_MAX_VER] x 1024 B BF16, ch 0 (old ring rows before step 2)
    uint32_t cmp_snap_dram;            // [40][TT_DS41_MAX_VER] x 8192 B F32, ch 0 (ratio-2 state after token t)
    uint32_t tap_dram;                 // [TT_DS41_MAX_VER][3][5120] F32, ch 0 (hc_mean entering layers 37, 38, 39)
    uint32_t logits_dram;              // [TT_DS41_MAX_VER][32320] F32 (or BF16), ch 0
    uint32_t q_scr_dram;               // [TT_DS41_MAX_VER][16][512] F32, ch 0
    uint32_t o_scr_dram;               // [TT_DS41_MAX_VER][2][4096] BF16, ch 0
    uint32_t cmask_ver_dram;           // [TT_DS41_MAX_VER][2048] u32, ch 0 (per-token candidate blocks from layer 20)
    uint32_t lane_out_dram;            // [TT_DS41_MAX_VER][1280] F32, ch 0 (host writes batched CPU lane output here)
    uint32_t ixq_scr_dram;             // [TT_DS41_MAX_VER][4][1024] F32 (16 KB/tok), ch 0 (gathered indexer Q)
    uint32_t base_slot;                // D4b: user slot (0..3) when !MULTI
    uint32_t tok_pos[TT_DS41_MAX_VER]; // D4b: per-token position when TT_DS41_VER_MULTI is set
    uint32_t tok_slot[TT_DS41_MAX_VER];// D4b: per-token user slot (0..3) when TT_DS41_VER_MULTI is set
    uint32_t score_ver_dram;           // S1: 8-ch T-batched indexer scores [TT_DS41_MAX_VER][score_ver_stride]
    uint32_t score_ver_stride;         // S1: per-token byte stride per channel inside score_ver_dram
    uint32_t pad[29];
};
static_assert(sizeof(Ds41VerifyDesc) == 256u);

// Wave 2-2: DeepSeek-V4.1 DSpark speculative drafter descriptors (3 blocks, block_size = 5, 128 experts top-3, Markov rank 256).
#define TT_DS41_DSPARK_BLOCKS 3u
#define TT_DS41_DSPARK_EXPERTS 128u
#define TT_DS41_DSPARK_TOPK 3u
#define TT_DS41_DSPARK_MAX_T 5u
#define TT_DS41_DSPARK_RANK 256u
#define TT_DS41_DSPARK_NOISE_TOK 128799u
#define TT_DS41_DSPARK_DUMP_X 1u       // flag on OP_DSPARK_DRAFT: keep pre-norm xh[T][5120] F32 in x_scr_dram (always written)

struct Ds41DsparkBlockDesc {           // 128 B
    uint32_t attn_misc_dram;           // 16 KB ch 0: Ds41AttnDesc (window-only, ratio = 0) + qn/kvn/sink
    uint32_t fn_attn_dram, fn_ffn_dram;
    uint32_t attn_norm_dram, ffn_norm_dram;
    uint32_t mhc_attn_dram, mhc_ffn_dram;
    uint32_t rtr_dram, rtr_sb;         // router [128][5120] BF16: 8 strips replicated
    uint32_t rtr_bias_dram;            // [128] F32 ch 0 (512 B)
    uint32_t shgu_dram, shgu_sb;       // shared w1 (36) + w3 (36) strips BFP8 K 5120
    uint32_t shdn_dram, shdn_sb;       // shared w2 80 strips BFP8 K 2304
    uint32_t exp_host_lo, exp_host_hi; // this chip's pinned BFP4 host arena for overflow experts [n_dram_exp..127]
    uint32_t gu_sb, dn_sb;             // 46080, 20736 (64-B aligned)
    float lim, lim_sh;                 // SwiGLU clamps (10.0f)
    uint32_t exp_dram_gu, exp_dram_dn; // GDDR6 BFP4 slots for experts [0..n_dram_exp-1] (9*gu_sb / 10*dn_sb per slot, 8-ch)
    uint32_t n_dram_exp;               // number of DSpark experts per block resident in GDDR6 (0..128)
    uint32_t pad[9];
};
static_assert(sizeof(Ds41DsparkBlockDesc) == 128u);

struct Ds41DsparkDesc {                // 512 B on DRAM ch 0
    uint32_t fc_dram[3];               // 3 x 80 strips BFP8 K 5120 (chip's 1,280 rows of fc.weight split across 3 target layers)
    uint32_t fc_sb;                    // align64(5120 * 17) = 87040
    uint32_t enc_norm_dram;            // enc.output_norm [5120] F32, ch 0
    uint32_t out_norm_dram;            // output_norm [5120] F32, ch 0
    uint32_t mk_w1_host_lo, mk_w1_host_hi; // pinned host RAM: markov_w1 [129280][256] BF16 (512 B/row)
    uint32_t mk_w2_dram, mk_w2_sb;     // chip's 2,020 strips BF16 K 256 (8,192 B/strip, 8-ch striped)
    uint32_t conf_proj_dram;           // conf_proj [5376] F32, ch 0 (21,504 B)
    uint32_t embed_dram;               // [5][5120] F32, ch 0 (host writes [y, noise x (T-1)])
    uint32_t rope_dram;                // [128][64] F32, ch 0 (plain RoPE for seed <=128 or draft <=5)
    uint32_t logits_dram;              // 8-ch striped [5][253 strips/ch][64 B] F32 (chip's 32,320 logits x 5)
    uint32_t x_scr_dram;               // [5][5120] F32, ch 0 (pre-norm collapsed xh for conf head & oracle dump)
    uint32_t q_scr_dram;               // [5][16][512] F32, ch 0
    uint32_t o_scr_dram;               // [5][2][4096] BF16, ch 0
    uint32_t hc_iters;
    float eps, hc_eps;
    uint32_t pad[12];
    Ds41DsparkBlockDesc blk[TT_DS41_DSPARK_BLOCKS];
};
static_assert(sizeof(Ds41DsparkDesc) == 512u);
