// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ckernel_ops.h"
#include "constants.h"
#include "fw.h"
#include <bit>
#include <stdint.h>

#include "kernels_sfpu.inc"

static constexpr uint32_t squares_replay = 0u;
static constexpr uint32_t scale_weight_replay = squares_replay + sfpu_squares_body_instruction_count;
static_assert(scale_weight_replay + sfpu_scale_weight_body_instruction_count <= 32u);

#define NOC_COUNTER_CLEAR 0x060u
#define NOC_CMD_BUF_AVAIL 0x064u
#define NOC_COUNTER_BASE 0x200u
#define NOC_MST_REQS_OUTSTANDING_ID0 16u
#define NOC_CTRL_RD_NONPOSTED 0x10u
#define NOC_CTRL_WR_NONPOSTED 0x12u
#define NOC_CTRL_AT_POSTED 0x01u
#define NOC_AT_INCR_GET 0x107Cu // NOC_AT_WRAP(31) | NOC_AT_INS_INCR_GET

#define NOC_READ_CMD_BUF 0u
#define NOC_WRITE_CMD_BUF 1u
#define NOC_ATOMIC_CMD_BUF 2u

// Private residual additions can pack a full trailing group; no peer writes these buffers.
static_assert(TT_MOE_OUT_L1_ADDR + (TT_GPT_OSS_DIM + 63u) * sizeof(float) <= TT_MOE_RESIDUAL_L1_ADDR);
static_assert(TT_MOE_RESIDUAL_L1_ADDR + (TT_GPT_OSS_DIM + 63u) * sizeof(float) <= TT_RMS_WEIGHT_L1_ADDR);
static_assert(TT_GPT_OSS_DIM % 64u == 0u && TT_GPT_OSS_QUERY_WIDTH % 64u == 0u);
static_assert(TT_SWIGLU_GATE_L1_ADDR + TT_SWIGLU_EXPERT_BYTES <= TT_SWIGLU_UP_L1_ADDR,
              "SWIGLU gate buffer overlaps up buffer");
static_assert(TT_SWIGLU_UP_L1_ADDR + TT_SWIGLU_EXPERT_BYTES <= TT_SWIGLU_OUT_L1_ADDR,
              "SWIGLU up buffer overlaps output buffer");
static_assert(TT_SWIGLU_OUT_L1_ADDR + TT_SWIGLU_OUTPUT_BYTES <= TT_BFP8_STAGE_L1_ADDR,
              "SWIGLU output buffer overlaps matvec stage");
// SrcB is contiguous BF16; O has the widest input vector.
static_assert(TT_MVMUL_B_L1_ADDR + TT_GPT_OSS_QUERY_WIDTH * sizeof(uint16_t) <= TT_BF16_MVMUL_OUT_L1_ADDR,
              "matvec B operand overlaps the matvec output buffer");
static_assert(TT_BFP8_STAGE_L1_ADDR + 3u * TT_BFP8_STRIP_BYTES <= TT_MOE_OUT_L1_ADDR,
              "matvec stage overlaps FP32 scratch");
static_assert(TT_BF16_STAGE_L1_ADDR + 3u * TT_GPT_OSS_QUERY_WIDTH * 32u <= TT_MOE_OUT_L1_ADDR,
              "BF16 matvec stage overlaps FP32 scratch");

static void cfg(uint32_t reg, uint32_t value) {
    PHYS_WR32(TENSIX_CFG_BASE + reg * sizeof(uint32_t), value);
}

static inline void pack_config(bool read_32b, bool fp32_out, bool l1_accumulate) {
    cfg(18, read_32b ? 1u : 0u);
    cfg(70, fp32_out ? 0x00000001u : 0x00000551u);
    cfg(71, l1_accumulate ? 0x00080000u : 0u);
}

static inline void pack_source_y_stride(uint32_t bytes) {
    // Address units follow the intermediate format, independently of 32-bit Dst reads. X stride stays zero.
    // Kernels leave source Y/carry zero; only packs using nonzero Y need to set this stride.
    cfg(12u, bytes << 16);
}

static inline void math_pack_config(DataFormat src_a, DataFormat src_b, DataFormat pack_intermediate, bool fpu_fp32) {
    // SFPU loads/stores specify their format explicitly; leave the default-format bit clear.
    cfg(1, (uint32_t(src_a) << 17) | (uint32_t(src_b) << 21) | (uint32_t(pack_intermediate) << 25) |
               (uint32_t(fpu_fp32) << 29));
}

static inline void unpack0_config(DataFormat format, uint32_t x_dim, uint32_t y_dim, uint32_t z_dim, bool transpose,
                                  bool unpack_to_dst) {
    cfg(64, (x_dim << 16) | 0x10u | uint32_t(format)); // uncompressed
    cfg(65, (z_dim << 16) | y_dim);
    cfg(72, uint32_t(format) | (uint32_t(transpose) << 8) | (uint32_t(unpack_to_dst) << 11));
    cfg(73, unpack_to_dst ? 0x11u : 0x03u);
    TTI_SETC16(5u, unpack_to_dst ? 0u : 4u); // SRCA_SET_SetOvrdWithAddr
}

static inline void unpack1_descriptor(DataFormat format, uint32_t x_dim) {
    cfg(112, (x_dim << 16) | 0x10u | uint32_t(format)); // uncompressed
}

static inline void unpack0_destination(uint32_t tile_x_dim) {
    cfg(86, (tile_x_dim << 16) | tile_x_dim);
}

struct DramRef {
    uint32_t coord;
    uint32_t addr;
};

static void noc_wr(uint32_t offset, uint32_t value) {
    PHYS_WR32(NOC0_BASE + offset, value);
}

static uint32_t noc_rd(uint32_t offset) {
    return PHYS_RD32(NOC0_BASE + offset);
}

static uint32_t noc_cmd_offset(uint32_t cmd_buf, uint32_t reg) {
    return cmd_buf * NOC_CMD_BUF_OFFSET + reg;
}

static void waypoint(uint32_t value) {
    PHYS_WR32(TT_L1_WAYPOINT_ADDR, value);
}

// Charge elapsed cycles on each tile's BRISC timeline, without draining asynchronous work.
static uint32_t wall_clock() {
    return PHYS_RD32(0xFFB121F0u); // WALL_CLOCK_0, AICLK cycles
}

static void profile_begin() {
    for (uint32_t stage = 0; stage < TT_PROFILE_STAGES; ++stage) {
        PHYS_WR32(TT_L1_PROFILE_STAGE_ADDR + stage * sizeof(uint32_t), 0u);
    }
    PHYS_WR32(TT_L1_PROFILE_MARK_ADDR, wall_clock());
}

static void profile_stage(uint32_t stage) {
    const uint32_t now = wall_clock();
    const uint32_t slot = TT_L1_PROFILE_STAGE_ADDR + stage * sizeof(uint32_t);
    PHYS_WR32(slot, PHYS_RD32(slot) + (now - PHYS_RD32(TT_L1_PROFILE_MARK_ADDR)));
    PHYS_WR32(TT_L1_PROFILE_MARK_ADDR, now);
}

static void set_dma_reg(uint32_t value) {
    tensix_instruction(TT_OP_SETDMAREG(0, value & 0xFFFF, 0, 0));
    tensix_instruction(TT_OP_SETDMAREG(0, value >> 16, 0, 1));
}

static void wait_tensix(uint32_t wait_mask) {
    // GPR63 is reserved for completion; address construction uses GPR0.
    volatile uint32_t *done = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 63u * sizeof(uint32_t));
    *done = 0u;
    // Consume the readback before issuing SETDMAREG: FENCE alone does not drain a BRISC store.
    while (*done) {
    }
    TTI_STALLWAIT(STALL_THCON, wait_mask);
    TTI_SETDMAREG(0u, 1u, 0u, 126u);
    while (!*done) {
    }
}

static void noc_wait_cmd_accepted(uint32_t cmd_buf) {
    while (noc_rd(noc_cmd_offset(cmd_buf, NOC_CMD_CTRL))) {
    }
}

// tt-strata Q-L U1-4 (tt-lab upstream ec2e623): this image turns the NIU command FIFOs on. A command still in its FIFO is not
// counted yet, and CMD_CTRL does not show it.
static void noc_wait_cmd_fifos_empty() {
    while (noc_rd(NOC_CMD_BUF_AVAIL) != 0x10101010u) { // 16 free entries in each command buffer's FIFO
    }
}

// A trigger into a full command FIFO is dropped.
static void noc_trigger(uint32_t cmd_buf) {
    while (!((noc_rd(NOC_CMD_BUF_AVAIL) >> (8u * cmd_buf)) & 0xFFu)) {
    }
    noc_wr(noc_cmd_offset(cmd_buf, NOC_CMD_CTRL), 1u);
}

static void noc_wait_outstanding_id0() {
    noc_wait_cmd_fifos_empty();
    while (noc_rd(NOC_COUNTER_BASE + NOC_MST_REQS_OUTSTANDING_ID0 * sizeof(uint32_t)) & 0xFFu) {
    }
}

static void noc_wait_outstanding_id(uint32_t id) {
    noc_wait_cmd_fifos_empty();
    while (noc_rd(NOC_COUNTER_BASE + (NOC_MST_REQS_OUTSTANDING_ID0 + id) * sizeof(uint32_t)) & 0xFFu) {
    }
}

static void noc_read_to_l1_async_id(uint32_t id, uint32_t src_coord, uint32_t src_addr, uint32_t dst_addr,
                                    uint32_t size) {
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_LO), src_addr);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_HI), src_coord);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_LO), dst_addr);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_PACKET_TAG), id << 10);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_AT_LEN_BE), size);
    noc_trigger(NOC_READ_CMD_BUF);
    noc_wait_cmd_accepted(NOC_READ_CMD_BUF);
}

static void noc_read_to_l1_async(uint32_t src_coord, uint32_t src_addr, uint32_t dst_addr, uint32_t size) {
    noc_read_to_l1_async_id(0u, src_coord, src_addr, dst_addr, size);
}

// Completion only; scalar consumers must flush the noncoherent D$ before reading L1.
static void noc_read_to_l1(uint32_t src_coord, uint32_t src_addr, uint32_t dst_addr, uint32_t size) {
    noc_read_to_l1_async(src_coord, src_addr, dst_addr, size);
    noc_wait_outstanding_id0();
}

// Queued writes skip the acceptance wait after the trigger, so they wait before the next command instead: issuing
// while the previous command is unaccepted (a full command FIFO) drops a write silently, uncounted as outstanding.
template<bool Queued = false>
static void noc_write_from_l1_async(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_addr, uint32_t size) {
    if constexpr (Queued) {
        noc_wait_cmd_accepted(NOC_WRITE_CMD_BUF);
    }
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_LO), src_addr);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_LO), dst_addr);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_HI), dst_coord);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_AT_LEN_BE), size);
    noc_trigger(NOC_WRITE_CMD_BUF);
    if constexpr (!Queued) {
        noc_wait_cmd_accepted(NOC_WRITE_CMD_BUF);
    }
}

// Direct BH DMA addresses work for both pinned host memory and peer BAR mappings.
// Restore MID after command acceptance; subsequent local writes assume it is zero.
// Callers may issue a batch, then wait before reusing its source buffers or signalling completion.
static void noc_write_from_l1_wide_async(uint32_t dst_coord, uint64_t dst_addr, uint32_t src_addr, uint32_t size) {
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), uint32_t(dst_addr >> 32));
    noc_write_from_l1_async(dst_coord, uint32_t(dst_addr), src_addr, size);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), 0u);
}

static inline void set_base_cfg(L1Base base, uint32_t l1_addr) {
    cfg(uint32_t(base), l1_addr / 16u - 1u);
}

static inline void set_base_cfg_pipelined(L1Base base, uint32_t l1_addr) {
    set_dma_reg(l1_addr / 16u - 1u);
    tensix_instruction(TT_OP_WRCFG(0, 0, uint32_t(base)));
}

static void set_pack_output_base_pipelined(uint32_t output_addr) {
    // Finish the previous pack before changing its configuration or reusing Dst.
    // Blocking ThCon holds the following SETDMAREG and all later instructions.
    TTI_STALLWAIT(STALL_THCON, WAIT_PACK);
    set_base_cfg_pipelined(L1Base::Pack, output_addr);
}

static void pack_output_4_rows() {
    // Callers order the producer, Dst/config reuse, and completion before BRISC/NoC reads.
    TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u); // last=1, all 4 read interfaces
}

// Pack 1..4 consecutive rows within one four-row group, then reset source Y.
static inline void pack_output_rows(uint32_t rows) {
    const uint32_t mask = (1u << rows) - 1u;
    tensix_instruction(TT_OP_PACR(0u, 0u, 0u, 2u, 0u, 0u, mask, 0u, 0u, 0u, 0u, 1u));
}

template<uint32_t reg> static inline void load_bits32_to_lreg(uint32_t value) {
    static_assert(reg < 8u);
    tensix_instruction(TT_OP_SFPLOADI(reg, 8u, value >> 16));
    tensix_instruction(pack_u16(value, TT_OP_SFPLOADI(reg, 10u, 0u) >> 16));
}

template<uint32_t elements> static inline void unpack_bf16_to_srca_bounds() {
    static_assert(elements == 64u || elements == 128u || elements == 256u || elements == 512u);
    TTI_SETADCXX(1u, elements - 1u, 0u);
}

static inline void unpack_bf16_to_srca_body() {
    TTI_SETADC(1u, 1u, 1u, 0u); // context base supplies SrcA row 0; no added destination offset
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
}

static inline void unpack_bf16_to_srca(uint32_t l1_addr) {
    set_base_cfg(L1Base::Unpack0, l1_addr);
    unpack_bf16_to_srca_body();
}

static inline void unpack_bf16_to_srca_block(uint32_t block) {
    static_assert(TT_SWIGLU_TILE_BYTES == 16u * 16u * sizeof(uint16_t));
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, block));
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
}

static void swiglu_setup() {
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::BF16, false);
    pack_config(false, false, false);

    unpack0_config(DataFormat::BF16, 16u, 16u, 0u, false, false);
}

// SwiGLU is elementwise over the intermediate dimension, so a shard runs it on its own slice
// with no gather. Boundary groups compute stale values outside the shard's slice;
// the packer writes only the rows owned by this shard.
static void swiglu_blocks(uint32_t output_base, uint32_t first_block, uint32_t block_count) {
    constexpr uint32_t up_z = (TT_SWIGLU_UP_L1_ADDR - TT_SWIGLU_GATE_L1_ADDR) / TT_SWIGLU_TILE_BYTES;
    static_assert((TT_SWIGLU_UP_L1_ADDR - TT_SWIGLU_GATE_L1_ADDR) % TT_SWIGLU_TILE_BYTES == 0u);
    static_assert(up_z + TT_MOE_BLOCKS <= 256u);
    const uint32_t end_block = first_block + block_count;

    swiglu_setup();
    pack_source_y_stride(32u);
    set_base_cfg(L1Base::Unpack0, TT_SWIGLU_GATE_L1_ADDR);
    unpack_bf16_to_srca_bounds<256u>();
    TTI_SETADC(1u, 1u, 1u, 0u); // both arrays unpack to SrcA row 0
    for (uint32_t group = first_block / 4u; group * 4u < end_block; ++group) {
        const uint32_t group_first = group * 4u;
        const uint32_t owned_first = group_first > first_block ? group_first : first_block;
        const uint32_t owned_end = group_first + 4u < end_block ? group_first + 4u : end_block;
        const uint32_t rows = owned_end - owned_first;

        set_pack_output_base_pipelined(output_base + owned_first * 32u);
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, owned_first - group_first));
        TTI_ZEROACC(1u, 0u, 0u, 0u, 0u); // clear 16 Dst rows
        // Keep gate above up/output in Dst; the exponential needs all eight LRegs.
        unpack_bf16_to_srca_block(group);
        unpack_bf16_to_srca_block(up_z + group);
        TTI_MOVA2D(0u, 0u, 0u, 2u, 16u);
        TTI_CLEARDVALID(1u, 0u);

        TTI_MOVA2D(0u, 0u, 0u, 2u, 0u);
        TTI_CLEARDVALID(1u, 0u);
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        sfpu_swiglu_body<0u>();
        sfpu_swiglu_body<2u>();
        TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
        pack_output_rows(rows);
    }
    TTI_SETADC(1u, 0u, 2u, 0u); // restore source Z before subsequent kernels
    wait_tensix(WAIT_PACK);
}

template<DataFormat output> static inline void setup_f32_sfpu() {
    static_assert(output == DataFormat::FP32 || output == DataFormat::BF16);
    math_pack_config(DataFormat::BF16, DataFormat::BF16, output, true);
    pack_config(true, output == DataFormat::FP32, false);

    unpack0_config(DataFormat::FP32, 64u, 1u, 0u, false, true);
    unpack0_destination(64u);
}

static inline void unpack_f32_to_dst_block(uint32_t block, uint32_t dst_row) {
    tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, block));
    tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, dst_row * 4u));
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
}

static void add_f32_range(uint32_t dst_addr, uint32_t src_addr, uint32_t elements) {
    // Keep each unpack within the FP32 input address-generator limit.
    static_assert((TT_GPT_OSS_DIM + 63u) / 64u * 4u <= 256u);
    math_pack_config(DataFormat::BF16, DataFormat::BF16, DataFormat::FP32, true);
    pack_config(true, true, true);
    unpack0_config(DataFormat::FP32, 64u, 1u, 0u, false, true);
    unpack0_destination(64u);
    set_base_cfg(L1Base::Unpack0, src_addr);
    set_base_cfg(L1Base::Pack, dst_addr);
    pack_source_y_stride(64u);
    const uint32_t blocks = (elements + 63u) / 64u;
    // FP32 unpack input addresses are limited to 8192 bytes, including XEnd.
    const uint32_t first_blocks = blocks < 32u ? blocks : 32u;
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, first_blocks * 64u - 1u));
    unpack_f32_to_dst_block(0u, 0u);
    if (blocks > 32u) {
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, (blocks - 32u) * 64u - 1u));
        unpack_f32_to_dst_block(32u, 128u);
    }
    TTI_STALLWAIT(STALL_PACK, WAIT_UNPACK0);
    for (uint32_t block = 1u; block < blocks; ++block) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
    // Another tile may already be gathering into the unowned portion of this buffer.
    pack_output_rows(((elements - 1u) % 64u) / 16u + 1u);
    wait_tensix(WAIT_PACK);
    TTI_SETADC(1u, 0u, 2u, 0u); // restore source Z before subsequent kernels
}

static uint32_t residual_first(uint32_t shard, uint32_t shard_count) {
    return tt_residual_block_bound(shard, shard_count) * TT_MVMUL_TILE_DIM;
}

static uint32_t residual_elements(uint32_t shard, uint32_t shard_count) {
    return (tt_residual_block_bound(shard + 1u, shard_count) - tt_residual_block_bound(shard, shard_count)) *
           TT_MVMUL_TILE_DIM;
}

static void hw_init() {
    // Thread and ALU configuration survive soft reset, so this firmware inherits whatever the box last ran (a model
    // killed mid-matmul can leave the unpacker context offset at 1). Clear what the kernels assume is zero: config
    // state ID, math Dst offset, implied Src format disables, dvalid clear disables, fidelity base, unpacker contexts.
    static constexpr uint32_t cleared[] = {0u, 1u, 2u, 3u, 7u, 11u, 41u};
    for (const uint32_t reg : cleared) {
        tensix_instruction(TT_OP_SETC16(reg, 0u));
    }
    cfg(0, 0u); // no ALU format overrides
    for (uint32_t reg = 180u; reg < 184u; ++reg) {
        cfg(reg, 0u); // packers' Dst offsets
    }
    cfg(2, 0x00000000u);
    cfg(20, 0x00000000u);
    cfg(24, 0x0000FFFFu);
    cfg(28, 0x00000100u);
    cfg(50, 0x00000100u); // unpack0: add destination counters to the context base
    cfg(56, 0x00100000u);
    cfg(59, 0x00000100u); // unpack1: destination Z stride, in bytes
    cfg(84, 0x00400040u); // unpack0 contexts: compensate for the four-row destination offset
    unpack1_descriptor(DataFormat::BF16, 4u * TT_MVMUL_B_STRIDE_BYTES / sizeof(uint16_t));
    cfg(113, 0x00000008u);
    cfg(120, 0x00000005u);
    cfg(121, 0x00000003u);

    // Firmware-wide SFPU constants: LReg11/12 = +/-7, LReg13/14 = log2(e)/ln(2).
    TTI_SFPLOADI(0u, 0u, 0x40E0u);
    TTI_SFPCONFIG(0u, 11u, 0u);
    TTI_SFPLOADI(0u, 0u, 0xC0E0u);
    TTI_SFPCONFIG(0u, 12u, 0u);
    load_bits32_to_lreg<0u>(0x3FB8AA3Bu);
    TTI_SFPCONFIG(0u, 13u, 0u);
    load_bits32_to_lreg<0u>(0x3F317218u);
    TTI_SFPCONFIG(0u, 14u, 0u);

    const uint32_t my_coord = noc_rd(NOC_ID_LOGICAL) & 0xFFFu;

    noc_wr(0x100u, noc_rd(0x100u) | (1u << 16)); // NIU_CFG_0: enable command FIFOs.
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_RET_ADDR_HI), my_coord);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_PACKET_TAG), 0u);
    noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_CTRL), NOC_CTRL_RD_NONPOSTED);

    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_TARG_ADDR_HI), my_coord);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_PACKET_TAG), 0u);
    noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_CTRL), NOC_CTRL_WR_NONPOSTED);

    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_RET_ADDR_LO), TT_L1_ATOMIC_RESULT_ADDR);
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_RET_ADDR_MID), 0u);
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_RET_ADDR_HI), my_coord);
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_PACKET_TAG), 0u);
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_CTRL), NOC_CTRL_AT_POSTED);
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_AT_DATA), 1);
    const uint32_t arrival = TT_L1_ALLGATHER_ARRIVE_ADDR + PHYS_RD32(TT_L1_PEER_INDEX_ADDR) * sizeof(uint32_t);
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_TARG_ADDR_LO), arrival);
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_AT_LEN_BE), NOC_AT_INCR_GET | ((arrival >> 2) & 3u));

    noc_wr(NOC_COUNTER_CLEAR, 0xFFFFu);

    TTI_ZEROSRC(0u, 0u, 1u, 3u);     // zero all banks of SrcA and SrcB
    TTI_ZEROACC(3u, 0u, 0u, 0u, 0u); // set zero flags for all Dst rows
    TTI_SETC16(12u, 0x0000u);        // AddrMod0 AB: nop
    TTI_SETC16(28u, 0x0000u);        // AddrMod0 Dst: nop
    TTI_SETC16(13u, 0x0000u);        // AddrMod1 AB: nop
    TTI_SETC16(29u, 0x0004u);        // AddrMod1 Dst: advance four rows
    TTI_SETC16(14u, 0x0110u);        // AddrMod2 AB: SrcA += 16, SrcB += 1
    TTI_SETC16(30u, 0x0000u);        // AddrMod2 Dst: nop
    TTI_SETC16(16u, 0x8080u);        // AddrMod4 AB: rewind SrcA/SrcB
    TTI_SETC16(32u, 0x2000u);        // AddrMod4 Dst: increment fidelity
    TTI_SETC16(19u, 0x8080u);        // AddrMod7 AB: clear SrcA/SrcB rows
    TTI_SETC16(35u, 0x8000u);        // AddrMod7 Dst: clear fidelity
    TTI_SETC16(37u, 0x0000u);        // pack AddrMod0: nop
    TTI_SETC16(38u, 0x0004u);        // pack AddrMod1: source Y += 4 rows
    TTI_SETC16(39u, 0x0020u);        // pack AddrMod2: clear source Y and its carry register
    TTI_SETADCXX(2u, 63u, 0u);       // all unpack1 operations use X bounds 0..63
    TTI_SETADCXX(4u, 15u, 0u);       // all packs use X bounds 0..15

    // Resident replay body at slot 0; record without executing or touching LRegs/Dst.
    TTI_REPLAY(squares_replay, sfpu_squares_body_instruction_count, 0u, 1u);
    sfpu_squares_body();
    TTI_REPLAY(scale_weight_replay, sfpu_scale_weight_body_instruction_count, 0u, 1u);
    sfpu_scale_weight_body();
}

static void mvmul_bfp8_setup() {
    math_pack_config(DataFormat::BFP8, DataFormat::BF16, DataFormat::BF16, true);
    pack_config(true, false, true);

    unpack0_config(DataFormat::BFP8, 16u, 16u, 180u, true, false);
    unpack0_destination(16u);
}

template<DataFormat output> static inline void mvmul_bf16_setup(bool l1_accumulate) {
    static_assert(output == DataFormat::FP32 || output == DataFormat::BF16);
    math_pack_config(DataFormat::BF16, DataFormat::BF16, output, true);
    pack_config(true, output == DataFormat::FP32, l1_accumulate);

    unpack0_config(DataFormat::BF16, 16u, 16u, 180u, false, false);
    unpack0_destination(16u);
}

static void mvmul_read_strip(DramRef weight, uint32_t offset, uint32_t bytes, uint32_t stage, uint32_t id) {
    for (uint32_t done = 0; done < bytes; done += TT_NOC_MAX_BULK_BYTES) {
        const uint32_t remaining = bytes - done;
        const uint32_t count = remaining < TT_NOC_MAX_BULK_BYTES ? remaining : TT_NOC_MAX_BULK_BYTES;
        noc_read_to_l1_async_id(id, weight.coord, weight.addr + offset + done, stage + done, count);
    }
}

static void mvmul_unpack64() {
    TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
    // UNPACR's source-Z increment is only two bits.
    TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
    TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
}

template<DataFormat weights> [[gnu::always_inline]] static inline void mvmul_math64() {
    static_assert(weights == DataFormat::BF16 || weights == DataFormat::BFP8);
    // SrcA rows 0/16/32/48 and SrcB rows 0/1/2/3. Dst bases 0/8 have disjoint replicas.
    TTI_MVMUL(0u, 1u, 2u, 0u);
    TTI_MVMUL(0u, 1u, 2u, 8u);
    TTI_MVMUL(0u, 1u, 2u, 0u);
    if constexpr (weights == DataFormat::BFP8) {
        TTI_MVMUL(3u, 1u, 7u, 8u);
    } else {
        TTI_MVMUL(0u, 1u, 4u, 8u); // rewind A/B and advance to the low SrcA fidelity phase
        TTI_MVMUL(0u, 1u, 2u, 0u);
        TTI_MVMUL(0u, 1u, 2u, 8u);
        TTI_MVMUL(0u, 1u, 2u, 0u);
        TTI_MVMUL(3u, 1u, 7u, 8u);
    }
}

static void mvmul_setup_counters(uint32_t b_base) {
    set_base_cfg(L1Base::Unpack1, b_base);
    TTI_SETADCXX(1u, 1023u, 0u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

static void mvmul_reset_state() {
    TTI_SETADCXY(7u, 0u, 0u, 0u, 0u, 10u); // reset Y on both unpackers and packer, preserving X bounds
    TTI_SETADCZW(7u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
}

template<DataFormat weights> static void mvmul_block(uint32_t stage, uint32_t output, uint32_t k_tiles) {
    static_assert(weights == DataFormat::BF16 || weights == DataFormat::BFP8);
    set_base_cfg(L1Base::Pack, output);
    set_base_cfg(L1Base::Unpack0, stage);
    TTI_ZEROACC(1u, 0u, 0u, 0u, 0u);
    TTI_ZEROACC(1u, 0u, 0u, 0u, 1u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);

    mvmul_unpack64();
    for (uint32_t k = 4u; k < k_tiles; k += 4u) {
        mvmul_unpack64();
        mvmul_math64<weights>();
    }
    mvmul_math64<weights>();

    TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
    sfpu_mvmul_fold_body();
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
    // Complete consumption before the host RISC reuses a staging buffer or changes configuration.
    wait_tensix(WAIT_PACK);
}

template<DataFormat weights>
static void mvmul_blocks_dram(DramRef weight, uint32_t output_base, uint32_t columns, uint32_t first_block,
                              uint32_t block_count, uint32_t b_base, uint32_t output_block_bytes) {
    static_assert(weights == DataFormat::BF16 || weights == DataFormat::BFP8);
    const uint32_t bytes = weights == DataFormat::BFP8 ? TT_BFP8_STRIP_BYTES : columns * 32u;
    const uint32_t stage_base = weights == DataFormat::BFP8 ? TT_BFP8_STAGE_L1_ADDR : TT_BF16_STAGE_L1_ADDR;
    uint32_t buffer = 0u;
    mvmul_setup_counters(b_base);
    // Two strips can be outstanding; the third buffer belongs exclusively to compute.
    for (uint32_t block = 0; block < 2u && block < block_count; ++block) {
        mvmul_read_strip(weight, block * bytes, bytes, stage_base + block * bytes, block);
    }
    for (uint32_t block = 0; block < block_count; ++block) {
        const uint32_t id = block & 1u;
        noc_wait_outstanding_id(id); // First ID 0 also completes the bias prefetch.
        uint32_t spare = buffer + 2u;
        if (spare >= 3u) {
            spare -= 3u;
        }
        if (block + 2u < block_count) {
            mvmul_read_strip(weight, (block + 2u) * bytes, bytes, stage_base + spare * bytes, id);
        }
        const uint32_t row = first_block + block;
        const uint32_t output = weights == DataFormat::BFP8
                                    ? output_base + (row / 4u) * TT_SWIGLU_TILE_BYTES + (row & 3u) * 32u
                                    : output_base + block * output_block_bytes;
        mvmul_block<weights>(stage_base + buffer * bytes, output, columns / TT_MVMUL_TILE_DIM);
        if (++buffer == 3u) {
            buffer = 0u;
        }
    }
    mvmul_reset_state();
}

static void mvmul_bfp8_dram_range(DramRef weight, DramRef bias, uint32_t b_base, uint32_t output_base,
                                  uint32_t first_block, uint32_t block_count) {
    const uint32_t end_block = first_block + block_count;
    mvmul_bfp8_setup();
    // Bias and packed output have four contiguous blocks per output tile.
    for (uint32_t block = first_block; block < end_block;) {
        const uint32_t tile_end = (block / 4u + 1u) * 4u;
        const uint32_t run_end = tile_end < end_block ? tile_end : end_block;
        const uint32_t output = output_base + (block / 4u) * TT_SWIGLU_TILE_BYTES + (block & 3u) * 32u;
        noc_read_to_l1_async(bias.coord, bias.addr + block * 32u, output, (run_end - block) * 32u);
        block = run_end;
    }
    mvmul_blocks_dram<DataFormat::BFP8>(weight, output_base, TT_GPT_OSS_DIM, first_block, block_count, b_base, 32u);
}

template<DataFormat output>
static void mvmul_bf16_bias_dram(DramRef weight, DramRef bias, uint32_t columns, uint32_t row_blocks,
                                 uint32_t output_base, uint32_t b_base) {
    static_assert(output == DataFormat::FP32 || output == DataFormat::BF16);
    const uint32_t output_block_bytes =
        TT_MVMUL_TILE_DIM * (output == DataFormat::FP32 ? sizeof(float) : sizeof(uint16_t));

    mvmul_bf16_setup<output>(true);
    // The first weight chunk waits on ID 0, also completing this bias read before packing.
    noc_read_to_l1_async(bias.coord, bias.addr, output_base, row_blocks * output_block_bytes);
    mvmul_blocks_dram<DataFormat::BF16>(weight, output_base, columns, 0u, row_blocks, b_base, output_block_bytes);
}

static inline void unpack_f32_to_dst_blocks(uint32_t first_block, uint32_t blocks, uint32_t dst_row) {
    // Each unpack stays within the 8 KiB FP32 input X range.
    const uint32_t first_blocks = blocks < 32u ? blocks : 32u;
    tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, first_blocks * 64u - 1u));
    unpack_f32_to_dst_block(first_block, dst_row);
    if (blocks > 32u) {
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, (blocks - 32u) * 64u - 1u));
        unpack_f32_to_dst_block(first_block + 32u, dst_row + 128u);
    }
}

static void sfpu_sum_of_squares(uint32_t input_addr, uint32_t elements) {
    static_assert(TT_RMS_PARTIALS == 64u);
    static_assert((TT_GPT_OSS_DIM + 63u) / 64u <= 64u);
    setup_f32_sfpu<DataFormat::FP32>();
    set_base_cfg(L1Base::Unpack0, input_addr);
    set_base_cfg(L1Base::Pack, TT_RMS_PARTIAL_L1_ADDR);
    const uint32_t whole_blocks = elements / TT_RMS_PARTIALS;
    const uint32_t tail = elements % TT_RMS_PARTIALS;
    unpack_f32_to_dst_blocks(0u, (elements + 63u) / 64u, 0u);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    sfpu_squares_zero_body();
    for (uint32_t block = 0; block < whole_blocks; ++block) {
        TTI_REPLAY(squares_replay, sfpu_squares_body_instruction_count, 0u, 0u);
    }
    if (tail) {
        // LReg15 is the even-column element index; both columns share this even-sized tail.
        tensix_instruction(TT_OP_SFPIADD((-tail) & 0xfffu, 15u, 6u, 5u));
        sfpu_squares_tail_body();
    }
    sfpu_squares_reduce_body();
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    pack_output_4_rows();
    wait_tensix(WAIT_PACK);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
}

static void sfpu_scale_to_bf16(uint32_t input_addr, uint32_t weight_addr, uint32_t output_base, uint32_t scale_bits,
                               uint32_t elements) {
    static_assert((TT_RMS_WEIGHT_L1_ADDR - TT_MOE_RESIDUAL_L1_ADDR) % (64u * sizeof(float)) == 0u);
    static_assert((TT_RMS_WEIGHT_L1_ADDR - TT_MOE_OUT_L1_ADDR) % (64u * sizeof(float)) == 0u);
    static_assert(TT_MOE_OUT_L1_ADDR <= TT_MOE_RESIDUAL_L1_ADDR);
    static_assert((TT_RMS_WEIGHT_L1_ADDR - TT_MOE_OUT_L1_ADDR) / (64u * sizeof(float)) + (TT_GPT_OSS_DIM + 63u) / 64u <=
                  256u);
    static_assert((TT_GPT_OSS_DIM + 63u) / 64u <= 64u);            // each array fits in half of FP32 Dst
    static_assert(TT_DIM_ROW_BLOCKS / TT_MAX_GLOBAL_SHARDS >= 4u); // every shard owns at least 64 values
    const uint32_t weight_z = (weight_addr - input_addr) / (64u * sizeof(float));
    const uint32_t blocks = (elements + 63u) / 64u;
    setup_f32_sfpu<DataFormat::BF16>();
    set_base_cfg(L1Base::Unpack0, input_addr);
    set_base_cfg(L1Base::Pack, output_base);
    unpack_f32_to_dst_blocks(0u, blocks, 0u);
    unpack_f32_to_dst_blocks(weight_z, blocks, 256u);
    sfpu_scale_weight_setup(scale_bits);
    TTI_STALLWAIT(STALL_SFPU, WAIT_UNPACK0);
    for (uint32_t block = 0u; block < blocks; ++block) {
        TTI_REPLAY(scale_weight_replay, sfpu_scale_weight_body_instruction_count, 0u, 0u);
    }
    pack_source_y_stride(32u);
    TTI_STALLWAIT(STALL_PACK, WAIT_SFPU);
    for (uint32_t block = 1u; block < blocks; ++block) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
    pack_output_rows(((elements - 1u) % 64u) / 16u + 1u);
    wait_tensix(WAIT_PACK);
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 4u);
    TTI_SETADCXX(1u, 63u, 0u);
    TTI_SETADC(1u, 0u, 2u, 0u);
}

static float rv32f_rsqrt_approx(float x) {
    float y = std::bit_cast<float>(0x5F3759DFu - (std::bit_cast<uint32_t>(x) >> 1u));

    for (uint32_t i = 0; i < 3u; ++i) {
        const float half_x = -0.5f * x;
        const float yy = y * y;
        const float correction = __builtin_fmaf(half_x, yy, 1.5f);

        y = y * correction;
    }
    return y;
}

static void allgather_arrive(uint32_t dst_coord) {
    noc_wait_cmd_accepted(NOC_ATOMIC_CMD_BUF); // As for queued writes.
    noc_wr(noc_cmd_offset(NOC_ATOMIC_CMD_BUF, NOC_TARG_ADDR_HI), dst_coord);
    noc_trigger(NOC_ATOMIC_CMD_BUF);
}

static void allgather_wait(uint32_t first = 0u, uint32_t count = PHYS_RD32(TT_L1_PEER_COUNT_ADDR)) {
    noc_wait_cmd_accepted(NOC_ATOMIC_CMD_BUF);
    const uint32_t shard = PHYS_RD32(TT_L1_PEER_INDEX_ADDR);

    // Track senders separately: an early next arrival cannot stand in for a late peer.
    // Targets advance independently of observed arrivals and persist across tokens.
    for (uint32_t i = first; i < first + count; ++i) {
        if (i != shard) {
            const uint32_t at = TT_L1_ALLGATHER_TARGET_ADDR + i * sizeof(uint32_t);
            const uint32_t target = PHYS_RD32(at) + 1u;

            PHYS_WR32(at, target);
            while (int32_t(PHYS_RD32(TT_L1_ALLGATHER_ARRIVE_ADDR + i * sizeof(uint32_t)) - target) < 0) {
                FENCE();
            }
        }
    }
}

static void allgather_barrier() {
    const uint32_t shard = PHYS_RD32(TT_L1_PEER_INDEX_ADDR);
    const uint32_t count = PHYS_RD32(TT_L1_PEER_COUNT_ADDR);

    for (uint32_t i = 0; i < count; ++i) {
        if (i != shard) {
            allgather_arrive(PHYS_RD32(TT_L1_SHARD_COORD_ADDR + i * sizeof(uint32_t)));
        }
    }
    allgather_wait();
}

static void allgather_range(uint32_t base, uint32_t offset, uint32_t bytes) {
    const uint32_t shard = PHYS_RD32(TT_L1_PEER_INDEX_ADDR);
    const uint32_t count = PHYS_RD32(TT_L1_PEER_COUNT_ADDR);

    for (uint32_t i = 0u; i < count; ++i) {
        if (i != shard) {
            const uint32_t peer = PHYS_RD32(TT_L1_SHARD_COORD_ADDR + i * sizeof(uint32_t));

            noc_write_from_l1_async<true>(peer, base + offset, base + offset, bytes);
        }
    }
    noc_wait_cmd_accepted(NOC_WRITE_CMD_BUF);
    noc_wait_outstanding_id0();
    for (uint32_t i = 0u; i < count; ++i) {
        if (i != shard) {
            allgather_arrive(PHYS_RD32(TT_L1_SHARD_COORD_ADDR + i * sizeof(uint32_t)));
        }
    }
    allgather_wait();
}

// All local peers enter after gathering this chip's contribution. Each courier owns one
// incoming staging buffer. Ready releases that buffer, not the live computation buffer.
// Each chip's pieces * bytes must fit TT_PCIE_STAGE_BYTES; spans must be disjoint and
// identically described by every peer on a chip. All chips use the same stride and pieces.
// Peer BAR windows must use Default mode: the read-back fences payload completion before notification.
static void exchange_across_chips(uint32_t base, uint32_t offset, uint32_t bytes, uint32_t stride, uint32_t pieces) {
    const uint32_t peers = PHYS_RD32(TT_L1_PEER_COUNT_ADDR);
    const uint32_t chips = PHYS_RD32(TT_L1_SHARD_COUNT_ADDR) / peers;
    if (chips == 1u) {
        return;
    }
    auto &state = *(volatile TtPcieExchange *)TT_PCIE_EXCHANGE_ADDR;
    const uint32_t self = PHYS_RD32(TT_L1_PEER_INDEX_ADDR);
    const uint32_t seq = state.sequence + 1u;
    const bool courier = self + 1u < chips;
    state.sequence = seq;
    if (courier) {
        const uint64_t send = (uint64_t(state.send_hi) << 32) | state.send_lo;
        while (int32_t(state.ready - (seq - 1u)) < 0) {
            FENCE();
        }
        state.out_offset = offset;
        state.out_bytes = bytes;
        FENCE_L1();
        // Keep MID across the batch, while allowing a DMA mapping to cross 4 GiB.
        uint32_t mid = uint32_t(send >> 32);
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), mid);
        const auto write = [&](uint64_t address, uint32_t source, uint32_t size) {
            if (uint32_t(address >> 32) != mid) {
                mid = uint32_t(address >> 32);
                noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), mid);
            }
            noc_write_from_l1_async(state.coord, uint32_t(address), source, size);
        };
        if (bytes) {
            for (uint32_t piece = 0; piece < pieces; ++piece) {
                write(send + TT_PCIE_STAGE_ADDR + piece * bytes, base + piece * stride + offset, bytes);
            }
        }
        write(send + TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, in_offset),
              TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, out_offset), 8u);
        // Drain payload and span before publishing the sequence to the same PCIe peer.
        noc_wait_outstanding_id0();
        const uint64_t fence = send + TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, in_offset);
        noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID), uint32_t(fence >> 32));
        noc_read_to_l1(state.coord, uint32_t(fence), TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, out_offset),
                       sizeof(uint32_t));
        noc_wr(noc_cmd_offset(NOC_READ_CMD_BUF, NOC_TARG_ADDR_MID), 0u);
        state.out_sequence = seq;
        FENCE_L1();
        write(send + TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, in_sequence),
              TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, out_sequence), 4u);
        noc_wr(noc_cmd_offset(NOC_WRITE_CMD_BUF, NOC_RET_ADDR_MID), 0u);
        while (int32_t(state.in_sequence - seq) < 0) {
            FENCE();
        }
        FENCE();
        const uint32_t in_offset = state.in_offset;
        const uint32_t in_bytes = state.in_bytes;
        if (in_bytes) {
            for (uint32_t peer = 0; peer < peers; ++peer) {
                const uint32_t coord = PHYS_RD32(TT_L1_SHARD_COORD_ADDR + peer * sizeof(uint32_t));
                for (uint32_t piece = 0; piece < pieces; ++piece) {
                    noc_write_from_l1_async(coord, base + piece * stride + in_offset,
                                            TT_PCIE_STAGE_ADDR + piece * in_bytes, in_bytes);
                }
            }
        }
        noc_wait_outstanding_id0();
        const uint64_t source = (uint64_t(state.source_hi) << 32) | state.source_lo;
        state.out_ready = seq;
        FENCE_L1();
        noc_write_from_l1_wide_async(state.coord, source + TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, ready),
                                     TT_PCIE_EXCHANGE_ADDR + offsetof(TtPcieExchange, out_ready), 4u);
    }
    // All remote contributions are visible before any peer leaves. Ready delivery overlaps
    // this barrier, but its source word must be drained before the next exchange can reuse it.
    allgather_barrier();
    if (courier) {
        noc_wait_outstanding_id0();
    }
}

static void rms_norm_to_bf16_vector(volatile float *input, DramRef weight, uint32_t output_base) {
    volatile float *partials = (volatile float *)TT_RMS_PARTIAL_L1_ADDR;
    volatile float *scalars = (volatile float *)TT_RMS_SCALAR_L1_ADDR;
    const uint32_t shard = PHYS_RD32(TT_L1_SHARD_INDEX_ADDR);
    const uint32_t shard_count = PHYS_RD32(TT_L1_SHARD_COUNT_ADDR);
    const uint32_t peers = PHYS_RD32(TT_L1_PEER_COUNT_ADDR);
    const uint32_t local = PHYS_RD32(TT_L1_PEER_INDEX_ADDR);
    const bool multichip = shard_count > peers;
    // Across chips, gather input once and normalize redundantly to avoid a second exchange.
    // Within one chip, sharded normalization is cheaper than gathering the FP32 input.
    const uint32_t first = multichip ? 0u : residual_first(local, peers);
    const uint32_t elements = multichip ? TT_GPT_OSS_DIM : residual_elements(local, peers);
    static_assert(TT_GPT_OSS_DIM * sizeof(float) <= TT_PCIE_STAGE_BYTES);
    // Keep the weight read out of the gather's ID 0 completion waits.
    noc_read_to_l1_async_id(1u, weight.coord, weight.addr + first * sizeof(float),
                            TT_RMS_WEIGHT_L1_ADDR + first * sizeof(float), elements * sizeof(float));
    if (multichip) {
        const uint32_t owned_first = residual_first(shard, shard_count);
        const uint32_t owned_elements = residual_elements(shard, shard_count);
        const uint32_t chip_first = shard - local;
        const uint32_t chip_begin = residual_first(chip_first, shard_count);
        const uint32_t chip_end = residual_first(chip_first + peers, shard_count);
        allgather_range((uint32_t)input, owned_first * sizeof(float), owned_elements * sizeof(float));
        exchange_across_chips((uint32_t)input, chip_begin * sizeof(float), (chip_end - chip_begin) * sizeof(float), 0u,
                              1u);
    }
    sfpu_sum_of_squares((uint32_t)input + first * sizeof(float), elements);
    FENCE(); // BRISC reads the partial sum just written by the packer.
    float sum = partials[0];
    if (!multichip) {
        scalars[local] = sum;
        FENCE_L1(); // tt-strata Q-L U1-1: the all-gather sends this word from L1.
        allgather_range(TT_RMS_SCALAR_L1_ADDR, local * sizeof(float), sizeof(float));
        FENCE();
        sum = 0.0f;
        for (uint32_t i = 0; i < peers; ++i) {
            sum += scalars[i];
        }
    }
    const float mean = sum * (1.0f / float(TT_GPT_OSS_DIM));
    const float scale = rv32f_rsqrt_approx(mean + 1.0e-5f);

    noc_wait_outstanding_id(1u);
    sfpu_scale_to_bf16((uint32_t)input + first * sizeof(float), TT_RMS_WEIGHT_L1_ADDR + first * sizeof(float),
                       output_base + first * sizeof(uint16_t), std::bit_cast<uint32_t>(scale), elements);
    if (!multichip) {
        allgather_range(output_base, first * sizeof(uint16_t), elements * sizeof(uint16_t));
    }
}

static DramRef make_dram_ref(uint32_t coord_addr, uint32_t src_addr) {
    DramRef ref;

    ref.coord = PHYS_RD32(coord_addr);
    ref.addr = PHYS_RD32(src_addr);
    return ref;
}

static DramRef check_ref(uint32_t index) {
    const uint32_t at = TT_L1_CHECK_REFS_ADDR + index * 8u;
    return make_dram_ref(at, at + 4u);
}

static void check_dram(uint32_t bytes) {
    static_assert(3u * TT_GPT_OSS_QUERY_WIDTH * 32u >= 4u * TT_NOC_MAX_BULK_BYTES);
    constexpr uint32_t chunk = 4u * TT_NOC_MAX_BULK_BYTES;
    const DramRef source = check_ref(0u);
    const DramRef destination = check_ref(1u);
    for (uint32_t done = 0; done < bytes; done += chunk) {
        const uint32_t size = bytes - done < chunk ? bytes - done : chunk;
        mvmul_read_strip(source, done, size, TT_BF16_STAGE_L1_ADDR, 0u);
        noc_wait_outstanding_id0();
        for (uint32_t sent = 0; sent < size; sent += TT_NOC_MAX_BULK_BYTES) {
            const uint32_t count = size - sent < TT_NOC_MAX_BULK_BYTES ? size - sent : TT_NOC_MAX_BULK_BYTES;
            noc_write_from_l1_async(destination.coord, destination.addr + done + sent, TT_BF16_STAGE_L1_ADDR + sent,
                                    count);
        }
        noc_wait_outstanding_id0();
    }
}

static void check_barrier(uint32_t rounds) {
    for (uint32_t round = 0; round < rounds; ++round) {
        allgather_barrier();
        exchange_across_chips(0u, 0u, 0u, 0u, 1u);
    }
}

static void check_swiglu(uint32_t row_blocks) {
    swiglu_blocks(TT_SWIGLU_OUT_L1_ADDR, 0u, row_blocks);
}

static void run_check(uint32_t kind, uint32_t count) {
    if (kind == TT_CHECK_DRAM) {
        check_dram(count);
    } else if (kind == TT_CHECK_BARRIER) {
        check_barrier(count);
    } else if (kind == TT_CHECK_RMS) {
        rms_norm_to_bf16_vector((volatile float *)TT_MOE_RESIDUAL_L1_ADDR, check_ref(0u), TT_MVMUL_B_L1_ADDR);
    } else if (kind == TT_CHECK_MATVEC_BF16) {
        mvmul_bf16_bias_dram<DataFormat::FP32>(check_ref(0u), check_ref(1u), TT_GPT_OSS_DIM, count,
                                               TT_BF16_MVMUL_OUT_L1_ADDR, TT_MVMUL_B_L1_ADDR);
    } else if (kind == TT_CHECK_MATVEC_BFP8) {
        mvmul_bfp8_dram_range(check_ref(0u), check_ref(1u), TT_MVMUL_B_L1_ADDR, TT_SWIGLU_GATE_L1_ADDR, 0u, count);
    } else if (kind == TT_CHECK_SWIGLU) {
        check_swiglu(count);
    } else if (kind == TT_CHECK_ADD_F32) {
        add_f32_range(TT_MOE_OUT_L1_ADDR, TT_MOE_RESIDUAL_L1_ADDR, count);
    }
}

extern "C" void brisc_main() {
    hw_init();
    waypoint(0); // unused, but easy to re-add if we need it
    for (;;) {
        while (!PHYS_RD32(TT_L1_GO_ADDR)) {
            FENCE();
        }

        const uint32_t command = PHYS_RD32(TT_L1_COMMAND_ADDR);
        const uint32_t kind = PHYS_RD32(TT_L1_CHECK_KIND_ADDR);
        if (command == TT_COMMAND_CHECK && kind >= TT_CHECK_DRAM && kind <= TT_CHECK_ADD_F32) {
            profile_begin();
            run_check(kind, PHYS_RD32(TT_L1_CHECK_COUNT_ADDR));
            profile_stage(TT_PROFILE_CHECK);
            // Clear before the barrier: the host can post the next check as soon as
            // shard 0 reports completion, while another shard is still leaving it.
            PHYS_WR32(TT_L1_GO_ADDR, 0);
            FENCE();
            allgather_barrier();
            exchange_across_chips(0u, 0u, 0u, 0u, 1u);
            profile_stage(TT_PROFILE_COMPLETION);
            if (PHYS_RD32(TT_L1_SHARD_INDEX_ADDR) == 0u) {
                PHYS_WR32(TT_L1_SENTINEL_ADDR, TT_SENTINEL_DONE);
            }
        } else {
            PHYS_WR32(TT_L1_GO_ADDR, 0);
            PHYS_WR32(TT_L1_SENTINEL_ADDR, 0xBAD00000u | command);
        }
    }
}
