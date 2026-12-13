// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Three TRISC images (compiled with -DTT_TRISC_INDEX=0, 1, 2) for the 2D-multicast 64x64 matmul benchmark.
//   TRISC0 (Thread 0): Unpacker 0 (weights: BF16 / BFP8 / BFP4) & Unpacker 1 (activations: BF16), plus FP32 reload.
//   TRISC1 (Thread 1): Matrix Unit MVMULs (LoFi phases=1 or HiFi2 phases=2) with replay buffer.
//   TRISC2 (Thread 2): Packer (FP32 L1-accumulated partials -> BF16 final output).

#include <stddef.h>
#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "mm_bench.h"

static_assert(TT_TRISC_INDEX < 3u);

namespace {

constexpr uint32_t end_stay = 7u;
constexpr uint32_t end_half1 = 5u;
constexpr uint32_t end_half0 = 1u;

static inline volatile TtMmTriscMailbox &mailbox() {
    return *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(TT_TRISC_INDEX);
}

static inline uint32_t wall_clock() {
    return PHYS_RD32(0xFFB121F0u);
}

static inline void set_dma_reg(uint32_t value) {
    tensix_instruction(TT_OP_SETDMAREG(0u, value & 0xFFFFu, 0u, 0u));
    tensix_instruction(TT_OP_SETDMAREG(0u, value >> 16, 0u, 1u));
}

static inline void set_base_pipelined(L1Base base, uint32_t l1_addr) {
    set_dma_reg(l1_addr / 16u - 1u);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, uint32_t(base)));
}

static inline void wait_tensix(uint32_t wait_mask) {
    volatile uint32_t *done = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 63u * sizeof(uint32_t));
    *done = 0u;
    while (*done) {
    }
    tensix_instruction(TT_OP_STALLWAIT(STALL_THCON, wait_mask));
    tensix_instruction(TT_OP_SETDMAREG(0u, 1u, 0u, 126u));
    while (!*done) {
    }
}

static inline TtMmDesc load_desc() {
    TtMmDesc mm;
    FENCE();
    const auto *src = (const volatile uint32_t *)TT_MM_DESC_ADDR;
    auto *dst = (uint32_t *)&mm;
    for (uint32_t i = 0u; i < sizeof(mm) / 4u; ++i) {
        dst[i] = src[i];
    }
    return mm;
}

static inline const volatile TtMmSync &sync_block() {
    return *(const volatile TtMmSync *)TT_MM_SYNC_ADDR;
}

[[gnu::noinline, gnu::optimize("Os")]] static void thread_setup() {
    // Clear thread configuration that survives soft reset (and program config state ID 0, Erratum 70).
    static constexpr uint32_t cleared[] = {0u, 1u, 2u, 3u, 7u, 11u, 41u};
    for (const uint32_t reg : cleared) {
        tensix_instruction(TT_OP_SETC16(reg, 0u));
    }
    tensix_instruction(TT_OP_SETRWC(0u, 0u, 0u, 0u, 0u, 15u));
#if TT_TRISC_INDEX == 1
    // Math thread address modifiers for 64x64 fill (4 faces SrcA x 64 rows SrcB).
    TTI_SETC16(15u, 0x0800u); // AddrMod3 AB: SrcB += 8
    TTI_SETC16(31u, 0x0000u); // AddrMod3 Dst: nop
    TTI_SETC16(18u, 0x4010u); // AddrMod6 AB: SrcA += 16, SrcB back to CR
    TTI_SETC16(34u, 0x0000u); // AddrMod6 Dst: nop
    TTI_SETC16(16u, 0x8080u); // AddrMod4 AB: rewind SrcA/SrcB
    TTI_SETC16(32u, 0x2000u); // AddrMod4 Dst: next fidelity phase
    TTI_SETC16(19u, 0x8080u); // AddrMod7 AB: rewind SrcA/SrcB
    TTI_SETC16(35u, 0x8000u); // AddrMod7 Dst: clear fidelity
    TTI_SETC16(17u, 0x8080u); // AddrMod5 AB: rewind SrcA/SrcB
    TTI_SETC16(33u, 0x8500u); // AddrMod5 Dst: base += 256, clear fidelity
    TTI_SETC16(13u, 0x8080u); // AddrMod1 AB: rewind SrcA/SrcB
    TTI_SETC16(29u, 0x8800u); // AddrMod1 Dst: base to 0, clear fidelity
#elif TT_TRISC_INDEX == 2
    // Pack thread address modifiers.
    TTI_SETC16(37u, 0x0000u);  // AddrMod0: nop
    TTI_SETC16(38u, 0x0004u);  // AddrMod1: source Y += 4 rows
    TTI_SETC16(39u, 0x0820u);  // AddrMod2: clear source Y/carry and destination Y
    TTI_SETC16(40u, 0x0041u);  // AddrMod3: source Y += 1, destination Y += 1
    TTI_SETADCXX(4u, 15u, 0u); // pack X bounds 0..15
    TTI_SETADCZW(4u, 0u, 0u, 0u, 0u, 15u); // clear pack ZW left by hardware transpose!
#endif
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
}

struct Reloads {
    uint32_t first;
    uint32_t count;
    uint32_t lead;
};

static inline Reloads step_reloads(const TtMmDesc &mm, const MmStep &step) {
    const uint32_t k_steps = mm_k_steps(mm);
    const uint32_t blocks = step.mc * step.nc;
    return {(k_steps - 1u - step.ks) * blocks, k_steps > 1u ? blocks : 0u, blocks == 1u ? 1u : 2u};
}

static inline bool is_reloading(const Reloads &r, uint32_t q) {
    return q - r.first < r.count;
}

#if TT_TRISC_INDEX == 0

static inline uint32_t w_data_format(uint32_t w_format) {
    if (w_format == TT_MM_FMT_BFP4) {
        return uint32_t(DataFormat::BFP4);
    }
    if (w_format == TT_MM_FMT_BFP8) {
        return uint32_t(DataFormat::BFP8);
    }
    return uint32_t(DataFormat::BF16);
}

static inline void unpack_cfg(uint32_t reg, uint32_t value) {
    set_dma_reg(value);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, reg));
}

static inline void unpack_take(uint32_t sem) {
    tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_THCON | STALL_CFG | STALL_SYNC, sem, 1u));
    tensix_instruction(TT_OP_SEMGET(sem));
}

static void unpack0_mode(const TtMmDesc &mm, bool reload) {
    const uint32_t f32 = uint32_t(DataFormat::FP32);
    const uint32_t wfmt = w_data_format(mm.w_format);
    const uint32_t transpose = (mm.w_format != TT_MM_FMT_BF16) ? 1u : 0u;
    tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_UNPACK0));
    unpack_cfg(64u, reload ? ((64u << 16) | 0x10u | f32) : ((16u << 16) | 0x10u | wfmt));
    unpack_cfg(65u, reload ? ((64u << 16) | 1u) : (((4u * mm.step_faces) << 16) | 16u));
    unpack_cfg(72u, reload ? (f32 | (1u << 11)) : (wfmt | (transpose << 8)));
    unpack_cfg(73u, reload ? 0x11u : 0x03u);
    unpack_cfg(86u, reload ? ((64u << 16) | 64u) : ((16u << 16) | 16u));
    tensix_instruction(TT_OP_SETC16(5u, reload ? 0u : 4u)); // SRCA_SET_SetOvrdWithAddr
    if (reload) {
        tensix_instruction(TT_OP_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u));
        tensix_instruction(TT_OP_SETADC(1u, 1u, 0u, 2047u));
    } else {
        tensix_instruction(TT_OP_SETADCXX(1u, 1023u, 0u));
        tensix_instruction(TT_OP_SETADCXY(1u, 0u, 0u, 0u, 0u, 11u));
        tensix_instruction(TT_OP_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u));
    }
}

static void reload_partial(const TtMmDesc &mm, uint32_t b, uint32_t half) {
    unpack_take(TT_MM_SEM_HALF_FREE);
    unpack0_mode(mm, true);
    unpack_take(TT_MM_SEM_RELOAD);
    for (uint32_t part = 0u; part < 2u; ++part) {
        tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_UNPACK0));
        set_base_pipelined(L1Base::Unpack0, mm.partials + b * TT_MM_FP32_BLOCK_BYTES + part * 8192u);
        tensix_instruction(TT_OP_SETADC(1u, 1u, 1u, 1024u * half + 512u * part));
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 1u);
    }
    unpack0_mode(mm, false);
    tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_UNPACK0));
    tensix_instruction(TT_OP_SEMPOST(TT_MM_SEM_LOADED));
}

static void run_unpack(const TtMmDesc &mm, uint32_t seq, uint32_t t0, uint32_t t1, uint32_t half) {
    const volatile TtMmSync &sync = sync_block();
    uint32_t starved = 0u;
    for (uint32_t t = t0; t < t1; ++t) {
        const uint32_t w0 = wall_clock();
        while (!mm_reached(sync.a_ready.value, seq, t + 1u) || !mm_reached(sync.w_ready.value, seq, t + 1u)) {
            FENCE();
        }
        starved += wall_clock() - w0;

        const MmStep step = mm_step_info(mm, t);
        const Reloads reloads = step_reloads(mm, step);
        const uint32_t slot = t & 1u;
        const bool a_bfp8 = (mm.out_mode & 8u) != 0u;
        const uint32_t a_block_bytes = mm.step_faces * (a_bfp8 ? 1088u : TT_MM_FACE_BYTES);

        uint32_t q = 0u;
        for (uint32_t j = 0u; j < step.nc; ++j) {
            const uint32_t w_base = mm.w_slots + (slot * mm.nb + j) * mm.w_block_bytes;
            if (!is_reloading(reloads, q)) {
                tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_UNPACK0));
                set_base_pipelined(L1Base::Unpack0, w_base);
                TTI_NOP;
                TTI_NOP;
                TTI_NOP;
            }
            for (uint32_t i = 0u; i < step.mc; ++i) {
                const uint32_t b = i * mm.nb + j;
                if (is_reloading(reloads, q)) {
                    reload_partial(mm, b, half);
                    tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_UNPACK0));
                    set_base_pipelined(L1Base::Unpack0, w_base);
                    TTI_NOP;
                    TTI_NOP;
                    TTI_NOP;
                }
                half ^= 1u;
                if (a_bfp8) {
                    const uint32_t a_base = mm.a_slots + (slot * mm.mb + i) * a_block_bytes;
                    for (uint32_t f = 0u; f < mm.step_faces; ++f) {
                        if ((f & 3u) == 0u) {
                            tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_UNPACK1));
                            set_base_pipelined(L1Base::Unpack1, a_base + (f >> 2) * 4352u);
                            TTI_NOP;
                            TTI_NOP;
                            TTI_NOP;
                        }
                        tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 4u * f));
                        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                        tensix_instruction(TT_OP_SETADC(2u, 0u, 2u, 4u * (f & 3u)));
                        TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    }
                } else {
                    const uint32_t a_base_idx = (slot * mm.mb + i) * mm.step_faces;
                    for (uint32_t f = 0u; f < mm.step_faces; ++f) {
                        tensix_instruction(TT_OP_SETADC(1u, 0u, 2u, 4u * f));
                        TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                        tensix_instruction(TT_OP_SETADC(2u, 0u, 1u, a_base_idx + f));
                        TTI_UNPACR(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                    }
                }
                ++q;
            }
        }
        // Mark step t unpacked in thread 0 GPR2 for BRISC to poll.
        tensix_instruction(TT_OP_STALLWAIT(STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
        tensix_instruction(TT_OP_SETDMAREG(0u, t & TT_MM_SEQ_MASK, 0u, TT_MM_UNPACKED_GPR * 2u));
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    if ((mm.out_mode & 8u) != 0u) {
        tensix_instruction(TT_OP_SETADCXY(2u, 0u, 0u, 0u, 0u, 15u));
        tensix_instruction(TT_OP_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u));
    }
    const uint32_t field = TT_MM_DESC_ADDR + offsetof(TtMmDesc, starved);
    FENCE();
    PHYS_WR32(field, PHYS_RD32(field) + starved);
}

[[gnu::noinline, gnu::optimize("Os")]] static void macro_init_trisc0(const TtMmDesc &mm) {
    // Configure Unpacker 0/1 thread state and initialize all semaphores while TRISC1/2 are idle.
    unpack0_mode(mm, false);
    tensix_instruction(TT_OP_SETADCXX(2u, 1023u, 0u));
    tensix_instruction(TT_OP_SETADCXY(2u, 0u, 0u, 0u, 0u, 11u));
    tensix_instruction(TT_OP_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u));
    tensix_instruction(TT_OP_SEMINIT(15u, 2u, TT_MM_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, TT_MM_SEM_FILLED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, TT_MM_SEM_RELOAD));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, TT_MM_SEM_LOADED));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, TT_MM_SEM_HALF_FREE));
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
}

#elif TT_TRISC_INDEX == 1

static inline void math_fill(uint32_t end, uint32_t phases, bool record) {
    for (uint32_t phase = 0u; phase < phases; ++phase) {
        if (record && phase == 0u) {
            TTI_REPLAY(0u, 31u, 1u, 1u);
            for (uint32_t i = 0u; i < 31u; ++i) {
                tensix_instruction(TT_OP_MVMUL(0u, 0u, (i % 8u) < 7u ? 3u : 6u, 8u * i));
            }
        } else {
            TTI_REPLAY(0u, 31u, 0u, 0u);
        }
        if (phase + 1u < phases) {
            TTI_MVMUL(0u, 0u, 4u, 248u);
        } else {
            tensix_instruction(TT_OP_MVMUL(3u, 0u, end, 248u));
        }
    }
}

static inline void math_post(uint32_t sem) {
    tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_FPU));
    tensix_instruction(TT_OP_SEMPOST(sem));
}

static void run_math(const TtMmDesc &mm, uint32_t t0, uint32_t t1, uint32_t half) {
    if (half == 0u) {
        tensix_instruction(TT_OP_SETRWC(0u, 0u, 0u, 0u, 0u, 15u));
    }
    bool record = true;
    for (uint32_t t = t0; t < t1; ++t) {
        const MmStep step = mm_step_info(mm, t);
        const Reloads reloads = step_reloads(mm, step);
        const uint32_t blocks = step.mc * step.nc;
        for (uint32_t q = 0u; q < blocks; ++q) {
            const bool reload = is_reloading(reloads, q);
            const uint32_t sem = reload ? TT_MM_SEM_LOADED : TT_MM_SEM_EMPTY;
            tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, sem, 1u));
            tensix_instruction(TT_OP_SEMGET(sem));
            if (!reload) {
                tensix_instruction(TT_OP_ZEROACC(2u, 0u, 0u, 0u, half));
            }
            for (uint32_t f = 0u; f < mm.step_faces; ++f) {
                const uint32_t end = (f + 1u < mm.step_faces) ? end_stay : (half ? end_half0 : end_half1);
                math_fill(end, mm.phases, record);
                record = false;
            }
            math_post(TT_MM_SEM_FILLED);
            if (is_reloading(reloads, q + 1u)) {
                math_post(TT_MM_SEM_RELOAD);
            }
            half ^= 1u;
        }
    }
    wait_tensix(WAIT_FPU);
}

#elif TT_TRISC_INDEX == 2

enum class AccState : uint32_t {
    off,
    on,
    unknown
};

static inline void pack_take(uint32_t sem) {
    tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, sem, 1u));
    tensix_instruction(TT_OP_SEMGET(sem));
}

static inline void pack_post(uint32_t sem) {
    tensix_instruction(TT_OP_STALLWAIT(STALL_SYNC, WAIT_PACK));
    tensix_instruction(TT_OP_SEMPOST(sem));
}

static inline void pack_set_output_format(bool final_out, bool o_bfp8) {
    // Keep cfg(1u) (ALU_FORMAT_SPEC_REG, Dstacc=FP32) and cfg(12u) (64B row stride) fixed
    // across the entire matmul so TRISC2 never writes ALU_FORMAT_SPEC_REG while TRISC0
    // (UNPACR / reload_partial) and TRISC1 (MVMUL) are running.
    // cfg(70u): bits 8..11 = In_data_format (0=FP32), bits 4..7 = Out_data_format (0=FP32, 5=BF16, 6=BFP8).
    tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
    set_dma_reg(final_out ? (o_bfp8 ? 0x061u : 0x051u) : 0x001u);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, 70u));
    if (final_out && o_bfp8) {
        set_dma_reg(16u << 16); // 256 B exponent section (64 PACRs x 4 rows = 256 exponents)
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 68u));
    } else {
        set_dma_reg(0u);
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 68u));
    }
}

static inline void pack_block(uint32_t addr, uint32_t half, bool acc, AccState &live) {
    TTI_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK);
    set_base_pipelined(L1Base::Pack, addr);
    const AccState want = acc ? AccState::on : AccState::off;
    if (live != want) {
        set_dma_reg(acc ? 0x00080000u : 0u);
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 71u));
        live = want;
    }
    TTI_NOP;
    TTI_NOP;
    TTI_NOP;
    tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, 256u * half));
    for (uint32_t i = 0u; i < 63u; ++i) {
        TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
    tensix_instruction(TT_OP_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u));
}

static void run_pack(const TtMmDesc &mm, uint32_t seq, uint32_t t0, uint32_t t1, uint32_t half) {
    const volatile TtMmSync &sync = sync_block();
    const uint32_t k_steps = mm_k_steps(mm);
    AccState live = AccState::unknown;
    for (uint32_t t = t0; t < t1; ++t) {
        const MmStep step = mm_step_info(mm, t);
        const Reloads reloads = step_reloads(mm, step);
        const bool final_bf16 = step.last;
        const bool o_bfp8 = (mm.out_mode & 16u) != 0u;
        const bool o_last_bf16 = o_bfp8 && ((mm.out_mode & 64u) != 0u);
        bool cur_bfp8 = o_bfp8;
        if (final_bf16) {
            const uint32_t macro = t / k_steps;
            while (!mm_reached(sync.stages_free.value, seq, macro + 1u)) {
                FENCE();
            }
            pack_set_output_format(true, o_bfp8);
        } else if (t == t0) {
            pack_set_output_format(false, o_bfp8);
        }
        const uint32_t stage_bytes = (o_bfp8 && !o_last_bf16) ? 4352u : TT_MM_BF16_BLOCK_BYTES;
        uint32_t q = 0u;
        for (uint32_t j = 0u; j < step.nc; ++j) {
            if (final_bf16 && o_last_bf16) {
                const bool want_bfp8 = (mm.n_first + step.n0 + j + 1u) < mm.n_blocks;
                if (want_bfp8 != cur_bfp8) {
                    pack_set_output_format(true, want_bfp8);
                    cur_bfp8 = want_bfp8;
                }
            }
            for (uint32_t i = 0u; i < step.mc; ++i) {
                const uint32_t b = i * mm.nb + j;
                pack_take(TT_MM_SEM_FILLED);
                const uint32_t addr =
                    final_bf16 ? (mm.stages + b * stage_bytes) : (mm.partials + b * TT_MM_FP32_BLOCK_BYTES);
                pack_block(addr, half, !final_bf16 && step.ks > 0u, live);
                if (!is_reloading(reloads, q + 2u)) {
                    pack_post(TT_MM_SEM_EMPTY);
                }
                if (is_reloading(reloads, q + reloads.lead)) {
                    pack_post(TT_MM_SEM_HALF_FREE);
                }
                half ^= 1u;
                ++q;
            }
        }
    }
    wait_tensix(WAIT_PACK);
    if ((mm.out_mode & 16u) != 0u) {
        set_dma_reg(0u);
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 68u));
    }
}

#endif

#include "trisc_moe.h"
#include "trisc_gr.h"
#include "trisc_gdn.h"

} // namespace

extern "C" [[gnu::optimize("Os")]] void trisc_main() {
    volatile TtMmTriscMailbox &box = mailbox();
    uint32_t seen = box.done;
    for (;;) {
        FENCE();
        const uint32_t seq = box.seq;
        if (seq == seen) {
            continue;
        }
        const uint32_t cmd = box.command;
        if (cmd == TT_MM_TRISC_PARK) {
            box.done = seq;
            FENCE();
            for (;;) {
            }
        }
        uint32_t args[5];
        for (uint32_t i = 0u; i < 5u; ++i) {
            args[i] = box.args[i];
        }
        if (cmd == TT_MM_TRISC_SETUP) {
            thread_setup();
#if TT_TRISC_INDEX == 0
        } else if (cmd == 3u) {
            macro_init_trisc0(load_desc());
#ifdef TT_MM_Q27_LAYOUT
        } else if (cmd == TT_MM_TRISC_MOE_INIT) {
            moe_init_trisc0(args[0], args[1]);
#endif
#endif
        } else if (cmd == TT_MM_TRISC_RUN) {
            const TtMmDesc mm = load_desc();
#if TT_TRISC_INDEX == 0
            run_unpack(mm, args[0], args[1], args[2], args[3]);
#elif TT_TRISC_INDEX == 1
            run_math(mm, args[1], args[2], args[3]);
#elif TT_TRISC_INDEX == 2
            run_pack(mm, args[0], args[1], args[2], args[3]);
#endif
            FENCE();
#ifdef TT_MM_Q27_LAYOUT
        } else if (cmd == TT_MM_TRISC_MOE_GU) {
#if TT_TRISC_INDEX == 0
            run_moe_gu_trisc0(args[0], args[1], args[3], args[4]);
#elif TT_TRISC_INDEX == 1
            run_moe_gu_trisc1(args[3]);
#elif TT_TRISC_INDEX == 2
            run_moe_pack_trisc2(args[2], 10u, args[3], false);
#endif
            FENCE();
        } else if (cmd == TT_MM_TRISC_MOE_DN) {
#if TT_TRISC_INDEX == 0
            run_moe_dn_trisc0(args[0], args[1], args[3], args[4]);
#elif TT_TRISC_INDEX == 1
            run_moe_dn_trisc1(args[3]);
#elif TT_TRISC_INDEX == 2
            run_moe_pack_trisc2(args[2], args[3] >> 16, args[3] & 0xFFu, true);
#endif
            FENCE();
        } else if (cmd == TT_MM_TRISC_QSA_MM) {
#if TT_TRISC_INDEX == 0
            run_qsa_mm_trisc0(args[0], args[1], args[3], args[4]);
#elif TT_TRISC_INDEX == 1
            run_qsa_mm_trisc1(args[3]);
#elif TT_TRISC_INDEX == 2
            run_qsa_mm_trisc2(args[2], args[3], args[4]);
#endif
            FENCE();
        } else if (cmd == TT_MM_TRISC_QSA_IDX) {
#if TT_TRISC_INDEX == 0
            run_qsa_mm_trisc0(args[0], args[1], args[3], args[4]);
#elif TT_TRISC_INDEX == 1
            run_qsa_idx_trisc1(args[3], args[2]);
#elif TT_TRISC_INDEX == 2
            run_qsa_idx_trisc2(args[2], args[3], (args[4] >> 10) & 0x3FFu);
#endif
            FENCE();
        } else if (cmd == TT_MM_TRISC_QSA_ACC) {
#if TT_TRISC_INDEX == 0
            run_qsa_acc_trisc0(args[0], args[1], args[2], args[3], args[4]);
#elif TT_TRISC_INDEX == 1
            run_qsa_acc_trisc1(args[4]);
#elif TT_TRISC_INDEX == 2
            run_qsa_acc_trisc2(args[2], args[4]);
#endif
            FENCE();
        } else if (cmd == TT_MM_TRISC_QSA_SM) {
#if TT_TRISC_INDEX == 0
            run_qsa_sm_trisc0(args[0], args[2], args[3], args[4]);
#elif TT_TRISC_INDEX == 1
            run_qsa_sm_trisc1(args[4]);
#elif TT_TRISC_INDEX == 2
            run_qsa_sm_trisc2(args[1], args[3], args[4]);
#endif
            FENCE();
        } else if (cmd == TT_MM_TRISC_GR_P5) {
#if TT_TRISC_INDEX == 0
            run_gr_p5_trisc0(args[0], args[3]);
#elif TT_TRISC_INDEX == 1
            run_gr_p5_trisc1(args[2]);
#elif TT_TRISC_INDEX == 2
            run_gr_p5_trisc2(args[1]);
#endif
            FENCE();
        } else if (cmd == TT_MM_TRISC_GR_P1) {
#if TT_TRISC_INDEX == 0
            run_gr_p1_trisc0(args[0], args[1], args[2], args[3], args[4]);
#elif TT_TRISC_INDEX == 1
            run_gr_p1_trisc1(args[1], args[4]);
#elif TT_TRISC_INDEX == 2
            run_gr_p1_trisc2(args[0], args[2], args[4]);
#endif
            FENCE();
        } else if (cmd == TT_MM_TRISC_GR_P2) {
#if TT_TRISC_INDEX == 0
            run_gr_p2_trisc0(args[0], args[1], args[2], args[4]);
#elif TT_TRISC_INDEX == 1
            run_gr_p2_trisc1(args[4]);
#elif TT_TRISC_INDEX == 2
            run_gr_p2_trisc2(args[3], args[4]);
#endif
            FENCE();
        } else if (cmd == TT_MM_TRISC_GDN_REC) {
#if TT_TRISC_INDEX == 0
            run_gdn_rec_trisc0(args[0], args[1], args[3]);
#elif TT_TRISC_INDEX == 1
            run_gdn_rec_trisc1(args[4], args[2] & 1u);
#elif TT_TRISC_INDEX == 2
            run_gdn_rec_trisc2(args[2] & ~1u, args[3]);
#endif
            FENCE();
        } else if (cmd == TT_MM_TRISC_MOE_EXT) {
            run_moe_ext_trisc(args[0], args[1], args[2], args[3], args[4]);
            FENCE_L1();
        } else if (cmd == TT_MM_TRISC_MOE_TRX) {
            run_moe_trx_trisc(args[0], args[1], args[2], args[3], args[4]);
            FENCE_L1();
        } else if (cmd == TT_MM_TRISC_QSA_PREP1B) {
            run_qsa_prep1b_trisc(args[0], args[1], args[2], args[3], args[4]);
            FENCE_L1();
        } else if (cmd == TT_MM_TRISC_GDN_INV8) {
            run_gdn_inv8_trisc(args[0], args[1], args[2]);
            FENCE_L1();
        } else if (cmd == TT_MM_TRISC_MOE_TOP10) {
            run_moe_top10_trisc(args[0], args[1], args[2], args[3], args[4]);
            FENCE_L1();
        } else if (cmd == TT_MM_TRISC_QSA_FILT) {
            run_qsa_filt_trisc(args[0], args[1], args[2], args[3], args[4]);
            FENCE_L1();
#endif
        }
        box.done = seen = seq;
        FENCE();
    }
}
