// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Clean host-side 1-chip / 4-chip QB2 device session over KMD 2.10.0+ or ttsim.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "tt_backend.h"

struct TtQb2ChipGrid {
    uint32_t chip_id = 0; // underlying device index (ring-ordered)
    std::vector<uint32_t> cols;
    std::vector<uint32_t> rows;
    std::vector<std::pair<uint32_t, uint32_t>> col_runs;
    std::vector<uint32_t> coords; // active Tensix NoC 0 coords (row-major)
    uint32_t eth_coords[4]{};     // 4 local ERISC1 coords (CW0, CW1, CCW0, CCW1) when num_chips == 4
};

// One chip's 2 MiB-aligned anonymous host-RAM arena pinned read-only for Blackhole PCIe device pulls (Q-L B2).
// Never backed by a file mapping (docs/incidents/2026-12-02.md).
struct PinnedHostArena {
    size_t chip_r = 0;           // Ring-ordered chip index in [0 .. num_chips-1]
    uint8_t *va = nullptr;       // 2 MiB-aligned anonymous mapping
    size_t requested_bytes = 0;  // Caller-requested size
    size_t mapped_bytes = 0;     // 2 MiB-aligned size passed to mmap / PIN_PAGES / UNPIN_PAGES / munmap
    uint64_t iova = 0;           // Direct 58-bit PCIe NoC address (low window; 0 on sim or before pin)
    long thp_kib = -1;           // Diagnostic AnonHugePages from /proc/self/smaps at pin time
    double pin_ms = 0.0;         // TENSTORRENT_IOCTL_PIN_PAGES wall time
    bool pinned = false;
    bool sealed_ro = false;      // True after seal_host_ro() applies mprotect(PROT_READ)
};

class TtQb2Session {
  public:
    TtQb2Session();
    ~TtQb2Session();
    TtQb2Session(const TtQb2Session &) = delete;
    TtQb2Session &operator=(const TtQb2Session &) = delete;

    // Open 1 or 4 chips; on silicon uses full 12x10 = 120 cores/chip, on ttsim uses 4x2 = 8 cores/chip.
    void open(TtFirmwareBackend backend, const char *sim_path, size_t num_chips);
    void close();
    void swap(TtQb2Session &other) noexcept;

    bool is_silicon() const;
    // True iff any opened silicon chip reports a P300 card type (e.g. p300c in QuietBox 2); false on Galaxy / ttsim.
    bool is_p300_card() const;
    // Prefill AICLK DVFS ceiling (0 or >=1350 = restore uncapped 1350 MHz; 800 = KMD Path A MAX_AI_CLK=0;
    // 801..1349 = TT_SMC_MSG_SET_ASIC_HOST_FMAX 0x23 with automatic fallback to Path A 800 MHz). No-op on ttsim.
    void apply_dvfs(uint32_t target_mhz, bool wait_settled = true);
    uint32_t dvfs_mhz() const;
    size_t num_chips() const;
    const TtQb2ChipGrid &grid(size_t r) const; // r in [0 .. num_chips-1], ring-ordered
    uint32_t pcie_root_coord(size_t r) const;  // BAR0 window 0 tile on chip r (PCIe P2P target)
    uint64_t peer_bar(size_t src_r, size_t dst_r) const;

    // Boot / stop ERISC1 ring-AG firmware on all 4 chips (no-op if num_chips == 1).
    void boot_erisc1(const uint32_t *lead_coords, uint32_t done_base_addr);
    void stop_erisc1();

    // Hold/release Tensix BRISC on ring-ordered chip r.
    void hold_all_brisc();
    void load_brisc_program(size_t r, const uint8_t *elf_bin, size_t elf_size);
    void load_l1_all_cores(size_t r, uint32_t l1_addr, const void *data, size_t bytes);
    void multicast_l1(size_t r, uint32_t l1_addr, const void *data, size_t bytes);
    void release_all_brisc();

    // Fast 4-chip parallel BAR0-multicast firmware loader:
    // Holds all 480 cores in reset, writes per-core Config + poisons program tail, multicasts
    // sync zeros (+ optional TRISC0/1/2) + BRISC binary across active column runs, verifies tail
    // on every core, optionally boots ERISC1, and releases BRISC.
    void fast_boot_image(const uint8_t *brisc_bin, size_t brisc_size, uint32_t sync_zero_addr, size_t sync_zero_bytes,
                         uint32_t cfg_addr, size_t cfg_bytes, const std::vector<std::vector<uint32_t>> &core_coords,
                         const std::vector<std::vector<uint8_t>> &per_chip_cfgs, uint32_t root_zero_addr = 0u,
                         size_t root_zero_bytes = 0u, uint32_t root_u32_zero_addr = 0u,
                         const uint32_t *erisc_lead_coords = nullptr, uint32_t erisc_done_base = 0u,
                         uint32_t tr0_addr = 0u, const uint8_t *tr0_bin = nullptr, size_t tr0_size = 0u,
                         uint32_t tr1_addr = 0u, const uint8_t *tr1_bin = nullptr, size_t tr1_size = 0u,
                         uint32_t tr2_addr = 0u, const uint8_t *tr2_bin = nullptr, size_t tr2_size = 0u);

    void fast_reset_release_brisc(const uint32_t *erisc_lead_coords = nullptr, uint32_t erisc_done_base = 0u);

    // L1 & DRAM access on ring-ordered chip r.
    void write_l1(size_t r, uint32_t coord, uint32_t addr, const void *data, size_t bytes);
    void read_l1(size_t r, uint32_t coord, uint32_t addr, void *data, size_t bytes);
    void write_l1_u32(size_t r, uint32_t coord, uint32_t addr, uint32_t value);
    uint32_t read_l1_u32(size_t r, uint32_t coord, uint32_t addr);
    // Direct BAR0 window-0 access to pcie_root_coord(r) (zero TLB reprogram overhead on hot decode loop).
    void write_root_l1(size_t r, uint32_t addr, const void *data, size_t bytes);
    void read_root_l1(size_t r, uint32_t addr, void *data, size_t bytes);
    void write_root_l1_u32(size_t r, uint32_t addr, uint32_t value);
    uint32_t read_root_l1_u32(size_t r, uint32_t addr);

    void write_dram(size_t r, uint32_t ch, uint64_t offset, const void *data, size_t bytes);
    void read_dram(size_t r, uint32_t ch, uint64_t offset, void *data, size_t bytes);

    // Pinned host-RAM expert tier API (Q-L B2): anonymous 2 MiB-aligned MADV_HUGEPAGE + MADV_DONTFORK memory,
    // pinned read-only into the 58-bit direct PCIe window with MemAvailable >= total + 64 GiB guard.
    // Two-step load flow: alloc_host_arena() -> populate weights -> pin_host_arena_ro() -> optional seal_host_ro().
    // One-step convenience flow: pin_host_ro(bytes) allocates, pre-dirties, and pins all chips atomically.
    PinnedHostArena alloc_host_arena(size_t r, size_t bytes, size_t total_reserve_bytes = 0u);
    void pin_host_arena_ro(PinnedHostArena &arena, bool zero_fill = false);
    // tt-strata Q-L B3: pin an alloc_host_arena() buffer DEVICE-WRITABLE (PIN_PAGES flags 0: FOLL_WRITE, DMA_BIDIRECTIONAL,
    // the low PCIe window, no iATU; queue273's probe) for the CPU lane's record. Zero-filled first; close() drains and
    // unpins it like the read-only arenas.
    void pin_host_arena_rw(PinnedHostArena &arena);
    std::vector<PinnedHostArena> pin_host_ro(size_t bytes);
    void seal_host_ro(PinnedHostArena &arena);
    void unpin_host_ro(PinnedHostArena &arena);
    void unpin_host_ro(std::vector<PinnedHostArena> &arenas);
    static uint64_t mem_available_kib();

    // Advance simulator clock (no-op on silicon).
    void sim_clock(uint32_t cycles);

    static uint32_t dram_noc0_coord(uint32_t ch, uint32_t tile_y);
    static uint32_t dram_nearest_coord(uint32_t ch, uint32_t tile_y);
    static uint32_t dram_noc1_coord(uint32_t ch);
    static std::string hwmon_summary();

  private:
    void pin_host_arena_flags(PinnedHostArena &arena, bool zero_fill, uint32_t flags);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
