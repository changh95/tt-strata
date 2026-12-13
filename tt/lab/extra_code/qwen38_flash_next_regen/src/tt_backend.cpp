// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "tt_backend.h"

#include "constants.h"
#include "mm_bench.h"
#include "qb2_eth.h"
#include "requant.h"
#include "tt_matvec.h"
#include "tt_qb2_session.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#include "ioctl.h"
#pragma GCC diagnostic pop

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

void close_device_fd(int fd) {
    if (fd >= 0) {
        close(fd);
    }
}

constexpr uint64_t bar0_base = 0x100000000ull;
constexpr uint64_t bar4_base = 0x800000000ull;
constexpr uint32_t bar0_tlb_cfg_base = 0x1FC00000u;
constexpr uint64_t bar0_tlb_window_bytes = 2ull * 1024 * 1024;
constexpr uint64_t peer_bar_bytes = TtMeshConfig::tiles_per_chip * 2 * bar0_tlb_window_bytes;
constexpr uint32_t scratch_window = uint32_t(peer_bar_bytes / bar0_tlb_window_bytes);
constexpr uint32_t bar0_windows = scratch_window + 1;
constexpr uint64_t tile_reg_window_base = 0xFFA00000ull;
constexpr uint32_t bar4_first_tlb = 202, bar0_tlb_cfg_bytes = 12;
// The KMD's TLB register layout (blackhole.c): 202 2 MB and 8 4 GB configs,
// then a strided word per 2 MB id below 32.
constexpr uint32_t strided_tlbs = 32, strided_cfg_base = bar0_tlb_cfg_base + (bar4_first_tlb + 8) * bar0_tlb_cfg_bytes;
constexpr size_t bh_dram_channels = 8;
constexpr uint64_t bh_dram_channel_window_bytes = 4ull * 1024 * 1024 * 1024;
constexpr uint64_t bh_dram_channel_usable_bytes = 4080ull * 1024 * 1024;
constexpr uint32_t brisc_soft_reset_bit = 0x800;
constexpr uint32_t all_riscv_reset_bits = 0x47800;
constexpr uint32_t soft_reset_addr = 0xFFB121B0u;
constexpr uint32_t pcie_tile_coord = 19u | (24u << 6);
constexpr uint8_t brisc_program[] = {
#include "brisc.inc"
};
constexpr uint8_t erisc_qb2_program[] = {
#include "erisc_qb2.inc"
};
constexpr uint8_t brisc_mm_program[] = {
#include "brisc_mm.inc"
};
constexpr uint8_t trisc0_mm_program[] = {
#include "trisc0_mm.inc"
};
constexpr uint8_t trisc1_mm_program[] = {
#include "trisc1_mm.inc"
};
constexpr uint8_t trisc2_mm_program[] = {
#include "trisc2_mm.inc"
};
static_assert(sizeof(brisc_program) < TT_L1_SENTINEL_ADDR, "BRISC firmware overlaps the L1 command/control block");
static_assert(TT_ETH_FW_ADDR + sizeof(erisc_qb2_program) <= 0x70000u, "ERISC QB2 firmware overlaps base firmware L1");
static_assert(sizeof(brisc_mm_program) < TT_MM_TRISC0_ADDR, "BRISC MM firmware overlaps TRISC0 slot");
static_assert(sizeof(trisc0_mm_program) <= TT_MM_TRISC_SLOT_BYTES - 32u, "TRISC0 MM image too large");
static_assert(sizeof(trisc1_mm_program) <= TT_MM_TRISC_SLOT_BYTES - 32u, "TRISC1 MM image too large");
static_assert(sizeof(trisc2_mm_program) <= TT_MM_TRISC_SLOT_BYTES - 32u, "TRISC2 MM image too large");
static_assert(TT_BFP8_STRIP_BYTES == requant_bfp8_strip_bytes,
              "firmware BFP8 strip size must match TTQ requant layout");

struct TensixShard {
    uint32_t coord = 0;
    uint32_t dram_channel = 0;
    uint32_t dram_coord = 0;
};

/* Translated coordinates. Shard 0 reaches physical DRAM row 1; the other
   endpoints are on their consuming tile's row, keeping bulk responses on
   separate NoC rows. */
constexpr std::array<TensixShard, TT_MAX_SHARDS> default_tensix_shards = {{
    {1 | (2 << 6), 0, 17 | (13 << 6)},
    {1 | (3 << 6), 1, 17 | (17 << 6)},
    {1 | (4 << 6), 2, 17 | (19 << 6)},
    {1 | (5 << 6), 3, 17 | (21 << 6)},
    {1 | (6 << 6), 7, 18 | (23 << 6)},
    {1 | (8 << 6), 6, 18 | (20 << 6)},
    {1 | (10 << 6), 5, 18 | (16 << 6)},
    {1 | (11 << 6), 4, 18 | (14 << 6)},
}};

static_assert(
    [] {
        constexpr uint32_t dram_rows[] = {0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6};
        for (size_t i = 0; i < default_tensix_shards.size(); ++i) {
            const auto &tile = default_tensix_shards[i];
            const uint32_t y = tile.dram_coord >> 6;
            if (y < 12 || y >= 24 || (tile.dram_coord & 63) != 17 + tile.dram_channel / 4 ||
                (y - 12) / 3 != tile.dram_channel % 4 || dram_rows[y - 12] != (i == 0 ? 1 : tile.coord >> 6)) {
                return false;
            }
            for (size_t j = 0; j < i; ++j) {
                if (tile.dram_channel == default_tensix_shards[j].dram_channel ||
                    (tile.coord >> 6) == (default_tensix_shards[j].coord >> 6)) {
                    return false;
                }
            }
        }
        return true;
    }(),
    "shards must own distinct DRAM channels and rows with matching endpoints");

void validate_mesh_config(TtMeshConfig mesh) {
    static_assert(TT_MAX_SHARDS == TtMeshConfig::tiles_per_chip);
    if (!mesh.valid()) {
        throw std::runtime_error("--tiles supports only 1, 8 or 32");
    }
}

struct SiliconMapping {
    uint32_t id = TENSTORRENT_MAPPING_UNUSED;
    uint64_t base = 0;
    uint64_t size = 0;
    uint8_t *map = nullptr;
};

struct SiliconDevice {
    int fd = -1;
    uint32_t device_id = 0u;
    SiliconMapping resource0_uc;
    SiliconMapping resource1_uc;
    SiliconMapping resource2_wc;
    // The KMD's ids of the windows this process allocated: BAR0 window w is id
    // window_base + w, DRAM channel window c is id bar4_first_tlb +
    // dram_window[c]. Addresses name the windows by w and c (silicon_bar_offset).
    uint32_t window_base = 0;
    std::array<uint32_t, 8> dram_window{};
    uint32_t iatu_mask = 0;
    bool legacy_kmd = false;
};

struct TtSimApi {
    void *handle = nullptr;
    void (*init)() = nullptr;
    void (*exit)() = nullptr;
    uint32_t (*pci_config_rd32)(uint32_t bdf, uint32_t offset) = nullptr;
    void (*pci_mem_rd_bytes)(uint64_t paddr, void *dst, uint32_t size) = nullptr;
    void (*pci_mem_wr_bytes)(uint64_t paddr, const void *src, uint32_t size) = nullptr;
    void (*set_pci_dma_mem_callbacks)(void (*rd)(uint64_t paddr, void *dst, uint32_t size),
                                      void (*wr)(uint64_t paddr, const void *src, uint32_t size)) = nullptr;
    void (*clock)(uint32_t clocks) = nullptr;
};

struct TtFirmwareRuntime {
    TtFirmwareBackend backend = TtFirmwareBackend::sim;
    TtSimApi api;
    std::array<SiliconDevice, TtMeshConfig::max_chips> devices;
    struct ChipBars {
        uint64_t bar0 = 0;
        uint64_t bar4 = 0;
    };
    std::array<ChipBars, TtMeshConfig::max_chips> bars;
    std::array<uint32_t, TtMeshConfig::max_chips> worker_columns{1, 1, 1, 1};
    std::array<std::array<uint64_t, TtMeshConfig::max_chips>, TtMeshConfig::max_chips> peer_bars{};
    size_t chip_count = 0;
    bool sim_initialized = false;
};

TtFirmwareRuntime *current_runtime;

uint32_t worker_coord(size_t chip, size_t local) {
    return (default_tensix_shards[local].coord & ~63u) | current_runtime->worker_columns[chip];
}

SiliconDevice *silicon_device(size_t chip = 0) {
    if (!current_runtime || current_runtime->backend != TtFirmwareBackend::silicon ||
        chip >= current_runtime->chip_count) {
        return nullptr;
    }
    return &current_runtime->devices[chip];
}

const TtFirmwareRuntime::ChipBars &chip_bars(size_t chip) {
    if (!current_runtime || chip >= current_runtime->chip_count) {
        throw std::runtime_error("PCI access to an unopened chip");
    }
    return current_runtime->bars[chip];
}

void copy_from_mmio_scalar(void *dst, const volatile uint8_t *src, uint32_t size) {
    if ((((uintptr_t)dst | (uintptr_t)src | size) & 3u) == 0) {
        auto *d = (uint32_t *)dst;
        const volatile auto *s = (const volatile uint32_t *)src;
        for (uint32_t i = 0; i < size / 4; ++i) {
            d[i] = s[i];
        }
    } else {
        auto *d = (uint8_t *)dst;
        for (uint32_t i = 0; i < size; ++i) {
            d[i] = src[i];
        }
    }
}

void copy_to_mmio_scalar(volatile uint8_t *dst, const void *src, uint32_t size) {
    if (size >= 64u && (((uintptr_t)dst | (uintptr_t)src | size) & 7u) == 0) {
        volatile auto *d = (volatile uint64_t *)dst;
        const auto *s = (const uint64_t *)src;
        for (uint32_t i = 0; i < size / 8; ++i) {
            d[i] = s[i];
        }
    } else if ((((uintptr_t)dst | (uintptr_t)src | size) & 3u) == 0) {
        volatile auto *d = (volatile uint32_t *)dst;
        const auto *s = (const uint32_t *)src;
        for (uint32_t i = 0; i < size / 4; ++i) {
            d[i] = s[i];
        }
    } else {
        const auto *s = (const uint8_t *)src;
        for (uint32_t i = 0; i < size; ++i) {
            dst[i] = s[i];
        }
    }
}

void copy_to_mmio_wc(volatile uint8_t *dst, const void *src, uint32_t size) {
    while (((uintptr_t)dst & 31u) != 0 && size >= 32) {
        if ((((uintptr_t)dst | (uintptr_t)src) & 3u) == 0) {
            *(volatile uint32_t *)dst = *(const uint32_t *)src;
            dst += 4;
            src = (const uint8_t *)src + 4;
            size -= 4;
        } else {
            *dst++ = *(const uint8_t *)src;
            src = (const uint8_t *)src + 1;
            --size;
        }
    }
    if (((uintptr_t)dst & 31u) == 0 && size >= 32) {
        const uint32_t vectors = size / 32;
        volatile auto *d = (volatile __m256i *)dst;
        const auto *s = (const __m256i *)src;
        for (uint32_t i = 0; i < vectors; ++i) {
            d[i] = _mm256_loadu_si256(s + i);
        }
        const uint32_t bytes = vectors * 32;
        dst += bytes;
        src = (const uint8_t *)src + bytes;
        size -= bytes;
    }
    if (size == 0) {
        return;
    }
    copy_to_mmio_scalar(dst, src, size);
}

struct SiliconAddress {
    volatile uint8_t *ptr;
    bool wc;
};

// Offset `offset` of BAR0 (or with `bar4`, BAR4) as tt-lab's window numbers
// name it, at the KMD ids `device` allocated: its BAR0 windows, their TLB
// configs and its DRAM channel windows move to those ids. Throws for anything
// else, since the rest of BAR0 belongs to the device's other clients.
uint64_t silicon_bar_offset(const SiliconDevice &device, uint64_t offset, uint32_t size, bool bar4) {
    if (bar4) {
        constexpr uint64_t window = bh_dram_channel_window_bytes;
        if (offset / window >= bh_dram_channels || offset % window + size > window) {
            throw std::runtime_error("silicon BAR4 access outside tt-lab's DRAM channel windows");
        }
        return uint64_t(device.dram_window[offset / window]) * window + offset % window;
    }
    if (offset + size <= bar0_windows * bar0_tlb_window_bytes) {
        return offset + uint64_t(device.window_base) * bar0_tlb_window_bytes;
    }
    const uint64_t cfg_end = bar0_tlb_cfg_base + uint64_t(bar4_first_tlb + bh_dram_channels) * bar0_tlb_cfg_bytes;
    if (offset < bar0_tlb_cfg_base || offset + size > cfg_end) {
        throw std::runtime_error("silicon BAR0 access outside tt-lab's windows and TLB configs");
    }
    const uint64_t tlb = (offset - bar0_tlb_cfg_base) / bar0_tlb_cfg_bytes;
    const uint64_t word = (offset - bar0_tlb_cfg_base) % bar0_tlb_cfg_bytes;
    if (word + size > bar0_tlb_cfg_bytes || (tlb >= bar0_windows && tlb < bar4_first_tlb)) {
        throw std::runtime_error("silicon access to TLB config " + std::to_string(tlb) + ", not tt-lab's");
    }
    const uint64_t id =
        tlb < bar0_windows ? device.window_base + tlb : bar4_first_tlb + device.dram_window[tlb - bar4_first_tlb];
    return bar0_tlb_cfg_base + id * bar0_tlb_cfg_bytes + word;
}

SiliconAddress silicon_pci_mem_ptr(uint64_t paddr, uint32_t size) {
    const size_t chip = size_t(paddr >> 36);
    const SiliconDevice *device = silicon_device(chip);
    if (!device) {
        throw std::runtime_error("silicon PCI memory access to an unopened chip");
    }
    const auto &bars = chip_bars(chip);
    const auto in_mapping = [&](const SiliconMapping &mapping, uint64_t base) {
        return paddr >= base && size <= mapping.size && paddr - base <= mapping.size - size;
    };
    if (in_mapping(device->resource0_uc, bars.bar0)) {
        const uint64_t offset = silicon_bar_offset(*device, paddr - bars.bar0, size, false);
        if (offset + size > device->resource0_uc.size) {
            throw std::runtime_error("silicon BAR0 window past its mapping");
        }
        return {device->resource0_uc.map + offset, false};
    }
    if (in_mapping(device->resource2_wc, bars.bar4)) {
        const uint64_t offset = silicon_bar_offset(*device, paddr - bars.bar4, size, true);
        if (offset + size > device->resource2_wc.size) {
            throw std::runtime_error("silicon BAR4 window past its mapping");
        }
        return {device->resource2_wc.map + offset, true};
    }
    throw std::runtime_error("silicon PCI memory address is outside mapped BARs");
}

void copy_from_mmio_wc(void *dst, const volatile uint8_t *src, uint32_t size) {
    _mm_mfence();
    auto *d = (uint8_t *)dst;
    while (((uintptr_t)src & 31u) != 0 && size >= 32) {
        if ((((uintptr_t)d | (uintptr_t)src) & 3u) == 0) {
            *(uint32_t *)d = *(const volatile uint32_t *)src;
            d += 4;
            src += 4;
            size -= 4;
        } else {
            *d++ = *src++;
            --size;
        }
    }
    if (((uintptr_t)src & 31u) == 0 && size >= 32) {
        const uint32_t vectors = size / 32;
        auto *dv = (__m256i *)d;
        const auto *sv = (const __m256i *)(const void *)src;
        for (uint32_t i = 0; i < vectors; ++i) {
            _mm256_storeu_si256(dv + i, _mm256_stream_load_si256(sv + i));
        }
        const uint32_t bytes = vectors * 32;
        d += bytes;
        src += bytes;
        size -= bytes;
    }
    if (size != 0) {
        copy_from_mmio_scalar(d, src, size);
    }
    _mm_lfence();
}

void silicon_pci_mem_rd_bytes(uint64_t paddr, void *dst, uint32_t size) {
    const SiliconAddress target = silicon_pci_mem_ptr(paddr, size);
    if (target.wc && size >= 64u) {
        copy_from_mmio_wc(dst, target.ptr, size);
    } else {
        // tt-strata Q-L U1-3 (tt-lab upstream 837f531 / ea39590, mmio_fence.h): as the WC path above, no earlier write (to a BAR
        // or to host memory the chip reads) may pass this read; and nothing the caller reads after it (host memory the chip wrote
        // ahead of the value) is read before it. On x86-64 the second is a compiler barrier.
        _mm_mfence();
        copy_from_mmio_scalar(dst, target.ptr, size);
        __asm__ __volatile__("" ::: "memory");
    }
}

void silicon_pci_mem_wr_bytes(uint64_t paddr, const void *src, uint32_t size) {
    const SiliconAddress target = silicon_pci_mem_ptr(paddr, size);
    if (target.wc) {
        copy_to_mmio_wc(target.ptr, src, size);
    } else {
        copy_to_mmio_scalar(target.ptr, src, size);
    }
    _mm_sfence();
}

void silicon_clock(uint32_t) {}

struct DramRegion {
    uint32_t channel = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
};

struct DramCursor {
    explicit DramCursor(TtMeshConfig mesh) : offset(mesh.chip_count() * bh_dram_channels) {
        validate_mesh_config(mesh);
    }
    std::vector<uint64_t> offset;
};

template<class T> void load_symbol(TtSimApi &api, T &dst, const char *name) {
    dlerror();
    dst = (T)dlsym(api.handle, name);
    const char *error = dlerror();
    if (error || !dst) {
        throw std::runtime_error("missing libttsim symbol " + std::string(name));
    }
}

bool ttsim_peer_address(uint64_t paddr, uint32_t size) {
    if (!current_runtime) {
        return false;
    }
    // Peer DMA targets the BAR0 L1/register windows, not host pointers.
    for (size_t chip = 0; chip < current_runtime->chip_count; ++chip) {
        const uint64_t base = chip_bars(chip).bar0;
        if (paddr >= base && size <= peer_bar_bytes && paddr - base <= peer_bar_bytes - size) {
            return true;
        }
    }
    return false;
}

// The checks use no host memory; any other device DMA is a firmware bug.
void ttsim_dma_rd_bytes(uint64_t paddr, void *dst, uint32_t size) {
    if (!ttsim_peer_address(paddr, size)) {
        throw std::runtime_error("device read host memory outside the peer BARs");
    }
    current_runtime->api.pci_mem_rd_bytes(paddr, dst, size);
}

void ttsim_dma_wr_bytes(uint64_t paddr, const void *src, uint32_t size) {
    if (!ttsim_peer_address(paddr, size)) {
        throw std::runtime_error("device wrote host memory outside the peer BARs");
    }
    current_runtime->api.pci_mem_wr_bytes(paddr, src, size);
}

void write_u32(TtSimApi &api, uint64_t addr, uint32_t value) {
    api.pci_mem_wr_bytes(addr, &value, sizeof(value));
}

uint32_t read_u32(TtSimApi &api, uint64_t addr) {
    uint32_t value = 0;
    api.pci_mem_rd_bytes(addr, &value, sizeof(value));
    return value;
}

// tt-strata Q-L U1-5 (tt-lab upstream 837f531): the ARC firmware keeps its kernel throttle state at L1 0x10-0x1F of every Tensix
// (tt-metal's MEM_L1_ARC_FW_SCRATCH) and writes it at any time. A BRISC image keeps those bytes empty (brisc.ld starts code at
// 0x20) and is written around them.
void write_brisc_image(TtSimApi &api, uint64_t l1_zero, const uint8_t *image, uint32_t size) {
    constexpr uint32_t arc_lo = 0x10u, arc_hi = 0x20u;
    if (size <= arc_lo) {
        api.pci_mem_wr_bytes(l1_zero, image, size);
        return;
    }
    api.pci_mem_wr_bytes(l1_zero, image, arc_lo);
    if (size > arc_hi) {
        api.pci_mem_wr_bytes(l1_zero + arc_hi, image + arc_hi, size - arc_hi);
    }
}

uint32_t dram_coord(size_t channel) {
    static constexpr uint32_t coords[bh_dram_channels] = {
        17 | (12 << 6), 17 | (15 << 6), 17 | (18 << 6), 17 | (21 << 6),
        18 | (12 << 6), 18 | (15 << 6), 18 | (18 << 6), 18 | (21 << 6),
    };
    return coords[channel % bh_dram_channels];
}

uint32_t dram_coord(size_t channel, size_t shard) {
    if (channel / bh_dram_channels != shard / TtMeshConfig::tiles_per_chip) {
        throw std::runtime_error("firmware DRAM reference crosses chips");
    }
    const auto &tile = default_tensix_shards[shard % TtMeshConfig::tiles_per_chip];

    return channel % bh_dram_channels == tile.dram_channel ? tile.dram_coord : dram_coord(channel);
}

void write_tlb_cfg(TtSimApi &api, size_t chip, uint32_t tlb, uint32_t cfg0, uint32_t cfg1, uint32_t cfg2) {
    const uint64_t cfg_addr = chip_bars(chip).bar0 + bar0_tlb_cfg_base + uint64_t(tlb * 3) * 4;
    write_u32(api, cfg_addr + 0, cfg0);
    write_u32(api, cfg_addr + 4, cfg1);
    write_u32(api, cfg_addr + 8, cfg2);
}

void configure_bar0_window(TtSimApi &api, size_t chip, uint32_t window, uint32_t coord, uint64_t local_addr) {
    const uint64_t addr_bits = local_addr >> 21;
    const uint32_t cfg0 = uint32_t(addr_bits);
    const uint32_t cfg1 = uint32_t(addr_bits >> 32) | (coord << 11);
    write_tlb_cfg(api, chip, window, cfg0, cfg1, 0);
}

// Points BAR0 2 MB window `window` at local address 0 of every tile from `first` to `last` (inclusive)
// using strictly ordered NoC 0 multicast (bit 69 = multicast, bit 70 = strict ordering).
void configure_bar0_multicast(TtSimApi &api, size_t chip, uint32_t window, uint32_t first, uint32_t last) {
    write_tlb_cfg(api, chip, window, 0u, (last << 11) | ((first & 511u) << 23), (first >> 9) | (1u << 5) | (1u << 6));
}

void configure_bar4_window(TtSimApi &api, size_t chip, uint32_t window, uint32_t coord, uint64_t local_addr) {
    write_tlb_cfg(api, chip, bar4_first_tlb + window, uint32_t(local_addr >> 32), coord, 0);
}

void configure_tile_windows(TtSimApi &api, TtMeshConfig mesh) {
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        const size_t chip = shard / TtMeshConfig::tiles_per_chip;
        const size_t local = shard % TtMeshConfig::tiles_per_chip;
        configure_bar0_window(api, chip, uint32_t(local * 2), worker_coord(chip, local), 0);
        configure_bar0_window(api, chip, uint32_t(local * 2 + 1), worker_coord(chip, local), tile_reg_window_base);
    }
}

void configure_dram_windows(TtSimApi &api, TtMeshConfig mesh) {
    for (size_t chip = 0; chip < mesh.chip_count(); ++chip) {
        for (size_t channel = 0; channel < bh_dram_channels; ++channel) {
            configure_bar4_window(api, chip, uint32_t(channel), dram_coord(channel), 0);
        }
    }
}

uint64_t tile_l1_addr(size_t shard, uint32_t addr) {
    return chip_bars(shard / TtMeshConfig::tiles_per_chip).bar0 +
           uint64_t((shard % TtMeshConfig::tiles_per_chip) * 2) * bar0_tlb_window_bytes + addr;
}

uint64_t tile_reg_addr(size_t shard, uint32_t addr) {
    return chip_bars(shard / TtMeshConfig::tiles_per_chip).bar0 +
           uint64_t((shard % TtMeshConfig::tiles_per_chip) * 2 + 1) * bar0_tlb_window_bytes + uint64_t(addr) -
           tile_reg_window_base;
}

void configure_worker_placement(TtSimApi &api, TtMeshConfig mesh) {
    if (mesh.chip_count() == 1) {
        return;
    }
    for (size_t chip = 0; chip < mesh.chip_count(); ++chip) {
        const size_t shard = chip * TtMeshConfig::tiles_per_chip;
        const auto reg = [&](uint32_t offset) { return read_u32(api, tile_reg_addr(shard, 0xFFB20000u + offset)); };
        const auto translated_x = [&](uint32_t x) { return (reg(0x118u + x / 6u * 4u) >> (x % 6u * 5u)) & 31u; };
        if (!(reg(0x100u) & (1u << 14)) || reg(0x150u) != 0 || reg(0x154u) != 3) {
            throw std::runtime_error("unexpected worker coordinate translation configuration");
        }
        const uint32_t pcie_column = translated_x(19u);
        const uint32_t harvested = reg(0x108u);
        uint32_t column = 0;
        uint32_t fallback = 0;
        for (uint32_t x : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 10u, 11u, 12u, 13u, 14u, 15u, 16u}) {
            const uint32_t physical = translated_x(x);
            if (physical < 1u || physical > 16u || physical == 8u || physical == 9u || (harvested & (1u << physical))) {
                continue;
            }
            if (!fallback) {
                fallback = x;
            }
            if (physical == pcie_column) {
                column = x;
            }
        }
        if (!column) {
            if (!fallback) {
                throw std::runtime_error("no active Tensix column available");
            }
            column = fallback;
            std::fprintf(stderr,
                         "warning: chip %zu PCIe-aligned physical Tensix column %u "
                         "is unavailable (harvested); "
                         "using logical column %u (physical %u), which may reduce "
                         "PCIe performance\n",
                         chip, pcie_column, column, translated_x(column));
        }
        const uint32_t physical = translated_x(column);
        current_runtime->worker_columns[chip] = column;
        // Use the bootstrap register window to verify every candidate before
        // starting firmware.
        for (size_t local = 0; local < TtMeshConfig::tiles_per_chip; ++local) {
            const uint32_t coord = worker_coord(chip, local);
            configure_bar0_window(api, chip, 1u, coord, tile_reg_window_base);
            if ((reg(0x44u) & 4095u) != ((coord & ~63u) | physical) || (reg(0x148u) & 4095u) != coord ||
                (reg(0x108u) & (1u << physical)) || (reg(0x110u) & (1u << (coord >> 6)))) {
                throw std::runtime_error("worker placement failed physical/logical/harvesting verification");
            }
        }
    }
    configure_tile_windows(api, mesh);
}

uint64_t dram_addr(size_t channel, uint64_t offset) {
    return chip_bars(channel / bh_dram_channels).bar4 +
           uint64_t(channel % bh_dram_channels) * bh_dram_channel_window_bytes + offset;
}

void write_mesh_config_to_l1(TtSimApi &api, TtMeshConfig mesh) {
    static_assert(TtMeshConfig::max_chips - 1 <= TtMeshConfig::tiles_per_chip);
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        write_u32(api, tile_l1_addr(shard, TT_L1_SHARD_INDEX_ADDR), uint32_t(shard));
        write_u32(api, tile_l1_addr(shard, TT_L1_SHARD_COUNT_ADDR), uint32_t(mesh.shard_count));
        write_u32(api, tile_l1_addr(shard, TT_L1_PEER_INDEX_ADDR), uint32_t(shard % TtMeshConfig::tiles_per_chip));
        write_u32(api, tile_l1_addr(shard, TT_L1_PEER_COUNT_ADDR), uint32_t(mesh.local_shard_count()));
        TtPcieExchange exchange{};
        const size_t chip = shard / TtMeshConfig::tiles_per_chip;
        const size_t courier = shard % TtMeshConfig::tiles_per_chip;
        if (courier + 1 < mesh.chip_count()) {
            const uint64_t offset = courier * 2 * bar0_tlb_window_bytes;
            const uint64_t send = current_runtime->peer_bars[chip][(chip + courier + 1) % mesh.chip_count()] + offset;
            const uint64_t source =
                current_runtime->peer_bars[chip][(chip + mesh.chip_count() - courier - 1) % mesh.chip_count()] + offset;
            exchange.send_lo = uint32_t(send);
            exchange.send_hi = uint32_t(send >> 32);
            exchange.source_lo = uint32_t(source);
            exchange.source_hi = uint32_t(source >> 32);
            exchange.coord = pcie_tile_coord;
        }
        api.pci_mem_wr_bytes(tile_l1_addr(shard, TT_PCIE_EXCHANGE_ADDR), &exchange, sizeof(exchange));
        for (size_t peer = 0; peer < TT_MAX_SHARDS; ++peer) {
            write_u32(api, tile_l1_addr(shard, TT_L1_SHARD_COORD_ADDR + uint32_t(peer * sizeof(uint32_t))),
                      worker_coord(chip, peer));
        }
    }
}

uint64_t align_u64(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

void write_dram_bytes(TtSimApi &api, uint32_t channel, uint64_t offset, const std::byte *data, uint64_t size) {
    constexpr uint64_t chunk_size = 64ull * 1024 * 1024;
    uint64_t copied = 0;
    while (copied < size) {
        const uint64_t remaining = size - copied;
        const uint32_t chunk = uint32_t(std::min(remaining, chunk_size));
        api.pci_mem_wr_bytes(dram_addr(channel, offset + copied), data + copied, chunk);
        copied += chunk;
    }
}

DramRegion alloc_dram_region_in_channel(DramCursor &cursor, uint32_t channel, uint64_t size, uint64_t alignment) {
    if (channel >= cursor.offset.size()) {
        throw std::runtime_error("DRAM allocation channel is outside the mesh");
    }
    uint64_t offset = align_u64(cursor.offset[channel], alignment);

    if (size > bh_dram_channel_usable_bytes) {
        throw std::runtime_error("requested simulator DRAM allocation is larger than one channel");
    }
    if (offset > bh_dram_channel_usable_bytes || size > bh_dram_channel_usable_bytes - offset) {
        const uint64_t available = offset < bh_dram_channel_usable_bytes ? bh_dram_channel_usable_bytes - offset : 0;

        throw std::runtime_error("simulator DRAM allocation of " + std::to_string(size >> 20) +
                                 " MiB does not fit in channel " + std::to_string(channel) + " (" +
                                 std::to_string(available >> 20) + " MiB free)");
    }

    DramRegion region;
    region.channel = channel;
    region.offset = offset;
    region.size = size;
    cursor.offset[channel] = offset + size;
    return region;
}

uint32_t shard_dram_channel(size_t shard) {
    return uint32_t(shard / TtMeshConfig::tiles_per_chip * bh_dram_channels) +
           default_tensix_shards[shard % TtMeshConfig::tiles_per_chip].dram_channel;
}

float bf16_to_fp32(uint16_t value) {
    return std::bit_cast<float>(uint32_t(value) << 16);
}

uint32_t proxy_denormals_as_zeros(uint32_t value) {
    if ((value & 0x7FFFFFFFu) < 0x800000u) {
        value &= 0x80000000u;
    }
    return value;
}

uint32_t sfpu_mul_bh(uint32_t a, uint32_t b) {
    a = proxy_denormals_as_zeros(a);
    b = proxy_denormals_as_zeros(b);
    uint32_t ret = std::bit_cast<uint32_t>(std::bit_cast<float>(a) * std::bit_cast<float>(b));
    if ((ret & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC00000u;
    }
    ret = proxy_denormals_as_zeros(ret);
    const uint32_t a_exp = (a >> 23) & 255u;
    const uint32_t b_exp = (b >> 23) & 255u;
    if (!(ret & 0x7FFFFFFFu) && !(a_exp && b_exp && ((a_exp + b_exp) >= 127u))) {
        ret = 0;
    }
    return ret;
}

uint32_t sfpu_add_bh(uint32_t a, uint32_t b) {
    a = proxy_denormals_as_zeros(a);
    b = proxy_denormals_as_zeros(b);
    const uint32_t ret = std::bit_cast<uint32_t>(std::bit_cast<float>(a) + std::bit_cast<float>(b));
    if ((ret & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC00000u;
    }
    return proxy_denormals_as_zeros(ret);
}

uint32_t sfpu_mad_bh(uint32_t a, uint32_t b, uint32_t c) {
    const uint32_t a_exp = (a >> 23) & 255u;
    const uint32_t b_exp = (b >> 23) & 255u;
    const uint32_t c_exp = (c >> 23) & 255u;
    const uint32_t product_sign = (a ^ b) & 0x80000000u;
    const uint32_t c_sign = c & 0x80000000u;
    const int32_t product_exp = int32_t(a_exp + b_exp) - 127;

    if ((a_exp == 255u) || (b_exp == 255u) || (c_exp == 255u) || (product_exp >= 255)) {
        const bool invalid_product = ((a & 0x7FFFFFFFu) > 0x7F800000u) || ((b & 0x7FFFFFFFu) > 0x7F800000u) ||
                                     ((a_exp == 255u) && !b_exp) || ((b_exp == 255u) && !a_exp);
        const bool product_inf = (a_exp == 255u) || (b_exp == 255u);
        if (invalid_product || ((c & 0x7FFFFFFFu) > 0x7F800000u) ||
            ((c_exp == 255u) && product_inf && (c_sign != product_sign))) {
            return 0x7FC00000u;
        }
        return (c_exp == 255u) ? c : (product_sign | 0x7F800000u);
    }

    uint32_t product_man = 0;
    if (!a_exp || !b_exp || (product_exp < 0)) {
        return c_exp ? c : c_sign & product_sign;
    } else {
        const uint64_t product = uint64_t((a & 0x7FFFFFu) | 0x800000u) * ((b & 0x7FFFFFu) | 0x800000u);
        product_man = uint32_t(product >> 20) | ((product & 0xFFFFFu) != 0);
    }

    uint32_t c_man = c_exp ? ((c & 0x7FFFFFu) | 0x800000u) << 3 : 0;
    int32_t aligned_exp = product_exp;
    if (product_exp < int32_t(c_exp)) {
        const uint32_t shift = c_exp - uint32_t(product_exp);
        const uint32_t original = product_man;
        product_man = (shift < 28u) ? (product_man >> shift) : 0;
        if (product_man) {
            product_man |= ((product_man << shift) != original);
        }
        aligned_exp = int32_t(c_exp);
    } else if (product_exp > int32_t(c_exp)) {
        const uint32_t shift = uint32_t(product_exp) - c_exp;
        const uint32_t original = c_man;
        c_man = (shift < 27u) ? (c_man >> shift) : 0;
        if (c_man) {
            c_man |= ((c_man << shift) != original);
        }
    }

    const int32_t sum =
        (product_sign ? -int32_t(product_man) : int32_t(product_man)) + (c_sign ? -int32_t(c_man) : int32_t(c_man));
    if (sum == 0) {
        return product_sign & c_sign;
    }

    const uint64_t result64 = std::bit_cast<uint64_t>(double(sum)) + ((uint64_t(aligned_exp) - 153u) << 52);
    const uint32_t ret = std::bit_cast<uint32_t>(float(std::bit_cast<double>(result64)));
    return (ret & 0x7F800000u) ? ret : (ret & 0x80000000u);
}

uint32_t sfpu_min_bits(uint32_t a, uint32_t b) {
    const int32_t aa = (a & 0x80000000u) ? int32_t(a ^ 0x7FFFFFFFu) : int32_t(a);
    const int32_t bb = (b & 0x80000000u) ? int32_t(b ^ 0x7FFFFFFFu) : int32_t(b);
    return aa <= bb ? a : b;
}

uint32_t sfpu_max_bits(uint32_t a, uint32_t b) {
    const int32_t aa = (a & 0x80000000u) ? int32_t(a ^ 0x7FFFFFFFu) : int32_t(a);
    const int32_t bb = (b & 0x80000000u) ? int32_t(b ^ 0x7FFFFFFFu) : int32_t(b);
    return aa >= bb ? a : b;
}

uint32_t sfpu_arecip_bits(uint32_t x) {
    static constexpr uint8_t lut[128] = {
        127, 125, 123, 121, 119, 117, 116, 114, 112, 110, 109, 107, 105, 104, 102, 100, 99, 97, 96, 94, 93, 91,
        90,  88,  87,  85,  84,  83,  81,  80,  79,  77,  76,  75,  74,  72,  71,  70,  69, 68, 66, 65, 64, 63,
        62,  61,  60,  59,  58,  57,  56,  55,  54,  53,  52,  51,  50,  49,  48,  47,  46, 45, 44, 43, 42, 41,
        40,  40,  39,  38,  37,  36,  35,  35,  34,  33,  32,  31,  31,  30,  29,  28,  28, 27, 26, 25, 25, 24,
        23,  23,  22,  21,  21,  20,  19,  19,  18,  17,  17,  16,  15,  15,  14,  14,  13, 12, 12, 11, 11, 10,
        9,   9,   8,   8,   7,   7,   6,   5,   5,   4,   4,   3,   3,   2,   2,   1,   1,  0,
    };

    const uint32_t sign = x & 0x80000000u;
    x &= 0x7FFFFFFFu;
    if (x < 0x800000u) {
        return sign | 0x7F800000u;
    }
    if (x < 0x7E800000u) {
        return sign | ((253u - (x >> 23)) << 23) | (uint32_t(lut[(x >> 16) & 0x7Fu]) << 16);
    }
    return sign;
}

float attention_exp_sfpu(float score, float maximum);

uint16_t device_swiglu_sfpu_bf16(float gate, float up) {
    uint32_t x = uint32_t(fp32_to_bf16(gate)) << 16;
    uint32_t y = uint32_t(fp32_to_bf16(up)) << 16;

    y = sfpu_min_bits(y, 0x40E00000u);
    y = sfpu_max_bits(y, 0xC0E00000u);
    y = sfpu_add_bh(0x3F800000u, y);

    x = sfpu_min_bits(x, 0x40E00000u);
    const uint32_t z = sfpu_mul_bh(x, 0x3FD9DB23u);
    const uint32_t e = std::bit_cast<uint32_t>(attention_exp_sfpu(std::bit_cast<float>(z | 0x80000000u), 0));
    const uint32_t denominator = sfpu_add_bh(0x3F800000u, e);
    uint32_t reciprocal = sfpu_arecip_bits(denominator);
    reciprocal = sfpu_mul_bh(reciprocal, sfpu_mad_bh(denominator ^ 0x80000000u, reciprocal, 0x40000000u));
    uint32_t sigmoid = (x & 0x80000000u) ? sfpu_mul_bh(e, reciprocal) : reciprocal;
    sigmoid = sfpu_mul_bh(x, sigmoid);
    sigmoid = sfpu_mul_bh(sigmoid, y);

    sigmoid = proxy_denormals_as_zeros(sigmoid);
    // SFPSTOCHRND FP32->BF16, nearest ties away; exceptional values are
    // normalized.
    const uint32_t exponent = (sigmoid >> 23) & 255u;
    if (!exponent) {
        return 0;
    }
    if (exponent == 255u) {
        return uint16_t((sigmoid >> 16) & 0xFF80u);
    }
    return uint16_t((sigmoid + 0x8000u) >> 16);
}

TtSimApi load_ttsim(const char *path) {
    TtSimApi api;
    api.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!api.handle) {
        throw std::runtime_error("cannot dlopen libttsim: " + std::string(dlerror()));
    }
    try {
        load_symbol(api, api.init, "libttsim_init");
        load_symbol(api, api.exit, "libttsim_exit");
        load_symbol(api, api.pci_config_rd32, "libttsim_pci_config_rd32");
        load_symbol(api, api.pci_mem_rd_bytes, "libttsim_pci_mem_rd_bytes");
        load_symbol(api, api.pci_mem_wr_bytes, "libttsim_pci_mem_wr_bytes");
        load_symbol(api, api.set_pci_dma_mem_callbacks, "libttsim_set_pci_dma_mem_callbacks");
        load_symbol(api, api.clock, "libttsim_clock");
        api.set_pci_dma_mem_callbacks(ttsim_dma_rd_bytes, ttsim_dma_wr_bytes);
        return api;
    } catch (...) {
        dlclose(api.handle);
        throw;
    }
}

// Disables outbound iATU regions this process enabled under legacy KMD;
// async-signal-safe.
void disable_iatu_regions(const SiliconDevice &device) {
    if (!device.resource1_uc.map) {
        return;
    }
    for (uint32_t i = 0; i < 16; ++i) {
        if (device.iatu_mask & (1u << i)) {
            *(volatile uint32_t *)(device.resource1_uc.map + 0x1004 + i * 0x200) = 0;
        }
    }
}

void release_iatu_and_exit(int signal) {
    constexpr char message[] = "tt-lab: stopped by a signal; released outbound iATU regions\n";
    if (const TtFirmwareRuntime *runtime = current_runtime; runtime && runtime->backend == TtFirmwareBackend::silicon) {
        for (size_t chip = 0; chip < runtime->chip_count; ++chip) {
            disable_iatu_regions(runtime->devices[chip]);
        }
    }
    [[maybe_unused]] const ssize_t written = write(STDERR_FILENO, message, sizeof(message) - 1);
    _exit(128 + signal);
}

void install_iatu_signal_handlers() {
    for (const int sig : {SIGINT, SIGTERM, SIGHUP, SIGPIPE, SIGABRT}) {
        struct sigaction previous{};
        if (sigaction(sig, nullptr, &previous) != 0) {
            throw std::runtime_error(std::string("cannot read a signal action: ") + std::strerror(errno));
        }
        if (previous.sa_handler == SIG_IGN) {
            continue;
        }
        struct sigaction action{};
        action.sa_handler = release_iatu_and_exit;
        sigfillset(&action.sa_mask);
        if (sigaction(sig, &action, nullptr) != 0) {
            throw std::runtime_error(std::string("cannot install a signal handler: ") + std::strerror(errno));
        }
    }
}

void cleanup_silicon_device(SiliconDevice &device) {
    if (device.resource1_uc.map) {
        disable_iatu_regions(device);
        device.iatu_mask = 0;
        uint8_t *const map = device.resource1_uc.map;
        device.resource1_uc.map = nullptr;
        std::atomic_signal_fence(std::memory_order_seq_cst);
        munmap(map, device.resource1_uc.size);
    }
    if (device.resource2_wc.map) {
        munmap(device.resource2_wc.map, device.resource2_wc.size);
        device.resource2_wc.map = nullptr;
    }
    if (device.resource0_uc.map) {
        munmap(device.resource0_uc.map, device.resource0_uc.size);
        device.resource0_uc.map = nullptr;
    }
    close_device_fd(device.fd);
    device.fd = -1;
    device.legacy_kmd = false;
}

void assign_silicon_mapping(SiliconDevice &device, const tenstorrent_mapping &mapping) {
    if (mapping.mapping_id == TENSTORRENT_MAPPING_RESOURCE0_UC) {
        device.resource0_uc.id = mapping.mapping_id;
        device.resource0_uc.base = mapping.mapping_base;
        device.resource0_uc.size = mapping.mapping_size;
    } else if (mapping.mapping_id == TENSTORRENT_MAPPING_RESOURCE1_UC) {
        device.resource1_uc.id = mapping.mapping_id;
        device.resource1_uc.base = mapping.mapping_base;
        device.resource1_uc.size = mapping.mapping_size;
    } else if (mapping.mapping_id == TENSTORRENT_MAPPING_RESOURCE2_WC) {
        device.resource2_wc.id = mapping.mapping_id;
        device.resource2_wc.base = mapping.mapping_base;
        device.resource2_wc.size = mapping.mapping_size;
    }
}

void mmap_silicon_mapping(SiliconDevice &device, SiliconMapping &mapping, const char *name) {
    if (mapping.id == TENSTORRENT_MAPPING_UNUSED) {
        throw std::runtime_error(std::string("missing KMD mapping ") + name);
    }
    void *p = mmap(nullptr, mapping.size, PROT_READ | PROT_WRITE, MAP_SHARED, device.fd, mapping.base);
    if (p == MAP_FAILED) {
        throw std::runtime_error("cannot mmap KMD mapping " + std::string(name) + ": " + std::strerror(errno));
    }
    mapping.map = (uint8_t *)p;
}

constexpr uint16_t kTtPowerActive =
    TT_POWER_FLAG_MAX_AI_CLK | TT_POWER_FLAG_MRISC_PHY_WAKEUP | TT_POWER_FLAG_TENSIX_ENABLE;

void set_silicon_power(int fd, uint16_t flags) {
    tenstorrent_power_state power_state{};

    power_state.argsz = sizeof(power_state);
    power_state.validity = TT_POWER_VALIDITY(4, 0);
    power_state.power_flags = flags;
    if (ioctl(fd, TENSTORRENT_IOCTL_SET_POWER_STATE, &power_state) != 0) {
        throw std::runtime_error("SET_POWER_STATE ioctl failed: " + std::string(std::strerror(errno)));
    }
}

bool silicon_smc_call(int fd, const uint32_t req[8], uint32_t resp[8]) {
    if (fd < 0) {
        return false;
    }
    tenstorrent_smc_msg msg{};
    msg.argsz = sizeof(msg);
    msg.flags = TENSTORRENT_SMC_MSG_POST;
    msg.queue_index = 0u;
    std::memcpy(msg.message, req, sizeof(msg.message));
    if (ioctl(fd, TENSTORRENT_IOCTL_SMC_MSG, &msg) != 0) {
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        msg.flags = TENSTORRENT_SMC_MSG_POLL;
        if (ioctl(fd, TENSTORRENT_IOCTL_SMC_MSG, &msg) == 0) {
            if (resp) {
                std::memcpy(resp, msg.message, sizeof(msg.message));
            }
            return true;
        }
        if (errno != EAGAIN) {
            return false;
        }
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(50)) {
            msg.flags = TENSTORRENT_SMC_MSG_ABANDON;
            (void)ioctl(fd, TENSTORRENT_IOCTL_SMC_MSG, &msg);
            return false;
        }
        usleep(50);
    }
}

// TT_SMC_MSG_SET_ASIC_HOST_FMAX (0x23): sets aiclk_arb_max_host_fmax ceiling (MHz) while preserving all
// thermal/TDP/TDC/board-power safety arbiters. Pass mhz == 0 to restore default (disable host_fmax arbiter).
bool set_silicon_host_fmax(int fd, uint32_t mhz) {
    uint32_t req[8]{};
    uint32_t resp[8]{};
    req[0] = 0x23u;
    req[1] = mhz;
    req[2] = (mhz == 0u) ? 1u : 0u;
    if (!silicon_smc_call(fd, req, resp)) {
        return false;
    }
    return (resp[0] & 0xFFu) == 0u;
}

// TT_SMC_MSG_GET_AICLK (0x34): reads live PLL0 AICLK rate directly from SMC (not the 10 Hz telemetry cache).
bool get_silicon_live_aiclk(int fd, uint32_t &mhz) {
    uint32_t req[8]{};
    uint32_t resp[8]{};
    req[0] = 0x34u;
    if (!silicon_smc_call(fd, req, resp) || (resp[0] & 0xFFu) != 0u) {
        return false;
    }
    mhz = resp[1];
    return true;
}

bool read_silicon_card_type(uint32_t id, std::string &raw) {
    const std::string path = "/sys/class/tenstorrent/tenstorrent!" + std::to_string(id) + "/tt_card_type";
    std::FILE *file = std::fopen(path.c_str(), "r");
    if (!file) {
        return false;
    }
    char buf[128]{};
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, file);
    std::fclose(file);
    raw.assign(buf, n);
    while (!raw.empty() && (raw.back() == '\n' || raw.back() == '\r' || raw.back() == ' ')) {
        raw.pop_back();
    }
    return !raw.empty();
}

void raise_silicon_power(int fd) {
    // Clear any stale host_fmax ceiling before raising power (safe no-op on older firmware).
    (void)set_silicon_host_fmax(fd, 0u);
    // Keep L2CPU_ENABLE = 0 permanently (unused; saves ~3 W/chip).
    set_silicon_power(fd, kTtPowerActive);
}

// The pids the KMD lists as holding device `id`, for errors about its other
// clients.
std::string device_holders(uint32_t id) {
    std::FILE *file = std::fopen(("/proc/driver/tenstorrent/" + std::to_string(id) + "/pids").c_str(), "r");
    if (!file) {
        return "unknown holders";
    }
    std::string pids;
    for (int pid = 0; std::fscanf(file, "%d", &pid) == 1;) {
        if (pid != getpid()) {
            pids += (pids.empty() ? "pid " : ", pid ") + std::to_string(pid);
        }
    }
    std::fclose(file);
    return pids.empty() ? "no other holders" : "held by " + pids;
}

bool use_legacy_kmd() {
    const char *legacy = std::getenv("TT_LAB_LEGACY_KMD");
    return legacy && std::strcmp(legacy, "1") == 0;
}

void require_no_other_holders(uint32_t id) {
    const std::string path = "/proc/driver/tenstorrent/" + std::to_string(id) + "/pids";
    std::FILE *file = std::fopen(path.c_str(), "r");
    if (!file) {
        throw std::runtime_error("cannot check legacy KMD clients: " + path);
    }
    int pid = 0;
    bool busy = false;
    while (std::fscanf(file, "%d", &pid) == 1) {
        busy |= pid != getpid();
    }
    const bool failed = std::ferror(file) || !std::feof(file);
    std::fclose(file);
    if (failed || busy) {
        throw std::runtime_error("device " + std::to_string(id) + ": TT_LAB_LEGACY_KMD=1 requires no other holders (" +
                                 device_holders(id) + ")");
    }
}

bool require_driver_version(int fd, const std::string &device_path) {
    tenstorrent_get_driver_info info{};
    info.in.output_size_bytes = sizeof(info.out);
    if (ioctl(fd, TENSTORRENT_IOCTL_GET_DRIVER_INFO, &info) != 0) {
        throw std::runtime_error("GET_DRIVER_INFO ioctl failed: " + std::string(std::strerror(errno)));
    }
    const auto &out = info.out;
    if (std::make_tuple(out.driver_version_major, out.driver_version_minor, out.driver_version_patch) <
        std::make_tuple(2, 11, 0)) {
        if (use_legacy_kmd()) {
            std::fprintf(stderr,
                         "%s: KMD %u.%u.%u < 2.11.0; using TT_LAB_LEGACY_KMD=1 "
                         "cooperative ownership\n",
                         device_path.c_str(), out.driver_version_major, out.driver_version_minor,
                         out.driver_version_patch);
            return true;
        }
        throw std::runtime_error(device_path + ": KMD " + std::to_string(out.driver_version_major) + "." +
                                 std::to_string(out.driver_version_minor) + "." +
                                 std::to_string(out.driver_version_patch) +
                                 " is older than 2.11.0, which tt-lab requires "
                                 "(set TT_LAB_LEGACY_KMD=1 on an idle "
                                 "host)");
    }
    return false;
}

// Takes KMD lock `index` without waiting; `what` names the client that holds it
// otherwise.
void acquire_device_lock(int fd, uint32_t id, uint8_t index, const char *what) {
    tenstorrent_lock_ctl lock{};
    lock.in.output_size_bytes = sizeof(lock.out);
    lock.in.flags = TENSTORRENT_LOCK_CTL_ACQUIRE;
    lock.in.index = index;
    if (ioctl(fd, TENSTORRENT_IOCTL_LOCK_CTL, &lock) != 0) {
        throw std::runtime_error("LOCK_CTL ioctl failed: " + std::string(std::strerror(errno)));
    }
    if (!lock.out.value) {
        throw std::runtime_error(std::string(what) + " holds device " + std::to_string(id) + " (" + device_holders(id) +
                                 ")");
    }
}

bool allocate_window(int fd, uint64_t bytes, uint32_t &id) {
    tenstorrent_allocate_tlb tlb{};
    tlb.in.size = bytes;
    if (ioctl(fd, TENSTORRENT_IOCTL_ALLOCATE_TLB, &tlb) != 0) {
        if (errno == ENOMEM) {
            return false;
        }
        throw std::runtime_error("ALLOCATE_TLB ioctl failed: " + std::string(std::strerror(errno)));
    }
    id = tlb.out.id;
    return true;
}

void free_window(int fd, uint32_t id) {
    tenstorrent_free_tlb tlb{};
    tlb.in.id = id;
    if (ioctl(fd, TENSTORRENT_IOCTL_FREE_TLB, &tlb) != 0) {
        throw std::runtime_error("FREE_TLB ioctl failed: " + std::string(std::strerror(errno)));
    }
}

// Allocates bar0_windows consecutive 2 MB ids, so that peers reach them through
// one BAR mapping, and returns the first. The KMD hands out the lowest free id,
// so ids are taken until the held set contains a long enough run; the rest are
// freed. Returns false, holding nothing, when the free ids have no such run.
bool allocate_consecutive_windows(int fd, uint32_t &base) {
    std::vector<uint32_t> held;
    bool found = false;
    for (uint32_t id = 0; !found && allocate_window(fd, bar0_tlb_window_bytes, id);) {
        held.insert(std::upper_bound(held.begin(), held.end(), id), id);
        for (size_t i = 0; !found && i + bar0_windows <= held.size(); ++i) {
            found = held[i + bar0_windows - 1] - held[i] == bar0_windows - 1;
            base = held[i];
        }
    }
    for (const uint32_t id : held) {
        if (!found || id < base || id >= base + bar0_windows) {
            free_window(fd, id);
        }
    }
    return found;
}

// Takes KMD lock 63, which tt-lab processes hold while they use a device, and
// UMD's CHIP_IN_USE lock 20, which a started tt-metal client holds; then
// allocates the windows tt-lab programs from the KMD. Other clients (telemetry,
// fabric managers) keep theirs; they hold windows for seconds at a time, so a
// fragmented pool is retried for a while.
void reserve_device(SiliconDevice &device, uint32_t id) {
    acquire_device_lock(device.fd, id, 63, "another tt-lab process");
    acquire_device_lock(device.fd, id, 20, "a started UMD client (tt-metal)");
    if (device.legacy_kmd) {
        require_no_other_holders(id);
    }
    for (size_t c = 0; c < bh_dram_channels; ++c) {
        uint32_t window = 0;
        if (!allocate_window(device.fd, bh_dram_channel_window_bytes, window)) {
            throw std::runtime_error("device " + std::to_string(id) + " has no free 4 GB window for DRAM channel " +
                                     std::to_string(c) + " (" + device_holders(id) + ")");
        }
        device.dram_window[c] = window - bar4_first_tlb;
    }
    for (uint32_t attempt = 0; !allocate_consecutive_windows(device.fd, device.window_base); ++attempt) {
        if (attempt == 60) {
            throw std::runtime_error("device " + std::to_string(id) + " has no " + std::to_string(bar0_windows) +
                                     " consecutive free 2 MB windows (" + device_holders(id) + ")");
        }
        usleep(500000);
    }
}

SiliconDevice open_silicon_device(uint32_t id) {
    const std::string device_path = "/dev/tenstorrent/" + std::to_string(id);
    SiliconDevice device;
    device.device_id = id;
    // Shared, since telemetry and fabric managers hold the device for seconds at
    // a time; KMD locks keep out the clients that would program its cores.
    device.fd = open(device_path.c_str(), O_RDWR | O_CLOEXEC | O_APPEND | O_NONBLOCK);
    if (device.fd < 0) {
        if (errno == EAGAIN || errno == EBUSY) {
            throw std::runtime_error(device_path + " is held exclusively by another process (" + device_holders(id) +
                                     ")");
        }
        throw std::runtime_error("cannot open " + device_path + ": " + std::strerror(errno));
    }
    try {
        device.legacy_kmd = require_driver_version(device.fd, device_path);
        reserve_device(device, id);
        tenstorrent_get_device_info device_info{};
        device_info.in.output_size_bytes = sizeof(device_info.out);
        if (ioctl(device.fd, TENSTORRENT_IOCTL_GET_DEVICE_INFO, &device_info) != 0) {
            const int saved_errno = errno;
            throw std::runtime_error("GET_DEVICE_INFO ioctl failed: " + std::string(std::strerror(saved_errno)));
        }
        if (device_info.out.vendor_id != 0x1e52) {
            throw std::runtime_error("unsupported PCI vendor id");
        }
        if (device_info.out.device_id != 0xb140) {
            throw std::runtime_error("unsupported PCI device id; only Blackhole is supported by --device");
        }

        raise_silicon_power(device.fd);

        constexpr uint32_t mapping_count = 8;
        alignas(tenstorrent_mapping) unsigned char
            mapping_storage[sizeof(tenstorrent_query_mappings_in) + mapping_count * sizeof(tenstorrent_mapping)] = {};
        tenstorrent_query_mappings *query = (tenstorrent_query_mappings *)mapping_storage;
        tenstorrent_mapping *mappings =
            (tenstorrent_mapping *)(mapping_storage + sizeof(tenstorrent_query_mappings_in));
        query->in.output_mapping_count = mapping_count;
        if (ioctl(device.fd, TENSTORRENT_IOCTL_QUERY_MAPPINGS, query) != 0) {
            const int saved_errno = errno;
            throw std::runtime_error("QUERY_MAPPINGS ioctl failed: " + std::string(std::strerror(saved_errno)));
        }

        for (uint32_t i = 0; i < mapping_count; ++i) {
            const tenstorrent_mapping &mapping = mappings[i];
            if (mapping.mapping_id == TENSTORRENT_MAPPING_UNUSED) {
                continue;
            }
            assign_silicon_mapping(device, mapping);
        }

        mmap_silicon_mapping(device, device.resource0_uc, "resource0_uc");
        mmap_silicon_mapping(device, device.resource2_wc, "resource2_wc");
        // tt-lab writes TLB configs directly, which unlike CONFIGURE_TLB leaves a
        // previous owner's strided multicast pattern in place.
        for (uint32_t w = 0; w < bar0_windows && device.window_base + w < strided_tlbs; ++w) {
            *(volatile uint32_t *)(device.resource0_uc.map + strided_cfg_base + (device.window_base + w) * 4u) = 0;
        }
        return device;
    } catch (...) {
        cleanup_silicon_device(device);
        throw;
    }
}

void arm_shard0_reset_on_close() {
    tenstorrent_set_noc_cleanup cleanup = {};

    SiliconDevice *device = silicon_device();
    if (!device) {
        return;
    }
    cleanup.argsz = sizeof(cleanup);
    cleanup.enabled = 1;
    cleanup.addr = soft_reset_addr;
    cleanup.data = all_riscv_reset_bits;
    for (size_t chip = 0; chip < current_runtime->chip_count; ++chip) {
        const uint32_t coord = worker_coord(chip, 0);
        cleanup.x = uint8_t(coord & 63u);
        cleanup.y = uint8_t(coord >> 6);
        if (ioctl(current_runtime->devices[chip].fd, TENSTORRENT_IOCTL_SET_NOC_CLEANUP, &cleanup) < 0) {
            std::fprintf(stderr, "warning: could not arm shard 0 reset on close for chip %zu: %s\n", chip,
                         std::strerror(errno));
        }
    }
}

TtSimApi make_silicon_api() {
    TtSimApi api;
    api.pci_mem_rd_bytes = silicon_pci_mem_rd_bytes;
    api.pci_mem_wr_bytes = silicon_pci_mem_wr_bytes;
    api.clock = silicon_clock;
    return api;
}

void stop_brisc_firmware(TtSimApi &api, TtMeshConfig mesh);

void close_tt_firmware_runtime(TtFirmwareRuntime &runtime) {
    if (runtime.backend == TtFirmwareBackend::sim) {
        if (runtime.sim_initialized) {
            runtime.api.exit();
            runtime.sim_initialized = false;
        }
        if (runtime.api.handle) {
            dlclose(runtime.api.handle);
            runtime.api.handle = nullptr;
        }
    } else {
        for (SiliconDevice &device : runtime.devices) {
            cleanup_silicon_device(device);
        }
    }
    runtime.chip_count = 0;
    runtime.worker_columns.fill(1u);
    runtime.peer_bars = {};
    if (current_runtime == &runtime) {
        current_runtime = nullptr;
    }
}

std::vector<uint32_t> silicon_device_ids() {
    DIR *directory = opendir("/dev/tenstorrent");
    if (!directory) {
        throw std::runtime_error("cannot enumerate /dev/tenstorrent: " + std::string(std::strerror(errno)));
    }
    std::vector<uint32_t> ids;
    try {
        for (;;) {
            errno = 0;
            const dirent *entry = readdir(directory);
            if (!entry) {
                if (errno) {
                    throw std::runtime_error("cannot read /dev/tenstorrent: " + std::string(std::strerror(errno)));
                }
                break;
            }
            const char *end = entry->d_name + std::strlen(entry->d_name);
            uint32_t id;
            const auto result = std::from_chars(entry->d_name, end, id);
            if (result.ec == std::errc{} && result.ptr == end) {
                ids.push_back(id);
            }
        }
    } catch (...) {
        closedir(directory);
        throw;
    }
    closedir(directory);
    std::sort(ids.begin(), ids.end());
    return ids;
}

// TT_LAB_DEVICES=ID,ID,... opens only those devices, in that order, as chips 0
// onward: on a Galaxy, the chips a run may use, avoiding dead ones.
std::vector<uint32_t> select_device_ids(const std::vector<uint32_t> &present) {
    const char *list = std::getenv("TT_LAB_DEVICES");
    if (!list) {
        return present;
    }
    std::vector<uint32_t> ids;
    const char *end = list + std::strlen(list);
    for (const char *at = list; at < end;) {
        uint32_t id;
        const auto result = std::from_chars(at, end, id);
        if (result.ec != std::errc{} || (result.ptr != end && *result.ptr != ',')) {
            throw std::runtime_error(std::string("TT_LAB_DEVICES must be device ids separated by commas: ") + list);
        }
        if (std::find(present.begin(), present.end(), id) == present.end() ||
            std::find(ids.begin(), ids.end(), id) != ids.end()) {
            throw std::runtime_error("TT_LAB_DEVICES names a missing or repeated device " + std::to_string(id));
        }
        ids.push_back(id);
        at = result.ptr + 1;
    }
    return ids;
}

void discover_sim_chips(TtFirmwareRuntime &runtime, size_t required) {
    const auto config = runtime.api.pci_config_rd32;
    for (uint32_t bdf = 0; bdf < 0x10000u && runtime.chip_count < required; bdf += 8) {
        if (config(bdf, 0) != 0xb1401e52u) {
            continue;
        }
        const auto bar = [&](uint32_t offset) {
            return (uint64_t(config(bdf, offset + 4)) << 32) | (config(bdf, offset) & ~0xFu);
        };
        runtime.bars[runtime.chip_count++] = {bar(0x10), bar(0x20)};
    }
    if (runtime.chip_count != required) {
        throw std::runtime_error("simulator exposes " + std::to_string(runtime.chip_count) + " Blackhole chips, need " +
                                 std::to_string(required));
    }
}

void require_direct_dma_range(uint64_t address, uint64_t bytes) {
    // BH's low PCIe NoC window passes the DMA address directly to the host IOMMU.
    constexpr uint64_t limit = 1ull << 58;
    if (!bytes || address >= limit || bytes > limit - address) {
        throw std::runtime_error("DMA mapping exceeds the Blackhole direct PCIe window");
    }
}

uint64_t map_dma_iatu(SiliconDevice &device, size_t chip, uint32_t region, uint64_t address, uint64_t bytes) {
    const uint64_t base = region * peer_bar_bytes;
    if (!bytes || base + bytes > (1ull << 32) || (device.iatu_mask & (1u << region))) {
        throw std::runtime_error("invalid outbound DMA window");
    }
    if (!device.resource1_uc.map) {
        install_iatu_signal_handlers();
        mmap_silicon_mapping(device, device.resource1_uc, "resource1_uc");
        std::string enabled;
        for (uint32_t i = 0; i < 16; ++i) {
            volatile uint32_t *control = (volatile uint32_t *)(device.resource1_uc.map + 0x1004 + i * 0x200);
            if (*control & (1u << 31)) {
                enabled += (enabled.empty() ? "" : ", ") + std::to_string(i);
                *control = 0;
            }
        }
        if (!enabled.empty()) {
            std::fprintf(stderr,
                         "chip %zu: disabled outbound iATU regions %s that a killed "
                         "run left enabled\n",
                         chip, enabled.c_str());
        }
    }
    volatile uint32_t *regs = (volatile uint32_t *)(device.resource1_uc.map + 0x1000 + region * 0x200);
    regs[0] = 0;
    regs[2] = uint32_t(base);
    regs[3] = 0;
    regs[4] = uint32_t(base + bytes - 1);
    regs[5] = uint32_t(address);
    regs[6] = uint32_t(address >> 32);
    regs[7] = 0;
    regs[8] = 0;
    device.iatu_mask |= 1u << region;
    std::atomic_signal_fence(std::memory_order_seq_cst);
    regs[1] = 1u << 31;
    if (!(regs[1] & (1u << 31))) {
        throw std::runtime_error("could not enable DMA iATU region");
    }
    return (1ull << 60) | base;
}

void map_peer_bars(TtFirmwareRuntime &runtime) {
    for (size_t src = 0; src < runtime.chip_count; ++src) {
        for (size_t dst = 0; dst < runtime.chip_count; ++dst) {
            if (src == dst) {
                continue;
            }
            uint64_t address = runtime.bars[dst].bar0;
            if (runtime.backend == TtFirmwareBackend::silicon) {
                tenstorrent_map_peer_bar peer{};
                peer.in.peer_fd = uint32_t(runtime.devices[dst].fd);
                peer.in.peer_bar_index = 0;
                peer.in.peer_bar_offset = uint32_t(runtime.devices[dst].window_base * bar0_tlb_window_bytes);
                peer.in.peer_bar_length = uint32_t(peer_bar_bytes);
                if (ioctl(runtime.devices[src].fd, TENSTORRENT_IOCTL_MAP_PEER_BAR, &peer) < 0) {
                    throw std::runtime_error("MAP_PEER_BAR " + std::to_string(src) + " -> " + std::to_string(dst) +
                                             " failed: " + std::strerror(errno));
                }
                // KMD owns this mapping until the source device fd is closed.
                address = peer.out.dma_address;
                if (address >= (1ull << 58) && runtime.devices[src].legacy_kmd) {
                    runtime.peer_bars[src][dst] =
                        map_dma_iatu(runtime.devices[src], src, uint32_t(dst), address, peer_bar_bytes);
                    continue;
                }
            }
            require_direct_dma_range(address, peer_bar_bytes);
            runtime.peer_bars[src][dst] = address;
        }
    }
}

// Turns AXI subordinate access back on (NIU_CFG_0 bit 15, on after a reset) at
// every DRAM endpoint's NIU on both NoCs where it is off. tt-metal's DRAM core
// firmware (bundle 19.12.0 and later) switches the NIUs outside its DRAM views
// to stream mode at every boot and leaves them so; tt-lab's NoC DRAM reads and
// writes then land in DRAM core L1. A reset would also reset the chips' other
// clients. Safe only while no tt-metal client runs on the chip, which lock 20
// ensures.
void enable_dram_endpoints(TtSimApi &api, size_t chips) {
    constexpr uint32_t niu_cfg_0 = 0xFFB20100u, axi_subordinate_enable = 1u << 15;
    uint32_t enabled = 0;
    for (size_t chip = 0; chip < chips; ++chip) {
        for (uint32_t c = 0; c < bh_dram_channels; ++c) {
            for (uint32_t endpoint = 0; endpoint < 3u; ++endpoint) {
                const uint32_t coord = (17u + c / 4u) | ((12u + 3u * (c % 4u) + endpoint) << 6);
                configure_bar0_window(api, chip, scratch_window, coord, tile_reg_window_base);
                for (uint32_t noc = 0; noc < 2u; ++noc) {
                    const uint64_t addr = chip_bars(chip).bar0 + scratch_window * bar0_tlb_window_bytes +
                                          (niu_cfg_0 + noc * 0x10000u - tile_reg_window_base);
                    const uint32_t cfg = read_u32(api, addr);
                    if (cfg & axi_subordinate_enable) {
                        continue;
                    }
                    write_u32(api, addr, cfg | axi_subordinate_enable);
                    if (!(read_u32(api, addr) & axi_subordinate_enable)) {
                        throw std::runtime_error("chip " + std::to_string(chip) + " DRAM channel " + std::to_string(c) +
                                                 " endpoint " + std::to_string(endpoint) + " NoC " +
                                                 std::to_string(noc) +
                                                 ": NIU_CFG_0 does not keep AXI subordinate access on");
                    }
                    ++enabled;
                }
            }
        }
    }
    if (enabled) {
        std::fprintf(stderr,
                     "tt-lab: turned AXI subordinate access back on at %u DRAM "
                     "endpoint NIUs\n",
                     enabled);
    }
}

void open_tt_firmware_runtime(TtFirmwareRuntime &runtime, TtFirmwareBackend backend, const char *sim_path,
                              TtMeshConfig mesh) {
    runtime.backend = backend;
    try {
        if (backend == TtFirmwareBackend::sim) {
            if (!sim_path) {
                throw std::runtime_error("--sim requires a libttsim path");
            }
            runtime.api = load_ttsim(sim_path);
            runtime.api.init();
            runtime.sim_initialized = true;
            discover_sim_chips(runtime, mesh.chip_count());
        } else {
            const auto ids = select_device_ids(silicon_device_ids());
            if (std::getenv("TT_LAB_DEVICES") && ids.size() != mesh.chip_count()) {
                throw std::runtime_error("TT_LAB_DEVICES names " + std::to_string(ids.size()) +
                                         " devices; this mesh has " + std::to_string(mesh.chip_count()) + " chips");
            }
            if (ids.size() < mesh.chip_count()) {
                throw std::runtime_error("found " + std::to_string(ids.size()) + " TT devices, need " +
                                         std::to_string(mesh.chip_count()));
            }
            for (size_t chip = 0; chip < mesh.chip_count(); ++chip) {
                runtime.devices[chip] = open_silicon_device(ids[chip]);
                // Synthetic host addresses, matching libttsim's per-device 64-GiB
                // stride.
                const uint64_t base = uint64_t(chip) << 36;
                runtime.bars[chip] = {base + bar0_base, base + bar4_base};
                ++runtime.chip_count;
            }
            runtime.api = make_silicon_api();
        }
        current_runtime = &runtime;
        if (backend == TtFirmwareBackend::silicon) {
            enable_dram_endpoints(runtime.api, mesh.chip_count());
        }
        configure_tile_windows(runtime.api, mesh);
        configure_worker_placement(runtime.api, mesh);
        configure_dram_windows(runtime.api, mesh);
        map_peer_bars(runtime);
    } catch (...) {
        close_tt_firmware_runtime(runtime);
        throw;
    }
}

void abort_tt_firmware_runtime(TtFirmwareRuntime &runtime, TtMeshConfig mesh) {
    stop_brisc_firmware(runtime.api, mesh);
    close_tt_firmware_runtime(runtime);
}

uint16_t pack_dst_bf16_proxy(uint32_t dst_internal) {
    uint32_t value = dst_decode_fp32_proxy(dst_internal);
    if ((value & 0x7FFFFFFFu) > 0x7F800000u) {
        value = (value & 0x80000000u) | 0x7F800000u;
    }
    value = (value + 0x8000u) >> 16;
    if ((value & 0x7FFFu) < 0x80u) {
        value = 0;
    }
    return uint16_t(value);
}

uint32_t pack_l1_acc_fp32_proxy(uint32_t l1_value, uint32_t packed_value) {
    l1_value = proxy_denormals_as_zeros(l1_value);
    packed_value = proxy_denormals_as_zeros(packed_value);

    uint32_t result = std::bit_cast<uint32_t>(std::bit_cast<float>(l1_value) + std::bit_cast<float>(packed_value));
    if ((result & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC00000u;
    }
    return proxy_denormals_as_zeros(result);
}

uint16_t pack_l1_acc_bf16_proxy(uint16_t l1_value, uint16_t packed_value) {
    if (((l1_value == 0x7F80u) && (packed_value == 0xFF80u)) || ((l1_value == 0xFF80u) && (packed_value == 0x7F80u))) {
        return 0x7FC0u;
    }
    if ((l1_value & 0x7FFFu) < 0x80u) {
        l1_value = uint16_t(l1_value & 0x8000u);
    }
    if ((packed_value & 0x7FFFu) < 0x80u) {
        packed_value = uint16_t(packed_value & 0x8000u);
    }

    double l1_float = double(bf16_to_fp32(l1_value));
    if ((l1_value & 0x7FFFu) > 0x7F80u) {
        l1_float = std::bit_cast<double>((uint64_t(l1_value & 0x8000u) << 48) | ((0x7FFull << 52) - 1));
    }

    double packed_float = double(bf16_to_fp32(packed_value));
    if ((packed_value & 0x7FFFu) > 0x7F80u) {
        packed_float =
            std::bit_cast<double>((uint64_t(packed_value & 0x8000u) << 48) | (uint64_t(255 - 127 + 1023) << 52) |
                                  (uint64_t(packed_value & 0x7Fu) << (52 - 7)));
    }

    const uint64_t result64 = std::bit_cast<uint64_t>(l1_float + packed_float);
    const uint16_t sign = uint16_t(result64 >> 48) & 0x8000u;
    const int32_t exponent = int32_t((result64 >> 52) & 0x7FFu) - 1023 + 127;
    const uint64_t mantissa = result64 & ((1ull << 52) - 1);
    if (exponent <= 0) {
        return sign;
    }
    if (exponent >= 255) {
        return uint16_t(sign | 0x7F80u);
    }
    return uint16_t(sign | uint16_t((uint32_t(exponent) << 7) +
                                    ((mantissa + (1ull << (51 - 7)) - 1 + ((mantissa >> (52 - 7)) & 1)) >> (52 - 7))));
}

uint32_t src_from_bf16_proxy(uint16_t value) {
    return uint32_t(value) << 3;
}

uint32_t rv32f_fma_bits(uint32_t a, uint32_t b, uint32_t c) {
    return sfpu_mad_bh(a, b, c);
}

float rv32f_fma_value(float a, float b, float c) {
    const uint32_t result =
        rv32f_fma_bits(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b), std::bit_cast<uint32_t>(c));
    return std::bit_cast<float>(result);
}

float sfpu_add_value(float a, float b) {
    return std::bit_cast<float>(sfpu_add_bh(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b)));
}

float sfpu_mul_value(float a, float b) {
    return std::bit_cast<float>(sfpu_mul_bh(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b)));
}

float sfpu_mad_value(float a, float b, float c) {
    return std::bit_cast<float>(
        sfpu_mad_bh(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b), std::bit_cast<uint32_t>(c)));
}

float rv32f_add_value(float a, float b) {
    return rv32f_fma_value(a, 1.0f, b);
}

float rv32f_mul_value(float a, float b) {
    const uint32_t zero = (std::bit_cast<uint32_t>(a) ^ std::bit_cast<uint32_t>(b)) & 0x80000000u;
    const uint32_t result = rv32f_fma_bits(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b), zero);
    return std::bit_cast<float>(result);
}

float rv32f_rsqrt_approx_value(float x) {
    float y = std::bit_cast<float>(0x5F3759DFu - (std::bit_cast<uint32_t>(x) >> 1u));

    for (size_t i = 0; i < 3; ++i) {
        const float half_x = rv32f_mul_value(-0.5f, x);
        const float yy = rv32f_mul_value(y, y);
        const float correction = rv32f_fma_value(half_x, yy, 1.5f);

        y = rv32f_mul_value(y, correction);
    }
    return y;
}

float proxy_rms_partial(const float *input, size_t first_index, size_t count) {
    std::array<float, 32> first = {};
    std::array<float, 32> second = {};
    std::array<float, 32> lanes = {};

    for (size_t base = first_index; base < first_index + count; base += TT_RMS_PARTIALS) {
        for (size_t row = 0; row < 4; ++row) {
            for (size_t column = 0; column < 8; ++column) {
                const size_t lane = row * 8 + column;
                const size_t i = base + row * 16 + column * 2;
                const float low = i < first_index + count ? input[i] : 0.0f;
                const float high = i + 1 < first_index + count ? input[i + 1] : 0.0f;

                first[lane] = sfpu_mad_value(low, low, first[lane]);
                second[lane] = sfpu_mad_value(high, high, second[lane]);
            }
        }
    }
    for (size_t lane = 0; lane < 32; ++lane) {
        lanes[lane] = sfpu_add_value(second[lane], first[lane]);
    }
    for (size_t column = 0; column < 8; ++column) {
        float total = lanes[column];

        for (size_t row = 1; row < 4; ++row) {
            total = sfpu_add_value(lanes[row * 8 + column], total);
        }
        for (size_t row = 0; row < 4; ++row) {
            lanes[row * 8 + column] = total;
        }
    }
    for (size_t shift : {size_t(1), size_t(2), size_t(4)}) {
        std::array<float, 32> rotated = lanes;

        for (size_t lane = 0; lane < 32; ++lane) {
            const size_t base = lane & ~size_t(7);

            rotated[lane] = lanes[base + ((lane - shift) & 7)];
        }
        for (size_t lane = 0; lane < 32; ++lane) {
            lanes[lane] = sfpu_add_value(rotated[lane], lanes[lane]);
        }
    }
    return lanes[0];
}

void proxy_rms_norm_bf16(const float *input, const float *weights, float *output, size_t shards) {
    float sum = 0.0f;
    for (size_t shard = 0; shard < shards; ++shard) {
        const size_t first = tt_residual_block_bound(uint32_t(shard), uint32_t(shards)) * TT_MVMUL_TILE_DIM;
        const size_t end = tt_residual_block_bound(uint32_t(shard + 1), uint32_t(shards)) * TT_MVMUL_TILE_DIM;
        sum = rv32f_add_value(sum, proxy_rms_partial(input, first, end - first));
    }
    const float variance = rv32f_fma_value(sum, 1.0f / float(TT_GPT_OSS_DIM), 1.0e-5f);
    const float scale = rv32f_rsqrt_approx_value(variance);

    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        const float value = sfpu_mul_value(input[i], scale);
        const float scaled = sfpu_mul_value(value, weights[i]);
        const uint32_t encoded = dst_encode_fp32_proxy(std::bit_cast<uint32_t>(scaled));

        output[i] = bf16_to_fp32(pack_dst_bf16_proxy(encoded));
    }
}

void start_brisc_firmware(TtSimApi &api, TtMeshConfig mesh) {
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        write_u32(api, tile_l1_addr(shard, TT_L1_SENTINEL_ADDR), 0);
        write_u32(api, tile_l1_addr(shard, TT_L1_GO_ADDR), 0);
        write_u32(api, tile_reg_addr(shard, soft_reset_addr), all_riscv_reset_bits);
        // tt-strata Q-L U1-5: land the reset before the image overwrites code a BRISC left running may be executing.
        (void)read_u32(api, tile_reg_addr(shard, soft_reset_addr));
        const uint32_t counters[TT_MAX_SHARDS] = {};
        api.pci_mem_wr_bytes(tile_l1_addr(shard, TT_L1_ALLGATHER_ARRIVE_ADDR), counters, sizeof(counters));
        api.pci_mem_wr_bytes(tile_l1_addr(shard, TT_L1_ALLGATHER_TARGET_ADDR), counters, sizeof(counters));
        write_brisc_image(api, tile_l1_addr(shard, 0), brisc_program, uint32_t(sizeof(brisc_program)));
    }
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        write_u32(api, tile_reg_addr(shard, soft_reset_addr), all_riscv_reset_bits & ~brisc_soft_reset_bit);
    }
}

void stop_brisc_firmware(TtSimApi &api, TtMeshConfig mesh) {
    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        write_u32(api, tile_reg_addr(shard, soft_reset_addr), all_riscv_reset_bits);
    }
}

void issue_brisc_command(TtSimApi &api, TtMeshConfig mesh, size_t max_iterations, double max_wall_seconds = 0.0) {
    const auto begin = std::chrono::steady_clock::now();

    write_u32(api, tile_l1_addr(0, TT_L1_SENTINEL_ADDR), 0);
    for (size_t shard = mesh.shard_count; shard-- > 0;) {
        write_u32(api, tile_l1_addr(shard, TT_L1_GO_ADDR), 1);
    }

    for (size_t i = 0; i < max_iterations; ++i) {
        api.clock(100);
        const uint32_t result = read_u32(api, tile_l1_addr(0, TT_L1_SENTINEL_ADDR));
        if (result == TT_SENTINEL_DONE) {
            return;
        }
        if ((result & 0xFFF00000u) == 0xBAD00000u) {
            break;
        }
        if (max_wall_seconds > 0.0) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(now - begin).count();

            if (elapsed > max_wall_seconds) {
                break;
            }
        }
    }

    for (size_t shard = 0; shard < mesh.shard_count; ++shard) {
        const uint32_t result = read_u32(api, tile_l1_addr(shard, TT_L1_SENTINEL_ADDR));
        std::fprintf(stderr, "BRISC shard %zu: sentinel 0x%08x, waypoint 0x%08x, GO %u\n", shard, result,
                     read_u32(api, tile_l1_addr(shard, TT_L1_WAYPOINT_ADDR)),
                     read_u32(api, tile_l1_addr(shard, TT_L1_GO_ADDR)));
        for (size_t peer = 0; peer < mesh.local_shard_count(); ++peer) {
            const uint32_t offset = uint32_t(peer * sizeof(uint32_t));

            std::fprintf(stderr, "  sender %zu: arrivals %u, target %u\n", peer,
                         read_u32(api, tile_l1_addr(shard, TT_L1_ALLGATHER_ARRIVE_ADDR + offset)),
                         read_u32(api, tile_l1_addr(shard, TT_L1_ALLGATHER_TARGET_ADDR + offset)));
        }
    }
    throw std::runtime_error("BRISC command did not finish");
}

void proxy_tensix_matvec_block_bf16_dst(const uint8_t *tiles, const uint32_t *b_value_rows, size_t k_tiles,
                                        uint32_t *dst_internal) {
    uint32_t chains[2][TT_MVMUL_TILE_DIM] = {};

    if (k_tiles % 4) {
        throw std::runtime_error("incomplete BF16 unpack group");
    }
    tt_matvec_bf16(tiles, b_value_rows, k_tiles, chains);
    for (size_t row = 0; row < TT_MVMUL_TILE_DIM; ++row) {
        dst_internal[row] = dst_encode_fp32_proxy(
            sfpu_add_bh(dst_decode_fp32_proxy(chains[0][row]), dst_decode_fp32_proxy(chains[1][row])));
    }
}

void proxy_tensix_matvec_block_bf16_f32(const uint8_t *tiles, const uint32_t *b_value_rows, size_t k_tiles,
                                        uint32_t *output) {
    uint32_t dst_internal[TT_MVMUL_TILE_DIM] = {};

    proxy_tensix_matvec_block_bf16_dst(tiles, b_value_rows, k_tiles, dst_internal);
    for (size_t row = 0; row < TT_MVMUL_TILE_DIM; ++row) {
        output[row] = dst_decode_fp32_proxy(dst_internal[row]);
    }
}

void proxy_tensix_matvec_block_bfp8_strip(const uint8_t *strip, const uint32_t *b_value_rows, uint16_t *output) {
    uint32_t chains[2][TT_MVMUL_TILE_DIM] = {};
    tt_matvec_bfp8(strip, b_value_rows, chains);

    for (size_t row = 0; row < TT_MVMUL_TILE_DIM; ++row) {
        const uint32_t dst_internal = dst_encode_fp32_proxy(
            sfpu_add_bh(dst_decode_fp32_proxy(chains[0][row]), dst_decode_fp32_proxy(chains[1][row])));
        output[row] = pack_dst_bf16_proxy(dst_internal);
    }
}

// Match sfpu_exp_negative: separate ADD/MUL instructions and fused polynomial
// terms.
float attention_exp_sfpu(float score, float maximum) {
    constexpr uint32_t one = 0x3F800000u;
    const uint32_t x = sfpu_add_bh(std::bit_cast<uint32_t>(score), std::bit_cast<uint32_t>(maximum) ^ 0x80000000u);
    const uint32_t bound = sfpu_add_bh(0x41A00000u, x);

    if (int32_t(bound - 1u) < 0) {
        return 0.0f;
    }

    const uint32_t t = sfpu_mul_bh(x, 0x3FB8AA3Bu);
    const uint32_t rounded = sfpu_add_bh(t, 0x4B400000u);
    const uint32_t n = sfpu_add_bh(rounded, 0x4B400000u ^ 0x80000000u);
    const uint32_t reduced = sfpu_mul_bh(n, 0x3F317218u);
    const uint32_t r = sfpu_add_bh(x, reduced ^ 0x80000000u);
    const uint32_t r2 = sfpu_mul_bh(r, r);
    uint32_t poly = sfpu_add_bh(r, one);

    poly = sfpu_mad_bh(r2, 0x3F000000u, poly);
    const uint32_t r3 = sfpu_mul_bh(r, r2);
    poly = sfpu_mad_bh(r3, 0x3E2AAAABu, poly);
    const uint32_t r4 = sfpu_mul_bh(r2, r2);
    poly = sfpu_mad_bh(r4, 0x3D2AAAABu, poly);
    const uint32_t r5 = sfpu_mul_bh(r, r4);
    poly = sfpu_mad_bh(r5, 0x3C088889u, poly);

    const uint32_t scale = ((rounded + 127u) & 0xFFu) << 23;
    return std::bit_cast<float>(sfpu_mul_bh(scale, poly));
}

uint64_t check_random(uint64_t &state) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 0x2545F4914F6CDD1Dull;
}

float check_unit(uint64_t &state) {
    return float(check_random(state) >> 40) * (1.0f / float(1u << 24));
}

float check_float(uint64_t &state, float low, float high) {
    return low + (high - low) * check_unit(state);
}

uint16_t check_bf16(uint64_t &state, float low, float high) {
    return fp32_to_bf16(check_float(state, low, high));
}

struct CheckRun {
    TtSimApi &api;
    TtMeshConfig mesh;
    DramCursor &dram;
    uint64_t random;
    std::map<std::pair<uint32_t, size_t>, DramRegion> regions;
    std::array<uint32_t, TT_PROFILE_STAGES> cycles = {};
};

// Reference `ref` of check `kind`, as a key for its DRAM regions.
uint32_t check_slot(uint32_t kind, uint32_t ref) {
    return kind * TT_CHECK_REFS + ref;
}

// One region per (check slot, shard), in the shard's own DRAM channel, reused
// across rounds.
DramRegion check_region(CheckRun &run, uint32_t slot, size_t shard, uint64_t bytes) {
    const auto key = std::make_pair(slot, shard);
    const auto found = run.regions.find(key);
    if (found != run.regions.end()) {
        if (found->second.size != bytes) {
            throw std::runtime_error("check DRAM region changed size");
        }
        return found->second;
    }
    const DramRegion region = alloc_dram_region_in_channel(run.dram, shard_dram_channel(shard), bytes, 64);
    run.regions.emplace(key, region);
    return region;
}

void place_check_ref(CheckRun &run, uint32_t slot, size_t shard, const void *data, uint64_t bytes) {
    const DramRegion region = check_region(run, slot, shard, bytes);
    if (region.offset > UINT32_MAX) {
        throw std::runtime_error("check DRAM reference offset does not fit in firmware mailbox");
    }
    write_dram_bytes(run.api, region.channel, region.offset, (const std::byte *)data, bytes);
    const uint32_t at = TT_L1_CHECK_REFS_ADDR + slot % TT_CHECK_REFS * 8u;
    write_u32(run.api, tile_l1_addr(shard, at), dram_coord(region.channel, shard));
    write_u32(run.api, tile_l1_addr(shard, at + 4u), uint32_t(region.offset));
}

void issue_check(CheckRun &run, uint32_t kind, uint32_t count, bool is_silicon) {
    for (size_t shard = 0; shard < run.mesh.shard_count; ++shard) {
        write_u32(run.api, tile_l1_addr(shard, TT_L1_COMMAND_ADDR), TT_COMMAND_CHECK);
        write_u32(run.api, tile_l1_addr(shard, TT_L1_CHECK_KIND_ADDR), kind);
        write_u32(run.api, tile_l1_addr(shard, TT_L1_CHECK_COUNT_ADDR), count);
    }
    issue_brisc_command(run.api, run.mesh, 400000000u, is_silicon ? 10.0 : 0.0);
    run.api.pci_mem_rd_bytes(tile_l1_addr(0, TT_L1_PROFILE_STAGE_ADDR), run.cycles.data(), sizeof(run.cycles));
}

template<class T> std::vector<T> read_l1(CheckRun &run, size_t shard, uint32_t addr, size_t count) {
    std::vector<T> values(count);
    run.api.pci_mem_rd_bytes(tile_l1_addr(shard, addr), values.data(), uint32_t(count * sizeof(T)));
    return values;
}

template<class T> void write_l1(CheckRun &run, size_t shard, uint32_t addr, const std::vector<T> &values) {
    run.api.pci_mem_wr_bytes(tile_l1_addr(shard, addr), values.data(), uint32_t(values.size() * sizeof(T)));
}

// Empty when `actual` matches `expected` bit for bit; otherwise the first
// mismatch.
template<class T>
std::string compare_bits(const char *what, size_t shard, const std::vector<T> &actual, const std::vector<T> &expected) {
    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::memcmp(&actual[i], &expected[i], sizeof(T))) {
            uint64_t got = 0;
            uint64_t want = 0;
            std::memcpy(&got, &actual[i], sizeof(T));
            std::memcpy(&want, &expected[i], sizeof(T));
            char text[160];
            std::snprintf(text, sizeof(text), "shard %zu %s[%zu]: got 0x%llx, expected 0x%llx", shard, what, i,
                          (unsigned long long)got, (unsigned long long)want);
            return text;
        }
    }
    return {};
}

constexpr uint32_t check_dram_bytes = (1u << 20) + 8192u;
constexpr uint32_t check_barrier_rounds = 256u;
constexpr uint32_t check_matvec_blocks = 64u;
static_assert(check_matvec_blocks * TT_MVMUL_TILE_DIM * sizeof(float) <= TT_BF16_MVMUL_OUT_BYTES);
static_assert(check_matvec_blocks <= TT_DIM_ROW_BLOCKS);

std::string check_dram(CheckRun &run, bool is_silicon) {
    std::vector<std::vector<uint8_t>> sources(run.mesh.shard_count);
    const std::vector<uint8_t> zeros(check_dram_bytes);
    for (size_t shard = 0; shard < run.mesh.shard_count; ++shard) {
        sources[shard].resize(check_dram_bytes);
        for (uint8_t &value : sources[shard]) {
            value = uint8_t(check_random(run.random));
        }
        place_check_ref(run, check_slot(TT_CHECK_DRAM, 0), shard, sources[shard].data(), check_dram_bytes);
        place_check_ref(run, check_slot(TT_CHECK_DRAM, 1), shard, zeros.data(), check_dram_bytes);
    }
    issue_check(run, TT_CHECK_DRAM, check_dram_bytes, is_silicon);
    for (size_t shard = 0; shard < run.mesh.shard_count; ++shard) {
        const DramRegion region = check_region(run, check_slot(TT_CHECK_DRAM, 1), shard, check_dram_bytes);
        std::vector<uint8_t> copied(check_dram_bytes);
        run.api.pci_mem_rd_bytes(dram_addr(region.channel, region.offset), copied.data(), check_dram_bytes);
        const std::string failure = compare_bits("byte", shard, copied, sources[shard]);
        if (!failure.empty()) {
            return failure;
        }
    }
    return {};
}

std::string check_barrier(CheckRun &run, bool is_silicon) {
    issue_check(run, TT_CHECK_BARRIER, check_barrier_rounds, is_silicon);
    return {};
}

std::string check_rms(CheckRun &run, bool is_silicon) {
    std::vector<float> input(TT_GPT_OSS_DIM);
    std::vector<float> weight(TT_GPT_OSS_DIM);
    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        input[i] = check_float(run.random, -4.0f, 4.0f);
        weight[i] = bf16_to_fp32(check_bf16(run.random, 0.5f, 1.5f));
    }
    const size_t shards = run.mesh.shard_count;
    const size_t peers = run.mesh.local_shard_count();
    const bool multichip = run.mesh.chip_count() > 1;
    for (size_t shard = 0; shard < shards; ++shard) {
        // Each shard holds only the slice it owns; the firmware gathers the rest.
        const size_t owner = multichip ? shard : shard % peers;
        const size_t owners = multichip ? shards : peers;
        const size_t first = tt_residual_block_bound(uint32_t(owner), uint32_t(owners)) * TT_MVMUL_TILE_DIM;
        const size_t end = tt_residual_block_bound(uint32_t(owner + 1), uint32_t(owners)) * TT_MVMUL_TILE_DIM;
        std::vector<float> owned(TT_GPT_OSS_DIM);
        std::copy(input.begin() + first, input.begin() + end, owned.begin() + first);
        write_l1(run, shard, TT_MOE_RESIDUAL_L1_ADDR, owned);
        place_check_ref(run, check_slot(TT_CHECK_RMS, 0), shard, weight.data(), weight.size() * sizeof(float));
    }
    issue_check(run, TT_CHECK_RMS, 0, is_silicon);
    std::vector<float> proxy(TT_GPT_OSS_DIM);
    proxy_rms_norm_bf16(input.data(), weight.data(), proxy.data(), multichip ? 1 : peers);
    std::vector<uint16_t> expected(TT_GPT_OSS_DIM);
    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        expected[i] = uint16_t(std::bit_cast<uint32_t>(proxy[i]) >> 16);
    }
    for (size_t shard = 0; shard < shards; ++shard) {
        const auto actual = read_l1<uint16_t>(run, shard, TT_MVMUL_B_L1_ADDR, TT_GPT_OSS_DIM);
        const std::string failure = compare_bits("rms", shard, actual, expected);
        if (!failure.empty()) {
            return failure;
        }
    }
    return {};
}

// A B vector of BF16 values per shard, written to the matvec input; returns its
// proxy source values.
std::vector<uint32_t> write_check_b(CheckRun &run, size_t shard) {
    std::vector<uint16_t> b(TT_GPT_OSS_DIM);
    std::vector<uint32_t> values(TT_GPT_OSS_DIM);
    for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
        b[i] = check_bf16(run.random, -1.0f, 1.0f);
        values[i] = src_from_bf16_proxy(b[i]);
    }
    write_l1(run, shard, TT_MVMUL_B_L1_ADDR, b);
    return values;
}

std::string check_matvec_bf16(CheckRun &run, bool is_silicon) {
    constexpr size_t block_bytes = TT_MVMUL_K_TILES * TT_MVMUL_BF16_A_TILE_BYTES;
    std::vector<uint8_t> weight(check_matvec_blocks * block_bytes);
    std::vector<uint16_t> rows(TT_MVMUL_TILE_DIM * TT_GPT_OSS_DIM);
    for (size_t block = 0; block < check_matvec_blocks; ++block) {
        for (uint16_t &value : rows) {
            value = check_bf16(run.random, -1.0f, 1.0f);
        }
        pack_bf16_tensix_rows(rows.data(), TT_GPT_OSS_DIM, weight.data() + block * block_bytes);
    }
    std::vector<float> bias(check_matvec_blocks * TT_MVMUL_TILE_DIM);
    for (float &value : bias) {
        value = check_float(run.random, -1.0f, 1.0f);
    }
    std::vector<std::vector<uint32_t>> b(run.mesh.shard_count);
    for (size_t shard = 0; shard < run.mesh.shard_count; ++shard) {
        b[shard] = write_check_b(run, shard);
        place_check_ref(run, check_slot(TT_CHECK_MATVEC_BF16, 0), shard, weight.data(), weight.size());
        place_check_ref(run, check_slot(TT_CHECK_MATVEC_BF16, 1), shard, bias.data(), bias.size() * sizeof(float));
    }
    issue_check(run, TT_CHECK_MATVEC_BF16, check_matvec_blocks, is_silicon);
    for (size_t shard = 0; shard < run.mesh.shard_count; ++shard) {
        std::vector<uint32_t> expected(bias.size());
        for (size_t block = 0; block < check_matvec_blocks; ++block) {
            uint32_t output[TT_MVMUL_TILE_DIM];
            proxy_tensix_matvec_block_bf16_f32(weight.data() + block * block_bytes, b[shard].data(), TT_MVMUL_K_TILES,
                                               output);
            for (size_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
                const size_t row = block * TT_MVMUL_TILE_DIM + i;
                expected[row] = pack_l1_acc_fp32_proxy(std::bit_cast<uint32_t>(bias[row]), output[i]);
            }
        }
        const auto actual = read_l1<uint32_t>(run, shard, TT_BF16_MVMUL_OUT_L1_ADDR, expected.size());
        const std::string failure = compare_bits("row", shard, actual, expected);
        if (!failure.empty()) {
            return failure;
        }
    }
    return {};
}

// Row block `block` of a packed BF16 output tile sequence: four row blocks per
// 512-byte tile.
uint32_t tile_row_offset(size_t block) {
    return uint32_t(block / 4 * TT_SWIGLU_TILE_BYTES + block % 4 * TT_MVMUL_TILE_DIM * sizeof(uint16_t));
}

std::string check_matvec_bfp8(CheckRun &run, bool is_silicon) {
    std::vector<uint8_t> weight(check_matvec_blocks * TT_BFP8_STRIP_BYTES);
    std::vector<float> rows(TT_MVMUL_TILE_DIM * TT_GPT_OSS_DIM);
    for (size_t block = 0; block < check_matvec_blocks; ++block) {
        for (float &value : rows) {
            value = check_float(run.random, -1.0f, 1.0f);
        }
        pack_bfp8_strip_rows(rows.data(), weight.data() + block * TT_BFP8_STRIP_BYTES);
    }
    std::vector<uint16_t> bias(check_matvec_blocks * TT_MVMUL_TILE_DIM);
    for (uint16_t &value : bias) {
        value = check_bf16(run.random, -1.0f, 1.0f);
    }
    std::vector<std::vector<uint32_t>> b(run.mesh.shard_count);
    for (size_t shard = 0; shard < run.mesh.shard_count; ++shard) {
        b[shard] = write_check_b(run, shard);
        place_check_ref(run, check_slot(TT_CHECK_MATVEC_BFP8, 0), shard, weight.data(), weight.size());
        place_check_ref(run, check_slot(TT_CHECK_MATVEC_BFP8, 1), shard, bias.data(), bias.size() * sizeof(uint16_t));
    }
    issue_check(run, TT_CHECK_MATVEC_BFP8, check_matvec_blocks, is_silicon);
    for (size_t shard = 0; shard < run.mesh.shard_count; ++shard) {
        for (size_t block = 0; block < check_matvec_blocks; ++block) {
            uint16_t output[TT_MVMUL_TILE_DIM];
            proxy_tensix_matvec_block_bfp8_strip(weight.data() + block * TT_BFP8_STRIP_BYTES, b[shard].data(), output);
            std::vector<uint16_t> expected(TT_MVMUL_TILE_DIM);
            for (size_t i = 0; i < TT_MVMUL_TILE_DIM; ++i) {
                expected[i] = pack_l1_acc_bf16_proxy(bias[block * TT_MVMUL_TILE_DIM + i], output[i]);
            }
            const auto actual =
                read_l1<uint16_t>(run, shard, TT_SWIGLU_GATE_L1_ADDR + tile_row_offset(block), TT_MVMUL_TILE_DIM);
            const std::string failure = compare_bits("row", shard, actual, expected);
            if (!failure.empty()) {
                return failure + " (block " + std::to_string(block) + ")";
            }
        }
    }
    return {};
}

std::string check_swiglu(CheckRun &run, bool is_silicon) {
    constexpr size_t tiles = TT_DIM_ROW_BLOCKS / 4;
    std::vector<std::vector<uint16_t>> gate(run.mesh.shard_count), up(run.mesh.shard_count);
    for (size_t shard = 0; shard < run.mesh.shard_count; ++shard) {
        gate[shard].resize(TT_GPT_OSS_DIM);
        up[shard].resize(TT_GPT_OSS_DIM);
        std::vector<uint16_t> gate_tiles(tiles * TT_SWIGLU_TILE_BYTES / sizeof(uint16_t));
        std::vector<uint16_t> up_tiles(gate_tiles.size());
        for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
            gate[shard][i] = check_bf16(run.random, -8.0f, 8.0f);
            up[shard][i] = check_bf16(run.random, -8.0f, 8.0f);
            const size_t at = tile_row_offset(i / TT_MVMUL_TILE_DIM) / sizeof(uint16_t) + i % TT_MVMUL_TILE_DIM;
            gate_tiles[at] = gate[shard][i];
            up_tiles[at] = up[shard][i];
        }
        write_l1(run, shard, TT_SWIGLU_GATE_L1_ADDR, gate_tiles);
        write_l1(run, shard, TT_SWIGLU_UP_L1_ADDR, up_tiles);
    }
    issue_check(run, TT_CHECK_SWIGLU, TT_DIM_ROW_BLOCKS, is_silicon);
    for (size_t shard = 0; shard < run.mesh.shard_count; ++shard) {
        std::vector<uint16_t> expected(TT_GPT_OSS_DIM);
        for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
            expected[i] = device_swiglu_sfpu_bf16(bf16_to_fp32(gate[shard][i]), bf16_to_fp32(up[shard][i]));
        }
        const auto actual = read_l1<uint16_t>(run, shard, TT_SWIGLU_OUT_L1_ADDR, TT_GPT_OSS_DIM);
        const std::string failure = compare_bits("swiglu", shard, actual, expected);
        if (!failure.empty()) {
            return failure;
        }
    }
    return {};
}

std::string check_add_f32(CheckRun &run, bool is_silicon) {
    std::vector<std::vector<float>> dst(run.mesh.shard_count), src(run.mesh.shard_count);
    for (size_t shard = 0; shard < run.mesh.shard_count; ++shard) {
        dst[shard].resize(TT_GPT_OSS_DIM);
        src[shard].resize(TT_GPT_OSS_DIM);
        for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
            dst[shard][i] = check_float(run.random, -4.0f, 4.0f);
            src[shard][i] = check_float(run.random, -4.0f, 4.0f);
        }
        write_l1(run, shard, TT_MOE_OUT_L1_ADDR, dst[shard]);
        write_l1(run, shard, TT_MOE_RESIDUAL_L1_ADDR, src[shard]);
    }
    issue_check(run, TT_CHECK_ADD_F32, TT_GPT_OSS_DIM, is_silicon);
    for (size_t shard = 0; shard < run.mesh.shard_count; ++shard) {
        std::vector<uint32_t> expected(TT_GPT_OSS_DIM);
        for (size_t i = 0; i < TT_GPT_OSS_DIM; ++i) {
            expected[i] =
                pack_l1_acc_fp32_proxy(std::bit_cast<uint32_t>(dst[shard][i]), std::bit_cast<uint32_t>(src[shard][i]));
        }
        const auto actual = read_l1<uint32_t>(run, shard, TT_MOE_OUT_L1_ADDR, TT_GPT_OSS_DIM);
        const std::string failure = compare_bits("sum", shard, actual, expected);
        if (!failure.empty()) {
            return failure;
        }
    }
    return {};
}

struct Check {
    const char *name;
    std::string (*run)(CheckRun &, bool);
};

constexpr Check checks[] = {
    {"dram", check_dram},
    {"barrier", check_barrier},
    {"rms", check_rms},
    {"matvec-bf16", check_matvec_bf16},
    {"matvec-bfp8", check_matvec_bfp8},
    {"swiglu", check_swiglu},
    {"add-f32", check_add_f32},
};

} // namespace

bool run_tt_checks(TtFirmwareBackend backend, const char *sim_path, TtMeshConfig mesh, const char *only,
                   size_t repeat) {
    validate_mesh_config(mesh);
    if (only && std::none_of(std::begin(checks), std::end(checks),
                             [&](const Check &check) { return std::string_view(check.name) == only; })) {
        std::string known;
        for (const Check &check : checks) {
            known += std::string(known.empty() ? "" : ", ") + check.name;
        }
        throw std::runtime_error("unknown check " + std::string(only) + " (known: " + known + ")");
    }
    const bool is_silicon = backend == TtFirmwareBackend::silicon;
    TtFirmwareRuntime runtime;
    open_tt_firmware_runtime(runtime, backend, sim_path, mesh);
    bool passed = true;
    try {
        write_mesh_config_to_l1(runtime.api, mesh);
        DramCursor dram(mesh);
        CheckRun run{runtime.api, mesh, dram, 0x9E3779B97F4A7C15ull, {}, {}};
        if (is_silicon) {
            arm_shard0_reset_on_close();
        }
        start_brisc_firmware(runtime.api, mesh);
        for (size_t round = 0; round < repeat; ++round) {
            for (const Check &check : checks) {
                if (only && std::string_view(check.name) != only) {
                    continue;
                }
                const std::string failure = check.run(run, is_silicon);
                passed = passed && failure.empty();
                std::printf("%-4s %-12s round %zu, %zu tiles, %u cycles%s%s\n", failure.empty() ? "PASS" : "FAIL",
                            check.name, round, mesh.shard_count, run.cycles[TT_PROFILE_CHECK],
                            failure.empty() ? "" : ": ", failure.c_str());
                std::fflush(stdout);
            }
        }
        stop_brisc_firmware(runtime.api, mesh);
        close_tt_firmware_runtime(runtime);
    } catch (...) {
        abort_tt_firmware_runtime(runtime, mesh);
        throw;
    }
    return passed;
}

namespace {

constexpr uint32_t qb2_eth_channels = 12;
constexpr uint32_t qb2_eth_boot_results = 0x7CC00u;
constexpr uint32_t qb2_eth_heartbeat = 0x7CC70u;
constexpr uint32_t qb2_erisc1_reset = 1u << 12;
constexpr uint32_t qb2_erisc1_pc = 0xFFB14008u;

uint64_t qb2_scratch_l1_addr(size_t chip, uint32_t addr) {
    return chip_bars(chip).bar0 + uint64_t(scratch_window) * bar0_tlb_window_bytes + addr;
}

uint64_t qb2_scratch_reg_addr(size_t chip, uint32_t addr) {
    return chip_bars(chip).bar0 + uint64_t(scratch_window) * bar0_tlb_window_bytes + uint64_t(addr) -
           tile_reg_window_base;
}

void qb2_open_eth_l1(TtSimApi &api, size_t chip, uint32_t channel) {
    configure_bar0_window(api, chip, scratch_window, TT_ETH_COORD(channel), 0);
}

void qb2_open_eth_reg(TtSimApi &api, size_t chip, uint32_t channel) {
    configure_bar0_window(api, chip, scratch_window, TT_ETH_COORD(channel), tile_reg_window_base);
}

bool qb2_eth_heartbeat_beats(TtSimApi &api, size_t chip, uint32_t channel, bool is_silicon) {
    qb2_open_eth_l1(api, chip, channel);
    const uint32_t first = read_u32(api, qb2_scratch_l1_addr(chip, qb2_eth_heartbeat));
    if ((first >> 16) == 0xDCBAu) {
        throw std::runtime_error("chip " + std::to_string(chip) + " ETH channel " + std::to_string(channel) +
                                 " runs tt-metal fabric router (0xDCBA); reset chips first");
    }
    if (is_silicon) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
        while (std::chrono::steady_clock::now() < deadline) {
            if (read_u32(api, qb2_scratch_l1_addr(chip, qb2_eth_heartbeat)) != first) {
                return true;
            }
            usleep(100);
        }
        return false;
    }
    for (int i = 0; i < 400; ++i) {
        api.clock(1000);
        if (read_u32(api, qb2_scratch_l1_addr(chip, qb2_eth_heartbeat)) != first) {
            return true;
        }
    }
    return false;
}

struct Qb2EthRing {
    uint32_t chip_order[TT_QB2_CHIPS]{};
    uint32_t ring_of[TT_QB2_CHIPS]{};
    uint32_t channels[TT_QB2_CHIPS][2][TT_QB2_ETH_LINKS]{};
};

Qb2EthRing discover_qb2_eth_ring_once(TtSimApi &api, bool is_silicon) {
    struct Link {
        uint32_t chip;
        uint32_t ch;
        uint32_t peer;
        uint32_t peer_ch;
    };
    const auto read_chip_info = [&](size_t chip, uint32_t offset) {
        uint32_t w[7]{};
        api.pci_mem_rd_bytes(qb2_scratch_l1_addr(chip, qb2_eth_boot_results + offset), w, sizeof(w));
        return std::pair{uint64_t(w[5]) << 32 | w[6], w[0] >> 24};
    };

    if (!is_silicon) {
        for (int i = 0; i < 50; ++i) {
            api.clock(10000);
        }
    }

    std::array<uint64_t, TT_QB2_CHIPS> asics{};
    for (size_t chip = 0; chip < TT_QB2_CHIPS; ++chip) {
        bool found = false;
        for (uint32_t ch = 0; ch < qb2_eth_channels; ++ch) {
            qb2_open_eth_l1(api, chip, ch);
            const uint32_t hb = read_u32(api, qb2_scratch_l1_addr(chip, qb2_eth_heartbeat));
            if ((hb >> 16) == 0xDCBAu) {
                throw std::runtime_error("chip " + std::to_string(chip) + " ETH channel " + std::to_string(ch) +
                                         " runs tt-metal fabric router (0xDCBA); reset chips first");
            }
            if (!found && read_u32(api, qb2_scratch_l1_addr(chip, qb2_eth_boot_results + 4u)) == 1u &&
                qb2_eth_heartbeat_beats(api, chip, ch, is_silicon)) {
                asics[chip] = read_chip_info(chip, 0x3C0u).first;
                found = true;
            }
        }
        if (!found) {
            throw Qb2EthNotReady("chip " + std::to_string(chip) + " has no up Ethernet port with active heartbeat");
        }
    }

    std::vector<Link> adj[TT_QB2_CHIPS][TT_QB2_CHIPS];
    for (uint32_t chip = 0; chip < TT_QB2_CHIPS; ++chip) {
        for (uint32_t ch = 0; ch < qb2_eth_channels; ++ch) {
            qb2_open_eth_l1(api, chip, ch);
            if (read_u32(api, qb2_scratch_l1_addr(chip, qb2_eth_boot_results + 4u)) != 1u) {
                continue;
            }
            const auto [remote_asic, remote_ch] = read_chip_info(chip, 0x3E0u);
            for (uint32_t peer = 0; peer < TT_QB2_CHIPS; ++peer) {
                if (peer != chip && asics[peer] == remote_asic) {
                    if (!qb2_eth_heartbeat_beats(api, chip, ch, is_silicon)) {
                        throw Qb2EthNotReady("ETH heartbeat stalled on chip " + std::to_string(chip) + " ch " +
                                                 std::to_string(ch));
                    }
                    adj[chip][peer].push_back({chip, ch, peer, remote_ch});
                    break;
                }
            }
        }
    }

    Qb2EthRing ring{};
    std::array<uint32_t, TT_QB2_CHIPS> perm = {0, 1, 2, 3};
    bool ok = false;
    do {
        ok = true;
        for (uint32_t r = 0; r < TT_QB2_CHIPS; ++r) {
            const uint32_t a = perm[r];
            const uint32_t b = perm[(r + 1u) % TT_QB2_CHIPS];
            if (adj[a][b].size() < TT_QB2_ETH_LINKS || adj[b][a].size() < TT_QB2_ETH_LINKS) {
                ok = false;
                break;
            }
        }
        if (ok) {
            break;
        }
    } while (std::next_permutation(perm.begin() + 1, perm.end()));

    if (!ok) {
        throw Qb2EthNotReady("4-chip QB2 2-link Ethernet ring not found");
    }

    for (uint32_t r = 0; r < TT_QB2_CHIPS; ++r) {
        ring.chip_order[r] = perm[r];
        ring.ring_of[perm[r]] = r;
    }

    for (uint32_t r = 0; r < TT_QB2_CHIPS; ++r) {
        const uint32_t r_next = (r + 1u) % TT_QB2_CHIPS;
        const uint32_t a = ring.chip_order[r];
        const uint32_t b = ring.chip_order[r_next];
        auto ab = adj[a][b];
        auto ba = adj[b][a];
        std::sort(ab.begin(), ab.end(), [](const Link &x, const Link &y) { return x.ch < y.ch; });
        std::sort(ba.begin(), ba.end(), [](const Link &x, const Link &y) { return x.peer_ch < y.peer_ch; });
        for (uint32_t l = 0; l < TT_QB2_ETH_LINKS; ++l) {
            ring.channels[r][0][l] = ab[l].ch;
            ring.channels[r_next][1][l] = ba[l].ch;
        }
    }
    return ring;
}

Qb2EthRing discover_qb2_eth_ring(TtSimApi &api, bool is_silicon) {
    // queue292: no ring about 15 s and 30 s after `tt-smi -r` ended; found after 60 s. Six tries 15 s apart cover 75 s.
    constexpr uint32_t tries = 6u, wait_s = 15u;
    return retry_qb2_eth([&] { return discover_qb2_eth_ring_once(api, is_silicon); }, is_silicon ? tries : 1u,
                         [&](uint32_t k, const Qb2EthNotReady &e) {
                             std::fprintf(stderr, "[tt-lab] Ethernet ring discovery, try %u of %u: %s; again in %u s\n", k, tries,
                                          e.what(), wait_s);
                             std::this_thread::sleep_for(std::chrono::seconds(wait_s));
                         });
}

void hold_qb2_erisc1s(TtSimApi &api, const Qb2EthRing &ring) {
    for (uint32_t r = 0; r < TT_QB2_CHIPS; ++r) {
        const uint32_t chip = ring.chip_order[r];
        for (uint32_t dir = 0; dir < 2; ++dir) {
            for (uint32_t l = 0; l < TT_QB2_ETH_LINKS; ++l) {
                qb2_open_eth_reg(api, chip, ring.channels[r][dir][l]);
                const uint32_t reset = read_u32(api, qb2_scratch_reg_addr(chip, soft_reset_addr));
                if (reset != ~0u) {
                    write_u32(api, qb2_scratch_reg_addr(chip, soft_reset_addr), reset | qb2_erisc1_reset);
                }
            }
        }
    }
}

template<typename Fn> void run_chips_parallel(size_t num_chips, bool is_silicon, const Fn &fn) {
    if (!is_silicon || num_chips <= 1u) {
        for (size_t r = 0u; r < num_chips; ++r) {
            fn(r);
        }
        return;
    }
    std::vector<std::thread> ths;
    std::vector<std::exception_ptr> excs(num_chips);
    ths.reserve(num_chips);
    for (size_t r = 0u; r < num_chips; ++r) {
        ths.emplace_back([&, r]() {
            try {
                fn(r);
            } catch (...) {
                excs[r] = std::current_exception();
            }
        });
    }
    for (auto &t : ths) {
        t.join();
    }
    for (size_t r = 0u; r < num_chips; ++r) {
        if (excs[r]) {
            std::rethrow_exception(excs[r]);
        }
    }
}

void start_qb2_erisc1s(TtSimApi &api, const Qb2EthRing &ring, const uint32_t *lead_coords = nullptr,
                       uint32_t done_base_addr = TT_L1_ETH_DONE_ADDR, bool skip_fw_upload = false) {
    const bool is_sil = (silicon_device() != nullptr);
    const std::vector<std::byte> zeros(TT_ETH_FLAGS_BYTES);
    const std::vector<std::byte> zero_rx_fwd(is_sil ? 0u : TT_ETH_RX_FWD_BYTES);
    const std::vector<std::byte> zero_done(TT_QB2_ETH_LANES * 16u);
    // Phase 1 (4-chip parallel on silicon): hold ERISC1s, zero flags/done (+ RX/FWD on ttsim; silicon ERISC1 self-zeros in 0.09 ms!), upload config (+ fw once) + reset PC.
    run_chips_parallel(TT_QB2_CHIPS, is_sil, [&](size_t r_idx) {
        const uint32_t r = uint32_t(r_idx);
        const uint32_t chip = ring.chip_order[r];
        for (uint32_t dir = 0; dir < 2; ++dir) {
            for (uint32_t l = 0; l < TT_QB2_ETH_LINKS; ++l) {
                qb2_open_eth_reg(api, chip, ring.channels[r][dir][l]);
                const uint32_t reset = read_u32(api, qb2_scratch_reg_addr(chip, soft_reset_addr));
                if (reset != ~0u) {
                    write_u32(api, qb2_scratch_reg_addr(chip, soft_reset_addr), reset | qb2_erisc1_reset);
                }
            }
        }
        const uint32_t lead_coord = lead_coords ? lead_coords[r] : worker_coord(chip, 0);
        configure_bar0_window(api, chip, scratch_window, lead_coord, 0);
        api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, done_base_addr), zero_done.data(), uint32_t(zero_done.size()));

        for (uint32_t dir = 0; dir < 2; ++dir) {
            for (uint32_t l = 0; l < TT_QB2_ETH_LINKS; ++l) {
                const uint32_t ch = ring.channels[r][dir][l];
                const uint32_t partner_ch = ring.channels[r][1u - dir][l];
                const uint32_t lane = dir * TT_QB2_ETH_LINKS + l;
                TtQb2EthConfig cfg{};
                cfg.ring_index = r;
                cfg.peer_index = (r + (dir == 0u ? 1u : 3u)) % TT_QB2_CHIPS;
                cfg.opp_index = (r + 2u) % TT_QB2_CHIPS;
                cfg.dir = dir;
                cfg.link = l;
                cfg.partner_coord = TT_ETH_COORD(partner_ch);
                cfg.done_coord = lead_coord;
                cfg.done_addr = done_base_addr + lane * 16u;
                cfg.stopped = 0;
                for (uint32_t dc = 0; dc < 8u; ++dc) {
                    const uint32_t dx = (dc < 4u) ? 17u : 18u;
                    const uint32_t dy = 12u + 3u * (dc % 4u) + 1u;
                    cfg.dram_coords[dc] = dx | (dy << 6);
                }

                qb2_open_eth_l1(api, chip, ch);
                if (!zero_rx_fwd.empty()) {
                    api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_ETH_RX0_ADDR), zero_rx_fwd.data(),
                                         uint32_t(zero_rx_fwd.size()));
                }
                api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_ETH_TRIGGER_ADDR), zeros.data(),
                                     uint32_t(zeros.size()));
                api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_ETH_CONFIG_ADDR), &cfg, sizeof(cfg));
                if (!skip_fw_upload || !is_sil) {
                    api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_ETH_FW_ADDR), erisc_qb2_program,
                                         sizeof(erisc_qb2_program));
                }
                read_u32(api, qb2_scratch_l1_addr(chip, TT_ETH_CONFIG_ADDR));

                qb2_open_eth_reg(api, chip, ch);
                write_u32(api, qb2_scratch_reg_addr(chip, qb2_erisc1_pc), TT_ETH_FW_ADDR);
            }
        }
    });
    // Phase 2 (after all 4 chips finished init): release ERISC1s across all 4 chips, wait for self-zero ready on silicon!
    run_chips_parallel(TT_QB2_CHIPS, is_sil, [&](size_t r_idx) {
        const uint32_t r = uint32_t(r_idx);
        const uint32_t chip = ring.chip_order[r];
        for (uint32_t dir = 0; dir < 2; ++dir) {
            for (uint32_t l = 0; l < TT_QB2_ETH_LINKS; ++l) {
                qb2_open_eth_reg(api, chip, ring.channels[r][dir][l]);
                const uint32_t reset = read_u32(api, qb2_scratch_reg_addr(chip, soft_reset_addr));
                write_u32(api, qb2_scratch_reg_addr(chip, soft_reset_addr), reset & ~qb2_erisc1_reset);
            }
        }
        if (is_sil) {
            const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
            for (uint32_t dir = 0; dir < 2; ++dir) {
                for (uint32_t l = 0; l < TT_QB2_ETH_LINKS; ++l) {
                    qb2_open_eth_l1(api, chip, ring.channels[r][dir][l]);
                    while (read_u32(api, qb2_scratch_l1_addr(chip, TT_ETH_CONFIG_ADDR +
                                                                       offsetof(TtQb2EthConfig, stopped))) !=
                           0xB007E71Cu) {
                        if (std::chrono::steady_clock::now() >= dl) {
                            throw std::runtime_error("start_qb2_erisc1s timed out waiting for ERISC1 self-zero ready");
                        }
                    }
                }
            }
        }
    });
}

void stop_qb2_erisc1s(TtSimApi &api, const Qb2EthRing &ring, bool is_silicon) {
    run_chips_parallel(TT_QB2_CHIPS, is_silicon, [&](size_t r_idx) {
        const uint32_t chip = ring.chip_order[r_idx];
        for (uint32_t dir = 0; dir < 2; ++dir) {
            for (uint32_t l = 0; l < TT_QB2_ETH_LINKS; ++l) {
                qb2_open_eth_l1(api, chip, ring.channels[r_idx][dir][l]);
                write_u32(api, qb2_scratch_l1_addr(chip, TT_ETH_TRIGGER_ADDR), TT_ETH_STOP);
            }
        }
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    for (int iter = 0; iter < 5000; ++iter) {
        bool all_stopped = true;
        for (uint32_t r = 0; r < TT_QB2_CHIPS; ++r) {
            const uint32_t chip = ring.chip_order[r];
            for (uint32_t dir = 0; dir < 2; ++dir) {
                for (uint32_t l = 0; l < TT_QB2_ETH_LINKS; ++l) {
                    qb2_open_eth_l1(api, chip, ring.channels[r][dir][l]);
                    if (read_u32(api, qb2_scratch_l1_addr(chip, TT_ETH_CONFIG_ADDR +
                                                                    offsetof(TtQb2EthConfig, stopped))) != 1u) {
                        all_stopped = false;
                    }
                }
            }
        }
        if (all_stopped) {
            break;
        }
        if (is_silicon) {
            if (std::chrono::steady_clock::now() >= deadline) {
                break;
            }
            usleep(20);
        } else {
            api.clock(1000);
        }
    }
    hold_qb2_erisc1s(api, ring);
}

uint32_t trigger_and_wait_qb2_eth(TtSimApi &api, const Qb2EthRing &ring, uint32_t seq, uint32_t q_bytes, bool use_dram,
                                  uint32_t base_addr, uint32_t stride, uint32_t burst, bool is_silicon,
                                  double *host_us_out) {
    constexpr uint32_t dram_ch0_noc1_coord = 17u | (13u << 6);

    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t r = 0; r < TT_QB2_CHIPS; ++r) {
        const uint32_t chip = ring.chip_order[r];
        const uint32_t coord = use_dram ? dram_ch0_noc1_coord : worker_coord(chip, 0);
        TtQb2EthTrigger trig{};
        trig.seq = seq;
        trig.q_bytes = q_bytes;
        trig.src_coord = coord;
        trig.src_addr = base_addr + r * stride;
        trig.dst_coord = coord;
        trig.dst_base = base_addr;
        trig.dst_stride = stride;
        trig.flags = burst;
        for (uint32_t dir = 0; dir < 2; ++dir) {
            for (uint32_t l = 0; l < TT_QB2_ETH_LINKS; ++l) {
                qb2_open_eth_l1(api, chip, ring.channels[r][dir][l]);
                api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_ETH_TRIGGER_ADDR + 4u), (const uint8_t *)(&trig) + 4u,
                                     sizeof(trig) - 4u);
                write_u32(api, qb2_scratch_l1_addr(chip, TT_ETH_TRIGGER_ADDR), seq);
            }
        }
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    uint32_t max_cycles = 0;
    for (;;) {
        bool all_done = true;
        max_cycles = 0;
        for (uint32_t r = 0; r < TT_QB2_CHIPS; ++r) {
            const uint32_t chip = ring.chip_order[r];
            const size_t shard0 = size_t(chip) * TtMeshConfig::tiles_per_chip;
            uint32_t done_words[TT_QB2_ETH_LANES * 4u]{};
            api.pci_mem_rd_bytes(tile_l1_addr(shard0, TT_L1_ETH_DONE_ADDR), done_words, sizeof(done_words));
            for (uint32_t lane = 0; lane < TT_QB2_ETH_LANES; ++lane) {
                if (done_words[lane * 4u] != seq) {
                    all_done = false;
                } else {
                    max_cycles = std::max(max_cycles, done_words[lane * 4u + 1u]);
                }
            }
        }
        if (all_done) {
            break;
        }
        if (is_silicon) {
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error("QB2 ETH collective seq=" + std::to_string(seq) + " timed out");
            }
        } else {
            api.clock(10000);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (host_us_out) {
        *host_us_out = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    return max_cycles;
}

} // namespace

bool run_qb2_eth_bench(TtFirmwareBackend backend, const char *sim_path, size_t repeat) {
    const bool is_silicon = backend == TtFirmwareBackend::silicon;
    const TtMeshConfig mesh{TtMeshConfig::max_chips * TtMeshConfig::tiles_per_chip};
    TtFirmwareRuntime runtime;
    open_tt_firmware_runtime(runtime, backend, sim_path, mesh);
    Qb2EthRing ring{};
    bool ring_started = false;
    bool all_passed = true;
    try {
        ring = discover_qb2_eth_ring(runtime.api, is_silicon);
        std::printf("QB2 ETH ring order: %u -> %u -> %u -> %u -> %u\n", ring.chip_order[0], ring.chip_order[1],
                    ring.chip_order[2], ring.chip_order[3], ring.chip_order[0]);
        for (uint32_t r = 0; r < TT_QB2_CHIPS; ++r) {
            std::printf("  ring %u (chip %u): CW=[ch %u, ch %u] CCW=[ch %u, ch %u]\n", r, ring.chip_order[r],
                        ring.channels[r][0][0], ring.channels[r][0][1], ring.channels[r][1][0], ring.channels[r][1][1]);
        }
        std::fflush(stdout);

        start_qb2_erisc1s(runtime.api, ring);
        ring_started = true;

        struct BenchCase {
            const char *name;
            uint32_t payload_bytes; // multiple of 256 B
            bool use_dram;
            uint32_t burst;
        };
        std::vector<BenchCase> cases;
        if (is_silicon) {
            const uint32_t mult = uint32_t(repeat);
            cases = {
                {"L1-5KB   (B=1)  ", 5120u, false, 128u * mult},   {"L1-25KB  (1x5)  ", 25600u, false, 128u * mult},
                {"L1-40KB  (8x1)  ", 40960u, false, 128u * mult},  {"L1-100KB (4x5)  ", 102400u, false, 128u * mult},
                {"L1-160KB (8x4)  ", 163840u, false, 128u * mult}, {"L1-320KB (ref)  ", 327680u, false, 128u * mult},
                {"DRAM-2.5MB(T512)", 2621440u, true, 16u * mult},  {"DRAM-10MB(T2048)", 10485760u, true, 8u * mult},
            };
        } else {
            cases = {
                {"L1-5KB   (B=1)  ", 5120u, false, 1u},
                {"L1-25KB  (1x5)  ", 25600u, false, 1u},
                {"L1-160KB (8x4)  ", 163840u, false, 1u},
                {"DRAM-256KB      ", 262144u, true, 1u},
            };
        }

        uint32_t seq = 1u;
        for (const BenchCase &bc : cases) {
            const uint32_t P = bc.payload_bytes;
            const uint32_t Q = P / 4u;
            const uint32_t base_addr = bc.use_dram ? 0x1000000u : 0x20000u;
            const uint32_t stride = P;

            std::array<std::vector<uint32_t>, TT_QB2_CHIPS> expected;
            std::vector<uint32_t> poison(P / 4u, 0xDEADBEEFu);
            for (uint32_t r = 0; r < TT_QB2_CHIPS; ++r) {
                expected[r].resize(P / 4u);
                for (uint32_t i = 0; i < P / 4u; ++i) {
                    expected[r][i] = ((r + 1u) << 28) ^ ((seq & 0xFFu) << 20) ^ (i * 2654435761u);
                }
            }
            for (uint32_t r = 0; r < TT_QB2_CHIPS; ++r) {
                const uint32_t chip = ring.chip_order[r];
                const size_t shard0 = size_t(chip) * TtMeshConfig::tiles_per_chip;
                const uint32_t dram_ch = chip * uint32_t(bh_dram_channels);
                for (uint32_t slot = 0; slot < TT_QB2_CHIPS; ++slot) {
                    const uint32_t *src_ptr = (slot == r) ? expected[r].data() : poison.data();
                    if (bc.use_dram) {
                        write_dram_bytes(runtime.api, dram_ch, base_addr + uint64_t(slot) * stride,
                                         (const std::byte *)(src_ptr), P);
                    } else {
                        runtime.api.pci_mem_wr_bytes(tile_l1_addr(shard0, base_addr + slot * stride), src_ptr, P);
                    }
                }
            }

            double verify_us = 0.0;
            const uint32_t verify_cycles = trigger_and_wait_qb2_eth(runtime.api, ring, seq++, Q, bc.use_dram, base_addr,
                                                                    stride, 1u, is_silicon, &verify_us);
            std::string fail_msg;
            std::vector<uint32_t> got(P / 4u);
            for (uint32_t r = 0; r < TT_QB2_CHIPS && fail_msg.empty(); ++r) {
                const uint32_t chip = ring.chip_order[r];
                const size_t shard0 = size_t(chip) * TtMeshConfig::tiles_per_chip;
                const uint32_t dram_ch = chip * uint32_t(bh_dram_channels);
                for (uint32_t slot = 0; slot < TT_QB2_CHIPS && fail_msg.empty(); ++slot) {
                    if (bc.use_dram) {
                        runtime.api.pci_mem_rd_bytes(dram_addr(dram_ch, base_addr + uint64_t(slot) * stride),
                                                     got.data(), P);
                    } else {
                        runtime.api.pci_mem_rd_bytes(tile_l1_addr(shard0, base_addr + slot * stride), got.data(), P);
                    }
                    for (uint32_t i = 0; i < P / 4u; ++i) {
                        if (got[i] != expected[slot][i]) {
                            char buf[160];
                            std::snprintf(buf, sizeof(buf), "chip r%u slot %u word %u: got 0x%08x want 0x%08x", r, slot,
                                          i, got[i], expected[slot][i]);
                            fail_msg = buf;
                            break;
                        }
                    }
                }
            }
            if (!fail_msg.empty()) {
                all_passed = false;
                std::printf("FAIL %-16s %s\n", bc.name, fail_msg.c_str());
                std::fflush(stdout);
                continue;
            }

            if (is_silicon && bc.burst > 1u) {
                trigger_and_wait_qb2_eth(runtime.api, ring, seq++, Q, bc.use_dram, base_addr, stride, 4u, is_silicon,
                                         nullptr);
                double burst_us = 0.0;
                const uint32_t burst_cycles = trigger_and_wait_qb2_eth(
                    runtime.api, ring, seq++, Q, bc.use_dram, base_addr, stride, bc.burst, is_silicon, &burst_us);
                const double us_per = burst_us / double(bc.burst);
                const double cyc_per = double(burst_cycles) / double(bc.burst);
                const double ms_96 = us_per * 96.0 / 1000.0;
                const double gbs = (3.0 * double(P)) / (us_per * 1e3);
                std::printf("PASS %-16s %7.2f us/coll | %6.2f ms/96blks | %6.2f GB/s/chip | %8.0f cyc (burst=%u)\n",
                            bc.name, us_per, ms_96, gbs, cyc_per, bc.burst);
            } else {
                std::printf("PASS %-16s %u cycles (sim verify, P=%u B)\n", bc.name, verify_cycles, P);
            }
            std::fflush(stdout);
        }

        // 8-channel striped DRAM All-Gather and Reduce-Scatter verification & benchmark.
        struct StripedCase {
            const char *name;
            uint32_t total_bytes;
            bool is_rs;
            uint32_t burst;
        };
        std::vector<StripedCase> scases;
        if (is_silicon) {
            const uint32_t mult = uint32_t(repeat);
            scases = {
                {"DRAM8-AG 2.6MB  ", 2621440u, false, 16u * mult},  // T=512, H=2560 BF16
                {"DRAM8-AG 5.2MB  ", 5242880u, false, 16u * mult},  // T=1024, H=2560 BF16
                {"DRAM8-AG 10.5MB ", 10485760u, false, 16u * mult}, // T=2048, H=2560 BF16
                {"DRAM8-RS 10.5MB ", 10485760u, true, 16u * mult},  // T=2048, H=2560 BF16 RS
                {"DRAM8-RS 21.0MB ", 20971520u, true, 8u * mult},   // T=4096, H=2560 BF16 RS
            };
        } else {
            scases = {
                {"DRAM8-AG 256KB  ", 262144u, false, 1u},
                {"DRAM8-RS 256KB  ", 262144u, true, 1u},
            };
        }
        auto trigger_striped = [&](uint32_t tseq, uint32_t q_bytes, uint32_t src_base, uint32_t dst_base,
                                   uint32_t stride, uint32_t flags_val, double *host_us_out) -> uint32_t {
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t r = 0; r < TT_QB2_CHIPS; ++r) {
                const uint32_t chip = ring.chip_order[r];
                TtQb2EthTrigger trig{};
                trig.seq = tseq;
                trig.q_bytes = q_bytes;
                trig.src_coord = 0u;
                trig.src_addr = src_base;
                trig.dst_coord = 0u;
                trig.dst_base = dst_base;
                trig.dst_stride = stride;
                trig.flags = flags_val;
                for (uint32_t dir = 0; dir < 2; ++dir) {
                    for (uint32_t l = 0; l < TT_QB2_ETH_LINKS; ++l) {
                        qb2_open_eth_l1(runtime.api, chip, ring.channels[r][dir][l]);
                        runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_ETH_TRIGGER_ADDR + 4u),
                                                     (const uint8_t *)(&trig) + 4u, sizeof(trig) - 4u);
                        write_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_ETH_TRIGGER_ADDR), tseq);
                    }
                }
            }
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            uint32_t max_cycles = 0;
            for (;;) {
                bool all_done = true;
                max_cycles = 0;
                for (uint32_t r = 0; r < TT_QB2_CHIPS; ++r) {
                    const uint32_t chip = ring.chip_order[r];
                    const size_t shard0 = size_t(chip) * TtMeshConfig::tiles_per_chip;
                    uint32_t done_words[TT_QB2_ETH_LANES * 4u]{};
                    runtime.api.pci_mem_rd_bytes(tile_l1_addr(shard0, TT_L1_ETH_DONE_ADDR), done_words,
                                                 sizeof(done_words));
                    for (uint32_t lane = 0; lane < TT_QB2_ETH_LANES; ++lane) {
                        if (done_words[lane * 4u] != tseq) {
                            all_done = false;
                        } else {
                            max_cycles = std::max(max_cycles, done_words[lane * 4u + 1u]);
                        }
                    }
                }
                if (all_done) {
                    break;
                }
                if (is_silicon) {
                    if (std::chrono::steady_clock::now() >= deadline) {
                        throw std::runtime_error("QB2 striped ETH collective timed out");
                    }
                    usleep(50);
                } else {
                    runtime.api.clock(10000);
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            if (host_us_out) {
                *host_us_out = std::chrono::duration<double, std::micro>(t1 - t0).count();
            }
            return max_cycles;
        };

        for (const StripedCase &sc : scases) {
            const uint32_t ch_total = sc.total_bytes / 8u;
            const uint32_t ch_shard = sc.is_rs ? (ch_total / 4u) : ch_total;
            const uint32_t src_base = 0x1000000u;
            const uint32_t dst_base = 0x4000000u;
            const uint32_t stride = ch_shard;
            const uint32_t q_bytes = sc.is_rs ? ch_shard : (2u * ch_shard);
            const uint32_t mode = sc.is_rs ? TT_ETH_FLAG_RS_STRIPED8 : TT_ETH_FLAG_STRIPED8;

            std::vector<uint32_t> buf(ch_shard / 4u);
            std::vector<uint32_t> poison(ch_shard / 4u, 0xCAFEBABEu);
            auto gen_word = [&](uint32_t chip_r, uint32_t ch, uint32_t shard, uint32_t wi) -> uint32_t {
                return ((chip_r + 1u) << 28) ^ (ch << 24) ^ (shard << 20) ^ ((seq & 0xFu) << 16) ^ (wi * 2654435761u);
            };
            const uint32_t n_shards = sc.is_rs ? 4u : 1u;
            for (uint32_t r = 0; r < TT_QB2_CHIPS; ++r) {
                const uint32_t chip = ring.chip_order[r];
                for (uint32_t ch = 0; ch < 8u; ++ch) {
                    const uint32_t dch = chip * uint32_t(bh_dram_channels) + ch;
                    for (uint32_t s = 0; s < n_shards; ++s) {
                        for (uint32_t wi = 0; wi < ch_shard / 4u; ++wi) {
                            buf[wi] = gen_word(r, ch, s, wi);
                        }
                        write_dram_bytes(runtime.api, dch, src_base + uint64_t(s) * stride,
                                         (const std::byte *)(buf.data()), ch_shard);
                    }
                    for (uint32_t slot = 0; slot < TT_QB2_CHIPS; ++slot) {
                        write_dram_bytes(runtime.api, dch, dst_base + uint64_t(slot) * stride,
                                         (const std::byte *)(poison.data()), ch_shard);
                    }
                }
            }

            const uint32_t cur_seq = seq;
            double verify_us = 0.0;
            const uint32_t verify_cycles =
                trigger_striped(seq++, q_bytes, src_base, dst_base, stride, mode | 1u, &verify_us);

            std::string fail_msg;
            std::vector<uint32_t> got(ch_shard / 4u);
            for (uint32_t r = 0; r < TT_QB2_CHIPS && fail_msg.empty(); ++r) {
                const uint32_t chip = ring.chip_order[r];
                for (uint32_t ch = 0; ch < 8u && fail_msg.empty(); ++ch) {
                    const uint32_t dch = chip * uint32_t(bh_dram_channels) + ch;
                    for (uint32_t src_r = 0; src_r < TT_QB2_CHIPS && fail_msg.empty(); ++src_r) {
                        if (src_r == r) {
                            continue;
                        }
                        runtime.api.pci_mem_rd_bytes(dram_addr(dch, dst_base + uint64_t(src_r) * stride), got.data(),
                                                     ch_shard);
                        const uint32_t exp_shard = sc.is_rs ? r : 0u;
                        for (uint32_t wi = 0; wi < ch_shard / 4u; ++wi) {
                            const uint32_t want = ((src_r + 1u) << 28) ^ (ch << 24) ^ (exp_shard << 20) ^
                                                  ((cur_seq & 0xFu) << 16) ^ (wi * 2654435761u);
                            if (got[wi] != want) {
                                char msg[160];
                                std::snprintf(msg, sizeof(msg), "r%u ch%u src_r%u word %u: got 0x%08x want 0x%08x", r,
                                              ch, src_r, wi, got[wi], want);
                                fail_msg = msg;
                                break;
                            }
                        }
                    }
                }
            }
            if (!fail_msg.empty()) {
                all_passed = false;
                std::printf("FAIL %-16s %s\n", sc.name, fail_msg.c_str());
                std::fflush(stdout);
                continue;
            }
            if (is_silicon && sc.burst > 1u) {
                trigger_striped(seq++, q_bytes, src_base, dst_base, stride, mode | 4u, nullptr);
                double burst_us = 0.0;
                const uint32_t burst_cycles =
                    trigger_striped(seq++, q_bytes, src_base, dst_base, stride, mode | sc.burst, &burst_us);
                const double us_per = burst_us / double(sc.burst);
                const double cyc_per = double(burst_cycles) / double(sc.burst);
                const double ms_96 = us_per * 96.0 / 1000.0;
                const double wire_bytes = sc.is_rs ? double(sc.total_bytes) : (3.0 * double(sc.total_bytes));
                const double gbs = wire_bytes / (us_per * 1e3);
                std::printf("PASS %-16s %7.2f us/coll | %6.2f ms/96blks | %6.2f GB/s wire | %8.0f cyc (burst=%u)\n",
                            sc.name, us_per, ms_96, gbs, cyc_per, sc.burst);
            } else {
                std::printf("PASS %-16s %u cycles (sim verify, P=%u B)\n", sc.name, verify_cycles, sc.total_bytes);
            }
            std::fflush(stdout);
        }

        stop_qb2_erisc1s(runtime.api, ring, is_silicon);
        ring_started = false;
        close_tt_firmware_runtime(runtime);
    } catch (...) {
        if (ring_started) {
            try {
                stop_qb2_erisc1s(runtime.api, ring, is_silicon);
            } catch (...) {
            }
        }
        abort_tt_firmware_runtime(runtime, mesh);
        throw;
    }
    return all_passed;
}

namespace {

std::vector<uint32_t> discover_active_tensix_cols(TtSimApi &api, size_t chip) {
    const size_t shard0 = chip * TtMeshConfig::tiles_per_chip;
    const auto reg = [&](uint32_t offset) { return read_u32(api, tile_reg_addr(shard0, 0xFFB20000u + offset)); };
    const auto translated_x = [&](uint32_t x) { return (reg(0x118u + x / 6u * 4u) >> (x % 6u * 5u)) & 31u; };
    const uint32_t harvested = reg(0x108u);
    std::vector<uint32_t> cols;
    for (uint32_t x : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 10u, 11u, 12u, 13u, 14u, 15u, 16u}) {
        const uint32_t phys = translated_x(x);
        if (phys < 1u || phys > 16u || phys == 8u || phys == 9u || (harvested & (1u << phys))) {
            continue;
        }
        cols.push_back(x);
    }
    return cols;
}

std::vector<std::pair<uint32_t, uint32_t>> contiguous_runs(const std::vector<uint32_t> &cols) {
    std::vector<std::pair<uint32_t, uint32_t>> runs;
    for (uint32_t x : cols) {
        if (!runs.empty() && runs.back().second + 1u == x) {
            runs.back().second = x;
        } else {
            runs.push_back({x, x});
        }
    }
    return runs;
}

uint32_t mm_dram_noc0_coord(uint32_t ch, uint32_t tile_y) {
    const uint32_t x = (ch < 4u) ? 17u : 18u;
    const uint32_t base_y = 12u + 3u * (ch % 4u);
    static constexpr uint32_t phys_rows[12] = {0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6};
    const uint32_t y0 = base_y + 0u;
    const uint32_t y2 = base_y + 2u;
    const uint32_t d0 =
        (tile_y >= phys_rows[y0 - 12u]) ? (tile_y - phys_rows[y0 - 12u]) : (phys_rows[y0 - 12u] - tile_y);
    const uint32_t d2 =
        (tile_y >= phys_rows[y2 - 12u]) ? (tile_y - phys_rows[y2 - 12u]) : (phys_rows[y2 - 12u] - tile_y);
    return x | ((d0 <= d2 ? y0 : y2) << 6);
}

uint32_t mm_dram_noc1_coord(uint32_t ch) {
    const uint32_t x = (ch < 4u) ? 17u : 18u;
    const uint32_t y = 12u + 3u * (ch % 4u) + 1u;
    return x | (y << 6);
}

void mm_open_l1(TtSimApi &api, size_t chip, uint32_t coord) {
    configure_bar0_window(api, chip, scratch_window, coord, 0);
}

void mm_open_reg(TtSimApi &api, size_t chip, uint32_t coord) {
    configure_bar0_window(api, chip, scratch_window, coord, tile_reg_window_base);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float unpack_bfp4_nibble(uint8_t nibble, uint8_t exp) {
    if (exp == 0u || (nibble & 7u) == 0u) {
        return 0.0f;
    }
    const float sign = (nibble & 8u) ? -1.0f : 1.0f;
    const int mant = nibble & 7u;
    return std::ldexp(sign * float(mant), int(exp) - 127 - 2);
}

float unpack_bfp8_byte(uint8_t byte, uint8_t exp) {
    if (exp == 0u || (byte & 0x7Fu) == 0u) {
        return 0.0f;
    }
    const float sign = (byte & 0x80u) ? -1.0f : 1.0f;
    const int mant = byte & 0x7Fu;
    return std::ldexp(sign * float(mant), int(exp) - 127 - 6);
}

std::string read_sysfs_line(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "r");
    if (!f) {
        return {};
    }
    char buf[128]{};
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    std::string s(buf, n);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
        s.pop_back();
    }
    return s;
}

std::string read_bh_hwmon_summary() {
    std::string out;
    double max_w = 0.0;
    double max_c = 0.0;
    int found_hw = 0;
    if (DIR *dir = opendir("/sys/class/hwmon")) {
        while (const dirent *ent = readdir(dir)) {
            if (std::strncmp(ent->d_name, "hwmon", 5) != 0) {
                continue;
            }
            const std::string base = std::string("/sys/class/hwmon/") + ent->d_name;
            if (read_sysfs_line(base + "/name") != "blackhole") {
                continue;
            }
            const std::string p_str = read_sysfs_line(base + "/power1_input");
            const std::string t_str = read_sysfs_line(base + "/temp1_input");
            if (!p_str.empty()) {
                max_w = std::max(max_w, std::stod(p_str) * 1e-6);
            }
            if (!t_str.empty()) {
                max_c = std::max(max_c, std::stod(t_str) * 1e-3);
            }
            ++found_hw;
        }
        closedir(dir);
    }
    int min_clk = INT32_MAX;
    int max_clk = 0;
    int found_clk = 0;
    for (int id = 0; id < 4; ++id) {
        const std::string c_str =
            read_sysfs_line("/sys/class/tenstorrent/tenstorrent!" + std::to_string(id) + "/tt_aiclk");
        if (!c_str.empty()) {
            const int clk = std::stoi(c_str);
            min_clk = std::min(min_clk, clk);
            max_clk = std::max(max_clk, clk);
            ++found_clk;
        }
    }
    char buf[128];
    if (found_hw > 0 && found_clk > 0) {
        std::snprintf(buf, sizeof(buf), " | max %.1fW %.1fC | aiclk %d-%dMHz", max_w, max_c, min_clk, max_clk);
        out = buf;
    } else if (found_hw > 0) {
        std::snprintf(buf, sizeof(buf), " | max %.1fW %.1fC", max_w, max_c);
        out = buf;
    } else if (found_clk > 0) {
        std::snprintf(buf, sizeof(buf), " | aiclk %d-%dMHz", min_clk, max_clk);
        out = buf;
    }
    return out;
}

} // namespace

bool run_qb2_mm_bench(TtFirmwareBackend backend, const char *sim_path, size_t chips, size_t repeat) {
    const bool is_silicon = backend == TtFirmwareBackend::silicon;
    const TtMeshConfig mesh{chips == 4 ? TtMeshConfig::max_chips * TtMeshConfig::tiles_per_chip
                                       : TtMeshConfig::tiles_per_chip};
    TtFirmwareRuntime runtime;
    open_tt_firmware_runtime(runtime, backend, sim_path, mesh);

    std::vector<std::vector<uint32_t>> chip_grid_coords(chips);
    std::vector<std::vector<uint32_t>> chip_cols(chips);
    std::vector<uint32_t> grid_rows_y;
    if (is_silicon) {
        grid_rows_y = {2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u};
    } else {
        grid_rows_y = {2u, 3u};
    }

    auto halt_all_mm_cores = [&]() {
        for (size_t chip = 0; chip < chips; ++chip) {
            for (uint32_t coord : chip_grid_coords[chip]) {
                mm_open_reg(runtime.api, chip, coord);
                write_u32(runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr), all_riscv_reset_bits);
            }
            if (!chip_grid_coords[chip].empty()) { // tt-strata Q-L U1-5: the resets land before any image write
                (void)read_u32(runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr));
            }
        }
    };

    bool all_passed = true;
    try {
        for (size_t chip = 0; chip < chips; ++chip) {
            auto cols = discover_active_tensix_cols(runtime.api, chip);
            if (!is_silicon) {
                if (cols.size() > 2u) {
                    cols.resize(2u);
                }
            } else if (cols.size() > TT_MM_MAX_COLS) {
                cols.resize(TT_MM_MAX_COLS);
            }
            chip_cols[chip] = cols;
            const auto runs = contiguous_runs(cols);
            std::printf("  chip %zu cols (%zu, %zu runs):", chip, cols.size(), runs.size());
            for (const auto &[rx0, rx1] : runs) {
                std::printf(" [%u..%u]", rx0, rx1);
            }
            std::printf("\n");
            for (uint32_t y : grid_rows_y) {
                for (uint32_t x : cols) {
                    chip_grid_coords[chip].push_back(x | (y << 6));
                }
            }
        }
        const uint32_t G_ROWS = uint32_t(grid_rows_y.size());
        const uint32_t G_COLS = uint32_t(chip_cols[0].size());
        std::printf("QB2 3-TRISC Matmul Bench: %zu chip(s), %ux%u = %u cores/chip (%u total cores)\n", chips, G_ROWS,
                    G_COLS, G_ROWS * G_COLS, uint32_t(chips) * G_ROWS * G_COLS);
        std::fflush(stdout);

        halt_all_mm_cores();
        const TtMmDesc zero_desc{};
        for (size_t chip = 0; chip < chips; ++chip) {
            for (uint32_t coord : chip_grid_coords[chip]) {
                mm_open_l1(runtime.api, chip, coord);
                write_brisc_image(runtime.api, qb2_scratch_l1_addr(chip, 0u), brisc_mm_program, uint32_t(sizeof(brisc_mm_program)));
                runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_MM_TRISC0_ADDR), trisc0_mm_program,
                                             sizeof(trisc0_mm_program));
                runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_MM_TRISC1_ADDR), trisc1_mm_program,
                                             sizeof(trisc1_mm_program));
                runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_MM_TRISC2_ADDR), trisc2_mm_program,
                                             sizeof(trisc2_mm_program));
                runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_MM_DESC_ADDR), &zero_desc, sizeof(zero_desc));
                read_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_MM_DESC_ADDR));

                mm_open_reg(runtime.api, chip, coord);
                write_u32(runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr),
                          all_riscv_reset_bits & ~brisc_soft_reset_bit);
            }
        }
        if (!is_silicon) {
            runtime.api.clock(50000);
        }

        struct MmCase {
            const char *name;
            uint32_t M;
            uint32_t K;
            uint32_t N;
            uint32_t step_faces;
            uint32_t w_format;
            uint32_t phases;
            uint32_t iters;
            bool verify;
            bool write_out;
        };
        std::vector<MmCase> cases;
        if (!is_silicon) {
            cases = {
                {"sim-BF16-HiFi2 sf=8 ", 128u, 256u, 128u, 8u, TT_MM_FMT_BF16, 2u, 1u, true, true},
                {"sim-BFP8-HiFi2 sf=8 ", 128u, 256u, 128u, 8u, TT_MM_FMT_BFP8, 2u, 1u, true, true},
                {"sim-BFP8-LoFi  sf=16", 128u, 512u, 128u, 16u, TT_MM_FMT_BFP8, 1u, 1u, true, true},
                {"sim-BFP4-LoFi  sf=32", 128u, 512u, 128u, 32u, TT_MM_FMT_BFP4, 1u, 1u, true, true},
                {"sim-MoE-down   sf=10", 128u, 160u, 128u, 10u, TT_MM_FMT_BFP4, 1u, 1u, true, true},
            };
        } else {
            const uint32_t mult = uint32_t(repeat);
            cases = {
                // Full 120-core verification across formats + Flash-Next MoE narrow-N and K=160 shapes:
                {"ver-BF16-HiFi2 sf=8 ", 640u, 256u, 768u, 8u, TT_MM_FMT_BF16, 2u, 1u, true, true},
                {"ver-BFP8-HiFi2 sf=16", 640u, 512u, 768u, 16u, TT_MM_FMT_BFP8, 2u, 1u, true, true},
                {"ver-BFP4-LoFi  sf=32", 640u, 1024u, 768u, 32u, TT_MM_FMT_BFP4, 1u, 1u, true, true},
                {"ver-MoE-320    sf=32", 640u, 512u, 320u, 32u, TT_MM_FMT_BFP4, 1u, 1u, true, true},
                {"ver-MoE-192    sf=32", 640u, 512u, 192u, 32u, TT_MM_FMT_BFP4, 1u, 1u, true, true},
                {"ver-MoE-downK  sf=10", 640u, 160u, 768u, 10u, TT_MM_FMT_BFP4, 1u, 1u, true, true},
                // Qwen3.8-Flash-Next TP4 prefill projections on 480 cores (timed bursts + live AICLK/power):
                {"2048x2560x4096 BFP8-LoFi  sf=16 noW", 2048u, 2560u, 4096u, 16u, TT_MM_FMT_BFP8, 1u, 100u * mult,
                 false, false},
                {"2048x2560x4096 BFP8-LoFi  sf=16    ", 2048u, 2560u, 4096u, 16u, TT_MM_FMT_BFP8, 1u, 100u * mult,
                 false, true},
                {"2048x2560x4096 BFP8-HiFi2 sf=16    ", 2048u, 2560u, 4096u, 16u, TT_MM_FMT_BFP8, 2u, 100u * mult,
                 false, true},
                {"2048x2560x3072 BFP8-LoFi  sf=16    ", 2048u, 2560u, 3072u, 16u, TT_MM_FMT_BFP8, 1u, 100u * mult,
                 false, true},
                {"2048x2560x2560 BFP8-LoFi  sf=16    ", 2048u, 2560u, 2560u, 16u, TT_MM_FMT_BFP8, 1u, 100u * mult,
                 false, true},
                {"2048x2560x4096 BFP4-LoFi  sf=32    ", 2048u, 2560u, 4096u, 32u, TT_MM_FMT_BFP4, 1u, 100u * mult,
                 false, true},
                // MoE TP4 shapes (moe_intermediate=640 -> 160/chip; fused gate+up = 320/chip = 5x64 blocks):
                {"2048x2560x320  MoE-GU BFP4 sf=32   ", 2048u, 2560u, 320u, 32u, TT_MM_FMT_BFP4, 1u, 100u * mult, false,
                 true},
                {"2048x2560x192  MoE-160p BFP4 sf=32 ", 2048u, 2560u, 192u, 32u, TT_MM_FMT_BFP4, 1u, 100u * mult, false,
                 true},
                {"256x2560x320   MoE-exp BFP4 sf=32  ", 256u, 2560u, 320u, 32u, TT_MM_FMT_BFP4, 1u, 100u * mult, false,
                 true},
                {"2048x160x2560  MoE-dn BFP4 sf=10   ", 2048u, 160u, 2560u, 10u, TT_MM_FMT_BFP4, 1u, 100u * mult, false,
                 true},
            };
        }

        uint32_t cmd_seq = 1u;
        constexpr uint32_t a_dram_base = 0x1000000u;
        constexpr uint32_t w_dram_base = 0x4000000u;
        constexpr uint32_t o_dram_base = 0x8000000u;

        for (const MmCase &mc : cases) {
            const uint32_t m_blocks = mc.M / 64u;
            const uint32_t n_blocks = mc.N / 64u;
            const uint32_t k_faces = mc.K / 16u;
            const uint32_t k_steps = k_faces / mc.step_faces;
            const uint32_t w_block_bytes = mm_w_block_bytes(mc.w_format, mc.step_faces);
            const uint32_t a_block_bytes = mc.step_faces * TT_MM_FACE_BYTES;

            const uint32_t m_per_row = (m_blocks + G_ROWS - 1u) / G_ROWS;
            const uint32_t n_per_col = std::max(1u, (n_blocks + G_COLS - 1u) / G_COLS);
            uint32_t mb = std::min(std::max(1u, m_per_row), 4u);
            uint32_t nb = std::min(n_per_col, 7u);
            auto l1_end = [&](uint32_t m_b, uint32_t n_b) {
                const uint32_t a_s = TT_MM_DATA_ADDR;
                const uint32_t w_s = a_s + 2u * m_b * a_block_bytes;
                const uint32_t p_s = (w_s + 2u * n_b * w_block_bytes + 63u) & ~63u;
                const uint32_t st_s = p_s + m_b * n_b * TT_MM_FP32_BLOCK_BYTES;
                return st_s + m_b * n_b * TT_MM_BF16_BLOCK_BYTES;
            };
            while (l1_end(mb, nb) > 0x17F000u) {
                if (mb > 1u && mb * 2u >= nb) {
                    --mb;
                } else if (nb > 1u) {
                    --nb;
                } else {
                    throw std::runtime_error("MM bench L1 layout exceeds 1.5 MB");
                }
            }
            const uint32_t m_macros = std::max(1u, (m_per_row + mb - 1u) / mb);
            const uint32_t n_macros = std::max(1u, (n_per_col + nb - 1u) / nb);

            const uint32_t a_slots = TT_MM_DATA_ADDR;
            const uint32_t w_slots = a_slots + 2u * mb * a_block_bytes;
            const uint32_t partials = (w_slots + 2u * nb * w_block_bytes + 63u) & ~63u;
            const uint32_t stages = partials + mb * nb * TT_MM_FP32_BLOCK_BYTES;

            std::vector<float> ref_a;
            std::vector<float> ref_w;
            if (mc.verify) {
                ref_a.resize(size_t(mc.M) * mc.K);
                ref_w.resize(size_t(mc.N) * mc.K);
                uint32_t rng = 0x12345678u ^ (cmd_seq * 2654435761u);
                auto next_f = [&]() {
                    rng = rng * 1664525u + 1013904223u;
                    return (float(int32_t(rng >> 8) - (1 << 23)) / float(1 << 23)) * 0.5f;
                };

                std::array<std::vector<uint8_t>, TT_MM_DRAM_CHANNELS> a_ch_buf;
                for (uint32_t mb_i = 0; mb_i < m_blocks; ++mb_i) {
                    const uint32_t ch = mb_i & 7u;
                    const uint32_t ch_b = mb_i >> 3;
                    const size_t need = size_t(ch_b + 1u) * k_steps * a_block_bytes;
                    if (a_ch_buf[ch].size() < need) {
                        a_ch_buf[ch].resize(need, 0u);
                    }
                    for (uint32_t ks = 0; ks < k_steps; ++ks) {
                        auto *dst = (uint16_t *)(a_ch_buf[ch].data() + size_t(ch_b * k_steps + ks) * a_block_bytes);
                        for (uint32_t f = 0; f < mc.step_faces; ++f) {
                            const uint32_t k0 = (ks * mc.step_faces + f) * 16u;
                            for (uint32_t r = 0; r < 64u; ++r) {
                                for (uint32_t c = 0; c < 16u; ++c) {
                                    const uint16_t b = fp32_to_bf16(next_f());
                                    dst[(f * 64u + r) * 16u + c] = b;
                                    ref_a[size_t(mb_i * 64u + r) * mc.K + k0 + c] = bf16_to_f32(b);
                                }
                            }
                        }
                    }
                }

                std::array<std::vector<uint8_t>, TT_MM_DRAM_CHANNELS> w_ch_buf;
                for (uint32_t nb_i = 0; nb_i < n_blocks; ++nb_i) {
                    const uint32_t ch = nb_i & 7u;
                    const uint32_t ch_b = nb_i >> 3;
                    const size_t need = size_t(ch_b + 1u) * k_steps * w_block_bytes;
                    if (w_ch_buf[ch].size() < need) {
                        w_ch_buf[ch].resize(need, 0u);
                    }
                    for (uint32_t ks = 0; ks < k_steps; ++ks) {
                        uint8_t *blk = w_ch_buf[ch].data() + size_t(ch_b * k_steps + ks) * w_block_bytes;
                        if (mc.w_format == TT_MM_FMT_BF16) {
                            auto *dst = (uint16_t *)(blk);
                            for (uint32_t f = 0; f < mc.step_faces; ++f) {
                                const uint32_t k0 = (ks * mc.step_faces + f) * 16u;
                                for (uint32_t fc = 0; fc < 4u; ++fc) {
                                    for (uint32_t ki = 0; ki < 16u; ++ki) {
                                        for (uint32_t ni = 0; ni < 16u; ++ni) {
                                            const uint16_t b = fp32_to_bf16(next_f());
                                            dst[((f * 4u + fc) * 16u + ki) * 16u + ni] = b;
                                            ref_w[size_t(nb_i * 64u + fc * 16u + ni) * mc.K + k0 + ki] = bf16_to_f32(b);
                                        }
                                    }
                                }
                            }
                        } else {
                            const uint32_t n_faces = 4u * mc.step_faces;
                            uint8_t *exp_ptr = blk;
                            uint8_t *dat_ptr = blk + n_faces * 16u;
                            for (uint32_t f = 0; f < mc.step_faces; ++f) {
                                const uint32_t k0 = (ks * mc.step_faces + f) * 16u;
                                for (uint32_t fc = 0; fc < 4u; ++fc) {
                                    const uint32_t z = f * 4u + fc;
                                    for (uint32_t ni = 0; ni < 16u; ++ni) {
                                        float vals[16];
                                        for (uint32_t ki = 0; ki < 16u; ++ki) {
                                            vals[ki] = next_f();
                                        }
                                        uint8_t exp = 0;
                                        if (mc.w_format == TT_MM_FMT_BFP4) {
                                            uint8_t *row_dat = dat_ptr + (z * 16u + ni) * 8u;
                                            pack_bfp4_section(vals, &exp, row_dat);
                                            exp_ptr[z * 16u + ni] = exp;
                                            for (uint32_t ki = 0; ki < 16u; ++ki) {
                                                const uint8_t nib =
                                                    (ki & 1u) ? (row_dat[ki / 2u] >> 4) : (row_dat[ki / 2u] & 0xFu);
                                                ref_w[size_t(nb_i * 64u + fc * 16u + ni) * mc.K + k0 + ki] =
                                                    unpack_bfp4_nibble(nib, exp);
                                            }
                                        } else {
                                            uint8_t *row_dat = dat_ptr + (z * 16u + ni) * 16u;
                                            pack_bfp8_section(vals, &exp, row_dat);
                                            exp_ptr[z * 16u + ni] = exp;
                                            for (uint32_t ki = 0; ki < 16u; ++ki) {
                                                ref_w[size_t(nb_i * 64u + fc * 16u + ni) * mc.K + k0 + ki] =
                                                    unpack_bfp8_byte(row_dat[ki], exp);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                for (size_t chip = 0; chip < chips; ++chip) {
                    for (uint32_t ch = 0; ch < TT_MM_DRAM_CHANNELS; ++ch) {
                        if (!a_ch_buf[ch].empty()) {
                            write_dram_bytes(runtime.api, uint32_t(chip * bh_dram_channels + ch), a_dram_base,
                                             (const std::byte *)(a_ch_buf[ch].data()), a_ch_buf[ch].size());
                        }
                        if (!w_ch_buf[ch].empty()) {
                            write_dram_bytes(runtime.api, uint32_t(chip * bh_dram_channels + ch), w_dram_base,
                                             (const std::byte *)(w_ch_buf[ch].data()), w_ch_buf[ch].size());
                        }
                    }
                }
            }

            const uint32_t go_seq = cmd_seq++;
            for (size_t chip = 0; chip < chips; ++chip) {
                const auto &cols = chip_cols[chip];
                const auto runs = contiguous_runs(cols);
                for (uint32_t r = 0; r < G_ROWS; ++r) {
                    const uint32_t y = grid_rows_y[r];
                    const uint32_t m_first = mm_split_first(m_blocks, G_ROWS, r);
                    const uint32_t m_count = mm_split_first(m_blocks, G_ROWS, r + 1u) - m_first;
                    const uint32_t a_sender = cols[r % G_COLS] | (y << 6);
                    for (uint32_t c = 0; c < G_COLS; ++c) {
                        const uint32_t x = cols[c];
                        const uint32_t coord = x | (y << 6);
                        const uint32_t n_first = mm_split_first(n_blocks, G_COLS, c);
                        const uint32_t n_count = mm_split_first(n_blocks, G_COLS, c + 1u) - n_first;
                        const uint32_t w_sender = x | (grid_rows_y[(c + G_ROWS / 2u) % G_ROWS] << 6);

                        TtMmDesc d{};
                        d.go = go_seq;
                        d.iters = mc.iters;
                        d.write_output = mc.write_out ? 1u : 0u;
                        d.row = r;
                        d.col = c;
                        d.rows = G_ROWS;
                        d.cols = G_COLS;
                        d.self = coord;
                        d.a_sender = a_sender;
                        d.w_sender = w_sender;
                        if (a_sender == coord && G_COLS > 1u) {
                            uint32_t ri = 0u;
                            for (const auto &[rx0, rx1] : runs) {
                                if (rx0 == rx1 && rx0 == x) {
                                    continue;
                                }
                                if (ri < 4u) {
                                    d.a_rects[ri++] = (rx0 << 12) | (y << 18) | rx1 | (y << 6);
                                }
                            }
                        }
                        if (w_sender == coord && G_ROWS > 1u) {
                            d.w_rect = (x << 12) | (grid_rows_y.back() << 18) | x | (grid_rows_y.front() << 6);
                        }
                        d.cast_reserve = is_silicon ? 0u : 0x100u;
                        d.m_blocks = m_blocks;
                        d.n_blocks = n_blocks;
                        d.k_faces = k_faces;
                        d.step_faces = mc.step_faces;
                        d.m_first = m_first;
                        d.m_count = m_count;
                        d.n_first = n_first;
                        d.n_count = n_count;
                        d.mb = mb;
                        d.nb = nb;
                        d.m_macros = m_macros;
                        d.n_macros = n_macros;
                        d.w_format = mc.w_format;
                        d.phases = mc.phases;
                        d.w_block_bytes = w_block_bytes;
                        d.a_slots = a_slots;
                        d.w_slots = w_slots;
                        d.partials = partials;
                        d.stages = stages;
                        d.a_dram_base = a_dram_base;
                        d.w_dram_base = w_dram_base;
                        d.o_dram_base = o_dram_base;
                        for (uint32_t ch = 0; ch < TT_MM_DRAM_CHANNELS; ++ch) {
                            d.dram_noc0[ch] = mm_dram_noc0_coord(ch, y);
                            d.dram_noc1[ch] = mm_dram_noc1_coord(ch);
                        }

                        mm_open_l1(runtime.api, chip, coord);
                        runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_MM_DESC_ADDR + 4u),
                                                     (const uint8_t *)(&d) + 4u, sizeof(d) - 4u);
                    }
                }
            }

            const auto t0 = std::chrono::steady_clock::now();
            for (size_t chip = 0; chip < chips; ++chip) {
                for (uint32_t coord : chip_grid_coords[chip]) {
                    mm_open_l1(runtime.api, chip, coord);
                    write_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_MM_DESC_ADDR), go_seq);
                }
            }

            uint32_t max_cycles = 0u;
            uint32_t min_starved = UINT32_MAX;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(mc.verify ? 5 : 60);
            std::string hwmon_mid;
            for (;;) {
                bool all_done = true;
                max_cycles = 0u;
                min_starved = UINT32_MAX;
                for (size_t chip = 0; chip < chips; ++chip) {
                    for (uint32_t coord : chip_grid_coords[chip]) {
                        mm_open_l1(runtime.api, chip, coord);
                        uint32_t hdr[4]{};
                        runtime.api.pci_mem_rd_bytes(qb2_scratch_l1_addr(chip, TT_MM_DESC_ADDR), hdr, sizeof(hdr));
                        if (hdr[1] != go_seq) {
                            all_done = false;
                        } else {
                            max_cycles = std::max(max_cycles, hdr[2]);
                            min_starved = std::min(min_starved, hdr[3]);
                        }
                    }
                }
                if (all_done) {
                    break;
                }
                if (is_silicon) {
                    if (hwmon_mid.empty() && mc.iters >= 50u) {
                        hwmon_mid = read_bh_hwmon_summary();
                    }
                    if (std::chrono::steady_clock::now() >= deadline) {
                        throw std::runtime_error("MM bench timed out on case " + std::string(mc.name));
                    }
                    usleep(100);
                } else {
                    runtime.api.clock(20000);
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            if (mc.verify) {
                double max_abs = 0.0;
                double sum_sq_err = 0.0;
                double sum_sq_ref = 0.0;
                std::vector<uint16_t> blk(64u * 64u);
                for (size_t chip = 0; chip < chips; ++chip) {
                    for (uint32_t gm = 0; gm < m_blocks; ++gm) {
                        for (uint32_t gn = 0; gn < n_blocks; ++gn) {
                            const uint32_t out_idx = gm * n_blocks + gn;
                            const uint32_t ch = out_idx & 7u;
                            const uint32_t ch_idx = out_idx >> 3;
                            runtime.api.pci_mem_rd_bytes(
                                dram_addr(uint32_t(chip * bh_dram_channels + ch),
                                          o_dram_base + uint64_t(ch_idx) * TT_MM_BF16_BLOCK_BYTES),
                                blk.data(), TT_MM_BF16_BLOCK_BYTES);
                            for (uint32_t fc = 0; fc < 4u; ++fc) {
                                for (uint32_t r = 0; r < 64u; ++r) {
                                    const float *arow = ref_a.data() + size_t(gm * 64u + r) * mc.K;
                                    for (uint32_t c = 0; c < 16u; ++c) {
                                        const uint32_t col = gn * 64u + fc * 16u + c;
                                        const float *wrow = ref_w.data() + size_t(col) * mc.K;
                                        float acc = 0.0f;
                                        for (uint32_t k = 0; k < mc.K; ++k) {
                                            acc += arow[k] * wrow[k];
                                        }
                                        const float got = bf16_to_f32(blk[(fc * 64u + r) * 16u + c]);
                                        const double err = double(got) - double(acc);
                                        max_abs = std::max(max_abs, std::abs(err));
                                        sum_sq_err += err * err;
                                        sum_sq_ref += double(acc) * double(acc);
                                    }
                                }
                            }
                        }
                    }
                }
                const double rel_rms = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
                const double tol = (mc.w_format == TT_MM_FMT_BFP8 && mc.phases == 1u) ? 0.05 : 0.01;
                const bool ok = rel_rms <= tol && std::isfinite(rel_rms);
                if (!ok) {
                    all_passed = false;
                    std::printf("  first4 got=[%.4f,%.4f,%.4f,%.4f] blk0=0x%04x,0x%04x\n", bf16_to_f32(blk[0]),
                                bf16_to_f32(blk[1]), bf16_to_f32(blk[2]), bf16_to_f32(blk[3]), blk[0], blk[1]);
                }
                std::printf("%s %-25s rel_rms=%.5f max_abs=%.4f cyc=%u\n", ok ? "PASS" : "FAIL", mc.name, rel_rms,
                            max_abs, max_cycles);
            } else {
                const double cyc_per = double(max_cycles) / double(mc.iters);
                const double ms_cyc = cyc_per / 1.35e6;
                const double ms_wall = wall_ms / double(mc.iters);
                const double tmacs = (double(mc.M) * double(mc.K) * double(mc.N) * 1e-12) / (ms_cyc * 1e-3);
                const double peak_tmacs = double(G_ROWS * G_COLS) * 2048.0 * 1.35e-3 / double(mc.phases);
                const double util = 100.0 * tmacs / peak_tmacs;
                const double starved_pct = 100.0 * double(min_starved) / std::max(double(max_cycles), 1.0);
                const std::string hw = hwmon_mid.empty() ? read_bh_hwmon_summary() : hwmon_mid;
                std::printf("PASS %-35s %6.3f ms (wall %6.3f) | %6.1f TMAC/s (%5.1f%%) | minStv %4.1f%%%s\n", mc.name,
                            ms_cyc, ms_wall, tmacs, util, starved_pct, hw.c_str());
            }
            std::fflush(stdout);
        }

        for (size_t chip = 0; chip < chips; ++chip) {
            for (uint32_t coord : chip_grid_coords[chip]) {
                mm_open_l1(runtime.api, chip, coord);
                write_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_MM_DESC_ADDR), TT_MM_CMD_STOP);
            }
        }
        if (is_silicon) {
            usleep(5000);
        } else {
            runtime.api.clock(10000);
        }
        halt_all_mm_cores();
        close_tt_firmware_runtime(runtime);
    } catch (...) {
        try {
            halt_all_mm_cores();
        } catch (...) {
        }
        abort_tt_firmware_runtime(runtime, mesh);
        throw;
    }
    return all_passed;
}

// ============================================================================
// TtQb2Session: reusable 1-chip / 4-chip QB2 device session
// ============================================================================

struct TtQb2Session::Impl {
    struct ActiveHostPin {
        uint32_t chip_id = 0u;
        uint8_t *va = nullptr;
        size_t mapped_bytes = 0u;
        bool pinned = false;
    };

    bool opened = false;
    bool is_silicon = false;
    bool erisc_running = false;
    bool erisc_fw_loaded = false;
    uint32_t dvfs_mhz = 0u;
    bool host_fmax_supported = true;
    bool is_p300_card = false;
    size_t num_chips = 0;
    TtMeshConfig mesh{};
    TtFirmwareRuntime runtime{};
    Qb2EthRing ring{};
    std::vector<TtQb2ChipGrid> grids;
    std::mutex pin_mu;
    std::vector<ActiveHostPin> active_pins;
};

TtQb2Session::TtQb2Session() : impl_(std::make_unique<Impl>()) {}

TtQb2Session::~TtQb2Session() {
    close();
}

void TtQb2Session::swap(TtQb2Session &other) noexcept {
    std::swap(impl_, other.impl_);
}

void TtQb2Session::open(TtFirmwareBackend backend, const char *sim_path, size_t num_chips) {
    close();
    if (num_chips != 1u && num_chips != 4u) {
        throw std::runtime_error("TtQb2Session requires 1 or 4 chips");
    }
    impl_->is_silicon = (backend == TtFirmwareBackend::silicon);
    impl_->num_chips = num_chips;
    impl_->mesh = TtMeshConfig{num_chips == 4u ? TtMeshConfig::max_chips * TtMeshConfig::tiles_per_chip
                                               : TtMeshConfig::tiles_per_chip};
    open_tt_firmware_runtime(impl_->runtime, backend, sim_path, impl_->mesh);
    impl_->opened = true;
    if (impl_->is_silicon) {
        arm_shard0_reset_on_close();
    }
    impl_->dvfs_mhz = 0u;
    impl_->host_fmax_supported = true;
    impl_->is_p300_card = false;
    if (impl_->is_silicon && impl_->runtime.chip_count > 0u) {
        for (size_t c = 0; c < impl_->runtime.chip_count; ++c) {
            std::string card_type;
            if (read_silicon_card_type(impl_->runtime.devices[c].device_id, card_type) &&
                card_type.rfind("p300", 0) == 0) {
                impl_->is_p300_card = true;
            }
        }
    }
    try {
        if (num_chips == 4u) {
            impl_->ring = discover_qb2_eth_ring(impl_->runtime.api, impl_->is_silicon);
        } else {
            impl_->ring = Qb2EthRing{};
            impl_->ring.chip_order[0] = 0u;
        }

        const std::vector<uint32_t> grid_rows = impl_->is_silicon
                                                    ? std::vector<uint32_t>{2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u}
                                                    : std::vector<uint32_t>{2u, 3u};

        impl_->grids.resize(num_chips);
        for (size_t r = 0; r < num_chips; ++r) {
            const uint32_t chip = impl_->ring.chip_order[r];
            TtQb2ChipGrid &g = impl_->grids[r];
            g.chip_id = chip;
            auto cols = discover_active_tensix_cols(impl_->runtime.api, chip);
            if (!impl_->is_silicon) {
                if (cols.size() > 4u) {
                    cols.resize(4u);
                }
            } else if (cols.size() > 12u) {
                cols.resize(12u);
            }
            g.cols = cols;
            g.rows = grid_rows;
            g.col_runs = contiguous_runs(cols);
            g.coords.clear();
            for (uint32_t y : g.rows) {
                for (uint32_t x : g.cols) {
                    g.coords.push_back(x | (y << 6));
                }
            }
            if (num_chips == 4u) {
                for (uint32_t dir = 0; dir < 2u; ++dir) {
                    for (uint32_t l = 0; l < TT_QB2_ETH_LINKS; ++l) {
                        g.eth_coords[dir * TT_QB2_ETH_LINKS + l] = TT_ETH_COORD(impl_->ring.channels[r][dir][l]);
                    }
                }
            }
        }
    } catch (...) {
        close();
        throw;
    }
}

void TtQb2Session::close() {
    if (!impl_ || !impl_->opened) {
        return;
    }
    try {
        apply_dvfs(0u, false);
    } catch (...) {
    }
    try {
        stop_erisc1();
    } catch (...) {
    }
    try {
        hold_all_brisc();
    } catch (...) {
    }
    // Unpin any remaining host arenas AFTER holding all BRISC cores + 10 ms PCIe read drain, BEFORE closing fds.
    {
        std::vector<Impl::ActiveHostPin> pins;
        {
            std::lock_guard<std::mutex> lk(impl_->pin_mu);
            pins.swap(impl_->active_pins);
        }
        bool any_pinned = false;
        for (const auto &p : pins) {
            if (p.pinned) {
                any_pinned = true;
                break;
            }
        }
        if (any_pinned) {
            usleep(10000);
        }
        for (const auto &p : pins) {
            if (p.pinned && impl_->is_silicon && p.chip_id < impl_->runtime.chip_count &&
                impl_->runtime.devices[p.chip_id].fd >= 0) {
                tenstorrent_unpin_pages unpin{};
                unpin.in.virtual_address = uint64_t(uintptr_t(p.va));
                unpin.in.size = p.mapped_bytes;
                if (ioctl(impl_->runtime.devices[p.chip_id].fd, TENSTORRENT_IOCTL_UNPIN_PAGES, &unpin) != 0) {
                    std::fprintf(stderr, "TtQb2Session::close: UNPIN_PAGES chip %u failed: %s\n", p.chip_id,
                                 std::strerror(errno));
                }
            }
            if (p.va && p.mapped_bytes > 0u) {
                munmap(p.va, p.mapped_bytes);
            }
        }
    }
    try {
        close_tt_firmware_runtime(impl_->runtime);
    } catch (...) {
        abort_tt_firmware_runtime(impl_->runtime, impl_->mesh);
    }
    impl_->opened = false;
    impl_->erisc_fw_loaded = false;
    impl_->dvfs_mhz = 0u;
    impl_->host_fmax_supported = true;
    impl_->is_p300_card = false;
    impl_->grids.clear();
}

bool TtQb2Session::is_silicon() const {
    return impl_->is_silicon;
}

bool TtQb2Session::is_p300_card() const {
    return impl_->is_p300_card;
}

void TtQb2Session::apply_dvfs(uint32_t target_mhz, bool wait_settled) {
    if (target_mhz >= 1350u) {
        target_mhz = 0u;
    }
    if (!impl_->opened || !impl_->is_silicon) {
        impl_->dvfs_mhz = target_mhz;
        return;
    }
    if (target_mhz == impl_->dvfs_mhz) {
        return;
    }
    const uint32_t prev_mhz = impl_->dvfs_mhz;
    if (target_mhz == 0u) {
        if (prev_mhz > 800u) {
            for (size_t c = 0; c < impl_->runtime.chip_count; ++c) {
                (void)set_silicon_host_fmax(impl_->runtime.devices[c].fd, 0u);
            }
        }
        if (prev_mhz == 800u) {
            for (size_t c = 0; c < impl_->runtime.chip_count; ++c) {
                if (impl_->runtime.devices[c].fd >= 0) {
                    set_silicon_power(impl_->runtime.devices[c].fd, kTtPowerActive);
                }
            }
        }
        impl_->dvfs_mhz = 0u;
        return;
    }
    if (target_mhz > 800u && impl_->host_fmax_supported) {
        if (prev_mhz == 800u) {
            for (size_t c = 0; c < impl_->runtime.chip_count; ++c) {
                if (impl_->runtime.devices[c].fd >= 0) {
                    set_silicon_power(impl_->runtime.devices[c].fd, kTtPowerActive);
                }
            }
        }
        bool all_ok = true;
        for (size_t c = 0; c < impl_->runtime.chip_count; ++c) {
            if (!set_silicon_host_fmax(impl_->runtime.devices[c].fd, target_mhz)) {
                all_ok = false;
            }
        }
        if (all_ok) {
            impl_->dvfs_mhz = target_mhz;
        } else {
            // Firmware without TT_SMC_MSG_SET_ASIC_HOST_FMAX (0x23): clear partial state and fall back to Path A.
            impl_->host_fmax_supported = false;
            for (size_t c = 0; c < impl_->runtime.chip_count; ++c) {
                (void)set_silicon_host_fmax(impl_->runtime.devices[c].fd, 0u);
            }
            target_mhz = 800u;
        }
    }
    if (target_mhz <= 800u) {
        if (prev_mhz > 800u) {
            for (size_t c = 0; c < impl_->runtime.chip_count; ++c) {
                (void)set_silicon_host_fmax(impl_->runtime.devices[c].fd, 0u);
            }
        }
        if (prev_mhz != 800u) {
            for (size_t c = 0; c < impl_->runtime.chip_count; ++c) {
                if (impl_->runtime.devices[c].fd >= 0) {
                    set_silicon_power(impl_->runtime.devices[c].fd,
                                      TT_POWER_FLAG_MRISC_PHY_WAKEUP | TT_POWER_FLAG_TENSIX_ENABLE);
                }
            }
        }
        impl_->dvfs_mhz = 800u;
    }
    const uint32_t eff_mhz = impl_->dvfs_mhz;
    const bool lowering = (eff_mhz > 0u && (prev_mhz == 0u || eff_mhz < prev_mhz));
    if (wait_settled && lowering) {
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(8)) {
            bool all_settled = true;
            for (size_t c = 0; c < impl_->runtime.chip_count; ++c) {
                uint32_t cur = 0u;
                if (!get_silicon_live_aiclk(impl_->runtime.devices[c].fd, cur)) {
                    // Older firmware without GET_AICLK (0x34): allow 4 ms for PLL ramp-down.
                    usleep(4000);
                    return;
                }
                if (cur > eff_mhz + 25u) {
                    all_settled = false;
                    break;
                }
            }
            if (all_settled) {
                return;
            }
            usleep(100);
        }
    }
}

uint32_t TtQb2Session::dvfs_mhz() const {
    return impl_->dvfs_mhz;
}

size_t TtQb2Session::num_chips() const {
    return impl_->num_chips;
}

const TtQb2ChipGrid &TtQb2Session::grid(size_t r) const {
    return impl_->grids.at(r);
}

uint32_t TtQb2Session::pcie_root_coord(size_t r) const {
    const uint32_t chip = impl_->grids.at(r).chip_id;
    return worker_coord(chip, 0u);
}

uint64_t TtQb2Session::peer_bar(size_t src_r, size_t dst_r) const {
    const uint32_t src = impl_->grids.at(src_r).chip_id;
    const uint32_t dst = impl_->grids.at(dst_r).chip_id;
    return (src == dst) ? 0ull : impl_->runtime.peer_bars[src][dst];
}

void TtQb2Session::boot_erisc1(const uint32_t *lead_coords, uint32_t done_base_addr) {
    if (impl_->num_chips != 4u) {
        return;
    }
    start_qb2_erisc1s(impl_->runtime.api, impl_->ring, lead_coords, done_base_addr, impl_->erisc_fw_loaded);
    impl_->erisc_fw_loaded = true;
    impl_->erisc_running = true;
}

void TtQb2Session::stop_erisc1() {
    if (!impl_->erisc_running) {
        return;
    }
    stop_qb2_erisc1s(impl_->runtime.api, impl_->ring, impl_->is_silicon);
    impl_->erisc_running = false;
}

void TtQb2Session::hold_all_brisc() {
    for (size_t r = 0; r < impl_->grids.size(); ++r) {
        const uint32_t chip = impl_->grids[r].chip_id;
        for (uint32_t coord : impl_->grids[r].coords) {
            mm_open_reg(impl_->runtime.api, chip, coord);
            write_u32(impl_->runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr), all_riscv_reset_bits);
        }
        if (!impl_->grids[r].coords.empty()) { // tt-strata Q-L U1-5: the resets land before any image write (as fast_boot_image)
            (void)read_u32(impl_->runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr));
        }
    }
}

void TtQb2Session::load_brisc_program(size_t r, const uint8_t *elf_bin, size_t elf_size) {
    const uint32_t chip = impl_->grids.at(r).chip_id;
    for (uint32_t coord : impl_->grids[r].coords) {
        mm_open_l1(impl_->runtime.api, chip, coord);
        write_brisc_image(impl_->runtime.api, qb2_scratch_l1_addr(chip, 0u), elf_bin, uint32_t(elf_size));
    }
}

void TtQb2Session::load_l1_all_cores(size_t r, uint32_t l1_addr, const void *data, size_t bytes) {
    const uint32_t chip = impl_->grids.at(r).chip_id;
    for (uint32_t coord : impl_->grids[r].coords) {
        mm_open_l1(impl_->runtime.api, chip, coord);
        impl_->runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, l1_addr), data, uint32_t(bytes));
    }
}

void TtQb2Session::multicast_l1(size_t r, uint32_t l1_addr, const void *data, size_t bytes) {
    if (bytes == 0u) {
        return;
    }
    const TtQb2ChipGrid &g = impl_->grids.at(r);
    const uint32_t chip = g.chip_id;
    const auto row_runs = contiguous_runs(g.rows);
    for (const auto &[y0, y1] : row_runs) {
        for (const auto &[x0, x1] : g.col_runs) {
            configure_bar0_multicast(impl_->runtime.api, chip, scratch_window, x0 | (y0 << 6), x1 | (y1 << 6));
            impl_->runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, l1_addr), data, uint32_t(bytes));
        }
    }
}

void TtQb2Session::release_all_brisc() {
    for (size_t r = 0; r < impl_->grids.size(); ++r) {
        const uint32_t chip = impl_->grids[r].chip_id;
        for (uint32_t coord : impl_->grids[r].coords) {
            mm_open_reg(impl_->runtime.api, chip, coord);
            write_u32(impl_->runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr),
                      all_riscv_reset_bits & ~brisc_soft_reset_bit);
        }
    }
}

void TtQb2Session::fast_boot_image(const uint8_t *brisc_bin, size_t brisc_size, uint32_t sync_zero_addr,
                                   size_t sync_zero_bytes, uint32_t cfg_addr, size_t cfg_bytes,
                                   const std::vector<std::vector<uint32_t>> &core_coords,
                                   const std::vector<std::vector<uint8_t>> &per_chip_cfgs, uint32_t root_zero_addr,
                                   size_t root_zero_bytes, uint32_t root_u32_zero_addr,
                                   const uint32_t *erisc_lead_coords, uint32_t erisc_done_base, uint32_t tr0_addr,
                                   const uint8_t *tr0_bin, size_t tr0_size, uint32_t tr1_addr, const uint8_t *tr1_bin,
                                   size_t tr1_size, uint32_t tr2_addr, const uint8_t *tr2_bin, size_t tr2_size) {
    if (brisc_size < 4u) {
        throw std::runtime_error("fast_boot_image: empty BRISC binary");
    }
    const size_t brisc_pad_sz = (brisc_size + 3u) & ~size_t(3u);
    if (cfg_addr > 0u && brisc_pad_sz > cfg_addr) {
        throw std::runtime_error("fast_boot_image: BRISC binary exceeds cfg_addr");
    }
    std::vector<uint8_t> brisc_pad(brisc_pad_sz, 0u);
    std::memcpy(brisc_pad.data(), brisc_bin, brisc_size);
    const uint32_t last_off = uint32_t(brisc_pad_sz - 4u);
    uint32_t last_word = 0u;
    std::memcpy(&last_word, brisc_pad.data() + last_off, 4u);
    const uint32_t poison = ~last_word;
    const size_t nc = impl_->grids.size();
    const bool is_sil = impl_->is_silicon;
    const std::vector<uint8_t> zeros(sync_zero_bytes, 0u);
    const std::vector<uint8_t> root_zeros(root_zero_bytes, 0u);
    const size_t bss_bytes = (cfg_addr > brisc_pad_sz) ? std::min<size_t>(cfg_addr - brisc_pad_sz, 2048u) : 0u;
    const std::vector<uint8_t> bss_zeros(bss_bytes, 0u);
    std::vector<uint8_t> tr0_pad, tr1_pad, tr2_pad;
    if (tr0_bin && tr0_size > 0u) {
        tr0_pad.assign(TT_MM_TRISC_SLOT_BYTES, 0u);
        std::memcpy(tr0_pad.data(), tr0_bin, std::min<size_t>(tr0_size, TT_MM_TRISC_SLOT_BYTES));
    }
    if (tr1_bin && tr1_size > 0u) {
        tr1_pad.assign(TT_MM_TRISC_SLOT_BYTES, 0u);
        std::memcpy(tr1_pad.data(), tr1_bin, std::min<size_t>(tr1_size, TT_MM_TRISC_SLOT_BYTES));
    }
    if (tr2_bin && tr2_size > 0u) {
        tr2_pad.assign(TT_MM_TRISC_SLOT_BYTES, 0u);
        std::memcpy(tr2_pad.data(), tr2_bin, std::min<size_t>(tr2_size, TT_MM_TRISC_SLOT_BYTES));
    }

    // Stop any running ERISC1 before tearing down / switching BRISC images.
    if (impl_->erisc_running) {
        stop_erisc1();
    }

    // Phase 1: Hold ALL cores across ALL chips in reset + readback fence + poison ALL grid cores + zero root scratch.
    run_chips_parallel(nc, is_sil, [&](size_t r) {
        const TtQb2ChipGrid &g = impl_->grids.at(r);
        const uint32_t chip = g.chip_id;
        for (uint32_t coord : g.coords) {
            mm_open_reg(impl_->runtime.api, chip, coord);
            write_u32(impl_->runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr), all_riscv_reset_bits);
        }
        if (!g.coords.empty()) {
            (void)read_u32(impl_->runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr));
        }
        // Poison EVERY active grid core (including all multicast rectangle corners on harvested/truncated grids!).
        multicast_l1(r, last_off, &poison, 4u);
        if (root_zero_bytes > 0u) {
            impl_->runtime.api.pci_mem_wr_bytes(chip_bars(chip).bar0 + root_zero_addr, root_zeros.data(),
                                                uint32_t(root_zero_bytes));
        }
        if (root_u32_zero_addr != 0u) {
            write_u32(impl_->runtime.api, chip_bars(chip).bar0 + root_u32_zero_addr, 0u);
        }
    });

    // Phase 2: Strictly-ordered BAR0 multicast (ONE TLB config per rectangle: cfg[0] common tail -> sync -> bss -> TRISCs -> BRISC LAST),
    // verify poisoned tail landed, then unicast ONLY the differing prefix of per-core Config (`diff_end << cfg_bytes`)!
    run_chips_parallel(nc, is_sil, [&](size_t r) {
        const TtQb2ChipGrid &g = impl_->grids.at(r);
        const uint32_t chip = g.chip_id;
        const auto &coords = core_coords.at(r);
        const auto &cfgs = per_chip_cfgs.at(r);
        size_t diff_end = 0u;
        if (cfg_bytes > 0u && !coords.empty()) {
            for (size_t i = 1u; i < coords.size(); ++i) {
                for (size_t b = cfg_bytes; b > diff_end; --b) {
                    if (cfgs[i * cfg_bytes + b - 1u] != cfgs[b - 1u]) {
                        diff_end = b;
                        break;
                    }
                }
            }
            diff_end = std::min(cfg_bytes, (diff_end + 7u) & ~size_t(7u));
        }
        const auto row_runs = contiguous_runs(g.rows);
        for (const auto &[y0, y1] : row_runs) {
            for (const auto &[x0, x1] : g.col_runs) {
                configure_bar0_multicast(impl_->runtime.api, chip, scratch_window, x0 | (y0 << 6), x1 | (y1 << 6));
                if (cfg_bytes > 0u && !coords.empty()) {
                    impl_->runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, cfg_addr), cfgs.data(),
                                                        uint32_t(cfg_bytes));
                }
                if (sync_zero_bytes > 0u) {
                    impl_->runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, sync_zero_addr), zeros.data(),
                                                        uint32_t(sync_zero_bytes));
                }
                if (bss_bytes > 0u) {
                    impl_->runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, uint32_t(brisc_pad_sz)),
                                                        bss_zeros.data(), uint32_t(bss_bytes));
                }
                if (!tr0_pad.empty()) {
                    impl_->runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, tr0_addr), tr0_pad.data(),
                                                        uint32_t(tr0_pad.size()));
                }
                if (!tr1_pad.empty()) {
                    impl_->runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, tr1_addr), tr1_pad.data(),
                                                        uint32_t(tr1_pad.size()));
                }
                if (!tr2_pad.empty()) {
                    impl_->runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, tr2_addr), tr2_pad.data(),
                                                        uint32_t(tr2_pad.size()));
                }
                write_brisc_image(impl_->runtime.api, qb2_scratch_l1_addr(chip, 0u), brisc_pad.data(), uint32_t(brisc_pad_sz));
            }
        }
        for (const auto &[y0, y1] : row_runs) {
            for (const auto &[x0, x1] : g.col_runs) {
                const uint32_t corners[4] = {x0 | (y0 << 6), x1 | (y0 << 6), x0 | (y1 << 6), x1 | (y1 << 6)};
                for (uint32_t coord : corners) {
                    mm_open_l1(impl_->runtime.api, chip, coord);
                    bool ok = false;
                    for (uint32_t poll = 0u; poll < 100000u; ++poll) {
                        if (read_u32(impl_->runtime.api, qb2_scratch_l1_addr(chip, last_off)) == last_word) {
                            ok = true;
                            break;
                        }
                    }
                    if (!ok) {
                        throw std::runtime_error("fast_boot_image: multicast BRISC binary did not land on chip " +
                                                 std::to_string(r) + " coord " + std::to_string(coord));
                    }
                }
            }
        }
        if (diff_end > 0u) {
            for (size_t i = 1u; i < coords.size(); ++i) {
                mm_open_l1(impl_->runtime.api, chip, coords[i]);
                impl_->runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, cfg_addr), cfgs.data() + i * cfg_bytes,
                                                    uint32_t(diff_end));
            }
            if (coords.size() > 1u) {
                (void)read_u32(impl_->runtime.api, qb2_scratch_l1_addr(chip, cfg_addr));
            }
        }
    });

    // Phase 3: Boot ERISC1 (if requested on 4 chips) BEFORE releasing BRISC, then release active BRISCs!
    if (erisc_lead_coords && nc == 4u) {
        boot_erisc1(erisc_lead_coords, erisc_done_base);
    }
    run_chips_parallel(nc, is_sil, [&](size_t r) {
        const uint32_t chip = impl_->grids.at(r).chip_id;
        const auto &coords = core_coords.at(r);
        for (uint32_t coord : coords) {
            mm_open_reg(impl_->runtime.api, chip, coord);
            write_u32(impl_->runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr),
                      all_riscv_reset_bits & ~brisc_soft_reset_bit);
        }
    });
}

void TtQb2Session::fast_reset_release_brisc(const uint32_t *erisc_lead_coords, uint32_t erisc_done_base) {
    const size_t nc = impl_->grids.size();
    const bool is_sil = impl_->is_silicon;
    if (impl_->erisc_running) {
        stop_erisc1();
    }
    run_chips_parallel(nc, is_sil, [&](size_t r) {
        const TtQb2ChipGrid &g = impl_->grids.at(r);
        const uint32_t chip = g.chip_id;
        for (uint32_t coord : g.coords) {
            mm_open_reg(impl_->runtime.api, chip, coord);
            write_u32(impl_->runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr), all_riscv_reset_bits);
        }
        if (!g.coords.empty()) {
            (void)read_u32(impl_->runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr));
        }
    });
    if (erisc_lead_coords && nc == 4u) {
        boot_erisc1(erisc_lead_coords, erisc_done_base);
    }
    run_chips_parallel(nc, is_sil, [&](size_t r) {
        const TtQb2ChipGrid &g = impl_->grids.at(r);
        const uint32_t chip = g.chip_id;
        for (uint32_t coord : g.coords) {
            mm_open_reg(impl_->runtime.api, chip, coord);
            write_u32(impl_->runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr),
                      all_riscv_reset_bits & ~brisc_soft_reset_bit);
        }
    });
}

void TtQb2Session::write_l1(size_t r, uint32_t coord, uint32_t addr, const void *data, size_t bytes) {
    const uint32_t chip = impl_->grids.at(r).chip_id;
    mm_open_l1(impl_->runtime.api, chip, coord);
    impl_->runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, addr), data, uint32_t(bytes));
}

void TtQb2Session::read_l1(size_t r, uint32_t coord, uint32_t addr, void *data, size_t bytes) {
    const uint32_t chip = impl_->grids.at(r).chip_id;
    mm_open_l1(impl_->runtime.api, chip, coord);
    impl_->runtime.api.pci_mem_rd_bytes(qb2_scratch_l1_addr(chip, addr), data, uint32_t(bytes));
}

void TtQb2Session::write_l1_u32(size_t r, uint32_t coord, uint32_t addr, uint32_t value) {
    write_l1(r, coord, addr, &value, sizeof(value));
}

uint32_t TtQb2Session::read_l1_u32(size_t r, uint32_t coord, uint32_t addr) {
    uint32_t value = 0;
    read_l1(r, coord, addr, &value, sizeof(value));
    return value;
}

void TtQb2Session::write_root_l1(size_t r, uint32_t addr, const void *data, size_t bytes) {
    const uint32_t chip = impl_->grids.at(r).chip_id;
    impl_->runtime.api.pci_mem_wr_bytes(chip_bars(chip).bar0 + addr, data, uint32_t(bytes));
}

void TtQb2Session::read_root_l1(size_t r, uint32_t addr, void *data, size_t bytes) {
    const uint32_t chip = impl_->grids.at(r).chip_id;
    impl_->runtime.api.pci_mem_rd_bytes(chip_bars(chip).bar0 + addr, data, uint32_t(bytes));
}

void TtQb2Session::write_root_l1_u32(size_t r, uint32_t addr, uint32_t value) {
    write_root_l1(r, addr, &value, sizeof(value));
}

uint32_t TtQb2Session::read_root_l1_u32(size_t r, uint32_t addr) {
    uint32_t value = 0;
    read_root_l1(r, addr, &value, sizeof(value));
    return value;
}

void TtQb2Session::write_dram(size_t r, uint32_t ch, uint64_t offset, const void *data, size_t bytes) {
    const uint32_t chip = impl_->grids.at(r).chip_id;
    write_dram_bytes(impl_->runtime.api, uint32_t(chip * bh_dram_channels + ch), offset, (const std::byte *)data,
                     bytes);
}

void TtQb2Session::read_dram(size_t r, uint32_t ch, uint64_t offset, void *data, size_t bytes) {
    const uint32_t chip = impl_->grids.at(r).chip_id;
    const uint32_t channel = uint32_t(chip * bh_dram_channels + ch);
    constexpr uint64_t chunk_size = 64ull * 1024 * 1024;
    uint64_t copied = 0;
    while (copied < bytes) {
        const uint64_t remaining = bytes - copied;
        const uint32_t chunk = uint32_t(std::min(remaining, chunk_size));
        impl_->runtime.api.pci_mem_rd_bytes(dram_addr(channel, offset + copied), (std::byte *)data + copied, chunk);
        copied += chunk;
    }
}

namespace {

constexpr size_t qb2_host_pin_align = 2ull << 20;
constexpr uint64_t qb2_host_pin_headroom_bytes = 64ull << 30;

uint64_t qb2_meminfo_kib(const char *key) {
    std::FILE *f = std::fopen("/proc/meminfo", "r");
    if (!f) {
        throw std::runtime_error("TtQb2Session: cannot read /proc/meminfo");
    }
    char line[256];
    uint64_t kib = 0u;
    bool found = false;
    const size_t n = std::strlen(key);
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, key, n) == 0 && line[n] == ':') {
            kib = std::strtoull(line + n + 1, nullptr, 10);
            found = true;
            break;
        }
    }
    std::fclose(f);
    if (!found) {
        throw std::runtime_error(std::string("TtQb2Session: no ") + key + " in /proc/meminfo");
    }
    return kib;
}

long qb2_smaps_thp_kib(const void *va) {
    std::FILE *f = std::fopen("/proc/self/smaps", "r");
    if (!f) {
        return -1;
    }
    char line[512];
    bool inside = false;
    long kib = -1;
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long lo = 0, hi = 0;
        if (std::sscanf(line, "%lx-%lx ", &lo, &hi) == 2) {
            inside = uintptr_t(va) >= lo && uintptr_t(va) < hi;
        } else if (inside && std::strncmp(line, "AnonHugePages:", 14) == 0) {
            kib = std::atol(line + 14);
            break;
        }
    }
    std::fclose(f);
    return kib;
}

// Free >= 2 MiB (order 9 + order 10) contiguous buddy blocks in Normal zone from /proc/buddyinfo.
// Under defrag=[madvise], requesting MADV_HUGEPAGE beyond available order-9/10 blocks triggers synchronous
// direct compaction across threads and can trip systemd-oomd (>50% PSI for >20s); fall back to 4 KiB pages
// when contiguous huge-page supply is below the arena's need + headroom (identical 7.16 GB/s streaming in B0).
uint64_t qb2_buddy_huge_bytes() {
    std::FILE *f = std::fopen("/proc/buddyinfo", "r");
    if (!f) {
        return 0u;
    }
    char line[512];
    uint64_t total_2m = 0u;
    while (std::fgets(line, sizeof(line), f)) {
        const char *p = std::strstr(line, "Normal");
        if (!p) {
            continue;
        }
        p += 6;
        unsigned long ord[11]{};
        int n = 0;
        while (n < 11) {
            while (*p == ' ' || *p == '\t') ++p;
            if (*p < '0' || *p > '9') break;
            char *end = nullptr;
            ord[n++] = std::strtoul(p, &end, 10);
            p = end;
        }
        if (n >= 10) {
            total_2m += uint64_t(ord[9]);
        }
        if (n >= 11) {
            total_2m += uint64_t(ord[10]) * 2u;
        }
    }
    std::fclose(f);
    return total_2m << 21; // * 2 MiB
}

uint8_t *qb2_alloc_aligned_2m(size_t mapped_bytes, uint64_t reserve_bytes) {
    const size_t raw_bytes = mapped_bytes + qb2_host_pin_align;
    void *raw = mmap(nullptr, raw_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        throw std::runtime_error("TtQb2Session: mmap(" + std::to_string(mapped_bytes >> 20) +
                                 " MiB) failed: " + std::strerror(errno));
    }
    const uintptr_t lo = uintptr_t(raw);
    const uintptr_t base = (lo + qb2_host_pin_align - 1u) & ~uintptr_t(qb2_host_pin_align - 1u);
    if (base > lo) {
        munmap(raw, base - lo);
    }
    if (base + mapped_bytes < lo + raw_bytes) {
        munmap((void *)(base + mapped_bytes), lo + raw_bytes - base - mapped_bytes);
    }
    auto *va = (uint8_t *)base;
    const uint64_t huge_avail = qb2_buddy_huge_bytes();
    const uint64_t need_huge = std::max<uint64_t>(uint64_t(mapped_bytes), reserve_bytes) + (8ull << 30);
    if (huge_avail >= need_huge) {
        (void)madvise(va, mapped_bytes, MADV_HUGEPAGE);
    } else {
        (void)madvise(va, mapped_bytes, MADV_NOHUGEPAGE);
    }
    if (madvise(va, mapped_bytes, MADV_DONTFORK) != 0) {
        const int err = errno;
        munmap(va, mapped_bytes);
        throw std::runtime_error("TtQb2Session: madvise(MADV_DONTFORK) failed: " + std::string(std::strerror(err)));
    }
    return va;
}

} // namespace

uint64_t TtQb2Session::mem_available_kib() {
    return qb2_meminfo_kib("MemAvailable");
}

PinnedHostArena TtQb2Session::alloc_host_arena(size_t r, size_t bytes, size_t total_reserve_bytes) {
    if (!impl_ || !impl_->opened) {
        throw std::runtime_error("TtQb2Session::alloc_host_arena: session is not open");
    }
    if (bytes == 0u) {
        throw std::runtime_error("TtQb2Session::alloc_host_arena: bytes must be non-zero");
    }
    const uint32_t chip_id = impl_->grids.at(r).chip_id;
    const size_t mapped_bytes = (bytes + qb2_host_pin_align - 1u) & ~(qb2_host_pin_align - 1u);
    const uint64_t reserve_bytes = std::max<uint64_t>(uint64_t(mapped_bytes), uint64_t(total_reserve_bytes));
    if (impl_->is_silicon) {
        const uint64_t avail_bytes = qb2_meminfo_kib("MemAvailable") << 10;
        if (avail_bytes < reserve_bytes + qb2_host_pin_headroom_bytes) {
            throw std::runtime_error("TtQb2Session::alloc_host_arena: MemAvailable (" +
                                     std::to_string(avail_bytes >> 30) + " GiB) below need + 64 GiB (" +
                                     std::to_string((reserve_bytes + qb2_host_pin_headroom_bytes) >> 30) + " GiB)");
        }
    }
    PinnedHostArena arena{};
    arena.chip_r = r;
    arena.requested_bytes = bytes;
    arena.mapped_bytes = mapped_bytes;
    arena.va = qb2_alloc_aligned_2m(mapped_bytes, reserve_bytes);
    {
        std::lock_guard<std::mutex> lk(impl_->pin_mu);
        impl_->active_pins.push_back({chip_id, arena.va, arena.mapped_bytes, false});
    }
    return arena;
}

void TtQb2Session::pin_host_arena_ro(PinnedHostArena &arena, bool zero_fill) {
    pin_host_arena_flags(arena, zero_fill, TENSTORRENT_PIN_PAGES_READ_ONLY);
}

void TtQb2Session::pin_host_arena_rw(PinnedHostArena &arena) {
    pin_host_arena_flags(arena, true, 0u);
}

void TtQb2Session::pin_host_arena_flags(PinnedHostArena &arena, bool zero_fill, uint32_t flags) {
    if (!impl_ || !impl_->opened) {
        throw std::runtime_error("TtQb2Session::pin_host_arena: session is not open");
    }
    if (!arena.va || arena.mapped_bytes == 0u) {
        throw std::runtime_error("TtQb2Session::pin_host_arena: unallocated arena");
    }
    if (arena.pinned) {
        return;
    }
    if (!impl_->is_silicon) {
        arena.iova = 0u;
        arena.thp_kib = qb2_smaps_thp_kib(arena.va);
        return;
    }
    const uint32_t chip_id = impl_->grids.at(arena.chip_r).chip_id;
    if (chip_id >= impl_->runtime.chip_count) {
        throw std::runtime_error("TtQb2Session::pin_host_arena: chip id out of range");
    }
    SiliconDevice &dev = impl_->runtime.devices[chip_id];
    if (dev.fd < 0 || dev.legacy_kmd) {
        throw std::runtime_error("TtQb2Session::pin_host_arena: chip " + std::to_string(chip_id) +
                                 " requires KMD >= 2.11.0");
    }
    // Guarantee every 4 KiB page is backed by a private physical page (never Linux's shared ZERO_PAGE)
    // BEFORE TENSTORRENT_PIN_PAGES_READ_ONLY (which omits FOLL_WRITE).
    if (zero_fill) {
        for (size_t off = 0u; off < arena.mapped_bytes; off += 4096u) {
            arena.va[off] = 0u;
        }
    } else {
        for (size_t off = 0u; off < arena.mapped_bytes; off += 4096u) {
            volatile uint8_t *p = arena.va + off;
            *p = *p;
        }
    }
    struct {
        tenstorrent_pin_pages_in in;
        tenstorrent_pin_pages_out_extended out;
    } pin{};
    pin.in.output_size_bytes = sizeof(pin.out);
    pin.in.flags = flags; // READ_ONLY (device pulls) or 0 (device-writable, Q-L B3); low 58-bit direct PCIe window, no iATU
    pin.in.virtual_address = uint64_t(uintptr_t(arena.va));
    pin.in.size = arena.mapped_bytes;
    const auto t0 = std::chrono::steady_clock::now();
    if (ioctl(dev.fd, TENSTORRENT_IOCTL_PIN_PAGES, &pin) != 0) {
        const int err = errno;
        throw std::runtime_error("TtQb2Session::pin_host_arena: PIN_PAGES of " +
                                 std::to_string(arena.mapped_bytes >> 20) + " MiB on ring chip " +
                                 std::to_string(arena.chip_r) + " (dev " + std::to_string(chip_id) +
                                 ") failed: " + std::strerror(err));
    }
    arena.pin_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    arena.iova = pin.out.physical_address;
    try {
        require_direct_dma_range(arena.iova, arena.mapped_bytes);
    } catch (...) {
        tenstorrent_unpin_pages unpin{};
        unpin.in.virtual_address = uint64_t(uintptr_t(arena.va));
        unpin.in.size = arena.mapped_bytes;
        (void)ioctl(dev.fd, TENSTORRENT_IOCTL_UNPIN_PAGES, &unpin);
        arena.iova = 0u;
        throw;
    }
    arena.pinned = true;
    arena.thp_kib = qb2_smaps_thp_kib(arena.va);
    {
        std::lock_guard<std::mutex> lk(impl_->pin_mu);
        for (auto &p : impl_->active_pins) {
            if (p.va == arena.va) {
                p.pinned = true;
                break;
            }
        }
    }
}

std::vector<PinnedHostArena> TtQb2Session::pin_host_ro(size_t bytes) {
    if (!impl_ || !impl_->opened) {
        throw std::runtime_error("TtQb2Session::pin_host_ro: session is not open");
    }
    if (bytes == 0u) {
        throw std::runtime_error("TtQb2Session::pin_host_ro: bytes must be non-zero");
    }
    const size_t nc = impl_->num_chips;
    const size_t mapped_bytes = (bytes + qb2_host_pin_align - 1u) & ~(qb2_host_pin_align - 1u);
    const size_t total_reserve = nc * mapped_bytes;
    std::vector<PinnedHostArena> arenas(nc);
    try {
        for (size_t r = 0u; r < nc; ++r) {
            arenas[r] = alloc_host_arena(r, bytes, r == 0u ? total_reserve : (nc - r) * mapped_bytes);
        }
        // Pre-dirty all chips in parallel before pinning.
        std::vector<std::thread> ths;
        ths.reserve(nc);
        for (size_t r = 0u; r < nc; ++r) {
            ths.emplace_back([&, r]() {
                uint8_t *va = arenas[r].va;
                const size_t mb = arenas[r].mapped_bytes;
                for (size_t off = 0u; off < mb; off += 4096u) {
                    va[off] = 0u;
                }
            });
        }
        for (auto &t : ths) {
            t.join();
        }
        for (size_t r = 0u; r < nc; ++r) {
            pin_host_arena_ro(arenas[r], false);
        }
    } catch (...) {
        unpin_host_ro(arenas);
        throw;
    }
    return arenas;
}

void TtQb2Session::seal_host_ro(PinnedHostArena &arena) {
    if (!arena.va || arena.mapped_bytes == 0u || arena.sealed_ro) {
        return;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (mprotect(arena.va, arena.mapped_bytes, PROT_READ) != 0) {
        throw std::runtime_error("TtQb2Session::seal_host_ro: mprotect(PROT_READ) failed: " +
                                 std::string(std::strerror(errno)));
    }
    arena.sealed_ro = true;
}

void TtQb2Session::unpin_host_ro(PinnedHostArena &arena) {
    if (!arena.va) {
        arena.pinned = false;
        arena.sealed_ro = false;
        arena.iova = 0u;
        return;
    }
    if (arena.pinned && impl_ && impl_->opened && impl_->is_silicon && arena.chip_r < impl_->grids.size()) {
        const uint32_t chip_id = impl_->grids[arena.chip_r].chip_id;
        if (chip_id < impl_->runtime.chip_count && impl_->runtime.devices[chip_id].fd >= 0) {
            tenstorrent_unpin_pages unpin{};
            unpin.in.virtual_address = uint64_t(uintptr_t(arena.va));
            unpin.in.size = arena.mapped_bytes;
            if (ioctl(impl_->runtime.devices[chip_id].fd, TENSTORRENT_IOCTL_UNPIN_PAGES, &unpin) != 0) {
                std::fprintf(stderr, "TtQb2Session::unpin_host_ro: UNPIN_PAGES chip %u failed: %s\n", chip_id,
                             std::strerror(errno));
            }
        }
    }
    if (impl_) {
        std::lock_guard<std::mutex> lk(impl_->pin_mu);
        for (size_t i = 0u; i < impl_->active_pins.size(); ++i) {
            if (impl_->active_pins[i].va == arena.va) {
                impl_->active_pins.erase(impl_->active_pins.begin() + ptrdiff_t(i));
                break;
            }
        }
    }
    munmap(arena.va, arena.mapped_bytes);
    arena.va = nullptr;
    arena.requested_bytes = 0u;
    arena.mapped_bytes = 0u;
    arena.iova = 0u;
    arena.thp_kib = -1;
    arena.pin_ms = 0.0;
    arena.pinned = false;
    arena.sealed_ro = false;
}

void TtQb2Session::unpin_host_ro(std::vector<PinnedHostArena> &arenas) {
    for (auto &a : arenas) {
        unpin_host_ro(a);
    }
    arenas.clear();
}

void TtQb2Session::sim_clock(uint32_t cycles) {
    if (!impl_->is_silicon) {
        impl_->runtime.api.clock(cycles);
    }
}

uint32_t TtQb2Session::dram_noc0_coord(uint32_t ch, uint32_t tile_y) {
    return mm_dram_noc0_coord(ch, tile_y);
}

uint32_t TtQb2Session::dram_nearest_coord(uint32_t ch, uint32_t tile_y) {
    static constexpr uint32_t phys_rows[12] = {0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6};
    const uint32_t bank = ch % bh_dram_channels;
    const uint32_t first = 3u * (bank % 4u);
    auto dist = [&](uint32_t ep) {
        const uint32_t r = phys_rows[ep];
        return (r >= tile_y) ? (r - tile_y) : (tile_y - r);
    };
    uint32_t best = first;
    for (uint32_t ep = first + 1u; ep < first + 3u; ++ep) {
        if (dist(ep) < dist(best)) {
            best = ep;
        }
    }
    return (17u + bank / 4u) | ((12u + best) << 6);
}

uint32_t TtQb2Session::dram_noc1_coord(uint32_t ch) {
    return mm_dram_noc1_coord(ch);
}

std::string TtQb2Session::hwmon_summary() {
    return read_bh_hwmon_summary();
}

#ifdef TT_LAB_HOSTREAD_BENCH
// tt-strata Q-L B0, the device-pull probe (`tt-lab bench-hostread`): the tt-lab binary only (rules.py defines the macro for its
// tt_backend.o), so libstrata_lab.so's objects stay as they were.
#include "hostread_bench.h"
#endif
