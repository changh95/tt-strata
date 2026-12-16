// SPDX-FileCopyrightText: 2026 the tt-strata authors
// SPDX-License-Identifier: Apache-2.0

// tt-strata Q-L B0: the device-pull probe's host side, `tt-lab bench-hostread` (layout: hostread.h; firmware: brisc_hostread.cpp; design:
// tt-strata docs, Q-L B0). Not a standalone header: tt_backend.cpp includes it at its end, only when TT_LAB_HOSTREAD_BENCH is defined
// (the tt-lab binary's build, rules.py), because the bench uses tt_backend.cpp's own device helpers (the runtime, the TLB windows, the
// silicon devices) as run_qb2_mm_bench does.
#pragma once

#include "hostread.h"

namespace {

constexpr uint8_t brisc_hostread_program[] = {
#include "brisc_hostread.inc"
};
static_assert(sizeof(brisc_hostread_program) <= TT_HR_CFG_ADDR, "the device-pull probe's firmware reaches its config block");

} // namespace

namespace {

// One chip's pinned arena: anonymous memory, 2 MiB aligned, written with the pattern before the pin (never a file mapping: a pin of a
// private file mapping looped in the kernel on the QuietBox 2, tt-strata docs/incidents/2026-12-02.md), pinned read-only with the KMD's
// PIN_PAGES (ioctl.h:169-190): the KMD pins the pages and maps them in the IOMMU as one contiguous IOVA range (memory.c:671, :697-726).
struct HostReadArena {
    size_t chip = 0;
    uint8_t *va = nullptr;
    size_t bytes = 0;
    uint32_t salt = 0;
    uint64_t iova = 0;
    uint64_t noc = 0;
    bool pinned = false;
};

struct HostReadMode {
    bool iatu = false;        // NoC address from a KMD outbound iATU region (PIN_PAGES_NOC_DMA) instead of the IOVA in the low window
    bool small_pages = false; // 4 KiB pages (MADV_NOHUGEPAGE) instead of transparent 2 MiB pages (MADV_HUGEPAGE)
};

constexpr size_t hostread_max_arena_bytes = 1024ull << 20; // the approved pin size (tt-strata docs/tt/host-t2.md E1)
constexpr size_t hostread_align = 2ull << 20;

void hostread_alloc(HostReadArena &a, const HostReadMode &mode) {
    // 2 MiB aligned, as tt-strata's pin_probe.c:75-84 and host_read_bench.cpp:108-121 (E1, E2): the slack is unmapped again.
    const size_t raw_bytes = a.bytes + hostread_align;
    void *raw = mmap(nullptr, raw_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        throw std::runtime_error("bench-hostread: cannot map " + std::to_string(a.bytes >> 20) + " MiB: " + std::strerror(errno));
    }
    const uintptr_t lo = uintptr_t(raw), base = (lo + hostread_align - 1u) & ~uintptr_t(hostread_align - 1u);
    if (base > lo) {
        munmap(raw, base - lo);
    }
    if (base + a.bytes < lo + raw_bytes) {
        munmap((void *)(base + a.bytes), lo + raw_bytes - base - a.bytes);
    }
    a.va = (uint8_t *)base;
    madvise(a.va, a.bytes, mode.small_pages ? MADV_NOHUGEPAGE : MADV_HUGEPAGE);
    auto *w = (uint32_t *)a.va;
    for (size_t i = 0; i < a.bytes / 4u; ++i) {
        w[i] = uint32_t(i) ^ a.salt;
    }
}

// AnonHugePages (KiB) of the mapping that holds `va`, from /proc/self/smaps; -1 if not found (as pin_probe.c:87-104).
long hostread_thp_kib(const void *va) {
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

void hostread_pin(HostReadArena &a, const HostReadMode &mode) {
    SiliconDevice *device = silicon_device(a.chip);
    if (!device) {
        throw std::runtime_error("bench-hostread: chip " + std::to_string(a.chip) + " is not an opened silicon device");
    }
    if (device->legacy_kmd) {
        throw std::runtime_error("bench-hostread needs KMD >= 2.11.0");
    }
    struct {
        tenstorrent_pin_pages_in in;
        tenstorrent_pin_pages_out_extended out;
    } pin{};
    pin.in.output_size_bytes = sizeof(pin.out);
    // Read-only: the KMD pins without FOLL_WRITE and maps DMA_TO_DEVICE, so the IOMMU refuses device writes to these pages; it refuses
    // the flag without IOMMU translation (memory.c:636-642).
    pin.in.flags = TENSTORRENT_PIN_PAGES_READ_ONLY | (mode.iatu ? TENSTORRENT_PIN_PAGES_NOC_DMA : 0u);
    pin.in.virtual_address = uint64_t(uintptr_t(a.va));
    pin.in.size = a.bytes;
    if (ioctl(device->fd, TENSTORRENT_IOCTL_PIN_PAGES, &pin) != 0) {
        throw std::runtime_error("bench-hostread: PIN_PAGES of " + std::to_string(a.bytes >> 20) + " MiB on chip " +
                                 std::to_string(a.chip) + " failed: " + std::strerror(errno));
    }
    a.pinned = true;
    a.iova = pin.out.physical_address;
    if (mode.iatu) {
        // The KMD programmed one of its 16 outbound iATU regions onto the IOVA: NoC address = 4 << 58 + region base
        // (memory.c:172-199, blackhole.c:900-901).
        a.noc = pin.out.noc_address;
        if (a.noc == 0u) {
            throw std::runtime_error("bench-hostread: PIN_PAGES returned no NoC address");
        }
    } else {
        // The low PCIe NoC window passes the address straight to the host IOMMU: tt-lab's P2P (require_direct_dma_range, map_peer_bars)
        // and tt-metal's pinned memory (tt-strata E2: NoC addresses 0x3fa00000..., the IOVAs) use it.
        require_direct_dma_range(a.iova, a.bytes);
        a.noc = a.iova;
    }
}

void hostread_release(HostReadArena &a) {
    if (a.pinned) {
        if (SiliconDevice *device = silicon_device(a.chip)) {
            tenstorrent_unpin_pages unpin{};
            unpin.in.virtual_address = uint64_t(uintptr_t(a.va));
            unpin.in.size = a.bytes;
            if (ioctl(device->fd, TENSTORRENT_IOCTL_UNPIN_PAGES, &unpin) != 0) {
                std::fprintf(stderr, "bench-hostread: UNPIN_PAGES on chip %zu failed: %s\n", a.chip, std::strerror(errno));
            }
        }
        a.pinned = false;
    }
    if (a.va) {
        munmap(a.va, a.bytes);
        a.va = nullptr;
    }
}

uint32_t hostread_aiclk_mhz(TtFirmwareRuntime &runtime, size_t chip) {
    if (runtime.backend != TtFirmwareBackend::silicon) {
        return 0u;
    }
    const std::string s = read_sysfs_line("/sys/class/tenstorrent/tenstorrent!" +
                                          std::to_string(runtime.devices[chip].device_id) + "/tt_aiclk");
    return uint32_t(std::strtoul(s.c_str(), nullptr, 10));
}

} // namespace

bool run_qb2_hostread_bench(TtFirmwareBackend backend, const char *sim_path, size_t chips, size_t arena_mib, size_t repeat,
                            bool iatu, bool small_pages) {
    const HostReadMode mode{iatu, small_pages};
    if (backend != TtFirmwareBackend::silicon) {
        throw std::runtime_error("bench-hostread runs on silicon only: it pins host memory");
    }
    if (chips != 1u && chips != 4u) {
        throw std::runtime_error("bench-hostread: --chips 1 or 4");
    }
    const size_t arena_bytes = arena_mib << 20;
    if (arena_mib < 64u || arena_bytes > hostread_max_arena_bytes) {
        throw std::runtime_error("bench-hostread: --mib 64 .. 1024 a chip (larger pins are not approved)");
    }
    constexpr size_t max_cores = 8u;
    const TtMeshConfig mesh{chips == 4u ? TtMeshConfig::max_chips * TtMeshConfig::tiles_per_chip : TtMeshConfig::tiles_per_chip};
    TtFirmwareRuntime runtime;
    open_tt_firmware_runtime(runtime, backend, sim_path, mesh);
    std::vector<HostReadArena> arenas(chips);
    std::vector<std::vector<uint32_t>> cores(chips);
    const auto halt_cores = [&]() {
        for (size_t chip = 0; chip < chips; ++chip) {
            for (uint32_t coord : cores[chip]) {
                mm_open_reg(runtime.api, chip, coord);
                write_u32(runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr), all_riscv_reset_bits);
            }
        }
    };
    bool all_passed = true;
    try {
        for (size_t chip = 0; chip < chips; ++chip) {
            const auto cols = discover_active_tensix_cols(runtime.api, chip);
            for (uint32_t y : {2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u}) {
                for (uint32_t x : cols) {
                    if (cores[chip].size() < max_cores) {
                        cores[chip].push_back(x | (y << 6));
                    }
                }
            }
            if (cores[chip].size() < max_cores) {
                throw std::runtime_error("bench-hostread: chip " + std::to_string(chip) + " has fewer than 8 Tensix cores");
            }
        }
        for (size_t chip = 0; chip < chips; ++chip) {
            HostReadArena &a = arenas[chip];
            a.chip = chip;
            a.bytes = arena_bytes;
            a.salt = 0x5A5A0000u + uint32_t(chip) * 0x1111u;
            hostread_alloc(a, mode);
            const long thp_kib = hostread_thp_kib(a.va);
            const auto t_pin = std::chrono::steady_clock::now();
            hostread_pin(a, mode);
            const double pin_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pin).count();
            std::printf("HOSTREAD pin chip %zu: %zu MiB anonymous (%s, AnonHugePages %ld KiB), read-only, %s: IOVA 0x%llx, NoC 0x%llx, "
                        "pinned in %.2f ms\n",
                        chip, arena_mib, mode.small_pages ? "4 KiB pages" : "MADV_HUGEPAGE", thp_kib,
                        mode.iatu ? "KMD iATU (NOC_DMA)" : "low window (IOVA)", (unsigned long long)a.iova, (unsigned long long)a.noc,
                        pin_ms);
        }
        std::fflush(stdout);

        halt_cores();
        const TtHostReadCfg zero_cfg{};
        const TtHostReadResult zero_res{};
        for (size_t chip = 0; chip < chips; ++chip) {
            for (uint32_t coord : cores[chip]) {
                mm_open_l1(runtime.api, chip, coord);
                write_brisc_image(runtime.api, qb2_scratch_l1_addr(chip, 0u), brisc_hostread_program, uint32_t(sizeof(brisc_hostread_program)));
                runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_HR_CFG_ADDR), &zero_cfg, sizeof(zero_cfg));
                runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_HR_RESULT_ADDR), &zero_res, sizeof(zero_res));
                read_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_HR_RESULT_ADDR));
                mm_open_reg(runtime.api, chip, coord);
                write_u32(runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr), all_riscv_reset_bits & ~brisc_soft_reset_bit);
            }
        }
        usleep(2000);

        uint32_t seq = 0u;
        // One case: `nchips` chips at once, `ncores` cores each; core k reads [first + k * per_core, + per_core) of its chip's arena.
        struct Case {
            std::string name;
            size_t nchips;
            size_t ncores;
            uint64_t first;
            uint64_t per_core;
            uint32_t read_bytes;
            uint32_t slots;
            bool verify;
        };
        const auto run_case = [&](const Case &c) {
            std::vector<double> walls;
            std::vector<double> device_us;
            double skew_us = 0.0;
            uint64_t errors = 0u; // 64-bit: a refused config reports 0xFFFFFFFF errors, which must not wrap to 0
            uint32_t first_bad = 0xFFFFFFFFu, mhz_lo = ~0u, mhz_hi = 0u;
            for (size_t rep = 0; rep < repeat; ++rep) {
                if (++seq == 0u) {
                    ++seq; // the firmware never starts on go 0
                }
                for (size_t chip = 0; chip < c.nchips; ++chip) {
                    for (size_t k = 0; k < c.ncores; ++k) {
                        const uint64_t off = c.first + k * c.per_core;
                        TtHostReadCfg cfg{};
                        cfg.pcie_coord = pcie_tile_coord;
                        cfg.addr_lo = uint32_t(arenas[chip].noc + off);
                        cfg.addr_hi = uint32_t((arenas[chip].noc + off) >> 32);
                        cfg.bytes = uint32_t(c.per_core);
                        cfg.read_bytes = c.read_bytes;
                        cfg.slots = c.slots;
                        cfg.verify = c.verify ? 1u : 0u;
                        cfg.word0 = uint32_t(off / 4u);
                        cfg.salt = arenas[chip].salt;
                        const uint64_t arena_end = arenas[chip].noc + arenas[chip].bytes;
                        cfg.lo_lo = uint32_t(arenas[chip].noc);
                        cfg.lo_hi = uint32_t(arenas[chip].noc >> 32);
                        cfg.hi_lo = uint32_t(arena_end);
                        cfg.hi_hi = uint32_t(arena_end >> 32);
                        if (off + c.per_core > arenas[chip].bytes) {
                            throw std::runtime_error("bench-hostread " + c.name + ": a region outside the arena");
                        }
                        // Everything but `go`: the firmware starts a run whenever `go` changes, so writing the whole block (go = 0)
                        // would start one with a half-written config. The read-back makes the block land before `go` is posted.
                        constexpr uint32_t body = uint32_t(offsetof(TtHostReadCfg, pcie_coord));
                        static_assert(offsetof(TtHostReadCfg, go) == 0u && body == 4u, "go is the block's first word");
                        mm_open_l1(runtime.api, chip, cores[chip][k]);
                        runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_HR_CFG_ADDR + body), (const uint8_t *)&cfg + body,
                                                     sizeof(cfg) - body);
                        read_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_HR_CFG_ADDR + body));
                    }
                }
                // One host thread a chip (each touches only its own chip's window, as run_chips_parallel does): the threads meet at
                // a spin barrier, then each posts `go` to its cores and waits for them. Host wall = first post to last done.
                std::vector<std::thread> threads;
                std::vector<std::string> failures(c.nchips);
                std::vector<uint64_t> max_cycles(c.nchips, 0u), min_start(c.nchips, ~0ull), max_start(c.nchips, 0u);
                std::vector<uint64_t> chip_errors(c.nchips, 0u);
                std::vector<uint32_t> chip_first(c.nchips, 0xFFFFFFFFu);
                std::vector<std::chrono::steady_clock::time_point> posted(c.nchips), finished(c.nchips);
                std::atomic<size_t> ready{0u};
                for (size_t chip = 0; chip < c.nchips; ++chip) {
                    threads.emplace_back([&, chip]() {
                        ready.fetch_add(1u);
                        while (ready.load() < c.nchips) {
                        }
                        try {
                            posted[chip] = std::chrono::steady_clock::now();
                            for (size_t k = 0; k < c.ncores; ++k) {
                                mm_open_l1(runtime.api, chip, cores[chip][k]);
                                write_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_HR_CFG_ADDR + offsetof(TtHostReadCfg, go)), seq);
                            }
                            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
                            for (size_t k = 0; k < c.ncores; ++k) {
                                TtHostReadResult r{};
                                for (;;) {
                                    mm_open_l1(runtime.api, chip, cores[chip][k]);
                                    runtime.api.pci_mem_rd_bytes(qb2_scratch_l1_addr(chip, TT_HR_RESULT_ADDR), &r, sizeof(r));
                                    if (r.done == seq) {
                                        break;
                                    }
                                    if (std::chrono::steady_clock::now() > deadline) {
                                        throw std::runtime_error("chip " + std::to_string(chip) + " core " + std::to_string(k) +
                                                                 " did not finish in 30 s");
                                    }
                                }
                                const uint64_t start = (uint64_t(r.start_hi) << 32) | r.start_lo;
                                max_cycles[chip] = std::max(max_cycles[chip], (uint64_t(r.cycles_hi) << 32) | r.cycles_lo);
                                min_start[chip] = std::min(min_start[chip], start);
                                max_start[chip] = std::max(max_start[chip], start);
                                if (r.errors) {
                                    chip_errors[chip] += r.errors;
                                    if (chip_first[chip] == 0xFFFFFFFFu) {
                                        chip_first[chip] = r.first_bad;
                                    }
                                }
                            }
                            finished[chip] = std::chrono::steady_clock::now();
                        } catch (const std::exception &e) {
                            failures[chip] = e.what();
                        }
                    });
                }
                for (auto &t : threads) {
                    t.join();
                }
                for (size_t chip = 0; chip < c.nchips; ++chip) {
                    if (!failures[chip].empty()) {
                        throw std::runtime_error("bench-hostread " + c.name + ": " + failures[chip]);
                    }
                }
                walls.push_back(std::chrono::duration<double>(*std::max_element(finished.begin(), finished.end()) -
                                                              *std::min_element(posted.begin(), posted.end()))
                                    .count());
                // Device time: the slowest core of the slowest chip, each chip's cycles at its own AICLK (read after the case).
                double us = 0.0;
                for (size_t chip = 0; chip < c.nchips; ++chip) {
                    const uint32_t mhz = hostread_aiclk_mhz(runtime, chip);
                    mhz_lo = std::min(mhz_lo, mhz);
                    mhz_hi = std::max(mhz_hi, mhz);
                    if (mhz) {
                        us = std::max(us, double(max_cycles[chip]) / double(mhz));
                        skew_us = std::max(skew_us, double(max_start[chip] - min_start[chip]) / double(mhz));
                    }
                    errors += chip_errors[chip];
                    if (first_bad == 0xFFFFFFFFu) {
                        first_bad = chip_first[chip];
                    }
                }
                device_us.push_back(us);
            }
            std::sort(walls.begin(), walls.end());
            std::sort(device_us.begin(), device_us.end());
            const double bytes = double(c.per_core) * double(c.ncores) * double(c.nchips);
            const double dev_best = device_us.front(), dev_med = device_us[device_us.size() / 2u];
            const bool ok = errors == 0u;
            all_passed = all_passed && ok;
            std::printf("HOSTREAD %-28s chips %zu cores %zu read %5u slots %2u: %10.0f B a chip; device %9.1f us (median %9.1f) = "
                        "%6.2f GB/s (%5.2f a chip); core start skew %6.1f us; host wall %8.3f ms (median) = %6.2f GB/s; "
                        "%s errors %llu%s; AICLK %u-%u MHz\n",
                        c.name.c_str(), c.nchips, c.ncores, c.read_bytes, c.slots, bytes / double(c.nchips), dev_best, dev_med,
                        dev_best > 0.0 ? bytes / dev_best / 1e3 : 0.0, dev_best > 0.0 ? bytes / dev_best / 1e3 / double(c.nchips) : 0.0,
                        skew_us, walls[walls.size() / 2u] * 1e3, bytes / walls[walls.size() / 2u] / 1e9,
                        c.verify ? "verified," : "timed,", (unsigned long long)errors,
                        errors ? (" (first word " + std::to_string(first_bad) + ")").c_str() : "", mhz_lo, mhz_hi);
            std::fflush(stdout);
        };

        // The arena split evenly; sizes a multiple of 64 bytes.
        const auto split = [&](uint64_t total, size_t n) { return (total / n) / 64u * 64u; };
        constexpr uint64_t qwen_expert = 2764800u;      // a Qwen3.8 routed expert in bfp4_b (tt-strata docs/tt/strata-techniques.md)
        constexpr uint64_t deepseek_expert = 19906560u; // a DeepSeek V4.1 routed expert in bfp4_b, 19.91 MB (tt-strata recon)
        std::vector<size_t> chip_counts{1u};
        if (chips == 4u) {
            chip_counts.push_back(4u);
        }
        // 1. Correctness first: every word of every arena, all cores, then two expert-sized blocks at odd offsets.
        run_case({"verify-arena", chips, max_cores, 0u, split(arena_bytes, max_cores), 16384u, 8u, true});
        run_case({"verify-qwen-expert", chips, 1u, 4096u + 64u, qwen_expert, 16384u, 8u, true});
        run_case({"verify-deepseek-expert", chips, 4u, 1u << 20, split(deepseek_expert, 4u), 16384u, 8u, true});
        // 2. Streaming bandwidth: the arena over 1 .. 8 cores, one chip, then four at once.
        for (size_t nc : chip_counts) {
            for (size_t ncores : {1u, 2u, 4u, 8u}) {
                run_case({"stream", nc, ncores, 0u, split(arena_bytes, ncores), 16384u, 8u, false});
            }
        }
        // 3. Read size and reads in flight, one chip.
        for (uint32_t rb : {2048u, 4096u, 8192u, 16384u}) {
            run_case({"read-size", 1u, 4u, 0u, split(arena_bytes, 4u), rb, 8u, false});
        }
        for (uint32_t slots : {1u, 2u, 4u, 8u, 15u}) {
            run_case({"in-flight", 1u, 1u, 0u, split(arena_bytes / 4u, 1u), 16384u, slots, false});
        }
        // 4. Expert fetches: one expert a chip, read by 1, 4 or 8 cores (each a contiguous share); one chip, then four at once.
        for (size_t nc : chip_counts) {
            for (size_t ncores : {1u, 4u, 8u}) {
                run_case({"qwen-expert", nc, ncores, 0u, split(qwen_expert, ncores), 16384u, 8u, false});
                run_case({"deepseek-expert", nc, ncores, 0u, split(deepseek_expert, ncores), 16384u, 8u, false});
            }
        }
        halt_cores();
        usleep(10000); // a read still in flight lands before its pin goes
        for (HostReadArena &a : arenas) {
            hostread_release(a);
        }
        close_tt_firmware_runtime(runtime);
    } catch (...) {
        try {
            halt_cores();
        } catch (...) {
        }
        usleep(10000);
        for (HostReadArena &a : arenas) {
            try {
                hostread_release(a);
            } catch (...) {
            }
        }
        abort_tt_firmware_runtime(runtime, mesh);
        throw;
    }
    std::printf("HOSTREAD %s\n", all_passed ? "PASS: every verified word matched" : "FAIL: a verified word differed");
    return all_passed;
}

// ============================================================================
// tt-strata Q-L B2 large-pin probe (`bench-hostread --pin-mib N [--chunk-mib 1024]`): pins up to 19,460 MiB of anonymous memory a
// chip (the owner's steps, CLAUDE.md: 1 -> 4 -> 17 GB a chip; 17 GB = --pin-mib 16214), as one pin or as 1 GiB pins, records each pin's IOVA range, verifies every word from the device, times a stream over the
// whole pin and expert-sized fetches at its start, middle, end and across any 4 GiB IOVA boundary, then unpins.
// ============================================================================

namespace {

// 19,460 MiB a chip (owner, 2026-12-16: DeepSeek's cold IQ codes for prefill, 20,405,168,640 B a chip, rounded up to 2 MiB pages);
// B2's Qwen host copy needs 16 GiB a chip (16.99 GB of bfp4 TP4 quarters).
constexpr size_t hostpin_max_mib = 19460u;
constexpr size_t hostpin_max_bytes = size_t(hostpin_max_mib) << 20;
constexpr size_t hostpin_headroom_bytes = 64ull << 30; // MemAvailable must exceed all pins by this before anything is mapped
constexpr size_t hostpin_piece_bytes = 1ull << 30;     // the device reads a pin in pieces of at most 1 GiB
constexpr int hostpin_exit_refused = 5;                // a PIN_PAGES refusal: everything was released, nothing was read

struct HostPinChunk {
    size_t off = 0; // in the arena
    size_t bytes = 0;
    uint64_t iova = 0;
    bool pinned = false;
    double pin_ms = 0.0;
    double unpin_ms = 0.0;
};

struct HostPinArena {
    HostReadArena mem; // va, bytes, salt (hostread_alloc); never pinned through mem itself
    std::vector<HostPinChunk> chunks;
};

struct HostPinRefused : std::runtime_error {
    HostPinRefused(const std::string &what, int err) : std::runtime_error(what), error(err) {}
    int error;
};

uint64_t hostpin_meminfo_kib(const char *key) {
    std::FILE *f = std::fopen("/proc/meminfo", "r");
    if (!f) {
        throw std::runtime_error("bench-hostread: cannot read /proc/meminfo");
    }
    char line[256];
    uint64_t kib = 0;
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
        throw std::runtime_error(std::string("bench-hostread: no ") + key + " in /proc/meminfo");
    }
    return kib;
}

void hostpin_pin(HostPinArena &a, HostPinChunk &c) {
    SiliconDevice *device = silicon_device(a.mem.chip);
    if (!device || device->legacy_kmd) {
        throw std::runtime_error("bench-hostread: chip " + std::to_string(a.mem.chip) + " is not a silicon device on KMD >= 2.11.0");
    }
    struct {
        tenstorrent_pin_pages_in in;
        tenstorrent_pin_pages_out_extended out;
    } pin{};
    pin.in.output_size_bytes = sizeof(pin.out);
    pin.in.flags = TENSTORRENT_PIN_PAGES_READ_ONLY; // the low window; read-only, so the IOMMU refuses device writes
    pin.in.virtual_address = uint64_t(uintptr_t(a.mem.va + c.off));
    pin.in.size = c.bytes;
    const auto t0 = std::chrono::steady_clock::now();
    if (ioctl(device->fd, TENSTORRENT_IOCTL_PIN_PAGES, &pin) != 0) {
        const int err = errno;
        throw HostPinRefused("PIN_PAGES of " + std::to_string(c.bytes >> 20) + " MiB at arena offset " + std::to_string(c.off >> 20) +
                                 " MiB on chip " + std::to_string(a.mem.chip) + " refused: " + std::strerror(err),
                             err);
    }
    c.pin_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    c.pinned = true;
    c.iova = pin.out.physical_address;
    // The KMD's streaming DMA mask is 58 bits (enumerate.c:330-342), the low window's limit; checked, not assumed.
    require_direct_dma_range(c.iova, c.bytes);
}

void hostpin_release(HostPinArena &a) {
    SiliconDevice *device = silicon_device(a.mem.chip);
    for (HostPinChunk &c : a.chunks) {
        if (!c.pinned) {
            continue;
        }
        if (device) {
            tenstorrent_unpin_pages unpin{};
            unpin.in.virtual_address = uint64_t(uintptr_t(a.mem.va + c.off));
            unpin.in.size = c.bytes;
            const auto t0 = std::chrono::steady_clock::now();
            if (ioctl(device->fd, TENSTORRENT_IOCTL_UNPIN_PAGES, &unpin) != 0) {
                std::fprintf(stderr, "bench-hostread: UNPIN_PAGES on chip %zu at %zu MiB failed: %s\n", a.mem.chip, c.off >> 20,
                             std::strerror(errno));
            }
            c.unpin_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        c.pinned = false;
    }
    hostread_release(a.mem); // munmap (mem.pinned is never set)
}

// The chunk that holds [off, off + bytes), or nullptr if the range crosses a pin boundary.
const HostPinChunk *hostpin_chunk(const HostPinArena &a, uint64_t off, uint64_t bytes) {
    for (const HostPinChunk &c : a.chunks) {
        if (off >= c.off && off + bytes <= c.off + c.bytes) {
            return &c;
        }
    }
    return nullptr;
}

} // namespace

int run_qb2_hostpin_probe(TtFirmwareBackend backend, const char *sim_path, size_t chips, size_t pin_mib, size_t chunk_mib,
                          size_t repeat) {
    if (backend != TtFirmwareBackend::silicon) {
        throw std::runtime_error("bench-hostread --pin-mib runs on silicon only: it pins host memory");
    }
    if (chips != 1u && chips != 4u) {
        throw std::runtime_error("bench-hostread: --chips 1 or 4");
    }
    const size_t pin_bytes = pin_mib << 20, chunk_bytes = chunk_mib << 20;
    if (pin_mib < 1024u || pin_bytes > hostpin_max_bytes || pin_mib % 2u != 0u) {
        throw std::runtime_error("bench-hostread: --pin-mib 1024 .. 19460 a chip, even (2 MiB pages)");
    }
    if (chunk_mib != 0u && chunk_mib != 1024u) {
        throw std::runtime_error("bench-hostread: --chunk-mib 0 (one pin a chip) or 1024 (1 GiB pins)");
    }
    const uint64_t need_kib = (uint64_t(chips) * pin_bytes + hostpin_headroom_bytes) >> 10;
    const uint64_t avail0_kib = hostpin_meminfo_kib("MemAvailable");
    std::printf("HOSTPIN memory before: MemAvailable %.1f GiB, need %.1f GiB (pins %zu x %zu MiB = %.2f GB, + 64 GiB)\n",
                double(avail0_kib) / 1048576.0, double(need_kib) / 1048576.0, chips, pin_mib, double(chips * pin_bytes) / 1e9);
    std::fflush(stdout);
    if (avail0_kib < need_kib) {
        throw std::runtime_error("bench-hostread: MemAvailable is below the pins + 64 GiB: nothing mapped");
    }
    constexpr size_t ncores = 8u;
    const TtMeshConfig mesh{chips == 4u ? TtMeshConfig::max_chips * TtMeshConfig::tiles_per_chip : TtMeshConfig::tiles_per_chip};
    TtFirmwareRuntime runtime;
    open_tt_firmware_runtime(runtime, backend, sim_path, mesh);
    std::vector<HostPinArena> arenas(chips);
    std::vector<std::vector<uint32_t>> cores(chips);
    const auto halt_cores = [&]() {
        for (size_t chip = 0; chip < chips; ++chip) {
            for (uint32_t coord : cores[chip]) {
                mm_open_reg(runtime.api, chip, coord);
                write_u32(runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr), all_riscv_reset_bits);
            }
        }
    };
    const auto release_all = [&]() {
        for (HostPinArena &a : arenas) {
            hostpin_release(a);
        }
    };
    bool all_passed = true;
    try {
        for (size_t chip = 0; chip < chips; ++chip) {
            const auto cols = discover_active_tensix_cols(runtime.api, chip);
            for (uint32_t y : {2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u}) {
                for (uint32_t x : cols) {
                    if (cores[chip].size() < ncores) {
                        cores[chip].push_back(x | (y << 6));
                    }
                }
            }
            if (cores[chip].size() < ncores) {
                throw std::runtime_error("bench-hostread: chip " + std::to_string(chip) + " has fewer than 8 Tensix cores");
            }
        }
        // Map and write every arena, one thread a chip (a 16 GiB pattern takes seconds).
        {
            std::vector<std::thread> fill;
            std::vector<std::string> failures(chips);
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t chip = 0; chip < chips; ++chip) {
                arenas[chip].mem.chip = chip;
                arenas[chip].mem.bytes = pin_bytes;
                arenas[chip].mem.salt = 0x5A5A0000u + uint32_t(chip) * 0x1111u;
                fill.emplace_back([&, chip]() {
                    try {
                        hostread_alloc(arenas[chip].mem, HostReadMode{false, false});
                    } catch (const std::exception &e) {
                        failures[chip] = e.what();
                    }
                });
            }
            for (auto &t : fill) {
                t.join();
            }
            for (size_t chip = 0; chip < chips; ++chip) {
                if (!failures[chip].empty()) {
                    throw std::runtime_error(failures[chip]);
                }
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            for (size_t chip = 0; chip < chips; ++chip) {
                std::printf("HOSTPIN arena chip %zu: %zu MiB (%.2f GB) anonymous, MADV_HUGEPAGE, AnonHugePages %ld KiB "
                            "(written in %.1f s, all chips)\n",
                            chip, pin_mib, double(pin_bytes) / 1e9, hostread_thp_kib(arenas[chip].mem.va), s);
            }
        }
        // Pin: one pin a chip, or 1 GiB pins.
        for (size_t chip = 0; chip < chips; ++chip) {
            HostPinArena &a = arenas[chip];
            const size_t step = chunk_bytes ? chunk_bytes : pin_bytes;
            for (size_t off = 0; off < pin_bytes; off += step) {
                a.chunks.push_back(HostPinChunk{off, std::min(step, pin_bytes - off)});
            }
            for (HostPinChunk &c : a.chunks) {
                hostpin_pin(a, c);
                const uint64_t end = c.iova + c.bytes;
                const bool crosses = (c.iova >> 32) != ((end - 1u) >> 32);
                std::printf("HOSTPIN pin chip %zu at %6zu MiB: %6zu MiB, IOVA 0x%llx .. 0x%llx (%s%s), pinned in %.2f ms\n", chip,
                            c.off >> 20, c.bytes >> 20, (unsigned long long)c.iova, (unsigned long long)end,
                            end <= (1ull << 32) ? "below 4 GiB" : (c.iova >= (1ull << 32) ? "above 4 GiB" : "crosses 4 GiB"),
                            crosses ? ", crosses a 4 GiB multiple" : "", c.pin_ms);
            }
        }
        std::printf("HOSTPIN memory pinned: MemAvailable %.1f GiB\n", double(hostpin_meminfo_kib("MemAvailable")) / 1048576.0);
        std::fflush(stdout);

        halt_cores();
        const TtHostReadCfg zero_cfg{};
        const TtHostReadResult zero_res{};
        for (size_t chip = 0; chip < chips; ++chip) {
            for (uint32_t coord : cores[chip]) {
                mm_open_l1(runtime.api, chip, coord);
                write_brisc_image(runtime.api, qb2_scratch_l1_addr(chip, 0u), brisc_hostread_program, uint32_t(sizeof(brisc_hostread_program)));
                runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_HR_CFG_ADDR), &zero_cfg, sizeof(zero_cfg));
                runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_HR_RESULT_ADDR), &zero_res, sizeof(zero_res));
                read_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_HR_RESULT_ADDR));
                mm_open_reg(runtime.api, chip, coord);
                write_u32(runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr), all_riscv_reset_bits & ~brisc_soft_reset_bit);
            }
        }
        usleep(2000);

        // A round: on every chip, core k reads [off, off + bytes) of its arena (one region a core, inside one pin). Each chip runs its
        // rounds in its own thread; the threads start together. Returns per-chip device time, host wall and errors.
        struct Region {
            size_t core;
            uint64_t off;
            uint64_t bytes;
        };
        uint32_t seq = 0u;
        struct ChipResult {
            double device_us = 0.0;
            double wall_ms = 0.0;
            uint64_t bytes = 0u;
            uint64_t errors = 0u;
            uint32_t first_bad = 0xFFFFFFFFu;
            std::string failure;
        };
        const auto run_rounds = [&](const std::vector<std::vector<std::vector<Region>>> &rounds, bool verify) {
            // rounds[chip][r] = the regions of round r on that chip
            std::vector<ChipResult> res(chips);
            std::vector<std::thread> threads;
            std::atomic<size_t> ready{0u};
            const uint32_t base_seq = seq;
            size_t max_rounds = 0;
            for (const auto &r : rounds) {
                max_rounds = std::max(max_rounds, r.size());
            }
            seq += uint32_t(max_rounds) + 1u;
            for (size_t chip = 0; chip < chips; ++chip) {
                threads.emplace_back([&, chip]() {
                    ready.fetch_add(1u);
                    while (ready.load() < chips) {
                    }
                    ChipResult &out = res[chip];
                    try {
                        const uint32_t mhz = hostread_aiclk_mhz(runtime, chip);
                        const auto t0 = std::chrono::steady_clock::now();
                        uint32_t s = base_seq;
                        for (const std::vector<Region> &round : rounds[chip]) {
                            if (++s == 0u) {
                                ++s;
                            }
                            for (const Region &g : round) {
                                const HostPinChunk *c = hostpin_chunk(arenas[chip], g.off, g.bytes);
                                if (!c || g.bytes % 64u != 0u || g.bytes > hostpin_piece_bytes) {
                                    throw std::runtime_error("a region crosses a pin or is malformed");
                                }
                                TtHostReadCfg cfg{};
                                cfg.pcie_coord = pcie_tile_coord;
                                const uint64_t noc = c->iova + (g.off - c->off);
                                cfg.addr_lo = uint32_t(noc);
                                cfg.addr_hi = uint32_t(noc >> 32);
                                cfg.bytes = uint32_t(g.bytes);
                                cfg.read_bytes = 16384u;
                                cfg.slots = 8u;
                                cfg.verify = verify ? 1u : 0u;
                                cfg.word0 = uint32_t(g.off / 4u); // < 2^32: arenas are at most 16 GiB
                                cfg.salt = arenas[chip].mem.salt;
                                cfg.lo_lo = uint32_t(c->iova);
                                cfg.lo_hi = uint32_t(c->iova >> 32);
                                cfg.hi_lo = uint32_t(c->iova + c->bytes);
                                cfg.hi_hi = uint32_t((c->iova + c->bytes) >> 32);
                                constexpr uint32_t body = uint32_t(offsetof(TtHostReadCfg, pcie_coord));
                                mm_open_l1(runtime.api, chip, cores[chip][g.core]);
                                runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_HR_CFG_ADDR + body),
                                                             (const uint8_t *)&cfg + body, sizeof(cfg) - body);
                                read_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_HR_CFG_ADDR + body));
                            }
                            for (const Region &g : round) {
                                mm_open_l1(runtime.api, chip, cores[chip][g.core]);
                                write_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_HR_CFG_ADDR + offsetof(TtHostReadCfg, go)), s);
                            }
                            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
                            uint64_t round_cycles = 0u;
                            for (const Region &g : round) {
                                TtHostReadResult r{};
                                for (;;) {
                                    mm_open_l1(runtime.api, chip, cores[chip][g.core]);
                                    runtime.api.pci_mem_rd_bytes(qb2_scratch_l1_addr(chip, TT_HR_RESULT_ADDR), &r, sizeof(r));
                                    if (r.done == s) {
                                        break;
                                    }
                                    if (std::chrono::steady_clock::now() > deadline) {
                                        throw std::runtime_error("core " + std::to_string(g.core) + " did not finish in 30 s");
                                    }
                                }
                                round_cycles = std::max(round_cycles, (uint64_t(r.cycles_hi) << 32) | r.cycles_lo);
                                out.bytes += g.bytes;
                                if (r.errors) {
                                    out.errors += r.errors;
                                    if (out.first_bad == 0xFFFFFFFFu) {
                                        out.first_bad = r.first_bad;
                                    }
                                }
                            }
                            out.device_us += mhz ? double(round_cycles) / double(mhz) : 0.0;
                        }
                        out.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    } catch (const std::exception &e) {
                        out.failure = e.what();
                    }
                });
            }
            for (auto &t : threads) {
                t.join();
            }
            for (size_t chip = 0; chip < chips; ++chip) {
                if (!res[chip].failure.empty()) {
                    throw std::runtime_error("bench-hostread chip " + std::to_string(chip) + ": " + res[chip].failure);
                }
            }
            return res;
        };
        const auto report = [&](const std::string &name, const std::vector<ChipResult> &res, bool verify) {
            double wall = 0.0, dev = 0.0;
            uint64_t bytes = 0u, errors = 0u;
            for (size_t chip = 0; chip < chips; ++chip) {
                wall = std::max(wall, res[chip].wall_ms);
                dev = std::max(dev, res[chip].device_us);
                bytes += res[chip].bytes;
                errors += res[chip].errors;
                std::printf("HOSTPIN %-26s chip %zu: %14llu B, device %11.1f us = %6.2f GB/s, host wall %10.3f ms; %s errors %llu%s\n",
                            name.c_str(), chip, (unsigned long long)res[chip].bytes, res[chip].device_us,
                            res[chip].device_us > 0.0 ? double(res[chip].bytes) / res[chip].device_us / 1e3 : 0.0, res[chip].wall_ms,
                            verify ? "verified," : "timed,", (unsigned long long)res[chip].errors,
                            res[chip].errors ? (" (first word " + std::to_string(res[chip].first_bad) + ")").c_str() : "");
            }
            std::printf("HOSTPIN %-26s all %zu chip(s): %llu B in %.3f ms host wall = %.2f GB/s; errors %llu\n", name.c_str(), chips,
                        (unsigned long long)bytes, wall, wall > 0.0 ? double(bytes) / wall / 1e6 : 0.0, (unsigned long long)errors);
            std::fflush(stdout);
            all_passed = all_passed && errors == 0u;
        };
        // 1. Every word of every arena, 8 cores, 1 GiB pieces (each inside one pin).
        // 2. A stream over the whole arena, 4 cores, the same pieces (the IOMMU's translation over 16 GiB).
        const auto pieces = [&](size_t n) {
            std::vector<std::vector<std::vector<Region>>> rounds(chips);
            for (size_t chip = 0; chip < chips; ++chip) {
                for (const HostPinChunk &c : arenas[chip].chunks) {
                    for (size_t p = 0; p < c.bytes; p += hostpin_piece_bytes) {
                        const size_t piece = std::min(hostpin_piece_bytes, c.bytes - p);
                        const size_t per = (piece / n) / 64u * 64u;
                        std::vector<Region> round;
                        for (size_t k = 0; k < n; ++k) {
                            round.push_back(Region{k, c.off + p + k * per, k + 1u == n ? piece - k * per : per});
                        }
                        rounds[chip].push_back(round);
                    }
                }
            }
            return rounds;
        };
        report("verify-all", run_rounds(pieces(ncores), true), true);
        for (size_t rep = 0; rep < repeat; ++rep) {
            report("stream-all", run_rounds(pieces(4u), false), false);
        }
        // 3. Expert-sized fetches, one core a chip, every chip at once: a Qwen expert and a Qwen TP4 quarter at the arena's start,
        // middle and end, and straddling the first 4 GiB IOVA multiple inside a pin (if one is there). Verified, then timed.
        constexpr uint64_t qwen_expert = 2764800u, qwen_quarter = 691200u;
        for (uint64_t size : {qwen_expert, qwen_quarter}) {
            struct Spot {
                const char *name;
                std::vector<uint64_t> off; // per chip; ~0 = none
            };
            std::vector<Spot> spots{{"start", {}}, {"middle", {}}, {"end", {}}, {"iova-4g", {}}};
            for (size_t chip = 0; chip < chips; ++chip) {
                const HostPinArena &a = arenas[chip];
                spots[0].off.push_back(4096u + 64u);
                spots[1].off.push_back(pin_bytes / 2u + 4096u + 64u);
                spots[2].off.push_back((pin_bytes - size - 64u) / 64u * 64u);
                uint64_t cross = ~0ull;
                for (const HostPinChunk &c : a.chunks) {
                    const uint64_t next = ((c.iova >> 32) + 1u) << 32; // the first 4 GiB multiple above the pin's start
                    if (next - c.iova >= size / 2u + 64u && next - c.iova + size / 2u <= c.bytes) {
                        cross = c.off + ((next - c.iova - size / 2u) / 64u * 64u);
                        break;
                    }
                }
                spots[3].off.push_back(cross);
            }
            for (const Spot &sp : spots) {
                bool any = false;
                std::vector<std::vector<std::vector<Region>>> rounds(chips);
                for (size_t chip = 0; chip < chips; ++chip) {
                    if (sp.off[chip] != ~0ull) {
                        rounds[chip].push_back({Region{0u, sp.off[chip], size}});
                        any = true;
                    }
                }
                if (!any) {
                    std::printf("HOSTPIN %s-%s: no pin crosses a 4 GiB IOVA multiple\n", size == qwen_expert ? "expert" : "quarter",
                                sp.name);
                    continue;
                }
                const std::string name = std::string(size == qwen_expert ? "expert-" : "quarter-") + sp.name;
                report(name + " verify", run_rounds(rounds, true), true);
                for (size_t rep = 0; rep < repeat; ++rep) {
                    report(name, run_rounds(rounds, false), false);
                }
            }
        }
        halt_cores();
        usleep(10000); // a read still in flight lands before its pin goes
        release_all();
        for (size_t chip = 0; chip < chips; ++chip) {
            for (const HostPinChunk &c : arenas[chip].chunks) {
                std::printf("HOSTPIN unpin chip %zu at %6zu MiB: %.2f ms\n", chip, c.off >> 20, c.unpin_ms);
            }
        }
        close_tt_firmware_runtime(runtime);
    } catch (const HostPinRefused &e) {
        try {
            halt_cores();
        } catch (...) {
        }
        usleep(10000);
        for (HostPinArena &a : arenas) {
            try {
                hostpin_release(a);
            } catch (...) {
            }
        }
        try {
            close_tt_firmware_runtime(runtime); // a host-side refusal: the chips are as the open left them
        } catch (...) {
            abort_tt_firmware_runtime(runtime, mesh);
        }
        std::printf("HOSTPIN REFUSED: %s (errno %d); every pin released, nothing read\n", e.what(), e.error);
        std::printf("HOSTPIN memory after: MemAvailable %.1f GiB\n", double(hostpin_meminfo_kib("MemAvailable")) / 1048576.0);
        std::fflush(stdout);
        return hostpin_exit_refused;
    } catch (...) {
        try {
            halt_cores();
        } catch (...) {
        }
        usleep(10000);
        for (HostPinArena &a : arenas) {
            try {
                hostpin_release(a);
            } catch (...) {
            }
        }
        abort_tt_firmware_runtime(runtime, mesh);
        throw;
    }
    std::printf("HOSTPIN memory after: MemAvailable %.1f GiB (before %.1f)\n", double(hostpin_meminfo_kib("MemAvailable")) / 1048576.0,
                double(avail0_kib) / 1048576.0);
    std::printf("HOSTPIN %s\n", all_passed ? "PASS: every verified word matched" : "FAIL: a verified word differed");
    return all_passed ? 0 : 1;
}

// ============================================================================
// tt-strata Q-L B3 step 1, the device-to-host write probe (`bench-hostread --write-bytes N [--exchange M]`, owner-approved
// 2026-12-11): the CPU expert lane's mailbox (B3 design note §2.3, §3) needs the device to write a record into host RAM and the host
// to write a partial into the device's L1. Each chip pins a 1 MiB anonymous buffer DEVICE-WRITABLE (PIN_PAGES without READ_ONLY:
// the KMD pins with FOLL_WRITE and maps DMA_BIDIRECTIONAL, memory.c:636-642; the NoC address is the IOVA through the PCIe tile's low
// window, as B0's reads). One core a chip (brisc_hostread.cpp, mode 1 / 2) writes a record of N bytes plus a 64-byte trailer at a
// rotating 64 KiB slot of the buffer; the host polls the trailer in its own memory, then (--exchange M) MMIO-writes an M-byte partial
// and its sequence word into the core's L1, which the core checks. Every byte of every record is verified, as are 4 KiB past each
// record (nothing written outside it), the trailer and the partial; the first mismatch or a 2 s timeout stops the probe.
namespace {

constexpr size_t hostwrite_buf_bytes = 1ull << 20; // <= 1 MiB a chip (the owner's bound for this probe)
constexpr size_t hostwrite_slot_bytes = 64ull << 10;
constexpr size_t hostwrite_guard_bytes = 4096u;    // checked past each record: still the poison
constexpr uint32_t hostwrite_chunk = 16384u;

struct HostWriteBuf {
    size_t chip = 0;
    uint8_t *va = nullptr;
    uint64_t iova = 0;
    bool pinned = false;
};

void hostwrite_alloc_pin(HostWriteBuf &b) {
    // 2 MiB aligned (the slack unmapped), MADV_DONTFORK, pre-dirtied: anonymous memory only (docs/incidents/2026-12-02.md).
    const size_t raw_bytes = hostwrite_buf_bytes + hostread_align;
    void *raw = mmap(nullptr, raw_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        throw std::runtime_error(std::string("bench-hostread --write-bytes: cannot map 1 MiB: ") + std::strerror(errno));
    }
    const uintptr_t lo = uintptr_t(raw), base = (lo + hostread_align - 1u) & ~uintptr_t(hostread_align - 1u);
    if (base > lo) {
        munmap(raw, base - lo);
    }
    if (base + hostwrite_buf_bytes < lo + raw_bytes) {
        munmap((void *)(base + hostwrite_buf_bytes), lo + raw_bytes - base - hostwrite_buf_bytes);
    }
    b.va = (uint8_t *)base;
    madvise(b.va, hostwrite_buf_bytes, MADV_DONTFORK);
    std::memset(b.va, 0, hostwrite_buf_bytes);
    SiliconDevice *device = silicon_device(b.chip);
    if (!device) {
        throw std::runtime_error("bench-hostread --write-bytes: chip " + std::to_string(b.chip) + " is not an opened silicon device");
    }
    if (device->legacy_kmd) {
        throw std::runtime_error("bench-hostread --write-bytes needs KMD >= 2.11.0");
    }
    struct {
        tenstorrent_pin_pages_in in;
        tenstorrent_pin_pages_out_extended out;
    } pin{};
    pin.in.output_size_bytes = sizeof(pin.out);
    pin.in.flags = 0u; // device-writable: FOLL_WRITE + DMA_BIDIRECTIONAL; no NOC_DMA (the low window, no iATU region)
    pin.in.virtual_address = uint64_t(uintptr_t(b.va));
    pin.in.size = hostwrite_buf_bytes;
    if (ioctl(device->fd, TENSTORRENT_IOCTL_PIN_PAGES, &pin) != 0) {
        throw std::runtime_error("bench-hostread --write-bytes: PIN_PAGES (writable) on chip " + std::to_string(b.chip) +
                                 " failed: " + std::strerror(errno));
    }
    b.pinned = true;
    b.iova = pin.out.physical_address;
    require_direct_dma_range(b.iova, hostwrite_buf_bytes);
}

void hostwrite_release(HostWriteBuf &b) {
    if (b.pinned) {
        if (SiliconDevice *device = silicon_device(b.chip)) {
            tenstorrent_unpin_pages unpin{};
            unpin.in.virtual_address = uint64_t(uintptr_t(b.va));
            unpin.in.size = hostwrite_buf_bytes;
            if (ioctl(device->fd, TENSTORRENT_IOCTL_UNPIN_PAGES, &unpin) != 0) {
                std::fprintf(stderr, "bench-hostread --write-bytes: UNPIN_PAGES on chip %zu failed: %s\n", b.chip,
                             std::strerror(errno));
            }
        }
        b.pinned = false;
    }
    if (b.va) {
        munmap(b.va, hostwrite_buf_bytes);
        b.va = nullptr;
    }
}

double hostwrite_pct(std::vector<double> v, double q) {
    if (v.empty()) {
        return 0.0;
    }
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1u, size_t(q * double(v.size() - 1u) + 0.5))];
}

} // namespace

int run_qb2_hostwrite_probe(TtFirmwareBackend backend, const char *sim_path, size_t chips, size_t rec_bytes, size_t in_bytes,
                            size_t repeat) {
    if (backend != TtFirmwareBackend::silicon) {
        throw std::runtime_error("bench-hostread --write-bytes runs on silicon only: it pins host memory");
    }
    if (chips != 1u && chips != 4u) {
        throw std::runtime_error("bench-hostread --write-bytes: --chips 1 or 4");
    }
    if (rec_bytes == 0u || rec_bytes % 64u || rec_bytes + TT_HW_TRAILER_BYTES + hostwrite_guard_bytes > hostwrite_slot_bytes) {
        throw std::runtime_error("bench-hostread --write-bytes: a multiple of 64 up to 60 KiB");
    }
    if (in_bytes % 64u || in_bytes > TT_HW_INBOX_BYTES) {
        throw std::runtime_error("bench-hostread --exchange: a multiple of 64 up to 64 KiB");
    }
    const uint32_t mode = in_bytes ? 2u : 1u;
    const TtMeshConfig mesh{chips == 4u ? TtMeshConfig::max_chips * TtMeshConfig::tiles_per_chip : TtMeshConfig::tiles_per_chip};
    TtFirmwareRuntime runtime;
    open_tt_firmware_runtime(runtime, backend, sim_path, mesh);
    std::vector<HostWriteBuf> bufs(chips);
    std::vector<uint32_t> core(chips, 0u);
    bool started = false;
    const auto halt_cores = [&]() {
        if (!started) {
            return;
        }
        for (size_t chip = 0; chip < chips; ++chip) {
            mm_open_reg(runtime.api, chip, core[chip]);
            write_u32(runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr), all_riscv_reset_bits);
        }
    };
    const auto cleanup = [&]() {
        try {
            halt_cores();
        } catch (...) {
        }
        usleep(10000); // a write still in flight lands before its pin goes
        for (HostWriteBuf &b : bufs) {
            try {
                hostwrite_release(b);
            } catch (...) {
            }
        }
    };
    bool ok = true;
    std::string why;
    try {
        for (size_t chip = 0; chip < chips; ++chip) {
            const auto cols = discover_active_tensix_cols(runtime.api, chip);
            if (cols.empty()) {
                throw std::runtime_error("bench-hostread --write-bytes: chip " + std::to_string(chip) + " has no Tensix column");
            }
            core[chip] = cols.front() | (2u << 6);
        }
        for (size_t chip = 0; chip < chips; ++chip) {
            HostWriteBuf &b = bufs[chip];
            b.chip = chip;
            const auto t_pin = std::chrono::steady_clock::now();
            hostwrite_alloc_pin(b);
            const double pin_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pin).count();
            std::printf("HOSTWRITE pin chip %zu: 1 MiB anonymous, device-writable (PIN_PAGES flags 0), low window: IOVA 0x%llx, "
                        "pinned in %.2f ms; core 0x%x\n",
                        chip, (unsigned long long)b.iova, pin_ms, core[chip]);
        }
        std::fflush(stdout);
        started = true;
        halt_cores();
        const TtHostReadCfg zero_cfg{};
        const TtHostReadResult zero_res{};
        const TtHostWriteResult zero_wres{};
        for (size_t chip = 0; chip < chips; ++chip) {
            mm_open_l1(runtime.api, chip, core[chip]);
            write_brisc_image(runtime.api, qb2_scratch_l1_addr(chip, 0u), brisc_hostread_program, uint32_t(sizeof(brisc_hostread_program)));
            runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_HR_CFG_ADDR), &zero_cfg, sizeof(zero_cfg));
            runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_HR_RESULT_ADDR), &zero_res, sizeof(zero_res));
            runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_HW_RESULT_ADDR), &zero_wres, sizeof(zero_wres));
            write_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_HW_INBOX_SEQ_ADDR), 0u);
            read_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_HW_INBOX_SEQ_ADDR));
            mm_open_reg(runtime.api, chip, core[chip]);
            write_u32(runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr), all_riscv_reset_bits & ~brisc_soft_reset_bit);
        }
        usleep(2000);

        std::vector<double> seen_us, rec_us, fence_us, mmio_us, rt_us;
        uint32_t mhz_lo = ~0u, mhz_hi = 0u;
        std::vector<uint32_t> mhz(chips, 0u);
        for (size_t chip = 0; chip < chips; ++chip) {
            mhz[chip] = hostread_aiclk_mhz(runtime, chip);
            mhz_lo = std::min(mhz_lo, mhz[chip]);
            mhz_hi = std::max(mhz_hi, mhz[chip]);
        }
        uint32_t seq = 0u;
        for (size_t it = 0; it < repeat && ok; ++it) {
            if (++seq == 0u) {
                ++seq;
            }
            const size_t slot_off = (it % (hostwrite_buf_bytes / hostwrite_slot_bytes)) * hostwrite_slot_bytes;
            std::vector<uint32_t> salt(chips);
            for (size_t chip = 0; chip < chips; ++chip) {
                salt[chip] = 0x3C3C0000u ^ (seq * 0x9E3779B9u) ^ uint32_t(chip * 0x1111u);
                // Poison the record, its trailer and the guard past it, so a stale or stray write shows.
                auto *w = (volatile uint32_t *)(bufs[chip].va + slot_off);
                for (size_t i = 0; i < (rec_bytes + TT_HW_TRAILER_BYTES + hostwrite_guard_bytes) / 4u; ++i) {
                    w[i] = 0xDEADBEEFu ^ seq ^ uint32_t(i);
                }
                std::atomic_thread_fence(std::memory_order_seq_cst);
                TtHostReadCfg cfg{};
                cfg.pcie_coord = pcie_tile_coord;
                const uint64_t addr = bufs[chip].iova + slot_off;
                cfg.addr_lo = uint32_t(addr);
                cfg.addr_hi = uint32_t(addr >> 32);
                cfg.bytes = uint32_t(rec_bytes);
                cfg.read_bytes = hostwrite_chunk;
                cfg.word0 = seq << 12;
                cfg.salt = salt[chip];
                const uint64_t end = bufs[chip].iova + hostwrite_buf_bytes;
                cfg.lo_lo = uint32_t(bufs[chip].iova);
                cfg.lo_hi = uint32_t(bufs[chip].iova >> 32);
                cfg.hi_lo = uint32_t(end);
                cfg.hi_hi = uint32_t(end >> 32);
                cfg.mode = mode;
                cfg.in_bytes = uint32_t(in_bytes);
                constexpr uint32_t body = uint32_t(offsetof(TtHostReadCfg, pcie_coord));
                mm_open_l1(runtime.api, chip, core[chip]);
                runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_HR_CFG_ADDR + body), (const uint8_t *)&cfg + body,
                                             sizeof(cfg) - body);
                read_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_HR_CFG_ADDR + body));
            }
            std::vector<std::thread> threads;
            std::vector<std::string> failures(chips);
            std::vector<double> c_seen(chips, 0.0), c_mmio(chips, 0.0), c_rec(chips, 0.0), c_fence(chips, 0.0), c_rt(chips, 0.0);
            std::atomic<size_t> ready{0u};
            for (size_t chip = 0; chip < chips; ++chip) {
                threads.emplace_back([&, chip]() {
                    ready.fetch_add(1u);
                    while (ready.load() < chips) {
                    }
                    try {
                        const auto *rec = (const volatile uint32_t *)(bufs[chip].va + slot_off);
                        const auto *trailer = rec + rec_bytes / 4u;
                        mm_open_l1(runtime.api, chip, core[chip]);
                        const auto t_post = std::chrono::steady_clock::now();
                        write_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_HR_CFG_ADDR + offsetof(TtHostReadCfg, go)), seq);
                        const auto deadline = t_post + std::chrono::seconds(2);
                        while (trailer[0] != seq) {
                            if (std::chrono::steady_clock::now() > deadline) {
                                throw std::runtime_error("the record's trailer did not reach host memory in 2 s");
                            }
                        }
                        const auto t_seen = std::chrono::steady_clock::now();
                        std::atomic_thread_fence(std::memory_order_acquire);
                        if (mode == 2u) {
                            std::vector<uint32_t> part(in_bytes / 4u);
                            for (size_t i = 0; i < part.size(); ++i) {
                                part[i] = (uint32_t(i) + seq) ^ salt[chip] ^ 0xA5A5A5A5u;
                            }
                            runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_HW_INBOX_ADDR), part.data(), uint32_t(in_bytes));
                            read_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_HW_INBOX_ADDR + uint32_t(in_bytes) - 4u));
                            write_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_HW_INBOX_SEQ_ADDR), seq);
                            c_mmio[chip] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_seen).count();
                        }
                        c_seen[chip] = std::chrono::duration<double, std::micro>(t_seen - t_post).count();
                        // Every byte: the payload, the trailer, and the guard past it (still the poison: nothing written outside).
                        const uint32_t word0 = seq << 12;
                        for (size_t i = 0; i < rec_bytes / 4u; ++i) {
                            if (rec[i] != ((word0 + uint32_t(i)) ^ salt[chip])) {
                                throw std::runtime_error("record word " + std::to_string(i) + " differs");
                            }
                        }
                        if (trailer[1] != ~seq || trailer[2] != uint32_t(rec_bytes) || trailer[3] != salt[chip]) {
                            throw std::runtime_error("the trailer differs");
                        }
                        for (size_t i = 4u; i < TT_HW_TRAILER_BYTES / 4u; ++i) {
                            if (trailer[i] != 0u) {
                                throw std::runtime_error("trailer word " + std::to_string(i) + " differs");
                            }
                        }
                        const size_t g0 = (rec_bytes + TT_HW_TRAILER_BYTES) / 4u;
                        for (size_t i = 0; i < hostwrite_guard_bytes / 4u; ++i) {
                            if (rec[g0 + i] != (0xDEADBEEFu ^ seq ^ uint32_t(g0 + i))) {
                                throw std::runtime_error("guard word " + std::to_string(i) + " past the record was written");
                            }
                        }
                        TtHostReadResult r{};
                        for (;;) {
                            runtime.api.pci_mem_rd_bytes(qb2_scratch_l1_addr(chip, TT_HR_RESULT_ADDR), &r, sizeof(r));
                            if (r.done == seq) {
                                break;
                            }
                            if (std::chrono::steady_clock::now() > deadline) {
                                throw std::runtime_error("the core did not finish in 2 s");
                            }
                        }
                        TtHostWriteResult wr{};
                        runtime.api.pci_mem_rd_bytes(qb2_scratch_l1_addr(chip, TT_HW_RESULT_ADDR), &wr, sizeof(wr));
                        if (r.errors) {
                            throw std::runtime_error("the core refused its config");
                        }
                        if (mode == 2u && wr.in_errors) {
                            throw std::runtime_error("the partial differs on the device: " + std::to_string(wr.in_errors) +
                                                     " words, first " + std::to_string(wr.in_first_bad));
                        }
                        if (mhz[chip]) {
                            c_rec[chip] = double(wr.rec_cycles) / double(mhz[chip]);
                            c_fence[chip] = double(wr.fence_cycles) / double(mhz[chip]);
                            c_rt[chip] = double(wr.rt_cycles) / double(mhz[chip]);
                        }
                    } catch (const std::exception &e) {
                        failures[chip] = e.what();
                    }
                });
            }
            for (auto &t : threads) {
                t.join();
            }
            for (size_t chip = 0; chip < chips; ++chip) {
                if (!failures[chip].empty()) {
                    ok = false;
                    why = "iteration " + std::to_string(it) + " chip " + std::to_string(chip) + ": " + failures[chip];
                    break;
                }
                seen_us.push_back(c_seen[chip]);
                rec_us.push_back(c_rec[chip]);
                fence_us.push_back(c_fence[chip]);
                if (mode == 2u) {
                    mmio_us.push_back(c_mmio[chip]);
                    rt_us.push_back(c_rt[chip]);
                }
            }
        }
        char extra[320] = "";
        if (mode == 2u && !rt_us.empty()) {
            std::snprintf(extra, sizeof(extra),
                          "; partial %zu B: host MMIO + seq %.1f us median (max %.1f); device record start -> partial seen %.1f us "
                          "median (p99 %.1f, max %.1f)",
                          in_bytes, hostwrite_pct(mmio_us, 0.5), hostwrite_pct(mmio_us, 1.0), hostwrite_pct(rt_us, 0.5),
                          hostwrite_pct(rt_us, 0.99), hostwrite_pct(rt_us, 1.0));
        }
        std::printf("HOSTWRITE record %zu B chips %zu x %zu (%zu done): host sees the trailer %.1f us after go median (p99 %.1f, "
                    "max %.1f); device issue -> trailer acked %.1f us median (acks + fence %.1f)%s; %s; AICLK %u-%u MHz\n",
                    rec_bytes, chips, repeat, seen_us.size() / chips, hostwrite_pct(seen_us, 0.5), hostwrite_pct(seen_us, 0.99),
                    hostwrite_pct(seen_us, 1.0), hostwrite_pct(rec_us, 0.5), hostwrite_pct(fence_us, 0.5), extra,
                    ok ? "every byte verified" : ("FAIL at " + why).c_str(), mhz_lo, mhz_hi);
        std::fflush(stdout);
        cleanup();
        close_tt_firmware_runtime(runtime);
    } catch (...) {
        cleanup();
        abort_tt_firmware_runtime(runtime, mesh);
        throw;
    }
    std::printf("HOSTWRITE %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// ---- tt-strata Q-L C2-0: the bulk device-to-host write probe and the host BAR4 DRAM bench ------------------------------------------
namespace {

constexpr size_t hostbulk_max_bytes = 64ull << 20;  // <= 64 MiB a chip (the owner's bound for C2-0, 2026-12-12)
constexpr size_t hostbulk_tail_bytes = 64ull << 10; // the end of each core's slice: its trailer, then a guard that must stay poisoned
constexpr uint32_t hostbulk_chunk = 16384u;

struct HostBulkBuf {
    size_t chip = 0;
    size_t bytes = 0;
    uint8_t *va = nullptr;
    uint64_t iova = 0;
    bool pinned = false;
};

void hostbulk_alloc_pin(HostBulkBuf &b) {
    if (b.bytes == 0u || b.bytes > hostbulk_max_bytes || b.bytes % hostread_align) {
        throw std::runtime_error("bench-hostread --bulk-mib: 2..64 MiB a chip, even");
    }
    // 2 MiB aligned (the slack unmapped), MADV_DONTFORK, pre-dirtied: anonymous memory only (docs/incidents/2026-12-02.md).
    const size_t raw_bytes = b.bytes + hostread_align;
    void *raw = mmap(nullptr, raw_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        throw std::runtime_error(std::string("bench-hostread --bulk-mib: cannot map: ") + std::strerror(errno));
    }
    const uintptr_t lo = uintptr_t(raw), base = (lo + hostread_align - 1u) & ~uintptr_t(hostread_align - 1u);
    if (base > lo) {
        munmap(raw, base - lo);
    }
    if (base + b.bytes < lo + raw_bytes) {
        munmap((void *)(base + b.bytes), lo + raw_bytes - base - b.bytes);
    }
    b.va = (uint8_t *)base;
    madvise(b.va, b.bytes, MADV_DONTFORK);
    std::memset(b.va, 0, b.bytes);
    SiliconDevice *device = silicon_device(b.chip);
    if (!device) {
        throw std::runtime_error("bench-hostread --bulk-mib: chip " + std::to_string(b.chip) + " is not an opened silicon device");
    }
    if (device->legacy_kmd) {
        throw std::runtime_error("bench-hostread --bulk-mib needs KMD >= 2.11.0");
    }
    struct {
        tenstorrent_pin_pages_in in;
        tenstorrent_pin_pages_out_extended out;
    } pin{};
    pin.in.output_size_bytes = sizeof(pin.out);
    pin.in.flags = 0u; // device-writable: FOLL_WRITE + DMA_BIDIRECTIONAL; no NOC_DMA (the low window, no iATU region)
    pin.in.virtual_address = uint64_t(uintptr_t(b.va));
    pin.in.size = b.bytes;
    if (ioctl(device->fd, TENSTORRENT_IOCTL_PIN_PAGES, &pin) != 0) {
        throw std::runtime_error("bench-hostread --bulk-mib: PIN_PAGES (writable) on chip " + std::to_string(b.chip) +
                                 " failed: " + std::strerror(errno));
    }
    b.pinned = true;
    b.iova = pin.out.physical_address;
    require_direct_dma_range(b.iova, b.bytes);
}

void hostbulk_release(HostBulkBuf &b) {
    if (b.pinned) {
        if (SiliconDevice *device = silicon_device(b.chip)) {
            tenstorrent_unpin_pages unpin{};
            unpin.in.virtual_address = uint64_t(uintptr_t(b.va));
            unpin.in.size = b.bytes;
            if (ioctl(device->fd, TENSTORRENT_IOCTL_UNPIN_PAGES, &unpin) != 0) {
                std::fprintf(stderr, "bench-hostread --bulk-mib: UNPIN_PAGES on chip %zu failed: %s\n", b.chip, std::strerror(errno));
            }
        }
        b.pinned = false;
    }
    if (b.va) {
        munmap(b.va, b.bytes);
        b.va = nullptr;
    }
}

inline uint32_t hostbulk_poison(uint32_t seq, size_t word) {
    return 0xDEADBEEFu ^ seq ^ uint32_t(word * 2654435761u);
}

} // namespace

int run_qb2_hostwrite_bulk(TtFirmwareBackend backend, const char *sim_path, size_t chips, size_t mib, size_t n_cores, size_t slots,
                           size_t repeat) {
    if (backend != TtFirmwareBackend::silicon) {
        throw std::runtime_error("bench-hostread --bulk-mib runs on silicon only: it pins host memory");
    }
    if (chips != 1u && chips != 4u) {
        throw std::runtime_error("bench-hostread --bulk-mib: --chips 1 or 4");
    }
    const size_t buf_bytes = mib << 20;
    if (buf_bytes == 0u || buf_bytes > hostbulk_max_bytes || buf_bytes % hostread_align) {
        throw std::runtime_error("bench-hostread --bulk-mib: 2..64 MiB a chip, even");
    }
    if (n_cores == 0u || n_cores > 64u || slots == 0u || slots > TT_HR_MAX_SLOTS) {
        throw std::runtime_error("bench-hostread --bulk-mib: --cores 1..64, --slots 1..15");
    }
    const size_t slice = (buf_bytes / n_cores) & ~size_t(hostbulk_chunk - 1u);
    if (slice < hostbulk_tail_bytes + hostbulk_chunk) {
        throw std::runtime_error("bench-hostread --bulk-mib: too many cores for the buffer");
    }
    const size_t region = ((slice - hostbulk_tail_bytes) / hostbulk_chunk) * hostbulk_chunk; // a core's bytes, a multiple of the chunk
    const TtMeshConfig mesh{chips == 4u ? TtMeshConfig::max_chips * TtMeshConfig::tiles_per_chip : TtMeshConfig::tiles_per_chip};
    TtFirmwareRuntime runtime;
    open_tt_firmware_runtime(runtime, backend, sim_path, mesh);
    std::vector<HostBulkBuf> bufs(chips);
    std::vector<std::vector<uint32_t>> cores(chips);
    bool started = false;
    const auto halt_cores = [&]() {
        if (!started) {
            return;
        }
        for (size_t chip = 0; chip < chips; ++chip) {
            for (uint32_t c : cores[chip]) {
                mm_open_reg(runtime.api, chip, c);
                write_u32(runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr), all_riscv_reset_bits);
            }
        }
    };
    const auto cleanup = [&]() {
        try {
            halt_cores();
        } catch (...) {
        }
        usleep(10000); // a write still in flight lands before its pin goes
        for (HostBulkBuf &b : bufs) {
            try {
                hostbulk_release(b);
            } catch (...) {
            }
        }
    };
    bool ok = true;
    std::string why;
    try {
        for (size_t chip = 0; chip < chips; ++chip) {
            const auto cols = discover_active_tensix_cols(runtime.api, chip);
            for (uint32_t y : {2u, 3u, 4u, 5u, 6u, 7u}) {
                for (uint32_t x : cols) {
                    if (cores[chip].size() < n_cores) {
                        cores[chip].push_back(x | (y << 6));
                    }
                }
            }
            if (cores[chip].size() < n_cores) {
                throw std::runtime_error("bench-hostread --bulk-mib: chip " + std::to_string(chip) + " has too few Tensix cores");
            }
        }
        for (size_t chip = 0; chip < chips; ++chip) {
            HostBulkBuf &b = bufs[chip];
            b.chip = chip;
            b.bytes = buf_bytes;
            const auto t_pin = std::chrono::steady_clock::now();
            hostbulk_alloc_pin(b);
            const double pin_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pin).count();
            std::printf("HOSTBULK pin chip %zu: %zu MiB anonymous, device-writable (PIN_PAGES flags 0), low window: IOVA 0x%llx, "
                        "pinned in %.2f ms; %zu cores x %zu B, %zu writes of %u B in flight each\n",
                        chip, mib, (unsigned long long)b.iova, pin_ms, n_cores, region, slots, hostbulk_chunk);
        }
        std::fflush(stdout);
        started = true;
        halt_cores();
        const TtHostReadCfg zero_cfg{};
        const TtHostReadResult zero_res{};
        const TtHostWriteResult zero_wres{};
        for (size_t chip = 0; chip < chips; ++chip) {
            for (uint32_t c : cores[chip]) {
                mm_open_l1(runtime.api, chip, c);
                write_brisc_image(runtime.api, qb2_scratch_l1_addr(chip, 0u), brisc_hostread_program, uint32_t(sizeof(brisc_hostread_program)));
                runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_HR_CFG_ADDR), &zero_cfg, sizeof(zero_cfg));
                runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_HR_RESULT_ADDR), &zero_res, sizeof(zero_res));
                runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_HW_RESULT_ADDR), &zero_wres, sizeof(zero_wres));
                read_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_HW_RESULT_ADDR));
                mm_open_reg(runtime.api, chip, c);
                write_u32(runtime.api, qb2_scratch_reg_addr(chip, soft_reset_addr), all_riscv_reset_bits & ~brisc_soft_reset_bit);
            }
        }
        usleep(2000);
        std::vector<uint32_t> mhz(chips, 0u);
        for (size_t chip = 0; chip < chips; ++chip) {
            mhz[chip] = hostread_aiclk_mhz(runtime, chip);
        }
        std::vector<double> wall_us, dev_us;
        uint32_t seq = 0u;
        for (size_t it = 0; it < repeat && ok; ++it) {
            if (++seq == 0u) {
                ++seq;
            }
            std::vector<uint32_t> salt(chips);
            for (size_t chip = 0; chip < chips; ++chip) {
                salt[chip] = 0x5A5A0000u ^ (seq * 0x9E3779B9u) ^ uint32_t(chip * 0x1111u);
                auto *w = (volatile uint32_t *)bufs[chip].va;
                for (size_t i = 0; i < buf_bytes / 4u; ++i) {
                    w[i] = hostbulk_poison(seq, i);
                }
                std::atomic_thread_fence(std::memory_order_seq_cst);
                for (size_t k = 0; k < n_cores; ++k) {
                    TtHostReadCfg cfg{};
                    cfg.pcie_coord = pcie_tile_coord;
                    const uint64_t addr = bufs[chip].iova + k * slice;
                    const uint64_t end = addr + slice; // the core's slice: its writes stay inside it
                    cfg.addr_lo = uint32_t(addr);
                    cfg.addr_hi = uint32_t(addr >> 32);
                    cfg.bytes = uint32_t(region);
                    cfg.read_bytes = hostbulk_chunk;
                    cfg.slots = uint32_t(slots);
                    cfg.word0 = (seq << 20) + uint32_t(k << 14);
                    cfg.salt = salt[chip];
                    cfg.lo_lo = uint32_t(addr);
                    cfg.lo_hi = uint32_t(addr >> 32);
                    cfg.hi_lo = uint32_t(end);
                    cfg.hi_hi = uint32_t(end >> 32);
                    cfg.mode = 3u;
                    constexpr uint32_t body = uint32_t(offsetof(TtHostReadCfg, pcie_coord));
                    mm_open_l1(runtime.api, chip, cores[chip][k]);
                    runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, TT_HR_CFG_ADDR + body), (const uint8_t *)&cfg + body,
                                                 sizeof(cfg) - body);
                    read_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_HR_CFG_ADDR + body));
                }
            }
            std::vector<std::thread> threads;
            std::vector<std::string> failures(chips);
            std::vector<double> c_wall(chips, 0.0), c_dev(chips, 0.0);
            std::atomic<size_t> ready{0u};
            for (size_t chip = 0; chip < chips; ++chip) {
                threads.emplace_back([&, chip]() {
                    ready.fetch_add(1u);
                    while (ready.load() < chips) {
                    }
                    try {
                        const auto t_post = std::chrono::steady_clock::now();
                        for (size_t k = 0; k < n_cores; ++k) {
                            mm_open_l1(runtime.api, chip, cores[chip][k]);
                            write_u32(runtime.api, qb2_scratch_l1_addr(chip, TT_HR_CFG_ADDR + offsetof(TtHostReadCfg, go)), seq);
                        }
                        const auto deadline = t_post + std::chrono::seconds(10);
                        for (size_t k = 0; k < n_cores; ++k) {
                            const auto *trailer = (const volatile uint32_t *)(bufs[chip].va + k * slice + region);
                            while (trailer[0] != seq) {
                                if (std::chrono::steady_clock::now() > deadline) {
                                    throw std::runtime_error("core " + std::to_string(k) + "'s trailer did not reach host memory in 10 s");
                                }
                            }
                        }
                        const auto t_seen = std::chrono::steady_clock::now();
                        std::atomic_thread_fence(std::memory_order_acquire);
                        c_wall[chip] = std::chrono::duration<double, std::micro>(t_seen - t_post).count();
                        // Every byte of every slice: the chunks, the trailer, and the poisoned guard after it.
                        for (size_t k = 0; k < n_cores; ++k) {
                            const auto *w = (const volatile uint32_t *)(bufs[chip].va + k * slice);
                            const uint32_t word0 = (seq << 20) + uint32_t(k << 14);
                            for (size_t c = 0; c < region / hostbulk_chunk; ++c) {
                                const volatile uint32_t *cw = w + c * (hostbulk_chunk / 4u);
                                if (cw[0] != word0 + uint32_t(c) || cw[1] != ~(word0 + uint32_t(c))) {
                                    throw std::runtime_error("core " + std::to_string(k) + " chunk " + std::to_string(c) + ": header differs");
                                }
                                for (uint32_t i = 2u; i < hostbulk_chunk / 4u; ++i) {
                                    if (cw[i] != (salt[chip] ^ (i * 0x9E3779B1u))) {
                                        throw std::runtime_error("core " + std::to_string(k) + " chunk " + std::to_string(c) + " word " +
                                                                 std::to_string(i) + " differs");
                                    }
                                }
                            }
                            const volatile uint32_t *tr = w + region / 4u;
                            if (tr[1] != ~seq || tr[2] != uint32_t(region) || tr[3] != salt[chip]) {
                                throw std::runtime_error("core " + std::to_string(k) + ": the trailer differs");
                            }
                            for (size_t i = 4u; i < TT_HW_TRAILER_BYTES / 4u; ++i) {
                                if (tr[i] != 0u) {
                                    throw std::runtime_error("core " + std::to_string(k) + ": trailer word " + std::to_string(i) + " differs");
                                }
                            }
                            const size_t g0 = (k * slice + region + TT_HW_TRAILER_BYTES) / 4u, g1 = ((k + 1u) * slice) / 4u;
                            const auto *all = (const volatile uint32_t *)bufs[chip].va;
                            for (size_t i = g0; i < g1; ++i) {
                                if (all[i] != hostbulk_poison(seq, i)) {
                                    throw std::runtime_error("core " + std::to_string(k) + ": guard word " + std::to_string(i - g0) +
                                                             " past its trailer was written");
                                }
                            }
                        }
                        for (size_t i = (n_cores * slice) / 4u; i < buf_bytes / 4u; ++i) { // the buffer's end past the last slice
                            if (((const volatile uint32_t *)bufs[chip].va)[i] != hostbulk_poison(seq, i)) {
                                throw std::runtime_error("the buffer's end past the last slice was written");
                            }
                        }
                        double max_dev = 0.0;
                        for (size_t k = 0; k < n_cores; ++k) {
                            mm_open_l1(runtime.api, chip, cores[chip][k]);
                            TtHostReadResult r{};
                            for (;;) {
                                runtime.api.pci_mem_rd_bytes(qb2_scratch_l1_addr(chip, TT_HR_RESULT_ADDR), &r, sizeof(r));
                                if (r.done == seq) {
                                    break;
                                }
                                if (std::chrono::steady_clock::now() > deadline) {
                                    throw std::runtime_error("core " + std::to_string(k) + " did not finish in 10 s");
                                }
                            }
                            if (r.errors) {
                                throw std::runtime_error("core " + std::to_string(k) + " refused its config");
                            }
                            if (mhz[chip]) {
                                max_dev = std::max(max_dev, double((uint64_t(r.cycles_hi) << 32) | r.cycles_lo) / double(mhz[chip]));
                            }
                        }
                        c_dev[chip] = max_dev;
                    } catch (const std::exception &e) {
                        failures[chip] = e.what();
                    }
                });
            }
            for (auto &t : threads) {
                t.join();
            }
            for (size_t chip = 0; chip < chips; ++chip) {
                if (!failures[chip].empty()) {
                    ok = false;
                    why = "iteration " + std::to_string(it) + " chip " + std::to_string(chip) + ": " + failures[chip];
                    break;
                }
                wall_us.push_back(c_wall[chip]);
                dev_us.push_back(c_dev[chip]);
            }
        }
        const double bytes_chip = double(region) * double(n_cores);
        const double wall_med = hostwrite_pct(wall_us, 0.5), dev_med = hostwrite_pct(dev_us, 0.5);
        std::printf("HOSTBULK %zu MiB pinned a chip, %.1f MiB written a chip by %zu cores (%zu writes of %u B in flight each), chips %zu x "
                    "%zu: host sees every trailer %.0f us after go median (max %.0f) = %.2f GB/s a chip, %.2f GB/s in all; device "
                    "slowest core %.0f us median = %.2f GB/s a chip; %s\n",
                    mib, bytes_chip / 1048576.0, n_cores, slots, hostbulk_chunk, chips, repeat, wall_med, hostwrite_pct(wall_us, 1.0),
                    wall_med > 0.0 ? bytes_chip / (wall_med * 1e3) : 0.0, wall_med > 0.0 ? bytes_chip * double(chips) / (wall_med * 1e3) : 0.0,
                    dev_med, dev_med > 0.0 ? bytes_chip / (dev_med * 1e3) : 0.0, ok ? "every byte verified" : ("FAIL at " + why).c_str());
        std::fflush(stdout);
        cleanup();
        close_tt_firmware_runtime(runtime);
    } catch (...) {
        cleanup();
        abort_tt_firmware_runtime(runtime, mesh);
        throw;
    }
    std::printf("HOSTBULK %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// The host's own BAR4 path to GDDR6 (write-combined writes, streaming-load reads; the B2 swaps' path): `mib` MiB a chip, spread over
// the 8 channels from offset 0 (no firmware runs: the DRAM is free), all chips at once, one thread a chip; every byte read back checked.
int run_qb2_dram_bar_bench(TtFirmwareBackend backend, const char *sim_path, size_t chips, size_t mib, size_t repeat) {
    if (backend != TtFirmwareBackend::silicon) {
        throw std::runtime_error("bench-hostread --dram-bar-mib runs on silicon only");
    }
    if (chips != 1u && chips != 4u) {
        throw std::runtime_error("bench-hostread --dram-bar-mib: --chips 1 or 4");
    }
    if (mib < 8u || mib > 1024u || mib % 8u) {
        throw std::runtime_error("bench-hostread --dram-bar-mib: 8..1024 MiB a chip, a multiple of 8");
    }
    const size_t bytes = mib << 20, per_ch = bytes / bh_dram_channels;
    const TtMeshConfig mesh{chips == 4u ? TtMeshConfig::max_chips * TtMeshConfig::tiles_per_chip : TtMeshConfig::tiles_per_chip};
    TtFirmwareRuntime runtime;
    open_tt_firmware_runtime(runtime, backend, sim_path, mesh);
    bool ok = true;
    std::string why;
    try {
        std::vector<std::vector<uint32_t>> src(chips, std::vector<uint32_t>(bytes / 4u)), dst(chips, std::vector<uint32_t>(bytes / 4u));
        std::vector<double> wr_ms, rd_ms;
        for (size_t it = 0; it < repeat && ok; ++it) {
            for (size_t chip = 0; chip < chips; ++chip) {
                for (size_t i = 0; i < src[chip].size(); ++i) {
                    src[chip][i] = uint32_t(i * 2654435761u) ^ uint32_t(chip * 0x01010101u) ^ uint32_t(it * 0x9E3779B9u);
                }
                std::fill(dst[chip].begin(), dst[chip].end(), 0u);
            }
            std::vector<double> c_wr(chips, 0.0), c_rd(chips, 0.0);
            std::vector<std::string> failures(chips);
            const auto phase = [&](bool write) {
                std::vector<std::thread> threads;
                std::atomic<size_t> ready{0u};
                for (size_t chip = 0; chip < chips; ++chip) {
                    threads.emplace_back([&, chip]() {
                        ready.fetch_add(1u);
                        while (ready.load() < chips) {
                        }
                        try {
                            const auto t0 = std::chrono::steady_clock::now();
                            for (uint32_t ch = 0; ch < bh_dram_channels; ++ch) {
                                const uint32_t channel = uint32_t(chip * bh_dram_channels + ch);
                                const auto *s = (const std::byte *)src[chip].data() + ch * per_ch;
                                auto *d = (std::byte *)dst[chip].data() + ch * per_ch;
                                if (write) {
                                    write_dram_bytes(runtime.api, channel, 0u, s, per_ch);
                                } else {
                                    for (size_t off = 0; off < per_ch; off += (64u << 20)) {
                                        const uint32_t n = uint32_t(std::min<size_t>(per_ch - off, 64u << 20));
                                        runtime.api.pci_mem_rd_bytes(dram_addr(channel, off), d + off, n);
                                    }
                                }
                            }
                            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                            (write ? c_wr : c_rd)[chip] = ms;
                        } catch (const std::exception &e) {
                            failures[chip] = e.what();
                        }
                    });
                }
                for (auto &t : threads) {
                    t.join();
                }
            };
            phase(true);
            phase(false);
            for (size_t chip = 0; chip < chips && ok; ++chip) {
                if (!failures[chip].empty()) {
                    ok = false;
                    why = "chip " + std::to_string(chip) + ": " + failures[chip];
                } else if (src[chip] != dst[chip]) {
                    size_t i = 0;
                    while (i < src[chip].size() && src[chip][i] == dst[chip][i]) {
                        ++i;
                    }
                    ok = false;
                    why = "chip " + std::to_string(chip) + ": read-back word " + std::to_string(i) + " differs";
                }
                wr_ms.push_back(c_wr[chip]);
                rd_ms.push_back(c_rd[chip]);
            }
        }
        const double w = hostwrite_pct(wr_ms, 0.5), r = hostwrite_pct(rd_ms, 0.5);
        std::printf("DRAMBAR %zu MiB a chip over %zu channels, chips %zu x %zu: host WC write %.1f ms median = %.2f GB/s a chip (%.2f in all); "
                    "host streaming read %.1f ms median = %.2f GB/s a chip (%.2f in all); %s\n",
                    mib, bh_dram_channels, chips, repeat, w, w > 0.0 ? double(bytes) / (w * 1e6) : 0.0,
                    w > 0.0 ? double(bytes) * double(chips) / (w * 1e6) : 0.0, r, r > 0.0 ? double(bytes) / (r * 1e6) : 0.0,
                    r > 0.0 ? double(bytes) * double(chips) / (r * 1e6) : 0.0, ok ? "every byte read back equal" : ("FAIL at " + why).c_str());
        std::fflush(stdout);
        close_tt_firmware_runtime(runtime);
    } catch (...) {
        abort_tt_firmware_runtime(runtime, mesh);
        throw;
    }
    std::printf("DRAMBAR %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
