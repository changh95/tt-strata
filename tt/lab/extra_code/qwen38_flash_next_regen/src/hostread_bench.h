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
                runtime.api.pci_mem_wr_bytes(qb2_scratch_l1_addr(chip, 0u), brisc_hostread_program, sizeof(brisc_hostread_program));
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
