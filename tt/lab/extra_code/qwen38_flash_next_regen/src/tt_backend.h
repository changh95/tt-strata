// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

// tt-strata Q-L U1-6: right after `tt-smi -r` the QB2's 2-link Ethernet ring may not be up yet (queue292 found no ring twice; a
// later open found it). Discovery failures of that kind throw Qb2EthNotReady, and the silicon open tries again a bounded number of
// times; anything else (e.g. a tt-metal fabric router still running) is not retried.
struct Qb2EthNotReady : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template <class Attempt, class Wait>
auto retry_qb2_eth(Attempt &&attempt, uint32_t tries, Wait &&wait) -> decltype(attempt()) {
    for (uint32_t k = 1u;; ++k) {
        try {
            return attempt();
        } catch (const Qb2EthNotReady &e) {
            if (k >= tries) {
                throw;
            }
            wait(k, e);
        }
    }
}

enum class TtFirmwareBackend {
    sim,
    silicon,
};

struct TtMeshConfig {
    static constexpr size_t max_chips = 4;
    static constexpr size_t tiles_per_chip = 8;
    size_t shard_count = 1;

    constexpr bool valid() const {
        return shard_count == 1 || shard_count == tiles_per_chip || shard_count == max_chips * tiles_per_chip;
    }
    constexpr size_t chip_count() const {
        return shard_count == max_chips * tiles_per_chip ? max_chips : 1;
    }
    constexpr size_t local_shard_count() const {
        return shard_count / chip_count();
    }
};

// Runs the firmware primitive checks (all, or the one named `only`) `repeat` times on fresh inputs.
// Prints one line per check and returns whether all matched the host proxy bit for bit.
bool run_tt_checks(TtFirmwareBackend backend, const char *sim_path, TtMeshConfig mesh, const char *only, size_t repeat);

// Benchmarks and bit-verifies the 4-chip QB2 2-link bidirectional ERISC1 ring collectives
// (L1 decode/MTP sizes and 8-channel striped DRAM AG/RS prefill sizes).
bool run_qb2_eth_bench(TtFirmwareBackend backend, const char *sim_path, size_t repeat);

// Benchmarks and verifies the 480-core 3-TRISC + BRISC 2D-multicast 64x64 matmul (BF16/BFP8/BFP4, LoFi/HiFi2).
bool run_qb2_mm_bench(TtFirmwareBackend backend, const char *sim_path, size_t chips, size_t repeat);

// tt-strata Q-L B0, the device-pull probe: pins `arena_mib` MiB of anonymous host memory a chip (read-only, KMD PIN_PAGES; 2 MiB
// transparent pages, or 4 KiB with `small_pages`), then up to 8 Tensix cores a chip read it over PCIe with NoC reads (brisc_hostread.cpp)
// at the IOVA through the PCIe tile's low window, or with `iatu` through a KMD outbound iATU region: every word verified first, then
// streaming, read-size, in-flight and expert-sized fetch timings, one chip and, with `chips` 4, four at once. Silicon only; prints
// HOSTREAD lines; returns whether every verified word matched. Defined in the tt-lab binary only (hostread_bench.h, TT_LAB_HOSTREAD_BENCH).
bool run_qb2_hostread_bench(TtFirmwareBackend backend, const char *sim_path, size_t chips, size_t arena_mib, size_t repeat,
                            bool iatu, bool small_pages);

// tt-strata Q-L B2, the large-pin probe (`bench-hostread --pin-mib N`): pins `pin_mib` MiB (1024..16384, even) of anonymous
// MADV_HUGEPAGE memory a chip as one pin, or with `chunk_mib` 1024 as 1 GiB pins; prints each pin's IOVA range; verifies every word
// from the device; times a stream over the whole pin and expert / TP4-quarter fetches at its start, middle, end and across a 4 GiB
// IOVA multiple; unpins. Refuses to start unless MemAvailable exceeds the pins + 64 GiB. Returns 0 pass, 1 a verified word differed,
// 5 a PIN_PAGES refusal (everything released, nothing read). Defined in the tt-lab binary only (hostread_bench.h).
int run_qb2_hostpin_probe(TtFirmwareBackend backend, const char *sim_path, size_t chips, size_t pin_mib, size_t chunk_mib,
                          size_t repeat);

// tt-strata Q-L B3 step 1, the device-to-host write probe (`bench-hostread --write-bytes N [--exchange M]`): a 1 MiB anonymous buffer
// a chip pinned device-writable; one core a chip writes an N-byte record + 64-byte trailer into it `repeat` times (every byte checked
// by the host, and 4 KiB past it), with --exchange the host then MMIO-writes an M-byte partial + sequence word into the core's L1,
// which the core checks. Prints HOSTWRITE lines (host-seen latency, device write/fence and round-trip times); returns 0 pass,
// 1 the first mismatch or timeout (it stops there). Defined in the tt-lab binary only (hostread_bench.h).
int run_qb2_hostwrite_probe(TtFirmwareBackend backend, const char *sim_path, size_t chips, size_t rec_bytes, size_t in_bytes,
                            size_t repeat);
// tt-strata Q-L C2-0, the bulk device-to-host write probe (`bench-hostread --bulk-mib N [--cores C] [--slots S]`): N (2..64, even) MiB
// of anonymous memory a chip pinned device-writable; C cores a chip each write their slice (S non-posted 16 KiB writes in flight,
// firmware mode 3), then a trailer; the host waits for every trailer and checks every byte of the buffer (chunk headers, pattern,
// trailers, the poisoned guards). Prints a HOSTBULK line (host-seen and device rates); returns 0 pass, 1 the first mismatch or timeout.
int run_qb2_hostwrite_bulk(TtFirmwareBackend backend, const char *sim_path, size_t chips, size_t mib, size_t cores, size_t slots,
                           size_t repeat);
// tt-strata Q-L C2-0, the host's BAR4 path to GDDR6 (`bench-hostread --dram-bar-mib N`): N MiB a chip over the 8 channels, written
// (write-combined) and read back (streaming loads) by one host thread a chip, all chips at once; every byte compared. DRAMBAR line.
int run_qb2_dram_bar_bench(TtFirmwareBackend backend, const char *sim_path, size_t chips, size_t mib, size_t repeat);
