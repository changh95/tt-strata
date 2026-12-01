// host_read_bench.cpp: Stage D2 microbenchmark. Bandwidth at which Tensix cores of one chip read pinned host memory over PCIe,
// with the pool held as N separate 2 MiB pins (the only pin size that works on this host's identity IOMMU domain:
// docs/tt/host-pin.md). Run it directly (no lease, ADR-017; one device process at a time), with TT_METAL_RUNTIME_ROOT set to the pinned tt-metal checkout.
//
//   host_read_bench [--chunks N] [--cores LIST] [--batch LIST] [--page BYTES] [--gib TARGET] [--device ID]
//
// One JSON line per result on stdout. API use is taken from the pinned headers (tt_metal/api/tt-metalium/experimental/
// pinned_memory.hpp, mesh_device.hpp, distributed.hpp, tt_metal.hpp:340) and from tt_metal/distributed/host_region.cpp:285-363
// (how tt-metal pins a borrowed region and asks for its NOC address) and tt_metal/programming_examples/loopback/loopback.cpp.
#include <fmt/format.h>

#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/pinned_memory.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/tt_metal.hpp>

#include "internal/mesh_device.hpp"

using namespace tt::tt_metal;

namespace {

constexpr uint64_t kChunk = 2ULL << 20;   // one pin = one THP = 2 MiB
constexpr uint32_t kSample = 1024;        // verified bytes at each end of every chunk
constexpr uint32_t kMaxBatch = 8;
constexpr uint32_t kMaxChunks = 128;      // runtime args: 4 + 2 * chunks <= 341 (kernel_types.hpp:50)

std::vector<uint32_t> parse_list(const std::string& s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) {
            j = s.size();
        }
        out.push_back(static_cast<uint32_t>(std::stoul(s.substr(i, j - i))));
        i = j + 1;
    }
    return out;
}

uint32_t pattern(uint32_t chunk, uint32_t word) { return (chunk << 20) | word; }

}  // namespace

int main(int argc, char** argv) {
    uint32_t n_chunks = 16, page = 16384;
    double target_gib = 4.0;
    int device_id = 0;
    bool evict = false;  // write 1 GiB of unrelated memory before each timed run, to push the pool out of the host's L3
    std::vector<uint32_t> cores_list{1, 2, 4, 8}, batch_list{1, 4};
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--chunks") n_chunks = std::stoul(v);
        else if (k == "--page") page = std::stoul(v);
        else if (k == "--gib") target_gib = std::stod(v);
        else if (k == "--device") device_id = std::stoi(v);
        else if (k == "--evict") evict = v != "0";
        else if (k == "--cores") cores_list = parse_list(v);
        else if (k == "--batch") batch_list = parse_list(v);
        else {
            std::fprintf(stderr, "unknown option %s\n", k.c_str());
            return 2;
        }
    }
    if (n_chunks == 0 || n_chunks > kMaxChunks || page == 0 || kChunk % page != 0) {
        std::fprintf(stderr, "bad --chunks (1..%u) or --page (must divide 2 MiB)\n", kMaxChunks);
        return 2;
    }
    for (uint32_t b : batch_list) {
        if (b == 0 || b > kMaxBatch || kChunk % (static_cast<uint64_t>(page) * b) != 0) {
            std::fprintf(stderr, "bad --batch %u (1..%u, page*batch must divide 2 MiB)\n", b, kMaxBatch);
            return 2;
        }
    }

    int rc = 0;
    try {
        std::shared_ptr<distributed::MeshDevice> mesh = distributed::MeshDevice::create_unit_mesh(device_id);
        distributed::MeshCommandQueue& cq = mesh->mesh_command_queue();
        const distributed::MeshCoordinate coord(0, 0);
        IDevice* const dev = internal::get_device(*mesh, coord);
        const auto params = experimental::GetMemoryPinningParameters(*mesh);
        std::printf(
            "{\"step\":\"params\",\"device_id\":%d,\"max_pins\":%u,\"max_total_pin_size\":%llu,\"can_map_to_noc\":%s,"
            "\"supports_read_only\":%s}\n",
            dev->id(),
            params.max_pins,
            static_cast<unsigned long long>(params.max_total_pin_size),
            params.can_map_to_noc ? "true" : "false",
            params.supports_read_only ? "true" : "false");
        std::fflush(stdout);

        // The pool: n_chunks * 2 MiB of anonymous memory, 2 MiB aligned, advised THP, filled with a pattern.
        const uint64_t pool_bytes = n_chunks * kChunk;
        const uint64_t raw_bytes = pool_bytes + kChunk;
        void* raw = mmap(nullptr, raw_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) {
            throw std::runtime_error("mmap failed");
        }
        auto* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + kChunk - 1) & ~(kChunk - 1));
        madvise(base, pool_bytes, MADV_HUGEPAGE);
        for (uint32_t c = 0; c < n_chunks; c++) {
            auto* w = reinterpret_cast<uint32_t*>(base + c * kChunk);
            for (uint32_t j = 0; j < kChunk / 4; j++) {
                w[j] = pattern(c, j);
            }
        }

        // One pin per chunk (map_to_noc=true as host_region.cpp:354 does; on Blackhole it goes through map_for_dma).
        std::vector<std::shared_ptr<experimental::PinnedMemory>> pins;
        std::vector<uint32_t> table;  // lo, hi per chunk
        uint32_t pcie_xy_enc = 0;
        const auto t_pin0 = std::chrono::steady_clock::now();
        for (uint32_t c = 0; c < n_chunks; c++) {
            auto borrowed = std::shared_ptr<uint32_t[]>(reinterpret_cast<uint32_t*>(base + c * kChunk), [](uint32_t*) {});
            HostBuffer view(ttsl::Span<uint32_t>(borrowed.get(), kChunk / 4), MemoryPin(borrowed));
            distributed::MeshCoordinateRangeSet range;
            range.merge(distributed::MeshCoordinateRange(coord, coord));
            auto pinned = experimental::PinnedMemory::Create(*mesh, range, view, /*map_to_noc=*/true);
            if (!pinned) {
                throw std::runtime_error("PinnedMemory::Create returned null");
            }
            const auto noc = pinned->get_noc_addr(dev->id());
            if (!noc.has_value()) {
                throw std::runtime_error("PinnedMemory has no NOC address");
            }
            pcie_xy_enc = noc->pcie_xy_enc;
            table.push_back(static_cast<uint32_t>(noc->addr & 0xFFFFFFFFull));
            table.push_back(static_cast<uint32_t>(noc->addr >> 32));
            if (c < 3) {
                std::printf("{\"step\":\"pin\",\"chunk\":%u,\"noc_addr\":\"0x%llx\",\"pcie_xy_enc\":\"0x%x\"}\n", c,
                            static_cast<unsigned long long>(noc->addr), noc->pcie_xy_enc);
            }
            pins.push_back(std::move(pinned));
        }
        const double pin_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pin0).count();
        std::printf("{\"step\":\"pinned\",\"chunks\":%u,\"pool_mib\":%llu,\"pin_total_ms\":%.2f}\n", n_chunks,
                    static_cast<unsigned long long>(pool_bytes >> 20), pin_ms);
        std::fflush(stdout);

        // L1 area on every worker core: landing slots, then the verification samples. The allocator reserves one page per
        // bank at the same address, which is what loopback.cpp relies on for core (0,0).
        const uint32_t landing_bytes = kMaxBatch * page;
        const uint32_t verify_bytes = n_chunks * 2 * kSample;
        distributed::DeviceLocalBufferConfig l1_cfg{.page_size = landing_bytes + verify_bytes, .buffer_type = BufferType::L1};
        distributed::ReplicatedBufferConfig l1_buf_cfg{.size = landing_bytes + verify_bytes};
        auto l1_area = distributed::MeshBuffer::create(l1_buf_cfg, l1_cfg, mesh.get());
        const uint32_t landing_addr = l1_area->address();
        const uint32_t verify_addr = landing_addr + landing_bytes;

        const auto grid = mesh->compute_with_storage_grid_size();

        auto run = [&](uint32_t cores, uint32_t batch, uint32_t iters, bool* verified) -> double {
            Program program = CreateProgram();
            std::vector<CoreCoord> used;
            for (uint32_t i = 0; i < cores; i++) {
                used.push_back(CoreCoord{i % grid.x, i / grid.x});
            }
            const std::vector<uint32_t> ct{landing_addr, verify_addr, page, batch, static_cast<uint32_t>(kChunk), kSample};
            CoreRangeSet crs;
            for (auto& c : used) {
                crs = crs.merge(CoreRangeSet(CoreRange(c, c)));
            }
            KernelHandle k = CreateKernel(
                program,
                TT_STRATA_KERNEL_DIR "/host_read.cpp",
                crs,
                DataMovementConfig{
                    .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = ct});
            for (uint32_t i = 0; i < cores; i++) {
                std::vector<uint32_t> rt{pcie_xy_enc, n_chunks, iters, (i * n_chunks) / cores};
                rt.insert(rt.end(), table.begin(), table.end());
                SetRuntimeArgs(program, k, used[i], rt);
            }
            distributed::MeshWorkload workload;
            workload.add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(program));
            const auto t0 = std::chrono::steady_clock::now();
            distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
            distributed::Finish(cq);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (verified) {
                bool ok = true;
                for (uint32_t i = 0; i < cores && ok; i++) {
                    std::vector<uint8_t> got(verify_bytes);
                    detail::ReadFromDeviceL1(dev, used[i], verify_addr, std::span<uint8_t>(got));
                    for (uint32_t c = 0; c < n_chunks && ok; c++) {
                        for (uint32_t half = 0; half < 2 && ok; half++) {
                            const auto* w = reinterpret_cast<const uint32_t*>(got.data() + (2 * c + half) * kSample);
                            const uint32_t word0 = half == 0 ? 0 : (kChunk / 4) - kSample / 4;
                            for (uint32_t j = 0; j < kSample / 4; j++) {
                                if (w[j] != pattern(c, word0 + j)) {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    }
                }
                *verified = ok;
            }
            return sec;
        };

        // Fixed cost of a launch (the verification reads plus dispatch): the fastest of five runs with no timed passes.
        double overhead = 1e9;
        bool ok0 = false;
        for (int r = 0; r < 5; r++) {
            overhead = std::min(overhead, run(1, 1, 0, r == 0 ? &ok0 : nullptr));
        }
        std::printf("{\"step\":\"verify\",\"samples_ok\":%s,\"launch_overhead_ms\":%.3f}\n", ok0 ? "true" : "false", overhead * 1e3);
        std::fflush(stdout);
        if (!ok0) {
            rc = 1;
        }

        constexpr uint64_t kScratch = 1ULL << 30;
        void* scratch = evict ? mmap(nullptr, kScratch, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) : nullptr;
        if (evict && scratch == MAP_FAILED) {
            throw std::runtime_error("mmap of the eviction buffer failed");
        }
        for (uint32_t cores : cores_list) {
            if (rc != 0) {
                break;
            }
            for (uint32_t batch : batch_list) {
                const double per_iter_bytes = static_cast<double>(pool_bytes) * cores;
                const uint32_t iters = std::max<uint32_t>(1, static_cast<uint32_t>(target_gib * (1ULL << 30) / per_iter_bytes));
                (void)run(cores, batch, 1, nullptr);  // warm up the JIT and the IOMMU
                if (evict) {
                    std::memset(scratch, static_cast<int>(iters + batch), kScratch);
                }
                bool ok = false;
                const double sec = run(cores, batch, iters, &ok);
                const double bytes = per_iter_bytes * iters;
                const double net = sec - overhead;
                std::printf(
                    "{\"step\":\"bw\",\"cores\":%u,\"page\":%u,\"batch\":%u,\"chunks\":%u,\"pool_mib\":%llu,\"iters\":%u,"
                    "\"bytes\":%.0f,\"seconds\":%.4f,\"gb_per_s\":%.3f,\"evict\":%s,\"samples_ok\":%s}\n",
                    cores, page, batch, n_chunks, static_cast<unsigned long long>(pool_bytes >> 20), iters, bytes, sec,
                    net > 0 ? bytes / net / 1e9 : 0.0, evict ? "true" : "false", ok ? "true" : "false");
                std::fflush(stdout);
                if (!ok) {
                    rc = 1;
                    break;
                }
            }
        }

        pins.clear();
        mesh->close();
        munmap(raw, raw_bytes);
        if (scratch) {
            munmap(scratch, kScratch);
        }
    } catch (const std::exception& e) {
        std::printf("{\"step\":\"error\",\"what\":\"%s\"}\n", e.what());
        std::fprintf(stderr, "host_read_bench: %s\n", e.what());
        return 1;
    }
    return rc;
}
