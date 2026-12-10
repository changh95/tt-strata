// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// tt-strata Q-L B3 (H2): the host CPU expert lane's compute core (the pool behind q38lane::compute_slot()).
//
// A layer's CPU routes (expert, row, route weight) on the MoE input rows -> FP32 [rows][2560] partials
// `sum over routes of weight * expert(x[row])` (routed experts only; the shared expert stays on the device).
//
// The experts are the pack's own GGUF slices, read IN PLACE from the read-only file mapping (tt-lab's GgufFile: PROT_READ,
// MAP_PRIVATE; never pinned, docs/incidents/2026-12-02.md), in each tensor's own ggml type: Q2_0 for the Q2_0 pack, the IQ
// types for the Coder / IQ3_S packs. The arithmetic is Strata's upstream CPU expert path, unmodified (fork rule):
// `strata::kernels::cpu::ExpertPool::run_split_multi_native` with a per-job `NativeFmt` (the "149-cold" zero-copy form:
// the gate rows are the blob, up and down at their distance in the mapping), Strata's AVX-512 Q2_0 rows for Q2_0
// projections and its IQ / ggml-cpu rows for the others, activations quantized by the weight type's contract (Q2_0:
// Strata's int8 rows; IQ: the ggml vec_dot_type). Results are close to, not equal to, the device's bfp4 experts.
//
// This header keeps Strata's headers out of tt-lab's translation units (the implementation is qwen38_cpu_lane_pool.cpp).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "qwen38_cpu_lane.h" // q38lane::CpuLaneRoute / CpuLaneJob / compute_slot() (the lane's host side)

namespace q38lane {

// One layer's routed experts: expert-major GGUF tensors (ne [2560, 640, E] gate / up, [640, 2560, E] down).
struct PoolLayer {
    const uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;
    uint32_t gu_type = 0, d_type = 0; // ggml types (gate and up must share one)
    uint32_t n_experts = 0;
};

struct CpuLanePoolOpts {
    std::string pack_dir, tier;                     // register_pool_compute / open_pack: the GGUF pack and its tier
    std::vector<int> cores = {1, 2, 3, 4, 5, 6, 7}; // worker CPUs (core 0 and its sibling stay with the OS and the server)
    bool host_works = true;                         // the calling thread drains jobs too
    bool pin = true;                                // pin the workers (and nothing else)
    bool willneed = false;                          // open_pack: start readahead of every expert range
    int host_cpu = -1; // >= 0: pin the constructing (= computing) thread there AFTER the pool is built (B3-0's best: 9, the
                       // sibling of worker 1); -1 leaves the caller's placement alone
};

constexpr uint32_t kCpuLaneMaxRows = 32u;
constexpr uint32_t kCpuLaneDim = 2560u, kCpuLaneFf = 640u;

class CpuLanePool {
  public:
    // The pack's GGUF shards `<opt.pack_dir>/*-<opt.tier>-*-of-*.gguf`; every backbone layer's routed experts. Throws on a
    // missing tensor, a gate/up type mismatch, a type ggml-cpu cannot dot, or a CPU without the kernels' ISA.
    static std::unique_ptr<CpuLanePool> open_pack(const CpuLanePoolOpts &opt);
    // Layers given directly (tests); the memory stays the caller's.
    CpuLanePool(std::vector<PoolLayer> layers, const CpuLanePoolOpts &opt = {});
    ~CpuLanePool();
    CpuLanePool(const CpuLanePool &) = delete;
    CpuLanePool &operator=(const CpuLanePool &) = delete;

    // out: FP32 [rows][2560], overwritten. Not thread-safe: one caller (the lane loop).
    void compute(const CpuLaneJob &job, float *out);

    uint32_t n_layers() const;
    const PoolLayer &layer(uint32_t layer) const; // the mapped tensors (tests' float reference reads them)
    uint32_t n_experts(uint32_t layer) const;
    uint32_t gu_type(uint32_t layer) const;
    uint32_t d_type(uint32_t layer) const;
    std::string describe() const;      // pool placement, layer types, mapped bytes
    uint64_t expert_bytes() const;     // bytes of every routed expert the lane maps
    // Page cache: readahead of / drop every expert range of a layer (the file's pages, not this process's memory).
    void willneed(uint32_t layer) const;
    void drop_cache(uint32_t layer) const;
    // Pool phase times so far, ms: gate/up rows, intermediate quantization, down rows.
    void phase_ms(double &gu, double &q, double &down) const;

  private:
    struct Impl;
    explicit CpuLanePool(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// The engine's entry: build the pool and the GGUF expert store from `opt` and set compute_slot() to it (process-wide; a
// second call replaces the first). Call it BEFORE the engine pins its threads (the pool reads the caller's allowed CPUs
// when it is built) and before UnifiedEngine checks compute_slot() (TT_Q38_CPU_LANE=1). Returns the pool's description.
std::string register_pool_compute(const CpuLanePoolOpts &opt);
// Clears compute_slot() and frees the pool (engine shutdown).
void unregister_pool_compute();
// The registered pool (nullptr when none): e.g. to check its per-layer expert count against the .ttq's.
const CpuLanePool *registered_pool();
// TT_Q38_CPU_LANE_PACK=<dir>:<tier> (required; the GGUF pack the .ttq was converted from), TT_Q38_CPU_LANE_CORES=1,2,...
// (default 1-7), TT_Q38_CPU_LANE_HOST_WORKS=0|1 (default 1), TT_Q38_CPU_LANE_HOST_CPU=n (default -1: leave the calling
// thread alone), TT_Q38_CPU_LANE_WILLNEED=0|1 (default 0). Throws on a malformed value or a missing pack.
CpuLanePoolOpts pool_opts_from_env();

} // namespace q38lane
