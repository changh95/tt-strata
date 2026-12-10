// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// tt-strata Q-L B3 (H2): CPU tests of the CPU expert lane's pool (qwen38_cpu_lane_pool.h).
//   test-cpu-lane-pool       correctness: synthetic experts quantized by ggml (Q2_0, IQ4_NL, IQ4_XS, IQ3_S, mixed
//                            gate/up and down types, a route group past MAXT rows), then real experts of the packs in
//                            $STRATA_DATA/packs when present (Q2_0; the Coder's IQ1_M tier), each against a float
//                            reference on ggml's own dequantization (FP32 activations: the gap includes the int8 / Q8_K
//                            activation contract).
//   test-cpu-lane-pool --bench  per-expert time of the Q2_0 pack at 1 / 2 / 5 rows, n distinct experts a layer, drawn from
//                            4 layers (~2.8 GB, far past L3: every expert a DRAM read), as B3-0's bench_q2_lane.
#include "qwen38_cpu_lane_pool.h"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <vector>

using namespace q38lane;

namespace {

int g_fail = 0;

void check(bool ok, const char *what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

float bf16_to_f32(uint16_t v) {
    const uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// One expert's float rows from its GGUF slices (ggml's own to_float).
void dequant_rows(uint32_t type, const uint8_t *src, int64_t rows, int64_t cols, std::vector<float> &out) {
    out.resize(size_t(rows * cols));
    const auto *tr = ggml_get_type_traits(ggml_type(type));
    const size_t rb = ggml_row_size(ggml_type(type), cols);
    for (int64_t r = 0; r < rows; ++r) tr->to_float(src + size_t(r) * rb, out.data() + size_t(r * cols), cols);
}

// Float reference: out[row] = sum over routes of w * down(silu(gate x) * (up x)), x the BF16 rows as FP32.
void reference(const PoolLayer &ly, const CpuLaneJob &job, std::vector<double> &out) {
    const int64_t H = kCpuLaneDim, F = kCpuLaneFf;
    const size_t gs = ggml_row_size(ggml_type(ly.gu_type), H) * size_t(F);
    const size_t ds = ggml_row_size(ggml_type(ly.d_type), F) * size_t(H);
    out.assign(size_t(job.rows) * H, 0.0);
    std::vector<float> wg, wu, wd;
    std::vector<double> h(static_cast<size_t>(F));
    for (uint32_t i = 0; i < job.n_routes; ++i) {
        const CpuLaneRoute &r = job.routes[i];
        dequant_rows(ly.gu_type, ly.gate + size_t(r.expert) * gs, F, H, wg);
        dequant_rows(ly.gu_type, ly.up + size_t(r.expert) * gs, F, H, wu);
        dequant_rows(ly.d_type, ly.down + size_t(r.expert) * ds, H, F, wd);
        const uint16_t *x = job.x_bf16 + size_t(r.row) * H;
        for (int64_t j = 0; j < F; ++j) {
            double g = 0.0, u = 0.0;
            for (int64_t k = 0; k < H; ++k) {
                const double xv = bf16_to_f32(x[k]);
                g += xv * wg[size_t(j * H + k)];
                u += xv * wu[size_t(j * H + k)];
            }
            h[size_t(j)] = g / (1.0 + std::exp(-g)) * u;
        }
        for (int64_t o = 0; o < H; ++o) {
            double acc = 0.0;
            for (int64_t j = 0; j < F; ++j) acc += h[size_t(j)] * wd[size_t(o * F + j)];
            out[size_t(r.row) * H + size_t(o)] += double(r.weight) * acc;
        }
    }
}

// Max over rows of |dev - ref| / |ref|.
double max_rel(const std::vector<float> &dev, const std::vector<double> &ref, uint32_t rows) {
    double worst = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        double e2 = 0.0, r2 = 0.0;
        for (uint32_t k = 0; k < kCpuLaneDim; ++k) {
            const double d = dev[size_t(r) * kCpuLaneDim + k], f = ref[size_t(r) * kCpuLaneDim + k];
            e2 += (d - f) * (d - f);
            r2 += f * f;
        }
        if (r2 > 0.0) worst = std::max(worst, std::sqrt(e2 / r2));
    }
    return worst;
}

// Random rows, each routed to `k` distinct experts with softmax-like weights.
void make_job(std::mt19937 &rng, uint32_t rows, uint32_t k, uint32_t n_exp, std::vector<uint16_t> &x,
              std::vector<CpuLaneRoute> &routes) {
    std::normal_distribution<float> nd(0.f, 1.f);
    x.resize(size_t(rows) * kCpuLaneDim);
    for (auto &v : x) v = f32_to_bf16(nd(rng));
    routes.clear();
    std::uniform_int_distribution<uint32_t> pick(0, n_exp - 1);
    std::uniform_real_distribution<float> uw(0.05f, 1.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        std::vector<uint32_t> es;
        while (es.size() < k) {
            const uint32_t e = pick(rng);
            if (std::find(es.begin(), es.end(), e) == es.end()) es.push_back(e);
        }
        float sum = 0.f;
        std::vector<float> w(k);
        for (auto &v : w) sum += (v = uw(rng));
        for (uint32_t i = 0; i < k; ++i) routes.push_back({uint16_t(es[i]), uint16_t(r), w[i] / sum});
    }
}

// Synthetic experts of one layer quantized by ggml (expert-major, like the pack's tensors).
struct SynthLayer {
    std::vector<uint8_t> gate, up, down;
    PoolLayer ly;
};

bool make_synth(uint32_t gu_type, uint32_t d_type, uint32_t n_exp, std::mt19937 &rng, SynthLayer &s) {
    for (uint32_t t : {gu_type, d_type})
        if (ggml_quantize_requires_imatrix(ggml_type(t))) return false;
    const int64_t H = kCpuLaneDim, F = kCpuLaneFf;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> w;
    auto quant = [&](uint32_t type, int64_t rows, int64_t cols, float sigma, std::vector<uint8_t> &dst) {
        const size_t rb = ggml_row_size(ggml_type(type), cols);
        dst.assign(rb * size_t(rows) * n_exp, 0u);
        w.resize(size_t(rows * cols));
        for (uint32_t e = 0; e < n_exp; ++e) {
            for (auto &v : w) v = sigma * nd(rng);
            ggml_quantize_chunk(ggml_type(type), w.data(), dst.data() + rb * size_t(rows) * e, 0, rows, cols, nullptr);
        }
    };
    quant(gu_type, F, H, 1.0f / std::sqrt(float(H)), s.gate);
    quant(gu_type, F, H, 1.0f / std::sqrt(float(H)), s.up);
    quant(d_type, H, F, 1.0f / std::sqrt(float(F)), s.down);
    s.ly = {s.gate.data(), s.up.data(), s.down.data(), gu_type, d_type, n_exp};
    return true;
}

bool exists(const std::string &p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0;
}

std::string data_dir() {
    const char *d = std::getenv("STRATA_DATA");
    return d ? d : "/home/ttuser/experiments/strata/strata-data";
}

void test_synthetic() {
    std::mt19937 rng(7);
    struct Case {
        uint32_t gu, d;
    };
    const Case cases[] = {{42u, 42u}, {20u, 42u}, {23u, 20u}, {21u, 20u}, {42u, 20u}};
    std::vector<SynthLayer> synth(sizeof(cases) / sizeof(cases[0]));
    std::vector<PoolLayer> layers;
    std::vector<size_t> case_of;
    for (size_t i = 0; i < synth.size(); ++i) {
        if (!make_synth(cases[i].gu, cases[i].d, 12u, rng, synth[i])) {
            std::printf("  synthetic %s/%s: skipped (the type needs an importance matrix)\n",
                        ggml_type_name(ggml_type(cases[i].gu)), ggml_type_name(ggml_type(cases[i].d)));
            continue;
        }
        layers.push_back(synth[i].ly);
        case_of.push_back(i);
    }
    CpuLanePoolOpts opt;
    opt.host_cpu = 9;
    CpuLanePool lane(layers, opt);
    std::printf("  lane: %s\n", lane.describe().c_str());
    for (uint32_t l = 0; l < lane.n_layers(); ++l) {
        for (uint32_t rows : {1u, 5u, 12u}) {
            std::vector<uint16_t> x;
            std::vector<CpuLaneRoute> routes;
            if (rows == 12u) { // every row on expert 3 (a group past MAXT = 8 rows) plus a second route
                make_job(rng, rows, 1u, 12u, x, routes);
                for (auto &r : routes) r.expert = 3u, r.weight = 0.6f;
                for (uint32_t r = 0; r < rows; ++r) routes.push_back({uint16_t(5u + (r % 4u)), uint16_t(r), 0.4f});
            } else {
                make_job(rng, rows, rows == 1u ? 1u : 3u, 12u, x, routes);
            }
            CpuLaneJob job{l, rows, x.data(), routes.data(), uint32_t(routes.size())};
            std::vector<float> dev(size_t(rows) * kCpuLaneDim);
            lane.compute(job, dev.data());
            std::vector<double> ref;
            reference(layers[l], job, ref);
            const double rel = max_rel(dev, ref, rows);
            const double bound = 0.05;
            std::printf("  synthetic %s/%s rows=%u routes=%zu: max rel %.3e (bound %.2f)\n",
                        ggml_type_name(ggml_type(layers[l].gu_type)), ggml_type_name(ggml_type(layers[l].d_type)), rows,
                        routes.size(), rel, bound);
            check(rel < bound, "synthetic expert rows vs the float reference");
        }
    }
    // No routes: zero output; out-of-range input: an exception.
    std::vector<float> dev(kCpuLaneDim, 1.0f);
    std::vector<uint16_t> x(kCpuLaneDim, 0u);
    CpuLaneJob none{0u, 1u, x.data(), nullptr, 0u};
    lane.compute(none, dev.data());
    check(std::all_of(dev.begin(), dev.end(), [](float v) { return v == 0.0f; }), "no routes gives zeros");
    CpuLaneRoute bad{999u, 0u, 1.0f};
    CpuLaneJob badj{0u, 1u, x.data(), &bad, 1u};
    bool threw = false;
    try {
        lane.compute(badj, dev.data());
    } catch (const std::exception &) {
        threw = true;
    }
    check(threw, "an expert id past E is refused");
}

void test_pack(const std::string &dir, const std::string &tier, std::initializer_list<uint32_t> test_layers) {
    if (!exists(dir)) {
        std::printf("  pack %s: absent, skipped\n", tier.c_str());
        return;
    }
    CpuLanePoolOpts opt;
    opt.pack_dir = dir;
    opt.tier = tier;
    opt.host_cpu = 9;
    auto lane = CpuLanePool::open_pack(opt);
    std::printf("  pack %s: %s\n", tier.c_str(), lane->describe().c_str());
    std::mt19937 rng(11);
    for (uint32_t l : test_layers) {
        if (l >= lane->n_layers()) continue;
        const uint32_t E = lane->n_experts(l);
        std::vector<uint16_t> x;
        std::vector<CpuLaneRoute> routes;
        make_job(rng, 3u, 2u, E, x, routes);
        routes[0].expert = 0u;
        routes[1].expert = uint16_t(E - 1u);
        CpuLaneJob job{l, 3u, x.data(), routes.data(), uint32_t(routes.size())};
        std::vector<float> dev(3u * kCpuLaneDim);
        lane->compute(job, dev.data());
        std::vector<double> ref;
        const PoolLayer &view = lane->layer(l); // the reference dequantizes the same mapped slices through ggml
        reference(view, job, ref);
        const double rel = max_rel(dev, ref, 3u);
        const double bound = 0.05;
        std::printf("  pack %s layer %u (%s/%s, E=%u) experts 0, %u, ...: max rel %.3e (bound %.2f)\n", tier.c_str(), l,
                    ggml_type_name(ggml_type(view.gu_type)), ggml_type_name(ggml_type(view.d_type)), E, E - 1u, rel, bound);
        check(rel < bound, "real experts vs the float reference");
    }
}

void test_register() {
    const std::string dir = data_dir() + "/packs/ista-qwen3.8-flash-next-gsq-rco";
    bool threw = false;
    setenv("TT_Q38_CPU_LANE_PACK", "no-tier-given", 1);
    try {
        (void)pool_opts_from_env();
    } catch (const std::exception &) {
        threw = true;
    }
    check(threw, "TT_Q38_CPU_LANE_PACK without a tier is refused");
    setenv("TT_Q38_CPU_LANE_PACK", (dir + ":Q2_0").c_str(), 1);
    setenv("TT_Q38_CPU_LANE_CORES", "1-3,4,5-7", 1);
    setenv("TT_Q38_CPU_LANE_HOST_CPU", "9", 1);
    const CpuLanePoolOpts o = pool_opts_from_env();
    check(o.pack_dir == dir && o.tier == "Q2_0" && o.cores.size() == 7u && o.cores[6] == 7 && o.host_cpu == 9 && o.host_works,
          "pool_opts_from_env parses the pack, the cores and the host CPU");
    unsetenv("TT_Q38_CPU_LANE_PACK");
    unsetenv("TT_Q38_CPU_LANE_CORES");
    unsetenv("TT_Q38_CPU_LANE_HOST_CPU");
    if (!exists(dir)) {
        std::printf("  register: no Q2_0 pack, skipped\n");
        return;
    }
    check(!compute_slot(), "no compute registered before");
    const std::string desc = register_pool_compute(o);
    check(bool(compute_slot()) && registered_pool() != nullptr, "register_pool_compute sets compute_slot()");
    std::mt19937 rng(5);
    std::vector<uint16_t> x;
    std::vector<CpuLaneRoute> routes;
    make_job(rng, 2u, 2u, 512u, x, routes);
    CpuLaneJob job{12u, 2u, x.data(), routes.data(), uint32_t(routes.size())};
    std::vector<float> dev(2u * kCpuLaneDim);
    compute_slot()(job, dev.data());
    std::vector<double> ref;
    reference(registered_pool()->layer(12u), job, ref);
    const double rel = max_rel(dev, ref, 2u);
    std::printf("  register: %s; compute_slot() layer 12: max rel %.3e\n", desc.c_str(), rel);
    check(rel < 0.05, "compute_slot() matches the float reference");
    unregister_pool_compute();
    check(!compute_slot() && registered_pool() == nullptr, "unregister_pool_compute clears the slot");
}

void bench_loop(CpuLanePool &lane, std::vector<uint32_t> layers, const char *what) {
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> x(8u * kCpuLaneDim);
    for (auto &v : x) v = f32_to_bf16(nd(rng));
    std::vector<float> out(8u * kCpuLaneDim);
    for (uint32_t nt : {1u, 2u, 5u}) {
        for (uint32_t n : {1u, 2u, 5u, 10u}) {
            std::vector<double> ms;
            for (int it = 0; it < 205; ++it) {
                const uint32_t l = layers[size_t(it) % layers.size()];
                std::vector<CpuLaneRoute> routes;
                std::vector<uint32_t> es;
                std::uniform_int_distribution<uint32_t> pick(0, lane.n_experts(l) - 1u);
                while (es.size() < n) {
                    const uint32_t e = pick(rng);
                    if (std::find(es.begin(), es.end(), e) == es.end()) es.push_back(e);
                }
                for (uint32_t e : es)
                    for (uint32_t t = 0; t < nt; ++t) routes.push_back({uint16_t(e), uint16_t(t), 0.1f});
                CpuLaneJob job{l, nt, x.data(), routes.data(), uint32_t(routes.size())};
                const auto t0 = std::chrono::steady_clock::now();
                lane.compute(job, out.data());
                const double v = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (it >= 5) ms.push_back(v);
            }
            std::sort(ms.begin(), ms.end());
            const double med = ms[ms.size() / 2], p10 = ms[ms.size() / 10], p90 = ms[ms.size() * 9 / 10];
            std::printf("bench [%s] rows=%u experts=%u: %.4f ms a layer (p10 %.4f, p90 %.4f), %.1f us an expert\n", what, nt, n,
                        med, p10, p90, 1000.0 * med / n);
        }
    }
    double gu, q, dn;
    lane.phase_ms(gu, q, dn);
    std::printf("bench [%s] pool phases ms: gate/up %.1f, quant %.1f, down %.1f\n", what, gu, q, dn);
}


// anon = true: the 4 layers' expert tensors copied into anonymous 2 MiB-aligned memory with MADV_HUGEPAGE (the form of
// B3-0's blobs: huge pages, no page cache), to tell the GGUF-in-place mapping's cost from the kernels'.
void bench(bool anon) {
    const std::string dir = data_dir() + "/packs/ista-qwen3.8-flash-next-gsq-rco";
    if (!exists(dir)) {
        std::printf("bench: no Q2_0 pack at %s\n", dir.c_str());
        return;
    }
    CpuLanePoolOpts opt;
    opt.pack_dir = dir;
    opt.tier = "Q2_0";
    opt.host_cpu = 9;
    auto lane = CpuLanePool::open_pack(opt);
    const uint32_t layers[4] = {3u, 17u, 29u, 41u};
    std::vector<std::pair<void *, size_t>> anon_maps;
    if (anon) {
        std::vector<PoolLayer> copies;
        for (uint32_t l : layers) {
            const PoolLayer &v = lane->layer(l);
            const size_t gs = ggml_row_size(ggml_type(v.gu_type), kCpuLaneDim) * kCpuLaneFf * v.n_experts;
            const size_t ds = ggml_row_size(ggml_type(v.d_type), kCpuLaneFf) * kCpuLaneDim * v.n_experts;
            const size_t bytes = ((2 * gs + ds) + (2u << 20) - 1) & ~size_t((2u << 20) - 1);
            void *m = mmap(nullptr, bytes + (2u << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (m == MAP_FAILED) { std::printf("bench: mmap failed\n"); return; }
            auto *a = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(m) + (2u << 20) - 1) & ~uintptr_t((2u << 20) - 1));
            (void)madvise(a, bytes, MADV_HUGEPAGE);
            std::memcpy(a, v.gate, gs);
            std::memcpy(a + gs, v.up, gs);
            std::memcpy(a + 2 * gs, v.down, ds);
            anon_maps.push_back({m, bytes + (2u << 20)});
            copies.push_back({a, a + gs, a + 2 * gs, v.gu_type, v.d_type, v.n_experts});
        }
        lane.reset();
        auto direct = std::make_unique<CpuLanePool>(copies, opt);
        bench_loop(*direct, {0u, 1u, 2u, 3u}, "anon huge pages");
        direct.reset();
        for (auto &mp : anon_maps) munmap(mp.first, mp.second);
        return;
    }
    std::printf("bench: %s\n", lane->describe().c_str());
    // Touch every page of the 4 layers' experts once (page cache -> DRAM), then draw experts at random from them.
    volatile uint64_t sink = 0;
    for (uint32_t l : layers) {
        lane->willneed(l);
        const PoolLayer &v = lane->layer(l);
        const size_t gs = ggml_row_size(ggml_type(v.gu_type), kCpuLaneDim) * kCpuLaneFf;
        const size_t ds = ggml_row_size(ggml_type(v.d_type), kCpuLaneFf) * kCpuLaneDim;
        for (const uint8_t *p : {v.gate, v.up}) for (size_t o = 0; o < gs * v.n_experts; o += 4096) sink = sink + p[o];
        for (size_t o = 0; o < ds * v.n_experts; o += 4096) sink = sink + v.down[o];
    }
    bench_loop(*lane, {layers[0], layers[1], layers[2], layers[3]}, "GGUF in place (page cache)");
    std::printf("bench (sink %llu)\n", (unsigned long long)sink);
}

} // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc > 1 && (std::string(argv[1]) == "--bench" || std::string(argv[1]) == "--bench-anon")) {
        bench(std::string(argv[1]) == "--bench-anon");
        return 0;
    }
    std::printf("cpu lane: synthetic experts\n");
    test_synthetic();
    std::printf("cpu lane: real experts\n");
    test_pack(data_dir() + "/packs/ista-qwen3.8-flash-next-gsq-rco", "Q2_0", {0u, 47u});
    test_pack(data_dir() + "/packs/ista-qwen3.8-flash-next-gsq-rco-coder", "IQ1_M", {0u, 1u, 23u, 47u});
    std::printf("cpu lane: registration\n");
    test_register();
    std::printf("cpu lane: %s\n", g_fail ? "FAIL" : "pass");
    return g_fail ? 1 : 0;
}
