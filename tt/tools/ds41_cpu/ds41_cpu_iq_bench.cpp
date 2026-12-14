// tt-strata Q-D D2 (path A's misses): DeepSeek-V4.1-Flash routed experts in their pack codes on the host CPU, with ggml-cpu's own
// vec_dot for each type (the per-row dot products of Strata's CPU expert lane before its format kernels; those are compiled for
// Qwen's 2,560 / 640 shape). Input: a blob of whole experts [gate rows | up rows | down rows] in the GGUF's types, read into
// anonymous memory (host RAM, far past L3). For T threads and nt tokens: every thread takes experts in turn; an expert is
// silu(gate . x) * (up . x) over its n_ff rows, then down . h over its n_embd rows, for each token. Prints ms an expert and GB/s of
// expert bytes. Built and driven by tt/tools/ds41_cpu_iq_bench.py.
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 9) {
        std::fprintf(stderr, "usage: %s BLOB GU_TYPE D_TYPE N_EMBD N_FF N_EXPERTS THREADS(csv) TOKENS(csv) [ROUNDS]\n", argv[0]);
        return 2;
    }
    const std::string blob_path = argv[1];
    const auto gu = ggml_type(std::atoi(argv[2])), dt = ggml_type(std::atoi(argv[3]));
    const int64_t n_embd = std::atoll(argv[4]), n_ff = std::atoll(argv[5]);
    const int n_exp = std::atoi(argv[6]);
    auto csv = [](const char *s) {
        std::vector<int> v;
        for (const char *p = s; *p;) {
            v.push_back(std::atoi(p));
            while (*p && *p != ',') ++p;
            if (*p == ',') ++p;
        }
        return v;
    };
    const std::vector<int> threads = csv(argv[7]), tokens = csv(argv[8]);
    const int rounds = argc > 9 ? std::atoi(argv[9]) : 3;
    ggml_cpu_init();
    const auto *tg = ggml_get_type_traits_cpu(gu);
    const auto *td = ggml_get_type_traits_cpu(dt);
    if (!tg->vec_dot || !td->vec_dot) {
        std::fprintf(stderr, "no vec_dot for a type\n");
        return 2;
    }
    const size_t gu_row = ggml_row_size(gu, n_embd), d_row = ggml_row_size(dt, n_ff);
    const size_t per = 2 * size_t(n_ff) * gu_row + size_t(n_embd) * d_row;
    std::vector<uint8_t> blob(per * size_t(n_exp));
    FILE *f = std::fopen(blob_path.c_str(), "rb");
    if (!f || std::fread(blob.data(), 1, blob.size(), f) != blob.size()) {
        std::fprintf(stderr, "cannot read %zu bytes from %s\n", blob.size(), blob_path.c_str());
        return 2;
    }
    std::fclose(f);
    const int max_t = *std::max_element(tokens.begin(), tokens.end());
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t xq_bytes = ggml_row_size(tg->vec_dot_type, n_embd), hq_bytes = ggml_row_size(td->vec_dot_type, n_ff);
    std::vector<std::vector<uint8_t>> xq(max_t, std::vector<uint8_t>(xq_bytes));
    for (int t = 0; t < max_t; ++t) {
        std::vector<float> x(n_embd);
        for (auto &v : x) v = nd(rng);
        ggml_get_type_traits_cpu(tg->vec_dot_type)->from_float(x.data(), xq[t].data(), n_embd);
    }
    std::printf("{\"gu_type\": \"%s\", \"d_type\": \"%s\", \"n_embd\": %lld, \"n_ff\": %lld, \"expert_bytes\": %zu, \"experts\": %d}\n",
                ggml_type_name(gu), ggml_type_name(dt), (long long)n_embd, (long long)n_ff, per, n_exp);
    std::vector<float> sink(64, 0.f);
    for (int nt : tokens) {
        for (int nth : threads) {
            double best = 1e30;
            for (int r = 0; r < rounds; ++r) {
                std::atomic<int> next{0};
                auto work = [&](int k) {
                    std::vector<std::vector<float>> h(nt, std::vector<float>(n_ff));
                    std::vector<std::vector<uint8_t>> hq(nt, std::vector<uint8_t>(hq_bytes));
                    float acc = 0.f;
                    for (int e; (e = next.fetch_add(1)) < n_exp;) {
                        const uint8_t *g = blob.data() + size_t(e) * per, *u = g + size_t(n_ff) * gu_row, *d = u + size_t(n_ff) * gu_row;
                        for (int64_t row = 0; row < n_ff; ++row) {
                            for (int t = 0; t < nt; ++t) {
                                float a, b;
                                tg->vec_dot(int(n_embd), &a, 0, g + row * gu_row, 0, xq[t].data(), 0, 1);
                                tg->vec_dot(int(n_embd), &b, 0, u + row * gu_row, 0, xq[t].data(), 0, 1);
                                h[t][row] = a / (1.f + std::exp(-a)) * b;
                            }
                        }
                        for (int t = 0; t < nt; ++t) {
                            ggml_get_type_traits_cpu(td->vec_dot_type)->from_float(h[t].data(), hq[t].data(), n_ff);
                        }
                        for (int64_t row = 0; row < n_embd; ++row) {
                            for (int t = 0; t < nt; ++t) {
                                float o;
                                td->vec_dot(int(n_ff), &o, 0, d + row * d_row, 0, hq[t].data(), 0, 1);
                                acc += o;
                            }
                        }
                    }
                    sink[k % 64] += acc;
                };
                const auto t0 = std::chrono::steady_clock::now();
                std::vector<std::thread> ts;
                for (int k = 0; k < nth; ++k) ts.emplace_back(work, k);
                for (auto &t : ts) t.join();
                best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            std::printf("{\"tokens\": %d, \"threads\": %d, \"s\": %.4f, \"ms_per_expert\": %.3f, \"gb_per_s\": %.2f}\n", nt, nth, best,
                        1e3 * best / n_exp, double(per) * n_exp / best / 1e9);
            std::fflush(stdout);
        }
    }
    std::fprintf(stderr, "sink %f\n", double(sink[0]));
    return 0;
}
