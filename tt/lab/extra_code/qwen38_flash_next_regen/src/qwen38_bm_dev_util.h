// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Helpers for Track 2 real-weight runner `qwen38-bm-run`: 8 genuinely distinct prompts,
// tiled PLE packing, FNV-64 hashing, and per-core TT_LAB_TRACE dumper.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "qwen38_bm_fw.h"
#include "qwen38_bm_rt.h"
#include "qwen38_hf_tok.h"
#include "qwen38_ref.h"
#include "requant.h"

namespace q38bm_dev {

inline uint64_t fnv1a_u64(const void *data, size_t bytes) {
    uint64_t h = 14695981039346656037ull;
    const auto *p = (const uint8_t *)data;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

inline std::vector<int32_t> parse_token_csv(const char *s) {
    if (!s || !*s) {
        // Default chat prompt "<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n" (matches Track 1!).
        return {248045, 846, 198, 9419, 0, 248046, 198, 248045, 74455, 198};
    }
    std::vector<int32_t> toks;
    const char *p = s;
    while (*p) {
        char *end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p)
            break;
        toks.push_back(int32_t(v));
        p = (*end == ',') ? (end + 1) : end;
    }
    return toks;
}

inline const char *wfmt_name(uint32_t wfmt) {
    if (wfmt == TT_Q38_WFMT_BFP4)
        return "bfp4";
    if (wfmt == TT_Q38_WFMT_BFP8)
        return "bfp8";
    return "bf16";
}

// 8 genuinely distinct prompts across math, physics, coding, history, chemistry, SQL, logic, and literature
// (mandatory for honest B=8 distinct-prompt MoE routing — NEVER use identical prompts for B=8 headlines!).
inline std::vector<std::vector<int32_t>> build_distinct_prompts(const std::string &dir, size_t B) {
    static constexpr const char *kPrompts[8] = {
        "Solve step by step: A train travels 180 km in 2.5 hours, then 120 km in 1.5 hours. What is its average speed?",
        "Explain how superconducting qubits achieve quantum superposition and why cryogenic cooling to millikelvin is "
        "required.",
        "Write a clean Python function to merge K sorted linked lists in O(N log K) time using heapq, with complexity "
        "proof.",
        "Compare the economic causes of the fall of the Western Roman Empire with the administrative reforms of "
        "Diocletian.",
        "Balance the redox reaction between potassium permanganate and oxalic acid in acidic aqueous solution and "
        "explain each step.",
        "Write a PostgreSQL query using window functions to compute a 7-day rolling revenue average per customer "
        "segment.",
        "Three boxes are labeled Apples, Oranges, and Mixed, all incorrectly. Picking one fruit from one box, how do "
        "you relabel all three?",
        "Compose a vivid opening paragraph of a science-fiction short story set aboard a solar-sail freighter orbiting "
        "Europa.",
    };
    q38tok::HfBpeTokenizer tok;
    tok.load(dir + "/tokenizer.json");
    std::vector<std::vector<int32_t>> out(B);
    size_t min_len = 1000000u;
    for (size_t u = 0; u < B; ++u) {
        std::vector<int32_t> body = tok.encode(kPrompts[u % 8u]);
        out[u] = {248045, 846, 198};
        out[u].insert(out[u].end(), body.begin(), body.end());
        out[u].insert(out[u].end(), {248046, 198, 248045, 74455, 198});
        min_len = std::min(min_len, out[u].size());
    }
    // Trim body middle slightly so all B prompts have identical length P while keeping exact ChatML header/suffix!
    for (size_t u = 0; u < B; ++u) {
        if (out[u].size() > min_len) {
            const size_t excess = out[u].size() - min_len;
            out[u].erase(out[u].begin() + ptrdiff_t(out[u].size() - 5u - excess), out[u].end() - 5);
        }
    }
    return out;
}

// 8-thread parallel PLE table lookup with MADV_WILLNEED batch prefetch so 32 x 16 = 512 random
// 90-byte lookups into the 27 GB mmap'd ple-table.bin run at high NVMe queue depth instead of QD=1!
class BmFastPleTable {
  public:
    BmFastPleTable() = default;
    ~BmFastPleTable() {
        close_table();
    }
    BmFastPleTable(const BmFastPleTable &) = delete;
    BmFastPleTable &operator=(const BmFastPleTable &) = delete;

    void open_table(const std::string &path, size_t n_threads = 8u) {
        spec_ = qwen38::build_ple_hash_spec();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0)
            throw std::runtime_error("cannot open PLE table: " + path);
        struct stat st{};
        if (fstat(fd_, &st) != 0) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("fstat failed on PLE table: " + path);
        }
        size_ = size_t(st.st_size);
        if (size_ < size_t(spec_.total_rows) * 90u) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("PLE table truncated");
        }
        void *p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("mmap failed on PLE table");
        }
        data_ = (const uint8_t *)p;
        madvise(p, size_, MADV_RANDOM);
        stop_ = false;
        gen_ = 0u;
        workers_.reserve(n_threads);
        for (size_t tid = 0; tid < n_threads; ++tid) {
            workers_.emplace_back([this, tid, n_threads]() { worker_loop(tid, n_threads); });
        }
    }

    void close_table() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                ++gen_;
            }
            cv_.notify_all();
            for (auto &t : workers_)
                if (t.joinable())
                    t.join();
            workers_.clear();
        }
        if (data_) {
            munmap((void *)data_, size_);
            data_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    // Advance n-gram history without touching mmap pages!
    void advance_history(uint64_t token_id, uint64_t prev[2]) const {
        uint32_t dummy[qwen38::kPleHeads];
        qwen38::ple_hash_token(spec_, token_id, prev, dummy);
    }

    void lookup_seq(const int32_t *toks, uint32_t n_toks, uint64_t prev[2], uint16_t *flat_out) {
        const uint32_t total = n_toks * qwen38::kPleHeads;
        seq_rows_.resize(total);
        for (uint32_t r = 0u; r < n_toks; ++r)
            qwen38::ple_hash_token(spec_, uint64_t(toks[r]), prev, seq_rows_.data() + size_t(r) * qwen38::kPleHeads);
        if (total <= 256u) {
            for (uint32_t idx = 0u; idx < total; ++idx) {
                const size_t byte_off = size_t(seq_rows_[idx]) * 90u;
                const size_t page_off = byte_off & ~size_t(4095u);
                const size_t len = ((byte_off + 90u + 4095u) & ~size_t(4095u)) - page_off;
                if (page_off + len <= size_)
                    madvise((void *)(data_ + page_off), len, MADV_WILLNEED);
            }
        }
        if (workers_.empty() || total <= 16u) {
            for (uint32_t idx = 0u; idx < total; ++idx) {
                const uint32_t r = idx / qwen38::kPleHeads, h = idx % qwen38::kPleHeads;
                unpack_ple_bfp4_row160(data_ + size_t(seq_rows_[idx]) * 90u,
                                       flat_out + size_t(r) * TT_Q38_DIM + h * 160u);
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_rows_ptr_ = seq_rows_.data();
            job_total_ = total;
            job_out_ = flat_out;
            job_tiled_ = false;
            done_cnt_ = 0u;
            ++gen_;
        }
        cv_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&]() { return done_cnt_ == workers_.size(); });
    }

    void lookup_seq_tiled(const int32_t *toks, uint32_t valid_len, uint32_t seq_len, size_t nc, uint64_t prev[2],
                          uint8_t *cbs[4][8]) {
        const uint32_t total = valid_len * qwen38::kPleHeads;
        const uint32_t t_loc = seq_len / uint32_t(nc);
        seq_rows_.resize(total);
        for (uint32_t r = 0u; r < valid_len; ++r)
            qwen38::ple_hash_token(spec_, uint64_t(toks[r]), prev, seq_rows_.data() + size_t(r) * qwen38::kPleHeads);
        auto scatter_one = [&](uint32_t idx) {
            const uint32_t t = idx / qwen38::kPleHeads, h = idx - t * qwen38::kPleHeads;
            uint16_t tmp[160];
            unpack_ple_bfp4_row160(data_ + size_t(seq_rows_[idx]) * 90u, tmp);
            const uint32_t c = t / t_loc, lt = t - c * t_loc;
            const uint32_t mb = lt >> 6, r = lt & 63u, ch = mb & 7u, cb_i = mb >> 3;
            uint8_t *cb = cbs[c][ch];
            for (uint32_t j = 0u; j < 10u; ++j) {
                const uint32_t s = h * 10u + j, kn = s >> 2, fc = s & 3u;
                std::memcpy(cb + (size_t(cb_i) * 40u + kn) * 8192u + (fc * 64u + r) * 32u, tmp + j * 16u, 32u);
            }
        };
        if (workers_.empty() || total <= 16u) {
            for (uint32_t idx = 0u; idx < total; ++idx)
                scatter_one(idx);
        } else {
            {
                std::lock_guard<std::mutex> lk(mu_);
                job_rows_ptr_ = seq_rows_.data();
                job_total_ = total;
                job_out_ = nullptr;
                job_tiled_ = true;
                job_t_loc_ = t_loc;
                for (size_t c = 0; c < nc; ++c)
                    for (uint32_t ch = 0u; ch < 8u; ++ch)
                        job_cbs_[c][ch] = cbs[c][ch];
                done_cnt_ = 0u;
                ++gen_;
            }
            cv_.notify_all();
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [&]() { return done_cnt_ == workers_.size(); });
        }
        if (valid_len < seq_len) {
            for (uint32_t t = valid_len; t < seq_len; ++t) {
                const uint32_t c = t / t_loc, lt = t - c * t_loc;
                const uint32_t mb = lt >> 6, r = lt & 63u, ch = mb & 7u, cb_i = mb >> 3;
                uint8_t *cb = cbs[c][ch];
                for (uint32_t kn = 0u; kn < 40u; ++kn)
                    for (uint32_t fc = 0u; fc < 4u; ++fc)
                        std::memset(cb + (size_t(cb_i) * 40u + kn) * 8192u + (fc * 64u + r) * 32u, 0, 32u);
            }
        }
    }

    // Packed multi-user Track 3 PLE lookup: hashes each segment `u` independently with its own `seg_prev[u]`!
    void lookup_packed_tiled(const int32_t *const *seg_toks, uint32_t n_segs, uint32_t seg_len, size_t nc,
                             uint64_t seg_prev[][2], uint8_t *cbs[4][8]) {
        const uint32_t seq_len = n_segs * seg_len;
        const uint32_t total = seq_len * qwen38::kPleHeads;
        const uint32_t t_loc = seq_len / uint32_t(nc);
        seq_rows_.resize(total);
        for (uint32_t u = 0u; u < n_segs; ++u) {
            for (uint32_t r = 0u; r < seg_len; ++r) {
                const uint32_t t = u * seg_len + r;
                qwen38::ple_hash_token(spec_, uint64_t(seg_toks[u][r]), seg_prev[u],
                                       seq_rows_.data() + size_t(t) * qwen38::kPleHeads);
            }
        }
        if (workers_.empty() || total <= 16u) {
            for (uint32_t idx = 0u; idx < total; ++idx) {
                const uint32_t t = idx / qwen38::kPleHeads, h = idx - t * qwen38::kPleHeads;
                uint16_t tmp[160];
                unpack_ple_bfp4_row160(data_ + size_t(seq_rows_[idx]) * 90u, tmp);
                const uint32_t c = t / t_loc, lt = t - c * t_loc;
                const uint32_t mb = lt >> 6, r = lt & 63u, ch = mb & 7u, cb_i = mb >> 3;
                uint8_t *cb = cbs[c][ch];
                for (uint32_t j = 0u; j < 10u; ++j) {
                    const uint32_t s = h * 10u + j, kn = s >> 2, fc = s & 3u;
                    std::memcpy(cb + (size_t(cb_i) * 40u + kn) * 8192u + (fc * 64u + r) * 32u, tmp + j * 16u, 32u);
                }
            }
        } else {
            {
                std::lock_guard<std::mutex> lk(mu_);
                job_rows_ptr_ = seq_rows_.data();
                job_total_ = total;
                job_out_ = nullptr;
                job_tiled_ = true;
                job_t_loc_ = t_loc;
                for (size_t c = 0; c < nc; ++c)
                    for (uint32_t ch = 0u; ch < 8u; ++ch)
                        job_cbs_[c][ch] = cbs[c][ch];
                done_cnt_ = 0u;
                ++gen_;
            }
            cv_.notify_all();
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [&]() { return done_cnt_ == workers_.size(); });
        }
    }

    void lookup_batch(const int32_t *toks, uint32_t B, uint32_t R_u, uint64_t slot_ple_prev[][2], bool advance_prev,
                      uint16_t *flat_out) {
        const uint32_t rows = B * R_u;
        const uint32_t total = rows * qwen38::kPleHeads;
        for (uint32_t u = 0u; u < B; ++u) {
            uint64_t saved[2] = {slot_ple_prev[u][0], slot_ple_prev[u][1]};
            for (uint32_t t = 0u; t < R_u; ++t) {
                const uint32_t r = u * R_u + t;
                qwen38::ple_hash_token(spec_, uint64_t(toks[r]), slot_ple_prev[u], job_rows_ + r * qwen38::kPleHeads);
            }
            if (!advance_prev) {
                slot_ple_prev[u][0] = saved[0];
                slot_ple_prev[u][1] = saved[1];
            }
        }
        // Dispatch to 8 worker threads whenever total > 16 so 1x4 (64) and 1x5 (80) also fault/unpack in parallel!
        if (workers_.empty() || total <= 16u) {
            for (uint32_t idx = 0u; idx < total; ++idx) {
                const uint32_t r = idx / qwen38::kPleHeads, h = idx % qwen38::kPleHeads;
                unpack_ple_bfp4_row160(data_ + size_t(job_rows_[idx]) * 90u,
                                       flat_out + size_t(r) * TT_Q38_DIM + h * 160u);
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_rows_ptr_ = job_rows_;
            job_total_ = total;
            job_out_ = flat_out;
            job_tiled_ = false;
            done_cnt_ = 0u;
            ++gen_;
        }
        cv_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&]() { return done_cnt_ == workers_.size(); });
    }

  private:
    void worker_loop(size_t tid, size_t nt) {
        uint64_t my_gen = 0u;
        for (;;) {
            uint32_t total = 0u;
            uint16_t *out = nullptr;
            const uint32_t *rows_p = nullptr;
            bool tiled = false;
            uint32_t t_loc = 0u;
            uint8_t *cbs[4][8]{};
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return gen_ != my_gen; });
                my_gen = gen_;
                if (stop_)
                    return;
                total = job_total_;
                out = job_out_;
                rows_p = job_rows_ptr_;
                tiled = job_tiled_;
                t_loc = job_t_loc_;
                if (tiled) {
                    for (size_t c = 0; c < 4u; ++c)
                        for (uint32_t ch = 0u; ch < 8u; ++ch)
                            cbs[c][ch] = job_cbs_[c][ch];
                }
            }
            if (tiled) {
                // 8 KB L1-resident bit-exact BFP4 -> BF16 LUT (100% identical to unpack_ple_bfp4_row160, 10x faster!).
                static const auto kBfp4Lut = []() {
                    struct Lut { uint16_t t[256][16]; } l{};
                    for (uint32_t e = 1u; e < 256u; ++e) {
                        const float sc = std::ldexp(1.0f, int(e) - 127 - 2);
                        for (uint32_t nib = 0u; nib < 16u; ++nib) {
                            const uint32_t mag = nib & 7u;
                            if (!mag) {
                                l.t[e][nib] = 0u;
                            } else {
                                const float v = (nib & 8u) ? (-sc * float(mag)) : (sc * float(mag));
                                uint32_t u = 0u;
                                std::memcpy(&u, &v, 4u);
                                l.t[e][nib] = uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                            }
                        }
                    }
                    return l;
                }();
                // Contiguous token-block partition + 4-ahead software prefetch + direct LUT scatter (0 tmp / 0 memcpy)!
                const uint32_t i0 = uint32_t((size_t(total) * tid) / nt);
                const uint32_t i1 = uint32_t((size_t(total) * (tid + 1u)) / nt);
                for (uint32_t idx = i0; idx < i1; ++idx) {
                    if (idx + 4u < i1)
                        __builtin_prefetch(data_ + size_t(rows_p[idx + 4u]) * 90u, 0, 0);
                    const uint32_t t = idx / qwen38::kPleHeads, h = idx - t * qwen38::kPleHeads;
                    const uint32_t c = t / t_loc, lt = t - c * t_loc;
                    const uint32_t mb = lt >> 6, r = lt & 63u, ch = mb & 7u, cb_i = mb >> 3;
                    uint8_t *cb = cbs[c][ch] + size_t(cb_i) * 40u * 8192u;
                    const uint8_t *src90 = data_ + size_t(rows_p[idx]) * 90u;
                    for (uint32_t j = 0u; j < 10u; ++j) {
                        const uint32_t s = h * 10u + j, kn = s >> 2, fc = s & 3u;
                        auto *dst16 = (uint16_t *)(cb + size_t(kn) * 8192u + (fc * 64u + r) * 32u);
                        const uint8_t e = src90[j];
                        if (e == 0u) {
                            std::memset(dst16, 0, 32u);
                        } else {
                            const uint16_t *lut = kBfp4Lut.t[e];
                            const uint8_t *nib = src90 + 10u + j * 8u;
                            for (uint32_t k = 0u; k < 8u; ++k) {
                                const uint8_t b = nib[k];
                                dst16[k * 2u + 0u] = lut[b & 0x0Fu];
                                dst16[k * 2u + 1u] = lut[b >> 4];
                            }
                        }
                    }
                }
            } else {
                for (uint32_t idx = uint32_t(tid); idx < total; idx += uint32_t(nt)) {
                    const uint32_t r = idx / qwen38::kPleHeads, h = idx % qwen38::kPleHeads;
                    unpack_ple_bfp4_row160(data_ + size_t(rows_p[idx]) * 90u, out + size_t(r) * TT_Q38_DIM + h * 160u);
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (++done_cnt_ == nt)
                    done_cv_.notify_one();
            }
        }
    }

    int fd_ = -1;
    size_t size_ = 0u;
    const uint8_t *data_ = nullptr;
    qwen38::PleHashSpec spec_{};
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    bool stop_ = false;
    uint64_t gen_ = 0u;
    uint32_t job_total_ = 0u;
    uint16_t *job_out_ = nullptr;
    bool job_tiled_ = false;
    uint32_t job_t_loc_ = 0u;
    uint8_t *job_cbs_[4][8]{};
    size_t done_cnt_ = 0u;
    uint32_t job_rows_[TT_BM_MAX_ROWS * qwen38::kPleHeads]{};
    std::vector<uint32_t> seq_rows_;
    const uint32_t *job_rows_ptr_ = nullptr;
};

inline void pack_ple_tiled_rows(const std::vector<uint16_t> &flat_rows, uint32_t rows, std::vector<uint16_t> &out) {
    if (rows == 1u) {
        out.resize(TT_Q38_DIM);
        std::memcpy(out.data(), flat_rows.data(), size_t(TT_Q38_DIM) * sizeof(uint16_t));
        return;
    }
    const uint32_t ng = (rows + 7u) >> 3;
    out.assign(size_t(ng) * 160u * 128u, 0u);
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t g = r >> 3, lr = r & 7u;
        for (uint32_t st = 0u; st < 160u; ++st) {
            std::memcpy(out.data() + ((size_t(g) * 160u + st) * 8u + lr) * 16u,
                        flat_rows.data() + size_t(r) * TT_Q38_DIM + st * 16u, 32u);
        }
    }
}

inline void dump_bm_trace(q38bm_rt::Qwen38BmRuntime &rt, const char *path) {
    FILE *f = std::fopen(path, "w");
    if (!f)
        return;
    std::fprintf(f, "chip core tag arg cyc_lo cyc_hi\n");
    for (size_t c = 0; c < rt.num_chips(); ++c) {
        const uint32_t nl = (c == 0u) ? std::min(8u, rt.num_leads()) : 1u;
        const uint32_t nh = (c == 0u) ? rt.num_helpers() : 0u;
        auto dump_core = [&](uint32_t coord, uint32_t cid) {
            BmTraceHeader hdr{};
            rt.session().read_l1(c, coord, TT_BM_L1_TRACE_ADDR, &hdr, sizeof(hdr));
            const uint32_t cnt = std::min(hdr.count, TT_BM_TRACE_MAX_EVENTS);
            if (cnt == 0u)
                return;
            std::vector<BmTraceEvent> evs(cnt);
            rt.session().read_l1(c, coord, TT_BM_L1_TRACE_ADDR + sizeof(BmTraceHeader), evs.data(),
                                 cnt * sizeof(BmTraceEvent));
            for (const auto &e : evs)
                std::fprintf(f, "%zu %u %u %u %u %u\n", c, cid, e.tag, e.arg, e.cyc_lo, e.cyc_hi);
        };
        for (uint32_t l = 0u; l < nl; ++l)
            dump_core(rt.lead_coord(c, l), l);
        for (uint32_t h = 0u; h < nh; ++h)
            dump_core(rt.helper_coord(c, h), rt.num_leads() + h);
    }
    std::fclose(f);
    std::printf("Wrote per-core TT_LAB_TRACE to %s\n", path);
}

} // namespace q38bm_dev
