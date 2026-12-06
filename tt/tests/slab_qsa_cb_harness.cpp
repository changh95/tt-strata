// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP3a: every circular buffer the QSA kernels share, walked on the host for one probe value and one CB depth (-D QSA_PROBE;
// the docstring of tt/tests/test_slab_qsa_cb_walk.py). The real reader (slab_qsa_cb_reader.cpp) and writer (slab_qsa_cb_writer.cpp)
// kernels run on the host against qsa_host/'s dataflow stand-in, each on its own thread, with the compute on a third: the real
// pass-through (kernels/qsa_pass.hpp) for probe bit 4, else the page traffic of kernels/qsa_compute.cpp's loop. The CBs are rings of
// the sizes tt/slab/qsa.py gives (stdin), with tt-metal's rules: a reserve waits for room, a wait for pages, neither may straddle the
// ring's end (the producer writes, the consumer reads, contiguous pages), and the data goes through the real pages (the chunk counts
// in cb_ctrl, the key columns in cb_cols). The run fails when every live thread waits (a hang), on a reserve or wait larger than its
// CB or straddling its end, on pages left over, or on a write past a CB, the scratch or a tensor (each sits below a PROT_NONE page).
// -D QSA_IDX_BLOCKS=1: the reader's blocks select (block-id rows and the position P, a 64-byte DRAM unit, common runtime arg 3).
// stdin: "T P rows", then `rows` lines of 2080 ids (512 block ids for QSA_IDX_BLOCKS), then "cbs N" and N lines "index page_bytes pages"
// (tt/slab/qsa.py cb_pages).
// stdout: "ctrl n0 n1 ..." (the chunk counts the compute read), "cb i pushed popped" per CB, "hash kv K mask M" (the full compute only:
// FNV-1a over every gathered row's tag, cache row i holding i in its first word, and over every mask tile the compute took, in order:
// two reads of the same keys and masks hash the same), "chunk item c KV MASK" (the same per item and chunk), then "ok", or "error ..."
// and exit 3.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "../slab/kernels/qsa_cbs.hpp"
#include "../slab/kernels/qsa_pass.hpp"

void qsa_reader_main();
void qsa_writer_main();

using namespace slab::qsa;

namespace {

constexpr uint32_t kDHt = 8, kTile = 2048;
uint8_t* g_arena = nullptr;
size_t g_used = 0;
constexpr size_t kArena = size_t(64) << 20;            // below 2 GB (MAP_32BIT): enough for the test shapes

[[noreturn]] void fail(const char* what, uint32_t a = 0, uint32_t b = 0, uint32_t c = 0) {
    printf("error %s %u %u %u\n", what, a, b, c);
    fflush(stdout);
    _exit(3);
}

// `bytes` that end exactly where a PROT_NONE page starts: any access past them faults
uint32_t alloc_guarded(size_t bytes) {
    const size_t body = (bytes + 4095) / 4096 * 4096;
    if (g_used + body + 4096 > kArena) {
        fail("arena full");
    }
    uint8_t* start = g_arena + g_used;
    if (mprotect(start + body, 4096, PROT_NONE) != 0) {
        fail("mprotect");
    }
    g_used += body + 4096;
    const size_t rounded = (bytes + 63) / 64 * 64;
    return uint32_t(uintptr_t(start + body - rounded));
}

struct Cb {
    uint32_t page = 0, pages = 0, buf = 0, rd = 0, wr = 0;
    uint64_t pushed = 0, popped = 0;
    bool used = false;
};
Cb g_cb[32];
std::mutex g_mu;
std::condition_variable g_cv;
int g_live = 0, g_waiting = 0;
uint64_t g_progress = 0;                               // every push and pop
std::vector<uint32_t> g_ctrl;                          // the chunk counts the compute read
uint64_t g_hash_kv = 1469598103934665603ull, g_hash_mask = 1469598103934665603ull;   // FNV-1a offset basis
struct ChunkRec {
    uint32_t item, chunk;
    uint64_t kv, mask;
};
std::vector<ChunkRec> g_chunks;                        // per item and chunk, its own hashes (tt/tests/test_slab_qsa_split.py compares them)

void fnv(uint64_t& h, uint32_t v) {
    for (int i = 0; i < 4; i++) {
        h = (h ^ ((v >> (8 * i)) & 0xFFu)) * 1099511628211ull;
    }
}
thread_local std::vector<uint32_t> t_rt, t_common;

Cb& cb_of(uint32_t cb) {
    if (cb >= 32 || !g_cb[cb].used) {
        fail("unknown cb", cb);
    }
    return g_cb[cb];
}

// wait (under g_mu) until `ready`; every live thread waiting with no push or pop for half a second: nothing can move, a hang
template <typename F>
void block_until(std::unique_lock<std::mutex>& lk, uint32_t cb, uint32_t n, const char* what, F ready) {
    if (ready()) {
        return;
    }
    g_waiting++;
    uint64_t seen = g_progress;
    int still = 0;
    while (!ready()) {
        if (g_waiting == g_live && g_progress == seen && ++still > 25) {
            fail(what, cb, n, uint32_t(g_cb[cb].pushed - g_cb[cb].popped));
        }
        if (g_progress != seen) {
            seen = g_progress;
            still = 0;
        }
        g_cv.wait_for(lk, std::chrono::milliseconds(20));
    }
    g_waiting--;
}

}  // namespace

void cb_reserve_back(uint32_t cb, uint32_t n) {
    std::unique_lock<std::mutex> lk(g_mu);
    Cb& c = cb_of(cb);
    if (n > c.pages) {
        fail("reserve larger than the cb", cb, n, c.pages);
    }
    if (c.wr + n > c.pages) {
        fail("reserve straddles the cb's end", cb, n, c.wr);
    }
    block_until(lk, cb, n, "hang: every thread waits (a reserve)", [&] { return c.pages - (c.pushed - c.popped) >= n; });
}
void cb_push_back(uint32_t cb, uint32_t n) {
    std::unique_lock<std::mutex> lk(g_mu);
    Cb& c = cb_of(cb);
    c.pushed += n;
    c.wr = (c.wr + n) % c.pages;
    g_progress++;
    g_cv.notify_all();
}
void cb_wait_front(uint32_t cb, uint32_t n) {
    std::unique_lock<std::mutex> lk(g_mu);
    Cb& c = cb_of(cb);
    if (n > c.pages) {
        fail("wait larger than the cb", cb, n, c.pages);
    }
    if (c.rd + n > c.pages) {
        fail("wait straddles the cb's end", cb, n, c.rd);
    }
    block_until(lk, cb, n, "hang: every thread waits (a wait)", [&] { return c.pushed - c.popped >= n; });
}
void cb_pop_front(uint32_t cb, uint32_t n) {
    std::unique_lock<std::mutex> lk(g_mu);
    Cb& c = cb_of(cb);
    if (c.popped + n > c.pushed) {
        fail("pops pages never pushed", cb, n, uint32_t(c.pushed - c.popped));
    }
    c.popped += n;
    c.rd = (c.rd + n) % c.pages;
    g_progress++;
    g_cv.notify_all();
}
uint32_t get_write_ptr(uint32_t cb) {
    std::unique_lock<std::mutex> lk(g_mu);
    const Cb& c = cb_of(cb);
    return c.buf + c.wr * c.page;
}
uint32_t get_read_ptr(uint32_t cb) {
    std::unique_lock<std::mutex> lk(g_mu);
    const Cb& c = cb_of(cb);
    return c.buf + c.rd * c.page;
}
uint32_t host_arg(uint32_t i) {
    if (i >= t_rt.size()) {
        fail("runtime arg out of range", i);
    }
    return t_rt[i];
}
uint32_t host_common_arg(uint32_t i) {
    if (i >= t_common.size()) {
        fail("common runtime arg out of range", i);
    }
    return t_common[i];
}
void host_noc_copy(uint64_t src, uint64_t dst, uint32_t bytes) {
    memcpy(reinterpret_cast<void*>(uintptr_t(dst)), reinterpret_cast<const void*>(uintptr_t(src)), bytes);
}
void invalidate_l1_cache() {}

// the compute as the kernels see it: the CB class of qsa_pass.hpp
struct HostCb {
    uint32_t id;
    explicit HostCb(uint32_t i) : id(i) {}
    void wait_front(uint32_t n) { cb_wait_front(id, n); }
    void pop_front(uint32_t n) { cb_pop_front(id, n); }
    void reserve_back(uint32_t n) { cb_reserve_back(id, n); }
    void push_back(uint32_t n) { cb_push_back(id, n); }
};

uint32_t read_ctrl() {                                 // read_tile_value(cb_ctrl, 0, 0): word 0 of the front page
    const uint32_t v = reinterpret_cast<volatile uint32_t*>(uintptr_t(get_read_ptr(cb_ctrl)))[0];
    std::unique_lock<std::mutex> lk(g_mu);
    g_ctrl.push_back(v);
    return v;
}

// kernels/qsa_compute.cpp's full path, its pages with the reader and the writer: the writer's persistent scaler first; per item cb_ctrl 1;
// per chunk Skt x (cb_kv_rm 32 waited and popped: the tilize), cb_q QH x DHt and cb_mask Skt waited, cb_mask popped, on the last chunk
// cb_out QH x vDHt (normalize_row_streaming, after its first col-identity wait); cb_q popped after the item
void compute_full(uint32_t items) {
    cb_wait_front(cb_scale, 1);
    bool identity = false;
    for (uint32_t item = 0; item < items; ++item) {
        cb_wait_front(cb_ctrl, 1);
        const uint32_t chunks = read_ctrl();
        cb_pop_front(cb_ctrl, 1);
        for (uint32_t c = 0; c < chunks; ++c) {
            ChunkRec rec{item, c, 1469598103934665603ull, 1469598103934665603ull};
            for (uint32_t rt = 0; rt < QSA_SKT; ++rt) {
                cb_wait_front(cb_kv_rm, 32);
                const uint32_t kv = get_read_ptr(cb_kv_rm);
                for (uint32_t k = 0; k < 32; ++k) {                  // each gathered row's tag: the key it holds
                    fnv(g_hash_kv, reinterpret_cast<const uint32_t*>(uintptr_t(kv + k * 1024))[0]);
                    fnv(rec.kv, reinterpret_cast<const uint32_t*>(uintptr_t(kv + k * 1024))[0]);
                }
                cb_pop_front(cb_kv_rm, 32);
            }
            cb_wait_front(cb_q, QSA_QH * kDHt);
            cb_wait_front(cb_mask, QSA_SKT);
            const uint32_t mask = get_read_ptr(cb_mask);
            for (uint32_t w = 0; w < QSA_SKT * kTile / 4; ++w) {
                fnv(g_hash_mask, reinterpret_cast<const uint32_t*>(uintptr_t(mask))[w]);
                fnv(rec.mask, reinterpret_cast<const uint32_t*>(uintptr_t(mask))[w]);
            }
            g_chunks.push_back(rec);
            cb_pop_front(cb_mask, QSA_SKT);
            if (c + 1 == chunks) {
                if (!identity) {
                    cb_wait_front(cb_col_identity, 1);
                    identity = true;
                }
                for (uint32_t h = 0; h < QSA_QH; ++h) {
                    cb_reserve_back(cb_out, kDHt);
                    cb_push_back(cb_out, kDHt);
                }
            }
        }
        cb_pop_front(cb_q, QSA_QH * kDHt);
    }
}

int main() {
    g_arena = static_cast<uint8_t*>(mmap(nullptr, kArena, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0));
    if (g_arena == MAP_FAILED) {
        fail("mmap");
    }
    unsigned T, P, rows;
    if (scanf("%u %u %u", &T, &P, &rows) != 3 || rows != QSA_ROWS || T / 4 != QSA_BLOCKS) {
        fail("header");
    }
#ifndef QSA_IDX_BLOCKS
#define QSA_IDX_BLOCKS 0
#endif
    constexpr uint32_t kRowIds = QSA_IDX_BLOCKS ? 512 : 2080;
    const uint32_t idx = alloc_guarded(size_t(rows) * kRowIds * 4);
    for (unsigned i = 0; i < rows * kRowIds; i++) {
        unsigned v;
        if (scanf("%u", &v) != 1) {
            fail("ids");
        }
        reinterpret_cast<uint32_t*>(uintptr_t(idx))[i] = v;
    }
    unsigned ncb;
    if (scanf(" cbs %u", &ncb) != 1) {
        fail("cbs");
    }
    for (unsigned i = 0; i < ncb; i++) {
        unsigned id, page, pages;
        if (scanf("%u %u %u", &id, &page, &pages) != 3 || id >= 32) {
            fail("cb line");
        }
        g_cb[id].page = page;
        g_cb[id].pages = pages;
        g_cb[id].used = true;
        g_cb[id].buf = alloc_guarded(size_t(page) * pages);
    }
    const uint32_t tiles = rows / 32 * 6 * kDHt;
    const uint32_t q = alloc_guarded(size_t(tiles) * kTile), out = alloc_guarded(size_t(tiles) * kTile);
    const uint32_t cache = alloc_guarded(size_t(T) * 1024);
    for (uint32_t i = 0; i < T; i++) {                 // row i's tag (the hash of the gathered rows)
        reinterpret_cast<uint32_t*>(uintptr_t(cache + i * 1024))[0] = i;
    }
    const uint32_t pos = alloc_guarded(64);            // the slab's position (kv_block_start's DRAM unit), read by the blocks select
    reinterpret_cast<uint32_t*>(uintptr_t(pos))[0] = P;
    const uint32_t groups = 6 / QSA_QH, items = rows / 32 * groups;

    std::vector<uint32_t> rt(1, items);
    for (uint32_t i = 0; i < items; i++) {
        rt.push_back(i);
    }
    g_live = 3;
    auto done = [] {
        std::unique_lock<std::mutex> lk(g_mu);
        g_live--;
        g_progress++;
        g_cv.notify_all();
    };
    std::thread reader([&] {
        t_rt = rt;
        t_common = {q, idx, cache};
        if (QSA_IDX_BLOCKS) {
            t_common.push_back(pos);
        }
        qsa_reader_main();
        done();
    });
    std::thread compute([&] {
        t_rt = rt;
        if ((QSA_PROBE & 4) != 0) {
            pass_through<HostCb, QSA_QH, kDHt, kDHt, QSA_SKT>(items, read_ctrl);
        } else {
            compute_full(items);
        }
        done();
    });
    std::thread writer([&] {
        t_rt = rt;
        t_common = {out};
        qsa_writer_main();
        done();
    });
    reader.join();
    compute.join();
    writer.join();

    printf("ctrl");
    for (uint32_t v : g_ctrl) {
        printf(" %u", v);
    }
    printf("\n");
    printf("hash kv %016llx mask %016llx\n", (unsigned long long)g_hash_kv, (unsigned long long)g_hash_mask);
    for (const auto& r : g_chunks) {
        printf("chunk %u %u %016llx %016llx\n", r.item, r.chunk, (unsigned long long)r.kv, (unsigned long long)r.mask);
    }
    for (uint32_t i = 0; i < 32; i++) {
        if (g_cb[i].used) {
            printf("cb %u %llu %llu\n", i, (unsigned long long)g_cb[i].pushed, (unsigned long long)g_cb[i].popped);
        }
    }
    // pages left over: every exchanged CB drains; the writer's two persistent tiles stay (the compute never pops them); the two
    // scratch CBs are reserved, never pushed
    for (uint32_t i = 0; i < 32; i++) {
        const Cb& c = g_cb[i];
        if (!c.used || i == cb_scale || i == cb_col_identity) {
            continue;
        }
        if (c.pushed != c.popped) {
            fail("pages left over", i, uint32_t(c.pushed), uint32_t(c.popped));
        }
    }
    if (g_cb[cb_scale].pushed != 1 || g_cb[cb_col_identity].pushed != 1) {
        fail("persistent tiles", uint32_t(g_cb[cb_scale].pushed), uint32_t(g_cb[cb_col_identity].pushed));
    }
    printf("ok\n");
    return 0;
}
