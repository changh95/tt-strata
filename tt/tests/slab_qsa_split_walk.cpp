// SPDX-License-Identifier: Apache-2.0
// tt-strata qsa.slab option 2: the split's three programs (tt/slab/qsa_split.py) walked on the host, every core of each in turn, through
// DRAM buffers in one arena: the real mark kernel per tile (kernels/qsa_mark.cpp), then per attend core the real split reader and writer
// (qsa_split_reader.cpp, qsa_split_writer.cpp) on their own threads next to the attend compute's page traffic (a model: qsa_compute.cpp
// split 1), then per tile the real merge reader and writer (qsa_merge_*.cpp) next to the merge compute's page traffic (a model:
// qsa_merge_compute.cpp). The CBs are rings of the sizes tt/slab/qsa_split.py gives, with tt-metal's rules, as
// tt/tests/slab_qsa_cb_harness.cpp models them (a reserve or a wait never larger than the CB nor straddling its end; a hang when every
// thread waits; every exchanged CB drained), each buffer below a PROT_NONE page (AddressSanitizer on). The compute models tag the pages
// they push (the attend compute's outputs: whole or partial, the tile, the core; the merge compute's: the tile) so the walk can tell who
// wrote what where.
// -D: QSA_QH (6), QSA_SKT, QSA_ROWS, QSA_BLOCKS (the cache / 4), QSA_CMAX, QSA_TILES, QSA_CORES, QSA_IDX_BLOCKS.
// stdin: "T P rows", then `rows` lines of the index rows (2080 ids) or block ids (512), then "cbs A n", "cbs B n", "cbs C n" each with n
// lines "index page_bytes pages" (SplitShape.mark_cb_pages, attend_cb_pages, merge_cb_pages).
// stdout: "count t K" per tile; per attend core "seg k t c0 chunks partial" per segment and "chunk t c KV MASK" per chunk (hashes as the
// one-program harness's); per merged tile "merge t pass s tile core" per segment page group read; "out t kind tile src" per output tile
// row (every one of its tiles must carry the same tag); "cb ..." leftovers fail; then "ok", or "error ..." and exit 3.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "../slab/kernels/qsa_cbs.hpp"

void qsa_mark_main();
void qsa_split_reader_main();
void qsa_split_writer_main();
void qsa_merge_reader_main();
void qsa_merge_writer_main();

using namespace slab::qsa;

namespace {

constexpr uint32_t kDHt = 8, kTile = 2048, kQH = QSA_QH, kSkt = QSA_SKT, kTiles = QSA_TILES, kCores = QSA_CORES, kCmax = QSA_CMAX;
constexpr uint32_t kChunk = kSkt * 32, kPage = 2 * kChunk * 4, kSlots = kCores + kTiles - 1;
constexpr uint32_t kTagF = 0xA11CE001u, kTagP = 0xA11CE002u, kTagM = 0xA11CE003u;
uint8_t* g_arena = nullptr;
size_t g_used = 0;
constexpr size_t kArena = size_t(256) << 20;          // below 2 GB (MAP_32BIT): the buffers and every run's CBs

[[noreturn]] void fail(const char* what, uint32_t a = 0, uint32_t b = 0, uint32_t c = 0) {
    printf("error %s %u %u %u\n", what, a, b, c);
    fflush(stdout);
    _exit(3);
}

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
struct CbCfg {
    uint32_t id, page, pages;
};
Cb g_cb[32];
std::mutex g_mu;
std::condition_variable g_cv;
int g_live = 0, g_waiting = 0;
uint64_t g_progress = 0;

Cb& cb_of(uint32_t cb) {
    if (cb >= 32 || !g_cb[cb].used) {
        fail("unknown cb", cb);
    }
    return g_cb[cb];
}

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

// a program's CBs: fresh rings (their pages below a guard page each)
void setup(const std::vector<CbCfg>& cfg) {
    for (auto& c : g_cb) {
        c = Cb{};
    }
    for (const auto& c : cfg) {
        g_cb[c.id].page = c.page;
        g_cb[c.id].pages = c.pages;
        g_cb[c.id].used = true;
        g_cb[c.id].buf = alloc_guarded(size_t(c.page) * c.pages);
    }
}

// every exchanged CB drained; `keep` the CBs that may hold pages at the end (persistent tiles, a reserved scratch)
void drained(std::initializer_list<uint32_t> keep, const char* what) {
    for (uint32_t i = 0; i < 32; i++) {
        bool kept = false;
        for (uint32_t k : keep) {
            kept |= k == i;
        }
        if (g_cb[i].used && !kept && g_cb[i].pushed != g_cb[i].popped) {
            fprintf(stdout, "cb %s %u %llu %llu\n", what, i, (unsigned long long)g_cb[i].pushed, (unsigned long long)g_cb[i].popped);
            fail("pages left over", i);
        }
    }
}

thread_local std::vector<uint32_t> t_rt, t_common;

void fnv(uint64_t& h, uint32_t v) {
    for (int i = 0; i < 4; i++) {
        h = (h ^ ((v >> (8 * i)) & 0xFFu)) * 1099511628211ull;
    }
}

uint32_t word(uint32_t l1, uint32_t i) { return reinterpret_cast<volatile uint32_t*>(uintptr_t(l1))[i]; }

void tag(uint32_t l1, uint32_t kind, uint32_t tile, uint32_t src, uint32_t index) {
    uint32_t* p = reinterpret_cast<uint32_t*>(uintptr_t(l1));
    p[0] = kind;
    p[1] = tile;
    p[2] = src;
    p[3] = index;
}

std::vector<CbCfg> read_cbs(char name) {
    char got;
    unsigned n;
    if (scanf(" cbs %c %u", &got, &n) != 2 || got != name) {
        fail("cbs header", uint32_t(name));
    }
    std::vector<CbCfg> cfg(n);
    for (auto& c : cfg) {
        if (scanf("%u %u %u", &c.id, &c.page, &c.pages) != 3 || c.id >= 32) {
            fail("cb line");
        }
    }
    return cfg;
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

namespace {

struct ChunkRec {
    uint32_t tile, chunk;
    uint64_t kv, mask;
};
std::vector<ChunkRec> g_chunks;
std::vector<std::vector<uint32_t>> g_lines;           // other records, printed after each program's threads have joined

void record(std::vector<uint32_t> line) {
    std::unique_lock<std::mutex> lk(g_mu);
    g_lines.push_back(std::move(line));
}

// qsa_compute.cpp split 1's pages: the persistent scaler; the segment count; per segment its control page (chunks, partial, and the
// tile and first chunk the reader adds for this walk), per chunk Skt x 32 gathered rows, the Q tiles and Skt mask tiles; after the
// segment's last chunk (and the column identity once) QH x vDHt output tiles, and for a partial segment 2 QH statistics tiles
void compute_attend(uint32_t core) {
    cb_wait_front(cb_scale, 1);
    cb_wait_front(cb_ctrl, 1);
    const uint32_t segs = word(get_read_ptr(cb_ctrl), 0);
    cb_pop_front(cb_ctrl, 1);
    bool identity = false;
    for (uint32_t s = 0; s < segs; s++) {
        cb_wait_front(cb_ctrl, 1);
        const uint32_t ctrl = get_read_ptr(cb_ctrl);
        const uint32_t chunks = word(ctrl, 0), partial = word(ctrl, 1), t = word(ctrl, 2), c0 = word(ctrl, 3);
        cb_pop_front(cb_ctrl, 1);
        record({0, core, t, c0, chunks, partial});
        for (uint32_t c = 0; c < chunks; c++) {
            ChunkRec rec{t, c0 + c, 1469598103934665603ull, 1469598103934665603ull};
            for (uint32_t rt = 0; rt < kSkt; rt++) {
                cb_wait_front(cb_kv_rm, 32);
                const uint32_t kv = get_read_ptr(cb_kv_rm);
                for (uint32_t k = 0; k < 32; k++) {
                    fnv(rec.kv, word(kv + k * 1024, 0));
                }
                cb_pop_front(cb_kv_rm, 32);
            }
            cb_wait_front(cb_q, kQH * kDHt);
            cb_wait_front(cb_mask, kSkt);
            const uint32_t mask = get_read_ptr(cb_mask);
            for (uint32_t w = 0; w < kSkt * kTile / 4; w++) {
                fnv(rec.mask, word(mask, w));
            }
            cb_pop_front(cb_mask, kSkt);
            {
                std::unique_lock<std::mutex> lk(g_mu);
                g_chunks.push_back(rec);
            }
            if (c + 1 == chunks) {
                if (!identity) {
                    cb_wait_front(cb_col_identity, 1);
                    identity = true;
                }
                cb_reserve_back(cb_out, kQH * kDHt);
                for (uint32_t i = 0; i < kQH * kDHt; i++) {
                    tag(get_write_ptr(cb_out) + i * kTile, partial ? kTagP : kTagF, t, core, i);
                }
                cb_push_back(cb_out, kQH * kDHt);
                if (partial) {
                    cb_reserve_back(cb_ml, 2 * kQH);
                    for (uint32_t i = 0; i < 2 * kQH; i++) {
                        tag(get_write_ptr(cb_ml) + i * kTile, kTagP, t, core, 100 + i);
                    }
                    cb_push_back(cb_ml, 2 * kQH);
                }
            }
        }
        cb_pop_front(cb_q, kQH * kDHt);
    }
}

// qsa_merge_compute.cpp's pages: the segment count; pass 1 every segment's QH max tiles; pass 2 per segment its QH max and QH sum tiles
// (waited cumulatively) and its output, qsb x vDHt tiles at a time (qsb 3 at 6 heads); then the column identity (normalize) and QH x
// vDHt output tiles
void compute_merge(uint32_t t) {
    cb_wait_front(cb_ctrl, 1);
    const uint32_t segs = word(get_read_ptr(cb_ctrl), 0);
    cb_pop_front(cb_ctrl, 1);
    if (segs == 0) {
        return;
    }
    auto seen = [&](uint32_t pass, uint32_t s, uint32_t cb, uint32_t n) {
        const uint32_t l1 = get_read_ptr(cb);
        for (uint32_t i = 1; i < n; i++) {
            if (word(l1 + i * kTile, 1) != word(l1, 1) || word(l1 + i * kTile, 2) != word(l1, 2) || word(l1 + i * kTile, 0) != kTagP) {
                fail("a segment's pages from different writes", t, s, i);
            }
        }
        record({1, t, pass, s, cb, word(l1, 1), word(l1, 2), word(l1, 0)});
    };
    for (uint32_t s = 0; s < segs; s++) {
        cb_wait_front(cb_m_in, kQH);
        seen(1, s, cb_m_in, kQH);
        cb_pop_front(cb_m_in, kQH);
    }
    constexpr uint32_t qsb = 3;
    for (uint32_t s = 0; s < segs; s++) {
        cb_wait_front(cb_m_in, kQH);
        cb_wait_front(cb_l_in, kQH);
        seen(2, s, cb_m_in, kQH);
        seen(2, s, cb_l_in, kQH);
        for (uint32_t qg = 0; qg < kQH / qsb; qg++) {
            cb_wait_front(cb_o_in, qsb * kDHt);
            seen(2, s, cb_o_in, qsb * kDHt);
            cb_pop_front(cb_o_in, qsb * kDHt);
        }
        cb_pop_front(cb_m_in, kQH);
        cb_pop_front(cb_l_in, kQH);
    }
    cb_wait_front(cb_col_identity, 1);
    cb_reserve_back(cb_out, kQH * kDHt);
    for (uint32_t i = 0; i < kQH * kDHt; i++) {
        tag(get_write_ptr(cb_out) + i * kTile, kTagM, t, t, i);
    }
    cb_push_back(cb_out, kQH * kDHt);
}

void done() {
    std::unique_lock<std::mutex> lk(g_mu);
    g_live--;
    g_progress++;
    g_cv.notify_all();
}

void print_lines() {
    for (const auto& l : g_lines) {
        if (l[0] == 0) {
            printf("seg %u %u %u %u %u\n", l[1], l[2], l[3], l[4], l[5]);
        } else {
            printf("merge %u %u %u %u %u %u %08x\n", l[1], l[2], l[3], l[4], l[5], l[6], l[7]);
        }
    }
    g_lines.clear();
}

}  // namespace

int main() {
    g_arena = static_cast<uint8_t*>(mmap(nullptr, kArena, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0));
    if (g_arena == MAP_FAILED) {
        fail("mmap");
    }
    unsigned T, P, rows;
    if (scanf("%u %u %u", &T, &P, &rows) != 3 || rows != QSA_ROWS || T / 4 != QSA_BLOCKS || rows / 32 != kTiles) {
        fail("header");
    }
    constexpr uint32_t kRowIds = QSA_IDX_BLOCKS ? 512 : 2080;
    const uint32_t idx = alloc_guarded(size_t(rows) * kRowIds * 4);
    for (unsigned i = 0; i < rows * kRowIds; i++) {
        unsigned v;
        if (scanf("%u", &v) != 1) {
            fail("ids");
        }
        reinterpret_cast<uint32_t*>(uintptr_t(idx))[i] = v;
    }
    const auto cfg_a = read_cbs('A'), cfg_b = read_cbs('B'), cfg_c = read_cbs('C');
    const uint32_t pos = alloc_guarded(64);
    reinterpret_cast<uint32_t*>(uintptr_t(pos))[0] = P;
    const uint32_t q = alloc_guarded(size_t(kTiles) * kQH * kDHt * kTile);
    const uint32_t cache = alloc_guarded(size_t(T) * 1024);
    for (uint32_t i = 0; i < T; i++) {
        reinterpret_cast<uint32_t*>(uintptr_t(cache + i * 1024))[0] = i;
    }
    const uint32_t list = alloc_guarded(size_t(kTiles) * kCmax * kPage);
    const uint32_t counts = alloc_guarded(size_t(kTiles) * 64);
    const uint32_t part_o = alloc_guarded(size_t(kSlots) * kQH * kDHt * kTile);
    const uint32_t part_ml = alloc_guarded(size_t(kSlots) * 2 * kQH * kTile);
    const uint32_t out = alloc_guarded(size_t(kTiles) * kQH * kDHt * kTile);

    // the mark program, a tile a core
    for (uint32_t t = 0; t < kTiles; t++) {
        setup(cfg_a);
        g_live = 1;
        t_rt = {1, t};
        t_common = {idx, list, counts};
        if (QSA_IDX_BLOCKS) {
            t_common.push_back(pos);
        }
        qsa_mark_main();
        g_live = 0;
        drained({cb_scratch}, "mark");
        printf("count %u %u\n", t, word(counts + t * 64, 0));
    }
    // the attend program, every core
    for (uint32_t k = 0; k < kCores; k++) {
        setup(cfg_b);
        g_live = 3;
        std::thread reader([&] {
            t_rt = {k};
            t_common = {q, list, counts, cache};
            qsa_split_reader_main();
            done();
        });
        std::thread compute([&] {
            compute_attend(k);
            done();
        });
        std::thread writer([&] {
            t_rt = {};
            t_common = {out, part_o, part_ml};
            qsa_split_writer_main();
            done();
        });
        reader.join();
        compute.join();
        writer.join();
        drained({cb_scratch, cb_scale, cb_col_identity, cb_wscratch}, "attend");
        print_lines();
    }
    for (const auto& r : g_chunks) {
        printf("chunk %u %u %016llx %016llx\n", r.tile, r.chunk, (unsigned long long)r.kv, (unsigned long long)r.mask);
    }
    // the merge program, a tile a core
    for (uint32_t t = 0; t < kTiles; t++) {
        setup(cfg_c);
        g_live = 3;
        std::thread reader([&] {
            t_rt = {t};
            t_common = {counts, part_o, part_ml};
            qsa_merge_reader_main();
            done();
        });
        std::thread compute([&] {
            compute_merge(t);
            done();
        });
        std::thread writer([&] {
            t_rt = {t};
            t_common = {out};
            qsa_merge_writer_main();
            done();
        });
        reader.join();
        compute.join();
        writer.join();
        drained({cb_scratch, cb_col_identity}, "merge");
        print_lines();
    }
    // who wrote each tile's output rows: every one of its QH x vDHt tiles must carry one tag
    for (uint32_t t = 0; t < kTiles; t++) {
        uint32_t kind = 0, tile = 0, src = 0;
        for (uint32_t h = 0; h < kQH; h++) {
            for (uint32_t c = 0; c < kDHt; c++) {
                const uint32_t l1 = out + ((h * kTiles + t) * kDHt + c) * kTile;
                if (h == 0 && c == 0) {
                    kind = word(l1, 0);
                    tile = word(l1, 1);
                    src = word(l1, 2);
                } else if (word(l1, 0) != kind || word(l1, 1) != tile || word(l1, 2) != src || word(l1, 3) != h * kDHt + c) {
                    fail("an output tile from another write", t, h, c);
                }
            }
        }
        printf("out %u %08x %u %u\n", t, kind, tile, src);
    }
    printf("ok\n");
    return 0;
}
