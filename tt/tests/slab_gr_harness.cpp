// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP2a: the slab GR kernels of one mode run on the host (-D GR_MODE, GR_RT; the docstring of tt/tests/test_slab_gr.py).
// The real reader (slab_gr_reader.cpp), compute (slab_gr_compute.cpp, with gr_host/api/compute's arithmetic and rules) and writer
// (slab_gr_writer.cpp) each run on their own thread, one core after another with that core's units, through ring CBs of tt/slab/gr.py's
// sizes with tt-metal's rules: a reserve waits for room, a wait for pages, neither larger than its CB nor straddling its end; a push
// from the compute hands over exactly the pages it packed. The run fails when every live thread waits (a hang), on such a reserve or
// wait, on pages left over after a core, on a write into an input or a read from an output, on an output page written other than
// exactly once, or on any access past a CB or a tensor (each sits below a PROT_NONE page; AddressSanitizer on).
// argv[1]: a directory with spec.txt ("cbs N" and N lines "index page_bytes pages fp32 to_dest"; "inputs N" and N lines of byte counts,
// the data in in<i>.bin; "outputs N" and N lines "bytes page_bytes"; "cores N" and N lines "count unit unit ..."). Writes out<i>.bin.
// stdout: "cb i pushed popped" per CB (all cores), then "ok", or "error ..." and exit 3.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

void gr_reader_main();
void gr_writer_main();
void gr_compute_main();
void host_compute_reset();
bool host_compute_idle();

namespace {

uint8_t* g_arena = nullptr;
size_t g_used = 0;
constexpr size_t kArena = size_t(512) << 20;           // below 2 GB (MAP_32BIT)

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
    uint32_t page = 0, pages = 0, buf = 0, rd = 0, wr = 0, packed = 0;
    uint64_t pushed = 0, popped = 0, pushed_all = 0, popped_all = 0;
    bool used = false, fp32 = false, to_dest = false;
};
Cb g_cb[32];
std::mutex g_mu;
std::condition_variable g_cv;
int g_live = 0, g_waiting = 0;
uint64_t g_progress = 0;
thread_local std::vector<uint32_t> t_rt, t_common;

struct Tensor {
    uint32_t base = 0, bytes = 0, page = 0;
    std::vector<uint32_t> writes;                      // outputs: writes per page
};
std::vector<Tensor> g_in, g_out;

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

const Tensor* inside(const std::vector<Tensor>& ts, uint64_t addr, uint32_t bytes) {
    for (const Tensor& t : ts) {
        if (addr < uint64_t(t.base) + t.bytes && addr + bytes > t.base) {
            return &t;
        }
    }
    return nullptr;
}

}  // namespace

void host_fail(const char* what, uint32_t a, uint32_t b, uint32_t c) { fail(what, a, b, c); }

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
    if (c.packed != 0 && c.packed != n) {
        fail("a push of other than the packed pages", cb, n, c.packed);
    }
    if (c.pushed + n - c.popped > c.pages) {
        fail("a push past the cb's room", cb, n);
    }
    c.packed = 0;
    c.pushed += n;
    c.pushed_all += n;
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
    c.popped_all += n;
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
bool host_cb_fp32(uint32_t cb) { return cb_of(cb).fp32; }
bool host_cb_to_dest(uint32_t cb) { return cb_of(cb).to_dest; }
uint32_t host_cb_front(uint32_t cb) {
    std::unique_lock<std::mutex> lk(g_mu);
    const Cb& c = cb_of(cb);
    return uint32_t(c.pushed - c.popped);
}
uint32_t host_pack_slot(uint32_t cb) {
    std::unique_lock<std::mutex> lk(g_mu);
    Cb& c = cb_of(cb);
    if (c.packed + (c.pushed - c.popped) >= c.pages) {
        fail("a pack past the cb's room", cb, c.packed);
    }
    if (c.wr + c.packed >= c.pages) {
        fail("a pack past the cb's end", cb, c.packed);
    }
    return c.buf + (c.wr + c.packed++) * c.page;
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
    std::unique_lock<std::mutex> lk(g_mu);
    if (inside(g_in, dst, bytes) != nullptr) {
        fail("a write into an input");
    }
    if (inside(g_out, src, bytes) != nullptr) {
        fail("a read from an output");
    }
    if (const Tensor* t = inside(g_out, dst, bytes)) {
        if ((dst - t->base) % t->page != 0 || bytes != t->page) {
            fail("a write of other than one whole output page", uint32_t(dst - t->base), bytes, t->page);
        }
        const_cast<Tensor*>(t)->writes[(dst - t->base) / t->page]++;
    } else if (inside(g_in, src, bytes) == nullptr && !(src >= uintptr_t(g_arena) && src < uintptr_t(g_arena) + kArena)) {
        fail("a copy from outside the arena");
    }
    lk.unlock();
    memcpy(reinterpret_cast<void*>(uintptr_t(dst)), reinterpret_cast<const void*>(uintptr_t(src)), bytes);
}
void invalidate_l1_cache() {}

static std::vector<uint8_t> read_file(const std::string& path, size_t bytes) {
    std::vector<uint8_t> v(bytes);
    FILE* f = fopen(path.c_str(), "rb");
    if (f == nullptr || fread(v.data(), 1, bytes, f) != bytes) {
        fail("an input file");
    }
    fclose(f);
    return v;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        fail("usage");
    }
    const std::string dir = argv[1];
    g_arena = static_cast<uint8_t*>(mmap(nullptr, kArena, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0));
    if (g_arena == MAP_FAILED) {
        fail("mmap");
    }
    FILE* spec = fopen((dir + "/spec.txt").c_str(), "r");
    if (spec == nullptr) {
        fail("spec.txt");
    }
    unsigned n;
    if (fscanf(spec, " cbs %u", &n) != 1) {
        fail("cbs");
    }
    for (unsigned i = 0; i < n; i++) {
        unsigned id, page, pages, fp32, to_dest;
        if (fscanf(spec, "%u %u %u %u %u", &id, &page, &pages, &fp32, &to_dest) != 5 || id >= 32) {
            fail("cb line");
        }
        Cb& c = g_cb[id];
        c.page = page;
        c.pages = pages;
        c.fp32 = fp32 != 0;
        c.to_dest = to_dest != 0;
        c.used = true;
        c.buf = alloc_guarded(size_t(page) * pages);
    }
    if (fscanf(spec, " inputs %u", &n) != 1) {
        fail("inputs");
    }
    for (unsigned i = 0; i < n; i++) {
        unsigned bytes;
        if (fscanf(spec, "%u", &bytes) != 1) {
            fail("input line");
        }
        Tensor t;
        t.base = alloc_guarded(bytes);
        t.bytes = bytes;
        const std::vector<uint8_t> data = read_file(dir + "/in" + std::to_string(i) + ".bin", bytes);
        memcpy(reinterpret_cast<void*>(uintptr_t(t.base)), data.data(), bytes);
        g_in.push_back(t);
    }
    if (fscanf(spec, " outputs %u", &n) != 1) {
        fail("outputs");
    }
    for (unsigned i = 0; i < n; i++) {
        unsigned bytes, page;
        if (fscanf(spec, "%u %u", &bytes, &page) != 2 || page == 0 || bytes % page != 0) {
            fail("output line");
        }
        Tensor t;
        t.base = alloc_guarded(bytes);
        t.bytes = bytes;
        t.page = page;
        t.writes.assign(bytes / page, 0);
        memset(reinterpret_cast<void*>(uintptr_t(t.base)), 0xFF, bytes);
        g_out.push_back(t);
    }
    unsigned cores;
    if (fscanf(spec, " cores %u", &cores) != 1) {
        fail("cores");
    }
    std::vector<uint32_t> common_in, common_out;
    for (const Tensor& t : g_in) {
        common_in.push_back(t.base);
    }
    for (const Tensor& t : g_out) {
        common_out.push_back(t.base);
    }
    for (unsigned core = 0; core < cores; core++) {
        unsigned k;
        if (fscanf(spec, "%u", &k) != 1) {
            fail("core line");
        }
        std::vector<uint32_t> rt(1, k);
        for (unsigned i = 0; i < k; i++) {
            unsigned u;
            if (fscanf(spec, "%u", &u) != 1) {
                fail("unit");
            }
            rt.push_back(u);
        }
        rt.push_back(0);                               // the device pads a core's list to the widest (gr.py program)
        for (Cb& c : g_cb) {
            c.rd = c.wr = c.packed = 0;
            c.pushed = c.popped = 0;
        }
        host_compute_reset();
        g_live = 3;
        auto done = [] {
            std::unique_lock<std::mutex> lk(g_mu);
            g_live--;
            g_progress++;
            g_cv.notify_all();
        };
        std::thread reader([&] {
            t_rt = rt;
            t_common = common_in;
            gr_reader_main();
            done();
        });
        std::thread compute([&] {
            t_rt = rt;
            gr_compute_main();
            done();
        });
        std::thread writer([&] {
            t_rt = rt;
            t_common = common_out;
            gr_writer_main();
            done();
        });
        reader.join();
        compute.join();
        writer.join();
        if (!host_compute_idle()) {
            fail("DEST not released at the end", core);
        }
        for (uint32_t i = 0; i < 32; i++) {
            const Cb& c = g_cb[i];
            if (c.used && c.pushed != c.popped) {
                fail("pages left over", i, uint32_t(c.pushed), uint32_t(c.popped));
            }
        }
    }
    fclose(spec);
    for (uint32_t i = 0; i < 32; i++) {
        if (g_cb[i].used) {
            printf("cb %u %llu %llu\n", i, (unsigned long long)g_cb[i].pushed_all, (unsigned long long)g_cb[i].popped_all);
        }
    }
    for (size_t i = 0; i < g_out.size(); i++) {
        for (size_t p = 0; p < g_out[i].writes.size() && (GR_PROBE & 4) == 0; p++) {    // (probe bit 4: no writes at all)
            if (g_out[i].writes[p] != 1) {
                fail("an output page not written exactly once", uint32_t(i), uint32_t(p), g_out[i].writes[p]);
            }
        }
        FILE* f = fopen((dir + "/out" + std::to_string(i) + ".bin").c_str(), "wb");
        if (f == nullptr || fwrite(reinterpret_cast<void*>(uintptr_t(g_out[i].base)), 1, g_out[i].bytes, f) != g_out[i].bytes) {
            fail("an output file");
        }
        fclose(f);
    }
    printf("ok\n");
    return 0;
}
