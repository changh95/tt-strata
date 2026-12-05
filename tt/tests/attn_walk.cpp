// tt-strata P1 2b (2026-12-05): the resident decode's attention, walked on the host (tt/tests/test_attn_walk.py).
//
// The real dataflow kernels — attn_worker_reader / attn_worker_writer on the 32 workers, attn_leader_reader / attn_leader_writer on
// the leader — run on the host, compiled against attn_host/api/dataflow/dataflow_api.h, with the program the fake mesh builds for a
// 2-row verify (attn_host/program.json from attn_host/extract.py: kernels, runtime args, CB addresses, semaphores). The compute
// kernels are a replay of their CB protocol, transcribed op by op with file:line citations (attn_worker_compute.cpp WC,
// attn_compute_common.hpp CC, attn_leader_compute.cpp LC); instead of the math they write and check data stamps (below).
//
// Model:
//   - one process per core, forked per launch (fresh kernel globals, as on the device); the core's L1 is shared memory mapped at
//     its device addresses [0x10000, 0x180000), so the kernels' raw L1 pointers work; every core's L1 and the DRAM banks are also
//     mapped elsewhere for the NOC. L1 and DRAM persist across launches.
//   - CBs: tt-metal's rules (dataflow_api.h:208-280, 406-490): shared received / acked counters (16-bit compares), per-thread
//     pointers, a wrap only at fifo_limit; the counters are zero at every launch (brisc.cc:687 -> trisc.cc:97-106).
//   - NOC: a read or write lands at a random time between its issue and its barrier (a write's source is read when it lands);
//     a core's NOC engine thread lands them, in issue order per RISC and NOC; barriers land what they cover. Atomic increments land at
//     once. Multicasts reach the rectangle's cores but the sender (num_dests checked).
//   - Semaphores: zero (their initial value) at every launch; noc_semaphore_wait_min polls.
//   - The streamers, outside the attention program: per layer they write the projection rows (stamped) into the leader's and the
//     tail's row buffers and add num_streamers to their sem_rows; from layer 1 on only after every streamer's sem_heads shows the
//     previous layer's output, which they check.
//
// Checks (any failure stops the run with the site and what was expected):
//   - a hang: no progress (CB push / pop, semaphore change, NOC landing) for --hang-s seconds; every thread's state is printed.
//   - CB rules: a reserve / wait larger than the CB or straddling its end, a pop of pages never pushed, a push past fifo_limit; at a
//     launch's end every CB is drained but the resident ones (exact counts).
//   - args, semaphores, NOC targets: an arg index past the core's args, a semaphore not on the core, a NOC address outside L1 / DRAM
//     or to an unknown core, a multicast whose num_dests is not its rectangle's.
//   - data, by stamps: KV rows (each read row is the position the reader meant, written by the last write before the reading row —
//     the stale-row hazard), the indexer's ring and compressed rows (the same, per row of the tile), the scores' inputs final, the
//     block lists (a chunk worker's rows are exactly its entries of the top-512 model; the tail's mask is the model's), q / q', the
//     global row max M (= the max of the slots), the partials (iteration and the set of workers summed), the projection rows,
//     and the leader's output at every streamer.
//   - NOC counters: two RISCs of a core issuing reads (or writes, or atomics) on one NOC (warning list).
#include <dlfcn.h>
#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <new>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "api/dataflow/dataflow_api.h"
#include "attn_common.hpp"

using namespace resident_attn;

namespace {

// -------------------------------------------------------------------------------- config (attn_host/walk_lib.py gen: walk.cfg)
struct CbCfg {
    uint32_t addr = 0, page = 0, total = 0;
};
struct KCfg {
    bool on = false;
    uint8_t noc = 0;
    std::vector<uint32_t> args, common;
};
enum Role { kRoleChunk, kRoleTail, kRoleLeader };
enum { kWR = 0, kWW, kLR, kLW, kC, kKinds };
struct CoreCfg {
    int lx = 0, ly = 0, vx = 0, vy = 0;
    Role role = kRoleChunk;
    KCfg k[kKinds];
    CbCfg cb[64];
    std::vector<std::pair<uint32_t, uint32_t>> sems;
};
struct Cfg {
    uint32_t l1_base = 0, l1_top = 0, dram_lo = 0, dram_hi = 0;
    int gx = 0, gy = 0;
    std::map<std::pair<int, int>, std::pair<int, int>> v2l, l2v;
    std::vector<CoreCfg> cores;
} C;

// ------------------------------------------------------------------------------------------------ run options
struct Opts {
    std::vector<uint32_t> pos;  // p of launch 1, 2, ...
    uint64_t seed = 1;
    uint32_t delay_us = 40;     // a NOC op lands within [0, delay] us (5 % of them within 10x)
    double hang_s = 6.0;
    int score_mode = 0;         // 0: spread with ties, 1: all equal, 2: spread, the 8 most recent complete blocks of the row on top
    bool verbose = false;
    uint32_t chaos = 0;         // per mille of API calls that stall first (0 .. chaos_us), so that other interleavings show
    uint32_t chaos_us = 300;
    std::vector<std::tuple<std::string, int, uint32_t>> stalls;  // (--stall FILE:LINE:US: that call site stalls first, every time)
} O;

// ------------------------------------------------------------------------------------------------ shared memory
constexpr size_t kL1Block = walk::kL1Top;
struct Hist {
    const char* file;
    int line;
    uint32_t op, a, b;
};
struct ThreadStat {
    volatile uint32_t state;
    const char* volatile file;
    volatile int line;
    volatile uint32_t a, b, c;
    volatile int iter;  // (the compute replay's iteration)
    volatile uint32_t nh;
    Hist hist[16];      // the last calls: op 1 reserve, 2 push, 3 wait, 4 pop, 5 semaphore wait, 6 semaphore inc
};
enum { ST_IDLE = 0, ST_RUN, ST_RESERVE, ST_WAIT, ST_SEM, ST_DONE };
const char* const kStName[] = {"idle", "running (last call)", "cb_reserve_back", "cb_wait_front", "semaphore wait", "done"};
struct CoreCtrl {
    volatile uint32_t received[64], acked[64];
    ThreadStat th[3];
    volatile uint32_t noc_use[2][3];  // [noc][read / write / atomic]: a bit per RISC (reader 1, writer 2)
};
constexpr int kMaxCores = 40;
struct Ctrl {
    std::atomic<uint64_t> progress;
    std::atomic<uint32_t> abort;
    std::atomic<uint32_t> errlock;
    std::atomic<uint64_t> checks[16];
    uint32_t nerr;
    char err[32768];
    volatile uint16_t mval[33][64][8];
    struct Straddle {
        const char* file;
        int line;
        uint32_t cb, n, core;
        const char* what;
    } straddles[32];
    std::atomic<uint32_t> nstraddle;  // [row-max slot][iteration][head], 0xff80 (-inf) when none was sent
    CoreCtrl core[kMaxCores];
};
uint8_t* g_base = nullptr;
size_t g_blocks = 0, g_bank = 0, g_total = 0;
Ctrl* g_ctrl = nullptr;
uint8_t* l1_view(int blk) { return g_base + size_t(blk) * kL1Block; }
uint8_t* dram_view(int bank) { return g_base + g_blocks * kL1Block + size_t(bank) * g_bank; }
int blk_of(int lx, int ly) { return ly * C.gx + lx; }

enum Check { kChkKvRows, kChkRing, kChkComp, kChkScoresIn, kChkLists, kChkMasks, kChkQ, kChkM, kChkParts, kChkProj, kChkOut,
             kChkNoc, kChkCb, kChkFresh, kChkN };
const char* const kChkName[] = {"kv rows", "ring rows", "compressed rows", "score inputs", "list rows", "tail masks", "q / q'",
                                "row max M", "partials", "projection rows", "outputs", "noc ops", "cb ops",
                                "rows written this launch read by a chunk worker"};

// ------------------------------------------------------------------------------------------------ per-thread context
struct Op {
    int kind = 0;  // 0 read, 1 write, 2 inline
    int trid = 0;
    uint8_t* remote = nullptr;  // read: source
    uint32_t local = 0;         // read: destination; write: source
    uint32_t bytes = 0, val = 0;
    uint8_t be = 0xF;
    std::vector<uint8_t*> dsts;
    uint64_t due = 0;
    const char* f = nullptr;
    int l = 0;
};
struct Risc {
    int core = -1, which = 0;  // 0 reader, 1 writer, 2 compute
    const KCfg* kc = nullptr;
    uint8_t noc = 0;
    LocalCBInterface cb[64];
    uint8_t xs[2] = {0, 0}, ys[2] = {0, 0};
    int trid[2] = {0, 0};
    std::mutex mu;
    std::deque<Op> q[2];
    ThreadStat* st = nullptr;
    std::mt19937_64 rng;
};
thread_local Risc* t_r = nullptr;
Risc g_risc[3];
int g_me = -1;   // this process's core (index into C.cores)
int g_step = 0;  // the launch, 1 ..
std::atomic<bool> g_engine_stop{false};

uint64_t now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ull + ts.tv_nsec;
}

[[noreturn]] void vfail(const char* f, int l, const char* fmt, va_list ap) {
    char msg[2048];
    int n = snprintf(msg, sizeof msg, "error [launch %d core %s %s] %s:%d: ", g_step,
                     g_me >= 0 ? (std::to_string(C.cores[g_me].lx) + "," + std::to_string(C.cores[g_me].ly)).c_str() : "-",
                     t_r ? (t_r->which == 0 ? "reader" : t_r->which == 1 ? "writer" : "compute") : "env", f ? f : "?", l);
    vsnprintf(msg + n, sizeof msg - n, fmt, ap);
    uint32_t z = 0;
    while (!g_ctrl->errlock.compare_exchange_weak(z, 1)) {
        z = 0;
    }
    const size_t used = strlen(g_ctrl->err);
    if (used + strlen(msg) + 2 < sizeof g_ctrl->err) {
        strcat(g_ctrl->err, msg);
        strcat(g_ctrl->err, "\n");
    }
    g_ctrl->nerr++;
    g_ctrl->errlock.store(0);
    g_ctrl->abort.store(1);
    _exit(3);
}
[[noreturn]] void fail(const char* f, int l, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfail(f, l, fmt, ap);
}
void note(const char* f, int l) {
    if (t_r) {
        t_r->st->file = f;
        t_r->st->line = l;
        if (O.chaos && t_r->rng() % 1000 < O.chaos) {
            usleep(uint32_t(t_r->rng() % (O.chaos_us + 1)));
        }
        for (const auto& st : O.stalls) {
            const size_t n = std::get<0>(st).size(), m = strlen(f);
            if (l == std::get<1>(st) && m >= n && !strcmp(f + m - n, std::get<0>(st).c_str())) {
                usleep(std::get<2>(st));
            }
        }
    }
}
void progress() { g_ctrl->progress.fetch_add(1, std::memory_order_relaxed); }
void hist(uint32_t op, const char* f, int l, uint32_t a, uint32_t b) {
    if (!t_r) {
        return;
    }
    ThreadStat* s = t_r->st;
    Hist& h = s->hist[s->nh % 16];
    h.file = f;
    h.line = l;
    h.op = op;
    h.a = a;
    h.b = b;
    s->nh = s->nh + 1;
}
void count(Check c, uint64_t n = 1) { g_ctrl->checks[c].fetch_add(n, std::memory_order_relaxed); }

template <class F>
void block(int state, const char* f, int l, uint32_t a, uint32_t b, uint32_t c, F ready) {
    if (ready()) {
        return;
    }
    ThreadStat* s = t_r->st;
    s->file = f;
    s->line = l;
    s->a = a;
    s->b = b;
    s->c = c;
    s->state = state;
    for (uint32_t n = 0; !ready(); n++) {
        if (g_ctrl->abort.load(std::memory_order_relaxed)) {
            _exit(3);
        }
        if (n < 64) {
            sched_yield();
        } else {
            usleep(n < 4096 ? 4 : 40);
        }
    }
    s->state = ST_RUN;
}

// ------------------------------------------------------------------------------------------------ addresses
uint8_t* l1_local(uint32_t a, uint32_t bytes, const char* f, int l) {
    if (a < walk::kL1Low || uint64_t(a) + bytes > walk::kL1Top) {
        fail(f, l, "local L1 address 0x%x + %u outside [0x%x, 0x%x)", a, bytes, walk::kL1Low, walk::kL1Top);
    }
    return reinterpret_cast<uint8_t*>(uintptr_t(a));
}
int core_blk_of_noc(uint32_t x, uint32_t y) {
    auto it = C.v2l.find({int(x), int(y)});
    return it == C.v2l.end() ? -1 : blk_of(it->second.first, it->second.second);
}
uint8_t* noc_ptr(uint64_t a, uint32_t bytes, const char* f, int l) {
    const uint32_t x = (a >> 36) & 63, y = (a >> 42) & 63;
    const uint64_t local = a & ((uint64_t(1) << 36) - 1);
    if (a >> 48) {
        fail(f, l, "a multicast address 0x%llx in a unicast op", (unsigned long long)a);
    }
    if (x == walk::kDramX) {
        if (y >= walk::kDramBanks || local < C.dram_lo || local + bytes > C.dram_lo + g_bank) {
            fail(f, l, "DRAM bank %u address 0x%llx + %u outside the banks", y, (unsigned long long)local, bytes);
        }
        return dram_view(y) + (local - C.dram_lo);
    }
    const int b = core_blk_of_noc(x, y);
    if (b < 0) {
        fail(f, l, "NOC to an unknown core (%u, %u)", x, y);
    }
    if (local < walk::kL1Low || local + bytes > walk::kL1Top) {
        fail(f, l, "L1 address 0x%llx + %u at (%u, %u) outside [0x%x, 0x%x)", (unsigned long long)local, bytes, x, y, walk::kL1Low,
             walk::kL1Top);
    }
    return l1_view(b) + local;
}
std::vector<uint8_t*> mcast_dsts(uint64_t a, uint32_t bytes, uint32_t num_dests, const char* f, int l) {
    uint32_t x0 = (a >> 48) & 63, y0 = (a >> 54) & 63, x1 = (a >> 36) & 63, y1 = (a >> 42) & 63;
    const uint32_t local = uint32_t(a & ((uint64_t(1) << 36) - 1));
    if (x0 > x1) {
        std::swap(x0, x1);
    }
    if (y0 > y1) {
        std::swap(y0, y1);
    }
    std::vector<uint8_t*> out;
    const CoreCfg& me = C.cores[g_me];
    uint32_t n = 0;
    for (uint32_t x = x0; x <= x1; x++) {
        for (uint32_t y = y0; y <= y1; y++) {
            if (int(x) == me.vx && int(y) == me.vy) {
                continue;  // (no loopback)
            }
            n++;
            out.push_back(noc_ptr((uint64_t(y) << 42) | (uint64_t(x) << 36) | local, bytes, f, l));
        }
    }
    if (n != num_dests) {
        fail(f, l, "multicast to (%u, %u)-(%u, %u): %u destinations, num_dests %u", x0, y0, x1, y1, n, num_dests);
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ NOC ops
uint64_t op_delay(Risc& r) {
    std::uniform_int_distribution<uint32_t> d(0, O.delay_us * 1000);
    uint64_t t = d(r.rng);
    if (r.rng() % 20 == 0) {
        t *= 10;
    }
    return t;
}
// a landing copy: word by word with 32-bit stores where both ends are aligned (a NOC write never tears a word a core polls, e.g. a
// semaphore or an address handed over), else bytes
void copy_words(uint8_t* dst, const uint8_t* src, uint32_t bytes) {
    if (((uintptr_t(dst) | uintptr_t(src) | bytes) & 3) == 0) {
        for (uint32_t i = 0; i < bytes; i += 4) {
            __atomic_store_n(reinterpret_cast<uint32_t*>(dst + i), *reinterpret_cast<const volatile uint32_t*>(src + i), __ATOMIC_RELAXED);
        }
    } else {
        memcpy(dst, src, bytes);
    }
}
void land(Op& op) {
    if (op.kind == 0) {
        copy_words(reinterpret_cast<uint8_t*>(uintptr_t(op.local)), op.remote, op.bytes);
    } else if (op.kind == 1) {
        for (uint8_t* d : op.dsts) {
            copy_words(d, reinterpret_cast<const uint8_t*>(uintptr_t(op.local)), op.bytes);
        }
    } else {
        uint8_t* d = op.dsts[0];
        if (op.be == 0xF) {  // (an inline dword write lands whole)
            __atomic_store_n(reinterpret_cast<uint32_t*>(d), op.val, __ATOMIC_RELAXED);
        } else {
            for (int i = 0; i < 4; i++) {
                if ((op.be >> i) & 1) {
                    d[i] = uint8_t(op.val >> (8 * i));
                }
            }
        }
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    progress();
}
// land r's ops on `noc` of kind mask `kinds` (bit 0 reads, bit 1 writes / inline), trid filter for reads (-1: all)
void land_now(Risc& r, uint8_t noc, int kinds, int trid) {
    std::lock_guard<std::mutex> g(r.mu);
    auto& q = r.q[noc];
    for (auto it = q.begin(); it != q.end();) {
        const int k = it->kind == 0 ? 1 : 2;
        if ((kinds & k) && (it->kind != 0 || trid < 0 || it->trid == trid)) {
            land(*it);
            it = q.erase(it);
        } else {
            ++it;
        }
    }
}
void enqueue(Op&& op, uint8_t noc) {
    Risc& r = *t_r;
    op.due = now_ns() + op_delay(r);
    std::lock_guard<std::mutex> g(r.mu);
    r.q[noc].push_back(std::move(op));
}
void engine() {
    while (!g_engine_stop.load()) {
        const uint64_t t = now_ns();
        for (Risc& r : g_risc) {
            std::lock_guard<std::mutex> g(r.mu);
            for (auto& q : r.q) {
                while (!q.empty() && q.front().due <= t) {
                    land(q.front());
                    q.pop_front();
                }
            }
        }
        usleep(10);
    }
}
void use_noc(uint8_t noc, int kind) {
    if (noc > 1) {
        fail(t_r->st->file, t_r->st->line, "NOC %u", noc);
    }
    g_ctrl->core[g_me].noc_use[noc][kind] |= 1u << t_r->which;
}

// ------------------------------------------------------------------------------------------------ stamps
constexpr uint32_t kMagic = 0x57A10000u;
enum Kind : uint32_t { sV = 1, sK, sRing, sComp, sQ, sQp, sPart, sOut, sProjQ, sProjG, sProjK, sProjV, sProjIQ, sProjIK };  // (stamp kinds)
inline uint32_t fr(uint32_t r) { return 4 * ((r < 16 ? 0 : 256) + (r & 15) * 8); }  // a bf16 tile's face row r, bytes
void put(uint8_t* p, uint32_t kind, uint32_t a, uint32_t b, uint32_t c, uint32_t d = 0) {
    uint32_t* w = reinterpret_cast<uint32_t*>(p);
    w[0] = kMagic | kind;
    w[1] = a;
    w[2] = b;
    w[3] = c;
    w[4] = d;
}
bool is(const uint8_t* p, uint32_t kind, uint32_t a, uint32_t b, uint32_t c, uint32_t d = 0) {
    const volatile uint32_t* w = reinterpret_cast<const volatile uint32_t*>(p);
    return w[0] == (kMagic | kind) && w[1] == a && w[2] == b && w[3] == c && w[4] == d;
}
std::string show(const uint8_t* p) {
    const volatile uint32_t* w = reinterpret_cast<const volatile uint32_t*>(p);
    char b[128];
    snprintf(b, sizeof b, "[%08x %u %u %u %u]", w[0], w[1], w[2], w[3], w[4]);
    return b;
}
#define EXPECT_STAMP(chk, p, kind, a, b, c, d, f, l, what, ...)                                                                \
    do {                                                                                                                       \
        if (!is((p), (kind), (a), (b), (c), (d))) {                                                                            \
            fail((f), (l), what ": got %s, want kind %u (%u %u %u %u)", ##__VA_ARGS__, show(p).c_str(), uint32_t(kind),          \
                 uint32_t(a), uint32_t(b), uint32_t(c), uint32_t(d));                                                          \
        }                                                                                                                      \
        count(chk);                                                                                                            \
    } while (0)

// ------------------------------------------------------------------------------------------------ the plan and the model
// launch s (1 ..) runs rows p_s, p_s + 1; row u of launch s writes position p_s + u (KV row, ring row, the block's compressed row)
// at every layer; the writes in order (s, 0) < (s, 1) < (s + 1, 0). Launch 0: the cache before the run, every position < p_1.
uint32_t P_(int s, uint32_t u) { return O.pos[s - 1] + u; }
// the launch of the last write of position q before (s, u) (incl: (s, u) itself too); 0 initial; -1 none
int lw(int s, uint32_t u, uint32_t q, bool incl = false) {
    for (int t = s; t >= 1; t--) {
        for (int v = 1; v >= 0; v--) {
            if (t == s && (uint32_t(v) > u || (uint32_t(v) == u && !incl))) {
                continue;
            }
            if (P_(t, v) == q) {
                return t;
            }
        }
    }
    return q < O.pos[0] ? 0 : -1;
}
// the last write into block b before (s, u): (position, launch); (-1, -1) none
std::pair<int, int> lwb(int s, uint32_t u, uint32_t b, bool incl = false) {
    for (int t = s; t >= 1; t--) {
        for (int v = 1; v >= 0; v--) {
            if (t == s && (uint32_t(v) > u || (uint32_t(v) == u && !incl))) {
                continue;
            }
            if (P_(t, v) / 4 == b) {
                return {int(P_(t, v)), t};
            }
        }
    }
    if (4 * b < O.pos[0]) {
        return {int(std::min(4 * b + 3, O.pos[0] - 1)), 0};
    }
    return {-1, -1};
}
uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
// a block's score for row u of layer l at launch s (bf16 bits, >= 0: ReLU then a sum); spread with many ties
uint16_t score(int s, uint32_t l, uint32_t u, uint32_t b) {
    if (O.score_mode == 1) {
        return 0x3f80;
    }
    if (O.score_mode == 2 && b + 8 >= (P_(s, u) + 1) / 4) {
        return 0x4180;  // (the recent blocks, as attention often favours: the last block of row 0's tile then is in row 1's list)
    }
    const uint64_t h = mix((uint64_t(s) << 40) ^ (uint64_t(l) << 32) ^ (uint64_t(u) << 28) ^ b ^ (O.seed << 50));
    return uint16_t(((0x3e + h % 3) << 8) | ((h >> 8) % 64));
}
// the top-512 of row u's complete blocks (score descending, ties to the lower block — the leader's quotas go to the lowest slots
// first, attn_leader_writer.cpp:556-563, a slot takes its lowest ties, attn_worker_writer.cpp:330-340), ascending
std::map<std::tuple<int, uint32_t, uint32_t>, std::vector<uint32_t>> g_lists;
const std::vector<uint32_t>& model_list(int s, uint32_t l, uint32_t u) {
    auto key = std::make_tuple(s, l, u);
    auto it = g_lists.find(key);
    if (it != g_lists.end()) {
        return it->second;
    }
    const uint32_t n = (P_(s, u) + 1) / 4;
    std::vector<uint32_t> ids(n);
    for (uint32_t b = 0; b < n; b++) {
        ids[b] = b;
    }
    std::stable_sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) { return score(s, l, u, a) > score(s, l, u, b); });
    ids.resize(std::min<uint32_t>(n, kTopK));
    std::sort(ids.begin(), ids.end());
    return g_lists[key] = ids;
}
uint16_t m_value(int s, uint32_t i, uint32_t w, uint32_t h) {
    const uint64_t x = mix((uint64_t(s) << 40) ^ (uint64_t(i) << 24) ^ (uint64_t(w) << 8) ^ h ^ 0x1234);
    return uint16_t((x & 0x8000) | ((125 + (x >> 16) % 6) << 7) | ((x >> 24) & 0x7f));
}
uint32_t mkey(uint16_t v) { return (v & 0x8000) ? (~v & 0xffff) : (v | 0x8000); }  // attn_leader_writer.cpp:31

// a reserve / wait across the CB's end: noted once per site (the kernel must wrap its addresses itself; a push or pop past the end
// fails, and the data stamps catch a wrong address)
void straddle(const char* f, int l, uint32_t cb, uint32_t n, const char* what) {
    const uint32_t k = g_ctrl->nstraddle.load();
    for (uint32_t i = 0; i < k && i < 32; i++) {
        if (g_ctrl->straddles[i].file == f && g_ctrl->straddles[i].line == l) {
            return;
        }
    }
    const uint32_t i = g_ctrl->nstraddle.fetch_add(1);
    if (i < 32) {
        g_ctrl->straddles[i] = {f, l, cb, n, uint32_t(g_me), what};
    }
}
// ------------------------------------------------------------------------------------------------ CB ops (all threads)
LocalCBInterface& iface(uint32_t cb, const char* f, int l) {
    if (cb >= 64 || t_r->cb[cb].fifo_size == 0) {
        fail(f, l, "CB %u is not on this core", cb);
    }
    return t_r->cb[cb];
}
}  // namespace

LocalCBInterface& walk_cb_iface(uint32_t cb) {
    if (cb >= 64 || t_r->cb[cb].fifo_size == 0) {
        fail(t_r->st->file, t_r->st->line, "get_local_cb_interface / pointer of CB %u, not on this core (after the last call)", cb);
    }
    return t_r->cb[cb];
}
volatile uint32_t* walk_cb_received(uint32_t cb) { return &g_ctrl->core[g_me].received[cb]; }
volatile uint32_t* walk_cb_acked(uint32_t cb) { return &g_ctrl->core[g_me].acked[cb]; }
void walk_cb_reserve_back(uint32_t cb, uint32_t n, const char* f, int l) {
    note(f, l);
    LocalCBInterface& c = iface(cb, f, l);
    if (n > c.fifo_num_pages) {
        fail(f, l, "cb_reserve_back(%u, %u): the CB holds %u pages", cb, n, c.fifo_num_pages);
    }
    if (c.fifo_wr_ptr + n * c.fifo_page_size > c.fifo_limit) {
        straddle(f, l, cb, n, "reserve");  // (legal: tt-metal checks only the free pages; a kernel may wrap its addresses itself)
    }
    volatile uint32_t* rec = walk_cb_received(cb);
    volatile uint32_t* ack = walk_cb_acked(cb);
    hist(1, f, l, cb, n);
    block(ST_RESERVE, f, l, cb, n, 0, [&] { return uint16_t(c.fifo_num_pages - uint16_t(*rec - *ack)) >= n; });
    count(kChkCb);
}
void walk_cb_push_back(uint32_t cb, uint32_t n, const char* f, int l) {
    note(f, l);
    LocalCBInterface& c = iface(cb, f, l);
    hist(2, f, l, cb, n);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    __atomic_fetch_add(const_cast<uint32_t*>(walk_cb_received(cb)), n, __ATOMIC_SEQ_CST);
    c.fifo_wr_ptr += n * c.fifo_page_size;
    if (c.fifo_wr_ptr > c.fifo_limit) {
        fail(f, l, "cb_push_back(%u, %u) past fifo_limit", cb, n);
    }
    if (c.fifo_wr_ptr == c.fifo_limit) {
        c.fifo_wr_ptr -= c.fifo_size;
    }
    progress();
}
void walk_cb_wait_front(uint32_t cb, uint32_t n, const char* f, int l) {
    note(f, l);
    LocalCBInterface& c = iface(cb, f, l);
    if (n > c.fifo_num_pages) {
        fail(f, l, "cb_wait_front(%u, %u): the CB holds %u pages", cb, n, c.fifo_num_pages);
    }
    if (c.fifo_rd_ptr + n * c.fifo_page_size > c.fifo_limit) {
        straddle(f, l, cb, n, "wait");
    }
    volatile uint32_t* rec = walk_cb_received(cb);
    volatile uint32_t* ack = walk_cb_acked(cb);
    hist(3, f, l, cb, n);
    block(ST_WAIT, f, l, cb, n, 0, [&] { return uint16_t(*rec - *ack) >= n; });
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    count(kChkCb);
}
void walk_cb_pop_front(uint32_t cb, uint32_t n, const char* f, int l) {
    note(f, l);
    LocalCBInterface& c = iface(cb, f, l);
    volatile uint32_t* rec = walk_cb_received(cb);
    volatile uint32_t* ack = walk_cb_acked(cb);
    if (uint16_t(*rec - *ack) < n) {
        fail(f, l, "cb_pop_front(%u, %u) with %u pages in it", cb, n, uint32_t(uint16_t(*rec - *ack)));
    }
    hist(4, f, l, cb, n);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    __atomic_fetch_add(const_cast<uint32_t*>(ack), n, __ATOMIC_SEQ_CST);
    c.fifo_rd_ptr += n * c.fifo_page_size;
    if (c.fifo_rd_ptr > c.fifo_limit) {
        fail(f, l, "cb_pop_front(%u, %u) past fifo_limit", cb, n);
    }
    if (c.fifo_rd_ptr == c.fifo_limit) {
        c.fifo_rd_ptr -= c.fifo_size;
    }
    progress();
}
uint32_t walk_arg(uint32_t i, const char* f, int l) {
    note(f, l);
    if (i >= t_r->kc->args.size()) {
        fail(f, l, "get_arg_val(%u): the core has %zu args", i, t_r->kc->args.size());
    }
    return t_r->kc->args[i];
}
uint32_t walk_common_arg(uint32_t i, const char* f, int l) {
    note(f, l);
    if (i >= t_r->kc->common.size()) {
        fail(f, l, "get_common_arg_val(%u): the kernel has %zu", i, t_r->kc->common.size());
    }
    return t_r->kc->common[i];
}
uint32_t walk_semaphore(uint32_t id, const char* f, int l) {
    for (auto& s : C.cores[g_me].sems) {
        if (s.first == id) {
            return walk::kSemBase + 16 * id;
        }
    }
    fail(f, l, "get_semaphore(%u): not a semaphore of this core", id);
}
uint8_t* walk_my_x() { return t_r->xs; }
uint8_t* walk_my_y() { return t_r->ys; }
void walk_noc_read(uint64_t src, uint32_t dst, uint32_t bytes, uint8_t noc, const char* f, int l) {
    note(f, l);
    use_noc(noc, 0);
    Op op;
    op.kind = 0;
    op.trid = t_r->trid[noc];
    op.remote = noc_ptr(src, bytes, f, l);
    op.local = dst;
    l1_local(dst, bytes, f, l);
    op.bytes = bytes;
    op.f = f;
    op.l = l;
    count(kChkNoc);
    enqueue(std::move(op), noc);
}
void walk_noc_write(uint32_t src, uint64_t dst, uint32_t bytes, uint8_t noc, bool mcast, uint32_t num_dests, const char* f, int l) {
    note(f, l);
    use_noc(noc, 1);
    Op op;
    op.kind = 1;
    l1_local(src, bytes, f, l);
    op.local = src;
    op.bytes = bytes;
    op.dsts = mcast ? mcast_dsts(dst, bytes, num_dests, f, l) : std::vector<uint8_t*>{noc_ptr(dst, bytes, f, l)};
    op.f = f;
    op.l = l;
    count(kChkNoc);
    enqueue(std::move(op), noc);
}
void walk_noc_inline_write(uint64_t dst, uint32_t val, uint8_t be, uint8_t noc, const char* f, int l) {
    note(f, l);
    use_noc(noc, 1);
    Op op;
    op.kind = 2;
    op.val = val;
    op.be = be;
    op.dsts = {noc_ptr(dst, 4, f, l)};
    if (uintptr_t(op.dsts[0]) & 3) {
        fail(f, l, "inline write to an unaligned address");
    }
    op.f = f;
    op.l = l;
    count(kChkNoc);
    enqueue(std::move(op), noc);
}
void walk_noc_sem_inc(uint64_t dst, uint32_t incr, uint8_t noc, const char* f, int l) {
    note(f, l);
    use_noc(noc, 2);
    uint8_t* p = noc_ptr(dst, 4, f, l);
    hist(6, f, l, uint32_t(dst & 0xfffff), incr);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    __atomic_fetch_add(reinterpret_cast<uint32_t*>(p), incr, __ATOMIC_SEQ_CST);
    count(kChkNoc);
    progress();
}
void walk_noc_read_barrier(uint8_t noc, int trid, const char* f, int l) {
    note(f, l);
    land_now(*t_r, noc, 1, trid);
}
void walk_noc_write_barrier(uint8_t noc, const char* f, int l) {
    note(f, l);
    land_now(*t_r, noc, 2, -1);
}
void walk_noc_atomic_barrier(uint8_t, const char* f, int l) { note(f, l); }
void walk_noc_set_read_trid(uint32_t trid, uint8_t noc, const char* f, int l) {
    note(f, l);
    t_r->trid[noc] = int(trid);
}
void walk_noc_state_init(uint8_t, const char* f, int l) { note(f, l); }
void walk_sem_wait_min(volatile uint32_t* sem, uint32_t val, const char* f, int l) {
    note(f, l);
    hist(5, f, l, (uint32_t(uintptr_t(sem)) - walk::kSemBase) / 16, val);
    block(ST_SEM, f, l, uint32_t(uintptr_t(sem)), val, 0, [&] { return *sem >= val; });
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}
void walk_spin() {
    if (g_ctrl->abort.load(std::memory_order_relaxed)) {
        _exit(3);
    }
    sched_yield();
}
void walk_assert_fail(const char* what, const char* f, int l) { fail(f, l, "%s", what); }

namespace {

// ------------------------------------------------------------------------------------------------ the compute replays
#define WC "attn_worker_compute.cpp"
#define CC "attn_compute_common.hpp"
#define LC "attn_leader_compute.cpp"
void W_(uint32_t cb, uint32_t n, const char* f, int l) { walk_cb_wait_front(cb, n, f, l); }
void P_op(uint32_t cb, uint32_t n, const char* f, int l) { walk_cb_pop_front(cb, n, f, l); }
void R_(uint32_t cb, uint32_t n, const char* f, int l) { walk_cb_reserve_back(cb, n, f, l); }
void U_(uint32_t cb, uint32_t n, const char* f, int l) { walk_cb_push_back(cb, n, f, l); }
uint8_t* rdp(uint32_t cb, uint32_t page = 0) {
    LocalCBInterface& c = t_r->cb[cb];
    return reinterpret_cast<uint8_t*>(uintptr_t(c.fifo_rd_ptr + page * c.fifo_page_size));
}
uint8_t* wrp(uint32_t cb, uint32_t page = 0) {
    LocalCBInterface& c = t_r->cb[cb];
    return reinterpret_cast<uint8_t*>(uintptr_t(c.fifo_wr_ptr + page * c.fifo_page_size));
}
uint32_t word(uint32_t cb, uint32_t page, uint32_t w) {  // read_tile_value (cb_api.h:202-219)
    return reinterpret_cast<volatile uint32_t*>(rdp(cb, page))[w];
}

struct Ctx {
    int s;
    uint32_t p;
    uint32_t w;      // the row-max slot (the writer's arg 1)
    uint32_t chunk;  // the chunk worker index (the reader's arg 1)
    uint32_t children;
};

// q / q' stamps of iteration i (the leader's compute writes them, its writer multicasts them)
void check_q(const Ctx& x, uint32_t i, const char* f, int l) {
    EXPECT_STAMP(kChkQ, rdp(cb_q, 0), sQ, x.s, i, 0, 0, f, l, "q of iteration %u", i);
    EXPECT_STAMP(kChkQ, rdp(cb_q, Dt), sQp, x.s, i, 0, 0, f, l, "q' of iteration %u", i);
}
// M of iteration i: per head the max of the 32 slots (attn_leader_writer.cpp:597-612)
void check_M(const Ctx& x, uint32_t i, const char* f, int l) {
    const volatile uint16_t* m = reinterpret_cast<const volatile uint16_t*>(rdp(cb_M));
    for (uint32_t h = 0; h < heads; h++) {
        uint16_t best = g_ctrl->mval[0][i][h];
        for (uint32_t w = 1; w < workers; w++) {
            const uint16_t v = g_ctrl->mval[w][i][h];
            if (mkey(v) > mkey(best)) {
                best = v;
            }
        }
        if (m[h * 16] != best) {
            fail(f, l, "M of iteration %u head %u: 0x%04x, the slots' max 0x%04x", i, h, m[h * 16], best);
        }
    }
    count(kChkM);
    (void)x;
}
void write_m(const Ctx& x, uint32_t i) {  // the row max (rows 0 .. heads - 1, column 0), its value also into the table
    volatile uint16_t* m = reinterpret_cast<volatile uint16_t*>(wrp(cb_m));
    for (uint32_t h = 0; h < heads; h++) {
        const uint16_t v = m_value(x.s, i, x.w, h);
        m[h * 16] = v;
        g_ctrl->mval[x.w][i][h] = v;
    }
}
// a sum of partials: own (bit w) and the children's slots (bits of the workers they summed)
uint32_t check_parts(const Ctx& x, uint32_t i, uint32_t nslots, const char* f, int l) {
    uint32_t mask = 0;
    for (uint32_t c = 0; c < nslots; c++) {
        const uint8_t* p = rdp(cb_parts, c * kPart);
        const volatile uint32_t* wd = reinterpret_cast<const volatile uint32_t*>(p);
        if (wd[0] != (kMagic | sPart) || wd[1] != uint32_t(x.s) || wd[2] != i || wd[4] != 0) {
            fail(f, l, "partial slot %u of iteration %u: %s", c, i, show(p).c_str());
        }
        if (mask & wd[3]) {
            fail(f, l, "partial slot %u of iteration %u: workers 0x%x counted twice", c, i, mask & wd[3]);
        }
        mask |= wd[3];
        count(kChkParts);
    }
    return mask;
}

// a chunk worker's position tiles of iteration i, in its reader's order: positions (or ~0u: unchecked rows)
std::deque<std::vector<uint32_t>> g_tiles;
void check_kv_tile(const Ctx& x, uint32_t l, uint32_t u, const uint8_t* t, const std::vector<uint32_t>& pos, const char* f, int ln) {
    for (uint32_t r = 0; r < 32; r++) {
        const uint8_t* row = t + r * kQsaRow;
        if (pos[r] == ~0u) {
            const uint32_t w0 = *reinterpret_cast<const volatile uint32_t*>(row);
            if (w0 != 0 && (w0 & 0xffff0000u) != kMagic) {
                fail(f, ln, "a masked row (%u) holds 0x%08x, not zero or a cache row", r, w0);
            }
            continue;
        }
        const int st = lw(x.s, u, pos[r]);
        if (st < 0) {
            fail(f, ln, "row %u reads position %u, which nothing has written", r, pos[r]);
        }
        if (st == x.s) {
            count(kChkFresh);  // (the stale-row case: a row this launch wrote, read back from DRAM)
        }
        EXPECT_STAMP(kChkKvRows, row, sV, l, pos[r], uint32_t(st), 0, f, ln, "V of position %u (layer %u row %u)", pos[r], l, u);
        EXPECT_STAMP(kChkKvRows, row + kQsaHalf, sK, l, pos[r], uint32_t(st), 0, f, ln, "K of position %u", pos[r]);
    }
}
void tilize_kv(const Ctx& x, uint32_t l, uint32_t u, uint32_t n) {  // CC:464-476
    R_(cb_k, chunk_max * kKvStride, CC, 465);
    for (uint32_t j = 0; j < n; j++) {
        W_(cb_kvrm, 2 * Dt, CC, 470);
        if (g_tiles.empty()) {
            fail(CC, 470, "a position tile beyond the iteration's");
        }
        check_kv_tile(x, l, u, rdp(cb_kvrm), g_tiles.front(), CC, 470);
        g_tiles.pop_front();
        P_op(cb_kvrm, 2 * Dt, CC, 472);
    }
    U_(cb_k, chunk_max * kKvStride, CC, 475);
}
// a tile row of compressed rows (blocks 32 trow ..): the complete ones (b < complete) final — written at 4 b + 3 by the last write
void check_comp_final(const Ctx& x, uint32_t l, uint32_t u, const uint8_t* t, uint32_t trow, const char* f, int ln) {
    const uint32_t complete = (P_(x.s, u) + 1) / 4;
    for (uint32_t e = 0; e < 32; e++) {
        const uint32_t b = 32 * trow + e;
        if (b >= complete) {
            break;
        }
        const auto w = lwb(x.s, u, b, true);
        if (w.first != int(4 * b + 3)) {
            fail(f, ln, "block %u is complete for row %u but its last write is at %d", b, u, w.first);
        }
        EXPECT_STAMP(kChkScoresIn, t + fr(e), sComp, l, b, uint32_t(w.first), uint32_t(w.second), f, ln,
                     "compressed row of block %u (layer %u row %u)", b, l, u);
    }
}
void write_scores(const Ctx& x, uint32_t l, uint32_t u, uint32_t trow) {
    volatile uint16_t* t = reinterpret_cast<volatile uint16_t*>(wrp(cb_scores));
    for (uint32_t e = 0; e < 32; e++) {
        t[e < 16 ? e : 256 + e - 16] = score(x.s, l, u, 32 * trow + e);
    }
}
void score_row(const Ctx& x, uint32_t i, uint32_t comp, uint32_t trow) {  // CC:671-701
    const uint32_t l = i / 2, u = i % 2;
    check_comp_final(x, l, u, rdp(comp), trow, CC, 671);
    EXPECT_STAMP(kChkQ, rdp(cb_q, Dt), sQp, x.s, i, 0, 0, CC, 671, "q' at the scores");
    R_(cb_sraw, 1, CC, 672);
    U_(cb_sraw, 1, CC, 686);
    W_(cb_sraw, 1, CC, 687);
    R_(cb_scores, 1, CC, 688);
    write_scores(x, l, u, trow);
    U_(cb_scores, 1, CC, 699);
    P_op(cb_sraw, 1, CC, 700);
}
void sum_partials_own(const Ctx& x, uint32_t i, uint32_t children) {  // CC:139-168, <true>
    W_(cb_o, kPart, CC, 142);
    const uint8_t* own = rdp(cb_o);
    const volatile uint32_t* wd = reinterpret_cast<const volatile uint32_t*>(own);
    if (wd[0] != (kMagic | sPart) || wd[1] != uint32_t(x.s) || wd[2] != i) {
        fail(CC, 142, "own partial of iteration %u: %s", i, show(own).c_str());
    }
    W_(cb_parts, fanin * kPart, CC, 144);
    const uint32_t kids = check_parts(x, i, children, CC, 144);
    uint32_t want = 0;
    for (uint32_t c = 0; c < children; c++) {
        want |= 1u << (x.w + 1 + c);
    }
    if (kids != want) {
        fail(CC, 144, "group head %u, iteration %u: children's workers 0x%x, want 0x%x", x.w, i, kids, want);
    }
    R_(cb_osum, kPart, CC, 145);
    put(wrp(cb_osum), sPart, x.s, i, kids | wd[3]);
    U_(cb_osum, kPart, CC, 163);
    P_op(cb_parts, fanin * kPart, CC, 164);
    P_op(cb_o, kPart, CC, 166);
}

// ---- role 1: a chunk worker (WC:359-409; its helpers WC:25-258, CC)
void online_block(bool first) {  // WC:103-188 (pending false)
    W_(cb_s, chunk_max, WC, 104);
    R_(cb_mrun, 1, WC, 105);
    if (!first) {
        R_(cb_alpha, 1, WC, 107);
    }
    U_(cb_mrun, 1, WC, 131);
    if (!first) {
        U_(cb_alpha, 1, WC, 133);
        P_op(cb_mrun, 1, WC, 134);
        W_(cb_alpha, 1, WC, 135);
    }
    W_(cb_mrun, 1, WC, 137);
    R_(cb_p, chunk_max, WC, 52);  // block_probs WC:51-68
    U_(cb_p, chunk_max, WC, 66);
    P_op(cb_s, chunk_max, WC, 67);
    W_(cb_p, chunk_max, WC, 146);
    R_(cb_orun, Dt, WC, 147);
    U_(cb_orun, Dt, WC, 164);
    R_(cb_lrun, 1, WC, 165);
    U_(cb_lrun, 1, WC, 181);
    if (!first) {
        P_op(cb_orun, Dt, WC, 183);
        P_op(cb_lrun, 1, WC, 184);
        P_op(cb_alpha, 1, WC, 185);
    }
    P_op(cb_p, chunk_max, WC, 187);
}
void replay_chunk(const Ctx& x) {
    W_(cb_one, 1, WC, 277);
    W_(cb_ntiles, 1, WC, 278);
    uint32_t n_of[kUsers];
    for (uint32_t u = 0; u < kUsers; u++) {
        n_of[u] = word(cb_ntiles, 0, u);  // WC:280-282
    }
    const uint32_t qsa_rows = word(cb_ntiles, 0, kQsaRowsWord);                // WC:286
    const bool qsa_sp = qsa_sparse(word(cb_ntiles, 0, kQsaCompleteWord));     // WC:288
    const uint32_t qsa_r0 = word(cb_ntiles, 0, kQsaRow0Word);                 // (the walk: which tile rows they are)
    W_(cb_qsc, 4, WC, 295);
    for (uint32_t i = 0; i < layers * kUsers; i++) {
        t_r->st->iter = int(i);
        const uint32_t l = i / kUsers, u = i % kUsers, P = P_(x.s, u), tp = P / 32;
        // the reader's position tiles for this iteration (attn_worker_reader.cpp:620-633 dense; 541-590 sparse)
        g_tiles.clear();
        if (!qsa_sp) {
            const Chunk ch = chunk_of(x.chunk, tp);
            if (ch.n != n_of[u]) {
                fail(WC, 280, "row %u: cb_ntiles word %u = %u, chunk_of gives %u tiles", u, u, n_of[u], ch.n);
            }
            for (uint32_t k = 0; k < ch.n; k++) {
                std::vector<uint32_t> pos(32);
                for (uint32_t r = 0; r < 32; r++) {
                    pos[r] = (ch.t0 + k * ch.dt) * 32 + r;
                }
                g_tiles.push_back(pos);
            }
        } else {
            const std::vector<uint32_t>& list = model_list(x.s, l, u);
            const uint32_t tail0 = 32 * tp;
            uint32_t E = uint32_t(list.size());
            while (E > 0 && 4 * list[E - 1] >= tail0) {
                E--;
            }
            std::vector<uint32_t> ids;
            for (uint32_t e = x.chunk; e < E; e += kChunkWorkers) {
                ids.push_back(list[e]);
            }
            const uint32_t m = uint32_t(ids.size()), nt = (4 * m + 31) / 32;
            for (uint32_t t = 0; t < nt; t++) {
                std::vector<uint32_t> pos(32, ~0u);
                for (uint32_t r = 0; r < 32 && 8 * t + r / 4 < m; r++) {
                    pos[r] = 4 * ids[8 * t + r / 4] + r % 4;
                }
                g_tiles.push_back(pos);
            }
            count(kChkLists);
        }
        uint32_t n_tiles = n_of[u];  // WC:360
        if (!qsa_sp && n_tiles > 0) {
            tilize_kv(x, l, u, n_tiles < chunk_max ? n_tiles : chunk_max);  // WC:362-364
        }
        W_(cb_q, kQT, WC, 365);
        check_q(x, i, WC, 365);
        for (uint32_t j = 0; j < qsa_rows; j++) {
            W_(cb_comp, kIt, WC, 369);
            score_row(x, i, cb_comp, qsa_r0 + j);  // WC:370
            P_op(cb_comp, kIt, WC, 371);
        }
        if (qsa_sp) {
            W_(cb_mask, 2, WC, 375);
            n_tiles = word(cb_mask, 1, 0);  // WC:376
            if (n_tiles != g_tiles.size()) {
                fail(WC, 376, "row %u layer %u: the reader's tile count %u, the model's list gives %zu", u, l, n_tiles, g_tiles.size());
            }
            const uint32_t m = [&] {
                uint32_t k = 0;
                for (auto& t : g_tiles) {
                    for (uint32_t q : t) {
                        k += q != ~0u;
                    }
                }
                return k / 4;
            }();
            const uint32_t cols = n_tiles ? 4 * m - 32 * (n_tiles - 1) : 0;
            const volatile uint16_t* mk = reinterpret_cast<const volatile uint16_t*>(rdp(cb_mask, 0));
            for (uint32_t c = 0; c < 32 && n_tiles; c++) {
                const uint16_t want = c < cols ? 0 : 0xff80;
                if (mk[c < 16 ? c : 256 + c - 16] != want) {
                    fail(WC, 375, "chunk mask column %u: 0x%04x, want 0x%04x", c, mk[c < 16 ? c : 256 + c - 16], want);
                }
            }
            count(kChkMasks);
        }
        if (n_tiles > 0) {
            for (uint32_t b0 = 0; b0 < n_tiles; b0 += chunk_max) {
                const uint32_t nb = n_tiles - b0 < chunk_max ? n_tiles - b0 : chunk_max;
                if (qsa_sp || b0 > 0) {
                    tilize_kv(x, l, u, nb);  // WC:382-383
                }
                W_(cb_k, chunk_max * kKvStride, WC, 385);
                R_(cb_s, chunk_max, CC, 45);  // scores WC:389 -> CC:43-65 (kSBlk = chunk_max)
                U_(cb_s, chunk_max, CC, 64);
                online_block(b0 == 0);  // WC:390
                P_op(cb_k, chunk_max * kKvStride, WC, 391);
            }
            if (!g_tiles.empty()) {
                fail(WC, 391, "row %u layer %u: %zu position tiles never tilized", u, l, g_tiles.size());
            }
            R_(cb_m, 1, WC, 192);  // online_finish WC:255-258: send_m WC:191-209
            write_m(x, i);
            U_(cb_m, 1, WC, 208);
            W_(cb_M, 1, WC, 213);  // finish_partial WC:212-252
            check_M(x, i, WC, 213);
            R_(cb_alpha, 1, WC, 214);
            U_(cb_alpha, 1, WC, 233);
            W_(cb_alpha, 1, WC, 234);
            R_(cb_o, kPart, WC, 236);
            put(wrp(cb_o), sPart, x.s, i, 1u << x.w);
            U_(cb_o, kPart, WC, 246);
            P_op(cb_orun, Dt, WC, 247);
            P_op(cb_lrun, 1, WC, 248);
            P_op(cb_mrun, 1, WC, 249);
            P_op(cb_alpha, 1, WC, 250);
            P_op(cb_M, 1, WC, 251);
        } else {
            W_(cb_M, 1, WC, 398);
            check_M(x, i, WC, 398);
            R_(cb_o, kPart, WC, 26);  // zero_partial WC:25-38
            put(wrp(cb_o), sPart, x.s, i, 1u << x.w);
            U_(cb_o, kPart, WC, 37);
            P_op(cb_M, 1, WC, 400);
        }
        if (qsa_sp) {
            P_op(cb_mask, 2, WC, 403);
        }
        if (x.children > 0) {
            sum_partials_own(x, i, x.children);  // WC:406
        }
        P_op(cb_q, kQT, WC, 408);
    }
}

// ---- role 2: the tail core (WC:414-610 with kQsa, verify, not packed / batched / pipelined)
void norm_stage(uint32_t in, const std::function<void()>& after_wait) {  // CC:223-244 (with row_rsqrt CC:171-219)
    W_(in, Dt, CC, 224);
    after_wait();
    R_(cb_sq, Dt, CC, 172);
    U_(cb_sq, Dt, CC, 184);
    W_(cb_sq, Dt, CC, 186);
    R_(cb_rs, 1, CC, 187);
    U_(cb_rs, 1, CC, 200);
    P_op(cb_sq, Dt, CC, 201);
    W_(cb_rs, 1, CC, 203);
    R_(cb_rs, 1, CC, 204);
    P_op(cb_rs, 1, CC, 217);
    U_(cb_rs, 1, CC, 218);
    W_(cb_rs, 1, CC, 226);
    R_(cb_sq, Dt, CC, 227);
    U_(cb_sq, Dt, CC, 241);
    P_op(cb_rs, 1, CC, 242);
    P_op(in, Dt, CC, 243);
}
void rope_stage(uint32_t a, const std::function<void()>& stamp) {  // CC:247-300 (a == b)
    W_(cb_sq, Dt, CC, 251);
    R_(a, Dt, CC, 252);
    stamp();
    U_(a, Dt, CC, 295);
    P_op(cb_sq, Dt, CC, 299);
}
void norm_rope4(uint32_t in, uint32_t w, uint32_t out, const std::function<void()>& after_wait,
                const std::function<void()>& stamp) {  // CC:522-629
    W_(in, kIt, CC, 524);
    after_wait();
    R_(cb_qx, kIt, CC, 525);
    U_(cb_qx, kIt, CC, 537);
    W_(cb_qx, kIt, CC, 538);
    R_(cb_rs, 1, CC, 539);
    U_(cb_rs, 1, CC, 552);
    P_op(cb_qx, kIt, CC, 553);
    W_(cb_rs, 1, CC, 554);
    R_(cb_rs, 1, CC, 555);
    P_op(cb_rs, 1, CC, 568);
    U_(cb_rs, 1, CC, 569);
    W_(cb_rs, 1, CC, 571);
    W_(w, kIt, CC, 572);
    R_(cb_qx, kIt, CC, 573);
    U_(cb_qx, kIt, CC, 587);
    P_op(cb_rs, 1, CC, 588);
    P_op(w, kIt, CC, 589);
    P_op(in, kIt, CC, 590);
    W_(cb_qx, kIt, CC, 592);
    R_(out, kIt, CC, 593);
    stamp();
    U_(out, kIt, CC, 627);
    P_op(cb_qx, kIt, CC, 628);
}
void proj_check(uint32_t cb, uint32_t kind, const Ctx& x, uint32_t l, uint32_t u, const char* f, int ln) {
    EXPECT_STAMP(kChkProj, rdp(cb), kind, x.s, l, u, 0, f, ln, "projection row (layer %u row %u)", l, u);
}
// the indexer's upkeep of row u at position P (CC:635-666): checks the ring and the tile row it read, writes the updated ones
void upkeep(const Ctx& x, uint32_t i) {
    const uint32_t l = i / 2, u = i % 2, P = P_(x.s, u), trow = (P / 4) / 32;
    W_(cb_ring, kIt, CC, 636);
    for (uint32_t q = 4 * (P / 4); q < P; q++) {
        const int st = lw(x.s, u, q);
        EXPECT_STAMP(kChkRing, rdp(cb_ring) + fr(q % 4), sRing, l, q, uint32_t(st), 0, CC, 636, "ring row %u (position %u)", q % 4, q);
    }
    W_(cb_ikraw, kIt, CC, 637);
    proj_check(cb_ikraw, sProjIK, x, l, u, CC, 637);
    R_(cb_ringout, kIt, CC, 481);  // qsa_place CC:480-517 -> ringout, qx
    R_(cb_qx, kIt, CC, 483);
    memcpy(wrp(cb_ringout), rdp(cb_ring), kIt * kTile);
    put(wrp(cb_ringout) + fr(P % 4), sRing, l, P, x.s);
    U_(cb_ringout, kIt, CC, 513);
    U_(cb_qx, kIt, CC, 515);
    P_op(cb_ring, kIt, CC, 639);
    P_op(cb_ikraw, kIt, CC, 640);
    W_(cb_qx, kIt, CC, 642);
    R_(cb_qy, kIt, CC, 643);
    U_(cb_qy, kIt, CC, 656);
    P_op(cb_qx, kIt, CC, 657);
    norm_rope4(cb_qy, cb_ikw, cb_qy, [] {}, [] {});  // CC:659
    W_(cb_qy, kIt, CC, 661);
    W_(cb_comp, kIt, CC, 662);
    for (uint32_t e = 0; e < 32; e++) {
        const uint32_t b = 32 * trow + e;
        if (4 * b >= P) {
            break;
        }
        const auto w = lwb(x.s, u, b);
        EXPECT_STAMP(kChkComp, rdp(cb_comp) + fr(e), sComp, l, b, uint32_t(w.first), uint32_t(w.second), CC, 662,
                     "compressed row of block %u at the upkeep of %u", b, P);
    }
    R_(cb_compout, kIt, CC, 481);  // qsa_place -> compout, qx
    R_(cb_qx, kIt, CC, 483);
    memcpy(wrp(cb_compout), rdp(cb_comp), kIt * kTile);
    put(wrp(cb_compout) + fr((P / 4) % 32), sComp, l, P / 4, P, x.s);
    memcpy(wrp(cb_qx), wrp(cb_compout), kIt * kTile);
    U_(cb_compout, kIt, CC, 513);
    U_(cb_qx, kIt, CC, 515);
    P_op(cb_comp, kIt, CC, 664);
    P_op(cb_qy, kIt, CC, 665);
}
void replay_tail(const Ctx& x) {
    W_(cb_one, 1, WC, 277);
    W_(cb_ntiles, 1, WC, 278);
    const uint32_t qsa_rows = word(cb_ntiles, 0, kQsaRowsWord);
    const bool qsa_sp = qsa_sparse(word(cb_ntiles, 0, kQsaCompleteWord));
    const uint32_t qsa_prev = word(cb_ntiles, 0, kQsaPrevWord);
    const uint32_t qsa_r0 = word(cb_ntiles, 0, kQsaRow0Word);
    W_(cb_mean, 1, WC, 416);
    W_(cb_rope, kRopeTail, WC, 420);
    if (!qsa_sp) {
        W_(cb_mask, kRows, WC, 452);
    }
    W_(cb_rowsel, 2 * kRows + 4 * kRows, WC, 454);
    W_(cb_qsc, 4, WC, 456);
    for (uint32_t i = 0; i < layers * kUsers; i++) {
        t_r->st->iter = int(i);
        const uint32_t l = i / kUsers, u = i % kUsers, P = P_(x.s, u), r_ = P % 32, t0 = P / 32;
        // qsa_tilize(1, cb_tail8, cb_tail8v, Dt) WC:553 -> CC:443-460: the tail tile's rows below the position
        R_(cb_tail8, Dt, CC, 444);
        R_(cb_tail8v, Dt, CC, 445);
        for (uint32_t cb : {cb_krm, cb_vrm}) {
            W_(cb, Dt, CC, 452);
            for (uint32_t r = 0; r < 32; r++) {
                const uint8_t* row = rdp(cb) + r * kQsaHalf;
                if (r < r_) {
                    const uint32_t q = 32 * t0 + r;
                    const int st = lw(x.s, u, q);
                    EXPECT_STAMP(kChkKvRows, row, cb == cb_krm ? sK : sV, l, q, uint32_t(st), 0, CC, 452,
                                 "tail row %u (position %u, layer %u row %u)", r, q, l, u);
                } else if (*reinterpret_cast<const volatile uint32_t*>(row) != 0) {
                    fail(CC, 452, "tail staging row %u (>= %u) not zero: %s", r, r_, show(row).c_str());
                }
            }
            P_op(cb, Dt, CC, 454);
        }
        U_(cb_tail8, Dt, CC, 458);
        U_(cb_tail8v, Dt, CC, 459);
        W_(cb_kw, Dt, WC, 555);
        norm_stage(cb_kraw, [&] { proj_check(cb_kraw, sProjK, x, l, u, CC, 224); });  // norm_rope WC:556 -> CC:381-387
        rope_stage(cb_knew, [] {});
        P_op(cb_kw, Dt, WC, 557);
        // update_tail(2u) WC:558 -> CC:396-437
        W_(cb_tail8, Dt, CC, 397);
        W_(cb_tail8v, Dt, CC, 398);
        W_(cb_knew, Dt, CC, 399);
        W_(cb_vraw, Dt, CC, 400);
        proj_check(cb_vraw, sProjV, x, l, u, CC, 400);
        R_(cb_tailk, Dt, CC, 401);
        R_(cb_tailv, Dt, CC, 402);
        U_(cb_tailk, Dt, CC, 431);
        U_(cb_tailv, Dt, CC, 432);
        P_op(cb_tail8, Dt, CC, 433);
        P_op(cb_tail8v, Dt, CC, 434);
        P_op(cb_knew, Dt, CC, 435);
        P_op(cb_vraw, Dt, CC, 436);
        if (qsa_sp) {
            upkeep(x, i);  // WC:559-562
        }
        W_(cb_q, kQT, WC, 564);
        check_q(x, i, WC, 564);
        if (qsa_sp) {
            W_(cb_qx, kIt, WC, 567);
            const bool prev = (qsa_prev >> u) & 1;
            if (qsa_rows > 0 && !prev) {
                score_row(x, i, cb_qx, (P / 4) / 32);  // WC:569-570
            }
            P_op(cb_qx, kIt, WC, 572);
            if (prev) {
                W_(cb_comp, kIt, WC, 574);
                score_row(x, i, cb_comp, qsa_r0);  // WC:575 (row 0's tile row)
                P_op(cb_comp, kIt, WC, 576);
            }
        }
        if (qsa_sp) {
            W_(cb_mask, 1, WC, 584);
            // the model's tail mask (attn_worker_reader.cpp:600-613): the listed blocks in the tail tile, the open rows
            const std::vector<uint32_t>& list = model_list(x.s, l, u);
            const uint32_t tail0 = 32 * t0, complete = (P + 1) / 4;
            uint32_t bits = 0;
            for (uint32_t k = uint32_t(list.size()); k-- > 0 && 4 * list[k] >= tail0;) {
                bits |= 0xFu << (4 * list[k] - tail0);
            }
            for (uint32_t q = 4 * complete; q <= P; q++) {
                bits |= 1u << (q - tail0);
            }
            const volatile uint16_t* mk = reinterpret_cast<const volatile uint16_t*>(rdp(cb_mask));
            for (uint32_t c = 0; c < 32; c++) {
                const uint16_t want = (bits >> c) & 1 ? 0 : 0xff80;
                if (mk[c < 16 ? c : 256 + c - 16] != want) {
                    fail(WC, 584, "tail mask column %u (layer %u row %u): 0x%04x, want 0x%04x", c, l, u, mk[c < 16 ? c : 256 + c - 16],
                         want);
                }
            }
            count(kChkMasks);
        }
        W_(cb_tailk, Dt, WC, 586);
        W_(cb_tailv, Dt, WC, 587);
        R_(cb_s, 1, CC, 45);  // scores WC:588 (kSBlk 1)
        U_(cb_s, 1, CC, 64);
        if (qsa_sp) {
            P_op(cb_mask, 1, WC, 590);
        }
        W_(cb_s, 1, CC, 69);  // row_max WC:592 -> CC:68-84
        R_(cb_m, 1, CC, 70);
        write_m(x, i);
        U_(cb_m, 1, CC, 83);
        W_(cb_M, 1, CC, 88);  // probs_and_partial WC:593 -> CC:87-135
        check_M(x, i, CC, 88);
        R_(cb_p, 1, CC, 89);
        U_(cb_p, 1, CC, 103);
        P_op(cb_s, 1, CC, 104);
        P_op(cb_M, 1, CC, 105);
        W_(cb_p, 1, CC, 107);
        R_(cb_o, kPart, CC, 108);
        put(wrp(cb_o), sPart, x.s, i, 1u << x.w);
        U_(cb_o, kPart, CC, 133);
        P_op(cb_p, 1, CC, 134);
        if (x.children > 0) {
            sum_partials_own(x, i, x.children);  // WC:594-596
        }
        P_op(cb_q, kQT, WC, 597);
        R_(cb_flush, Dt, CC, 791);  // pack_tail_bf8 WC:598 -> CC:789-811: the new row's K / V (the writer takes row P % 32)
        R_(cb_flushv, Dt, CC, 792);
        put(wrp(cb_flush) + fr(r_), sK, l, P, x.s);
        put(wrp(cb_flushv) + fr(r_), sV, l, P, x.s);
        U_(cb_flush, Dt, CC, 807);
        U_(cb_flushv, Dt, CC, 808);
        P_op(cb_tailk, Dt, CC, 809);
        P_op(cb_tailv, Dt, CC, 810);
        if (!qsa_sp) {
            upkeep(x, i);  // WC:600
            W_(cb_qx, kIt, WC, 601);
            P_op(cb_qx, kIt, WC, 602);
        }
    }
}

// ---- the leader (LC:164-278, the plain path: not staged / batched, ahead 1)
void replay_leader(const Ctx& x) {
    W_(cb_mean, 1, LC, 168);
    W_(cb_rope, kRopeLead, LC, 172);
    W_(cb_qsc, 4, LC, 175);
    const bool qsa_sp = word(cb_qsc, kQscFlag, 0) != 0;  // LC:176
    for (uint32_t l = 0; l < layers; l++) {
        W_(cb_qw, Dt, LC, 190);
        auto prep = [&](uint32_t k) {  // LC:191-221
            const uint32_t i = l * kUsers + k;
            norm_stage(cb_qraw, [&] { proj_check(cb_qraw, sProjQ, x, l, k, CC, 224); });  // norm_rope LC:199
            rope_stage(cb_q_mc, [&] { put(wrp(cb_q_mc), sQ, x.s, i, 0); });
            if (qsa_sp) {
                norm_rope4(cb_iqraw, cb_iqw, cb_q_mc, [&] { proj_check(cb_iqraw, sProjIQ, x, l, k, CC, 524); },
                           [&] { put(wrp(cb_q_mc), sQp, x.s, i, 0); });  // LC:204
            } else {
                R_(cb_q_mc, kIt, LC, 206);
                put(wrp(cb_q_mc), sQp, x.s, i, 0);
                U_(cb_q_mc, kIt, LC, 207);
            }
            W_(cb_gate, Dt, LC, 25);  // gate_sigmoid LC:24-42
            proj_check(cb_gate, sProjG, x, l, k, LC, 25);
            R_(cb_gs, Dt, LC, 26);
            U_(cb_gs, Dt, LC, 40);
            P_op(cb_gate, Dt, LC, 41);
            if (k + 1 == kUsers) {
                P_op(cb_qw, Dt, LC, 219);
            }
        };
        prep(0);  // LC:262
        for (uint32_t k = 0; k < kUsers; k++) {
            const uint32_t i = l * kUsers + k;
            t_r->st->iter = int(i);
            if (k + 1 < kUsers) {
                prep(k + 1);  // LC:266
            }
            W_(cb_parts, fanin * kPart, CC, 144);  // sum_partials<false>(children) LC:268
            const uint32_t all = check_parts(x, i, x.children, CC, 144);
            if (all != (workers == 32 ? ~0u : (1u << workers) - 1)) {
                fail(CC, 144, "the leader's partials of iteration %u cover workers 0x%x", i, all);
            }
            R_(cb_osum, kPart, CC, 145);
            put(wrp(cb_osum), sPart, x.s, i, all);
            U_(cb_osum, kPart, CC, 163);
            P_op(cb_parts, fanin * kPart, CC, 164);
            W_(cb_osum, kPart, LC, 46);  // normalize_gate LC:45-137
            R_(cb_rl, 1, LC, 47);
            U_(cb_rl, 1, LC, 59);
            W_(cb_rl, 1, LC, 61);
            W_(cb_gs, Dt, LC, 81);
            R_(cb_out, Dt, LC, 119);
            put(wrp(cb_out), sOut, x.s, l, k);
            U_(cb_out, Dt, LC, 133);
            P_op(cb_osum, kPart, LC, 134);
            P_op(cb_rl, 1, LC, 135);
            P_op(cb_gs, Dt, LC, 136);
        }
    }
}

// ------------------------------------------------------------------------------------------------ a core's launch (child)
using KernelMain = void (*)();
KernelMain g_main[4] = {nullptr, nullptr, nullptr, nullptr};

void init_risc(Risc& r, int which, const KCfg* kc) {
    const CoreCfg& cc = C.cores[g_me];
    r.core = g_me;
    r.which = which;
    r.kc = kc;
    r.noc = kc ? kc->noc : 0;
    r.xs[0] = r.xs[1] = uint8_t(cc.vx);
    r.ys[0] = r.ys[1] = uint8_t(cc.vy);
    r.st = &g_ctrl->core[g_me].th[which];
    r.st->state = ST_RUN;
    r.st->file = "start";
    r.st->line = 0;
    r.rng.seed(mix(O.seed * 1000003 + g_step * 7919 + g_me * 31 + which));
    for (uint32_t i = 0; i < 64; i++) {
        LocalCBInterface& c = r.cb[i];
        memset(&c, 0, sizeof c);
        const CbCfg& g = cc.cb[i];
        if (g.total == 0) {
            continue;
        }
        c.fifo_size = g.total;
        c.fifo_limit = g.addr + g.total;
        c.fifo_page_size = g.page;
        c.fifo_num_pages = g.total / g.page;
        c.fifo_rd_ptr = g.addr;
        c.fifo_wr_ptr = g.addr;
    }
}
void run_core() {
    const CoreCfg& cc = C.cores[g_me];
    void* want = reinterpret_cast<void*>(uintptr_t(walk::kL1Low));
    void* got = mmap(want, walk::kL1Top - walk::kL1Low, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED_NOREPLACE,
                     *reinterpret_cast<int*>(g_base + g_total - 64), off_t(blk_of(cc.lx, cc.ly)) * kL1Block + walk::kL1Low);
    if (got != want) {
        fail("attn_walk.cpp", __LINE__, "mmap of the core's L1 at its device addresses: %s", strerror(errno));
    }
    const int rk = cc.role == kRoleLeader ? kLR : kWR, wk = cc.role == kRoleLeader ? kLW : kWW;
    init_risc(g_risc[0], 0, &cc.k[rk]);
    init_risc(g_risc[1], 1, &cc.k[wk]);
    init_risc(g_risc[2], 2, &cc.k[kC]);
    Ctx x;
    x.s = g_step;
    x.p = O.pos[g_step - 1];
    x.w = cc.role == kRoleLeader ? 0 : cc.k[kWW].args[1];
    x.chunk = cc.role == kRoleLeader ? 0 : cc.k[kWR].args[1];
    x.children = cc.role == kRoleLeader ? cc.k[kC].args[0] : cc.k[kC].args[1];
    std::thread eng(engine);
    auto dm = [&](int which, KernelMain fn) {
        return std::thread([which, fn] {
            t_r = &g_risc[which];
            fn();
            for (uint8_t n = 0; n < 2; n++) {
                land_now(*t_r, n, 3, -1);  // (what the kernel left in flight lands)
            }
            t_r->st->state = ST_DONE;
        });
    };
    std::thread tr = dm(0, g_main[rk]);
    std::thread tw = dm(1, g_main[wk]);
    std::thread tc([&] {
        t_r = &g_risc[2];
        if (cc.role == kRoleChunk) {
            replay_chunk(x);
        } else if (cc.role == kRoleTail) {
            replay_tail(x);
        } else {
            replay_leader(x);
        }
        t_r->st->state = ST_DONE;
    });
    tr.join();
    tw.join();
    tc.join();
    g_engine_stop.store(true);
    eng.join();
    _exit(0);
}

// ------------------------------------------------------------------------------------------------ the parent: cache, streamers, monitor
const CoreCfg* core_at(Role role) {
    for (auto& c : C.cores) {
        if (c.role == role) {
            return &c;
        }
    }
    return nullptr;
}
uint8_t* dram_page(uint32_t base, uint32_t page_size, uint32_t id) {  // InterleavedAddrGen (dataflow_api_addrgen.h:281-303)
    const uint32_t aligned = (page_size + walk::kDramAlign - 1) & ~(walk::kDramAlign - 1);
    const uint32_t addr = base + (id / walk::kDramBanks) * aligned;
    return dram_view(id % walk::kDramBanks) + (addr - C.dram_lo);
}
struct Layout {
    uint32_t kv, copy_stride, ring, comp, T, tok, rope_off;
    uint32_t lead_rows, tail_rows;
    const CoreCfg *lead, *tail;
    std::vector<std::pair<int, int>> streamers;  // logical
    uint32_t o_in;
} Lz;
void layout() {
    Lz.lead = core_at(kRoleLeader);
    Lz.tail = core_at(kRoleTail);
    const auto& ta = Lz.tail->k[kWR].args;  // attn_worker_reader.cpp:12-26: 2 kv, 4 copy stride, 7 tok, 8 rope off, 9 rows, 11 ring,
    Lz.kv = ta[2];                           // 12 comp, 13 T
    Lz.copy_stride = ta[4];
    Lz.tok = ta[7];
    Lz.rope_off = ta[8];
    Lz.tail_rows = ta[9];
    Lz.ring = ta[11];
    Lz.comp = ta[12];
    Lz.T = ta[13];
    const auto& la = Lz.lead->k[kLR].args;
    Lz.lead_rows = la[0];
    const auto& lw = Lz.lead->k[kLW].args;  // attn_leader_writer.cpp: 8 o_in, 9.. the streamers
    Lz.o_in = lw[8];
    for (uint32_t s = 0; s < num_streamers; s++) {
        auto it = C.v2l.find({int(lw[9 + 2 * s]), int(lw[10 + 2 * s])});
        if (it == C.v2l.end()) {
            fprintf(stderr, "streamer %u: unknown core\n", s);
            exit(2);
        }
        Lz.streamers.push_back(it->second);
    }
}
uint8_t* qsa_tile(uint32_t base, uint32_t page) { return dram_page(base, kTile, page); }
void init_cache() {
    const uint32_t p1 = O.pos[0];
    for (uint32_t c = 0; c < copies; c++) {
        for (uint32_t q = 0; q < p1; q++) {
            uint8_t* row = dram_page(Lz.kv, kQsaRow, c * Lz.copy_stride + q);
            put(row, sV, c, q, 0);
            put(row + kQsaHalf, sK, c, q, 0);
        }
        for (uint32_t q = p1 >= 4 ? p1 - 4 : 0; q < p1; q++) {
            put(qsa_tile(Lz.ring, c * kIt) + fr(q % 4), sRing, c, q, 0);
        }
        for (uint32_t b = 0; 4 * b < p1; b++) {
            put(qsa_tile(Lz.comp, (c * Lz.T + b / 32) * kIt) + fr(b % 32), sComp, c, b, std::min(4 * b + 3, p1 - 1), 0);
        }
    }
}
uint32_t sem_addr(uint32_t id) { return walk::kSemBase + 16 * id; }
volatile uint32_t* sem_at(int lx, int ly, uint32_t id) {
    return reinterpret_cast<volatile uint32_t*>(l1_view(blk_of(lx, ly)) + sem_addr(id));
}
void env_fail(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char msg[1024];
    vsnprintf(msg, sizeof msg, fmt, ap);
    snprintf(g_ctrl->err + strlen(g_ctrl->err), sizeof g_ctrl->err - strlen(g_ctrl->err), "error [launch %d streamers] %s\n", g_step,
             msg);
    g_ctrl->nerr++;
    g_ctrl->abort.store(1);
}
void streamers(int s) {
    std::mt19937_64 rng(mix(O.seed * 77 + s));
    auto wait_heads = [&](uint32_t n) -> bool {
        for (auto& st : Lz.streamers) {
            volatile uint32_t* h = sem_at(st.first, st.second, sem_heads);
            while (*h < n) {
                if (g_ctrl->abort.load()) {
                    return false;
                }
                usleep(20);
            }
        }
        return true;
    };
    auto check_out = [&](uint32_t l) {
        for (auto& st : Lz.streamers) {
            for (uint32_t u = 0; u < batch; u++) {
                const uint8_t* p = l1_view(blk_of(st.first, st.second)) + Lz.o_in + u * kFaceRow;
                if (!is(p, sOut, s, l, u)) {
                    env_fail("streamer (%d, %d): layer %u row %u output %s", st.first, st.second, l, u, show(p).c_str());
                    return;
                }
                count(kChkOut);
            }
        }
    };
    constexpr uint32_t gate0 = heads * Dt, k0 = 2 * heads * Dt, v0 = k0 + Dt;
    const std::pair<uint32_t, uint32_t> secs[] = {{0, sProjQ}, {gate0, sProjG}, {k0, sProjK}, {v0, sProjV}, {v0 + Dt, sProjIQ},
                                                  {v0 + Dt + kIqT, sProjIK}};
    for (uint32_t l = 0; l < layers; l++) {
        if (l > 0) {
            if (!wait_heads(l)) {
                return;
            }
            check_out(l - 1);
        }
        usleep(rng() % 200);
        for (const CoreCfg* c : {Lz.lead, Lz.tail}) {
            const uint32_t rows = c == Lz.lead ? Lz.lead_rows : Lz.tail_rows;
            for (auto& sec : secs) {
                for (uint32_t u = 0; u < batch; u++) {
                    put(l1_view(blk_of(c->lx, c->ly)) + rows + sec.first * kRowTile + u * kFaceRow, sec.second, s, l, u);
                }
            }
        }
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        for (const CoreCfg* c : {Lz.lead, Lz.tail}) {
            __atomic_fetch_add(const_cast<uint32_t*>(sem_at(c->lx, c->ly, sem_rows)), num_streamers, __ATOMIC_SEQ_CST);
        }
        progress();
    }
    if (wait_heads(layers)) {
        check_out(layers - 1);
    }
}
std::string where(const ThreadStat& t) {
    char b[512];
    const char* f = t.file ? t.file : "?";
    const char* sl = strrchr(f, '/');
    snprintf(b, sizeof b, "%s at %s:%d (%u %u %u)", kStName[t.state <= ST_DONE ? t.state : 0], sl ? sl + 1 : f, t.line, t.a, t.b, t.c);
    return b;
}
void dump_threads() {
    const char* ops[] = {"?", "reserve", "push", "wait", "pop", "sem-wait", "sem-inc"};
    for (size_t i = 0; i < C.cores.size(); i++) {
        const CoreCtrl& cc = g_ctrl->core[i];
        for (int k = 0; k < 3; k++) {
            const ThreadStat& t = cc.th[k];
            if (t.state == ST_DONE) {
                continue;
            }
            fprintf(stdout, "  core %d,%d %s%s: %s\n", C.cores[i].lx, C.cores[i].ly, k == 0 ? "reader" : k == 1 ? "writer" : "compute",
                    k == 2 ? (" iteration " + std::to_string(t.iter)).c_str() : "", where(t).c_str());
            if (O.verbose || (C.cores[i].role != kRoleChunk) || i == 0) {
                std::string h;
                for (uint32_t j = t.nh > 8 ? t.nh - 8 : 0; j < t.nh; j++) {
                    const Hist& e = t.hist[j % 16];
                    const char* sl = e.file ? strrchr(e.file, '/') : nullptr;
                    h += std::string(" ") + ops[e.op <= 6 ? e.op : 0] + "(" + std::to_string(e.a) + "," + std::to_string(e.b) + ")@" +
                         (sl ? sl + 1 : e.file ? e.file : "?") + ":" + std::to_string(e.line);
                }
                fprintf(stdout, "     last:%s\n", h.c_str());
            }
        }
        if (O.verbose || C.cores[i].role != kRoleChunk || i == 0) {
            std::string cbs;
            for (int b = 0; b < 64; b++) {
                if (C.cores[i].cb[b].total && cc.received[b]) {
                    cbs += " " + std::to_string(b) + ":" + std::to_string(cc.received[b]) + "/" + std::to_string(cc.acked[b]);
                }
            }
            fprintf(stdout, "     cbs pushed/popped:%s\n", cbs.c_str());
        }
    }
}
// the pages a launch leaves in a CB by design: the resident ones (pushed once, waited for, never popped)
uint32_t resident(const CoreCfg& c, uint32_t cb, bool sparse) {
    if (c.role == kRoleLeader) {
        return cb == cb_mean ? 1 : cb == cb_rope ? kRopeLead : cb == cb_qsc ? 4 : 0;
    }
    if (cb == cb_one || cb == cb_ntiles) {
        return 1;
    }
    if (cb == cb_qsc) {
        return 4;
    }
    if (c.role == kRoleTail) {
        return cb == cb_mean ? 1 : cb == cb_rope ? kRopeTail : cb == cb_rowsel ? 6 * kRows : (cb == cb_mask && !sparse) ? kRows : 0;
    }
    return 0;
}

void parse_cfg(const char* path) {
    FILE* fp = fopen(path, "r");
    if (!fp) {
        perror(path);
        exit(2);
    }
    char line[65536];
    CoreCfg* cur = nullptr;
    while (fgets(line, sizeof line, fp)) {
        char* save = nullptr;
        char* tok = strtok_r(line, " \n", &save);
        if (!tok) {
            continue;
        }
        auto next = [&]() -> uint32_t {
            char* t = strtok_r(nullptr, " \n", &save);
            if (!t) {
                fprintf(stderr, "walk.cfg: short line\n");
                exit(2);
            }
            return uint32_t(strtoul(t, nullptr, 10));
        };
        const std::string k = tok;
        if (k == "l1") {
            C.l1_base = next();
            C.l1_top = next();
        } else if (k == "dram") {
            C.dram_lo = next();
            C.dram_hi = next();
        } else if (k == "noc") {
            const int x = int(next()), y = int(next()), vx = int(next()), vy = int(next());
            C.l2v[{x, y}] = {vx, vy};
            C.v2l[{vx, vy}] = {x, y};
            C.gx = std::max(C.gx, x + 1);
            C.gy = std::max(C.gy, y + 1);
        } else if (k == "core") {
            C.cores.emplace_back();
            cur = &C.cores.back();
            cur->lx = int(next());
            cur->ly = int(next());
            const char* r = strtok_r(nullptr, " \n", &save);
            cur->role = !strcmp(r, "chunk") ? kRoleChunk : !strcmp(r, "tail") ? kRoleTail : kRoleLeader;
            cur->vx = C.l2v[{cur->lx, cur->ly}].first;
            cur->vy = C.l2v[{cur->lx, cur->ly}].second;
        } else if (k == "kernel") {
            const std::string n = strtok_r(nullptr, " \n", &save);
            const int idx = n == "wr" ? kWR : n == "ww" ? kWW : n == "lr" ? kLR : n == "lw" ? kLW : kC;
            KCfg& kc = cur->k[idx];
            kc.on = true;
            kc.noc = uint8_t(next());
            const uint32_t na = next();
            for (uint32_t i = 0; i < na; i++) {
                kc.args.push_back(next());
            }
            strtok_r(nullptr, " \n", &save);  // "common"
            const uint32_t nc = next();
            for (uint32_t i = 0; i < nc; i++) {
                kc.common.push_back(next());
            }
        } else if (k == "cb") {
            const uint32_t idx = next();
            CbCfg& c = cur->cb[idx];
            c.addr = next();
            c.page = next();
            c.total = next();
        } else if (k == "sem") {
            const uint32_t id = next();
            cur->sems.push_back({id, next()});
        }
    }
    fclose(fp);
}

void usage() {
    fprintf(stderr,
            "usage: attn_walk CFG KERNEL_DIR --pos p1,p2,... [--seed N] [--delay-us D] [--hang-s S] [--scores spread|equal] "
            "[--chaos PERMILLE] [--chaos-us US] [-v]\n");
    exit(2);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        usage();
    }
    for (int i = 3; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) {
                usage();
            }
            return argv[++i];
        };
        if (a == "--pos") {
            std::string v = val();
            for (size_t at = 0; at < v.size();) {
                const size_t e = v.find(',', at);
                O.pos.push_back(uint32_t(strtoul(v.substr(at, e - at).c_str(), nullptr, 10)));
                at = e == std::string::npos ? v.size() : e + 1;
            }
        } else if (a == "--seed") {
            O.seed = strtoull(val(), nullptr, 10);
        } else if (a == "--delay-us") {
            O.delay_us = uint32_t(strtoul(val(), nullptr, 10));
        } else if (a == "--hang-s") {
            O.hang_s = atof(val());
        } else if (a == "--scores") {
            const std::string m = val();
            O.score_mode = m == "equal" ? 1 : m == "recent" ? 2 : 0;
        } else if (a == "--stall") {
            const std::string v = val();
            const size_t c1 = v.find(':'), c2 = v.rfind(':');
            if (c1 == std::string::npos || c1 == c2) {
                usage();
            }
            O.stalls.emplace_back(v.substr(0, c1), atoi(v.substr(c1 + 1, c2 - c1 - 1).c_str()),
                                  uint32_t(strtoul(v.substr(c2 + 1).c_str(), nullptr, 10)));
        } else if (a == "--chaos") {
            O.chaos = uint32_t(strtoul(val(), nullptr, 10));
        } else if (a == "--chaos-us") {
            O.chaos_us = uint32_t(strtoul(val(), nullptr, 10));
        } else if (a == "-v") {
            O.verbose = true;
        } else {
            usage();
        }
    }
    if (O.pos.empty()) {
        usage();
    }
    for (size_t s = 1; s < O.pos.size(); s++) {
        if (O.pos[s] != O.pos[s - 1] + 1 && O.pos[s] != O.pos[s - 1] + 2) {
            fprintf(stderr, "--pos: each launch advances by the accepted rows, 1 or 2\n");
            exit(2);
        }
    }
    parse_cfg(argv[1]);
    if (C.cores.size() > size_t(kMaxCores) || workers > 33) {
        fprintf(stderr, "too many cores\n");
        exit(2);
    }
    // the kernels: one shared object each, loaded before the forks (their string literals then sit at one address everywhere)
    const char* names[4] = {"attn_worker_reader.so", "attn_worker_writer.so", "attn_leader_reader.so", "attn_leader_writer.so"};
    for (int k = 0; k < 4; k++) {
        const std::string p = std::string(argv[2]) + "/" + names[k];
        void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            fprintf(stderr, "dlopen %s: %s\n", p.c_str(), dlerror());
            exit(2);
        }
        g_main[k] = reinterpret_cast<KernelMain>(dlsym(h, "_Z11kernel_mainv"));
        if (!g_main[k]) {
            fprintf(stderr, "%s: no kernel_main\n", p.c_str());
            exit(2);
        }
    }
    // shared memory: every core's L1, the DRAM banks, the control block; the memfd's number in the last 64 bytes
    g_blocks = size_t(C.gx) * C.gy;
    g_bank = (size_t(C.dram_hi - C.dram_lo) + 4095) / 4096 * 4096;
    const size_t ctrl_bytes = (sizeof(Ctrl) + 4095) / 4096 * 4096;
    g_total = g_blocks * kL1Block + walk::kDramBanks * g_bank + ctrl_bytes + 4096;
    const int fd = memfd_create("attn_walk", 0);
    if (fd < 0 || ftruncate(fd, off_t(g_total)) != 0) {
        perror("memfd");
        return 2;
    }
    g_base = static_cast<uint8_t*>(mmap(nullptr, g_total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    if (g_base == MAP_FAILED) {
        perror("mmap");
        return 2;
    }
    *reinterpret_cast<int*>(g_base + g_total - 64) = fd;
    g_ctrl = new (g_base + g_blocks * kL1Block + walk::kDramBanks * g_bank) Ctrl();
    layout();
    init_cache();
    printf("attn_walk: %zu cores, %u layers, launches at", C.cores.size(), layers);
    for (uint32_t p : O.pos) {
        printf(" %u", p);
    }
    printf("; seed %llu, NOC landing within %u us, chaos %u / 1000 x %u us\n", (unsigned long long)O.seed, O.delay_us, O.chaos,
           O.chaos_us);
    fflush(stdout);
    int rc = 0;
    std::vector<std::string> noc_warn;
    for (size_t s = 1; s <= O.pos.size() && rc == 0; s++) {
        g_step = int(s);
        const uint32_t p = O.pos[s - 1];
        // the launch's state: semaphores at their initial values (the streamers' sem_heads too), CB counters zero, the token state
        for (auto& c : C.cores) {
            for (auto& sm : c.sems) {
                *sem_at(c.lx, c.ly, sm.first) = sm.second;
            }
        }
        for (auto& st : Lz.streamers) {
            *sem_at(st.first, st.second, sem_heads) = 0;
        }
        for (size_t i = 0; i < C.cores.size(); i++) {
            CoreCtrl& cc = g_ctrl->core[i];
            for (int b = 0; b < 64; b++) {
                cc.received[b] = cc.acked[b] = 0;
            }
            for (auto& t : cc.th) {
                t.state = ST_IDLE;
                t.nh = 0;
                t.iter = -1;
            }
        }
        for (uint32_t w = 0; w < 33; w++) {
            for (uint32_t i = 0; i < 64; i++) {
                for (uint32_t h = 0; h < 8; h++) {
                    g_ctrl->mval[w][i][h] = 0xff80;
                }
            }
        }
        uint32_t* tok = reinterpret_cast<uint32_t*>(dram_view(0) + (Lz.tok - C.dram_lo));
        memset(tok, 0, 64);
        for (uint32_t u = 0; u < batch; u++) {
            tok[1 + u] = p + u;
        }
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        std::vector<pid_t> kids;
        for (size_t i = 0; i < C.cores.size(); i++) {
            const pid_t pid = fork();
            if (pid == 0) {
                g_me = int(i);
                run_core();
            }
            kids.push_back(pid);
        }
        std::thread env(streamers, int(s));
        uint64_t last = g_ctrl->progress.load(), since = now_ns();
        size_t alive = kids.size();
        bool hung = false;
        while (alive > 0) {
            usleep(20000);
            for (auto& pid : kids) {
                if (pid <= 0) {
                    continue;
                }
                int st = 0;
                if (waitpid(pid, &st, WNOHANG) == pid) {
                    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
                        if (!g_ctrl->abort.load()) {
                            env_fail("a core process died (status 0x%x)", st);
                        }
                        rc = 3;
                    }
                    pid = 0;
                    alive--;
                }
            }
            const uint64_t pr = g_ctrl->progress.load();
            if (pr != last) {
                last = pr;
                since = now_ns();
            } else if (!hung && double(now_ns() - since) / 1e9 > O.hang_s) {
                hung = true;
                printf("hang: launch %zu (p %u), no progress for %.1f s; the threads not done:\n", s, p, O.hang_s);
                dump_threads();
                env_fail("hang");
                rc = 3;
            }
            if (g_ctrl->abort.load()) {
                for (auto pid : kids) {
                    if (pid > 0) {
                        kill(pid, SIGKILL);
                    }
                }
            }
        }
        env.join();
        if (g_ctrl->nerr) {
            rc = 3;
            break;
        }
        // every CB drained but the resident ones
        const bool sparse = qsa_sparse((p + batch) / 4);
        for (size_t i = 0; i < C.cores.size(); i++) {
            const CoreCfg& c = C.cores[i];
            for (uint32_t b = 0; b < 64; b++) {
                if (c.cb[b].total == 0) {
                    continue;
                }
                const uint32_t left = uint16_t(g_ctrl->core[i].received[b] - g_ctrl->core[i].acked[b]);
                if (left != resident(c, b, sparse)) {
                    printf("error [launch %zu core %d,%d] CB %u ends with %u pages (pushed %u, popped %u), want %u\n", s, c.lx, c.ly, b,
                           left,
                           g_ctrl->core[i].received[b], g_ctrl->core[i].acked[b], resident(c, b, sparse));
                    rc = 3;
                }
            }
            for (int n = 0; n < 2; n++) {
                for (int k = 0; k < 3; k++) {
                    const uint32_t u = g_ctrl->core[i].noc_use[n][k];
                    if (u & (u - 1)) {
                        char b[160];
                        snprintf(b, sizeof b, "core %d,%d (%s): NOC %d %s by the reader and the writer", c.lx, c.ly,
                                 c.role == kRoleLeader ? "leader" : c.role == kRoleTail ? "tail" : "chunk", n,
                                 k == 0 ? "reads" : k == 1 ? "writes" : "atomics");
                        if (std::find(noc_warn.begin(), noc_warn.end(), b) == noc_warn.end()) {
                            noc_warn.push_back(b);
                        }
                    }
                }
            }
        }
        printf("launch %zu: rows %u, %u (%s) ok\n", s, p, p + 1, sparse ? "sparse" : "dense");
        fflush(stdout);
    }
    if (g_ctrl->nerr) {
        fputs(g_ctrl->err, stdout);
    }
    printf("checks:");
    for (int c = 0; c < kChkN; c++) {
        printf(" %s %llu;", kChkName[c], (unsigned long long)g_ctrl->checks[c].load());
    }
    printf("\n");
    for (auto& w : noc_warn) {
        printf("warning: %s\n", w.c_str());
    }
    std::vector<std::string> seen;
    for (uint32_t i = 0; i < std::min<uint32_t>(32, g_ctrl->nstraddle.load()); i++) {
        const auto& t = g_ctrl->straddles[i];
        const char* sl = strrchr(t.file, '/');
        char b[256];
        snprintf(b, sizeof b, "note: cb_%s_%s(%u, %u) across the CB's end at %s:%d (the kernel wraps its addresses)", t.what,
                 !strcmp(t.what, "reserve") ? "back" : "front", t.cb, t.n, sl ? sl + 1 : t.file, t.line);
        if (std::find(seen.begin(), seen.end(), b) == seen.end()) {
            seen.push_back(b);
            printf("%s\n", b);
        }
    }
    printf(rc == 0 ? "ok\n" : "FAILED\n");
    return rc;
}
