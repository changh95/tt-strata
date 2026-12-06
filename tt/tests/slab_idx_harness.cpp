// SPDX-License-Identifier: Apache-2.0
// tt-strata P1 RP3b step (b): runs the indexer's data-movement kernels on the host (tt/tests/idx_host/ stands in for the dataflow API),
// for tt/tests/test_slab_indexer_kernels.py. One kernel per build (-DIDX_KERNEL_EXPAND or -DIDX_KERNEL_MERGE); each "core" runs on the
// main thread one after another with its own runtime args; DRAM tensors and CBs live in one arena below 2 GB, each buffer ending at a
// PROT_NONE page (a read or write past it faults; AddressSanitizer on).
//   expand: stdin "rows P cores", then rows x 512 uint32 ids; stdout rows x 2080 uint32 (the kernel's output rows), as text.
//   merge:  stdin "rows blocks width chunks cores", then 4 x rows x width uint16 heads, then the column's tiles ((rows + 31) / 32 x 1024
//           uint32); stdout per unit in order: "u r c", the 4 x 1024 head words of CB 0's pages, the 1024 mask words of CB 2's page.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include <vector>

#include "api/dataflow/dataflow_api.h"

#ifdef IDX_KERNEL_EXPAND
void idx_expand_main();
#endif
#ifdef IDX_KERNEL_MERGE
void idx_merge_main();
#endif

namespace {
uint8_t* g_arena = nullptr;
size_t g_used = 0;
constexpr size_t kArena = size_t(256) << 20;

[[noreturn]] void fail(const char* what, uint32_t a = 0, uint32_t b = 0) {
    printf("error %s %u %u\n", what, a, b);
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
    uint32_t buf = 0, page = 0, pages = 0, reserved = 0;
    std::vector<std::vector<uint8_t>> pushed;   // every pushed page's bytes, in order
};
Cb g_cb[32];
std::vector<uint32_t> g_rt;
}  // namespace

void cb_reserve_back(uint32_t cb, uint32_t n) {
    if (cb >= 32 || g_cb[cb].buf == 0) {
        fail("reserve on an unconfigured CB", cb);
    }
    if (n > g_cb[cb].pages) {
        fail("reserve past the CB", cb, n);
    }
    g_cb[cb].reserved = n;
}
void cb_push_back(uint32_t cb, uint32_t n) {
    Cb& c = g_cb[cb];
    if (n > c.reserved) {
        fail("push past the reserve", cb, n);
    }
    for (uint32_t i = 0; i < n; ++i) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(uintptr_t(c.buf + i * c.page));
        c.pushed.emplace_back(p, p + c.page);
    }
    c.reserved = 0;
}
uint32_t get_write_ptr(uint32_t cb) { return g_cb[cb].buf; }
uint32_t host_arg(uint32_t i) {
    if (i >= g_rt.size()) {
        fail("runtime arg out of range", i);
    }
    return g_rt[i];
}
void host_noc_copy(uint64_t src, uint64_t dst, uint32_t bytes) {
    memcpy(reinterpret_cast<void*>(uintptr_t(dst)), reinterpret_cast<const void*>(uintptr_t(src)), bytes);
}

static void configure(uint32_t cb, uint32_t page, uint32_t pages) {
    g_cb[cb].buf = alloc_guarded(size_t(page) * pages);
    g_cb[cb].page = page;
    g_cb[cb].pages = pages;
    g_cb[cb].pushed.clear();
}

// a tensor of `pages` pages at the 64-byte aligned page size, filled from `words` (little-endian 32-bit or 16-bit elements)
static uint32_t tensor(uint32_t pages, uint32_t page_bytes) {
    const uint32_t aligned = (page_bytes + 63) / 64 * 64;
    const uint32_t base = alloc_guarded(size_t(aligned) * pages);
    memset(reinterpret_cast<void*>(uintptr_t(base)), 0xA5, size_t(aligned) * pages);
    return base;
}

int main() {
    g_arena = static_cast<uint8_t*>(mmap(nullptr, kArena, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0));
    if (g_arena == MAP_FAILED) {
        fail("mmap");
    }
#ifdef IDX_KERNEL_EXPAND
    uint32_t rows = 0, P = 0, cores = 0;
    if (scanf("%u %u %u", &rows, &P, &cores) != 3 || rows == 0 || cores == 0) {
        fail("bad header");
    }
    const uint32_t ids = tensor(rows, 512 * 4), out = tensor(rows, 2080 * 4), pos = tensor(1, 64);
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t* row = reinterpret_cast<uint32_t*>(uintptr_t(ids + r * 2048));
        for (uint32_t k = 0; k < 512; ++k) {
            if (scanf("%u", &row[k]) != 1) {
                fail("bad ids", r, k);
            }
        }
    }
    *reinterpret_cast<uint32_t*>(uintptr_t(pos)) = P;
    configure(IDX_SCRATCH_CB, 64 + 2 * 2048 + 2 * 8320, 1);
    // "cores": consecutive row ranges, as tt/slab/indexer.py expand_rows hands them out (the halves of a core included)
    uint32_t start = 0;
    for (uint32_t c = 0; c < cores; ++c) {
        const uint32_t count = rows / cores + (c < rows % cores ? 1 : 0);
        g_rt = {ids, out, pos, start, count};
        idx_expand_main();
        start += count;
    }
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t* row = reinterpret_cast<const uint32_t*>(uintptr_t(out + r * 8320));
        for (uint32_t i = 0; i < 2080; ++i) {
            printf("%u%c", row[i], i + 1 < 2080 ? ' ' : '\n');
        }
    }
#endif
#ifdef IDX_KERNEL_MERGE
    uint32_t rows = 0, blocks = 0, width = 0, chunks = 0, cores = 0;
    if (scanf("%u %u %u %u %u", &rows, &blocks, &width, &chunks, &cores) != 5 || chunks != IDX_CHUNKS || width * 2 != IDX_HEAD_ROW_BYTES) {
        fail("bad header or build", chunks, width);
    }
    uint32_t heads[4];
    for (uint32_t h = 0; h < 4; ++h) {
        heads[h] = tensor(rows, width * 2);
        for (uint32_t r = 0; r < rows; ++r) {
            uint16_t* row = reinterpret_cast<uint16_t*>(uintptr_t(heads[h] + r * ((width * 2 + 63) / 64 * 64)));
            for (uint32_t i = 0; i < width; ++i) {
                unsigned v = 0;
                if (scanf("%u", &v) != 1) {
                    fail("bad head", h, r);
                }
                row[i] = uint16_t(v);
            }
        }
    }
    const uint32_t tiles = (rows + 31) / 32;
    const uint32_t col = tensor(tiles, 4096);
    for (uint32_t t = 0; t < tiles; ++t) {
        uint32_t* tile = reinterpret_cast<uint32_t*>(uintptr_t(col + t * 4096));
        for (uint32_t i = 0; i < 1024; ++i) {
            if (scanf("%u", &tile[i]) != 1) {
                fail("bad column", t, i);
            }
        }
    }
    configure(0, 2048, 8);
    configure(1, 2048, 1);
    configure(2, 2048, 2);
    configure(4, 4096, 1);
    const uint32_t units = rows * chunks;
    uint32_t start = 0;
    for (uint32_t c = 0; c < cores; ++c) {
        const uint32_t count = units / cores + (c < units % cores ? 1 : 0);
        g_rt = {heads[0], heads[1], heads[2], heads[3], col, start, count};
        const size_t in_before = g_cb[0].pushed.size(), mask_before = g_cb[2].pushed.size();
        idx_merge_main();
        if (g_cb[0].pushed.size() - in_before != 4 * size_t(count) || g_cb[2].pushed.size() - mask_before != count) {
            fail("pages pushed", c, count);
        }
        start += count;
    }
    if (g_cb[1].pushed.size() != cores) {
        fail("zero tile pushes", uint32_t(g_cb[1].pushed.size()));
    }
    for (uint32_t u = 0; u < units; ++u) {
        printf("%u %u %u\n", u, u / chunks, u % chunks);
        for (uint32_t h = 0; h < 4; ++h) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(g_cb[0].pushed[4 * u + h].data());
            for (uint32_t i = 0; i < 1024; ++i) {
                printf("%u%c", p[i], i + 1 < 1024 ? ' ' : '\n');
            }
        }
        const uint16_t* m = reinterpret_cast<const uint16_t*>(g_cb[2].pushed[u].data());
        for (uint32_t i = 0; i < 1024; ++i) {
            printf("%u%c", m[i], i + 1 < 1024 ? ' ' : '\n');
        }
    }
#endif
    return 0;
}
