// pin_probe.c: raw KMD pin experiments for Stage D1 (docs/phases.md, ADR-006). No UMD, no tt-metal, no firmware contact:
// it opens one node of /dev/tenstorrent (PIN_PROBE_NODE=N, or the only node when there is one) and calls PIN_PAGES / UNPIN_PAGES on
// anonymous memory. No lease (ADR-017): run it directly, one device process at a time.
//
//   pin_probe ro                  one 4 MiB pin with PIN_PAGES_READ_ONLY (expect -EOPNOTSUPP on an identity IOMMU domain)
//   pin_probe plain4k             one 4 MiB plain pin on 4 KiB pages (MADV_NOHUGEPAGE): the contrast case
//   pin_probe ladder MIB...       plain pins on THP memory, one size after the other; stops at the first failure
//   pin_probe chunks TOTAL CHUNK  plain pins of CHUNK MiB each over a TOTAL MiB THP region; prints the physical address of each
//                                 chunk and how many chunks follow each other (the longest physically contiguous run)
//
// Every result is one JSON line on stdout. Facts it tested on the Galaxy (tt-kmd 2.10.0, identity IOMMU domain): the driver accepts a pin
// only if all pages are physically contiguous (memory.c:735-742) and rejects the read-only flag (memory.c:576-580). On a translating
// domain (T2: DMA-FQ) neither condition is expected to apply; Stage E measures it. Build with -I/usr/src/tenstorrent-<installed version>.
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "ioctl.h"  // -I/usr/src/tenstorrent-<installed KMD version>

#define MIB (1024ULL * 1024ULL)
#define ALIGN_2M (2 * MIB)

struct pin_req {  // tenstorrent_pin_pages with the extended out struct (ioctl.h:178-181, 186-189)
    struct tenstorrent_pin_pages_in in;
    struct tenstorrent_pin_pages_out_extended out;
};

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

// PIN_PROBE_NODE=N names the node; without it there must be exactly one node (refuse otherwise: never guess a chip).
static int open_only_node(char *name, size_t cap) {
    const char *want = getenv("PIN_PROBE_NODE");
    if (want && *want) {
        snprintf(name, cap, "/dev/tenstorrent/%s", want);
        int fd = open(name, O_RDWR | O_CLOEXEC);
        if (fd < 0) fprintf(stderr, "pin_probe: open %s: %s\n", name, strerror(errno));
        return fd;
    }
    DIR *d = opendir("/dev/tenstorrent");
    if (!d) {
        fprintf(stderr, "pin_probe: cannot open /dev/tenstorrent: %s\n", strerror(errno));
        return -1;
    }
    int n = 0;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        snprintf(name, cap, "/dev/tenstorrent/%s", e->d_name);
        n++;
    }
    closedir(d);
    if (n != 1) {
        fprintf(stderr, "pin_probe: %d nodes in /dev/tenstorrent and no PIN_PROBE_NODE: refusing\n", n);
        return -1;
    }
    int fd = open(name, O_RDWR | O_CLOEXEC);
    if (fd < 0) fprintf(stderr, "pin_probe: open %s: %s\n", name, strerror(errno));
    return fd;
}

// 2 MiB aligned anonymous region of `size` bytes; thp=1: MADV_HUGEPAGE, thp=0: MADV_NOHUGEPAGE. Touched so the pages exist.
static void *make_region(uint64_t size, int thp, void **raw, uint64_t *raw_size) {
    *raw_size = size + ALIGN_2M;
    *raw = mmap(NULL, *raw_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (*raw == MAP_FAILED) return NULL;
    uintptr_t a = ((uintptr_t)*raw + ALIGN_2M - 1) & ~(uintptr_t)(ALIGN_2M - 1);
    madvise((void *)a, size, thp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    memset((void *)a, 0x5a, size);
    return (void *)a;
}

// AnonHugePages (kB) of the mapping that contains addr, from /proc/self/smaps; -1 when not found.
static long thp_kb(void *addr) {
    FILE *f = fopen("/proc/self/smaps", "r");
    if (!f) return -1;
    char line[512];
    int inside = 0;
    long kb = -1;
    uintptr_t want = (uintptr_t)addr;
    while (fgets(line, sizeof line, f)) {
        unsigned long lo, hi;
        if (sscanf(line, "%lx-%lx ", &lo, &hi) == 2) {
            inside = want >= lo && want < hi;
        } else if (inside && strncmp(line, "AnonHugePages:", 14) == 0) {
            kb = atol(line + 14);
            break;
        }
    }
    fclose(f);
    return kb;
}

static int do_pin(int fd, void *va, uint64_t size, uint32_t flags, uint64_t *phys, double *ms) {
    struct pin_req r;
    memset(&r, 0, sizeof r);
    r.in.output_size_bytes = sizeof r.out;
    r.in.flags = flags;
    r.in.virtual_address = (uint64_t)(uintptr_t)va;
    r.in.size = size;
    double t0 = now_ms();
    int rc = ioctl(fd, TENSTORRENT_IOCTL_PIN_PAGES, &r);
    *ms = now_ms() - t0;
    int err = errno;
    *phys = rc == 0 ? r.out.physical_address : 0;
    return rc == 0 ? 0 : err;
}

static int do_unpin(int fd, void *va, uint64_t size) {
    struct tenstorrent_unpin_pages u;
    memset(&u, 0, sizeof u);
    u.in.virtual_address = (uint64_t)(uintptr_t)va;
    u.in.size = size;
    return ioctl(fd, TENSTORRENT_IOCTL_UNPIN_PAGES, &u) == 0 ? 0 : errno;
}

static void emit_pin(const char *step, uint64_t mib, uint32_t flags, int err, uint64_t phys, double ms, long kb, uint64_t region_mib) {
    printf("{\"step\":\"%s\",\"mib\":%" PRIu64 ",\"flags\":%u,\"errno\":%d,\"error\":\"%s\",\"phys\":\"0x%" PRIx64
           "\",\"pin_ms\":%.3f,\"thp_mib\":%.1f,\"region_mib\":%" PRIu64 "}\n",
           step, mib, flags, err, err ? strerror(err) : "", phys, ms, kb < 0 ? -1.0 : kb / 1024.0, region_mib);
    fflush(stdout);
}

// Returns 0 when the step ran as the experiment intends (pin ok, or the expected refusal), 1 when it failed.
static int one_pin(int fd, const char *step, uint64_t mib, uint32_t flags, int thp, int expect_errno) {
    void *raw;
    uint64_t raw_size;
    void *va = make_region(mib * MIB, thp, &raw, &raw_size);
    if (!va) {
        fprintf(stderr, "pin_probe: mmap %" PRIu64 " MiB failed: %s\n", mib, strerror(errno));
        return 1;
    }
    long kb = thp_kb(va);
    uint64_t phys;
    double ms;
    int err = do_pin(fd, va, mib * MIB, flags, &phys, &ms);
    emit_pin(step, mib, flags, err, phys, ms, kb, mib);
    int bad = err != 0 && err != expect_errno;
    if (err == 0) {
        int u = do_unpin(fd, va, mib * MIB);
        if (u) {
            fprintf(stderr, "pin_probe: unpin failed: %s\n", strerror(u));
            bad = 1;
        }
    }
    munmap(raw, raw_size);
    return bad;
}

static int chunks(int fd, uint64_t total_mib, uint64_t chunk_mib) {
    if (chunk_mib == 0 || total_mib % chunk_mib != 0 || chunk_mib * MIB % ALIGN_2M != 0) {
        fprintf(stderr, "pin_probe: TOTAL must be a multiple of CHUNK and CHUNK a multiple of 2 MiB\n");
        return 2;
    }
    void *raw;
    uint64_t raw_size;
    uint8_t *base = make_region(total_mib * MIB, 1, &raw, &raw_size);
    if (!base) return 1;
    long kb = thp_kb(base);
    uint64_t n = total_mib / chunk_mib, pinned = 0, longest = 1, run = 1;
    uint64_t *phys = calloc(n, sizeof *phys);
    int rc = 0;
    for (uint64_t i = 0; i < n; i++) {
        double ms;
        int err = do_pin(fd, base + i * chunk_mib * MIB, chunk_mib * MIB, 0, &phys[i], &ms);
        if (err) {
            emit_pin("chunk", chunk_mib, 0, err, 0, ms, kb, total_mib);
            rc = 1;
            break;
        }
        pinned++;
        if (i > 0) {
            run = phys[i] == phys[i - 1] + chunk_mib * MIB ? run + 1 : 1;
            if (run > longest) longest = run;
        }
    }
    for (uint64_t i = 0; i < pinned; i++) {
        if (do_unpin(fd, base + i * chunk_mib * MIB, chunk_mib * MIB)) rc = 1;
    }
    printf("{\"step\":\"chunks\",\"total_mib\":%" PRIu64 ",\"chunk_mib\":%" PRIu64 ",\"pinned_chunks\":%" PRIu64
           ",\"longest_contiguous_run_mib\":%" PRIu64 ",\"thp_mib\":%.1f,\"first_phys\":\"0x%" PRIx64 "\",\"phys\":[",
           total_mib, chunk_mib, pinned, longest * chunk_mib, kb < 0 ? -1.0 : kb / 1024.0, pinned ? phys[0] : 0);
    for (uint64_t i = 0; i < pinned; i++) printf("%s\"0x%" PRIx64 "\"", i ? "," : "", phys[i]);
    printf("]}\n");
    fflush(stdout);
    free(phys);
    munmap(raw, raw_size);
    return rc;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: pin_probe ro | plain4k | ladder MIB... | chunks TOTAL_MIB CHUNK_MIB\n");
        return 2;
    }
    char node[512];
    int fd = open_only_node(node, sizeof node);
    if (fd < 0) return 3;
    printf("{\"step\":\"open\",\"node\":\"%s\"}\n", node);
    fflush(stdout);
    int rc = 0;
    if (!strcmp(argv[1], "ro")) {
        rc = one_pin(fd, "ro_probe", 4, TENSTORRENT_PIN_PAGES_READ_ONLY, 1, EOPNOTSUPP);
    } else if (!strcmp(argv[1], "plain4k")) {
        rc = one_pin(fd, "plain_4k_pages", 4, 0, 0, EINVAL);
    } else if (!strcmp(argv[1], "ladder")) {
        for (int i = 2; i < argc && rc == 0; i++) rc = one_pin(fd, "ladder", strtoull(argv[i], NULL, 10), 0, 1, 0);
    } else if (!strcmp(argv[1], "chunks") && argc == 4) {
        rc = chunks(fd, strtoull(argv[2], NULL, 10), strtoull(argv[3], NULL, 10));
    } else {
        fprintf(stderr, "pin_probe: unknown mode\n");
        rc = 2;
    }
    close(fd);
    return rc;
}
