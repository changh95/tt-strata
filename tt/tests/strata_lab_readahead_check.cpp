// The .ttq read-ahead (tt/lab/.../src/strata_ttq_readahead.h) on a scratch file: it reads the whole file, an abort ends it early, a
// missing file is skipped. Built and run by tt/tests/test_engine_lab.py with the file's path; exit 0 = every case passed.
#include "strata_ttq_readahead.h"

#include <chrono>
#include <cstdio>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>

namespace {
int failures = 0;
void expect(bool ok, const char *what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
} // namespace

// The fraction of the file's pages in the page cache (mincore).
double resident(const char *path, size_t size) {
    const int fd = ::open(path, O_RDONLY);
    void *p = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    const long page = ::sysconf(_SC_PAGESIZE);
    const size_t pages = (size + size_t(page) - 1u) / size_t(page);
    std::vector<unsigned char> vec(pages);
    size_t in = 0;
    if (p != MAP_FAILED && ::mincore(p, size, vec.data()) == 0)
        for (unsigned char v : vec) in += (v & 1u);
    if (p != MAP_FAILED) ::munmap(p, size);
    ::close(fd);
    return double(in) / double(pages);
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    struct stat st{};
    if (::stat(argv[1], &st) != 0) return 2;
    const size_t size = size_t(st.st_size);
    {   // evicted first (the test wrote and synced it): every page is in the page cache afterwards
        const int fd = ::open(argv[1], O_RDONLY);
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
        const double before = resident(argv[1], size);
        q38uni::TtqReadAhead ra(argv[1]);
        for (int i = 0; i < 3000 && !ra.finished(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const double after = resident(argv[1], size);
        std::printf("resident before %.3f after %.3f\n", before, after);
        expect(ra.started() && ra.finished(), "the whole file is read");
        expect(ra.bytes() == uint64_t(st.st_size), "every byte, the partial last block included");
        expect(ra.seconds() >= 0.0, "a time");
        expect(after > 0.99, "every page is in the page cache afterwards (readahead(2) alone left most of them out)");
    }
    {
        std::atomic<bool> abort{true};
        q38uni::TtqReadAhead ra(argv[1], &abort);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        expect(!ra.finished() && ra.bytes() == 0u, "an abort before it starts reads nothing");
    }
    {
        q38uni::TtqReadAhead ra(std::string(argv[1]) + ".missing");
        expect(!ra.started() && !ra.finished(), "a missing file is skipped");
    }
    if (failures == 0) std::printf("PASS strata_ttq_readahead\n");
    return failures == 0 ? 0 : 1;
}
