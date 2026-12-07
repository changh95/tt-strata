// The .ttq read-ahead (tt/lab/.../src/strata_ttq_readahead.h) on a scratch file: it reads the whole file, an abort ends it early, a
// missing file is skipped. Built and run by tt/tests/test_engine_lab.py with the file's path; exit 0 = every case passed.
#include "strata_ttq_readahead.h"

#include <chrono>
#include <cstdio>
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

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    struct stat st{};
    if (::stat(argv[1], &st) != 0) return 2;
    {
        q38uni::TtqReadAhead ra(argv[1]);
        for (int i = 0; i < 3000 && !ra.finished(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        expect(ra.started() && ra.finished(), "the whole file is read");
        expect(ra.bytes() == uint64_t(st.st_size), "every byte, the partial last block included");
        expect(ra.seconds() >= 0.0, "a time");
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
