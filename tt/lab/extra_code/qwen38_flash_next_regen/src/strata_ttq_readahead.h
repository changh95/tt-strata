// SPDX-License-Identifier: Apache-2.0
// tt-strata (tt/lab/capi): reads a weights file into the page cache ahead of the per-layer uploads, sequentially, with pread into one
// 64 MiB scratch block. readahead(2) is not enough: the kernel caps each call at the disk's read-ahead window (1 MiB on this host's
// NVMe), so queue242's first version read about 1.6% of the .ttq and called it done in 0.9 s. tt-lab uploads the .ttq through its
// mapping; on a cold page cache queue241's first load took 982 s. Best effort: a file that cannot be opened is skipped, and the
// uploads read it as before. `abort` (optional) ends it early; the destructor stops it and waits. Plain C++ and POSIX, no tt-lab
// header: tt/tests/test_engine_lab.py builds and runs it on its own and checks the pages are in the page cache afterwards.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <fcntl.h>
#include <string>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace q38uni {

class TtqReadAhead {
  public:
    explicit TtqReadAhead(const std::string &path, const std::atomic<bool> *abort = nullptr) : abort_(abort) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ >= 0) th_ = std::thread([this]() { run(); });
    }
    ~TtqReadAhead() {
        stop_.store(true);
        if (th_.joinable()) th_.join();
        if (fd_ >= 0) ::close(fd_);
    }
    TtqReadAhead(const TtqReadAhead &) = delete;
    TtqReadAhead &operator=(const TtqReadAhead &) = delete;

    bool started() const { return fd_ >= 0; }
    bool finished() const { return done_.load(); }
    double seconds() const { return seconds_.load(); } // the whole file's read (once finished)
    uint64_t bytes() const { return bytes_.load(); }

  private:
    void run() {
        constexpr size_t kBlock = size_t(64) << 20;
        const auto t0 = std::chrono::steady_clock::now();
        const off_t size = ::lseek(fd_, 0, SEEK_END);
        (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);   // a hint: a larger read-ahead window for this file's reads
        std::vector<char> scratch(kBlock);
        off_t off = 0;
        while (off < size && !stop_.load() && !(abort_ != nullptr && abort_->load(std::memory_order_relaxed))) {
            const size_t want = size_t(size - off) < kBlock ? size_t(size - off) : kBlock;
            const ssize_t n = ::pread(fd_, scratch.data(), want, off);
            if (n <= 0) break;
            off += off_t(n);
            bytes_.store(uint64_t(off));
        }
        seconds_.store(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        done_.store(off >= size);
    }

    const std::atomic<bool> *abort_ = nullptr;
    int fd_ = -1;
    std::thread th_;
    std::atomic<bool> stop_{false}, done_{false};
    std::atomic<double> seconds_{0.0};
    std::atomic<uint64_t> bytes_{0u};
};

} // namespace q38uni
