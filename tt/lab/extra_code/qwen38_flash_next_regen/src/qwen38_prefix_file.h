// SPDX-FileCopyrightText: 2026 the tt-strata authors
// SPDX-License-Identifier: Apache-2.0

// tt-strata Q-L C2-2 / C2-3: one prefix entry in a file (the SSD tier's files and SAVE / RESTORE's session files). O_DIRECT both ways
// (the page cache would hold a second copy of every entry), through one 64 MiB aligned staging buffer. Layout, every part padded to
// 4,096 B:
//   [header: magic "Q38PFX1", version, fingerprint, chips, tokens, pages, has_hres, ple_prev[2], per-chip bytes, media keys, key bytes]
//   [tokens: int32 x tokens] [media keys: (uint64 pos, uint32 len, bytes) ...] [cache key bytes]
//   [chip 0 blob] [chip 1 blob] ...   (the host tier's blobs: qwen38_prefix_host_tier.h)
// The fingerprint names the model and the pool layout (prefix_file_fingerprint); a file with another one is refused, so an entry is
// never restored into a different model or layout.
#pragma once

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "qwen38_prefix_host_tier.h"

namespace q38srv {

constexpr uint64_t kPrefixFileMagic = 0x0031584650383351ull; // the bytes "Q38PFX1\0" (little-endian)
constexpr uint32_t kPrefixFileVersion = 1u;
constexpr size_t kPrefixFileAlign = 4096u;
constexpr size_t kPrefixFileStage = 64ull << 20;

inline uint64_t prefix_fnv1a(const void *p, size_t n, uint64_t h = 1469598103934665603ull) {
    const auto *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

// The model (an id string the engine builds from its weights) and every layout number a blob depends on, with the chip count.
inline uint64_t prefix_file_fingerprint(const PrefixPoolLayout &L, size_t n_chips, const std::string &model_id) {
    const uint32_t v[5] = {L.gdn_l, L.qsa_l, L.kv_blk, uint32_t(n_chips), kPrefixFileVersion};
    return prefix_fnv1a(model_id.data(), model_id.size(), prefix_fnv1a(v, sizeof(v)));
}

struct PrefixFileHeader {
    uint64_t magic, fingerprint;
    uint32_t version, n_chips, n_tokens, n_pages, has_hres, n_media, key_bytes, media_bytes;
    uint64_t ple_prev[2], per_chip_bytes;
};

namespace detail {

struct AlignedBuf {
    void *p = nullptr;
    explicit AlignedBuf(size_t n) {
        if (posix_memalign(&p, kPrefixFileAlign, n) != 0) throw std::bad_alloc();
    }
    ~AlignedBuf() { std::free(p); }
    uint8_t *data() const { return (uint8_t *)p; }
};

inline size_t pad(size_t n) { return (n + kPrefixFileAlign - 1u) & ~(kPrefixFileAlign - 1u); }

// O_DIRECT where the filesystem has it (ext4, xfs); a filesystem without it (tmpfs answers EINVAL) gets buffered I/O instead.
inline int open_direct(const std::string &path, int flags, mode_t mode = 0600) {
    int fd = ::open(path.c_str(), flags | O_DIRECT | O_CLOEXEC, mode);
    if (fd < 0 && errno == EINVAL) fd = ::open(path.c_str(), flags | O_CLOEXEC, mode);
    return fd;
}

struct Fd {
    int fd = -1;
    ~Fd() {
        if (fd >= 0) ::close(fd);
    }
};

// Streams bytes into an O_DIRECT file through the staging buffer; parts start on 4 KiB boundaries.
struct Writer {
    int fd;
    AlignedBuf &st;
    size_t fill = 0u;
    uint64_t written = 0u;
    void flush_full() {
        const ssize_t w = ::write(fd, st.data(), kPrefixFileStage);
        if (w != ssize_t(kPrefixFileStage)) throw std::runtime_error(std::string("prefix file write: ") + std::strerror(errno));
        written += kPrefixFileStage;
        fill = 0u;
    }
    void put(const void *p, size_t n) {
        const auto *b = (const uint8_t *)p;
        while (n > 0u) {
            const size_t c = std::min(n, kPrefixFileStage - fill);
            std::memcpy(st.data() + fill, b, c);
            fill += c;
            b += c;
            n -= c;
            if (fill == kPrefixFileStage) flush_full();
        }
    }
    void align() {
        const size_t p = pad(fill);
        std::memset(st.data() + fill, 0, p - fill);
        fill = p;
        if (fill == kPrefixFileStage) flush_full();
    }
    void finish() {
        align();
        if (fill > 0u) {
            const ssize_t w = ::write(fd, st.data(), fill);
            if (w != ssize_t(fill)) throw std::runtime_error(std::string("prefix file write: ") + std::strerror(errno));
            written += fill;
            fill = 0u;
        }
    }
};

struct Reader {
    int fd;
    AlignedBuf &st;
    size_t pos = 0u, have = 0u;
    void refill() {
        const ssize_t r = ::read(fd, st.data(), kPrefixFileStage);
        if (r <= 0) throw std::runtime_error("prefix file read: short file");
        have = size_t(r);
        pos = 0u;
    }
    void get(void *p, size_t n) {
        auto *b = (uint8_t *)p;
        while (n > 0u) {
            if (pos == have) refill();
            const size_t c = std::min(n, have - pos);
            std::memcpy(b, st.data() + pos, c);
            pos += c;
            b += c;
            n -= c;
        }
    }
    void align() { pos = std::min(have, pad(pos)); }
};

} // namespace detail

// Writes the entries to path back to back (a session file holds a conversation's end state and its turn checkpoint; the SSD tier
// writes one) and returns the file's bytes. Throws on any failure (the partial file is removed).
inline uint64_t write_prefix_entries(const std::string &path, uint64_t fingerprint, const std::vector<const PrefixHostTier::HEntry *> &es) {
    detail::AlignedBuf st(kPrefixFileStage);
    detail::Fd f;
    f.fd = detail::open_direct(path, O_WRONLY | O_CREAT | O_TRUNC);
    if (f.fd < 0) throw std::runtime_error("prefix file " + path + ": " + std::strerror(errno));
    try {
      detail::Writer w{f.fd, st};
      if (es.empty()) throw std::logic_error("prefix file: no entry");
      for (const PrefixHostTier::HEntry *hp : es) {
        const PrefixHostTier::HEntry &h = *hp;
        std::string media;
        for (const auto &mk : h.media_keys) {
            const uint64_t pos = mk.first;
            const uint32_t len = uint32_t(mk.second.size());
            media.append((const char *)&pos, sizeof(pos));
            media.append((const char *)&len, sizeof(len));
            media.append(mk.second);
        }
        PrefixFileHeader hd{};
        hd.magic = kPrefixFileMagic;
        hd.fingerprint = fingerprint;
        hd.version = kPrefixFileVersion;
        hd.n_chips = uint32_t(h.chip_blob.size());
        hd.n_tokens = uint32_t(h.tokens.size());
        hd.n_pages = h.n_pages;
        hd.has_hres = h.has_hres ? 1u : 0u;
        hd.n_media = uint32_t(h.media_keys.size());
        hd.key_bytes = uint32_t(h.cache_key.size());
        hd.media_bytes = uint32_t(media.size());
        hd.ple_prev[0] = h.ple_prev[0];
        hd.ple_prev[1] = h.ple_prev[1];
        hd.per_chip_bytes = h.chip_blob.empty() ? 0u : h.chip_blob[0].size();
        w.put(&hd, sizeof(hd));
        w.align();
        w.put(h.tokens.data(), h.tokens.size() * sizeof(int32_t));
        w.align();
        w.put(media.data(), media.size());
        w.put(h.cache_key.data(), h.cache_key.size());
        w.align();
        for (const auto &b : h.chip_blob) {
            if (b.size() != hd.per_chip_bytes) throw std::logic_error("prefix file: chips' blobs differ in size");
            w.put(b.data(), b.size());
            w.align();
        }
      }
        w.finish();
        if (::fdatasync(f.fd) != 0) throw std::runtime_error(std::string("prefix file fdatasync: ") + std::strerror(errno));
        return w.written;
    } catch (...) {
        ::unlink(path.c_str());
        throw;
    }
}

inline uint64_t write_prefix_file(const std::string &path, uint64_t fingerprint, const PrefixHostTier::HEntry &h) {
    return write_prefix_entries(path, fingerprint, {&h});
}

namespace detail {
// One entry at the reader's position (on a 4 KiB boundary).
inline PrefixHostTier::HEntry read_entry(Reader &r, const std::string &path, uint64_t fingerprint, bool header_only) {
    PrefixFileHeader hd{};
    r.get(&hd, sizeof(hd));
    if (hd.magic != kPrefixFileMagic || hd.version != kPrefixFileVersion)
        throw std::runtime_error("prefix file " + path + ": not a prefix file of this version");
    if (hd.fingerprint != fingerprint)
        throw std::runtime_error("prefix file " + path + ": another model or layout (fingerprint differs)");
    if (hd.n_chips == 0u || hd.n_chips > 8u || hd.n_tokens == 0u || hd.n_tokens > 262144u || hd.n_media > 4096u ||
        hd.key_bytes > 65536u || hd.media_bytes > (64u << 20))
        throw std::runtime_error("prefix file " + path + ": header out of range");
    PrefixHostTier::HEntry h{};
    r.align();
    h.tokens.resize(hd.n_tokens);
    r.get(h.tokens.data(), h.tokens.size() * sizeof(int32_t));
    r.align();
    std::string media(hd.media_bytes, '\0');
    r.get(media.data(), media.size());
    for (size_t off = 0u, k = 0u; k < hd.n_media; ++k) {
        if (off + 12u > media.size()) throw std::runtime_error("prefix file " + path + ": media keys out of range");
        uint64_t pos = 0u;
        uint32_t len = 0u;
        std::memcpy(&pos, media.data() + off, 8u);
        std::memcpy(&len, media.data() + off + 8u, 4u);
        off += 12u;
        if (off + len > media.size()) throw std::runtime_error("prefix file " + path + ": media key out of range");
        h.media_keys.emplace_back(size_t(pos), media.substr(off, len));
        off += len;
    }
    h.cache_key.assign(hd.key_bytes, '\0');
    r.get(h.cache_key.data(), h.cache_key.size());
    h.ple_prev[0] = hd.ple_prev[0];
    h.ple_prev[1] = hd.ple_prev[1];
    h.has_hres = hd.has_hres != 0u;
    h.n_pages = hd.n_pages;
    h.bytes = hd.per_chip_bytes * hd.n_chips;
    if (header_only) return h;
    r.align();
    h.chip_blob.assign(hd.n_chips, std::vector<uint8_t>(hd.per_chip_bytes));
    for (auto &b : h.chip_blob) {
        r.get(b.data(), b.size());
        r.align();
    }
    return h;
}
} // namespace detail

// Reads every entry of a file write_prefix_entries wrote; refuses another magic, version or fingerprint (std::runtime_error with the
// reason).
inline std::vector<PrefixHostTier::HEntry> read_prefix_entries(const std::string &path, uint64_t fingerprint, uint64_t *file_bytes = nullptr) {
    detail::AlignedBuf st(kPrefixFileStage);
    detail::Fd f;
    f.fd = detail::open_direct(path, O_RDONLY);
    if (f.fd < 0) throw std::runtime_error("prefix file " + path + ": " + std::strerror(errno));
    struct stat sb{};
    if (::fstat(f.fd, &sb) != 0) throw std::runtime_error("prefix file " + path + ": cannot stat");
    if (file_bytes) *file_bytes = uint64_t(sb.st_size);
    detail::Reader r{f.fd, st};
    std::vector<PrefixHostTier::HEntry> out;
    uint64_t consumed = 0u;
    while (true) {
        out.push_back(detail::read_entry(r, path, fingerprint, false));
        consumed += out.back().bytes;
        if (out.size() >= 8u) break;
        // another entry follows when the file goes on past the reader's position
        const off_t at = ::lseek(f.fd, 0, SEEK_CUR);
        const uint64_t pos = uint64_t(at) - (r.have - r.pos);
        if (at < 0 || pos >= uint64_t(sb.st_size)) break;
    }
    (void)consumed;
    return out;
}

inline PrefixHostTier::HEntry read_prefix_file(const std::string &path, uint64_t fingerprint, bool header_only = false,
                                               uint64_t *file_bytes = nullptr) {
    detail::AlignedBuf st(kPrefixFileStage);
    detail::Fd f;
    f.fd = detail::open_direct(path, O_RDONLY);
    if (f.fd < 0) throw std::runtime_error("prefix file " + path + ": " + std::strerror(errno));
    struct stat sb{};
    if (::fstat(f.fd, &sb) != 0) throw std::runtime_error("prefix file " + path + ": cannot stat");
    if (file_bytes) *file_bytes = uint64_t(sb.st_size);
    detail::Reader r{f.fd, st};
    return detail::read_entry(r, path, fingerprint, header_only);
}

// The SSD tier: entries the RAM tier lets go (or that never fit it) as files in one directory, LRU within a byte bound. The index
// (tokens, keys, sizes) stays in memory; a hit reads the file back (and deletes it). Files from an earlier process are removed at init.
class PrefixSsdTier {
  public:
    struct Meta {
        std::string path;
        std::vector<int32_t> tokens;
        PagedPrefixCache::MediaKeys media_keys;
        std::string cache_key;
        uint64_t file_bytes = 0u, last_used = 0u;
    };
    struct Stats {
        uint64_t stored = 0u, stored_bytes = 0u, loaded = 0u, loaded_bytes = 0u, dropped = 0u, failed = 0u;
        double store_ms = 0.0, load_ms = 0.0;
        uint64_t entries = 0u, bytes = 0u;
    };

    PrefixSsdTier() = default;
    PrefixSsdTier(const PrefixSsdTier &) = delete;
    PrefixSsdTier &operator=(const PrefixSsdTier &) = delete;
    ~PrefixSsdTier() { // the files go with the process that wrote them
        if (cap_ > 0u) wipe();
    }

    // dir must exist; files named *.q38pfx in it are removed (an earlier process's entries).
    void init(const std::string &dir, uint64_t cap_bytes, uint64_t fingerprint) {
        dir_ = dir;
        cap_ = cap_bytes;
        fp_ = fingerprint;
        index_.clear();
        bytes_ = 0u;
        stats_ = Stats{};
        if (cap_ == 0u) return;
        struct stat sb{};
        if (::stat(dir_.c_str(), &sb) != 0 || !S_ISDIR(sb.st_mode))
            throw std::runtime_error("prefix SSD tier: " + dir_ + " is not a directory");
        wipe();
    }
    bool enabled() const { return cap_ > 0u; }
    uint64_t capacity() const { return cap_; }
    Stats stats() const {
        Stats s = stats_;
        s.entries = index_.size();
        s.bytes = bytes_;
        return s;
    }
    void wipe() const {
        if (dir_.empty()) return;
        std::unique_ptr<DIR, int (*)(DIR *)> d(::opendir(dir_.c_str()), ::closedir);
        if (!d) return;
        while (dirent *e = ::readdir(d.get())) {
            const std::string n = e->d_name;
            if (n.size() > 7u && n.compare(n.size() - 7u, 7u, ".q38pfx") == 0) ::unlink((dir_ + "/" + n).c_str());
        }
    }

    int find(const std::vector<int32_t> &tokens, const PagedPrefixCache::MediaKeys &media, const std::string &key,
             size_t &matched) const {
        matched = 0u;
        int best = -1;
        bool best_km = false;
        for (size_t i = 0u; i < index_.size(); ++i) {
            const Meta &e = index_[i];
            if (e.tokens.size() >= tokens.size() || e.tokens.size() < matched) continue;
            const bool km = !key.empty() && e.cache_key == key;
            if (e.tokens.size() == matched && (best_km || !km)) continue;
            if (!std::equal(e.tokens.begin(), e.tokens.end(), tokens.begin())) continue;
            if (!PagedPrefixCache::media_keys_match_prefix(e.media_keys, media, e.tokens.size())) continue;
            matched = e.tokens.size();
            best = int(i);
            best_km = km;
        }
        return best;
    }

    // Never throws: an entry that cannot be written is dropped.
    void store(PrefixHostTier::HEntry &&h) noexcept {
        if (!enabled()) return;
        try {
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t i = 0u; i < index_.size(); ++i) { // the same prefix again: keep the newer copy only
                if (index_[i].tokens == h.tokens && index_[i].media_keys == h.media_keys) {
                    drop(i);
                    break;
                }
            }
            const uint64_t need = h.bytes + (1ull << 20);
            if (need > cap_) {
                ++stats_.dropped;
                return;
            }
            while (bytes_ + need > cap_ && !index_.empty()) {
                size_t lru = 0u;
                for (size_t i = 1u; i < index_.size(); ++i)
                    if (index_[i].last_used < index_[lru].last_used) lru = i;
                drop(lru);
                ++stats_.dropped;
            }
            Meta m{};
            m.path = dir_ + "/" + std::to_string(::getpid()) + "-" + std::to_string(++seq_) + ".q38pfx";
            m.file_bytes = write_prefix_file(m.path, fp_, h);
            m.tokens = std::move(h.tokens);
            m.media_keys = std::move(h.media_keys);
            m.cache_key = std::move(h.cache_key);
            m.last_used = ++clock_;
            bytes_ += m.file_bytes;
            stats_.stored_bytes += m.file_bytes;
            ++stats_.stored;
            index_.push_back(std::move(m));
            stats_.store_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        } catch (...) {
            ++stats_.failed;
            ++stats_.dropped;
        }
    }

    // Reads entry i back (its file is deleted and it leaves the index). Throws on a read failure (the entry is dropped first).
    PrefixHostTier::HEntry take(int i) {
        const auto t0 = std::chrono::steady_clock::now();
        Meta m = std::move(index_.at(size_t(i)));
        index_.erase(index_.begin() + i);
        bytes_ -= m.file_bytes;
        struct Unlink {
            std::string p;
            ~Unlink() { ::unlink(p.c_str()); }
        } un{m.path};
        PrefixHostTier::HEntry h = read_prefix_file(m.path, fp_);
        ++stats_.loaded;
        stats_.loaded_bytes += m.file_bytes;
        stats_.load_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return h;
    }

  private:
    void drop(size_t i) {
        ::unlink(index_[i].path.c_str());
        bytes_ -= index_[i].file_bytes;
        index_.erase(index_.begin() + ptrdiff_t(i));
    }

    std::string dir_;
    uint64_t cap_ = 0u, fp_ = 0u, bytes_ = 0u, clock_ = 0u, seq_ = 0u;
    std::vector<Meta> index_;
    Stats stats_{};
};

} // namespace q38srv
