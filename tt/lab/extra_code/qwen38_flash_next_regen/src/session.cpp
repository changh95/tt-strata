// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "session.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

namespace {

constexpr uint64_t page = 4096;
constexpr size_t totals_every = 10; // Turns between totals lines

uint64_t round_page(uint64_t bytes) {
    return (bytes + page - 1) / page * page;
}

// Whole records of `bytes` in `gb` GB.
size_t records(double gb, uint64_t bytes) {
    return size_t(gb * 1e9 / double(bytes));
}

double seconds_since(std::chrono::steady_clock::time_point begin) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
}

const char *tier_name(TtSessionTier tier) {
    return tier == TtSessionTier::ram ? "ram" : tier == TtSessionTier::ssd ? "ssd" : "none";
}

std::string system_error(const std::string &what) {
    return what + ": " + std::strerror(errno);
}

} // namespace

TtSessionCache::TtSessionCache(const TtSessionConfig &config, uint64_t record_bytes)
    : config_(config), record_bytes_(round_page(record_bytes)), ram_records_(records(config.ram_gb, record_bytes_)),
      ssd_records_(records(config.ssd_gb, record_bytes_)) {
    if (ram_records_ == 0 || (config.ssd_gb > 0.0 && ssd_records_ == 0)) {
        throw std::runtime_error("the session RAM and SSD tiers must each hold a session record of " +
                                 std::to_string(record_bytes_) + " bytes for " + std::to_string(config.positions) +
                                 " positions");
    }
    sessions_.resize(ram_records_ + ssd_records_);
    void *ram = mmap(nullptr, ram_records_ * record_bytes_, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (ram == MAP_FAILED) {
        throw std::runtime_error(system_error("cannot allocate " + std::to_string(ram_records_) +
                                              " session records of " + std::to_string(record_bytes_) + " bytes"));
    }
    ram_ = (std::byte *)ram;
    if (ssd_records_) {
        // Unlinked at once, so the file goes away with the process however it ends.
        const std::string path = config.dir + "/tt-lab-sessions-" + std::to_string(getpid());
        file_ = open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_DIRECT | O_CLOEXEC, 0600);
        if (file_ < 0) {
            throw std::runtime_error(system_error("cannot create session file " + path));
        }
        unlink(path.c_str());
        const int error = posix_fallocate(file_, 0, off_t(ssd_records_ * record_bytes_));
        if (error) {
            errno = error;
            throw std::runtime_error(
                system_error("cannot reserve " + std::to_string(ssd_records_ * record_bytes_) + " bytes for " + path));
        }
    }
    for (Session &session : sessions_) {
        session.tokens.reserve(config.positions);
    }
    std::fprintf(stderr, "sessions: %zu RAM records and %zu SSD records of %.1f MB for %zu positions%s%s, ttl %s\n",
                 ram_records_, ssd_records_, double(record_bytes_) / 1e6, config.positions, ssd_records_ ? " in " : "",
                 ssd_records_ ? config.dir.c_str() : "",
                 config.ttl ? (std::to_string(config.ttl) + " s").c_str() : "none");
}

TtSessionCache::~TtSessionCache() {
    if (totals_.turns) {
        std::fprintf(stderr, "%s\n", totals_line().c_str());
    }
    if (file_ >= 0) {
        close(file_);
    }
    if (ram_) {
        munmap(ram_, ram_records_ * record_bytes_);
    }
}

void TtSessionCache::drop(Session &session) {
    session.tier = TtSessionTier::none;
    session.tokens.clear();
}

void TtSessionCache::expire() {
    if (!config_.ttl) {
        return;
    }
    const auto now = Clock::now();
    for (Session &session : sessions_) {
        if (session.tier != TtSessionTier::none && now - session.touched > std::chrono::seconds(config_.ttl)) {
            drop(session);
            ++turn_.expired;
        }
    }
}

size_t TtSessionCache::count(TtSessionTier tier) const {
    return size_t(std::count_if(sessions_.begin(), sessions_.end(), [&](const Session &s) { return s.tier == tier; }));
}

size_t TtSessionCache::free_place(TtSessionTier tier) const {
    const size_t places = tier == TtSessionTier::ram ? ram_records_ : ssd_records_;
    for (size_t place = 0; place < places; ++place) {
        const bool taken = std::any_of(sessions_.begin(), sessions_.end(),
                                       [&](const Session &s) { return s.tier == tier && s.place == place; });
        if (!taken) {
            return place;
        }
    }
    return places;
}

TtSessionCache::Session *TtSessionCache::least_recent(TtSessionTier tier) {
    Session *oldest = nullptr;
    for (Session &session : sessions_) {
        if (session.tier == tier && (!oldest || session.used < oldest->used)) {
            oldest = &session;
        }
    }
    return oldest;
}

// Moves a RAM session to the SSD tier, dropping the SSD tier's least recently used session when it is full.
void TtSessionCache::evict(Session &session) {
    const auto begin = Clock::now();
    if (!ssd_records_) {
        drop(session);
        ++turn_.dropped;
        return;
    }
    if (free_place(TtSessionTier::ssd) == ssd_records_) {
        drop(*least_recent(TtSessionTier::ssd));
        ++turn_.dropped;
    }
    const size_t place = free_place(TtSessionTier::ssd);
    const std::byte *source = ram_ + session.place * record_bytes_;
    const uint64_t bytes = round_page(session.bytes);
    for (uint64_t done = 0; done < bytes;) {
        const ssize_t wrote = pwrite(file_, source + done, bytes - done, off_t(place * record_bytes_ + done));
        if (wrote <= 0) {
            throw std::runtime_error(system_error("cannot write a session record to " + config_.dir));
        }
        done += uint64_t(wrote);
    }
    session.tier = TtSessionTier::ssd;
    session.place = place;
    ++turn_.evicted;
    turn_.evict_seconds += seconds_since(begin);
}

TtSessionCache::Hit TtSessionCache::find(const std::vector<int32_t> &tokens, size_t above, size_t below) {
    expire();
    Hit best;
    for (size_t i = 0; i < sessions_.size(); ++i) {
        const Session &session = sessions_[i];
        const size_t positions = session.tokens.size();
        if (session.tier == TtSessionTier::none || positions <= std::max(above, best.positions) || positions >= below ||
            positions > tokens.size() || !std::equal(session.tokens.begin(), session.tokens.end(), tokens.begin())) {
            continue;
        }
        best = {i, positions, session.tier};
    }
    return best;
}

void TtSessionCache::read(const Hit &hit, uint64_t offset, uint64_t bytes, std::byte *out) {
    const Session &session = sessions_.at(hit.session);
    if (session.tier != hit.tier || offset % page || bytes % page || offset + bytes > record_bytes_) {
        throw std::runtime_error("session read outside its record");
    }
    if (session.tier == TtSessionTier::ram) {
        std::memcpy(out, ram_ + session.place * record_bytes_ + offset, bytes);
        return;
    }
    for (uint64_t done = 0; done < bytes;) {
        const ssize_t got =
            pread(file_, out + done, bytes - done, off_t(session.place * record_bytes_ + offset + done));
        if (got <= 0) {
            throw std::runtime_error(system_error("cannot read a session record from " + config_.dir));
        }
        done += uint64_t(got);
    }
}

bool TtSessionCache::fits(size_t positions) const {
    return positions <= config_.positions;
}

std::byte *TtSessionCache::claim(const std::vector<int32_t> &tokens, size_t positions, uint64_t bytes) {
    if (bytes > record_bytes_ || positions > tokens.size() || !fits(positions)) {
        throw std::runtime_error("a session of " + std::to_string(positions) + " positions and " +
                                 std::to_string(bytes) + " bytes does not fit a session record");
    }
    expire();
    // Sessions the new one extends give up their places, the first RAM one its record.
    Session *reused = nullptr;
    for (Session &session : sessions_) {
        const bool extended = session.tier != TtSessionTier::none && session.tokens.size() <= positions &&
                              std::equal(session.tokens.begin(), session.tokens.end(), tokens.begin());
        if (extended && !reused && session.tier == TtSessionTier::ram) {
            reused = &session;
        } else if (extended) {
            drop(session);
        }
    }
    size_t place = reused ? reused->place : free_place(TtSessionTier::ram);
    if (place == ram_records_) {
        Session &victim = *least_recent(TtSessionTier::ram);
        place = victim.place;
        evict(victim);
    }
    Session *session = reused;
    if (!session) {
        session = &*std::find_if(sessions_.begin(), sessions_.end(),
                                 [](const Session &s) { return s.tier == TtSessionTier::none; });
    }
    session->tokens.assign(tokens.begin(), tokens.begin() + std::ptrdiff_t(positions));
    session->bytes = bytes;
    session->tier = TtSessionTier::ram;
    session->place = place;
    session->used = totals_.turns + 1;
    session->touched = Clock::now();
    return ram_ + place * record_bytes_;
}

void TtSessionCache::restored(const Hit &hit, double seconds) {
    Session &session = sessions_.at(hit.session);
    session.used = totals_.turns + 1;
    session.touched = Clock::now();
    turn_.hit = hit.tier;
    turn_.restored_positions = hit.positions;
    turn_.restore_seconds = seconds;
}

void TtSessionCache::saved(size_t positions, uint64_t bytes, double seconds) {
    turn_.saved_positions = positions;
    turn_.saved_bytes = bytes;
    turn_.save_seconds = seconds;
}

std::string TtSessionCache::totals_line() const {
    char line[512];
    std::snprintf(line, sizeof(line),
                  "sessions: %zu turns: %zu ram hits, %zu ssd hits, %zu held, %zu misses, %zu decode path only; %zu "
                  "saves; restores %.3f s, saves %.3f s, evictions %.3f s; %zu evicted to ssd, %zu dropped, %zu "
                  "expired; ram %zu/%zu, ssd %zu/%zu",
                  totals_.turns, totals_.ram_hits, totals_.ssd_hits, totals_.held, totals_.misses, totals_.decode_only,
                  totals_.saves, totals_.restore_seconds, totals_.save_seconds, totals_.evict_seconds, totals_.evicted,
                  totals_.dropped, totals_.expired, count(TtSessionTier::ram), ram_records_, count(TtSessionTier::ssd),
                  ssd_records_);
    return line;
}

void TtSessionCache::end_turn(bool chunked, size_t held) {
    std::string line = "session: ";
    char part[256];
    if (turn_.hit != TtSessionTier::none) {
        std::snprintf(part, sizeof(part), "%s hit, restored %zu positions in %.1f ms", tier_name(turn_.hit),
                      turn_.restored_positions, turn_.restore_seconds * 1e3);
    } else if (!chunked) {
        std::snprintf(part, sizeof(part), "decode path only");
    } else if (held) {
        std::snprintf(part, sizeof(part), "held prefix of %zu positions", held);
    } else {
        std::snprintf(part, sizeof(part), "miss");
    }
    line += part;
    if (turn_.saved_positions) {
        std::snprintf(part, sizeof(part), "; saved %zu positions, %.1f MB, in %.1f ms", turn_.saved_positions,
                      double(turn_.saved_bytes) / 1e6, turn_.save_seconds * 1e3);
        line += part;
    }
    if (turn_.evicted || turn_.dropped || turn_.expired) {
        std::snprintf(part, sizeof(part), "; evicted %zu to ssd in %.1f ms, dropped %zu, expired %zu", turn_.evicted,
                      turn_.evict_seconds * 1e3, turn_.dropped, turn_.expired);
        line += part;
    }
    std::snprintf(part, sizeof(part), "; ram %zu/%zu, ssd %zu/%zu", count(TtSessionTier::ram), ram_records_,
                  count(TtSessionTier::ssd), ssd_records_);
    line += part;
    std::fprintf(stderr, "%s\n", line.c_str());

    ++totals_.turns;
    totals_.ram_hits += turn_.hit == TtSessionTier::ram;
    totals_.ssd_hits += turn_.hit == TtSessionTier::ssd;
    totals_.held += turn_.hit == TtSessionTier::none && chunked && held;
    totals_.misses += turn_.hit == TtSessionTier::none && chunked && !held;
    totals_.decode_only += !chunked;
    totals_.saves += turn_.saved_positions != 0;
    totals_.evicted += turn_.evicted;
    totals_.dropped += turn_.dropped;
    totals_.expired += turn_.expired;
    totals_.restore_seconds += turn_.restore_seconds;
    totals_.save_seconds += turn_.save_seconds;
    totals_.evict_seconds += turn_.evict_seconds;
    turn_ = {};
    if (totals_.turns % totals_every == 0) {
        std::fprintf(stderr, "%s\n", totals_line().c_str());
    }
}
