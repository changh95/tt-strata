// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Chat session records of up to `positions` positions in host tiers: `ram_gb` GB (1e9 bytes) of records in host
// memory, and `ssd_gb` GB in a file in `dir` that RAM evictions move to. Zero `positions` disables sessions. With a
// nonzero `ttl`, a session unused for that many seconds is dropped.
struct TtSessionConfig {
    size_t positions = 0;
    double ram_gb = 0.0;
    double ssd_gb = 0.0;
    std::string dir;
    size_t ttl = 0;
};

enum class TtSessionTier {
    none,
    ram,
    ssd,
};

// Sessions keyed by the tokens before their checkpoint, each with a record of the prefill state there of up to
// `record_bytes` bytes. The RAM records and the SSD file are allocated at startup. A session that a new one extends
// gives up its place to it; otherwise a save takes a free RAM record or evicts the least recently used session to the
// SSD tier, which drops its own least recently used session when full.
class TtSessionCache {
  public:
    struct Hit {
        size_t session = 0;
        size_t positions = 0;
        TtSessionTier tier = TtSessionTier::none;
    };

    TtSessionCache(const TtSessionConfig &config, uint64_t record_bytes);
    ~TtSessionCache();
    TtSessionCache(const TtSessionCache &) = delete;
    TtSessionCache &operator=(const TtSessionCache &) = delete;

    // Drops expired sessions, then finds the longest session whose tokens begin `tokens` and whose positions are
    // above `above` and below `below`.
    Hit find(const std::vector<int32_t> &tokens, size_t above, size_t below);
    // Copies `bytes` at `offset` of the hit's record to `out`; offset, bytes and out are 4096-byte aligned.
    void read(const Hit &hit, uint64_t offset, uint64_t bytes, std::byte *out);
    // Whether a session of `positions` positions fits a record.
    bool fits(size_t positions) const;
    // The RAM record of a new session of the first `positions` tokens with a `bytes` record, after making room.
    std::byte *claim(const std::vector<int32_t> &tokens, size_t positions, uint64_t bytes);

    // Turn events for the turn's log line.
    void restored(const Hit &hit, double seconds);
    void saved(size_t positions, uint64_t bytes, double seconds);
    // Logs the turn's line and, every few turns, the totals: `chunked` when the turn ran chunked prefill, from `held`
    // positions the prefill slot kept when nothing was restored.
    void end_turn(bool chunked, size_t held);

  private:
    using Clock = std::chrono::steady_clock;
    struct Session {
        std::vector<int32_t> tokens;
        uint64_t bytes = 0;
        TtSessionTier tier = TtSessionTier::none;
        size_t place = 0;          // RAM record or SSD file record
        uint64_t used = 0;         // Turn of its last save or restore, for LRU
        Clock::time_point touched; // For the TTL
    };
    struct Turn {
        TtSessionTier hit = TtSessionTier::none;
        size_t restored_positions = 0, saved_positions = 0, evicted = 0, dropped = 0, expired = 0;
        uint64_t saved_bytes = 0;
        double restore_seconds = 0.0, save_seconds = 0.0, evict_seconds = 0.0;
    };
    struct Totals {
        size_t turns = 0, ram_hits = 0, ssd_hits = 0, held = 0, misses = 0, decode_only = 0, saves = 0, evicted = 0,
               dropped = 0, expired = 0;
        double restore_seconds = 0.0, save_seconds = 0.0, evict_seconds = 0.0;
    };

    void expire();
    void drop(Session &session);
    size_t free_place(TtSessionTier tier) const;
    Session *least_recent(TtSessionTier tier);
    void evict(Session &session);
    size_t count(TtSessionTier tier) const;
    std::string totals_line() const;

    TtSessionConfig config_;
    uint64_t record_bytes_ = 0;
    size_t ram_records_ = 0, ssd_records_ = 0;
    std::byte *ram_ = nullptr;
    int file_ = -1;
    std::vector<Session> sessions_;
    Turn turn_;
    Totals totals_;
};
