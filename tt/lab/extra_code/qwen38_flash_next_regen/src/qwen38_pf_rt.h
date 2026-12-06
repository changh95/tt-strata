// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host runtime for Track 3 dedicated single-copy TP4 prefill firmware
// (`_out/brisc_qwen38_prefill.inc` + co-resident `_out/trisc{0,1,2}_pf.inc` @ TT_MM_Q27_LAYOUT).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "qwen38_pf_fw.h"
#include "tt_qb2_session.h"

namespace q38pf_rt {

inline uint32_t align64(uint32_t v) {
    return (v + 63u) & ~63u;
}

inline uint32_t pack_mcast_rect(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    return x1 | (y1 << 6) | (x0 << 12) | (y0 << 18);
}

class Qwen38PfRuntime {
  public:
    Qwen38PfRuntime() = default;
    ~Qwen38PfRuntime() {
        shutdown();
    }

    void open(TtFirmwareBackend backend, const char *sim_path, size_t num_chips, const uint8_t *brisc_bin,
              size_t brisc_size, const uint8_t *tr0_bin, size_t tr0_size, const uint8_t *tr1_bin, size_t tr1_size,
              const uint8_t *tr2_bin, size_t tr2_size) {
        session_.open(backend, sim_path, num_chips);
        dram_cursor_all_ = 0x100000u;
        dram_cursor_ch0_ = 0x100000u;
        boot_on_current_session(brisc_bin, brisc_size, tr0_bin, tr0_size, tr1_bin, tr1_size, tr2_bin, tr2_size, true);
    }

    void reattach_and_boot(TtQb2Session &src, uint32_t cursor_all, uint32_t cursor_ch0, const uint8_t *brisc_bin,
                           size_t brisc_size, const uint8_t *tr0_bin, size_t tr0_size, const uint8_t *tr1_bin,
                           size_t tr1_size, const uint8_t *tr2_bin, size_t tr2_size) {
        session_.swap(src);
        dram_cursor_all_ = cursor_all;
        dram_cursor_ch0_ = cursor_ch0;
        boot_on_current_session(brisc_bin, brisc_size, tr0_bin, tr0_size, tr1_bin, tr1_size, tr2_bin, tr2_size, false);
    }

    void boot_on_current_session(const uint8_t *brisc_bin, size_t brisc_size, const uint8_t *tr0_bin, size_t tr0_size,
                                 const uint8_t *tr1_bin, size_t tr1_size, const uint8_t *tr2_bin, size_t tr2_size,
                                 bool alloc_desc) {
        if (brisc_size + 2048u > TT_PF_L1_CODE_END_ADDR) {
            throw std::runtime_error("brisc_qwen38_prefill firmware exceeds 160 KB code+bss budget");
        }
        if (tr0_size > TT_MM_TRISC_SLOT_BYTES - 32u || tr1_size > TT_MM_TRISC_SLOT_BYTES - 32u ||
            tr2_size > TT_MM_TRISC_SLOT_BYTES - 32u) {
            throw std::runtime_error("TRISC prefill image exceeds 16 KB slot budget");
        }
        num_chips_ = session_.num_chips();
        is_silicon_ = session_.is_silicon();
        auto parse_env_u32 = [](const char *name, uint32_t def_val) -> uint32_t {
            if (const char *v = std::getenv(name)) {
                char *end = nullptr;
                const unsigned long parsed = std::strtoul(v, &end, 10);
                if (end && end != v && *end == '\0') {
                    return uint32_t(parsed);
                }
            }
            return def_val;
        };
        prefill_aiclk_mhz_ = parse_env_u32("TT_Q38_PREFILL_AICLK", session_.is_p300_card() ? 1150u : 0u);
        dvfs_min_toks_ = parse_env_u32("TT_Q38_DVFS_MIN_TOKS", 129u);
        if (alloc_desc) {

        layers_dram_addr_ = alloc_dram_ch0(TT_Q38_TOTAL_LAYERS * uint32_t(sizeof(PfLayerDesc)));
        global_dram_addr_ = alloc_dram_ch0(uint32_t(sizeof(PfGlobalDesc)));
        ple_dram_addr_ = alloc_dram_ch0(uint32_t(sizeof(PfPleDesc)));
        scratch_dram_addr_ = alloc_dram_ch0(uint32_t(sizeof(PfScratchDesc)));
        std::vector<uint8_t> zeros(TT_Q38_TOTAL_LAYERS * sizeof(PfLayerDesc), 0u);
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.write_dram(c, 0u, layers_dram_addr_, zeros.data(), zeros.size());
            session_.write_dram(c, 0u, global_dram_addr_, zeros.data(), sizeof(PfGlobalDesc));
            session_.write_dram(c, 0u, ple_dram_addr_, zeros.data(), sizeof(PfPleDesc));
            session_.write_dram(c, 0u, scratch_dram_addr_, zeros.data(), sizeof(PfScratchDesc));
        }
        }

        boot_prefill_image(brisc_bin, brisc_size, tr0_bin, tr0_size, tr1_bin, tr1_size, tr2_bin, tr2_size);
    }

    void boot_prefill_image(const uint8_t *brisc_bin, size_t brisc_size, const uint8_t *tr0_bin, size_t tr0_size,
                            const uint8_t *tr1_bin, size_t tr1_size, const uint8_t *tr2_bin, size_t tr2_size) {
        std::vector<uint32_t> root_coords(num_chips_, 0u);
        for (size_t c = 0; c < num_chips_; ++c) {
            root_coords[c] = session_.pcie_root_coord(c);
        }
        std::vector<std::vector<uint32_t>> all_coords(num_chips_);
        std::vector<std::vector<uint8_t>> all_cfgs(num_chips_);

        for (size_t c = 0; c < num_chips_; ++c) {
            const TtQb2ChipGrid &g = session_.grid(c);
            if (g.col_runs.size() > 2u) {
                throw std::runtime_error("unsupported harvesting layout: col_runs.size() > 2");
            }
            const uint32_t g_rows = uint32_t(g.rows.size());
            const uint32_t g_cols = uint32_t(g.cols.size());
            const uint32_t n_cores = g_rows * g_cols;
            if (n_cores > TT_PF_MAX_CORES) {
                throw std::runtime_error("chip core count exceeds TT_PF_MAX_CORES");
            }
            const uint32_t y_min = g.rows.front();
            const uint32_t y_max = g.rows.back();
            const uint32_t root = root_coords[c];

            uint32_t mcast_rect[2] = {0u, 0u};
            uint32_t mcast_cnt[2] = {0u, 0u};
            for (size_t r = 0; r < g.col_runs.size(); ++r) {
                const uint32_t x0 = g.col_runs[r].first;
                const uint32_t x1 = g.col_runs[r].second;
                mcast_rect[r] = pack_mcast_rect(x0, y_min, x1, y_max);
                mcast_cnt[r] = (x1 - x0 + 1u) * g_rows;
            }

            grid_rows_ = g_rows;
            grid_cols_ = g_cols;
            num_cores_ = n_cores;
            all_coords[c].reserve(n_cores);
            all_cfgs[c].resize(size_t(n_cores) * sizeof(PfConfig));

            for (uint32_t r = 0u; r < g_rows; ++r) {
                const uint32_t y = g.rows[r];
                const uint32_t a_sender = g.cols[r % g_cols] | (y << 6);
                for (uint32_t col = 0u; col < g_cols; ++col) {
                    const uint32_t x = g.cols[col];
                    const uint32_t coord = x | (y << 6);
                    const uint32_t ci = r * g_cols + col;
                    const uint32_t w_sender = x | (g.rows[(col + g_rows / 2u) % g_rows] << 6);

                    PfConfig cfg{};
                    cfg.chip_idx = uint32_t(c);
                    cfg.num_chips = uint32_t(num_chips_);
                    cfg.core_idx = ci;
                    cfg.num_cores = n_cores;
                    cfg.grid_rows = g_rows;
                    cfg.grid_cols = g_cols;
                    cfg.row = r;
                    cfg.col = col;
                    cfg.is_root = (coord == root) ? 1u : 0u;
                    cfg.is_silicon = is_silicon_ ? 1u : 0u;
                    cfg.my_noc0 = coord;
                    cfg.root_noc0 = root;
                    cfg.a_sender = a_sender;
                    cfg.w_sender = w_sender;
                    if (a_sender == coord && g_cols > 1u) {
                        uint32_t ri = 0u;
                        for (const auto &[rx0, rx1] : g.col_runs) {
                            if (rx0 == rx1 && rx0 == x) {
                                continue;
                            }
                            if (ri < 4u) {
                                cfg.a_rects[ri++] = pack_mcast_rect(rx0, y, rx1, y);
                            }
                        }
                    }
                    if (w_sender == coord && g_rows > 1u) {
                        // NoC 1 multicast rect down column x (y_max -> y_min in NoC1 coords!).
                        cfg.w_rect = (x << 12) | (y_max << 18) | x | (y_min << 6);
                    }
                    cfg.mcast_rect[0] = mcast_rect[0];
                    cfg.mcast_rect[1] = mcast_rect[1];
                    cfg.mcast_count[0] = mcast_cnt[0];
                    cfg.mcast_count[1] = mcast_cnt[1];
                    if (g_rows == 10u && g_cols == 12u) {
                        const uint32_t c0 = (col >> 2) << 2;
                        uint32_t ri = 0u, rx0 = g.cols[c0], rx1 = rx0;
                        for (uint32_t k = 1u; k < 4u; ++k) {
                            const uint32_t xk = g.cols[c0 + k];
                            if (xk == rx1 + 1u) {
                                rx1 = xk;
                            } else {
                                if (ri < 2u) cfg.gr_rect[ri++] = pack_mcast_rect(rx0, y_min, rx1, y_max);
                                rx0 = rx1 = xk;
                            }
                        }
                        if (ri < 2u) cfg.gr_rect[ri++] = pack_mcast_rect(rx0, y_min, rx1, y_max);
                    } else {
                        cfg.gr_rect[0] = mcast_rect[0];
                        cfg.gr_rect[1] = mcast_rect[1];
                    }
                    cfg.cast_reserve = is_silicon_ ? 0u : 0x100u;
                    for (uint32_t l = 0u; l < TT_QB2_ETH_LANES; ++l) {
                        cfg.eth_coords[l] = g.eth_coords[l];
                    }
                    for (uint32_t ch = 0u; ch < TT_PF_DRAM_CHANNELS; ++ch) {
                        const uint32_t dx = (ch < 4u) ? 17u : 18u;
                        const uint32_t by = 12u + 3u * (ch & 3u);
                        const uint32_t e0 = (uint32_t(r) + uint32_t(c) + ch) % 3u;
                        const uint32_t e1 = (e0 + 1u) % 3u;
                        cfg.dram_noc0[ch] = dx | ((by + e0) << 6);
                        cfg.dram_noc1[ch] = dx | ((by + e1) << 6);
                    }
                    cfg.layers_dram_addr = layers_dram_addr_;
                    cfg.global_dram_addr = global_dram_addr_;
                    cfg.ple_dram_addr = ple_dram_addr_;
                    cfg.scratch_dram_addr = scratch_dram_addr_;
                    for (uint32_t k = 0u; k < n_cores; ++k) {
                        cfg.core_coords[k] = g.coords[k];
                    }
                    all_coords[c].push_back(coord);
                    std::memcpy(all_cfgs[c].data() + size_t(ci) * sizeof(PfConfig), &cfg, sizeof(PfConfig));
                }
            }
        }

        cmd_seq_ = 0u;
        session_.fast_boot_image(brisc_bin, brisc_size, TT_PF_L1_CMD_ADDR, TT_PF_L1_ARENA_ADDR - TT_PF_L1_CMD_ADDR,
                                 TT_PF_L1_CONFIG_ADDR, sizeof(PfConfig), all_coords, all_cfgs, 0u, 0u, 0u,
                                 (num_chips_ == 4u) ? root_coords.data() : nullptr, TT_PF_L1_ETH_DONE_ADDR,
                                 TT_MM_TRISC0_ADDR, tr0_bin, tr0_size, TT_MM_TRISC1_ADDR, tr1_bin, tr1_size,
                                 TT_MM_TRISC2_ADDR, tr2_bin, tr2_size);
        running_ = true;

        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            if (!is_silicon_) {
                session_.sim_clock(300000u);
            }
            bool all_booted = true;
            for (size_t c = 0; c < num_chips_; ++c) {
                if (session_.read_root_l1_u32(c, TT_PF_L1_STATUS_ADDR) != 0xB0079F01u) {
                    all_booted = false;
                }
            }
            if (all_booted) {
                break;
            }
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 15.0) {
                throw std::runtime_error("Qwen38PfRuntime timed out waiting for prefill boot sentinel");
            }
        }
    }

    // Park TRISC0/1/2 cleanly and stop BRISC (leaves TtQb2Session + GDDR6 weights/states intact for firmware switch!).
    void park_prefill_image(bool stop_erisc = true, bool throw_on_timeout = true) {
        if (!running_) {
            return;
        }
        PfCmd stop{};
        stop.op = TT_PF_OP_STOP;
        do {
            ++cmd_seq_;
        } while (cmd_seq_ == 0u || cmd_seq_ == 0xB0079F01u || cmd_seq_ == TT_PF_OP_STOP);
        stop.seq = cmd_seq_;
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.write_root_l1(c, TT_PF_L1_CMD_ADDR + 4u, ((const uint8_t *)&stop) + 4u, sizeof(stop) - 4u);
            session_.write_root_l1_u32(c, TT_PF_L1_CMD_ADDR, stop.seq);
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            if (!is_silicon_) {
                session_.sim_clock(300000u);
            }
            bool done = true;
            for (size_t c = 0; c < num_chips_; ++c) {
                if (session_.read_root_l1_u32(c, TT_PF_L1_STATUS_ADDR) != TT_PF_OP_STOP) {
                    done = false;
                }
            }
            if (done) {
                break;
            }
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 5.0) {
                session_.hold_all_brisc();
                if (stop_erisc) session_.stop_erisc1();
                running_ = false;
                if (throw_on_timeout) {
                    throw std::runtime_error("park_prefill_image timed out waiting for TT_PF_OP_STOP");
                }
                std::fprintf(stderr, "warning: park_prefill_image timed out waiting for TT_PF_OP_STOP\n");
                return;
            }
        }
        session_.hold_all_brisc();
        if (stop_erisc) {
            session_.stop_erisc1();
        }
        running_ = false;
    }

    void shutdown() {
        try {
            session_.apply_dvfs(0u, false);
        } catch (...) {
        }
        park_prefill_image(true, false);
        session_.close();
    }

    uint32_t alloc_dram_all_ch(uint32_t bytes) {
        const uint32_t base = std::max(dram_cursor_all_, dram_cursor_ch0_);
        const uint64_t next = (uint64_t(base) + uint64_t(bytes) + 63ull) & ~63ull;
        if (next > 0xF8000000ull) {
            throw std::runtime_error("prefill DRAM all-channel allocation exceeds 31.0 GiB/chip");
        }
        dram_cursor_all_ = uint32_t(next);
        dram_cursor_ch0_ = uint32_t(next);
        return base;
    }

    uint32_t alloc_dram_ch0(uint32_t bytes) {
        const uint32_t base = dram_cursor_ch0_;
        const uint64_t next = (uint64_t(base) + uint64_t(bytes) + 63ull) & ~63ull;
        if (next > 0xF8000000ull) {
            throw std::runtime_error("prefill DRAM ch0 allocation exceeds 31.0 GiB/chip");
        }
        dram_cursor_ch0_ = uint32_t(next);
        return base;
    }

    void write_descriptors(size_t c, const PfLayerDesc *layers, const PfGlobalDesc &gd, const PfPleDesc &ple,
                           const PfScratchDesc &sc) {
        session_.write_dram(c, 0u, layers_dram_addr_, layers, TT_Q38_TOTAL_LAYERS * sizeof(PfLayerDesc));
        session_.write_dram(c, 0u, global_dram_addr_, &gd, sizeof(gd));
        session_.write_dram(c, 0u, ple_dram_addr_, &ple, sizeof(ple));
        session_.write_dram(c, 0u, scratch_dram_addr_, &sc, sizeof(sc));
        // Flush BAR4 WC posted writes across all 8 DRAM channels before any BAR0 UC start_cmd!
        uint32_t dummy = 0u;
        session_.read_dram(c, 0u, scratch_dram_addr_ + uint32_t(sizeof(sc)) - 4u, &dummy, 4u);
        for (uint32_t ch = 1u; ch < 8u; ++ch)
            session_.read_dram(c, ch, 0x100000u, &dummy, 4u);
    }

    uint32_t start_cmd(PfCmd cmd) {
        if (cmd.op == TT_PF_OP_FORWARD_CHUNK) {
            const uint32_t want_mhz = (cmd.seq_len >= dvfs_min_toks_) ? prefill_aiclk_mhz_ : 0u;
            session_.apply_dvfs(want_mhz, /*wait_settled=*/true);
        }
        ++cmd_seq_;
        while (cmd_seq_ == 0u || cmd_seq_ == 0xB0079F01u || cmd_seq_ == TT_PF_OP_STOP) {
            ++cmd_seq_;
        }
        cmd.seq = cmd_seq_;
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.write_root_l1(c, TT_PF_L1_CMD_ADDR + 4u, ((const uint8_t *)&cmd) + 4u, sizeof(cmd) - 4u);
        }
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.write_root_l1_u32(c, TT_PF_L1_CMD_ADDR, cmd.seq);
        }
        return cmd.seq;
    }

    void wait_cmd(uint32_t seq, uint32_t op, std::vector<PfStatus> &statuses, double timeout_s = 60.0) {
        const auto t0 = std::chrono::steady_clock::now();
        const bool long_op = is_silicon_ && (op == TT_PF_OP_FORWARD_CHUNK);
        for (;;) {
            if (!is_silicon_) {
                session_.sim_clock(500000u);
            } else if (long_op) {
                std::this_thread::sleep_for(std::chrono::microseconds(10));
            }
            bool done = (session_.read_root_l1_u32(0u, TT_PF_L1_STATUS_ADDR) == seq);
            if (done) {
                for (size_t c = 1; c < num_chips_; ++c) {
                    if (session_.read_root_l1_u32(c, TT_PF_L1_STATUS_ADDR) != seq) {
                        done = false;
                        break;
                    }
                }
            }
            if (done) {
                break;
            }
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s) {
                for (size_t c = 0; c < num_chips_; ++c) {
                    const uint32_t st_s = session_.read_root_l1_u32(c, TT_PF_L1_STATUS_ADDR);
                    const uint32_t ph = session_.read_root_l1_u32(c, TT_PF_L1_PHASE_ADDR);
                    const uint32_t bar = session_.read_root_l1_u32(c, TT_PF_L1_BARRIER_ADDR);
                    std::fprintf(stderr, "  PF TIMEOUT chip%zu: op=%u seq=%u done=%u phase=%u bar=%u\n", c, op,
                                 seq, st_s, ph, bar);
                }
                throw std::runtime_error("Qwen38PfRuntime::run_cmd timed out (op=" + std::to_string(op) + ")");
            }
        }
        statuses.resize(num_chips_);
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.read_root_l1(c, TT_PF_L1_STATUS_ADDR, &statuses[c], sizeof(PfStatus));
        }
    }

    void run_cmd(PfCmd cmd, std::vector<PfStatus> &statuses, double timeout_s = 60.0) {
        const uint32_t seq = start_cmd(cmd);
        wait_cmd(seq, cmd.op, statuses, timeout_s);
    }

    uint32_t dram_used_mb() const {
        return uint32_t((uint64_t(std::max(dram_cursor_all_, dram_cursor_ch0_)) * 8ull) / (1024ull * 1024ull));
    }
    uint32_t dram_cursor_all() const {
        return dram_cursor_all_;
    }
    uint32_t dram_cursor_ch0() const {
        return dram_cursor_ch0_;
    }

    TtQb2Session &session() {
        return session_;
    }
    size_t num_chips() const {
        return num_chips_;
    }
    uint32_t num_cores() const {
        return num_cores_;
    }
    bool is_silicon() const {
        return is_silicon_;
    }

  private:
    TtQb2Session session_{};
    size_t num_chips_ = 0u;
    uint32_t grid_rows_ = 0u;
    uint32_t grid_cols_ = 0u;
    uint32_t num_cores_ = 0u;
    bool is_silicon_ = false;
    uint32_t prefill_aiclk_mhz_ = 0u;
    uint32_t dvfs_min_toks_ = 129u;
    bool running_ = false;
    uint32_t cmd_seq_ = 0u;
    uint32_t dram_cursor_all_ = 0u;
    uint32_t dram_cursor_ch0_ = 0u;
    uint32_t layers_dram_addr_ = 0u;
    uint32_t global_dram_addr_ = 0u;
    uint32_t ple_dram_addr_ = 0u;
    uint32_t scratch_dram_addr_ = 0u;
};

} // namespace q38pf_rt
