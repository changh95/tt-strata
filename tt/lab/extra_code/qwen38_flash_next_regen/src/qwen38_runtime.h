// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Clean 1-chip / 4-chip host runtime wrapper for `brisc_qwen38.cpp` over `TtQb2Session`.
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "qwen38_fw.h"
#include "qwen38_math.h"
#include "tt_qb2_session.h"

namespace q38rt {

inline uint32_t align64(uint32_t v) {
    return (v + 63u) & ~63u;
}

inline uint32_t pack_mcast_rect(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    return x1 | (y1 << 6) | (x0 << 12) | (y0 << 18);
}

class Qwen38Runtime {
  public:
    Qwen38Runtime() = default;
    ~Qwen38Runtime() {
        shutdown();
    }

    void open(TtFirmwareBackend backend, const char *sim_path, size_t num_chips, const uint8_t *fw_bin,
              size_t fw_size) {
        if (fw_size > TT_Q38_L1_CODE_END_ADDR) {
            throw std::runtime_error("brisc_qwen38 firmware exceeds L1 code budget");
        }
        session_.open(backend, sim_path, num_chips);
        num_chips_ = session_.num_chips();
        is_silicon_ = session_.is_silicon();
        dram_cursor_all_ = 0x100000u; // reserve low 1 MiB
        dram_cursor_ch0_ = 0x100000u;

        // Allocate descriptor slots in DRAM ch 0 up front so config points to them before boot.
        layers_dram_addr_ = alloc_dram_ch0(TT_Q38_TOTAL_LAYERS * uint32_t(sizeof(Qwen38LayerDesc)));
        global_dram_addr_ = alloc_dram_ch0(uint32_t(sizeof(Qwen38GlobalDesc)));
        ple_dram_addr_ = alloc_dram_ch0(uint32_t(sizeof(Qwen38PleDesc)));
        std::vector<uint8_t> zeros(TT_Q38_TOTAL_LAYERS * sizeof(Qwen38LayerDesc), 0u);
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.write_dram(c, 0u, layers_dram_addr_, zeros.data(), zeros.size());
            session_.write_dram(c, 0u, global_dram_addr_, zeros.data(), sizeof(Qwen38GlobalDesc));
            session_.write_dram(c, 0u, ple_dram_addr_, zeros.data(), sizeof(Qwen38PleDesc));
        }

        // Order workers per chip strictly as worker_idx = dram_ch * sub_cnt + dram_sub!
        worker_coords_.resize(num_chips_);
        coord_noc_.resize(num_chips_);
        for (size_t c = 0; c < num_chips_; ++c) {
            const TtQb2ChipGrid &g = session_.grid(c);
            const uint32_t nw = uint32_t(g.coords.size());
            if (nw == 0u || (nw % TT_Q38_DRAM_CHANNELS) != 0u || nw > TT_Q38_MAX_WORKERS) {
                throw std::runtime_error("unsupported worker count on chip");
            }
            num_workers_ = nw;
            worker_coords_[c] = g.coords;
            coord_noc_[c] = g.coords[0];
        }

        session_.hold_all_brisc();
        if (num_chips_ == 4u) {
            session_.boot_erisc1(coord_noc_.data(), TT_Q38_L1_ETH_DONE_ADDR);
        }

        const uint32_t sub_cnt = num_workers_ / TT_Q38_DRAM_CHANNELS;
        const std::vector<uint8_t> zero_sync(0x1000u, 0u); // covers CMD, STATUS, BARRIER, PHASE, ETH_DONE, ETH_TRIG
        for (size_t c = 0; c < num_chips_; ++c) {
            const TtQb2ChipGrid &g = session_.grid(c);
            session_.load_brisc_program(c, fw_bin, fw_size);
            if (g.col_runs.size() > 2u) {
                throw std::runtime_error("unsupported harvesting layout: col_runs.size() > 2");
            }

            const uint32_t g_rows = uint32_t(g.rows.size());
            const uint32_t g_cols = uint32_t(g.cols.size());
            uint32_t mcast_rect[2] = {0u, 0u};
            uint32_t mcast_cnt[2] = {0u, 0u};
            const uint32_t y_min = g.rows.front();
            const uint32_t y_max = g.rows.back();
            for (size_t r = 0; r < g.col_runs.size(); ++r) {
                const uint32_t x0 = g.col_runs[r].first;
                const uint32_t x1 = g.col_runs[r].second;
                mcast_rect[r] = pack_mcast_rect(x0, y_min, x1, y_max);
                mcast_cnt[r] = (x1 - x0 + 1u) * g_rows;
            }

            // 2D 5:5:5 DRAM-local core placement on 10x12 silicon (matches regen-qwen3.8-27b-qb2 -> 466 GB/s/chip!).
            std::vector<uint32_t> w_to_gidx(num_workers_);
            std::vector<uint32_t> w_dram_coord(num_workers_, 0u);
            std::vector<uint32_t> w_dram_noc(num_workers_, 0u);
            const bool use_2d_dram_map = (is_silicon_ && num_workers_ == 120u && g_rows == 10u && g_cols == 12u);
            if (use_2d_dram_map) {
                static constexpr uint8_t kChTiles[4][15][2] = {
                    {{0, 0},
                     {0, 1},
                     {0, 2},
                     {0, 3},
                     {0, 4},
                     {9, 0},
                     {9, 1},
                     {9, 2},
                     {9, 3},
                     {9, 4},
                     {0, 5},
                     {1, 0},
                     {1, 1},
                     {1, 2},
                     {9, 5}},
                    {{1, 3},
                     {1, 4},
                     {1, 5},
                     {2, 0},
                     {2, 1},
                     {2, 2},
                     {2, 3},
                     {2, 4},
                     {2, 5},
                     {3, 0},
                     {3, 1},
                     {3, 2},
                     {3, 3},
                     {3, 4},
                     {3, 5}},
                    {{6, 3},
                     {6, 4},
                     {6, 5},
                     {7, 0},
                     {7, 1},
                     {7, 2},
                     {7, 3},
                     {7, 4},
                     {7, 5},
                     {8, 0},
                     {8, 1},
                     {8, 2},
                     {8, 3},
                     {8, 4},
                     {8, 5}},
                    {{4, 0},
                     {4, 1},
                     {4, 2},
                     {4, 3},
                     {4, 4},
                     {4, 5},
                     {5, 0},
                     {5, 1},
                     {5, 2},
                     {5, 3},
                     {5, 4},
                     {5, 5},
                     {6, 0},
                     {6, 1},
                     {6, 2}},
                };
                for (uint32_t ch = 0u; ch < TT_Q38_DRAM_CHANNELS; ++ch) {
                    const uint32_t half_col = (ch < 4u) ? 0u : 6u;
                    const uint32_t lc = ch & 3u;
                    const uint32_t ep_x = (ch < 4u) ? 17u : 18u;
                    const uint32_t base_y = 12u + 3u * lc;
                    for (uint32_t sub = 0u; sub < 15u; ++sub) {
                        const uint32_t w = ch * 15u + sub;
                        w_to_gidx[w] = uint32_t(kChTiles[lc][sub][0]) * g_cols + half_col + kChTiles[lc][sub][1];
                        uint32_t ep_off = 0u;
                        if (sub < 5u) {
                            w_dram_noc[w] = 0u;
                            ep_off = (lc == 2u) ? 2u : 0u;
                        } else if (sub < 10u) {
                            w_dram_noc[w] = 0u;
                            ep_off = (lc == 2u) ? 0u : 2u;
                        } else {
                            w_dram_noc[w] = 1u;
                            ep_off = 1u;
                        }
                        w_dram_coord[w] = ep_x | ((base_y + ep_off) << 6);
                    }
                }
            } else {
                for (uint32_t w = 0u; w < num_workers_; ++w) {
                    w_to_gidx[w] = w;
                    const uint32_t ch = w / sub_cnt;
                    const uint32_t sub = w % sub_cnt;
                    const uint32_t tile_y = (g.coords[w] >> 6) & 0x3Fu;
                    const bool use_noc1 = is_silicon_ && (sub >= (sub_cnt * 2u) / 3u);
                    w_dram_noc[w] = use_noc1 ? 1u : 0u;
                    w_dram_coord[w] =
                        use_noc1 ? TtQb2Session::dram_noc1_coord(ch) : TtQb2Session::dram_noc0_coord(ch, tile_y);
                }
            }
            for (uint32_t w = 0u; w < num_workers_; ++w) {
                worker_coords_[c][w] = g.coords[w_to_gidx[w]];
            }
            coord_noc_[c] = worker_coords_[c][0];

            for (uint32_t w = 0u; w < num_workers_; ++w) {
                const uint32_t my_coord = worker_coords_[c][w];
                session_.write_l1(c, my_coord, TT_Q38_L1_CMD_ADDR, zero_sync.data(), zero_sync.size());
                Qwen38Config cfg{};
                cfg.chip_idx = uint32_t(c);
                cfg.num_chips = uint32_t(num_chips_);
                cfg.worker_idx = w;
                cfg.num_workers = num_workers_;
                cfg.is_silicon = is_silicon_ ? 1u : 0u;
                cfg.dram_ch = w / sub_cnt;
                cfg.dram_sub = w % sub_cnt;
                cfg.dram_noc = w_dram_noc[w];
                cfg.dram_coord = w_dram_coord[w];
                cfg.coord_noc = coord_noc_[c];
                cfg.my_noc = my_coord;
                cfg.mcast_rect[0] = mcast_rect[0];
                cfg.mcast_rect[1] = mcast_rect[1];
                cfg.mcast_count[0] = mcast_cnt[0];
                cfg.mcast_count[1] = mcast_cnt[1];
                for (uint32_t l = 0u; l < 4u; ++l) {
                    cfg.eth_coords[l] = g.eth_coords[l];
                }
                for (uint32_t ch = 0u; ch < TT_Q38_DRAM_CHANNELS; ++ch) {
                    cfg.dram_ch0_coords[ch] = TtQb2Session::dram_noc0_coord(ch, y_min);
                }
                cfg.layers_dram_addr = layers_dram_addr_;
                cfg.global_dram_addr = global_dram_addr_;
                cfg.ple_dram_addr = ple_dram_addr_;
                cfg.cast_reserve = is_silicon_ ? 0u : 0x100u;
                for (uint32_t wi = 0u; wi < num_workers_; ++wi) {
                    cfg.worker_coords[wi] = worker_coords_[c][wi];
                }
                session_.write_l1(c, my_coord, TT_Q38_L1_CONFIG_ADDR, &cfg, sizeof(cfg));
            }
        }

        cmd_seq_ = 0u;
        session_.release_all_brisc();
        running_ = true;
        // Wait for every chip's coordinator to pass boot barrier + descriptor load and publish boot sentinel.
        const auto boot_t0 = std::chrono::steady_clock::now();
        for (;;) {
            if (!is_silicon_) {
                session_.sim_clock(200000u);
            }
            bool all_booted = true;
            for (size_t c = 0; c < num_chips_; ++c) {
                if (session_.read_l1_u32(c, coord_noc_[c], TT_Q38_L1_STATUS_ADDR) != 0xB0070001u) {
                    all_booted = false;
                }
            }
            if (all_booted) {
                break;
            }
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - boot_t0).count() > 10.0) {
                throw std::runtime_error("Qwen38Runtime::open timed out waiting for BRISC boot sentinel");
            }
        }
    }

    void shutdown() {
        if (!running_) {
            return;
        }
        Qwen38Cmd stop{};
        stop.op = TT_Q38_OP_STOP;
        stop.seq = ++cmd_seq_;
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.write_l1(c, coord_noc_[c], TT_Q38_L1_CMD_ADDR + 4u, ((const uint8_t *)&stop) + 4u,
                              sizeof(stop) - 4u);
            session_.write_l1_u32(c, coord_noc_[c], TT_Q38_L1_CMD_ADDR, stop.seq);
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            if (!is_silicon_) {
                session_.sim_clock(200000u);
            }
            bool all_stopped = true;
            for (size_t c = 0; c < num_chips_; ++c) {
                if (session_.read_l1_u32(c, coord_noc_[c], TT_Q38_L1_STATUS_ADDR) != TT_Q38_OP_STOP) {
                    all_stopped = false;
                }
            }
            if (all_stopped) {
                break;
            }
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 5.0) {
                break;
            }
        }
        session_.hold_all_brisc();
        session_.stop_erisc1();
        session_.close();
        running_ = false;
    }

    uint32_t alloc_dram_all_ch(uint32_t bytes) {
        const uint32_t base = std::max(dram_cursor_all_, dram_cursor_ch0_);
        const uint64_t next = (uint64_t(base) + uint64_t(bytes) + 63ull) & ~63ull;
        if (next > 0xF8000000ull) { // 3.875 GiB/ch = 31.0 GiB/chip safe cap
            throw std::runtime_error("DRAM all-channel allocation exceeds 31.0 GiB/chip safe cap");
        }
        dram_cursor_all_ = uint32_t(next);
        dram_cursor_ch0_ = uint32_t(next);
        return base;
    }

    uint32_t alloc_dram_ch0(uint32_t bytes) {
        const uint32_t base = dram_cursor_ch0_;
        const uint64_t next = (uint64_t(base) + uint64_t(bytes) + 63ull) & ~63ull;
        if (next > 0xF8000000ull) {
            throw std::runtime_error("DRAM ch0 allocation exceeds 31.0 GiB/chip safe cap");
        }
        dram_cursor_ch0_ = uint32_t(next);
        return base;
    }

    // Upload worker-sharded matrix strips [chip][total_strips * raw_sb] across all 8 DRAM channels (64B-aligned
    // stride).
    Qwen38MatDesc upload_mat_strips(uint32_t cols, uint32_t total_strips, uint32_t wfmt,
                                    const std::vector<const uint8_t *> &chip_strips) {
        const uint32_t raw_sb =
            (wfmt == TT_Q38_WFMT_BFP4) ? (cols * 9u) : (wfmt == TT_Q38_WFMT_BFP8 ? (cols * 17u) : (cols * 32u));
        const uint32_t sb = align64(raw_sb);
        const uint32_t sub_cnt = num_workers_ / TT_Q38_DRAM_CHANNELS;
        const uint32_t max_s = (total_strips + num_workers_ - 1u) / num_workers_;
        const uint32_t ch_bytes = sub_cnt * max_s * sb;
        const uint32_t base = alloc_dram_all_ch(ch_bytes);

        std::vector<uint8_t> ch_buf(ch_bytes, 0u);
        for (size_t c = 0; c < num_chips_; ++c) {
            for (uint32_t ch = 0u; ch < TT_Q38_DRAM_CHANNELS; ++ch) {
                std::fill(ch_buf.begin(), ch_buf.end(), 0u);
                for (uint32_t sub = 0u; sub < sub_cnt; ++sub) {
                    const uint32_t w = ch * sub_cnt + sub;
                    uint32_t s0 = 0u;
                    uint32_t s1 = 0u;
                    q38_strip_range(total_strips, w, num_workers_, s0, s1);
                    for (uint32_t s = s0; s < s1; ++s) {
                        std::memcpy(ch_buf.data() + size_t(sub * max_s + (s - s0)) * sb,
                                    chip_strips[c] + size_t(s) * raw_sb, raw_sb);
                    }
                }
                session_.write_dram(c, ch, base, ch_buf.data(), ch_buf.size());
            }
        }
        return Qwen38MatDesc{base, cols, total_strips, wfmt, sb, max_s};
    }

    void write_descriptors(size_t c, const Qwen38LayerDesc *layers, const Qwen38GlobalDesc &gd,
                           const Qwen38PleDesc &ple) {
        session_.write_dram(c, 0u, layers_dram_addr_, layers, TT_Q38_TOTAL_LAYERS * sizeof(Qwen38LayerDesc));
        session_.write_dram(c, 0u, global_dram_addr_, &gd, sizeof(gd));
        session_.write_dram(c, 0u, ple_dram_addr_, &ple, sizeof(ple));
    }

    void run_cmd(Qwen38Cmd cmd, std::vector<Qwen38Status> &statuses, double timeout_s = 120.0) {
        ++cmd_seq_;
        while (cmd_seq_ == 0u || cmd_seq_ == 0xB0070001u || cmd_seq_ == TT_Q38_OP_STOP) {
            ++cmd_seq_;
        }
        cmd.seq = cmd_seq_;
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.write_l1(c, coord_noc_[c], TT_Q38_L1_CMD_ADDR + 4u, ((const uint8_t *)&cmd) + 4u,
                              sizeof(cmd) - 4u);
        }
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.write_l1_u32(c, coord_noc_[c], TT_Q38_L1_CMD_ADDR, cmd.seq);
        }

        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            if (!is_silicon_) {
                session_.sim_clock(500000u);
            }
            bool all_done = true;
            for (size_t c = 0; c < num_chips_; ++c) {
                if (session_.read_l1_u32(c, coord_noc_[c], TT_Q38_L1_STATUS_ADDR) != cmd.seq) {
                    all_done = false;
                }
            }
            if (all_done) {
                break;
            }
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s) {
                for (size_t c = 0; c < num_chips_; ++c) {
                    const uint32_t bar = session_.read_l1_u32(c, coord_noc_[c], TT_Q38_L1_BARRIER_ADDR);
                    const uint32_t ph = session_.read_l1_u32(c, coord_noc_[c], TT_Q38_L1_PHASE_ADDR);
                    const uint32_t st_seq = session_.read_l1_u32(c, coord_noc_[c], TT_Q38_L1_STATUS_ADDR);
                    const uint32_t e0 = session_.read_l1_u32(c, coord_noc_[c], TT_Q38_L1_ETH_DONE_ADDR);
                    const uint32_t e1 = session_.read_l1_u32(c, coord_noc_[c], TT_Q38_L1_ETH_DONE_ADDR + 16u);
                    const uint32_t e2 = session_.read_l1_u32(c, coord_noc_[c], TT_Q38_L1_ETH_DONE_ADDR + 32u);
                    const uint32_t e3 = session_.read_l1_u32(c, coord_noc_[c], TT_Q38_L1_ETH_DONE_ADDR + 48u);
                    std::fprintf(stderr, "  TIMEOUT chip%zu: cmd_seq=%u done=%u bar=%u ph=%u eth=[%u,%u,%u,%u]\n", c,
                                 cmd.seq, st_seq, bar, ph, e0, e1, e2, e3);
                }
                throw std::runtime_error("Qwen38Runtime::run_cmd timed out (op=" + std::to_string(cmd.op) +
                                         " pos=" + std::to_string(cmd.pos) + ")");
            }
        }
        statuses.resize(num_chips_);
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.read_l1(c, coord_noc_[c], TT_Q38_L1_STATUS_ADDR, &statuses[c], sizeof(Qwen38Status));
        }
    }

    TtQb2Session &session() {
        return session_;
    }
    size_t num_chips() const {
        return num_chips_;
    }
    uint32_t num_workers() const {
        return num_workers_;
    }
    uint32_t coord_noc(size_t c) const {
        return coord_noc_[c];
    }
    uint32_t dram_used_mb() const {
        return uint32_t((uint64_t(std::max(dram_cursor_all_, dram_cursor_ch0_)) * 8ull) / (1024ull * 1024ull));
    }

  private:
    TtQb2Session session_{};
    size_t num_chips_ = 0u;
    uint32_t num_workers_ = 0u;
    bool is_silicon_ = false;
    bool running_ = false;
    uint32_t cmd_seq_ = 0u;
    uint32_t dram_cursor_all_ = 0u;
    uint32_t dram_cursor_ch0_ = 0u;
    uint32_t layers_dram_addr_ = 0u;
    uint32_t global_dram_addr_ = 0u;
    uint32_t ple_dram_addr_ = 0u;
    std::vector<std::vector<uint32_t>> worker_coords_;
    std::vector<uint32_t> coord_noc_;
};

} // namespace q38rt
