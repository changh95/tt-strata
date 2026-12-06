// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host runtime for Track 1 dedicated B=1 decode firmware (`_out/brisc_qwen38_decode.inc`).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "qwen38_dec_fw.h"
#include "tt_qb2_session.h"

namespace q38dec_rt {

inline uint32_t align64(uint32_t v) {
    return (v + 63u) & ~63u;
}

inline uint32_t pack_mcast_rect(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    return x1 | (y1 << 6) | (x0 << 12) | (y0 << 18);
}

inline uint32_t dram_tile_dist(uint32_t ch, uint32_t x, uint32_t y) {
    static constexpr uint32_t kEpRows[12] = {0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6};
    const uint32_t first = 3u * (ch % 4u);
    uint32_t best_dy = 99u;
    for (uint32_t ep = first; ep < first + 3u; ++ep) {
        const uint32_t r = kEpRows[ep];
        const uint32_t dy = (r >= y) ? (r - y) : (y - r);
        if (dy < best_dy) {
            best_dy = dy;
        }
    }
    const bool right_bank = (ch >= 4u);
    const bool right_col = (x >= 10u);
    const uint32_t side_pen = (right_bank == right_col) ? 0u : 12u;
    return best_dy * 2u + side_pen;
}

class Qwen38DecRuntime {
  public:
    Qwen38DecRuntime() = default;
    ~Qwen38DecRuntime() {
        shutdown();
    }

    void open(TtFirmwareBackend backend, const char *sim_path, size_t num_chips, const uint8_t *fw_bin,
              size_t fw_size) {
        session_.open(backend, sim_path, num_chips);
        dram_cursor_all_ = 0x100000u;
        dram_cursor_ch0_ = 0x100000u;
        boot_on_current_session(fw_bin, fw_size);
    }

    void open_attached(TtQb2Session &src, uint32_t cursor_all, uint32_t cursor_ch0, const uint8_t *fw_bin,
                       size_t fw_size) {
        session_.swap(src);
        dram_cursor_all_ = cursor_all;
        dram_cursor_ch0_ = cursor_ch0;
        boot_on_current_session(fw_bin, fw_size);
    }

    void detach(TtQb2Session &dst) {
        stop_brisc_only();
        session_.swap(dst);
    }

    void boot_on_current_session(const uint8_t *fw_bin, size_t fw_size) {
        if (fw_size > TT_DEC_L1_CODE_END_ADDR) {
            throw std::runtime_error("brisc_qwen38_decode firmware exceeds 160 KB code budget");
        }
        num_chips_ = session_.num_chips();
        is_silicon_ = session_.is_silicon();

        layers_dram_addr_ = alloc_dram_ch0(TT_Q38_TOTAL_LAYERS * uint32_t(sizeof(DecLayerDesc)));
        global_dram_addr_ = alloc_dram_ch0(uint32_t(sizeof(DecGlobalDesc)));
        ple_dram_addr_ = alloc_dram_ch0(uint32_t(sizeof(DecPleDesc)));
        std::vector<uint8_t> zeros(TT_Q38_TOTAL_LAYERS * sizeof(DecLayerDesc), 0u);
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.write_dram(c, 0u, layers_dram_addr_, zeros.data(), zeros.size());
            session_.write_dram(c, 0u, global_dram_addr_, zeros.data(), sizeof(DecGlobalDesc));
            session_.write_dram(c, 0u, ple_dram_addr_, zeros.data(), sizeof(DecPleDesc));
        }

        lead_coords_.resize(num_chips_);
        helper_coords_.resize(num_chips_);
        std::vector<std::vector<uint32_t>> all_coords(num_chips_);
        std::vector<std::vector<uint8_t>> all_cfgs(num_chips_);

        for (size_t c = 0; c < num_chips_; ++c) {
            const TtQb2ChipGrid &g = session_.grid(c);
            if (g.col_runs.size() > 2u) {
                throw std::runtime_error("unsupported harvesting layout: col_runs.size() > 2");
            }
            const uint32_t root = session_.pcie_root_coord(c);
            const uint32_t root_x = root & 63u;
            const uint32_t g_rows = uint32_t(g.rows.size());
            const uint32_t y_min = g.rows.front();
            const uint32_t y_max = g.rows.back();

            uint32_t mcast_rect[2] = {0u, 0u};
            uint32_t mcast_cnt[2] = {0u, 0u};
            for (size_t r = 0; r < g.col_runs.size(); ++r) {
                const uint32_t x0 = g.col_runs[r].first;
                const uint32_t x1 = g.col_runs[r].second;
                mcast_rect[r] = pack_mcast_rect(x0, y_min, x1, y_max);
                mcast_cnt[r] = (x1 - x0 + 1u) * g_rows;
            }

            // Pick leads: Lead 0 = pcie_root_coord(c); on silicon Leads 1..7 on root_x rows 3..9.
            std::vector<uint32_t> leads;
            std::vector<uint32_t> avail_helpers;
            leads.push_back(root);
            const uint32_t target_leads = (g.coords.size() >= 120u) ? 8u : 1u;
            for (uint32_t coord : g.coords) {
                if (coord == root) {
                    continue;
                }
                const uint32_t x = coord & 63u;
                const uint32_t y = coord >> 6;
                if (leads.size() < target_leads && x == root_x && y >= 3u && y <= 9u) {
                    leads.push_back(coord);
                } else {
                    avail_helpers.push_back(coord);
                }
            }
            if (leads.size() != target_leads) {
                throw std::runtime_error("failed to place decode leads on PCIe column");
            }

            // Assign helpers to channels so helper_idx % 8 reads its nearest DRAM channel.
            const uint32_t nh = uint32_t(avail_helpers.size());
            std::vector<uint32_t> helpers(nh, 0u);
            if (nh % 8u == 0u) {
                const uint32_t per_ch = nh / 8u;
                std::vector<bool> used(nh, false);
                for (uint32_t sub = 0u; sub < per_ch; ++sub) {
                    for (uint32_t ch = 0u; ch < 8u; ++ch) {
                        uint32_t best_i = 0u;
                        uint32_t best_d = 0xFFFFFFFFu;
                        for (uint32_t i = 0u; i < nh; ++i) {
                            if (used[i]) {
                                continue;
                            }
                            const uint32_t d = dram_tile_dist(ch, avail_helpers[i] & 63u, avail_helpers[i] >> 6);
                            if (d < best_d) {
                                best_d = d;
                                best_i = i;
                            }
                        }
                        used[best_i] = true;
                        helpers[sub * 8u + ch] = avail_helpers[best_i];
                    }
                }
            } else {
                helpers = avail_helpers;
            }

            lead_coords_[c] = leads;
            helper_coords_[c] = helpers;
            num_leads_ = uint32_t(leads.size());
            num_helpers_ = nh;
            num_cores_ = num_leads_ + num_helpers_;
            all_coords[c].reserve(num_cores_);
            all_cfgs[c].resize(size_t(num_cores_) * sizeof(DecConfig));

            auto pack_core_cfg = [&](uint32_t core_idx, uint32_t coord, bool is_lead, uint32_t helper_idx) {
                DecConfig cfg{};
                cfg.chip_idx = uint32_t(c);
                cfg.num_chips = uint32_t(num_chips_);
                cfg.core_idx = core_idx;
                cfg.num_cores = num_cores_;
                cfg.num_leads = num_leads_;
                cfg.num_helpers = num_helpers_;
                cfg.is_lead = is_lead ? 1u : 0u;
                cfg.helper_idx = helper_idx;
                cfg.is_silicon = is_silicon_ ? 1u : 0u;
                cfg.my_noc0 = coord;
                cfg.root_noc0 = root;
                cfg.cast_reserve = is_silicon_ ? 0u : 0x100u;
                cfg.mcast_rect[0] = mcast_rect[0];
                cfg.mcast_rect[1] = mcast_rect[1];
                cfg.mcast_count[0] = mcast_cnt[0];
                cfg.mcast_count[1] = mcast_cnt[1];
                const uint32_t ty = coord >> 6;
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    cfg.dram_coord[ch] = TtQb2Session::dram_nearest_coord(ch, ty);
                }
                for (size_t p = 0; p < num_chips_; ++p) {
                    const uint64_t pb = session_.peer_bar(c, p);
                    cfg.peer_bar_lo[p] = uint32_t(pb);
                    cfg.peer_bar_hi[p] = uint32_t(pb >> 32);
                }
                cfg.layers_dram_addr = layers_dram_addr_;
                cfg.global_dram_addr = global_dram_addr_;
                cfg.ple_dram_addr = ple_dram_addr_;
                for (uint32_t i = 0u; i < num_leads_; ++i) {
                    cfg.lead_coords[i] = leads[i];
                }
                for (uint32_t i = 0u; i < num_helpers_; ++i) {
                    cfg.helper_coords[i] = helpers[i];
                }
                all_coords[c].push_back(coord);
                std::memcpy(all_cfgs[c].data() + size_t(core_idx) * sizeof(DecConfig), &cfg, sizeof(DecConfig));
            };

            for (uint32_t i = 0u; i < num_leads_; ++i) {
                pack_core_cfg(i, leads[i], true, 0u);
            }
            for (uint32_t i = 0u; i < num_helpers_; ++i) {
                pack_core_cfg(num_leads_ + i, helpers[i], false, i);
            }
        }

        cmd_seq_ = 0u;
        session_.fast_boot_image(fw_bin, fw_size, TT_DEC_L1_CMD_ADDR, TT_DEC_L1_GR_NORM_ADDR - TT_DEC_L1_CMD_ADDR,
                                 TT_DEC_L1_CONFIG_ADDR, sizeof(DecConfig), all_coords, all_cfgs, 0u, 0u,
                                 TT_DEC_L1_PLE_SEQ_ADDR);
        running_ = true;

        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            if (!is_silicon_) {
                session_.sim_clock(200000u);
            }
            bool all_booted = true;
            for (size_t c = 0; c < num_chips_; ++c) {
                if (session_.read_root_l1_u32(c, TT_DEC_L1_STATUS_ADDR) != 0xB007DEC1u) {
                    all_booted = false;
                }
            }
            if (all_booted) {
                break;
            }
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 10.0) {
                throw std::runtime_error("Qwen38DecRuntime::open timed out waiting for decode boot sentinel");
            }
        }
    }

    void stop_brisc_only() {
        if (!running_) {
            return;
        }
        DecCmd stop{};
        stop.op = TT_DEC_OP_STOP;
        stop.seq = ++cmd_seq_;
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.write_root_l1(c, TT_DEC_L1_CMD_ADDR + 4u, ((const uint8_t *)&stop) + 4u, sizeof(stop) - 4u);
            session_.write_root_l1_u32(c, TT_DEC_L1_CMD_ADDR, stop.seq);
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            if (!is_silicon_) {
                session_.sim_clock(200000u);
            }
            bool done = true;
            for (size_t c = 0; c < num_chips_; ++c) {
                if (session_.read_root_l1_u32(c, TT_DEC_L1_STATUS_ADDR) != TT_DEC_OP_STOP) {
                    done = false;
                }
            }
            if (done || std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 3.0) {
                break;
            }
        }
        session_.hold_all_brisc();
        running_ = false;
    }

    void shutdown() {
        stop_brisc_only();
        session_.close();
    }

    uint32_t alloc_dram_all_ch(uint32_t bytes) {
        const uint32_t base = std::max(dram_cursor_all_, dram_cursor_ch0_);
        const uint64_t next = (uint64_t(base) + uint64_t(bytes) + 63ull) & ~63ull;
        if (next > 0xF8000000ull) {
            throw std::runtime_error("decode DRAM all-channel allocation exceeds 31.0 GiB/chip");
        }
        dram_cursor_all_ = uint32_t(next);
        dram_cursor_ch0_ = uint32_t(next);
        return base;
    }

    uint32_t alloc_dram_ch0(uint32_t bytes) {
        const uint32_t base = dram_cursor_ch0_;
        const uint64_t next = (uint64_t(base) + uint64_t(bytes) + 63ull) & ~63ull;
        if (next > 0xF8000000ull) {
            throw std::runtime_error("decode DRAM ch0 allocation exceeds 31.0 GiB/chip");
        }
        dram_cursor_ch0_ = uint32_t(next);
        return base;
    }

    void write_descriptors(size_t c, const DecLayerDesc *layers, const DecGlobalDesc &gd, const DecPleDesc &ple) {
        session_.write_dram(c, 0u, layers_dram_addr_, layers, TT_Q38_TOTAL_LAYERS * sizeof(DecLayerDesc));
        session_.write_dram(c, 0u, global_dram_addr_, &gd, sizeof(gd));
        session_.write_dram(c, 0u, ple_dram_addr_, &ple, sizeof(ple));
        uint32_t dummy = 0u;
        session_.read_dram(c, 0u, ple_dram_addr_ + uint32_t(sizeof(ple)) - 4u, &dummy, 4u);
        for (uint32_t ch = 1u; ch < 8u; ++ch)
            session_.read_dram(c, ch, 0x100000u, &dummy, 4u);
    }

    uint32_t dram_used_mb() const {
        return uint32_t((uint64_t(std::max(dram_cursor_all_, dram_cursor_ch0_)) * 8ull) / (1024ull * 1024ull));
    }

    void run_cmd(DecCmd cmd, std::vector<DecStatus> &statuses, double timeout_s = 60.0) {
        ++cmd_seq_;
        while (cmd_seq_ == 0u || cmd_seq_ == 0xB007DEC1u || cmd_seq_ == TT_DEC_OP_STOP) {
            ++cmd_seq_;
        }
        cmd.seq = cmd_seq_;
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.write_root_l1(c, TT_DEC_L1_CMD_ADDR + 4u, ((const uint8_t *)&cmd) + 4u, sizeof(cmd) - 4u);
        }
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.write_root_l1_u32(c, TT_DEC_L1_CMD_ADDR, cmd.seq);
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            if (!is_silicon_) {
                session_.sim_clock(500000u);
            }
            bool done = true;
            for (size_t c = 0; c < num_chips_; ++c) {
                if (session_.read_root_l1_u32(c, TT_DEC_L1_STATUS_ADDR) != cmd.seq) {
                    done = false;
                }
            }
            if (done) {
                break;
            }
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s) {
                for (size_t c = 0; c < num_chips_; ++c) {
                    const uint32_t st_s = session_.read_root_l1_u32(c, TT_DEC_L1_STATUS_ADDR);
                    const uint32_t rf = session_.read_root_l1_u32(c, TT_DEC_L1_ROUND_FLAG_ADDR);
                    std::fprintf(stderr, "  DEC TIMEOUT chip%zu: cmd_seq=%u done=%u round_flag=%u\n", c, cmd.seq, st_s,
                                 rf);
                }
                throw std::runtime_error("Qwen38DecRuntime::run_cmd timed out (op=" + std::to_string(cmd.op) + ")");
            }
        }
        statuses.resize(num_chips_);
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.read_root_l1(c, TT_DEC_L1_STATUS_ADDR, &statuses[c], sizeof(DecStatus));
        }
    }

    // Fast decode command launch:
    // 1. Triggers cmd on all 4 chips FIRST, then invokes optional `while_running()` (host PLE lookup + 5120 B write)
    //    concurrently while Layer 0 runs on device (hides 100% of host PLE latency)!
    // 2. Reads ONLY the 52-byte header of Chip 0's DecStatus (vs 4 x 352 B UC MMIO reads -> -100 us wall!).
    template<typename Fn>
    void run_cmd_fast(DecCmd cmd, DecStatus &st0, const Fn &while_running, double timeout_s = 60.0) {
        ++cmd_seq_;
        while (cmd_seq_ == 0u || cmd_seq_ == 0xB007DEC1u || cmd_seq_ == TT_DEC_OP_STOP) {
            ++cmd_seq_;
        }
        cmd.seq = cmd_seq_;
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.write_root_l1(c, TT_DEC_L1_CMD_ADDR + 4u, ((const uint8_t *)&cmd) + 4u, sizeof(cmd) - 4u);
        }
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.write_root_l1_u32(c, TT_DEC_L1_CMD_ADDR, cmd.seq);
        }
        while_running(cmd.seq);
        const auto t0 = std::chrono::steady_clock::now();
        const bool poll_all = !(cmd.flags & TT_DEC_FLAG_COMPUTE_HEAD) || ((cmd.flags & TT_DEC_FLAG_TRACE) != 0u);
        for (;;) {
            if (!is_silicon_) {
                session_.sim_clock(500000u);
            }
            bool done = (session_.read_root_l1_u32(0u, TT_DEC_L1_STATUS_ADDR) == cmd.seq);
            if (done && poll_all) {
                for (size_t c = 1; c < num_chips_; ++c) {
                    if (session_.read_root_l1_u32(c, TT_DEC_L1_STATUS_ADDR) != cmd.seq) {
                        done = false;
                    }
                }
            }
            if (done) {
                break;
            }
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s) {
                for (size_t c = 0; c < num_chips_; ++c) {
                    const uint32_t st_s = session_.read_root_l1_u32(c, TT_DEC_L1_STATUS_ADDR);
                    const uint32_t rf = session_.read_root_l1_u32(c, TT_DEC_L1_ROUND_FLAG_ADDR);
                    std::fprintf(stderr, "  DEC TIMEOUT chip%zu: cmd_seq=%u done=%u round_flag=%u\n", c, cmd.seq, st_s,
                                 rf);
                }
                throw std::runtime_error("Qwen38DecRuntime::run_cmd_fast timed out");
            }
        }
        std::memset(&st0, 0, sizeof(st0));
        const size_t read_b =
            ((cmd.flags & TT_DEC_FLAG_NEED_TOP32) != 0u) ? sizeof(DecStatus) : offsetof(DecStatus, qsa_selected_blocks);
        session_.read_root_l1(0u, TT_DEC_L1_STATUS_ADDR, &st0, read_b);
    }

    TtQb2Session &session() {
        return session_;
    }
    size_t num_chips() const {
        return num_chips_;
    }
    uint32_t num_helpers() const {
        return num_helpers_;
    }
    uint32_t num_leads() const {
        return num_leads_;
    }
    uint32_t lead_coord(size_t c, uint32_t l) const {
        return lead_coords_.at(c).at(l);
    }
    uint32_t helper_coord(size_t c, uint32_t h) const {
        return helper_coords_.at(c).at(h);
    }

  private:
    TtQb2Session session_{};
    size_t num_chips_ = 0u;
    uint32_t num_leads_ = 0u;
    uint32_t num_helpers_ = 0u;
    uint32_t num_cores_ = 0u;
    bool is_silicon_ = false;
    bool running_ = false;
    uint32_t cmd_seq_ = 0u;
    uint32_t dram_cursor_all_ = 0u;
    uint32_t dram_cursor_ch0_ = 0u;
    uint32_t layers_dram_addr_ = 0u;
    uint32_t global_dram_addr_ = 0u;
    uint32_t ple_dram_addr_ = 0u;
    std::vector<std::vector<uint32_t>> lead_coords_;
    std::vector<std::vector<uint32_t>> helper_coords_;
};

} // namespace q38dec_rt
