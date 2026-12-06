// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Pre-built per-core firmware Config builders for `Qwen38UnifiedRuntime` (Prefill, Decode, BatchMTP).
// Computed ONCE at startup so multicast image switches perform zero allocations and zero config rebuilds!
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "qwen38_bm_rt.h"
#include "qwen38_dec_rt.h"
#include "qwen38_pf_rt.h"

namespace q38uni {

struct PrebuiltImageCfgs {
    std::vector<std::vector<uint32_t>> coords;
    std::vector<std::vector<uint8_t>> cfgs;
    uint32_t num_leads = 0u;
    uint32_t num_helpers = 0u;
    uint32_t num_cores = 0u;
};

inline void place_leads_and_helpers(const TtQb2ChipGrid &g, uint32_t root, bool align_helpers_8,
                                    std::vector<uint32_t> &leads, std::vector<uint32_t> &helpers) {
    leads.clear();
    leads.push_back(root);
    const uint32_t root_x = root & 63u;
    const uint32_t target_leads = (g.coords.size() >= 120u) ? 8u : 1u;
    std::vector<uint32_t> avail;
    for (uint32_t coord : g.coords) {
        if (coord == root) continue;
        const uint32_t x = coord & 63u, y = coord >> 6;
        if (leads.size() < target_leads && x == root_x && y >= 3u && y <= 9u) leads.push_back(coord);
        else avail.push_back(coord);
    }
    if (leads.size() != target_leads) throw std::runtime_error("failed to place leads on PCIe column");
    if (align_helpers_8 && avail.size() > 8u && (avail.size() % 8u) != 0u) avail.resize(avail.size() & ~size_t(7u));
    const uint32_t nh = uint32_t(avail.size());
    helpers.assign(nh, 0u);
    if (nh % 8u == 0u) {
        const uint32_t per_ch = nh / 8u;
        std::vector<bool> used(nh, false);
        for (uint32_t sub = 0u; sub < per_ch; ++sub) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                uint32_t bi = 0u, bd = 0xFFFFFFFFu;
                for (uint32_t i = 0u; i < nh; ++i) {
                    if (used[i]) continue;
                    const uint32_t d = q38dec_rt::dram_tile_dist(ch, avail[i] & 63u, avail[i] >> 6);
                    if (d < bd) { bd = d; bi = i; }
                }
                used[bi] = true;
                helpers[sub * 8u + ch] = avail[bi];
            }
        }
    } else {
        helpers = avail;
    }
}

inline PrebuiltImageCfgs build_dec_cfgs(TtQb2Session &sess, uint32_t layers_a, uint32_t gd_a, uint32_t ple_a) {
    const size_t nc = sess.num_chips();
    const bool is_sil = sess.is_silicon();
    PrebuiltImageCfgs out;
    out.coords.resize(nc);
    out.cfgs.resize(nc);
    for (size_t c = 0; c < nc; ++c) {
        const TtQb2ChipGrid &g = sess.grid(c);
        if (g.col_runs.size() > 2u) throw std::runtime_error("unsupported harvesting: col_runs > 2");
        const uint32_t root = sess.pcie_root_coord(c);
        const uint32_t g_rows = uint32_t(g.rows.size()), y_min = g.rows.front(), y_max = g.rows.back();
        uint32_t mr[2]{}, mc[2]{};
        for (size_t r = 0; r < g.col_runs.size(); ++r) {
            mr[r] = q38dec_rt::pack_mcast_rect(g.col_runs[r].first, y_min, g.col_runs[r].second, y_max);
            mc[r] = (g.col_runs[r].second - g.col_runs[r].first + 1u) * g_rows;
        }
        std::vector<uint32_t> leads, helpers;
        place_leads_and_helpers(g, root, false, leads, helpers);
        out.num_leads = uint32_t(leads.size());
        out.num_helpers = uint32_t(helpers.size());
        out.num_cores = out.num_leads + out.num_helpers;
        out.coords[c].reserve(out.num_cores);
        out.cfgs[c].resize(size_t(out.num_cores) * sizeof(DecConfig));
        auto pack = [&](uint32_t ci, uint32_t coord, bool is_lead, uint32_t hi) {
            DecConfig cfg{};
            cfg.chip_idx = uint32_t(c);
            cfg.num_chips = uint32_t(nc);
            cfg.core_idx = ci;
            cfg.num_cores = out.num_cores;
            cfg.num_leads = out.num_leads;
            cfg.num_helpers = out.num_helpers;
            cfg.is_lead = is_lead ? 1u : 0u;
            cfg.helper_idx = hi;
            cfg.is_silicon = is_sil ? 1u : 0u;
            cfg.my_noc0 = coord;
            cfg.root_noc0 = root;
            cfg.cast_reserve = is_sil ? 0u : 0x100u;
            cfg.mcast_rect[0] = mr[0];
            cfg.mcast_rect[1] = mr[1];
            cfg.mcast_count[0] = mc[0];
            cfg.mcast_count[1] = mc[1];
            for (uint32_t ch = 0u; ch < 8u; ++ch) cfg.dram_coord[ch] = TtQb2Session::dram_nearest_coord(ch, coord >> 6);
            for (size_t p = 0; p < nc; ++p) {
                const uint64_t pb = sess.peer_bar(c, p);
                cfg.peer_bar_lo[p] = uint32_t(pb);
                cfg.peer_bar_hi[p] = uint32_t(pb >> 32);
            }
            cfg.layers_dram_addr = layers_a;
            cfg.global_dram_addr = gd_a;
            cfg.ple_dram_addr = ple_a;
            for (uint32_t i = 0u; i < out.num_leads; ++i) cfg.lead_coords[i] = leads[i];
            for (uint32_t i = 0u; i < out.num_helpers; ++i) cfg.helper_coords[i] = helpers[i];
            out.coords[c].push_back(coord);
            std::memcpy(out.cfgs[c].data() + size_t(ci) * sizeof(DecConfig), &cfg, sizeof(DecConfig));
        };
        for (uint32_t i = 0u; i < out.num_leads; ++i) pack(i, leads[i], true, 0u);
        for (uint32_t i = 0u; i < out.num_helpers; ++i) pack(out.num_leads + i, helpers[i], false, i);
    }
    return out;
}

inline PrebuiltImageCfgs build_bm_cfgs(TtQb2Session &sess, uint32_t layers_a, uint32_t gd_a, uint32_t ple_a) {
    const size_t nc = sess.num_chips();
    const bool is_sil = sess.is_silicon();
    PrebuiltImageCfgs out;
    out.coords.resize(nc);
    out.cfgs.resize(nc);
    for (size_t c = 0; c < nc; ++c) {
        const TtQb2ChipGrid &g = sess.grid(c);
        const uint32_t root = sess.pcie_root_coord(c);
        const uint32_t g_rows = uint32_t(g.rows.size()), y_min = g.rows.front(), y_max = g.rows.back();
        uint32_t mr[2]{}, mc[2]{};
        for (size_t r = 0; r < g.col_runs.size(); ++r) {
            mr[r] = q38bm_rt::pack_mcast_rect(g.col_runs[r].first, y_min, g.col_runs[r].second, y_max);
            mc[r] = (g.col_runs[r].second - g.col_runs[r].first + 1u) * g_rows;
        }
        std::vector<uint32_t> leads, helpers;
        place_leads_and_helpers(g, root, true, leads, helpers);
        out.num_leads = uint32_t(leads.size());
        out.num_helpers = uint32_t(helpers.size());
        out.num_cores = out.num_leads + out.num_helpers;
        out.coords[c].reserve(out.num_cores);
        out.cfgs[c].resize(size_t(out.num_cores) * sizeof(BmConfig));
        auto pack = [&](uint32_t ci, uint32_t coord, bool is_lead, uint32_t hi) {
            BmConfig cfg{};
            cfg.chip_idx = uint32_t(c);
            cfg.num_chips = uint32_t(nc);
            cfg.core_idx = ci;
            cfg.num_cores = out.num_cores;
            cfg.num_leads = out.num_leads;
            cfg.num_helpers = out.num_helpers;
            cfg.is_lead = is_lead ? 1u : 0u;
            cfg.helper_idx = hi;
            cfg.is_silicon = is_sil ? 1u : 0u;
            cfg.my_noc0 = coord;
            cfg.root_noc0 = root;
            cfg.cast_reserve = is_sil ? 0u : 0x100u;
            cfg.mcast_rect[0] = mr[0];
            cfg.mcast_rect[1] = mr[1];
            cfg.mcast_count[0] = mc[0];
            cfg.mcast_count[1] = mc[1];
            for (uint32_t l = 0u; l < TT_QB2_ETH_LANES; ++l) cfg.eth_coords[l] = g.eth_coords[l];
            for (size_t p = 0; p < nc; ++p) {
                const uint64_t pb = sess.peer_bar(c, p);
                cfg.peer_bar_lo[p] = uint32_t(pb);
                cfg.peer_bar_hi[p] = uint32_t(pb >> 32);
            }
            for (uint32_t ch = 0u; ch < 8u; ++ch) cfg.dram_coord[ch] = TtQb2Session::dram_nearest_coord(ch, coord >> 6);
            cfg.layers_dram_addr = layers_a;
            cfg.global_dram_addr = gd_a;
            cfg.ple_dram_addr = ple_a;
            for (uint32_t i = 0u; i < out.num_leads; ++i) cfg.lead_coords[i] = leads[i];
            for (uint32_t i = 0u; i < out.num_helpers; ++i) cfg.helper_coords[i] = helpers[i];
            out.coords[c].push_back(coord);
            std::memcpy(out.cfgs[c].data() + size_t(ci) * sizeof(BmConfig), &cfg, sizeof(BmConfig));
        };
        for (uint32_t i = 0u; i < out.num_leads; ++i) pack(i, leads[i], true, 0u);
        for (uint32_t i = 0u; i < out.num_helpers; ++i) pack(out.num_leads + i, helpers[i], false, i);
    }
    return out;
}

inline PrebuiltImageCfgs build_pf_cfgs(TtQb2Session &sess, uint32_t layers_a, uint32_t gd_a, uint32_t ple_a,
                                       uint32_t sc_a) {
    const size_t nc = sess.num_chips();
    const bool is_sil = sess.is_silicon();
    PrebuiltImageCfgs out;
    out.coords.resize(nc);
    out.cfgs.resize(nc);
    for (size_t c = 0; c < nc; ++c) {
        const TtQb2ChipGrid &g = sess.grid(c);
        const uint32_t g_rows = uint32_t(g.rows.size()), g_cols = uint32_t(g.cols.size());
        const uint32_t n_cores = g_rows * g_cols;
        const uint32_t y_min = g.rows.front(), y_max = g.rows.back(), root = sess.pcie_root_coord(c);
        uint32_t mr[2]{}, mc[2]{};
        for (size_t r = 0; r < g.col_runs.size(); ++r) {
            mr[r] = q38pf_rt::pack_mcast_rect(g.col_runs[r].first, y_min, g.col_runs[r].second, y_max);
            mc[r] = (g.col_runs[r].second - g.col_runs[r].first + 1u) * g_rows;
        }
        out.num_cores = n_cores;
        out.coords[c].reserve(n_cores);
        out.cfgs[c].resize(size_t(n_cores) * sizeof(PfConfig));
        for (uint32_t r = 0u; r < g_rows; ++r) {
            const uint32_t y = g.rows[r], a_sender = g.cols[r % g_cols] | (y << 6);
            for (uint32_t col = 0u; col < g_cols; ++col) {
                const uint32_t x = g.cols[col], coord = x | (y << 6), ci = r * g_cols + col;
                const uint32_t w_sender = x | (g.rows[(col + g_rows / 2u) % g_rows] << 6);
                PfConfig cfg{};
                cfg.chip_idx = uint32_t(c);
                cfg.num_chips = uint32_t(nc);
                cfg.core_idx = ci;
                cfg.num_cores = n_cores;
                cfg.grid_rows = g_rows;
                cfg.grid_cols = g_cols;
                cfg.row = r;
                cfg.col = col;
                cfg.is_root = (coord == root) ? 1u : 0u;
                cfg.is_silicon = is_sil ? 1u : 0u;
                cfg.my_noc0 = coord;
                cfg.root_noc0 = root;
                cfg.a_sender = a_sender;
                cfg.w_sender = w_sender;
                if (a_sender == coord && g_cols > 1u) {
                    uint32_t ri = 0u;
                    for (const auto &[rx0, rx1] : g.col_runs) {
                        if (rx0 == rx1 && rx0 == x) continue;
                        if (ri < 4u) cfg.a_rects[ri++] = q38pf_rt::pack_mcast_rect(rx0, y, rx1, y);
                    }
                }
                if (w_sender == coord && g_rows > 1u) cfg.w_rect = (x << 12) | (y_max << 18) | x | (y_min << 6);
                cfg.mcast_rect[0] = mr[0];
                cfg.mcast_rect[1] = mr[1];
                cfg.mcast_count[0] = mc[0];
                cfg.mcast_count[1] = mc[1];
                if (g_rows == 10u && g_cols == 12u) {
                    const uint32_t c0 = (col >> 2) << 2;
                    uint32_t ri = 0u, rx0 = g.cols[c0], rx1 = rx0;
                    for (uint32_t k = 1u; k < 4u; ++k) {
                        const uint32_t xk = g.cols[c0 + k];
                        if (xk == rx1 + 1u) rx1 = xk;
                        else {
                            if (ri < 2u) cfg.gr_rect[ri++] = q38pf_rt::pack_mcast_rect(rx0, y_min, rx1, y_max);
                            rx0 = rx1 = xk;
                        }
                    }
                    if (ri < 2u) cfg.gr_rect[ri++] = q38pf_rt::pack_mcast_rect(rx0, y_min, rx1, y_max);
                } else {
                    cfg.gr_rect[0] = mr[0];
                    cfg.gr_rect[1] = mr[1];
                }
                cfg.cast_reserve = is_sil ? 0u : 0x100u;
                for (uint32_t l = 0u; l < TT_QB2_ETH_LANES; ++l) cfg.eth_coords[l] = g.eth_coords[l];
                for (uint32_t ch = 0u; ch < TT_PF_DRAM_CHANNELS; ++ch) {
                    const uint32_t dx = (ch < 4u) ? 17u : 18u, by = 12u + 3u * (ch & 3u);
                    const uint32_t e0 = (r + uint32_t(c) + ch) % 3u, e1 = (e0 + 1u) % 3u;
                    cfg.dram_noc0[ch] = dx | ((by + e0) << 6);
                    cfg.dram_noc1[ch] = dx | ((by + e1) << 6);
                }
                cfg.layers_dram_addr = layers_a;
                cfg.global_dram_addr = gd_a;
                cfg.ple_dram_addr = ple_a;
                cfg.scratch_dram_addr = sc_a;
                for (uint32_t k = 0u; k < n_cores; ++k) cfg.core_coords[k] = g.coords[k];
                out.coords[c].push_back(coord);
                std::memcpy(out.cfgs[c].data() + size_t(ci) * sizeof(PfConfig), &cfg, sizeof(PfConfig));
            }
        }
    }
    return out;
}

} // namespace q38uni
