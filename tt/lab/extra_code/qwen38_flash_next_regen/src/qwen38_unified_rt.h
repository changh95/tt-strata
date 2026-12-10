// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Unified Single-Copy 3-Image Runtime (`Qwen38UnifiedRuntime`) for Qwen3.8-Flash-Next on QuietBox 2:
// - Shares ONE `TtQb2Session` and ONE single-copy GDDR6 weight/state/prefix-cache arena across:
//   * Track 3 Prefill (`brisc_qwen38_prefill` + `trisc{0,1,2}_pf`)
//   * Track 1 B=1 Plain Decode (`brisc_qwen38_decode`)
//   * Track 2/4 Multi-Row Batch + MTP-3/4 + Sampling + Vision (`brisc_qwen38_batch_mtp`)
// - Fast BAR0-multicast switching (`<= 35–45 ms`) using pre-built per-core configs & permanent DRAM descriptors.
// - Strictly enforces the `31.0 GiB/chip` (`31,744 MiB`) safe GDDR6 cap!
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "qwen38_cache_fw.h"
#include "qwen38_cpu_lane.h"
#include "qwen38_switch_fw.h"
#include "qwen38_unified_cfg.h"

namespace q38uni {

enum class ActiveImage { none, prefill, decode, batch_mtp };

struct FirmwareBlobs {
    const uint8_t *pf_brisc = nullptr;
    size_t pf_brisc_sz = 0u;
    const uint8_t *pf_tr0 = nullptr;
    size_t pf_tr0_sz = 0u;
    const uint8_t *pf_tr1 = nullptr;
    size_t pf_tr1_sz = 0u;
    const uint8_t *pf_tr2 = nullptr;
    size_t pf_tr2_sz = 0u;
    const uint8_t *dec_brisc = nullptr;
    size_t dec_brisc_sz = 0u;
    const uint8_t *bm_brisc = nullptr;
    size_t bm_brisc_sz = 0u;
    const uint8_t *switch_stub = nullptr;
    size_t switch_stub_sz = 0u;
};

struct PrefixPoolAddrs {
    uint32_t num_snap_slots = 0u;
    uint32_t num_kv_pages = 0u;
    uint32_t gdn_layer_cnt = 36u;
    uint32_t qsa_layer_cnt = 13u;
    uint32_t kv_blk_bytes = TT_Q38_KV_BFP8_BLK_BYTES;
    uint32_t pool_gdn_state = 0u;
    uint32_t pool_gdn_conv = 0u;
    uint32_t pool_qsa_tail = 0u;
    uint32_t pool_ple_hist = 0u;
    uint32_t pool_hres = 0u;
    uint32_t pool_kv_pages = 0u;
    uint32_t pool_ik_pages = 0u;
    uint32_t handoff_hres_base = 0u; // [max_users][10,240 B] on ch 0..3
};

class Qwen38UnifiedRuntime {
  public:
    static constexpr uint64_t kSafeCapPerCh = 0xF8000000ull; // 3.875 GiB/ch * 8 = 31.0 GiB/chip!

    Qwen38UnifiedRuntime() = default;
    ~Qwen38UnifiedRuntime() {
        shutdown();
    }

    void open(TtFirmwareBackend backend, const char *sim_path, size_t num_chips, const FirmwareBlobs &blobs) {
        blobs_ = blobs;
        session_.open(backend, sim_path, num_chips);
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
        // Default 1150 MHz prefill-only AICLK DVFS on P300 cards (QuietBox 2): passes 1K..128K (172K tok) 1 kHz
        // ARC CSM audit with 0 hits >= 1600 W (1378 W max), 0 ms ARC board_power/TDP throttling, and full 1350 MHz
        // decode (1200 MHz hit 25 ms ARB_ID 5 board_power throttling at 16K and 1640 W max at 128K). Uncapped (0)
        // on Galaxy / ttsim. Override with TT_Q38_PREFILL_AICLK=<MHz|0>.
        prefill_aiclk_mhz_ = parse_env_u32("TT_Q38_PREFILL_AICLK", session_.is_p300_card() ? 1150u : 0u);
        dvfs_min_toks_ = parse_env_u32("TT_Q38_DVFS_MIN_TOKS", 129u);
        dram_cursor_all_ = 0x100000u;
        dram_cursor_ch0_ = 0x100000u;
        root_coords_.resize(num_chips_);
        for (size_t c = 0; c < num_chips_; ++c) root_coords_[c] = session_.pcie_root_coord(c);

        // Allocate permanent DRAM descriptor regions for ALL 3 images + OP_CACHE_COPY ONCE at startup!
        pf_layers_dram_ = alloc_dram_ch0(TT_Q38_TOTAL_LAYERS * uint32_t(sizeof(PfLayerDesc)));
        pf_gd_dram_ = alloc_dram_ch0(uint32_t(sizeof(PfGlobalDesc)));
        pf_ple_dram_ = alloc_dram_ch0(uint32_t(sizeof(PfPleDesc)));
        pf_sc_dram_ = alloc_dram_ch0(uint32_t(sizeof(PfScratchDesc)));

        dec_layers_dram_ = alloc_dram_ch0(TT_Q38_TOTAL_LAYERS * uint32_t(sizeof(DecLayerDesc)));
        dec_gd_dram_ = alloc_dram_ch0(uint32_t(sizeof(DecGlobalDesc)));
        dec_ple_dram_ = alloc_dram_ch0(uint32_t(sizeof(DecPleDesc)));

        bm_layers_dram_ = alloc_dram_ch0(TT_Q38_TOTAL_LAYERS * uint32_t(sizeof(BmLayerDesc)));
        bm_gd_dram_ = alloc_dram_ch0(uint32_t(sizeof(BmGlobalDesc)));
        bm_ple_dram_ = alloc_dram_ch0(uint32_t(sizeof(BmPleDesc)));

        cc_desc_dram_ = alloc_dram_ch0(uint32_t(sizeof(Q38CacheCopyDesc)));
        cc_pids_dram_ = alloc_dram_ch0(TT_Q38_CC_MAX_PAGES * uint32_t(sizeof(uint16_t)));

        pf_cfgs_ = build_pf_cfgs(session_, pf_layers_dram_, pf_gd_dram_, pf_ple_dram_, pf_sc_dram_);
        dec_cfgs_ = build_dec_cfgs(session_, dec_layers_dram_, dec_gd_dram_, dec_ple_dram_);
        bm_cfgs_ = build_bm_cfgs(session_, bm_layers_dram_, bm_gd_dram_, bm_ple_dram_);
        active_ = ActiveImage::none;
        cmd_seq_ = 0u;
        pf_need_reload_ = true;
        dec_need_reload_ = true;
        bm_need_reload_ = true;
        pf_triscs_loaded_ = false;
        switch_stub_ready_ = false;

        // Preload on-chip DRAM firmware switcher (~650 KB DRAM ch 0 + 700 B stub @ 0x028800) for ~1.5 ms switching!
        static_assert(sizeof(PfConfig) <= 1024u && sizeof(DecConfig) <= 1024u && sizeof(BmConfig) <= 1024u);
        auto pad64 = [](size_t n) { return uint32_t((n + 63u) & ~size_t(63u)); };
        const bool fw_ok = blobs_.pf_brisc && blobs_.dec_brisc && blobs_.bm_brisc &&
                           blobs_.pf_brisc_sz > 0u && blobs_.dec_brisc_sz > 0u && blobs_.bm_brisc_sz > 0u &&
                           pad64(blobs_.pf_brisc_sz) <= TT_PF_L1_CONFIG_ADDR &&
                           pad64(blobs_.dec_brisc_sz) <= TT_DEC_L1_CONFIG_ADDR &&
                           pad64(blobs_.bm_brisc_sz) <= TT_BM_L1_CONFIG_ADDR;
        if (is_silicon_ && fw_ok && blobs_.switch_stub && blobs_.switch_stub_sz > 0u &&
            blobs_.switch_stub_sz <= TT_UNI_SWITCH_STUB_MAX_BYTES) {
            pf_fw_bytes_ = pad64(blobs_.pf_brisc_sz);
            dec_fw_bytes_ = pad64(blobs_.dec_brisc_sz);
            bm_fw_bytes_ = pad64(blobs_.bm_brisc_sz);
            pf_fw_dram_ = alloc_dram_ch0(pf_fw_bytes_);
            dec_fw_dram_ = alloc_dram_ch0(dec_fw_bytes_);
            bm_fw_dram_ = alloc_dram_ch0(bm_fw_bytes_);
            constexpr uint32_t kCfgSlots = 180u, kCfgStride = 1024u; // 64B-aligned GDDR6 slots!
            pf_cfg_dram_ = alloc_dram_ch0(kCfgSlots * kCfgStride);
            dec_cfg_dram_ = alloc_dram_ch0(kCfgSlots * kCfgStride);
            bm_cfg_dram_ = alloc_dram_ch0(kCfgSlots * kCfgStride);
            bool coords_ok = true;
            auto pack_cfgs = [&](const PrebuiltImageCfgs &ic, size_t csz, uint32_t daddr) {
                for (size_t c = 0; c < num_chips_; ++c) {
                    if (ic.coords[c].size() != session_.grid(c).coords.size()) { coords_ok = false; return; }
                    std::vector<uint8_t> tbl(size_t(kCfgSlots) * kCfgStride, 0u);
                    for (size_t i = 0; i < ic.coords[c].size(); ++i) {
                        const uint32_t x = ic.coords[c][i] & 63u, y = (ic.coords[c][i] >> 6) & 63u;
                        if (x >= 18u || y < 2u || y >= 12u) { coords_ok = false; return; }
                        std::memcpy(tbl.data() + size_t((y - 2u) * 18u + x) * kCfgStride, ic.cfgs[c].data() + i * csz, csz);
                    }
                    session_.write_dram(c, 0u, daddr, tbl.data(), tbl.size());
                }
            };
            auto up_fw = [&](const uint8_t *bin, size_t sz, uint32_t pad_sz, uint32_t daddr) {
                std::vector<uint8_t> buf(pad_sz, 0u);
                std::memcpy(buf.data(), bin, sz);
                for (size_t c = 0; c < num_chips_; ++c) session_.write_dram(c, 0u, daddr, buf.data(), buf.size());
            };
            up_fw(blobs_.pf_brisc, blobs_.pf_brisc_sz, pf_fw_bytes_, pf_fw_dram_);
            up_fw(blobs_.dec_brisc, blobs_.dec_brisc_sz, dec_fw_bytes_, dec_fw_dram_);
            up_fw(blobs_.bm_brisc, blobs_.bm_brisc_sz, bm_fw_bytes_, bm_fw_dram_);
            pack_cfgs(pf_cfgs_, sizeof(PfConfig), pf_cfg_dram_);
            pack_cfgs(dec_cfgs_, sizeof(DecConfig), dec_cfg_dram_);
            pack_cfgs(bm_cfgs_, sizeof(BmConfig), bm_cfg_dram_);
            if (coords_ok) {
                session_.hold_all_brisc();
                for (size_t c = 0; c < num_chips_; ++c) {
                    flush_bar4_wc(c, bm_cfg_dram_);
                    session_.multicast_l1(c, TT_UNI_SWITCH_STUB_ADDR, blobs_.switch_stub, blobs_.switch_stub_sz);
                }
                if (blobs_.pf_tr0 && blobs_.pf_tr0_sz > 0u && blobs_.pf_tr1 && blobs_.pf_tr2) {
                    std::vector<uint8_t> t0(TT_MM_TRISC_SLOT_BYTES, 0u), t1(TT_MM_TRISC_SLOT_BYTES, 0u),
                        t2(TT_MM_TRISC_SLOT_BYTES, 0u);
                    std::memcpy(t0.data(), blobs_.pf_tr0, std::min<size_t>(blobs_.pf_tr0_sz, t0.size()));
                    std::memcpy(t1.data(), blobs_.pf_tr1, std::min<size_t>(blobs_.pf_tr1_sz, t1.size()));
                    std::memcpy(t2.data(), blobs_.pf_tr2, std::min<size_t>(blobs_.pf_tr2_sz, t2.size()));
                    for (size_t c = 0; c < num_chips_; ++c) {
                        session_.multicast_l1(c, TT_MM_TRISC0_ADDR, t0.data(), t0.size());
                        session_.multicast_l1(c, TT_MM_TRISC1_ADDR, t1.data(), t1.size());
                        session_.multicast_l1(c, TT_MM_TRISC2_ADDR, t2.data(), t2.size());
                    }
                    pf_triscs_loaded_ = true;
                }
                switch_stub_ready_ = true;
            }
        }
    }

    uint32_t alloc_dram_all_ch(uint32_t bytes) {
        const uint32_t base = std::max(dram_cursor_all_, dram_cursor_ch0_);
        const uint64_t next = (uint64_t(base) + uint64_t(bytes) + 63ull) & ~63ull;
        if (next > kSafeCapPerCh) {
            throw std::runtime_error("unified DRAM allocation exceeds 31.0 GiB/chip safe cap — reduce --users, "
                                     "--context, or --prefix-cache-slots");
        }
        dram_cursor_all_ = uint32_t(next);
        dram_cursor_ch0_ = uint32_t(next);
        return base;
    }

    uint32_t alloc_dram_ch0(uint32_t bytes) {
        const uint32_t base = dram_cursor_ch0_;
        const uint64_t next = (uint64_t(base) + uint64_t(bytes) + 63ull) & ~63ull;
        if (next > kSafeCapPerCh) {
            throw std::runtime_error("unified DRAM ch0 allocation exceeds 31.0 GiB/chip safe cap — reduce --users, "
                                     "--context, or --prefix-cache-slots");
        }
        dram_cursor_ch0_ = uint32_t(next);
        return base;
    }

    uint32_t dram_used_mb() const {
        return uint32_t((uint64_t(std::max(dram_cursor_all_, dram_cursor_ch0_)) * 8ull) / (1024ull * 1024ull));
    }
    uint64_t dram_free_bytes_per_ch() const {
        const uint64_t cur = std::max(dram_cursor_all_, dram_cursor_ch0_);
        return (kSafeCapPerCh > cur) ? (kSafeCapPerCh - cur) : 0ull;
    }

    void flush_bar4_wc(size_t c, uint32_t ch0_probe_addr) {
        uint32_t dummy = 0u;
        session_.read_dram(c, 0u, ch0_probe_addr, &dummy, 4u);
        for (uint32_t ch = 1u; ch < 8u; ++ch) session_.read_dram(c, ch, 0x100000u, &dummy, 4u);
    }

    void write_pf_descriptors(const PfLayerDesc *layers, const PfGlobalDesc &gd, const PfPleDesc &ple,
                              const PfScratchDesc &sc) {
        for (size_t c = 0; c < num_chips_; ++c) {
            PfGlobalDesc gd_c = gd;
            gd_c.host_arena_lo = uint32_t(host_arena_iova_[c]);
            gd_c.host_arena_hi = uint32_t(host_arena_iova_[c] >> 32);
            session_.write_dram(c, 0u, pf_layers_dram_, layers, TT_Q38_TOTAL_LAYERS * sizeof(PfLayerDesc));
            session_.write_dram(c, 0u, pf_gd_dram_, &gd_c, sizeof(gd_c));
            session_.write_dram(c, 0u, pf_ple_dram_, &ple, sizeof(ple));
            session_.write_dram(c, 0u, pf_sc_dram_, &sc, sizeof(sc));
            flush_bar4_wc(c, pf_sc_dram_ + uint32_t(sizeof(sc)) - 4u);
        }
        pf_need_reload_ = true;
    }

    void write_dec_descriptors(const DecLayerDesc *layers, const DecGlobalDesc &gd, const DecPleDesc &ple) {
        for (size_t c = 0; c < num_chips_; ++c) {
            DecGlobalDesc gd_c = gd;
            gd_c.host_arena_lo = uint32_t(host_arena_iova_[c]);
            gd_c.host_arena_hi = uint32_t(host_arena_iova_[c] >> 32);
            session_.write_dram(c, 0u, dec_layers_dram_, layers, TT_Q38_TOTAL_LAYERS * sizeof(DecLayerDesc));
            session_.write_dram(c, 0u, dec_gd_dram_, &gd_c, sizeof(gd_c));
            session_.write_dram(c, 0u, dec_ple_dram_, &ple, sizeof(ple));
            flush_bar4_wc(c, dec_ple_dram_ + uint32_t(sizeof(ple)) - 4u);
        }
        dec_need_reload_ = true;
    }

    void write_bm_descriptors(const BmLayerDesc *layers, const BmGlobalDesc &gd, const BmPleDesc &ple) {
        for (size_t c = 0; c < num_chips_; ++c) {
            BmGlobalDesc gd_c = gd;
            gd_c.host_arena_lo = uint32_t(host_arena_iova_[c]);
            gd_c.host_arena_hi = uint32_t(host_arena_iova_[c] >> 32);
            session_.write_dram(c, 0u, bm_layers_dram_, layers, TT_Q38_TOTAL_LAYERS * sizeof(BmLayerDesc));
            session_.write_dram(c, 0u, bm_gd_dram_, &gd_c, sizeof(gd_c));
            session_.write_dram(c, 0u, bm_ple_dram_, &ple, sizeof(ple));
            flush_bar4_wc(c, bm_ple_dram_ + uint32_t(sizeof(ple)) - 4u);
        }
        bm_need_reload_ = true;
    }

    void park_active(bool throw_on_timeout = true) {
        if (active_ == ActiveImage::none) return;
        const auto wait_stop = [&](uint32_t cmd_addr, uint32_t st_addr, uint32_t stop_op, uint32_t boot_s,
                                   size_t cmd_sz) {
            std::vector<uint8_t> buf(cmd_sz, 0u);
            do { ++cmd_seq_; } while (cmd_seq_ == 0u || cmd_seq_ == boot_s || cmd_seq_ == stop_op);
            std::memcpy(buf.data(), &cmd_seq_, 4u);
            std::memcpy(buf.data() + 4u, &stop_op, 4u);
            for (size_t c = 0; c < num_chips_; ++c) {
                session_.write_root_l1(c, cmd_addr + 4u, buf.data() + 4u, cmd_sz - 4u);
                session_.write_root_l1_u32(c, cmd_addr, cmd_seq_);
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (;;) {
                if (!is_silicon_) session_.sim_clock(300000u);
                bool done = true;
                for (size_t c = 0; c < num_chips_; ++c) {
                    if (session_.read_root_l1_u32(c, st_addr) != stop_op) done = false;
                }
                if (done) break;
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 5.0) {
                    session_.hold_all_brisc();
                    session_.stop_erisc1();
                    active_ = ActiveImage::none;
                    if (throw_on_timeout) throw std::runtime_error("park_active timed out waiting for OP_STOP");
                    return;
                }
            }
        };
        if (active_ == ActiveImage::prefill)
            wait_stop(TT_PF_L1_CMD_ADDR, TT_PF_L1_STATUS_ADDR, TT_PF_OP_STOP, 0xB0079F01u, sizeof(PfCmd));
        else if (active_ == ActiveImage::decode)
            wait_stop(TT_DEC_L1_CMD_ADDR, TT_DEC_L1_STATUS_ADDR, TT_DEC_OP_STOP, 0xB007DEC1u, sizeof(DecCmd));
        else if (active_ == ActiveImage::batch_mtp)
            wait_stop(TT_BM_L1_CMD_ADDR, TT_BM_L1_STATUS_ADDR, TT_BM_OP_STOP, 0xB007B472u, sizeof(BmCmd));
        if (active_ != ActiveImage::decode) session_.stop_erisc1();
        active_ = ActiveImage::none;
    }

    void reset_after_fault() {
        try { session_.apply_dvfs(0u, false); } catch (...) {}
        try { session_.hold_all_brisc(); } catch (...) {}
        try { session_.stop_erisc1(); } catch (...) {}
        active_ = ActiveImage::none;
        cmd_seq_ = 0u;
        pf_need_reload_ = dec_need_reload_ = bm_need_reload_ = true;
    }

    // Fast firmware switch (~1.5 ms on-chip DRAM stub on silicon; BAR0 multicast fallback on cold boot / ttsim!).
    double switch_image(ActiveImage target) {
        if (target == ActiveImage::none) throw std::runtime_error("switch_image: invalid target none");
        if (target != ActiveImage::prefill) session_.apply_dvfs(0u, false);
        if (active_ == target) return 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t st_addr = 0u, want_boot = 0u;
        const bool can_stub =
            switch_stub_ready_ && (active_ != ActiveImage::none) && (target != ActiveImage::prefill || pf_triscs_loaded_);
        if (can_stub) {
            UniSwitchDesc sd{};
            if (++switch_seq_ == 0u) ++switch_seq_;
            sd.done_seq = switch_seq_;
            const uint32_t *erisc_leads = nullptr;
            uint32_t erisc_done = 0u;
            if (target == ActiveImage::prefill) {
                sd.fw_dram_addr = pf_fw_dram_;
                sd.fw_bytes = pf_fw_bytes_;
                sd.bss_bytes = std::min<uint32_t>(TT_PF_L1_CONFIG_ADDR - pf_fw_bytes_, 2048u);
                sd.cfg_dram_addr = pf_cfg_dram_;
                sd.cfg_bytes = uint32_t((sizeof(PfConfig) + 63u) & ~size_t(63u));
                sd.sync_zero_addr = TT_PF_L1_CMD_ADDR;
                sd.sync_zero_bytes = TT_PF_L1_SHARED_ADDR - TT_PF_L1_CMD_ADDR;
                erisc_leads = (num_chips_ == 4u) ? root_coords_.data() : nullptr;
                erisc_done = TT_PF_L1_ETH_DONE_ADDR;
                st_addr = TT_PF_L1_STATUS_ADDR;
                want_boot = 0xB0079F01u;
                pf_need_reload_ = true;
            } else if (target == ActiveImage::decode) {
                sd.fw_dram_addr = dec_fw_dram_;
                sd.fw_bytes = dec_fw_bytes_;
                sd.bss_bytes = std::min<uint32_t>(TT_DEC_L1_CONFIG_ADDR - dec_fw_bytes_, 2048u);
                sd.cfg_dram_addr = dec_cfg_dram_;
                sd.cfg_bytes = uint32_t((sizeof(DecConfig) + 63u) & ~size_t(63u));
                sd.sync_zero_addr = TT_DEC_L1_CMD_ADDR;
                sd.sync_zero_bytes = TT_DEC_L1_GR_NORM_ADDR - TT_DEC_L1_CMD_ADDR;
                sd.root_u32_zero_addr = TT_DEC_L1_PLE_SEQ_ADDR;
                st_addr = TT_DEC_L1_STATUS_ADDR;
                want_boot = 0xB007DEC1u;
                dec_need_reload_ = true;
            } else if (target == ActiveImage::batch_mtp) {
                const bool clr_p2p = (bm_cfgs_.num_leads >= 8u && bm_cfgs_.num_helpers >= 112u);
                sd.fw_dram_addr = bm_fw_dram_;
                sd.fw_bytes = bm_fw_bytes_;
                sd.bss_bytes = std::min<uint32_t>(TT_BM_L1_CONFIG_ADDR - bm_fw_bytes_, 2048u);
                sd.cfg_dram_addr = bm_cfg_dram_;
                sd.cfg_bytes = uint32_t((sizeof(BmConfig) + 63u) & ~size_t(63u));
                sd.sync_zero_addr = TT_BM_L1_CMD_ADDR;
                sd.sync_zero_bytes = TT_BM_L1_X_ACT_ADDR - TT_BM_L1_CMD_ADDR;
                sd.root_zero_addr = clr_p2p ? TT_BM_L1_P2P_RX_ADDR : 0u;
                sd.root_zero_bytes = clr_p2p ? (2u * TT_BM_P2P_BANK_BYTES) : 0u;
                sd.root_u32_zero_addr = TT_BM_L1_PLE_SEQ_ADDR;
                erisc_leads = (num_chips_ == 4u) ? root_coords_.data() : nullptr;
                erisc_done = TT_BM_L1_ETH_DONE_ADDR;
                st_addr = TT_BM_L1_STATUS_ADDR;
                want_boot = 0xB007B472u;
                bm_need_reload_ = true;
            }
            const uint32_t cur_cmd_addr = (active_ == ActiveImage::prefill) ? TT_PF_L1_CMD_ADDR
                                          : (active_ == ActiveImage::decode) ? TT_DEC_L1_CMD_ADDR
                                                                             : TT_BM_L1_CMD_ADDR;
            const uint32_t cur_boot = (active_ == ActiveImage::prefill) ? 0xB0079F01u
                                      : (active_ == ActiveImage::decode) ? 0xB007DEC1u
                                                                         : 0xB007B472u;
            do { ++cmd_seq_; } while (cmd_seq_ == 0u || cmd_seq_ == cur_boot || cmd_seq_ == TT_PF_OP_STOP);
            active_ = ActiveImage::none;
            const uint32_t op = TT_UNI_OP_SWITCH_IMAGE;
            try {
                for (size_t c = 0; c < num_chips_; ++c) {
                    session_.write_root_l1_u32(c, TT_UNI_SWITCH_DONE_ADDR, 0u);
                    session_.write_root_l1(c, TT_UNI_SWITCH_DESC_ADDR, &sd, sizeof(sd));
                    session_.write_root_l1_u32(c, cur_cmd_addr + 4u, op);
                    session_.write_root_l1_u32(c, cur_cmd_addr, cmd_seq_);
                }
                const auto ts0 = std::chrono::steady_clock::now();
                for (;;) {
                    bool ok = true;
                    for (size_t c = 0; c < num_chips_; ++c)
                        if (session_.read_root_l1_u32(c, TT_UNI_SWITCH_DONE_ADDR) != sd.done_seq) ok = false;
                    if (ok) break;
                    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count() > 5.0)
                        throw std::runtime_error("Qwen38UnifiedRuntime::switch_image DRAM stub timed out");
                }
                cmd_seq_ = 0u;
                session_.fast_reset_release_brisc(erisc_leads, erisc_done);
            } catch (...) {
                reset_after_fault();
                throw;
            }
        } else {
            park_active(true);
            cmd_seq_ = 0u;
            if (target == ActiveImage::prefill) {
                const bool load_tr = !pf_triscs_loaded_;
                session_.fast_boot_image(blobs_.pf_brisc, blobs_.pf_brisc_sz, TT_PF_L1_CMD_ADDR,
                                         TT_PF_L1_SHARED_ADDR - TT_PF_L1_CMD_ADDR, TT_PF_L1_CONFIG_ADDR, sizeof(PfConfig),
                                         pf_cfgs_.coords, pf_cfgs_.cfgs, 0u, 0u, 0u,
                                         (num_chips_ == 4u) ? root_coords_.data() : nullptr, TT_PF_L1_ETH_DONE_ADDR,
                                         TT_MM_TRISC0_ADDR, load_tr ? blobs_.pf_tr0 : nullptr, load_tr ? blobs_.pf_tr0_sz : 0u,
                                         TT_MM_TRISC1_ADDR, load_tr ? blobs_.pf_tr1 : nullptr, load_tr ? blobs_.pf_tr1_sz : 0u,
                                         TT_MM_TRISC2_ADDR, load_tr ? blobs_.pf_tr2 : nullptr, load_tr ? blobs_.pf_tr2_sz : 0u);
                pf_triscs_loaded_ = true;
                st_addr = TT_PF_L1_STATUS_ADDR;
                want_boot = 0xB0079F01u;
                pf_need_reload_ = true;
            } else if (target == ActiveImage::decode) {
                session_.fast_boot_image(blobs_.dec_brisc, blobs_.dec_brisc_sz, TT_DEC_L1_CMD_ADDR,
                                         TT_DEC_L1_GR_NORM_ADDR - TT_DEC_L1_CMD_ADDR, TT_DEC_L1_CONFIG_ADDR,
                                         sizeof(DecConfig), dec_cfgs_.coords, dec_cfgs_.cfgs, 0u, 0u,
                                         TT_DEC_L1_PLE_SEQ_ADDR);
                st_addr = TT_DEC_L1_STATUS_ADDR;
                want_boot = 0xB007DEC1u;
                dec_need_reload_ = true;
            } else if (target == ActiveImage::batch_mtp) {
                const bool clr_p2p = (bm_cfgs_.num_leads >= 8u && bm_cfgs_.num_helpers >= 112u);
                session_.fast_boot_image(blobs_.bm_brisc, blobs_.bm_brisc_sz, TT_BM_L1_CMD_ADDR,
                                         TT_BM_L1_X_ACT_ADDR - TT_BM_L1_CMD_ADDR, TT_BM_L1_CONFIG_ADDR, sizeof(BmConfig),
                                         bm_cfgs_.coords, bm_cfgs_.cfgs, clr_p2p ? TT_BM_L1_P2P_RX_ADDR : 0u,
                                         clr_p2p ? (2u * TT_BM_P2P_BANK_BYTES) : 0u, TT_BM_L1_PLE_SEQ_ADDR,
                                         (num_chips_ == 4u) ? root_coords_.data() : nullptr, TT_BM_L1_ETH_DONE_ADDR);
                st_addr = TT_BM_L1_STATUS_ADDR;
                want_boot = 0xB007B472u;
                bm_need_reload_ = true;
            }
        }
        const auto tw0 = std::chrono::steady_clock::now();
        for (;;) {
            if (!is_silicon_) session_.sim_clock(300000u);
            bool ok = true;
            for (size_t c = 0; c < num_chips_; ++c) {
                if (session_.read_root_l1_u32(c, st_addr) != want_boot) ok = false;
            }
            if (ok) break;
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count() > 15.0) {
                reset_after_fault();
                throw std::runtime_error("Qwen38UnifiedRuntime::switch_image timed out waiting for boot sentinel");
            }
        }
        active_ = target;
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    void shutdown() {
        if (route_check_) {
            std::printf("[serve] Route check: %llu forward commands; %llu had a chip whose routes differ from chip 0's\n",
                        (unsigned long long)route_checks_, (unsigned long long)route_diffs_);
            std::fflush(stdout);
        }
        try { session_.apply_dvfs(0u, false); } catch (...) {}
        park_active(false);
        session_.hold_all_brisc();
        pf_triscs_loaded_ = false;
        session_.close();
    }

    // Command runners (keep `qwen38_unified_rt.h` compact; extended helpers in `qwen38_unified_ops.h`).
    uint32_t start_pf_cmd(PfCmd cmd) {
        if (cmd.op == TT_PF_OP_FORWARD_CHUNK) {
            const uint32_t want_mhz = (cmd.seq_len >= dvfs_min_toks_) ? prefill_aiclk_mhz_ : 0u;
            session_.apply_dvfs(want_mhz, /*wait_settled=*/true);
        }
        if (pf_need_reload_) { cmd.flags |= TT_PF_FLAG_RELOAD_DESC; pf_need_reload_ = false; }
        do { ++cmd_seq_; } while (cmd_seq_ == 0u || cmd_seq_ == 0xB0079F01u || cmd_seq_ == TT_PF_OP_STOP);
        cmd.seq = cmd_seq_;
        cmd.expert_gen = expert_gen_;
        for (size_t c = 0; c < num_chips_; ++c)
            session_.write_root_l1(c, TT_PF_L1_CMD_ADDR + 4u, ((const uint8_t *)&cmd) + 4u, sizeof(cmd) - 4u);
        for (size_t c = 0; c < num_chips_; ++c) session_.write_root_l1_u32(c, TT_PF_L1_CMD_ADDR, cmd.seq);
        return cmd.seq;
    }

    void wait_pf_cmd(uint32_t seq, uint32_t op, std::vector<PfStatus> &statuses, double timeout_s = 60.0) {
        const auto t0 = std::chrono::steady_clock::now();
        (void)op;
        for (;;) {
            if (!is_silicon_) session_.sim_clock(500000u);
            else std::this_thread::yield();
            bool done = true;
            for (size_t c = 0; c < num_chips_; ++c) {
                if (session_.read_root_l1_u32(c, TT_PF_L1_STATUS_ADDR) != seq) { done = false; break; }
            }
            if (done) break;
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s)
                throw std::runtime_error("unified wait_pf_cmd timed out");
        }
        statuses.resize(num_chips_);
        for (size_t c = 0; c < num_chips_; ++c)
            session_.read_root_l1(c, TT_PF_L1_STATUS_ADDR, &statuses[c], sizeof(PfStatus));
        ++host_cmd_epoch_;
    }

    template<typename Fn>
    void run_dec_cmd_fast(DecCmd cmd, DecStatus &st0, const Fn &while_running, double timeout_s = 60.0) {
        session_.apply_dvfs(0u, false);
        if (extra_dec_flags_ != 0u && cmd.op == TT_DEC_OP_FORWARD_FULL) cmd.flags |= extra_dec_flags_;
        if (dec_need_reload_) { cmd.flags |= TT_DEC_FLAG_RELOAD_DESC; dec_need_reload_ = false; }
        do { ++cmd_seq_; } while (cmd_seq_ == 0u || cmd_seq_ == 0xB007DEC1u || cmd_seq_ == TT_DEC_OP_STOP);
        cmd.seq = cmd_seq_;
        cmd.expert_gen = expert_gen_;
        for (size_t c = 0; c < num_chips_; ++c)
            session_.write_root_l1(c, TT_DEC_L1_CMD_ADDR + 4u, ((const uint8_t *)&cmd) + 4u, sizeof(cmd) - 4u);
        for (size_t c = 0; c < num_chips_; ++c) session_.write_root_l1_u32(c, TT_DEC_L1_CMD_ADDR, cmd.seq);
        while_running(cmd.seq);
        const auto t0 = std::chrono::steady_clock::now();
        const bool poll_all = (cmd.op != TT_DEC_OP_FORWARD_FULL) || !(cmd.flags & TT_DEC_FLAG_COMPUTE_HEAD);
        for (;;) {
            if (!is_silicon_) session_.sim_clock(500000u);
            bool done = (session_.read_root_l1_u32(0u, TT_DEC_L1_STATUS_ADDR) == cmd.seq);
            if (done && poll_all) {
                for (size_t c = 1; c < num_chips_; ++c)
                    if (session_.read_root_l1_u32(c, TT_DEC_L1_STATUS_ADDR) != cmd.seq) done = false;
            }
            if (done) break;
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s)
                throw std::runtime_error("unified run_dec_cmd_fast timed out");
        }
        std::memset(&st0, 0, sizeof(st0));
        const size_t rb =
            ((cmd.flags & TT_DEC_FLAG_NEED_TOP32) != 0u) ? sizeof(DecStatus) : offsetof(DecStatus, qsa_selected_blocks);
        session_.read_root_l1(0u, TT_DEC_L1_STATUS_ADDR, &st0, rb);
        ++host_cmd_epoch_;
        if (route_check_ && cmd.op == TT_DEC_OP_FORWARD_FULL) {
            check_routes(TT_DEC_L1_STATUS_ADDR + uint32_t(offsetof(DecStatus, moe_top_experts)), 4u * TT_Q38_TOP_K, cmd.seq);
        }
    }

    template<typename Fn>
    void run_bm_cmd_fast(BmCmd cmd, BmStatus &st0, const Fn &while_running, double timeout_s = 60.0) {
        session_.apply_dvfs(0u, false);
        if (extra_bm_flags_ != 0u &&
            (cmd.op == TT_BM_OP_FORWARD_FULL || cmd.op == TT_BM_OP_MTP_DRAFT || cmd.op == TT_BM_OP_MTP_PREFILL)) {
            cmd.flags |= extra_bm_flags_;
        }
        if ((cmd.flags & (TT_BM_FLAG_TRACE | TT_BM_FLAG_P2P_PULL_STRESS)) != 0u) pf_triscs_loaded_ = false;
        if (bm_need_reload_) { cmd.flags |= TT_BM_FLAG_RELOAD_DESC; bm_need_reload_ = false; }
        do { ++cmd_seq_; } while (cmd_seq_ == 0u || cmd_seq_ == 0xB007B472u || cmd_seq_ == TT_BM_OP_STOP);
        cmd.seq = cmd_seq_;
        cmd.expert_gen = expert_gen_;
        const size_t cmd_wr =
            (cmd.op == TT_BM_OP_FORWARD_FULL || cmd.op == TT_BM_OP_MTP_DRAFT || cmd.op == TT_BM_OP_HEAD_TEST) &&
                    ((cmd.flags & (TT_BM_FLAG_PEN_PRESENCE | TT_BM_FLAG_PEN_REPETITION | TT_BM_FLAG_NEED_LSE |
                                   TT_BM_FLAG_GRAMMAR_MASK)) != 0u)
                ? sizeof(cmd)
                : offsetof(BmCmd, presence_penalty);
        for (size_t c = 0; c < num_chips_; ++c)
            session_.write_root_l1(c, TT_BM_L1_CMD_ADDR + 4u, ((const uint8_t *)&cmd) + 4u, cmd_wr - 4u);
        for (size_t c = 0; c < num_chips_; ++c) session_.write_root_l1_u32(c, TT_BM_L1_CMD_ADDR, cmd.seq);
        while_running(cmd.seq);
        const auto t0 = std::chrono::steady_clock::now();
        const bool poll_all = (cmd.op != TT_BM_OP_FORWARD_FULL) || !(cmd.flags & TT_BM_FLAG_COMPUTE_HEAD);
        const bool lane = lane_on_ && (cmd.flags & TT_BM_FLAG_CPU_LANE) != 0u;
        for (;;) {
            if (!is_silicon_) session_.sim_clock(500000u);
            if (lane) lane_serve(cmd.seq); // Q-L B3: answer every CPU-lane record of this command
            bool done = (session_.read_root_l1_u32(0u, TT_BM_L1_STATUS_ADDR) == cmd.seq);
            if (done && poll_all) {
                for (size_t c = 1; c < num_chips_; ++c)
                    if (session_.read_root_l1_u32(c, TT_BM_L1_STATUS_ADDR) != cmd.seq) done = false;
            }
            if (done) break;
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s) {
                char msg[512];
                const uint32_t st0_s = session_.read_root_l1_u32(0u, TT_BM_L1_STATUS_ADDR);
                const uint32_t rf0 = session_.read_root_l1_u32(0u, TT_BM_L1_ROUND_FLAG_ADDR);
                const uint32_t st1_s = (num_chips_ > 1u) ? session_.read_root_l1_u32(1u, TT_BM_L1_STATUS_ADDR) : 0u;
                const uint32_t rf1 = (num_chips_ > 1u) ? session_.read_root_l1_u32(1u, TT_BM_L1_ROUND_FLAG_ADDR) : 0u;
                const uint32_t st2_s = (num_chips_ > 2u) ? session_.read_root_l1_u32(2u, TT_BM_L1_STATUS_ADDR) : 0u;
                const uint32_t st3_s = (num_chips_ > 3u) ? session_.read_root_l1_u32(3u, TT_BM_L1_STATUS_ADDR) : 0u;
                std::snprintf(msg, sizeof(msg),
                              "unified run_bm_cmd_fast timed out (op=%u rows=%u B=%u R_u=%u flags=0x%x seq=%u "
                              "st=[%u,%u,%u,%u] rf=[%u,%u] pos0=%u)",
                              cmd.op, cmd.rows, cmd.batch_size, cmd.rows_per_u, cmd.flags, cmd.seq, st0_s, st1_s, st2_s,
                              st3_s, rf0, rf1, cmd.user_pos[0]);
                std::string full = msg;
                if (lane) { // Q-L B3: the lane's state, to tell a missed record from a missed answer
                    uint32_t rec_tag = 0u;
                    try { lane_read(0u, &rec_tag, 4u); } catch (...) {}
                    char lb[320];
                    int n = std::snprintf(lb, sizeof(lb), " | lane: record tag 0x%x (seq %u layer %u), last served 0x%x, records %llu; "
                                          "root seq/flag:", rec_tag, rec_tag >> 6, rec_tag & 63u, lane_last_tag_,
                                          (unsigned long long)lane_stats_.layers);
                    for (size_t c = 0; c < num_chips_ && n > 0 && n < int(sizeof(lb)) - 32; ++c) {
                        uint32_t sq = 0u, fl = 0u;
                        try {
                            sq = session_.read_root_l1_u32(c, TT_BM_L1_LANE_SEQ_ADDR);
                            fl = session_.read_root_l1_u32(c, TT_BM_L1_LANE_FLAG_ADDR);
                        } catch (...) {}
                        n += std::snprintf(lb + n, sizeof(lb) - size_t(n), " [0x%x 0x%x]", sq, fl);
                    }
                    full += lb;
                }
                throw std::runtime_error(full);
            }
        }
        if (lane && lane_fail_) {
            lane_fail_ = false;
            throw std::runtime_error("CPU lane: " + lane_fail_msg_ + " (the layer got a zero partial; request failed)");
        }
        const size_t st_rd =
            ((cmd.flags & TT_BM_FLAG_NEED_TOP32) != 0u) ? offsetof(BmStatus, top1_tok) : sizeof(BmStatus);
        session_.read_root_l1(0u, TT_BM_L1_STATUS_ADDR, &st0, st_rd);
        ++host_cmd_epoch_;
        if (cmd.op == TT_BM_OP_FORWARD_FULL && st0.stage_cycles[5] > 0u) {
            p2p_cycles_sum_ += st0.stage_cycles[5];
            ++p2p_cmds_;
        }
        if (route_check_ && (cmd.op == TT_BM_OP_FORWARD_FULL || cmd.op == TT_BM_OP_MTP_DRAFT)) {
            check_routes(TT_BM_L1_STATUS_ADDR + uint32_t(offsetof(BmStatus, moe_unique_experts)), 4u, cmd.seq);
        }
    }

    // Q-L B3 CPU expert lane (qwen38_cpu_lane.h). rec_dram: chip 0's DRAM ch 0 record copy; host_rec: the pinned
    // device-writable record buffer (nullptr: read the DRAM copy over BAR). Commands with TT_BM_FLAG_CPU_LANE then have
    // every record served inside run_bm_cmd_fast.
    void enable_cpu_lane(uint32_t rec_dram, const volatile uint8_t *host_rec, q38lane::CpuLaneCompute fn) {
        if (!fn) throw std::runtime_error("CPU lane: no compute registered (q38lane::compute_slot())");
        if (rec_dram == 0u) throw std::runtime_error("CPU lane: no record buffer");
        lane_rec_dram_ = rec_dram;
        lane_host_rec_ = host_rec;
        lane_compute_ = std::move(fn);
        lane_last_tag_ = 0xFFFFFFFFu;
        lane_on_ = true;
    }
    const q38lane::CpuLaneStats &cpu_lane_stats() const { return lane_stats_; }
    // The per-layer timing words chip 0's root writes after each p3 (n_cpu, n_miss, wait cycles, start -> p3 cycles).
    void read_cpu_lane_timing(uint32_t out[TT_Q38_RLOG_LAYERS][4]) {
        lane_read(TT_BM_LANE_REC_TIME_OFF, out, sizeof(uint32_t) * 4u * TT_Q38_RLOG_LAYERS);
    }

    void lane_read(uint32_t off, void *dst, size_t bytes) {
        if (lane_host_rec_ != nullptr) {
            std::memcpy(dst, const_cast<const uint8_t *>(lane_host_rec_ + off), bytes);
        } else {
            session_.read_dram(0u, 0u, lane_rec_dram_ + off, dst, bytes);
        }
    }

    // One poll: a new record of this command (tag = (seq << 6) | layer) -> the job, the compute, each chip's p3 into its
    // root L1, then its sequence word. A failing compute still answers (zeros) and marks the request failed.
    void lane_serve(uint32_t seq) {
        uint32_t tag = 0u;
        if (lane_host_rec_ != nullptr) tag = *reinterpret_cast<const volatile uint32_t *>(lane_host_rec_);
        else session_.read_dram(0u, 0u, lane_rec_dram_, &tag, 4u);
        if (tag == lane_last_tag_ || (tag >> 6) != (seq & 0x03FFFFFFu)) return;
        std::atomic_thread_fence(std::memory_order_acquire);
        const auto t0 = std::chrono::steady_clock::now();
        lane_last_tag_ = tag;
        BmLaneHdr hdr{};
        uint16_t ids[32]{};
        uint32_t rows = TT_BM_LANE_MAX_ROWS; // a header that cannot be read is answered with zeros for the most rows
        std::string err;
        // Everything up to the answer stays inside the try: the device waits on the sequence word with no timeout.
        try {
            lane_read(0u, &hdr, sizeof(hdr));
            lane_read(TT_BM_LANE_REC_IDS_OFF, ids, 64u);
            rows = (hdr.rows >= 1u && hdr.rows <= TT_BM_LANE_MAX_ROWS) ? hdr.rows : TT_BM_LANE_MAX_ROWS;
            if (hdr.tag != tag) throw std::runtime_error("record header changed while it was read");
            lane_rr_.resize(rows);
            lane_read(TT_BM_LANE_REC_ROUTES_OFF, lane_rr_.data(), size_t(rows) * sizeof(q38lane::LaneRowRoute));
            lane_xrec_.resize(q38lane::rec_x_bytes(rows) / 2u);
            lane_read(TT_BM_LANE_REC_X_OFF, lane_xrec_.data(), q38lane::rec_x_bytes(rows));
            lane_x_.resize(size_t(rows) * TT_Q38_DIM);
            q38lane::untile_x(lane_xrec_.data(), rows, lane_x_.data());
            q38lane::build_routes(hdr, ids, lane_rr_.data(), lane_routes_);
            lane_out_.assign(size_t(rows) * TT_Q38_DIM, 0.0f);
            const q38lane::CpuLaneJob job{hdr.layer, rows, lane_x_.data(), lane_routes_.data(),
                                          uint32_t(lane_routes_.size())};
            const auto tc = std::chrono::steady_clock::now();
            lane_compute_(job, lane_out_.data());
            lane_stats_.compute_us +=
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tc).count();
            lane_stats_.routes += lane_routes_.size();
            lane_stats_.cpu_experts += hdr.n_cpu;
        } catch (const std::exception &e) {
            err = e.what();
            lane_out_.assign(size_t(rows) * TT_Q38_DIM, 0.0f);
        } catch (...) {
            err = "unknown exception";
            lane_out_.assign(size_t(rows) * TT_Q38_DIM, 0.0f);
        }
        lane_p3_.resize(size_t(rows) * 640u);
        for (size_t c = 0; c < num_chips_; ++c) {
            try {
                q38lane::split_p3(lane_out_.data(), rows, uint32_t(c), lane_p3_.data());
                session_.write_root_l1(c, TT_BM_L1_LANE_P3_ADDR, lane_p3_.data(), lane_p3_.size() * sizeof(float));
            } catch (const std::exception &e) {
                if (err.empty()) err = std::string("p3 write: ") + e.what();
            } catch (...) {
                if (err.empty()) err = "p3 write: unknown exception";
            }
            try { // always try the sequence word, so no chip is left waiting
                session_.write_root_l1_u32(c, TT_BM_L1_LANE_SEQ_ADDR, tag);
            } catch (...) {
                if (err.empty()) err = "sequence word write failed on chip " + std::to_string(c);
            }
        }
        ++lane_stats_.layers;
        lane_stats_.host_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (!err.empty()) {
            ++lane_stats_.failures;
            if (!lane_fail_) {
                lane_fail_ = true;
                lane_fail_msg_ = "layer " + std::to_string(hdr.layer) + ": " + err;
            }
        }
    }

    // Optional check (TT_Q38_CHECK_ROUTES=1; the expert slot tables' routing log keeps chip 0's routes only): after a forward, every
    // chip's root saw the same routes as chip 0's. Decode image: the last MoE layer's top-10 expert ids (DecStatus.moe_top_experts);
    // batch image: the expert union sizes summed over the layers (BmStatus.moe_unique_experts).
    void check_routes(uint32_t l1_addr, uint32_t bytes, uint32_t seq) {
        uint32_t ref[TT_Q38_TOP_K]{}, got[TT_Q38_TOP_K]{};
        session_.read_root_l1(0u, l1_addr, ref, bytes);
        bool same = true;
        for (size_t c = 1u; c < num_chips_; ++c) {
            session_.read_root_l1(c, l1_addr, got, bytes);
            same = same && std::memcmp(ref, got, bytes) == 0;
        }
        ++route_checks_;
        if (!same && ++route_diffs_ <= 3u) {
            std::printf("[serve] Route check: command %u: a chip's routes differ from chip 0's\n", seq);
            std::fflush(stdout);
        }
    }

    void read_bm_top32_rows(uint32_t rows, Qwen38Top32 *out_top32, float *out_lse_m, float *out_lse_s,
                            uint32_t top32_dram_addr) {
        struct RawRow { float val[32]; int32_t tok[32]; };
        RawRow buf[TT_BM_MAX_ROWS];
        if (top32_dram_addr != 0u) session_.read_dram(0u, 0u, top32_dram_addr, buf, size_t(rows) * sizeof(RawRow));
        else session_.read_root_l1(0u, TT_BM_L1_TOP32_ADDR, buf, size_t(rows) * sizeof(RawRow));
        for (uint32_t r = 0u; r < rows; ++r) {
            std::memcpy(out_top32[r].logits, buf[r].val, sizeof(buf[r].val));
            std::memcpy(out_top32[r].tokens, buf[r].tok, sizeof(buf[r].tok));
        }
        if (out_lse_m && out_lse_s) {
            struct RawLse { float m[TT_BM_MAX_ROWS]; float s[TT_BM_MAX_ROWS]; };
            RawLse lse{};
            if (top32_dram_addr != 0u) session_.read_dram(0u, 0u, top32_dram_addr + 8192u, &lse, sizeof(lse));
            else session_.read_root_l1(0u, TT_BM_L1_LSE_ADDR, &lse, sizeof(lse));
            std::memcpy(out_lse_m, lse.m, size_t(rows) * sizeof(float));
            std::memcpy(out_lse_s, lse.s, size_t(rows) * sizeof(float));
        }
    }

    // Run parallel 120-core on-device `OP_CACHE_COPY` on whichever of `decode` or `batch_mtp` is resident.
    double run_cache_copy(const Q38CacheCopyDesc &cc, const uint16_t *page_ids, size_t num_pids, bool bm_l1_gdn) {
        if (cc.uslot >= TT_BM_MAX_BATCH) throw std::runtime_error("run_cache_copy: uslot >= TT_BM_MAX_BATCH");
        if (num_pids > TT_Q38_CC_MAX_PAGES) throw std::runtime_error("run_cache_copy: num_pids > TT_Q38_CC_MAX_PAGES");
        if (cc.num_copy_pages > 0u) {
            const size_t need = (cc.mode == TT_Q38_CC_MODE_SAVE) ? (size_t(cc.kv_start_page) + cc.num_copy_pages)
                                                                 : size_t(cc.num_copy_pages);
            if (!page_ids || need > num_pids) throw std::runtime_error("run_cache_copy: page_ids buffer too small");
        }
        const bool can_use_dec = (active_ == ActiveImage::decode && cc.uslot == 0u && cc.has_mtp == 0u);
        if (active_ != ActiveImage::batch_mtp && !can_use_dec) {
            switch_image(ActiveImage::batch_mtp);
        }
        Q38CacheCopyDesc d = cc;
        d.page_ids_dram = (page_ids && num_pids > 0u) ? cc_pids_dram_ : 0u;
        const size_t pid_bytes = (num_pids > 0u) ? (((num_pids * 2u) + 63u) & ~size_t(63u)) : 0u;
        std::vector<uint8_t> pid_pad(pid_bytes, 0u);
        if (page_ids && num_pids > 0u) std::memcpy(pid_pad.data(), page_ids, num_pids * 2u);
        for (size_t c = 0; c < num_chips_; ++c) {
            session_.write_dram(c, 0u, cc_desc_dram_, &d, sizeof(d));
            uint32_t dummy = 0u;
            session_.read_dram(c, 0u, cc_desc_dram_ + uint32_t(sizeof(d)) - 4u, &dummy, 4u);
            if (pid_bytes > 0u) {
                session_.write_dram(c, 0u, cc_pids_dram_, pid_pad.data(), pid_bytes);
                session_.read_dram(c, 0u, cc_pids_dram_ + uint32_t(pid_bytes) - 4u, &dummy, 4u);
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (active_ == ActiveImage::decode) {
            DecCmd cmd{};
            cmd.op = TT_DEC_OP_CACHE_COPY;
            cmd.arg0 = cc_desc_dram_;
            DecStatus st{};
            run_dec_cmd_fast(cmd, st, [](uint32_t) {}, 30.0);
        } else {
            BmCmd cmd{};
            cmd.op = TT_BM_OP_CACHE_COPY;
            cmd.arg0 = cc_desc_dram_;
            cmd.flags = bm_l1_gdn ? TT_BM_FLAG_L1_GDN : 0u;
            BmStatus st{};
            run_bm_cmd_fast(cmd, st, [](uint32_t) {}, 30.0);
        }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    TtQb2Session &session() { return session_; }
    size_t num_chips() const { return num_chips_; }
    bool is_silicon() const { return is_silicon_; }
    ActiveImage active_image() const { return active_; }
    uint32_t prefill_aiclk_mhz() const { return prefill_aiclk_mhz_; }
    uint32_t pf_num_cores() const { return pf_cfgs_.num_cores; }
    uint32_t bm_num_leads() const { return bm_cfgs_.num_leads; }
    void set_extra_flags(uint32_t bm_flags, uint32_t dec_flags) {
        extra_bm_flags_ = bm_flags;
        extra_dec_flags_ = dec_flags;
    }
    // The expert slot table generation every command from here on carries (qwen38_expert_slots_host.h ExpertSlotTable).
    void set_expert_gen(uint32_t gen) { expert_gen_ = gen & 1u; }
    uint32_t expert_gen() const { return expert_gen_; }
    // Monotonic completed-command epoch (never reset by switch_image) for ExpertSlotTable::publish / on_done.
    uint32_t last_cmd_epoch() const { return host_cmd_epoch_; }
    uint32_t next_cmd_epoch() const { return host_cmd_epoch_ + 1u; }
    // Per-chip 58-bit pinned host-RAM arena IOVA (Q-L B2), patched per chip in write_*_descriptors.
    void set_host_arena_iova(size_t c, uint64_t iova) {
        if (c < 4u) host_arena_iova_[c] = iova;
    }
    uint64_t host_arena_iova(size_t c) const { return (c < 4u) ? host_arena_iova_[c] : 0ull; }
    uint64_t p2p_cycles_sum() const { return p2p_cycles_sum_; }
    uint64_t p2p_cmds() const { return p2p_cmds_; }

  private:
    FirmwareBlobs blobs_{};
    TtQb2Session session_{};
    size_t num_chips_ = 0u;
    bool is_silicon_ = false;
    uint32_t prefill_aiclk_mhz_ = 0u;
    uint32_t dvfs_min_toks_ = 129u;
    uint32_t extra_bm_flags_ = 0u;
    uint32_t extra_dec_flags_ = 0u;
    // Q-L B3 CPU lane state (enable_cpu_lane / lane_serve).
    bool lane_on_ = false, lane_fail_ = false;
    uint32_t lane_rec_dram_ = 0u, lane_last_tag_ = 0xFFFFFFFFu;
    const volatile uint8_t *lane_host_rec_ = nullptr;
    q38lane::CpuLaneCompute lane_compute_;
    q38lane::CpuLaneStats lane_stats_{};
    std::string lane_fail_msg_;
    std::vector<q38lane::LaneRowRoute> lane_rr_;
    std::vector<uint16_t> lane_xrec_, lane_x_;
    std::vector<q38lane::CpuLaneRoute> lane_routes_;
    std::vector<float> lane_out_, lane_p3_;
    ActiveImage active_ = ActiveImage::none;
    uint32_t cmd_seq_ = 0u;
    uint32_t host_cmd_epoch_ = 0u;
    uint32_t expert_gen_ = 0u;
    uint64_t host_arena_iova_[4]{};
    uint64_t p2p_cycles_sum_ = 0u;
    uint64_t p2p_cmds_ = 0u;
    bool route_check_ = [] {
        const char *v = std::getenv("TT_Q38_CHECK_ROUTES");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    uint64_t route_checks_ = 0u, route_diffs_ = 0u;
    uint32_t dram_cursor_all_ = 0u;
    uint32_t dram_cursor_ch0_ = 0u;
    std::vector<uint32_t> root_coords_;
    uint32_t pf_layers_dram_ = 0u, pf_gd_dram_ = 0u, pf_ple_dram_ = 0u, pf_sc_dram_ = 0u;
    uint32_t dec_layers_dram_ = 0u, dec_gd_dram_ = 0u, dec_ple_dram_ = 0u;
    uint32_t bm_layers_dram_ = 0u, bm_gd_dram_ = 0u, bm_ple_dram_ = 0u;
    uint32_t cc_desc_dram_ = 0u, cc_pids_dram_ = 0u;
    bool pf_need_reload_ = true, dec_need_reload_ = true, bm_need_reload_ = true;
    bool pf_triscs_loaded_ = false;
    bool switch_stub_ready_ = false;
    uint32_t switch_seq_ = 0u;
    uint32_t pf_fw_dram_ = 0u, dec_fw_dram_ = 0u, bm_fw_dram_ = 0u;
    uint32_t pf_fw_bytes_ = 0u, dec_fw_bytes_ = 0u, bm_fw_bytes_ = 0u;
    uint32_t pf_cfg_dram_ = 0u, dec_cfg_dram_ = 0u, bm_cfg_dram_ = 0u;
    PrebuiltImageCfgs pf_cfgs_{}, dec_cfgs_{}, bm_cfgs_{};
};

} // namespace q38uni
