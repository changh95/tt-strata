// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Track 5 Hardware & Simulator Verification Suite (`tt-lab qwen38-t5-check`):
// - `cache-unit`: Synthetic bit-exact `OP_CACHE_COPY` SAVE/ZERO/RESTORE across `ttsim` 1ch/4ch & 480c silicon!
// - `switch-stress`: 100x back-to-back Prefill <-> BatchMTP <-> Decode multicast switch torture (`<= 60 ms`)!
// - `warm-cold`: 2K, 8K, 32K real-weight Bit-Exact Warm == Cold Parity (`T=0`) with MTP-4!
// - `vision`: Unified 480-core Vision Tower (`PCC >= 0.998`, zero old `brisc_qwen38.cpp`)!
#include "qwen38_t5_check.h"
#include "qwen38_t5_check_e2e.h"

namespace {

static const uint8_t kT5PfBrisc[] = {
#include "brisc_qwen38_prefill.inc"
};
static const uint8_t kT5PfTr0[] = {
#include "trisc0_pf.inc"
};
static const uint8_t kT5PfTr1[] = {
#include "trisc1_pf.inc"
};
static const uint8_t kT5PfTr2[] = {
#include "trisc2_pf.inc"
};
static const uint8_t kT5DecBrisc[] = {
#include "brisc_qwen38_decode.inc"
};
static const uint8_t kT5BmBrisc[] = {
#include "brisc_qwen38_batch_mtp.inc"
};
static const uint8_t kT5SwitchStub[] = {
#include "brisc_switch_stub.inc"
};

q38uni::FirmwareBlobs get_t5_blobs() {
    return {kT5PfBrisc, sizeof(kT5PfBrisc), kT5PfTr0, sizeof(kT5PfTr0), kT5PfTr1, sizeof(kT5PfTr1),
            kT5PfTr2,   sizeof(kT5PfTr2),   kT5DecBrisc, sizeof(kT5DecBrisc), kT5BmBrisc, sizeof(kT5BmBrisc),
            kT5SwitchStub, sizeof(kT5SwitchStub)};
}

// Synthetic bit-exact unit test of `OP_CACHE_COPY` on BOTH `batch_mtp` (uslot=1, 12L+MTP) AND `decode` (uslot=0, L1 sync).
bool run_cache_unit_check(q38uni::Qwen38UnifiedRuntime &rt) {
    const size_t nc = rt.num_chips();
    constexpr uint32_t kMaxSeq = 1024u, kMaxBatch = 2u, kBackL = 4u, kGdnL = 3u, kQsaL = 2u; // 1 backbone + 1 MTP
    constexpr uint32_t kKvBlkB = TT_Q38_KV_BFP8_BLK_BYTES, kKvPageB = 4u * kKvBlkB;
    const uint32_t bpc = (((kMaxSeq / 4u + 7u) / 8u) + 15u) & ~15u;
    const uint32_t kv_str = q38uni::u_align64(bpc * kKvBlkB), ik_str = q38uni::u_align64(bpc * 256u);

    std::vector<BmLayerDesc> bm_l(TT_Q38_TOTAL_LAYERS, BmLayerDesc{});
    std::vector<DecLayerDesc> dec_l(TT_Q38_TOTAL_LAYERS, DecLayerDesc{});
    BmGlobalDesc bm_gd{}; DecGlobalDesc dec_gd{};
    BmPleDesc bm_ple{}; DecPleDesc dec_ple{};
    bm_ple.enabled = dec_ple.enabled = 1u;
    bm_ple.conv_hist_addr = dec_ple.conv_hist_addr = rt.alloc_dram_all_ch(kMaxBatch * 46080u);

    uint32_t gi = 0u, qi = 0u;
    for (uint32_t l : {0u, 1u, 2u, 3u, 48u}) {
        BmLayerDesc &bl = bm_l[l];
        bl.is_qsa = (l == 3u || l == 48u) ? 1u : 0u;
        bl.sub_idx = bl.is_qsa ? (qi++) : (gi++);
        if (!bl.is_qsa) {
            bl.state_slot_stride = TT_Q38_GDN_V_HEADS * 8192u;
            bl.aux_slot_stride = 20u * 192u;
            bl.state_addr = rt.alloc_dram_all_ch(kMaxBatch * bl.state_slot_stride);
            bl.aux_state_addr = rt.alloc_dram_all_ch(kMaxBatch * bl.aux_slot_stride);
        } else {
            bl.state_slot_stride = kv_str;
            bl.aux_slot_stride = ik_str;
            bl.state_addr = rt.alloc_dram_all_ch(kMaxBatch * kv_str);
            bl.idx_k_addr = rt.alloc_dram_all_ch(kMaxBatch * ik_str);
            bl.aux_state_addr = rt.alloc_dram_all_ch(10240u);
        }
        if (l < kBackL) {
            DecLayerDesc &dl = dec_l[l];
            dl.is_qsa = bl.is_qsa; dl.sub_idx = bl.sub_idx;
            dl.state_addr = bl.state_addr; dl.aux_state_addr = bl.aux_state_addr; dl.idx_k_addr = bl.idx_k_addr;
        }
    }
    const uint32_t hres_base = rt.alloc_dram_all_ch(kMaxBatch * 10240u);
    const uint32_t pool_gdn = rt.alloc_dram_all_ch(4u * kGdnL * 98304u);
    const uint32_t pool_conv = rt.alloc_dram_all_ch(4u * kGdnL * 3840u);
    const uint32_t pool_tail = rt.alloc_dram_all_ch(1u * kQsaL * 10240u);
    const uint32_t pool_ple = rt.alloc_dram_all_ch(4u * 46080u);
    const uint32_t pool_hres = rt.alloc_dram_all_ch(4u * 10240u);
    const uint32_t pool_kv = rt.alloc_dram_all_ch(16u * kQsaL * kKvPageB);
    const uint32_t pool_ik = rt.alloc_dram_all_ch(16u * kQsaL * 1024u);

    rt.write_bm_descriptors(bm_l.data(), bm_gd, bm_ple);
    rt.write_dec_descriptors(dec_l.data(), dec_gd, dec_ple);

    auto fill_det = [](std::vector<uint8_t> &v, uint32_t seed) {
        for (size_t i = 0; i < v.size(); ++i) { seed = seed * 1664525u + 1013904223u; v[i] = uint8_t(seed >> 24); }
    };

    // Test Case 1: `batch_mtp` on `uslot = 1`, `snap = 2`, non-aligned `prefix_len = 520` (5 pages, 2 idx_k groups, 130 blocks)!
    rt.switch_image(q38uni::ActiveImage::batch_mtp);
    constexpr uint32_t kUs = 1u, kSnap = 2u, kPrefLen = 520u, kPages = 5u;
    const uint16_t pids[kPages] = {11u, 3u, 14u, 0u, 7u}; // non-contiguous physical pool IDs!
    std::vector<uint8_t> ref_gdn(98304u), ref_conv(3840u), ref_kv(kPages * kKvPageB), ref_ik(2u * 4096u);
    std::vector<uint8_t> ref_tail(10240u), ref_ple(46080u), ref_hres(10240u), got;
    fill_det(ref_gdn, 0x111u); fill_det(ref_conv, 0x222u); fill_det(ref_kv, 0x333u);
    fill_det(ref_tail, 0x555u); fill_det(ref_ple, 0x666u); fill_det(ref_hres, 0x777u);
    // Build exact valid-block-masked ref_ik per channel (520 >> 2 = 130 blocks -> ch 0,1 have 17 lb; ch 2..7 have 16 lb!)
    std::vector<std::vector<uint8_t>> ref_ik_ch(8u, std::vector<uint8_t>(2u * 4096u, 0u));
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        const uint32_t vlb = ((kPrefLen >> 2) > ch) ? ((((kPrefLen >> 2) - 1u - ch) >> 3) + 1u) : 0u;
        uint32_t seed = 0x444u + ch * 37u;
        for (uint32_t g = 0u; g < 2u; ++g) {
            auto *t16 = (uint16_t *)(ref_ik_ch[ch].data() + g * 4096u);
            for (uint32_t row = 0u; row < 16u; ++row) {
                if (g * 16u + row >= vlb) continue;
                for (uint32_t kt = 0u; kt < 8u; ++kt)
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        seed = seed * 1664525u + 1013904223u;
                        t16[kt * 256u + i * 16u + row] = uint16_t(seed >> 16);
                    }
            }
        }
    }
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            rt.session().write_dram(c, s, bm_ple.conv_hist_addr + kUs * 46080u, ref_ple.data(), ref_ple.size());
            rt.session().write_dram(c, s, hres_base + kUs * 10240u, ref_hres.data(), ref_hres.size());
        }
        for (uint32_t l : {0u, 1u, 2u, 3u, 48u}) {
            const auto &bl = bm_l[l];
            if (!bl.is_qsa) {
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    rt.session().write_dram(c, ch, bl.state_addr + kUs * bl.state_slot_stride, ref_gdn.data(), ref_gdn.size());
                    rt.session().write_dram(c, ch, bl.aux_state_addr + kUs * bl.aux_slot_stride, ref_conv.data(), ref_conv.size());
                }
            } else {
                rt.session().write_dram(c, kUs & 7u, bl.aux_state_addr, ref_tail.data(), ref_tail.size());
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    rt.session().write_dram(c, ch, bl.state_addr + kUs * bl.state_slot_stride, ref_kv.data(), ref_kv.size());
                    rt.session().write_dram(c, ch, bl.idx_k_addr + kUs * bl.aux_slot_stride, ref_ik_ch[ch].data(), ref_ik_ch[ch].size());
                }
            }
        }
    }
    Q38CacheCopyDesc cc{};
    cc.mode = TT_Q38_CC_MODE_SAVE; cc.flags = TT_Q38_CC_FLAG_COPY_HRES;
    cc.uslot = kUs; cc.snap_slot = kSnap; cc.num_layers = kBackL; cc.has_mtp = 1u;
    cc.kv_start_page = 0u; cc.num_copy_pages = kPages; cc.prefix_len = kPrefLen; cc.kv_blk_bytes = kKvBlkB;
    cc.active_hres_addr = hres_base + kUs * 10240u;
    cc.pool_gdn_state = pool_gdn; cc.pool_gdn_conv = pool_conv; cc.pool_qsa_tail = pool_tail;
    cc.pool_ple_hist = pool_ple; cc.pool_hres = pool_hres; cc.pool_kv_pages = pool_kv; cc.pool_ik_pages = pool_ik;
    cc.qsa_layer_cnt = kQsaL; cc.gdn_layer_cnt = kGdnL;
    const double ms_sv = rt.run_cache_copy(cc, pids, kPages, false);

    // Poison active slot (ZERO_SLOT + poison KV/idx_k/H_res), then RESTORE and verify 0 bit diffs!
    cc.mode = TT_Q38_CC_MODE_ZERO_SLOT; cc.flags = 0u; cc.num_copy_pages = 0u;
    rt.run_cache_copy(cc, nullptr, 0u, false);
    std::vector<uint8_t> poison_kv(ref_kv.size(), 0xA5u), poison_ik(2u * 4096u, 0x5Au), poison_hr(10240u, 0x3Cu);
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t s = 0u; s < 4u; ++s) rt.session().write_dram(c, s, hres_base + kUs * 10240u, poison_hr.data(), poison_hr.size());
        for (uint32_t l : {3u, 48u})
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                rt.session().write_dram(c, ch, bm_l[l].state_addr + kUs * bm_l[l].state_slot_stride, poison_kv.data(), poison_kv.size());
                rt.session().write_dram(c, ch, bm_l[l].idx_k_addr + kUs * bm_l[l].aux_slot_stride, poison_ik.data(), poison_ik.size());
            }
    }
    cc.mode = TT_Q38_CC_MODE_RESTORE; cc.flags = TT_Q38_CC_FLAG_COPY_HRES; cc.num_copy_pages = kPages;
    const double ms_rs = rt.run_cache_copy(cc, pids, kPages, false);

    uint64_t diffs = 0u;
    auto cmp_dram = [&](size_t c, uint32_t ch, uint32_t addr, const std::vector<uint8_t> &ref) {
        got.assign(ref.size(), 0u);
        rt.session().read_dram(c, ch, addr, got.data(), got.size());
        for (size_t i = 0; i < ref.size(); ++i) diffs += (got[i] != ref[i]);
    };
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            cmp_dram(c, s, bm_ple.conv_hist_addr + kUs * 46080u, ref_ple);
            cmp_dram(c, s, hres_base + kUs * 10240u, ref_hres);
        }
        for (uint32_t l : {0u, 1u, 2u, 3u, 48u}) {
            const auto &bl = bm_l[l];
            if (!bl.is_qsa) {
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    cmp_dram(c, ch, bl.state_addr + kUs * bl.state_slot_stride, ref_gdn);
                    cmp_dram(c, ch, bl.aux_state_addr + kUs * bl.aux_slot_stride, ref_conv);
                }
            } else {
                cmp_dram(c, kUs & 7u, bl.aux_state_addr, ref_tail);
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    cmp_dram(c, ch, bl.state_addr + kUs * bl.state_slot_stride, ref_kv);
                    cmp_dram(c, ch, bl.idx_k_addr + kUs * bl.aux_slot_stride, ref_ik_ch[ch]);
                }
            }
        }
    }

    // Test Case 2: Track 1 `decode` RESTORE -> L1 load -> ZERO DRAM -> L1 flush round-trip on uslot = 0!
    rt.switch_image(q38uni::ActiveImage::decode);
    cc.mode = TT_Q38_CC_MODE_RESTORE; cc.flags = TT_Q38_CC_FLAG_LOAD_L1 | TT_Q38_CC_FLAG_COPY_HRES;
    cc.uslot = 0u; cc.has_mtp = 0u; cc.active_hres_addr = hres_base;
    const double ms_dec_rs = rt.run_cache_copy(cc, pids, kPages, false);
    uint64_t dec_diffs = 0u;
    auto cmp_dec = [&](size_t c, uint32_t ch, uint32_t addr, const std::vector<uint8_t> &ref) {
        got.assign(ref.size(), 0u);
        rt.session().read_dram(c, ch, addr, got.data(), got.size());
        for (size_t i = 0; i < ref.size(); ++i) dec_diffs += (got[i] != ref[i]);
    };
    // Verify restored DRAM slot 0 BEFORE L1-flush round-trip (covers ttsim 1-lead where QSA tail lives in DRAM!)
    for (size_t c = 0; c < nc; ++c) {
        cmp_dec(c, 0u, dec_l[3].aux_state_addr, ref_tail);
        for (uint32_t s = 0u; s < 4u; ++s) cmp_dec(c, s, hres_base, ref_hres);
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            cmp_dec(c, ch, dec_l[3].state_addr, ref_kv);
            cmp_dec(c, ch, dec_l[3].idx_k_addr, ref_ik_ch[ch]);
        }
    }
    cc.mode = TT_Q38_CC_MODE_ZERO_SLOT; cc.flags = 0u; cc.num_copy_pages = 0u;
    rt.run_cache_copy(cc, nullptr, 0u, false); // zeroes DRAM slot 0 while L1 holds restored state!
    cc.mode = TT_Q38_CC_MODE_SYNC_L1; cc.flags = TT_Q38_CC_FLAG_FLUSH_L1;
    rt.run_cache_copy(cc, nullptr, 0u, false); // flushes L1 (incl. transposed conv!) back to DRAM slot 0!
    for (size_t c = 0; c < nc; ++c) {
        for (uint32_t s = 0u; s < 4u; ++s) cmp_dec(c, s, dec_ple.conv_hist_addr, ref_ple);
        if (rt.is_silicon()) {
            cmp_dec(c, 0u, dec_l[3].aux_state_addr, ref_tail);
            for (uint32_t l : {0u, 1u, 2u}) {
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    cmp_dec(c, ch, dec_l[l].state_addr, ref_gdn);
                    cmp_dec(c, ch, dec_l[l].aux_state_addr, ref_conv);
                }
            }
        }
    }

    const bool ok = (diffs == 0u && dec_diffs == 0u);
    std::printf("%s [cache-unit %zuch]: bm_save=%.2f ms bm_restore=%.2f ms dec_restore=%.2f ms | "
                "bm_diffs=%llu dec_diffs=%llu\n",
                ok ? "PASS" : "FAIL", nc, ms_sv, ms_rs, ms_dec_rs, (unsigned long long)diffs,
                (unsigned long long)dec_diffs);
    return ok;
}

} // namespace

bool run_qwen38_t5_check(TtFirmwareBackend backend, const char *sim_path, size_t chips, const char *model_dir,
                         const char *only) {
    const std::string filt(only ? only : "all");
    const bool do_unit = (filt == "all" || filt == "cache-unit");
    const bool do_sw = (filt == "all" || filt == "switch-stress") && model_dir && *model_dir;
    const bool do_wc = (filt == "all" || filt == "warm-cold") && model_dir && *model_dir;
    const bool do_vis = (filt == "all" || filt == "vision") && model_dir && *model_dir;

    bool ok = true;
    if (do_unit) {
        q38uni::Qwen38UnifiedRuntime rt;
        rt.open(backend, sim_path, chips, get_t5_blobs());
        ok = run_cache_unit_check(rt) && ok;
    }
    if (do_sw || do_wc || do_vis) {
        q38uni::Qwen38UnifiedRuntime rt;
        rt.open(backend, sim_path, chips, get_t5_blobs());
        ok = q38t5::run_switch_stress_and_warm_cold(rt, std::string(model_dir), do_sw, do_wc, do_vis) && ok;
    }
    return ok;
}
