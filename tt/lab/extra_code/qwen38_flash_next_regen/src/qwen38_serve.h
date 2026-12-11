// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>

#include "qwen38_fw.h"
#include "qwen38_host_tier.h"
#include "tt_backend.h"

namespace q38srv {

enum class VisionMode { auto_load, force_on, off };

struct ServeOpts {
    TtFirmwareBackend backend = TtFirmwareBackend::silicon;
    const char *sim_path = nullptr;
    std::string model_dir;
    std::string host = "127.0.0.1";
    uint16_t port = 8080u;
    std::string served_model_name = "Qwen/Qwen3.8-Flash-Next";
    uint32_t max_users = 8u;           // --users 1..8
    uint32_t max_seq_len = 36864u;     // --context 8192..262144 (alias --max-seq)
    uint32_t mtp_k = 4u;               // --mtp 0..4 (adaptive <= 32/B - 1 for B>=2)
    uint32_t router_wfmt = TT_Q38_WFMT_BFP8; // --router-fmt bfp8|bf16
    uint32_t sh_wfmt = TT_Q38_WFMT_BFP4;     // --shexp-fmt bfp4|bfp8
    int32_t prefix_cache_slots = -1;   // -1 = auto, 0 = disabled (--no-prefix-cache), >0 = fixed N
    VisionMode vision_mode = VisionMode::auto_load; // auto if vision-bfp8.ttq present, --vision, --no-vision
    bool kv_bfp4 = false;
    uint32_t bm_flags = 0u;            // tt-strata Q-L A3: extra batch_mtp compute flags (TT_BM_FLAG_HIFI2); 0 = tt-lab's default
    uint32_t dec_flags = 0u;           // tt-strata Q-L A3: extra decode compute flags (TT_DEC_FLAG_HIFI2); 0 = tt-lab's default
    // tt-strata Q-L B2: budgeted GDDR6 + pinned host-RAM expert tier (0 = use env/defaults).
    uint32_t expert_budget_pct = 0u;   // 0 = env (default 100); 1..100 = explicit budget %
    uint32_t expert_spares = 0u;       // 0 = env/auto (4 when budgeted); 1..64 = explicit spares/layer
    uint32_t adapt_every = 0u;         // 0 = env (default 4); 0xFFFFFFFFu = off (static); 1..1024 = explicit interval
    uint32_t adapt_swaps = 0u;         // 0 = env (default 96); 1..512 = explicit max swaps/cycle
    std::string expert_profile_path;   // empty = env; "none" = disable STRP profile
    // tt-strata Q-L C2-1: a host-RAM tier under the GDDR6 prefix cache (qwen38_prefix_host_tier.h); 0 bytes = off.
    uint64_t prefix_ram_bytes = 0u;
    uint32_t prefix_spill_min = 2048u;   // evicted entries shorter than this are not kept in RAM
    uint32_t prefix_restore_min = 256u;  // a RAM entry is written back when it beats the GDDR6 match by at least this many tokens
    // tt-strata Q-L C2-2: an SSD tier under the RAM tier (qwen38_prefix_file.h); 0 bytes = off. The directory must exist; its *.q38pfx
    // files are removed at load.
    uint64_t prefix_ssd_bytes = 0u;
    std::string prefix_ssd_dir;
};

bool run_qwen38_serve(const ServeOpts &opts);

// Legacy overload kept for internal callers.
inline bool run_qwen38_serve(TtFirmwareBackend backend, const char *sim_path, const char *model_dir, const char *host,
                             uint16_t port, uint32_t max_seq_len, bool kv_bfp4) {
    ServeOpts o{};
    o.backend = backend;
    o.sim_path = sim_path;
    o.model_dir = model_dir ? model_dir : "";
    o.host = host ? host : "127.0.0.1";
    o.port = port;
    o.max_seq_len = max_seq_len;
    o.kv_bfp4 = kv_bfp4;
    return run_qwen38_serve(o);
}

} // namespace q38srv
