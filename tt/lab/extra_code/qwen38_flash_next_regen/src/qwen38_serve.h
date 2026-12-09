// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>

#include "qwen38_fw.h"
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
