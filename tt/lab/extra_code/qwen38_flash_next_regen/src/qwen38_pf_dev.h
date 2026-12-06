// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "tt_backend.h"

struct Qwen38PfRunOpts {
    TtFirmwareBackend backend = TtFirmwareBackend::silicon;
    const char *sim_path = nullptr;
    const char *model_dir = nullptr;
    const char *prompt = nullptr;
    const char *prompt_file = nullptr;
    const char *tokens_csv = nullptr;
    const char *handoff = "none"; // "none", "t1", "t2", "t2-mtp4"
    const char *dump_logits = nullptr;
    uint32_t prompt_tokens = 0u;  // synthetic/repeated prompt token length (e.g. 2048, 8192, 32768, 131072)
    uint32_t chunk_size = 2048u;  // 2048 or 4096
    uint32_t max_seq_len = 0u;    // 0 = auto
    uint32_t max_layers = 48u;
    size_t max_tokens = 32u;      // decode tokens after handoff
    size_t runs = 1u;             // multi-run median benchmark
    bool needle_test = false;     // 5-needle recall test at prompt_tokens length!
};

bool run_qwen38_pf_device(const Qwen38PfRunOpts &opts);
