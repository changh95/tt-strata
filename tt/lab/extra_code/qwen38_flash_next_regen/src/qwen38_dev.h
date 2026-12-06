// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host interface for the unified TP4 Qwen3.8-Flash-Next (qwen4_exp) 480-core QB2 engine.
#pragma once

#include <cstddef>
#include <cstdint>

#include "tt_backend.h"

namespace q38dev {
extern const uint8_t brisc_qwen38_program[];
extern const size_t brisc_qwen38_program_size;
} // namespace q38dev

// Runs P1/P2 unit & composed checks bit-exact against the host device proxy on ttsim or QB2 silicon:
//   --only NAME selects one check from:
//     matvec, gr, gdn, qsa4096, moe, ple, head, mtp, stack2, stack48 (nullptr runs all).
bool run_qwen38_check(TtFirmwareBackend backend, const char *sim_path, size_t chips, const char *only);

// Loads real Qwen3.8-Flash-Next TTQ + PLE weights onto 4-chip QB2 (or ttsim smoke), runs greedy generation,
// validates deterministic output md5, and prints per-stage cycles / unprofiled tok/s.
bool run_qwen38_device(TtFirmwareBackend backend, const char *sim_path, const char *model_dir, const char *prompt,
                       size_t max_tokens, bool kv_bfp4, bool trace_rms, size_t bench_iters,
                       uint32_t max_seq_len = 8192u, uint32_t max_layers = 48u);
