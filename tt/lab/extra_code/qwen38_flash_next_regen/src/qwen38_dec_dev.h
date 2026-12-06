// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host interface for Track 1 dedicated B=1 plain decode real-weight runner (`qwen38-dec-run`).
#pragma once

#include <cstddef>
#include <cstdint>

#include "qwen38_sampler.h"
#include "tt_backend.h"

bool run_qwen38_dec_device(TtFirmwareBackend backend, const char *sim_path, const char *model_dir, const char *prompt,
                           size_t max_tokens, bool kv_bfp4, size_t bench_iters, uint32_t max_seq_len,
                           uint32_t max_layers, uint32_t router_wfmt, uint32_t sh_wfmt,
                           const q38::SamplerParams &sampler_params = {});
