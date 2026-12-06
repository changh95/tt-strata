// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "qwen38_sampler.h"
#include "tt_backend.h"

bool run_qwen38_bm_device(TtFirmwareBackend backend, const char *sim_path, const char *model_dir, const char *prompt,
                          size_t max_tokens, size_t batch_size, size_t mtp_k, bool distinct_prompts, bool kv_bfp4,
                          uint32_t max_seq_len, uint32_t max_layers, uint32_t router_wfmt, uint32_t sh_wfmt,
                          const q38::SamplerParams &sampler_params = {});
