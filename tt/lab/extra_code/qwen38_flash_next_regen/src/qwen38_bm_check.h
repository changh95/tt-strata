// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "tt_backend.h"

namespace q38bm_host {
extern const uint8_t brisc_qwen38_batch_mtp_program[];
extern const size_t brisc_qwen38_batch_mtp_program_size;
} // namespace q38bm_host

bool run_qwen38_bm_check(TtFirmwareBackend backend, const char *sim_path, size_t num_chips, const char *only);
