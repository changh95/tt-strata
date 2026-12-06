// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host check & micro-benchmark interface for Track 1 dedicated B=1 decode firmware.
#pragma once

#include <cstddef>
#include <cstdint>

#include "tt_backend.h"

namespace q38dec_host {
extern const uint8_t brisc_qwen38_decode_program[];
extern const size_t brisc_qwen38_decode_program_size;
} // namespace q38dec_host

bool run_qwen38_dec_check(TtFirmwareBackend backend, const char *sim_path, size_t chips, const char *only);
