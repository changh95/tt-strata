// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Track 3 single-copy TP4 prefill firmware binaries and component verification entry point.
#pragma once

#include <cstddef>
#include <cstdint>

#include "tt_backend.h"

namespace q38pf_host {
extern const uint8_t brisc_qwen38_prefill_program[];
extern const size_t brisc_qwen38_prefill_program_size;
extern const uint8_t trisc0_pf_program[];
extern const size_t trisc0_pf_program_size;
extern const uint8_t trisc1_pf_program[];
extern const size_t trisc1_pf_program_size;
extern const uint8_t trisc2_pf_program[];
extern const size_t trisc2_pf_program_size;
} // namespace q38pf_host

bool run_qwen38_pf_check(TtFirmwareBackend backend, const char *sim_path, size_t chips, const char *only);
