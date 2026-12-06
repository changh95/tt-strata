// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include "tt_backend.h"

bool run_qwen38_grammar_check(TtFirmwareBackend backend, const char *sim_path, size_t chips);
