// tt-strata Q-D D3: `tt-lab ds41-bm-check`, the DeepSeek decode image's component checks on the device (ds41_bm_check.cpp).
#pragma once

#include <cstddef>

#include "tt_backend.h"

bool run_ds41_bm_check(TtFirmwareBackend backend, const char *sim_path, size_t num_chips, const char *only);
