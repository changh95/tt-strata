// tt-strata Q-D D3-5b-5: the IQ codebooks the device's cold-expert decoders (ds41_iqdec.h) read from L1, built from ggml's own tables
// (ggml-common.h, as tt/tools/ds41_iqdec_check.py builds D2-a's tables.bin): iq2xxs_grid (2,048 B), iq2xs_grid (4,096 B),
// iq1s_grid (16,384 B), sign8 (1,024 B: ksigns_iq2xs spread to 0x80 per byte) and ksigns_iq2xs (128 B) = 23,680 B.
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include "ds41_lane.h"

#include <cstring>

void ds41_iq_tables_blob(uint8_t *out) {
    uint32_t sign8[256];
    for (uint32_t i = 0; i < 128u; ++i) {
        uint64_t v = 0;
        for (uint32_t j = 0; j < 8u; ++j) {
            if (ksigns_iq2xs[i] & (1u << j)) v |= uint64_t(0x80) << (8u * j);
        }
        sign8[2u * i] = uint32_t(v);
        sign8[2u * i + 1u] = uint32_t(v >> 32);
    }
    uint8_t *p = out;
    std::memcpy(p, iq2xxs_grid, 2048);
    p += 2048;
    std::memcpy(p, iq2xs_grid, 4096);
    p += 4096;
    std::memcpy(p, iq1s_grid, 16384);
    p += 16384;
    std::memcpy(p, sign8, 1024);
    p += 1024;
    std::memcpy(p, ksigns_iq2xs, 128);
}
