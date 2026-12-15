// tt-strata Q-D D3-2: tt-lab's own strip packers (the vendored, unchanged requant.cpp) behind a C ABI for tt/lab/convert/convert_ds41.py.
// Each call packs a row-major float32 [rows, cols] matrix (rows % 16 == 0, cols % 16 == 0) the way `lab_convert pack-strips` does
// (lab_convert.cpp: strip s = rows 16 s .. 16 s + 15, at s * cols * bytes-per-column), so the bytes are the firmware's own formats:
// 3 (bfp4 strips, 9 B a column) and 8 (bfp8 qstrips, 17 B a column). Built by convert_ds41.py with build_lab_convert.sh's options.
#include "requant.h"

#include <cstddef>
#include <cstdint>

extern "C" {

int ds41_pack_bfp4(const float *x, size_t rows, size_t cols, uint8_t *out) {
    if (rows % 16u != 0u || cols % 16u != 0u) {
        return 1;
    }
    for (size_t s = 0; s < rows / 16u; ++s) {
        pack_bfp4_strip(x + s * 16u * cols, cols, out + s * cols * 9u);
    }
    return 0;
}

int ds41_pack_bfp8q(const float *x, size_t rows, size_t cols, uint8_t *out) {
    if (rows % 16u != 0u || cols % 16u != 0u) {
        return 1;
    }
    for (size_t s = 0; s < rows / 16u; ++s) {
        pack_bfp8_qstrip(x + s * 16u * cols, cols, out + s * cols * 17u);
    }
    return 0;
}

}  // extern "C"
