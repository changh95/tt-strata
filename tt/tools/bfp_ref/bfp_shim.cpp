// A thin C wrapper around tt-metal's real host row packer (tt_metal/impl/data_format/bfp_simd.hpp) so that tt/tests/test_bfp.py can compare it bit for bit
// with tt/tools/bfp.py. The header needs only a `bfloat16` type from <tt-metalium/bfloat16.hpp>; stub/ provides a minimal one. Nothing else of tt-metal is used.
#include <cstddef>
#include <cstdint>

#include "bfp_simd.hpp"

using tt::tt_metal::bfp_simd::Isa;

extern "C" int bfp_pack_rows(int bits, int isa, const float* src, size_t rows, uint8_t* exps, uint8_t* codes) {
    Isa which = isa == 1 ? Isa::Scalar : (isa == 2 ? Isa::Avx2 : (isa == 3 ? Isa::Avx512 : Isa::Auto));
    if (bits == 3) {
        auto pack = tt::tt_metal::bfp_simd::select_row_packer<3, float>(which);
        if (!pack) return 1;
        for (size_t r = 0; r < rows; ++r) pack(src + 16 * r, exps + r, codes + r * 8);
        return 0;
    }
    if (bits == 7) {
        auto pack = tt::tt_metal::bfp_simd::select_row_packer<7, float>(which);
        if (!pack) return 1;
        for (size_t r = 0; r < rows; ++r) pack(src + 16 * r, exps + r, codes + r * 16);
        return 0;
    }
    return 2;
}
