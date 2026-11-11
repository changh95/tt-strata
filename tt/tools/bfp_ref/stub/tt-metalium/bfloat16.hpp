// Minimal stand-in for tt-metal's <tt-metalium/bfloat16.hpp>: bfp_simd.hpp only needs a 16-bit `bfloat16` type for its template instantiations.
#pragma once
#include <cstdint>

class bfloat16 {
public:
    uint16_t uint16_data;
};
