// tt-strata Q-D D3-4: the host side of DeepSeek's engine that runs on the pack's own codes with ggml-cpu (ds41_lane.cpp, built with
// the ggml headers as system headers): rows of a quantized tensor to F32 (the embedding, the Engram rows) and the CPU lane's
// experts (docs/tt/deepseek-lab.md "D3-0": the experts the device does not hold, from their IQ codes in host memory).
#pragma once

#include <cstddef>
#include <cstdint>

// n values of a GGUF tensor of ggml type `type` starting at `src` (whole blocks) to F32.
void ds41_dequant(uint32_t type, const void *src, float *dst, int64_t n);

// One routed expert's rows in the pack: w1 / w3 [2304 rows of 5120], w2 [5120 rows of 2304], their ggml types.
// D3-5b-5: with `part` set, the rows are read from the cold arenas instead: part[c] = chip c's entry (its 576 w1 rows from 576 c,
// then its 576 w3 rows, then its 1,280 w2 rows from 1,280 c), the same bytes as the pack's (w1 / w3 / w2 are ignored).
struct Ds41LaneExpert {
    const uint8_t *w1, *w3, *w2;
    uint32_t t13, t2;
    const uint8_t *const *part = nullptr;
};

// y[5120] += w2 . (wt * swiglu(w1 . x, w3 . x)) with ggml-cpu's vec_dot (x and the hidden quantized to each type's vec_dot type,
// Q8_K for the IQ types), rows split over `threads` threads. swiglu is ds41_swiglu with clamp lim.
void ds41_lane_expert(const Ds41LaneExpert &e, const float *x, float wt, float lim, float *y, uint32_t threads);

// D3-5b-5: the device's IQ codebooks (23,680 B, ds41_iqdec.h's layout), from ggml's tables (ds41_iqtab.cpp).
void ds41_iq_tables_blob(uint8_t *out);
