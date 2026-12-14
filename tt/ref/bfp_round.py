"""tt-lab's BFP packer as a rounding of float32 values in place (C, via ctypes): every section of 16 consecutive values gets
`choose_bfp_exponent` and each value `pack_bfp_value`, then the packed value is read back, which is what the device holds.

The three functions below are copied from tt/lab/extra_code/qwen38_flash_next_regen/src/requant.cpp (lines 36-83 at 7f02d5a0: the fma
in the error sum included); tests/test_ds_ref.py pins the result to lab_emu.lab_bfp_round (the Python port checked against the C
packer). It is about 100x faster than the Python port, so ds_ref can round each routed expert as it loads (`--experts bfp4`, Q-D D2-b).
The library is built once into <data>/build (g++ or clang++, -O3 -march=x86-64-v3 -ffp-contract=off: the fma is an instruction there, the same value) and keyed by the source's hash. ctypes releases the
GIL during the call, so pool threads round their chunks in parallel.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import paths  # noqa: E402

SRC = r"""
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {
constexpr size_t bfp_section = 16;

uint8_t pack_bfp_value(float value, uint8_t exponent, uint32_t magnitude_bits) {
    const uint32_t sign = std::signbit(value) ? 1u : 0u;
    const uint32_t max_magnitude = (1u << magnitude_bits) - 1u;
    const float scale = std::ldexp(1.0f, int(exponent) - 127 - int(magnitude_bits - 1));
    uint32_t magnitude = uint32_t(std::floor(std::fabs(value) / scale + 0.5f));

    if (!magnitude) {
        return 0;
    }
    magnitude = std::min(magnitude, max_magnitude);
    return uint8_t(magnitude | (sign << magnitude_bits));
}

double bfp_section_error(const float *values, uint8_t exponent, uint32_t magnitude_bits) {
    double error = 0.0;
    const uint32_t max_magnitude = (1u << magnitude_bits) - 1u;
    const float scale = std::ldexp(1.0f, int(exponent) - 127 - int(magnitude_bits - 1));

    for (size_t i = 0; i < bfp_section; ++i) {
        uint32_t magnitude = uint32_t(std::floor(std::fabs(values[i]) / scale + 0.5f));
        magnitude = std::min(magnitude, max_magnitude);
        const float unpacked = std::signbit(values[i]) ? -scale * float(magnitude) : scale * float(magnitude);
        const double delta = double(unpacked) - double(values[i]);
        error = std::fma(delta, delta, error);
    }
    return error;
}

uint8_t choose_bfp_exponent(const float *values, uint32_t magnitude_bits) {
    uint8_t max_exp = 0;
    for (size_t i = 0; i < bfp_section; ++i) {
        const float value = values[i];
        if (value == 0.0f) {
            continue;
        }
        const uint32_t raw = std::bit_cast<uint32_t>(std::fabs(value));
        max_exp = std::max(max_exp, uint8_t((raw >> 23) & 255));
    }
    if (max_exp <= 1) {
        return max_exp;
    }

    const double max_error = bfp_section_error(values, max_exp, magnitude_bits);
    const double smaller_error = bfp_section_error(values, uint8_t(max_exp - 1), magnitude_bits);
    if (smaller_error < max_error) {
        return uint8_t(max_exp - 1);
    }
    return max_exp;
}

// Fast path, the same bits: for an exponent e >= 3 (magnitude_bits <= 8) the scale 2^(e - 127 - (magnitude_bits - 1)) and its inverse
// are normal floats and exact powers of two, so |v| * inverse is the same correctly rounded value as |v| / scale, and the bit pattern
// replaces std::ldexp. Smaller exponents (denormal scales) take the functions above as they are.
inline float pow2_normal(int n) { return std::bit_cast<float>(uint32_t(n + 127) << 23); }

double section_error_fast(const float *values, uint8_t exponent, uint32_t magnitude_bits) {
    double error = 0.0;
    const uint32_t max_magnitude = (1u << magnitude_bits) - 1u;
    const int n = int(exponent) - 127 - int(magnitude_bits - 1);
    const float scale = pow2_normal(n), inverse = pow2_normal(-n);
    for (size_t i = 0; i < bfp_section; ++i) {
        uint32_t magnitude = uint32_t(std::floor(std::fabs(values[i]) * inverse + 0.5f));
        magnitude = std::min(magnitude, max_magnitude);
        const float unpacked = std::signbit(values[i]) ? -scale * float(magnitude) : scale * float(magnitude);
        const double delta = double(unpacked) - double(values[i]);
        error = std::fma(delta, delta, error);
    }
    return error;
}
}  // namespace

extern "C" void strata_bfp_round(float *x, size_t n_sections, uint32_t magnitude_bits) {
    const uint32_t max_magnitude = (1u << magnitude_bits) - 1u;
    for (size_t s = 0; s < n_sections; ++s, x += bfp_section) {
        uint8_t max_exp = 0;
        for (size_t i = 0; i < bfp_section; ++i) {
            if (x[i] != 0.0f) {
                max_exp = std::max(max_exp, uint8_t((std::bit_cast<uint32_t>(std::fabs(x[i])) >> 23) & 255));
            }
        }
        uint8_t e = max_exp;
        if (max_exp <= 3 || magnitude_bits > 8) {
            e = choose_bfp_exponent(x, magnitude_bits);
        } else if (section_error_fast(x, uint8_t(max_exp - 1), magnitude_bits) < section_error_fast(x, max_exp, magnitude_bits)) {
            e = uint8_t(max_exp - 1);
        }
        if (e < 3 || magnitude_bits > 8) {
            const float scale = std::ldexp(1.0f, int(e) - 127 - int(magnitude_bits - 1));
            for (size_t i = 0; i < bfp_section; ++i) {
                const uint8_t b = pack_bfp_value(x[i], e, magnitude_bits);
                const float m = float(b & max_magnitude) * scale;
                x[i] = (b >> magnitude_bits) ? -m : m;
            }
            continue;
        }
        const int n = int(e) - 127 - int(magnitude_bits - 1);
        const float scale = pow2_normal(n), inverse = pow2_normal(-n);
        for (size_t i = 0; i < bfp_section; ++i) {
            uint32_t magnitude = uint32_t(std::floor(std::fabs(x[i]) * inverse + 0.5f));
            magnitude = std::min(magnitude, max_magnitude);
            const float m = float(magnitude) * scale;
            x[i] = (magnitude && std::signbit(x[i])) ? -m : m;      // pack_bfp_value writes magnitude 0 as +0
        }
    }
}
"""
_lib = None
_lock = threading.Lock()


def lib() -> ctypes.CDLL:
    global _lib
    with _lock:                                                                # pool threads call this together on first use
        if _lib is None:
            _lib = _build()
    return _lib


def _build() -> ctypes.CDLL:
    key = hashlib.sha256(SRC.encode() + b"v3 -O3 -march=x86-64-v3").hexdigest()[:12]
    out = Path(os.environ.get("TT_STRATA_BUILD_DIR") or paths.DATA / "build") / f"libstrata_bfp_round-{key}.so"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        src = out.with_suffix(".cpp")
        src.write_text(SRC)
        cxx = shutil.which("clang++-20") or shutil.which("g++") or shutil.which("c++")
        if cxx is None:
            raise RuntimeError("no C++ compiler (clang++-20, g++ or c++) to build the BFP rounding")
        tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
        subprocess.run([cxx, "-std=c++20", "-O3", "-march=x86-64-v3", "-ffp-contract=off", "-fPIC", "-shared", str(src), "-o", str(tmp)], check=True,
                       capture_output=True)
        os.replace(tmp, out)
    so = ctypes.CDLL(str(out))
    so.strata_bfp_round.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    so.strata_bfp_round.restype = None
    return so


def round_bfp_(x: np.ndarray, magnitude_bits: int) -> np.ndarray:
    """Round a C-contiguous float32 array in place, sections of 16 along the flattened last dim (a multiple of 16); returns x."""
    if x.dtype != np.float32 or not x.flags["C_CONTIGUOUS"] or x.shape[-1] % 16:
        raise ValueError("round_bfp_: a C-contiguous float32 array whose last dim is a multiple of 16")
    lib().strata_bfp_round(x.ctypes.data, x.size // 16, magnitude_bits)
    return x
