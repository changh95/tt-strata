"""tt/tools/bfp.py against tt-metal's real C++ row packer (bfp_simd.hpp), bit for bit, plus known values and properties. Device-free.

The C++ side is compiled from the pinned tt-metal checkout (default ~/experiments/strata-deps/tt-metal, or $TT_METAL_HOME) through tt/tools/bfp_ref/bfp_shim.cpp;
the tests skip when the checkout or a C++ compiler is missing.
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import bfp
import dequant

TOOLS = Path(__file__).resolve().parents[1] / "tools"
METAL = Path(os.environ.get("TT_METAL_HOME") or Path.home() / "experiments" / "strata-deps" / "tt-metal")
HEADER = METAL / "tt_metal" / "impl" / "data_format" / "bfp_simd.hpp"


@pytest.fixture(scope="module")
def ref():
    cxx = shutil.which("clang++-20") or shutil.which("c++")
    if not HEADER.exists() or cxx is None:
        pytest.skip("pinned tt-metal checkout or a C++ compiler is not available")
    shim = TOOLS / "bfp_ref" / "bfp_shim.cpp"
    key = hashlib.sha256(HEADER.read_bytes() + shim.read_bytes()).hexdigest()[:12]
    out = dequant.build_dir() / f"libbfpref-{key}.so"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([cxx, "-std=c++20", "-O2", "-fPIC", "-shared", f"-I{TOOLS / 'bfp_ref' / 'stub'}", f"-I{HEADER.parent}", str(shim), "-o", str(out)],
                       check=True, capture_output=True)
    lib = ctypes.CDLL(str(out))
    lib.bfp_pack_rows.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]

    def pack(x, bits, isa):
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 16)
        exps = np.zeros(x.shape[0], dtype=np.uint8)
        codes = np.zeros((x.shape[0], 16 * (bits + 1) // 8), dtype=np.uint8)
        rc = lib.bfp_pack_rows(bits, isa, x.ctypes.data, x.shape[0], exps.ctypes.data, codes.ctypes.data)
        return rc, exps, codes
    return pack


def sample(n_rows: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mag = np.exp(rng.uniform(np.log(1e-6), np.log(1e2), size=(n_rows, 16)))
    x = (mag * rng.choice([-1.0, 1.0], size=mag.shape)).astype(np.float32)
    x[rng.random(x.shape) < 0.05] = 0.0                               # exact zeros
    x[::7, :] *= np.float32(1e-3)                                     # rows with very different scales
    return x


@pytest.mark.parametrize("bits", [3, 7])
@pytest.mark.parametrize("isa,name", [(1, "scalar"), (0, "auto"), (2, "avx2"), (3, "avx512")])
def test_numpy_encoder_equals_the_cpp_packer_bit_for_bit(ref, bits, isa, name):
    x = sample(20000, seed=bits * 10 + isa)
    rc, exps, codes = ref(x, bits, isa)
    if rc != 0:
        pytest.skip(f"the {name} packer is not available on this CPU")
    my_exps, my_codes = bfp.pack_bytes(x, bits)
    assert np.array_equal(exps, my_exps), f"shared exponents differ ({name}, bits {bits})"
    assert np.array_equal(codes, my_codes), f"codes differ ({name}, bits {bits})"


def test_known_values_bfp4():
    row = np.array([1.0, 0.5, 0.3, 1.99, -0.9, 0.05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    q = bfp.quantize(row, 3)
    # E = 127, step 2^-2: 1.0 -> 4 steps; 0.5 -> 2; 0.3 -> round(1.2) = 1; 1.99 -> round(7.96) = 8, saturated at 7 -> 1.75; -0.9 -> -round(3.6) = -4 -> -1.0; 0.05 -> 0
    assert list(q[:6]) == [1.0, 0.5, 0.25, 1.75, -1.0, 0.0] and not np.any(q[6:])


def test_known_values_bfp8_is_much_finer():
    row = np.zeros(16, dtype=np.float32)
    row[:3] = [1.0, 0.3, -0.011]
    q = bfp.quantize(row, 7)
    # E = 127, step 2^-6 = 0.015625: 0.3 -> 19.2 -> 19 steps; -0.011 -> 0.7 -> 1 step
    assert list(q[:3]) == [1.0, 19 / 64, -1 / 64]


def test_idempotent_zero_rows_and_axis_handling():
    x = sample(64, seed=5).reshape(64, 16)
    for bits in (3, 7):
        q = bfp.quantize(x, bits)
        assert np.array_equal(bfp.quantize(q, bits), q)
    assert not np.any(bfp.quantize(np.zeros((4, 16), dtype=np.float32), 3))
    m = np.random.default_rng(3).standard_normal((32, 48)).astype(np.float32)
    assert np.array_equal(bfp.quantize(m, 3, axis=1).T, bfp.quantize(m.T, 3, axis=0))     # grouping along either axis is consistent
    with pytest.raises(ValueError):
        bfp.quantize(np.zeros((4, 20), dtype=np.float32), 3)
