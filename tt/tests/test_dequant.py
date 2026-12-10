"""tt/tools/dequant.py: Strata's ggml dequantizers against two independent oracles. Device-free; needs a C compiler and numpy.

Q2_0 (Strata's own type, `ggml-quants.c:439-457`) against a numpy formula written from the documented bit layout; every other type against the `gguf` Python package
(llama.cpp's separate numpy implementation).
"""
import numpy as np
import pytest

import dequant
import gguf_header as gh

gguf = pytest.importorskip("gguf")
from gguf import GGMLQuantizationType as Q  # noqa: E402
from gguf import quants as gq  # noqa: E402

try:
    dequant.lib()
except Exception as e:  # noqa: BLE001
    pytest.skip(f"cannot build the dequantizer here: {e}", allow_module_level=True)

rng = np.random.default_rng(1234)


def q2_0_oracle(raw: np.ndarray, n: int) -> np.ndarray:
    """block = fp16 d + 16 bytes; element j: code = (qs[j//4] >> (2*(j%4))) & 3 with 00=-1, 01=0, 10=+1, 11=+2; value (code-1)*d."""
    blocks = raw.reshape(-1, 18)
    d = blocks[:, :2].copy().view("<f2").astype(np.float32).reshape(-1, 1)
    qs = blocks[:, 2:]
    j = np.arange(64)
    codes = (qs[:, j // 4] >> (2 * (j % 4))) & 3
    return ((codes.astype(np.int32) - 1) * d).reshape(-1)[:n]


def random_blocks(type_name: str, n_blocks: int) -> bytes:
    _n, blck, tsize = next(t for t in gh.TYPES.values() if t[0] == type_name)
    raw = rng.integers(0, 256, size=(n_blocks, tsize), dtype=np.uint8)
    return raw.tobytes()


def test_q2_0_matches_the_documented_layout_on_random_blocks():
    raw = rng.integers(0, 256, size=(200, 18), dtype=np.uint8)
    raw[:, 1] = (raw[:, 1] & 0x3B)                                   # keep the fp16 scale finite (exponent bits not all ones)
    got = dequant.dequantize("Q2_0", raw.tobytes(), 200 * 64)
    want = q2_0_oracle(raw, 200 * 64)
    assert got.shape == want.shape and np.array_equal(got, want)


def test_q2_0_known_values():
    d = np.float16(0.5).tobytes()
    qs = bytes([0b11_10_01_00] + [0b00_00_00_00] * 15)               # first four codes 0,1,2,3, the other 60 codes 0
    out = dequant.dequantize("Q2_0", d + qs, 64)
    assert list(out[:4]) == [-0.5, 0.0, 0.5, 1.0] and np.all(out[4:] == -0.5)


TYPE_TO_GGUF = {"Q4_0": Q.Q4_0, "Q5_0": Q.Q5_0, "Q8_0": Q.Q8_0, "Q3_K": Q.Q3_K, "Q4_K": Q.Q4_K, "Q5_K": Q.Q5_K, "Q6_K": Q.Q6_K,
                "IQ2_XS": Q.IQ2_XS, "IQ2_S": Q.IQ2_S, "IQ3_XXS": Q.IQ3_XXS, "IQ3_S": Q.IQ3_S, "IQ4_NL": Q.IQ4_NL,
                "IQ4_XS": Q.IQ4_XS}


@pytest.mark.parametrize("name", sorted(TYPE_TO_GGUF))
def test_other_types_agree_with_the_independent_gguf_implementation(name):
    _n, blck, tsize = next(t for t in gh.TYPES.values() if t[0] == name)
    n_blocks = 64
    raw = random_blocks(name, n_blocks)
    ours = dequant.dequantize(name, raw, n_blocks * blck)
    theirs = gq.dequantize(np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, tsize), TYPE_TO_GGUF[name]).reshape(-1)
    assert ours.shape == theirs.shape
    assert np.array_equal(np.isfinite(ours), np.isfinite(theirs))   # random scales can be inf/NaN: both must agree where
    ok = np.isfinite(ours)
    assert ok.mean() > 0.5
    np.testing.assert_allclose(ours[ok], theirs[ok], rtol=1e-5, atol=1e-6)


def test_plain_float_types():
    f32 = rng.standard_normal(64).astype("<f4")
    assert np.array_equal(dequant.dequantize("F32", f32.tobytes(), 64), f32)
    f16 = f32.astype("<f2")
    assert np.array_equal(dequant.dequantize("F16", f16.tobytes(), 64), f16.astype(np.float32))
    bf = (f32.view("<u4") >> 16).astype("<u2")                       # truncate to bf16
    assert np.array_equal(dequant.dequantize("BF16", bf.tobytes(), 64), (bf.astype(np.uint32) << 16).view(np.float32))


def test_errors():
    with pytest.raises(ValueError, match="multiple"):
        dequant.dequantize("Q2_0", b"\0" * 18, 60)
    with pytest.raises(ValueError, match="no dequantizer"):
        dequant.dequantize("IQ1_S", b"\0" * 50, 256)
