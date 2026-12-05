"""Block-float (bfp4_b, bfp8_b) round trip on the host, exactly as tt-metal's host encoder defines it. Device-free, numpy only.

Rule (tt_metal/impl/data_format/bfp_simd.hpp `row_scalar`, decode in blockfloat_common.cpp `convert_bfp_to_u32`), per row of 16 consecutive values (a face row of a tile):
  shared exponent E = the largest fp32 exponent field in the row;
  each element: its 24-bit significand (hidden one included) is shifted right by (E - its exponent), rounded to nearest-even to `bits` bits (bfp4_b: bits = 3,
  bfp8_b: bits = 7), saturated at 2^bits - 1, forced to 0 when its exponent field is 0; the sign is kept only for a non-zero code;
  value = (-1)^sign * code * 2^(E - 126 - bits).
`quantize(x, bits, axis)` returns the float32 values the device would hold. Which 16 values share an exponent depends on the weight layout: 16 consecutive values along `axis`.
`tests/test_bfp.py` checks this against the real C++ packer (scalar and AVX-512 paths) bit for bit.
"""
from __future__ import annotations

import numpy as np

BITS = {"bfp4_b": 3, "bfp8_b": 7}


def codes(x: np.ndarray, bits: int):
    """x: float32, shape (rows, 16). Returns (shared exponent per row, magnitude code per element, sign per element)."""
    w = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    exp = (w >> 23) & 255
    shared = exp.max(axis=1, keepdims=True)
    diff = shared - exp                                              # unsigned: shared >= exp
    mant = (w & 0x7FFFFF) | 0x800000
    mant = np.where(diff >= 32, np.uint32(0), mant >> np.minimum(diff, np.uint32(31)))
    shift = 24 - bits
    mant = (mant + np.uint32((1 << (shift - 1)) - 1) + ((mant >> shift) & 1)) >> shift
    mant = np.where(exp != 0, np.minimum(mant, np.uint32((1 << bits) - 1)), np.uint32(0))
    return shared.astype(np.int32), mant.astype(np.int32), (w >> 31).astype(np.int32)


def quantize(x: np.ndarray, bits: int, axis: int = -1) -> np.ndarray:
    """Round trip through the block-float format; 16 consecutive values along `axis` share an exponent."""
    moved = np.moveaxis(np.ascontiguousarray(x, dtype=np.float32), axis, -1)
    if moved.shape[-1] % 16:
        raise ValueError("the grouped axis must be a multiple of 16")
    shared, code, sign = codes(moved.reshape(-1, 16), bits)
    val = code.astype(np.float32) * np.exp2((shared - 126 - bits).astype(np.float32))
    val = np.where(code == 0, np.float32(0.0), np.where(sign == 1, -val, val))
    return np.moveaxis(val.reshape(moved.shape), -1, axis)


def pack_bytes(x: np.ndarray, bits: int):
    """The encoded form of rows of 16: (exponent byte per row, packed codes), as the C++ row packer writes them. For the bit-for-bit test."""
    shared, code, sign = codes(x.reshape(-1, 16), bits)
    word = np.where(code != 0, code | (sign << bits), 0).astype(np.uint32)
    per_byte = 8 // (bits + 1)
    out = np.zeros((word.shape[0], 16 // per_byte), dtype=np.uint32)
    for k in range(per_byte):
        out |= word[:, k::per_byte] << (k * (bits + 1))
    return shared.astype(np.uint8).reshape(-1), out.astype(np.uint8)


BFP4_TILE_BYTES = 576


def unpack_bfp4_tiles(raw: np.ndarray) -> np.ndarray:
    """bfp4_b 32 x 32 tiles as the device and a tensorbin store them -> float32 [..., 32, 32]. A tile is 576 bytes: 64 exponent bytes,
    one per face row (faces top-left, top-right, bottom-left, bottom-right, 16 rows each), then the faces' 16 rows of 16 4-bit codes in
    the same order, 8 bytes a row, element 2 m in byte m's low nibble, the sign in a code's bit 3 (tt_metal/impl/data_format/bfloat4.cpp:
    61-160 unpack_bfp4_tiles_into_float_vec; the value rule above: code * 2^(E - 129))."""
    raw = np.ascontiguousarray(raw, dtype=np.uint8)
    if raw.shape[-1] != BFP4_TILE_BYTES:
        raise ValueError(f"the last axis must be one tile's {BFP4_TILE_BYTES} bytes, got {raw.shape}")
    lead = raw.shape[:-1]
    t = raw.reshape(-1, BFP4_TILE_BYTES)
    n = t.shape[0]
    exp = t[:, :64].reshape(n, 4, 16).astype(np.int32)                  # [tile, face, row]
    data = t[:, 64:].reshape(n, 4, 16, 8)
    nib = np.empty((n, 4, 16, 16), dtype=np.uint8)
    nib[..., 0::2] = data & 15
    nib[..., 1::2] = data >> 4
    val = (nib & 7).astype(np.float32) * np.exp2((exp - 129).astype(np.float32))[..., None]
    val = np.where(nib >> 3 == 1, -val, val)
    return val.reshape(n, 2, 2, 16, 16).transpose(0, 1, 3, 2, 4).reshape(lead + (32, 32))


def pack_bfp4_tiles(x: np.ndarray) -> np.ndarray:
    """float [..., 32, 32] -> the tiles' bytes [..., 576] (unpack_bfp4_tiles' layout; each face row through pack_bytes)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    lead = x.shape[:-2]
    f = x.reshape(-1, 2, 16, 2, 16).transpose(0, 1, 3, 2, 4).reshape(-1, 16)  # face rows in order
    exps, codes_ = pack_bytes(f, 3)
    n = f.shape[0] // 64
    return np.concatenate([exps.reshape(n, 64), codes_.reshape(n, 512)], axis=1).reshape(lead + (BFP4_TILE_BYTES,))
