"""Minimal safetensors reading and streaming writing for the pack converter (Q-L A1). Numpy only.

A safetensors file is an 8-byte little-endian header length, a JSON header {name: {dtype, shape, data_offsets: [begin, end]}} (offsets
relative to the data section, which follows the header), then the data. tt-lab's `convert-shard` reads exactly that
(`tt/lab/extra_code/qwen38_flash_next_regen/src/requant.cpp:470-505`).
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

ITEM = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8, "I32": 4, "U8": 1}


def read_header(path) -> tuple[dict, int]:
    """(header without __metadata__, the data section's file offset)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n


def tensor_bytes(path, name: str, header: dict | None = None, data_offset: int | None = None) -> bytes:
    """The raw bytes of one tensor (small tensors only: the whole payload in memory)."""
    if header is None or data_offset is None:
        header, data_offset = read_header(path)
    a, b = header[name]["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_offset + a)
        out = f.read(b - a)
    if len(out) != b - a:
        raise ValueError(f"short read of {name} in {path}")
    return out


def bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 -> BF16 bit patterns (uint16), round to nearest even: torch's `.to(torch.bfloat16)` for finite values, and the rounding
    `tt/quant/pack_source.py` applies to the n-gram rows. NaN or inf is refused (the pack's values are finite)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("non-finite value on the way to BF16")
    bits = x.view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


class ShardWriter:
    """Writes one safetensors file whose tensors are declared first (name, dtype, shape) and then filled in declaration order by
    `write(name, chunk)` calls (bytes or a numpy array of the item size), so a 5 GB layer never sits in memory at once."""

    def __init__(self, path, specs: list[tuple[str, str, tuple[int, ...]]]):
        self.path = Path(path)
        self.specs = list(specs)
        header, offset = {}, 0
        self.sizes = {}
        for name, dtype, shape in self.specs:
            n = int(np.prod(shape, dtype=np.int64)) * ITEM[dtype]
            header[name] = {"dtype": dtype, "shape": [int(s) for s in shape], "data_offsets": [offset, offset + n]}
            self.sizes[name] = n
            offset += n
        raw = json.dumps(header, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)                       # the data section 8-byte aligned, as safetensors writes it
        self.f = open(self.path, "wb")
        self.f.write(struct.pack("<Q", len(raw)))
        self.f.write(raw)
        self.order = [s[0] for s in self.specs]
        self.cur, self.done = 0, 0

    def write(self, name: str, chunk) -> None:
        if self.cur >= len(self.order) or self.order[self.cur] != name:
            raise ValueError(f"{name} written out of order (expected {self.order[self.cur] if self.cur < len(self.order) else 'nothing'})")
        data = chunk.tobytes() if isinstance(chunk, np.ndarray) else bytes(chunk)
        if self.done + len(data) > self.sizes[name]:
            raise ValueError(f"{name}: more bytes than its shape holds")
        self.f.write(data)
        self.done += len(data)
        if self.done == self.sizes[name]:
            self.cur, self.done = self.cur + 1, 0

    def close(self) -> None:
        complete = self.cur == len(self.order)
        self.f.close()
        if not complete:
            raise ValueError(f"{self.path}: closed with {self.order[self.cur]} incomplete")
