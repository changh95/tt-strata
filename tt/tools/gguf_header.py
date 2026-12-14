"""Read the header of a GGUF file (metadata and tensor table) without touching the tensor data. Device-free, standard library only.

    python3 tt/tools/gguf_header.py FILE [--json OUT]

GGUF layout: magic "GGUF", version u32, tensor count u64, key/value count u64, the key/value entries, the tensor infos (name, n_dims u32, dims u64[n_dims], ggml
type u32, offset u64), then the data, which starts at the next multiple of `general.alignment` (default 32). `check_layout` proves the table: every tensor must
start where the previous one ended (aligned) and the last one must end at the end of the file. A wrong block-size entry is caught unless its error is smaller than the alignment
padding of the one small tensor it affects; an error repeated over a type's thousands of blocks always shifts the offsets by more than that.
Type numbers and block sizes are those of Strata's ggml (third_party/strata-ggml/ggml/include/ggml.h enum ggml_type; src/ggml.c type traits; ggml-common.h).
"""
from __future__ import annotations

import json
import os
import struct
import sys

# ggml type -> (name, elements per block, bytes per block); numbers from ggml.h, block sizes from ggml-common.h / ggml.c traits
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4),
    27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17), 42: ("Q2_0", 64, 18),
}
KV_FIXED = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9


class GGUFError(Exception):
    pass


class _Reader:
    def __init__(self, f):
        self.f = f

    def take(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise GGUFError("unexpected end of file in the header")
        return b

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        return self.take(self.unpack("<Q")).decode("utf-8", errors="replace")

    def value(self, t: int, keep: bool = True):
        if t in KV_FIXED:
            return self.unpack(KV_FIXED[t])
        if t == STRING:
            s = self.string()
            return s if keep else None
        if t == ARRAY:
            et, n = self.unpack("<I"), self.unpack("<Q")
            if et in KV_FIXED:                                             # skip fixed-size elements in one go
                size = struct.calcsize(KV_FIXED[et]) * n
                self.take(size) if size < 1 << 20 else self.f.seek(size, 1)
            else:
                for _ in range(n):
                    self.value(et, keep=False)
            return {"array_of": et, "length": n}
        raise GGUFError(f"unknown value type {t}")


def tensor_nbytes(shape: list[int], gtype: int) -> int:
    name, blck, tsize = TYPES[gtype]
    n = 1
    for d in shape:
        n *= d
    if n % blck:
        raise GGUFError(f"{n} elements are not a multiple of the {name} block size {blck}")
    return n // blck * tsize


def read_header(path: str) -> dict:
    file_size = os.path.getsize(path)
    with open(path, "rb", buffering=1 << 20) as f:
        r = _Reader(f)
        if r.take(4) != b"GGUF":
            raise GGUFError("not a GGUF file")
        version, n_tensors, n_kv = r.unpack("<I"), r.unpack("<Q"), r.unpack("<Q")
        kv = {}
        for _ in range(n_kv):
            key = r.string()
            kv[key] = r.value(r.unpack("<I"))
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.unpack("<I")
            ne = [r.unpack("<Q") for _ in range(nd)]
            gtype, offset = r.unpack("<I"), r.unpack("<Q")
            if gtype not in TYPES:
                raise GGUFError(f"tensor {name}: unknown ggml type {gtype}")
            tensors.append({"name": name, "ne": ne, "type": gtype, "type_name": TYPES[gtype][0], "offset": offset,
                            "nbytes": tensor_nbytes(ne, gtype)})
        align = int(kv.get("general.alignment", 32))
        end = f.tell()
    data_offset = (end + align - 1) // align * align
    return {"path": os.path.basename(path), "version": version, "file_size": file_size, "alignment": align, "data_offset": data_offset,
            "kv": kv, "tensors": tensors}


def check_layout(h: dict) -> list[str]:
    """Problems with the tensor table: gaps, overlaps, or a data section that does not end at the end of the file."""
    align = h["alignment"]
    problems, pos = [], 0
    for t in sorted(h["tensors"], key=lambda t: t["offset"]):
        if t["offset"] != pos:
            problems.append(f"{t['name']}: starts at {t['offset']}, expected {pos}")
        pos = (t["offset"] + t["nbytes"] + align - 1) // align * align
    last_end = max((t["offset"] + t["nbytes"] for t in h["tensors"]), default=0)
    if h["data_offset"] + last_end != h["file_size"]:
        problems.append(f"data ends at {h['data_offset'] + last_end}, file is {h['file_size']} bytes")
    return problems


def summarize(h: dict) -> dict:
    by_type: dict[str, list[int]] = {}
    for t in h["tensors"]:
        c = by_type.setdefault(t["type_name"], [0, 0])
        c[0] += 1
        c[1] += t["nbytes"]
    return {"file": h["path"], "tensors": len(h["tensors"]), "file_bytes": h["file_size"], "by_type": {k: {"tensors": v[0], "bytes": v[1]} for k, v in sorted(by_type.items())}}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0]
    h = read_header(path)
    problems = check_layout(h)
    print(json.dumps({**summarize(h), "layout_problems": problems[:10], "kv_keys": len(h["kv"]), "architecture": h["kv"].get("general.architecture")}, indent=1))
    if "--json" in argv:
        out = argv[argv.index("--json") + 1]
        slim = {k: v for k, v in h["kv"].items() if not isinstance(v, dict)}
        json.dump({"path": h["path"], "file_size": h["file_size"], "data_offset": h["data_offset"], "alignment": h["alignment"], "kv": slim,
                   "tensors": h["tensors"]}, open(out, "w"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
