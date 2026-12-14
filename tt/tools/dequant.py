"""Host dequantization of GGUF tensor data with Strata's own ggml C code (ADR-013, M0 item 11). Device-free.

`dequantize(type_name, raw_bytes, n_elements)` returns float32. The library is built once from third_party/strata-ggml/ggml/src/ggml-quants.c plus four stubs
(ggml_abort, ggml_row_size, ggml_type_name, ggml_type_size: only the quantize paths call them; ggml-quants.c:1212 and following) into the build directory
(TT_STRATA_BUILD_DIR, default <data>/build, tt/tools/paths.py), keyed by a hash of the sources. F32, F16 and BF16 are plain numpy.
Tensor element order is the GGUF order: ne[0] varies fastest, so one expert of `ne=[2560, 640, 512]` is the contiguous range [e*2560*640, (e+1)*2560*640).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

import gguf_header as gh
import paths

ROOT = Path(__file__).resolve().parents[2]
GGML = ROOT / "third_party" / "strata-ggml" / "ggml"
STUBS_C = r"""
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
void ggml_abort(const char * file, int line, const char * fmt, ...) { fprintf(stderr, "ggml_abort at %s:%d\n", file, line); abort(); }
size_t ggml_row_size(int type, int64_t ne) { (void) type; (void) ne; return 0; }
const char * ggml_type_name(int type) { (void) type; return "?"; }
size_t ggml_type_size(int type) { (void) type; return 0; }
"""
FUNCS = {"Q2_0": "dequantize_row_q2_0", "Q4_0": "dequantize_row_q4_0", "Q5_0": "dequantize_row_q5_0", "Q8_0": "dequantize_row_q8_0",
         "Q3_K": "dequantize_row_q3_K", "Q4_K": "dequantize_row_q4_K", "Q5_K": "dequantize_row_q5_K", "Q6_K": "dequantize_row_q6_K",
         "IQ1_S": "dequantize_row_iq1_s", "IQ1_M": "dequantize_row_iq1_m", "IQ2_XXS": "dequantize_row_iq2_xxs", "MXFP4": "dequantize_row_mxfp4",
         "IQ2_XS": "dequantize_row_iq2_xs", "IQ2_S": "dequantize_row_iq2_s", "IQ3_XXS": "dequantize_row_iq3_xxs",
         "IQ3_S": "dequantize_row_iq3_s",
         "IQ4_NL": "dequantize_row_iq4_nl", "IQ4_XS": "dequantize_row_iq4_xs"}
_lib = None


def build_dir() -> Path:
    return Path(os.environ.get("TT_STRATA_BUILD_DIR") or paths.DATA / "build")


def lib() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    src = GGML / "src" / "ggml-quants.c"
    key = hashlib.sha256(src.read_bytes() + STUBS_C.encode() + b"v1").hexdigest()[:12]
    out = build_dir() / f"libstrata_dequant-{key}.so"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        stubs = out.with_suffix(".stubs.c")
        stubs.write_text(STUBS_C)
        cc = shutil.which("clang-20") or shutil.which("cc")
        if cc is None:
            raise RuntimeError("no C compiler (clang-20 or cc) to build the dequantizer")
        subprocess.run([cc, "-O2", "-fPIC", "-shared", f"-I{GGML / 'include'}", f"-I{GGML / 'src'}", str(src), str(stubs), "-o", str(out), "-lm"],
                       check=True, capture_output=True)
    _lib = ctypes.CDLL(str(out))
    return _lib


def dequantize(type_name: str, raw, n_elements: int) -> np.ndarray:
    """raw: bytes-like holding exactly the blocks of n_elements values (a multiple of the type's block size)."""
    if type_name == "F32":
        return np.frombuffer(raw, dtype="<f4", count=n_elements).astype(np.float32)
    if type_name == "F16":
        return np.frombuffer(raw, dtype="<f2", count=n_elements).astype(np.float32)
    if type_name == "BF16":
        return (np.frombuffer(raw, dtype="<u2", count=n_elements).astype(np.uint32) << 16).view(np.float32)
    if type_name not in FUNCS:
        raise ValueError(f"no dequantizer for {type_name}")
    ggml_type = next(t for t in gh.TYPES.values() if t[0] == type_name)
    _name, blck, tsize = ggml_type
    if n_elements % blck:
        raise ValueError(f"{n_elements} is not a multiple of the {type_name} block size {blck}")
    buf = np.frombuffer(raw, dtype=np.uint8, count=n_elements // blck * tsize)
    out = np.empty(n_elements, dtype=np.float32)
    fn = getattr(lib(), FUNCS[type_name])
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    fn.restype = None
    fn(buf.ctypes.data, out.ctypes.data, n_elements)
    return out


def read_range(path: str, header: dict, tensor: dict, start: int, count: int) -> np.ndarray:
    """Dequantize elements [start, start+count) of a tensor of a GGUF file (both block aligned) without reading the rest of the file."""
    _name, blck, tsize = gh.TYPES[tensor["type"]]
    if start % blck or count % blck:
        raise ValueError("start and count must be multiples of the block size")
    begin = header["data_offset"] + tensor["offset"] + start // blck * tsize
    with open(path, "rb") as f:
        f.seek(begin)
        raw = f.read(count // blck * tsize)
    return dequantize(tensor["type_name"], raw, count)
