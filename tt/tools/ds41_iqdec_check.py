#!/usr/bin/env python3
"""Q-D D2-a step 0: the firmware IQ decoders (tt/lab/extra_code/qwen38_flash_next_regen/src/ds41_iqdec.h) on the host and as RISC-V code.

    ds41_iqdec_check.py exact [--pack DIR] [--experts 3] [--random-blocks 20000]   bit-exact against ggml's dequantize_row_* (dequant.py)
    ds41_iqdec_check.py riscv [--out DIR]                                         firmware flags: code size and instruction mix per function
    ds41_iqdec_check.py tables --out FILE.bin                                      the L1 table blob the device op will upload
    ds41_iqdec_check.py blocks --out DIR [--pack DIR]                              tables.bin + blocks-<FORMAT>.bin for the device
                                                                                   op (`qwen38-bm-check --only iqdec`, TT_DS41_IQDEC_DIR)

`exact` builds ds41_iqdec.h for x86 (-O2 -ffp-contract=off, with ggml-common.h's tables) and decodes:
- real blocks: whole expert tensors of the 2.00 set, one per format (IQ1_M from layer 0, IQ2_XXS from layer 10, IQ2_XS from layer 17),
  experts 0 .. --experts-1 of ffn_down / ffn_gate / ffn_up;
- random blocks: random bytes, except that the fp16 scale never has the all-ones exponent (inf / NaN, absent from real packs, where
  ggml's software fp16 conversion and ours differ in NaN payloads).
The fp32 outputs must equal ggml's bit for bit; the IQ2_XXS byte form must give the same values as scale * (+-magnitude).
`riscv` compiles the same header with the batch_mtp firmware flags (rules.py q38_fw_opts) and the SFPI toolchain, one non-inlined
function per decoder over one block, and counts instructions (a static count: the loops are unrolled or counted by hand from it).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import dequant  # noqa: E402
import gguf_header as gh  # noqa: E402
import paths  # noqa: E402

HDR = ROOT / "tt" / "lab" / "extra_code" / "qwen38_flash_next_regen" / "src" / "ds41_iqdec.h"
GGML_SRC = ROOT / "third_party" / "strata-ggml" / "ggml" / "src"
PACK = paths.DATA / "packs" / "ista-dsv41-flash-1017-gsq-rco"
FORMATS = {"IQ2_XXS": (0, 66), "IQ2_XS": (1, 74), "IQ1_M": (2, 56)}       # wrapper format id, block bytes
SAMPLES = {"IQ1_M": 0, "IQ2_XXS": 10, "IQ2_XS": 17}                          # a layer whose experts have that type (D1 check)
SFPI = Path(os.environ.get("SFPI_PATH") or ROOT.parent / "strata-deps" / "tt-lab-eval" / "sfpi-7.76.0")   # the vendored build's SFPI
FW_FLAGS = ["-O2", "-std=gnu++20", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter", "-fno-exceptions", "-fno-rtti",
            "-ffreestanding", "-fno-builtin", "-ffp-contract=off", "-mcpu=tt-bh", "-march=rv32imf_zba_zbb_zicsr_zifencei",
            "-mabi=ilp32f"]

WRAPPER = r"""
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ds41_iqdec.h"
#include <string.h>

static uint32_t g_sign8[256];
static Ds41IqTables tables() {
    for (uint32_t i = 0; i < 128; ++i) {
        uint64_t v = 0;
        for (uint32_t j = 0; j < 8; ++j) if (ksigns_iq2xs[i] & (1u << j)) v |= uint64_t(0x80) << (8 * j);
        g_sign8[2 * i] = uint32_t(v); g_sign8[2 * i + 1] = uint32_t(v >> 32);
    }
    return Ds41IqTables{(const uint32_t *)iq2xxs_grid, (const uint32_t *)iq2xs_grid, (const uint32_t *)iq1s_grid, ksigns_iq2xs, g_sign8};
}

extern "C" void ds41_decode_f32(int fmt, const uint8_t *blocks, int64_t n, float *y) {
    const Ds41IqTables t = tables();
    const int64_t bs = fmt == 0 ? 66 : fmt == 1 ? 74 : 56;
    for (int64_t i = 0; i < n; ++i) {
        if (fmt == 0) ds41_iq2_xxs_to_f32(blocks + i * bs, y + 256 * i, t);
        else if (fmt == 1) ds41_iq2_xs_to_f32(blocks + i * bs, y + 256 * i, t);
        else ds41_iq1_m_to_f32(blocks + i * bs, y + 256 * i, t);
    }
}

extern "C" void ds41_decode_i8(const uint8_t *blocks, int64_t n, uint8_t *mag, float *scale) {
    const Ds41IqTables t = tables();
    for (int64_t i = 0; i < n; ++i) ds41_iq2_xxs_to_i8(blocks + 66 * i, (uint32_t *)(mag + 256 * i), scale + 8 * i, t);
}

// The L1 blob: iq2xxs_grid (2048 B), iq2xs_grid (4096 B), iq1s_grid (16384 B), sign8 (1024 B), ksigns (128 B) = 23680 B.
extern "C" int64_t ds41_tables_blob(uint8_t *out) {
    tables();
    uint8_t *p = out;
    memcpy(p, iq2xxs_grid, 2048); p += 2048;
    memcpy(p, iq2xs_grid, 4096); p += 4096;
    memcpy(p, iq1s_grid, 16384); p += 16384;
    memcpy(p, g_sign8, 1024); p += 1024;
    memcpy(p, ksigns_iq2xs, 128); p += 128;
    return p - out;
}
"""

RISCV_TU = r"""
#include "ds41_iqdec.h"
extern "C" [[gnu::noinline]] void fw_iq2_xxs_f32(const uint8_t *b, float *y, const Ds41IqTables &t) { ds41_iq2_xxs_to_f32(b, y, t); }
extern "C" [[gnu::noinline]] void fw_iq2_xs_f32(const uint8_t *b, float *y, const Ds41IqTables &t) { ds41_iq2_xs_to_f32(b, y, t); }
extern "C" [[gnu::noinline]] void fw_iq1_m_f32(const uint8_t *b, float *y, const Ds41IqTables &t) { ds41_iq1_m_to_f32(b, y, t); }
extern "C" [[gnu::noinline]] void fw_iq2_xxs_i8(const uint8_t *b, uint32_t *m, float *s, const Ds41IqTables &t) { ds41_iq2_xxs_to_i8(b, m, s, t); }
"""


def build_dir() -> Path:
    return Path(os.environ.get("TT_STRATA_BUILD_DIR") or paths.DATA / "build")


def host_lib() -> ctypes.CDLL:
    key = hashlib.sha256(HDR.read_bytes() + WRAPPER.encode() + b"v1").hexdigest()[:12]
    out = build_dir() / f"libds41_iqdec-{key}.so"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        src = out.with_name(out.name + ".cpp")
        src.write_text(WRAPPER)
        tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
        subprocess.run(["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-fPIC", "-shared", f"-I{HDR.parent}", f"-I{GGML_SRC}",
                        f"-I{GGML_SRC.parent / 'include'}", str(src), "-o", str(tmp)], check=True)
        os.replace(tmp, out)
    so = ctypes.CDLL(str(out))
    so.ds41_decode_f32.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
    so.ds41_decode_i8.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]
    so.ds41_tables_blob.argtypes = [ctypes.c_void_p]
    so.ds41_tables_blob.restype = ctypes.c_int64
    return so


def decode(so, fmt: str, raw: bytes) -> np.ndarray:
    fid, bs = FORMATS[fmt]
    n = len(raw) // bs
    buf = np.frombuffer(raw, dtype=np.uint8).copy()
    y = np.empty(n * 256, dtype=np.float32)
    so.ds41_decode_f32(fid, buf.ctypes.data, n, y.ctypes.data)
    return y


def compare(so, fmt: str, raw: bytes, what: str) -> dict:
    n = len(raw) // FORMATS[fmt][1]
    want = dequant.dequantize(fmt, raw, n * 256)
    got = decode(so, fmt, raw)
    diff = int((got.view(np.uint32) != want.view(np.uint32)).sum())
    res = {"what": what, "format": fmt, "blocks": n, "values": n * 256, "bit_differences": diff}
    if fmt == "IQ2_XXS":
        buf = np.frombuffer(raw, dtype=np.uint8).copy()
        mag = np.empty(n * 256, dtype=np.uint8)
        sc = np.empty(n * 8, dtype=np.float32)
        so.ds41_decode_i8(buf.ctypes.data, n, mag.ctypes.data, sc.ctypes.data)
        m = (mag & 0x7F).astype(np.float32) * np.repeat(sc, 32)
        vals = np.where(mag & 0x80, -m, m).astype(np.float32)
        res["i8_form_bit_differences"] = int((vals.view(np.uint32) != want.view(np.uint32)).sum())
        res["i8_magnitudes"] = sorted(int(v) for v in np.unique(mag & 0x7F))
    return res


def random_blocks(fmt: str, n: int, rng) -> bytes:
    bs = FORMATS[fmt][1]
    b = rng.integers(0, 256, size=(n, bs), dtype=np.uint8)
    if fmt in ("IQ2_XXS", "IQ2_XS"):                                           # fp16 d in bytes 0-1: keep exponent < 31
        b[:, 1] &= 0xBF                                                         # clear bit 14 of the half (an exponent bit)
    else:                                                                       # IQ1_M: d's top nibble is sc3's (bytes 54-55)
        b[:, 55] &= 0xBF                                                        # clear bit 14 of sc3 = bit 14 of d
    return b.tobytes()


def cmd_exact(ns) -> int:
    so = host_lib()
    pack = Path(ns.pack)
    files = sorted(pack.glob("*.gguf"))
    where = {}
    for p in files:
        h = gh.read_header(str(p))
        for t in h["tensors"]:
            where[t["name"]] = (str(p), h, t)
    out = []
    for fmt, li in SAMPLES.items():
        for role in ("ffn_down_exps", "ffn_gate_exps", "ffn_up_exps"):
            path, h, t = where[f"blk.{li}.{role}.weight"]
            if t["type_name"] != fmt:
                continue
            per = int(np.prod(t["ne"][:-1]))
            _n, blck, tsize = gh.TYPES[t["type"]]
            for e in range(ns.experts):
                with open(path, "rb") as f:
                    f.seek(h["data_offset"] + t["offset"] + e * per // blck * tsize)
                    raw = f.read(per // blck * tsize)
                out.append(compare(so, fmt, raw, f"blk.{li}.{role}[{e}]"))
                print(json.dumps(out[-1]), flush=True)
    rng = np.random.default_rng(1)
    for fmt in FORMATS:
        out.append(compare(so, fmt, random_blocks(fmt, ns.random_blocks, rng), "random"))
        print(json.dumps(out[-1]), flush=True)
    bad = [r for r in out if r["bit_differences"] or r.get("i8_form_bit_differences")]
    print(json.dumps({"checked": len(out), "values": sum(r["values"] for r in out), "exact": not bad}))
    return 0 if not bad else 1


def cmd_riscv(ns) -> int:
    gxx = SFPI / "compiler" / "bin" / "riscv-tt-elf-g++"
    objdump = SFPI / "compiler" / "bin" / "riscv-tt-elf-objdump"
    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "fw_iqdec.cpp").write_text(RISCV_TU)
    subprocess.run([str(gxx), *FW_FLAGS, f"-I{HDR.parent}", "-c", str(out / "fw_iqdec.cpp"), "-o", str(out / "fw_iqdec.o")], check=True)
    asm = subprocess.run([str(objdump), "-d", "--no-show-raw-insn", str(out / "fw_iqdec.o")], check=True, capture_output=True,
                         text=True).stdout
    (out / "fw_iqdec.S").write_text(asm)
    funcs, cur = {}, None
    for line in asm.splitlines():
        if line.endswith(">:"):
            cur = line.split("<")[1].rstrip(">:")
            funcs[cur] = {"insns": 0, "loads": 0, "stores": 0, "fp": 0, "branches": 0}
        elif cur and "\t" in line and ":" in line.split("\t")[0]:
            op = line.split("\t")[1].split()[0] if len(line.split("\t")) > 1 else ""
            f = funcs[cur]
            f["insns"] += 1
            f["loads"] += op in ("lw", "lh", "lhu", "lb", "lbu", "flw")
            f["stores"] += op in ("sw", "sh", "sb", "fsw")
            f["fp"] += op.startswith("f") and op not in ("flw", "fsw")
            f["branches"] += op.startswith("b") or op.startswith("j")
    for name, f in funcs.items():
        f["bytes"] = 4 * f["insns"]                                              # an upper bound: no compressed ISA in the flags
    print(json.dumps(funcs, indent=1))
    print(f"assembly: {out / 'fw_iqdec.S'}")
    return 0


def cmd_tables(ns) -> int:
    so = host_lib()
    buf = np.zeros(32768, dtype=np.uint8)
    n = so.ds41_tables_blob(buf.ctypes.data)
    Path(ns.out).write_bytes(buf[:n].tobytes())
    print(json.dumps({"out": ns.out, "bytes": int(n), "sha256": hashlib.sha256(buf[:n].tobytes()).hexdigest()}))
    return 0


def tensor_blocks(pack: Path, name: str, n_blocks: int) -> tuple[str, bytes]:
    """The first n_blocks blocks of a pack tensor (across experts: real data, as the device would stream it)."""
    for p in sorted(pack.glob("*.gguf")):
        h = gh.read_header(str(p))
        for t in h["tensors"]:
            if t["name"] == name:
                _n, blck, tsize = gh.TYPES[t["type"]]
                with open(p, "rb") as f:
                    f.seek(h["data_offset"] + t["offset"])
                    return t["type_name"], f.read(n_blocks * tsize)
    raise KeyError(name)


def cmd_blocks(ns) -> int:
    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    cmd_tables(argparse.Namespace(out=str(out / "tables.bin")))
    n = 112 * 32 * 64                                                           # helpers x chunks x blocks a chunk
    res = {}
    for fmt, li in SAMPLES.items():
        tn, raw = tensor_blocks(Path(ns.pack), f"blk.{li}.ffn_gate_exps.weight", n)
        if tn != fmt:
            raise ValueError(f"blk.{li}.ffn_gate_exps is {tn}, expected {fmt}")
        (out / f"blocks-{fmt}.bin").write_bytes(raw)
        res[fmt] = {"tensor": f"blk.{li}.ffn_gate_exps.weight", "blocks": n, "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest()}
    (out / "blocks.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("exact")
    e.add_argument("--pack", default=str(PACK))
    e.add_argument("--experts", type=int, default=3)
    e.add_argument("--random-blocks", type=int, default=20000)
    r = sub.add_parser("riscv")
    r.add_argument("--out", default=str(build_dir() / "ds41_iqdec_riscv"))
    t = sub.add_parser("tables")
    t.add_argument("--out", required=True)
    b = sub.add_parser("blocks")
    b.add_argument("--out", required=True)
    b.add_argument("--pack", default=str(PACK))
    ns = p.parse_args(argv)
    return {"exact": cmd_exact, "riscv": cmd_riscv, "tables": cmd_tables, "blocks": cmd_blocks}[ns.cmd](ns)


if __name__ == "__main__":
    sys.exit(main())
