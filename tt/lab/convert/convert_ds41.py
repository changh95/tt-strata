#!/usr/bin/env python3
"""Q-D D3-2: Strata's DeepSeek-V4.1-Flash GGUF pack -> the tt-lab weights file of the DeepSeek engine (path A), with no BF16 checkpoint.

    convert_ds41.py convert --plan PLAN.json --out DIR [--pack DIR] [--threads 7]
    convert_ds41.py check   --out DIR [--plan PLAN.json] [--pack DIR] [--experts 4]

`convert` writes DIR/ds41-bfp4e-bfp8d.ttq (tt-lab's TTQ container: TtqHeader, TtqRecord directory, payloads 64-B aligned from 1 MiB;
requant.h) and DIR/convert.json. What each tensor becomes is ds_ref's device_form() rule, the one its `--weights device` judge uses:
- F32 / BF16 tensors and every 1-D tensor as the pack holds them (formats 7 F32, 1 BF16; the pack's own bytes);
- every other (quantized) matrix as tt-lab's BFP8 qstrips (format 8) of the pack's float32 values: attention, shared experts, Engram
  wkv, the head; wo_a [8, 1024, 4096] as its [8192, 4096] rows;
- the routed experts of the resident plan (tt/tools/ds41_plan.py) as BFP4 strips (format 3), per layer three records
  `blk.N.ffn_{gate,up,down}_exps.weight` of shape [n_res, out, in] in the plan's ascending expert order, and `blk.N.ffn_exps.ids`
  (format 9, I64 [n_res]); experts outside the plan are not stored (the host CPU lane reads them from the pack);
- the Engram hash tables (I32 / I64) as I64 (format 9); `blk.N.engram_qk.weight` = engram_q * engram_k (F32 [4, 5120]: model.py uses
  only the product; exact in float32 for BF16 inputs). The token embedding and the Engram tables stay in the pack (the host reads them).
The packers are tt-lab's (requant.cpp `pack_bfp4_strip` / `pack_bfp8_qstrip`, built into a small library from ds41_pack.cpp with
build_lab_convert.sh's options), so the bytes are what the firmware reads. A rerun resumes: convert.json.partial lists the records done.

`check` decodes records of every kind back (ttq_io's decoders) and compares them with ds_ref's `--weights device` values
(PackWeights(weights="device")): dense BFP8, F32 / BF16, the integer tables, the ids lists, and --experts resident experts a kind.

Run with the tt-metal Python (ds_ref needs torch), no chips, behind the CPU guard (strata-data/handoff/2026-12-10/cpu.sh).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tt" / "tools"))
sys.path.insert(0, str(ROOT / "tt" / "ref"))
import dequant  # noqa: E402
import ds41_plan  # noqa: E402
import paths  # noqa: E402
import ttq_io  # noqa: E402

TTQ_FILE = "ds41-bfp4e-bfp8d.ttq"
MODEL_ID = 41                                       # TtqHeader.model for DeepSeek-V4.1-Flash (Qwen3.8 is 43, its vision 44)
DATA_OFFSET = 1 << 20                               # ttq_streaming_data_offset: header + directory in the first MiB
DIR_OFFSET = 64
ALIGN = 64
SRC_DIR = HERE.parent / "extra_code" / "qwen38_flash_next_regen" / "src"
EXPERT_ROLES = (("ffn_gate_exps", "w1"), ("ffn_up_exps", "w3"), ("ffn_down_exps", "w2"))
HASH_TABLES = ("engram_token_map.weight", "engram_multipliers.weight", "engram_primes.weight", "engram_offsets.weight")


# ------------------------------------------------------------------------------------------------ the packer library
_lib, _lib_lock = None, threading.Lock()


def lib() -> ctypes.CDLL:
    global _lib
    with _lib_lock:
        if _lib is None:
            _lib = _build()
    return _lib


def _build() -> ctypes.CDLL:
    srcs = [SRC_DIR / "requant.cpp", SRC_DIR / "json.cpp", SRC_DIR / "unicode.cpp", HERE / "ds41_pack.cpp"]
    h = hashlib.sha256()
    for p in srcs + [SRC_DIR / "requant.h"]:
        h.update(p.read_bytes())
    opts = ["-O3", "-std=gnu++20", "-ffp-contract=off", "-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Wshadow", "-Werror",
            "-Wno-unused-parameter", "-march=x86-64-v3", "-shared", "-fPIC"]
    h.update(" ".join(opts).encode())
    out = Path(os.environ.get("TT_STRATA_BUILD_DIR") or paths.DATA / "build") / f"libds41_pack-{h.hexdigest()[:12]}.so"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + f".{os.getpid()}.tmp")
        subprocess.run(["g++", *opts, f"-I{SRC_DIR}", *map(str, srcs), "-o", str(tmp)], check=True)
        tmp.rename(out)
    so = ctypes.CDLL(str(out))
    for fn in (so.ds41_pack_bfp4, so.ds41_pack_bfp8q):
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p]
        fn.restype = ctypes.c_int
    return so


def pack(x: np.ndarray, fmt: int) -> bytes:
    """A float32 [rows, cols] matrix (rows, cols multiples of 16) as format 3 or 8 bytes."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows, cols = x.shape
    per = {ttq_io.FORMAT_BFP4_STRIP: 9, ttq_io.FORMAT_BFP8_QSTRIP: 17}[fmt]
    out = np.empty(rows // 16 * cols * per, dtype=np.uint8)
    f = lib().ds41_pack_bfp4 if fmt == ttq_io.FORMAT_BFP4_STRIP else lib().ds41_pack_bfp8q
    if f(x.ctypes.data, rows, cols, out.ctypes.data) != 0:
        raise ValueError(f"pack: [{rows}, {cols}] is not a multiple of 16")
    return out.tobytes()


# ------------------------------------------------------------------------------------------------ the record plan
def _ds_ref():
    import ds_ref  # noqa: E402  (torch: run with the tt-metal Python)
    return ds_ref


class Item:
    """One record: its name, format, shape (torch order), payload size and how to make the payload."""

    def __init__(self, name: str, fmt: int, shape, size: int, make):
        self.name, self.fmt, self.shape, self.size, self.make = name, fmt, tuple(int(s) for s in shape), int(size), make


def plan_records(gp, cfg, plan: dict) -> list[Item]:
    ds_ref = _ds_ref()
    items: list[Item] = []

    def dense(name: str, rec_name: str | None = None, shape_override=None):
        path, h, t = gp.info(name)
        shape = list(shape_override) if shape_override is not None else list(reversed(t["ne"]))
        tn = t["type_name"]
        n = int(np.prod(shape))
        out_name = rec_name or name
        if tn in ("I32", "I64"):
            return Item(out_name, ttq_io.FORMAT_I64, shape, n * 8, lambda name=name: gp.read_ints(name).astype("<i8").tobytes())
        if ds_ref.device_form(tn, shape) == "keep":
            if tn == "F32":
                return Item(out_name, ttq_io.FORMAT_F32, shape, n * 4,
                            lambda path=path, h=h, t=t, n=n: dequant.read_range(path, h, t, 0, n).astype("<f4").tobytes())
            if tn == "BF16":
                def raw_bf16(path=path, h=h, t=t, n=n):
                    with open(path, "rb") as f:
                        f.seek(h["data_offset"] + t["offset"])
                        return f.read(n * 2)
                return Item(out_name, ttq_io.FORMAT_BF16, shape, n * 2, raw_bf16)
            raise ValueError(f"{name}: a 1-D {tn} tensor has no device form here")
        rows, cols = int(np.prod(shape[:-1])), shape[-1]
        return Item(out_name, ttq_io.FORMAT_BFP8_QSTRIP, shape, rows // 16 * cols * 17,
                    lambda path=path, h=h, t=t, n=n, rows=rows, cols=cols: pack(
                        dequant.read_range(path, h, t, 0, n).reshape(rows, cols), ttq_io.FORMAT_BFP8_QSTRIP))

    items.append(dense("output_norm.weight"))
    items.append(dense("output.weight"))
    hash_tables = gp.engram_tables(cfg)
    if cfg.engram_layers:
        hs = ds_ref.EngramHasher(hash_tables["engram_token_map.weight"], hash_tables["engram_multipliers.weight"],
                                 hash_tables["engram_primes.weight"], hash_tables["engram_offsets.weight"],
                                 cfg.engram_ngram, cfg.engram_heads, cfg.engram_pad_id)
        ds_ref.check_engram_params(hs, cfg)
    for name in HASH_TABLES:
        arr = np.ascontiguousarray(hash_tables[name], dtype="<i8")
        items.append(Item(name, ttq_io.FORMAT_I64, arr.shape, arr.nbytes, lambda arr=arr: arr.tobytes()))
    for li in range(cfg.n_layers):
        keys = ds_ref.layer_keys(cfg, li)
        for k in keys:
            if k in ("eg_q", "eg_k"):
                continue
            src = ds_ref.layer_tensor_name(gp, li, k)
            dst = f"blk.{li}.{ds_ref.LAYER_TENSORS[k]}"
            shape_ov = None
            if k == "wo_a":
                sh = gp.shape(src)
                if len(sh) == 2 and sh == [cfg.o_groups * cfg.o_lora, cfg.n_heads * cfg.head_dim // cfg.o_groups]:
                    shape_ov = [cfg.o_groups, cfg.o_lora, sh[1]]
            items.append(dense(src, rec_name=dst, shape_override=shape_ov))
        if li in cfg.engram_layers:
            ng = f"blk.{li}.engram_gate.weight"
            if gp.has(ng):
                sh = gp.shape(ng)
                if sh != [cfg.hc, cfg.dim]:
                    raise ValueError(f"{ng}: shape {sh}, expected {[cfg.hc, cfg.dim]}")
                items.append(Item(f"blk.{li}.engram_qk.weight", ttq_io.FORMAT_F32, sh, int(np.prod(sh)) * 4,
                                  lambda ng=ng: gp.read(ng).numpy().astype("<f4").tobytes()))
            else:
                nq, nk = f"blk.{li}.engram_q.weight", f"blk.{li}.engram_k.weight"
                items.append(Item(f"blk.{li}.engram_qk.weight", ttq_io.FORMAT_F32, gp.shape(nq), int(np.prod(gp.shape(nq))) * 4,
                                  lambda nq=nq, nk=nk: (gp.read(nq).numpy() * gp.read(nk).numpy()).astype("<f4").tobytes()))
        ids = list(plan["layers"][li])
        items.append(Item(f"blk.{li}.ffn_exps.ids", ttq_io.FORMAT_I64, [len(ids)], len(ids) * 8,
                          lambda ids=ids: np.asarray(ids, dtype="<i8").tobytes()))
        for base, _role in EXPERT_ROLES:
            name = f"blk.{li}.{base}.weight"
            path, h, t = gp.info(name)
            cols, rows = int(t["ne"][0]), int(t["ne"][1])
            items.append(Item(name, ttq_io.FORMAT_BFP4_STRIP, [len(ids), rows, cols], len(ids) * rows // 16 * cols * 9,
                              ("experts", path, h, t, ids, rows, cols)))
    return items


def layout(items: list[Item]) -> list[int]:
    offs, off = [], DATA_OFFSET
    for it in items:
        off = -(-off // ALIGN) * ALIGN
        offs.append(off)
        off += it.size
    if DIR_OFFSET + len(items) * ttq_io.RECORD.size > DATA_OFFSET:
        raise ValueError(f"{len(items)} records do not fit the first MiB")
    return offs


def header_bytes(cfg, n: int) -> bytes:
    return ttq_io.HEADER.pack(ttq_io.MAGIC, 1, MODEL_ID, n, cfg.topk & 0xFF, DIR_OFFSET, DATA_OFFSET, cfg.n_layers, cfg.n_experts,
                              cfg.dim, cfg.vocab)


def directory_bytes(items: list[Item], offs: list[int]) -> bytes:
    out = bytearray()
    for it, off in zip(items, offs):
        shape = list(it.shape)[:4] + [0] * (4 - min(len(it.shape), 4))
        out += ttq_io.RECORD.pack(it.name.encode().ljust(ttq_io.NAME_BYTES, b"\0"), it.fmt, min(len(it.shape), 4), *shape, off, it.size)
    return bytes(out)


# ------------------------------------------------------------------------------------------------ convert
def write_experts(fd: int, off: int, spec, pool: ThreadPoolExecutor) -> None:
    _tag, path, h, t, ids, rows, cols = spec
    per = rows // 16 * cols * 9

    def one(k_e):
        k, e = k_e
        a = dequant.read_range(path, h, t, e * rows * cols, rows * cols).reshape(rows, cols)
        b = pack(a, ttq_io.FORMAT_BFP4_STRIP)
        os.pwrite(fd, b, off + k * per)
    for _ in pool.map(one, enumerate(ids)):
        pass


def tree_identity() -> dict:
    def git(*a):
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "tt"))}


def cmd_convert(ns) -> int:
    ds_ref = _ds_ref()
    gp = ds_ref.GgufPack(Path(ns.pack))
    cfg = ds_ref.DsConfig.from_gguf(gp.kv, gp.vocab)
    plan = ds41_plan.read_plan(ns.plan)
    if plan["n_layers"] != cfg.n_layers or plan["n_experts"] != cfg.n_experts:
        raise SystemExit(f"{ns.plan}: a plan for {plan['n_layers']} x {plan['n_experts']}, the pack is {cfg.n_layers} x {cfg.n_experts}")
    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    items = plan_records(gp, cfg, plan)
    offs = layout(items)
    total = offs[-1] + items[-1].size
    ttq, state_p = out / TTQ_FILE, out / "convert.json.partial"
    plan_sha = hashlib.sha256(Path(ns.plan).read_bytes()).hexdigest()
    state = json.loads(state_p.read_text()) if state_p.exists() else {}
    if state and (state.get("plan_sha256") != plan_sha or state.get("bytes") != total):
        raise SystemExit(f"{state_p}: from another plan or layout; remove {out} to start over")
    state = state or {"plan_sha256": plan_sha, "bytes": total, "done": []}
    done = set(state["done"])
    fd = os.open(ttq, os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(fd, total)
    lib()
    pool = ThreadPoolExecutor(max(1, ns.threads))
    t0 = time.monotonic()
    try:
        for i, (it, off) in enumerate(zip(items, offs)):
            if it.name in done:
                continue
            t1 = time.monotonic()
            if isinstance(it.make, tuple):
                write_experts(fd, off, it.make, pool)
            else:
                b = it.make()
                if len(b) != it.size:
                    raise RuntimeError(f"{it.name}: {len(b)} bytes, planned {it.size}")
                os.pwrite(fd, b, off)
            os.fsync(fd)
            done.add(it.name)
            state["done"] = sorted(done)
            state_p.write_text(json.dumps(state))
            print(json.dumps({"record": i, "of": len(items), "name": it.name, "format": it.fmt, "bytes": it.size,
                              "s": round(time.monotonic() - t1, 2)}), flush=True)
        os.pwrite(fd, directory_bytes(items, offs), DIR_OFFSET)
        os.pwrite(fd, header_bytes(cfg, len(items)), 0)
        os.fsync(fd)
    finally:
        os.close(fd)
        pool.shutdown()
    by_fmt: dict[int, int] = {}
    for it in items:
        by_fmt[it.fmt] = by_fmt.get(it.fmt, 0) + it.size
    manifest = {"tool": "tt/lab/convert/convert_ds41.py", "tree": tree_identity(), "pack": gp.dir.name, "shards": gp.shards,
                "plan": Path(ns.plan).name, "plan_sha256": plan_sha, "resident_experts": plan["n"], "file": TTQ_FILE, "bytes": total,
                "records": len(items), "bytes_by_format": {str(k): v for k, v in sorted(by_fmt.items())}, "model": MODEL_ID,
                "rule": "ds_ref.device_form: F32/BF16/1-D kept, quantized matrices BFP8 qstrips, plan experts BFP4 strips",
                "seconds": round(time.monotonic() - t0, 1)}
    (out / "convert.json").write_text(json.dumps(manifest, indent=1))
    state_p.unlink()
    print(json.dumps({k: manifest[k] for k in ("file", "bytes", "records", "resident_experts", "seconds")}))
    return 0


# ------------------------------------------------------------------------------------------------ check
def decode(raw: bytes, rec) -> np.ndarray:
    shape = rec.shape
    if rec.format == ttq_io.FORMAT_F32:
        return np.frombuffer(raw, dtype="<f4").reshape(shape)
    if rec.format == ttq_io.FORMAT_BF16:
        return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(shape)
    if rec.format == ttq_io.FORMAT_I64:
        return np.frombuffer(raw, dtype="<i8").reshape(shape)
    rows, cols = int(np.prod(shape[:-1])), shape[-1]
    if rec.format == ttq_io.FORMAT_BFP8_QSTRIP:
        return ttq_io.decode_bfp8_qstrips(raw, rows, cols).reshape(shape)
    if rec.format == ttq_io.FORMAT_BFP4_STRIP:
        return ttq_io.decode_bfp4_strips(raw, rows, cols).reshape(shape)
    raise ValueError(f"{rec.name}: format {rec.format}")


def cmd_check(ns) -> int:
    ds_ref = _ds_ref()
    import torch
    out = Path(ns.out)
    man = json.loads((out / "convert.json").read_text())
    plan_path = Path(ns.plan) if ns.plan else None
    if plan_path is None:
        raise SystemExit("--plan: the plan the file was converted with")
    if hashlib.sha256(plan_path.read_bytes()).hexdigest() != man["plan_sha256"]:
        raise SystemExit(f"{plan_path}: not the plan of {out}")
    plan = ds41_plan.read_plan(plan_path)
    head, recs = ttq_io.read(out / TTQ_FILE)
    by = {r.name: r for r in recs}
    gp = ds_ref.GgufPack(Path(ns.pack))
    cfg = ds_ref.DsConfig.from_gguf(gp.kv, gp.vocab)
    resident = [(li, e) for li, ex in enumerate(plan["layers"]) for e in ex]
    pw = ds_ref.PackWeights(gp, cfg, expert_cache_bytes=int(4e9), threads=ns.threads, weights="device", resident=resident)
    fd = os.open(out / TTQ_FILE, os.O_RDONLY)
    res = {"header": {k: head[k] for k in ("model", "layers", "experts", "dim", "vocab", "top_k", "tensor_count")}, "checks": []}
    want_head = {"model": MODEL_ID, "layers": cfg.n_layers, "experts": cfg.n_experts, "dim": cfg.dim, "vocab": cfg.vocab, "top_k": cfg.topk}
    ok = all(res["header"][k] == v for k, v in want_head.items()) and head["tensor_count"] == len(recs) == man["records"]

    def read(rec):
        return os.pread(fd, rec.size, rec.offset)

    def same(name, got, want):
        nonlocal ok
        want = np.asarray(want)
        eq = got.shape == want.shape and bool(np.array_equal(got, want))
        ok = ok and eq
        res["checks"].append({"name": name, "shape": list(got.shape), "equal": eq})
        print(json.dumps(res["checks"][-1]), flush=True)

    # dense: one layer of each kind (window-only, kv source with ratio 2, ratio 1, index-only source, an Engram layer), and globals
    kinds = sorted({0, cfg.kv_sources[0], cfg.kv_sources[-1], *[li for li in cfg.index_sources if li not in cfg.kv_sources][:1],
                    *cfg.engram_layers})
    for li in kinds:
        W = pw.layer(li)
        for k in ds_ref.layer_keys(cfg, li):
            if k in ("eg_q", "eg_k"):
                continue
            name = f"blk.{li}.{ds_ref.LAYER_TENSORS[k]}"
            same(name, decode(read(by[name]), by[name]), W[k].numpy())
        if li in cfg.engram_layers:
            name = f"blk.{li}.engram_qk.weight"
            same(name, decode(read(by[name]), by[name]), W["eg_qk"].numpy())
    same("output.weight", decode(read(by["output.weight"]), by["output.weight"]), pw.head().numpy())
    same("output_norm.weight", decode(read(by["output_norm.weight"]), by["output_norm.weight"]), gp.read("output_norm.weight").numpy())
    hash_tables = gp.engram_tables(cfg)
    for name in HASH_TABLES:
        same(name, decode(read(by[name]), by[name]), hash_tables[name])
    # experts: the ids of every layer, and --experts resident experts of each type mix (IQ1_M layers 0-9, IQ2_XXS, IQ2_XS) checked whole
    rng = np.random.default_rng(1)
    for li in range(cfg.n_layers):
        same(f"blk.{li}.ffn_exps.ids", decode(read(by[f"blk.{li}.ffn_exps.ids"]), by[f"blk.{li}.ffn_exps.ids"]), plan["layers"][li])
    for li in sorted({x for x in (0, 10, 17, cfg.n_layers - 1) if x < cfg.n_layers}):
        ids = plan["layers"][li]
        if not ids:
            continue
        for k in sorted(rng.choice(len(ids), size=min(ns.experts, len(ids)), replace=False).tolist()):
            e = ids[k]
            w1, w2, w3 = pw.experts(li, [e])[e]
            for (base, role), want in zip(EXPERT_ROLES, (w1, w3, w2)):
                rec = by[f"blk.{li}.{base}.weight"]
                n_res, rows, cols = rec.shape
                per = rows // 16 * cols * 9
                raw = os.pread(fd, per, rec.offset + k * per)
                same(f"blk.{li}.{base}.weight[{e}]", ttq_io.decode_bfp4_strips(raw, rows, cols), want.numpy())
    os.close(fd)
    res["pass"] = ok
    res["checked"] = len(res["checks"])
    if ns.json:
        Path(ns.json).write_text(json.dumps(res, indent=1))
    print(json.dumps({"pass": ok, "checked": res["checked"], "header": res["header"]}))
    del torch
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("convert", "check"):
        s = sub.add_parser(name)
        s.add_argument("--pack", default=str(paths.DATA / "packs" / "ista-dsv41-flash-1017-gsq-rco"))
        s.add_argument("--plan", required=(name == "convert"))
        s.add_argument("--out", required=True)
        s.add_argument("--threads", type=int, default=7)
    sub.choices["check"].add_argument("--experts", type=int, default=4, help="resident experts checked whole in each of 4 layers")
    sub.choices["check"].add_argument("--json", help="write the check results here")
    ns = ap.parse_args(argv)
    return {"convert": cmd_convert, "check": cmd_check}[ns.cmd](ns)


if __name__ == "__main__":
    sys.exit(main())
