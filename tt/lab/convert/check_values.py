"""Q-L A1 check: the converted tt-lab weights' values against the pack and against our stack's BF4 cache, on a sample. CPU only.

    check_values.py --pack-dir DIR --converted DIR [--bf4-cache DIR] [--lab-convert BIN] [--layers 0,1,3,23,47] [--experts 0,...]
                    --out REPORT.json

For each sampled layer:
- **Routed experts** (gate_up and down, the sampled experts). Three sets of values, each against the pack's own fp32 (`pack_source.build`)
  and against its BF16 rounding (what both converters are fed):
  - `lab`: the converted .ttq's bfp4 strips, decoded (`ttq_io.decode_bfp4_strips`);
  - `ours`: our stack's BF4 cache for the same pack, its tiles decoded on the host (`decode_bfp4b_tiles`) and put back in the
    checkpoint's order. The order comes from running the demo's own `prepare_*_tensor_for_moe_compute` on an index tensor;
  - `lab_fp32` (with --lab-convert): tt-lab's packer fed the pack's fp32 directly (`lab_convert pack-strips`), to show what the BF16 step
    costs.
  Each set reports the relative error ||v - x|| / ||x||, and `lab` against `ours` reports the share of equal values.
- **Dense bfp8 tensors** of the layer (format 8 records): decoded against the pack's fp32, relative error per class.
The converted directory may be a finished conversion (its .ttq header) or a partial one (`--groups`; its .ttq.dir record list).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "quant"))
sys.path.insert(0, str(HERE.parents[1] / "tools"))
sys.path.insert(0, str(HERE))
import pack_source as PS  # noqa: E402
import st_io  # noqa: E402
import ttq_io  # noqa: E402

LM = "model.language_model."
DEFAULT_EXPERTS = (0, 1, 63, 127, 128, 191, 255, 256, 300, 383, 384, 400, 447, 448, 500, 511)
CLASSES = (("gdn", r"linear_attn\."), ("qsa", r"self_attn\.(q|k|v|o)_proj"), ("indexer", r"indexer\."), ("shared_expert", r"shared_expert\."),
           ("hyper_connection", r"hyper_connection"), ("ple", r"\.ple\."), ("lm_head", r"^lm_head"), ("other", r"."))


def experts_for(layer_experts: int, asked: list[int] | None) -> list[int]:
    """The experts sampled in a layer of `layer_experts` experts (Q-L B1b): the asked list, which must fit (ValueError otherwise), or
    DEFAULT_EXPERTS below the layer's count (a 256-expert Coder layer samples 0, 1, 63, 127, 128, 191, 255)."""
    if asked is None:
        return [e for e in DEFAULT_EXPERTS if e < layer_experts]
    if asked and max(asked) >= layer_experts:
        raise ValueError(f"--experts {max(asked)} is out of range for a layer of {layer_experts} experts")
    return list(asked)


def records(converted: Path) -> list:
    model = converted / ttq_io.MODEL_FILE
    try:
        return ttq_io.read(model)[1]
    except ValueError:
        return ttq_io.read_dir(converted / ttq_io.MODEL_DIR_FILE)


def payload(converted: Path, offset: int, size: int) -> bytes:
    with open(converted / ttq_io.MODEL_FILE, "rb") as f:
        f.seek(offset)
        raw = f.read(size)
    if len(raw) != size:
        raise ValueError(f"short payload read at {offset}")
    return raw


def bf16_values(x: np.ndarray) -> np.ndarray:
    return (st_io.bf16_bits(x).astype(np.uint32) << np.uint32(16)).view(np.float32)


def rel(v: np.ndarray, x: np.ndarray) -> float:
    return float(np.linalg.norm((v - x).astype(np.float64)) / max(np.linalg.norm(x.astype(np.float64)), 1e-30))


def decode_bfp4b_tiles(raw: bytes):
    """tt-metal BFLOAT4_B tiles -> float32 [tiles, 32, 32], as `unpack_bfp4_tiles_into_float_vec` reads them
    (tt_metal/impl/data_format/bfloat4.cpp:61-200, Blackhole's 16-byte L1 alignment): per 576-byte tile, 64 exponent bytes (one per face row,
    faces in order (0,0), (0,1), (1,0), (1,1)), then 512 bytes of nibbles, a face row being 8 bytes, low nibble first; a value is
    sign x mantissa (3 bits, hidden bit explicit) x 2^(exponent - 129). Decoded here so no device or cluster is needed."""
    tiles = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 576)
    e = tiles[:, :64].reshape(-1, 4, 16).astype(np.int32)                         # [tile, face, row]
    data = tiles[:, 64:].reshape(-1, 4, 16, 8)
    nib = np.stack((data & 0x0F, data >> 4), axis=-1).reshape(-1, 4, 16, 16)      # [tile, face, row, column]
    mag = (nib & 7).astype(np.float32)
    val = np.where(nib & 8, -mag, mag) * np.exp2((e - 129).astype(np.float32))[..., None]
    out = np.empty((tiles.shape[0], 32, 32), dtype=np.float32)
    for f, (tr, tc) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        out[:, tr * 16:(tr + 1) * 16, tc * 16:(tc + 1) * 16] = val[:, f]
    return out


class OursCache:
    """Our stack's BF4 expert cache for the pack (`bf4-experts-pack-<tier>-<identity>/<key>/`). An expert's bytes are found with the demo's
    own `_expert_byte_ranges` (one run per ring bank in the tensorbin payload, `ttnn/bf4.py:884-903`), decoded on the host
    (`decode_bfp4b_tiles`), and put back in the checkpoint's [out, in] order through the demo's prepare functions run on index tensors."""

    def __init__(self, directory):
        import importlib
        import paths
        if str(paths.tt_metal()) not in sys.path:
            sys.path.insert(0, str(paths.tt_metal()))            # the demo package (models.demos...), as the engine imports it
        self.dir = Path(directory)
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        self.physical_ids = tuple(self.manifest["identity"]["physical_ids"])
        self.bf4 = importlib.import_module("models.demos.blackhole.qwen38_flash_next.ttnn.bf4")
        self.mcu = importlib.import_module("ttnn.experimental.moe_compute_utils")
        self.maps: dict = {}

    def _index(self, ring: int):
        """Prepared-layout index tensors of one expert (E = 1): element value i + 1 is checkpoint flat index i, 0 is padding."""
        if ring not in self.maps:
            import torch
            w01_map, w2_map = self.bf4.ring_shard_maps(2560, 640, ring)
            n, k = np.meshgrid(np.arange(1280), np.arange(2560), indexing="ij")         # checkpoint gate_up [1280 out, 2560 in]
            gu = torch.from_numpy((n * 2560 + k + 1).astype(np.float64).T.copy())[None, None]   # the demo's gate_up^T [K, N]
            gate, up = torch.split(gu, 640, dim=-1)
            w01 = self.mcu.prepare_w0_w1_tensor_for_moe_compute(gate, up, 1, 1, 2560, 640, w01_map).numpy()
            n, k = np.meshgrid(np.arange(2560), np.arange(640), indexing="ij")          # checkpoint down [2560 out, 640 in]
            dn = torch.from_numpy((n * 640 + k + 1).astype(np.float64).T.copy())[None, None]
            w2 = self.mcu.prepare_w2_tensor_for_moe_compute(dn, 1, 1, 640, 2560, w2_map, w01_map).numpy()
            self.maps[ring] = {"w0_w1": w01, "w2": w2}
        return self.maps[ring]

    def _expert_prepared(self, entry: dict, expert: int) -> np.ndarray:
        """One expert's slice [ring, 1, 1, blocks, rows, cols] of a layer tensor, decoded from the tensorbin's bytes."""
        shape = tuple(entry["logical_shape"])
        ring, _one, _experts, blocks, rows, cols = shape
        path = self.dir / entry["relative_path"]
        with open(path, "rb") as f:
            header = int.from_bytes(f.read(self.bf4.TENSORBIN_HEADER_PREFIX_BYTES), "little")
            base = self.bf4.TENSORBIN_HEADER_PREFIX_BYTES + header
            out = np.empty((ring, 1, 1, blocks, rows, cols), dtype=np.float32)
            runs = self.bf4._expert_byte_ranges(shape, expert, self.physical_ids)
            if len(runs) != ring:
                raise ValueError(f"{path.name}: {len(runs)} runs for {ring} ring banks")
            for bank, (off, size) in enumerate(runs):
                f.seek(base + off)
                t = decode_bfp4b_tiles(f.read(size))                             # [blocks * rows/32 * cols/32, 32, 32], row-major tiles
                t = t.reshape(blocks, rows // 32, cols // 32, 32, 32).transpose(0, 1, 3, 2, 4).reshape(blocks, rows, cols)
                out[bank, 0, 0] = t
        return out

    def expert(self, layer: int, expert: int) -> dict:
        entry = self.manifest["layers"][f"backbone:{layer}"]
        idx = self._index(entry["ring_size"])
        out = {}
        for key, shape in (("w0_w1", (1280, 2560)), ("w2", (2560, 640))):
            vals = self._expert_prepared(entry[key], expert)
            ix = idx[key]
            if vals.shape != ix.shape:
                raise ValueError(f"{key}: cache slice {vals.shape} against the prepared index {ix.shape}")
            flat = np.zeros(shape[0] * shape[1], dtype=np.float32)
            m = ix > 0
            src = ix[m].astype(np.int64) - 1
            if len(np.unique(src)) != shape[0] * shape[1]:
                raise ValueError(f"{key}: the prepared layout does not hold every checkpoint value once")
            flat[src] = vals[m]
            out["gate_up" if key == "w0_w1" else "down"] = flat.reshape(shape)
        return out


def lab_fp32(exe: str, x: np.ndarray) -> np.ndarray:
    with tempfile.TemporaryDirectory() as t:
        src, dst = Path(t) / "x.f32", Path(t) / "p.bin"
        src.write_bytes(np.ascontiguousarray(x, dtype=np.float32).tobytes())
        subprocess.run([exe, "pack-strips", str(src), str(x.shape[0]), str(x.shape[1]), "bfp4", str(dst)], check=True)
        return ttq_io.decode_bfp4_strips(dst.read_bytes(), *x.shape)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--tier", default="Q2_0")
    ap.add_argument("--converted", required=True)
    ap.add_argument("--bf4-cache", default=None, help="our stack's BF4 cache key directory (its manifest.json)")
    ap.add_argument("--lab-convert", default=None)
    ap.add_argument("--layers", default="0,1,3,23,47")
    ap.add_argument("--experts", default=None,
                    help=f"comma list; default: {','.join(map(str, DEFAULT_EXPERTS))} below each layer's expert count")
    ap.add_argument("--out", required=True)
    ns = ap.parse_args(argv)
    pack = PS.Pack.from_dir(ns.pack_dir, ns.tier)
    conv = Path(ns.converted)
    recs = {r.name: r for r in records(conv)}
    ours = OursCache(ns.bf4_cache) if ns.bf4_cache else None
    layers = [int(x) for x in ns.layers.split(",") if x.strip()]
    experts = None if ns.experts is None else [int(x) for x in ns.experts.split(",") if x.strip()]
    report: dict = {"pack": pack.identity(), "tier": ns.tier, "layers": layers,
                    "experts": experts if experts is not None else "default below each layer's count",
                    "experts_rows": [], "dense_rows": []}
    t0 = time.monotonic()
    for L in layers:
        for which in ("gate_up", "down"):
            name = f"{LM}layers.{L}.mlp.experts.{which}_proj"
            r = recs.get(name)
            if r is None:
                report.setdefault("missing", []).append(name)
                continue
            E, R, K = r.shape
            per = (R // 16) * K * 9
            for e in experts_for(E, experts):
                x = PS.build(pack, name, (e, e + 1))[0]
                xb = bf16_values(x)
                lab = ttq_io.decode_bfp4_strips(payload(conv, r.offset + e * per, per), R, K)
                row = {"layer": L, "tensor": which, "expert": e, "lab_vs_pack": rel(lab, x), "lab_vs_bf16": rel(lab, xb),
                       "bf16_vs_pack": rel(xb, x)}
                if ours is not None:
                    o = ours.expert(L, e)[which]
                    row.update(ours_vs_pack=rel(o, x), ours_vs_bf16=rel(o, xb), lab_equal_ours=float((lab == o).mean()),
                               lab_vs_ours=rel(lab, o))
                if ns.lab_convert:
                    row["lab_fp32_vs_pack"] = rel(lab_fp32(ns.lab_convert, x), x)
                report["experts_rows"].append(row)
        prefix = f"{LM}layers.{L}."
        for name, r in sorted(recs.items()):
            if not name.startswith(prefix) or r.format != ttq_io.FORMAT_BFP8_QSTRIP or name not in PS.MAP:
                continue
            x = PS.build(pack, name).reshape(r.shape)
            v = ttq_io.decode_bfp8_qstrips(payload(conv, r.offset, r.size), *r.shape)
            cls = next(c for c, pat in CLASSES if re.search(pat, name))
            report["dense_rows"].append({"layer": L, "name": name, "class": cls, "vs_pack": rel(v, x), "vs_bf16": rel(v, bf16_values(x))})
    for name in ("lm_head.weight",):
        r = recs.get(name)
        if r is not None and r.format == ttq_io.FORMAT_BFP8_QSTRIP:
            x = PS.build(pack, name)
            v = ttq_io.decode_bfp8_qstrips(payload(conv, r.offset, r.size), *r.shape)
            report["dense_rows"].append({"layer": None, "name": name, "class": "lm_head", "vs_pack": rel(v, x), "vs_bf16": rel(v, bf16_values(x))})

    def summary(rows, keys):
        out = {}
        for k in keys:
            vals = [r[k] for r in rows if k in r]
            if vals:
                out[k] = {"mean": float(np.mean(vals)), "max": float(np.max(vals)), "min": float(np.min(vals))}
        return out
    ek = ("lab_vs_pack", "lab_vs_bf16", "bf16_vs_pack", "ours_vs_pack", "ours_vs_bf16", "lab_equal_ours", "lab_vs_ours", "lab_fp32_vs_pack")
    report["experts_summary"] = {w: summary([r for r in report["experts_rows"] if r["tensor"] == w], ek) for w in ("gate_up", "down")}
    report["dense_summary"] = {c: summary([r for r in report["dense_rows"] if r["class"] == c], ("vs_pack", "vs_bf16"))
                               for c in sorted({r["class"] for r in report["dense_rows"]})}
    report["seconds"] = round(time.monotonic() - t0, 1)
    Path(ns.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"experts": report["experts_summary"], "dense": report["dense_summary"], "missing": report.get("missing")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
