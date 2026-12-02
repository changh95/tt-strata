#!/usr/bin/env python3
"""Check the pack -> checkpoint map of tt/quant/pack_source.py against the original BF16 checkpoint, tensor by tensor. Device-free; run it with the
demo's python (torch, safetensors).

    verify_pack_map.py --pack-dir DIR [--tier Q2_0] [--checkpoint DIR] [--out report.jsonl] [--experts 0,255,511] [--only REGEX]

A right map gives a high cosine between the pack's dequantized tensor and the checkpoint's (the pack is a post-training quantization of these very
weights); a wrong orientation, order or transform gives a cosine near 0 or a shape mismatch. For small 1-D tensors (norms, `A_log`, biases) it also
reports which convention fits (`x`, `x + 1`, `-exp(x)`), because GGUF converters store some of them shifted or transformed. Routed experts are
checked on a few experts per layer. The n-gram table is checked on sampled rows.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
sys.path.insert(0, str(ROOT / "tt" / "quant"))
import pack_source as P  # noqa: E402
import paths  # noqa: E402


def stats(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    cos = float(a @ b / (na * nb)) if na and nb else float("nan")
    rel = float(np.linalg.norm(a - b) / nb) if nb else float("nan")
    return {"cos": round(cos, 5), "rel_err": round(rel, 4)}


def conventions(pack_raw: np.ndarray, ckpt: np.ndarray) -> dict:
    """Relative error of the pack's raw 1-D values against candidate stored forms of the checkpoint's."""
    out = {}
    for label, f in (("x", lambda x: x), ("x+1", lambda x: x + 1.0), ("-exp(x)", lambda x: -np.exp(x))):
        ref = f(ckpt.astype(np.float64))
        n = np.linalg.norm(ref)
        out[label] = round(float(np.linalg.norm(pack_raw - ref) / n), 4) if n else None
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--tier", default="Q2_0")
    ap.add_argument("--checkpoint", default=str(paths.CHECKPOINT))
    ap.add_argument("--out", required=True)
    ap.add_argument("--experts", default="0,255,511")
    ap.add_argument("--only", help="regex on checkpoint names")
    ap.add_argument("--ple-rows", type=int, default=64, help="n-gram rows sampled per checked part")
    ns = ap.parse_args(argv)

    import torch
    from safetensors import safe_open

    pack = P.Pack.from_dir(ns.pack_dir, ns.tier) if not Path(ns.pack_dir).is_file() else P.Pack.open([ns.pack_dir])
    ck = Path(ns.checkpoint)
    wmap = json.loads((ck / "model.safetensors.index.json").read_text())["weight_map"]
    experts = [int(x) for x in ns.experts.split(",")]
    only = re.compile(ns.only) if ns.only else None
    handles: dict[str, object] = {}

    def ck_slice(name, sel=None):
        f = wmap[name]
        if f not in handles:
            handles[f] = safe_open(str(ck / f), framework="pt", device="cpu")
        t = handles[f].get_slice(name)
        return (t[sel] if sel is not None else t[:]).to(torch.float32).numpy()

    rows, t0 = [], time.monotonic()
    with open(ns.out, "w") as out:
        for name, spec in P.MAP.items():
            if only and not only.search(name):
                continue
            if any(p not in pack.entries for p in spec.parts):
                continue                                             # a tensor of the other shard, not downloaded yet
            row = {"name": name, "parts": list(spec.parts), "types": [pack.entries[p].tensor["type_name"] for p in spec.parts], "note": spec.note}
            try:
                if P.EXPERTS.match(name):
                    s = []
                    for e in experts:
                        got = P.build(pack, name, (e, e + 1))
                        ref = ck_slice(name, (slice(e, e + 1), slice(None), slice(None)))
                        if got.shape != ref.shape:
                            raise ValueError(f"shape {got.shape} vs checkpoint {ref.shape}")
                        s.append(stats(got, ref))
                    row.update(experts=experts, cos=min(x["cos"] for x in s), rel_err=max(x["rel_err"] for x in s))
                else:
                    got = P.build(pack, name)
                    ref = ck_slice(name)
                    if got.shape != ref.shape:
                        raise ValueError(f"shape {got.shape} vs checkpoint {ref.shape}")
                    row.update(stats(got, ref))
                    if ref.ndim == 1 or ref.size <= 512:
                        raw = pack.full(spec.parts[0]).astype(np.float64).ravel()
                        if raw.size == ref.size:
                            row["conventions"] = conventions(raw, ref.ravel())
            except Exception as e:                                   # noqa: BLE001  (reported per tensor)
                row["error"] = f"{type(e).__name__}: {e}"
            rows.append(row)
            out.write(json.dumps(row) + "\n")
            out.flush()
        if P.PLE_TABLE in pack.entries and (not only or only.search("ngram")):
            rng = np.random.default_rng(0)
            for part in (0, 63, 127):
                name = f"{P.LM}layers.{P.PLE_LAYER}.ple.ple_embedding.ngram_embedding.shard_{part}.weight"
                r = sorted(int(x) for x in rng.integers(0, P.PLE_PART_ROWS, ns.ple_rows))
                got = P.ple_rows(pack, part, r)
                ref = np.stack([ck_slice(name, (slice(x, x + 1), slice(None)))[0] for x in r])
                row = {"name": name, "parts": [P.PLE_TABLE], "types": [pack.entries[P.PLE_TABLE].tensor["type_name"]], "rows": len(r), **stats(got, ref)}
                rows.append(row)
                out.write(json.dumps(row) + "\n")
    bad = [r for r in rows if "error" in r or not (r.get("cos", 0) >= 0.9)]
    print(f"{len(rows)} tensors checked in {time.monotonic() - t0:.0f} s; {len(bad)} below cosine 0.9 or failed")
    for r in sorted(bad, key=lambda r: r.get("cos", -1))[:40]:
        print(f"  {r['name']}: {r.get('error') or ''} cos={r.get('cos')} rel={r.get('rel_err')} {r.get('conventions', '')}")
    conv = [r for r in rows if "conventions" in r]
    for r in conv[:0]:
        print(r)
    picks: dict[str, int] = {}
    for r in conv:
        best = min((v, k) for k, v in r["conventions"].items() if v is not None)[1]
        key = re.sub(r"layers\.\d+\.", "layers.N.", r["name"]) + " -> " + best
        picks[key] = picks.get(key, 0) + 1
    for k, v in sorted(picks.items()):
        print(f"  convention {k} ({v})")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
