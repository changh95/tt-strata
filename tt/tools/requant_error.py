#!/usr/bin/env python3
"""Requantization error of the pack's weights when held as bfp4_b / bfp8_b (M0 item 11, ADR-013, risk R11). Device-free.

W = the pack's tensor dequantized with Strata's ggml code (this is the weight of Ref A', the "pack function"). Wq = W through the block-float format (tt/tools/bfp.py,
bit-exact with tt-metal's host packer). Reported per tensor: relative Frobenius error ||W - Wq|| / ||W||, the share of non-zero weights that become zero, for bfp4_b
and bfp8_b, with 16 values sharing an exponent along the input dimension K (the contiguous one in the pack) or along the output dimension N (the layout a transposed
weight would have). For scale, the same numbers for a Gaussian tensor of the same shape and standard deviation (a continuous weight, as a BF16 checkpoint is).

    python3 tt/tools/requant_error.py PACK_DIR OUT_JSON [--quick]
"""
from __future__ import annotations

import glob
import json
import sys

import numpy as np

import bfp
import dequant
import gguf_header as gh

EXPERT_LAYERS = (0, 11, 23, 35, 47)
EXPERT_IDS = (0, 255, 511)
GDN_LAYERS = (0, 10, 20, 40)             # layers that are not QSA (QSA layers are 3, 7, ..., 47)
QSA_LAYERS = (3, 23, 47)
DENSE_LAYERS = (0, 11, 23, 35, 47)


def measure(w: np.ndarray, seed: int = 0) -> dict:
    """w: float32 matrix (out, in). Both groupings, both formats, and the Gaussian baseline of the same shape and std."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal(w.shape).astype(np.float32) * np.float32(w.std())
    nz = w != 0
    res = {}
    norm_w, norm_g = float(np.linalg.norm(w)) or 1.0, float(np.linalg.norm(g)) or 1.0      # an all-zero or constant tensor must not divide by zero
    for fmt, bits in bfp.BITS.items():
        for axis_name, axis in (("K", -1), ("N", 0)):
            if w.shape[axis] % 16:
                continue
            q, qg = bfp.quantize(w, bits, axis), bfp.quantize(g, bits, axis)
            res[f"{fmt}.{axis_name}"] = {"rel_err": float(np.linalg.norm(w - q)) / norm_w,
                                         "zeroed": float(((q == 0) & nz).sum() / max(nz.sum(), 1)),
                                         "gaussian_rel_err": float(np.linalg.norm(g - qg)) / norm_g}
    return res


def matrix(path, header, tensor, start=0, rows=None):
    """The tensor (or a slice) as float32 (out, in): GGUF ne = [in, out, ...], `in` contiguous."""
    n_in, n_out = tensor["ne"][0], tensor["ne"][1]
    rows = rows or n_out
    return dequant.read_range(path, header, tensor, start, rows * n_in).reshape(rows, n_in)


def plan(tensors_by_name: dict, quick: bool):
    """(class, tensor name, slice start in elements, rows or None) for the sampled tensors."""
    layers = lambda ls: ls[:2] if quick else ls
    out = []
    for cls in ("gate", "up", "down"):
        for L in layers(EXPERT_LAYERS):
            t = tensors_by_name[f"blk.{L}.ffn_{cls}_exps.weight"]
            n_in, n_out, _ = t["ne"]
            for e in (EXPERT_IDS[:1] if quick else EXPERT_IDS):
                out.append((f"experts.{cls}", t["name"], e * n_in * n_out, n_out))
    for cls, names, ls in (("gdn.qkv", ["attn_qkv"], GDN_LAYERS), ("gdn.z", ["attn_gate"], GDN_LAYERS), ("gdn.out", ["ssm_out"], GDN_LAYERS),
                           ("qsa.q", ["attn_q"], QSA_LAYERS), ("qsa.k", ["attn_k"], QSA_LAYERS), ("qsa.v", ["attn_v"], QSA_LAYERS),
                           ("qsa.o", ["attn_output"], QSA_LAYERS), ("shared.gate", ["ffn_gate_shexp"], DENSE_LAYERS),
                           ("shared.up", ["ffn_up_shexp"], DENSE_LAYERS), ("shared.down", ["ffn_down_shexp"], DENSE_LAYERS)):
        for L in layers(ls):
            out.append((cls, f"blk.{L}.{names[0]}.weight", 0, None))
    out.append(("lm_head", "output.weight", 0, 4096))
    out.append(("ple.key", "blk.1.ple_key.weight", 0, None))
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    pack, out_path = argv[0], argv[1]
    quick = "--quick" in argv
    shard = sorted(glob.glob(f"{pack}/*-00001-of-*.gguf"))[0]
    header = gh.read_header(shard)
    by_name = {t["name"]: t for t in header["tensors"]}
    rows = []
    for cls, name, start, nrows in plan(by_name, quick):
        t = by_name[name]
        w = matrix(shard, header, t, start, nrows)
        m = measure(w, seed=len(rows))
        rows.append({"class": cls, "tensor": name, "pack_type": t["type_name"], "shape_out_in": list(w.shape), "std": float(w.std()), "slice_start": start, "measures": m})
        print(f"{cls:<14} {name:<34} {t['type_name']:<7} {str(tuple(w.shape)):<14} " +
              " ".join(f"{k}={v['rel_err']:.4f}" for k, v in m.items() if k.startswith("bfp4")), flush=True)
    json.dump({"pack": header["path"], "rows": rows}, open(out_path, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
