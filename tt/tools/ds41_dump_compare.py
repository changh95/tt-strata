#!/usr/bin/env python3
"""Q-D D3-4: the device's per-layer state against ds_ref's dump.

    ds41_dump_compare.py --ref DUMP.pt --item NAME --pos P --dev STATE.bin [--layers 40] [--out FILE.json]

DUMP.pt is `ds_ref.py logits --dump` ({"items", "hidden": {layer: [per item [positions, 4, 5120]]}}, layer -1 = after the embedding);
STATE.bin is `tt-lab ds41-run --dump-pos P --dump-out` (float32 [layers][4][5120], the state after each layer at position P). For each
layer: the relative L2 error of the device's state against ds_ref's, the cosine, and the largest absolute difference. Run with the
tt-metal Python (torch), no chips.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", required=True)
    ap.add_argument("--item", required=True)
    ap.add_argument("--pos", type=int, required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--out")
    ns = ap.parse_args(argv)
    import torch
    d = torch.load(ns.ref, weights_only=False)
    k = d["items"].index(ns.item)
    dev = np.fromfile(ns.dev, dtype="<f4").reshape(ns.layers, 4, 5120)
    rows = []
    for li in range(ns.layers):
        ref = d["hidden"][li][k][ns.pos].double().numpy().reshape(4, 5120)
        got = dev[li].astype(np.float64)
        err = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
        cos = float((got * ref).sum() / (np.linalg.norm(got) * np.linalg.norm(ref)))
        rows.append({"layer": li, "rel_l2": round(err, 6), "cos": round(cos, 6), "max_abs": float(np.abs(got - ref).max())})
        print(json.dumps(rows[-1]))
    if ns.out:
        Path(ns.out).write_text(json.dumps({"item": ns.item, "pos": ns.pos, "layers": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
