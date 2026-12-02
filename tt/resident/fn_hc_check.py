#!/usr/bin/env python3
"""R2 C2: the engine's hyper-connection read (fn_hc.read_engine) against the demo's own (reference.gated_residual_read) on real residuals,
with the HC weights from Strata's pack rounded to fp32 / bf16 / bfp8 / bfp4. CPU only (no ttnn, no chip).

    python fn_hc_check.py --pack DIR --residuals residuals.pt [--layers 2,12,24,47] [--tokens 64] [--out res.json]

residuals.pt: `tt/ref/ref_a.py --pack DIR --dump-layers ... --dump residuals.pt` (the residual entering each layer, float32 [T, 10240]).
Both GRs of a layer (attn, mlp) are read from the residual entering the layer (the mlp GR's real input is one write later; the check is of
the arithmetic at real magnitudes, not of the model). Also the final mixer on the deepest dumped layer.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "quant"))
import fn_hc  # noqa: E402

DEMO = HERE.parents[2] / "strata-deps" / "tt-metal" / "models" / "demos" / "blackhole" / "qwen38_flash_next"


class Src:
    def __init__(self, pack_dir: str, tier: str):
        import pack_source
        self.ps, self.pack = pack_source, pack_source.Pack.from_dir(pack_dir, tier)

    def get(self, name: str) -> torch.Tensor:
        return torch.from_numpy(self.ps.build(self.pack, name))


def demo_reference():
    spec = importlib.util.spec_from_file_location("qwen38_reference", DEMO / "reference.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["qwen38_reference"] = m                              # dataclasses look the module up while the class is built
    spec.loader.exec_module(m)
    return m


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--tier", default="Q2_0")
    ap.add_argument("--residuals", required=True)
    ap.add_argument("--layers")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--out")
    ns = ap.parse_args(argv)
    ref = demo_reference()
    src = Src(ns.pack, ns.tier)
    dump = torch.load(ns.residuals, weights_only=False)
    layers = sorted(int(x) for x in ns.layers.split(",")) if ns.layers else sorted(dump["layers"])
    rows = []
    torch.set_num_threads(14)

    def run(R_all, w, label):
        res = {"gr": label}
        x_ref = []
        a_ref = []
        for R in R_all:
            x, a = fn_hc.read_demo(R, w, ref)
            x_ref.append(x)
            a_ref.append(a)
        for fmt in ("fp32", "bf16", "bfp8", "bfp4"):
            xs, as_ = zip(*(fn_hc.read_engine(R, w, fmt) for R in R_all))
            res[fmt] = {"x_in_pcc_min": round(min(fn_hc.pcc(x, y) for x, y in zip(xs, x_ref)), 6),
                        "x_in_rel_max": round(max(float((x - y).norm() / y.norm()) for x, y in zip(xs, x_ref)), 5)}
            if a_ref[0] is not None:
                res[fmt]["a_abs_max"] = round(max(float((a - b).abs().max()) for a, b in zip(as_, a_ref)), 5)
        print(json.dumps(res), flush=True)
        rows.append(res)

    for L in layers:
        R_all = [t[: ns.tokens] for t in dump["layers"][L]]
        R_all = [r for t in R_all for r in t]
        for kind in ("attn", "mlp"):
            run(R_all, fn_hc.weights(src, L, kind), f"layer {L} {kind}")
    deepest = max(dump["layers"])
    run([r for t in dump["layers"][deepest] for r in t[: ns.tokens]], fn_hc.weights(src, None, "final"), f"final mixer on layer {deepest}'s input")
    if ns.out:
        Path(ns.out).write_text(json.dumps(rows, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
