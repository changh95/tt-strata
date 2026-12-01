#!/usr/bin/env python3
"""Does a weight that sits on the BF4 grid survive the device's packer unchanged? (ADR-016, shelved; CPU only, no device: the demo's interpreter, TT_VISIBLE_DEVICES= empty.)

    check_packer.py --checkpoint DIR [--layers 0,5,47] [--experts 0,1,300,511] [--rings 7,8]

For some real routed experts it does what the demo's cache builder does (`ttnn/bf4.py`: transpose to [in, out], split gate/up, `prepare_w0_w1_tensor_for_moe_compute` and
`prepare_w2_tensor_for_moe_compute`, then tt-metal's host BFP4 packer through `ttnn.from_torch(..., bfloat4_b)`), and unpacks the result with `ttnn.to_torch`. It checks
  A  packer(prepared(raw weights)) == prepared(round_rtn(raw weights))         the packer's own rounding is `bf4_grid.round_rtn` (so the demo's `bfp4_round` emulation, Ref B4, is the device's rounding)
  B  packer(prepared(q)) == prepared(q) for q = round_best_exponent(raw)        a value on the grid is stored without loss, so a quantizer may choose the grid and hand its result to the cache builder
for both gate_up and down, on every requested ring size (the 8-bank and 7-bank rings pack differently). Exit 1 on any difference.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tt" / "tools"))
import paths  # noqa: E402
DEMO = str(paths.TT_METAL)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--layers", default="0,5,47")
    p.add_argument("--experts", default="0,1,300,511")
    p.add_argument("--rings", default="8,7")
    ns = p.parse_args(argv)
    sys.path.insert(0, DEMO)
    import torch
    import ttnn
    import bf4_grid
    from ttnn.experimental.moe_compute_utils import prepare_w0_w1_tensor_for_moe_compute, prepare_w2_tensor_for_moe_compute
    from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
    from models.demos.blackhole.qwen38_flash_next.config import Qwen38Placement
    from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38MoEWeights
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import ring_shard_maps

    ck = Qwen38Checkpoint(ns.checkpoint)
    placement = Qwen38Placement(ck.config, (1, 4), (0, 1, 2, 3))

    def prepared(gate_up_oi, down_oi, ring):
        gate_up = gate_up_oi.transpose(0, 1)[None, None].contiguous()                  # [1, 1, in, out]
        down = down_oi.transpose(0, 1)[None, None].contiguous()
        w01_map, w2_map = ring_shard_maps(2560, 640, ring)
        gate, up = torch.split(gate_up, 640, dim=-1)
        return {"w0_w1": prepare_w0_w1_tensor_for_moe_compute(gate, up, 1, 1, 2560, 640, w01_map),
                "w2": prepare_w2_tensor_for_moe_compute(down, 1, 1, 640, 2560, w2_map, w01_map)}

    def packer(t):
        return ttnn.to_torch(ttnn.from_torch(t, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)).to(torch.bfloat16)

    failures, checked = 0, 0
    for layer in (int(x) for x in ns.layers.split(",")):
        weights = Qwen38MoEWeights(ck, placement, layer_index=layer)
        for e in (int(x) for x in ns.experts.split(",")):
            routed = weights.expert(e)
            raw = (routed.gate_up, routed.down)
            rtn = tuple(bf4_grid.round_rtn(w) for w in raw)
            best = tuple(bf4_grid.round_best_exponent(w) for w in raw)
            for ring in (int(x) for x in ns.rings.split(",")):
                p_raw, p_rtn, p_best = prepared(*raw, ring), prepared(*rtn, ring), prepared(*best, ring)
                for name in ("w0_w1", "w2"):
                    a = torch.equal(packer(p_raw[name]), p_rtn[name])
                    b = torch.equal(packer(p_best[name]), p_best[name])
                    c = torch.equal(packer(p_rtn[name]), p_rtn[name])
                    checked += 1
                    if not (a and b and c):
                        failures += 1
                    print(f"layer {layer:2d} expert {e:3d} ring {ring} {name:5s}  A packer==round_rtn: {a}   B best on grid is lossless: {b}   rtn is lossless: {c}", flush=True)
    print(f"{checked - failures}/{checked} combinations pass")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
