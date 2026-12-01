#!/usr/bin/env python3
"""Is a packer block (16 consecutive elements of a tile row, one shared exponent) the same set of weights as `bf4_grid`'s block (16 consecutive OUTPUT rows of one input column)? (ADR-016)

    check_layout.py [--rings 8,7]          CPU only, no device and no checkpoint: the demo's interpreter, TT_VISIBLE_DEVICES= empty

The device does not pack the checkpoint matrix as it is: `ttnn/bf4.py` transposes it to [in, out] and the `moe_compute` layout packers (`prepare_w0_w1_tensor_for_moe_compute`,
`prepare_w2_tensor_for_moe_compute`, pure torch) rearrange it per ring core before tt-metal's BFP4 packer takes every 16 consecutive elements of a tile row as one block
(`bfp_simd.hpp`: one shared exponent per 16-value face row). The quantizers of `bf4_grid.py` assume that those 16 values are 16 consecutive output elements at one input index.
This script feeds the real layout packers a matrix whose elements carry their own (in, out) coordinates and checks, in the packed result, that every aligned run of 16 values along the last dimension
is (one input index) x (16 consecutive output indices of one matrix: gate or up for W0/W1, down for W2). Padding (zeros) is allowed to fill a run. Exit 1 if any run breaks the rule.
"""
from __future__ import annotations

import argparse
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tt" / "tools"))
import paths  # noqa: E402

DEMO = str(paths.TT_METAL)
HIDDEN, INTER = 2560, 640


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rings", default="8,7")
    ns = p.parse_args(argv)
    sys.path.insert(0, DEMO)
    import torch
    from ttnn.experimental.moe_compute_utils import prepare_w0_w1_tensor_for_moe_compute, prepare_w2_tensor_for_moe_compute
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import ring_shard_maps

    UP = 100000.0                                                                       # n codes of the up matrix are n + 1 + UP (float32 keeps them exact)
    broken_total = 0
    for ring in (int(x) for x in ns.rings.split(",")):
        w01_map, w2_map = ring_shard_maps(HIDDEN, INTER, ring)
        # W0/W1: gate and up are [1, 1, K=2560, N=640]
        k = torch.arange(HIDDEN, dtype=torch.float32).view(1, 1, HIDDEN, 1).expand(1, 1, HIDDEN, INTER) + 1.0
        n = torch.arange(INTER, dtype=torch.float32).view(1, 1, 1, INTER).expand(1, 1, HIDDEN, INTER) + 1.0
        pk = prepare_w0_w1_tensor_for_moe_compute(k.contiguous(), k.contiguous(), 1, 1, HIDDEN, INTER, w01_map)
        pn = prepare_w0_w1_tensor_for_moe_compute(n.contiguous(), (n + UP).contiguous(), 1, 1, HIDDEN, INTER, w01_map)
        # W2: down is [1, 1, K=640, N=2560]
        k2 = torch.arange(INTER, dtype=torch.float32).view(1, 1, INTER, 1).expand(1, 1, INTER, HIDDEN) + 1.0
        n2 = torch.arange(HIDDEN, dtype=torch.float32).view(1, 1, 1, HIDDEN).expand(1, 1, INTER, HIDDEN) + 1.0
        pk2 = prepare_w2_tensor_for_moe_compute(k2.contiguous(), 1, 1, INTER, HIDDEN, w2_map, w01_map)
        pn2 = prepare_w2_tensor_for_moe_compute(n2.contiguous(), 1, 1, INTER, HIDDEN, w2_map, w01_map)
        for name, K, N, matrices in (("w0_w1", pk, pn, 2), ("w2", pk2, pn2, 1)):
            assert K.shape == N.shape, (K.shape, N.shape)
            K = K.reshape(-1, 16).to(torch.float64)
            N = N.reshape(-1, 16).to(torch.float64)
            real = (K > 0).any(dim=1)                                                    # runs that hold at least one weight (the rest is padding)
            Kr, Nr = K[real], N[real]
            same_k = ((Kr == Kr[:, :1]) | (Kr == 0)).all(dim=1)                          # one input index per run (padding zeros allowed)
            is_up = Nr > UP / 2
            n0 = torch.where(is_up, Nr - UP, Nr) - 1                                     # output index inside its matrix
            valid = Kr > 0
            first = torch.where(valid, n0, torch.full_like(n0, 1e9)).amin(dim=1)
            consecutive = ((n0 - first[:, None] == torch.arange(16, dtype=torch.float64)) | ~valid).all(dim=1) & (first % 16 == 0)
            one_matrix = (is_up == is_up[:, :1]).all(dim=1) | ~valid.any(dim=1)
            ok = same_k & consecutive & one_matrix
            broken = int((~ok).sum())
            broken_total += broken
            print(f"ring {ring} {name:5s}: {int(real.sum())} runs of 16 hold weights, {broken} break the rule "
                  f"(one input index: {int(same_k.sum())}, 16 consecutive aligned outputs: {int(consecutive.sum())}, one matrix: {int(one_matrix.sum())})", flush=True)
    print("PASS: every packer block is 16 consecutive outputs at one input index" if broken_total == 0 else f"FAIL: {broken_total} runs break the rule")
    return 0 if broken_total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
