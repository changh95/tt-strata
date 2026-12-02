#!/usr/bin/env python3
"""R4 device probe: which blocks the demo's QSA top-k (ttnn.experimental.topk_large_indices, k = 512, the decode's call at
ttnn/qsa.py:4826) keeps among exactly tied scores, and whether that is repeatable.

The input is the decode's masked score row [1, 1, 1, C / 4] bf16 ROW_MAJOR: valid blocks (< complete) hold the crafted scores, the rest the
mask value (-3.39e38, ttnn/qsa.py:995-1000). Patterns (per allocated context C and complete):
  zeros       every valid score 0 (all-negative ReLU sums)
  zeros_tail  complete - n_hi distinct positive scores, the rest 0: the zeros fill the last places
  plateau     distinct high scores, then a run of one equal positive value straddling the 512th place
  shuffled    plateau with the tied blocks at random positions
Every case runs `repeats` times on every chip of the mesh. Per case: whether the 4 chips and the repeats agree, and which rule the kept
tied blocks follow (lowest indices, highest indices, or neither: their list).

    TT_VISIBLE_DEVICES=... RESIDENT_MODEL=flashnext python qsa_tie_probe.py [--contexts 32768,262144] [--repeats 3] [--out r0/qsa-ties.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
TOPK, MASK = 512, -3.39e38


def distinct_high(n: int) -> torch.Tensor:
    """n distinct bf16 values, descending, all >= 1 (bf16 has 128 values per octave: [1, 2), [2, 4), ...)"""
    vals = [2.0 ** e * (1 + m / 128) for e in range(8) for m in range(128)]
    return torch.tensor(sorted(vals, reverse=True)[:n])


def cases(C: int) -> list:
    """(name, complete, scores [C / 4] fp32 (bf16-exact), tied block ids): 472 distinct scores above the tie, then the tie straddling
    the 512th place (40 of it kept)"""
    blocks = C // 4
    above = TOPK - 40
    out = []
    g = torch.Generator().manual_seed(C)
    for complete in sorted({min(525, blocks), min(16384, blocks)}):
        s = torch.full((blocks,), MASK)
        s[:complete] = 0.0
        out.append(("zeros", complete, s.clone(), list(range(complete))))
        s = torch.full((blocks,), MASK)
        s[:complete] = 0.0
        s[:above] = distinct_high(above)
        out.append(("zeros_tail", complete, s.clone(), list(range(above, complete))))
        run = min(100, complete - above)
        s = torch.full((blocks,), MASK)
        s[:complete] = 0.25
        s[:above] = distinct_high(above)
        s[above:above + run] = 0.5
        out.append(("plateau", complete, s.clone(), list(range(above, above + run))))
        perm = torch.randperm(complete, generator=g)
        s2 = torch.full((blocks,), MASK)
        s2[perm] = s[:complete]
        out.append(("shuffled", complete, s2.clone(), sorted(int(perm[i]) for i in range(above, above + run))))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--contexts", default="32768,262144")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out")
    ns = ap.parse_args(argv)
    import ttnn
    from r3_check import device_session
    rows = []
    with device_session() as mesh:
        n = mesh.get_num_devices()
        for C in (int(c) for c in ns.contexts.split(",")):
            for name, complete, scores, tied in cases(C):
                t = ttnn.from_torch(scores.reshape(1, 1, 1, -1).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
                runs = []
                for _ in range(ns.repeats):
                    ids = ttnn.experimental.topk_large_indices(t, k=TOPK)
                    got = ttnn.to_torch(ids, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).to(torch.int64) & 0xFFFFFFFF
                    ttnn.deallocate(ids)
                    runs += [got[c].reshape(-1).tolist() for c in range(n)]
                ttnn.deallocate(t)
                first = runs[0]
                tied_set = set(tied)
                kept_tied = [b for b in first if b in tied_set]
                need = len(kept_tied)
                order = sorted(tied)
                rule = ("lowest" if sorted(kept_tied) == order[:need] else "highest" if sorted(kept_tied) == order[len(order) - need:]
                        else "other")
                valid = sum(1 for b in first if b < complete)
                strict = [b for b in first if b < complete and b not in tied_set]
                want_strict = sorted(range(len(scores)), key=lambda b: -float(scores[b]))
                row = dict(context=C, case=name, complete=complete, tied=len(tied), kept_tied=need, rule=rule,
                           all_runs_equal=all(r == first for r in runs), same_set_all_runs=all(set(r) == set(first) for r in runs),
                           valid_kept=valid, sentinels=sum(1 for b in first if b == 0xFFFFFFFF),
                           kept_tied_ids=kept_tied[:64], first_32_output=first[:32],
                           strict_above_kept=len(strict), strict_order_matches=(first[:len(strict)] == want_strict[:len(strict)]))
                rows.append(row)
                print(f"tie probe {json.dumps(row)}", flush=True)
    if ns.out:
        Path(ns.out).write_text(json.dumps(dict(mode="qsa-ties", rows=rows), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
