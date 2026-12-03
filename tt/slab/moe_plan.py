"""The slab MoE (P1 RP1; docs/tt/prefill-rp1-slab-moe.md): the routed experts of one chip for every row of a prefill slab, each expert's
weights read once. Device-free here: the oracle, a CPU mirror of the kernel's work units, and the per-layer schedule that splits hot
experts by columns and balances the cores.

What the kernel computes per layer and chip c (the demo's routed partial: CPU oracle tt/moe.py:339-364, device `_routed_partial`,
ttnn/moe.py:986-1022):

    partial[t] = sum over k with owner(e_tk) == c of  s_tk * D_e (silu(G_e x_t) * U_e x_t),   e = indices[t, k], s = scores[t, k]

G_e / U_e are the first / last 640 rows of the expert's gate_up [1280, 2560] (tt/moe.py:30-41), D_e is its down [2560, 640], the owner of
expert e is e // 128 (ttnn/moe.py:57, 263-267). The cross-chip sum and the shared expert stay the demo's (moe.py:1880-1925).

The kernel's work, in three phases with a barrier between them:
- **A, gate/up.** A unit is (expert, a run of the 8 intermediate column groups). The groups are the demo packer's per-ring-core slices,
  [3, 2, 3, 2, 3, 2, 3, 2] tiles of 32 (docs/tt/resident-r3-moe.md §1.2-1.3). A unit reads its gate and up columns once and runs every
  token of the expert through them. It writes `a = s * silu(g) * u` (the score folded into the activation, as the resident decode does,
  tt/resident/fn_moe.py routed) to an [expert, token, 640] scratch.
- **B, down.** A unit is (expert, a run of the 8 output column groups of 10 tiles; group r is the W2 run of ring position r, one
  contiguous 115,200 B piece per bank, resident-r3-moe.md §0). It reads the expert's whole `a` and its W2 columns once and writes
  `y = a D^T` for its columns to a per (token, slot) contribution buffer.
- **C, combine.** Each token sums its local slots' contributions into the chip's partial [R, 2560], in TILE.

A hot expert is split over cores by column runs first, so its weights are still read once. Only an expert too hot for 8 column runs
(over about 300 rows at a 400 us target) is also split by row blocks; each extra row block re-reads that run's weights (a few MB per
layer against 354 MB).
"""
from __future__ import annotations

import dataclasses
import math
from typing import Sequence

HIDDEN, INTER, TOP_K, EXPERTS, EXPERTS_PER_CHIP, CHIPS, TILE = 2560, 640, 10, 512, 128, 4, 32
GATE_UP_GROUPS = (3, 2, 3, 2, 3, 2, 3, 2)          # intermediate tiles per column group (sum 20 = 640 / 32): the packer's ring-core slices
DOWN_GROUP_TILES = 10                              # output tiles per down group (8 x 10 = 80 = 2560 / 32)
BF4_TILE, BF16_TILE, FP32_TILE = 576, 2048, 4096
W01_BYTES_PER_EXPERT = 8 * 230_400                 # 1,843,200 B: 3,200 bf4 tiles
W2_BYTES_PER_EXPERT = 8 * 115_200                  # 921,600 B: 1,600 bf4 tiles


# ---- routing -> per-expert token lists --------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class ExpertRows:
    expert: int                       # local index 0..127
    tokens: list[int]                 # slab rows routed to it, ascending
    slots: list[int]                  # the k of each row's top-10 that picked it
    scores: list[float]


def local_rows(indices, scores, chip: int) -> list[ExpertRows]:
    """The chip's experts with their rows (a counting sort by expert, rows ascending): what phase A's dispatch builds on the device."""
    base = chip * EXPERTS_PER_CHIP
    out = [ExpertRows(e, [], [], []) for e in range(EXPERTS_PER_CHIP)]
    for t, (row_e, row_s) in enumerate(zip(indices, scores)):
        for k, (e, s) in enumerate(zip(row_e, row_s)):
            e = int(e)
            if base <= e < base + EXPERTS_PER_CHIP:
                r = out[e - base]
                r.tokens.append(t)
                r.slots.append(k)
                r.scores.append(float(s))
    return out


# ---- the oracle -----------------------------------------------------------------------------------------------------------------------------
def oracle_partial(x, indices, scores, experts, chip: int):
    """The demo oracle's routed partial for one chip (tt/moe.py:339-364), in float32. `experts[e]` = (gate_up [1280, 2560], down [2560, 640])
    for the chip's local expert e."""
    import torch
    import torch.nn.functional as F
    out = torch.zeros(x.shape[0], HIDDEN, dtype=torch.float32)
    for r in local_rows(indices.tolist(), scores.tolist(), chip):
        if not r.tokens:
            continue
        gate_up, down = experts[r.expert]
        cur = x[r.tokens].float()
        g, u = F.linear(cur, gate_up.float()).chunk(2, dim=-1)
        y = F.linear(F.silu(g) * u, down.float()) * torch.tensor(r.scores).unsqueeze(-1)
        out.index_add_(0, torch.tensor(r.tokens), y)
    return out


# ---- work units and the schedule --------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Unit:
    phase: str                        # "A" (gate/up) or "B" (down)
    expert: int
    groups: tuple[int, ...]           # column groups, consecutive
    rows: int                         # the unit's tokens: the expert's rows [row0, row0 + rows)
    row0: int = 0

    def cols(self) -> int:
        """output columns of the unit: A (gate and up) 2 x its intermediate tiles x 32; B its output tiles x 32"""
        if self.phase == "A":
            return 2 * TILE * sum(GATE_UP_GROUPS[g] for g in self.groups)
        return TILE * DOWN_GROUP_TILES * len(self.groups)

    def k(self) -> int:
        return HIDDEN if self.phase == "A" else INTER

    def flops(self) -> float:
        return 2.0 * self.rows * self.k() * self.cols()

    def weight_bytes(self) -> int:
        return (self.k() // TILE) * (self.cols() // TILE) * BF4_TILE


@dataclasses.dataclass(frozen=True)
class CostModel:
    """Per-core and per-chip rates. The defaults are assumptions to be replaced by RP1's device numbers: about 2.1 TFLOPS per core for
    large blocks (the owner's 250-290 TFLOPS over 13 x 10 cores, pp_prefill.py:97-98) at 4 or more row tiles, less with fewer rows (each
    weight tile is reused rows/32 times); about 384 GB/s of DRAM per chip (the resident's measured 48 GB/s per bank x 8,
    resident-r3-moe.md status); about 30 GB/s per core."""

    core_tflops: float = 2.1
    full_rate_row_tiles: int = 4
    chip_gbps: float = 384.0
    core_gbps: float = 30.0
    unit_overhead_us: float = 3.0

    def unit_us(self, u: Unit) -> float:
        row_tiles = max(1, math.ceil(u.rows / TILE))
        rate = self.core_tflops * min(1.0, row_tiles / self.full_rate_row_tiles)
        compute = u.flops() / (rate * 1e12) * 1e6
        read = u.weight_bytes() / (self.core_gbps * 1e9) * 1e6
        return max(compute, read) + self.unit_overhead_us


def split_units(rows: Sequence[ExpertRows], phase: str, model: CostModel, target_us: float) -> list[Unit]:
    """Each expert with tokens becomes 1, 2, 4 or 8 units of consecutive column groups, the fewest that keep a unit under `target_us`.
    An expert still over it at 8 runs is also cut into row blocks (multiples of 32 rows) until the units fit."""
    out = []
    for r in rows:
        n = len(r.tokens)
        if not n:
            continue
        for parts in (1, 2, 4, 8):
            size = 8 // parts
            units = [Unit(phase, r.expert, tuple(range(i, i + size)), n) for i in range(0, 8, size)]
            if max(model.unit_us(u) for u in units) <= target_us:
                break
        else:
            blocks = 2
            while True:
                step = TILE * math.ceil(n / blocks / TILE)
                units = [Unit(phase, r.expert, (g,), min(step, n - r0), r0) for g in range(8) for r0 in range(0, n, step)]
                if max(model.unit_us(u) for u in units) <= target_us or step == TILE:
                    break
                blocks *= 2
        out.extend(units)
    return out


def assign(units: Sequence[Unit], cores: int, model: CostModel) -> list[list[Unit]]:
    """Longest processing time first: units by cost, each to the least-loaded core (ties to the lower core). Deterministic, so the device
    computes the same list the host mirror does."""
    loads = [0.0] * cores
    plan: list[list[Unit]] = [[] for _ in range(cores)]
    for u in sorted(units, key=lambda u: (-model.unit_us(u), u.expert, u.groups, u.row0)):
        c = min(range(cores), key=lambda i: (loads[i], i))
        plan[c].append(u)
        loads[c] += model.unit_us(u)
    return plan


@dataclasses.dataclass
class PhaseEstimate:
    units: int
    max_core_us: float
    mean_core_us: float
    weight_mb: float
    dram_floor_us: float

    @property
    def us(self) -> float:
        return max(self.max_core_us, self.dram_floor_us)


def phase_estimate(plan: list[list[Unit]], model: CostModel, extra_bytes: float = 0.0) -> PhaseEstimate:
    loads = [sum(model.unit_us(u) for u in core) for core in plan]
    weight = sum(u.weight_bytes() for core in plan for u in core)
    return PhaseEstimate(sum(len(c) for c in plan), max(loads), sum(loads) / len(loads), weight / 1e6, (weight + extra_bytes) / (model.chip_gbps * 1e9) * 1e6)


def layer_estimate(rows: Sequence[ExpertRows], slab_rows: int, cores: int = 120, model: CostModel | None = None,
                   target_us: float = 400.0, x_multicast: bool = True) -> dict:
    """One layer's slab MoE on one chip: phases A and B scheduled; C (combine) and the scratch traffic as DRAM time.
    `x_multicast`: the units of one expert row block share its x rows (one core reads them from DRAM and multicasts them to the others
    over the NOC); without it every column-group unit reads the rows itself (8 reads of a hot expert's rows)."""
    model = model or CostModel()
    pairs = sum(len(r.tokens) for r in rows)
    a_units = split_units(rows, "A", model, target_us)
    b_units = split_units(rows, "B", model, target_us)
    # A writes a [pairs, 640] bf16 and reads x for every unit's rows; B reads a once per unit and writes [pairs, 2560] bf16 contributions;
    # C reads them back and writes the [R, 2560] partial
    x_reads = (sum(u.rows for u in a_units if u.groups[0] == 0) if x_multicast else sum(u.rows for u in a_units)) * HIDDEN * 2
    a_bytes = pairs * INTER * 2
    b_reads = sum(u.rows for u in b_units) * INTER * 2
    contrib = pairs * HIDDEN * 2
    pa = phase_estimate(assign(a_units, cores, model), model, x_reads + a_bytes)
    pb = phase_estimate(assign(b_units, cores, model), model, b_reads + contrib)
    c_us = (contrib + slab_rows * HIDDEN * 2) / (model.chip_gbps * 1e9) * 1e6
    return {"pairs": pairs, "A": dataclasses.asdict(pa) | {"us": pa.us}, "B": dataclasses.asdict(pb) | {"us": pb.us},
            "C_us": round(c_us, 1), "layer_us": round(pa.us + pb.us + c_us, 1)}


# ---- the kernel's arithmetic, unit by unit (CPU mirror) ------------------------------------------------------------------------------------
def group_cols(phase: str, groups: Sequence[int]) -> list[int]:
    """The weight columns (A: intermediate columns, used for both gate and up; B: output columns) of a run of groups."""
    if phase == "A":
        starts = [sum(GATE_UP_GROUPS[:g]) for g in range(8)]
        return [c for g in groups for c in range(starts[g] * TILE, (starts[g] + GATE_UP_GROUPS[g]) * TILE)]
    return [c for g in groups for c in range(g * DOWN_GROUP_TILES * TILE, (g + 1) * DOWN_GROUP_TILES * TILE)]


def mirror_partial(x, indices, scores, experts, chip: int, cores: int = 120, model: CostModel | None = None, bf16_scratch: bool = False):
    """The chip's partial computed the kernel's way: phase A units fill the `a` scratch column runs, phase B units fill the contribution
    buffer per (token, slot), phase C sums each token's slots in slot order. Every (token, expert) pair and every weight column is touched
    by exactly one unit; `bf16_scratch` rounds the two scratch buffers as the device stores them."""
    import torch
    import torch.nn.functional as F
    model = model or CostModel()
    rows = local_rows(indices.tolist(), scores.tolist(), chip)
    by_expert = {r.expert: r for r in rows}
    a = {r.expert: torch.zeros(len(r.tokens), INTER) for r in rows if r.tokens}
    contrib = torch.zeros(x.shape[0], TOP_K, HIDDEN)
    used = torch.zeros(x.shape[0], TOP_K, dtype=torch.bool)
    rnd = (lambda t: t.bfloat16().float()) if bf16_scratch else (lambda t: t)       # noqa: E731
    for core in assign(split_units(rows, "A", model, 400.0), cores, model):
        for u in core:
            r = by_expert[u.expert]
            sel = slice(u.row0, u.row0 + u.rows)
            gate_up = experts[u.expert][0].float()
            cols = torch.tensor(group_cols("A", u.groups))
            cur = x[r.tokens[sel]].float()
            g = F.linear(cur, gate_up[cols])
            up = F.linear(cur, gate_up[INTER + cols])
            block = a[u.expert][sel]                              # a view: the assignment lands in the scratch
            block[:, cols] = rnd(F.silu(g) * up * torch.tensor(r.scores[sel]).unsqueeze(-1))
    for core in assign(split_units(rows, "B", model, 400.0), cores, model):
        for u in core:
            r = by_expert[u.expert]
            sel = slice(u.row0, u.row0 + u.rows)
            down = experts[u.expert][1].float()
            cols = torch.tensor(group_cols("B", u.groups))
            y = rnd(F.linear(a[u.expert][sel], down[cols]))
            for i, (t, k) in enumerate(zip(r.tokens[sel], r.slots[sel])):
                contrib[t, k, cols] = y[i]
                used[t, k] = True
    out = torch.zeros(x.shape[0], HIDDEN)
    for k in range(TOP_K):                        # phase C: the token's local slots in slot order
        out += torch.where(used[:, k, None], contrib[:, k], torch.zeros(()))
    return out


# ---- evaluation on a real routing trace ---------------------------------------------------------------------------------------------------
def evaluate(routing_path: str, window: int = 2048, cores: int = 120, model: CostModel | None = None, target_us: float = 400.0,
             x_multicast: bool = True) -> dict:
    """The layer estimate of every (item, layer, window, chip) of a Ref A' routing trace (tt/ref/ref_a.py --routing), summarised."""
    import statistics
    import torch
    d = torch.load(routing_path, weights_only=False)
    rows_out = []
    for name, ind_layers, sc_layers in zip(d["items"], d["indices"], d["scores"]):
        tokens = ind_layers[0].shape[0]
        for layer, (ind, sc) in enumerate(zip(ind_layers, sc_layers)):
            for start in range(0, tokens - window + 1, window):
                i, s = ind[start:start + window].tolist(), sc[start:start + window].float().tolist()
                per_chip = [layer_estimate(local_rows(i, s, c), window, cores, model, target_us, x_multicast) for c in range(CHIPS)]
                worst = max(per_chip, key=lambda e: e["layer_us"])
                rows_out.append({"item": name, "layer": layer, "start": start, "layer_us": worst["layer_us"], "A_us": worst["A"]["us"],
                                 "B_us": worst["B"]["us"], "A_max_core_us": worst["A"]["max_core_us"], "A_floor_us": worst["A"]["dram_floor_us"],
                                 "pairs": worst["pairs"], "chips_us": [e["layer_us"] for e in per_chip]})
    q = lambda v, p: sorted(v)[min(len(v) - 1, int(round(p * (len(v) - 1))))]          # noqa: E731
    lu = [r["layer_us"] for r in rows_out]
    return {"window": window, "cores": cores, "target_us": target_us, "x_multicast": x_multicast, "model": dataclasses.asdict(model or CostModel()),
            "layers": len(rows_out),
            "layer_us": {"median": q(lu, 0.5), "p90": q(lu, 0.9), "max": max(lu), "mean": round(statistics.mean(lu), 1)},
            "slab_ms_48_layers_mean": round(statistics.mean(lu) * 48 / 1000, 1),
            "A_bound_by_cores_share": round(sum(r["A_max_core_us"] > r["A_floor_us"] for r in rows_out) / len(rows_out), 3),
            "rows": rows_out}


def main(argv=None) -> int:
    import argparse
    import json
    ap = argparse.ArgumentParser(description="the slab MoE's schedule and time estimate on a Ref A' routing trace")
    ap.add_argument("--routing", required=True)
    ap.add_argument("--out")
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--cores", default="120,130")
    ap.add_argument("--target-us", type=float, default=400.0)
    ap.add_argument("--no-x-multicast", action="store_true")
    ns = ap.parse_args(argv)
    res = {c: evaluate(ns.routing, ns.window, int(c), target_us=ns.target_us, x_multicast=not ns.no_x_multicast) for c in ns.cores.split(",")}
    summary = {c: {k: v for k, v in r.items() if k != "rows"} for c, r in res.items()}
    print(json.dumps(summary, indent=1))
    if ns.out:
        Path_ = __import__("pathlib").Path
        Path_(ns.out).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
