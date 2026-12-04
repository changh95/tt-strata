"""The slab MoE's device work lists (P1 RP1, docs/tt/prefill-rp1-slab-moe.md §3 and §7): what the three kernels of tt/slab/kernels/ run, per
core, for one layer and one chip, and a CPU mirror of their arithmetic. Device-free.

Gathered rows. The chip's (token, expert) pairs are laid out expert by expert (local expert ascending, tokens ascending within an expert),
each expert padded to whole 32-row tiles: gathered row p = 32 g + r of row tile g. Tables (uint32):
- rows table [G, 64]: row tile g's 32 token ids (PAD for padding rows) and their scores (the routing's bf16 bits);
- token table [R / 32, 512]: per token 16 words, word 0 its local slot count, words 1.. the gathered rows of its local slots in slot order.

Phases (one program each, every core of the grid; a core's units are one 2 KB page of a list tensor: word 0 the unit count, then units):
- **A, gate/up** unit (expert, g0, mt, role_lo, role_hi): the expert's row tiles [g0, g0 + mt), mt <= MT_A, and the ring roles
  [role_lo, role_hi). The reader gathers the rows from the ROW_MAJOR x (zero rows for padding) and the roles' gate/up strips; the compute
  tilizes x once, then per role and row tile a = s * silu(G x) * (U x) for the role's 2 or 3 intermediate tiles; the writer stores the a
  tiles in the TILE scratch [G * 32, 640] at (g, c).
- **B, down** unit (expert, g0, mt, role_lo, role_hi), mt <= MT_B: the a tiles [g0, g0 + mt) x 20 and the roles' down strips; y = a D^T for
  the role's 10 output tiles, untilized; the writer stores each real row's 320 values in the ROW_MAJOR contribution buffer [G * 32, 2560]
  at (p, 320 role).
- **C, combine** unit (row tile, chunk, planes): the 32 tokens' contributions for 512 columns (16 tiles) summed over their local slots in
  slot order (planes = the largest count in the row tile, at least 1: missing slots are zero rows), tilized into the partial
  [R, 2560] TILE.

Units are scheduled by a cost model (an assumption until RP1's device numbers) with longest-first assignment; the assignment is
deterministic so a device dispatch can rebuild the same lists.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Sequence

from . import bf4_layout as L
from .moe_plan import EXPERTS_PER_CHIP, HIDDEN, INTER, TILE, TOP_K, ExpertRows, local_rows

PAD = 0xFFFFFFFF
MT_A = 3                       # row tiles of x resident per gate/up unit (L1: 3 x 80 bf16 tiles)
MT_B = 8                       # row tiles of a resident per down unit (8 x 20 bf16 tiles)
C_TILES = 16                   # output tiles per combine unit (512 columns)
C_CHUNKS = (HIDDEN // TILE) // C_TILES          # 5
LIST_WORDS = 512               # one 2 KB list page per core
ROWS_WORDS = 64                # rows-table page: 32 tokens + 32 scores
TOK_WORDS = 16                 # token-table words per token
X_ROW_BYTES = HIDDEN * 2
A_TILE_BYTES = 2048
UNIT_WORDS = {"A": 5, "B": 5, "C": 3}
# LoFi (and HiFi2) feed the FPU's SrcB operand (in0: x in phase A, a in phase B) with its hidden bit and 6 mantissa bits, truncated toward
# zero (tt-metal tech_reports/matrix_engine/matrix_engine.md:64-71); the bf4 weights in SrcA are exact. For log-uniform mantissas the
# dropped bit costs 2^-8 / (2 ln 2) = 0.282% of the operand on average. A contribution meets three such products (G x through silu, U x,
# the down projection), so phase A multiplies the score by SCORE_COMP: the systematic part of the error goes, the random part stays
# (docs/tt/prefill-rp1-slab-moe.md §11; the CPU model reproduces the first device run's errors to 3%).
LOFI_TRUNC_MEAN = 2.0 ** -8 / (2.0 * math.log(2.0))
SCORE_COMP = (1.0 - LOFI_TRUNC_MEAN) ** -3
TRUNCATING_FIDELITIES = ("LoFi", "HiFi2")      # HiFi3 and HiFi4 add the pass over SrcB's low bits: exact bf16 x bf4 products


@dataclasses.dataclass(frozen=True)
class Rates:
    """The scheduler's cost model: a unit costs its matmul time or its reads at one core's DRAM rate, whichever is longer; a phase
    costs at least all its bytes at the chip's DRAM rate (the floor). Assumptions until RP1's device numbers replace them: about
    400 GB/s per chip, 25 GB/s per core, 1.5 TFLOPS per core for bf16 x bf4 at LoFi."""

    chip_gbps: float = 400.0
    core_gbps: float = 25.0
    core_tflops: float = 1.5
    unit_us: float = 2.0
    a_tflops: float | None = None      # phase A's and B's own compute rates, when measured (slab_check's calibrated schedule)
    b_tflops: float | None = None

    def us(self, nbytes: float, flops: float, cores: int = 0, tflops: float | None = None) -> float:
        return max(nbytes / (self.core_gbps * 1e9) * 1e6, flops / ((tflops or self.core_tflops) * 1e12) * 1e6) + self.unit_us

    def floor_us(self, nbytes: float) -> float:
        return nbytes / (self.chip_gbps * 1e9) * 1e6


@dataclasses.dataclass(frozen=True)
class GateUpUnit:
    expert: int
    g0: int
    mt: int
    role_lo: int
    role_hi: int

    def words(self) -> list[int]:
        return [self.expert, self.g0, self.mt, self.role_lo, self.role_hi]

    def nbytes(self) -> int:
        roles = range(self.role_lo, self.role_hi)
        cols = sum(L.ROLE_TILES[r] for r in roles)
        return sum(L.W01_STRIP_BLOCKS[r] for r in roles) * L.BLOCK_BYTES + self.mt * TILE * X_ROW_BYTES + self.mt * cols * A_TILE_BYTES

    def cost(self, rates: Rates, cores: int) -> float:
        flops = 2.0 * self.mt * TILE * HIDDEN * 2 * TILE * sum(L.ROLE_TILES[r] for r in range(self.role_lo, self.role_hi))
        return rates.us(self.nbytes(), flops, cores, rates.a_tflops)


@dataclasses.dataclass(frozen=True)
class DownUnit:
    expert: int
    g0: int
    mt: int
    role_lo: int
    role_hi: int

    def words(self) -> list[int]:
        return [self.expert, self.g0, self.mt, self.role_lo, self.role_hi]

    def nbytes(self) -> int:
        n = self.role_hi - self.role_lo
        return n * L.W2_BANK_BYTES + self.mt * (INTER // TILE) * A_TILE_BYTES + n * self.mt * TILE * L.W2_ROLE_TILES * TILE * 2

    def cost(self, rates: Rates, cores: int) -> float:
        flops = 2.0 * self.mt * TILE * INTER * L.W2_ROLE_TILES * TILE * (self.role_hi - self.role_lo)
        return rates.us(self.nbytes(), flops, cores, rates.b_tflops)


@dataclasses.dataclass(frozen=True)
class CombineUnit:
    rt: int
    chunk: int
    planes: int

    def words(self) -> list[int]:
        return [self.rt, self.chunk, self.planes]

    def nbytes(self) -> int:
        return (self.planes + 1) * TILE * C_TILES * TILE * 2

    def cost(self, rates: Rates, cores: int) -> float:
        return rates.us(self.nbytes(), 0.0, cores)


@dataclasses.dataclass
class ChipPlan:
    chip: int
    rows: int                                  # R, the slab's rows
    experts: list[ExpertRows]                  # the chip's 128 local experts with their rows (local_rows)
    first_tile: dict[int, int]                 # expert -> its first gathered row tile
    tiles: int                                 # gathered row tiles
    row_token: list[int]                       # [tiles * 32] token id or PAD
    row_score_bits: list[int]                  # [tiles * 32] bf16 bits of the score (0 for padding)
    tok_rows: list[list[int]]                  # [R] gathered rows of the token's local slots, in slot order
    a: list[list[GateUpUnit]]                  # per core
    b: list[list[DownUnit]]
    c: list[list[CombineUnit]]


def _bf16_bits(v: float) -> int:
    import struct
    b = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF


def _splits(n: int, parts: int) -> list[int]:
    return [n // parts + (1 if i < n % parts else 0) for i in range(parts)]


def _role_runs(parts: int) -> list[tuple[int, int]]:
    size = L.RING // parts
    return [(i, i + size) for i in range(0, L.RING, size)]


def _split_roles(make, target: float, rates: Rates, cores: int) -> list:
    """The fewest role runs (1, 2, 4 or 8) that keep every unit under `target`."""
    for parts in (1, 2, 4, 8):
        units = [make(lo, hi) for lo, hi in _role_runs(parts)]
        if max(u.cost(rates, cores) for u in units) <= target:
            return units
    return units


def assign(units: Sequence, cores: int, rates: Rates) -> list[list]:
    """Longest processing time first, ties to the lower core; within a core the units keep their assignment order."""
    loads = [0.0] * cores
    plan: list[list] = [[] for _ in range(cores)]
    for u in sorted(units, key=lambda u: (-u.cost(rates, cores), u.words())):
        c = min(range(cores), key=lambda i: (loads[i], i))
        plan[c].append(u)
        loads[c] += u.cost(rates, cores)
    return plan


def build(indices, scores, chip: int, cores: int, rates: Rates | None = None, mt_a: int = MT_A, mt_b: int = MT_B) -> ChipPlan:
    """One chip's tables and per-core units for a slab's routing (indices [R, 10] global expert ids, scores [R, 10] floats, the
    demo's bf16 values)."""
    rates = rates or Rates()
    ind = [[int(e) for e in row] for row in indices]
    sc = [[float(s) for s in row] for row in scores]
    R = len(ind)
    if R % TILE:
        raise ValueError(f"the slab's rows ({R}) must be whole tiles")
    experts = local_rows(ind, sc, chip)
    first_tile, row_token, row_bits = {}, [], []
    where: dict[tuple[int, int], int] = {}
    g = 0
    for r in experts:
        if not r.tokens:
            continue
        first_tile[r.expert] = g
        mt = math.ceil(len(r.tokens) / TILE)
        for i, (t, s) in enumerate(zip(r.tokens, r.scores)):
            where[(t, r.expert)] = g * TILE + i
            row_token.append(t)
            row_bits.append(_bf16_bits(s))
        row_token += [PAD] * (mt * TILE - len(r.tokens))
        row_bits += [0] * (mt * TILE - len(r.tokens))
        g += mt
    base = chip * EXPERTS_PER_CHIP
    tok_rows = [[where[(t, e - base)] for e in row if base <= e < base + EXPERTS_PER_CHIP] for t, row in enumerate(ind)]

    def per_expert(mt_max, make_unit):
        units = []
        for r in experts:
            if not r.tokens:
                continue
            mt_e = math.ceil(len(r.tokens) / TILE)
            g0 = first_tile[r.expert]
            for size in _splits(mt_e, math.ceil(mt_e / mt_max)):
                units.append((r.expert, g0, size))
                g0 += size
        whole = [make_unit(e, g0, mt, 0, L.RING) for e, g0, mt in units]
        # split a unit by roles only while it is longer than a core's fair share of the phase (or the phase's DRAM floor)
        target = max(sum(u.cost(rates, cores) for u in whole) / cores, rates.floor_us(sum(u.nbytes() for u in whole))) if whole else 0.0
        out = []
        for e, g0, mt in units:
            out += _split_roles(lambda lo, hi: make_unit(e, g0, mt, lo, hi), target, rates, cores)
        return assign(out, cores, rates)

    a = per_expert(mt_a, GateUpUnit)
    b = per_expert(mt_b, DownUnit)
    c_units = []
    for rt in range(R // TILE):
        planes = max(1, max(len(tok_rows[t]) for t in range(rt * TILE, rt * TILE + TILE)))
        c_units += [CombineUnit(rt, ch, planes) for ch in range(C_CHUNKS)]
    c = assign(c_units, cores, rates)
    return ChipPlan(chip, R, experts, first_tile, g, row_token, row_bits, tok_rows, a, b, c)


# ---- the device images ----------------------------------------------------------------------------------------------------------------------
def list_image(per_core: list[list], cores_padded: int):
    """[cores_padded, LIST_WORDS] uint32 (as int64): word 0 the unit count, then each unit's words."""
    import torch
    out = torch.zeros(cores_padded, LIST_WORDS, dtype=torch.int64)
    for i, units in enumerate(per_core):
        words = [len(units)] + [w for u in units for w in u.words()]
        if len(words) > LIST_WORDS:
            raise ValueError(f"core {i} has {len(units)} units: more than a list page holds")
        out[i, : len(words)] = torch.tensor(words, dtype=torch.int64)
    return out


def rows_image(plan: ChipPlan, tiles_max: int):
    """[tiles_max, 64] uint32 (as int64): per gathered row tile its 32 tokens (PAD) and their bf16 score bits."""
    import torch
    if plan.tiles > tiles_max:
        raise ValueError(f"{plan.tiles} gathered row tiles over the allocated {tiles_max}")
    out = torch.zeros(tiles_max, ROWS_WORDS, dtype=torch.int64)
    out[:, :TILE] = PAD
    if plan.tiles:
        out[: plan.tiles, :TILE] = torch.tensor(plan.row_token, dtype=torch.int64).reshape(-1, TILE)
        out[: plan.tiles, TILE:] = torch.tensor(plan.row_score_bits, dtype=torch.int64).reshape(-1, TILE)
    return out


def tok_image(plan: ChipPlan):
    """[R / 32, 512] uint32 (as int64): per token 16 words, the local slot count then the gathered rows in slot order."""
    import torch
    out = torch.zeros(plan.rows, TOK_WORDS, dtype=torch.int64)
    for t, rows in enumerate(plan.tok_rows):
        out[t, 0] = len(rows)
        if rows:
            out[t, 1: 1 + len(rows)] = torch.tensor(rows, dtype=torch.int64)
    return out.reshape(plan.rows // TILE, TILE * TOK_WORDS)


def tiles_bound(rows: int) -> int:
    """Gathered row tiles a slab of `rows` can need on one chip: every pair local, every used expert one padded tile more."""
    return math.ceil(rows * TOP_K / TILE) + EXPERTS_PER_CHIP


# ---- the CPU mirror of the three kernels ------------------------------------------------------------------------------------------------
def check_cover(plan: ChipPlan) -> None:
    """Every (expert row tile, role) once in A and in B; every (row tile, chunk) once in C."""
    want = {(g, r) for e, g0 in plan.first_tile.items() for g in range(g0, g0 + math.ceil(len(plan.experts[e].tokens) / TILE))
            for r in range(L.RING)}
    for name, per_core in (("A", plan.a), ("B", plan.b)):
        got = [(u.g0 + i, r) for units in per_core for u in units for i in range(u.mt) for r in range(u.role_lo, u.role_hi)]
        if len(got) != len(set(got)) or set(got) != want:
            raise AssertionError(f"phase {name} units do not cover every row tile and role exactly once")
    got = [(u.rt, u.chunk) for units in plan.c for u in units]
    if sorted(got) != [(rt, ch) for rt in range(plan.rows // TILE) for ch in range(C_CHUNKS)]:
        raise AssertionError("phase C units do not cover every row tile and chunk exactly once")


def srcb_lofi(t):
    """A SrcB operand as LoFi and HiFi2 multiply it: the hidden bit and the 6 top mantissa bits, truncated toward zero (the fp32 pattern's
    low 17 bits cleared)."""
    import torch
    return (t.float().contiguous().view(torch.int32) & -(1 << 17)).view(torch.float32)


def mirror(plan: ChipPlan, x, experts: dict, round_bf16: bool = True, srcb_trunc: bool = False, score_scale: float = 1.0) -> dict:
    """The chip's partial computed unit by unit as the kernels do: a (bf16 scratch), the contributions (bf16), the combine (fp32 sum in
    slot order, bf16 out). `experts[e]` = (gate_up [1280, 2560], down [2560, 640]) of local expert e. Exact fp32 products, or with
    `srcb_trunc` the products of LoFi / HiFi2 (srcb_lofi on x and on a: the device's arithmetic); `score_scale` the kernels' score
    compensation (SCORE_COMP, or 1.0 when off). The packer's fp32 -> bf16 rounds to nearest (the first device run: a model with
    truncation instead is 30% off its errors)."""
    import torch
    import torch.nn.functional as F
    rnd = (lambda t: t.bfloat16().float()) if round_bf16 else (lambda t: t)    # noqa: E731
    sb = srcb_lofi if srcb_trunc else (lambda t: t)                            # noqa: E731
    P = plan.tiles * TILE
    tok = torch.tensor(plan.row_token, dtype=torch.int64)
    real = tok != PAD
    score = torch.tensor([_bits_to_float(b) for b in plan.row_score_bits]) * torch.tensor(score_scale, dtype=torch.float32)
    xg = torch.zeros(P, HIDDEN)
    xg[real] = rnd(x.float())[tok[real]]
    xg = sb(xg)
    a = torch.zeros(P, INTER)
    for units in plan.a:
        for u in units:
            rows = slice(u.g0 * TILE, (u.g0 + u.mt) * TILE)
            gate_up = experts[u.expert][0].float()
            for role in range(u.role_lo, u.role_hi):
                cols = torch.arange(L.ROLE_COL0[role] * TILE, (L.ROLE_COL0[role] + L.ROLE_TILES[role]) * TILE)
                gx = F.linear(xg[rows], gate_up[cols])
                ux = F.linear(xg[rows], gate_up[INTER + cols])
                a[rows, cols[0]: cols[-1] + 1] = rnd(F.silu(gx) * ux * score[rows, None])
    contrib = torch.zeros(P, HIDDEN)
    a_in = sb(a)
    for units in plan.b:
        for u in units:
            rows = slice(u.g0 * TILE, (u.g0 + u.mt) * TILE)
            down = experts[u.expert][1].float()
            for role in range(u.role_lo, u.role_hi):
                cols = slice(role * L.W2_ROLE_TILES * TILE, (role + 1) * L.W2_ROLE_TILES * TILE)
                y = rnd(F.linear(a_in[rows], down[cols]))
                contrib[rows, cols] = torch.where(real[rows, None], y, torch.zeros(()))
    out = torch.zeros(plan.rows, HIDDEN)
    for t, rows in enumerate(plan.tok_rows):
        acc = torch.zeros(HIDDEN)
        for p in rows:
            acc = acc + contrib[p]
        out[t] = acc
    return {"a": a, "contrib": contrib, "partial": rnd(out), "real": real}


def _bits_to_float(b: int) -> float:
    import struct
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


TILE_MATMUL_FLOPS = 2 * TILE ** 3


def tile_matmuls(plan: ChipPlan) -> dict:
    """Per phase A and B, the busiest core's and the mean core's 32 x 32 x 32 tile products (A: 2 x 80 per row tile and intermediate
    tile; B: 20 x 10 per row tile and role)."""
    a = [sum(u.mt * sum(L.ROLE_TILES[r] for r in range(u.role_lo, u.role_hi)) * 2 * (HIDDEN // TILE) for u in units) for units in plan.a]
    b = [sum(u.mt * (u.role_hi - u.role_lo) * (INTER // TILE) * L.W2_ROLE_TILES for u in units) for units in plan.b]
    return {"A": {"max": max(a), "mean": round(sum(a) / len(a))}, "B": {"max": max(b), "mean": round(sum(b) / len(b))}}


def calibrated(rates: Rates, plans: Sequence[ChipPlan], compute_ms: dict) -> Rates:
    """The rates with phase A's and B's compute rates measured: `compute_ms` = the phases' time without DRAM reads (slab_check's
    noreads probe), set by the busiest core of the busiest chip; each phase's rate = that core's tile products over the time."""
    out = {}
    for ph, key in (("A", "a_tflops"), ("B", "b_tflops")):
        busiest = max(tile_matmuls(p)[ph]["max"] for p in plans)
        out[key] = round(busiest * TILE_MATMUL_FLOPS / (compute_ms[ph] * 1e-3) / 1e12, 3)
    return dataclasses.replace(rates, **out)


def summary(plan: ChipPlan, cores: int, rates: Rates | None = None) -> dict:
    """Units, the busiest core's modelled time and the phase's bytes (for slab_check's report next to the measured times)."""
    rates = rates or Rates()
    out = {"pairs": sum(len(r) for r in plan.tok_rows), "row_tiles": plan.tiles, "tile_matmuls": tile_matmuls(plan)}
    total = rates.floor_us(2 * plan.rows * X_ROW_BYTES)          # the untilize of x (read and write)
    out["X"] = {"mb": round(2 * plan.rows * X_ROW_BYTES / 1e6, 1), "estimate_us": round(total, 1)}
    for name, per_core in (("A", plan.a), ("B", plan.b), ("C", plan.c)):
        loads = [sum(u.cost(rates, cores) for u in units) for units in per_core]
        nbytes = sum(u.nbytes() for units in per_core for u in units)
        if name == "C":                                          # zero planes come from L1: the reads are the real contributions
            nbytes = (out["pairs"] + plan.rows) * HIDDEN * 2
        est = max(max(loads), rates.floor_us(nbytes))
        total += est
        out[name] = {"units": sum(len(u) for u in per_core), "max_units_per_core": max(len(u) for u in per_core),
                     "busiest_core_us": round(max(loads), 1), "mean_core_us": round(sum(loads) / len(loads), 1),
                     "mb": round(nbytes / 1e6, 1), "dram_floor_us": round(rates.floor_us(nbytes), 1), "estimate_us": round(est, 1)}
    out["estimate_us"] = round(total, 1)
    return out
