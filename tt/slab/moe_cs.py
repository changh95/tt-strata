"""The slab MoE on the column-split expert layout (docs/tt/prefill-rp1-slab-moe.md §20; the layout: docs/tt/moe-balance-plan.md §3).
Device-free: the work lists of phases A', B' and C, a CPU mirror of the kernels' arithmetic and the byte model. The layout's map is
decode2's, tt/slab/bf4_layout.py cs_* (one map, one owner): cs_w01_byte / cs_w2_byte are what the kernels read, cs_tensors makes the
column-split tensors from the demo's packed ones.

The layout. Chip c holds intermediate tiles I_c = [5c, 5c + 5) of every expert e (0..511). It is stored as the demo stores today's
packed experts (decode2's converter, item a of docs/tt/moe-balance-plan.md): two tensors per layer and chip with the demo's shapes,
W01 (8, 1, 128, 10, 320, 128) and W2 (8, 1, 128, 5, 320, 128), HEIGHT_SHARDED in DRAM over the 8 banks in ring order (the demo's
memory configs). Shard b (bank ring_order[b]) is a run of tiles in order; per expert it holds one contiguous piece of each:
- W01 at e * 57,600: 10 rows i = 0..9 (K tile k = 10 b + i), each [G c0, U c0, G c1, U c1, ..., G c4, U c4] (c_j = 5c + j): tile
  10 i + 2 j + (0 G, 1 U);
- W2 at e * 28,800: 5 rows j = 0..4 (K tile 5c + j of the down projection's intermediate side), each the output tiles 10 b .. 10 b + 9:
  tile 10 j + t.
(bf4_layout.cs_w01_slot / cs_w2_slot / cs_w01_byte / cs_w2_byte; the kernels' constants are checked against its CS_*.)
G / U are the halves of the expert's gate_up [1280, 2560] (tt/moe.py:30-41), W0 = G^T [2560, 640], W1 = U^T; D is its down [2560, 640],
W2 = D^T [640, 2560]. A tile is a bfloat4_b 32 x 32 tile (576 B).

What chip c computes per layer (all pairs are local; the four chips' partials sum to the routed output, the demo's reduce-scatter adds
them):

    partial_c[t] = sum over k of  s_tk * D_e[:, I_c] (silu(G_e[I_c] x_t) * U_e[I_c] x_t),   e = indices[t, k]

Phases (one program each; the units are moe_work's 6-word units, so the list pages and tables keep their format):
- **A' (gate/up)** unit (e, g0, mt, 0, 8, nvalid): the expert's 8 bank pieces' W01 held in L1, x streamed per row tile, two passes
  (columns 0-2 with the score, then 3-4) over K = 0..79 in order; writes a = s * silu(G x) * (U x) to the TILE scratch [G * 32, 160].
- **B' (down)** unit (e, g0, mt, role_lo, role_hi, nvalid): per role r its W2 piece (50 tiles in bank ring_order[r]), K = 5; writes each
  (row tile, role) block [32, 320] (moe_common.hpp contrib_page) whole or only its valid rows (`wr_valid`).
- **C (combine)**: moe_work's, every token has 10 local slots.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Sequence

from . import bf4_layout as L
from . import moe_work as W
from .moe_plan import HIDDEN, INTER, TILE, TOP_K, ExpertRows

EXPERTS = 512
CHIPS = 4
RING = 8
HT = HIDDEN // TILE                          # 80
CS_COLS = L.CS_COLS                          # 5 intermediate tiles per chip
W01_PIECE_TILES = L.CS_W01_TILES             # 100: 10 K rows x [G c0, U c0, ..., G c4, U c4]
W2_PIECE_TILES = L.CS_PIECE_TILES - L.CS_W01_TILES   # 50
W01_PIECE_BYTES = L.CS_W01_BYTES             # 57,600
W2_PIECE_BYTES = L.CS_W2_BYTES               # 28,800
W01_EXPERT_BYTES = RING * W01_PIECE_BYTES        # 460,800 per expert per chip
W2_EXPERT_BYTES = RING * W2_PIECE_BYTES          # 230,400
A_TILES = CS_COLS                                # a tiles per gathered row tile
A_TILE_BYTES = 2048
X_ROW_BYTES = HIDDEN * 2
ROLE_OUT_BYTES = 10 * TILE * 2                   # a role's 320 output values of one row: 640
X_SHARD_BYTES = TILE * X_ROW_BYTES               # the x shard: one row tile per core, 163,840
B_TILE_DIV = 4                                   # a B' row tile and role: 5 x 10 tile products, a quarter of B's 20 x 10


# ---- routing -> the work ------------------------------------------------------------------------------------------------------------------
def all_rows(indices, scores) -> list[ExpertRows]:
    """Every expert with its rows (a counting sort by expert, rows ascending): no owner filter, the same on every chip."""
    out = [ExpertRows(e, [], [], []) for e in range(EXPERTS)]
    for t, (row_e, row_s) in enumerate(zip(indices, scores)):
        for k, (e, s) in enumerate(zip(row_e, row_s)):
            r = out[int(e)]
            r.tokens.append(t)
            r.slots.append(k)
            r.scores.append(float(s))
    return out


@dataclasses.dataclass(frozen=True)
class GateUpUnit:
    expert: int
    g0: int
    mt: int
    nvalid: int
    x_l1: bool = True

    def words(self) -> list[int]:
        return [self.expert, self.g0, self.mt, 0, RING, self.nvalid]

    def nbytes(self) -> int:
        """DRAM bytes: the expert's W01, x unless it comes from the L1 shard, the a tiles written"""
        return W01_EXPERT_BYTES + (0 if self.x_l1 else self.mt * TILE * X_ROW_BYTES) + self.mt * A_TILES * A_TILE_BYTES

    def cost(self, rates: W.Rates) -> int:
        return max(self.nbytes() // rates.core_bpns, self.mt * CS_COLS * rates.a_tile_ns) + rates.unit_ns


@dataclasses.dataclass(frozen=True)
class DownUnit:
    expert: int
    g0: int
    mt: int
    role_lo: int
    role_hi: int
    nvalid: int
    wr_valid: bool = True

    def words(self) -> list[int]:
        return [self.expert, self.g0, self.mt, self.role_lo, self.role_hi, self.nvalid]

    def nbytes(self) -> int:
        n = self.role_hi - self.role_lo
        rows = self.nvalid if self.wr_valid else self.mt * TILE
        return n * W2_PIECE_BYTES + self.mt * A_TILES * A_TILE_BYTES + n * rows * ROLE_OUT_BYTES

    def cost(self, rates: W.Rates) -> int:
        return max(self.nbytes() // rates.core_bpns, self.mt * (self.role_hi - self.role_lo) * (rates.b_tile_ns // B_TILE_DIV)) + rates.unit_ns


@dataclasses.dataclass
class CsPlan:
    rows: int
    experts: list[ExpertRows]
    first_tile: dict[int, int]
    tiles: int
    row_token: list[int]
    row_score_bits: list[int]
    tok_rows: list[list[int]]
    a: list[list[GateUpUnit]]
    b: list[list[DownUnit]]
    c: list[list[W.CombineUnit]]
    x_l1: bool = True
    wr_valid: bool = True


def _blocks(n: int, parts: int) -> list[int]:
    mt_e = -(-n // TILE)
    return [mt_e // parts + (1 if i < mt_e % parts else 0) for i in range(parts)]


def gate_up_units(counts: Sequence[int], first_tile: Sequence[int], cores: int, rates: W.Rates, x_l1: bool, split_den: int) -> list:
    """Each used expert's row tiles in near-equal row blocks, the fewest that keep every block at or under the target: the larger of a
    core's fair share of the whole-expert units and the phase's DRAM floor, over split_den (a block re-reads its 460,800 B of W01)."""
    def make(e, g0, mt, nv):
        return GateUpUnit(e, g0, mt, nv, x_l1)
    whole = [make(e, first_tile[e], -(-n // TILE), n) for e, n in enumerate(counts) if n]
    target = max(sum(u.cost(rates) for u in whole) // cores, rates.floor_ns(sum(u.nbytes() for u in whole))) // split_den if whole else 0
    out = []
    for e, n in enumerate(counts):
        if not n:
            continue
        mt_e, parts = -(-n // TILE), 1
        while parts < mt_e and make(e, 0, -(-mt_e // parts), TILE).cost(rates) > target:
            parts += 1
        g0, row0 = first_tile[e], 0
        for size in _blocks(n, parts):
            out.append(make(e, g0, size, min(size * TILE, n - row0)))
            g0 += size
            row0 += size * TILE
    return out


def down_units(counts: Sequence[int], first_tile: Sequence[int], cores: int, rates: W.Rates, mt_b: int, wr_valid: bool,
               split_den: int) -> list:
    """Each used expert's row tiles in near-equal blocks of at most mt_b, each block split into 1, 2, 4 or 8 role runs while a unit
    costs over the target (as A')."""
    def make(e, g0, mt, lo, hi, nv):
        return DownUnit(e, g0, mt, lo, hi, nv, wr_valid)
    blocks = []
    for e, n in enumerate(counts):
        if not n:
            continue
        mt_e = -(-n // TILE)
        g0, row0 = first_tile[e], 0
        for size in _blocks(n, -(-mt_e // mt_b)):
            blocks.append((e, g0, size, min(size * TILE, n - row0)))
            g0 += size
            row0 += size * TILE
    whole = [make(e, g0, mt, 0, RING, nv) for e, g0, mt, nv in blocks]
    target = max(sum(u.cost(rates) for u in whole) // cores, rates.floor_ns(sum(u.nbytes() for u in whole))) // split_den if whole else 0
    out = []
    for e, g0, mt, nv in blocks:
        for parts in (1, 2, 4, 8):
            size = RING // parts
            units = [make(e, g0, mt, lo, lo + size, nv) for lo in range(0, RING, size)]
            if max(u.cost(rates) for u in units) <= target:
                break
        out += units
    return out


def lpt_order(units: Sequence, rates: W.Rates) -> list:
    """The order LPT takes a phase's units in (D'2, moe_cs_dispatch.hpp sort_units_qkey): by the key (hi - cost) >> shift, hi and lo the
    largest and smallest cost and shift the fewest bits that bring hi - lo under 256 (costs descending in 256 buckets), ties in the
    given order (gate_up_units / down_units emit by ascending words). On real routing the costs take a few values far apart (A' 7, B' 15
    at 2,048 rows), so this is the exact cost order there."""
    costs = [u.cost(rates) for u in units]
    if not units:
        return []
    hi, lo = max(costs), min(costs)
    shift = 0
    while (hi - lo) >> shift > 255:
        shift += 1
    return [u for _, _, u in sorted(((hi - c) >> shift, i, u) for i, (c, u) in enumerate(zip(costs, units)))]


def assign_q(units: Sequence, cores: int, rates: W.Rates) -> list[list]:
    """moe_work.assign (each unit to the least-loaded core, ties to the lower core) in lpt_order's order: the device dispatch's lists."""
    loads = [0] * cores
    plan: list[list] = [[] for _ in range(cores)]
    for u in lpt_order(units, rates):
        c = min(range(cores), key=lambda i: (loads[i], i))
        plan[c].append(u)
        loads[c] += u.cost(rates)
        assert loads[c] < W.U32
    return plan


def snake(units: Sequence, cores: int, rates: W.Rates) -> list[list]:
    """The units in assign's order dealt to cores 0..n-1, then n-1..0, ...: no heap (a candidate for the device dispatch; §20.3 found
    it 5-25% worse than LPT on real routing)."""
    plan: list[list] = [[] for _ in range(cores)]
    for j, u in enumerate(sorted(units, key=lambda u: (-u.cost(rates), u.words()))):
        rnd, pos = divmod(j, cores)
        plan[pos if rnd % 2 == 0 else cores - 1 - pos].append(u)
    return plan


def build_cs(indices, scores, cores: int, rates: W.Rates | None = None, mt_b: int = 16, x_l1: bool = True, wr_valid: bool = True,
             split_den: int = 2, schedule: str = "lpt") -> CsPlan:
    """The tables and per-core units for a slab's routing (indices [R, 10] global expert ids, scores [R, 10]), the same on every chip.
    Integer and deterministic, as moe_work.build."""
    rates = rates or W.Rates()
    ind = [[int(e) for e in row] for row in indices]
    sc = [[float(s) for s in row] for row in scores]
    R = len(ind)
    if R % TILE:
        raise ValueError(f"the slab's rows ({R}) must be whole tiles")
    experts = all_rows(ind, sc)
    counts = [len(r.tokens) for r in experts]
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
            row_bits.append(W._bf16_bits(s))
        row_token += [W.PAD] * (mt * TILE - len(r.tokens))
        row_bits += [0] * (mt * TILE - len(r.tokens))
        g += mt
    tok_rows = [[where[(t, e)] for e in row] for t, row in enumerate(ind)]
    ft = [first_tile.get(e, 0) for e in range(EXPERTS)]
    deal = assign_q if schedule == "lpt" else snake
    a = deal(gate_up_units(counts, ft, cores, rates, x_l1, split_den), cores, rates)
    b = deal(down_units(counts, ft, cores, rates, mt_b, wr_valid, split_den), cores, rates)
    c_units = [W.CombineUnit(rt, ch, max(1, max(len(tok_rows[t]) for t in range(rt * TILE, rt * TILE + TILE))))
               for rt in range(R // TILE) for ch in range(W.C_CHUNKS)]
    c = W.assign(c_units, cores, rates)
    return CsPlan(R, experts, first_tile, g, row_token, row_bits, tok_rows, a, b, c, x_l1, wr_valid)


def tiles_bound(rows: int) -> int:
    """Gathered row tiles a slab of `rows` can need: every pair, every used expert one padded tile more."""
    return math.ceil(rows * TOP_K / TILE) + min(EXPERTS, rows * TOP_K)


def check_cover(plan: CsPlan) -> None:
    """Every used expert's row tiles once in A'; every (row tile, role) once in B'; each unit's real rows its first nvalid; C as today."""
    tiles = {g for e, g0 in plan.first_tile.items() for g in range(g0, g0 + math.ceil(len(plan.experts[e].tokens) / TILE))}
    got = [u.g0 + i for units in plan.a for u in units for i in range(u.mt)]
    if len(got) != len(set(got)) or set(got) != tiles:
        raise AssertionError("phase A' units do not cover every row tile exactly once")
    got = [(u.g0 + i, r) for units in plan.b for u in units for i in range(u.mt) for r in range(u.role_lo, u.role_hi)]
    if len(got) != len(set(got)) or set(got) != {(g, r) for g in tiles for r in range(RING)}:
        raise AssertionError("phase B' units do not cover every row tile and role exactly once")
    for units in (*plan.a, *plan.b):
        for u in units:
            real = sum(plan.row_token[p] != W.PAD for p in range(u.g0 * TILE, (u.g0 + u.mt) * TILE))
            if u.nvalid != real or any(plan.row_token[p] == W.PAD for p in range(u.g0 * TILE, u.g0 * TILE + u.nvalid)):
                raise AssertionError(f"unit {u.words()}: its real rows are not its first nvalid rows")
    got = sorted((u.rt, u.chunk) for units in plan.c for u in units)
    if got != [(rt, ch) for rt in range(plan.rows // TILE) for ch in range(W.C_CHUNKS)]:
        raise AssertionError("phase C units do not cover every row tile and chunk exactly once")


# ---- the CPU mirror and the oracle --------------------------------------------------------------------------------------------------------
def cols(chip: int) -> slice:
    return slice(CS_COLS * TILE * chip, CS_COLS * TILE * (chip + 1))


def mirror(plan: CsPlan, x, experts, chip: int, round_bf16: bool = True, srcb_trunc: bool = False, score_scale: float = 1.0) -> dict:
    """Chip `chip`'s partial computed unit by unit as the kernels do: a [P, 160] (bf16), the contributions [P, 2560] (bf16; padding rows
    zero), the combine (fp32 sum in slot order, bf16 out). experts[e] = (gate_up [1280, 2560], down [2560, 640]). srcb_trunc: LoFi's
    SrcB (x in A', a in B'), moe_work.srcb_lofi; score_scale: the score compensation (moe_work.SCORE_COMP, or 1.0)."""
    import torch
    import torch.nn.functional as F
    rnd = (lambda t: t.bfloat16().float()) if round_bf16 else (lambda t: t)    # noqa: E731
    sb = W.srcb_lofi if srcb_trunc else (lambda t: t)                          # noqa: E731
    P = plan.tiles * TILE
    tok = torch.tensor(plan.row_token, dtype=torch.int64)
    real = tok != W.PAD
    score = torch.tensor([W._bits_to_float(b) for b in plan.row_score_bits]) * torch.tensor(score_scale, dtype=torch.float32)
    xg = torch.zeros(P, HIDDEN)
    xg[real] = rnd(x.float())[tok[real]]
    xg = sb(xg)
    ic = cols(chip)
    a = torch.zeros(P, CS_COLS * TILE)
    for units in plan.a:
        for u in units:
            rows = slice(u.g0 * TILE, (u.g0 + u.mt) * TILE)
            gate_up = experts[u.expert][0].float()
            gx = F.linear(xg[rows], gate_up[:INTER][ic])
            ux = F.linear(xg[rows], gate_up[INTER:][ic])
            a[rows] = rnd(F.silu(gx) * ux * score[rows, None])
    a_in = sb(a)
    contrib = torch.zeros(P, HIDDEN)
    for units in plan.b:
        for u in units:
            rows = slice(u.g0 * TILE, (u.g0 + u.mt) * TILE)
            down = experts[u.expert][1].float()[:, ic]                        # [2560, 160]
            for role in range(u.role_lo, u.role_hi):
                oc = slice(role * 10 * TILE, (role + 1) * 10 * TILE)
                y = rnd(F.linear(a_in[rows], down[oc]))
                contrib[rows, oc] = torch.where(real[rows, None], y, torch.zeros(()))
    out = torch.zeros(plan.rows, HIDDEN)
    for t, rows in enumerate(plan.tok_rows):
        acc = torch.zeros(HIDDEN)
        for p in rows:
            acc = acc + contrib[p]
        out[t] = acc
    return {"a": a, "contrib": contrib, "partial": rnd(out), "real": real}


def oracle(x, indices, scores, experts, chip: int | None = None, tokens=None):
    """float32: the routed output (chip None) or chip `chip`'s K quarter of it, for `tokens` (default all) [len, 2560]."""
    import torch
    import torch.nn.functional as F
    tokens = list(range(x.shape[0])) if tokens is None else list(tokens)
    out = torch.zeros(len(tokens), HIDDEN)
    sl = slice(None) if chip is None else cols(chip)
    for i, t in enumerate(tokens):
        xt = x[t].float()
        for e, s in zip(indices[t].tolist(), scores[t].float().tolist()):
            gate_up, down = experts[int(e)]
            g = F.linear(xt, gate_up[:INTER].float()[sl])
            u = F.linear(xt, gate_up[INTER:].float()[sl])
            out[i] += s * F.linear(F.silu(g) * u, down.float()[:, sl])
    return out


# ---- the byte model (§20.3) -----------------------------------------------------------------------------------------------------------------
def summary(plan: CsPlan, cores: int, rates: W.Rates | None = None) -> dict:
    """Per phase the units, the busiest and mean core's modelled time, the DRAM bytes and the floor; X: the x untilize (to L1: its
    DRAM read only)."""
    rates = rates or W.Rates()
    pairs = sum(len(r) for r in plan.tok_rows)
    out = {"pairs": pairs, "row_tiles": plan.tiles, "used": len(plan.first_tile), "x_l1": plan.x_l1, "wr_valid": plan.wr_valid}
    xb = (1 if plan.x_l1 else 2) * plan.rows * X_ROW_BYTES
    out["X"] = {"mb": round(xb / 1e6, 1), "dram_floor_us": round(rates.floor_ns(xb) / 1e3, 1)}
    for name, per_core in (("A", plan.a), ("B", plan.b), ("C", plan.c)):
        loads = [sum(u.cost(rates) for u in units) / 1e3 for units in per_core]
        nbytes = (pairs + plan.rows) * HIDDEN * 2 if name == "C" else sum(u.nbytes() for units in per_core for u in units)
        floor = rates.floor_ns(nbytes) / 1e3
        out[name] = {"units": sum(len(u) for u in per_core), "busiest_core_us": round(max(loads), 1),
                     "mean_core_us": round(sum(loads) / len(loads), 1), "mb": round(nbytes / 1e6, 1), "dram_floor_us": round(floor, 1)}
    out["mb"] = round(sum(out[k]["mb"] for k in ("X", "A", "B", "C")), 1)
    return out
