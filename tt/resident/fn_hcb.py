"""P1 R7.1(a): the hyper-connections' device scheme for a verify step of NR rows (one user's token and its drafts at positions p .. p + NR - 1;
NR = 1, 2, 4), CPU only. fn_hc.py is the batch-1 scheme (streamer_compute.cpp hc_*); this module lays the same arithmetic out for NR-row
tiles and emulates the tile memories the kernels address, so that every index the kernels will use is checked on the CPU first
(tests/test_fn_hcb.py: NR = 1 is today's layout exactly; every NR's results equal NR independent batch-1 reads up to fp32 summation order).

Tiles and memory. An NR-row activation tile ("tiny tile", NR x 32) is face 0 (NR rows x columns 0..15) then face 1 (NR rows x 16..31);
a 32 x 32 tile is faces 0..3 of 16 x 16 (face f: rows 16 (f // 2) .., columns 16 (f % 2) ..). Both are streams of 16-element "face rows":
tiny tile k of a 32 x 32 view (32 / NR of them) is the view's face rows 2 NR k .. 2 NR k + 2 NR - 1, so user u's columns 0..15 are face row
2 NR k + u and its columns 16..31 face row 2 NR k + NR + u; view row R holds user R % NR only (model.py tiny_order, streamer_compute.cpp
rmsnorm_rows_body).

DJ round (per GR). The 48 DJ units (b, fl, k) of fn_hc.dj_units are the same columns; a unit's product is an NR x 32 tile (row u = user u's
32 dj columns: tile 2 k's columns 16 fl .. and tile 2 k + 1's), written as is at tiny index q of a T view, which puts P_u,b,t (half fl) at
face row NR t + u - 16 i of face 2 h + fl in "half block" (view, h) number b nh + i, i = k // (8 / NR) (nh = ceil(6 NR / 8) half blocks a
branch: NR = 1: 1, 2: 2, 4: 3); a T view's row R = 16 h + fr then holds the whole 32 columns of P_u,b,t. ss_u,b: element (u, b) of tiny tile
SS0 + b (NR rows). The post-op: r_u,b = rsqrt(ss_u,b / 2560 + eps); O = sum_i S_i . T_i with S_i = E_i * r (E_i: 0 / 1, row rho(t, u) =
NR t + u of the O tiles from T_i's row of (u, b, t); times the row's r: the batch-1 S0 = r_0 Ea + r_1 Eb, generalised); L = bf16(silu(O));
G_b = sigmoid(L chunks . up) with the chunks NR x 32 tiny tiles of L's memory (in0_chunks: the rank order of fn_hc.up_k_order for every
NR); x_in = sum_b (G_b g_b) (bf16(R_b) r_b) per row; a_u,b = 2 sigmoid(J_u,b) (O row rho(10, u)).
"""
from __future__ import annotations

import math

import torch

import fn_hc as HC

H, NB, RANK, EPS = HC.H, HC.B, HC.RANK, HC.EPS          # (NB: the 4 branches; NR: the verify rows)
CHIPS, SLICE, DJ_COLS = HC.CHIPS, HC.SLICE, HC.DJ_COLS
TJ = SLICE // 32                                      # a chip's hidden tiles of a branch (20)
bf16 = HC.bf16


# ---- layout ---------------------------------------------------------------------------------------------------------------------
def per_face(nr: int) -> int:
    """DJ units (row pairs k) a face holds"""
    return 8 // nr


def halves(nr: int) -> int:
    """the DJ round's half blocks (16 view rows) a branch takes: 6 row pairs over per_face(nr) a face"""
    return -(-6 // per_face(nr))


def t_views(nr: int) -> int:
    return -(-NB * halves(nr) // 2)


def ss0(nr: int) -> int:
    """the tiny-tile index of ss tile 0 (after the T views; NR = 1: 64, today's kHcSs0)"""
    return t_views(nr) * 32 // nr


def unit_place(b: int, fl: int, k: int, nr: int) -> tuple:
    """(T view, tiny index in the view, global tiny index) of DJ unit (b, fl, k)"""
    pf = per_face(nr)
    blk = b * halves(nr) + k // pf
    v, h = divmod(blk, 2)
    q = (2 * h + fl) * pf + k % pf
    return v, q, v * (32 // nr) + q


def t_row(b: int, t: int, u: int, nr: int) -> tuple:
    """(T view, view row) holding P_u,b,t (all 32 columns)"""
    pf = per_face(nr)
    k = t // 2
    blk = b * halves(nr) + k // pf
    v, h = divmod(blk, 2)
    fr = 2 * nr * (k % pf) + nr * (t % 2) + u
    return v, 16 * h + fr


def o_tiles(nr: int) -> int:
    return -(-11 * nr // 32)


def o_row(t: int, u: int, nr: int) -> tuple:
    """(O tile, row) of D_t (t < 10) / J (t = 10) of user u: row rho = NR t + u of the O tiles' rows"""
    return divmod(nr * t + u, 32)


def in0_chunks(nr: int) -> list:
    """G's in0: the global tiny indices (NR x 32 tiles over the O / L tiles' memory) in the up weights' K order (fn_hc.up_k_order: the
    half fl = 0 chunks of row pairs 0..4, then fl = 1's)"""
    out = []
    for fl in range(2):
        for k in range(5):
            o, row = o_row(2 * k, 0, nr)            # (the pair's first row; its rows 2 NR k .. 2 NR k + 2 NR - 1 share one face)
            h, fr = divmod(row, 16)
            out.append(o * (32 // nr) + (2 * h + fl) * per_face(nr) + fr // (2 * nr))
    return out


def r_views(nr: int) -> int:
    """the 32 x 32 views a branch's 20 tiny tiles take (R32 / R16, the y view)"""
    return -(-TJ * nr // 32)


# ---- memory emulation --------------------------------------------------------------------------------------------------------------
def tile_rows(t32: torch.Tensor) -> torch.Tensor:
    """a 32 x 32 tile -> its 64 face rows of 16 (memory order)"""
    return t32.reshape(2, 16, 2, 16).permute(0, 2, 1, 3).reshape(64, 16)


def rows_tile(fr: torch.Tensor) -> torch.Tensor:
    """64 face rows -> the 32 x 32 tile"""
    return fr.reshape(2, 2, 16, 16).permute(0, 2, 1, 3).reshape(32, 32)


def tiny_rows(x: torch.Tensor) -> torch.Tensor:
    """an NR x 32 tile -> its 2 NR face rows"""
    return torch.cat([x[:, :16], x[:, 16:]])


def rows_tiny(fr: torch.Tensor) -> torch.Tensor:
    nr = fr.shape[0] // 2
    return torch.cat([fr[:nr], fr[nr:]], dim=1)


class Vec:
    """a hub vector / CB of n 32 x 32 views as face rows; tiny tiles of NR rows by index"""

    def __init__(self, views: int, nr: int):
        self.fr, self.nr = torch.zeros(views * 64, 16), nr

    def put(self, k: int, x: torch.Tensor):
        self.fr[2 * self.nr * k: 2 * self.nr * (k + 1)] = tiny_rows(x)

    def get(self, k: int) -> torch.Tensor:
        return rows_tiny(self.fr[2 * self.nr * k: 2 * self.nr * (k + 1)])

    def view(self, v: int) -> torch.Tensor:
        return rows_tile(self.fr[64 * v: 64 * (v + 1)])


def r_vec(R: torch.Tensor, nr: int) -> Vec:
    """a chip's branch slices of NR users' R [NR, 4, 640] as the R16 / R32 views: branch b's tiny tile j at index b r_views 32 / NR + j"""
    v = Vec(NB * r_views(nr), nr)
    for b in range(NB):
        for j in range(TJ):
            v.put(b * r_views(nr) * (32 // nr) + j, R[:, b, 32 * j: 32 * j + 32])
    return v


# ---- the device scheme for NR rows ----------------------------------------------------------------------------------------------------
def ss_rows(R16: torch.Tensor, nr: int) -> torch.Tensor:
    """one chip's ss [NR, 4] as its ss streamers compute it: per branch view, squares (fp32), the user selector's matmul (row u = ones at
    the view rows R = u mod NR: user u's column sums), summed over the branch's views in fp32, packed bf16; their sum (. E0) packed bf16"""
    v = r_vec(bf16(R16), nr)
    sel = torch.zeros(nr, 32, dtype=torch.float64)
    for u in range(nr):
        sel[u, u::nr] = 1
    out = torch.zeros(nr, NB)
    for b in range(NB):
        cs = torch.zeros(nr, 32, dtype=torch.float64)
        for w in range(r_views(nr)):
            sq = v.view(b * r_views(nr) + w).double().pow(2)
            cs += sel @ sq
        out[:, b] = bf16(bf16(cs.float()).double().sum(-1).float())
    return out


def dj_round(R: torch.Tensor, gw: dict, nr: int) -> Vec:
    """the DJ round's hub vector (summed over chips, bf16) from NR users' R [NR, 4, 2560]: every unit's NR x 32 product at its place, ss"""
    in0 = HC.act7(R)
    parts = []
    for c in range(CHIPS):
        S = slice(c * SLICE, (c + 1) * SLICE)
        Pc = bf16(torch.einsum("ubj,bjn->ubn", in0[:, :, S].double(), gw["dj"][:, S].double()).float())  # [NR, 4, 352]
        vec = Vec(3 * nr, nr)
        for _slot, b, fl, k in HC.dj_units():
            cols = HC.unit_columns(fl, k)
            x = torch.stack([torch.tensor([float(Pc[u, b, cc]) if cc >= 0 else 0.0 for cc in cols]) for u in range(nr)])
            vec.put(unit_place(b, fl, k, nr)[2], x)
        ss = ss_rows(R[:, :, S], nr)
        for b in range(NB):
            x = torch.zeros(nr, 32)
            x[:, b] = ss[:, b]
            vec.put(ss0(nr) + b, x)
        parts.append(vec.fr)
    out = Vec(3 * nr, nr)
    out.fr = HC.hub_sum(parts)
    return out


def dj_unpack_rows(vec: Vec, nr: int) -> tuple:
    """(P [NR, 4, 352], ss [NR, 4]) from a DJ round's vector (the layout read back unit by unit)"""
    P = torch.zeros(nr, NB, DJ_COLS)
    for _slot, b, fl, k in HC.dj_units():
        x = vec.get(unit_place(b, fl, k, nr)[2])
        for m, cc in enumerate(HC.unit_columns(fl, k)):
            if cc >= 0:
                P[:, b, cc] = x[:, m]
    ss = torch.stack([vec.get(ss0(nr) + b)[:, b] for b in range(NB)], dim=1)
    return P, ss


def post_rows(R: torch.Tensor, vec: Vec, gw: dict, nr: int, tf32: bool = False) -> tuple:
    """the post-op on the DJ round's vector: (x_in [NR, 2560] bf16, a [NR, 4] or None, L [NR, 320] bf16, r [NR, 4], in0 [NR, 320])"""
    ss = vec.get(ss0(nr)) + vec.get(ss0(nr) + 1) + vec.get(ss0(nr) + 2) + vec.get(ss0(nr) + 3)  # (the 4 tiles' row adds, fp32)
    r = torch.rsqrt(ss[:, :NB].float() / H + EPS)                                                 # [NR, 4]
    rs = HC.fn_moe.keep_bits(r, HC.TF32) if tf32 else r
    O = [torch.zeros(32, 32, dtype=torch.float64) for _ in range(o_tiles(nr))]
    for i in range(t_views(nr)):
        T = vec.view(i).double()
        for o in range(o_tiles(nr)):
            S = torch.zeros(32, 32, dtype=torch.float64)
            for b in range(NB):
                for t in range(11):
                    for u in range(nr):
                        v, row = t_row(b, t, u, nr)
                        ot, orow = o_row(t, u, nr)
                        if v == i and ot == o:
                            S[orow, row] = float(rs[u, b])
            O[o] += S @ T
    O = [x.float() for x in O]
    sg = [torch.sigmoid(x) for x in O]
    Lt = [bf16(x * s) for x, s in zip(O, sg)]                       # (L = O sigmoid(O) over the tiles; rows of D_0..9 used)
    Lmem = Vec(o_tiles(nr), nr)
    Lmem.fr = torch.cat([tile_rows(x) for x in Lt])
    in0 = torch.cat([Lmem.get(q) for q in in0_chunks(nr)], dim=1)   # [NR, 320] in the up weights' K order
    J = torch.stack([sg[o_row(10, u, nr)[0]][o_row(10, u, nr)[1], :NB] for u in range(nr)])
    a = 2 * J if gw["inject"] else None
    order = HC.up_k_order()
    L = torch.zeros(nr, RANK)
    L[:, order] = in0
    up = gw["up"][order]                                            # (the device's K order)
    G = torch.sigmoid(torch.einsum("uk,kbj->ubj", HC.act7(in0).double(), up.double()).float())
    Gu = (G * HC.gamma_device(gw["gamma"])[None]) * (bf16(R) * r[:, :, None])
    x = bf16(((Gu[:, 0] + Gu[:, 1]) + Gu[:, 2]) + Gu[:, 3])
    return x, a, L, r, in0


def write_rows(R: torch.Tensor, a: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """R_u,b += a_u,b y_u (y: NR rows as the hub multicasts them, bf16)"""
    return R + a[:, :, None] * bf16(y[:, :H])[:, None]


def read_rows(R: torch.Tensor, gw: dict, nr: int, tf32: bool = False) -> tuple:
    """one GR's read for NR users: (x_in [NR, 2560], a [NR, 4] or None)"""
    x, a, _, _, _ = post_rows(R, dj_round(R, gw, nr), gw, nr, tf32)
    return x, a


# ---- the PLE for NR rows (fn_ple.ple_step per row; its conv ring by position mod PLE_RING) -------------------------------------------
# The rows' K, V products and per-streamer partials are NR-row tiles as they come (row u = user u: the segment tiles 80..87 hold user u's
# 16-byte segments in row u, rr_b in row u of tile 88 + b); the scalars (s, sg, n per user and branch) and the update per row. The conv ring
# holds one row per position at slot position mod PLE_RING: 16 slots (>= NR + 8 for every NR <= 8) so that a verify step's writes for rows
# that are then rejected (positions p + a + 1 .. p + NR - 1) never overwrite a position the next step still reads (p + a + 1 - 9 ..); with
# 9 slots row p + 1 would overwrite p - 8, which a rejected draft's re-run at p + 1 needs. For NR <= 3 every tap of the step (p + u - 3 < p)
# comes from an earlier step; NR = 4's row 3 reads row 0's Nc of the same step (p).
PLE_RING = 16


def ple_slots(pos: int) -> tuple:
    """(slots of positions pos - 9, pos - 6, pos - 3, slot written with pos) in the 16-slot ring"""
    return ((pos - 9) % PLE_RING, (pos - 6) % PLE_RING, (pos - 3) % PLE_RING), pos % PLE_RING


def ple_rows(R: torch.Tensor, e: torch.Tensor, pd: dict, ring: torch.Tensor, p: int, mm=None) -> tuple:
    """The PLE of the NR rows at positions p .. p + NR - 1: R [NR, 4, 2560], e [NR, 2560]; ring [16, 4, 2560] (Nc of each row written
    at its slot after every row's taps are read: rows 0 .. NR - 1 of the step read only earlier steps' rows for NR <= 3). Returns
    (R', [per-row intermediates])."""
    import fn_ple
    nr = R.shape[0]
    assert nr <= 3, "NR = 4: row 3's tap p is row 0's Nc (not built yet)"
    out, info, ncs = [], [], []
    for u in range(nr):
        (r9, r6, r3), w = ple_slots(p + u)
        ring9 = torch.zeros(fn_ple.RING, *ring.shape[1:])
        t = p + u
        (s9, s6, s3), _ = fn_ple.ring_slots(t)
        ring9[s9], ring9[s6], ring9[s3] = ring[r9], ring[r6], ring[r3]
        Ru, iu = fn_ple.ple_step(R[u], e[u], pd, ring9, t, mm)
        out.append(Ru)
        info.append(iu)
        ncs.append((w, iu["Nc"]))
    for w, nc in ncs:
        ring[w] = nc
    return torch.stack(out), info
