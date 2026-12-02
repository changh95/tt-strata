"""R2 D3: the PLE (layer 1) in the resident engine's decomposition, CPU only: the mirror the D3 kernels are checked against.

The PLE (tt/ple.py Qwen38PLE; fn_hc.ple_device_step is its C1 decomposition) adds GV + C to every branch of R before layer 1's attention GR
read. On the device, per chip c (hidden slice S_c, 640 of each branch) and token t:

  K, V    K = bf16(e . key) [4, 2560], V = bf16(e . value) [2560] at the block projections' fidelity (mm), e the host's n-gram row.
          Chip c computes only its slice: 80 K column tiles (branch b's 20 on streamers 8 b .. 8 b + 7, 3 3 3 3 2 2 2 2 tiles) and 20 V
          column tiles (one on each of streamers 12 .. 31): k_split / v_split.
  partial each streamer: kk = sum K^2, kr = sum K w R (w = bf16((1 + nk)(1 + nq)), R as bf16), vv = sum V^2 over its columns; its
          per-element sums packed bf16, then their sum bf16 (fp32 between) -> 3 bf16 values in its 16-byte segment of the PLE round's
          tiles 80..87 (streamer i = 8 b + k: tile 80 + k, elements 8 b + 0, 1, 2; the round's selection matrices sum branch b's 8 into
          element b, model.ple_sel_views)
  round   the hub sums the 4 chips' segments (pairs in fp32, bf16 out); V's chip slices gathered (tiles 20 c ..); rr_b = ss of R
          (fn_hc.ss_device, the ss streamers) in tiles 88 + b
  scalars every streamer: kk_b, kr_b = fp32 sums of branch b's 8 segments, vv the sum of all; s_b = kr_b rsqrt(kk_b / H + eps)
          rsqrt(rr_b / H + eps) / sqrt(H), s = s rsqrt(max(|s|, 1e-6)) (the demo's sign(s) sqrt(max(|s|, 1e-6)) for |s| >= 1e-6, s 1e3
          below: sigmoid differs by < 2.5e-4 there), sg = sigmoid(s), n_b = rsqrt(sg_b^2 vv / H + eps)
  update  every streamer, on the chip slice: GV_b = sg_b V, Nc_b = bf16(GV_b n_b g_b) (g = bf16(1 + nc)), C_b = silu(t0 h(t-9) +
          t1 h(t-6) + t2 h(t-3) + t3 Nc_b) (taps bf16), R_b += GV_b + C_b (fp32)
  ring    the conv rows Nc in a ring of 9 slots, slot = position mod 9: the taps read slots t, t + 3, t + 6 (mod 9) = tokens t - 9,
          t - 6, t - 3, then Nc_t is written to slot t mod 9 (the read of token t - 9 comes first). The R6 hand-off places the prefill's
          last 9 rows (tokens P - 9 .. P - 1) at slots (P + i) mod 9 (docs/tt/resident-r6-handoff.md section 3 row 3).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

import fn_hc

H, B, EPS = fn_hc.H, fn_hc.B, fn_hc.EPS
CHIPS, SLICE = fn_hc.CHIPS, fn_hc.SLICE
RING = 9
PART0, RR0 = 80, 88                         # the PLE round's segment tiles 80..87, rr_b tiles 88..91
bf16 = fn_hc.bf16


def ring_slots(t: int) -> tuple:
    """(slots read for tokens t - 9, t - 6, t - 3, slot written with token t)"""
    return (t % RING, (t + 3) % RING, (t + 6) % RING), t % RING


def handoff_ring(rows: torch.Tensor, P: int) -> torch.Tensor:
    """the ring after a prefill of P tokens from its last 9 conv rows (rows[i] = token P - 9 + i, oldest first)"""
    ring = torch.zeros_like(rows)
    for i in range(RING):
        ring[(P + i) % RING] = rows[i]
    return ring


def k_split() -> list:
    """per streamer i (32): (branch, [hidden tiles j of the chip slice]) of its K columns; 8 streamers per branch"""
    sizes = [3, 3, 3, 3, 2, 2, 2, 2]
    out = []
    for b in range(B):
        j = 0
        for n in sizes:
            out.append((b, list(range(j, j + n))))
            j += n
    return out


def v_split() -> list:
    """per streamer i: [hidden tiles j of the chip slice] of its V columns (one each on streamers 12 .. 31)"""
    return [[i - 12] if i >= 12 else [] for i in range(32)]


def ple_weights_device(pw: dict) -> dict:
    """the constants as the streamers hold them: w = bf16((1 + nk)(1 + nq)), g = bf16(1 + nc), the taps (bf16)"""
    return dict(key=pw["key"], value=pw["value"], w=bf16((1 + pw["nk"]) * (1 + pw["nq"])), g=bf16(1 + pw["nc"]), taps=pw["taps"])


def _streamer_sum(prod: torch.Tensor) -> torch.Tensor:
    """one streamer's sum of its products: the per-element sums over its tiles packed bf16, then their sum bf16"""
    return bf16(bf16(prod.sum(0)).double().sum().float())


def ple_step(R: torch.Tensor, e: torch.Tensor, pd: dict, ring: torch.Tensor, t: int, mm=None) -> tuple:
    """The PLE of token t on the device's decomposition: R [4, 2560] fp32 (the residual before it), e [2560] bf16, pd
    (ple_weights_device), ring [9, 4, 2560] bf16 (modified in place: Nc_t written to slot t mod 9). mm(a, w) the projections' product
    (default exact). Returns (R + GV + C, a dict of the intermediates)."""
    mm = mm or (lambda a, w: (a.double() @ w.double()).float())
    K = bf16(mm(e, pd["key"])).reshape(B, H)
    V = bf16(mm(e, pd["value"]))
    R16 = bf16(R)
    seg = torch.zeros(32, 3)                                            # (the round's segment totals: streamer i's kk, kr, vv)
    for i, ((b, kt), vt) in enumerate(zip(k_split(), v_split())):
        parts = [[], [], []]
        for c in range(CHIPS):
            cols = lambda tiles: torch.cat([torch.arange(SLICE * c + 32 * j, SLICE * c + 32 * j + 32) for j in tiles]) if tiles else None  # noqa: E731
            kc, vc = cols(kt), cols(vt)
            kk = _streamer_sum(K[b, kc].reshape(-1, 32) ** 2)
            kr = _streamer_sum((K[b, kc] * pd["w"][b, kc] * R16[b, kc]).reshape(-1, 32))
            vv = _streamer_sum((V[vc] ** 2).reshape(-1, 32)) if vc is not None else torch.tensor(0.0)
            for q, v in enumerate((kk, kr, vv)):
                parts[q].append(v)
        for q in range(3):
            seg[i, q] = fn_hc.hub_sum(parts[q])
    kk = torch.stack([seg[8 * b: 8 * b + 8, 0].double().sum() for b in range(B)]).float()
    kr = torch.stack([seg[8 * b: 8 * b + 8, 1].double().sum() for b in range(B)]).float()
    vv = seg[:, 2].double().sum().float()
    rr = fn_hc.hub_sum([fn_hc.ss_device(R16[:, c * SLICE:(c + 1) * SLICE]) for c in range(CHIPS)])
    s = kr * torch.rsqrt(kk / H + EPS) * torch.rsqrt(rr / H + EPS) / math.sqrt(H)
    s = s * torch.rsqrt(s.abs().clamp_min(1e-6))                            # (the demo's sign sqrt, tt/ple.py:223, as the device has it)
    sg = torch.sigmoid(s)
    n = torch.rsqrt(sg * sg * vv / H + EPS)
    GV = sg[:, None] * V[None]
    Nc = bf16(GV * n[:, None] * pd["g"])
    (r9, r6, r3), w_slot = ring_slots(t)
    taps = pd["taps"]
    C = F.silu(((taps[0] * ring[r9] + taps[1] * ring[r6]) + taps[2] * ring[r3]) + taps[3] * Nc)
    ring[w_slot] = Nc
    return R + (GV + C), dict(K=K, V=V, seg=seg, kk=kk, kr=kr, vv=vv, rr=rr, sg=sg, n=n, Nc=Nc)
