"""P1 R3 (routed MoE): Flash-Next's MoE half in the resident engine's per-chip decomposition. CPU reference, routing record, the ring
geometry of the demo's BF4 expert layout, a block-level emulator of the planned kernels, and the host builders of the engine's MoE
inputs. Design: docs/tt/resident-r3-moe.md (section numbers below refer to it). Torch only; ttnn only in the device builders.

The MoE half of one decode row, h = bf16(rmsnorm(x)) over the 2560 real columns:
  router   l = h W_r^T (W_r bf16, exact products, fp32 sums: HiFi4), kept in fp32; the top 10 by order key, larger first, the smaller
           expert id first on equal keys (sampling.hpp better); w_k = exp(l_k - l_max) / sum_top10 exp(l_j - l_max). That equals the
           demo's fp32 softmax -> top-k -> divide (tt/moe.py:277-286): the 512-way denominator cancels. The device computes w on the hub
           in Q16 fixed point (hub_weight_bits: the data-movement cores have no FPU, sampling.hpp:11-12), ~1e-4 absolute.
           fp32 logits, measured 2026-12-02 on Ref A''s real MoE inputs (r3_check router-real, Q2_0, layers 2-47, 3,584 tokens): the
           same top-10 set as Ref A' on 99.27% of tokens; rounding the logits to bf16 (the demo's device router, ttnn/moe.py:799-802)
           drops that to 87.9%; LoFi custom_mm (fp32 logits) 92.6%. logit_dtype="bf16" keeps the bf16 variant.
  routed   chip c runs the selected experts it owns (id // 128 == c, tt/moe.py:199-205): a_k = bf16(silu(h G_k^T) * (h U_k^T) * w_k),
           y_c = sum_k a_k D_k^T (fp32: every expert accumulates in one DEST, section 5.4). The demo scales after the down projection
           (moe_post); folding w_k into the activation differs by rounding only (section 4.3 item 8).
  shared   chip c runs its TP/4 slice, intermediate columns [160c, 160c + 160) (tt/moe.py:263-268): s_c = bf16(silu(h Gs_c^T) *
           (h Us_c^T) * g) Ds_c^T, g = sigmoid(bf16(h w_sg^T)), the same scalar on every chip (each chip has all of h, section 5.5).
  sum      out = sum_c (y_c + s_c); on the device chip 0 adds the residual x (the hub sums the chips' partials).
Weights are rounded to what the device stores: routed experts on the BF4 grid (tt/quant/bf4_grid.round_rtn, which the packer maps to
itself; PackMoe's from their bf16 values, as the demo's cache), the shared expert on the bf8 grid (bfp_round: measured 2026-12-02 on
Q2_0 layers 0, 24, 47 x 4 rows against the demo oracle with the pack's shared expert unrounded, mean rel of the MoE output 0.131 all
bf4, 0.103 gate|up bf4 + down bf8, 0.0083 all bf8: `r3_check shared-dtype`), the router and w_sg to bf16.
"""
from __future__ import annotations

import importlib.util
import math
import struct
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "quant"))
sys.path.insert(0, str(HERE.parent / "tools"))
sys.path.append(str(HERE.parent))                       # (last: tt/'s directories shadow nothing; slab only)
import bf4_grid  # noqa: E402
import paths  # noqa: E402
from slab import bf4_layout as BL  # noqa: E402

H, I, NE, TOPK, CHIPS = 2560, 640, 512, 10, 4
PER_CHIP = NE // CHIPS                                   # experts per chip: chip c owns [128 c, 128 c + 128)
HT, NT = H // 32, I // 32                                # 80 hidden tiles, 20 intermediate tiles
SHARED_PER_CHIP = I // CHIPS                             # 160 shared-expert columns per chip (5 tiles)
RING = 8                                                 # ring positions = DRAM banks (Blackhole, 8 banks)
COLS = (3, 2, 3, 2, 3, 2, 3, 2)                          # gate/up columns of ring role r (moe_ring_common.h shard_tiles(20, r, 8))
FIRST = tuple(sum(COLS[:r]) for r in range(RING))        # first intermediate tile of role r: 0, 3, 5, 8, 10, 13, 15, 18
W2_OUT = HT // RING                                      # 10 hidden output tiles per role: [10 r, 10 r + 10)
TILE_B4 = 576                                            # bfloat4_b tile bytes
BLOCK_TILES = 40                                         # one block: 10 tile rows x 4 tiles (half blocks: 20 rows x 2)
BLOCK_BYTES = BLOCK_TILES * TILE_B4                      # 23,040
W01_BLOCKS, W2_BLOCKS = 10, 5                            # blocks per expert per bank
W01_EXPERT_BYTES = W01_BLOCKS * BLOCK_BYTES              # 230,400: one expert's W0/W1 piece in one bank (contiguous)
W2_EXPERT_BYTES = W2_BLOCKS * BLOCK_BYTES                # 115,200
REC_WORDS = 32                                           # routing record per layer and chip (record())
LM = "model.language_model."


def bf16(t: torch.Tensor) -> torch.Tensor:
    return t.float().bfloat16().float()


def bf4(w: torch.Tensor) -> torch.Tensor:
    """A linear weight [out, in] on the BF4 grid (16 consecutive outputs of one input share an exponent), float32."""
    return bf4_grid.round_rtn(w.float()).float()


def bfp_round(w: torch.Tensor, mant_bits: int) -> torch.Tensor:
    """A linear weight [out, in] on a bfp*_b grid as tt-metal's host converter packs the engine's [in, out] tiles
    (blockfloat_common.cpp:28-48, 240-330): per input, 16 consecutive outputs share the largest biased exponent E; each element's
    24-bit mantissa (hidden bit set) is shifted right by E - e, then rounded to mant_bits bits (nearest, ties to even) and clamped;
    value = q 2^(E - 127 - (mant_bits - 1)). Zero and denormal inputs give 0."""
    out = w.shape[0]
    assert out % 16 == 0
    x = w.detach().float().reshape(out // 16, 16, -1).contiguous()
    b = x.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    e = (b >> 23) & 0xFF
    E = e.amax(dim=1, keepdim=True)
    m = torch.where(e > 0, (b & 0x7FFFFF) | (1 << 23), torch.zeros_like(b))
    m = m >> (E - e).clamp(max=63)
    shift = 24 - mant_bits
    rv, q = m & ((1 << shift) - 1), m >> shift
    tie = 1 << (shift - 1)
    q = torch.where((rv > tie) | ((rv == tie) & ((q & 1) == 1)), q + 1, q).clamp(max=(1 << mant_bits) - 1)
    val = q.double() * torch.pow(2.0, (E - 127 - (mant_bits - 1)).double())
    return (torch.where((b >> 31) == 1, -val, val)).float().reshape(w.shape)


def bf8(w: torch.Tensor) -> torch.Tensor:
    """[out, in] on the bfloat8_b grid as the engine stores it (bfp_round with 7 mantissa bits)."""
    return bfp_round(w, 7)


SHARED_DTYPES = {"bf4": (bf4, bf4), "bf4/bf8": (bf4, bf8), "bf8": (bf8, bf8), "raw": (lambda w: w.float(), lambda w: w.float())}


# LoFi (custom_mm's only fidelity, custom_mm.h:38): the multiplier takes 1 + 4 significand bits of SrcA and 1 + 6 of SrcB
# (tech_reports/matrix_engine/matrix_engine.md:64-71, written for Wormhole; Blackhole assumed the same until measured). custom_mm
# unpacks in1 (the weights) to SrcA and in0 (the activations) to SrcB (llk_unpack_AB_custom_mm.h:39-55); products of the truncated
# operands are exact in the fp32 DEST. BF4 weights (<= 3 significand bits per element) pass unchanged; bf8 and bf16 weights are cut.
LOFI_A, LOFI_B = 5, 7


def keep_bits(x: torch.Tensor, bits: int) -> torch.Tensor:
    """x with its significand truncated (toward zero) to `bits` bits, hidden bit included."""
    b = x.float().contiguous().view(torch.int32)
    return (b & -(1 << (24 - bits))).view(torch.float32)


def lofi_mv(w: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """w [N, K] @ v [K] as custom_mm computes it at LoFi (fp64 sums of the truncated operands' exact products)."""
    return (keep_bits(w, LOFI_A).double() @ keep_bits(v, LOFI_B).double()).float()


def lofi_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a [K] (activation, SrcB) @ b [K, N] (weights, SrcA) at LoFi: torch_step's mm for the streamers' custom_mm products."""
    return (keep_bits(a, LOFI_B).double() @ keep_bits(b, LOFI_A).double()).float()


def lofi_weights_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Only the weights truncated (SrcA), the activation exact: to split LoFi's error between the two operands."""
    return (a.double() @ keep_bits(b, LOFI_A).double()).float()


def cpu_quantize(w: torch.Tensor, dtype) -> torch.Tensor:
    """common.quantize without ttnn's host converter (it opens the cluster): a [.., N] matrix on the bfloat8_b / bfloat4_b grid with
    16 consecutive elements of the last dim sharing an exponent (a tile's face rows), bfp_round's algorithm."""
    import ttnn
    bits = {ttnn.bfloat8_b: 7, ttnn.bfloat4_b: 3}[dtype]
    w2 = w.float().reshape(-1, w.shape[-1])
    return bfp_round(w2.T.contiguous(), bits).T.reshape(w.shape).contiguous()


def mv(w: torch.Tensor, v: torch.Tensor, lofi: bool) -> torch.Tensor:
    return lofi_mv(w, v) if lofi else w @ v


def f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def bits_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", int(b) & 0xFFFFFFFF))[0]


# ---- routing -----------------------------------------------------------------------------------------------------------------------

def key_of(v: torch.Tensor) -> torch.Tensor:
    """bf16 values -> unsigned order keys (sampling.hpp key_of: larger value, larger key)."""
    b = v.float().bfloat16().view(torch.int16).to(torch.int64) & 0xFFFF
    return torch.where((b & 0x8000) != 0, (~b) & 0xFFFF, b | 0x8000)


def q16(b: int) -> int:
    """bf16 bits -> Q16.16 (sampling.hpp q16)."""
    e = (b >> 7) & 0xFF
    if e == 0:
        return 0
    m = (b & 0x7F) | 0x80
    shift = e - 118
    v = (m << 22 if shift > 22 else m << shift) if shift >= 0 else (0 if shift < -31 else m >> -shift)
    return -v if b & 0x8000 else v


def exp_q16(d: int) -> int:
    """exp(d) in Q16 for d <= 0 in Q16 (sampling.hpp exp_q16, the same integer steps)."""
    t = (d * 94548) >> 16
    n = t >> 16
    f = t & 0xFFFF
    p = 87
    for c in (630, 3638, 15743, 45426, 65536):
        p = c + ((p * f) >> 16)
    return 0 if n <= -31 else p >> -n


def f32_key(b: int) -> int:
    """fp32 bits -> unsigned order key (larger value, larger key; the fp32 analogue of sampling.hpp key_of)."""
    return (b | 0x80000000) if not (b & 0x80000000) else (~b & 0xFFFFFFFF)


def f32_of_key(k: int) -> int:
    return (k & 0x7FFFFFFF) if (k & 0x80000000) else (~k & 0xFFFFFFFF)


def q16_f32(b: int) -> int:
    """fp32 bits -> Q16.16 (|x| < 2^14; truncated toward zero), the hub's integer conversion."""
    e = (b >> 23) & 0xFF
    if e == 0:
        return 0
    m = (b & 0x7FFFFF) | 0x800000
    shift = e - 134                                       # value = m 2^(e - 150), in Q16 m 2^(e - 134)
    v = (m << min(shift, 7)) if shift >= 0 else (0 if shift < -31 else m >> -shift)
    return -v if b & 0x80000000 else v


def bf16_bits(v: float) -> int:
    return int(torch.tensor([v]).bfloat16().view(torch.int16).item()) & 0xFFFF


def u_to_f32_bits(v: int, frac: int) -> int:
    """v / 2^frac (v >= 0, an integer) as fp32 bits with the significand truncated to 24 bits: the hub's integer conversion (the
    data-movement cores have no FPU)."""
    if v <= 0:
        return 0
    msb = v.bit_length() - 1
    mant = v >> (msb - 23) if msb > 23 else v << (23 - msb)
    return ((msb - frac + 127) << 23) | (mant & 0x7FFFFF)


def hub_weight_bits(logit_bits: list[int], fp32: bool = True) -> list[int]:
    """The hub's renormalized top-k weights (mlp_hub.cpp route_phase) as fp32 bits, from the selected logits' bits (fp32, or bf16 with
    fp32=False), largest first: e_k = exp_q16(max(-64, q16(l_k) - q16(l_0))) (Q16), w_k = (e_k floor(2^62 / sum e)) >> 32 (Q30: one
    division, within 1 of floor(e_k 2^30 / sum e)), then u_to_f32_bits(w_k, 30)."""
    q = [q16_f32(b) if fp32 else q16(b) for b in logit_bits]
    e = [exp_q16(max(-(64 << 16), x - q[0])) for x in q]
    inv = (1 << 62) // sum(e)
    return [u_to_f32_bits((x * inv) >> 32, 30) for x in e]


def hub_gate_bits(logit_bits: int, fp32: bool = True) -> int:
    """The hub's shared-expert gate, sigmoid of the gate logit (fp32 bits, or bf16 with fp32=False), as fp32 bits (hub_gate_bits_q16)."""
    return hub_gate_bits_q16(q16_f32(logit_bits) if fp32 else q16(logit_bits))


def hub_gate_bits_q16(g: int) -> int:
    """sigmoid of a Q16 gate logit g as fp32 bits: e = exp_q16(-|g|) (|g| capped at 64), s = 2^32 / (2^16 + e) for g >= 0, else
    e 2^16 / (2^16 + e) (Q16), then u_to_f32_bits(s, 16)."""
    e = exp_q16(-min(abs(g), 64 << 16))
    s = ((1 << 32) // (65536 + e)) if g >= 0 else ((e << 16) // (65536 + e))
    return u_to_f32_bits(s, 16)


def hub_weights_q16(logits: torch.Tensor, fp32: bool = True) -> torch.Tensor:
    bits = [f32_bits(float(v)) if fp32 else bf16_bits(float(v)) for v in logits]
    return torch.tensor([bits_f32(b) for b in hub_weight_bits(bits, fp32)])


def hub_sigmoid_q16(logit: float, fp32: bool = True) -> float:
    return bits_f32(hub_gate_bits(f32_bits(logit) if fp32 else bf16_bits(logit), fp32))


@dataclass
class Routing:
    ids: torch.Tensor        # [k] long, global expert ids, largest logit first
    logits: torch.Tensor     # [k] float, bf16 values
    weights: torch.Tensor    # [k] float, sum 1
    gate: float              # sigmoid of the shared-expert gate logit

    def local(self, chip: int) -> list[tuple[int, float]]:
        """(local expert index, weight) of the selected experts chip owns, in routing order."""
        return [(int(e) - PER_CHIP * chip, float(w)) for e, w in zip(self.ids, self.weights) if int(e) // PER_CHIP == chip]


def router_logits(h: torch.Tensor, layer: "MoeLayer", math: str = "exact", logit_dtype: str = "fp32") -> torch.Tensor:
    """The 512 router logits and the shared gate's logit ([513]) as the device computes them: exact (fp64 sums of the bf16 products,
    rounded once to fp32: HiFi4, or an exact split), lofi (custom_mm on the bf16 weights), split (custom_mm on W_hi + W_lo, the
    weights cut into two 5-bit parts: exact weights, the activation still at 7 bits), bf8 (bf8 weights through custom_mm); fp32 values,
    or rounded to bf16 with logit_dtype="bf16"."""
    hb = bf16(h[:H])
    w = torch.cat([layer.router, layer.shared_gate[None]])
    if math == "exact":
        out = (w.double() @ hb.double()).float()
    elif math == "lofi":
        out = lofi_mv(w, hb)
    elif math == "split":
        hi = keep_bits(w, LOFI_A)
        out = lofi_mv(hi, hb) + lofi_mv(w - hi, hb)
    elif math == "bf8":
        gpad = torch.zeros(16, H)
        gpad[0] = layer.shared_gate
        out = lofi_mv(torch.cat([bf8(layer.router), bf8(gpad)[:1]]), hb)
    else:
        raise ValueError(math)
    return bf16(out) if logit_dtype == "bf16" else out


def route(h: torch.Tensor, layer: "MoeLayer", topk: int = TOPK, q16_weights: bool = False, math: str = "exact",
          logit_dtype: str = "fp32") -> Routing:
    all_logits = router_logits(h, layer, math, logit_dtype)
    logits = all_logits[:NE]
    keys = key_of(logits) if logit_dtype == "bf16" else torch.tensor([f32_key(f32_bits(float(v))) for v in logits])
    order = torch.argsort(-keys, stable=True)[:topk]                   # ties: the smaller id first
    sel = logits[order]
    fp32 = logit_dtype != "bf16"
    if q16_weights:
        w = hub_weights_q16(sel, fp32)
    else:
        e = torch.exp(sel.double() - sel.double().max())
        w = (e / e.sum()).float()
    gl = float(all_logits[NE])
    gate = hub_sigmoid_q16(gl, fp32) if q16_weights else float(torch.sigmoid(torch.tensor(gl)))
    return Routing(order.long(), sel, w, gate)


def fixed_routing(ids, weights=None, gate: float = 0.5) -> Routing:
    ids = torch.as_tensor(ids, dtype=torch.long)
    w = torch.full((len(ids),), 1.0 / max(len(ids), 1)) if weights is None else torch.as_tensor(weights, dtype=torch.float32)
    return Routing(ids, torch.zeros(len(ids)), w, gate)


def record(r: Routing, chip: int) -> list[int]:
    """The routing record a chip's streamers read for one layer (REC_WORDS uint32 words):
      [0] n = experts of this chip, [1] the shared-expert gate (fp32 bits), [2 + k] local index of the k-th (k < n),
      [12 + k] its weight (fp32 bits), [22 + k] its global id (debug); the rest 0."""
    loc = r.local(chip)
    w = [0] * REC_WORDS
    w[0] = len(loc)
    w[1] = f32_bits(r.gate)
    for k, (e, wt) in enumerate(loc):
        w[2 + k], w[12 + k], w[22 + k] = e, f32_bits(wt), e + PER_CHIP * chip
    return w


# ---- weights -----------------------------------------------------------------------------------------------------------------------

@dataclass
class MoeLayer:
    """One layer's MoE weights in checkpoint orientation, on the device's grids. Experts are made on first use and cached."""
    router: torch.Tensor                     # [512, 2560] bf16 values
    shared_gate: torch.Tensor                # [2560] bf16 values
    shared: dict                             # gate [640, 2560], up [640, 2560], down [2560, 640], bf8 grid (SHARED_DTYPES)
    make_expert: Callable[[int], tuple]      # id -> (gate_up [1280, 2560], down [2560, 640]), BF4 grid
    _cache: dict | None = None

    def expert(self, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._cache is None:
            self._cache = {}
        if e not in self._cache:
            self._cache[e] = self.make_expert(e)
        return self._cache[e]


def random_layer(seed: int, router_scale: float = 2.0) -> MoeLayer:
    """Random weights at the scales of the engine's random_weights (model.py:473-513): logits ~ N(0, router_scale^2) for a unit-rms h."""
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    router = bf16(rn(NE, H) * (router_scale / math.sqrt(H)))
    shared_gate = bf16(rn(H) / math.sqrt(H))
    shared = dict(gate=bf8(rn(I, H) / math.sqrt(H)), up=bf8(rn(I, H) / math.sqrt(H)), down=bf8(rn(H, I) * (0.5 / math.sqrt(I))))

    def make(e: int):
        ge = torch.Generator().manual_seed(seed * 100_003 + e + 1)
        return (bf4(torch.randn(2 * I, H, generator=ge) / math.sqrt(H)), bf4(torch.randn(H, I, generator=ge) * (0.5 / math.sqrt(I))))

    return MoeLayer(router, shared_gate, shared, make)


class PackMoe:
    """Layer i's MoE tensors from Strata's pack (tt/quant/pack_source.py), dequantized on the host; experts one at a time."""

    def __init__(self, pack_dir: str, tier: str = "Q2_0"):
        import pack_source
        self._ps = pack_source
        self.pack = pack_source.Pack.from_dir(pack_dir, tier)

    def get(self, name: str, lead=None) -> torch.Tensor:
        return torch.from_numpy(self._ps.build(self.pack, name, lead))

    def layer(self, i: int, shared_dtype: str = "bf8") -> MoeLayer:
        """shared_dtype: the grid of the shared expert, gate|up / down (SHARED_DTYPES; "raw" = the pack's values unrounded)."""
        p = f"{LM}layers.{i}.mlp."
        gu, dn = SHARED_DTYPES[shared_dtype]
        shared = dict(gate=gu(self.get(p + "shared_expert.gate_proj.weight")), up=gu(self.get(p + "shared_expert.up_proj.weight")),
                      down=dn(self.get(p + "shared_expert.down_proj.weight")))

        def make(e: int):
            # (bf16 first, as the demo's BF4 cache of the pack holds them: its converter takes the pack's values as bf16. Rounding the
            # fp32 values straight to BF4 differs on ~0.6% of the weights by one BF4 step; measured 2026-12-05, layer 0 expert 325:
            # the cache decoded equals bf4(bf16(x)) everywhere, bf4(x) on 20,701 of 3,276,800 gate|up and 10,486 of 1,638,400 down
            # values, tt/tools/expert_cs_cache.py check --pack)
            return (bf4(bf16(self.get(p + "experts.gate_up_proj", (e, e + 1))[0])),
                    bf4(bf16(self.get(p + "experts.down_proj", (e, e + 1))[0])))

        return MoeLayer(bf16(self.get(p + "gate.weight")), bf16(self.get(p + "shared_expert_gate.weight").reshape(-1)), shared, make)


# ---- the reference in the engine's decomposition -----------------------------------------------------------------------------------

def silu(t: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(t)


def routed_partial(h: torch.Tensor, layer: MoeLayer, r: Routing, chip: int, lofi: bool = False) -> torch.Tensor:
    """lofi: the matmuls as custom_mm computes them (LOFI_A / LOFI_B; the BF4 weights are exact, the activations lose a bit)."""
    hb = bf16(h[:H])
    y = torch.zeros(H)
    for e, w in r.local(chip):
        gu, down = layer.expert(PER_CHIP * chip + e)
        a = bf16(silu(mv(gu[:I], hb, lofi)) * mv(gu[I:], hb, lofi) * w)
        y += mv(down, a, lofi)
    return y


def shared_partial(h: torch.Tensor, layer: MoeLayer, gate: float, chip: int, lofi: bool = False) -> torch.Tensor:
    hb = bf16(h[:H])
    cols = slice(SHARED_PER_CHIP * chip, SHARED_PER_CHIP * (chip + 1))
    s = layer.shared
    a = bf16(silu(mv(s["gate"][cols], hb, lofi)) * mv(s["up"][cols], hb, lofi) * gate)
    return mv(s["down"][:, cols], a, lofi)


def moe_forward(h: torch.Tensor, layer: MoeLayer, r: Routing | None = None, shared: bool = True, q16_weights: bool = False,
                lofi: bool = False, router_math: str = "exact"):
    """(out [2560] = sum of the chips' partials (no residual), [per-chip partials], routing)."""
    r = route(h, layer, q16_weights=q16_weights, math=router_math) if r is None else r
    parts = [routed_partial(h, layer, r, c, lofi) + (shared_partial(h, layer, r.gate, c, lofi) if shared else 0) for c in range(CHIPS)]
    return sum(parts), parts, r


# ---- the demo's ring geometry (docs/tt/resident-r3-moe.md section 1) ---------------------------------------------------------------

def w2_k_order(role: int) -> list[int]:
    """Intermediate tiles in the K order of role r's W2 blocks: chunks r, r - 1, ..., r - 7 (mod 8), each ascending
    (moe_compute_utils.py:785-805 core_chunk_order)."""
    out = []
    for j in range(RING):
        c = (role - j) % RING
        out += list(range(FIRST[c], FIRST[c] + COLS[c]))
    return out


def act_offset(dst: int, src: int) -> int:
    """Where role src's activation tiles go in role dst's rotated activation vector (section 5.4: per-destination offsets)."""
    return w2_k_order(dst).index(FIRST[src])


def w01_blocks(role: int) -> list[tuple[int, int, str, int]]:
    """Role r's W0/W1 blocks in the order the kernel streams them: (ring shard, block, kind, index), kind 'pair' with its K block
    kb (10 K tiles, ct 4: [G_c, U_c, G_c+1, U_c+1] rows) or 'half' with its quarter h (20 K tiles, ct 2: [G_c', U_c'] rows) of the
    odd column. An even role reads the half blocks 2 and 3 from the next shard (section 1.3; dm0.cpp:292-355 reads across banks
    the same way)."""
    if role % 2 == 0:
        return ([(role, kb, "pair", kb) for kb in range(8)] + [(role, 8 + h, "half", h) for h in range(2)]
                + [(role + 1, h, "half", 2 + h) for h in range(2)])
    return [(role, 2 + kb, "pair", kb) for kb in range(8)]


W2_ITERS = ((0, 4, (0, 1)), (4, 4, (2, 3)), (8, 2, (4,)))   # (first output tile of the role's 10, width, blocks)


def ring_order_of(assignment) -> tuple[int, ...]:
    """DRAM bank ids in ring position order: banks sorted by their worker core's (y, x), descending (moe_compute_utils.cpp:412-421;
    bf4.py:408-416). `assignment[bank]` is that bank's worker core (logical)."""
    xy = [(int(c.x), int(c.y)) for c in assignment]
    return tuple(sorted(range(len(xy)), key=lambda b: (xy[b][1], xy[b][0]), reverse=True))


# ---- block-level emulator of the planned kernels (one chip, one streamer per bank) ---------------------------------------------

def _tiles(block: torch.Tensor) -> torch.Tensor:
    """[320, 128] block -> [10, 4, 32, 32] tiles (row i, column j)."""
    return block.float().reshape(10, 32, 4, 32).permute(0, 2, 1, 3)


def _as_kt(block: torch.Tensor, ct: int) -> torch.Tensor:
    """A block's 40 tiles row-major (custom_mm reads in1 tile 4 i + j) as [kt, ct, 32, 32]."""
    return _tiles(block).reshape(40 // ct, ct, 32, 32)


def _mm(vec_tiles: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """sum_k vec_tiles[k] (32) @ w[k, j] (32 x 32) -> [ct, 32]."""
    return torch.einsum("ki,kjio->jo", vec_tiles.double(), w.double()).float()


def emulate_chip(h: torch.Tensor, w01: torch.Tensor, w2: torch.Tensor, local: list[tuple[int, float]]) -> torch.Tensor:
    """The routed partial of one chip as the planned kernels compute it, block by block, from the packed tensors of that chip:
    w01 [8, 1, E, 10, 320, 128], w2 [8, 1, E, 5, 320, 128] (pack_routed's layout). local: (local expert, weight) pairs."""
    hb = bf16(h[:H]).reshape(HT, 32)
    act = {}                                                              # (expert k, intermediate tile) -> bf16 [32]
    for r in range(RING):
        for k, (e, w) in enumerate(local):
            dst = torch.zeros(6, 32, dtype=torch.float64)
            for shard, blk, kind, idx in w01_blocks(r):
                b = w01[shard, 0, e, blk]
                if kind == "pair":
                    dst[0:4] += _mm(hb[10 * idx: 10 * idx + 10], _as_kt(b, 4))
                else:
                    dst[4:6] += _mm(hb[20 * idx: 20 * idx + 20], _as_kt(b, 2))
            pairs = [(0, 1), (2, 3)] + ([(4, 5)] if r % 2 == 0 else [])
            for t, (gi, ui) in enumerate(pairs):
                g, u = dst[gi].float(), dst[ui].float()
                act[(k, FIRST[r] + t)] = bf16(silu(g) * u * w)
    y = torch.zeros(HT, 32, dtype=torch.float64)
    for r in range(RING):
        order = w2_k_order(r)
        for first, width, blocks in W2_ITERS:
            for k, (e, _) in enumerate(local):
                a = torch.stack([act[(k, t)] for t in order])               # role r's rotated activation of expert k
                for n, blk in enumerate(blocks):
                    kt = 40 // width
                    y[W2_OUT * r + first: W2_OUT * r + first + width] += _mm(a[n * kt: (n + 1) * kt], _as_kt(w2[r, 0, e, blk], width))
    return y.reshape(-1).float()


# ---- host builders -----------------------------------------------------------------------------------------------------------------

def mcu():
    """ttnn.experimental.moe_compute_utils (the demo's packer, bf4.py:49-61). Without ttnn loaded, loaded from its file with a stub
    ttnn holding only TILE_SIZE, which is all the packers use (moe_compute_utils.py:589-817)."""
    if "ttnn" in sys.modules:
        import ttnn.experimental.moe_compute_utils as m
        return m
    path = paths.TT_METAL / "ttnn" / "ttnn" / "_experimental" / "moe_compute_utils.py"
    stub = types.ModuleType("ttnn")
    stub.TILE_SIZE = 32
    sys.modules["ttnn"] = stub
    try:
        spec = importlib.util.spec_from_file_location("_r3_moe_compute_utils", path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        del sys.modules["ttnn"]
    return m


def ring_maps(m=None):
    """(w0_w1 shard map, w2 shard map) for 2560 / 640 on the 8-bank ring (bf4.py:725-741 ring_shard_maps)."""
    m = m or mcu()
    w01 = [m._shard_tiles(NT, c, RING) for c in range(RING)]
    gpc = -(-(-(-HT // RING)) // m.W2_TILES_PER_A2A_ITER_W)
    w2 = []
    for c in range(RING):
        t = m._w2_shard_tiles(HT, c, NT, RING)
        w2.append((t - (gpc - 1) * m.W2_TILES_PER_A2A_ITER_W, gpc * m.W2_TILES_PER_A2A_ITER_W - t))
    return w01, w2


def pack_routed(layer: MoeLayer, E: int, fill: dict[int, list[int]] | None = None, m=None):
    """The routed experts of one layer packed as the demo packs them (bf4.py:808-881), for E local experts per chip: host bf16
    tensors w01 [8, 1, 4 E, 10, 320, 128] and w2 [8, 1, 4 E, 5, 320, 128], chip c's experts at dim 2 [c E, c E + E) (the demo's
    ShardTensor2dMesh(dims=(None, 2)) split). Local expert e of chip c is global expert 128 c + e. fill: per chip the local indices to
    fill (default all E); the others are zero (the device test only needs the experts it routes to)."""
    m = m or mcu()
    w01_map, w2_map = ring_maps(m)
    out01 = torch.zeros(RING, 1, CHIPS * E, W01_BLOCKS, 320, 128, dtype=torch.bfloat16)
    out2 = torch.zeros(RING, 1, CHIPS * E, W2_BLOCKS, 320, 128, dtype=torch.bfloat16)
    for c in range(CHIPS):
        want = range(E) if fill is None else fill.get(c, [])
        if not want:
            continue
        gate = torch.zeros(1, E, H, I, dtype=torch.bfloat16)
        up = torch.zeros(1, E, H, I, dtype=torch.bfloat16)
        down = torch.zeros(1, E, I, H, dtype=torch.bfloat16)
        for e in want:
            gu, dn = layer.expert(PER_CHIP * c + e)
            gate[0, e], up[0, e], down[0, e] = gu[:I].T.bfloat16(), gu[I:].T.bfloat16(), dn.T.bfloat16()
        p01 = m.prepare_w0_w1_tensor_for_moe_compute(gate, up, 1, E, H, I, w01_map)
        p2 = m.prepare_w2_tensor_for_moe_compute(down, 1, E, I, H, w2_map, w01_map)
        assert tuple(p01.shape) == (RING, 1, E, W01_BLOCKS, 320, 128) and tuple(p2.shape) == (RING, 1, E, W2_BLOCKS, 320, 128), (p01.shape, p2.shape)
        out01[:, :, c * E:(c + 1) * E] = p01
        out2[:, :, c * E:(c + 1) * E] = p2
    return out01, out2


def chip_slice(t: torch.Tensor, chip: int, E: int) -> torch.Tensor:
    return t[:, :, chip * E:(chip + 1) * E]


# ---- the column split (P1 MoE balance, docs/tt/moe-balance-plan.md §3, §4.1; tt/slab/bf4_layout.py cs_*) ---------------------------
# Chip c holds intermediate tiles [5 c, 5 c + 5) of every expert; ring position b holds K tiles [10 b, 10 b + 10) of W01 and outputs
# [10 b, 10 b + 10) of W2. The tensors keep the packed shapes: BL.cs_tensors(*pack_routed(...)) uploads with upload_routed as the
# demo's; BL.cs_pieces reads a chip's back as its banks hold them.

def emulate_chip_cs(h: torch.Tensor, w01c: torch.Tensor, w2c: torch.Tensor, experts: list[tuple[int, float]]) -> torch.Tensor:
    """Chip c's K-quarter of the routed output under the column split, as §4.1 plans it, from its tensors (BL.cs_tensors' chip_slice):
      W01, bank b, per expert: [G, U] of the chip's 5 columns over K tiles [10 b, 10 b + 10), fp32 (10 row tiles, one DEST);
      owner: the 8 banks' partials summed in fp32 in bank order; a = bf16(silu(g) u w) (5 tiles);
      W2, bank b: outputs [10 b, 10 b + 10) = sum over the experts of a (5 K tiles) x the piece's W2 rows, one DEST.
    experts: (global id, weight), every expert of the step (the same list on every chip). Returns [2560]."""
    p01, p2 = BL.cs_pieces(w01c, w2c)
    return emulate_pieces_cs(h, p01, p2, experts)


def emulate_pieces_cs(h: torch.Tensor, p01: torch.Tensor, p2: torch.Tensor, experts: list[tuple[int, float]]) -> torch.Tensor:
    """emulate_chip_cs on a chip's pieces (BL.cs_pieces' form, [8, n, 100 | 50, 32, 32]); experts: (index into n, weight)"""
    hb = bf16(h[:H]).reshape(HT, 32)
    kb, cs = BL.CS_W01_ROWS, BL.CS_COLS
    acts = []
    for g, w in experts:
        s = None
        for b in range(RING):
            part = _mm(hb[kb * b: kb * b + kb], p01[b, g].reshape(kb, 2 * cs, 32, 32))   # [10, 32]: G c0, U c0, ..., G c4, U c4
            s = part if s is None else s + part
        acts.append(bf16(silu(s[0::2]) * s[1::2] * w))                                   # [5, 32]
    y = torch.zeros(HT, 32, dtype=torch.float64)
    for b in range(RING):
        for (g, _), a in zip(experts, acts):
            y[W2_OUT * b: W2_OUT * b + W2_OUT] += _mm(a, p2[b, g].reshape(cs, W2_OUT, 32, 32))
    return y.reshape(-1).float()


def routed_quarter(h: torch.Tensor, layer: MoeLayer, r: Routing, chip: int, lofi: bool = False) -> torch.Tensor:
    """The reference of chip's K quarter: every expert of the step, its intermediate columns [160 chip, 160 chip + 160) only (the
    activations are routed_partial's, sliced). The four quarters sum to the four chips' routed_partial."""
    hb = bf16(h[:H])
    cols = slice(SHARED_PER_CHIP * chip, SHARED_PER_CHIP * (chip + 1))
    y = torch.zeros(H)
    for e, w in zip(r.ids.tolist(), r.weights.tolist()):
        gu, down = layer.expert(int(e))
        a = bf16(silu(mv(gu[:I], hb, lofi)) * mv(gu[I:], hb, lofi) * w)
        y += mv(down[:, cols], a[cols], lofi)
    return y


def record_rows_cs(rs: list) -> list[int]:
    """The routing record under the column split (§4.1 step 1), the same on every chip: record_rows' layout (rec_layout) with every
    expert of the step, the union of the rows (row 0's in its order, then each later row's new ones), the global id in both the index
    and the debug slot (the column-split tensors index experts globally). One row: record()'s words [0] n, [1] gate, [2 + k] id,
    [12 + k] weight, [22 + k] id."""
    lay = rec_layout(len(rs))
    w = [0] * lay["words"]
    order, wts = [], {}
    for r, rt in enumerate(rs):
        for e, wt in zip(rt.ids.tolist(), rt.weights.tolist()):
            if e not in wts:
                order.append(e)
                wts[e] = [0.0] * len(rs)
            wts[e][r] = float(wt)
    assert len(order) <= lay["max"], len(order)
    w[0] = len(order)
    for r, rt in enumerate(rs):
        w[lay["gate"][r]] = f32_bits(rt.gate)
    for k, e in enumerate(order):
        w[lay["ids"] + k] = w[lay["gid"] + k] = int(e)
        for r, wt in enumerate(wts[e]):
            w[lay["w"][r] + k] = f32_bits(wt) if wt else 0
    return w


def router_matrix(layer: MoeLayer) -> torch.Tensor:
    """The router as an engine matrix [K = 2560, 544] (bf16 values): columns 0..511 the experts' logits, column 512 the shared
    expert's gate logit, the rest zero (17 column tiles; replicated on every chip, section 5.2 phase 1)."""
    w = torch.zeros(H, NE + 32)
    w[:, :NE] = layer.router.T
    w[:, NE] = layer.shared_gate
    return w


def shared_tiles(layer: MoeLayer, chip: int) -> dict:
    """Chip c's unpadded shared-expert slice (section 5.5) as custom_mm blocks (row-major [kt][ct] tiles, each [32, 32] of K x N):
      gu[i]  for intermediate tile i (0..4): 4 blocks of [20 K x 2 (G_i, U_i)] (the routed half blocks' format), K quarter q in block q;
      down[r] for ring role r: its outputs [10 r, 10 r + 10) over K = the 5 tiles: [5 K x 4] twice and [5 K x 2] (W2_ITERS's widths).
    Values on the shared expert's grid (bf8, layer.shared)."""
    cols = slice(SHARED_PER_CHIP * chip, SHARED_PER_CHIP * (chip + 1))
    s = layer.shared
    g, u = s["gate"][cols].T, s["up"][cols].T                       # [2560, 160] K x N
    d = s["down"][:, cols].T                                         # [160, 2560] K x N
    t = lambda m, k, n: m[32 * k: 32 * k + 32, 32 * n: 32 * n + 32]  # noqa: E731
    gu = []
    for i in range(SHARED_PER_CHIP // 32):
        gu.append([torch.stack([t(g if j == 0 else u, 20 * q + kk, i) for kk in range(20) for j in range(2)]) for q in range(4)])
    down = []
    for r in range(RING):
        blocks = []
        for first, width, _ in W2_ITERS:
            blocks.append(torch.stack([t(d, kk, W2_OUT * r + first + j) for kk in range(SHARED_PER_CHIP // 32) for j in range(width)]))
        down.append(blocks)
    return dict(gu=gu, down=down)


def emulate_shared(h: torch.Tensor, st: dict, gate: float) -> torch.Tensor:
    """The shared slice's partial from shared_tiles' blocks (what the kernels will compute): [2560]."""
    hb = bf16(h[:H]).reshape(HT, 32)
    a = []
    for blocks in st["gu"]:
        acc = torch.zeros(2, 32, dtype=torch.float64)
        for q, b in enumerate(blocks):
            acc += _mm(hb[20 * q: 20 * q + 20], b.reshape(20, 2, 32, 32))
        a.append(bf16(silu(acc[0].float()) * acc[1].float() * gate))
    a = torch.stack(a)
    y = torch.zeros(HT, 32, dtype=torch.float64)
    for r in range(RING):
        for (first, width, _), b in zip(W2_ITERS, st["down"][r]):
            y[W2_OUT * r + first: W2_OUT * r + first + width] += _mm(a, b.reshape(5, width, 32, 32))
    return y.reshape(-1).float()


# ---- slices 2 and 3 (planned): the shared expert and the router on the bank's other cores -------------------------------------
# The cores of the bank of ring role r (j = the streamer's slot in its bank):
#   j0  the MoE core (slice 1): role r's routed experts; its W2 also accumulates the shared expert's down blocks of its outputs
#       (in0 = the 5 shared activation tiles at cb_moe_act tiles SHARED_ACT .., natural order on every role)
#   j1  r < 5: shared-expert column r of this chip (gate | up over K: 4 half-format blocks [20 K x 2], bf8), a = silu(g) * u * gate,
#       one tile to every MoE core; r == GATE_ROLE: the router's gate column tile (w_sg in column 0)
#   j2, j3  router units (slice 3, the TP router below): a K quarter of one of this chip's 4 expert column tiles
# The hubs merge the lists, exchange them over the fabric, compute the weights and the gate (hub_weight_bits, hub_gate_bits_q16), and
# multicast each chip's record (record()) and a route semaphore.
SHARED_COLS = SHARED_PER_CHIP // 32          # 5
GATE_ROLE = 5
SHARED_ACT = 10 * 20                          # the shared activation's first tile in cb_moe_act (after kMoeMax routed experts)
TILE_B8, TILE_B16 = 1088, 2048
SHARED_COPY_TILES = 4 * 40 + 20 + 20 + 12     # per bank and layer copy: column r's gate|up blocks (zeros for r >= 5), the down blocks (padded to 4)
ROUTER_KQ = 20                                # K tiles of a router unit (a K quarter)
ROUTER_COLS = NE // 32 // CHIPS               # a chip's expert column tiles (4: its 128 experts)
ROUTER_COPY_TILES = 3 * ROUTER_KQ             # per bank and layer copy: the j2 unit's tiles, the j3 unit's, the gate quarter (GATE_ROLE)


def router_unit_of(role: int, j: int):
    """Core j of role's bank in the TP router: (kind, column t, K quarter q). j2 / j3 = unit u = 2 role + j - 2 of column u // 4, quarter
    u % 4 ('owner' for quarter 0, else 'partner'); j1 of GATE_ROLE: ('gate', ROUTER_COLS, the chip's index as quarter); else None."""
    if j in (2, 3):
        t, q = divmod(2 * role + j - 2, 4)
        return ("owner" if q == 0 else "partner", t, q)
    if j == 1 and role == GATE_ROLE:
        return ("gate", ROUTER_COLS, None)
    return None


def shared_bank_stream(lays: list, chip: int, role: int) -> list:
    """The bf8 tiles bank ring_order[role] holds for the shared expert, per layer copy SHARED_COPY_TILES: [gate|up blocks of column
    role (4 x 40 tiles, [20 K x 2] row-major), or zeros] [down blocks of role's outputs: [5 K x 4], [5 K x 4], [5 K x 2]] [2 pad tiles]."""
    z = torch.zeros(32, 32)
    out = []
    for lay in lays:
        st = shared_tiles(lay, chip)
        gu = [t for b in st["gu"][role] for t in b] if role < SHARED_COLS else [z] * 160
        dn = [t for b in st["down"][role] for t in b]
        out += gu + dn + [z] * (SHARED_COPY_TILES - len(gu) - len(dn))
    return out


def router_bank_stream(lays: list, role: int, chip: int) -> list:
    """The bf16 tiles chip's bank ring_order[role] holds for the TP router, per layer copy ROUTER_COPY_TILES: the j2 unit's ROUTER_KQ
    K tiles (column ROUTER_COLS chip + t, K tiles ROUTER_KQ q ..), the j3 unit's, then on GATE_ROLE the gate column's K quarter `chip`
    (zeros elsewhere)."""
    z = torch.zeros(32, 32)
    tile = lambda w, k, col: w[32 * k: 32 * k + 32, 32 * col: 32 * col + 32]  # noqa: E731
    out = []
    for lay in lays:
        w = router_matrix(lay)
        for j in (2, 3):
            _, t, q = router_unit_of(role, j)
            out += [tile(w, k, ROUTER_COLS * chip + t) for k in range(ROUTER_KQ * q, ROUTER_KQ * (q + 1))]
        gq = range(ROUTER_KQ * chip, ROUTER_KQ * (chip + 1))
        out += [tile(w, k, NE // 32) for k in gq] if role == GATE_ROLE else [z] * ROUTER_KQ
    return out


def _merge(lists: list, k: int = 32):
    """sampling.hpp merge: the top k of the lists (larger key, then smaller index)."""
    head = [0] * len(lists)
    keys, ids = [], []
    for _ in range(k):
        best = None
        for s, (lk, li) in enumerate(lists):
            if head[s] == k:
                continue
            c = (lk[head[s]], li[head[s]])
            if best is None or c[0] > best[0] or (c[0] == best[0] and c[1] < best[1]):
                best, bs = c, s
        keys.append(best[0])
        ids.append(best[1])
        head[bs] += 1
    return keys, ids


# ---- slice 3: the router on device, split over the chips (the TP router). The words below are the L1 layouts the kernels use. --------
# Per layer l (MoE half), on chip c, after the hub's multicast of x and every streamer's h = rmsnorm(x):
#  1. router units (router_unit_of): j2 / j3 of role r = unit u = 2 r + j - 2: column tile ROUTER_COLS c + t (t = u // 4), K quarter
#     q = u % 4: h's K tiles ROUTER_KQ q .. (bf16; at the router's fidelity: HiFi2 = the activation cut to 7 bits, the bf16 weights
#     exact: router_act) . the unit's ROUTER_KQ bf16 tiles (prefetched into ring 2 during the mixer half) -> one fp32 32 x 32 tile (row 0)
#  2. partners (q > 0): their writer sends row 0 (face 0 row 0, face 1 row 0) into the owner's partial page q - 1 and counts on its
#     sem_rpart; the owner (q = 0): its compute adds the three to its own in fp32 on the SFPU ((p0 + p1) + p2) + p3 (combine_partials)
#  3. the owner's writer: its 32 logits' top ROUTE_K by packed key (packed_key: one 32-bit compare, the id in the key) -> the hub's
#     local slot t (owner_list_words); the gate core (j1 of GATE_ROLE: the gate column's K quarter c) -> slot ROUTER_COLS (its partial's
#     fp32 bits); one count each on the hub's route semaphore
#  4. the hub (after finishing round 2 l): its local slots as they come (a count word each), the 4 lists merged one by one -> its exchange
#     entry (hub_chip_entry: keys, ids, the gate partial in Q16) at parity l & 1, sent to every other hub over the fabric (one fused write
#     + count each way, into the receiver's word for this chip); the other chips' entries merged one by one as they come -> the global top
#     ROUTE_K (merging is associative here: larger key, then smaller id); the record (hub_tp_record) in two phases into every streamer's
#     record page l: words 0..11 (n, the local ids) and route = l + 1, then the whole record with the weights (hub_weight_bits of the
#     keys) and the gate (hub_gate_bits_q16 of the summed Q16 partials) and route_w = l + 1
#  5. MoE / shared cores: the reader waits for route >= l + 1, pushes cb_moe_rec page l, streams the experts; the writer waits for
#     route_w >= l + 1 and hands its compute one cb_moe_recw page before the first weight (or the gate) is read
# The records of fixed mode (slices 1, 2: read from DRAM by the reader) keep the same layout (record()).
ROUTE_K = TOPK                                 # entries per list (a column's top 10 suffices for the global top 10)
ROUTE_LIST_WORDS = 2 * ROUTE_K                 # keys (packed, descending), then ids
ROUTE_LOCAL = ROUTER_COLS + 1                  # the hub's local slots: the 4 owners' lists, the gate partial
XCH_WORDS = 24                                 # an exchange entry: ROUTE_K keys, ROUTE_K ids, the gate partial (Q16), 3 pad words


def router_act(h: torch.Tensor, fidelity: str = "HiFi2") -> torch.Tensor:
    """h as the router's matmul multiplies it: bf16, cut to 7 significand bits at HiFi2 (SrcB's high phase only; the bf16 weights in SrcA
    are exact over its two phases); HiFi4 exact."""
    hb = bf16(h[:H])
    if fidelity == "HiFi4":
        return hb
    if fidelity == "HiFi2":
        return keep_bits(hb, LOFI_B)
    raise ValueError(fidelity)


def router_partial(h: torch.Tensor, tiles: list, k0: int, fidelity: str = "HiFi2") -> torch.Tensor:
    """A router unit's row: router_act(h)'s K tiles k0 .. k0 + ROUTER_KQ . its ROUTER_KQ tiles (fp64 sums, rounded to fp32): [32]."""
    a = router_act(h, fidelity).reshape(HT, 32).double()[k0: k0 + len(tiles)]
    return torch.einsum("ki,kio->o", a, torch.stack(tiles).double()).float()


def combine_partials(parts: list) -> torch.Tensor:
    """The owner's fp32 sum of its column's quarters, in the SFPU's order ((p0 + p1) + p2) + p3."""
    s = parts[0].float().clone()
    for p in parts[1:]:
        s = s + p.float()
    return s


def packed_key(bits: int, c: int) -> int:
    """The order key of a router logit in its column (c = 0..31): f32_key with its low 5 bits replaced by 31 - c, so one unsigned compare
    ranks two logits (equal 27-bit keys: the smaller c first) and the key carries the expert's column."""
    return (f32_key(bits) & 0xFFFFFFE0) | (31 - c)


def owner_list_words(logit_bits: list, tile: int) -> list:
    """An owner's list (ROUTE_LIST_WORDS words): its 32 logits' top ROUTE_K packed keys, descending, then the global ids
    32 tile + 31 - (key & 31). The writer keeps them in registers, a branchless bubble per key (owner_bubble_words)."""
    pk = sorted((packed_key(b, c) for c, b in enumerate(logit_bits)), reverse=True)[:ROUTE_K]
    return pk + [32 * tile + 31 - (k & 31) for k in pk]


def owner_bubble_words(logit_bits: list, tile: int) -> list:
    """owner_list_words as the writer computes it: r[0..9] descending (0 = empty); a key above r[9] bubbles down, max / min per slot."""
    r = [0] * ROUTE_K
    for c, b in enumerate(logit_bits):
        x = packed_key(b, c)
        if x > r[ROUTE_K - 1]:
            for i in range(ROUTE_K):
                r[i], x = max(r[i], x), min(r[i], x)
    return r + [32 * tile + 31 - (k & 31) for k in r]


def _s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


def router_logit_words(tile_words: list) -> list:
    """The 32 logits' fp32 bits from an fp32 32 x 32 tile (faces of 16 x 16, row-major in a face): row 0."""
    return list(tile_words[0:16]) + list(tile_words[256:272])


def hub_chip_entry(slots: list) -> list:
    """The hub's exchange entry (XCH_WORDS words) from its ROUTE_LOCAL local slots: the 4 owners' lists merged (larger key, then smaller
    id) -> ROUTE_K keys, ROUTE_K ids, then the gate core's partial (slot ROUTER_COLS word 0, fp32 bits) in Q16."""
    keys, ids = _merge([(sl[:ROUTE_K], sl[ROUTE_K:]) for sl in slots[:ROUTER_COLS]], k=ROUTE_K)
    return keys + ids + [q16_f32(slots[ROUTER_COLS][0]) & 0xFFFFFFFF] + [0] * (XCH_WORDS - 2 * ROUTE_K - 1)


def hub_tp_record(entries: list, chip: int) -> list:
    """A hub's record from the CHIPS exchange entries: the global top ROUTE_K (merge), its weights (hub_weight_bits of the keys' fp32
    values), the gate (hub_gate_bits_q16 of the summed Q16 partials); this chip's record (record()'s layout)."""
    keys, ids = _merge([(e[:ROUTE_K], e[ROUTE_K:2 * ROUTE_K]) for e in entries], k=ROUTE_K)
    w = hub_weight_bits([f32_of_key(k) for k in keys])
    rec = [0] * REC_WORDS
    rec[1] = hub_gate_bits_q16(sum(_s32(e[2 * ROUTE_K]) for e in entries))
    loc = [(i - PER_CHIP * chip, wb, i) for i, wb in zip(ids, w) if i // PER_CHIP == chip]
    rec[0] = len(loc)
    for k, (e, wb, i) in enumerate(loc):
        rec[2 + k], rec[12 + k], rec[22 + k] = e, wb, i
    return rec


def emulate_routing(h: torch.Tensor, router_streams: list, fidelity: str = "HiFi2", copy: int = 0) -> tuple:
    """The TP router end to end on the L1 words. router_streams[chip][role] = router_bank_stream(.., role, chip). Per chip: every unit's
    partial (router_partial), the owners' sums (combine_partials) and lists (owner_list_words), the gate core's partial, the hub's entry
    (hub_chip_entry); then each chip's record (hub_tp_record). Returns (records per chip, the selected global ids)."""
    entries = []
    for chip in range(CHIPS):
        parts = [[None] * 4 for _ in range(ROUTER_COLS)]
        gate_bits = None
        for role in range(RING):
            st = router_streams[chip][role][copy * ROUTER_COPY_TILES:(copy + 1) * ROUTER_COPY_TILES]
            for slot, j in enumerate((2, 3)):
                _, t, q = router_unit_of(role, j)
                parts[t][q] = router_partial(h, st[slot * ROUTER_KQ:(slot + 1) * ROUTER_KQ], ROUTER_KQ * q, fidelity)
            if role == GATE_ROLE:
                gate_bits = f32_bits(float(router_partial(h, st[2 * ROUTER_KQ:], ROUTER_KQ * chip, fidelity)[0]))
        slots = [owner_list_words([f32_bits(float(v)) for v in combine_partials(parts[t])], ROUTER_COLS * chip + t)
                 for t in range(ROUTER_COLS)]
        slots.append([gate_bits] + [0] * (ROUTE_LIST_WORDS - 1))
        entries.append(hub_chip_entry(slots))
    recs = [hub_tp_record(entries, chip) for chip in range(CHIPS)]
    _, ids = _merge([(e[:ROUTE_K], e[ROUTE_K:2 * ROUTE_K]) for e in entries], k=ROUTE_K)
    return recs, ids



# ---- R7.1(b): the routing of a verify of R rows (2: the token at p, the draft at p + 1) ---------------------------------------------------
# Each row routes on its own (its own top ROUTE_K and gate); a chip's MoE cores stream the union of the rows' experts once and scale each
# row's activation by that row's weight (0 where the row did not pick the expert). The record of R rows (record_rows) generalizes
# record(): [0] n = the union's experts of this chip, [1 + r] row r's gate, then MOE_MAX R local indices, MOE_MAX R weights per row and
# MOE_MAX R global ids — R = 1 is record() word for word.
MOE_MAX = 10                                   # experts of one row on a chip (all of its top 10 at most)


def rec_layout(rows: int = 1) -> dict:
    """the word offsets of a record of `rows` rows: gate(r), ids, w(r), gid, words (record() at rows = 1: 1, 2, 12, 22)"""
    mx = MOE_MAX * rows
    ids = 1 + rows
    return dict(gate=[1 + r for r in range(rows)], ids=ids, w=[ids + mx * (1 + r) for r in range(rows)], gid=ids + mx * (1 + rows),
                max=mx, words=max(REC_WORDS, -(-(ids + mx * (2 + rows)) // 32) * 32))


def union_local(rs: list, chip: int) -> list:
    """the union of the rows' experts on chip, in order: row 0's in its routing order, then each later row's new ones in its order;
    per expert (local index, global id, [row r's weight or 0.0])"""
    out, at = [], {}
    for r, rt in enumerate(rs):
        for e, wt in rt.local(chip):
            if e not in at:
                at[e] = len(out)
                out.append([e, e + PER_CHIP * chip, [0.0] * len(rs)])
            out[at[e]][2][r] = wt
    return out


def record_rows(rs: list, chip: int) -> list[int]:
    """the routing record of len(rs) rows (rec_layout): record() of rs[0] when there is one row"""
    lay = rec_layout(len(rs))
    w = [0] * lay["words"]
    u = union_local(rs, chip)
    w[0] = len(u)
    for r, rt in enumerate(rs):
        w[lay["gate"][r]] = f32_bits(rt.gate)
    for k, (e, gid, wts) in enumerate(u):
        w[lay["ids"] + k], w[lay["gid"] + k] = e, gid
        for r, wt in enumerate(wts):
            w[lay["w"][r] + k] = f32_bits(wt) if wt else 0
    return w


def hub_tp_record_rows(entries_rows: list, chip: int) -> list:
    """a hub's record of R rows from the CHIPS chips' exchange entries per row (entries_rows[r][chip], hub_chip_entry each): per row the
    global top ROUTE_K, its weights and gate as hub_tp_record, then the union (record_rows' layout)"""
    rs = []
    for entries in entries_rows:
        keys, ids = _merge([(e[:ROUTE_K], e[ROUTE_K:2 * ROUTE_K]) for e in entries], k=ROUTE_K)
        wb = hub_weight_bits([f32_of_key(k) for k in keys])
        gb = hub_gate_bits_q16(sum(_s32(e[2 * ROUTE_K]) for e in entries))
        rs.append(Routing(torch.tensor(ids, dtype=torch.long), torch.zeros(len(ids)), torch.tensor([bits_f32(b) for b in wb]),
                          bits_f32(gb)))
    return record_rows(rs, chip)


def emulate_routing_rows(hs: torch.Tensor, router_streams: list, fidelity: str = "HiFi2", copy: int = 0) -> tuple:
    """emulate_routing for a verify of R rows (hs [R, H]): every row through the same units, lists and entries (the kernels keep rows
    apart: a unit's fp32 tile holds them in its rows 0 .. R - 1); per chip the record of R rows (hub_tp_record_rows) and per row the
    selected global ids"""
    per_row = []
    for h in hs:
        entries = []
        for chip in range(CHIPS):
            parts = [[None] * 4 for _ in range(ROUTER_COLS)]
            gate_bits = None
            for role in range(RING):
                st = router_streams[chip][role][copy * ROUTER_COPY_TILES:(copy + 1) * ROUTER_COPY_TILES]
                for slot, j in enumerate((2, 3)):
                    _, t, q = router_unit_of(role, j)
                    parts[t][q] = router_partial(h, st[slot * ROUTER_KQ:(slot + 1) * ROUTER_KQ], ROUTER_KQ * q, fidelity)
                if role == GATE_ROLE:
                    gate_bits = f32_bits(float(router_partial(h, st[2 * ROUTER_KQ:], ROUTER_KQ * chip, fidelity)[0]))
            slots = [owner_list_words([f32_bits(float(v)) for v in combine_partials(parts[t])], ROUTER_COLS * chip + t)
                     for t in range(ROUTER_COLS)]
            slots.append([gate_bits] + [0] * (ROUTE_LIST_WORDS - 1))
            entries.append(hub_chip_entry(slots))
        per_row.append(entries)
    recs = [hub_tp_record_rows(per_row, chip) for chip in range(CHIPS)]
    ids = [_merge([(e[:ROUTE_K], e[ROUTE_K:2 * ROUTE_K]) for e in entries], k=ROUTE_K)[1] for entries in per_row]
    return recs, ids

def emulate_shared_stream(h: torch.Tensor, chip_streams: list, gate: float, copy: int = 0, lofi: bool = False) -> torch.Tensor:
    """One chip's shared-expert partial from its bank streams (per role shared_bank_stream()) as the planned kernels compute it: the
    j1 cores' columns (4 blocks [20 K x 2] each), a = bf16(silu(g) * u * gate), then each MoE core's down blocks over the 5 tiles."""
    hb = bf16(h[:H]).reshape(HT, 32)
    f = (lambda w: keep_bits(w, LOFI_A)) if lofi else (lambda w: w)
    fa = (lambda v: keep_bits(v, LOFI_B)) if lofi else (lambda v: v)
    base = copy * SHARED_COPY_TILES
    acts = []
    for i in range(SHARED_COLS):
        st = chip_streams[i]
        acc = torch.zeros(2, 32, dtype=torch.float64)
        for q in range(4):
            blk = torch.stack(st[base + 40 * q: base + 40 * q + 40]).reshape(20, 2, 32, 32)
            acc += _mm(fa(hb[20 * q: 20 * q + 20]), f(blk))
        acts.append(bf16(silu(acc[0].float()) * acc[1].float() * gate))
    a = fa(torch.stack(acts))
    y = torch.zeros(HT, 32, dtype=torch.float64)
    for r in range(RING):
        st = chip_streams[r]
        off = base + 160
        for first, width, _ in W2_ITERS:
            n = 5 * width
            blk = torch.stack(st[off: off + n]).reshape(5, width, 32, 32)
            y[W2_OUT * r + first: W2_OUT * r + first + width] += _mm(a, f(blk))
            off += n
    return y.reshape(-1).float()


# ---- device builders (ttnn; only on the device path) ------------------------------------------------------------------------------

def live_ring_order(mesh) -> tuple[int, ...]:
    """The ring order of every chip (they must agree, bf4.py:419-463 qualify_live_bf4_ring); returns it."""
    import ttnn
    orders = set()
    for c in range(mesh.get_num_devices()):
        # (the per-device overload returns a bank -> core map, distributed_nanobind.cpp:593-624; read as bf4.py:448-451 does)
        a = mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.RISCV_0_default, ttnn.MeshCoordinate(0, c))
        orders.add(ring_order_of([a[b] for b in sorted(a)]))
    if len(orders) != 1:
        raise RuntimeError(f"chips disagree on the DRAM ring order: {orders}")
    return orders.pop()


def upload_routed(mesh, w01: torch.Tensor, w2: torch.Tensor, E: int):
    """The packed tensors on the mesh exactly as the demo places them (bf4.py:1378-1386): bfloat4_b, TILE, HEIGHT_SHARDED over the
    DRAM banks in ring order (ttnn.experimental.get_weight_mem_configs, moe_compute_nanobind.cpp:386-398,
    moe_compute_utils.cpp:453-536), dim 2 split over the 1 x 4 mesh (ttnn/ttnn/distributed/distributed.py:741 ShardTensor2dMesh, as
    bf4.py:1378). Returns (w01 tensor, w2 tensor)."""
    import ttnn
    mc = ttnn.experimental.get_weight_mem_configs(mesh, num_layers=1, experts_per_device=E, hidden_size=H, intermediate_size=I, has_bias=False)
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=(1, mesh.get_num_devices()), dims=(None, 2))
    out = []
    for t, cfg in ((w01, mc.w0_w1), (w2, mc.w2)):
        out.append(ttnn.from_torch(t, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=cfg, mesh_mapper=mapper))
        ttnn.synchronize_device(mesh)
    return tuple(out)


def tile_stream(tiles: list[torch.Tensor]) -> torch.Tensor:
    """32 x 32 tiles -> rows of 4 tiles [32 * ceil(n / 4), 128] (a HEIGHT_SHARDED 4-tile-wide shard holds them in order)."""
    n = len(tiles)
    t = torch.zeros(-(-n // 4) * 4, 32, 32)
    t[:n] = torch.stack([x.float() for x in tiles])
    return t.reshape(-1, 4, 32, 32).permute(0, 2, 1, 3).reshape(-1, 128)


def bank_streams_tensor(mesh, per_chip_per_bank: list[list[list[torch.Tensor]]], dtype):
    """Per chip and DRAM bank a list of tiles -> one DRAM tensor, HEIGHT_SHARDED, shard b in bank b (CoreRange (0, 0)-(banks - 1, 0)
    as model.py:954 dram_grid), every bank's stream padded to the longest. Bank b's stream starts at the tensor's buffer address in
    bank b (get_noc_addr_from_bank_id<true>(b, addr)). Returns (tensor, stream bytes per bank)."""
    import ttnn
    banks = len(per_chip_per_bank[0])
    most = max(len(s) for chip in per_chip_per_bank for s in chip)
    rows = -(-most // 4) * 32
    host = torch.zeros(len(per_chip_per_bank), banks * rows, 128)
    for c, chip in enumerate(per_chip_per_bank):
        for b, s in enumerate(chip):
            if s:
                st = tile_stream(s)
                host[c, b * rows: b * rows + st.shape[0]] = st
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM,
                           ttnn.ShardSpec(grid, [rows, 128], ttnn.ShardOrientation.ROW_MAJOR))
    t = ttnn.from_torch(host.reshape(-1, 128), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc,
                        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
    ttnn.synchronize_device(mesh)
    return t, rows // 32 * 4


def records_tensor(mesh, recs: list[list[list[int]]]):
    """Per chip the layers' routing records (record(), REC_WORDS words each, layer-major) as a uint32 DRAM row per chip."""
    import ttnn
    host = torch.tensor([[w for rec in chip for w in rec] for chip in recs], dtype=torch.int64)
    host = (host & 0xFFFFFFFF).to(torch.int64)
    host = torch.where(host >= 2 ** 31, host - 2 ** 32, host).to(torch.int32)
    t = ttnn.from_torch(host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
    ttnn.synchronize_device(mesh)
    return t
