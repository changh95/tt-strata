"""Flash-Next hyper-connections in the resident engine's decomposition (P1 R2, docs/tt/resident-r2-hc.md), CPU only.

The demo's GR read (reference.py:42-60, tt/gr.py:169-180) normalises each of the 4 residual branches, mixes them through a rank-320
bottleneck and returns the block input and 4 injection scalars; the write adds `a_b * y` to every branch. The engine computes the same
thing split over the 4 chips (each chip owns hidden columns [640c, 640c+640) of every branch) with the norm's scale applied after the
down projection (the demo's own `gr_recip_last` order, docs/NUMERICS.md:46-47):

    g_b = (1 + w_b) / 4                       the /4 of D, of the inject logits and of the branch mean, folded into one weight
    P_b = sum_c R_b[S_c] @ (g_b * down_b)[:, S_c]^T,   ss_b = sum_c sum R_b[S_c]^2     (one all-reduce carries both)
    r_b = rsqrt(ss_b / 2560 + eps),  D = sum_b r_b P_b,  L = silu(D),  G = sigmoid(L @ up^T)
    x_in = sum_b G_b * (R_b r_b g_b),  a = 2 sigmoid(sum_b r_b J_b)   (J: the inject rows, like down)

`check` compares both forms on real residuals (tt/ref/ref_a.py --dump-layers) with the weights rounded to the formats the device could hold.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

H, B, RANK, EPS = 2560, 4, 320, 1e-6
LM = "model.language_model."


def bfp_round(w: torch.Tensor, mantissa_bits: int) -> torch.Tensor:
    """Block floating point of a linear weight [out, in] as the device packs it: 16 consecutive output rows share the largest exponent,
    sign + `mantissa_bits` bits, round to nearest (the demo's bfp4_round, tools/qwen38_reference_corpus.py:643-661, for any width)."""
    out = w.shape[0]
    x = w.detach().float().reshape(out // 16, 16, -1)
    mag = x.abs()
    _, e = torch.frexp(mag)
    e = torch.where(mag > 0, e - 1, torch.full_like(e, -200))
    scale = torch.exp2((e.amax(dim=1, keepdim=True) - (mantissa_bits - 1)).float())
    q = torch.round(mag / scale).clamp_(max=float(2 ** mantissa_bits - 1))
    return (torch.sign(x) * q * scale).reshape(w.shape)


def rounded(w: torch.Tensor, fmt: str) -> torch.Tensor:
    if fmt == "fp32":
        return w.float()
    if fmt == "bf16":
        return w.bfloat16().float()
    if fmt == "bfp8":
        return bfp_round(w, 7)
    if fmt == "bfp4":
        return bfp_round(w, 3)
    raise ValueError(fmt)


def weights(src, layer: int | None, kind: str) -> dict:
    """kind 'attn' | 'mlp' (layer's GR) or 'final' (the output mixer, no inject). Checkpoint names (tt/gr.py:58,103-117; tt/model.py:63-119)."""
    pre = f"{LM}hyper_connection_mixer." if kind == "final" else f"{LM}layers.{layer}.{kind}_hyper_connection."
    w = {"norm": src.get(pre + "hc_norm.weight").float(), "down": src.get(pre + "input_mix_weight_down.weight").float(),
         "up": src.get(pre + "input_mix_weight_up.weight").float()}
    if kind != "final":
        w["inject"] = src.get(pre + "block_inject_weight.weight").float()
    return w


def read_demo(R: torch.Tensor, w: dict, demo_reference) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The demo's own read (bf16 activations as in its oracle) and injection coefficients."""
    x_in, normalized = demo_reference.gated_residual_read(R.bfloat16(), w["norm"].bfloat16(), w["down"].bfloat16(), w["up"].bfloat16(), B, H, EPS)
    a = None
    if "inject" in w:
        a = 2 * torch.sigmoid(F.linear(normalized, w["inject"].bfloat16()) / B)
    return x_in.float(), (None if a is None else a.float())


def read_engine(R: torch.Tensor, w: dict, fmt: str = "fp32", chips: int = 4) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The engine's decomposition, fp32 state and partials; weights rounded to `fmt` after the gamma fold (as the device stores them)."""
    Rb = R.float().reshape(B, H)
    g = ((1.0 + w["norm"].float()) / B).reshape(B, H)
    down = w["down"].float().reshape(RANK, B, H)
    cols = down * g.unsqueeze(0)                                       # gamma folded into the down rows
    inj = w["inject"].float().reshape(B, B, H) * g.unsqueeze(0) if "inject" in w else None
    stacked = torch.cat([cols, inj]) if inj is not None else cols      # [320 (+4), B, H]: the fused down|inject matmul (ttnn/gr.py:56-63)
    stacked = rounded(stacked.reshape(stacked.shape[0], B * H), fmt).reshape(stacked.shape)
    per = H // chips
    P = torch.zeros(stacked.shape[0], B)
    ss = torch.zeros(B)
    for c in range(chips):                                             # per chip partials, summed by the all-reduce
        s = slice(c * per, (c + 1) * per)
        P += torch.einsum("kbh,bh->kb", stacked[:, :, s], Rb[:, s])
        ss += Rb[:, s].square().sum(-1)
    r = torch.rsqrt(ss / H + EPS)
    DJ = (P * r.unsqueeze(0)).sum(-1)
    L = F.silu(DJ[:RANK]).bfloat16().float()
    up = rounded(w["up"].float(), fmt)
    G = torch.sigmoid(L @ up.T).reshape(B, H)
    u = (Rb * r.unsqueeze(-1) * g).bfloat16().float()
    x_in = (G * u).sum(0)
    a = 2 * torch.sigmoid(DJ[RANK:RANK + B]) if inj is not None else None
    return x_in, a


def write(R: torch.Tensor, a: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (R.float().reshape(B, H) + a.reshape(B, 1) * y.float().reshape(1, H)).reshape(-1)


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


# ---- R2 C1: the engine's hyper-connections at the device's rounding points (layout A, docs/tt/resident-r2-hc.md 4.3) -------------------
# Per GR (`attn` / `mlp` of a layer, or the final mixer), with chip c owning the hidden columns S_c = [640 c, 640 c + 640) of every branch:
#  S1  write   R_b[S_c] += a_b * y[S_c]                      (R fp32 on the streamers; y bf16 from the hub)
#  S2  ss_c,b = sum R_b[S_c]^2 (fp32), sent as bf16 hi / lo at chip-own positions (the hub's sum is then a gather: exact)
#  S3  DJ units (b, t), t = 0..10: P_c[b, 32 t ..] = in0_b[S_c] . dj[b, S_c, 32 t ..] (in0 = bf16(R) at HiFi2: 7 bits; fp32 DEST),
#      packed bf16 into the slot; the hub sums the 4 chips in fp32 and packs bf16
#  H1  round 1;  post-op on every streamer: r_b = rsqrt(ss_b / 2560 + eps), DJ = sum_b r_b P_b (fp32), L = bf16(silu(DJ[:320])),
#      a = 2 sigmoid(DJ[320:324])
#  S4  up + gate (hidden tile j of S_c on one streamer): G_b,j = sigmoid(L(7 bits) . up[:, b, j]), u = bf16(R_b r_b g_b),
#      x_in[j] = bf16(sum_b G_b,j u_b,j);  H2 round 2 (a gather): x_in everywhere;  S5 the block on h = x_in (no rmsnorm)
# g_b = (1 + w_b) / 4 folds the three /4 of the read (D, the inject logits, the branch mean) into the dj rows and into u.
import fn_moe  # noqa: E402  (keep_bits, bfp_round; torch only)

CHIPS, SLICE, DJ_COLS = 4, H // 4, 352          # 352 = down 320 | inject 4 | zeros 28: 11 column tiles
PLE_LAYER, PLE_TAPS, PLE_DIL = 1, 4, 3          # 0-based layer 1 (config.py:202), conv kernel 4, dilation = ngram size 3


def bf16(t: torch.Tensor) -> torch.Tensor:
    return t.float().bfloat16().float()


def act7(x: torch.Tensor) -> torch.Tensor:
    """An activation as the regular matmul at HiFi2 takes it: bf16, cut to 7 significand bits (SrcB's high phase; r3_probe2)."""
    return fn_moe.keep_bits(bf16(x), fn_moe.LOFI_B)


def bfp8_kn(w: torch.Tensor) -> torch.Tensor:
    """A [K, N] weight on the device's bfloat8_b grid (16 consecutive N share an exponent: fn_moe.cpu_quantize without ttnn)."""
    w2 = w.float().reshape(-1, w.shape[-1])
    return fn_moe.bfp_round(w2.T.contiguous(), 7).T.reshape(w.shape).contiguous()


def gr_device(w: dict, quant=bfp8_kn) -> dict:
    """A GR's device weights from its checkpoint-convention tensors (weights()): dj [4, 2560, 352] = g_b[j] (down | inject | 0) on
    the dj grid (rows (b, j): the K of a unit (b, t)), up [320, 4, 2560] (K = rank, N = (b, j)), gamma g [4, 2560] fp32."""
    g = ((1.0 + w["norm"].float()) / B).reshape(B, H)
    dj = torch.zeros(B, H, DJ_COLS)
    dj[:, :, :RANK] = (w["down"].float().reshape(RANK, B, H) * g[None]).permute(1, 2, 0)
    if "inject" in w:
        dj[:, :, RANK:RANK + B] = (w["inject"].float().reshape(B, B, H) * g[None]).permute(1, 2, 0)
    up = w["up"].float().reshape(B, H, RANK).permute(2, 0, 1).reshape(RANK, B * H)
    return dict(dj=quant(dj.reshape(B * H, DJ_COLS)).reshape(B, H, DJ_COLS), up=quant(up).reshape(RANK, B, H), gamma=g,
                inject="inject" in w)


def _hilo(v: torch.Tensor) -> torch.Tensor:
    """An fp32 value through a bf16 slot as hi + lo (two bf16 values, at chip-own positions: the hub's sum passes them unchanged)."""
    hi = bf16(v)
    return hi + bf16(v - hi)


def chip_sum(f) -> torch.Tensor:
    """sum over the chips of f(S_c) (fp32 per chip), each chip's partial through the slot as hi / lo."""
    return sum(_hilo(f(slice(c * SLICE, (c + 1) * SLICE))) for c in range(CHIPS))


# ---- R2 D1: the device's own scheme (streamer_compute.cpp hc_ss / hc_dj / hc_post / hc_write; no fp32 1 x 32 tiles) ------------------
# ss: per chip from bf16(R) (squares exact in fp32, the 32 x 32 container's column sums packed bf16, their sum packed bf16), one bf16
#     value per chip and branch in the slot's tile SS0 + b, the hub's pair sums in fp32, bf16 out
# x_in = bf16(((v_0 + v_1) + v_2) + v_3), v_b = (G_b g_b,j) (bf16(R_b,j) r_b) (g bf16 as the demo's norm weights), fp32 on the SFPU.
# The weight products (DJ, G) at HiFi2 (the activation at 7 bits: act7), the post-op's (S . T, ss) at HiFi4.
# Optional (tf32=, off by default): fp32 operands of the HiFi4 matmuls (the ss squares, the post-op's S0 / S1 = diag(r)) enter SrcA /
# SrcB as tf32 (11 significand bits; emulated as truncation): < 2^-10 relative each, but the post-op's r scales D and J.
TF32 = 11
TILES = 96                                       # the hub vector's 1 x 32 tiles


# ---- R2 stage B: the DJ round's vector as full-tile rows (streamer_compute.cpp hc_post: D, J = S0 . T0 + S1 . T1) ---------------------
# The hub vector's first two 32 x 32 tiles (1 x 32 tiles 0..31, 32..63) hold P_b,t as rows: T_{b // 2} row t + 16 (b % 2) = P_b,t (t = 0..10).
# A 1 x 32 tile q of a 32 x 32 tile ("chunk") is face q // 8, face rows 2 (q % 8), 2 (q % 8) + 1: elements m < 16 the first row's columns
# 16 (face % 2) + m, m >= 16 the second's. A DJ unit computes one chunk: branch b, face half fl = face % 2, row pair k = 0..5 (rows 2 k,
# 2 k + 1; row 11 empty): its 32 dj columns are 32 (2 k) + 16 fl + m (m < 16) and 32 (2 k + 1) + 16 fl + m - 16. 48 units; ss_b in
# 1 x 32 tile SS0 + b, element b (one ss streamer per branch).
SS0 = 64


def dj_units() -> list:
    """[(slot, b, fl, k)] of the 48 DJ units, in unit order (the DJ entry's column order; unit u on streamer model.hc_unit_streamer(u))."""
    out = []
    for b in range(B):
        for fl in range(2):
            for k in range(6):
                out.append((32 * (b // 2) + 8 * (2 * (b % 2) + fl) + k, b, fl, k))
    return sorted(out)


def unit_columns(fl: int, k: int) -> list:
    """the 32 dj column indices (in 0..351, or -1: zero) of a unit's chunk"""
    cols = []
    for m in range(32):
        t = 2 * k + (m >= 16)
        cols.append(32 * t + 16 * fl + (m % 16) if t <= 10 else -1)
    return cols


def dj_vector(P: torch.Tensor, ss: torch.Tensor) -> torch.Tensor:
    """The DJ round's hub vector [3072] from P [4, 352] and ss [4] (the device's stale tiles zero here)."""
    v = torch.zeros(TILES, 32)
    for slot, b, fl, k in dj_units():
        cols = unit_columns(fl, k)
        v[slot] = torch.tensor([float(P[b, c]) if c >= 0 else 0.0 for c in cols])
    for b in range(B):
        v[SS0 + b, b] = float(ss[b])
    return v.reshape(-1)


def dj_unpack(v: torch.Tensor) -> tuple:
    """(P [4, 352], ss [4]) from a DJ round's hub vector."""
    v = v.float().reshape(TILES, 32)
    P = torch.zeros(B, DJ_COLS)
    for slot, b, fl, k in dj_units():
        for m, c in enumerate(unit_columns(fl, k)):
            if c >= 0:
                P[b, c] = v[slot, m]
    return P, torch.stack([v[SS0 + b, b] for b in range(B)])


def up_k_order() -> list:
    """the rank index of each K row of the device's up weights: G's in0 are 1 x 32 chunks [0..4, 8..12] of the L tile (rows t = 0..9:
    L_t = silu(D_t)), chunk q's element m = L[2 (q % 8) + (m >= 16)][16 (q // 8) + m % 16] = rank 32 row + column"""
    order = []
    for q in (0, 1, 2, 3, 4, 8, 9, 10, 11, 12):
        for m in range(32):
            order.append(32 * (2 * (q % 8) + (m >= 16)) + 16 * (q // 8) + m % 16)
    return order



def _ss_columns() -> torch.Tensor:
    """The 32 x 32 container column of each of a chip's 640 elements of a branch view (1 x 32 tile k at bytes 64 k: element e at byte
    2 e = face e // 256, face row (e % 256) // 16, face column e % 16; faces 1 and 3 are columns 16..31)."""
    e = torch.arange(SLICE)
    return 16 * ((e // 256) % 2) + e % 16


_SS_COL = _ss_columns()


def ss_device(R16: torch.Tensor, tf32: bool = False) -> torch.Tensor:
    """One chip's ss_b as its ss streamer computes it (hc_ss) from its bf16 R slice [4, 640]: bf16 [4]."""
    sq = fn_moe.keep_bits(R16.float().pow(2), TF32).double() if tf32 else R16.double().pow(2)
    cs = torch.zeros(B, 32, dtype=torch.float64).index_add_(1, _SS_COL, sq)
    return bf16(bf16(cs.float()).double().sum(-1).float())


def hub_sum(parts: list) -> torch.Tensor:
    """The hub's sum of the chips' bf16 slots (hub_compute.cpp: pairs in fp32 DEST, bf16 out)."""
    return bf16((parts[0].float() + parts[1].float()) + (parts[2].float() + parts[3].float()))


def gamma_device(g: torch.Tensor) -> torch.Tensor:
    """g as the streamers hold it: bf16 (ResidentModel's gamma tensor, model.hc_gamma_rows)."""
    return bf16(g)


def dj_device(R: torch.Tensor, gw: dict, fp32_slots: bool = False, tf32: bool = False) -> tuple:
    """The DJ round from R [4, 2560] fp32: (P [4, 352], ss [4]) as the hub publishes them. fp32_slots: the unrounded fallback (P's
    partials fp32, ss exact through hi / lo)."""
    in0 = act7(R)
    parts = []
    for c in range(CHIPS):
        S = slice(c * SLICE, (c + 1) * SLICE)
        Pc = torch.einsum("bj,bjn->bn", in0[:, S].double(), gw["dj"][:, S].double()).float()
        parts.append(Pc if fp32_slots else bf16(Pc))
    if fp32_slots:
        return sum(parts), chip_sum(lambda S: R[:, S].double().pow(2).sum(-1).float())
    ss = hub_sum([ss_device(bf16(R[:, c * SLICE:(c + 1) * SLICE]), tf32) for c in range(CHIPS)])
    return hub_sum(parts), ss


def post_device(R: torch.Tensor, P: torch.Tensor, ss: torch.Tensor, gw: dict, fp32_slots: bool = False, tf32: bool = False) -> tuple:
    """The post-op on the DJ round's sums (hc_post): (x_in [2560] bf16, a [4] or None, L [320] bf16, r [4]). tf32: S0 / S1's r as the
    matmul takes them (x_in's r stays the SFPU's fp32 scalar)."""
    r = torch.rsqrt(ss.float() / H + EPS)
    rs = fn_moe.keep_bits(r, TF32) if tf32 else r
    Pf = P.float()
    DJ = (rs[0] * Pf[0] + rs[1] * Pf[1]) + (rs[2] * Pf[2] + rs[3] * Pf[3])  # (O = S0 . T0 + S1 . T1)
    sg = torch.sigmoid(DJ)
    L = bf16(DJ[:RANK] * sg[:RANK])                                         # (silu = x sigmoid(x), one sigmoid pass)
    a = 2 * sg[RANK:RANK + B] if gw["inject"] else None
    G = torch.sigmoid(torch.einsum("k,kbj->bj", act7(L).double(), gw["up"].double()).float())
    if fp32_slots:
        return bf16((G * bf16(R * r[:, None] * gw["gamma"])).sum(0)), a, L, r
    Gu = (G * gamma_device(gw["gamma"])) * (bf16(R) * r[:, None])
    return bf16(((Gu[0] + Gu[1]) + Gu[2]) + Gu[3]), a, L, r


def hc_read_device(R: torch.Tensor, gw: dict, fp32_slots: bool = False, tf32: bool = False) -> tuple:
    """The read of one GR from R [4, 2560] fp32 as layout A computes it: (x_in [2560] bf16, a [4] or None, P [4, 352])."""
    P, ss = dj_device(R, gw, fp32_slots, tf32)
    x, a, _, _ = post_device(R, P, ss, gw, fp32_slots, tf32)
    return x, a, P


def hc_write_device(R: torch.Tensor, a: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """R_b += a_b * y (y as the hub multicasts it: bf16; R fp32)."""
    return R + a[:, None] * bf16(y[:H])[None]


def ple_device(src, quant=bfp8_kn) -> dict:
    """The PLE's device weights (layer 1): key [2560, 4 x 2560] (K = e, N = (b, j)), value [2560, 2560] on the dj grid, the norms
    nk / nq / nc [4, 2560] (zero-centred w, fp32) and the conv taps [4 (t-9, t-6, t-3, t), 4, 2560] bf16 (pack F16)."""
    p = f"{LM}layers.{PLE_LAYER}.ple."
    key = src.get(p + "key_proj.weight").float()                      # [10240, 2560]
    value = src.get(p + "value_proj.weight").float()                  # [2560, 2560]
    conv = src.get(p + "conv1d.weight").float().reshape(B * H, PLE_TAPS)
    return dict(key=quant(key.T.contiguous()), value=quant(value.T.contiguous()),
                nk=src.get(p + "norm_key.weight").float().reshape(B, H), nq=src.get(p + "norm_query.weight").float().reshape(B, H),
                nc=src.get(p + "norm_conv.weight").float().reshape(B, H), taps=bf16(conv.T.reshape(PLE_TAPS, B, H)))


def ple_device_step(R: torch.Tensor, e: torch.Tensor, pw: dict, hist: list) -> tuple:
    """The PLE on the device's decomposition: e [2560] bf16 (the host's lookup), hist the last 9 normalised rows (oldest first, bf16
    [4, 2560] each). Every streamer of chip c: its column slices of K = bf16(e . key), V = bf16(e . value) (HiFi2); per-chip partials of
    ||K_b||^2, ||R_b||^2, <K_b (1 + nk_b), R_b (1 + nq_b)>, ||V||^2 through one round (hi / lo); then s_b, sign sqrt, sigmoid, GV, Nc, the
    dilated conv and R += GV + C. Returns (R, Nc) (Nc: the new conv row)."""
    e7 = act7(e)
    K = bf16(e7.double() @ pw["key"].double()).float().reshape(B, H)
    V = bf16(e7.double() @ pw["value"].double()).float()
    kk = chip_sum(lambda S: K[:, S].double().pow(2).sum(-1).float())
    rr = chip_sum(lambda S: R[:, S].double().pow(2).sum(-1).float())
    kr = chip_sum(lambda S: ((K[:, S] * (1 + pw["nk"][:, S])).double() * (R[:, S] * (1 + pw["nq"][:, S])).double()).sum(-1).float())
    vv = chip_sum(lambda S: V[S].double().pow(2).sum().float())
    s = kr * torch.rsqrt(kk / H + EPS) * torch.rsqrt(rr / H + EPS) / math.sqrt(H)
    s = torch.sign(s) * torch.sqrt(s.abs().clamp_min(1e-6))
    sg = torch.sigmoid(s)
    GV = sg[:, None] * V[None]
    Nc = bf16(GV * torch.rsqrt(sg * sg * vv / H + EPS)[:, None] * (1 + pw["nc"]))
    t = pw["taps"]
    C = F.silu(t[0] * hist[-9] + t[1] * hist[-6] + t[2] * hist[-3] + t[3] * Nc)
    return R + GV + C, Nc


class HcRef:
    """torch_step's hyper-connection state (hc=, R2 C1): R [4, 2560] fp32; read / write per GR (grs[(layer, block)], block "attn" |
    "mlp"; a layer's copy by the caller) at the device's rounding points; the PLE before layer 1's attention read (ple= its device
    weights; e: the step's looked-up row, set by the caller); the final mixer (final=). The PLE conv rows persist across steps."""

    def __init__(self, grs: dict, final: dict | None = None, ple: dict | None = None, fp32_slots: bool = False, tf32: bool = False,
                 ple_d3: dict | None = None):
        self.grs, self.final_w, self.ple_w, self.fp32_slots, self.tf32 = grs, final, ple, fp32_slots, tf32
        self.R, self.e = None, None
        self.hist = [torch.zeros(B, H) for _ in range((PLE_TAPS - 1) * PLE_DIL)]
        # (R2 D3: ple_d3 = fn_ple.ple_weights_device's dict: the PLE on the device's decomposition (fn_ple.ple_step) with its ring of 9
        # (slot = position mod 9); the caller sets e and pos per step; mm the K / V projections' product (default exact))
        self.ple_d3, self.pos, self.mm, self.ple_info = ple_d3, None, None, None
        self.ring = torch.zeros(9, B, H)
        self.trace = []                                   # (layer, block, x_in, a) of the last step
        self.log = []                                     # the last step's rounds (r2_check device): read / write dicts, in order

    def start(self, x0: torch.Tensor):
        self.R = x0[:H].float()[None].repeat(B, 1)        # every branch = the token embedding (tt/model.py:333)
        self.trace = []
        self.log = [dict(kind="start", R=self.R.clone())]

    def read(self, l: int, block: str, width: int) -> tuple:
        if l == PLE_LAYER and block == "attn" and self.ple_d3 is not None:
            import fn_ple
            self.R, self.ple_info = fn_ple.ple_step(self.R, self.e, self.ple_d3, self.ring, self.pos, self.mm)
            self.log.append(dict(kind="ple", R=self.R.clone(), **self.ple_info))
        elif l == PLE_LAYER and block == "attn" and self.ple_w is not None:
            self.R, nc = ple_device_step(self.R, self.e, self.ple_w, self.hist)
            self.hist = self.hist[1:] + [nc]
        gw = self.grs[(l, block)]
        P, ss = dj_device(self.R, gw, self.fp32_slots, self.tf32)
        x, a, _, r = post_device(self.R, P, ss, gw, self.fp32_slots, self.tf32)
        self.trace.append((l, block, x, a))
        self.log.append(dict(kind="read", l=l, block=block, R=self.R.clone(), P=P, ss=ss, x=x, a=a, r=r))
        h = torch.zeros(width)
        h[:H] = x
        return h, a

    def write(self, a: torch.Tensor, y: torch.Tensor):
        self.R = hc_write_device(self.R, a, y)
        self.log.append(dict(kind="write", y=bf16(y[:H]), R=self.R.clone()))

    def halves(self) -> list:
        """R at the step start and after every write ([4, 2560] each): the rows of ResidentModel.hc_r() (D3: the write before the PLE
        with the PLE's update, as the device dumps R when the next DJ round's pages are ready)."""
        out = []
        for e in self.log:
            if e["kind"] in ("start", "write"):
                out.append(e["R"])
            elif e["kind"] == "ple":
                out[-1] = e["R"]
        return out

    def final(self, width: int) -> torch.Tensor:
        x, _, _ = hc_read_device(self.R, self.final_w, self.fp32_slots, self.tf32)
        h = torch.zeros(width)
        h[:H] = x
        return h

    def residual(self) -> torch.Tensor:
        return self.R.reshape(-1).clone()
