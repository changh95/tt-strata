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
