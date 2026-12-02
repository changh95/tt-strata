"""R4: Flash-Next's QSA layers (3, 7, .., 47) in the resident engine's decode, CPU only: the mirror the R4 kernels are checked against.

The demo's QSA (tt/qsa.py Qwen38QSA, the value oracle; reference.py:358-423 qsa_selected_token_mask, the selection; ttnn/qsa.py the device
decode) for one token at position P, with the demo's caches read and written in place (per chip, per layer):
  kv      [C, 512] bf16 row-major: row p = [V 256 | K 256] of the chip's KV head (K zero-centred-RMS normed and roped at p); KV head 0 on
          chips 0, 1, head 1 on chips 2, 3 (a copy each); chip d holds query heads 6 d .. 6 d + 5 (heads 0..11 read KV head 0)
  comp    [C / 4 + 32, 128] bf16 (TILE in the demo): row b = the compressed index key of block b (tokens 4 b .. 4 b + 3): the mean of their
          raw index keys (fp32, then bf16), zero-centred RMS normed (index_k_norm), roped at 4 b; replicated on every chip
  ring    the open block's raw index keys, slot p % 4 (the demo's raw_key_ring [32, 128], rows 0..3)
One step:
  proj    x [2560] (the GR read's x_in) -> index q [4, 128] and raw index key [128] (index_qk), q | gate [24, 256 | 256] (qg), k, v [2, 256]
  index   ring[P % 4] = ik; when P % 4 == 3 block P // 4 is complete: comp[P // 4] = its compressed key. complete = (P + 1) // 4 blocks;
          s_b = sum_h ReLU(q'_h . comp_b) / sqrt(128) (q' = rope(rms(iq))); the top min(512, complete) blocks by s, their 4 rows each, then
          the open tail rows 4 complete .. P
  attn    q = rope(rms(q)), k = rope(rms(k)); kv[P] = [v | k]; per head softmax(q . K_sel / 16) V_sel, times sigmoid(gate); out = o_proj
Positions' cos / sin: the demo's fp32 table (model.rope_angles, r6_handoff.rope_rows), bf16.
This mirror follows the oracle's arithmetic (bf16 tensors, its op order); the device's own rounding points are added as the kernels fix
them (R4.1, R4.2). Ties of the top-k: `tie` (the demo's topk_large_indices rule is measured on device before it is fixed here).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

H, NQ, NKV, HD, ROT = 2560, 24, 2, 256, 64
IH, ID = 4, 128                                   # index query heads, index head dim
BUDGET, RATIO = 2048, 4
TOPK = BUDGET // RATIO                            # 512 blocks
EPS, THETA = 1e-6, 10_000_000.0
CHIPS = 4
LM = "model.language_model."


def bf16(t: torch.Tensor) -> torch.Tensor:
    return t.float().bfloat16()


def qsa_weights(src, layer: int) -> dict:
    """layer's QSA weights (the checkpoint's, as the pack gives them) as bf16 tensors in the oracle's shapes"""
    p = f"{LM}layers.{layer}.self_attn."
    names = dict(qg="q_proj.weight", k="k_proj.weight", v="v_proj.weight", out="o_proj.weight", q_norm="q_norm.weight",
                 k_norm="k_norm.weight", index_qk="indexer.index_qk_proj.weight", index_q_norm="indexer.q_layernorm.weight",
                 index_k_norm="indexer.k_layernorm.weight")
    return {f: bf16(src.get(p + n)) for f, n in names.items()}


def rope_rows(positions) -> tuple:
    """cos, sin [len, 64] bf16 of `positions` (the demo's fp32 path: rotate-half layout [f | f])"""
    inv = 1.0 / (THETA ** (torch.arange(0, ROT, 2, dtype=torch.float32) / ROT))
    ang = torch.outer(torch.as_tensor(positions, dtype=torch.float32).reshape(-1), inv)
    emb = torch.cat((ang, ang), dim=-1)
    return emb.cos().bfloat16(), emb.sin().bfloat16()


def zc_rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """reference.zero_centered_rms_norm: fp32 variance, x (1 + w), back to x's dtype"""
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + EPS) * (1.0 + w.float())).to(x.dtype)


def partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """the first 64 dims rotated (rotate-half), the rest passed through (tt/qsa.py _partial_rope)"""
    r, rest = x[..., :ROT], x[..., ROT:]
    half = ROT // 2
    rot = torch.cat((-r[..., half:], r[..., :half]), dim=-1)
    return torch.cat((r * cos + rot * sin, rest), dim=-1)


def compressed_key(raw4: torch.Tensor, w: dict, start: int) -> torch.Tensor:
    """block (start = 4 b)'s compressed index key [128] bf16 from its 4 raw keys [4, 128] bf16 (reference.py:395-404)"""
    pooled = raw4.float().mean(0).bfloat16()
    pooled = zc_rms(pooled, w["index_k_norm"])
    cos, sin = rope_rows([start])
    return partial_rope(pooled, cos[0], sin[0])


class Cache:
    """One QSA layer's decode state in the demo's layouts (the two KV heads; comp and the ring as every chip holds them)."""

    def __init__(self, C: int):
        self.kv = torch.zeros(NKV, C, 2 * HD, dtype=torch.bfloat16)        # rows [V | K]
        self.comp = torch.zeros(C // RATIO + 32, ID, dtype=torch.bfloat16)
        self.ring = torch.zeros(RATIO, ID, dtype=torch.bfloat16)

    @classmethod
    def from_oracle(cls, state, w: dict, C: int) -> "Cache":
        """the cache a decode at P = state.length reads, from the oracle's state (keys / values [1, 2, P, 256], raw index keys [1, P, 128])"""
        c = cls(C)
        P = state.length
        c.kv[:, :P, :HD] = state.values[0]
        c.kv[:, :P, HD:] = state.keys[0]
        raw = state.raw_index_keys[0]
        for b in range(P // RATIO):
            c.comp[b] = compressed_key(raw[RATIO * b:RATIO * b + RATIO], w, RATIO * b)
        for p in range(RATIO * (P // RATIO), P):
            c.ring[p % RATIO] = raw[p]
        return c


def select(scores: torch.Tensor, complete: int, tie: str = "low") -> torch.Tensor:
    """the chosen blocks of `complete` (scores [complete]): all when complete <= TOPK, else the TOPK best; tie: 'low' (lower index first
    among equal scores, the order the result lists them in is the score order then the index), 'torch' (torch.topk's own)"""
    if complete <= TOPK:
        return torch.arange(complete)
    if tie == "torch":
        return scores.topk(TOPK).indices
    order = sorted(range(complete), key=lambda b: (-float(scores[b]), b))
    return torch.tensor(order[:TOPK])


def step(x: torch.Tensor, w: dict, cache: Cache, P: int, mm=None, tie: str = "low") -> tuple:
    """The QSA of the token at position P (x [2560]): (out [2560] bf16, info). The cache is updated in place (ring, comp at P % 4 == 3,
    kv row P). mm(a, W) the projections' product (a [K] bf16, W [N, K] bf16; default: the oracle's bf16 linear)."""
    mm = mm or (lambda a, W: F.linear(a, W))
    xb = bf16(x)
    iqk = mm(xb, w["index_qk"])
    iq, ik = iqk[:IH * ID].reshape(IH, ID), iqk[IH * ID:]
    cache.ring[P % RATIO] = ik
    if P % RATIO == RATIO - 1:
        cache.comp[P // RATIO] = compressed_key(cache.ring, w, P - RATIO + 1)
    complete = (P + 1) // RATIO
    cos, sin = rope_rows([P])
    q_idx = partial_rope(zc_rms(iq, w["index_q_norm"]), cos[0], sin[0])
    scores = torch.zeros(0)
    if complete:
        s = torch.matmul(q_idx.float(), cache.comp[:complete].float().T)                # [4, complete]
        scores = torch.relu(s).sum(0) / math.sqrt(ID)
    chosen = select(scores, complete, tie)
    ties = None
    if complete > TOPK:  # (the TOPK-th score: blocks above it, blocks at it; a tie rule matters when the latter exceed what is left)
        thr = scores.topk(TOPK).values[-1]
        ties = dict(above=int((scores > thr).sum()), at=int((scores == thr).sum()), threshold=float(thr))
    rows = torch.cat([(RATIO * chosen[:, None] + torch.arange(RATIO)).reshape(-1), torch.arange(RATIO * complete, P + 1)])
    qg = mm(xb, w["qg"]).reshape(NQ, 2 * HD)
    q, gate = qg[:, :HD], qg[:, HD:]
    k = mm(xb, w["k"]).reshape(NKV, HD)
    v = mm(xb, w["v"]).reshape(NKV, HD)
    q = partial_rope(zc_rms(q, w["q_norm"]), cos[0], sin[0])
    k = partial_rope(zc_rms(k, w["k_norm"]), cos[0], sin[0])
    cache.kv[:, P, :HD], cache.kv[:, P, HD:] = v, k
    o = torch.zeros(NQ, HD, dtype=torch.bfloat16)
    rs = rows.sort().values  # (in position order, as the oracle's masked dense product sums them: its bf16 sums are order-sensitive)
    for h in range(NQ):
        g = h // (NQ // NKV)
        K, V = cache.kv[g, rs, HD:], cache.kv[g, rs, :HD]
        sc = torch.matmul(q[h], K.T) * (HD ** -0.5)
        pr = torch.softmax(sc, dim=-1, dtype=torch.float32).to(torch.bfloat16)
        o[h] = torch.matmul(pr, V)
    o = o.reshape(-1) * torch.sigmoid(gate.reshape(-1))
    out = mm(o, w["out"])
    return out, dict(scores=scores, chosen=chosen, rows=rows, k=k, v=v, iq=q_idx, comp_row=cache.comp[P // RATIO].clone(), ties=ties)


# ---- the demo's value oracle (tt/qsa.py Qwen38QSA), for the checks -------------------------------------------------------------------

def demo_modules():
    import sys
    from pathlib import Path
    tm = Path(__file__).resolve().parents[2] / "strata-deps" / "tt-metal"
    if str(tm) not in sys.path:
        sys.path.insert(0, str(tm))
    from models.demos.blackhole.qwen38_flash_next.tt import qsa as dq
    return dq


def oracle(w: dict, layer: int = 3):
    dq = demo_modules()
    dims = dq.Qwen38QSADimensions(hidden_size=H, query_heads=NQ, kv_heads=NKV, head_dim=HD, rope_dim=ROT, index_query_heads=IH,
                                  index_kv_heads=1, index_head_dim=ID, token_budget=BUDGET, compress_ratio=RATIO)
    return dq.Qwen38QSA(dq.Qwen38QSAWeights(layer_idx=layer, dimensions=dims, rms_norm_eps=EPS, **w))


def oracle_run(orc, xs: torch.Tensor, state=None, P0: int = 0) -> tuple:
    """the oracle over rows xs [n, 2560] at positions P0 .. P0 + n - 1 (causal): (out [n, 2560], state, selected [n, P0 + n])"""
    n = xs.shape[0]
    L = P0 + n
    cos, sin = rope_rows(torch.arange(L))
    mask = torch.ones(L, L, dtype=torch.bool).tril()[P0:].reshape(1, 1, n, L)
    out, st, sel = orc.forward(bf16(xs)[None], (cos[None], sin[None]), mask, state)
    return out[0], st, sel[0, 0]
