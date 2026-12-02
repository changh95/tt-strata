"""Qwen3.8-Flash-Next weights in the resident engine's per-chip format (P1 stage 3, R1). Import with RESIDENT_MODEL=flashnext set.

The resident engine (tt/resident/qwen36_resident, the owner's dense-27B design) takes per-chip weights in the layout of its weights.py:
GDN projection columns [q | k | v | z | a | b] of chip c's heads, the out projection's rows of those heads, the MLP's column slice. This module
builds them for Flash-Next from checkpoint-named tensors (the pack through tt/quant/pack_source.py, or the original checkpoint), with the two
differences of R1:
- the hidden (2560) and the MLP width (640, the shared expert) are zero-padded to the engine's tiling (qwen36_resident/common.py);
- Flash-Next has no input / post-attention RMSNorm weights: its blocks are fed by the hyper-connection mixer (R2). R1 uses a plain
  rmsnorm(x) there (an identity fold) and the shared expert without its scalar sigmoid gate (R1b).
The reference values are rounded to the formats the device stores (model.quantize), so torch_step and the device see the same weights.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "quant"))

from qwen36_resident.common import HIDDEN, HIDDEN_REAL, INTER_REAL, MODEL  # noqa: E402
from qwen36_resident.common import quantize  # noqa: E402
from qwen36_resident.model import DK, GU_DT, HD, NK, NKV, NQ, OUT_DT, PROJ_DT, DOWN_DT, QID, QSA_INPLACE  # noqa: E402

if MODEL != "flashnext":
    raise RuntimeError("set RESIDENT_MODEL=flashnext before importing the resident engine for Flash-Next")

LM = "model.language_model."


class PackSource:
    """Checkpoint-named float32 tensors from a Strata pack (tt/quant/pack_source.py)."""

    def __init__(self, pack_dir: str, tier: str = "Q2_0"):
        import pack_source
        self._ps = pack_source
        self.pack = pack_source.Pack.from_dir(pack_dir, tier)

    def get(self, name: str) -> torch.Tensor:
        return torch.from_numpy(self._ps.build(self.pack, name))

    def layer(self, i: int, name: str) -> torch.Tensor:
        return self.get(f"{LM}layers.{i}.{name}")

    def rows(self, name: str, ids) -> torch.Tensor:
        """Rows `ids` of a [rows, ...] tensor (e.g. the token embedding) without building the whole table."""
        return torch.stack([torch.from_numpy(self._ps.build(self.pack, name, lead=(int(i), int(i) + 1)))[0] for i in ids])


def _pad(t: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    out = torch.zeros(rows, cols, dtype=torch.float32)
    out[: t.shape[0], : t.shape[1]] = t.float()
    return out


def gdn_layer(src, i: int, d) -> dict:
    """Chip c: [q | k | v | z | a | b] columns of its 4 key / 12 value heads (the demo's own TP split, tt/gdn.py:189-233), rows padded to HIDDEN."""
    qkv = src.layer(i, "linear_attn.in_proj_qkv.weight")            # [2 KD + VD, 2560]: q | k | v
    z = src.layer(i, "linear_attn.in_proj_z.weight")
    a = src.layer(i, "linear_attn.in_proj_a.weight")
    b = src.layer(i, "linear_attn.in_proj_b.weight")
    conv = src.layer(i, "linear_attn.conv1d.weight")[:, 0]          # [conv_dim, 4], tap 0 = oldest input
    dt = src.layer(i, "linear_attn.dt_bias").float()
    neg_a = -src.layer(i, "linear_attn.A_log").float().exp()
    kd = NK * DK
    chips = []
    for c in range(d.n):
        q_rows = slice(c * d.gq, (c + 1) * d.gq)
        k_rows = slice(kd + c * d.gq, kd + (c + 1) * d.gq)
        v_rows = slice(2 * kd + c * d.gv, 2 * kd + (c + 1) * d.gv)
        heads = slice(c * d.nv, (c + 1) * d.nv)
        rows = torch.cat([qkv[q_rows], qkv[k_rows], qkv[v_rows], z[c * d.gv: (c + 1) * d.gv], a[heads], b[heads]])
        Wq = _pad(rows.T.bfloat16().float(), HIDDEN, d.g_cols)
        taps = torch.cat([conv[q_rows], conv[k_rows], conv[v_rows]]).float().bfloat16().float()
        chips.append(dict(Wq=quantize(Wq, PROJ_DT), taps=taps, dt=dt[heads], neg_a=neg_a[heads]))
    return dict(chips=chips, norm_w=src.layer(i, "linear_attn.norm.weight").float().bfloat16().float())


def out_proj(src, i: int, d) -> list:
    w = src.layer(i, "linear_attn.out_proj.weight")                  # [2560, 6144]
    return [quantize(_pad(w[:, c * d.gv: (c + 1) * d.gv].T.bfloat16().float(), d.gv, HIDDEN), OUT_DT) for c in range(d.n)]


def shared_expert_mlp(src, i: int, d) -> list:
    """The shared expert as a SwiGLU of width 640 (160 per chip, the demo's split tt/moe.py:263-267), padded to the engine's width per chip."""
    g, u, dn = (src.layer(i, f"mlp.shared_expert.{p}_proj.weight") for p in ("gate", "up", "down"))
    per = INTER_REAL // d.n
    out = []
    for c in range(d.n):
        cols = slice(c * per, (c + 1) * per)
        out.append(dict(G=quantize(_pad(g[cols].T.bfloat16().float(), HIDDEN, d.ic), GU_DT),
                        U=quantize(_pad(u[cols].T.bfloat16().float(), HIDDEN, d.ic), GU_DT),
                        D=quantize(_pad(dn[:, cols].T.bfloat16().float(), d.ic, HIDDEN), DOWN_DT)))
    return out


def zero_attn_layer(d) -> tuple[dict, list, list]:
    """An attention layer that adds nothing (zero projections and MLP): R1 places Flash-Next's GDN layers before the QSA (R4) exists,
    and the engine needs at least one attention layer per step."""
    attn = dict(chips=[dict(Wq=torch.zeros(HIDDEN, d.a_cols)) for _ in range(d.n)], wq=torch.ones(256), wk=torch.ones(256),
                wik=torch.ones(QID), wiq=torch.ones(QID))
    out = [torch.zeros(d.gv, HIDDEN) for _ in range(d.n)]
    mlp = [dict(G=torch.zeros(HIDDEN, d.ic), U=torch.zeros(HIDDEN, d.ic), D=torch.zeros(d.ic, HIDDEN)) for _ in range(d.n)]
    return attn, out, mlp


def qsa_layer(src, i: int, d) -> tuple[dict, list]:
    """(R4.1) Checkpoint layer i's QSA mixer as the engine's gated attention with one KV head per chip: chip c's query heads 6 c .. 6 c + 5
    (q_proj's rows per head [q (256) | gate (256)], tt/qsa.py split_query_gate), the KV head c // (n / NKV) (the demo's pair grouping:
    chips 0, 1 head 0, chips 2, 3 head 1, a copy each), the zero-centred q / k norms folded as (1 + w) (bf16), o_proj's columns of the
    chip's heads. Below 2,048 tokens QSA selects every token, so this dense attention is QSA there (tt/resident/fn_qsa.py); the indexer
    is R4.2's. Returns (attn, out) as zero_attn_layer's.
    R4.1b-2 (QSA in place, model.QSA_INPLACE): the indexer's columns after v — the 4 index query heads (index_qk_proj rows 0 .. 511, on every
    chip: R4.2 scores the blocks locally) and the raw index key (rows 512 ..) — and its norms (1 + w) as wiq, wik."""
    qg = src.layer(i, "self_attn.q_proj.weight").reshape(NQ, 2, HD, -1)          # [24, q | gate, 256, 2560]
    k = src.layer(i, "self_attn.k_proj.weight").reshape(NKV, HD, -1)              # [2, 256, 2560]
    v = src.layer(i, "self_attn.v_proj.weight").reshape(NKV, HD, -1)
    o = src.layer(i, "self_attn.o_proj.weight")                                   # [2560, 6144]
    iqk = src.layer(i, "self_attn.indexer.index_qk_proj.weight") if QSA_INPLACE else None  # [640, 2560]: 4 query heads | the key
    h = NQ // d.n
    chips = []
    for c in range(d.n):
        g = c // (d.n // NKV)
        W = torch.cat([qg[h * c:h * (c + 1), 0].reshape(-1, HIDDEN_REAL), qg[h * c:h * (c + 1), 1].reshape(-1, HIDDEN_REAL), k[g], v[g]])
        if QSA_INPLACE:
            W = torch.cat([W, iqk[:4 * QID], iqk[4 * QID:5 * QID]])
        chips.append(dict(Wq=quantize(_pad(W.T.bfloat16().float(), HIDDEN, d.a_cols), PROJ_DT)))
    one = lambda n_: (1.0 + src.layer(i, f"self_attn.{n_}.weight").float()).bfloat16().float()  # noqa: E731
    attn = dict(chips=chips, wq=one("q_norm"), wk=one("k_norm"))
    if QSA_INPLACE:
        attn.update(wiq=one("indexer.q_layernorm"), wik=one("indexer.k_layernorm"))
    out = [quantize(_pad(o[:, c * d.aq:(c + 1) * d.aq].T.bfloat16().float(), d.gv, HIDDEN), OUT_DT) for c in range(d.n)]
    return attn, out


def load_gdn_block(src, gdn_layers: list[int], d, qsa: int | None = None) -> dict:
    """Weights for [gdn_layers..., one attention layer] (interval len + 1): the real GDN mixers and shared experts of those layers; the
    attention layer empty, or (R4.1, qsa = a checkpoint QSA layer) that layer's QSA mixer (its MLP still empty)."""
    w = dict(gdn=[], attn=[], mlp=[], out=[])
    for i in gdn_layers:
        w["gdn"].append(gdn_layer(src, i, d))
        w["out"].append(out_proj(src, i, d))
        w["mlp"].append(shared_expert_mlp(src, i, d))
    attn, out, mlp = zero_attn_layer(d)
    if qsa is not None:
        attn, out = qsa_layer(src, qsa, d)
    w["attn"].append(attn)
    w["out"].append(out)
    w["mlp"].append(mlp)
    return w


def demo_gdn(src, i: int, demo_pkg):
    """The demo's own CPU oracle for layer i's GDN mixer (tt/gdn.py:119-320) from the same tensors."""
    g = demo_pkg
    dims = g.Qwen38GDNDimensions(hidden_size=HIDDEN_REAL, q_heads=16, value_heads=48, key_head_dim=128, value_head_dim=128, conv_kernel=4)
    t = {f: src.layer(i, f"linear_attn.{n}").bfloat16() for f, n in (("qkv", "in_proj_qkv.weight"), ("z", "in_proj_z.weight"), ("a", "in_proj_a.weight"),
                                                                     ("b", "in_proj_b.weight"), ("out", "out_proj.weight"), ("conv", "conv1d.weight"),
                                                                     ("dt_bias", "dt_bias"), ("A_log", "A_log"), ("norm", "norm.weight"))}
    return g.Qwen38GDN(g.Qwen38GDNWeights(layer_idx=i, dimensions=dims, rms_norm_eps=1e-6, output_gate="sigmoid", **t))


# ---- R2: hyper-connections, PLE, final mixer (tt/resident/fn_hc.py has the arithmetic and the device decomposition) ------------------

def hc_grs(src, layers: list[int], copy_of=None, quant=None) -> dict:
    """{(l, "attn" | "mlp"): fn_hc.gr_device(...)} for engine layers l = 0.. taking checkpoint layer layers[l] (copy_of: an engine layer's
    checkpoint layer, default layers[l])."""
    import fn_hc
    kw = {} if quant is None else dict(quant=quant)
    out = {}
    for l, L in enumerate(layers):
        for block in ("attn", "mlp"):
            out[(l, block)] = fn_hc.gr_device(fn_hc.weights(src, L if copy_of is None else copy_of(l), block), **kw)
    return out


def hc_final(src, quant=None) -> dict:
    import fn_hc
    return fn_hc.gr_device(fn_hc.weights(src, None, "final"), **({} if quant is None else dict(quant=quant)))


def ple_weights(src, quant=None) -> dict:
    import fn_hc
    return fn_hc.ple_device(src, **({} if quant is None else dict(quant=quant)))


def embed(src, ids) -> list:
    """The token embeddings (bf16 values) of ids, each padded to HIDDEN: the step inputs x0."""
    rows = src.rows(f"{LM}embed_tokens.weight", ids)
    out = []
    for r in rows:
        x = torch.zeros(HIDDEN)
        x[:HIDDEN_REAL] = r.float().bfloat16().float()
        out.append(x)
    return out
