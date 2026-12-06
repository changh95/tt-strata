"""The GDN block of a prefill slab on the CPU, per chip (P1 RP2b step 1, docs/tt/prefill-rp2b-gdn.md): a float64 oracle from the
demo's own tapped inputs (tt/slab/gdn_tap.py) and weights, the bit-level comparisons, and the layouts of the demo's fused programs.

Per chip (TP4: 4 of the 16 key heads, 12 of the 48 value heads), T rows:
- projected [T, 4160]: q | k | v (512 | 512 | 1536, the conv's input), z (1536), a at column 4096 and b at 4128 (12 valid columns each);
- the causal conv (kernel 4) over [history rows 0..2 | the T new rows] of q | k | v: tap i (oldest first) times row t - 3 + i
  (demo ttnn/gdn.py:1825-1836, :2623-2648), then silu;
- q, k L2-normalized per key head (x / sqrt(sum x^2 + 1e-6): the flat path's in-kernel norm, gdn.py:77-84; reference.py:124-125),
  q scaled by 128 ** -0.5; value head h reads key head h // 3 (gdn.py:118-123);
- beta = sigmoid(b), g = neg_exp_A * softplus(a + dt_bias) (gdn.py:2702-2733), both times the padded form's row mask;
- the gated delta rule from the incoming state S [12, K, V] (reference.py:128-170): S *= exp(g_t); S += k_t (x) beta_t (v_t - k_t S);
  o_t = q_t S;
- the gate: o's per-head RMSNorm (eps 1e-6) times the norm weight, times sigmoid(z) (tt/gdn.py's torch forward), token-major
  [T, 1536] (head h at columns 128 h ..);
- the next FIR history: rows A - 3 .. A - 1 of q | k | v (A the committed rows: T, or the padded form's accepted rows), in rows 0..2 of
  a [32, 2560] tile whose rows 3..31 are zero (gdn.py:3233-3271).
Bit-level comparisons look at the bit patterns (a signed zero differs from +0), not at values.
"""
from __future__ import annotations

import math

HEADS, QK_HEADS, HEAD_DIM = 12, 4, 128
QK_WIDTH, VALUE_WIDTH = QK_HEADS * HEAD_DIM, HEADS * HEAD_DIM            # 512, 1536
QKV_WIDTH = 2 * QK_WIDTH + VALUE_WIDTH                                    # 2560
A_COLUMN, B_COLUMN, PROJECTION_WIDTH = 4096, 4128, 4160
HIDDEN_LOCAL = 640
CONV = 4
HISTORY_ROWS = CONV - 1
TILE = 32
QK_EPS = 1e-6
NORM_EPS = 1e-6
GQA = HEADS // QK_HEADS                                                   # 3 value heads per key head


def host_weights(conv_taps: list, dt_bias, neg_exp_A, norm) -> dict:
    """One chip's GDN weights as float64: conv_taps 4 x [.., 2560] (oldest tap first), dt_bias / neg_exp_A [.., 12], norm [.., 128]."""
    import torch
    return {"taps": torch.stack([t.double().reshape(-1)[:QKV_WIDTH] for t in conv_taps]),
            "dt_bias": dt_bias.double().reshape(-1)[:HEADS], "neg_exp_A": neg_exp_A.double().reshape(-1)[:HEADS],
            "norm": norm.double().reshape(-1)[:HEAD_DIM]}


def accepted_of(mask, rows: int) -> int:
    """The committed rows of a slab: T without a mask; the padded form's count of 1.0 rows (a prefix, a multiple of 32)."""
    if mask is None:
        return rows
    m = mask.double().reshape(-1)[:rows]
    a = int((m == 1.0).sum())
    if not bool((m[:a] == 1.0).all()) or not bool((m[a:] == 0.0).all()):
        raise ValueError("the padded slab's mask is not a prefix of ones")
    return a


def conv_silu(projected, hist, taps):
    """silu(causal conv) of q | k | v: [T, 2560] float64 from projected [T, >= 2560] and the history rows [>= 3, 2560]."""
    import torch
    x = torch.cat([hist.double()[:HISTORY_ROWS, :QKV_WIDTH], projected.double()[:, :QKV_WIDTH]], dim=0)
    rows = projected.shape[0]
    conv = sum(taps[i].unsqueeze(0) * x[i:i + rows] for i in range(CONV))
    return conv * torch.sigmoid(conv)


def l2norm(x, eps: float = QK_EPS):
    import torch
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def gates(projected, w: dict, accepted: int | None = None) -> tuple:
    """beta, g [T, 12] float64, the rows at or past `accepted` zeroed (the padded form)."""
    import torch
    a = projected.double()[:, A_COLUMN:A_COLUMN + HEADS]
    b = projected.double()[:, B_COLUMN:B_COLUMN + HEADS]
    beta = torch.sigmoid(b)
    g = w["neg_exp_A"].unsqueeze(0) * torch.nn.functional.softplus(a + w["dt_bias"].unsqueeze(0))
    if accepted is not None and accepted < projected.shape[0]:
        beta, g = beta.clone(), g.clone()
        beta[accepted:] = 0.0
        g[accepted:] = 0.0
    return beta, g


def recurrence(q, k, v, beta, g, state):
    """The gated delta rule per value head in float64: q, k [T, 4, 128] (normalized, q scaled), v [T, 12, 128], beta, g [T, 12],
    state [12, 128, 128] (K x V). Returns o [12, T, 128] and the final state."""
    import torch
    rows = q.shape[0]
    head_key = torch.arange(HEADS) // GQA
    qh, kh = q[:, head_key], k[:, head_key]                              # [T, 12, 128]
    s = state.double().clone()
    o = torch.empty(HEADS, rows, HEAD_DIM, dtype=torch.float64)
    decay = torch.exp(g)
    for t in range(rows):
        s = s * decay[t].view(HEADS, 1, 1)
        kv = torch.einsum("hkv,hk->hv", s, kh[t])
        delta = (v[t] - kv) * beta[t].view(HEADS, 1)
        s = s + kh[t].unsqueeze(-1) * delta.unsqueeze(-2)
        o[:, t] = torch.einsum("hkv,hk->hv", s, qh[t])
    return o, s


def gate(o, projected, w: dict):
    """The per-head RMSNorm of o [12, T, 128] times the norm weight, times sigmoid(z): token-major [T, 1536]."""
    import torch
    n = o * torch.rsqrt((o * o).mean(dim=-1, keepdim=True) + NORM_EPS) * w["norm"].view(1, 1, HEAD_DIM)
    z = projected.double()[:, QKV_WIDTH:QKV_WIDTH + VALUE_WIDTH]
    return n.permute(1, 0, 2).reshape(o.shape[1], VALUE_WIDTH) * torch.sigmoid(z)


def history(projected, accepted: int):
    """The next FIR history tile [32, 2560]: rows accepted - 3 .. accepted - 1 of q | k | v in rows 0..2, zeros below."""
    import torch
    out = torch.zeros(TILE, QKV_WIDTH, dtype=projected.dtype)
    out[:HISTORY_ROWS] = projected[accepted - HISTORY_ROWS:accepted, :QKV_WIDTH]
    return out


def oracle(projected, hist, state, w: dict, accepted: int | None = None) -> dict:
    """The block from the in-projection to the gated rows in float64, on one chip's tapped tensors."""
    rows = projected.shape[0]
    x = conv_silu(projected, hist, w["taps"])
    q = l2norm(x[:, :QK_WIDTH].reshape(rows, QK_HEADS, HEAD_DIM)) * (1.0 / math.sqrt(HEAD_DIM))
    k = l2norm(x[:, QK_WIDTH:2 * QK_WIDTH].reshape(rows, QK_HEADS, HEAD_DIM))
    v = x[:, 2 * QK_WIDTH:]
    beta, g = gates(projected, w, accepted)
    o, fin = recurrence(q, k, v.reshape(rows, HEADS, HEAD_DIM), beta, g, state)
    return {"q": x[:, :QK_WIDTH], "k": x[:, QK_WIDTH:2 * QK_WIDTH], "v": v, "beta": beta, "g": g, "o": o, "fin": fin,
            "gated": gate(o, projected, w)}


# ------------------------------------------------------------------------------------------------------------- comparisons

def stats(got, want) -> dict:
    from slab.qsa_stats import stats as s
    return s(got, want)


def worst(chips: list) -> dict:
    ok = [c for c in chips if c.get("finite")]
    if len(ok) != len(chips) or not ok:
        return {"finite": False}
    return {"finite": True, "pcc": min(c["pcc"] for c in ok), "rel": max(c["rel"] for c in ok)}


def bits(x):
    """The bit patterns of a BF16 / fp32 / float64 tensor as an integer tensor (signed zeros and NaN payloads kept)."""
    import torch
    view = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32, torch.float64: torch.int64}
    return x.contiguous().view(view[x.dtype])


def bitequal(got, want) -> dict:
    """Bit for bit: equal, how many elements differ, how many of those are only a zero's sign, and the first one (row, column)."""
    if tuple(got.shape) != tuple(want.shape) or got.dtype != want.dtype:
        return {"equal": False, "shape": [list(got.shape), list(want.shape)], "dtype": [str(got.dtype), str(want.dtype)]}
    differ = bits(got) != bits(want)
    n = int(differ.sum())
    out = {"equal": n == 0, "differ": n}
    if n:
        zero_sign = differ & (got == 0) & (want == 0)
        out["zero_sign_only"] = int(zero_sign.sum())
        first = [int(i) for i in differ.nonzero()[0]]
        out["first"] = first
        out["values"] = [float(got[tuple(first)]), float(want[tuple(first)])]
    return out


def zero_signs(x) -> dict:
    """How many elements of x are +0.0 and -0.0 (the sign a masked row carries)."""
    import torch
    zero = x == 0
    neg = zero & torch.signbit(x)
    return {"pos_zero": int((zero & ~neg).sum()), "neg_zero": int(neg.sum()), "nonzero": int((~zero).sum())}


def heads_to_tokens(x, rows: int):
    """A head-major vector [12, NC, 32, 1] (gdn_pre_rows' beta_c / g_c) as token-major [T, 12]."""
    return x.reshape(HEADS, rows).transpose(0, 1).contiguous()


def compare_chip(dev: dict, w: dict, accepted: int) -> dict:
    """One chip: the demo's tensors (raw dtypes, 2-D) against the float64 oracle on its own inputs; the history's exact rows."""
    import torch
    rows = dev["projected"].shape[0]
    orc = oracle(dev["projected"], dev["hist_in"], dev["rec_in"], w, accepted if accepted < rows else None)
    out = {name: stats(dev[name], orc[name]) for name in ("q", "k", "v", "beta", "g", "gated")}
    out["o"] = stats(dev["o"], orc["o"])
    out["fin"] = stats(dev["fin"], orc["fin"])
    # the committed rows only for o and gated of a padded slab (its padded rows' outputs are not read by anything)
    if accepted < rows:
        out["o_committed"] = stats(dev["o"][:, :accepted], orc["o"][:, :accepted])
        out["gated_committed"] = stats(dev["gated"][:accepted], orc["gated"][:accepted])
    want = history(dev["projected"], accepted)
    out["history_exact"] = bitequal(dev["hist_out"], want)["equal"]
    out["rec_out_is_fin"] = bool(torch.equal(bits(dev["rec_out"]), bits(dev["fin"])))
    return out


def summary(chips: list) -> dict:
    """The worst chip of each comparison: [PCC, rel]."""
    names = [k for k in chips[0] if isinstance(chips[0][k], dict) and "finite" in chips[0][k]]
    out = {}
    for name in names:
        w_ = worst([c[name] for c in chips])
        out[name] = [w_.get("pcc"), w_.get("rel")] if w_.get("finite") else "not finite"
    out["history_exact"] = all(c["history_exact"] for c in chips)
    out["rec_out_is_fin"] = all(c["rec_out_is_fin"] for c in chips)
    return out
