"""tt/ref/ds_ref.py (Ref A'-DS) against a second implementation written here from the formulas of DeepSeek's inference/model.py. Device-free.

Every oracle below is plain float64 code (loops over tokens, heads and pairs) that calls nothing of ds_ref; the model under test is
ds_ref's float32 code on a tiny random model with the real model's structure (window-only, ratio-2 and ratio-1 layers, kv / index
sources and their consumers, the candidate source, Engram layers, per-layer SwiGLU clamps). Needs torch: run with the tt-metal
Python (the .venv-tt has none, and skips the file).
"""
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ref"))
import ds_ref  # noqa: E402

F64 = torch.float64


# ------------------------------------------------------------------------------------------------ a tiny model with the real structure
def tiny_cfg(**kw) -> ds_ref.DsConfig:
    base = dict(vocab=48, dim=64, n_layers=8, n_heads=4, head_dim=32, rope_dim=8, q_lora=32, o_lora=16, o_groups=2,
                n_experts=8, topk=2, moe_inter=32, route_scale=1.5, window=4,
                compress_ratios=(0, 0, 2, 2, 1, 1, 1, 1), kv_sources=(2, 4), index_sources=(2, 4, 6),
                index_heads=8, index_dim=32, index_topk=3, cand_source=4, cand_blocks=2, cand_block=2,
                rope_theta=10000.0, compress_rope_theta=160000.0, orig_ctx=16, rope_factor=4.0, beta_fast=32.0, beta_slow=1.0,
                eps=1e-20, hc=4, hc_iters=20, hc_eps=1e-6,
                swiglu_exp=(0.8, 0.5, 0.0, 1.0, 0.7, 0.6, 2.0, 0.9), swiglu_shexp=(0.6, 0.9, 0.5, 0.0, 1.0, 0.7, 0.8, 0.4),
                engram_layers=(1, 5), engram_rows=(11 + 13 + 17 + 19, 23 + 29 + 31 + 37), engram_ngram=3, engram_heads=2,
                engram_dim=16, engram_pad_id=2)
    base.update(kw)
    return ds_ref.DsConfig(**base)


ENGRAM_PRIMES = np.array([[11, 13, 17, 19], [23, 29, 31, 37]], dtype=np.int64)


def make_weights(cfg: ds_ref.DsConfig, seed: int = 7) -> dict:
    """Random float32 weights in torch order ([out, in]), scaled so the activations stay O(1)."""
    g = torch.Generator().manual_seed(seed)

    def rn(*shape, scale=None):
        fan = shape[-1]
        return (torch.randn(*shape, generator=g) * (scale if scale is not None else fan ** -0.5)).float()

    def norm_w(n):
        return (1 + 0.1 * torch.randn(n, generator=g)).float()
    shapes = ds_ref.expected_shapes(cfg)
    layers, experts = [], []
    for li in range(cfg.n_layers):
        W = {}
        for k in ds_ref.layer_keys(cfg, li):
            sh = shapes[k]
            if k in ("attn_norm", "q_norm", "kv_norm", "cmp_norm", "ix_k_norm", "ffn_norm"):
                W[k] = norm_w(sh[0])
            elif k == "sink":
                W[k] = torch.randn(sh[0], generator=g).float()
            elif k in ("hc_attn_fn", "hc_ffn_fn"):
                W[k] = rn(*sh, scale=0.5 * sh[1] ** -0.5)
            elif k in ("hc_attn_base", "hc_ffn_base"):
                W[k] = rn(*sh, scale=0.5)
            elif k in ("hc_attn_scale", "hc_ffn_scale"):
                W[k] = (1 + 0.2 * torch.randn(3, generator=g)).float()
            elif k == "gate_b":
                W[k] = rn(*sh, scale=0.1)
            elif k in ("eg_q", "eg_k"):
                W[k] = norm_w(sh[0] * sh[1]).reshape(sh)
            elif k == "wo_a":
                W[k] = rn(*sh)
            else:
                W[k] = rn(*sh)
        if "eg_q" in W:
            W["eg_qk"] = W["eg_q"] * W["eg_k"]
        layers.append(W)
        experts.append({r: rn(cfg.n_experts, *shapes[r]) for r in ("w1", "w2", "w3")})
    L = len(cfg.engram_layers)
    tm = torch.randint(0, 30, (cfg.vocab,), generator=g).numpy().astype(np.int64)
    mult = (torch.randint(0, 1 << 40, (L, cfg.engram_ngram), generator=g).numpy().astype(np.int64)) * 2 + 1
    primes = ENGRAM_PRIMES[:L]
    offs = np.concatenate([np.zeros((L, 1), np.int64), np.cumsum(primes, axis=1)[:, :-1]], axis=1)
    tables = [rn(int(n), cfg.engram_dim, scale=1.0) for n in cfg.engram_rows]
    return {"layers": layers, "experts": experts, "embed": rn(cfg.vocab, cfg.dim, scale=1.0), "head": rn(cfg.vocab, cfg.dim),
            "out_norm": norm_w(cfg.dim), "token_map": tm, "mult": mult, "primes": primes, "offsets": offs, "tables": tables}


class MemWeights:
    """ds_ref's weight interface over make_weights' tensors."""

    def __init__(self, cfg, w):
        self.cfg, self.wt = cfg, w
        self.hasher = ds_ref.EngramHasher(w["token_map"], w["mult"], w["primes"], w["offsets"], cfg.engram_ngram, cfg.engram_heads,
                                          cfg.engram_pad_id)

    def layer(self, li):
        return self.wt["layers"][li]

    def experts(self, li, ids):
        E = self.wt["experts"][li]
        return {int(e): (E["w1"][e], E["w2"][e], E["w3"][e]) for e in ids}

    def embed_rows(self, ids):
        return self.wt["embed"][torch.as_tensor(list(ids), dtype=torch.long)]

    def head(self):
        return self.wt["head"]

    def out_norm(self):
        return self.wt["out_norm"]

    def engram_rows(self, li, rows):
        return self.wt["tables"][self.cfg.engram_layers.index(li)][torch.as_tensor(np.asarray(rows), dtype=torch.long)]

    def engram_hasher(self):
        return self.hasher


def rel_err(got, want) -> float:
    return float((got.double() - want.double()).abs().max() / want.double().abs().max())


# ------------------------------------------------------------------------------------------------ oracles (float64, from the formulas)
def e4m3_values() -> np.ndarray:
    """Every finite non-negative E4M3 (fn) value, indexed by its 7-bit code (exponent bias 7, 3 mantissa bits, no inf, 0x7f = NaN)."""
    vals = []
    for code in range(127):
        e, m = code >> 3, code & 7
        vals.append(m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))
    return np.array(vals)


E4M3 = e4m3_values()


def o_e4m3(x: np.ndarray) -> np.ndarray:
    """Nearest E4M3 value, ties to the even code; inputs within [-448, 448]."""
    a = np.abs(x)
    d = np.abs(a[..., None] - E4M3)
    best = d.min(-1, keepdims=True)
    cand = d == best
    code = np.where(cand.sum(-1) > 1, np.argmax(cand & (np.arange(127) % 2 == 0), -1), np.argmax(cand, -1))
    return np.copysign(E4M3[code], x)


E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def o_e2m1(v: float) -> float:
    a = abs(v)
    d = [abs(a - g) for g in E2M1]
    best = min(d)
    codes = [i for i, x in enumerate(d) if x == best]
    code = codes[0] if len(codes) == 1 else next(i for i in codes if i % 2 == 0)
    return math.copysign(E2M1[code], v)


def o_fp8(x: np.ndarray, block=32) -> np.ndarray:
    v = x.astype(np.float32).reshape(*x.shape[:-1], -1, block)
    amax = np.maximum(np.abs(v).max(-1, keepdims=True), 1e-4).astype(np.float64)
    s = 2.0 ** np.ceil(np.log2(amax / 448.0))
    return (o_e4m3(np.clip(v / s, -448, 448)) * s).reshape(x.shape)


def o_fp4(x: np.ndarray, block: int, e4m3: bool) -> np.ndarray:
    v = x.astype(np.float32).reshape(-1, block)
    out = np.empty_like(v, dtype=np.float64)
    for r in range(v.shape[0]):
        amax = float(np.abs(v[r]).max())
        if e4m3:
            s = float(o_e4m3(np.array(np.float32(max(amax, 6 * 2.0 ** -9) / 6.0))))
        else:
            s = 2.0 ** math.ceil(math.log2(max(amax, 6 * 2.0 ** -126) / 6.0))
        for c in range(block):
            q = float(np.float32(v[r, c]) / np.float32(s))
            out[r, c] = o_e2m1(min(max(q, -6.0), 6.0)) * s
    return out.reshape(x.shape)


def o_rms(x, w, eps):
    x = x.to(F64)
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps) * (w.to(F64) if w is not None else 1.0)


def o_freqs(cfg, compressed: bool) -> list[float]:
    d = cfg.rope_dim
    base = cfg.compress_rope_theta if compressed else cfg.rope_theta
    f = [base ** (-(2 * i) / d) for i in range(d // 2)]
    if compressed and cfg.orig_ctx > 0:
        def corr(rot):
            return d * math.log(cfg.orig_ctx / (rot * 2 * math.pi)) / (2 * math.log(base))
        lo, hi = max(math.floor(corr(cfg.beta_fast)), 0), min(math.ceil(corr(cfg.beta_slow)), d - 1)
        f = [fi / cfg.rope_factor * r + fi * (1 - r) for fi, r in
             ((fi, min(max((i - lo) / max(hi - lo, 1e-3), 0.0), 1.0)) for i, fi in enumerate(f))]
    return f


def o_rot(v, pos: int, freqs, inverse=False):
    """Rotate the last 2 * len(freqs) values of v (1-D) as adjacent pairs."""
    v = v.clone().to(F64)
    rd = 2 * len(freqs)
    for i, f in enumerate(freqs):
        a = -pos * f if inverse else pos * f
        x, y = float(v[-rd + 2 * i]), float(v[-rd + 2 * i + 1])
        v[-rd + 2 * i], v[-rd + 2 * i + 1] = x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)
    return v


def o_hc_split(m, scale, base, hc, iters, eps):
    m, scale, base = [float(x) for x in m], [float(x) for x in scale], [float(x) for x in base]
    sig = lambda z: 1 / (1 + math.exp(-z))  # noqa: E731
    pre = [sig(m[i] * scale[0] + base[i]) + eps for i in range(hc)]
    post = [2 * sig(m[hc + i] * scale[1] + base[hc + i]) for i in range(hc)]
    c = [[m[2 * hc + j * hc + k] * scale[2] + base[2 * hc + j * hc + k] for k in range(hc)] for j in range(hc)]
    for j in range(hc):
        mx = max(c[j])
        e = [math.exp(x - mx) for x in c[j]]
        s = sum(e)
        c[j] = [x / s + eps for x in e]

    def col():
        for k in range(hc):
            s = sum(c[j][k] for j in range(hc))
            for j in range(hc):
                c[j][k] /= s + eps

    def row():
        for j in range(hc):
            s = sum(c[j])
            c[j] = [x / (s + eps) for x in c[j]]
    col()
    for _ in range(iters - 1):
        row()
        col()
    return torch.tensor(pre, dtype=F64), torch.tensor(post, dtype=F64), torch.tensor(c, dtype=F64)


def o_hc(h, fn, scale, base, cfg):
    """Per token: (pre [T, hc], post [T, hc], comb [T, hc, hc])."""
    T = h.shape[0]
    pres, posts, combs = [], [], []
    for t in range(T):
        x = h[t].reshape(-1).to(F64)
        r = 1 / math.sqrt(float((x * x).mean()) + cfg.eps)
        m = [float(fn[i].to(F64) @ x) * r for i in range(fn.shape[0])]
        p, q, c = o_hc_split(m, scale, base, cfg.hc, cfg.hc_iters, cfg.hc_eps)
        pres.append(p)
        posts.append(q)
        combs.append(c)
    return torch.stack(pres), torch.stack(posts), torch.stack(combs)


def o_hc_pre(h, mix):
    return torch.stack([sum(float(mix[t, k]) * h[t, k].to(F64) for k in range(h.shape[1])) for t in range(h.shape[0])])


def o_hc_post(y, res, post, comb):
    T, hc = res.shape[0], res.shape[1]
    out = torch.empty(T, hc, res.shape[2], dtype=F64)
    for t in range(T):
        for k in range(hc):
            out[t, k] = float(post[t, k]) * y[t].to(F64) + sum(float(comb[t, j, k]) * res[t, j].to(F64) for j in range(hc))
    return out


def o_softplus(z):
    return math.log1p(math.exp(z)) if z < 30 else z


def o_route(x_t, gate_w, gate_b, cfg):
    logits = [float(gate_w[e].to(F64) @ x_t.to(F64)) for e in range(cfg.n_experts)]
    s = [math.sqrt(o_softplus(z)) for z in logits]
    order = sorted(range(cfg.n_experts), key=lambda e: -(s[e] + float(gate_b[e])))[:cfg.topk]
    tot = sum(s[e] for e in order)
    return order, [s[e] / (tot + 1e-20) * cfg.route_scale for e in order]


def o_swiglu(g, u, lim):
    g, u = g.to(F64), u.to(F64)
    if lim > 0:
        u = u.clamp(-lim, lim)
        g = torch.minimum(g, torch.tensor(lim, dtype=F64))
    return g / (1 + torch.exp(-g)) * u


def o_moe(li, x, W, E, cfg):
    y = torch.zeros(x.shape[0], cfg.dim, dtype=F64)
    for t in range(x.shape[0]):
        xt = x[t].to(F64)
        order, wts = o_route(xt, W["gate_w"], W["gate_b"], cfg)
        for e, w in zip(order, wts):
            h = o_swiglu(E["w1"][e].to(F64) @ xt, E["w3"][e].to(F64) @ xt, cfg.swiglu_exp[li])
            y[t] += E["w2"][e].to(F64) @ (w * h)
        y[t] += W["sh_w2"].to(F64) @ o_swiglu(W["sh_w1"].to(F64) @ xt, W["sh_w3"].to(F64) @ xt, cfg.swiglu_shexp[li])
    return y


def o_engram_rows(cfg, w, tokens: list[int], layer_idx: int) -> list[list[int]]:
    """Per position, the absolute table rows of its (ngram size, head) columns, with Python integers."""
    tm, mult, primes, offs = w["token_map"], w["mult"][layer_idx], w["primes"][layer_idx], w["offsets"][layer_idx]
    pad = int(tm[cfg.engram_pad_id])
    out = []
    for p in range(len(tokens)):
        cols = []
        for n in range(2, cfg.engram_ngram + 1):
            hsh = 0
            for s in range(n):
                tok = int(tm[tokens[p - s]]) if p - s >= 0 else pad
                hsh ^= tok * int(mult[s])
            for hd in range(cfg.engram_heads):
                c = (n - 2) * cfg.engram_heads + hd
                cols.append(hsh % int(primes[c]) + int(offs[c]))
        out.append(cols)
    return out


def o_engram(cfg, w, li, W, h, tokens):
    k = cfg.engram_layers.index(li)
    rows = o_engram_rows(cfg, w, tokens, k)
    out = torch.empty(h.shape, dtype=F64)
    d = cfg.dim
    for t, cols in enumerate(rows):
        e = torch.cat([w["tables"][k][r].to(F64) for r in cols])
        kv = W["eg_wkv"].to(F64) @ e
        key, value = kv[:cfg.hc * d].reshape(cfg.hc, d), kv[cfg.hc * d:]
        for c in range(cfg.hc):
            hc_ = h[t, c].to(F64)
            rstd = 1 / math.sqrt(float((hc_ * hc_).mean()) + cfg.eps) / math.sqrt(float((key[c] * key[c]).mean()) + cfg.eps)
            dot = float((hc_ * W["eg_q"][c].to(F64) * W["eg_k"][c].to(F64) * key[c]).sum()) * rstd / math.sqrt(d)
            gate = 1 / (1 + math.exp(-math.copysign(math.sqrt(max(abs(dot), 1e-6)), dot)))
            out[t, c] = hc_ + gate * value
    return out


def o_compress(cfg, li, W, X):
    """Latents of every complete group of X (whole sequence), RoPE-free: list of [D] float64."""
    r = cfg.compress_ratios[li]
    out = []
    for j in range(X.shape[0] // r):
        xs = X[j * r:(j + 1) * r].to(F64)
        kv = xs @ W["cmp_wkv"].to(F64).T
        if r == 1:
            z = kv[0]
        else:
            sc = xs @ W["cmp_wgate"].to(F64).T
            z = (torch.softmax(sc, dim=0) * kv).sum(0)
        out.append(o_rms(z, W["cmp_norm"], cfg.eps))
    return out


def o_candidates(cfg, scores: list[float], n_vis: int) -> set[int]:
    """Positions inside the kept blocks: the block of the newest position, then the best blocks by their best visible score."""
    B = cfg.cand_block
    blocks = {}
    for j in range(n_vis):
        blocks[j // B] = max(blocks.get(j // B, -math.inf), scores[j])
    last = (n_vis - 1) // B
    ranked = sorted(blocks, key=lambda b: (b != last, -blocks[b]))[:cfg.cand_blocks]
    return {j for b in ranked for j in range(b * B, b * B + B) if j < n_vis}


def o_attention(cfg, li, W, X, sh):
    """Attention.forward for a whole sequence (start_pos 0) from the formulas; sh carries what sources hand to later layers."""
    T = X.shape[0]
    H, D, rd, win = cfg.n_heads, cfg.head_dim, cfg.rope_dim, cfg.window
    ratio = cfg.compress_ratios[li]
    f = o_freqs(cfg, ratio > 0)
    X = X.to(F64)
    qr = o_rms(X @ W["wq_a"].to(F64).T, W["q_norm"], cfg.eps)
    q = (qr @ W["wq_b"].to(F64).T).reshape(T, H, D)
    q = torch.stack([torch.stack([o_rot(q[t, h], t, f) for h in range(H)]) for t in range(T)])
    kv = o_rms(X @ W["wkv"].to(F64).T, W["kv_norm"], cfg.eps)
    kv = torch.stack([o_rot(kv[t], t, f) for t in range(T)])
    sel = [[] for _ in range(T)]
    if ratio:
        if li in cfg.kv_sources:
            lat = o_compress(cfg, li, W, X)
            sh["ckv"] = [o_rot(z, j * ratio, f) for j, z in enumerate(lat)]
            if li in cfg.index_sources:
                sh["ik"] = [o_rot(o_rms(W["ix_wk"].to(F64) @ z, W["ix_k_norm"], cfg.eps), j * ratio, f) for j, z in enumerate(lat)]
        if li in cfg.index_sources:
            IH, ID = cfg.index_heads, cfg.index_dim
            iq = (qr @ W["ix_wq_b"].to(F64).T).reshape(T, IH, ID)
            wts = (X @ W["ix_proj"].to(F64).T) * ID ** -0.5 * IH ** -0.5
            cand = []
            for t in range(T):
                n_vis = (t + 1) // ratio
                qs = [o_rot(iq[t, h], t, f) for h in range(IH)]
                sc = [sum(max(float(qs[h] @ sh["ik"][j]), 0.0) * float(wts[t, h]) for h in range(IH)) for j in range(n_vis)]
                if li == cfg.cand_source:
                    cand.append(o_candidates(cfg, sc, n_vis))
                elif 0 <= cfg.cand_source < li:
                    sc = [s if j in sh["cand"][t] else -math.inf for j, s in enumerate(sc)]
                sel[t] = sorted(sorted(range(n_vis), key=lambda j: -sc[j])[:cfg.index_topk])
            if li == cfg.cand_source:
                sh["cand"] = cand
            sh["sel"] = sel
        sel = sh["sel"]
    out = torch.empty(T, H, D, dtype=F64)
    for t in range(T):
        keys = [kv[u] for u in range(max(0, t - win + 1), t + 1)] + [sh["ckv"][j] for j in sel[t]]
        K = torch.stack(keys)
        for h in range(H):
            s = (K @ q[t, h]) * D ** -0.5
            sink = float(W["sink"][h])
            m = max(float(s.max()), sink)
            p = torch.exp(s - m)
            o = (p[:, None] * K).sum(0) / (float(p.sum()) + math.exp(sink - m))
            out[t, h] = o_rot(o, t, f, inverse=True)
    G = cfg.o_groups
    og = out.reshape(T, G, -1)
    y = torch.cat([og[:, g] @ W["wo_a"][g].to(F64).T for g in range(G)], -1)
    return y @ W["wo_b"].to(F64).T


def o_forward(cfg, w, tokens):
    """The whole prefill from the formulas (model.py Transformer.forward + Block.forward), float64; logits of every position."""
    T = len(tokens)
    h = w["embed"][torch.tensor(tokens)].to(F64).unsqueeze(1).repeat(1, cfg.hc, 1)
    pre = torch.zeros(T, cfg.hc, dtype=F64)
    pre[:, 0] = 1
    sh = {}
    for li in range(cfg.n_layers):
        W, E = w["layers"][li], w["experts"][li]
        if li in cfg.engram_layers:
            h = o_engram(cfg, w, li, W, h, tokens)
        res = h
        a_pre, a_post, a_comb = o_hc(h, W["hc_attn_fn"], W["hc_attn_scale"], W["hc_attn_base"], cfg)
        x = o_rms(o_hc_pre(h, pre), W["attn_norm"], cfg.eps)
        h = o_hc_post(o_attention(cfg, li, W, x, sh), res, a_post, a_comb)
        res = h
        f_pre, f_post, f_comb = o_hc(h, W["hc_ffn_fn"], W["hc_ffn_scale"], W["hc_ffn_base"], cfg)
        x = o_rms(o_hc_pre(h, a_pre), W["ffn_norm"], cfg.eps)
        h = o_hc_post(o_moe(li, x, W, E, cfg), res, f_post, f_comb)
        pre = f_pre
    x = o_rms(o_hc_pre(h, pre), w["out_norm"], cfg.eps)
    return x @ w["head"].to(F64).T


# ------------------------------------------------------------------------------------------------ the roundings
def test_fp8_round_matches_the_e4m3_grid_with_power_of_two_scales():
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((6, 128)) * np.exp(rng.uniform(-12, 8, (6, 1)))).astype(np.float32)
    x[0, :32] = 0.0                                                          # amax below 1e-4: the clamp
    got = ds_ref.fp8_round(torch.from_numpy(x)).numpy()
    assert np.array_equal(got, o_fp8(x).astype(np.float32))


def test_fp4_round_both_scale_forms():
    rng = np.random.default_rng(2)
    x = (rng.standard_normal((4, 64)) * np.exp(rng.uniform(-6, 4, (4, 1)))).astype(np.float32)
    x[1, 5] = 0.75 * 2.0 ** math.ceil(math.log2(np.abs(x[1, :32]).max() / 6))   # an exact tie (0.75 -> 1.0)
    for block, e4 in ((32, False), (16, True)):
        got = ds_ref.fp4_round(torch.from_numpy(x), block, e4).numpy()
        assert np.allclose(got, o_fp4(x, block, e4), rtol=0, atol=0), (block, e4)


def test_e2m1_ties_go_to_the_even_code():
    v = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -5.0, 0.3, 5.9])
    assert ds_ref.e2m1_round(v).tolist() == [o_e2m1(float(x)) for x in v]
    assert ds_ref.e2m1_round(v).tolist()[:7] == [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]


# ------------------------------------------------------------------------------------------------ the pieces
def test_rms_norm_uses_eps_1e20_everywhere_including_the_final_norm():
    x = torch.full((1, 8), 1e-11)                                              # mean square 1e-22: eps decides the scale
    got = ds_ref.rms_norm(x, None, 1e-20)
    assert abs(float(got[0, 0]) - 1e-11 / math.sqrt(1e-22 + 1e-20)) < 1e-6
    assert float(ds_ref.rms_norm(x, None, 1e-6)[0, 0]) < 1e-7                  # 1e-6 (the eps the port uses at the end) would flatten it
    assert np.float32(ds_ref.DsConfig().eps) == np.float32(1e-20)              # model.py: norm_eps for blocks AND Transformer.norm


def test_rope_tables_plain_and_yarn():
    for cfg in (tiny_cfg(), ds_ref.DsConfig()):
        for comp in (False, True):
            got = ds_ref.rope_freqs(cfg, comp).double()
            want = torch.tensor(o_freqs(cfg, comp), dtype=F64)
            assert torch.allclose(got, want, rtol=2e-6), (comp, got, want)
    real = ds_ref.DsConfig()
    f = ds_ref.rope_freqs(real, True).double()
    plain = torch.tensor([160000.0 ** (-(2 * i) / 64) for i in range(32)], dtype=F64)
    # YaRN band of the released geometry: corrected dims 15.45 (beta_fast 32) and 24.71 (beta_slow 1) -> low 15, high 25
    assert torch.allclose(f[:16], plain[:16], rtol=2e-6) and torch.allclose(f[25:], plain[25:] / 16, rtol=2e-6)
    assert torch.allclose(f[20], plain[20] / 16 * 0.5 + plain[20] * 0.5, rtol=2e-6)


def test_rope_rotates_adjacent_pairs_and_inverse_undoes_it():
    cfg = tiny_cfg()
    x = torch.randn(5, 3, 32)
    pos = torch.arange(10, 15)
    fc = ds_ref.rope_table(cfg, True, pos)
    y = ds_ref.rope_tail(x, fc, cfg.rope_dim)
    f = o_freqs(cfg, True)
    for t in range(5):
        for h in range(3):
            assert torch.allclose(y[t, h].double(), o_rot(x[t, h], 10 + t, f), atol=1e-5)
    assert torch.equal(y[..., :-8], x[..., :-8])
    assert torch.allclose(ds_ref.rope_tail(y, fc, cfg.rope_dim, inverse=True), x, atol=1e-5)


def test_hc_mixes_sinkhorn_pre_post():
    cfg = tiny_cfg()
    w = make_weights(cfg)
    W = w["layers"][0]
    h = torch.randn(3, cfg.hc, cfg.dim)
    pre, post, comb = ds_ref.hc_mixes(h, W["hc_attn_fn"], W["hc_attn_scale"], W["hc_attn_base"], cfg)
    op, oq, oc = o_hc(h, W["hc_attn_fn"], W["hc_attn_scale"], W["hc_attn_base"], cfg)
    assert torch.allclose(pre.double(), op, atol=1e-6) and torch.allclose(post.double(), oq, atol=1e-6)
    assert torch.allclose(comb.double(), oc, atol=1e-6)
    assert torch.allclose(comb.sum(-2), torch.ones(3, cfg.hc), atol=1e-5)    # columns end normalised (rows close to 1)
    y, res = torch.randn(3, cfg.dim), torch.randn(3, cfg.hc, cfg.dim)
    assert torch.allclose(ds_ref.hc_post(y, res, post, comb).double(), o_hc_post(y, res, oq, oc), atol=1e-5)
    assert torch.allclose(ds_ref.hc_pre(res, pre).double(), o_hc_pre(res, op), atol=1e-5)


def test_router_ranks_with_the_fp32_bias_and_weights_from_unbiased_scores():
    cfg = tiny_cfg(n_experts=6, topk=3)
    x = torch.randn(4, 8)
    gw = torch.randn(6, 8)
    gb = torch.tensor([0.0, 0.9, -0.5, 0.3, 0.5000, 0.5001])
    gw[5] = gw[4]                                                            # experts 4 and 5 score the same: the bias decides,
    wts, idx = ds_ref.route(x, gw, gb, cfg)                                  # by 1e-4 (BF16 would tie them: both round to 0.5)
    for t in range(4):
        order, ow = o_route(x[t], gw, gb, cfg)
        assert sorted(idx[t].tolist()) == sorted(order)
        got = dict(zip(idx[t].tolist(), wts[t].tolist()))
        assert all(abs(got[e] - v) < 1e-5 for e, v in zip(order, ow))
        assert abs(sum(got.values()) - 1.5) < 1e-5
        assert not (4 in got and 5 not in got)


def test_swiglu_clamps_up_both_sides_and_gate_from_above_only():
    g = torch.tensor([-20.0, -3.0, 0.5, 7.0, 30.0])
    u = torch.tensor([-50.0, 4.0, -0.2, 9.0, 12.0])
    for lim in (10.0, 3.0, 0.0):
        assert torch.allclose(ds_ref.swiglu(g, u, lim).double(), o_swiglu(g, u, lim), atol=1e-6)
    assert abs(float(ds_ref.swiglu(torch.tensor([-20.0]), torch.tensor([1.0]), 10.0))) < 1e-7   # gate -20 not lifted to -10 (-4.5e-4)


def test_engram_hash_and_gate():
    cfg = tiny_cfg()
    w = make_weights(cfg)
    mw = MemWeights(cfg, w)
    toks = [5, 9, 9, 2, 17, 40, 3, 3, 3, 11]
    full = mw.hasher.ids(toks, 0, len(toks))
    for k in range(2):
        assert full[:, k].tolist() == o_engram_rows(cfg, w, toks, k)
    step = mw.hasher.ids(toks, 7, 3)                                          # decode: the history before position 7 is used
    assert np.array_equal(step, full[7:])
    li = cfg.engram_layers[1]
    h = torch.randn(len(toks), cfg.hc, cfg.dim)
    model = ds_ref.DsModel(cfg, mw, act_quant="off")
    got = model.engram(li, w["layers"][li], h, full[:, 1])
    assert rel_err(got, o_engram(cfg, w, li, w["layers"][li], h, toks)) < 1e-5


def test_compressor_ratio_2_and_1_with_partial_groups_across_decode_steps():
    cfg = tiny_cfg()
    w = make_weights(cfg)
    model = ds_ref.DsModel(cfg, MemWeights(cfg, w), act_quant="off")
    X = torch.randn(9, cfg.dim)
    for li in (2, 4):                                                         # ratio 2 and ratio 1 sources
        W = w["layers"][li]
        want = o_compress(cfg, li, W, X)
        for split in (9, 5, 4, 1):                                            # prefill `split` tokens, then one a step
            st = model.new_state()
            got = []
            out = model.compress(li, W, X[:split], 0, st)
            if out is not None:
                got += list(out)
            for t in range(split, 9):
                out = model.compress(li, W, X[t:t + 1], t, st)
                if out is not None:
                    got += list(out)
            assert len(got) == len(want), (li, split)
            for a, b in zip(got, want):
                assert torch.allclose(a.double(), b, atol=1e-5), (li, split)


def test_window_indices_prefill_and_ring():
    w = ds_ref.window_indices(4, 6, 0)
    assert w.tolist() == [[0, -1, -1, -1], [0, 1, -1, -1], [0, 1, 2, -1], [0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]]
    assert ds_ref.window_indices(4, 1, 2).tolist() == [[-1, 0, 1, 2]]
    assert ds_ref.window_indices(4, 1, 9).tolist() == [[2, 3, 0, 1]]


def test_select_candidate_blocks():
    s = torch.tensor([[0.5, 2.0, -1.0, 0.1, 3.0, float("-inf"), float("-inf")]])
    got = ds_ref.select_candidate_blocks(s, torch.tensor([[5]]), 2, 2)       # 5 visible: blocks {0,1} 2.0, {2,3} 0.1, {4} pinned
    assert got.tolist() == [[True, True, False, False, True, True, False]]
    assert sorted(j for j in range(5) if got[0, j]) == sorted(o_candidates(tiny_cfg(), s[0, :5].tolist(), 5))


def test_indexer_topk_and_candidate_masking():
    cfg = tiny_cfg()
    w = make_weights(cfg, seed=3)
    model = ds_ref.DsModel(cfg, MemWeights(cfg, w), act_quant="off")
    X = torch.randn(11, cfg.dim)
    st, rt, sh = model.new_state(), ds_ref.Runtime(), {}
    for li in (4, 6):                                                         # the candidate source (ratio 1, owns keys), then a user
        W = w["layers"][li]
        qr = ds_ref.rms_norm(X @ W["wq_a"].T, W["q_norm"], cfg.eps)
        latent = model.compress(li, W, X, 0, st) if li in cfg.kv_sources else None
        if li in cfg.kv_sources:
            rt.cmp_src = li
        got = model.indexer(li, W, X, qr, latent, 0, 100, st, rt)
        o_attention(cfg, li, W, X, sh)
        for t in range(11):
            mine = sorted(int(j) - 100 for j in got[t].tolist() if j >= 0)
            assert mine == sh["sel"][t], (li, t, mine, sh["sel"][t])
        assert all(len(s) == min(cfg.index_topk, t + 1) for t, s in enumerate(sh["sel"]))


# ------------------------------------------------------------------------------------------------ whole forwards
def run_prefill(cfg, w, tokens, act_quant="off"):
    model = ds_ref.DsModel(cfg, MemWeights(cfg, w), act_quant=act_quant)
    x, _ = model.forward([(tokens, 0, model.new_state())])
    return model.logits(x)


TOKENS = [0, 17, 5, 9, 9, 2, 33, 40, 3, 3, 11, 25]


def test_attention_layer_with_window_compressed_rows_sinks_and_output_rope():
    cfg = tiny_cfg(index_topk=64)                                             # every visible compressed row selected
    w = make_weights(cfg, seed=5)
    model = ds_ref.DsModel(cfg, MemWeights(cfg, w), act_quant="off")
    X = torch.randn(9, cfg.dim)
    for li in (0, 2, 4):
        st, rt = model.new_state(), ds_ref.Runtime()
        got = model.attention(li, w["layers"][li], X, 0, st, rt)
        want = o_attention(cfg, li, w["layers"][li], X, {})
        assert rel_err(got, want) < 1e-5, li
        st, rt = model.new_state(), ds_ref.Runtime()                          # prefill 6 (a partial ratio-2 group), decode 3
        model.attention(li, w["layers"][li], X[:6], 0, st, rt)
        for t in range(6, 9):
            rt = ds_ref.Runtime()
            got = model.attention(li, w["layers"][li], X[t:t + 1], t, st, rt)
            st.pos = t + 1
            assert rel_err(got[0], want[t]) < 1e-5, (li, t)


def test_whole_prefill_matches_the_formula_forward():
    cfg = tiny_cfg()
    w = make_weights(cfg)
    got = run_prefill(cfg, w, TOKENS)
    want = o_forward(cfg, w, TOKENS)
    assert rel_err(got, want) < 1e-4
    assert torch.equal(got.argmax(-1), want.argmax(-1))


@pytest.mark.parametrize("act_quant", ["off", "model"])
def test_prefill_then_decode_equals_one_token_at_a_time(act_quant):
    cfg = tiny_cfg()
    w = make_weights(cfg, seed=11)
    want = run_prefill(cfg, w, TOKENS, act_quant)
    for split in (1, 5, 8):                                                   # split 1: every token a step
        model = ds_ref.DsModel(cfg, MemWeights(cfg, w), act_quant=act_quant)
        st = model.new_state()
        x, _ = model.forward([(TOKENS[:split], 0, st)])
        rows = [model.logits(x)]
        for t in range(split, len(TOKENS)):
            x, _ = model.forward([([TOKENS[t]], t, st)])
            rows.append(model.logits(x))
        got = torch.cat(rows)
        assert rel_err(got, want) < 1e-5, (act_quant, split, rel_err(got, want))


def test_batch_of_sequences_equals_each_alone():
    cfg = tiny_cfg()
    w = make_weights(cfg)
    model = ds_ref.DsModel(cfg, MemWeights(cfg, w), act_quant="model")
    a, b = TOKENS, [1, 2, 3, 4, 5, 6, 7]
    x, segs = model.forward([(a, 0, model.new_state()), (b, 0, model.new_state())])
    both = model.logits(x)
    assert rel_err(both[segs[0][0]:segs[0][1]], run_prefill(cfg, w, a, "model")) < 1e-5
    assert rel_err(both[segs[1][0]:segs[1][1]], run_prefill(cfg, w, b, "model")) < 1e-5


def test_rounding_sites_per_mode(monkeypatch):
    """model: an FP8 input for every GEMM whose model.py weight is FP8/FP4 plus the explicit calls; explicit: the explicit calls only."""
    cfg = tiny_cfg()
    w = make_weights(cfg)
    T = len(TOKENS)
    for mode in ("model", "explicit", "off"):
        calls = {"fp8": 0, "fp4": 0}
        real8, real4 = ds_ref.fp8_round, ds_ref.fp4_round

        def c8(x, block=32):
            calls["fp8"] += 1
            return real8(x, block)

        def c4(x, block, e4m3):
            calls["fp4"] += 1
            return real4(x, block, e4m3)
        monkeypatch.setattr(ds_ref, "fp8_round", c8)
        monkeypatch.setattr(ds_ref, "fp4_round", c4)
        model = ds_ref.DsModel(cfg, MemWeights(cfg, w), act_quant=mode)
        used = {}

        def after(li, h, segs):
            if li >= 0:
                used[li] = len(torch.unique(model.last_route[0]))
        model.forward([(TOKENS, 0, model.new_state())], after_layer=after)
        monkeypatch.undo()
        want8 = want4 = 0
        for li in range(cfg.n_layers):
            r = cfg.compress_ratios[li]
            explicit = 2                                                      # window KV, attention output before wo_a
            gemm = 3 + (li in cfg.index_sources and r > 0)                    # x (wq_a, wkv), qr (wq_b), o (wo_b) [+ qr (indexer wq_b)]
            gemm += 2 + used[li] + (li in cfg.engram_layers)                  # MoE x, shared w2 input, each expert's w2 input [+ Engram e]
            want8 += explicit + (gemm if mode == "model" else 0)
            if r and mode != "off":
                want4 += (li in cfg.kv_sources and T >= r) * (1 + (li in cfg.index_sources)) + (li in cfg.index_sources)
        if mode == "off":
            want8 = 0
        assert calls == {"fp8": want8, "fp4": want4}, (mode, calls, want8, want4)


# ------------------------------------------------------------------------------------------------ the GGUF path
def write_gguf(path: Path, kv: dict, tensors: list):
    """A minimal GGUF v3: kv values are (kind, value); tensors are (name, array in torch order, ggml type)."""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    def val(kind, v):
        if kind == "u16":
            return struct.pack("<IH", 2, v)
        if kind == "i32":
            return struct.pack("<Ii", 5, v)
        if kind == "u32":
            return struct.pack("<II", 4, v)
        if kind == "f32":
            return struct.pack("<If", 6, v)
        if kind == "bool":
            return struct.pack("<I?", 7, v)
        if kind == "str":
            return struct.pack("<I", 8) + s(v)
        if kind == "ai32":
            return struct.pack("<IIQ", 9, 5, len(v)) + struct.pack(f"<{len(v)}i", *v)
        if kind == "af32":
            return struct.pack("<IIQ", 9, 6, len(v)) + struct.pack(f"<{len(v)}f", *v)
        if kind == "astr":
            return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(s(x) for x in v)
        raise ValueError(kind)
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for k, (kind, v) in kv.items():
        out += s(k) + val(kind, v)
    data, off = bytearray(), 0
    for name, arr, gt, *logical in tensors:                                       # logical: the element shape of a block-quantized array
        ne = list(reversed(logical[0] if logical else arr.shape))
        out += s(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne) + struct.pack("<IQ", gt, off)
        b = arr.tobytes()
        b += b"\0" * (-len(b) % 32)
        data += b
        off += len(b)
    out += b"\0" * (-len(out) % 32)
    path.write_bytes(bytes(out + data))


def q8_0_bytes(x: np.ndarray) -> np.ndarray:
    """ggml's Q8_0 blocks of a float32 [..., K] (K a multiple of 32): per 32 values an f16 scale amax / 127, then 32 int8."""
    b = x.reshape(-1, x.shape[-1] // 32, 32).astype(np.float32)
    d = (np.abs(b).max(-1) / 127).astype(np.float16)
    df = d.astype(np.float32)
    q = np.round(b / np.where(df > 0, df, 1)[..., None]).clip(-127, 127).astype(np.int8)
    return np.concatenate([d[..., None].view(np.uint8), q.view(np.uint8)], -1).reshape(-1)


def bf16_bits(x: np.ndarray) -> np.ndarray:
    u = x.astype("<f4").view("<u4").astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")              # round to nearest even


def gguf_of(cfg, w, d: Path, split: bool = False, types: dict | None = None):
    """The tiny model as a pack: one file, or (split) two shards the way gguf-split writes them, shard 2 with only the split keys.
    types: {tensor name: 8 (Q8_0) or 30 (BF16)} for tensors stored in that type instead of F32."""
    A = "deepseek41."
    kv = {"general.architecture": ("str", "deepseek41"), A + "block_count": ("u32", cfg.n_layers),
          A + "embedding_length": ("u32", cfg.dim), A + "attention.head_count": ("u32", cfg.n_heads),
          A + "attention.key_length": ("u32", cfg.head_dim), A + "rope.dimension_count": ("u32", cfg.rope_dim),
          A + "attention.q_lora_rank": ("u32", cfg.q_lora), A + "attention.output_lora_rank": ("u32", cfg.o_lora),
          A + "attention.output_group_count": ("u32", cfg.o_groups), A + "expert_count": ("u32", cfg.n_experts),
          A + "expert_used_count": ("u32", cfg.topk), A + "expert_feed_forward_length": ("u32", cfg.moe_inter),
          A + "expert_weights_scale": ("f32", cfg.route_scale), A + "expert_weights_norm": ("bool", True),
          A + "expert_scoring_func": ("str", "sqrtsoftplus"), A + "attention.sliding_window": ("u32", cfg.window),
          A + "attention.compress_ratios": ("ai32", list(cfg.compress_ratios)), A + "kv_source_layer_ids": ("ai32", list(cfg.kv_sources)),
          A + "index_source_layer_ids": ("ai32", list(cfg.index_sources)), A + "attention.indexer.head_count": ("u32", cfg.index_heads),
          A + "attention.indexer.key_length": ("u32", cfg.index_dim), A + "attention.indexer.top_k": ("u32", cfg.index_topk),
          A + "attention.candidate_source_layer_id": ("u32", cfg.cand_source), A + "attention.candidate_topk_blocks": ("u32", cfg.cand_blocks),
          A + "attention.candidate_block_size": ("u32", cfg.cand_block), A + "rope.freq_base": ("f32", cfg.rope_theta),
          A + "attention.compress_rope_freq_base": ("f32", cfg.compress_rope_theta),
          A + "rope.scaling.original_context_length": ("u32", cfg.orig_ctx), A + "rope.scaling.factor": ("f32", cfg.rope_factor),
          A + "rope.scaling.yarn_beta_fast": ("f32", cfg.beta_fast), A + "rope.scaling.yarn_beta_slow": ("f32", cfg.beta_slow),
          A + "attention.layer_norm_rms_epsilon": ("f32", cfg.eps), A + "hyper_connection.count": ("u32", cfg.hc),
          A + "hyper_connection.sinkhorn_iterations": ("u32", cfg.hc_iters), A + "hyper_connection.epsilon": ("f32", cfg.hc_eps),
          A + "swiglu_clamp_exp": ("af32", list(cfg.swiglu_exp)), A + "swiglu_clamp_shexp": ("af32", list(cfg.swiglu_shexp)),
          A + "engram.layer_ids": ("ai32", list(cfg.engram_layers)), A + "engram.num_embeddings": ("ai32", list(cfg.engram_rows)),
          A + "engram_max_ngram_size": ("u32", cfg.engram_ngram), A + "engram_n_heads": ("u32", cfg.engram_heads),
          A + "engram_head_dim": ("u32", cfg.engram_dim), A + "engram_pad_token_id": ("u32", cfg.engram_pad_id),
          "tokenizer.ggml.tokens": ("astr", [f"t{i}" for i in range(cfg.vocab)]), "split.count": ("u32", 1)}
    f32 = lambda t: t.numpy().astype("<f4")  # noqa: E731
    ts = [("engram_token_map.weight", w["token_map"].astype("<i4"), 26), ("engram_multipliers.weight", w["mult"].astype("<i8"), 27),
          ("engram_primes.weight", w["primes"].astype("<i8"), 27), ("engram_offsets.weight", w["offsets"].astype("<i8"), 27),
          ("token_embd.weight", f32(w["embed"]), 0), ("output.weight", f32(w["head"]), 0), ("output_norm.weight", f32(w["out_norm"]), 0)]
    for li in range(cfg.n_layers):
        for k, t in w["layers"][li].items():
            if k in ds_ref.LAYER_TENSORS:
                ts.append((f"blk.{li}.{ds_ref.LAYER_TENSORS[k]}", f32(t), 0))
        for r, base in ds_ref.EXPERT_TENSORS.items():
            ts.append((f"blk.{li}.{base}", f32(w["experts"][li][r]), 0))       # [E, out, in] -> ne [in, out, E]
    for i, (name, arr, gt) in enumerate(ts):
        if name in (types or {}):
            gt = types[name]
            ts[i] = (name, q8_0_bytes(arr), 8, arr.shape) if gt == 8 else (name, bf16_bits(arr), 30)
    if split:
        cut = next(i for i, t in enumerate(ts) if t[0].startswith("blk.1."))
        kv["split.count"] = ("u32", 2)
        write_gguf(d / "tiny-00001-of-00002.gguf", kv | {"split.no": ("u16", 0), "split.tensors.count": ("i32", len(ts))}, ts[:cut])
        write_gguf(d / "tiny-00002-of-00002.gguf", {"split.no": ("u16", 1), "split.count": ("u16", 2),
                                                    "split.tensors.count": ("i32", len(ts))}, ts[cut:])
    else:
        write_gguf(d / "tiny-00001-of-00001.gguf", kv, ts)
    eg = [(f"blk.{li}.engram_embd.weight", f32(w["tables"][k]), 0) for k, li in enumerate(cfg.engram_layers)]
    write_gguf(d / "tiny-engram.gguf", {"general.architecture": ("str", "deepseek41-engram")}, eg)


@pytest.mark.parametrize("split", [False, True])
def test_gguf_pack_loads_the_same_model(tmp_path, split):
    cfg = tiny_cfg()
    w = make_weights(cfg)
    gguf_of(cfg, w, tmp_path, split)
    pack = ds_ref.GgufPack(tmp_path)
    want_shards = {1: "tiny-00001-of-00002.gguf", 2: "tiny-00002-of-00002.gguf"} if split else {1: "tiny-00001-of-00001.gguf"}
    assert pack.engram_file == "tiny-engram.gguf" and pack.shards == want_shards and pack.missing().startswith("all model shards")
    got_cfg = ds_ref.DsConfig.from_gguf(pack.kv, pack.vocab)
    for k in ("compress_ratios", "kv_sources", "index_sources", "engram_layers", "engram_rows", "n_layers", "window", "o_groups"):
        assert getattr(got_cfg, k) == getattr(cfg, k), k
    pw = ds_ref.PackWeights(pack, got_cfg, expert_cache_bytes=10_000_000, threads=2)
    assert torch.equal(pw.layer(3)["wo_a"], w["layers"][3]["wo_a"])           # the 3-D [groups, o_lora, in] tensor
    w1, w2, w3 = pw.experts(5, [6])[6]
    assert torch.equal(w2, w["experts"][5]["w2"][6]) and torch.equal(w1, w["experts"][5]["w1"][6])
    m_pack = ds_ref.DsModel(got_cfg, pw, act_quant="model")
    x, _ = m_pack.forward([(TOKENS, 0, m_pack.new_state())])
    want = run_prefill(cfg, w, TOKENS, "model")
    assert rel_err(m_pack.logits(x), want) < 1e-6


def test_expert_cache_stays_bounded(tmp_path):
    cfg = tiny_cfg()
    w = make_weights(cfg)
    gguf_of(cfg, w, tmp_path)
    pack = ds_ref.GgufPack(tmp_path)
    one = sum(int(np.prod(ds_ref.expected_shapes(cfg)[r])) * 4 for r in ("w1", "w2", "w3"))
    pw = ds_ref.PackWeights(pack, cfg, expert_cache_bytes=2 * one, threads=2)
    for e in (0, 1, 2, 3, 1, 0):
        got = pw.experts(2, [e])[e]
        assert torch.equal(got[1], w["experts"][2]["w2"][e])
        assert pw._expert_bytes <= 2 * one
    assert pw.experts(2, [4, 5, 6])[6][0].shape == (cfg.moe_inter, cfg.dim)  # one call may hold more than the cap until the next


def test_cli_logits_and_generate(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    cfg = tiny_cfg()
    w = make_weights(cfg)
    gguf_of(cfg, w, tmp_path)
    ids = tmp_path / "ids.jsonl"
    ids.write_text('{"name": "a", "ids": %s}\n{"name": "b", "ids": [1, 2, 3]}\n' % TOKENS)
    out, dump = tmp_path / "a.jsonl", tmp_path / "a.pt"
    common = ["--pack", str(tmp_path), "--orig", "", "--threads", "2"]
    assert ds_ref.main(common + ["logits", "--ids", str(ids), "--out", str(out), "--topk", "5", "--dump", str(dump),
                                 "--dump-positions", "3"]) == 0
    rows = [__import__("json").loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == len(TOKENS) + 3
    want = torch.log_softmax(run_prefill(cfg, w, TOKENS, "model").double(), -1)
    for r in rows[:len(TOKENS)]:
        assert r["top"][0][0] == int(want[r["pos"]].argmax())
        if r["target"] is not None:
            assert abs(r["target_logp"] - float(want[r["pos"], r["target"]])) < 1e-4
    d = torch.load(dump, weights_only=False)
    assert sorted(d["hidden"]) == list(range(-1, cfg.n_layers)) and d["hidden"][3][1].shape == (3, cfg.hc, cfg.dim)
    assert d["routing"][0][0][0].shape == (3, cfg.topk) and d["final"][0].shape == (3, cfg.dim)
    vocab = {f"t{i}": i for i in range(cfg.vocab)}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="t3"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tok.decoder = None
    tok.save(str(tmp_path / "tok.json"))
    assert ds_ref.main(common + ["--tokenizer", str(tmp_path / "tok.json"), "generate", "--prompt", "t17 t5 t9", "--max-new", "4"]) == 0
    test = tmp_path / "test.jsonl"
    test.write_text('{"question": "t17 t5", "answer": "t9\\n#### 5"}\n{"question": "t1 t2", "answer": "#### 1,200"}\n'
                    '{"question": "t4", "answer": "#### 7"}\n')
    ans = tmp_path / "ans.jsonl"
    gs = common + ["--tokenizer", str(tmp_path / "tok.json"), "gsm8k", "--test", str(test), "--n", "2", "--max-new", "3", "--out", str(ans)]
    assert ds_ref.main(gs) == 0
    rows = [__import__("json").loads(x) for x in ans.read_text().splitlines()]
    assert [r["name"] for r in rows] == ["gsm8k-000", "gsm8k-001"] and [r["gold"] for r in rows] == ["5", "1200"]
    assert all(1 <= r["new_tokens"] <= 3 and len(r["ids"]) == r["new_tokens"] and isinstance(r["correct"], bool) for r in rows)
    assert ds_ref.main(gs) == 0 and len(ans.read_text().splitlines()) == 2           # a rerun skips the problems already written


def test_bfp4_experts_are_the_lab_packer_on_the_pack_values(tmp_path):
    sys.path.insert(0, str(Path(ds_ref.__file__).parent))
    import lab_emu
    cfg = tiny_cfg()
    w = make_weights(cfg)
    gguf_of(cfg, w, tmp_path)
    pack = ds_ref.GgufPack(tmp_path)
    pw = ds_ref.PackWeights(pack, cfg, expert_cache_bytes=10_000_000, threads=2, experts="bfp4")
    w1, w2, w3 = pw.experts(4, [2])[2]
    assert torch.equal(w2, lab_emu.lab_bfp_round(w["experts"][4]["w2"][2], 3))
    assert not torch.equal(w2, w["experts"][4]["w2"][2])
    m4 = ds_ref.DsModel(cfg, pw, act_quant="model")
    x, _ = m4.forward([(TOKENS, 0, m4.new_state())])
    want = run_prefill(cfg, w, TOKENS, "model")
    got = m4.logits(x)
    assert bool(torch.isfinite(got).all()) and rel_err(got, want) > 1e-6         # the experts changed (3-bit magnitudes: coarse here)
    with pytest.raises(ValueError):
        ds_ref.PackWeights(pack, cfg, expert_cache_bytes=1, threads=1, experts="bfp8")


def test_device_weights_round_quantized_matrices_and_only_the_resident_experts(tmp_path):
    sys.path.insert(0, str(Path(ds_ref.__file__).parent))
    sys.path.insert(0, str(Path(ds_ref.__file__).parents[1] / "tools"))
    import ds41_plan
    import lab_emu
    cfg = tiny_cfg()
    w = make_weights(cfg)
    types = {"blk.0.attn_q_a.weight": 8, "blk.3.attn_output_a.weight": 8, "output.weight": 8, "blk.0.ffn_gate_inp.weight": 30,
             "blk.0.attn_q_a_norm.weight": 8}
    gguf_of(cfg, w, tmp_path, types=types)
    pack = ds_ref.GgufPack(tmp_path)
    pw = ds_ref.PackWeights(pack, cfg, expert_cache_bytes=10_000_000, threads=2, weights="device", resident=[(4, 2), (0, 5)])
    raw = lambda n: pack.read(n)  # noqa: E731
    for key, li, name in (("wq_a", 0, "blk.0.attn_q_a.weight"), ("wo_a", 3, "blk.3.attn_output_a.weight")):
        got, pv = pw.layer(li)[key], raw(name)
        assert torch.equal(got, lab_emu.lab_bfp_round(pv, 7)) and not torch.equal(got, pv), key   # Q8_0 matrices: BFP8 (3-D: per row)
    assert torch.equal(pw.layer(0)["gate_w"], raw("blk.0.ffn_gate_inp.weight"))              # BF16: kept
    assert torch.equal(pw.layer(0)["q_norm"], raw("blk.0.attn_q_a_norm.weight"))             # 1-D, even quantized: kept
    assert torch.equal(pw.layer(0)["wkv"], w["layers"][0]["wkv"])                            # F32 matrix: kept
    assert torch.equal(pw.head(), lab_emu.lab_bfp_round(raw("output.weight"), 7))
    e = pw.experts(4, [2, 3])
    assert torch.equal(e[2][1], lab_emu.lab_bfp_round(w["experts"][4]["w2"][2], 3))          # resident: BFP4
    assert torch.equal(e[3][1], w["experts"][4]["w2"][3]) and torch.equal(e[3][0], w["experts"][4]["w1"][3])   # cold: the pack's
    assert pw.stats["experts_bfp4"] == 1 and pw.stats["dense_bfp8"] >= 3
    with pytest.raises(ValueError):
        ds_ref.PackWeights(pack, cfg, expert_cache_bytes=1, threads=1, weights="device")    # no resident set
    with pytest.raises(ValueError):
        ds_ref.PackWeights(pack, cfg, expert_cache_bytes=1, threads=1, experts="bfp4", weights="device", resident=[])
    # the CLI with a plan from ds41_plan.py: every expert of layers 0-7 ranked by a tally, the top 20 resident
    prof = np.arange(cfg.n_layers * cfg.n_experts, dtype="<u4")[::-1].copy()
    prof.tofile(tmp_path / "prof.bin")
    plan = tmp_path / "plan.json"
    assert ds41_plan.main(["--profile", str(tmp_path / "prof.bin"), "--n", "20", "--layers", str(cfg.n_layers), "--experts",
                           str(cfg.n_experts), "--out", str(plan)]) == 0
    ids = tmp_path / "ids.jsonl"
    ids.write_text('{"name": "a", "ids": %s}\n' % TOKENS)
    common = ["--pack", str(tmp_path), "--orig", "", "--threads", "2", "--act-quant", "off"]
    out_p, out_d = tmp_path / "p.jsonl", tmp_path / "d.jsonl"
    assert ds_ref.main(common + ["logits", "--ids", str(ids), "--out", str(out_p), "--topk", "3"]) == 0
    assert ds_ref.main(common + ["--weights", "device", "--resident", str(plan), "logits", "--ids", str(ids), "--out", str(out_d),
                                 "--topk", "3"]) == 0
    meta = __import__("json").loads((tmp_path / "d.jsonl.meta.json").read_text())
    assert meta["weight_form"] == "device" and meta["resident"] == str(plan)
    rows_p = [__import__("json").loads(x) for x in out_p.read_text().splitlines()]
    rows_d = [__import__("json").loads(x) for x in out_d.read_text().splitlines()]
    assert len(rows_p) == len(rows_d) and any(a["top"] != b["top"] for a, b in zip(rows_p, rows_d))
    with pytest.raises(SystemExit):
        ds_ref.main(common + ["--weights", "device", "logits", "--ids", str(ids), "--out", str(out_d)])
    with pytest.raises(SystemExit):
        ds_ref.main(common + ["--resident", str(plan), "logits", "--ids", str(ids), "--out", str(out_d)])


def test_streams_items_logits_check_round_trip(tmp_path):
    """ds_ref's own greedy streams, teacher-forced through the same form, are all exact (prefill agrees with decode); a stream token
    that is not the judge's argmax counts as near or hard by its margin."""
    tokenizers = pytest.importorskip("tokenizers")
    sys.path.insert(0, str(Path(ds_ref.__file__).parent))
    import ds_compare
    cfg = tiny_cfg()
    w = make_weights(cfg)
    gguf_of(cfg, w, tmp_path)
    vocab = {f"t{i}": i for i in range(cfg.vocab)}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="t3"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tok.save(str(tmp_path / "tok.json"))
    (tmp_path / "p.jsonl").write_text('{"name": "a", "text": "t17 t5 t9 t30"}\n{"name": "b", "text": "t1 t2"}\n')
    common = ["--pack", str(tmp_path), "--orig", "", "--threads", "2", "--tokenizer", str(tmp_path / "tok.json")]
    st, items, lg = tmp_path / "s.jsonl", tmp_path / "i.jsonl", tmp_path / "l.jsonl"
    assert ds_ref.main(common + ["streams", "--prompts", str(tmp_path / "p.jsonl"), "--max-new", "6", "--out", str(st)]) == 0
    assert ds_compare.main(["items", "--streams", str(st), "--out", str(items)]) == 0
    assert ds_ref.main(common + ["logits", "--ids", str(items), "--out", str(lg), "--topk", "5", "--routes", str(tmp_path / "r.npz")]) == 0
    streams, logits = ds_compare.read_jsonl(str(st)), ds_compare.read_jsonl(str(lg))
    rt = np.load(tmp_path / "r.npz")
    n_pos = sum(len(s["prompt_ids"]) + len(s["ids"]) for s in streams)
    assert list(rt["items"]) == ["a", "b"] and rt["segs"].tolist()[-1][1] == n_pos
    assert sorted(k for k in rt.files if k.startswith("layer_")) == [f"layer_{i:02d}" for i in range(cfg.n_layers)]
    assert rt["layer_03"].shape == (n_pos, cfg.topk) and 0 <= rt["layer_03"].min() and rt["layer_03"].max() < cfg.n_experts
    res = ds_compare.check(streams, logits, 0.25)
    assert res["compared"] == sum(len(s["ids"]) for s in streams) and res["exact"] == res["compared"]
    s0 = dict(streams[0])                                                  # swap in the judge's second choice at stream index 2
    row = next(r for r in logits if r["item"] == s0["name"] and r["pos"] == len(s0["prompt_ids"]) + 1)
    alt, alt_lp = row["top"][1]
    s0["ids"] = s0["ids"][:2] + [alt]
    fake = [dict(r, target=alt, target_logp=alt_lp) if r is row else r for r in logits]
    one = ds_compare.check([s0], fake, 1e9)
    assert (one["exact"], one["near"], one["hard"]) == (2, 1, 0)
    assert ds_compare.check([s0], fake, 0.0)["items"][0]["first_hard"] == 2


@pytest.mark.parametrize("mbits", [3, 7])
def test_bfp_round_is_the_lab_packer(tmp_path, monkeypatch, mbits):
    monkeypatch.setenv("TT_STRATA_BUILD_DIR", str(tmp_path))
    sys.path.insert(0, str(Path(ds_ref.__file__).parent))
    import bfp_round
    import lab_emu
    bfp_round._lib = None
    g = torch.Generator().manual_seed(5)
    x = torch.randn(64, 2304, generator=g) * 0.02
    x[0, :16] = 0.0                                                             # an all-zero section
    x[1, :16] = torch.tensor([1e-39, -1e-39] * 8)                                # denormals: max exponent 0
    x[2, :16] = torch.tensor([0.75, -0.5, 0.25, 1.0] * 4)                        # ties and the top magnitude
    x[3, 5] = -x[3, 5].abs() * 1e-6                                              # a tiny negative that rounds to zero
    x[4, :16] = torch.randn(16, generator=g) * 1e30                              # large exponents
    x[5, :16] = torch.randn(16, generator=g) * 2e-38                             # max exponents 1-3: the slow path's edge
    x[6, :16] = torch.tensor([3e38, -1e-30] * 8)                                 # exponent 254 next to tiny values
    x[7:] *= torch.exp(torch.randn(57, 2304, generator=g) * 4)                   # wide dynamic range inside sections
    want = lab_emu.lab_bfp_round(x, mbits)
    got = torch.from_numpy(bfp_round.round_bfp_(x.numpy().copy(), mbits))
    assert torch.equal(got, want)


def test_pfdec_agrees_without_act_quant(tmp_path, capsys):
    sys.path.insert(0, str(Path(ds_ref.__file__).parent))
    import ds_pfdec
    cfg = tiny_cfg()
    w = make_weights(cfg)
    gguf_of(cfg, w, tmp_path)
    (tmp_path / "s.jsonl").write_text('{"name": "a", "prompt_ids": [0, 17, 5, 9, 30, 2], "ids": [7, 11, 13, 1]}\n')
    assert ds_pfdec.main([str(tmp_path / "s.jsonl"), "a", "--steps", "3", "--pack", str(tmp_path), "--orig", "", "--threads", "2",
                          "--act-quant", "off"]) == 0
    out = capsys.readouterr().out
    diffs = [float(x.split("max |logp diff| ")[1]) for x in out.splitlines() if "max |logp diff|" in x]
    assert len(diffs) == 3 and max(diffs) < 1e-4
    assert sum(1 for x in out.splitlines() if "relative difference" in x) == cfg.n_layers + 1
