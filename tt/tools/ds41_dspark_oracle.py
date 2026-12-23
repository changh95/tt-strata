#!/usr/bin/env python3
"""Wave 2-2 CPU float32 oracle for Blackhole DSpark drafter (`ds41-run --dspark-dump FILE`).

Reads `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` directly via `gguf_header` + `dequant` (exact F32 dequant of every
Q8_0/MXFP4/BF16/F32 tensor) plus trunk `token_embd.weight` (and optionally `output.weight` with `--head`) from the
Strata GGUF pack, replays the `'S'` (seed) and `'D'` (draft) records from `--dspark-dump`, and reports hidden-row
cosine similarity, relative error, confidence max abs diff, and draft token agreement.
"""
from __future__ import annotations

import argparse
import pathlib
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
import dequant  # noqa: E402
import gguf_header  # noqa: E402


class GgufReader:
    def __init__(self, paths: list[pathlib.Path]):
        self.tensors: dict[str, tuple[str, dict, dict]] = {}
        self.meta: dict = {}
        for p in paths:
            h = gguf_header.read_header(str(p))
            if not self.meta:
                self.meta = h["kv"]
            for t in h["tensors"]:
                self.tensors[t["name"]] = (str(p), h, t)

    def read(self, name: str, start: int = 0, count: int | None = None) -> torch.Tensor:
        p, h, t = self.tensors[name]
        shape = list(reversed(t["ne"]))
        total = int(np.prod(shape))
        if count is None:
            arr = dequant.read_range(p, h, t, 0, total).reshape(shape)
        else:
            arr = dequant.read_range(p, h, t, start, count)
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))


def rms(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    x = x.float()
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return y * w if w is not None else y


def make_freqs(dim: int, n: int, base: float) -> torch.Tensor:
    f = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    a = torch.outer(torch.arange(n, dtype=torch.float32), f)
    return torch.polar(torch.ones_like(a), a)


def apply_rope(x: torch.Tensor, fc: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    c = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2).contiguous())
    if inverse:
        fc = fc.conj()
    if x.ndim == 3:
        fc = fc[:, None, :]
    return torch.view_as_real(c * fc).flatten(-2)


class DSparkOracle:
    def __init__(self, dg: GgufReader, pack: GgufReader):
        self.dg, self.pack = dg, pack
        m = dg.meta
        self.D = int(m["dflash.embedding_length"])
        self.I = int(m["dflash.feed_forward_length"])
        self.nb = int(m["dflash.block_count"])
        self.hc = int(m["dflash.hyper_connection.count"])
        self.sink_iters = int(m["dflash.hyper_connection.sinkhorn_iterations"])
        self.eps = float(m["dflash.attention.layer_norm_rms_epsilon"])
        self.hc_eps = float(m["dflash.hyper_connection.epsilon"])
        self.H = int(m["dflash.attention.head_count"])
        self.HD = int(m["dflash.attention.key_length"])
        self.rd = int(m["dflash.rope.dimension_count"])
        self.G = int(m["dflash.attention.output_group_count"])
        self.win = int(m["dflash.attention.sliding_window"])
        self.k = int(m["dflash.expert_used_count"])
        self.scale = float(m["dflash.expert_weights_scale"])
        def first_float(v, default=10.0):
            if isinstance(v, (int, float)):
                return float(v)
            if isinstance(v, list):
                return float(v[0])
            if isinstance(v, dict) and "values" in v:
                return float(v["values"][0])
            return default
        self.lim = first_float(m.get("dflash.swiglu_clamp_exp"), 10.0)
        self.lim_sh = first_float(m.get("dflash.swiglu_clamp_shexp"), 10.0)
        self.noise = int(m.get("tokenizer.ggml.mask_token_id", 128799))
        self.fc = make_freqs(self.rd, 1 << 16, float(m["dflash.rope.freq_base"]))
        self.cache: dict[str, torch.Tensor] = {}
        self.ring: list[dict[int, torch.Tensor]] = [{} for _ in range(self.nb)]

    def W(self, name: str) -> torch.Tensor:
        if name not in self.cache:
            self.cache[name] = self.dg.read(name)
        return self.cache[name]

    def emb_rows(self, ids: list[int]) -> torch.Tensor:
        rows = [self.pack.read("token_embd.weight", i * self.D, self.D) for i in ids]
        return torch.stack(rows, 0)

    def seed(self, p0: int, taps: torch.Tensor) -> None:
        main_x = rms(taps @ self.W("fc.weight").T, self.W("enc.output_norm.weight"), self.eps)
        n = taps.shape[0]
        fc = self.fc[p0 : p0 + n]
        for b in range(self.nb):
            p = f"blk.{b}."
            kv = rms(main_x @ self.W(p + "attn_kv.weight").T, self.W(p + "attn_kv_a_norm.weight"), self.eps)
            kv = torch.cat([kv[:, : -self.rd], apply_rope(kv[:, -self.rd :], fc)], -1)
            for i in range(n):
                self.ring[b][p0 + i] = kv[i]

    def hc_mixes(self, x: torch.Tensor, prefix: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hc = self.hc
        fn, scale, base = self.W(prefix + "_fn.weight"), self.W(prefix + "_scale.weight"), self.W(prefix + "_base.weight")
        xf = x.flatten(1).float()
        r = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        mixes = (xf @ fn.T) * r
        pre = torch.sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + self.hc_eps
        post = 2.0 * torch.sigmoid(mixes[:, hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
        comb = (mixes[:, 2 * hc :] * scale[2] + base[2 * hc :]).view(-1, hc, hc)
        eps = self.hc_eps
        comb = comb.softmax(-1) + eps
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
        for _ in range(self.sink_iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + eps)
            comb = comb / (comb.sum(-2, keepdim=True) + eps)
        return pre, post, comb

    def attn(self, b: int, x: torch.Tensor, p0: int) -> torch.Tensor:
        p = f"blk.{b}."
        T = x.shape[0]
        H, HD, rd = self.H, self.HD, self.rd
        fc = self.fc[p0 : p0 + T]
        qr = rms(x @ self.W(p + "attn_q_a.weight").T, self.W(p + "attn_q_a_norm.weight"), self.eps)
        q = (qr @ self.W(p + "attn_q_b.weight").T).view(T, H, HD)
        q = torch.cat([q[..., :-rd], apply_rope(q[..., -rd:], fc)], -1)
        kv = rms(x @ self.W(p + "attn_kv.weight").T, self.W(p + "attn_kv_a_norm.weight"), self.eps)
        kv = torch.cat([kv[:, :-rd], apply_rope(kv[:, -rd:], fc)], -1)
        ring = [self.ring[b][pos] for pos in range(max(0, p0 - self.win), p0) if pos in self.ring[b]]
        allkv = torch.cat([torch.stack(ring), kv], 0) if ring else kv
        sink = self.W(p + "attn_sinks.weight")
        s = torch.einsum("thd,kd->thk", q, allkv) * (HD ** -0.5)
        m = torch.maximum(s.amax(-1), sink[None, :])
        pr = torch.exp(s - m.unsqueeze(-1))
        den = pr.sum(-1) + torch.exp(sink[None, :] - m)
        o = torch.einsum("thk,kd->thd", pr, allkv) / den.unsqueeze(-1)
        o = torch.cat([o[..., :-rd], apply_rope(o[..., -rd:], fc, inverse=True)], -1).reshape(T, self.G, -1)
        wo_a = self.W(p + "attn_output_a.weight").view(self.G, -1, o.shape[-1])
        oa = torch.einsum("tgd,grd->tgr", o, wo_a)
        return oa.flatten(1) @ self.W(p + "attn_output_b.weight").T

    def moe(self, b: int, x: torch.Tensor) -> torch.Tensor:
        p = f"blk.{b}."
        T = x.shape[0]
        scores = F.softplus(x.float() @ self.W(p + "ffn_gate_inp.weight").T).sqrt()
        idx = (scores + self.W(p + "exp_probs_b.bias")).topk(self.k, dim=-1)[1]
        wts = scores.gather(1, idx)
        wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * self.scale
        y = torch.zeros(T, self.D)
        for e in torch.unique(idx).tolist():
            rows, slot = torch.where(idx == e)
            xs = x[rows]
            w1 = self.dg.read(p + "ffn_gate_exps.weight", e * self.I * self.D, self.I * self.D).view(self.I, self.D)
            w3 = self.dg.read(p + "ffn_up_exps.weight", e * self.I * self.D, self.I * self.D).view(self.I, self.D)
            w2 = self.dg.read(p + "ffn_down_exps.weight", e * self.D * self.I, self.D * self.I).view(self.D, self.I)
            h = F.silu((xs @ w1.T).clamp(max=self.lim)) * (xs @ w3.T).clamp(-self.lim, self.lim)
            y.index_add_(0, rows, (h * wts[rows, slot, None]) @ w2.T)
        g = x @ self.W(p + "ffn_gate_shexp.weight").T
        u = x @ self.W(p + "ffn_up_shexp.weight").T
        hs = F.silu(g.clamp(max=self.lim_sh)) * u.clamp(-self.lim_sh, self.lim_sh)
        return y + hs @ self.W(p + "ffn_down_shexp.weight").T

    def forward_x(self, y_tok: int, p0: int, T: int) -> torch.Tensor:
        emb = self.emb_rows([y_tok] + [self.noise] * (T - 1))
        h = emb.unsqueeze(1).repeat(1, self.hc, 1)
        pre = torch.zeros(T, self.hc)
        pre[:, 0] = 1.0
        for b in range(self.nb):
            p = f"blk.{b}."
            res = h
            a_pre, a_post, a_comb = self.hc_mixes(h, p + "hc_attn")
            x = rms((pre.unsqueeze(-1) * h).sum(1), self.W(p + "attn_norm.weight"), self.eps)
            y = self.attn(b, x, p0)
            h = a_post.unsqueeze(-1) * y.unsqueeze(1) + (a_comb.unsqueeze(-1) * res.unsqueeze(2)).sum(1)
            res = h
            f_pre, f_post, f_comb = self.hc_mixes(h, p + "hc_ffn")
            x = rms((a_pre.unsqueeze(-1) * h).sum(1), self.W(p + "ffn_norm.weight"), self.eps)
            y = self.moe(b, x)
            h = f_post.unsqueeze(-1) * y.unsqueeze(1) + (f_comb.unsqueeze(-1) * res.unsqueeze(2)).sum(1)
            pre = f_pre
        return (pre.unsqueeze(-1) * h).sum(1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--dspark", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--head", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    dg = GgufReader([pathlib.Path(args.dspark)])
    pack_shards = sorted(p for p in pathlib.Path(args.pack).glob("*.gguf") if "Engram" not in p.name)
    pack = GgufReader(pack_shards)
    ora = DSparkOracle(dg, pack)
    mw1 = ora.W("markov_w1.weight")
    mw2 = ora.W("markov_w2.weight") if args.head else None
    cp = ora.W("conf_proj.weight").view(-1)
    onorm = ora.W("output_norm.weight") if args.head else None

    all_cos: list[float] = []
    all_cdiff: list[float] = []
    agree = total = done = 0
    with open(args.dump, "rb") as f:
        while done < args.rounds:
            hb = f.read(32)
            if len(hb) < 32:
                break
            kind, a, b, c = struct.unpack("<4q", hb)
            if kind == ord("S"):
                taps = np.frombuffer(f.read(b * c * 4), np.float32).reshape(b, c).copy()
                ora.seed(int(a), torch.from_numpy(taps))
            elif kind == ord("D"):
                p0, y_tok, T = int(a), int(b), int(c)
                dtok = np.frombuffer(f.read(T * 4), np.int32).copy()
                dconf = np.frombuffer(f.read(T * 4), np.float32).copy()
                ex = torch.from_numpy(np.frombuffer(f.read(T * ora.D * 4), np.float32).reshape(T, ora.D).copy())
                xh = ora.forward_x(y_tok, p0, T)
                prev = [y_tok] + [int(t) for t in dtok[:-1]]
                cf = torch.sigmoid(torch.cat([xh, mw1[prev]], -1) @ cp)
                cos = F.cosine_similarity(ex, xh, dim=-1).tolist()
                rerr = ((ex - xh).norm(dim=-1) / xh.norm(dim=-1).clamp_min(1e-30)).tolist()
                cdiff = (torch.from_numpy(dconf) - cf).abs().tolist()
                all_cos.extend(cos)
                all_cdiff.extend(cdiff)
                done += 1
                msg = (
                    f"round {done} (p0={p0}, y={y_tok}): cos={[round(v, 5) for v in cos]} "
                    f"rel={[round(v, 4) for v in rerr]} conf_dev={[round(v, 3) for v in dconf.tolist()]} "
                    f"conf_ref={[round(v, 3) for v in cf.tolist()]}"
                )
                if args.head:
                    xn = rms(xh, onorm, ora.eps)
                    V = mw1.shape[0]
                    lg = torch.empty(T, V)
                    for v0 in range(0, V, 8192):
                        v1 = min(V, v0 + 8192)
                        hw = pack.read("output.weight", v0 * ora.D, (v1 - v0) * ora.D).view(v1 - v0, ora.D)
                        lg[:, v0:v1] = xn @ hw.T
                    ref_t = []
                    pr = y_tok
                    for i in range(T):
                        row = lg[i] + mw2 @ mw1[pr]
                        pr = int(row.argmax())
                        ref_t.append(pr)
                    same = sum(int(r == int(t)) for r, t in zip(ref_t, dtok))
                    agree += same
                    total += T
                    msg += f" drafts_dev={dtok.tolist()} drafts_ref={ref_t} ({same}/{T})"
                print(msg, flush=True)
            else:
                raise SystemExit(f"unknown record {kind}")
    mean_cos = float(np.mean(all_cos)) if all_cos else 0.0
    min_cos = float(np.min(all_cos)) if all_cos else 0.0
    mean_cd = float(np.mean(all_cdiff)) if all_cdiff else 1.0
    max_cd = float(np.max(all_cdiff)) if all_cdiff else 1.0
    ok = done > 0 and mean_cos >= 0.995 and mean_cd <= 0.03 and (not args.head or (total > 0 and agree / total >= 0.90))
    print(
        f"ORACLE SUMMARY ({done} rounds): mean_cos={mean_cos:.5f} min_cos={min_cos:.5f} "
        f"mean_conf_diff={mean_cd:.4f} max_conf_diff={max_cd:.4f}"
        + (f" drafts_agree={agree}/{total} ({100.0 * agree / max(1, total):.1f}%)" if args.head else "")
        + f" -> {'PASS' if ok else 'FAIL'}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
