"""The gated residual (the hyper-connection read and write, demo ttnn/gr.py) on the CPU, for the P1 RP2a tap (docs/tt/prefill-rp2-gr.md):
a float64 oracle on the device's own GR weights, and models of the demo's bf16 roundings.

The math (the demo's reference, reference.py:42-80 `gated_residual_read` / `gated_residual_write`, and its TP4 form tt/gr.py:209-254),
per token, with B = 4 branches, H = 2560 (h = 640 a chip), rank 320:
    read:  inv[b] = rsqrt(sum over the 4 chips of sum_h r[b, h]^2 / H + 1e-6)
           n[b, h] = r[b, h] * inv[b] * s[b, h]        s = (1 + gamma) / 4: the device's norm_scale (the 1/4 branch mean folded in)
           p = sum over the chips of flat(n) @ down_inject        [320 rank | 4 inject | 60 zero]
           low = silu(p);  gate = sigmoid(low @ up);  block[h] = sum_b gate[b, h] * n[b, h]
           inj[b] = 2 * sigmoid(p[320 + b])
    write: out[b, h] = r[b, h] + inj[b] * y[h]
The weights are the device's (demo ttnn/gr.py:202-262 `_prepare_host_weights`, read back per chip): norm_scale [4, 640] fp32,
down_inject [2560, 384] bf16 with its rows (input branch, local hidden), up [384, 2560] bf16 with its columns (output branch, local
hidden) and rows 320..383 zero.

The demo's slab chain (gr.py:779-1046, 1048-1069) rounds to bf16 at every op boundary; `ROUNDINGS` names each one, the models apply a
subset (DEMO: all of them; FLOOR: the outputs only, which any bf16 kernel has).

`ours_read` / `ours_write` model our kernels (tt/slab/gr.py, RP2a-1): float32 arithmetic in the kernels' order (the chips 0..3, the
branches 0..3), BF16 where the kernels round: n into the down matmul, low into the up matmul, the up matmul's output, the block, the
written residual. Not the device bit for bit (the SFPU's rsqrt, sigmoid and silu, the matmuls' accumulation order): its distance
from the oracle is what the kernels should show.
"""
from __future__ import annotations

B, H, HL, RANK, PW = 4, 2560, 640, 320, 384
EPS = 1e-6
ROUNDINGS = ("stats", "unit", "norm", "partial", "low", "up", "gate", "gated", "update", "out")
DEMO = frozenset(ROUNDINGS)
FLOOR = frozenset({"out"})
# what each rounding is in the demo's chain (gr.py)
WHERE = {"stats": "rms_norm_pre_all_gather: each chip's sum of squares a BF16 stats tile (gr.py:782-785)",
         "unit": "rms_norm_post_all_gather: r * inv to BF16 (:792-799)",
         "norm": "the gamma multiply's BF16 output, the down matmul's input (:832-837)",
         "partial": "the reduced partial typecast to BF16 before silu and the injection (:938)",
         "low": "silu's BF16 output, the up matmul's input (:982)",
         "up": "the up matmul's BF16 output (:983-988)",
         "gate": "sigmoid's BF16 output (:998)",
         "gated": "n * gate in BF16, then the branch sum (:1000, :1026-1028)",
         "update": "the write's inj * y in BF16 before the add (:1063)",
         "out": "the outputs: block, injection, the written residual, BF16 (:1026, :1034-1039, :1066)"}


def _bf16(x, on: bool):
    import torch
    return x.to(torch.bfloat16).double() if on else x


def host_weights(norm_scale, down_inject, up) -> dict:
    """One chip's device GR weights (torch, any float dtype) as float64: s [4, 640], down_inject [2560, 384], up [384, 2560]."""
    s = norm_scale.double().reshape(B, HL)
    di = down_inject.double().reshape(B * HL, PW)
    u = up.double().reshape(PW, B * HL)
    return {"s": s, "down_inject": di, "up": u}


def prepare(norm, down, up, inject, chips: int = 4) -> list:
    """The device layout (demo ttnn/gr.py:202-262 `_prepare_host_weights`) of checkpoint-layout GR weights, per chip, float64:
    norm [4 * 2560], down [320, 4 * 2560], up [4 * 2560, 320], inject [4, 4 * 2560] (the checkpoint's hc_norm, input_mix_weight_down
    / _up, block_inject_weight, tt/gr.py:143-150); chip c owns hidden columns [c * 640, (c + 1) * 640) of every branch."""
    import torch
    out = []
    for c in range(chips):
        cols = torch.cat([torch.arange(b * H + c * HL, b * H + (c + 1) * HL) for b in range(B)])     # (branch, local hidden)
        s = ((1.0 + norm.double()[cols]) / B).reshape(B, HL)
        di = torch.zeros(B * HL, PW, dtype=torch.float64)
        di[:, :RANK] = down.double()[:, cols].t()
        di[:, RANK:RANK + B] = inject.double()[:, cols].t()
        u = torch.zeros(PW, B * HL, dtype=torch.float64)
        u[:RANK] = up.double()[cols].t()
        out.append({"s": s, "down_inject": di, "up": u})
    return out


def read(r_chips: list, w_chips: list, roundings=frozenset()) -> dict:
    """The read. r_chips: per chip the residual [4, rows, 640] (branch-major, as the device holds it). Returns per chip the block
    [rows, 640] and the scaled normalized residual n [4, rows, 640], the injection [rows, 4] (the same on every chip), the reduced
    partial [rows, 384]."""
    import torch
    rd = set(roundings)
    r = [x.double() for x in r_chips]
    # per chip: sum of squares over the local hidden, per (branch, row)
    ss = [_bf16((x * x).sum(-1), "stats" in rd) for x in r]                      # [4, rows]
    inv = torch.rsqrt(sum(ss) / H + EPS)                                         # [4, rows]
    n = []
    for x, w in zip(r, w_chips):
        unit = _bf16(x * inv[:, :, None], "unit" in rd)
        n.append(_bf16(unit * w["s"][:, None, :], "norm" in rd))                # [4, rows, 640]
    flat = [y.permute(1, 0, 2).reshape(y.shape[1], B * HL) for y in n]           # [rows, (branch, local hidden)]
    p = sum(f @ w["down_inject"] for f, w in zip(flat, w_chips))                 # [rows, 384], fp32 on the device: exact enough
    p = _bf16(p, "partial" in rd)
    low = _bf16(torch.nn.functional.silu(p), "low" in rd)
    blocks = []
    for y, w in zip(n, w_chips):
        up = _bf16(low @ w["up"], "up" in rd)                                    # [rows, (branch, local hidden)]
        gate = _bf16(torch.sigmoid(up), "gate" in rd).reshape(-1, B, HL).permute(1, 0, 2)
        gated = _bf16(gate * y, "gated" in rd)
        blocks.append(_bf16(gated.sum(0), "out" in rd))                          # [rows, 640]
    inj = _bf16(2.0 * torch.sigmoid(p[:, RANK:RANK + B]), "out" in rd)          # [rows, 4]
    return {"block": blocks, "inj": inj, "n": n, "partial": p}


def write(r_chips: list, y_chips: list, inj, roundings=frozenset()) -> list:
    """The write: per chip r [4, rows, 640] + inj [rows, 4] (per branch) x y [rows, 640]; the demo rounds the update and the sum."""
    rd = set(roundings)
    out = []
    for x, y in zip(r_chips, y_chips):
        update = inj.double().t()[:, :, None] * y.double()[None]                 # [4, rows, 640]
        update = _bf16(update, "update" in rd)                                   # the demo's multiply output (BF16) before the add
        out.append(_bf16(x.double() + update, "out" in rd))
    return out


def _rows_flat(y):
    """[4, rows, 640] (branch-major) -> [rows, 2560] (branch, local hidden): the flat row the down matmul takes."""
    return y.permute(1, 0, 2).reshape(y.shape[1], B * HL)


def ours_read(r_chips: list, w_chips: list) -> dict:
    """Our read (tt/slab/gr.py read_rows) in float32. Returns per chip the block [rows, 640] and the BF16 n [4, rows, 640], the
    injection [rows, 4] (float32, as the kernel keeps it), the reduced partial [rows, 384] and 1 / rms [4, rows]."""
    import torch
    f32, bf = torch.float32, torch.bfloat16
    r = [x.to(bf).to(f32) for x in r_chips]
    ss = [(x.double() * x.double()).sum(-1).to(f32) for x in r]                 # each chip's sums of squares (rms_norm_pre_all_gather)
    total = ((ss[0] + ss[1]) + ss[2]) + ss[3] if len(ss) == 4 else sum(ss)      # chip order
    inv = 1.0 / torch.sqrt(total * torch.tensor(1.0 / H, dtype=f32) + torch.tensor(EPS, dtype=f32))
    n32 = [(x * inv[:, :, None]) * w["s"].to(f32)[:, None, :] for x, w in zip(r, w_chips)]
    n16 = [y.to(bf) for y in n32]
    parts = [(_rows_flat(y.double()) @ w["down_inject"]).to(f32) for y, w in zip(n16, w_chips)]   # fp32 out of the matmul
    p = parts[0]
    for q in parts[1:]:
        p = p + q                                                                # chip order
    low = torch.zeros_like(p)
    low[:, :RANK] = torch.nn.functional.silu(p[:, :RANK])
    low = low.to(bf).double()
    blocks = []
    for y, w in zip(n32, w_chips):
        up = (low @ w["up"]).to(bf).to(f32).reshape(-1, B, HL).permute(1, 0, 2)    # [4, rows, 640]
        acc = torch.sigmoid(up[0]) * y[0]
        for b in range(1, B):
            acc = acc + torch.sigmoid(up[b]) * y[b]                              # branch order
        blocks.append(acc.to(bf).double())
    inj = 2.0 * torch.sigmoid(p[:, RANK:RANK + B])
    return {"block": blocks, "inj": inj.double(), "n": [y.double() for y in n16], "partial": p.double(), "inv": inv.double()}


def ours_write(r_chips: list, y_chips: list, inj) -> list:
    """Our write (tt/slab/gr.py write_rows) in float32: r + y * inj[b], rounded once."""
    import torch
    f32 = torch.float32
    out = []
    for x, y in zip(r_chips, y_chips):
        upd = y.to(f32)[None] * inj.to(f32).t()[:, :, None]
        out.append((x.to(f32) + upd).to(torch.bfloat16).double())
    return out


def stats(got, want) -> dict:
    from slab.qsa_stats import stats as s
    return s(got, want)


def per_chip(got: list, want: list) -> list:
    return [stats(g, w) for g, w in zip(got, want)]


def compare(dev: dict, w_chips: list, rows: int | None = None) -> dict:
    """One tapped read + write (dev: res_in, blk_out, inj, blk_in, res_out, per chip, as torch) against the oracle and the models.
    rows: compare the first `rows` rows only (default all; the GR is row-local, so a slab's padding rows are rows like the others)."""
    def cut(xs, axis):
        return [x.narrow(axis, 0, rows) for x in xs] if rows is not None else xs
    r = cut(dev["res_in"], 1)
    blk, inj = cut(dev["blk_out"], 0), dev["inj"][0][:rows] if rows is not None else dev["inj"][0]
    y, out = cut(dev["blk_in"], 0), cut(dev["res_out"], 1)
    oracle = read(r, w_chips)
    rep: dict = {"rows": int(r[0].shape[1]),
                 "inj_replicated": all(bool((x == dev["inj"][0]).all()) for x in dev["inj"][1:]),
                 "demo_vs_oracle": {"block": per_chip(blk, oracle["block"]), "inj": stats(inj, oracle["inj"]),
                                    "res_out": per_chip(out, write(r, y, oracle["inj"]))},
                 # the write alone: the demo's own injection, float64 against the demo's (only the write's roundings differ)
                 "write_alone_vs_demo": per_chip(out, write(r, y, inj)),
                 "models": {}}
    m = ours_read(r, w_chips)
    rep["models"]["ours"] = {"block_vs_oracle": per_chip(m["block"], oracle["block"]), "inj_vs_oracle": stats(m["inj"], oracle["inj"]),
                             "block_vs_demo": per_chip(m["block"], blk),
                             "res_out_vs_oracle": per_chip(ours_write(r, y, m["inj"]), write(r, y, oracle["inj"]))}
    for name, rd in (("demo", DEMO), ("floor", FLOOR), *((f"only_{k}", frozenset({k, "out"})) for k in ROUNDINGS if k != "out")):
        m = read(r, w_chips, rd)
        rep["models"][name] = {"block_vs_oracle": per_chip(m["block"], oracle["block"]), "inj_vs_oracle": stats(m["inj"], oracle["inj"])}
        if name in ("demo", "floor"):
            rep["models"][name]["block_vs_demo"] = per_chip(m["block"], blk)
            rep["models"][name]["res_out_vs_oracle"] = per_chip(write(r, y, m["inj"], rd), write(r, y, oracle["inj"]))
    return rep


def worst(chips: list) -> dict:
    """The worst chip of a per-chip list of stats: lowest PCC, largest rel."""
    ok = [c for c in chips if c.get("finite")]
    if len(ok) != len(chips) or not ok:
        return {"finite": False}
    return {"finite": True, "pcc": min(c["pcc"] for c in ok), "rel": max(c["rel"] for c in ok)}


def compare_ours(dev: dict, ours: dict, w_chips: list) -> dict:
    """Step (b): our kernels' read and write on the tapped inputs (ours: blk_out, inj, res_out per chip, as dev's) next to the demo's
    (dev), both against the float64 oracle; ours against the demo; ours against our model (ours_read / ours_write: the kernels compute
    what we think)."""
    r, y = dev["res_in"], dev["blk_in"]
    oracle = read(r, w_chips)
    want_out = write(r, y, oracle["inj"])
    model = ours_read(r, w_chips)

    def side(x):
        return {"block": per_chip(x["blk_out"], oracle["block"]), "inj": [stats(i, oracle["inj"]) for i in x["inj"]],
                "res_out": per_chip(x["res_out"], want_out)}
    return {"ours": side(ours), "demo": side(dev),
            "ours_vs_demo": {"block": per_chip(ours["blk_out"], dev["blk_out"]), "res_out": per_chip(ours["res_out"], dev["res_out"])},
            "ours_vs_model": {"block": per_chip(ours["blk_out"], model["block"]), "inj": stats(ours["inj"][0], model["inj"]),
                              "res_out": per_chip(ours["res_out"], ours_write(r, y, ours["inj"][0].double()))}}


def verdict_ours(rep: dict, pcc: float = 0.999, rel: float = 0.05) -> dict:
    """The gate (RP1's, RP3a's, PLE's), per chip and per output (the block, the injection, the written residual): ours no further from
    the oracle than the demo (rel and PCC); the stop is a broken kernel only (PCC >= pcc and rel <= rel against the oracle)."""
    rows, ok_acc, ok_kernel = [], True, True
    for out in ("block", "inj", "res_out"):
        for c, (o, d) in enumerate(zip(rep["ours"][out], rep["demo"][out])):
            if not (o.get("finite") and d.get("finite")):
                return {"pass": False, "accuracy": False, "kernel": False, "why": f"{out} chip {c}: not finite"}
            acc = o["rel"] <= d["rel"] and o["pcc"] >= d["pcc"]
            ker = o["pcc"] >= pcc and o["rel"] <= rel
            ok_acc &= acc
            ok_kernel &= ker
            rows.append({"output": out, "chip": c, "ours": [o["pcc"], o["rel"]], "demo": [d["pcc"], d["rel"]], "accuracy": acc,
                         "kernel": ker})
    return {"pass": ok_acc and ok_kernel, "accuracy": ok_acc, "kernel": ok_kernel, "chips": rows}
