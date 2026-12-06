"""The PLE slab pass (layer 1's per-layer embedding injection) on the CPU, for tt/tools/slab_check.py ple (P1 PLE one-pass,
docs/tt/prefill-ple-onepass.md): a float64 oracle on the device's own inputs and weights, and the comparisons.

The math is the demo's reference (tt/ple.py:195-237, the conv reference.py:172-211), per token with B = 4 branches, H = 2560:
    key = rms(e @ Wk)[b] * gk[b];  query = rms(r)[b] * gq[b]   (rms over H per branch, eps 1e-6; g = 1 + w, the device's weights;
                                                                 gamma="demo": every branch scaled by g[0], as the demo's norm does,
                                                                 tt/slab/ple.py GAMMA; "reference": g[b])
    gate[b] = sum_h key * query / sqrt(H);  c = sigmoid(sign(gate) * sqrt(max(|gate|, 1e-6)))
    gated[b] = c[b] * (e @ Wv);  n = rms(gated)[b] * gc[b]
    conv[t] = silu(sum_k tap_k * window[t + 3 k]), window = [history (9) | n];  delta = gated + conv;  out = r + delta
    the next history: n's 9 rows ending at the last committed row (all rows for a full slab, `accepted` for a padded one).
The device's weights per chip (demo ttnn/ple.py:162-228, sharded on the last dim, chip c owning hidden columns [c * 640, (c + 1) * 640)
of every branch): key [2560, 2560] with columns (branch, local hidden) (`_prepare_key_weight`, :132-146), value [2560, 640], the
gammas norm_key / norm_query / norm_conv and the 4 conv taps [4, 640]. The tapped tensors per chip: the residual rows [4, rows, 640]
(branch-major), the embedding rows [rows, 640], the history [9, 4, 640] (token-major).
"""
from __future__ import annotations

B, HL, H, EMB, CHIPS = 4, 640, 2560, 2560, 4
HISTORY, DILATION, TAPS = 9, 3, 4
EPS = 1e-6


def full_weights(chips: list) -> dict:
    """Per chip {key [2560, 2560], value [2560, 640], norm_key / norm_query / norm_conv [4, 640], taps [4][4, 640]} -> the full float64
    weights: key [2560, 4, 2560], value [2560, 2560], gammas [4, 2560], taps [4][4, 2560]."""
    import torch
    key = torch.cat([c["key"].double().reshape(EMB, B, HL) for c in chips], dim=2)                # [emb, branch, H]
    value = torch.cat([c["value"].double().reshape(EMB, HL) for c in chips], dim=1)
    g = {n: torch.cat([c[n].double().reshape(B, HL) for c in chips], dim=1) for n in ("norm_key", "norm_query", "norm_conv")}
    taps = [torch.cat([c["taps"][k].double().reshape(B, HL) for c in chips], dim=1) for k in range(TAPS)]
    return {"key": key, "value": value, **g, "taps": taps}


def to_full(residual_chips: list, emb_chips: list, hist_chips: list) -> dict:
    """The tapped per-chip tensors as full float64 rows: residual [rows, 4, 2560], embedding [rows, 2560], history [9, 4, 2560]."""
    import torch
    r = torch.cat([x.double().permute(1, 0, 2) for x in residual_chips], dim=2)
    e = torch.cat([x.double() for x in emb_chips], dim=1)
    h = torch.cat([x.double() for x in hist_chips], dim=2)
    return {"r": r, "e": e, "h": h}


def to_chips(full) -> list:
    """[rows, 4, 2560] -> per chip [4, rows, 640] branch-major (the residual's device layout)."""
    return [full[:, :, c * HL:(c + 1) * HL].permute(1, 0, 2) for c in range(CHIPS)]


def _rms(x, gamma):
    import torch
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS) * gamma


def oracle(r, e, h, w: dict, accepted: int | None = None, gamma: str = "reference") -> dict:
    """The slab pass in float64. r [rows, 4, 2560], e [rows, 2560], h [9, 4, 2560]. Returns out, delta [rows, 4, 2560], the next
    history [9, 4, 2560] (the rows ending at `accepted`, default all rows), and n. gamma: "demo" scales every branch by branch 0's
    gamma (what the demo's rms_norm_post_all_gather does with a [1, 1, 4, 640] weight: its row 0, broadcast; tt/slab/ple.py GAMMA),
    "reference" each branch by its own."""
    import torch
    if gamma not in ("demo", "reference"):
        raise ValueError(f"gamma {gamma!r}")
    g = {n: (w[n][:1].expand_as(w[n]) if gamma == "demo" else w[n]) for n in ("norm_key", "norm_query", "norm_conv")}
    rows = r.shape[0]
    key = _rms(torch.einsum("te,ebh->tbh", e, w["key"]), g["norm_key"])
    query = _rms(r, g["norm_query"])
    gate = (key * query).sum(-1) / H ** 0.5                                                      # [rows, 4]
    c = torch.sigmoid(gate.sign() * gate.abs().clamp_min(1e-6).sqrt())
    gated = c[:, :, None] * (e @ w["value"])[:, None, :]
    n = _rms(gated, g["norm_conv"])
    window = torch.cat([h, n], dim=0)
    conv = sum(w["taps"][k] * window[DILATION * k:DILATION * k + rows] for k in range(TAPS))
    delta = gated + torch.nn.functional.silu(conv)
    end = rows if accepted is None else int(accepted)
    return {"out": r + delta, "delta": delta, "history": n[end - HISTORY:end], "n": n}


def stats(got, want) -> dict:
    from slab.qsa_stats import stats as s
    return s(got, want)


def history_positions(hist_chips: list, n, end: int, reach: int = 16) -> dict:
    """Which rows a committed history holds: for each of its 9 rows (token-major [9, 4, 640] per chip, joined over the chips to
    [4, 2560]), its rel against n's row at the expected position (n: the oracle's normalized rows [rows, 4, 2560]) and against every
    other row within `reach` that differs from the expected one (a repeated n-gram gives n the same row twice: the rms norm takes the
    gate's scale out, so those rows cannot tell positions apart, nor does a hand-off that reads them). Pass: every row within rel 0.05
    of its expected row and at most a quarter as far from it as from any distinct neighbour. A history written from the wrong rows
    (shifted, reordered, another block's, another branch layout) fails."""
    import torch
    h = torch.cat([x.double() for x in hist_chips], dim=2)                                     # [9, 4, 2560]
    lo, hi = max(0, end - HISTORY - reach), min(n.shape[0], end + reach)
    rows = []
    for i in range(HISTORY):
        want = end - HISTORY + i
        ref = n[want].norm() + 1e-300
        rel = float((h[i] - n[want]).norm() / ref)
        distinct = [j for j in range(lo, hi) if j != want and float((n[j] - n[want]).norm() / ref) > 0.01]
        others = {j: float((h[i] - n[j]).norm() / (n[j].norm() + 1e-300)) for j in distinct}
        nearest = min(others.values()) if others else None
        ok = rel <= 0.05 and (nearest is None or rel <= 0.25 * nearest)
        rows.append({"expected": want, "rel": rel, "nearest_distinct_rel": nearest, "distinct_neighbours": len(distinct), "pass": ok})
    near = [r["nearest_distinct_rel"] for r in rows if r["nearest_distinct_rel"] is not None]
    return {"pass": all(r["pass"] for r in rows), "worst_rel": max(r["rel"] for r in rows),
            "closest_distinct_rel": min(near) if near else None, "rows": rows}


def compare(dev: dict, ours: dict | None, w: dict, control: dict | None = None, tail: tuple[int, int] | None = None) -> dict:
    """One tapped slab: dev / ours / control each per chip {res_out [4, rows, 640], hist_out [9, 4, 640]}, dev also res_in, emb,
    hist_in and accepted (None: a full slab). dev is the demo's own pass in the real prefill (the tap's copies of its inputs and
    outputs), not a rerun; ours is our pass (the reference's gammas, tt/slab/ple.py GAMMA); control our pass with the demo's gamma.
    Per chip the delta (res_out - res_in) and the next history:
        demo    against oracle(gamma="demo"): the reading of the demo (oracle_is_demo); against the reference, reported;
        ours    against oracle(gamma="reference"): what ours computes; against oracle(gamma="demo"), reported;
        control against oracle(gamma="demo"): the rest of ours checked on the demo's own semantics;
    ours against the demo (they differ by the gamma's effect); the inputs' sanity (finite, largest magnitude).
    tail (a, b): the tail fold's rows of the slab (docs/tt/prefill-tail-fold.md): each side's delta on rows a .. b - 1 against its oracle
    as well (`delta_tail_vs_oracle`)."""
    import torch
    full = to_full(dev["res_in"], dev["emb"], dev["hist_in"])
    acc = dev.get("accepted")
    oracles = {g: oracle(full["r"], full["e"], full["h"], w, acc, gamma=g) for g in ("reference", "demo")}
    end = int(full["r"].shape[0]) if acc is None else int(acc)
    rep: dict = {"rows": int(full["r"].shape[0]), "accepted": acc}

    def side(x, main: str, other: str) -> dict:
        o, q = oracles[main], oracles[other]
        delta = [ro.double() - ri.double() for ro, ri in zip(x["res_out"], dev["res_in"])]
        out = {"oracle": main,
                "delta_vs_oracle": [stats(d, od) for d, od in zip(delta, to_chips(o["delta"]))],
                "history_vs_oracle": [stats(h.double(), o["history"][:, :, k * HL:(k + 1) * HL]) for k, h in enumerate(x["hist_out"])],
                "out_vs_oracle": [stats(r.double(), oc) for r, oc in zip(x["res_out"], to_chips(o["out"]))],
                "history_positions": history_positions(x["hist_out"], o["n"], end),
                f"delta_vs_{other}": [stats(d, od) for d, od in zip(delta, to_chips(q["delta"]))]}
        if tail is not None:
            a, b = tail
            out["delta_tail_vs_oracle"] = [stats(d[:, a:b], od[:, a:b]) for d, od in zip(delta, to_chips(o["delta"]))]
        return out
    rep["demo"] = side(dev, "demo", "reference")
    if ours is not None:
        rep["ours"] = side(ours, "reference", "demo")
        rep["ours_vs_demo"] = {"delta": [stats(a.double() - r.double(), b.double() - r.double())
                                         for a, b, r in zip(ours["res_out"], dev["res_out"], dev["res_in"])],
                               "res_out": [stats(a.double(), b.double()) for a, b in zip(ours["res_out"], dev["res_out"])],
                               "history": [stats(a.double(), b.double()) for a, b in zip(ours["hist_out"], dev["hist_out"])],
                               "res_out_equal": all(bool(torch.equal(a, b)) for a, b in zip(ours["res_out"], dev["res_out"]))}
    if control is not None:
        rep["control"] = side(control, "demo", "reference")
    rep["inputs"] = {k: {"finite": bool(torch.isfinite(v).all()), "max_abs": float(f"{float(v.abs().max()):.4g}")}
                     for k, v in (("residual", full["r"]), ("embedding", full["e"]), ("history", full["h"]))}
    return rep


def verdict(rep: dict, pcc: float = 0.999, rel: float = 0.05, fold: bool = False) -> dict:
    """The gate, per chip, on the delta and the next history (bounds: PCC >= pcc and rel <= rel, RP1's broken-kernel rule):
    - oracle_is_demo: the demo's own prefill output within the bounds of oracle(gamma="demo"), or the oracle does not compute what the
      demo does and no comparison with it means anything;
    - kernel: ours within the bounds of oracle(gamma="reference"), the gammas ours uses;
    - control: ours with the demo's gamma within the bounds of oracle(gamma="demo") (when it ran);
    - history_positions: ours' history holding exactly the 9 rows ending at the last committed row, token-major, by position against
      the reference oracle's rows (the decode hand-off reads them).
    Reported, not gated: rounding, per chip ours' rel against its oracle no larger than the demo's against its own (and PCC no lower):
    ours rounds no more than the demo does.
    fold (the tail fold's padded slab, accepted not 32-aligned): the demo's own history commit names only the 32-aligned ends
    (ttnn/slab_pad.py PLE_BLOCK_OFFSETS), so the demo is read on its delta alone."""
    def within(chips):
        return all(c.get("finite") and c["pcc"] >= pcc and c["rel"] <= rel for c in chips)
    outs = ("delta_vs_oracle", "history_vs_oracle")
    demo_ok = all(within(rep["demo"][o]) for o in (outs[:1] if fold else outs))
    kernel = all(within(rep["ours"][o]) for o in outs)
    control = all(within(rep["control"][o]) for o in outs) if "control" in rep else None
    rows, rounding = [], True
    for out in outs:
        for k, (o, d) in enumerate(zip(rep["ours"][out], rep["demo"][out])):
            ok = bool(o.get("finite") and d.get("finite") and o["rel"] <= d["rel"] and o["pcc"] >= d["pcc"])
            rounding &= ok
            rows.append({"output": out, "chip": k, "ours": [o.get("pcc"), o.get("rel")], "demo": [d.get("pcc"), d.get("rel")],
                         "rounding": ok})
    positions = bool(rep["ours"]["history_positions"]["pass"])
    return {"pass": bool(demo_ok and kernel and positions and control is not False), "oracle_is_demo": demo_ok, "kernel": kernel,
            "control": control, "history_positions": positions, "rounding": rounding,
            "demo_history_positions": bool(rep["demo"]["history_positions"]["pass"]), "chips": rows}


DEMO_HISTORY_AT_FOLD = ("zero by construction: the demo's padded commit (ttnn/layer.py _commit_ple_padded_history) takes only the four "
                        "32-aligned ends of a 128-row block, and at a fold's end its one-hot picks are all zero (ttnn/slab_pad.py "
                        "slab_pad_host_images); serving never runs it: the engine refuses --prefill-tail fold without our PLE, whose "
                        "hook replaces the demo's slab pass and its commit (ttnn/layer.py _inject_ple_slab)")


def tail_verdict(rep: dict, pcc: float = 0.999, rel: float = 0.05, fold: bool = False) -> dict:
    """The tail fold's rows of a padded slab (rep from compare(..., tail=)), per chip on the tail rows alone, each side against its own
    oracle and within the bounds (PCC >= pcc, rel <= rel; the whole slab's numbers could hide a broken 31-row stretch):
    - kernel: ours (the reference's gammas) against oracle(gamma="reference");
    - control: ours with the demo's gamma against oracle(gamma="demo"), when it ran;
    - oracle_is_demo: the demo's own pass against oracle(gamma="demo").
    Reported, not gated, as verdict's rounding: the control's rel no larger than the demo's (and PCC no lower), like for like (the same
    gamma, the same oracle). Ours against the demo is no such pair: ours computes the reference's gammas and is read against that
    oracle, and it sits a little above the demo there on the whole slab too. Per side (`tail`) also the tail's rel over the slab's.
    fold: the demo's next history is zero at a fold's end (DEMO_HISTORY_AT_FOLD), reported as demo_history."""
    def within(c):
        return bool(c.get("finite") and c["pcc"] >= pcc and c["rel"] <= rel)

    sides = [s for s in ("ours", "control", "demo") if s in rep and "delta_tail_vs_oracle" in rep[s]]
    chips = []
    for k in range(len(rep["ours"]["delta_tail_vs_oracle"])):
        row: dict = {"tail": {}}
        for s in sides:
            t, whole = rep[s]["delta_tail_vs_oracle"][k], rep[s]["delta_vs_oracle"][k]
            row["tail"][s] = {"pcc": t.get("pcc"), "rel": t.get("rel"),
                              "over_slab": round(t["rel"] / whole["rel"], 3) if t.get("rel") is not None and whole.get("rel") else None}
        row["kernel"] = within(rep["ours"]["delta_tail_vs_oracle"][k])
        row["control"] = within(rep["control"]["delta_tail_vs_oracle"][k]) if "control" in sides else None
        row["oracle_is_demo"] = within(rep["demo"]["delta_tail_vs_oracle"][k])
        if "control" in sides:
            c, d = rep["control"]["delta_tail_vs_oracle"][k], rep["demo"]["delta_tail_vs_oracle"][k]
            row["rounding"] = bool(c.get("finite") and d.get("finite") and c["rel"] <= d["rel"] and c["pcc"] >= d["pcc"])
        row["pass"] = bool(row["kernel"] and row["control"] is not False and row["oracle_is_demo"])
        chips.append(row)
    out = {"chips": chips, "pass": bool(chips) and all(c["pass"] for c in chips),
           "rounding": all(c.get("rounding", True) for c in chips)}
    if fold and not rep["demo"]["history_positions"]["pass"]:
        out["demo_history"] = DEMO_HISTORY_AT_FOLD
    return out


def compare_chunk(dev: dict, ours: dict, w: dict, control: dict | None = None) -> dict:
    """One chunk form (32 or 128 rows; the demo's chunk pass, ple.inject_rows, against ours, tt/slab/ple.py inject_chunk): dev / ours /
    control per chip {res_out [4, rows, 640], norm [rows, 4, 640] (rows_state.normalized: the conv input rows, token-major, which the
    chunk's own commit reads)}, dev also res_in, emb and hist_in. As compare, with the conv input rows in place of the next history:
    demo against oracle(gamma="demo"), ours against oracle(gamma="reference"), control (ours with the demo's gamma) against the demo's."""
    full = to_full(dev["res_in"], dev["emb"], dev["hist_in"])
    oracles = {g: oracle(full["r"], full["e"], full["h"], w, None, gamma=g) for g in ("reference", "demo")}
    rep: dict = {"rows": int(full["r"].shape[0])}

    def side(x, main: str, other: str) -> dict:
        o, q = oracles[main], oracles[other]
        delta = [ro.double() - ri.double() for ro, ri in zip(x["res_out"], dev["res_in"])]
        return {"oracle": main,
                "delta_vs_oracle": [stats(d, od) for d, od in zip(delta, to_chips(o["delta"]))],
                "norm_vs_oracle": [stats(n.double(), o["n"][:, :, k * HL:(k + 1) * HL]) for k, n in enumerate(x["norm"])],
                f"delta_vs_{other}": [stats(d, od) for d, od in zip(delta, to_chips(q["delta"]))]}
    rep["demo"] = side(dev, "demo", "reference")
    rep["ours"] = side(ours, "reference", "demo")
    if control is not None:
        rep["control"] = side(control, "demo", "reference")
    return rep


def verdict_chunk(rep: dict, pcc: float = 0.999, rel: float = 0.05) -> dict:
    """verdict's gate for a chunk form, on the delta and the conv input rows: oracle_is_demo, kernel (ours, the reference's gammas),
    control (ours with the demo's gamma); rounding reported."""
    def within(chips):
        return all(c.get("finite") and c["pcc"] >= pcc and c["rel"] <= rel for c in chips)
    outs = ("delta_vs_oracle", "norm_vs_oracle")
    demo_ok = all(within(rep["demo"][o]) for o in outs)
    kernel = all(within(rep["ours"][o]) for o in outs)
    control = all(within(rep["control"][o]) for o in outs) if "control" in rep else None
    rounding = all(o.get("finite") and d.get("finite") and o["rel"] <= d["rel"] and o["pcc"] >= d["pcc"]
                   for out in outs for o, d in zip(rep["ours"][out], rep["demo"][out]))
    return {"pass": bool(demo_ok and kernel and control is not False), "oracle_is_demo": demo_ok, "kernel": kernel, "control": control,
            "rounding": bool(rounding)}
