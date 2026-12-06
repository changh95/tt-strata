"""slab_check.py gdn: P1 RP2b step 1 (docs/tt/prefill-rp2b-gdn.md §4), the GDN block of the demo's prefill slab on real slabs, before
any kernel of ours.

The engine opens in this process with the serving config's args and the GDN slab methods wrapped by the tap (tt/slab/gdn_tap.py, no
demo patch) for the --gdn-layers backbone GDN layers. Two requests, as `gr` and `qsa`: `p0`, a --p0-tokens cut of --p0-prompt-name (one
full-form 2048-row slab, P 0 or 512 by the driver's plan) and `last`, --prompt-name (the far slab; in serving a padded one). Before each
request the tap's stamps are zeroed; after it, each (layer, form) whose stamp says this request refreshed it is read (about 52 MB a
chip) and analyzed on the CPU (tt/slab/gdn_stats.py), per chip: the demo's q, k, v, beta, g (the chunk kernel's inputs), o and the final state (its outputs) and
the gated rows against the float64 oracle on the demo's own projection, history, state and weights; the next history against its
exact rows (A - 3 .. A - 1 of q | k | v, A the committed rows); the committed state equal to the chunk kernel's final state.

With --gdn-fused (the lead's early device fact, 2026-12-06): the demo's own fused programs, ttnn/fused/gdn_pre_rows (pre) and
gdn_post_rows (post_cast, post_norm), at the slab's NC = T / 32 tile rows on the tapped tensors (they are bitwise against the chain's ops
by their contract, device-tested at 32 and 128 rows only, tests/test_gdn_rows_device.py:21):
- pre on the tapped projection and history: its v against the demo's v, its beta / g (head-major [12, NC, 32, 1]) against the demo's
  token-major ones on the committed rows, its z sigmoid against the chain's own z sigmoid (the chain's 4 ops, gdn.py:2557 and
  :2857-2862, run here on the tapped projection); q / k are not compared (pre normalizes them head-major, the slab serves the flat form);
- post_cast + post_norm on the tapped chunk output o, with the chain's z sigmoid and with pre's: the gated rows against the demo's,
  the history tile against the demo's (the full form: post takes the last tile row; the padded one is expected to differ);
- every output twice (the second run bit-equal to the first), then pre, post_cast and post_norm each timed in a trace (`reps` calls).
With --gdn-ours (step 3): our programs (tt/slab/gdn.py: pre, the demo's post_cast, post_norm) on the same tensors, bit for bit
against the chain on every row of both forms (q, k, v, beta, g, the z sigmoid against the chain's own ops, gated, the next history),
twice, then timed (--gdn-b-columns: pre's group B columns).
All of it is built first in the engine's warm passes (gdn_tap.WARM, before the captures; incident 2026-12-05): a (layer, form) not
warmed is not run. Every device step is bounded by the watchdog (slab_check.bounded: exit 4 naming the step).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import slab_check as S

PKG = S.PKG
FUSED: dict = {}                # rows -> the fused programs' shared output buffers (allocated in the first warm, freed at the end)
SLAB_GDN_LAYERS = 36            # a slab's GDN layers (12 x 3)


def describe_error(e: Exception) -> dict:
    """An exception for the report: its type and head, and, for a JIT build failure (tt_metal/jit_build/build.cpp:139-157: "<target>
    build failed. Log: <the compiler's log>"), the compiler's error lines, which name the kernel file and line."""
    text = str(e)
    errors = [line.strip() for line in text.splitlines() if "error" in line.lower() or "note:" in line][:40]
    return {"type": type(e).__name__, "head": text[:600], **({"compiler_errors": errors} if errors else {})}


def gdn_layers(spec: str) -> list:
    """--gdn-layers: backbone GDN layer indices (0..46, not 3 mod 4: those are QSA), at least one, no repeats."""
    import argparse
    try:
        out = [int(x) for x in spec.split(",") if x.strip()]
    except ValueError:
        out = []
    if not out or len(set(out)) != len(out) or any(not 0 <= x <= 47 or x % 4 == 3 for x in out):
        raise argparse.ArgumentTypeError(f"{spec!r}: backbone GDN layers (0..47, not 3 mod 4), comma-separated, each once")
    return out


def _mods():
    import importlib
    return (importlib.import_module(f"{PKG}.ttnn.fused.gdn_pre_rows"), importlib.import_module(f"{PKG}.ttnn.fused.gdn_post_rows"))


def cb_regions() -> dict:
    """The circular-buffer region a core of each fused program takes (bytes): pre's two groups, post_norm, post_cast."""
    pre, post = _mods()

    def size(cbs):
        return sum(pages * post.fp.TILE_BYTES[dtype] for _i, dtype, pages in cbs)
    return {"pre_a": pre.l1_bytes("A"), "pre_b": pre.l1_bytes("B"), "post_norm": size(post.NORM_CBS), "post_cast": size(post.CAST_CBS)}


def stamp_of(ttnn, entry) -> float | None:
    if "stamp" not in entry:
        return None
    return float(S.one_chip(ttnn, entry["stamp"], 0)[0, 0, 0, 0])


def _chips(ttnn, t, shape) -> list:
    """Each chip's local tensor in its own dtype (BF16 or fp32), reshaped."""
    return [ttnn.to_torch(d).reshape(*shape) for d in ttnn.get_device_tensors(t)]


def read_gdn_tap(ttnn, entry: dict) -> list:
    """One (layer, form)'s tapped copies per chip, raw dtypes: projected [T, 4160], hist_in / hist_out [32, 2560], rec_in / fin / rec_out
    [12, 128, 128], q / k [T, 512], v [T, 1536], beta / g [T, 12], o [12, T, 128], gated [T, 1536], out [T, 640], mask [T] (padded)."""
    from slab import gdn_stats as G
    rows = int(entry["projected"].shape[-2])
    shapes = {"projected": (rows, G.PROJECTION_WIDTH), "hist_in": (G.TILE, G.QKV_WIDTH), "hist_out": (G.TILE, G.QKV_WIDTH),
              "rec_in": (G.HEADS, G.HEAD_DIM, G.HEAD_DIM), "fin": (G.HEADS, G.HEAD_DIM, G.HEAD_DIM),
              "rec_out": (G.HEADS, G.HEAD_DIM, G.HEAD_DIM), "q": (rows, G.QK_WIDTH), "k": (rows, G.QK_WIDTH),
              "v": (rows, G.VALUE_WIDTH), "beta": (rows, G.HEADS), "g": (rows, G.HEADS), "o": (G.HEADS, rows, G.HEAD_DIM),
              "gated": (rows, G.VALUE_WIDTH), "out": (rows, G.HIDDEN_LOCAL), "mask": (rows,)}
    per = {name: _chips(ttnn, entry[name], shape) for name, shape in shapes.items() if name in entry}
    return [{name: per[name][c] for name in per} for c in range(len(per["projected"]))]


def read_gdn_weights(ttnn, gdn) -> list:
    """The layer's device GDN weights per chip (gdn_stats.host_weights): the 4 conv taps, dt_bias, neg_exp_A, the norm weight."""
    from slab import gdn_stats as G
    w = gdn.weights
    taps = [[ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)] for t in w.conv_taps]
    dt = [ttnn.to_torch(d) for d in ttnn.get_device_tensors(w.dt_bias)]
    na = [ttnn.to_torch(d) for d in ttnn.get_device_tensors(w.neg_exp_A)]
    norm = [ttnn.to_torch(d) for d in ttnn.get_device_tensors(w.norm)]
    return [G.host_weights([taps[i][c] for i in range(4)], dt[c], na[c], norm[c]) for c in range(len(dt))]


def analyze_gdn(dev: list, w_chips: list) -> dict:
    """The contract (shapes, finite, the committed state the final state, the history's exact rows) and the oracle comparisons."""
    from slab import gdn_stats as G
    rows = int(dev[0]["projected"].shape[0])
    accepted = G.accepted_of(dev[0].get("mask"), rows)
    finite = all(bool(x.float().isfinite().all()) for d in dev for k, x in d.items() if k != "mask")
    chips = []
    for c, d in enumerate(dev):
        t0 = time.monotonic()
        rec = G.compare_chip(d, w_chips[c], accepted)
        rec["oracle_s"] = round(time.monotonic() - t0, 1)
        chips.append(rec)
    summary = G.summary(chips)
    contract = finite and summary["history_exact"] and summary["rec_out_is_fin"]
    return {"rows": rows, "accepted": accepted, "chips": chips, "oracle": summary,
            "contract": {"pass": bool(contract), "finite": finite, "history_exact": summary["history_exact"],
                         "rec_out_is_fin": summary["rec_out_is_fin"]}}


# ------------------------------------------------------------------------------------------------ the demo's fused programs

def _buffers(ttnn, mesh, rows: int) -> dict:
    """The fused programs' outputs for `rows` rows (shared by every layer and form, allocated once in the first warm)."""
    if rows not in FUSED:
        pre, post = _mods()
        q_c, k_c, v, beta_c, g_c, sig = pre.allocate_outputs(mesh, rows)
        a, b = post.allocate_outputs(mesh, rows // 32), post.allocate_outputs(mesh, rows // 32)
        FUSED[rows] = {"q_c": q_c, "k_c": k_c, "v": v, "beta_c": beta_c, "g_c": g_c, "sig": sig, "o16": a["o16"],
                       "gated_pre": a["gated"], "hist_pre": a["history_next"], "o16_b": b["o16"], "gated_chain": b["gated"],
                       "hist_chain": b["history_next"], "post_scalars": post.scalar_tensor(mesh)}
    return FUSED[rows]


def chain_sigmoid(ttnn, projected):
    """The chain's z sigmoid on the tapped projection, op for op (gdn.py:2557 the z slice; :2857-2862 typecast fp32, sigmoid, typecast
    BF16), in DRAM (interleaved L1 and DRAM take the same program factory). Returns the BF16 sigmoid; the rest is freed."""
    from slab import gdn_stats as G
    rows = int(projected.shape[-2])
    dram = ttnn.DRAM_MEMORY_CONFIG
    z = ttnn.slice(projected, (0, 0, 0, G.QKV_WIDTH), (1, 1, rows, G.A_COLUMN), memory_config=dram)
    z32 = ttnn.typecast(z, ttnn.float32, memory_config=dram)
    s32 = ttnn.sigmoid(z32, memory_config=dram)
    sig = ttnn.typecast(s32, ttnn.bfloat16, memory_config=dram)
    for t in (z, z32, s32):
        ttnn.deallocate(t)
    return sig


def run_pre(entry: dict, f: dict, rows: int):
    pre, _post = _mods()
    gdn, b = entry["gdn"], FUSED[rows]
    return pre.run(entry["projected"], entry["hist_in"], gdn.weights.conv_taps, *f["constants"], b["q_c"], b["k_c"], b["v"],
                   b["beta_c"], b["g_c"], b["sig"], rows=rows)


def run_post(entry: dict, rows: int, sig, which: str):
    """post_cast + post_norm on the tapped o; `which` names the output set ("pre": pre's z sigmoid, "chain": the chain's)."""
    _pre, post = _mods()
    b = FUSED[rows]
    o16 = b["o16"] if which == "pre" else b["o16_b"]
    post.post_cast(entry["o"], o16)
    return post.post_norm(o16, sig, entry["gdn"].weights.norm, b["post_scalars"], entry["projected"], b[f"gated_{which}"],
                          b[f"hist_{which}"], rows=rows, history=True)


def warm_fused(ttnn, gdn, key, entry: dict, log) -> dict:
    """Inside the engine's eager warm pass (gdn_tap.WARM), once per (layer, form): the layer's pre constants, the shared buffers, and
    pre, the chain's z sigmoid, post_cast and post_norm once on its first tapped slab, each synchronized and bounded, so all of them are
    built before the engine's trace captures. Returns the layer's state ({"constants": ...} or {"error": ...})."""
    pre, _post = _mods()
    mesh = gdn.mesh_device
    rows = int(entry["projected"].shape[-2])
    tag = f"{key[0]}:{key[1]}"
    out: dict = {"rows": rows}
    try:
        with S.bounded(f"the fused GDN programs' warm run ({tag})", S.STEP_BUDGET_S, log):
            out["constants"] = pre.upload_constants(mesh, gdn.weights.dt_bias, gdn.weights.neg_exp_A)
            _buffers(ttnn, mesh, rows)
            steps = (("pre", lambda: run_pre(entry, out, rows)),
                     ("chain sigmoid", lambda: ttnn.deallocate(chain_sigmoid(ttnn, entry["projected"]))),
                     ("post", lambda: run_post(entry, rows, FUSED[rows]["sig"], "pre")))
            for name, call in steps:
                t0 = time.monotonic()
                call()
                ttnn.synchronize_device(mesh)
                out[f"{name}_first_s"] = round(time.monotonic() - t0, 2)
    except Exception as e:                                       # noqa: BLE001  (a compile error or a CB clash: reported, the engine starts)
        out["error"] = describe_error(e)
        log(f"gdn fused warm {tag}: {type(e).__name__}: {e}")      # (the whole text: a build failure carries the compiler's log)
    return out


def check_fused(ttnn, mesh, entry: dict, f: dict, dev: list, accepted: int, ns, log, guard, what: str) -> dict:
    """The demo's fused programs at NC = T / 32 on one tapped (layer, form), against the demo's tensors bit for bit, twice, then timed."""
    from slab import gdn_stats as G
    pre, post = _mods()
    rows = f["rows"]
    b = FUSED[rows]
    rec: dict = {}
    with S.bounded(f"the fused GDN programs on the {what} tap (first runs)", S.STEP_BUDGET_S, log), guard.allowed():
        run_pre(entry, f, rows)
        chain_sig = chain_sigmoid(ttnn, entry["projected"])
        run_post(entry, rows, b["sig"], "pre")
        run_post(entry, rows, chain_sig, "chain")
        ttnn.synchronize_device(mesh)
        first = {name: _chips(ttnn, b[name], shape) for name, shape in
                 (("v", (rows, G.VALUE_WIDTH)), ("beta_c", (G.HEADS, rows)), ("g_c", (G.HEADS, rows)), ("sig", (rows, G.VALUE_WIDTH)),
                  ("gated_pre", (rows, G.VALUE_WIDTH)), ("gated_chain", (rows, G.VALUE_WIDTH)), ("hist_pre", (G.TILE, G.QKV_WIDTH)),
                  ("hist_chain", (G.TILE, G.QKV_WIDTH)))}
        first["chain_sig"] = _chips(ttnn, chain_sig, (rows, G.VALUE_WIDTH))
        ttnn.deallocate(chain_sig)
        run_pre(entry, f, rows)
        run_post(entry, rows, b["sig"], "pre")
        ttnn.synchronize_device(mesh)
        again = {name: _chips(ttnn, b[name], shape) for name, shape in
                 (("v", (rows, G.VALUE_WIDTH)), ("sig", (rows, G.VALUE_WIDTH)), ("gated_pre", (rows, G.VALUE_WIDTH)))}
    chips = []
    for c, d in enumerate(dev):
        beta = first["beta_c"][c].transpose(0, 1).contiguous()
        g = first["g_c"][c].transpose(0, 1).contiguous()
        x = {"v": G.bitequal(first["v"][c], d["v"]),
             "beta_committed": G.bitequal(beta[:accepted], d["beta"][:accepted]),
             "g_committed": G.bitequal(g[:accepted], d["g"][:accepted]),
             "sig_vs_chain": G.bitequal(first["sig"][c], first["chain_sig"][c]),
             "gated_chain_sig": G.bitequal(first["gated_chain"][c], d["gated"]),
             "gated_pre_sig": G.bitequal(first["gated_pre"][c], d["gated"]),
             "history": G.bitequal(first["hist_chain"][c], d["hist_out"]),
             "history_last_tile_row": G.bitequal(first["hist_chain"][c], G.history(d["projected"], rows)),
             "repeat": all(bool((G.bits(first[k][c]) == G.bits(again[k][c])).all()) for k in again)}
        if accepted < rows:                                        # the padded rows: the chain's masked beta / g, their zero signs
            x["padded_beta_zero_signs"] = G.zero_signs(d["beta"][accepted:])
            x["padded_g_zero_signs"] = G.zero_signs(d["g"][accepted:])
        chips.append(x)
    names = [k for k in chips[0] if isinstance(chips[0][k], dict) and "equal" in chips[0][k]]
    rec["equal"] = {k: all(c[k]["equal"] for c in chips) for k in names}
    rec["repeat"] = all(c["repeat"] for c in chips)
    rec["chips"] = chips
    full = accepted == rows
    gate = ["v", "beta_committed", "g_committed", "sig_vs_chain", "gated_chain_sig", "gated_pre_sig"] + (["history"] if full else [])
    rec["bitequal"] = {"pass": all(rec["equal"][k] for k in gate) and rec["repeat"], "gated_on": gate}
    rec["ms"] = time_fused(ttnn, mesh, entry, f, rows, ns.reps, log, guard, what)
    log(json.dumps({"fused": {what: {"bitequal": rec["bitequal"]["pass"], "equal": rec["equal"], "repeat": rec["repeat"],
                                     "ms": rec["ms"]}}}))
    return rec


def time_fused(ttnn, mesh, entry: dict, f: dict, rows: int, reps: int, log, guard, what: str) -> dict:
    """pre, post_cast and post_norm each timed in a trace (slab_check.time_trace: misses forbidden, so each must be a program built in
    the warm), ms a call; and a slab's (x 36 GDN layers)."""
    _pre, post = _mods()
    b = FUSED[rows]

    def pre_call():
        run_pre(entry, f, rows)

    def cast_call():
        post.post_cast(entry["o"], b["o16"])

    def norm_call():
        post.post_norm(b["o16"], b["sig"], entry["gdn"].weights.norm, b["post_scalars"], entry["projected"], b["gated_pre"],
                       b["hist_pre"], rows=rows, history=True)
    calls = {"pre": pre_call, "post_cast": cast_call, "post_norm": norm_call}         # (they write the shared outputs: nothing to keep)
    out: dict = {}
    for name, call in calls.items():
        keep: list = []
        try:
            out[name] = S.time_trace(ttnn, mesh, call, reps, keep, log, f"the timing trace of the fused {name} ({what})", guard)
        except Exception as e:                                   # noqa: BLE001  (timing is reported, never a stop)
            out[f"{name}_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    if all(isinstance(out.get(k), float) for k in calls):
        out["a_layer"] = round(sum(out[k] for k in calls), 4)
        out["a_slab"] = round(out["a_layer"] * SLAB_GDN_LAYERS, 2)
    return out


# ------------------------------------------------------------------------------------------------ ours (tt/slab/gdn.py, RP2b step 3)

OURS: dict = {}                 # rows -> our programs' output buffers (allocated in the first warm, freed at the end)


def _ours_buffers(ttnn, mesh, rows: int) -> dict:
    """Our programs' outputs for `rows` rows in the rows state's shapes (shared by every layer and form; allocated in the first warm)."""
    if rows not in OURS:
        from slab import gdn as GD
        fp = GD._mods()[0]
        bf16, fp32, tile = ttnn.bfloat16, ttnn.float32, ttnn.TILE_LAYOUT
        OURS[rows] = {"q": fp.allocate((1, 1, rows, GD.QK_WIDTH), bf16, tile, mesh), "k": fp.allocate((1, 1, rows, GD.QK_WIDTH), bf16, tile, mesh),
                      "v": fp.allocate((1, 1, rows, GD.VALUE_WIDTH), bf16, tile, mesh),
                      "beta": fp.allocate((1, 1, rows, GD.HEADS), fp32, tile, mesh), "g": fp.allocate((1, 1, rows, GD.HEADS), fp32, tile, mesh),
                      "sig": fp.allocate((1, 1, rows, GD.VALUE_WIDTH), bf16, tile, mesh),
                      "o16": fp.allocate((GD.HEADS, rows, GD.HEAD_DIM), bf16, tile, mesh),
                      "gated": fp.allocate((1, 1, rows, GD.VALUE_WIDTH), bf16, tile, mesh),
                      "hist": fp.allocate((1, 1, GD.TILE, GD.QKV_WIDTH), bf16, tile, mesh),
                      "post_scalars": GD._mods()[2].scalar_tensor(mesh)}
    return OURS[rows]


def run_ours_pre(entry: dict, f: dict, rows: int):
    from slab import gdn as GD
    b = OURS[rows]
    return GD.run_pre(entry["projected"], entry["hist_in"], entry["gdn"].weights.conv_taps, *f["constants"], b["q"], b["k"], b["v"],
                      b["beta"], b["g"], b["sig"], entry.get("mask"), group_b_columns=f.get("b_columns"))


def run_ours_post(entry: dict, rows: int, sig):
    """The demo's post_cast (unchanged) and our post_norm on the tapped chunk output o, with `sig`."""
    from slab import gdn as GD
    b = OURS[rows]
    GD._mods()[2].post_cast(entry["o"], b["o16"])
    return GD.run_post_norm(b["o16"], sig, entry["gdn"].weights.norm, b["post_scalars"], entry["projected"], b["gated"], b["hist"],
                            entry.get("mask"))


def warm_ours(ttnn, gdn, key, entry: dict, log, b_columns=None) -> dict:
    """gdn_tap.WARM for --gdn-ours, once per (layer, form): the layer's constants (tt/slab/gdn.upload_constants), our buffers, and
    our pre, the chain's z sigmoid, post_cast and our post_norm once on the first tapped slab, each synchronized and bounded."""
    from slab import gdn as GD
    mesh = gdn.mesh_device
    rows = int(entry["projected"].shape[-2])
    tag = f"{key[0]}:{key[1]}"
    out: dict = {"rows": rows, "b_columns": b_columns}
    try:
        with S.bounded(f"our GDN programs' warm run ({tag})", S.STEP_BUDGET_S, log):
            out["constants"] = GD.upload_constants(mesh, gdn.weights.dt_bias, gdn.weights.neg_exp_A)
            _ours_buffers(ttnn, mesh, rows)
            steps = (("pre", lambda: run_ours_pre(entry, out, rows)),
                     ("chain sigmoid", lambda: ttnn.deallocate(chain_sigmoid(ttnn, entry["projected"]))),
                     ("post", lambda: run_ours_post(entry, rows, OURS[rows]["sig"])))
            for name, call in steps:
                t0 = time.monotonic()
                call()
                ttnn.synchronize_device(mesh)
                out[f"{name}_first_s"] = round(time.monotonic() - t0, 2)
    except Exception as e:                                       # noqa: BLE001  (a compile error or a CB clash: reported, the engine starts)
        out["error"] = describe_error(e)
        log(f"gdn ours warm {tag}: {type(e).__name__}: {e}")      # (the whole text: a build failure carries the compiler's log)
    return out


def check_ours(ttnn, mesh, entry: dict, f: dict, dev: list, accepted: int, ns, log, guard, what: str) -> dict:
    """Our programs (tt/slab/gdn.py) on one tapped (layer, form) against the demo's chain tensors bit for bit, every row of both forms:
    q, k, v, beta, g (the chunk kernel's inputs), the z sigmoid (against the chain's own ops), gated and the next history; twice; then
    pre, post_cast and post_norm timed in traces."""
    from slab import gdn_stats as G
    rows = f["rows"]
    b = OURS[rows]
    shapes = {"q": (rows, G.QK_WIDTH), "k": (rows, G.QK_WIDTH), "v": (rows, G.VALUE_WIDTH), "beta": (rows, G.HEADS), "g": (rows, G.HEADS),
              "sig": (rows, G.VALUE_WIDTH), "gated": (rows, G.VALUE_WIDTH), "hist": (G.TILE, G.QKV_WIDTH)}
    with S.bounded(f"our GDN programs on the {what} tap (first runs)", S.STEP_BUDGET_S, log), guard.allowed():
        run_ours_pre(entry, f, rows)
        chain_sig = chain_sigmoid(ttnn, entry["projected"])
        run_ours_post(entry, rows, b["sig"])
        ttnn.synchronize_device(mesh)
        first = {name: _chips(ttnn, b[name], shape) for name, shape in shapes.items()}
        first["chain_sig"] = _chips(ttnn, chain_sig, (rows, G.VALUE_WIDTH))
        ttnn.deallocate(chain_sig)
        run_ours_pre(entry, f, rows)
        run_ours_post(entry, rows, b["sig"])
        ttnn.synchronize_device(mesh)
        again = {name: _chips(ttnn, b[name], shape) for name, shape in shapes.items()}
    chips = []
    for c, d in enumerate(dev):
        x = {name: G.bitequal(first[name][c], d[name]) for name in ("q", "k", "v", "beta", "g", "gated")}
        x["sig_vs_chain"] = G.bitequal(first["sig"][c], first["chain_sig"][c])
        x["history"] = G.bitequal(first["hist"][c], d["hist_out"])
        x["repeat"] = all(bool((G.bits(first[k][c]) == G.bits(again[k][c])).all()) for k in again)
        if accepted < rows:
            x["padded_beta_zero_signs"] = {"chain": G.zero_signs(d["beta"][accepted:]), "ours": G.zero_signs(first["beta"][c][accepted:])}
            x["padded_g_zero_signs"] = {"chain": G.zero_signs(d["g"][accepted:]), "ours": G.zero_signs(first["g"][c][accepted:])}
        chips.append(x)
    names = [k for k in chips[0] if isinstance(chips[0][k], dict) and "equal" in chips[0][k]]
    rec = {"equal": {k: all(c[k]["equal"] for c in chips) for k in names}, "repeat": all(c["repeat"] for c in chips), "chips": chips}
    rec["bitequal"] = {"pass": all(rec["equal"].values()) and rec["repeat"], "gated_on": names}
    rec["ms"] = time_ours(ttnn, mesh, entry, f, rows, ns.reps, log, guard, what)
    log(json.dumps({"ours": {what: {"bitequal": rec["bitequal"]["pass"], "equal": rec["equal"], "repeat": rec["repeat"], "ms": rec["ms"]}}}))
    return rec


def time_ours(ttnn, mesh, entry: dict, f: dict, rows: int, reps: int, log, guard, what: str) -> dict:
    """Our pre, the demo's post_cast and our post_norm each timed in a trace, ms a call; a layer's and a slab's (x 36)."""
    from slab import gdn as GD
    b = OURS[rows]

    def pre_call():
        run_ours_pre(entry, f, rows)

    def cast_call():
        GD._mods()[2].post_cast(entry["o"], b["o16"])

    def norm_call():
        GD.run_post_norm(b["o16"], b["sig"], entry["gdn"].weights.norm, b["post_scalars"], entry["projected"], b["gated"], b["hist"],
                         entry.get("mask"))
    calls = {"pre": pre_call, "post_cast": cast_call, "post_norm": norm_call}
    out: dict = {}
    for name, call in calls.items():
        keep: list = []
        try:
            out[name] = S.time_trace(ttnn, mesh, call, reps, keep, log, f"the timing trace of our {name} ({what})", guard)
        except Exception as e:                                   # noqa: BLE001  (timing is reported, never a stop)
            out[f"{name}_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    if all(isinstance(out.get(k), float) for k in calls):
        out["a_layer"] = round(sum(out[k] for k in calls), 4)
        out["a_slab"] = round(out["a_layer"] * SLAB_GDN_LAYERS, 2)
    return out


# ------------------------------------------------------------------------------------- the 32-row chunk form's g (--gdn-chunk32)

def chain_g(ttnn, projected, weights):
    """The chain's log decay on a tapped 32-row projection, op for op (demo gdn.py:2721-2733 without the row mask: softplus_gate's
    add and ttnn.softplus(beta = 1, threshold = 20), gdn.py:234-241, then ttnn.multiply(neg_exp_A, softplus)), fp32 [1, 1, 32, 12]
    in DRAM. The intermediates are freed."""
    from slab import gdn_stats as G
    rows = int(projected.shape[-2])
    dram = ttnn.DRAM_MEMORY_CONFIG
    a = ttnn.slice(projected, (0, 0, 0, G.A_COLUMN), (1, 1, rows, G.A_COLUMN + G.HEADS), memory_config=dram)
    a32 = ttnn.typecast(a, ttnn.float32, memory_config=dram)
    shifted = ttnn.add(a32, weights.dt_bias, memory_config=dram)
    sp = ttnn.softplus(shifted, beta=1.0, threshold=20.0, memory_config=dram)
    g = ttnn.multiply(weights.neg_exp_A, sp, memory_config=dram)
    for t in (a, a32, shifted, sp):
        ttnn.deallocate(t)
    return g


def warm_chunk32(ttnn, gdn, key, entry: dict, log) -> dict:
    """gdn_tap.WARM32, once per (layer, "chunk32"): the chain's g ops once on its first tapped projection (built before the captures)."""
    out: dict = {}
    try:
        with S.bounded(f"the chain's g ops' warm run ({key[0]}:chunk32)", S.STEP_BUDGET_S, log):
            ttnn.deallocate(chain_g(ttnn, entry["projected"], gdn.weights))
            ttnn.synchronize_device(gdn.mesh_device)
    except Exception as e:                                       # noqa: BLE001
        out["error"] = describe_error(e)
        log(f"gdn chunk32 warm {key[0]}: {type(e).__name__}: {e}")
    return out


def check_chunk32(ttnn, mesh, entry: dict, log, guard, what: str) -> dict:
    """The 32-row chunk's log decay as the verify-rows wrap's gdn_pre_rows wrote it (g_c, head-major) against the chain's ops on the same
    projection, bit for bit on all 32 rows (the wrap computes every row; the commit masks later). With the fused kernels' softplus switch
    (QWEN38_GDN_TREE_SOFTPLUS=1, tt/patches/p1-gdn-softplus) they should be equal; without it about 1e-4 relative apart."""
    from slab import gdn_stats as G
    with S.bounded(f"the chain's g on the {what} tap", S.STEP_BUDGET_S, log), guard.allowed():
        g = chain_g(ttnn, entry["projected"], entry["gdn"].weights)
        ttnn.synchronize_device(mesh)
        chain = _chips(ttnn, g, (32, G.HEADS))
        ttnn.deallocate(g)
        wrap = [x.transpose(0, 1).contiguous() for x in _chips(ttnn, entry["g_c"], (G.HEADS, 32))]
    chips = [{"bits": G.bitequal(w, c), "stats": G.stats(w, c)} for w, c in zip(wrap, chain)]
    return {"equal": all(c["bits"]["equal"] for c in chips), "rel_max": max(c["stats"].get("rel", 0.0) for c in chips), "chips": chips}


def gdn_summary(rec: dict) -> dict:
    out = {k: rec.get(k) for k in ("fresh", "rows", "accepted", "not_warmed", "error") if k in rec}
    if "oracle" in rec:
        out["oracle"] = rec["oracle"]
        out["contract"] = rec["contract"]["pass"]
    if "fused" in rec:
        f = rec["fused"]
        out["fused"] = {k: f.get(k) for k in ("bitequal", "equal", "repeat", "ms", "error")}
    if "ours" in rec:
        f = rec["ours"]
        out["ours"] = {k: f.get(k) for k in ("bitequal", "equal", "repeat", "ms", "error")}
    if "g" in rec:
        out["g_equal"], out["g_rel_max"] = rec["g"]["equal"], rec["g"]["rel_max"]
    return out


def run_gdn(ns, ens, log) -> dict:
    """The engine opened in this process with the GDN slab methods wrapped by the tap (tt/slab/gdn_tap.py) for --gdn-layers; the two
    requests, each followed per tapped (layer, form) this request refreshed by the tap's read, the CPU analysis and, with --gdn-fused,
    the demo's fused programs on the same tensors. The tap goes in after the engine's environment check, as in `gr`."""
    served = S.tap_environment("gdn", ns, ens)
    import importlib
    import engine_main as M
    M.pin_cpus(ens)
    M.demo_environment(ens)
    from engine_backend import GenRequest
    import engine_demo
    from engine_demo import DemoBackend
    from slab import gdn_tap as tap_mod
    installed: dict = {}
    check_env = engine_demo.DeviceRuntime._check_env
    warmed: dict = {}
    warmed_ours: dict = {}
    warmed_32: dict = {}
    ours_on = bool(getattr(ns, "gdn_ours", False))
    chunk32_on = bool(getattr(ns, "gdn_chunk32", False))
    late: list = []                                              # a (layer, form) first seen after the engine's start: never warmed
    started = [False]

    def check_env_then_tap(self):
        check_env(self)
        import ttnn as _ttnn_mod
        installed.update(tap_mod.install(importlib.import_module, _ttnn_mod))
        if ns.gdn_fused:
            tap_mod.WARM.append(lambda gdn, key, entry: late.append(key) if started[0]
                                else warmed.__setitem__(key, warm_fused(_ttnn_mod, gdn, key, entry, log)))
        if chunk32_on:
            tap_mod.WARM32.append(lambda gdn, key, entry: late.append(key) if started[0]
                                  else warmed_32.__setitem__(key, warm_chunk32(_ttnn_mod, gdn, key, entry, log)))
        if ours_on:
            tap_mod.WARM.append(lambda gdn, key, entry: late.append(key) if started[0]
                                else warmed_ours.__setitem__(key, warm_ours(_ttnn_mod, gdn, key, entry, log,
                                                                            getattr(ns, "gdn_b_columns", None))))
    engine_demo.DeviceRuntime._check_env = check_env_then_tap
    by_name = {json.loads(l)["name"]: json.loads(l) for l in Path(ns.prompt_ids).read_text().splitlines() if l.strip()}
    prompts = [("p0", by_name[ns.p0_prompt_name]["ids"][: ns.p0_tokens]), ("last", by_name[ns.prompt_name]["ids"])]
    report: dict = {"mode": "gdn", "layers": list(ns.gdn_layers), "rows": ns.rows, "fused": bool(ns.gdn_fused), "ours": ours_on,
                    "engine_args": ns.engine_argv, "tap_engine": served, "prompts": {name: {"tokens": len(ids)} for name, ids in prompts}}

    class Hk:
        def on_progress(self, done, total):
            pass

        def on_token(self, t):
            pass

        def should_stop(self):
            return None
    backend = DemoBackend(ens)
    guard = None
    t_open = time.monotonic()
    try:
        with S.bounded("the engine start (load, warm passes, slab captures)", S.START_BUDGET_S, log):
            report["info"] = backend.start(log)
        report["start_s"] = round(time.monotonic() - t_open, 1)
        report["installed"] = installed.get("installed", [])
        started[0] = True
        report["late_first_calls"] = [f"{k[0]}:{k[1]}" for k in tap_mod.LATE]
        report["l1"] = {f"{k[0]}:{k[1]}": v.get("l1") for k, v in sorted(tap_mod.TAP.items())}
        if ns.gdn_fused:
            report["warmed"] = {f"{k[0]}:{k[1]}": v for k, v in sorted(warmed.items())}
            try:
                report["cb_regions"] = cb_regions()
            except Exception as e:                               # noqa: BLE001
                report["cb_regions"] = {"error": f"{type(e).__name__}: {e}"}
        if ours_on:
            from slab import gdn as GD
            report["warmed_ours"] = {f"{k[0]}:{k[1]}": {x: y for x, y in v.items() if x != "constants"} for k, v in sorted(warmed_ours.items())}
            report["cb_regions_ours"] = {"pre_a": GD.cb_region("A"), "pre_b": GD.cb_region("B"), "post_norm": GD.cb_region("post")}
        import ttnn
        chain = backend.session.chain
        guard = S.MissGuard(chain.mesh, getattr(chain, "misses_forbidden", False))
        guard.restore()
        report["miss_guard"] = {"engine_forbids": guard.engine_forbids}
        weights: dict = {}
        for name, ids in prompts:
            with S.bounded(f"zeroing the GDN tap's stamps before the {name} request", S.STEP_BUDGET_S, log), guard.allowed():
                tap_mod.reset_stamps(ttnn)
                ttnn.synchronize_device(chain.mesh)
            with S.bounded(f"the {name} request ({len(ids)} tokens)", S.STEP_BUDGET_S, log):
                res = backend.generate(GenRequest(max_new=1, ids=list(ids), sampling=None, keys={}), Hk())
            report["prompts"][name]["finish"] = res.finish
            report[name] = {}
            for key in sorted(tap_mod.TAP):
                entry = tap_mod.TAP[key]
                tag = f"{key[0]}:{key[1]}"
                if key[1] == "chunk32":
                    if not all(n in entry for n in ("projected", "g_c")):
                        report[name][tag] = {"missing": True}
                        continue
                    with S.bounded(f"reading the {name} GDN tap of {tag}", S.STEP_BUDGET_S, log), guard.allowed():
                        stamp = stamp_of(ttnn, entry)
                    if stamp != 1.0:
                        report[name][tag] = {"fresh": False, "stamp": stamp}
                        continue
                    w32 = warmed_32.get(key)
                    if w32 is None or "error" in w32:
                        report[name][tag] = {"fresh": True, "chunk32": True, "not_warmed": True if w32 is None else w32["error"]}
                        continue
                    try:
                        report[name][tag] = {"fresh": True, "chunk32": True, "g": check_chunk32(ttnn, chain.mesh, entry, log, guard, f"{name} {tag}")}
                    except Exception as e:                       # noqa: BLE001
                        report[name][tag] = {"fresh": True, "chunk32": True, "error": describe_error(e)}
                    log(json.dumps({name: {tag: {k: v for k, v in report[name][tag].items() if k != "g"} | (
                        {"g_equal": report[name][tag]["g"]["equal"], "g_rel_max": report[name][tag]["g"]["rel_max"]} if "g" in report[name][tag] else {})}}))
                    continue
                if not all(n in entry for n in tap_mod.FORWARD_NAMES + tap_mod.COMMIT_NAMES):
                    report[name][tag] = {"missing": sorted(set(tap_mod.FORWARD_NAMES + tap_mod.COMMIT_NAMES) - set(entry))}
                    continue
                with S.bounded(f"reading the {name} GDN tap of {tag}", S.STEP_BUDGET_S, log), guard.allowed():
                    stamp = stamp_of(ttnn, entry)
                    if stamp != 1.0:
                        report[name][tag] = {"fresh": False, "stamp": stamp}
                        continue
                    dev = read_gdn_tap(ttnn, entry)
                    if key[0] not in weights:
                        weights[key[0]] = read_gdn_weights(ttnn, entry["gdn"])
                t0 = time.monotonic()
                rec = analyze_gdn(dev, weights[key[0]])
                rec["fresh"] = True
                rec["analysis_s"] = round(time.monotonic() - t0, 1)
                rec["calls"] = {"forwards": entry.get("forwards"), "commits": entry.get("commits")}
                if ns.gdn_fused:
                    f = warmed.get(key)
                    if f is None or "error" in f:                # never built before the captures (or failed there): not run
                        rec["not_warmed"] = True if f is None else f["error"]
                    else:
                        try:
                            rec["fused"] = check_fused(ttnn, chain.mesh, entry, f, dev, rec["accepted"], ns, log, guard,
                                                       f"{name} {tag}")
                        except Exception as e:                   # noqa: BLE001  (an exception, not a hang: reported per case)
                            rec["fused"] = {"error": f"{type(e).__name__}: {str(e)[:400]}"}
                if ours_on:
                    f = warmed_ours.get(key)
                    if f is None or "error" in f:
                        rec["ours_not_warmed"] = True if f is None else f["error"]
                    else:
                        try:
                            rec["ours"] = check_ours(ttnn, chain.mesh, entry, f, dev, rec["accepted"], ns, log, guard, f"{name} {tag}")
                        except Exception as e:                   # noqa: BLE001
                            rec["ours"] = {"error": f"{type(e).__name__}: {str(e)[:400]}"}
                report[name][tag] = rec
                del dev
                log(json.dumps({name: {tag: gdn_summary(rec)}}))
        report["tap"] = {f"{k[0]}:{k[1]}": {"forwards": v.get("forwards"), "commits": v.get("commits")} for k, v in tap_mod.TAP.items()}
        if late:
            report["late"] = sorted(f"{k[0]}:{k[1]}" for k in late)
        recs = [r for n, _ in prompts for r in report[n].values() if r.get("fresh") and not r.get("chunk32")]
        if chunk32_on:
            c32 = {f"{n} {t}": r for n, _ in prompts for t, r in report[n].items() if r.get("chunk32")}
            ok = bool(c32) and all("g" in r for r in c32.values())
            report["verdict_chunk32_g"] = {"pass": ok and all(r["g"]["equal"] for r in c32.values()), "complete": ok,
                                           "gdn_softplus": (report.get("info") or {}).get("gdn_softplus"),
                                           "cases": {k: (r.get("g") or {}).get("equal") for k, r in c32.items()},
                                           "rel_max": max(((r.get("g") or {}).get("rel_max") or 0.0) for r in c32.values()) if c32 else None}
        seen_full = {int(t.split(":")[0]) for n, _ in prompts for t, r in report[n].items() if r.get("fresh") and t.endswith(":full")}
        report["verdict_contract"] = {"pass": (bool(recs) and all(r["contract"]["pass"] for r in recs)
                                               and seen_full == set(ns.gdn_layers)
                                               and (report.get("info") or {}).get("replay") in ("pass", None)),
                                      "analyzed": [f"{n} {t}" for n, _ in prompts for t, r in report[n].items() if r.get("fresh")],
                                      "full_form_layers": sorted(seen_full)}
        if ns.gdn_fused:
            fused = [r["fused"] for r in recs if "fused" in r]
            complete = bool(fused) and len(fused) == len(recs) and all("error" not in x for x in fused)
            report["verdict_fused_bitequal"] = {"pass": complete and all(x["bitequal"]["pass"] for x in fused),
                                                "complete": complete,
                                                "cases": {f"{n} {t}": (r.get("fused") or {}).get("bitequal", {}).get("pass")
                                                          for n, _ in prompts for t, r in report[n].items() if r.get("fresh")}}
            report["verdict_repeat"] = {"pass": complete and all(x["repeat"] for x in fused)}
            slabs = [x["ms"].get("a_slab") for x in fused if isinstance((x.get("ms") or {}).get("a_slab"), float)]
            report["fused_ms_a_slab"] = {"min": min(slabs) if slabs else None, "max": max(slabs) if slabs else None}
        if ours_on:
            ours = [r["ours"] for r in recs if "ours" in r]
            complete = bool(ours) and len(ours) == len(recs) and all("error" not in x for x in ours)
            report["verdict_ours_bitequal"] = {"pass": complete and all(x["bitequal"]["pass"] for x in ours), "complete": complete,
                                               "forms": sorted({t.split(":")[1] for n, _ in prompts for t, r in report[n].items()
                                                                if "ours" in r and "error" not in r["ours"]}),
                                               "cases": {f"{n} {t}": (r.get("ours") or {}).get("bitequal", {}).get("pass")
                                                         for n, _ in prompts for t, r in report[n].items() if r.get("fresh")}}
            slabs = [x["ms"].get("a_slab") for x in ours if isinstance((x.get("ms") or {}).get("a_slab"), float)]
            report["ours_ms_a_slab"] = {"min": min(slabs) if slabs else None, "max": max(slabs) if slabs else None}
        report["summary"] = {n: {t: gdn_summary(r) for t, r in report[n].items()} for n, _ in prompts}
    finally:
        engine_demo.DeviceRuntime._check_env = check_env
        if guard is not None:
            guard.restore()
        try:
            for bufs in (*FUSED.values(), *OURS.values()):
                for t in bufs.values():
                    ttnn_dealloc(t)
            FUSED.clear()
            OURS.clear()
            for f in (*warmed.values(), *warmed_ours.values()):
                for t in f.get("constants", ()):
                    ttnn_dealloc(t)
            tap_mod.release()                                    # no slab trace replays after this
        except Exception as e:                                   # noqa: BLE001
            report["release_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        tap_mod.uninstall()
        report["close_errors"] = backend.close()
    return report


def ttnn_dealloc(t) -> None:
    import ttnn
    if t is not None:
        ttnn.deallocate(t)
