#!/usr/bin/env python3
"""Device checks of the slab MoE (P1 RP1, docs/tt/prefill-rp1-slab-moe.md §7; tt/slab/moe.py and tt/slab/kernels/).

    slab_check.py synthetic --out OUT.json [--experts 16] [--rows 2048] [--hot 600] [--reps 10] [-- ENGINE OPTIONS]
    slab_check.py moe       --out OUT.json [--layer 24] [--prompt-name code-review-4000-r0] [--reps 10] [--no-oracle] [-- ENGINE OPTIONS]

Run with the demo's python, on cores 1-7 and 9-15, with nothing else on the chips (one device process at a time), under
tt/tools/thermal_log.py. ENGINE OPTIONS are the serving run-config's args: the mesh (and for `moe` the whole engine) opens as the engine
opens it. Hang safety: the first run goes phase by phase, each synchronized under a host watchdog (STEP_BUDGET_S, JIT compiles included),
and so does every timing trace; a step past its budget is named in the log and the process exits with HANG_EXIT (4), before the
script's KILL timeout. The kernels themselves have no bounded waits (the circular-buffer waits of tt-metal's kernel API block).

**synthetic** (no model weights; a minute): the mesh as the engine opens it (the demo's open_partition_b_mesh, as tt/tools/prefill_probe.py),
random experts for `--experts` local experts per chip packed by the demo's own packer (bf4.py ring_shard_maps; moe_compute_utils
prepare_w0_w1/w2_tensor_for_moe_compute) and placed with the demo's memory config (ttnn.experimental.get_weight_mem_configs,
moe_compute_nanobind.cpp:392-405; ShardTensor2dMesh dims (None, 2), bf4.py:1378-1386), a random 2048-row routing over them with one hot
expert of `--hot` rows (row blocks in both phases). The expected values are tt/slab/moe_work.mirror on the device's own BF4 values (read
back): per chip the a scratch, the contributions and the partial, and the partial against the float32 oracle. Isolates the kernels from the
model; timing here is informative only.

**moe** (the RP1 check): the engine opened in this process with the demo hook patch (tt/patches/p1-slab-moe/) set to the tap
(QWEN38_SLAB_MOE=slab.moe_tap:routed_partial, SLAB_TAP_LAYER=L), one request of the prompt (1 token), so the tap holds the last 2048-row slab's
layer-L x, routing and the demo's own partial; the layer's packed experts are the demo's tensors in place (checked against the BF4 owner,
tt/engine/engine_resident.py routed_pairs). Then, eagerly on the idle engine:
- the slab MoE on those inputs against the demo's partial, per chip: PCC (>= 0.9999) and relative error (<= 1e-2), the RP1 exit;
- unless --no-oracle: the float32 oracle and the kernel mirror on the device's own BF4 values, against both (where an error comes from);
- time per layer, traced (`reps` calls in one trace, the second blocking replay timed): the demo's stream (`_routed_partial_stream`: one
  moe_compute call and the slab's weighted reduce at the serving config) and ours
  (untilize + A + B + C; each phase alone too), against <= 1.3 ms;
- then the same for each `--also-mt-a` (phase A's x row block; 4 needs about 1.32 MB of circular buffers, the margin at KCB 40).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "engine"))
sys.path.insert(0, str(ROOT / "tt" / "tools"))
sys.path.insert(0, str(ROOT / "tt"))

PKG = "models.demos.blackhole.qwen38_flash_next"
HIDDEN, INTER, TOP_K, PER_CHIP, CHIPS = 2560, 640, 10, 128, 4
EXIT_PCC, EXIT_REL, EXIT_MS = 0.9999, 1e-2, 1.3
HANG_EXIT = 4                       # the watchdog's exit code: a device step did not finish in its budget (reset the chips)
STEP_BUDGET_S = 300                 # a first run (JIT compiles included) or one timing trace


@contextlib.contextmanager
def bounded(what: str, seconds: float, log):
    """A host-side bound on a device step: if it has not returned after `seconds` (a kernel that never finishes leaves
    synchronize_device waiting forever), log which step it was and leave the process with HANG_EXIT, well before the script's KILL."""
    def fire():
        log(f"HANG: {what} did not finish in {seconds:.0f} s; exiting {HANG_EXIT} (reset the chips: tt-smi -r)")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(HANG_EXIT)
    timer = threading.Timer(seconds, fire)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()


def first_run(ttnn, mesh, moe, x, w01, w2, log) -> dict:
    """The first run phase by phase, each synchronized and bounded, so a hang names its phase; seconds per phase (JIT compiles
    included)."""
    out = {}
    for phase in ("X", "A", "B", "C"):
        t0 = time.perf_counter()
        with bounded(f"phase {phase} of the first run", STEP_BUDGET_S, log):
            moe.run(x, w01, w2, phases=phase)
            ttnn.synchronize_device(mesh)
        out[phase] = round(time.perf_counter() - t0, 2)
        log(f"first run, phase {phase}: {out[phase]} s")
    return out


def stats(got, want) -> dict:
    import torch
    g, w = got.double().flatten(), want.double().flatten()
    finite = bool(torch.isfinite(g).all())
    if not finite:
        return {"finite": False}
    gc, wc = g - g.mean(), w - w.mean()
    pcc = float((gc @ wc) / (gc.norm() * wc.norm() + 1e-300))
    return {"finite": True, "pcc": round(pcc, 7), "rel": float(f"{float((g - w).norm() / (w.norm() + 1e-300)):.4g}"),
            "max_abs": float(f"{float((g - w).abs().max()):.4g}"), "ref_rms": float(f"{float(w.pow(2).mean().sqrt()):.4g}")}


def per_chip(ttnn, t) -> list:
    return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]


def one_chip(ttnn, t, chip: int, dtype=None):
    import torch
    return ttnn.to_torch(ttnn.get_device_tensors(t)[chip]).to(dtype or torch.float32)


def time_trace(ttnn, mesh, call, reps: int, keep: list, log=print, what: str = "a timing trace") -> float:
    """ms per call: one eager call, then `reps` calls captured in one trace, replayed blocking twice (the second timed). Tensors the calls
    allocate go to `keep` (alive until the trace is released). Bounded by the hang watchdog."""
    with bounded(what, STEP_BUDGET_S, log):
        return _time_trace(ttnn, mesh, call, reps, keep)


def _time_trace(ttnn, mesh, call, reps: int, keep: list) -> float:
    keep.append(call())
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(reps):
        keep.append(call())
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    ms = (time.perf_counter() - t0) * 1e3 / reps
    ttnn.release_trace(mesh, trace)
    return round(ms, 4)


def time_ours(ttnn, mesh, moe, x, w01, w2, reps: int, log=print) -> dict:
    out = {}
    for phases in ("XABC", "X", "A", "B", "C"):
        keep: list = []

        def call(phases=phases):
            moe.run(x, w01, w2, phases=phases)
            return moe.x_rm
        out["total" if phases == "XABC" else phases] = time_trace(ttnn, mesh, call, reps, keep, log, f"the timing trace of {phases}")
        del keep
    return out


def chip_report(ttnn, moe, chip: int, experts: dict | None, x, partial_dev, demo=None) -> dict:
    """One chip's comparisons. experts: local expert -> (gate_up, down) on the device's BF4 values, for the mirror and the oracle."""
    import torch
    from slab import moe_plan as P
    from slab import moe_work as W
    plan = moe.plans[chip]
    rep: dict = {"plan": W.summary(plan, len(moe.cores), moe.rates)}
    got = partial_dev.reshape(moe.rows, HIDDEN)
    if demo is not None:
        rep["vs_demo"] = stats(got, demo.reshape(moe.rows, HIDDEN))
    if experts is not None:
        mirror = W.mirror(plan, x, experts)
        rows = plan.tiles * 32
        real = mirror["real"]
        a_dev = one_chip(ttnn, moe.a, chip).reshape(-1, INTER)[:rows]
        c_dev = one_chip(ttnn, moe.contrib, chip).reshape(-1, HIDDEN)[:rows]
        rep["a_vs_mirror"] = stats(a_dev, mirror["a"])
        rep["contrib_vs_mirror"] = stats(c_dev[real], mirror["contrib"][real])
        rep["partial_vs_mirror"] = stats(got, mirror["partial"])
        oracle = P.oracle_partial(x.float(), torch.as_tensor(moe.indices), torch.as_tensor(moe.scores).float(),
                                  {e: experts[e] for e in experts}, chip)
        rep["partial_vs_oracle"] = stats(got, oracle)
        rep["mirror_vs_oracle"] = stats(mirror["partial"], oracle)
        if demo is not None:
            rep["demo_vs_oracle"] = stats(demo.reshape(moe.rows, HIDDEN), oracle)
    return rep


def device_experts(ttnn, w01, w2, chip: int, used) -> dict:
    """Local expert -> (gate_up [1280, 2560], down [2560, 640]) float32 from the chip's packed tensors as stored (bfloat4_b values)."""
    import torch
    from slab import bf4_layout as L
    t01 = L.as_tiles(one_chip(ttnn, w01, chip, torch.bfloat16))          # bfloat4_b values are exact in bf16
    t2 = L.as_tiles(one_chip(ttnn, w2, chip, torch.bfloat16))
    out = {e: L.unpack_expert(t01, t2, e) for e in used}
    del t01, t2
    return out


def used_experts(moe, chip: int) -> list[int]:
    return [r.expert for r in moe.plans[chip].experts if r.tokens]


def verdict(chips: list[dict], key: str, pcc: float = EXIT_PCC, rel: float = EXIT_REL) -> dict:
    vals = [c[key] for c in chips if key in c]
    if not vals or not all(v.get("finite") for v in vals):
        return {"pass": False, "why": f"{key}: missing or not finite"}
    worst_pcc, worst_rel = min(v["pcc"] for v in vals), max(v["rel"] for v in vals)
    return {"pass": worst_pcc >= pcc and worst_rel <= rel, "worst_pcc": worst_pcc, "worst_rel": worst_rel, "pcc_min": pcc, "rel_max": rel}


# ---- synthetic --------------------------------------------------------------------------------------------------------------------------
def synthetic_case(rows: int, E: int, hot: int, seed: int):
    """x [rows, 2560] bf16, indices [rows, 10] over the 4 E experts e with e % 128 < E (each token 10 distinct ones; expert 1 of chip 0
    hot: `hot` rows), scores [rows, 10] bf16 summing to about 1, and per chip E random experts (gate_up, down) in float32."""
    import torch
    g = torch.Generator().manual_seed(seed)
    pool = [c * PER_CHIP + e for c in range(CHIPS) for e in range(E)]
    ind = torch.zeros(rows, TOP_K, dtype=torch.long)
    hot_rows = set(torch.randperm(rows, generator=g)[:hot].tolist())
    for t in range(rows):
        picks = [1] if t in hot_rows else []
        for e in torch.randperm(len(pool), generator=g).tolist():
            if len(picks) == TOP_K:
                break
            if pool[e] not in picks:
                picks.append(pool[e])
        ind[t] = torch.tensor(picks)
    sc = torch.rand(rows, TOP_K, generator=g) + 0.05
    sc = (sc / sc.sum(-1, keepdim=True)).bfloat16()
    x = (torch.randn(rows, HIDDEN, generator=g)).bfloat16()
    experts = [{e: (torch.randn(2 * INTER, HIDDEN, generator=g) * 0.03, torch.randn(HIDDEN, INTER, generator=g) * 0.05) for e in range(E)}
               for _ in range(CHIPS)]
    return x, ind, sc, experts


def upload_experts(ttnn, mesh, experts: list[dict], E: int):
    """The demo's packing and placement of E local experts per chip (bf4.py:1378-1386 with experts_per_device E)."""
    import torch
    bf4 = importlib.import_module(f"{PKG}.ttnn.bf4")
    w01_map, w2_map = bf4.ring_shard_maps(HIDDEN, INTER, 8)
    p01, p2 = [], []
    for chip in experts:
        gate = torch.stack([chip[e][0][:INTER].T for e in range(E)])[None]
        up = torch.stack([chip[e][0][INTER:].T for e in range(E)])[None]
        down = torch.stack([chip[e][1].T for e in range(E)])[None]
        p01.append(bf4.prepare_w0_w1_tensor_for_moe_compute(gate, up, 1, E, HIDDEN, INTER, w01_map))
        p2.append(bf4.prepare_w2_tensor_for_moe_compute(down, 1, E, INTER, HIDDEN, w2_map, w01_map))
    mc = ttnn.experimental.get_weight_mem_configs(mesh, num_layers=1, experts_per_device=E, hidden_size=HIDDEN, intermediate_size=INTER,
                                                  has_bias=False)
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=(1, CHIPS), dims=(None, 2))
    w01 = ttnn.from_torch(torch.cat(p01, dim=2), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc.w0_w1,
                          mesh_mapper=mapper)
    w2 = ttnn.from_torch(torch.cat(p2, dim=2), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc.w2,
                         mesh_mapper=mapper)
    ttnn.synchronize_device(mesh)
    return w01, w2


def run_synthetic(ns, ens, log) -> dict:
    import paths
    import prefill_probe
    if str(paths.TT_METAL) not in sys.path:
        sys.path.insert(0, str(paths.TT_METAL))
    from slab.moe import SlabMoe
    ttnn, mesh = prefill_probe.open_mesh(ens, log)
    report: dict = {"mode": "synthetic", "rows": ns.rows, "experts_per_chip": ns.experts, "hot_rows": ns.hot}
    try:
        bf4 = importlib.import_module(f"{PKG}.ttnn.bf4")
        ring = bf4.qualify_live_bf4_ring(mesh)
        grid = mesh.compute_with_storage_grid_size()
        report.update(ring_order=list(ring), grid=[grid.x, grid.y])
        x, ind, sc, experts = synthetic_case(ns.rows, ns.experts, ns.hot, ns.seed)
        w01, w2 = upload_experts(ttnn, mesh, experts, ns.experts)
        log("experts uploaded")
        xt = ttnn.from_torch(x.reshape(1, 1, ns.rows, HIDDEN), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        moe = SlabMoe(mesh, ns.rows, ring, fidelity=ns.fidelity, mt_a=ns.mt_a, cores=ns.cores)
        report["cb_bytes"] = dataclasses.asdict(moe.cb)
        moe.plan(ind, sc.float())
        moe.upload()
        report["first_run_s"] = first_run(ttnn, mesh, moe, xt, w01, w2, log)
        dev = per_chip(ttnn, moe.partial)
        report["chips"] = []
        for c in range(CHIPS):
            exp = device_experts(ttnn, w01, w2, c, used_experts(moe, c))
            report["chips"].append(chip_report(ttnn, moe, c, exp, x, dev[c]))
            log(json.dumps({k: v for k, v in report["chips"][-1].items() if k != "plan"}))
        # the gate for going on to the engine run: the kernels compute what their mirror does (a broken kernel is far off; the device's
        # LoFi products against the mirror's exact ones are the rest), and the RP1 thresholds as information
        report["verdict_kernels"] = verdict(report["chips"], "partial_vs_mirror", pcc=0.999, rel=0.05)
        report["verdict_vs_mirror"] = verdict(report["chips"], "partial_vs_mirror")
        report["verdict_vs_oracle"] = verdict(report["chips"], "partial_vs_oracle")
        report["ms"] = time_ours(ttnn, mesh, moe, xt, w01, w2, ns.reps, log)
        log(json.dumps(report["ms"]))
        moe.close()
    finally:
        report["close_errors"] = prefill_probe.close_mesh(ttnn, mesh)
    return report


# ---- the real layer through the engine ------------------------------------------------------------------------------------------------
def run_moe(ns, ens, log) -> dict:
    import torch
    os.environ["QWEN38_SLAB_MOE"] = "slab.moe_tap:routed_partial"
    os.environ["SLAB_TAP_LAYER"] = str(ns.layer)
    os.environ["SLAB_TAP_ROWS"] = str(ns.rows)
    import engine_main as M
    M.pin_cpus(ens)
    M.demo_environment(ens)
    from engine_backend import GenRequest
    from engine_demo import DemoBackend
    by_name = {json.loads(l)["name"]: json.loads(l) for l in Path(ns.prompt_ids).read_text().splitlines() if l.strip()}
    ids = by_name[ns.prompt_name]["ids"]
    report: dict = {"mode": "moe", "layer": ns.layer, "prompt": ns.prompt_name, "prompt_tokens": len(ids), "rows": ns.rows,
                    "engine_args": ns.engine_argv}
    backend = DemoBackend(ens)
    t_open = time.monotonic()
    try:
        report["info"] = backend.start(log)
        report["start_s"] = round(time.monotonic() - t_open, 1)

        class Hk:
            def on_progress(self, done, total):
                pass

            def on_token(self, t):
                pass

            def should_stop(self):
                return None
        res = backend.generate(GenRequest(max_new=1, ids=list(ids), sampling=None, keys={}), Hk())
        report["request"] = {"finish": res.finish}
        import ttnn
        from slab import moe_tap
        from slab.moe import SlabMoe, routing_to_host
        tap = moe_tap.TAP
        report["tap"] = {"calls": tap.get("calls", 0), "instances": tap.get("instances", 0), "layer": tap.get("layer")}
        if "x" not in tap:
            report["error"] = ("the tap never ran: the demo hook patch (tt/patches/p1-slab-moe) is not applied on the demo branch, or the "
                               f"prompt had no {ns.rows}-row slab")
            return report
        chain = backend.session.chain
        mesh = chain.mesh
        import engine_resident
        pair = engine_resident.routed_pairs(chain.construction.builder.expert_streamer, [ns.layer])[0]
        report["tap"]["layer_matches_bf4_owner"] = (pair[1].buffer_address() == tap["w01"].buffer_address()
                                                    and pair[2].buffer_address() == tap["w2"].buffer_address())
        bf4 = importlib.import_module(f"{PKG}.ttnn.bf4")
        demo_moe = importlib.import_module(f"{PKG}.ttnn.moe")
        ring = bf4.qualify_live_bf4_ring(mesh)
        grid = mesh.compute_with_storage_grid_size()
        report.update(ring_order=list(ring), grid=[grid.x, grid.y])
        ind, sc = routing_to_host(tap["scores"], tap["indices"])
        x = one_chip(ttnn, tap["x"], 0).reshape(ns.rows, HIDDEN)
        demo = per_chip(ttnn, tap["demo"])
        # the demo's stream again on the tapped inputs: the same partial (the tap's inputs are the slab's)
        routing = demo_moe.Qwen38TTNNRouting(tap["scores"], tap["indices"], None)
        with bounded("the demo's stream on the tapped inputs", STEP_BUDGET_S, log):
            again = tap["moe"]._routed_partial_stream(tap["x"], routing, tap["w01"], tap["w2"])
            ttnn.synchronize_device(mesh)
        report["demo_repeat_equal"] = all(torch.equal(a, b) for a, b in zip(per_chip(ttnn, again), demo))
        ttnn.deallocate(again)
        moe = SlabMoe(mesh, ns.rows, ring, fidelity=ns.fidelity, mt_a=ns.mt_a, cores=ns.cores)
        report["cb_bytes"] = dataclasses.asdict(moe.cb)
        moe.plan(ind, sc)
        moe.upload()
        report["first_run_s"] = first_run(ttnn, mesh, moe, tap["x"], tap["w01"], tap["w2"], log)
        dev = per_chip(ttnn, moe.partial)
        report["chips"] = []
        for c in range(CHIPS):
            exp = None if ns.no_oracle else device_experts(ttnn, tap["w01"], tap["w2"], c, used_experts(moe, c))
            report["chips"].append(chip_report(ttnn, moe, c, exp, x, dev[c], demo=demo[c]))
            log(json.dumps({k: v for k, v in report["chips"][-1].items() if k != "plan"}))
            del exp
        report["verdict_vs_demo"] = verdict(report["chips"], "vs_demo")
        report["ms"] = {"ours": time_ours(ttnn, mesh, moe, tap["x"], tap["w01"], tap["w2"], ns.reps, log)}
        keep: list = []
        report["ms"]["demo"] = time_trace(
            ttnn, mesh, lambda: tap["moe"]._routed_partial_stream(tap["x"], routing, tap["w01"], tap["w2"]),
            ns.reps, keep, log, "the demo stream's timing trace")
        for t in keep:
            ttnn.deallocate(t)
        report["verdict_ms"] = {"pass": report["ms"]["ours"]["total"] <= EXIT_MS, "ms": report["ms"]["ours"]["total"], "limit": EXIT_MS}
        log(json.dumps(report["ms"]))
        moe.close()
        # other x row-block sizes of phase A (fewer weight re-reads for hot experts, more L1): agreement with the demo and time
        for mt in [int(v) for v in ns.also_mt_a.split(",") if v]:
            other = SlabMoe(mesh, ns.rows, ring, fidelity=ns.fidelity, mt_a=mt, cores=ns.cores)
            row: dict = {"cb_bytes": dataclasses.asdict(other.cb)}
            try:
                other.plan(ind, sc)
                other.upload()
                row["first_run_s"] = first_run(ttnn, mesh, other, tap["x"], tap["w01"], tap["w2"], log)
                got = per_chip(ttnn, other.partial)
                row["vs_demo"] = [stats(g.reshape(ns.rows, HIDDEN), d.reshape(ns.rows, HIDDEN)) for g, d in zip(got, demo)]
                row["ms"] = time_ours(ttnn, mesh, other, tap["x"], tap["w01"], tap["w2"], ns.reps, log)
            except Exception as e:                                   # noqa: BLE001  (e.g. the circular buffers do not fit: reported)
                row["error"] = f"{type(e).__name__}: {str(e)[:400]}"
            other.close()
            report.setdefault("also_mt_a", {})[str(mt)] = row
            log(json.dumps({"mt_a": mt, **{k: v for k, v in row.items() if k != "vs_demo"}}))
    finally:
        report["close_errors"] = backend.close()
    return report


def main(argv: list[str]) -> int:
    own, engine_argv = (argv[: argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("synthetic", "moe"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--fidelity", default="LoFi", choices=("LoFi", "HiFi2", "HiFi3", "HiFi4"))
    ap.add_argument("--mt-a", type=int, default=3, help="row tiles of x a gate/up unit holds in L1 (3: about 1.15 MB of circular buffers)")
    ap.add_argument("--cores", type=int, default=None, help="cores used (default the whole compute grid)")
    ap.add_argument("--experts", type=int, default=16, help="synthetic: local experts per chip")
    ap.add_argument("--hot", type=int, default=600, help="synthetic: rows of the hot expert")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--layer", type=int, default=24, help="moe: the backbone layer tapped")
    ap.add_argument("--prompt-ids", default=str(Path(os.environ.get("STRATA_DATA", ROOT.parent / "strata-data")) / "ref" / "speed-prompts-code-review.jsonl"))
    ap.add_argument("--prompt-name", default="code-review-4000-r0")
    ap.add_argument("--no-oracle", action="store_true", help="moe: skip the float32 oracle and mirror (reads back the layer's experts)")
    ap.add_argument("--also-mt-a", default="4", help="moe: other --mt-a values to check against the demo and time after the main check")
    ns = ap.parse_args(own)
    ns.engine_argv = engine_argv
    import engine_main as M
    import host_profiles as H
    ens = M.build_parser().parse_args(["--serve", *engine_argv])
    ens.hardware_profile = ens.hardware_profile or H.detect().name
    ens.checkpoint = ens.checkpoint or str(M.paths.CHECKPOINT)

    def log(m: str) -> None:
        print(m, flush=True)
    if ns.mode == "synthetic":
        M.pin_cpus(ens)
        M.demo_environment(ens)
        report = run_synthetic(ns, ens, log)
    else:
        report = run_moe(ns, ens, log)
    Path(ns.out).write_text(json.dumps(report, indent=1, default=str) + "\n")
    summary = {k: report.get(k) for k in ("verdict_kernels", "verdict_vs_mirror", "verdict_vs_oracle", "verdict_vs_demo", "verdict_ms", "ms",
                                          "tap", "error", "close_errors") if k in report}
    print(json.dumps(summary, indent=1, default=str), flush=True)
    ok = not report.get("error") and not report.get("close_errors")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
