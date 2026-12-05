"""slab_check.py cs-g2: gate G2 of the MoE balance (docs/tt/moe-balance-plan.md §6.2; docs/tt/prefill-rp1-slab-moe.md §20.6), the slab
MoE on the column-split expert layout against today's on the same routing, weights and run. No engine: the mesh as the engine opens it
(the demo's open, as `synthetic`), one layer.

Weights: `synthetic_case`'s 16 random experts per chip (64 in all), in the demo's packing for today's path and copied into all 128 local
slots of each chip (local e holds that chip's expert e mod 16); the column-split tensors are those packed tiles regrouped by decode2's
map (tt/slab/bf4_layout.py cs_tensors) into the demo's own two tensors per chip, shapes and memory configs, global expert g holding chip
g // 128's expert (g mod 128) mod 16. The oracle and the mirrors read the experts' BF4 values
back from the packed tensors (bfloat4_b converts each tile alone, so both layouts hold the same values).

Steps (each first run phase by phase under the watchdog; every timing trace bounded; misses allowed except in the timed traces):
1. correctness on the synthetic routing: per chip the column-split partial against its mirror (the device's arithmetic: verdict_model;
   exact: verdict_kernels), the four chips' sum against the float32 oracle and against today's path's sum (verdict_vs_oracle). The
   timing runs only if they pass.
2. G2 on RP0 D4's routing windows (§20.3: queue140's slab, the median and the worst by column-split bytes): today's path (D on the
   device, X, A, B, C at the serving defaults) and the column-split path (X', A', B', C on host lists: x from L1, valid-row writes), each
   timed per phase; their sums against the oracle on sampled tokens; a repeat bit-equal. verdict_g2: column-split + D' <= 1.10 x today,
   D' counted as today's D. Per window also both paths' bytes per chip and phase (next to §20.3's median of 561 MB), the GB/s each
   phase achieved, and §20.3's estimate made with this run's rates against the measured time.
3. variants on the first window (each real one bit-equal to the column-split default) and the probes of A' and B' (timing only).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import slab_check as S

G2_LIMIT = 1.10                       # docs/tt/moe-balance-plan.md §6.2: within +10% of today's slab MoE
WINDOWS = (("p0-l24", 0, 24), ("p0-l10", 0, 10), ("p1-l22", 1, 22))     # §20.3: queue140's slab, the median, the worst
VARIANTS = {"x_dram": {"x_src": 0}, "x_dram_w2": {"x_src": 0, "w_slots": 2}, "whole_blocks": {"wr_valid": 0},
            "snake": {"schedule": "snake"}}
PROBES = {"nomath": 1, "noreads": 2, "reads_only": 17}                  # moe_common.hpp probe bits; timing only
ORACLE_TOKENS = 256
LOCAL = 16                            # synthetic experts per chip


def routing_path() -> Path:
    return Path(os.environ.get("STRATA_DATA", S.ROOT.parent / "strata-data")) / "probes/p1/rp0-cpu/routing-code-review-4000.pt"


def upload_both(ttnn, mesh, experts: list[dict], log):
    """Today's packed tensors with 128 local experts per chip (e holds expert e mod 16) and the column-split ones (global g holds chip
    g // 128's expert (g mod 128) mod 16), both in the demo's shapes and memory configs (get_weight_mem_configs,
    ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute/moe_compute_utils.cpp:453-520: HEIGHT_SHARDED over the DRAM banks in ring
    order, :406-447) and placement (bf4.py:1378-1386, as upload_experts)."""
    import importlib
    import torch
    from slab import bf4_layout as L
    bf4 = importlib.import_module(f"{S.PKG}.ttnn.bf4")
    w01_map, w2_map = bf4.ring_shard_maps(S.HIDDEN, S.INTER, 8)
    p01, p2 = [], []
    for chip in experts:
        gate = torch.stack([chip[e][0][:S.INTER].T for e in range(LOCAL)])[None]
        up = torch.stack([chip[e][0][S.INTER:].T for e in range(LOCAL)])[None]
        down = torch.stack([chip[e][1].T for e in range(LOCAL)])[None]
        a = bf4.prepare_w0_w1_tensor_for_moe_compute(gate, up, 1, LOCAL, S.HIDDEN, S.INTER, w01_map)
        b = bf4.prepare_w2_tensor_for_moe_compute(down, 1, LOCAL, S.INTER, S.HIDDEN, w2_map, w01_map)
        p01.append(a.repeat(1, 1, 128 // LOCAL, 1, 1, 1))                 # (8, 1, 128, ...): local e holds e mod 16
        p2.append(b.repeat(1, 1, 128 // LOCAL, 1, 1, 1))
    mc = ttnn.experimental.get_weight_mem_configs(mesh, num_layers=1, experts_per_device=128, hidden_size=S.HIDDEN,
                                                  intermediate_size=S.INTER, has_bias=False)
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=(1, S.CHIPS), dims=(None, 2))
    h01, h2 = torch.cat(p01, dim=2), torch.cat(p2, dim=2)                 # [8, 1, 512, 10 | 5, 320, 128]: chip c's at dim-2 slice c
    del p01, p2
    w01 = ttnn.from_torch(h01, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc.w0_w1, mesh_mapper=mapper)
    w2 = ttnn.from_torch(h2, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc.w2, mesh_mapper=mapper)
    log("packed experts uploaded")
    c01, c2 = L.cs_tensors(h01, h2)                                       # the same tiles regrouped: decode2's map, the same shapes
    del h01, h2
    cs01 = ttnn.from_torch(c01, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc.w0_w1, mesh_mapper=mapper)
    del c01
    cs2 = ttnn.from_torch(c2, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc.w2, mesh_mapper=mapper)
    del c2
    ttnn.synchronize_device(mesh)
    log("column-split experts uploaded")
    return w01, w2, cs01, cs2


def global_experts(ttnn, w01, w2) -> dict:
    """Global expert -> (gate_up, down) on the device's BF4 values (from the packed tensors' first 16 local experts of each chip)."""
    dev = {c: S.device_experts(ttnn, w01, w2, c, range(LOCAL)) for c in range(S.CHIPS)}
    return {g: dev[g // 128][(g % 128) % LOCAL] for g in range(512)}


def routing_tensors(ttnn, mesh, ind, sc, rows: int):
    """The routing as the demo hands it over: ROW_MAJOR [1, 1, R, 10], ids UINT16 (typecast on the device), scores BF16."""
    import torch
    rm, dram = ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
    it32 = ttnn.from_torch(ind.reshape(1, 1, rows, 10).to(torch.int32), dtype=ttnn.uint32, layout=rm, device=mesh, memory_config=dram,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    it = ttnn.typecast(it32, ttnn.uint16, memory_config=dram)
    ttnn.deallocate(it32)
    st = ttnn.from_torch(sc.reshape(1, 1, rows, 10).bfloat16(), dtype=ttnn.bfloat16, layout=rm, device=mesh, memory_config=dram,
                         mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    return st, it


def cs_chip_report(ttnn, moe, chip: int, experts: dict, x, got) -> dict:
    """One chip's column-split partial against its mirror (the device's arithmetic, and exact), its a scratch and contributions."""
    from slab import moe_cs as CS
    from slab.moe import contrib_rows
    plan = moe.cs_plan
    settings = S.model_settings(moe)
    model = CS.mirror(plan, x, experts, chip, **settings)
    exact = CS.mirror(plan, x, experts, chip)
    real = model["real"]
    rows = plan.tiles * 32
    a_dev = S.one_chip(ttnn, moe.a, chip).reshape(-1, CS.CS_COLS * 32)[:rows]
    c_dev = contrib_rows(S.one_chip(ttnn, moe.contrib, chip), plan.tiles)
    return {"a_vs_model": S.stats(a_dev, model["a"]), "contrib_vs_model": S.stats(c_dev[real], model["contrib"][real]),
            "partial_vs_model": S.stats(got, model["partial"]), "partial_vs_mirror": S.stats(got, exact["partial"])}


def sums_vs_oracle(x, ind, sc, experts, sums: dict, tokens) -> dict:
    """Each path's four-chip sum against the float32 oracle on `tokens`."""
    from slab import moe_cs as CS
    oracle = CS.oracle(x, ind, sc, experts, tokens=tokens)
    return {name: S.stats(s[tokens], oracle) for name, s in sums.items()}


MODEL_CS_MB_MEDIAN = 561.3              # §20.3: the model's median column-split bytes per chip and layer (M1 + M2)


def bytes_and_model(today, cs_plan: dict, today_ms: dict, cs_ms: dict) -> dict:
    """The DRAM bytes per chip and phase of both paths (today: its busiest chip, moe_work.summary; column-split: moe_cs.summary, the
    same on every chip), next to §20.3's median; the GB/s each phase achieved; and §20.3's estimate made with this run's numbers
    (each column-split phase's bytes at the rate today's same phase achieved here, plus today's D) against the measured time: how
    good the model is."""
    from slab import moe_work as W
    phases = ("X", "A", "B", "C")
    per_chip = [W.summary(p, len(today.cores), today.rates) for p in today.plans]
    worst = max(per_chip, key=lambda s: sum(s[ph]["mb"] for ph in phases))
    t_mb = {ph: worst[ph]["mb"] for ph in phases}
    c_mb = {ph: cs_plan[ph]["mb"] for ph in phases}
    t_gbps = {ph: round(t_mb[ph] / today_ms[ph], 1) for ph in phases if today_ms.get(ph)}
    c_gbps = {ph: round(c_mb[ph] / cs_ms[ph], 1) for ph in phases if cs_ms.get(ph)}
    est = today_ms["D"] + sum(c_mb[ph] / t_gbps[ph] for ph in phases if ph in t_gbps)
    measured = cs_ms["total"] + (0.0 if "D" in cs_ms else today_ms["D"])          # D' measured (device dispatch): in the total
    return {"mb": {"today_busiest_chip": {**t_mb, "total": round(sum(t_mb.values()), 1)},
                   "cs": {**c_mb, "total": round(sum(c_mb.values()), 1)}, "model_cs_median": MODEL_CS_MB_MEDIAN},
            "gbps": {"today": t_gbps, "cs": c_gbps},
            "model": {"estimate_ms": round(est, 4), "measured_ms": round(measured, 4), "measured_over_estimate": round(measured / est, 4)}}


def chip_sum(ttnn, partial):
    return sum(S.per_chip(ttnn, partial)).reshape(-1, S.HIDDEN)


def run_cs_g2(ns, ens, log) -> dict:
    import sys

    import paths
    import prefill_probe
    import torch
    if str(paths.TT_METAL) not in sys.path:
        sys.path.insert(0, str(paths.TT_METAL))
    import importlib

    from slab import moe_cs as CS
    from slab.moe import SlabMoe, SlabMoeCs
    ttnn, mesh = prefill_probe.open_mesh(ens, log)
    report: dict = {"mode": "cs-g2", "rows": ns.rows, "fidelity": ns.fidelity, "windows": [w[0] for w in WINDOWS]}
    guard = None
    try:
        guard = S.MissGuard(mesh, engine_forbids=False)
        bf4 = importlib.import_module(f"{S.PKG}.ttnn.bf4")
        ring = bf4.qualify_live_bf4_ring(mesh)
        report["ring_order"] = list(ring)
        x, ind, sc, experts = S.synthetic_case(ns.rows, LOCAL, ns.hot, ns.seed)
        w01, w2, cs01, cs2 = upload_both(ttnn, mesh, experts, log)
        gexp = global_experts(ttnn, w01, w2)
        xt = ttnn.from_torch(x.reshape(1, 1, ns.rows, S.HIDDEN), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        today = SlabMoe(mesh, ns.rows, ring, fidelity=ns.fidelity, cores=ns.cores)
        cs = SlabMoeCs(mesh, ns.rows, ring, fidelity=ns.fidelity, cores=ns.cores)
        report["cb_bytes"] = {"today": dict(vars(today.cb)), "cs": cs.cb_bytes()}

        # 1. correctness on the synthetic routing
        routing = routing_tensors(ttnn, mesh, ind, sc.float(), ns.rows)
        report["today_dispatch"] = S.prepare(ttnn, mesh, today, ind, sc.float(), routing, "device", log)
        report["today_first_run_s"] = S.first_run(ttnn, mesh, today, xt, w01, w2, log)
        try:                       # D' on the device (--dispatch device): its tables and lists word for word against build_cs's
            report["cs_dispatch"] = S.prepare(ttnn, mesh, cs, ind, sc.float(), routing, ns.dispatch, log)
        except S.ListsDiffer as e:
            report["cs_dispatch"], report["error"] = e.rep, str(e)
            return report
        report["cs_first_run_s"] = S.first_run(ttnn, mesh, cs, xt, cs01, cs2, log)
        dev = S.per_chip(ttnn, cs.partial)
        report["chips"] = []
        for c in range(S.CHIPS):
            rep = cs_chip_report(ttnn, cs, c, gexp, x, dev[c].reshape(ns.rows, S.HIDDEN))
            report["chips"].append(rep)
            log(json.dumps({"chip": c, **rep}))
        tokens = list(range(0, ns.rows, max(1, ns.rows // ORACLE_TOKENS)))
        report["sums_vs_oracle"] = sums_vs_oracle(x, ind, sc.float(), gexp, {"cs": chip_sum(ttnn, cs.partial),
                                                                               "today": chip_sum(ttnn, today.partial)}, tokens)
        report["verdict_kernels"] = S.verdict(report["chips"], "partial_vs_mirror", pcc=0.999, rel=0.05)
        report["verdict_model"] = S.verdict(report["chips"], "partial_vs_model", pcc=S.MODEL_PCC, rel=S.MODEL_REL)
        report["verdict_vs_oracle"] = S.verdict([report["sums_vs_oracle"]], "cs")
        log(json.dumps({k: report[k] for k in ("sums_vs_oracle", "verdict_kernels", "verdict_model", "verdict_vs_oracle")}))
        if not (report["verdict_kernels"]["pass"] and report["verdict_vs_oracle"]["pass"]):
            report["error"] = "the column-split kernels do not compute what their mirror and the oracle do: no timing"
            return report

        # 2. G2 on real routing windows
        d = torch.load(routing_path(), weights_only=False)
        report["g2"] = {}
        first = None
        for name, prompt, layer in WINDOWS:
            wind = d["indices"][prompt][layer][: ns.rows].to(torch.int64)
            wsc = d["scores"][prompt][layer][: ns.rows].float()
            wx = (torch.randn(ns.rows, S.HIDDEN, generator=torch.Generator().manual_seed(layer)) * 1.0).bfloat16()
            wxt = ttnn.from_torch(wx.reshape(1, 1, ns.rows, S.HIDDEN), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                  memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            wr = routing_tensors(ttnn, mesh, wind, wsc, ns.rows)
            rec: dict = {"prompt": prompt, "layer": layer}
            rec["today_dispatch_equal"] = S.prepare(ttnn, mesh, today, wind, wsc, wr, "device", log)["equal"]
            today.run(wxt, w01, w2, phases="XABC")
            disp = S.prepare(ttnn, mesh, cs, wind, wsc, wr, ns.dispatch, log)
            rec["cs_dispatch_equal"] = disp.get("equal", True)
            if ns.dispatch == "device":
                rec["cs_dispatch_marks"] = disp.get("marks_us")
            rec["cs_plan"] = CS.summary(cs.cs_plan, len(cs.cores), cs.rates)
            with S.bounded(f"{name}: the column-split path", S.STEP_BUDGET_S, log):
                cs.run(wxt, cs01, cs2)
                ttnn.synchronize_device(mesh)
            first_cs = S.per_chip(ttnn, cs.partial)
            with S.bounded(f"{name}: the column-split path again", S.STEP_BUDGET_S, log):
                cs.run(wxt, cs01, cs2)
                ttnn.synchronize_device(mesh)
            rec["cs_repeat_equal"] = all(torch.equal(a, b) for a, b in zip(first_cs, S.per_chip(ttnn, cs.partial)))
            tokens = list(range(0, ns.rows, max(1, ns.rows // ORACLE_TOKENS)))
            rec["sums_vs_oracle"] = sums_vs_oracle(wx, wind, wsc, gexp, {"cs": sum(first_cs).reshape(-1, S.HIDDEN),
                                                                         "today": chip_sum(ttnn, today.partial)}, tokens)
            rec["today_ms"] = S.time_ours(ttnn, mesh, today, wxt, w01, w2, ns.reps, log, guard, routing=wr)
            device_d = ns.dispatch == "device"
            rec["cs_ms"] = S.time_ours(ttnn, mesh, cs, wxt, cs01, cs2, ns.reps, log, guard, routing=wr if device_d else None)
            d_ms = 0.0 if device_d else rec["today_ms"]["D"]                  # with D' measured it is in the total
            rec["ratio"] = round((rec["cs_ms"]["total"] + d_ms) / rec["today_ms"]["total"], 4)
            rec.update(bytes_and_model(today, rec["cs_plan"], rec["today_ms"], rec["cs_ms"]))
            rec["pass"] = rec["ratio"] <= G2_LIMIT and rec["cs_repeat_equal"] and rec["cs_dispatch_equal"]
            log(json.dumps({"window": name, "today_ms": rec["today_ms"], "cs_ms": rec["cs_ms"], "ratio": rec["ratio"],
                            "sums_vs_oracle": rec["sums_vs_oracle"]}))
            report["g2"][name] = rec
            if first is None:
                first = (name, wxt, wr, [t.clone() for t in first_cs])
            else:
                for t in (wxt, *wr):
                    ttnn.deallocate(t)
        report["verdict_g2"] = {"pass": all(r["pass"] for r in report["g2"].values()), "limit": G2_LIMIT,
                                "ratios": {k: r["ratio"] for k, r in report["g2"].items()},
                                "d_counted_as": "D' measured" if ns.dispatch == "device" else "today's D",
                                "cs_mb": {k: r["mb"]["cs"]["total"] for k, r in report["g2"].items()},
                                "today_mb": {k: r["mb"]["today_busiest_chip"]["total"] for k, r in report["g2"].items()},
                                "model_cs_median_mb": MODEL_CS_MB_MEDIAN,
                                "measured_over_model": {k: r["model"]["measured_over_estimate"] for k, r in report["g2"].items()}}

        # 3. variants and probes on the first window
        name, wxt, wr, ref = first
        wind = d["indices"][WINDOWS[0][1]][WINDOWS[0][2]][: ns.rows].to(torch.int64)
        wsc = d["scores"][WINDOWS[0][1]][WINDOWS[0][2]][: ns.rows].float()
        report["variants"] = {}
        if cs.x_rm is not None:            # one x shard in L1 at a time, as in serving
            ttnn.deallocate(cs.x_rm)
            cs.x_rm = None
        skip = getattr(ns, "no_cs_variants", False)
        for vname, kw in ({} if skip else VARIANTS).items():
            v = SlabMoeCs(mesh, ns.rows, ring, fidelity=ns.fidelity, cores=ns.cores, scratch=cs, **kw)
            v.plan(wind, wsc)
            v.upload()
            log(f"variant {vname}: first run")
            S.first_run(ttnn, mesh, v, wxt, cs01, cs2, log)
            out = {"equal_default": all(torch.equal(a, b) for a, b in zip(ref, S.per_chip(ttnn, v.partial)))}
            out["ms"] = S.time_ours(ttnn, mesh, v, wxt, cs01, cs2, ns.reps, log, guard)
            report["variants"][vname] = out
            log(json.dumps({"variant": vname, **out}))
            v.close()
        cs.plan(wind, wsc)
        cs.upload()
        for pname, bits in ({} if skip else PROBES).items():
            cs.probe = bits
            log(f"probe {pname}: first run")
            S.first_run(ttnn, mesh, cs, wxt, cs01, cs2, log, phases="XAB")
            report["variants"][pname] = {"ms": S.time_ours(ttnn, mesh, cs, wxt, cs01, cs2, ns.reps, log, guard, sets=("A", "B"))}
        cs.probe = 0
        report["verdict_variants"] = {"pass": all(v.get("equal_default", True) for v in report["variants"].values()), "skipped": skip}
        today.close()
        cs.close()
    finally:
        if guard is not None:
            guard.restore()
        report["close_errors"] = prefill_probe.close_mesh(ttnn, mesh)
    return report
