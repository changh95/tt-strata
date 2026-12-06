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
4. with --store-kb K (docs/tt/prefill-rp1-slab-moe.md §21), on every window of step 2 and for both layouts: the path with the L1
   contribution store of K KB a bank against step 2's run without it (N = 0): the partial bit-equal, D / X / A / B / C and the whole
   timed, the store's share of the window's contribution rows; on the first window B's probes (no math, no reads, reads only) at N = 0
   and N = K, so the W2 reads' time beside the L1 writes is seen. verdict_store: every partial bit-equal.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import slab_check as S

G2_LIMIT = 1.10                       # docs/tt/moe-balance-plan.md §6.2: within +10% of today's slab MoE
WINDOWS = (("p0-l24", 0, 24), ("p0-l10", 0, 10), ("p1-l22", 1, 22))     # §20.3: queue140's slab, the median, the worst
VARIANTS = {"x_dram": {"x_src": 0}, "x_dram_w2": {"x_src": 0, "w_slots": 2}, "whole_blocks": {"wr_valid": 0},
            "snake": {"schedule": "snake"}}
PROBES = {"nomath": 1, "noreads": 2, "reads_only": 17}                  # moe_common.hpp probe bits; timing only
STORE_PROBES = PROBES                                                   # step 4's probes of phase B at N = 0 and N = K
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


def store_window(ttnn, mesh, ns, objs, weights, wxt, wr, wind, wsc, rec, refs, log, guard, probes: bool) -> dict:
    """Step 4 on one window: each layout again with the L1 contribution store of ns.store_kb KB a bank (a SlabMoe / SlabMoeCs on the
    same scratch, the dispatch as step 2's), its partial against step 2's (refs, N = 0) and its phases timed next to step 2's; with
    `probes`, B's probes at N = 0 (step 2's objects) and N = K. Every store is freed before the next object runs (phase A's circular
    buffers need that L1), and x is freed after phase A as in serving (keep_x off: the column-split x shard is not in L1 beside the
    store)."""
    from slab.moe import SlabMoe, SlabMoeCs, store_share
    today, cs = objs
    w01, w2, cs01, cs2 = weights
    out: dict = {"kb": ns.store_kb}
    for name, base, cls, wa, wb, mode in (("today", today, SlabMoe, w01, w2, "device"), ("cs", cs, SlabMoeCs, cs01, cs2, ns.dispatch)):
        obj = cls(mesh, ns.rows, base.ring_order, fidelity=ns.fidelity, cores=ns.cores, scratch=base, store_kb=ns.store_kb)
        obj.keep_x, keep_base = False, base.keep_x
        base.keep_x = False
        if base.x_rm is not None:
            ttnn.deallocate(base.x_rm)
            base.x_rm = None
        r: dict = {"n": obj.store_n, "banks": obj.l1_banks}
        try:
            r["dispatch_equal"] = S.prepare(ttnn, mesh, obj, wind, wsc, wr, mode, log).get("equal", True)
            plans = obj.plans if name == "today" else [obj.cs_plan]
            shares = [store_share(p, obj.store_n) for p in plans]
            r["share"] = min(shares, key=lambda x: x["rows_share"])         # today: the chip with the least in L1 (the busiest)
            # step 2's run left the right contributions in the DRAM scratch: NaN there, so a block that B does not write to its place,
            # or that C reads from the wrong one, fails the bit-equality instead of reading the old value
            poison(ttnn, mesh, base.contrib)
            log(f"store {name}: N {obj.store_n} on {obj.l1_banks} banks; first run")
            r["first_run_s"] = S.first_run(ttnn, mesh, obj, wxt, wa, wb, log)
            r["equal"] = all(torch_equal(a, b) for a, b in zip(refs[name], S.per_chip(ttnn, obj.partial)))
            routing = wr if (name == "today" or mode == "device") else None
            r["ms"] = S.time_ours(ttnn, mesh, obj, wxt, wa, wb, ns.reps, log, guard, routing=routing)
            base_ms = rec["today_ms" if name == "today" else "cs_ms"]
            r["saved_ms"] = {k: round(base_ms[k] - r["ms"][k], 4) for k in ("B", "C", "total") if k in base_ms and k in r["ms"]}
            if probes:
                r["probes"] = {}
                for pname, bits in STORE_PROBES.items():
                    for label, o in (("n0", base), ("nk", obj)):
                        o.probe = bits
                        S.first_run(ttnn, mesh, o, wxt, wa, wb, log, phases="XAB")
                        r["probes"][f"{pname}_{label}"] = S.time_ours(ttnn, mesh, o, wxt, wa, wb, ns.reps, log, guard, sets=("B",))["B"]
                        o.probe = 0
                        o._store_close()
                        drop_x(ttnn, o)
        finally:
            obj.close()
            drop_x(ttnn, base)
            base.keep_x = keep_base
        out[name] = r
        log(json.dumps({"store": name, **r}))
    return out


def drop_x(ttnn, moe) -> None:
    """Free an object's kept x (the column-split shard sits in L1, where another object's phase A needs room)."""
    if moe.x_rm is not None:
        ttnn.deallocate(moe.x_rm)
        moe.x_rm = None


def l1_blocks(ttnn, mesh) -> list:
    """The L1 allocator's allocated blocks (block-table addresses, offsets from the allocator's base, and sizes a bank), lowest first: what
    is alive where a program's circular buffers must fit. A report only."""
    try:
        mv = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
        return sorted((int(b["address"]), int(b["size"])) for b in mv.block_table if b["allocated"] == "yes")
    except Exception as e:                    # noqa: BLE001
        return [f"{type(e).__name__}: {e}"]


def poison(ttnn, mesh, t) -> None:
    """NaN into a DRAM ROW_MAJOR bf16 buffer (an upload, then ttnn.copy in place; copy_nanobind.cpp:49-54)."""
    import torch
    nan = ttnn.from_torch(torch.full([int(v) for v in t.shape], float("nan"), dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                          layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                          mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    ttnn.copy(nan, t)
    ttnn.synchronize_device(mesh)
    ttnn.deallocate(nan)


def torch_equal(a, b) -> bool:
    import torch
    return bool(torch.equal(a, b))


def verdict_store(g2: dict, kb: int) -> dict:
    """Step 4: every window's partials with the store bit-equal to step 2's, and the time saved per layout and window (report only)."""
    rows = {w: rec["store"] for w, rec in g2.items() if "store" in rec}
    return {"pass": bool(rows) and all(r[k].get("equal") and r[k].get("dispatch_equal", True) for r in rows.values() for k in ("today", "cs")),
            "kb": kb, "n": {k: rows[next(iter(rows))][k]["n"] for k in ("today", "cs")} if rows else {},
            "saved_ms": {w: {k: r[k].get("saved_ms") for k in ("today", "cs")} for w, r in rows.items()},
            "share": {w: {k: r[k].get("share") for k in ("today", "cs")} for w, r in rows.items()}}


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
            if getattr(ns, "store_kb", 0):
                rec["l1_at_start"] = l1_blocks(ttnn, mesh)
                log(json.dumps({"window": name, "l1_at_start": rec["l1_at_start"]}))
            rec["today_dispatch_equal"] = S.prepare(ttnn, mesh, today, wind, wsc, wr, "device", log)["equal"]
            drop_x(ttnn, cs)                   # today's phase A never runs beside the column-split x shard (queue212; cs makes it again)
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
            drop_x(ttnn, cs)
            rec["today_ms"] = S.time_ours(ttnn, mesh, today, wxt, w01, w2, ns.reps, log, guard, routing=wr)
            device_d = ns.dispatch == "device"
            rec["cs_ms"] = S.time_ours(ttnn, mesh, cs, wxt, cs01, cs2, ns.reps, log, guard, routing=wr if device_d else None)
            d_ms = 0.0 if device_d else rec["today_ms"]["D"]                  # with D' measured it is in the total
            rec["ratio"] = round((rec["cs_ms"]["total"] + d_ms) / rec["today_ms"]["total"], 4)
            if getattr(ns, "store_kb", 0):
                refs = {"today": S.per_chip(ttnn, today.partial), "cs": first_cs}
                drop_x(ttnn, cs)                                  # (step 2's kept shard: the store step starts with none alive)
                before = l1_blocks(ttnn, mesh)
                rec["store"] = store_window(ttnn, mesh, ns, (today, cs), (w01, w2, cs01, cs2), wxt, wr, wind, wsc, rec, refs, log, guard,
                                            probes=first is None)
                after = l1_blocks(ttnn, mesh)
                rec["store"]["l1_left"] = [b for b in after if b not in before]
                log(json.dumps({"window": name, "l1_before_store": before, "l1_left_by_store": rec["store"]["l1_left"]}))
                if rec["store"]["l1_left"]:
                    report["error"] = f"{name}: the store step left L1 blocks alive: {rec['store']['l1_left']}"
                    report["g2"][name] = rec
                    return report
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
        if getattr(ns, "store_kb", 0):
            report["verdict_store"] = verdict_store(report["g2"], ns.store_kb)
            log(json.dumps({"verdict_store": report["verdict_store"]}))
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


# ---- moe-cs: the column-split drop-in on real weights (docs/tt/prefill-rp1-slab-moe.md §20.5) ------------------------------------------
# decode2's column-split cache of the Q2_0 pack (the demo's own file names, headers, shapes and manifest schema; backbone/layer-XX and
# mtp/layer-00). Loaded one file at a time by path (ttnn.load_tensor onto the mesh in the stored ring memory config), never through the
# demo's whole-model loader (bf4.py:1362-1400 would convert any missing layer into the root it is given).
CS_ROOT = S.ROOT.parent / "strata-data" / "tt-cache" / "caches" / "bf4-experts-cs-pack-Q2_0-99f2c6a2f433"
MTP_TAP_INDEX = 48                    # moe_tap's first-call order: backbone layers 0..47, then the MTP layer's slab pass
CS_FORMS = ((2048, "dram"), (128, "dram"), (32, "l1"))   # the slab; a 128-row chunk; a 32-row chunk (x width-sharded in L1, as handed over)
CS_HARD_PCC, CS_HARD_REL = 0.9995, 0.02                  # broken by a wide margin (a hard stop); the oracle's own gate stays EXIT_*


def cs_layer_dir(root: Path, layer) -> Path:
    """The cache identity directory's layer directory: backbone/layer-XX, or mtp/layer-00 for "mtp"."""
    dirs = [p for p in Path(root).iterdir() if (p / "manifest.json").exists()]
    if len(dirs) != 1:
        raise RuntimeError(f"want one column-split cache identity under {root}, found {dirs}")
    return dirs[0] / ("mtp/layer-00" if layer == "mtp" else f"backbone/layer-{int(layer):02d}")


def dram_view(ttnn, mesh) -> dict:
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    return {"free_per_bank": int(v.total_bytes_free_per_bank), "largest_free_per_bank": int(v.largest_contiguous_bytes_free_per_bank)}


def oracle_quarters(ttnn, x, ind, sc, tokens: int, w01, w2) -> list:
    """float32 per column-split chip c: its K quarter of the routed output on the first `tokens` tokens, [tokens, 2560] each; the experts
    read back from the packed tensors (as moe mode's oracle), one packed chip's used experts at a time (host memory)."""
    import torch
    import torch.nn.functional as F
    from slab import moe_cs as CS
    out = [torch.zeros(tokens, S.HIDDEN) for _ in range(S.CHIPS)]
    for p in range(S.CHIPS):
        used = sorted({int(e) % S.PER_CHIP for t in range(tokens) for e in ind[t].tolist() if int(e) // S.PER_CHIP == p})
        exp = S.device_experts(ttnn, w01, w2, p, used)
        for t in range(tokens):
            xt = x[t].float()
            for e, s in zip(ind[t].tolist(), sc[t].float().tolist()):
                if int(e) // S.PER_CHIP != p:
                    continue
                gate_up, down = exp[int(e) % S.PER_CHIP]
                for c in range(S.CHIPS):
                    sl = CS.cols(c)
                    g = F.linear(xt, gate_up[:S.INTER].float()[sl])
                    u = F.linear(xt, gate_up[S.INTER:].float()[sl])
                    out[c][t] += s * F.linear(F.silu(g) * u, down.float()[:, sl])
        del exp
    return out


def moe_cs_environment(ns, ens, environ=os.environ) -> list:
    """moe-cs's engine: the serving config's args with the tap as the slabs' only MoE hook (QWEN38_SLAB_MOE=slab.moe_tap, the demo's own
    stream underneath) on the call-order indices of --cs-layers (returned), so ens takes prefill_moe "demo" and the packed layout:
    apply_slab_moe_env would refuse the tap's value against --prefill-moe slab's (queue195's cs-real). engine_main.demo_environment then
    runs on ens as is."""
    taps = [MTP_TAP_INDEX if layer == "mtp" else int(layer) for layer in ns.cs_layers]
    environ["QWEN38_SLAB_MOE"] = "slab.moe_tap:routed_partial"
    environ["SLAB_TAP_LAYER"] = ",".join(str(i) for i in taps)
    environ["SLAB_TAP_ROWS"] = str(ns.rows)
    S.tap_engine("moe-cs", ens, environ)
    return taps


def run_moe_cs(ns, ens, log) -> dict:
    """slab_check.py moe-cs: the engine (the serving config, the packed cache) runs one request of the prompt with the MoE tap on
    --cs-layers (a backbone layer and/or the MTP layer's slab pass); then, per layer, its column-split tensors from decode2's cache and
    routed_partial_cs (the serving entry) on the tapped slab's inputs in three forms (CS_FORMS). Per form: D''s tables and lists word for
    word against the host's (a hard stop), the four chips' sum against the demo's (the tapped packed partial's rows), each chip's
    quarter and the sum against the float32 oracle on the first --cs-oracle-tokens tokens (and the demo's sum against it), and its time
    (one call: D', X', A', B', C). Misses allowed except in the timed traces (MissGuard)."""
    import torch
    taps = moe_cs_environment(ns, ens)
    import engine_main as M
    M.pin_cpus(ens)
    M.demo_environment(ens)
    from engine_backend import GenRequest
    from engine_demo import DemoBackend
    by_name = {json.loads(l)["name"]: json.loads(l) for l in Path(ns.prompt_ids).read_text().splitlines() if l.strip()}
    ids = by_name[ns.prompt_name]["ids"]
    root = Path(ns.cs_root)
    report: dict = {"mode": "moe-cs", "layers": {}, "prompt": ns.prompt_name, "prompt_tokens": len(ids), "rows": ns.rows,
                    "cs_root": str(root), "engine_args": ns.engine_argv}
    for layer in ns.cs_layers:
        d = cs_layer_dir(root, layer)
        if not all((d / f"{n}_dtype_BFLOAT4_B_layout_TILE.tensorbin").is_file() for n in ("w0_w1", "w2")):
            report["error"] = f"no column-split tensors for layer {layer} under {d}"
            return report
    backend = DemoBackend(ens)
    try:
        report["info"] = backend.start(log)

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
        report["tap"] = {"instances": moe_tap.TAP.get("instances", 0), "layers": sorted(moe_tap.TAPS)}
        missing = [i for i in taps if "x" not in moe_tap.TAPS.get(i, {})]
        if missing:
            report["error"] = f"the tap never kept the slab MoE of call-order index {missing} (no {ns.rows}-row slab, or no MTP slab pass)"
            return report
        chain = backend.session.chain
        mesh = chain.mesh
        guard = S.MissGuard(mesh, getattr(chain, "misses_forbidden", False))
        try:
            for layer, index in zip(ns.cs_layers, taps):
                rep = report["layers"][str(layer)] = {}
                try:
                    check_cs_layer(ns, rep, ttnn, torch, mesh, chain, moe_tap.TAPS[index], layer, root, guard, log)
                except S.ListsDiffer as e:
                    rep["dispatch_error"] = e.rep
                    report["error"] = f"layer {layer}: {e}"
                    break
                except Exception as e:                           # noqa: BLE001  (e.g. no DRAM room or a circular-buffer clash: reported)
                    report["error"] = f"layer {layer}: {type(e).__name__}: {str(e)[:600]}"
                    break
        finally:
            guard.restore()
    finally:
        report["close_errors"] = backend.close()
    report["verdict_cs"] = verdict_cs(report)
    return report


def check_cs_layer(ns, rep, ttnn, torch, mesh, chain, tap, layer, root, guard, log) -> None:
    import types

    from slab import moe as SM
    if layer != "mtp":
        import engine_resident
        pair = engine_resident.routed_pairs(chain.construction.builder.expert_streamer, [int(layer)])[0]
        rep["tap_is_the_layer"] = (pair[1].buffer_address() == tap["w01"].buffer_address()
                                   and pair[2].buffer_address() == tap["w2"].buffer_address())
    rep["dram_before"] = dram_view(ttnn, mesh)
    d = cs_layer_dir(root, layer)
    cs01 = ttnn.load_tensor(str(d / "w0_w1_dtype_BFLOAT4_B_layout_TILE.tensorbin"), device=mesh)
    cs2 = ttnn.load_tensor(str(d / "w2_dtype_BFLOAT4_B_layout_TILE.tensorbin"), device=mesh)
    try:
        rep["dram_loaded"] = dram_view(ttnn, mesh)
        rep["same_as_packed"] = {name: [tuple(int(v) for v in a.shape) == tuple(int(v) for v in b.shape), a.dtype == b.dtype,
                                        a.memory_config() == b.memory_config()] for name, a, b in (("w01", cs01, tap["w01"]),
                                                                                                    ("w2", cs2, tap["w2"]))}
        if not all(all(v) for v in rep["same_as_packed"].values()):
            raise RuntimeError(f"the column-split tensors are not in the packed ones' shape, dtype and memory config: {rep['same_as_packed']}")
        ind, sc = SM.routing_to_host(tap["scores"], tap["indices"])
        x = S.one_chip(ttnn, tap["x"], 0).reshape(ns.rows, S.HIDDEN)
        demo = torch.stack([p.reshape(ns.rows, S.HIDDEN) for p in S.per_chip(ttnn, tap["demo"])]).sum(0)
        T = ns.cs_oracle_tokens
        log(f"layer {layer}: the float32 oracle on {T} tokens")
        quarters = oracle_quarters(ttnn, x, ind, sc, T, tap["w01"], tap["w2"])
        full = sum(quarters)
        rep["demo_vs_oracle"] = S.stats(demo[:T], full)
        moe = types.SimpleNamespace(mesh_device=mesh)
        dram = ttnn.DRAM_MEMORY_CONFIG
        rep["forms"] = {}
        for rows, where in CS_FORMS:
            f = rep["forms"][str(rows)] = {"x": where}
            made = []
            if rows == ns.rows:
                xs, scores, indices = tap["x"], tap["scores"], tap["indices"]
            else:
                xs = ttnn.slice(tap["x"], (0, 0, 0, 0), (1, 1, rows, S.HIDDEN), memory_config=dram)
                scores = ttnn.slice(tap["scores"], (0, 0, 0, 0), (1, 1, rows, S.TOP_K), memory_config=dram)
                indices = ttnn.slice(tap["indices"], (0, 0, 0, 0), (1, 1, rows, S.TOP_K), memory_config=dram)
                made += [xs, scores, indices]
            if where == "l1":
                xs = ttnn.to_memory_config(xs, tap["moe"].hidden_act_memory_config)
                made.append(xs)
            routing = types.SimpleNamespace(scores=scores, indices=indices)
            x_src = SM.check_inputs_cs(ttnn, xs, routing, rows)
            form = SM.cs_form(mesh, rows, x_src)
            f["x_src"] = x_src
            f["dispatch"] = S.prepare(ttnn, mesh, form, ind[:rows], sc[:rows], (scores, indices), "device", log)
            t0 = time.perf_counter()
            with S.bounded(f"layer {layer}: routed_partial_cs on {rows} rows, its first run", S.STEP_BUDGET_S, log):
                out = SM.routed_partial_cs(moe, xs, routing, cs01, cs2)
                ttnn.synchronize_device(mesh)
            f["first_run_s"] = round(time.perf_counter() - t0, 2)
            got = [p.reshape(rows, S.HIDDEN) for p in S.per_chip(ttnn, out)]
            ttnn.deallocate(out)
            total = torch.stack(got).sum(0)
            t = min(T, rows)
            f["sum_vs_demo"] = S.stats(total, demo[:rows])
            f["sum_vs_oracle"] = S.stats(total[:t], full[:t])
            f["chips_vs_oracle"] = [S.stats(got[c][:t], quarters[c][:t]) for c in range(S.CHIPS)]
            keep: list = []
            f["ms"] = S.time_trace(ttnn, mesh, lambda: SM.routed_partial_cs(moe, xs, routing, cs01, cs2), ns.reps, keep, log,
                                   f"layer {layer}: the timing trace of routed_partial_cs on {rows} rows", guard)
            for k in keep:
                ttnn.deallocate(k)
            for k in made:
                ttnn.deallocate(k)
            log(json.dumps({"layer": layer, "rows": rows, **{k: v for k, v in f.items() if k != "dispatch"}}))
    finally:
        ttnn.deallocate(cs01)
        ttnn.deallocate(cs2)


def verdict_cs(report: dict) -> dict:
    """pass: every layer and form ran, D' equal, and every sum and chip within CS_HARD_* of the oracle (a wide-margin break); also
    whether the sums meet the oracle gate (EXIT_*) and stay within 1.25 x the demo's own distance to the oracle (reported)."""
    rows, ok, gate = [], not report.get("error"), True
    for layer, rep in report.get("layers", {}).items():
        forms = rep.get("forms", {})
        if len(forms) != len(CS_FORMS):
            ok = False
        demo_rel = (rep.get("demo_vs_oracle") or {}).get("rel")
        for rows_, f in forms.items():
            checks = [f.get("sum_vs_oracle", {}), *f.get("chips_vs_oracle", [])]
            hard = (f.get("dispatch", {}).get("equal") and all(c.get("finite") and c["pcc"] >= CS_HARD_PCC and c["rel"] <= CS_HARD_REL
                                                                 for c in checks))
            s = f.get("sum_vs_oracle", {})
            meets = bool(s.get("finite") and s["pcc"] >= S.EXIT_PCC and s["rel"] <= S.EXIT_REL
                         and (demo_rel is None or s["rel"] <= 1.25 * demo_rel + 1e-4))
            ok &= bool(hard)
            gate &= meets
            rows.append({"layer": layer, "rows": int(rows_), "hard": bool(hard), "oracle_gate": meets, "sum_rel": s.get("rel"),
                         "demo_rel": demo_rel, "ms": f.get("ms")})
    return {"pass": bool(ok and rows), "oracle_gate": bool(gate and rows), "forms": rows}
