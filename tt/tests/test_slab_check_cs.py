"""tt/tools/slab_check_cs.py (slab_check cs-g2) end to end on the CPU: a fake ttnn and mesh, the two paths' run() replaced by their CPU
mirrors (moe_work.mirror, moe_cs.mirror) writing the device buffers' layouts, the real program builders, plans, uploads, verdicts, timing
and report paths. Catches the tool's own errors before a device run. Device-free."""
import os
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
for p in (TT, TT / "tools", TT / "engine", TT / "tests"):
    sys.path.insert(0, str(p))


class FT:
    """A fake mesh tensor: per-chip torch data (or none), an address."""
    _next = [1 << 20]

    def __init__(self, chips=None, shape=None):
        self.chips, self.shape = chips, shape
        self.addr = FT._next[0]
        FT._next[0] += 1 << 20
        self.freed = False

    def buffer_address(self):
        return self.addr


def fake_ttnn(chips=4):
    import test_slab_moe_device_contract as C
    t, mesh = C.fake_ttnn(chips=chips)
    for name in ("uint16", "float32"):
        setattr(t, name, name)
    t.ShardSpec = lambda grid, shape, orient: types.SimpleNamespace(grid=grid, shape=shape, orientation=orient)
    t.ShardOrientation = types.SimpleNamespace(ROW_MAJOR="ROW_MAJOR")
    t.TensorMemoryLayout = types.SimpleNamespace(HEIGHT_SHARDED="HEIGHT_SHARDED")
    t.BufferType = types.SimpleNamespace(L1="L1", DRAM="DRAM")
    t.MemoryConfig = lambda layout, buffer, spec: types.SimpleNamespace(layout=layout, buffer=buffer, spec=spec)
    t.ReplicateTensorToMesh = lambda mesh: ("replicate",)
    t.ShardTensorToMesh = lambda mesh, dim: ("shard", dim)

    def from_torch(host, dtype=None, layout=None, device=None, memory_config=None, mesh_mapper=None):
        if mesh_mapper and mesh_mapper[0] == "shard":
            return FT([h for h in host.split(host.shape[0] // chips, dim=mesh_mapper[1])], list(host.shape))
        return FT([host.clone() for _ in range(chips)], list(host.shape))
    t.from_torch = from_torch
    t.allocate_tensor_on_device = lambda shape, dtype, layout, mesh, mc: FT([torch.zeros(list(shape)) for _ in range(chips)], list(shape))
    t.typecast = lambda x, dtype, memory_config=None: FT([c.clone() for c in x.chips], x.shape)
    t.untilize = lambda x, memory_config=None: FT([c.clone() for c in x.chips], x.shape)
    t.get_device_tensors = lambda x: [FT([c]) for c in x.chips]
    t.to_torch = lambda d: d.chips[0]
    t.deallocate = lambda x: setattr(x, "freed", True)
    t.synchronize_device = lambda mesh: None
    t.begin_trace_capture = lambda mesh, cq_id=0: "trace"
    t.end_trace_capture = lambda mesh, trace, cq_id=0: None
    t.execute_trace = lambda mesh, trace, cq_id=0, blocking=True: None
    t.release_trace = lambda mesh, trace: None
    t.experimental = types.SimpleNamespace(get_weight_mem_configs=lambda *a, **k: types.SimpleNamespace(
        w0_w1=types.SimpleNamespace(shard_spec=types.SimpleNamespace(grid="ring-grid")), w2=None))
    mesh.set_program_cache_misses_allowed = lambda v: None
    return t, mesh


def blocks_from_rows(rows, tiles_max: int):
    """The inverse of slab.moe.contrib_rows: logical rows [G * 32, 2560] -> the device's (row tile, role) blocks [tiles_max * 8, 10240]."""
    G = rows.shape[0] // 32
    out = torch.zeros(tiles_max * 8, 32, 320)
    r = rows.reshape(G, 32, 8, 320).permute(0, 2, 1, 3)                       # [G, role, 32, 320]
    for g in range(G):
        for role in range(8):
            out[g * 8 + (role + g) % 8] = r[g, role]
    return out.reshape(tiles_max * 8, 32 * 320)


@pytest.mark.slow
def test_cs_g2_runs_end_to_end_on_stand_ins(monkeypatch, tmp_path):
    path = Path(os.environ.get("STRATA_DATA", TT.parents[1] / "strata-data")) / "probes/p1/rp0-cpu/routing-code-review-4000.pt"
    if not path.exists():
        pytest.skip(f"no routing trace at {path}")
    t, mesh = fake_ttnn()
    monkeypatch.setitem(sys.modules, "ttnn", t)
    import slab_check as S
    import slab_check_cs as G
    from slab import moe as SM
    from slab import moe_cs as CS
    from slab import moe_work as W
    import prefill_probe
    monkeypatch.setattr(G, "LOCAL", 3)                                       # 12 random experts (each token picks 10 distinct)
    monkeypatch.setattr(prefill_probe, "open_mesh", lambda ens, log: (t, mesh))
    monkeypatch.setattr(prefill_probe, "close_mesh", lambda ttnn, mesh: [])
    bf4 = types.ModuleType("bf4")
    bf4.qualify_live_bf4_ring = lambda mesh: [4, 0, 2, 6, 7, 3, 5, 1]
    import importlib
    real_import = importlib.import_module
    monkeypatch.setattr(importlib, "import_module", lambda name, *a: bf4 if name.endswith(".ttnn.bf4") else real_import(name, *a))
    state: dict = {}

    def upload_both(ttnn, mesh, experts, log):
        state["experts"] = experts
        return FT(), FT(), FT(), FT()
    monkeypatch.setattr(G, "upload_both", upload_both)
    monkeypatch.setattr(G, "global_experts", lambda ttnn, w01, w2: {g: state["experts"][g // 128][(g % 128) % G.LOCAL] for g in range(512)})

    def prepare(ttnn, mesh, moe, ind, sc, routing, mode, log):
        moe.plan(ind, sc)
        moe.upload()
        return {"mode": mode, "equal": True}
    monkeypatch.setattr(S, "prepare", prepare)
    xs: dict = {}
    real_untilize = t.untilize
    t.untilize = lambda x, memory_config=None: xs.setdefault("last", x) and real_untilize(x, memory_config)

    def run_today(self, full_hidden, w01, w2, phases="XABC", routing=None, out=None):
        if "C" in phases:
            x = full_hidden.chips[0].reshape(self.rows, -1)
            ge = {g: state["experts"][g // 128][(g % 128) % G.LOCAL] for g in range(512)}
            for c, plan in enumerate(self.plans):
                local = {e: ge[c * 128 + e] for e in range(128)}
                self.partial.chips[c] = W.mirror(plan, x, local, **S.model_settings(self))["partial"].reshape(1, 1, self.rows, -1)
        return self.partial

    def run_cs(self, full_hidden, w01, w2, phases="XABC", routing=None, out=None):
        assert "D" not in phases or routing is not None
        if "X" in phases or self.x_rm is None:
            self.untilize(full_hidden)
        if "C" in phases:
            x = full_hidden.chips[0].reshape(self.rows, -1)
            ge = {g: state["experts"][g // 128][(g % 128) % G.LOCAL] for g in range(512)}
            for c in range(4):
                m = CS.mirror(self.cs_plan, x, ge, c, **S.model_settings(self))
                self.partial.chips[c] = m["partial"].reshape(1, 1, self.rows, -1)
                a = torch.zeros(self.tiles_max * 32, CS.CS_COLS * 32)
                a[: m["a"].shape[0]] = m["a"]
                self.a.chips[c] = a
                self.contrib.chips[c] = blocks_from_rows(m["contrib"], self.tiles_max)
        return self.partial
    monkeypatch.setattr(SM.SlabMoe, "run", run_today)
    monkeypatch.setattr(SM.SlabMoeCs, "run", run_cs)
    ns = types.SimpleNamespace(rows=128, hot=40, seed=7, reps=2, fidelity="LoFi", cores=None, dispatch="device")
    lines: list = []
    rep = G.run_cs_g2(ns, types.SimpleNamespace(), lines.append)
    assert not rep.get("error"), rep.get("error")
    assert rep["verdict_kernels"]["pass"] and rep["verdict_model"]["pass"] and rep["verdict_vs_oracle"]["pass"]
    assert set(rep["g2"]) == {w[0] for w in G.WINDOWS}
    for w in rep["g2"].values():
        assert w["cs_repeat_equal"] and w["today_dispatch_equal"]
        assert set(w["today_ms"]) == {"total", *"DXABC"} and set(w["cs_ms"]) == {"total", *"DXABC"} and w["ratio"] > 0
        assert w["sums_vs_oracle"]["cs"]["pcc"] > 0.999 and w["sums_vs_oracle"]["today"]["pcc"] > 0.999
        assert w["cs_plan"]["pairs"] == 1280
        assert w["mb"]["cs"]["total"] == pytest.approx(sum(w["cs_plan"][ph]["mb"] for ph in "XABC"), abs=0.2)
        assert w["mb"]["today_busiest_chip"]["total"] > 0 and set(w["gbps"]["cs"]) <= set("XABC")      # (stand-ins: a phase may take 0 ms)
        assert w["model"]["estimate_ms"] > 0 and w["model"]["measured_over_estimate"] > 0
    assert set(rep["verdict_g2"]["ratios"]) == set(rep["g2"]) == set(rep["verdict_g2"]["cs_mb"]) == set(rep["verdict_g2"]["measured_over_model"])
    assert set(rep["variants"]) == {*G.VARIANTS, *G.PROBES} and rep["verdict_variants"]["pass"]
    assert all(set(rep["variants"][p]["ms"]) == {"A", "B"} for p in G.PROBES)
    assert rep["cb_bytes"]["cs"]["x_shard"] == 163_840 and rep["close_errors"] == []
    import json
    json.dumps(rep, default=str)
    ns.no_cs_variants = True                                     # a D'-only run: step 3 skipped
    rep = G.run_cs_g2(ns, types.SimpleNamespace(), lines.append)
    assert not rep.get("error") and set(rep["g2"]) == {w[0] for w in G.WINDOWS}
    assert rep["variants"] == {} and rep["verdict_variants"] == {"pass": True, "skipped": True}
    assert "verdict_store" not in rep and all("store" not in w for w in rep["g2"].values())
    # step 4 (--store-kb): both layouts again with the L1 store on every window, the DRAM scratch poisoned first, B's probes on the first
    poisoned: list = []
    monkeypatch.setattr(G, "poison", lambda ttnn, mesh, t: poisoned.append(t))
    dropped: list = []
    real_drop = G.drop_x
    monkeypatch.setattr(G, "drop_x", lambda ttnn, moe: dropped.append(type(moe).__name__) or real_drop(ttnn, moe))
    t.get_memory_view = lambda mesh, buffer_type: types.SimpleNamespace(num_banks=110)
    t.L1_MEMORY_CONFIG = "L1_MEMORY_CONFIG"
    ns.store_kb = 600
    rep = G.run_cs_g2(ns, types.SimpleNamespace(), lines.append)
    assert not rep.get("error") and rep["verdict_store"]["pass"] and rep["verdict_store"]["kb"] == 600
    assert rep["verdict_store"]["n"] == {"today": SM.store_tiles(600, 110, W.tiles_bound(128)), "cs": SM.store_tiles(600, 110, CS.tiles_bound(128))}
    first = G.WINDOWS[0][0]
    for name, w in rep["g2"].items():
        st = w["store"]
        assert st["kb"] == 600 and st["today"]["equal"] and st["cs"]["equal"]
        assert set(st["today"]["ms"]) == {"total", *"DXABC"} and set(st["cs"]["saved_ms"]) == {"B", "C", "total"}
        assert 0 < st["today"]["share"]["rows_share"] <= 1 and st["cs"]["share"]["in_l1"] <= st["cs"]["n"]
        assert ("probes" in st["today"]) == ("probes" in st["cs"]) == (name == first)
    assert set(rep["g2"][first]["store"]["cs"]["probes"]) == {f"{p}_{n}" for p in G.STORE_PROBES for n in ("n0", "nk")}
    assert len(poisoned) == 2 * len(G.WINDOWS)                     # each layout's DRAM scratch, before each window's store run
    # every x kept by a probe or a layout's base is freed before the next object's phase A (queue212's clash): the column-split base
    # before each store step, each probe object after its timing, each base after its store step
    assert dropped.count("SlabMoeCs") >= len(G.WINDOWS) * 2 + len(G.STORE_PROBES) * 2 and "SlabMoe" in dropped
    assert all(w["store"]["l1_left"] == [] for w in rep["g2"].values())


def test_moe_cs_finds_the_layers_files(tmp_path):
    """moe-cs: backbone/layer-XX and mtp/layer-00 under the cache's one identity directory; anything else refused."""
    import slab_check_cs as G
    ident = tmp_path / "abc"
    (ident / "backbone" / "layer-07").mkdir(parents=True)
    (ident / "manifest.json").write_text("{}")
    assert G.cs_layer_dir(tmp_path, 7) == ident / "backbone" / "layer-07"
    assert G.cs_layer_dir(tmp_path, "mtp") == ident / "mtp" / "layer-00"
    (tmp_path / "def").mkdir()
    (tmp_path / "def" / "manifest.json").write_text("{}")
    with pytest.raises(RuntimeError, match="one column-split cache identity"):
        G.cs_layer_dir(tmp_path, 0)


def test_moe_cs_oracle_quarters_sum_to_the_routed_output(monkeypatch):
    """oracle_quarters (one packed chip's experts at a time) gives each column-split chip's K quarter, and the four add up to the routed
    output: moe_cs.oracle on the same experts."""
    import slab_check as S
    import slab_check_cs as G
    from slab import moe_cs as CS
    g = torch.Generator().manual_seed(3)
    experts = {e: (torch.randn(2 * S.INTER, S.HIDDEN, generator=g) * 0.02, torch.randn(S.HIDDEN, S.INTER, generator=g) * 0.02)
               for e in range(512)}
    asked = []

    def device_experts(ttnn, w01, w2, chip, used):
        asked.append((chip, list(used)))
        return {e: experts[chip * 128 + e] for e in used}
    monkeypatch.setattr(S, "device_experts", device_experts)
    T = 4
    x = torch.randn(8, S.HIDDEN, generator=g)
    ind = torch.stack([torch.randperm(512, generator=g)[:10] for _ in range(8)])
    sc = torch.rand(8, 10, generator=g)
    q = G.oracle_quarters(None, x, ind, sc, T, "w01", "w2")
    for c in range(4):
        assert torch.allclose(q[c], CS.oracle(x, ind, sc, experts, chip=c, tokens=range(T)), atol=1e-5)
    assert torch.allclose(sum(q), CS.oracle(x, ind, sc, experts, tokens=range(T)), atol=1e-4)
    assert [c for c, _ in asked] == [0, 1, 2, 3] and all(max(u, default=0) < 128 for _, u in asked)
    assert sorted(c * 128 + e for c, u in asked for e in u) == sorted({int(e) for t in range(T) for e in ind[t]})


def test_moe_cs_verdict():
    import slab_check_cs as G
    good = {"finite": True, "pcc": 0.99998, "rel": 0.006}
    form = {"dispatch": {"equal": True}, "sum_vs_oracle": good, "chips_vs_oracle": [good] * 4, "ms": 0.3}
    rep = {"layers": {"0": {"demo_vs_oracle": good, "forms": {str(r): dict(form) for r, _ in G.CS_FORMS}}}}
    v = G.verdict_cs(rep)
    assert v["pass"] and v["oracle_gate"] and len(v["forms"]) == 3
    rep["layers"]["0"]["forms"]["32"] = dict(form, chips_vs_oracle=[good, good, good, {"finite": True, "pcc": 0.999, "rel": 0.05}])
    assert not G.verdict_cs(rep)["pass"]
    rep["layers"]["0"]["forms"]["32"] = dict(form, sum_vs_oracle={"finite": True, "pcc": 0.99998, "rel": 0.009})   # 1.5 x the demo's
    v = G.verdict_cs(rep)
    assert v["pass"] and not v["oracle_gate"]
    rep["layers"]["0"]["forms"]["32"] = dict(form, dispatch={"equal": False})
    assert not G.verdict_cs(rep)["pass"]
    assert not G.verdict_cs({"layers": {}})["pass"] and not G.verdict_cs({"error": "x", "layers": rep["layers"]})["pass"]


def test_moe_cs_engine_environment_passes_the_engines_checks(tmp_path, monkeypatch):
    """moe-cs's engine (moe_cs_environment, then engine_main.demo_environment) on the serving config's switches: the tap stays the slabs'
    only MoE hook and nothing refuses it; without moe_cs_environment's adjustment the engine refuses the tap (queue195's cs-real)."""
    import argparse
    import engine_main as E
    import slab_check_cs as G
    tree = os.environ.get("STRATA_TT_METAL")
    if not tree:
        pytest.skip("STRATA_TT_METAL names no patched tree (the demo hooks are read from it)")
    serving = ["--serve", "--hardware-profile", "tt-quietbox-2", "--cache-root", str(tmp_path), "--decode", "resident-mtp",
               "--prefill-slab", "2048,1024,512", "--prefill-moe", "slab", "--prefill-qsa", "slab", "--prefill-ple", "slab",
               "--prefill-gr", "slab"]

    def engine_ns():
        ens = E.build_parser().parse_args(serving)
        ens.resident_kcb_kb = 48                                  # (entry()'s default for resident-mtp)
        return ens
    monkeypatch.delitem(sys.modules, "ttnn", raising=False)
    saved = list(sys.path)
    try:
        env = {"STRATA_TT_METAL": tree}
        monkeypatch.setattr(E.os, "environ", env)
        ens = engine_ns()
        taps = G.moe_cs_environment(argparse.Namespace(cs_layers=[0, "mtp"], rows=2048), ens, env)
        assert taps == [0, G.MTP_TAP_INDEX] and env["SLAB_TAP_LAYER"] == "0,48" and ens.prefill_moe == "demo"
        E.demo_environment(ens)
        assert env["QWEN38_SLAB_MOE"] == "slab.moe_tap:routed_partial" and "QWEN38_SLAB_MOE_CHUNKS" not in env
        assert env["QWEN38_SLAB_QSA"] and env["QWEN38_SLAB_PLE"] and env["QWEN38_SLAB_GR"]   # the other drop-ins as served
        env = {"STRATA_TT_METAL": tree, "QWEN38_SLAB_MOE": "slab.moe_tap:routed_partial"}
        monkeypatch.setattr(E.os, "environ", env)
        with pytest.raises(SystemExit, match="already holds"):
            E.demo_environment(engine_ns())
    finally:
        sys.path[:] = saved
