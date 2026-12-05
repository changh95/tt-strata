"""tt/tools/slab_check.py (P1 RP1) without a device: the comparison statistics, the exit verdict, and the synthetic case (distinct top-10
over the uploaded experts only, the hot expert's rows) with the work lists and mirror it feeds."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
sys.path.insert(0, str(TT / "tools"))
import slab_check as S  # noqa: E402
from slab import moe_plan as P  # noqa: E402
from slab import moe_work as W  # noqa: E402


def test_stats_and_verdict():
    a = torch.randn(64, 32)
    s = S.stats(a, a)
    assert s["finite"] and s["pcc"] == pytest.approx(1.0) and s["rel"] == 0.0
    noisy = S.stats(a + 1e-3 * torch.randn(64, 32), a)
    assert 0.9999 < noisy["pcc"] < 1.0 and 0 < noisy["rel"] < 1e-2
    assert not S.stats(torch.full((4,), float("nan")), a[0, :4])["finite"]
    ok = {"vs_demo": {"finite": True, "pcc": 0.99995, "rel": 0.005}}
    bad = {"vs_demo": {"finite": True, "pcc": 0.9995, "rel": 0.005}}
    assert S.verdict([ok, ok], "vs_demo")["pass"]
    assert not S.verdict([ok, bad], "vs_demo")["pass"]
    assert not S.verdict([{}], "vs_demo")["pass"]


def test_synthetic_case_routes_only_to_uploaded_experts():
    x, ind, sc, experts = S.synthetic_case(rows=256, E=4, hot=80, seed=3)
    assert x.shape == (256, 2560) and x.dtype == torch.bfloat16 and sc.dtype == torch.bfloat16
    assert all(len(set(r.tolist())) == 10 for r in ind)
    assert bool(((ind % 128) < 4).all())
    assert int((ind == 1).sum()) >= 80
    assert len(experts) == 4 and all(len(c) == 4 for c in experts)
    for chip in range(4):
        plan = W.build(ind, sc.float(), chip, 110)
        W.check_cover(plan)
    plan = W.build(ind, sc.float(), 0, 110)
    oracle = P.oracle_partial(x.float(), ind, sc.float(), experts[0], 0)
    mirror = W.mirror(plan, x, experts[0])
    assert S.stats(mirror["partial"], oracle)["rel"] < 1e-2


def test_the_tap_keeps_one_layers_inputs_and_the_demos_partial(monkeypatch):
    """slab/moe_tap.py: the demo's stream always runs and is returned; the tapped layer (by first-call order of the slab instances) is
    cloned once into DRAM (the eager warm pass) and copied on every call (so a captured trace refreshes it); other row counts, other
    layers and graph captures are left alone."""
    import types
    log = []
    fake = types.ModuleType("ttnn")
    fake.DRAM_MEMORY_CONFIG = "dram"
    capture = {"on": False}
    fake.graph = types.SimpleNamespace(is_graph_capture_active=lambda: capture["on"])
    fake.clone = lambda t, memory_config=None: log.append(("clone", t, memory_config)) or ("buf", t)
    fake.copy = lambda src, dst: log.append(("copy", src, dst))
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    from slab import moe_tap
    monkeypatch.setattr(moe_tap, "TAP", {})
    monkeypatch.setattr(moe_tap, "_ORDER", {})
    monkeypatch.setenv("SLAB_TAP_LAYER", "1")
    monkeypatch.setenv("SLAB_TAP_ROWS", "2048")

    class Moe:
        def __init__(self, name):
            self.name = name

        def _routed_partial_stream(self, x, routing, w01, w2):
            return f"partial-{self.name}"
    layers = [Moe(f"L{i}") for i in range(3)]
    x = types.SimpleNamespace(shape=(1, 1, 2048, 2560))
    routing = types.SimpleNamespace(scores="s", indices="i")
    for _ in range(2):                                       # the warm pass, then the capture
        for m in layers:
            assert moe_tap.routed_partial(m, x, routing, "w01", "w2") == f"partial-{m.name}"
    tap = moe_tap.TAP
    assert tap["layer"] == 1 and tap["moe"] is layers[1] and tap["calls"] == 2 and tap["instances"] == 3
    assert [e[0] for e in log].count("clone") == 4 and all(e[2] == "dram" for e in log if e[0] == "clone")
    assert [e[0] for e in log].count("copy") == 8
    n = len(log)
    small = types.SimpleNamespace(shape=(1, 1, 1024, 2560))
    assert moe_tap.routed_partial(Moe("other"), small, routing, "w01", "w2") == "partial-other"
    capture["on"] = True
    assert moe_tap.routed_partial(layers[1], x, routing, "w01", "w2") == "partial-L1"
    assert len(log) == n and tap["calls"] == 2


def test_the_tap_keeps_several_layers(monkeypatch):
    """SLAB_TAP_LAYER=0,2 (slab_check moe-cs: a backbone layer and the MTP layer's slab pass, by first-call order): TAPS holds each
    listed layer's copies, TAP the first's."""
    import types
    fake = types.ModuleType("ttnn")
    fake.DRAM_MEMORY_CONFIG = "dram"
    fake.graph = types.SimpleNamespace(is_graph_capture_active=lambda: False)
    fake.clone = lambda t, memory_config=None: ("buf", t)
    fake.copy = lambda src, dst: None
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    from slab import moe_tap
    monkeypatch.setattr(moe_tap, "TAP", {})
    monkeypatch.setattr(moe_tap, "TAPS", {})
    monkeypatch.setattr(moe_tap, "_ORDER", {})
    monkeypatch.setenv("SLAB_TAP_LAYER", "0,2")
    monkeypatch.setenv("SLAB_TAP_ROWS", "2048")

    class Moe:
        def _routed_partial_stream(self, x, routing, w01, w2):
            return "partial"
    layers = [Moe() for _ in range(3)]
    x = types.SimpleNamespace(shape=(1, 1, 2048, 2560))
    for _ in range(2):
        for i, m in enumerate(layers):
            moe_tap.routed_partial(m, x, types.SimpleNamespace(scores="s", indices="i"), f"w01-{i}", "w2")
    assert set(moe_tap.TAPS) == {0, 2} and moe_tap.TAPS[0] is moe_tap.TAP
    assert moe_tap.TAP["layer"] == 0 and moe_tap.TAPS[2]["layer"] == 2 and moe_tap.TAPS[2]["moe"] is layers[2]
    assert moe_tap.TAPS[2]["w01"] == "w01-2" and moe_tap.TAPS[2]["calls"] == 2 and moe_tap.TAP["instances"] == 3


def test_the_hang_watchdog_names_the_step_and_exits(monkeypatch):
    import time
    import types
    fired, logs = [], []
    monkeypatch.setattr(S.os, "_exit", lambda code: fired.append(code))
    with S.bounded("a quick step", 5, logs.append):
        pass
    with S.bounded("a stuck step", 0.05, logs.append):
        time.sleep(0.3)
    assert fired == [S.HANG_EXIT] and len(logs) == 1 and "a stuck step" in logs[0]
    runs = []
    tt = types.SimpleNamespace(synchronize_device=lambda mesh: runs.append("sync"))
    moe = types.SimpleNamespace(run=lambda x, w01, w2, phases: runs.append(phases))
    out = S.first_run(tt, "mesh", moe, "x", "w01", "w2", logs.append)
    assert runs == ["X", "sync", "A", "sync", "B", "sync", "C", "sync"] and list(out) == ["X", "A", "B", "C"]
