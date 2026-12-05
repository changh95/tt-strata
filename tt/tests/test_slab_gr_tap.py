"""P1 RP2a step (a): the gated residual's CPU oracle and rounding models (tt/slab/gr_stats.py), the tap (tt/slab/gr_tap.py) on a fake
demo class, and slab_check's gr helpers. CPU only."""
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
sys.path.insert(0, str(TT / "tools"))
from slab import gr_stats as G          # noqa: E402
from slab import gr_tap as T            # noqa: E402


def demo_reference():
    """The demo's torch-only reference module (reference.py imports torch, math, dataclasses only), loaded by file path."""
    import paths
    f = paths.DEMO_DIR / "reference.py"
    if not f.exists():
        pytest.skip("the demo is not on this machine")
    spec = importlib.util.spec_from_file_location("qwen38_reference", f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                                  # (its dataclasses look their module up)
    spec.loader.exec_module(mod)
    return mod


def random_weights(g, scale=0.02):
    return (torch.randn(G.B * G.H, generator=g, dtype=torch.float64) * 0.1,
            torch.randn(G.RANK, G.B * G.H, generator=g, dtype=torch.float64) * scale,
            torch.randn(G.B * G.H, G.RANK, generator=g, dtype=torch.float64) * scale,
            torch.randn(G.B, G.B * G.H, generator=g, dtype=torch.float64) * scale)


def chips_of(residual):
    """[rows, 4 * 2560] -> per chip [4, rows, 640] branch-major, as the device holds it."""
    rows = residual.shape[0]
    x = residual.reshape(rows, G.B, 4, G.HL)                    # (row, branch, chip, local)
    return [x[:, :, c, :].permute(1, 0, 2).contiguous() for c in range(4)]


def test_the_oracle_on_the_device_layout_is_the_demos_reference_math():
    ref = demo_reference()
    g = torch.Generator().manual_seed(5)
    norm, down, up, inject = random_weights(g)
    rows = 6
    residual = torch.randn(rows, G.B * G.H, generator=g, dtype=torch.float64) * 3
    block_ref, normalized = ref.gated_residual_read(residual, norm, down, up, G.B, G.H, G.EPS)
    y = torch.randn(rows, G.H, generator=g, dtype=torch.float64)
    out_ref = ref.gated_residual_write(y, residual, normalized, inject, G.B, G.H)
    w = G.prepare(norm, down, up, inject)
    r = chips_of(residual)
    got = G.read(r, w)
    # (the reference's RMS norm runs in float32, reference.py:26-37: agreement to float32, a wrong layout is off by O(1))
    block = torch.cat(got["block"], dim=1)                       # chips own consecutive 640-column slices of the hidden
    assert G.stats(block, block_ref)["rel"] < 1e-6
    coef = 2 * torch.sigmoid(torch.nn.functional.linear(normalized, inject) / G.B)
    assert G.stats(got["inj"], coef)["rel"] < 1e-6
    out = G.write(r, [y[:, c * G.HL:(c + 1) * G.HL] for c in range(4)], got["inj"])
    out_full = torch.stack([o.permute(1, 0, 2) for o in out], dim=2).reshape(rows, G.B * G.H)
    assert G.stats(out_full, out_ref)["rel"] < 1e-6


def test_the_rounding_models_bracket_the_oracle():
    g = torch.Generator().manual_seed(7)
    w = G.prepare(*random_weights(g))
    r = [x.to(torch.bfloat16).double() for x in chips_of(torch.randn(64, G.B * G.H, generator=g, dtype=torch.float64) * 3)]
    oracle = G.read(r, w)
    none = G.read(r, w, frozenset())
    assert all(torch.equal(a, b) for a, b in zip(none["block"], oracle["block"]))
    err = {}
    for name, rd in (("demo", G.DEMO), ("floor", G.FLOOR), *((k, frozenset({k})) for k in G.ROUNDINGS)):
        m = G.read(r, w, rd)
        err[name] = max(G.stats(a, b)["rel"] for a, b in zip(m["block"], oracle["block"]))
        assert all(torch.equal(x, x.to(torch.bfloat16).double()) for x in m["block"]) == ("out" in rd)
    assert err["floor"] < err["demo"] and 0 < err["floor"] < 0.01 and err["demo"] < 0.05
    assert err["update"] == 0.0                                  # a write rounding: the read does not see it
    assert G.WHERE.keys() == set(G.ROUNDINGS)


def test_our_model_sits_near_the_floor():
    """ours_read / ours_write (our kernels' float32 arithmetic, one BF16 rounding per output, n in fp32 for the gate): near the
    outputs-only floor, well under the demo's rounding model."""
    g = torch.Generator().manual_seed(11)
    w = G.prepare(*random_weights(g))
    r = [x.to(torch.bfloat16).double() for x in chips_of(torch.randn(64, G.B * G.H, generator=g, dtype=torch.float64) * 3)]
    oracle = G.read(r, w)
    ours = G.ours_read(r, w)
    rel = lambda m: max(G.stats(a, b)["rel"] for a, b in zip(m["block"], oracle["block"]))      # noqa: E731
    floor, demo = rel(G.read(r, w, G.FLOOR)), rel(G.read(r, w, G.DEMO))
    assert floor <= rel(ours) < 1.2 * floor < demo
    assert all(torch.equal(x, x.to(torch.bfloat16).double()) for x in ours["block"] + ours["n"])
    # the injection: fp32, no rounding of its own (its logits come from the BF16 n through the down matmul, as the demo's do)
    assert G.stats(ours["inj"], oracle["inj"])["rel"] < min(1e-3, G.stats(G.read(r, w, G.DEMO)["inj"], oracle["inj"])["rel"])
    y = [torch.randn(64, G.HL, generator=g, dtype=torch.float64).to(torch.bfloat16).double() for _ in r]
    want = G.write(r, y, oracle["inj"])
    got = G.ours_write(r, y, ours["inj"])
    demo = G.write(r, y, oracle["inj"], G.DEMO)
    assert max(G.stats(a, b)["rel"] for a, b in zip(got, want)) <= max(G.stats(a, b)["rel"] for a, b in zip(demo, want))


def test_compare_ours_and_its_verdict():
    """compare_ours / verdict_ours (step (b)): our model's outputs as 'ours' next to the demo's rounding model as 'the demo' pass; a
    broken kernel (a row tile swapped) fails on both the accuracy and the kernel rule."""
    g = torch.Generator().manual_seed(13)
    w = G.prepare(*random_weights(g))
    r = [x.to(torch.bfloat16).double() for x in chips_of(torch.randn(64, G.B * G.H, generator=g, dtype=torch.float64) * 3)]
    y = [torch.randn(64, G.HL, generator=g, dtype=torch.float64).to(torch.bfloat16).double() for _ in r]
    demo = G.read(r, w, G.DEMO)
    f = lambda xs: [x.float() for x in xs]                       # noqa: E731
    dev = {"res_in": f(r), "blk_in": f(y), "blk_out": f(demo["block"]), "inj": [demo["inj"].float() for _ in r],
           "res_out": f(G.write(r, y, demo["inj"], G.DEMO))}
    m = G.ours_read(r, w)
    ours = {"blk_out": f(m["block"]), "inj": [m["inj"].float() for _ in r], "res_out": f(G.ours_write(r, y, m["inj"]))}
    rep = G.compare_ours(dev, ours, w)
    v = G.verdict_ours(rep)
    assert v["pass"] and v["accuracy"] and v["kernel"] and len(v["chips"]) == 12
    assert G.worst(rep["ours_vs_model"]["block"])["rel"] < 1e-6
    broken = dict(ours, blk_out=[torch.roll(x, 32, dims=0) for x in ours["blk_out"]])
    v = G.verdict_ours(G.compare_ours(dev, broken, w))
    assert not v["pass"] and not v["kernel"] and not v["accuracy"]


def fake_dev(r, w, rows_cut=None):
    """What the device would have returned with exact math, as float32 (the tap's to_torch(...).float())."""
    o = G.read(r, w)
    y = [torch.randn(r[0].shape[1], G.HL, dtype=torch.float64) for _ in r]
    out = G.write(r, y, o["inj"])
    f = lambda xs: [x.float() for x in xs]                       # noqa: E731
    return {"res_in": f(r), "blk_out": f(o["block"]), "inj": [o["inj"].float() for _ in r], "blk_in": f(y), "res_out": f(out)}


def test_compare_reports_the_demo_against_the_oracle_and_the_models():
    g = torch.Generator().manual_seed(9)
    w = G.prepare(*random_weights(g))
    r = [x.to(torch.bfloat16).double() for x in chips_of(torch.randn(32, G.B * G.H, generator=g, dtype=torch.float64) * 2)]
    rep = G.compare(fake_dev(r, w), w)
    assert rep["rows"] == 32 and rep["inj_replicated"]
    assert all(c["pcc"] > 0.9999999 and c["rel"] < 1e-6 for c in rep["demo_vs_oracle"]["block"])     # float32 of the exact values
    assert set(rep["models"]) == {"demo", "floor", "ours", *(f"only_{k}" for k in G.ROUNDINGS if k != "out")}
    assert G.worst(rep["models"]["demo"]["block_vs_oracle"])["rel"] > G.worst(rep["models"]["floor"]["block_vs_oracle"])["rel"]
    assert len(rep["models"]["demo"]["res_out_vs_oracle"]) == 4
    cut = G.compare(fake_dev(r, w), w, rows=16)
    assert cut["rows"] == 16


class FakeT:
    def __init__(self, shape, tag):
        self.shape, self.tag = list(shape), tag

    def device(self):
        return "mesh"


def fake_ttnn():
    calls = []
    t = types.SimpleNamespace(DRAM_MEMORY_CONFIG="DRAM", calls=calls, capture=[False], tracing=[False])
    t.is_trace_capture_active = lambda mesh: mesh == "mesh" and t.tracing[0]
    t.clone = lambda x, memory_config=None: (calls.append(("clone", x.tag)), FakeT(x.shape, "copy-of-" + x.tag))[1]
    t.copy = lambda src, dst: calls.append(("copy", src.tag, dst.tag))
    t.deallocate = lambda x: calls.append(("free", x.tag))
    t.graph = types.SimpleNamespace(is_graph_capture_active=lambda: t.capture[0])
    return t


def fake_demo():
    class Qwen38TTNNGatedResidual:
        def __init__(self, layer, block, namespace="backbone"):
            self.weights = types.SimpleNamespace(layer_index=layer, block=block, namespace=namespace)
            # gr_write's per-instance write_rows (demo fused/gr_write/__init__.py:139-147): a slab goes back to the class method
            self.write_rows = lambda b, s: type(self).write_rows(self, b, s) if s.residual.shape[2] > 32 else "fused"

        def read_rows(self, residual_rows, *, flat_views=False):
            rows = residual_rows.shape[2]
            return FakeT([1, 1, rows, 640], "block"), types.SimpleNamespace(residual=residual_rows, injection=FakeT([1, 1, rows, 4], "inj"))

        def write_rows(self, block_rows, state):
            return FakeT(state.residual.shape, "out")
    mod = types.SimpleNamespace(Qwen38TTNNGatedResidual=Qwen38TTNNGatedResidual)
    return Qwen38TTNNGatedResidual, (lambda name: mod)


def test_the_tap_keeps_the_chosen_slab_reads_and_writes_and_nothing_else(monkeypatch):
    monkeypatch.setenv("SLAB_TAP_GR_LAYERS", "0,23,mtp")
    monkeypatch.setenv("SLAB_TAP_ROWS", "2048")
    tt = fake_ttnn()
    cls, imp = fake_demo()
    orig_read = cls.read_rows
    T.TAP.clear()
    T.INSTALLED.clear()
    info = T.install(imp, tt)
    assert info["installed"] == ["Qwen38TTNNGatedResidual.read_rows", "Qwen38TTNNGatedResidual.write_rows"]
    assert T.install(imp, tt) is info                            # once
    try:
        for layer, block, ns_, rows in ((23, "attn", "backbone", 2048), (23, "mlp", "backbone", 2048), (5, "attn", "backbone", 2048),
                                        (0, "attn", "mtp", 2048), (0, "attn", "mtp", 1024), (0, "attn", "backbone", 1024),
                                        (0, "mlp", "backbone", 32)):
            m = cls(layer, block, ns_)
            res = FakeT([1, 4, rows, 640], "res")
            blk, state = m.read_rows(res)
            out = m.write_rows(blk, state)
            assert out == "fused" if rows <= 32 else out.tag == "out"
        assert set(T.TAP) == {(23, "attn"), (23, "mlp"), ("mtp", "attn")}
        e = T.TAP[(23, "attn")]
        assert set(e) >= {"res_in", "blk_out", "inj", "blk_in", "res_out", "module"} and e["reads"] == 1 and e["writes"] == 1
        clones = [c for c in tt.calls if c[0] == "clone"]
        assert len(clones) == 15                                  # 5 buffers x 3 blocks, once each
        n = len(tt.calls)
        tt.capture[0] = True                                      # a NO_DISPATCH graph capture: nothing kept
        m = cls(23, "attn")
        m.read_rows(FakeT([1, 4, 2048, 640], "res"))
        assert len(tt.calls) == n
    finally:
        monkeypatch.setitem(sys.modules, "ttnn", tt)
        T.release()
        T.uninstall()
    assert not T.TAP and cls.read_rows is orig_read and not T.INSTALLED
    assert len([c for c in tt.calls if c[0] == "free"]) == 15


def test_the_tap_warms_ours_once_a_block_after_its_first_eager_write(monkeypatch):
    """WARM runs once per (layer, block), after its first write, with the module and the kept copies, never under a trace capture
    (incident 2026-12-05: ours must be built before the engine's captures, as in serving)."""
    monkeypatch.setenv("SLAB_TAP_GR_LAYERS", "23")
    monkeypatch.setenv("SLAB_TAP_ROWS", "2048")
    tt = fake_ttnn()
    cls, imp = fake_demo()
    seen = []
    T.TAP.clear()
    T.INSTALLED.clear()
    T.install(imp, tt)
    T.WARM.append(lambda module, key, entry: seen.append((key, module.weights.block, sorted(n for n in entry if n in
                                                                                         (*T.NAMES["read"], *T.NAMES["write"])))))
    try:
        attn, mlp = cls(23, "attn"), cls(23, "mlp")
        for m in (attn, attn):                                     # the first write warms; the second does not
            blk, state = m.read_rows(FakeT([1, 4, 2048, 640], "res"))
            m.write_rows(blk, state)
        tt.tracing[0] = True                                      # mlp's first write under a trace capture: no warm
        blk, state = mlp.read_rows(FakeT([1, 4, 2048, 640], "res"))
        mlp.write_rows(blk, state)
        tt.tracing[0] = False
        blk, state = mlp.read_rows(FakeT([1, 4, 2048, 640], "res"))
        mlp.write_rows(blk, state)                                # nor later: only a block's first write may warm
        assert seen == [((23, "attn"), "attn", sorted((*T.NAMES["read"], *T.NAMES["write"])))]
    finally:
        monkeypatch.setitem(sys.modules, "ttnn", tt)
        T.release()
        T.uninstall()
    assert not T.WARM and not T.INSTALLED


def test_slab_check_gr_helpers():
    import slab_check as S
    from slab import gr as GRM
    assert S.gr_variant("") == {} and S.gr_variant(" partials=allreduce ") == {"PARTIALS": "allreduce"}
    for bad in ("PARTIALS=other", "OTHER=1", "partials", "SIGMOID=approx"):
        with pytest.raises(Exception):
            S.gr_variant(bad)
    assert S.gr_reference_layout() == GRM.REFERENCE_LAYOUT                       # no variant: the layout that served before
    import unittest.mock as um
    with um.patch.object(GRM, "PARTIALS", "allreduce"):
        assert S.gr_reference_layout() == GRM.LAYOUT                             # a variant: the same layout without its switches
    assert S.gr_layers("0,23,47") == [0, 23, 47] and S.gr_layers("mtp") == ["mtp"] and S.gr_layers("0,mtp") == [0, "mtp"]
    for bad in ("", "48", "-1", "3,3", "x", "mtp,mtp"):
        with pytest.raises(Exception):
            S.gr_layers(bad)
    g = torch.Generator().manual_seed(11)
    w = G.prepare(*random_weights(g))
    r = [x.to(torch.bfloat16).double() for x in chips_of(torch.randn(32, G.B * G.H, generator=g, dtype=torch.float64))]
    dev = fake_dev(r, w)
    rep = S.analyze_gr(dev, w)
    assert rep["contract"] == {"pass": True, "shapes": True, "finite": True, "inj_replicated": True}
    summ = S.gr_summary(rep)
    assert summ["demo_block"][1] < 1e-6 and {"model_demo_block", "model_floor_block", "write_alone"} <= set(summ)
    dev["blk_out"][2][0, 0] = float("nan")
    assert not S.analyze_gr(dev, w)["contract"]["pass"]


def test_the_weights_read_back_never_frees_the_modules_own_tensor():
    import slab_check as S
    freed, made = [], []

    class W:
        def __init__(self, shape, layout, addr):
            self.data, self.layout, self.addr = torch.zeros(shape), layout, addr

        def memory_config(self):
            return types.SimpleNamespace(memory_layout=self.layout)

        def buffer_address(self):
            return self.addr
    t = types.SimpleNamespace(DRAM_MEMORY_CONFIG="DRAM", TensorMemoryLayout=types.SimpleNamespace(INTERLEAVED="I", WIDTH_SHARDED="W"))

    def to_mc(x, mc):
        y = W(tuple(x.data.shape), "I", x.addr + 1000)
        made.append(y)
        return y
    t.to_memory_config = to_mc
    t.get_device_tensors = lambda x: [x.data] * 4
    t.to_torch = lambda d: d
    t.deallocate = freed.append
    weights = types.SimpleNamespace(norm_scale=W((1, 4, 1, 640), "I", 1), down_inject=W((1, 1, 2560, 384), "W", 2),
                                    up=W((1, 1, 384, 2560), "W", 3))
    w = S.read_gr_weights(t, types.SimpleNamespace(weights=weights))
    assert len(w) == 4 and w[0]["s"].shape == (4, 640) and w[0]["down_inject"].shape == (2560, 384) and w[0]["up"].shape == (384, 2560)
    assert freed == made and len(made) == 2                       # the two sharded weights' copies only


def test_the_gr_mode_end_to_end_on_a_fake_engine(monkeypatch, tmp_path):
    """slab_check.run_gr on a fake engine: the tap goes in at the environment check, two requests run every layer's slab read and
    write through the wrapped class (the fake demo computes them with gr_stats' exact math on random weights), the copies and the
    weights come back per chip, the analysis and the contract run, the tap is released and uninstalled, the engine closed."""
    import slab_check as S
    import engine_demo
    import engine_main as M
    rows = 64
    g = torch.Generator().manual_seed(13)
    w_layers = {(layer, block): G.prepare(*random_weights(g)) for layer in range(48) for block in ("attn", "mlp")}

    class Dev:                                                     # a mesh tensor: per chip torch data, a memory layout
        def __init__(self, chips, layout="I"):
            self.chips, self.layout = chips, layout
            self.shape = list(chips[0].shape)

        def memory_config(self):
            return types.SimpleNamespace(memory_layout=self.layout)

        def buffer_address(self):
            return id(self)

        def device(self):
            return "mesh"
    calls = []
    t = types.ModuleType("ttnn")
    t.is_trace_capture_active = lambda mesh: False
    t.DRAM_MEMORY_CONFIG = "DRAM"
    t.TensorMemoryLayout = types.SimpleNamespace(INTERLEAVED="I", WIDTH_SHARDED="W")
    t.clone = lambda x, memory_config=None: Dev([c.clone() for c in x.chips])
    t.copy = lambda src, dst: [d.copy_(s) for s, d in zip(src.chips, dst.chips)]
    t.deallocate = lambda x: calls.append("free")
    t.graph = types.SimpleNamespace(is_graph_capture_active=lambda: False)
    t.get_device_tensors = lambda x: x.chips
    t.to_torch = lambda d: d
    t.to_memory_config = lambda x, mc: Dev(x.chips)

    class GR:
        def __init__(self, layer, block):
            self.weights = types.SimpleNamespace(layer_index=layer, block=block, namespace="backbone")
            w = w_layers[(layer, block)]
            self.weights.norm_scale = Dev([x["s"].float().reshape(1, 4, 1, 640) for x in w])
            self.weights.down_inject = Dev([x["down_inject"].to(torch.bfloat16).reshape(1, 1, 2560, 384) for x in w], "W")
            self.weights.up = Dev([x["up"].to(torch.bfloat16).reshape(1, 1, 384, 2560) for x in w], "W")
            self._w = [G.host_weights(a, b, c) for a, b, c in zip(self.weights.norm_scale.chips, self.weights.down_inject.chips,
                                                                   self.weights.up.chips)]      # what the device holds

        def read_rows(self, residual_rows, *, flat_views=False):
            o = G.read([c[0].double() for c in residual_rows.chips], self._w, G.DEMO)
            blk = Dev([b.float()[None, None] for b in o["block"]])
            inj = Dev([o["inj"].float()[None, None] for _ in range(4)])
            return blk, types.SimpleNamespace(residual=residual_rows, injection=inj)

        def write_rows(self, block_rows, state):
            out = G.write([c[0].double() for c in state.residual.chips], [b[0, 0].double() for b in block_rows.chips],
                          state.injection.chips[0][0, 0].double(), G.DEMO)
            return Dev([o.float()[None] for o in out])
    demo_gr = types.ModuleType("models.demos.blackhole.qwen38_flash_next.ttnn.gr")
    demo_gr.Qwen38TTNNGatedResidual = GR
    monkeypatch.setitem(sys.modules, "ttnn", t)
    monkeypatch.setitem(sys.modules, "models.demos.blackhole.qwen38_flash_next.ttnn.gr", demo_gr)
    allowed = []
    warm_pass = [False]
    mesh = types.SimpleNamespace(set_program_cache_misses_allowed=allowed.append)
    modules = [GR(layer, block) for layer in range(48) for block in ("attn", "mlp")]

    class Backend:
        def __init__(self, ens):
            self.session = types.SimpleNamespace(chain=types.SimpleNamespace(mesh=mesh, misses_forbidden=True))
            self.closed = False

        def start(self, log):
            engine_demo.DeviceRuntime._check_env(object())           # the engine's environment check, then the tap
            if warm_pass[0]:
                self.slab()                                          # the warm pass: every layer's slab, eagerly
            return {"replay": "pass"}

        def slab(self):
            res = Dev([torch.randn(1, 4, rows, 640, generator=g).to(torch.bfloat16).float() for _ in range(4)])
            for m in modules:                                        # every layer's slab read and write, attn then mlp
                blk, state = m.read_rows(res)
                res = m.write_rows(Dev([torch.randn(1, 1, rows, 640, generator=g).to(torch.bfloat16).float() for _ in range(4)]), state)

        def generate(self, req, hooks):
            self.slab()
            return types.SimpleNamespace(finish="length")

        def close(self):
            self.closed = True
            return []
    monkeypatch.setattr(engine_demo.DeviceRuntime, "_check_env", lambda self: None)
    monkeypatch.setattr(engine_demo, "DemoBackend", Backend)
    monkeypatch.setattr(M, "pin_cpus", lambda ens: None)
    monkeypatch.setattr(M, "demo_environment", lambda ens: None)
    ids = tmp_path / "prompts.jsonl"
    ids.write_text('{"name": "a", "ids": [1, 2, 3, 4]}\n{"name": "b", "ids": [5, 6, 7]}\n')
    ns = types.SimpleNamespace(gr_layers=[0, 23], rows=rows, prompt_ids=str(ids), p0_prompt_name="a", p0_tokens=2560, prompt_name="b",
                               engine_argv=[], gr_ours=False, gr_programs=False, reps=2)
    T.TAP.clear()
    T.INSTALLED.clear()
    rep = S.run_gr(ns, types.SimpleNamespace(), lambda m: None)
    assert "error" not in rep and rep["installed"] == ["GR.read_rows", "GR.write_rows"]
    assert rep["verdict_contract"]["pass"] and set(rep["p0"]) == {"0:attn", "0:mlp", "23:attn", "23:mlp"}
    for name in ("p0", "last"):
        for tag, a in rep[name].items():
            s = rep["summary"][name][tag]
            assert a["rows"] == rows and s["model_demo_vs_demo_block"][1] < 1e-6       # the fake demo is the demo model
            assert s["demo_block"][1] > s["model_floor_block"][1]
    assert rep["tap"]["0:attn"] == {"reads": 2, "writes": 2} and not T.TAP and not T.INSTALLED and rep["close_errors"] == []
    warm_pass[0] = True                                            # from here the engine's start runs a warm pass, as the real one
    assert engine_demo.DeviceRuntime._check_env is not None and allowed[-1] is False          # the engine's own state back
    assert "warmed" not in rep                                    # the tap alone: ours neither warmed nor run
    # --gr-ours: the plumbing, with "ours" (both layouts) standing in as the demo's own outputs (equal to the demo: accurate, repeatable)
    warms = []
    monkeypatch.setattr(S, "warm_ours_gr", lambda ttnn, entry, key: (warms.append(key), key)[1])
    monkeypatch.setattr(S, "run_ours_gr", lambda ttnn, entry, layout=None, projections=None, **_: {
        k: v for k, v in S.read_gr_tap(ttnn, entry).items() if k in ("blk_out", "inj", "res_out")})
    ms = {"ours_read": 0.8, "ours_write": 0.06, "copy_read": 0.84, "copy_write": 0.06, "old_read": 0.9, "old_write": 0.11,
          "demo_read": 1.1, "demo_write": 0.15}
    monkeypatch.setattr(S, "time_gr", lambda *a, **k: dict(ms))
    T.TAP.clear()
    T.INSTALLED.clear()
    rep = S.run_gr(types.SimpleNamespace(**{**vars(ns), "gr_ours": True}), types.SimpleNamespace(), lambda m: None)
    assert "error" not in rep and rep["verdict_gr"]["pass"] and rep["verdict_repeat"]["pass"] and rep["verdict_layouts"]["pass"]
    assert rep["verdict_projections"]["pass"]
    assert rep["warmed"] == ["0:attn", "0:mlp", "23:attn", "23:mlp"] and len(warms) == 4      # in the engine's warm, once a block
    assert rep["verdict_speed"]["pass"] and rep["verdict_speed"]["cases"]["p0 0:attn"]["saved_ms_a_slab"] == pytest.approx(14.4)
    assert rep["verdict_speed"]["cases"]["p0 0:attn"]["projections_saved_ms_a_slab"] == pytest.approx(3.84)
    s = rep["summary"]["p0"]["0:attn"]["ours"]
    assert s["verdict"] and s["repeat"] and s["layouts_equal"] and s["ms"] == ms and s["vs_demo_block"][1] == 0
    # a layout that moves a bit, or a slower one, fails its verdict
    monkeypatch.setattr(S, "run_ours_gr", lambda ttnn, entry, layout=None, projections=None, **_: {
        k: (v if layout is None or k != "res_out" else [x + 2.0 ** -6 for x in v])
        for k, v in S.read_gr_tap(ttnn, entry).items() if k in ("blk_out", "inj", "res_out")})
    monkeypatch.setattr(S, "time_gr", lambda *a, **k: {**ms, "ours_read": 0.95})
    T.TAP.clear()
    T.INSTALLED.clear()
    rep = S.run_gr(types.SimpleNamespace(**{**vars(ns), "gr_ours": True}), types.SimpleNamespace(), lambda m: None)
    assert not rep["verdict_layouts"]["pass"] and not rep["verdict_speed"]["pass"] and rep["verdict_gr"]["pass"]
    assert rep["verdict_projections"]["pass"]                         # (only layout 0 moved a bit here)
    # projections that move a bit, or a read no faster than with the copying projections, fail theirs
    monkeypatch.setattr(S, "run_ours_gr", lambda ttnn, entry, layout=None, projections=None, **_: {
        k: (v if projections is None or layout == 0 or k != "blk_out" else [x + 2.0 ** -6 for x in v])
        for k, v in S.read_gr_tap(ttnn, entry).items() if k in ("blk_out", "inj", "res_out")})
    monkeypatch.setattr(S, "time_gr", lambda *a, **k: {**ms, "copy_read": 0.79})
    T.TAP.clear()
    T.INSTALLED.clear()
    rep = S.run_gr(types.SimpleNamespace(**{**vars(ns), "gr_ours": True}), types.SimpleNamespace(), lambda m: None)
    assert not rep["verdict_projections"]["pass"] and rep["verdict_layouts"]["pass"] and not rep["verdict_speed"]["pass"]
    # a block never warmed (its first write under a trace capture) is not run, and fails the verdicts
    monkeypatch.setattr(t, "is_trace_capture_active", lambda mesh: True)
    T.TAP.clear()
    T.INSTALLED.clear()
    rep = S.run_gr(types.SimpleNamespace(**{**vars(ns), "gr_ours": True}), types.SimpleNamespace(), lambda m: None)
    assert rep["warmed"] == [] and rep["p0"]["0:attn"]["not_warmed"] and "ours" not in rep["p0"]["0:attn"]
    assert not rep["verdict_gr"]["pass"] and not rep["verdict_layouts"]["pass"] and not rep["verdict_speed"]["pass"]
    monkeypatch.setattr(t, "is_trace_capture_active", lambda mesh: False)
    # nor one first seen after the engine's start (a request's slab, after the captures): it is named, not warmed
    warm_pass[0] = False
    T.TAP.clear()
    T.INSTALLED.clear()
    rep = S.run_gr(types.SimpleNamespace(**{**vars(ns), "gr_ours": True}), types.SimpleNamespace(), lambda m: None)
    assert rep["warmed"] == [] and rep["late"] == ["0:attn", "0:mlp", "23:attn", "23:mlp"] and not rep["verdict_layouts"]["pass"]
    warm_pass[0] = True
    # --gr-programs: the breakdown lands next to each tapped read
    monkeypatch.setattr(S, "time_gr_programs", lambda ttnn, mesh, entry, reps, log, guard, what: {"ms": {"gate": 0.2}, "what": what})
    T.TAP.clear()
    T.INSTALLED.clear()
    rep = S.run_gr(types.SimpleNamespace(**{**vars(ns), "gr_programs": True}), types.SimpleNamespace(), lambda m: None)
    assert "error" not in rep and rep["p0"]["0:attn"]["programs"] == {"ms": {"gate": 0.2}, "what": "p0 0:attn"}
    T.TAP.clear()
    ns.gr_layers = [0, 50]                                         # a layer the engine has not: the tap names it
    T.TAP.clear()
    with pytest.raises(Exception):
        S.gr_layers("0,50")
    rep = S.run_gr(types.SimpleNamespace(**{**vars(ns), "gr_layers": [0, 47]}), types.SimpleNamespace(), lambda m: None)
    assert "error" not in rep
