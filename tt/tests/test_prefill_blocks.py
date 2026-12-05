"""tt/tools/prefill_blocks.py (RP0 D1): the labels recorded around the demo's calls, and the per-block split of a profiler CSV, on fakes."""
import importlib
import json
import os
import sys
import types

import pytest

import paths
import prefill_blocks as B


class Ids:
    """A device-op id counter: every fake op takes the next id, as ttnn's device operations do."""

    def __init__(self):
        self.n = 100

    def get(self):
        return self.n

    def op(self, k=1):
        self.n += k


def test_op_categories_and_runtime_ids():
    cats = {n: B.op_category(n) for n in ("MoEComputeDeviceOperation", "MatmulDeviceOperation", "AllGatherAsyncDeviceOperation",
                                          "ReduceScatterMinimalAsyncDeviceOperation", "SparseSDPAOperation", "ChunkGdnDeviceOperation",
                                          "SliceDeviceOperation", "TilizeWithValPaddingDeviceOperation", "DeepseekMoEFastReduceNCFusedDeviceOperation",
                                          "LayerNormPreAllGatherDeviceOperation", "BinaryNgDeviceOperation", "GenericOpDeviceOperation", "Foo")}
    assert cats == {"MoEComputeDeviceOperation": "moe_compute", "MatmulDeviceOperation": "matmul", "AllGatherAsyncDeviceOperation": "collective",
                    "ReduceScatterMinimalAsyncDeviceOperation": "collective", "SparseSDPAOperation": "attention", "ChunkGdnDeviceOperation": "attention",
                    "SliceDeviceOperation": "layout", "TilizeWithValPaddingDeviceOperation": "layout",
                    "DeepseekMoEFastReduceNCFusedDeviceOperation": "reduce", "LayerNormPreAllGatherDeviceOperation": "norm",
                    "BinaryNgDeviceOperation": "eltwise", "GenericOpDeviceOperation": "generic", "Foo": "other"}
    assert B.runtime_id(68364288) == 66762 and B.runtime_id((66762 << 10) | 3) == 66762 and B.runtime_id((1 << 31) | (5 << 10)) == 5


def fake_demo(ids):
    """Classes with the wrapped method names; each method dispatches a few fake ops."""
    class Gr:
        def read_rows(self, x):
            ids.op(2)
            return x, None

        def write_rows(self, x, st):
            ids.op(3)
            return x

    class Moe:
        def forward(self, x):
            ids.op(1)
            self._moe_compute()
            ids.op(4)                                  # the combine's ops are inside _routed_partial in the demo; here: moe.reduce
            return x

        def _moe_compute(self):
            ids.op(1)

    class Layer:
        def __init__(self, index):
            self.layer_index, self.attention_gr, self.mlp_gr, self.moe = index, Gr(), Gr(), Moe()

        def forward_chunk_generic(self, residual, generic_state, chunk_state, **kw):
            x, st = self.attention_gr.read_rows(residual)
            x = self.attention_gr.write_rows(x, st)
            y, st2 = self.mlp_gr.read_rows(x)
            y = self.moe.forward(y)
            ids.op(1)                                  # an op of the layer itself
            return self.mlp_gr.write_rows(y, st2)

    mods = {f"{B.PKG}.ttnn.layer": types.SimpleNamespace(Qwen38TTNNDecoderLayer=Layer),
            f"{B.PKG}.ttnn.gr": types.SimpleNamespace(Qwen38TTNNGatedResidual=Gr),
            f"{B.PKG}.ttnn.moe": types.SimpleNamespace(Qwen38TTNNMoE=Moe)}

    def import_module(name):
        if name not in mods:
            raise ImportError(name)
        return mods[name]
    return Layer, import_module


def fake_ttnn(ids):
    state = {"next_trace": 7}

    def begin(mesh, cq_id=0):
        state["next_trace"] += 1
        return state["next_trace"]

    def end(mesh, trace, cq_id=0):
        return None

    def execute(mesh, trace, cq_id=0, blocking=False):
        """execute_trace(mesh_device: ttnn.MeshDevice, trace_id: ttnn.MeshTraceId, *, cq_id: int = 0, blocking: bool = True) -> None"""
        return None
    return types.SimpleNamespace(begin_trace_capture=begin, end_trace_capture=end, _ttnn_execute_trace=execute, execute_trace=execute)


def test_the_labeler_records_nested_calls_roles_captures_and_replays():
    ids = Ids()
    Layer, imp = fake_demo(ids)
    tt = fake_ttnn(ids)
    lab = B.install(imp, tt, get_id=ids.get)
    assert "Qwen38TTNNDecoderLayer.forward_chunk_generic" in lab.installed and any("qsa" in m.lower() for m in lab.missing)
    trace = tt.begin_trace_capture(None)
    Layer(3).forward_chunk_generic("x", None, types.SimpleNamespace(rows=2048))
    tt.end_trace_capture(None, trace)
    lab.request = 1
    tt._ttnn_execute_trace(None, trace)
    tt._ttnn_execute_trace(None, trace)
    d = lab.dump()
    paths = [p for s, e, depth, p in d["intervals"]]
    assert "L3:r2048/gr.attn.read" in paths and "L3:r2048/gr.mlp.write" in paths and "L3:r2048/moe/moe.compute" in paths
    assert d["captures"] == [{"trace": 8, "start": 100, "end": ids.n}] and d["replays"] == [{"trace": 8, "request": 1}, {"trace": 8, "request": 1}]
    # the demo checks `_ttnn_execute_trace`'s doc for its blocking keyword (tools/resident_decode.py:167, 183-184): the wrapper keeps it
    import inspect
    first = lambda f: inspect.getdoc(f).splitlines()[0]                # noqa: E731
    assert first(tt._ttnn_execute_trace) == first(tt._ttnn_execute_trace.__wrapped__) and "blocking: bool" in first(tt._ttnn_execute_trace)
    assert tt.execute_trace is tt._ttnn_execute_trace
    assert B.trace_rows(d) == {8: 2048}
    # the innermost label of every id of the capture
    idx = B.IntervalIndex(d["intervals"])
    labels = [idx.label(i) for i in range(100, ids.n)]
    assert labels[:2] == ["L3:r2048/gr.attn.read"] * 2 and labels[5:7] == ["L3:r2048/gr.mlp.read"] * 2
    assert labels[7] == "L3:r2048/moe" and labels[8] == "L3:r2048/moe/moe.compute" and labels[13] == "L3:r2048"
    assert [B.block_of(l) for l in labels] == ["hc"] * 7 + ["moe.reduce", "moe.compute"] + ["moe.reduce"] * 4 + ["layer.other"] + ["hc"] * 3
    assert idx.label(99) is None and idx.label(ids.n) is None and B.block_of(None) == "outside"
    # a caller that dispatches nothing but its callee's ops spans the same ids: the callee (deeper) is the innermost, in either record order
    for rec in ([[5, 9, 3, "L0:r2048/moe/moe.routed/moe.slab"], [5, 9, 2, "L0:r2048/moe/moe.routed"], [1, 12, 1, "L0:r2048/moe"]],
                [[1, 12, 1, "L0:r2048/moe"], [5, 9, 2, "L0:r2048/moe/moe.routed"], [5, 9, 3, "L0:r2048/moe/moe.routed/moe.slab"]]):
        tie = B.IntervalIndex(rec)
        assert [tie.label(i) for i in (4, 5, 8, 9)] == ["L0:r2048/moe", "L0:r2048/moe/moe.routed/moe.slab",
                                                        "L0:r2048/moe/moe.routed/moe.slab", "L0:r2048/moe"]
    # the serving drop-ins' own calls (RP1 slab MoE, RP3a slab QSA) are blocks of their own; what their callers do around them stays
    assert B.block_of("L3:r2048/moe/moe.routed/moe.slab") == "moe.slab" and B.block_of("L3:r2048/moe/moe.routed") == "moe.combine"
    assert B.block_of("L3:r2048/qsa/qsa.attention/qsa.slab") == "qsa.slab" and B.block_of("L3:r2048/qsa/qsa.attention") == "qsa.attention"
    assert B.BLOCK_ORDER.index("moe.slab") < B.BLOCK_ORDER.index("moe.compute") and "qsa.slab" in B.BLOCK_ORDER
    wrapped = {(c, m): lab for _mod, c, m, lab in B.WRAPS}
    assert wrapped[("Qwen38TTNNMoE", "_routed_partial_hook")] == "moe.slab" and wrapped[("Qwen38TTNNQSA", "_slab_qsa_hook_rows")] == "qsa.slab"
    assert wrapped[("Qwen38TTNNDecoderLayer", "_inject_ple_chunk_hook")] == "ple"            # the PLE on the chunk forms (--prefill-ple every)
    # the slab indexer hook (RP3b) and the demo's own selection behind it stay the indexer's block
    assert wrapped[("Qwen38TTNNQSA", "_slab_indexer_hook_rows")] == "qsa.indexer" == wrapped[("Qwen38TTNNQSA", "_sparse_indices_slab_demo")]


def test_analyze_splits_each_session_by_block_and_finds_the_requests_and_positions():
    ids = Ids()
    Layer, imp = fake_demo(ids)
    tt = fake_ttnn(ids)
    lab = B.install(imp, tt, get_id=ids.get)
    first = ids.n
    t2048 = tt.begin_trace_capture(None)
    Layer(0).forward_chunk_generic("x", None, types.SimpleNamespace(rows=2048))
    tt.end_trace_capture(None, t2048)
    mid = ids.n
    t512 = tt.begin_trace_capture(None)
    Layer(0).forward_chunk_generic("x", None, types.SimpleNamespace(rows=512))
    tt.end_trace_capture(None, t512)
    last = ids.n
    for req in (0, 1):                                 # each request: two 2048 slabs, then a 512 slab
        lab.request = req
        for t in (t2048, t2048, t512):
            tt._ttnn_execute_trace(None, t)
    labels = json.loads(json.dumps(lab.dump()))
    sessions = {}
    count = {}
    for t, lo, hi in ((t2048, first, mid), (t2048, first, mid), (t512, mid, last)) * 2:
        count[t] = count.get(t, 0) + 1
        sessions[(t, count[t])] = [(i, "MoEComputeDeviceOperation" if i in (first + 8, mid + 8) else "MatmulDeviceOperation", 1000 * (i - lo + 1), i)
                                   for i in range(lo, hi)]
    res = B.analyze_sessions(sessions, labels)
    s = res["sessions"]
    assert [(x["trace"], x["request"], x["position"], x["rows"]) for x in s] == [
        (t2048, 0, 0, 2048), (t2048, 0, 2048, 2048), (t512, 0, 4096, 512), (t2048, 1, 0, 2048), (t2048, 1, 2048, 2048), (t512, 1, 4096, 512)]
    one = s[0]
    assert one["labelled_share"] == 1.0 and one["ops"] == one["ops_captured"] == mid - first
    assert one["blocks"]["moe.compute"] == {"ms": 0.009, "ops": 1} and one["categories"]["moe_compute"]["ops"] == 1
    sm = B.summary(res)
    assert sm["request"] == 1 and sm["slabs"] == 2 and sm["slab_p0"]["position"] == 0 and sm["slab_last"]["position"] == 2048
    assert sm["slab_p0"]["complete"] and list(sm["slab_p0"]["blocks_ms"])[0] == "moe.compute"
    assert sm["complete_slabs"] == 2 and [x["position"] for x in sm["per_slab"]] == [0, 2048]
    # the profiler's buffers filled: request 1 kept part of its first slab only, request 0's second slab is partial -> request 0's
    # complete first slab is picked for both ends, the partial ones are only listed
    cut = {k: v for k, v in sessions.items() if k != (t2048, 3) and k != (t2048, 4)}
    cut[(t2048, 3)] = sessions[(t2048, 3)][:5]
    cut[(t2048, 2)] = sessions[(t2048, 2)][:5]
    sm = B.summary(B.analyze_sessions(cut, labels))
    assert sm["request"] == 0 and sm["complete_slabs"] == 1 and sm["slab_p0"]["position"] == sm["slab_last"]["position"] == 0
    assert sm["slab_p0"]["complete"] and [x["complete"] for x in sm["per_slab"]] == [True, False]


def test_read_sessions_takes_one_devices_trace_rows(tmp_path):
    p = tmp_path / "r.csv"
    head = "GLOBAL CALL COUNT,METAL TRACE ID,METAL TRACE REPLAY SESSION ID,DEVICE ID,OP NAME,DEVICE KERNEL DURATION [ns],DEVICE KERNEL START CYCLE"
    rows = [f"{(5 << 10) | 0},3,1,0,MatmulDeviceOperation,1500,10", f"{(5 << 10) | 1},3,1,1,MatmulDeviceOperation,1700,11",
            f"{(6 << 10) | 0},,,0,MatmulDeviceOperation,9,12", f"{(7 << 10) | 0},3,2,0,SliceDeviceOperation,200,13"]
    p.write_text("\n".join([head] + rows) + "\n")
    dev, sessions = B.read_sessions(p)
    assert dev == 0 and sessions == {(3, 1): [(5, "MatmulDeviceOperation", 1500, 10)], (3, 2): [(7, "SliceDeviceOperation", 200, 13)]}
    assert B.read_sessions(p, 1)[1] == {(3, 1): [(5, "MatmulDeviceOperation", 1700, 11)]}


@pytest.fixture
def forget_demo_oracles():
    """The demo's ttnn modules import its CPU oracle modules (`<demo>.tt.*`); tt/ref/ref_oracle.install refuses them imported unpatched
    (test_ref_a), so this test's imports are dropped again afterwards."""
    before = set(sys.modules)
    yield
    for name in [m for m in sys.modules if m not in before and (m == f"{B.PKG}.tt" or m.startswith(f"{B.PKG}.tt."))]:
        del sys.modules[name]


def test_every_wrapped_method_is_a_method_of_the_demo(forget_demo_oracles):
    """A demo update that renames a wrapped method would leave its ops unlabelled ("layer.other"): it fails here first."""
    pytest.importorskip("torch")
    if os.environ.get("TT_VISIBLE_DEVICES", None) != "":
        pytest.skip("importing the demo's ttnn modules needs TT_VISIBLE_DEVICES= (empty)")
    pytest.importorskip("ttnn")
    if not (paths.DEMO_DIR / "reference.py").exists():
        pytest.skip("the demo is not on this machine")
    if str(paths.TT_METAL) not in sys.path:
        sys.path.insert(0, str(paths.TT_METAL))
    bad = []
    for mod, cls, meth, _label in B.WRAPS:
        c = getattr(importlib.import_module(f"{B.PKG}.{mod}"), cls, None)
        f = None if c is None else c.__dict__.get(meth)
        if f is None or isinstance(f, (staticmethod, classmethod, property)):
            bad.append(f"{mod}.{cls}.{meth}")
    if bad and any(m.endswith("forward_chunk_rows") or m.endswith("forward_slab_rows") for m in bad) and len(bad) <= 2:
        pytest.skip(f"{paths.TT_METAL} lacks the MTP slab pass (tt/patches/p1-prefill-levers): {bad}")
    indexer_hook = {"ttnn.qsa.Qwen38TTNNQSA._sparse_indices_slab_demo", "ttnn.qsa.Qwen38TTNNQSA._slab_indexer_hook_rows"}
    if bad and set(bad) <= indexer_hook:
        pytest.skip(f"{paths.TT_METAL} lacks the slab indexer hook (tt/patches/p1-slab-indexer): {bad}")
    assert bad == []


def test_the_demos_runtime_check_still_passes_with_the_labels_installed(forget_demo_oracles, monkeypatch):
    """RP0 D1's first run died in the chain's runtime surface check (tools/resident_decode.py:183-184): the wrapped `_ttnn_execute_trace`
    had lost the binding's signature line. With the labels installed on the real ttnn the check passes."""
    pytest.importorskip("torch")
    if os.environ.get("TT_VISIBLE_DEVICES", None) != "":
        pytest.skip("importing the demo's ttnn modules needs TT_VISIBLE_DEVICES= (empty)")
    ttnn = pytest.importorskip("ttnn")
    if not (paths.DEMO_DIR / "reference.py").exists():
        pytest.skip("the demo is not on this machine")
    if str(paths.TT_METAL) not in sys.path:
        sys.path.insert(0, str(paths.TT_METAL))
    for name in ("begin_trace_capture", "end_trace_capture", "_ttnn_execute_trace", "execute_trace"):
        monkeypatch.setattr(ttnn, name, getattr(ttnn, name))          # restored after the test
    for mod, cls, meth, _label in B.WRAPS:                            # the wrapped demo methods are restored after the test too
        c = getattr(importlib.import_module(f"{B.PKG}.{mod}"), cls, None)
        if c is not None and meth in c.__dict__:
            monkeypatch.setattr(c, meth, c.__dict__[meth])
    resident_decode = importlib.import_module(f"{B.PKG}.tools.resident_decode")
    before = resident_decode.b5b_runtime_surface()["execute_trace"]
    lab = B.install(importlib.import_module, ttnn, get_id=lambda: 0)
    assert ttnn._ttnn_execute_trace.__wrapped__ is not None and lab.installed
    assert resident_decode.b5b_runtime_surface()["execute_trace"] == before
