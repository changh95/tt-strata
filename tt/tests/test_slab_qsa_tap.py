"""P1 RP3a step (a) without a device (docs/tt/prefill-rp3-qsa.md): the QSA tap (tt/slab/qsa_tap.py), the CPU analysis
(tt/slab/qsa_stats.py: the sparse index contract, the query tiles' unions, the float64 oracle) and slab_check's qsa mode pieces."""
import math
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
sys.path.insert(0, str(TT / "tools"))
from slab import qsa_stats as Q  # noqa: E402

CAP = 2080


def dense_indices(P, rows):
    """A slab at position P where every complete block is selected (P + rows <= 2048): row j holds 0 .. P + j, then the sentinel tail
    (the order of ids inside a row is the top-k's, not sorted: reversed here)."""
    idx = torch.full((rows, CAP), Q.MASKED, dtype=torch.int64)
    for j in range(rows):
        ids = torch.arange(P + j, -1, -1)
        idx[j, : ids.numel()] = ids
    return idx


def sparse_indices(P, rows, seed=0, blocks=16):
    """Each row: `blocks` random complete blocks (4 tokens each) out of those before its own block, then its incomplete tail
    (its own block's tokens up to itself), then sentinels."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.full((rows, CAP), Q.MASKED, dtype=torch.int64)
    for j in range(rows):
        pos = P + j
        own_block = pos // 4
        picks = torch.randperm(own_block, generator=g)[:blocks]
        ids = (picks[:, None] * 4 + torch.arange(4)[None, :]).flatten()
        tail = torch.arange(own_block * 4, pos + 1)
        row = torch.cat([ids, tail])
        idx[j, : row.numel()] = row
    return idx


def test_the_synthetic_indices_keep_the_contract_with_padding_and_a_stray_id():
    """slab_check qsa-synthetic's inputs: the demo's contract on the real rows (dense at 0, sparse far), sentinel-only padding rows,
    one stray id past the cache in the first padding row."""
    dense = Q.synthetic_indices(0, 96, 96, blocks=512, seed=1)
    assert torch.equal(torch.sort(dense[40][dense[40] != Q.MASKED]).values, torch.arange(41))      # every token up to itself
    c = Q.index_contract(dense, 96)
    assert c["pass"] and c["P"] == 0
    far = Q.synthetic_indices(4000, 96, 80, blocks=64, seed=2, stray=10 ** 6)
    c = Q.index_contract(far, 80)
    assert c["pass"] and c["P"] == 4000 and c["valid_min"] >= 64 * 4 + 1 and c["blocks_whole"]
    assert int(far[80, 0]) == 10 ** 6 and bool((far[80, 1:] == Q.MASKED).all()) and bool((far[81:] == Q.MASKED).all())


def test_the_bf16_scores_model_costs_little_on_small_scores_and_much_on_a_large_common_part():
    """qsa_stats.oracle(bf16_scores=True): the scores and the probabilities in bf16, the rest float64. Its error grows with the scores'
    absolute size, not their spread: q and K sharing a large common direction (scores of a few hundred that differ by tens) lose most;
    the same spread without the common part loses little (the MTP layer's hypothesis, docs/tt/prefill-rp3-qsa.md §7)."""
    g = torch.Generator().manual_seed(9)
    P, rows = 512, 64
    idx = sparse_indices(P, rows, seed=4, blocks=40)
    noise_q = torch.randn(6, rows, Q.HEAD_DIM, generator=g)
    noise_k = torch.randn(P + rows, Q.HEAD_DIM, generator=g)
    u = torch.randn(Q.HEAD_DIM, generator=g)
    u = u / u.norm()

    def err(common):
        q = (noise_q + common * u).bfloat16().float()
        cache = torch.cat([torch.randn(P + rows, Q.HEAD_DIM, generator=g), noise_k + common * u], dim=1).bfloat16().float()
        ref = Q.oracle(q, idx, cache, rows)
        return Q.stats(Q.oracle(q, idx, cache, rows, bf16_scores=True), ref)["rel"]
    small, large = err(0.0), err(20.0)                           # scores of about +-16 against about 400 + -16
    assert small < 0.01 and large > 3 * small


def test_the_index_contract_holds_on_both_regimes_and_each_break_is_seen():
    for idx, P in ((dense_indices(0, 64), 0), (sparse_indices(1000, 64), 1000)):
        c = Q.index_contract(idx, 64)
        assert c["pass"] and c["P"] == P and c["valid_min"] >= 1 and c["causal"]
    idx = sparse_indices(1000, 64)
    bad = idx.clone()
    bad[5, 3] = Q.MASKED                                          # a hole before valid ids: not a tail
    assert not Q.index_contract(bad, 64)["sentinel_tail"]
    bad = idx.clone()
    bad[7, 1] = bad[7, 0]                                         # a repeated id
    assert not Q.index_contract(bad, 64)["no_duplicates"]
    bad = idx.clone()                                             # row 9 at 1009: its own block (1008..) is incomplete
    row = bad[9][bad[9] != Q.MASKED]
    bad[9, row.numel() - 1] = Q.MASKED                            # its own token dropped from the causal tail
    c = Q.index_contract(bad, 64)
    assert not c["own_in_tail"] and not c["pass"]
    bad = idx.clone()
    picked = set((bad[2][bad[2] != Q.MASKED] // 4).tolist())
    other = next(b for b in range(250) if b not in picked)
    bad[2, 1] = 4 * other                                         # a selected block's token swapped for an unpicked block's
    assert not Q.index_contract(bad, 64)["blocks_whole"]


def test_a_complete_own_block_the_topk_skipped_is_not_a_failure_and_p_is_still_found():
    """Near 30K the top-k may skip a row's latest block when it is complete ((P + j + 1) % 4 == 0): the row's list then lacks its own
    token (the demo's semantics). The contract counts it; P comes from the other rows."""
    P, rows = 1000, 64
    idx = sparse_indices(P, rows, seed=4)
    j = 3                                                         # position 1003: its block 250 (1000..1003) is complete
    row = idx[j][idx[j] != Q.MASKED]
    keep = row[(row // 4) != (P + j) // 4]
    idx[j] = Q.MASKED
    idx[j, : keep.numel()] = keep
    assert int(idx[0][idx[0] != Q.MASKED].max()) == P             # row 0 still names P here; drop its own block too:
    idx[0] = Q.MASKED
    idx[0, :4] = torch.tensor([0, 1, 2, 3])                       # (row 0 at 1000: incomplete block, so this one would fail)
    assert Q.slab_position(idx, rows) == P
    c = Q.index_contract(idx[1:], rows - 1)                       # rows 1.. at P + 1: row 2 there is position 1003
    assert c["P"] == P + 1 and c["own_block_skipped"] == 1 and c["pass"]


def test_dense_unions_are_the_causal_prefix():
    idx = dense_indices(0, 128)
    u = Q.union_sizes(idx, 128, 32)
    assert u["tiles"] == 4 and u["union_tokens_max"] == 128 and u["union_tokens_median"] == 80     # (32, 64, 96, 128: interpolated)
    per_row = sum(range(1, 129))
    assert u["kv_read_vs_per_row_gather"] == round((32 + 64 + 96 + 128) / per_row, 4)
    assert Q.union_sizes(idx, 20, 32) == {"tiles": 0}             # no whole tile in 20 real rows


def test_the_oracle_is_the_per_row_softmax_over_the_valid_ids():
    g = torch.Generator().manual_seed(3)
    P, rows, H = 300, 40, 2
    idx = sparse_indices(P, rows, seed=1, blocks=8)
    q = torch.randn(H, rows, Q.HEAD_DIM, generator=g).bfloat16().float()
    cache = torch.randn(P + rows, 2 * Q.HEAD_DIM, generator=g).bfloat16().float()
    got = Q.oracle(q, idx, cache, rows, batch=16)
    for j in (0, 17, 39):
        ids = idx[j][idx[j] != Q.MASKED]
        k, v = cache[ids, Q.HEAD_DIM:].double(), cache[ids, : Q.HEAD_DIM].double()
        for h in range(H):
            s = (k @ q[h, j].double()) / math.sqrt(Q.HEAD_DIM)
            want = torch.softmax(s, 0) @ v
            assert torch.allclose(got[h, j], want, atol=1e-10)
    st = Q.stats(got.bfloat16(), got)
    assert st["finite"] and st["pcc"] > 0.9999 and st["rel"] < 1e-2


class FakeT:
    def __init__(self, name, addr=0):
        self.name, self.addr = name, addr

    def buffer_address(self):
        return self.addr


def fake_ttnn(calls, capture=False):
    t = types.ModuleType("ttnn")
    t.DRAM_MEMORY_CONFIG = "dram"
    t.graph = types.SimpleNamespace(is_graph_capture_active=lambda: capture)
    t.clone = lambda x, memory_config=None: calls.append(("clone", x.name)) or FakeT("copy-of-" + x.name)
    t.copy = lambda src, dst: calls.append(("copy", src.name, dst.name))
    t.deallocate = lambda x: calls.append(("free", x.name))
    return t


def test_the_tap_copies_one_layers_slab_and_the_demos_rows_run(monkeypatch):
    from slab import qsa_tap as T
    calls = []
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn(calls))
    monkeypatch.setattr(T, "TAP", {})
    monkeypatch.setenv("SLAB_TAP_QSA_LAYER", "23")
    monkeypatch.setenv("SLAB_TAP_ROWS", "2048")

    def module(layer, kind="backbone"):
        m = types.SimpleNamespace(layer_index=layer, weights=types.SimpleNamespace(source_kind=kind))
        m._sparse_attention_local_rows = lambda q, i, s, c: calls.append(("demo", layer, c.rows)) or FakeT(f"out{layer}")
        return m
    state = types.SimpleNamespace(packed_kv_cache=FakeT("cache", 4096))
    for layer, rows in ((3, 2048), (23, 1024), (23, 2048), (23, 2048), (0, 2048)):
        kind = "mtp" if layer == 0 else "backbone"
        out = T.attention_rows(module(layer, kind), FakeT("q"), FakeT("idx"), state, types.SimpleNamespace(rows=rows))
        assert out.name == f"out{layer}"                          # the demo's rows, always
    tapped = [c for c in calls if c[0] in ("clone", "copy")]
    assert tapped == [("clone", "q"), ("clone", "idx"), ("copy", "q", "copy-of-q"), ("copy", "idx", "copy-of-idx"),
                      ("clone", "out23"), ("copy", "out23", "copy-of-out23"),
                      ("copy", "q", "copy-of-q"), ("copy", "idx", "copy-of-idx"), ("copy", "out23", "copy-of-out23")]
    assert calls.index(("copy", "q", "copy-of-q")) < calls.index(("demo", 23, 2048))    # the query before the demo's path frees it
    assert T.TAP["calls"] == 2 and T.TAP["layer"] == "23" and T.TAP["caches"] == {4096}
    assert T.layer_key(module(0, "mtp")) == "mtp" and T.layer_key(module(47)) == "47"
    T.release()
    assert [c for c in calls if c[0] == "free"] == [("free", "copy-of-q"), ("free", "copy-of-idx"), ("free", "copy-of-out23")]
    assert "query" not in T.TAP and "state" not in T.TAP


def test_the_tap_keeps_nothing_under_a_graph_capture(monkeypatch):
    from slab import qsa_tap as T
    calls = []
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn(calls, capture=True))
    monkeypatch.setattr(T, "TAP", {})
    monkeypatch.setenv("SLAB_TAP_QSA_LAYER", "23")
    m = types.SimpleNamespace(layer_index=23, weights=types.SimpleNamespace(source_kind="backbone"),
                              _sparse_attention_local_rows=lambda *a: FakeT("out"))
    T.attention_rows(m, FakeT("q"), FakeT("idx"), types.SimpleNamespace(packed_kv_cache=FakeT("c")), types.SimpleNamespace(rows=2048))
    assert calls == [] and T.TAP == {}


def test_analyze_qsa_reports_the_contract_unions_and_the_demos_error():
    import slab_check as S
    g = torch.Generator().manual_seed(5)
    P, rows = 512, 64
    idx = sparse_indices(P, rows, seed=2, blocks=12)
    q = [torch.randn(6, rows, Q.HEAD_DIM, generator=g).bfloat16().float() for _ in range(2)]
    cache = [torch.randn(P + rows, 2 * Q.HEAD_DIM, generator=g).bfloat16().float() for _ in range(2)]
    exact = [Q.oracle(q[d], idx, cache[d], rows) for d in range(2)]
    out = [e.bfloat16().float() for e in exact]                     # a "demo" that rounds the exact rows to bf16
    rep = S.analyze_qsa({"q": q, "idx": [idx, idx.clone()], "out": out, "cache": cache, "P": P, "rows": rows, "real_rows": rows - 4})
    assert rep["indices_replicated"] and rep["contract"]["pass"] and rep["contract"]["P"] == P and rep["real_rows"] == rows - 4
    assert set(rep["unions"]) == {"8", "16", "32", "64", "128"} and rep["unions"]["32"]["tiles"] == 1 and rep["unions"]["128"]["tiles"] == 0
    assert len(rep["demo_vs_oracle"]) == 2 and all(s["rel"] < 4e-3 for s in rep["demo_vs_oracle"])
    assert "ours_vs_oracle" not in rep and len(rep["bf16_model_vs_oracle"]) == 2 and all(s["finite"] for s in rep["bf16_model_vs_oracle"])
    dev = {"q": q, "idx": [idx, idx.clone()], "out": out, "cache": cache, "P": P, "rows": rows, "real_rows": rows - 4}
    ours = {"6:4": [e.float() for e in exact], "3:4": [-e.float() for e in exact]}              # the main shape right, the other wrong
    rep = S.analyze_qsa(dev, ours)
    assert rep["ours_shape"] == "6:4" and all(s["rel"] < 1e-6 for s in rep["ours_vs_oracle"]) and len(rep["ours_vs_demo"]) == 2
    assert len(rep["ours_vs_bf16_model"]) == 2
    assert set(rep["also"]) == {"3:4"} and all(s["pcc"] < 0 for s in rep["also"]["3:4"]["vs_oracle"])


def test_the_qsa_verdicts_are_rp1s_rule():
    import slab_check as S
    f = lambda pcc, rel: {"finite": True, "pcc": pcc, "rel": rel}       # noqa: E731
    ok = {"repeat_equal": True, "finite": True}
    rep = {"ours": {"p0": {**ok, "also": {"3:4": dict(ok)}}, "last": {**ok, "also": {"3:4": dict(ok)}}}}
    for n in ("p0", "last"):
        rep[n] = {"demo_vs_oracle": [f(0.99999, 0.004)] * 4, "ours_vs_oracle": [f(0.999995, 0.003)] * 4, "ours_vs_demo": [f(0.99998, 0.005)] * 4,
                  "also": {"3:4": {"vs_oracle": [f(0.999995, 0.003)] * 4, "vs_demo": [f(0.99998, 0.005)] * 4}}}
    v = S.qsa_verdicts(rep, ["p0", "last"])
    assert v["verdict_accuracy"]["pass"] and v["verdict_vs_demo"]["pass"] and v["verdict_vs_oracle"]["pass"] and v["verdict_repeat"]["pass"]
    assert v["verdict_kernel"]["pass"] and all(v["also_verdicts"]["3:4"].values())
    # rp3b-3 (2026-12-04): the demo far from the oracle, ours close; PCC(ours, demo) is the demo's error: accuracy and kernel pass,
    # vs_demo (reported) fails
    real = {n: dict(rep[n]) for n in ("p0", "last")}
    for n in ("p0", "last"):
        rep[n] = {**rep[n], "demo_vs_oracle": [f(0.9958, 0.091)] * 4, "ours_vs_oracle": [f(0.99995, 0.0103)] * 4,
                  "ours_vs_demo": [f(0.9959, 0.09)] * 4}
    v = S.qsa_verdicts(rep, ["p0", "last"])
    assert v["verdict_accuracy"]["pass"] and v["verdict_kernel"]["pass"] and not v["verdict_vs_demo"]["pass"]
    assert not v["verdict_kernel"]["via_demo"]                                          # near the oracle on every chip
    rep["last"]["ours_vs_oracle"] = [f(0.95, 0.3)] * 4                                   # far from the oracle and the demo: the stop
    rep["last"]["ours_vs_demo"] = [f(0.95, 0.3)] * 4
    assert not S.qsa_verdicts(rep, ["p0", "last"])["verdict_kernel"]["pass"]
    # rp3c-mtp (2026-12-04): ours and the demo both 5-8% from the oracle, PCC(ours, demo) 0.9995: not a fault
    rep["last"]["ours_vs_oracle"] = [f(0.9969, 0.078)] * 4
    rep["last"]["ours_vs_demo"] = [f(0.9995, 0.032)] * 4
    rep["last"]["demo_vs_oracle"] = [f(0.9966, 0.082)] * 4
    v = S.qsa_verdicts(rep, ["p0", "last"])
    assert v["verdict_kernel"]["pass"] and v["verdict_kernel"]["via_demo"] and v["verdict_accuracy"]["pass"]
    rep["last"]["ours_vs_demo"] = [f(0.9995, 0.06)] * 4                                  # close in PCC but past the rel bar: the stop
    assert not S.qsa_verdicts(rep, ["p0", "last"])["verdict_kernel"]["pass"]
    rep.update(real)
    rep["last"]["also"]["3:4"]["vs_demo"] = [f(0.99, 0.1)] * 4                              # the other shape wrong: only its verdicts
    v = S.qsa_verdicts(rep, ["p0", "last"])
    assert v["verdict_accuracy"]["pass"] and not v["also_verdicts"]["3:4"]["verdict_vs_demo"]
    rep["last"]["ours_vs_oracle"] = [f(0.999995, 0.003)] * 3 + [f(0.99999, 0.0045)]      # one chip further from the oracle
    assert not S.qsa_verdicts(rep, ["p0", "last"])["verdict_accuracy"]["pass"]
    rep["ours"]["p0"]["repeat_equal"] = False
    assert not S.qsa_verdicts(rep, ["p0", "last"])["verdict_repeat"]["pass"]
    rep["ours"]["p0"]["repeat_equal"] = True
    rep["ours"]["last"]["also"]["3:4"]["repeat_equal"] = False                       # another shape not bit-equal: broken too
    assert not S.qsa_verdicts(rep, ["p0", "last"])["verdict_repeat"]["pass"]
    rep["ours"]["last"]["also"]["3:4"] = {"error": "RuntimeError: the circular buffers do not fit"}   # one that could not run: not a repeat
    assert S.qsa_verdicts(rep, ["p0", "last"])["verdict_repeat"]["pass"]
    del rep["last"]["ours_vs_oracle"], rep["last"]["ours_vs_demo"]                        # our main shape failed on one request
    v = S.qsa_verdicts(rep, ["p0", "last"])
    assert not any(v[k]["pass"] for k in ("verdict_accuracy", "verdict_vs_demo", "verdict_vs_oracle", "verdict_repeat"))


def test_the_tap_reads_run_with_misses_allowed_and_the_requests_in_the_engines_state():
    """rp3t-23 (2026-12-04): the tap's cache slice was a program the engine never compiled, refused with misses forbidden. The reads go
    under MissGuard.allowed(); the requests keep the engine's state."""
    import slab_check as S

    class Mesh:
        def __init__(self):
            self.allowed = []

        def set_program_cache_misses_allowed(self, v):
            self.allowed.append(v)
    mesh = Mesh()
    guard = S.MissGuard(mesh, engine_forbids=True)
    guard.restore()
    assert mesh.allowed == [True, False]
    with guard.allowed():
        assert mesh.allowed[-1] is True
    assert mesh.allowed[-1] is False
    with pytest.raises(RuntimeError):
        with guard.allowed():
            raise RuntimeError("a read failed")
    assert mesh.allowed[-1] is False                              # forbidden again even after a failure
    src = (TT / "tools" / "slab_check.py").read_text()
    assert 'with bounded(f"reading the {name} tap", STEP_BUDGET_S, log), guard.allowed():' in src
