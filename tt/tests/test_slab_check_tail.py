"""slab_check's tail-fold check (docs/tt/prefill-tail-fold.md §4, the step-2 gate) without a device: the tail rows inside the plan's
last slab, the ours-against-the-demo reading on them, the GR rows' slicing, the PLE's tail split and the fold's reading of the demo."""
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT / "tools"))
sys.path.insert(0, str(TT))
import slab_check as S  # noqa: E402


def fake_driver(monkeypatch, plan_of):
    item = lambda kind, rows, accepted: types.SimpleNamespace(kind=kind, rows=rows, accepted=accepted)    # noqa: E731
    D = types.SimpleNamespace(prefill_plan=lambda count, **kw: [item(*x) for x in plan_of(count, kw)],
                              plan_costs=lambda: None, slab_tail_mode=lambda: "fold")
    real = S.importlib.import_module
    monkeypatch.setattr(S.importlib, "import_module", lambda name, *a: D if name.endswith("qwen38_prefill_driver") else real(name, *a))


def test_the_tail_rows_inside_the_plans_last_slab(monkeypatch):
    plans = {3999: [("slab", 2048, 2048), ("slab", 2048, 1951)],          # 4,000 tokens folded: the tail rows 3968 .. 3998
             3969: [("slab", 2048, 2048), ("slab", 2048, 1921)],          # a 1-row tail
             3967: [("slab", 2048, 2048), ("slab", 2048, 1888), ("short", 32, 31)],   # not folded: the tail is a chunk
             4095: [("slab", 2048, 2048), ("slab", 2048, 2047)],
             4096: [("slab", 2048, 2048), ("slab", 2048, 2048)]}
    seen = []
    fake_driver(monkeypatch, lambda count, kw: seen.append(kw) or plans[count])
    assert S.tail_rows(4000, 2048) == (1920, 1951)
    assert seen[-1]["fold_tail"] is True and seen[-1]["padded_rows"] == (2048, 1024, 512)
    assert S.tail_rows(3970, 2048) == (1920, 1921)
    assert S.tail_rows(3968, 2048) is None                                # the tail ran as its own chunk
    assert S.tail_rows(4096, 2048) == (2016, 2047)
    assert S.tail_rows(4097, 2048) is None                                # no tail
    assert S.tail_rows(4000, 2048, start=0) is None and S.tail_rows(4000, 2048, start=2048) == (1920, 1951)
    assert S.tail_rows(4000, 1024) is None                                # no slab of that form


def test_ours_passes_the_tail_only_when_no_further_from_the_oracle():
    g = torch.Generator().manual_seed(5)
    oracle = torch.randn(31, 64, generator=g, dtype=torch.float64)
    near, far = oracle + 1e-4 * torch.randn(31, 64, generator=g, dtype=torch.float64), oracle + 1e-2 * torch.randn(31, 64, generator=g, dtype=torch.float64)
    assert S.tail_split(near, far, oracle)["pass"] and not S.tail_split(far, near, oracle)["pass"]
    assert not S.tail_pair({"finite": False}, {"finite": True, "rel": 1.0, "pcc": 0.0})["pass"]


def test_the_gr_rows_of_a_tap():
    d = {"res_in": [torch.arange(4 * 64 * 2).reshape(4, 64, 2)] * 4, "blk_out": [torch.arange(64 * 3).reshape(64, 3)] * 4,
         "inj": [torch.arange(64 * 4).reshape(64, 4)] * 4, "other": 1}
    cut = S.gr_rows(d, 10, 41)
    assert set(cut) == {"res_in", "blk_out", "inj"}
    assert cut["res_in"][0].shape == (4, 31, 2) and torch.equal(cut["res_in"][0], d["res_in"][0][:, 10:41])
    assert torch.equal(cut["blk_out"][1], d["blk_out"][1][10:41]) and torch.equal(cut["inj"][2], d["inj"][2][10:41])


def test_the_ple_tail_split_and_the_folds_reading_of_the_demo(monkeypatch):
    from slab import ple_stats as PS
    rows, chips = 64, 4
    g = torch.Generator().manual_seed(9)
    r = torch.randn(rows, 4, 2560, generator=g, dtype=torch.float64)
    delta = torch.randn(rows, 4, 2560, generator=g, dtype=torch.float64)
    n = torch.randn(rows, 4, 2560, generator=g, dtype=torch.float64)
    monkeypatch.setattr(PS, "oracle", lambda r_, e, h, w, acc, gamma="reference": {
        "out": r_ + delta, "delta": delta, "history": n[acc - 9:acc], "n": n})
    res_in = PS.to_chips(r)
    good = {"res_out": [x + y for x, y in zip(res_in, PS.to_chips(delta))], "hist_out": [n[37:46, :, c * 640:(c + 1) * 640] for c in range(chips)]}
    # the demo: right on its first 30 rows, off on the tail; its history not the rows ending at the accept (the fold's case)
    bad_delta = delta.clone()
    bad_delta[30:46] += 0.5
    demo = {"res_out": [x + y for x, y in zip(res_in, PS.to_chips(bad_delta))], "hist_out": [torch.zeros(9, 4, 640)] * chips}
    dev = {**demo, "res_in": res_in, "emb": [torch.zeros(rows, 640)] * chips, "hist_in": [torch.zeros(9, 4, 640)] * chips, "accepted": 46}
    rep = PS.compare(dev, good, {}, control=good, tail=(30, 46))
    o, d = rep["ours"]["delta_tail_vs_oracle"], rep["demo"]["delta_tail_vs_oracle"]
    assert len(o) == chips and all(x["rel"] < 1e-12 for x in o) and all(x["rel"] > 0.1 for x in d)
    assert all(S.tail_pair(a, b)["pass"] for a, b in zip(o, d))
    assert "delta_tail_vs_oracle" not in PS.compare(dev, good, {}, control=good)["ours"]
    v_fold, v_plain = PS.verdict(rep, fold=True), PS.verdict(rep)
    assert not v_plain["oracle_is_demo"]                                  # the demo's history (and here its delta) are off
    assert v_fold["kernel"] and v_fold["history_positions"]
    t = PS.tail_verdict(rep, fold=True)                                   # the demo off on its tail rows: the oracle's reading fails
    assert all(c["kernel"] and c["control"] and not c["oracle_is_demo"] for c in t["chips"]) and not t["pass"]
    assert t["demo_history"] == PS.DEMO_HISTORY_AT_FOLD and "demo_history" not in PS.tail_verdict(rep)


def test_the_ple_tail_verdict_reads_each_side_against_its_own_oracle():
    """queue230's tail-slab-ple (2026-12-06, chips 0 and 1): ours (the reference's gammas) sits above the demo on the tail rows as it
    does on the whole slab; the control (ours with the demo's gamma, the demo's oracle) is the like-for-like pair. Each side within the
    bounds passes; ours above the demo is reported (rounding), not gated; a side out of the bounds fails."""
    from slab import ple_stats as PS
    st = lambda pcc, rel: {"finite": True, "pcc": pcc, "rel": rel}       # noqa: E731
    def side(slab, tail, history=True):
        return {"delta_vs_oracle": [st(*x) for x in slab], "delta_tail_vs_oracle": [st(*x) for x in tail],
                "history_positions": {"pass": history}}
    rep = {"ours": side([(0.9999881, 0.004922), (0.9999825, 0.005968)], [(0.9999898, 0.004521), (0.9999641, 0.008645)]),
           "control": side([(0.9999883, 0.004952), (0.999985, 0.0056)], [(0.9999884, 0.004862), (0.9999819, 0.006009)]),
           "demo": side([(0.9999898, 0.004575), (0.9999865, 0.005246)], [(0.9999888, 0.004739), (0.9999834, 0.005767)], history=False)}
    t = PS.tail_verdict(rep, fold=True)
    assert t["pass"] and [c["pass"] for c in t["chips"]] == [True, True]
    assert [c["rounding"] for c in t["chips"]] == [False, False] and t["rounding"] is False
    assert t["chips"][1]["tail"]["ours"]["over_slab"] == round(0.008645 / 0.005968, 3) and t["chips"][1]["control"] is True
    assert t["demo_history"] == PS.DEMO_HISTORY_AT_FOLD
    rep["ours"]["delta_tail_vs_oracle"][1] = st(0.9999, 0.06)             # ours out of the bounds on the tail rows
    assert not PS.tail_verdict(rep, fold=True)["pass"]
    rep["ours"]["delta_tail_vs_oracle"][1] = st(0.9999641, 0.008645)
    rep["control"]["delta_tail_vs_oracle"][0] = {"finite": False}         # the control not finite
    assert not PS.tail_verdict(rep)["pass"]
    del rep["control"]                                                    # no control run: read on ours and the demo
    t = PS.tail_verdict(rep)
    assert t["pass"] and all(c["control"] is None and "rounding" not in c for c in t["chips"]) and t["rounding"] is True


def test_tail_check_finds_the_open_block_and_compares_word_for_word():
    import tail_check as T
    assert T.parse_prompts("code-review-4000-r0:3970, code-review-1000-r0:1000") == [("code-review-4000-r0", 3970), ("code-review-1000-r0", 1000)]
    for bad in ("x", "x:1", "x:y", ""):
        with pytest.raises(SystemExit):
            T.parse_prompts(bad)
    item = lambda kind, rows, acc: {"kind": kind, "rows": rows, "accepted": acc, "start": 0}     # noqa: E731
    assert T.open_block([item("slab", 2048, 2048), item("slab", 2048, 1951)]) == {"rows": 2048, "accepted": 1951, "block_start": 1920}
    assert T.open_block([item("slab", 1024, 999)]) == {"rows": 1024, "accepted": 999, "block_start": 992}
    assert T.open_block([item("slab", 2048, 1920)]) is None and T.open_block([item("short", 32, 7)]) is None and T.open_block([]) is None
    # the hand-over's comparison on fake device tensors: the 32-row state's rows against the slab's open block
    rows, a = 2048, 1920
    src = {"kept_kv": [torch.randn(1, 1, rows, 256) for _ in range(4)], "kept_raw": [torch.randn(1, 1, rows, 128)] * 4}
    good = {k: [x[:, :, a:a + 32].clone() for x in v] for k, v in src.items()}
    bad = {k: [x.clone() for x in v] for k, v in good.items()}
    bad["kept_raw"][2][0, 0, 5, 7] += 1.0
    ttnn = types.SimpleNamespace(get_device_tensors=lambda t: t, to_torch=lambda d: d)
    att = lambda d: types.SimpleNamespace(**d)                                                     # noqa: E731
    layer = lambda d: types.SimpleNamespace(attention=att(d))                                       # noqa: E731
    gdn = types.SimpleNamespace(attention=types.SimpleNamespace(history=None))
    chain = types.SimpleNamespace(slab_state=types.SimpleNamespace(rows=rows, layers=[gdn, layer(src)]), extra_slab_states=(),
                                  chunk_state=types.SimpleNamespace(rows=32, layers=[gdn, layer(good)]), mtp=None)
    rep = T.handover_report(ttnn, chain, {"rows": rows, "accepted": 1951, "block_start": a})
    assert rep["pass"] and rep["layers"] == {"L1": {"kept_kv": True, "kept_raw": True}} and rep["qsa_layers"] == 1
    chain.chunk_state.layers[1] = layer(bad)
    assert not T.handover_report(ttnn, chain, {"rows": rows, "accepted": 1951, "block_start": a})["pass"]
