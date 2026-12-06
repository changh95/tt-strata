"""Ref A (tt/ref/ref_a.py, ref_oracle.py): item loading and the patch list need no torch; the head and the patched import need torch (run them with the
demo's interpreter; under .venv-tt they skip)."""
import importlib.util
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "ref"))
import ref_a as A  # noqa: E402
import ref_oracle as O  # noqa: E402
import strata_tsv  # noqa: E402

CHECKOUT = O.DEFAULT_ROOT / "models" / "demos" / "blackhole" / "qwen38_flash_next"
needs_demo = pytest.mark.skipif(not CHECKOUT.is_dir(), reason="the pinned tt-metal checkout (its demo) is not on this machine")
needs_torch = pytest.mark.skipif(importlib.util.find_spec("torch") is None,
                                 reason="torch is not installed in this interpreter (run with the demo's python)")


# ----------------------------------------------------------------------------------------------- items
def test_quality_set_of_strata_loads():
    items = A.load_items(str(ROOT / "data" / "quant_quality" / "v1" / "set.ids.json"))
    assert [i.name for i in items] == ["code", "docs", "english", "multilingual", "agent"]
    assert all(len(i.ids) == 1000 for i in items)


def test_jsonl_forms_limit_and_max_tokens(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text("\n".join([json.dumps({"item_id": "a", "token_ids": [1, 2, 3, 4]}), json.dumps({"name": "b", "ids": [5, 6, 7]}), ""]))
    items = A.load_items(str(p))
    assert [(i.name, i.ids) for i in items] == [("a", [1, 2, 3, 4]), ("b", [5, 6, 7])]
    cut = A.load_items(str(p), limit=1, max_tokens=2)
    assert [(i.name, i.ids) for i in cut] == [("a", [1, 2])]


@pytest.mark.parametrize("rows, why", [
    ([{"name": "a", "ids": [1]}], "fewer than 2"),
    ([{"name": "a", "ids": [1, 2]}, {"name": "a", "ids": [3, 4]}], "unique"),
    ([{"name": "a"}], "neither"),
])
def test_bad_items_are_refused(tmp_path, rows, why):
    p = tmp_path / "x.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError, match=why):
        A.load_items(str(p))


def test_digest_depends_on_names_and_ids():
    a = [A.Item("x", [1, 2, 3])]
    assert A.items_digest(a) == A.items_digest([A.Item("x", [1, 2, 3])])
    assert A.items_digest(a) != A.items_digest([A.Item("x", [1, 2, 4])]) != A.items_digest([A.Item("y", [1, 2, 3])])


def test_the_demos_own_corpus_loads_as_items():
    p = CHECKOUT / "tools" / "reference" / "corpus-q38-ref-v1.jsonl"
    if not p.exists():
        pytest.skip("the pinned checkout is not on this machine")
    items = A.load_items(str(p))
    assert len(items) == 36 and "acceptance-json" in [i.name for i in items]


# ----------------------------------------------------------------------------------------------- the patch list
@pytest.mark.skipif(not CHECKOUT.exists(), reason="the pinned tt-metal checkout is not on this machine")
def test_every_patch_applies_exactly_once_to_the_pinned_sources():
    assert O.check_patches() == []


def test_a_patch_that_does_not_match_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(O, "PATCHES", [("tt.model", "this text is not in the file", "x")])
    d = tmp_path / "models/demos/blackhole/qwen38_flash_next/tt"
    d.mkdir(parents=True)
    (d / "model.py").write_text("x = 1\n")
    problems = O.check_patches(tmp_path)
    assert len(problems) == 1 and "found 0 times" in problems[0]


def test_every_patch_only_turns_a_bf16_guard_into_an_fp32_guard():
    for mod, old, new in O.PATCHES:
        assert "torch.bfloat16" in old and "torch.float32" in new and "torch.bfloat16" not in new, (mod, old)


# ----------------------------------------------------------------------------------------------- torch
@needs_torch
def test_topk_rows_equals_a_naive_full_softmax():
    import torch
    g = torch.Generator().manual_seed(0)
    h = torch.randn(70, 16, generator=g)
    w = torch.randn(500, 16, generator=g)
    targets = torch.randint(0, 500, (70,), generator=g)
    top_ids, top_lp, tgt, end = A.topk_rows(h, w, targets, im_end=7, k=64, chunk=32)       # 70 rows: chunks of 32, 32, 6
    lp = torch.log_softmax(h @ w.T, dim=-1)
    v, i = torch.topk(lp, 64, dim=-1)
    assert torch.equal(top_ids, i) and torch.allclose(top_lp, v, atol=1e-5)
    assert torch.allclose(tgt, lp.gather(1, targets.view(-1, 1)).squeeze(1), atol=1e-5)
    assert torch.allclose(end, lp[:, 7], atol=1e-5)
    assert (top_lp[:, :-1] >= top_lp[:, 1:]).all()                                      # most likely first


@needs_torch
def test_rows_feed_the_tsv_writer_and_quant_quality(tmp_path):
    import torch
    sys.path.insert(0, str(ROOT / "tools"))
    qq = pytest.importorskip("quant_quality")
    g = torch.Generator().manual_seed(1)
    h, w = torch.randn(9, 8, generator=g), torch.randn(300, 8, generator=g)
    tgt = torch.randint(0, 300, (9,), generator=g)
    t = A.topk_rows(h, w, tgt, im_end=5)
    path = str(tmp_path / "r.tsv")
    strata_tsv.write(path, [("s", list(A.rows_of(0, tgt.tolist(), *t)))])
    run = qq.read_run(path)
    res = qq.compare(run, run)["all"]
    assert res["positions"] == 9 and res["top1"] == 1.0 and res["kl"] == pytest.approx(0.0, abs=1e-9)


@needs_torch
def test_causal_mask_hides_the_future():
    import torch
    m = A.causal_mask(4)
    assert m.shape == (1, 1, 4, 4) and m.dtype == torch.float32
    assert (m[0, 0] == 0).tolist() == [[True, False, False, False], [True, True, False, False], [True, True, True, False], [True, True, True, True]]


@needs_torch
@pytest.mark.skipif(not CHECKOUT.exists(), reason="the pinned tt-metal checkout is not on this machine")
def test_patched_import_takes_fp32_rope_and_refuses_bf16_without_importing_ttnn():
    code = textwrap.dedent(f"""
        import sys, types, importlib
        sys.path.insert(0, {str(ROOT / 'tt' / 'ref')!r})
        import ref_oracle, torch
        ref_oracle.install()
        model = importlib.import_module(ref_oracle.PKG + ".tt.model")
        cfg = types.SimpleNamespace(max_position_embeddings=64, qsa_rope_dim=8, rope_theta=1e7)
        cos, sin = model.text_rope(cfg, batch=1, length=5, dtype=torch.float32)
        assert cos.dtype == torch.float32 and cos.shape == (1, 5, 8)
        try:
            model.text_rope(cfg, batch=1, length=5, dtype=torch.bfloat16)
        except ValueError as e:
            assert "FP32" in str(e)
        else:
            raise SystemExit("bf16 RoPE was accepted")
        assert "ttnn" not in sys.modules
        print("ok")
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "TT_VISIBLE_DEVICES": "", "PYTHONPATH": str(O.DEFAULT_ROOT)})
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-800:]


# ----------------------------------------------------------------------------------------------- check_ref_a.py (record check, torch-free part)
def _acceptance(tmp_path, monkeypatch, prompt=(5, 6, 7), gen=tuple(range(100, 197)), extra=()):
    """The demo's file format: one row per record, `prompt` names the record, `mode` is "greedy" in every row (checked on the real file)."""
    import check_ref_a as C
    p = tmp_path / "greedy.jsonl"
    rows = [{"prompt": "json", "mode": "greedy", "prompt_token_ids": list(prompt), "generated_token_ids": list(gen), "stop_reason": "max_continuation"}, *extra]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(C, "ACCEPTANCE", p)
    return C


def test_record_items_are_the_prompt_plus_the_96_compared_tokens(tmp_path, monkeypatch):
    C = _acceptance(tmp_path, monkeypatch)
    out = tmp_path / "items.jsonl"
    assert C.main(["record-items", "--record", "json", "--out", str(out)]) == 0
    row = json.loads(out.read_text())
    assert row["name"] == "acceptance-json" and row["ids"] == [5, 6, 7] + list(range(100, 196)) and row["prompt_tokens"] == 3
    assert A.load_items(str(out))[0].ids == row["ids"]


def _tsv_for_record(path, ids, n_prompt, wrong_at=()):
    rows = []
    for q in range(len(ids) - 1):
        target = ids[q + 1]
        argmax = target + 1 if (q - (n_prompt - 1)) in wrong_at else target
        top = [(argmax, -0.1)] + [(1000 + k, -5.0 - k) for k in range(strata_tsv.TOPK - 1)]
        rows.append(strata_tsv.Row(q, target, -0.1, top, -9.0))
    strata_tsv.write(str(path), [("acceptance-json", rows)])


def test_record_agreement_counts_top1_hits_over_the_96_greedy_positions(tmp_path, monkeypatch, capsys):
    C = _acceptance(tmp_path, monkeypatch)
    ids = [5, 6, 7] + list(range(100, 196))
    t = tmp_path / "r.tsv"
    _tsv_for_record(t, ids, 3, wrong_at={10, 50})
    assert C.main(["record-agree", "--tsv", str(t), "--record", "json"]) == 0              # 94/96 >= the default 90
    assert "94/96" in capsys.readouterr().out
    assert C.main(["record-agree", "--tsv", str(t), "--record", "json", "--min-frac", "0.99"]) == 1


def test_all_records_and_a_short_eos_record_are_handled_and_unknown_names_refused(tmp_path, monkeypatch, capsys):
    short = {"prompt": "sky", "mode": "greedy", "prompt_token_ids": [9, 8], "generated_token_ids": [50, 51, 52, 53], "stop_reason": "eos"}
    C = _acceptance(tmp_path, monkeypatch, extra=[short])
    out = tmp_path / "items.jsonl"
    assert C.main(["record-items", "--record", "all", "--out", str(out)]) == 0
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert [r["name"] for r in rows] == ["acceptance-json", "acceptance-sky"] and rows[1]["ids"] == [9, 8, 50, 51, 52, 53] and rows[1]["prompt_tokens"] == 2
    segs = []
    for r in rows:
        ids, n = r["ids"], r["prompt_tokens"]
        trows = [strata_tsv.Row(q, ids[q + 1], -0.1, [(ids[q + 1], -0.1)] + [(1000 + k, -5.0 - k) for k in range(strata_tsv.TOPK - 1)], -9.0) for q in range(len(ids) - 1)]
        segs.append((r["name"], trows))
    t = tmp_path / "r.tsv"
    strata_tsv.write(str(t), segs)
    assert C.main(["record-agree", "--tsv", str(t), "--record", "all"]) == 0
    out_text = capsys.readouterr().out
    assert "json: Ref A top-1 equals the record's greedy token at 96/96" in out_text and "sky: Ref A top-1 equals the record's greedy token at 4/4" in out_text
    with pytest.raises(SystemExit, match="no acceptance record named"):
        C.main(["record-items", "--record", "nope", "--out", str(out)])


def test_record_agreement_refuses_a_tsv_of_another_text(tmp_path, monkeypatch):
    C = _acceptance(tmp_path, monkeypatch)
    t = tmp_path / "r.tsv"
    _tsv_for_record(t, [5, 6, 7] + list(range(300, 396)), 3)
    with pytest.raises(AssertionError, match="not the record's token"):
        C.main(["record-agree", "--tsv", str(t), "--record", "json"])


@needs_torch
def test_pearson_of_identical_and_scaled_and_noisy_tensors():
    import torch
    import check_ref_a as C
    g = torch.Generator().manual_seed(2)
    x = torch.randn(1000, generator=g)
    assert C.pearson(x, x) == pytest.approx(1.0, abs=1e-9) and C.pearson(x, 3 * x + 1) == pytest.approx(1.0, abs=1e-9)
    assert 0.9 < C.pearson(x, x + 0.3 * torch.randn(1000, generator=g)) < 0.99


@needs_torch
def test_fp32_cast_leaves_integer_tensors_exact_so_the_ple_hash_constants_survive():
    """Found on the real checkpoint: `layer_multipliers` is int64 and the demo compares it exactly; a float32 round trip broke the check."""
    import torch
    big = torch.tensor([(1 << 40) + 12345, (1 << 25) + 1, 7], dtype=torch.int64)
    assert torch.equal(O.to_fp32(big), big) and O.to_fp32(big).dtype == torch.int64
    assert not torch.equal(big.to(torch.float32).long(), big)                    # what the wrapper used to do
    b = torch.tensor([1.5, -2.25], dtype=torch.bfloat16)
    assert O.to_fp32(b).dtype == torch.float32 and O.to_fp32(b).tolist() == [1.5, -2.25]


@needs_torch
@needs_demo
def test_bf4_hook_rounds_each_routed_expert_once_to_the_demos_bf4_grid_and_keeps_only_the_copy():
    """Run with the demo's interpreter: the hook imports the demo's `bfp4_round`. The layer is a stub with the `mlp.weights.expert` / `_expert_cache` surface.
    In a fresh interpreter, as the patched-import test: ref_oracle.install() needs the oracle modules not yet imported, and a full test run
    imports them unpatched in other files (and the patches must not leak into the files after this one)."""
    code = textwrap.dedent(f"""
        import sys, importlib
        sys.path.insert(0, {str(ROOT / 'tt' / 'ref')!r})
        import ref_oracle as O, torch
        from types import SimpleNamespace
        O.install()
        prepare = O.bf4_expert_rounding()
        g = torch.Generator().manual_seed(5)
        calls = []

        class Weights:
            def __init__(self):
                self._expert_cache = {{3: "stale"}}

            def expert(self, i):
                calls.append(i)
                moe = importlib.import_module(f"{{O.PKG}}.tt.moe")
                return moe.Qwen38ExpertWeights(torch.randn(32, 16, generator=g), torch.randn(16, 16, generator=g), 16)

        w = Weights()
        prepare(0, SimpleNamespace(mlp=SimpleNamespace(weights=w)))
        a = w.expert(3)
        assert w.expert(3) is a and calls == [3] and 3 not in w._expert_cache           # computed once, cached, the unrounded copy dropped
        assert a.gate_up.dtype == torch.float32 and a.gate_up.shape == (32, 16) and a.intermediate_size == 16
        # BF4 grid (demo's bfp4_round): 16 consecutive output rows of one input column share an exponent; each value is
        # q * 2**(floor(log2(block peak)) - 2), q in 0..7, signed
        for t_ in (a.gate_up, a.down):
            blocks = t_.reshape(-1, 16, t_.shape[1])
            peak = blocks.abs().amax(dim=1, keepdim=True)
            step = torch.exp2(torch.floor(torch.log2(peak.clamp(min=1e-30))) - 2)
            ratio = blocks.abs() / step
            assert torch.allclose(ratio, ratio.round()) and ratio.max() <= 7
        assert not torch.equal(a.gate_up, torch.zeros_like(a.gate_up))
        print("ok")
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "TT_VISIBLE_DEVICES": "", "PYTHONPATH": str(O.DEFAULT_ROOT)})
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-800:]
