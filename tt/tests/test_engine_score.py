"""tt/engine/engine_score.py: the engine's teacher-forced scoring writes what Ref A writes (quality TSV), checked against Strata's quant_quality. Device-free: fake session."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import engine_score as S

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tt" / "ref"))
import strata_tsv  # noqa: E402

V = 248320                                                      # the real vocabulary: the `<|im_end|>` column indexes id 248046


class FakeSession:
    context_limit = 50

    def __init__(self, bias=0.0):
        self.calls, self.bias = [], bias

    def teacher_force(self, ids, *, positions, full_logits):
        assert full_logits and positions == list(range(len(ids) - 1))
        self.calls.append(list(ids))
        rng = np.random.default_rng(len(ids))
        logits = {p: (rng.standard_normal(V).astype(np.float32) * 2 + self.bias) for p in positions}
        for p in positions:
            logits[p][ids[p + 1] % V] += 3.0                           # the target is often likely, so top-1 sometimes matches
        return SimpleNamespace(full_logits=logits, seconds=0.5, full_logits_seconds=0.1, rows={})


def items(*specs):
    return [SimpleNamespace(name=n, ids=ids) for n, ids in specs]


def test_logits_row_equals_a_naive_log_softmax():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(V).astype(np.float32) * 3
    row = S.logits_row(x, target=17, pos=4)
    lp = x - (x.max() + np.log(np.exp(x - x.max()).sum()))
    order = np.argsort(-lp)[:64]
    assert [i for i, _ in row.top] == order.tolist()
    assert np.allclose([v for _, v in row.top], lp[order], atol=1e-5)
    assert row.target_logp == pytest.approx(float(lp[17]), abs=1e-5) and row.pos == 4 and row.target == 17
    assert row.im_end_logp == pytest.approx(float(lp[strata_tsv.IM_END]), abs=1e-5)


def test_positions_are_scored_on_the_next_token_and_every_item_is_one_call():
    s = FakeSession()
    out = S.score_items(s, items(("a", [5, 6, 7, 8]), ("b", [1, 2, 3])), lambda m: None)
    assert [n for n, _ in out] == ["a", "b"] and [len(r) for _, r in out] == [3, 2]
    assert [r.pos for r in out[0][1]] == [0, 1, 2] and [r.target for r in out[0][1]] == [6, 7, 8]
    assert s.calls == [[5, 6, 7, 8], [1, 2, 3]]


def test_a_too_short_or_too_long_item_is_refused_before_the_device_is_used():
    s = FakeSession()
    with pytest.raises(ValueError, match="fewer than 2"):
        S.score_items(s, items(("a", [1])), lambda m: None)
    with pytest.raises(ValueError, match="context limit"):
        S.score_items(s, items(("a", list(range(60)))), lambda m: None)
    assert s.calls == []


def test_the_output_is_a_tsv_that_quant_quality_compares(tmp_path):
    qq = pytest.importorskip("quant_quality")
    ids = [(i * 7) % 500 for i in range(30)]
    ref = S.score_items(FakeSession(), items(("seg", ids)), lambda m: None)
    run = S.score_items(FakeSession(bias=0.2), items(("seg", ids)), lambda m: None)
    a, b = str(tmp_path / "ref.tsv"), str(tmp_path / "run.tsv")
    strata_tsv.write(a, ref)
    strata_tsv.write(b, run)
    same = qq.compare(qq.read_run(a), qq.read_run(a))["all"]
    assert same["positions"] == 29 and same["top1"] == 1.0 and same["kl"] == pytest.approx(0.0, abs=1e-9)
    other = qq.compare(qq.read_run(a), qq.read_run(b))["all"]
    assert other["positions"] == 29 and 0.0 <= other["kl"] < 1e-3                  # a constant shift of all logits changes nothing after log_softmax
