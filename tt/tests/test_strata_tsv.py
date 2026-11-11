"""tt/ref/strata_tsv.py writes what Strata's own tools/quant_quality.py reads (we call its read_run and compare, unchanged)."""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "ref"))
sys.path.insert(0, str(ROOT / "tools"))
import strata_tsv as T  # noqa: E402

qq = pytest.importorskip("quant_quality")


def row(pos, target, probs, tail_base=1000):
    """probs: list of (id, p) for the top tokens (<= 64); the rest of the 64 is filled with tiny-probability filler ids."""
    top = [(i, math.log(p)) for i, p in probs]
    k = 0
    while len(top) < T.TOPK:
        top.append((tail_base + k, math.log(1e-9)))
        k += 1
    d = dict(top)
    return T.Row(pos, target, d.get(target, math.log(1e-9)), top, d.get(T.IM_END, math.log(1e-9)))


def test_row_layout():
    r = row(3, 7, [(7, 0.5), (8, 0.3)])
    f = r.line().split("\t")
    assert f[:6] == ["3", "7", f"{math.log(0.5):.6f}", "7", f"{math.log(0.5):.6f}", "1"] and len(f) == 8 + T.TOPK
    assert f[8] == f"7:{math.log(0.5):.6f}" and f[9].startswith("8:")
    assert row(3, 9, [(7, 0.5), (8, 0.3)]).line().split("\t")[5] == "0"


def test_a_row_needs_exactly_64_top_tokens():
    with pytest.raises(ValueError):
        T.Row(0, 1, -1.0, [(1, -1.0)], -9.0)


def test_quant_quality_reads_the_file_and_compares_identical_runs_as_perfect(tmp_path):
    seg_a = [row(0, 5, [(5, 0.6), (6, 0.2)]), row(1, 6, [(7, 0.5), (6, 0.3)])]
    seg_b = [row(0, 9, [(9, 0.9)])]
    p = str(tmp_path / "ref.tsv")
    assert T.write(p, [("code", seg_a), ("docs", seg_b)]) == {"code": 2, "docs": 1}
    run = qq.read_run(p)
    assert sorted(run) == ["code", "docs"] and sorted(run["code"]) == [0, 1]
    res = qq.compare(run, run)
    assert res["all"]["positions"] == 3 and res["all"]["top1"] == 1.0 and res["all"]["kl"] == pytest.approx(0.0, abs=1e-12)
    assert res["code"]["positions"] == 2


def test_compare_sees_a_changed_argmax_and_a_shifted_distribution(tmp_path):
    ref = [row(0, 5, [(5, 0.6), (6, 0.3)]), row(1, 6, [(6, 0.7), (5, 0.2)])]
    run = [row(0, 5, [(5, 0.6), (6, 0.3)]), row(1, 6, [(5, 0.5), (6, 0.4)])]       # position 1: another argmax
    a, b = str(tmp_path / "a.tsv"), str(tmp_path / "b.tsv")
    T.write(a, [("s", ref)])
    T.write(b, [("s", run)])
    res = qq.compare(qq.read_run(a), qq.read_run(b))["all"]
    assert res["top1"] == 0.5 and res["kl"] > 0.01


def test_a_different_text_is_refused(tmp_path):
    a, b = str(tmp_path / "a.tsv"), str(tmp_path / "b.tsv")
    T.write(a, [("s", [row(0, 5, [(5, 0.9)])])])
    T.write(b, [("s", [row(0, 6, [(6, 0.9)])])])
    with pytest.raises(SystemExit, match="not the same text"):
        qq.compare(qq.read_run(a), qq.read_run(b))
