"""ds41_plan.py: the static resident plan from a tally profile (numpy only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ds41_plan  # noqa: E402


def test_plan_takes_the_most_picked_pairs_over_all_layers(tmp_path):
    counts = np.zeros((3, 8), dtype="<u4")
    counts[2, 7] = 50
    counts[0, 1] = 40
    counts[1, 4] = 40          # a tie with (0, 1): the lower layer first
    counts[0, 3] = 10
    extra = np.full((2, 8), 999, dtype="<u4")      # rows past --layers (DSpark) never count
    np.concatenate([counts, extra]).tofile(tmp_path / "p.bin")
    out = tmp_path / "plan.json"
    assert ds41_plan.main(["--profile", str(tmp_path / "p.bin"), "--n", "3", "--layers", "3", "--experts", "8", "--out", str(out)]) == 0
    plan = ds41_plan.read_plan(out)
    assert plan["layers"] == [[1], [4], [7]] and plan["counts"] == [1, 1, 1] and plan["n"] == 3
    assert plan["profile"] == "p.bin" and len(plan["profile_sha256"]) == 64
    assert ds41_plan.make_plan(counts.astype(np.int64), 2) == [[1], [], [7]]          # the tie goes to the lower flat index
    assert ds41_plan.make_plan(counts.astype(np.int64), 4) == [[1, 3], [4], [7]]


def test_read_plan_rejects_bad_lists(tmp_path):
    good = {"profile": "x", "profile_sha256": "0" * 64, "n": 2, "n_layers": 2, "n_experts": 4, "layers": [[0, 3], []], "counts": [2, 0]}
    for bad in ({"layers": [[3, 0], []]}, {"layers": [[0, 0], []]}, {"layers": [[0, 4], []]}, {"layers": [[0, 3]]}, {"n": 3}):
        (tmp_path / "b.json").write_text(json.dumps(good | bad))
        with pytest.raises(ValueError):
            ds41_plan.read_plan(tmp_path / "b.json")
    (tmp_path / "g.json").write_text(json.dumps(good))
    assert ds41_plan.read_plan(tmp_path / "g.json")["layers"] == [[0, 3], []]


def test_profile_size_is_checked(tmp_path):
    np.zeros(10, dtype="<u4").tofile(tmp_path / "bad.bin")
    with pytest.raises(SystemExit):
        ds41_plan.main(["--profile", str(tmp_path / "bad.bin"), "--layers", "1", "--experts", "8", "--out", str(tmp_path / "o.json")])
