"""ds41_routes.py: in-sample, cross-sample and profile hit rates on small synthetic route files (numpy only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ds41_routes  # noqa: E402


def _routes(path: Path, picks: list[list[list[int]]]) -> str:
    """picks[layer][position] = 6 expert ids."""
    np.savez(path, **{f"layer_{i:02d}": np.asarray(rows, dtype=np.int16) for i, rows in enumerate(picks)})
    return str(path)


def test_hit_rates(tmp_path):
    # sample a: 2 layers, 2 positions; layer 0 always picks 0..5, layer 1 picks 10..15 then 10..14 + 20
    a = _routes(tmp_path / "a.npz", [[list(range(6))] * 2, [list(range(10, 16)), list(range(10, 15)) + [20]]])
    # sample b: layer 0 picks 0..5 once, layer 1 picks 30..35 once
    b = _routes(tmp_path / "b.npz", [[list(range(6))], [list(range(30, 36))]])
    # profile: 2 model layers + 1 extra row (ignored); layer 1 expert 20 is the hottest pair
    prof = np.zeros((3, ds41_routes.N_EXPERTS), dtype="<u4")
    prof[1, 20] = 100
    prof[0, 0] = 50
    prof[2, :] = 1000
    prof.tofile(tmp_path / "prof.bin")
    out = tmp_path / "hit.json"
    assert ds41_routes.main([a, b, "--sizes", "1,2,6,12", "--profile", str(tmp_path / "prof.bin"), "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    sa, sb = res["samples"]["a"], res["samples"]["b"]
    assert sa["picks"] == 24 and sa["pairs_used"] == 13 and sa["positions"] == 2
    # in-sample: a's top 12 pairs are layer 0's 6 (2 picks each) and layer 1's 10..14 (2 each) + one of 15 / 20
    assert sa["in_sample"]["12"] == pytest.approx(23 / 24, abs=1e-4)
    # cross-sample for a, ranked by b: b's 12 used pairs, of which layer 0's 6 hold 12 of a's 24 picks
    assert sa["cross_sample"]["12"] == pytest.approx(12 / 24, abs=1e-4)
    # profile top 1 = (1, 20): 1 of a's picks, none of b's; top 2 adds (0, 0): 2 more of a's, 1 of b's
    assert sa["profile"]["1"] == pytest.approx(1 / 24, abs=1e-4)
    assert sa["profile"]["2"] == pytest.approx(3 / 24, abs=1e-4)
    assert sb["profile"]["2"] == pytest.approx(1 / 12, abs=1e-4)
    assert res["profile"]["picks"] == 150 and res["profile"]["pairs_used"] == 2


def test_profile_size_checked(tmp_path):
    a = _routes(tmp_path / "a.npz", [[list(range(6))]] * 2)
    np.zeros(ds41_routes.N_EXPERTS + 1, dtype="<u4").tofile(tmp_path / "bad.bin")
    with pytest.raises(SystemExit):
        ds41_routes.main([a, "--profile", str(tmp_path / "bad.bin")])
