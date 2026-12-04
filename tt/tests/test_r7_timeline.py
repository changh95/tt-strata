"""P1 R7, device-free: r2_check's timeline parsers — the hub rounds' medians split by layer type (round_medians_by_type)."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resident"))


def test_the_round_medians_split_by_layer_type():
    """r2_check.round_medians_by_type: the hub rounds' multicast-to-multicast times over the QSA layers (3, 7, ..) and the GDN layers
    apart, from the hub's timeline words (word 4: the round's multicast)"""
    import r2_check as RC
    layers, n = 8, 2
    hub = torch.zeros(n, 6 * layers + 2, 8, dtype=torch.int64)
    t = 0
    for l in range(layers):
        for k, name in enumerate(RC.ROUND_NAMES):
            t += (30 if name == "y_attn" and l % 4 == 3 else 10)            # (a QSA layer's mixer round 30 ticks, every other 10)
            hub[:, 6 * l + k, 4] = t
    out = RC.round_medians_by_type(hub, layers, 0.5)
    assert out["layers"] == {"qsa": 2, "gdn": 5}
    assert out["qsa"]["round_y_attn_us"] == 15.0 and out["gdn"]["round_y_attn_us"] == 5.0 and out["gdn"]["round_DJ_attn_us"] == 5.0


def test_the_timing_loads_rotate_a_chip_a_layer():
    """r2_check timing --loads (the balanced-MoE probe): every layer's experts per chip, the pattern rotated by one chip a layer, so each
    chip is the busiest as often; none: fixed_routes' default mix"""
    import r2_check as RC
    assert RC.parse_loads("", 8) is None and RC.parse_loads(None, 8) is None
    got = RC.parse_loads("3,3,2,2", 5)
    assert got == [[3, 3, 2, 2], [3, 2, 2, 3], [2, 2, 3, 3], [2, 3, 3, 2], [3, 3, 2, 2]]
    for bad in ("3,3,3,3", "4,4,2", "-1,5,3,3"):
        with pytest.raises(AssertionError):
            RC.parse_loads(bad, 4)


def test_the_two_row_timing_runs_without_the_moe_skeleton():
    """r2_check timing --rows 2 needs --mlp r1 (the MoE skeleton's fixed records are 1-row; R1's MLP has no routing, so the HC marks of
    hc_timeline are built): the check comes before any device work"""
    import argparse
    import r2_check as RC
    ns = argparse.Namespace(n_layers=4, no_hc=False, gr_copies=4, router=False, ple=False, lm_head=0, rows=2, mlp="shared", loads="")
    with pytest.raises(AssertionError, match="--mlp r1"):
        RC.timing(ns)
