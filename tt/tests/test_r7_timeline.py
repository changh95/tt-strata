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
