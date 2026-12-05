"""tt/tools/gr_mm_probe.py (P1 RP2a C1) on the CPU: the swept configs are valid matmul blocks within the L1 budget, the bit compare,
the summary, the timing trace's clean-up on an error, and every ttnn name it uses on the real module (no device)."""
import math
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gr_mm_probe as G  # noqa: E402
import ttnn_real as R  # noqa: E402


@pytest.mark.parametrize("name", sorted(G.SHAPES))
def test_the_swept_configs_are_valid_blocks_within_the_budget(name):
    k, n, out_fp32 = G.SHAPES[name]
    m, grid = 2048, (11, 10)
    mt, kt, nt = m // 32, k // 32, n // 32
    cs = G.candidates(m, k, n, grid, out_fp32, max_configs=100)
    assert cs and len({(c["kind"], c["grid"], c["in0_block_w"], c["per_core_M"], c["per_core_N"]) for c in cs}) == len(cs)
    for c in cs:
        h, w = c["out_subblock"]
        assert kt % c["in0_block_w"] == 0 and c["per_core_M"] % h == 0 and c["per_core_N"] % w == 0 and h * w <= G.DEST_TILES
        assert c["l1_bytes"] <= G.L1_BUDGET
        if c["kind"] == "2d":
            gx, gy = c["grid"]
            assert gx <= grid[0] and gy <= grid[1] and c["cores"] == gx * gy
            assert c["per_core_N"] * gx >= nt > c["per_core_N"] * (gx - 1)           # every column of cores has work
            assert c["per_core_M"] * gy >= mt > c["per_core_M"] * (gy - 1)
        else:
            assert c["per_core_N"] == nt and c["cores"] == math.ceil(mt / c["per_core_M"])
    assert [c["cores"] for c in cs] == sorted((c["cores"] for c in cs), reverse=True)
    assert len(G.candidates(m, k, n, grid, out_fp32, max_configs=5)) == 5


def test_today_configs_are_in_the_swept_space():
    """The demo's wide prefill config (prefill_dense.py:144-180) for the two GR shapes at 2048 rows on 11 x 10: down (6, 10) cores,
    in0_block_w 8, 7 x 2 a core, subblock 1 x 2; up (10, 10), in0_block_w 6, 7 x 8, subblock 1 x 4."""
    down = G.candidates(2048, 2560, 384, (11, 10), True, max_configs=100)
    up = G.candidates(2048, 384, 2560, (11, 10), False, max_configs=100)
    assert any(c["grid"] == (6, 10) and c["in0_block_w"] == 8 and (c["per_core_M"], c["per_core_N"]) == (7, 2)
               and c["out_subblock"] == (1, 2) for c in down)
    assert any(c["grid"] == (10, 10) and c["in0_block_w"] == 6 and (c["per_core_M"], c["per_core_N"]) == (7, 8)
               and c["out_subblock"] == (1, 4) for c in up)


def test_the_bit_compare():
    a = [torch.randn(4, 4) for _ in range(4)]
    assert G.compare(a, [x.clone() for x in a]) == {"bit_equal": True}
    b = [x.clone() for x in a]
    b[2][1, 1] += 1e-3
    r = G.compare(a, b)
    assert r["bit_equal"] is False and r["differing"] == [0, 0, 1, 0] and 0 < r["max_abs_diff"] < 2e-3
    assert G.compare(a, a[:3])["bit_equal"] is False


def test_the_summary_picks_the_fastest_bit_equal_case_and_counts_a_slab():
    rows = [{"case": "resident", "ms": 0.09, "tflops": 45.0, "bit_equal": True},
            {"case": "served", "ms": 0.10, "tflops": 40.0, "bit_equal": True},
            {"case": "copy", "ms": 0.01},
            {"case": "direct", "ms": 0.07, "tflops": 60.0, "bit_equal": False, "today": {}},
            {"case": "direct", "ms": 0.085, "tflops": 50.0, "bit_equal": True, "config": {"grid": (6, 8)}},
            {"case": "sweep", "ms": 0.05, "tflops": 80.0, "bit_equal": False, "config": {"grid": (11, 10)}},
            {"case": "sweep", "ms": 0.06, "tflops": 70.0, "bit_equal": True, "config": {"grid": (6, 10)}},
            {"case": "sweep", "error": "refused"}]
    s = G.summarize(2048, 2560, 384, rows)
    assert s["served"]["ms"] == 0.10 and s["best"]["ms"] == 0.05 and s["best_bit_equal"]["config"] == {"grid": (6, 10)}
    assert s["best_bit_equal"]["ms_a_slab_saved"] == pytest.approx((0.10 - 0.06) * 96)
    assert s["best_bit_equal_no_extra_dram"]["config"] == {"grid": (6, 8)}                 # a direct case that keeps the bits
    assert G.summarize(2048, 2560, 384, [{"case": "sweep", "error": "x"}]) == {"served": None, "best_bit_equal": None,
                                                                              "best_bit_equal_no_extra_dram": None, "best": None}


def test_the_timing_trace_is_ended_and_released_on_an_error():
    seen = []
    tt = types.SimpleNamespace(begin_trace_capture=lambda mesh, cq_id: seen.append("begin") or 7,
                               end_trace_capture=lambda mesh, t, cq_id: seen.append("end"),
                               execute_trace=lambda mesh, t, cq_id, blocking: seen.append("run"),
                               release_trace=lambda mesh, t: seen.append("release"), deallocate=lambda t: seen.append("free"))
    calls = iter([object(), RuntimeError("refused")])

    def call():
        x = next(calls)
        if isinstance(x, Exception):
            raise x
        return x
    with pytest.raises(RuntimeError):
        G.time_traced(tt, "mesh", call, reps=3)
    assert seen == ["begin", "end", "release", "free"]                  # a failed capture is ended and released; nothing ran
    seen.clear()
    assert G.time_traced(tt, "mesh", lambda: object(), reps=2) >= 0
    assert seen == ["begin", "end", "run", "run", "release", "free", "free"]


def test_every_ttnn_name_the_probe_uses_exists():
    if not R.available():
        pytest.skip("the real ttnn cannot be imported with this python (STRATA_TT_METAL unset)")
    path = ROOT / "tt" / "tools" / "gr_mm_probe.py"
    chains = R.ttnn_chains(path)
    assert "MatmulMultiCoreReuseMultiCast1DProgramConfig" in chains and "linear" in chains
    assert R.missing(chains) == []
