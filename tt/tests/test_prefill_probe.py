"""tt/tools/prefill_probe.py's case lists, config sweep and gate arithmetic (RP0 D3), device-free."""
import math

import prefill_probe as P


def test_subblocks_divide_the_core_block_and_fit_the_dest():
    assert P.subblocks(2, 10)[0] == (1, 5) and P.subblocks(4, 8)[0] == (1, 8)          # the largest h·w ≤ 8 that divides the block
    for pm, pn in ((7, 10), (16, 4), (1, 1)):
        for h, w in P.subblocks(pm, pn):
            assert pm % h == 0 and pn % w == 0 and h * w <= 8


def test_the_sweep_covers_the_output_and_stays_in_l1():
    for m in (2048, 4096):
        for name, (k, n, _c) in P.PROJECTIONS.items():
            for c in P.sweep_configs(m, k, n, (13, 10)):
                gx, gy = c["grid"]
                assert c["per_core_M"] * gy >= math.ceil(m / 32) and c["per_core_N"] * gx >= math.ceil(n / 32)
                assert math.ceil(k / 32) % c["in0_block_w"] == 0 and c["l1_bytes"] <= P.L1_BUDGET
                assert c["per_core_M"] % c["out_subblock"][0] == 0 and c["per_core_N"] % c["out_subblock"][1] == 0
    assert P.sweep_configs(2048, 2560, 4128, (8, 8)) and all(c["grid"] == (8, 8) for c in P.sweep_configs(2048, 2560, 4128, (8, 8)))
    assert P.sweep_configs(2048, 160, 2560, (13, 10)) == []           # K = 5 tiles: no in0_block_w of the sweep divides it (ttnn's own choice only)


def test_ccl_cases_are_the_sp_tp_switches_and_the_demos_width_gather():
    cases = P.ccl_cases([2048], ["bfloat8_b"])
    assert [(c["op"], c["in_shape"], c["dim"]) for c in cases] == [
        ("all_gather_rows", [1, 1, 512, 2560], 2), ("reduce_scatter_rows", [1, 1, 2048, 2560], 2), ("all_gather_width", [1, 1, 2048, 640], 3)]


def test_the_slab_sums_and_the_gate():
    ccl = [{"op": "all_gather_rows", "rows": 2048, "dtype": "bfloat8_b", "ms": 0.1}, {"op": "reduce_scatter_rows", "rows": 2048, "dtype": "bfloat8_b", "ms": 0.15}]
    assert P.slab_ccl_ms(ccl) == round(49 * 2 * 0.25, 3) and P.slab_ccl_ms(ccl, dtype="bfloat16") is None
    mm = []
    for name, (k, n, _c) in P.PROJECTIONS.items():
        ms = P.flops(2048, k, n) / 200e12 * 1e3                        # every projection at exactly 200 TFLOPS
        mm += [{"name": name, "rows": 2048, "act": "bfloat8_b", "ms": ms, "tflops": 200.0, "config": None},
               {"name": name, "rows": 2048, "act": "bfloat8_b", "ms": ms * 2, "tflops": 100.0, "config": {"grid": (8, 8)}}]
    s = P.slab_matmul(mm)
    assert s["weighted_tflops"] == 200.0 and set(s["best"]) == set(P.PROJECTIONS)
    g = P.gate(P.slab_ccl_ms(ccl), s)
    assert g["ccl_pass"] and g["matmul_pass"] and g["pass"]
    assert not P.gate(40.0, s)["pass"] and not P.gate(10.0, {"weighted_tflops": 120.0})["pass"]
    assert "missing" in P.slab_matmul(mm[:2])
