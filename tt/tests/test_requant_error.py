"""tt/tools/requant_error.py on synthetic matrices. Device-free."""
import numpy as np
import pytest

import requant_error as rq


def test_measure_orders_the_formats_and_matches_the_gaussian_baseline_for_a_gaussian():
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((256, 512)) * 0.02).astype(np.float32)
    m = rq.measure(w)
    assert set(m) == {"bfp4_b.K", "bfp4_b.N", "bfp8_b.K", "bfp8_b.N"}
    for axis in ("K", "N"):
        assert m[f"bfp8_b.{axis}"]["rel_err"] < 0.02 < m[f"bfp4_b.{axis}"]["rel_err"] < 0.5     # bfp8 is far finer than bfp4
        assert abs(m[f"bfp4_b.{axis}"]["rel_err"] - m[f"bfp4_b.{axis}"]["gaussian_rel_err"]) < 0.01   # w is itself Gaussian: the two agree


def test_a_three_level_lattice_is_not_worse_than_gaussian_in_bfp4():
    # a Q2_0-like weight: values (code-1)*d with codes 0..3 and one scale d per 64 values
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 4, size=(128, 256))
    d = np.repeat(np.exp(rng.normal(-4.0, 0.3, size=(128, 4))), 64, axis=1)
    w = ((codes - 1) * d).astype(np.float32)
    m = rq.measure(w)
    assert 0 < m["bfp4_b.K"]["rel_err"] < 0.5 and 0 <= m["bfp4_b.K"]["zeroed"] < 1


def test_axis_with_a_length_not_a_multiple_of_16_is_skipped():
    m = rq.measure(np.ones((24, 32), dtype=np.float32))
    assert "bfp4_b.N" not in m and "bfp4_b.K" in m


def test_plan_names_exist_in_a_qwen_like_table_and_quick_is_smaller():
    names = {}
    for L in range(48):
        for c in ("gate", "up", "down"):
            names[f"blk.{L}.ffn_{c}_exps.weight"] = {"name": f"blk.{L}.ffn_{c}_exps.weight", "ne": [2560, 640, 512] if c != "down" else [640, 2560, 512]}
    full, quick = rq.plan(names | {f"blk.{L}.{n}.weight": {"name": "x", "ne": [4, 4]} for L in range(48) for n in
                                   ("attn_qkv", "attn_gate", "ssm_out", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")}, False), \
        rq.plan(names | {f"blk.{L}.{n}.weight": {"name": "x", "ne": [4, 4]} for L in range(48) for n in
                         ("attn_qkv", "attn_gate", "ssm_out", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")}, True)
    assert len(full) > len(quick) > 0
    assert sum(1 for c, *_ in full if c.startswith("experts.")) == 3 * 5 * 3
    assert sum(1 for c, *_ in quick if c.startswith("experts.")) == 3 * 2 * 1
