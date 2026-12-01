"""tt/quant/bf4_grid.py. The torch tests run with the demo's interpreter: they also check the rounding against the demo's own `bfp4_round`."""
import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quant"))
needs_torch = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch is not installed in this interpreter (run with the demo's python)")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import paths  # noqa: E402

DEMO = str(paths.TT_METAL)
needs_demo = pytest.mark.skipif(not paths.DEMO_DIR.is_dir(), reason="the pinned tt-metal checkout (its demo) is not on this machine")


def _weights(rows=64, cols=48, seed=1):
    import torch
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(rows, cols, generator=g) * 0.02).to(torch.bfloat16)


@needs_torch
@needs_demo
def test_round_rtn_is_the_demos_bfp4_round_bit_for_bit():
    import torch
    sys.path.insert(0, DEMO)
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_reference_corpus import bfp4_round
    import bf4_grid as B
    for seed in (1, 2, 3):
        w = _weights(seed=seed)
        w[5, 7] = 0.0                                                      # a zero element inside a block (an all-zero block is the demo's NaN case, tested below)
        assert torch.equal(B.round_rtn(w), bfp4_round(w))


@needs_torch
def test_results_are_on_the_grid_and_the_best_exponent_never_loses_to_rtn():
    import torch
    import bf4_grid as B
    w = _weights(rows=128, cols=64)
    rtn, best = B.round_rtn(w), B.round_best_exponent(w)
    assert B.on_grid(rtn) and B.on_grid(best) and not B.on_grid(w)
    e_rtn = ((rtn.float() - w.float()) ** 2).sum()
    e_best = ((best.float() - w.float()) ** 2).sum()
    assert e_best <= e_rtn and e_best < 0.95 * e_rtn                        # finer grids win on a good share of the blocks of Gaussian weights
    assert torch.equal(B.round_best_exponent(w, shifts=(0,)), rtn)           # only the packer's exponent: RTN


@needs_torch
def test_importance_weights_move_the_error_to_the_columns_that_matter_less():
    import torch
    import bf4_grid as B
    w = _weights(rows=64, cols=32, seed=4)
    imp = torch.ones(32)
    imp[:8] = 100.0
    plain, weighted = B.round_best_exponent(w), B.round_best_exponent(w, importance=imp)
    err = lambda r: ((r.float() - w.float()) ** 2)
    assert err(weighted)[:, :8].sum() <= err(plain)[:, :8].sum()


@needs_torch
def test_the_demos_packer_input_contract_a_zero_block_and_a_bad_shape():
    import bf4_grid as B
    import torch
    z = torch.zeros(16, 4, dtype=torch.bfloat16)
    assert B.round_best_exponent(z).abs().sum() == 0 and B.round_rtn(z).abs().sum() == 0
    with pytest.raises(ValueError, match="16 | out_features"):
        B.round_rtn(torch.zeros(10, 4))
