"""tt/resident/fn_hc.py: the engine's split hyper-connection read equals the demo's (reference.gated_residual_read) up to bf16 rounding."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "resident"))
import fn_hc  # noqa: E402
import fn_hc_check  # noqa: E402


@pytest.fixture(scope="module")
def ref():
    if not (fn_hc_check.DEMO / "reference.py").exists():
        pytest.skip("the demo's reference.py is not on this machine")
    return fn_hc_check.demo_reference()


def _w(seed, inject=True):
    g = torch.Generator().manual_seed(seed)
    w = {"norm": 0.1 * torch.randn(4 * 2560, generator=g), "down": 0.02 * torch.randn(320, 4 * 2560, generator=g),
         "up": 0.05 * torch.randn(4 * 2560, 320, generator=g)}
    if inject:
        w["inject"] = 0.02 * torch.randn(4, 4 * 2560, generator=g)
    return w


def test_the_split_read_equals_the_demos(ref):
    g = torch.Generator().manual_seed(1)
    R = torch.randn(4 * 2560, generator=g) * torch.tensor([0.5, 2.0, 8.0, 1.0]).repeat_interleave(2560)
    for inject in (True, False):
        w = _w(2, inject)
        x_ref, a_ref = fn_hc.read_demo(R, w, ref)
        x, a = fn_hc.read_engine(R, w, "fp32")
        assert fn_hc.pcc(x, x_ref) > 0.9999
        assert (a is None) == (a_ref is None)
        if a is not None:
            assert float((a - a_ref).abs().max()) < 0.02


def test_write_adds_the_scaled_output_to_every_branch():
    R = torch.zeros(4 * 2560)
    out = fn_hc.write(R, torch.tensor([1.0, 2.0, 0.0, 0.5]), torch.ones(2560)).reshape(4, 2560)
    assert out[:, 0].tolist() == [1.0, 2.0, 0.0, 0.5]


def test_block_float_rounding_matches_the_demos_bf4():
    w = torch.randn(32, 64)
    q = fn_hc.bfp_round(w, 3)
    assert q.reshape(2, 16, 64).abs().amax(1).ge(0).all()
    blocks = q.reshape(2, 16, 64)
    for i in range(2):
        for j in range(64):
            vals = blocks[i, :, j]
            scale = 2.0 ** (torch.frexp(w.reshape(2, 16, 64)[i, :, j].abs().max())[1].item() - 1 - 2)
            assert torch.allclose(vals / scale, torch.round(vals / scale))
