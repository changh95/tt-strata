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


# ---- R2 C1: the device decomposition (layout A) -------------------------------------------------------------------------------------

def _R(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(4, 2560, generator=g) * torch.tensor([0.5, 2.0, 8.0, 1.0])[:, None]


def test_the_device_read_equals_the_demos_without_rounding(ref):
    R = _R(3)
    for inject in (True, False):
        w = _w(4, inject)
        x_ref, a_ref = fn_hc.read_demo(R.reshape(-1), w, ref)
        x, a, _ = fn_hc.hc_read_device(R, fn_hc.gr_device(w, quant=lambda t: t.float()), fp32_slots=True)
        assert fn_hc.pcc(x, x_ref) > 0.9999
        if inject:
            assert float((a - a_ref).abs().max()) < 0.02
        xd, ad, _ = fn_hc.hc_read_device(R, fn_hc.gr_device(w))          # bfp8 weights, bf16 slots, HiFi2 operands
        assert fn_hc.pcc(xd, x_ref) > 0.999


def test_hi_lo_slots_keep_an_fp32_sum():
    v = torch.tensor([12345.678, 0.0012345, 3.3333333])
    assert torch.allclose(fn_hc._hilo(v), v, rtol=2 ** -15)


def test_the_ple_conv_taps_are_t9_t6_t3_t():
    pw = dict(key=torch.zeros(2560, 4 * 2560), value=torch.zeros(2560, 2560), nk=torch.zeros(4, 2560), nq=torch.zeros(4, 2560),
              nc=torch.zeros(4, 2560), taps=torch.zeros(4, 4, 2560))
    hist = [torch.full((4, 2560), float(i)) for i in range(9)]       # hist[i]: the row of t - 9 + i
    for k, want in enumerate((0.0, 3.0, 6.0)):
        pw["taps"] = torch.zeros(4, 4, 2560)
        pw["taps"][k] = 1.0
        R2, nc = fn_hc.ple_device_step(torch.zeros(4, 2560), torch.ones(2560), pw, hist)
        assert torch.allclose(R2, torch.nn.functional.silu(torch.tensor(want)).expand(4, 2560))   # V = 0: GV = 0, Nc = 0


def test_hcref_reads_writes_and_keeps_the_conv_rows():
    w = fn_hc.gr_device(_w(5), quant=lambda t: t.float())
    hc = fn_hc.HcRef({(0, "attn"): w, (0, "mlp"): w}, final=fn_hc.gr_device(_w(6, False), quant=lambda t: t.float()))
    x0 = torch.zeros(3072)
    x0[:2560] = torch.randn(2560)
    hc.start(x0)
    assert torch.equal(hc.R[2], x0[:2560])
    h, a = hc.read(0, "attn", 3072)
    assert h.shape == (3072,) and float(h[2560:].abs().max()) == 0 and a.shape == (4,)
    hc.write(a, torch.ones(3072))
    assert torch.allclose(hc.R[:, 0], x0[0] + a, atol=1e-6)
    assert hc.final(3072).shape == (3072,)
