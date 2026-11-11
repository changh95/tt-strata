"""tt/quant/gptq_bf4.py: GPTQ on the BF4 grid. Torch tests: run with the demo's interpreter (`chip run --none`)."""
import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quant"))
needs_torch = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch is not installed in this interpreter (run with the demo's python through chip run --none)")


def _problem(batch=3, out=64, n=256, tokens=3000, seed=0):
    """Weights and the Hessians of correlated inputs (mixing makes H far from diagonal, where error feedback matters)."""
    import torch
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(batch, out, n, generator=g) * 0.02
    Hs = []
    for b in range(batch):
        mix = torch.randn(n, n, generator=g) / n ** 0.5
        X = (torch.randn(tokens, n, generator=g) @ mix) * (1 + torch.rand(n, generator=g) * 3)
        Hs.append(X.T @ X)
    return W, torch.stack(Hs)


@needs_torch
def test_codes_and_exponents_dequantize_to_the_returned_weights_and_sit_on_the_grid():
    import torch
    import bf4_grid as B
    import gptq_bf4 as G
    W, H = _problem()
    deq, code, expo = G.gptq(W, H)
    assert code.dtype == torch.int8 and expo.dtype == torch.int8 and code.shape == W.shape and expo.shape == (3, 4, 256)
    assert int(code.abs().max()) <= 7
    assert torch.equal(G.dequantize(code, expo), deq)
    assert torch.equal(deq.to(torch.bfloat16).float(), deq)                         # exactly representable in bfloat16: the packer's input
    for b in range(3):
        assert B.on_grid(deq[b].to(torch.bfloat16))


@needs_torch
def test_gptq_beats_plain_rounding_on_the_output_error_of_correlated_inputs():
    import torch
    import bf4_grid as B
    import gptq_bf4 as G
    W, H = _problem()
    deq, _, _ = G.gptq(W, H)
    rtn = torch.stack([B.round_rtn(W[b].to(torch.bfloat16)).float() for b in range(3)])
    e_gptq = G.weighted_error(W, deq, H)
    e_rtn = G.weighted_error(W, rtn, H)
    assert (e_gptq < 0.85 * e_rtn).all(), (e_gptq, e_rtn)                          # the feedback is worth a good share of the error


@needs_torch
def test_a_batch_equals_the_experts_done_one_by_one():
    import torch
    import gptq_bf4 as G
    W, H = _problem(batch=2, out=32, n=128, tokens=1500, seed=3)
    deq, code, expo = G.gptq(W, H, block=64)
    for b in range(2):
        d1, c1, e1 = G.gptq(W[b], H[b], block=64)
        assert torch.equal(d1, deq[b]) and torch.equal(c1, code[b]) and torch.equal(e1, expo[b])


@needs_torch
def test_the_block_size_changes_the_schedule_not_the_result_much():
    import torch
    import gptq_bf4 as G
    W, H = _problem(batch=1, out=32, n=256, tokens=2000, seed=5)
    a, _, _ = G.gptq(W, H, block=32)
    b, _, _ = G.gptq(W, H, block=256)
    ea, eb = G.weighted_error(W, a, H), G.weighted_error(W, b, H)
    assert abs(float(ea) - float(eb)) < 0.05 * float(max(ea, eb))                   # lazy block updates are an exact reordering up to float noise in the grid decisions


@needs_torch
def test_dead_columns_and_zero_groups_stay_finite():
    import torch
    import gptq_bf4 as G
    W, H = _problem(batch=1, out=32, n=64, tokens=800, seed=7)
    H[0, 5, :] = 0
    H[0, :, 5] = 0                                                                   # input column 5 never excited
    W[0, :16, 9] = 0.0                                                               # an all-zero group (the feedback of earlier columns makes it non-zero: that is GPTQ working)
    deq, code, expo = G.gptq(W, H)
    assert torch.isfinite(deq).all()
    # the dead column is rounded on its own: close to the weight, not zeroed
    assert float((deq[0, :, 5] - W[0, :, 5]).abs().max()) <= float(W[0, :, 5].abs().max()) * 0.5 and float(deq[0, :, 5].abs().sum()) > 0
    # without feedback (a diagonal Hessian) an all-zero group stays exactly zero and costs no NaN
    z, zc, _ = G.gptq(W, torch.eye(64)[None] * 1e6, damp=0.0)
    assert torch.isfinite(z).all() and (z[0, :16, 9] == 0).all() and int(zc[0, :16, 9].abs().sum()) == 0


@needs_torch
def test_shifts_only_zero_is_the_packers_own_exponent():
    import torch
    import bf4_grid as B
    import gptq_bf4 as G
    W, H = _problem(batch=1, out=32, n=64, tokens=800, seed=9)
    H_id = torch.eye(64)[None] * 1e6                                                 # a diagonal Hessian: no feedback between columns, GPTQ == column-wise rounding
    deq, _, _ = G.gptq(W, H_id, shifts=(0,), damp=0.0)
    assert torch.equal(deq[0].to(torch.bfloat16), B.round_rtn(W[0]))                 # the same float32 weights go into both
