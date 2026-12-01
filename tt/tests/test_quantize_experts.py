"""tt/quant/quantize_experts.py on a tiny fake MoE (demo interpreter): the collecting `_routed` equals the oracle's, the Hessians are the sums they should be, and what goes into the store is what the second pass uses."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quant"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ref"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import paths  # noqa: E402

DEMO = str(paths.TT_METAL)
needs_demo = pytest.mark.skipif(not paths.DEMO_DIR.is_dir(), reason="the pinned tt-metal checkout (its demo) is not on this machine")
needs_torch = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch is not installed in this interpreter (run with the demo's python)")

E, HID, INTER, K = 8, 32, 16, 2


def _moe():
    import torch
    sys.path.insert(0, DEMO)
    from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38ExpertWeights, Qwen38MoE
    g = torch.Generator().manual_seed(11)
    experts = [Qwen38ExpertWeights(torch.randn(2 * INTER, HID, generator=g) * 0.1, torch.randn(HID, INTER, generator=g) * 0.1, INTER) for _ in range(E)]
    weights = SimpleNamespace(config=SimpleNamespace(num_experts=E, top_k=K, hidden_size=HID, norm_topk_prob=True, expert_intermediate_size=INTER),
                              router_weight=torch.randn(E, HID, generator=g), expert=lambda e: experts[e], owner=lambda e: 0)
    return Qwen38MoE(weights), weights, g


@needs_torch
@needs_demo
def test_the_collecting_routed_is_the_oracles_routed_bit_for_bit_and_the_hessians_are_the_sums():
    import torch
    import quantize_experts as Q
    moe, weights, g = _moe()
    flat = torch.randn(400, HID, generator=g)
    routing = moe.route(flat)
    want = moe._routed(flat, routing)
    c = Q.Collector(E, HID, INTER)
    got = Q.collecting_routed(moe, c)(flat, routing)
    assert torch.equal(got, want)
    import torch.nn.functional as F
    for e in range(E):
        rows = (routing.indices == e).any(dim=1).nonzero().flatten()
        x = flat[rows]
        ex = weights.expert(e)
        gate, up = F.linear(x, ex.gate_up).chunk(2, dim=-1)
        act = F.silu(gate) * up
        assert int(c.n[e]) == len(rows)
        assert torch.allclose(c.H_in[e], x.T @ x, rtol=1e-4, atol=1e-4) and torch.allclose(c.H_act[e], act.T @ act, rtol=1e-4, atol=1e-4)
    assert torch.allclose(c.H_all, flat.T @ flat, rtol=1e-4, atol=1e-4) and c.tokens == 400
    c.reset()
    assert int(c.n.sum()) == 0 and float(c.H_in.abs().sum()) == 0 and c.tokens == 0


@needs_torch
def test_hessians_get_the_layer_prior_and_an_expert_without_tokens_gets_the_identity_for_down():
    import torch
    import quantize_experts as Q
    c = Q.Collector(E, HID, INTER)
    x = torch.randn(10, HID)
    c.add(2, x, torch.randn(10, INTER))
    c.add_all(torch.randn(100, HID))
    h_in, h_act, n = Q.hessians_for(c, [2, 5], prior_tokens=50.0)
    prior = c.H_all * 0.5
    assert torch.allclose(h_in[0], c.H_in[2] + prior) and torch.allclose(h_in[1], prior)       # no token: the prior alone
    assert torch.allclose(h_act[1], torch.eye(INTER)) and torch.allclose(h_act[0], c.H_act[2]) and n.tolist() == [10, 0]


@needs_torch
@needs_demo
def test_quantize_layer_writes_what_the_second_pass_uses_and_gptq_is_no_worse_than_rounding(monkeypatch, tmp_path):
    import torch
    import quantize_experts as Q
    import bf4_store as S
    monkeypatch.setattr(S, "EXPERTS", E)
    monkeypatch.setattr(S, "SHAPES", {"gate_up": (2 * INTER, HID), "down": (HID, INTER)})
    moe, weights, g = _moe()
    flat = torch.randn(600, HID, generator=g)
    c = Q.Collector(E, HID, INTER)
    Q.collecting_routed(moe, c)(flat, moe.route(flat))
    w = S.LayerWriter(tmp_path, 0, {"quantizer": "test"})
    res = Q.quantize_layer(c, weights, w, prior_tokens=16.0, damp=0.01, batch=3, shifts=(0, -1), log=lambda m: None)    # 3 does not divide 8: the last batch is smaller
    w.finish([int(x) for x in c.n])
    assert res["deq_gu"].shape == (E, 2 * INTER, HID) and res["deq_dn"].shape == (E, HID, INTER)
    st = S.LayerStore(tmp_path, 0)
    st.verify()
    assert torch.equal(st.slice("gate_up", 0, E, torch.float32), res["deq_gu"]) and torch.equal(st.slice("down", 0, E, torch.float32), res["deq_dn"])
    gu, dn = res["error"]["gate_up"], res["error"]["down"]
    assert gu[0] < gu[1] and dn[0] < dn[1], res["error"]                                          # (gptq, rtn) weighted error sums on the same Hessians


def test_parse_layers():
    import quantize_experts as Q
    assert Q.parse_layers(None) is None and Q.parse_layers("3-5") == (3, 5) and Q.parse_layers("7") == (7, 7)
