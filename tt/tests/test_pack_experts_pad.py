"""Ref A' of an expert-pruned pack (Q-L B4: the Coder, 256 of 512 routed experts): tt/quant/pack_source.py's opt-in `pad_experts_to` serves the
expert tensors padded with zero experts while the router keeps the pack's rows, and the oracle's routing over those rows equals the device's
top-k softmax. Device-free; the torch tests need the demo's python (tt-metal python_env); the real-pack test needs the Coder pack."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "quant"))
sys.path.insert(0, str(ROOT / "tt" / "tools"))
import pack_source as P  # noqa: E402
import paths  # noqa: E402

CODER = paths.DATA / "packs" / "ista-qwen3.8-flash-next-gsq-rco-coder"
GU = f"{P.LM}layers.0.mlp.experts.gate_up_proj"
DN = f"{P.LM}layers.0.mlp.experts.down_proj"
RT = f"{P.LM}layers.0.mlp.gate.weight"


class FakePack:
    """`Pack`'s read interface over numpy arrays in the GGUF numpy shape (reversed `ne`), with `entries` carrying `ne` for pack_experts()."""

    def __init__(self, arrays):
        self.arrays = arrays
        self.entries = {k: P._Entry("", {}, {"ne": list(reversed(v.shape))}) for k, v in arrays.items()}
        self.files = ()
        self.reads = []

    def full(self, name):
        self.reads.append((name, None))
        return self.arrays[name].astype(np.float32)

    def leading_slice(self, name, a, b):
        self.reads.append((name, (a, b)))
        return self.arrays[name][a:b].astype(np.float32)


def fake_coder(e=4, h=3, inter=2, seed=0):
    rng = np.random.default_rng(seed)
    return FakePack({"blk.0.ffn_gate_exps.weight": rng.standard_normal((e, inter, h)).astype(np.float32),
                     "blk.0.ffn_up_exps.weight": rng.standard_normal((e, inter, h)).astype(np.float32),
                     "blk.0.ffn_down_exps.weight": rng.standard_normal((e, h, inter)).astype(np.float32),
                     "blk.0.ffn_gate_inp.weight": rng.standard_normal((e, h)).astype(np.float32)})


def fake_ckpt(torch):
    mod = types.ModuleType("fake_ckpt_pad")
    sys.modules["fake_ckpt_pad"] = mod

    class Ckpt:
        def tensor(self, name):
            return torch.full((1,), 7.0)

        def tensor_slice(self, name, selection):
            return torch.zeros(1)

        def tensor_rows(self, name, indices):
            return torch.zeros(1)
    Ckpt.__module__ = "fake_ckpt_pad"
    mod.Qwen38CheckpointRowReader = lambda checkpoint, name: ("checkpoint reader", name)
    return Ckpt


def test_pack_experts_reads_the_router_rows():
    assert P.pack_experts(fake_coder(e=4)) == 4


def test_padding_serves_zero_experts_and_keeps_the_router_and_the_real_experts():
    torch = pytest.importorskip("torch")
    pk = fake_coder(e=4)
    Ckpt = fake_ckpt(torch)
    try:
        undo = P.install(Ckpt, None, pk, torch.float32, pad_experts_to=8)
        c = Ckpt()
        gu = c.tensor(GU)
        assert tuple(gu.shape) == (8, 4, 3)
        assert torch.equal(gu[:4], torch.from_numpy(P.build(pk, GU))) and not gu[4:].any()
        assert tuple(c.tensor(DN).shape) == (8, 3, 2) and not c.tensor(DN)[4:].any()
        assert tuple(c.tensor(RT).shape) == (4, 3)                               # the router is NOT padded
        s = c.tensor_slice(GU, (slice(3, 6), slice(None), slice(None)))          # real expert 3, padded 4 and 5
        assert tuple(s.shape) == (3, 4, 3) and s[0].any() and not s[1:].any()
        reads = list(pk.reads)
        z = c.tensor_slice(GU, (slice(6, 7), slice(None), slice(None)))          # only padding: zeros, shape from expert 0 (one read)
        assert tuple(z.shape) == (1, 4, 3) and not z.any() and all(r[1] in (None, (0, 1)) for r in pk.reads[len(reads):])
        undo()
        plain = P.install(Ckpt, None, pk, torch.float32)                         # default: no padding, E stays the pack's
        assert tuple(Ckpt().tensor(GU).shape) == (4, 4, 3) and tuple(Ckpt().tensor(RT).shape) == (4, 3)
        plain()
        with pytest.raises(ValueError):
            P.install(Ckpt, None, pk, torch.float32, pad_experts_to=2)
    finally:
        sys.modules.pop("fake_ckpt_pad", None)


def oracle_route(logits, k):
    """The demo oracle's Qwen38MoE.route: softmax over every logit, top-k of the probabilities, renormalised."""
    import torch
    p = torch.softmax(logits, dtype=torch.float32, dim=-1)
    s, i = torch.topk(p, k, dim=-1)
    return s / s.sum(dim=-1, keepdim=True), i


def test_routing_over_the_packs_rows_equals_the_devices_top_k_softmax():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(1)
    x = torch.randn(64, 32, generator=g)
    w = torch.randn(256, 32, generator=g)
    logits = x @ w.T
    s, i = oracle_route(logits, 10)
    tl, ti = torch.topk(logits, 10, dim=-1)                                      # the device: top-k of the logits, softmax over them
    assert torch.equal(i, ti) and torch.allclose(s, torch.softmax(tl, dim=-1), atol=1e-6)
    assert int(i.max()) < 256


def test_a_padded_router_row_would_be_routed_to():
    """Why the router is not padded: logits = W x without a bias, so a padded row of a large negative constant scores c * sum(x), which is a
    large POSITIVE logit for every token whose inputs sum below zero."""
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(2)
    x = torch.randn(64, 32, generator=g)
    w = torch.cat([torch.randn(256, 32, generator=g), torch.full((256, 32), -1e30)], dim=0)
    _, i = oracle_route(x @ w.T, 10)
    assert int(i.max()) >= 256                                                   # tokens with sum(x) < 0 pick padded experts


@pytest.mark.skipif(not CODER.exists(), reason="needs the Coder pack")
def test_the_coder_pack_has_256_experts_and_pads_without_reading_padded_experts():
    torch = pytest.importorskip("torch")
    pk = P.Pack.from_dir(CODER, "IQ1_M")
    assert P.pack_experts(pk) == 256 and P.pack_experts(pk, 47) == 256
    assert P.build(pk, RT).shape == (256, 2560)
    Ckpt = fake_ckpt(torch)
    try:
        undo = P.install(Ckpt, None, pk, torch.float32, pad_experts_to=512)
        c = Ckpt()
        two = c.tensor_slice(GU, (slice(255, 257), slice(None), slice(None)))    # the last real expert and the first padded one
        assert tuple(two.shape) == (2, 1280, 2560) and two[0].abs().sum() > 0 and not two[1].any()
        assert tuple(c.tensor(RT).shape) == (256, 2560)
        undo()
    finally:
        sys.modules.pop("fake_ckpt_pad", None)
