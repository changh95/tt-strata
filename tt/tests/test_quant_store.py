"""tt/quant/bf4_store.py: packed codes, the layer directory and the tensor_slice wrapper. Torch tests: run with the demo's interpreter (`chip run --none`)."""
import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quant"))
needs_torch = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch is not installed in this interpreter (run with the demo's python through chip run --none)")


@pytest.fixture
def tiny(monkeypatch):
    """The store with 4 experts and small matrices instead of 512 x (1280 x 2560, 2560 x 640)."""
    import bf4_store as S
    monkeypatch.setattr(S, "EXPERTS", 4)
    monkeypatch.setattr(S, "SHAPES", {"gate_up": (64, 96), "down": (96, 32)})
    return S


@needs_torch
def test_pack_and_unpack_are_inverse_for_every_signed_code():
    import torch
    import bf4_store as S
    code = torch.arange(-7, 8, dtype=torch.int8).repeat(2)[:30].reshape(3, 10)
    assert torch.equal(S.unpack_codes(S.pack_codes(code)), code)
    big = (torch.randint(-7, 8, (5, 7, 64))).to(torch.int8)
    p = S.pack_codes(big)
    assert p.dtype == torch.uint8 and p.shape == (5, 7, 32) and torch.equal(S.unpack_codes(p), big)


@needs_torch
def test_dequantize_equals_the_quantizers_own_dequantize():
    import torch
    import gptq_bf4 as G
    import bf4_store as S
    g = torch.Generator().manual_seed(1)
    W = torch.randn(2, 32, 64, generator=g) * 0.02
    H = torch.eye(64)[None].repeat(2, 1, 1)
    deq, code, expo = G.gptq(W, H)
    assert torch.equal(S.dequantize(S.pack_codes(code), expo), deq)


@needs_torch
def test_a_layer_is_written_hashed_read_back_and_a_missing_expert_is_refused(tiny, tmp_path):
    import torch
    S = tiny
    g = torch.Generator().manual_seed(2)
    w = S.LayerWriter(tmp_path, 7, {"quantizer": "test"})
    ref = {}
    for kind, (out, n) in S.SHAPES.items():
        code = torch.randint(-7, 8, (4, out, n), generator=g).to(torch.int8)
        expo = torch.randint(-20, -5, (4, out // 16, n), generator=g).to(torch.int8)
        ref[kind] = (code, expo)
        w.put([0, 1], kind, code[:2], expo[:2])
    with pytest.raises(RuntimeError, match="never written"):
        w.finish([0, 0, 0, 0])
    for kind in S.SHAPES:
        w.put([2, 3], kind, ref[kind][0][2:], ref[kind][1][2:])
    meta = w.finish([5, 6, 7, 8])
    assert meta["tokens_per_expert"] == [5, 6, 7, 8] and meta["params"] == {"quantizer": "test"} and S.has_layer(tmp_path, 7) and not S.has_layer(tmp_path, 8)
    st = S.LayerStore(tmp_path, 7)
    st.verify()
    for kind in S.SHAPES:
        want = S.dequantize(S.pack_codes(ref[kind][0]), ref[kind][1])
        assert torch.equal(st.slice(kind, 0, 4, torch.float32), want)
        assert torch.equal(st.slice(kind, 2, 3, torch.float32), want[2:3])
    (tmp_path / "layer-07" / "down.exps.npy").write_bytes(b"x" + (tmp_path / "layer-07" / "down.exps.npy").read_bytes()[1:])
    with pytest.raises(RuntimeError, match="hash differs"):
        st.verify()


@needs_torch
def test_the_wrapper_serves_expert_tensors_of_stored_layers_and_nothing_else(tiny, tmp_path):
    import torch
    S = tiny
    w = S.LayerWriter(tmp_path, 3, {})
    codes = {}
    for kind, (out, n) in S.SHAPES.items():
        code = torch.randint(-7, 8, (4, out, n)).to(torch.int8)
        expo = torch.full((4, out // 16, n), -8, dtype=torch.int8)
        codes[kind] = S.dequantize(S.pack_codes(code), expo)
        w.put([0, 1, 2, 3], kind, code, expo)
    w.finish([1, 1, 1, 1])

    class Ck:
        def tensor_slice(self, name, selection):
            return ("checkpoint", name)

    undo = S.install(Ck, tmp_path)
    ck = Ck()
    sel = (slice(1, 3), slice(None), slice(None))
    got = ck.tensor_slice("model.language_model.layers.3.mlp.experts.gate_up_proj", sel)
    assert got.dtype == torch.bfloat16 and torch.equal(got.float(), codes["gate_up"][1:3])
    got = ck.tensor_slice("model.language_model.layers.3.mlp.experts.down_proj", (slice(2, 3), slice(None), slice(None)))
    assert got.shape == (1, 96, 32) and torch.equal(got.float(), codes["down"][2:3])
    assert ck.tensor_slice("model.language_model.layers.4.mlp.experts.down_proj", sel) == ("checkpoint", "model.language_model.layers.4.mlp.experts.down_proj")   # no directory: the checkpoint
    assert ck.tensor_slice("model.language_model.layers.3.mlp.router.weight", sel)[0] == "checkpoint"
    with pytest.raises(ValueError, match="whole experts only"):
        ck.tensor_slice("model.language_model.layers.3.mlp.experts.down_proj", (slice(0, 1), slice(0, 8), slice(None)))
    undo()
    assert ck.tensor_slice("model.language_model.layers.3.mlp.experts.down_proj", sel)[0] == "checkpoint"
    undo = S.install(Ck, tmp_path, dtype=torch.float32)
    assert Ck().tensor_slice("model.language_model.layers.3.mlp.experts.down_proj", sel).dtype == torch.float32
    undo()


@needs_torch
def test_strict_refuses_a_layer_without_a_directory_instead_of_reading_the_checkpoint(tiny, tmp_path):
    import torch
    S = tiny
    w = S.LayerWriter(tmp_path, 1, {})
    for kind, (out, n) in S.SHAPES.items():
        w.put([0, 1, 2, 3], kind, torch.zeros(4, out, n, dtype=torch.int8), torch.zeros(4, out // 16, n, dtype=torch.int8))
    w.finish([0, 0, 0, 0])

    class Ck:
        def tensor_slice(self, name, selection):
            return "checkpoint"

    undo = S.install(Ck, tmp_path, strict=True)
    sel = (slice(0, 1), slice(None), slice(None))
    assert Ck().tensor_slice("model.language_model.layers.1.mlp.experts.down_proj", sel).shape == (1, 96, 32)
    with pytest.raises(FileNotFoundError, match="no finished layer 2"):
        Ck().tensor_slice("model.language_model.layers.2.mlp.experts.gate_up_proj", sel)
    assert Ck().tensor_slice("model.language_model.layers.2.mlp.router.weight", sel) == "checkpoint"                 # only expert tensors are strict
    assert Ck().tensor_slice("mtp.layers.0.mlp.experts.down_proj", sel) == "checkpoint"                              # the MTP layer is not part of the store (M1 has no MTP)
    undo()
