"""tt/quant/pack_source.py with a fake pack (numpy arrays in GGUF shape) and a fake checkpoint class: the map's coverage of the real pack header,
orientation, the gate/up order, transforms, expert slices, the checkpoint hooks and the n-gram row reader. Device-free; torch tests need the demo's
python."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "quant"))
sys.path.insert(0, str(ROOT / "tt" / "tools"))
import pack_source as P  # noqa: E402
import paths  # noqa: E402

HEADER = paths.DATA / "packs" / "header-only" / "Q2_0-00001.header.gguf"
INDEX = paths.CHECKPOINT / "model.safetensors.index.json"


class FakePack:
    """`Pack`'s read interface over numpy arrays held in the GGUF numpy shape (reversed `ne`)."""

    def __init__(self, arrays):
        self.arrays = arrays
        self.entries = {k: None for k in arrays}
        self.files = ()

    def full(self, name):
        return self.arrays[name].astype(np.float32)

    def leading_slice(self, name, a, b):
        return self.arrays[name][a:b].astype(np.float32)

    def array(self, name, start=0, count=None):
        if name in self.arrays:
            flat = self.arrays[name].astype(np.float32).ravel()
            return flat[start:None if count is None else start + count]
        return P.Pack.array(self, name, start, count)                     # a real file entry (the n-gram table below)


@pytest.mark.skipif(not HEADER.exists() or not INDEX.exists(), reason="needs the Q2_0 header file and the checkpoint index")
def test_the_map_uses_every_pack_tensor_and_covers_every_backbone_tensor():
    pk = P.Pack.open([HEADER])
    used = {p for s in P.MAP.values() for p in s.parts}
    assert used == set(pk.entries)                                          # 1,223 tensors, none left over, none missing
    wmap = json.loads(INDEX.read_text())["weight_map"]
    backbone = [n for n in wmap if n.startswith(P.LM) and "visual" not in n]
    unmapped = sorted(n for n in backbone if n not in P.MAP and not P.PLE_PART.match(n))
    assert unmapped == [f"{P.LM}layers.1.ple.ple_embedding.{k}" for k in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")]
    assert all(n in wmap for n in P.MAP)
    for name, spec in P.MAP.items():                                        # shapes: the pack's parts give the checkpoint's shape
        shape = [pk.entries[p].shape for p in spec.parts]
        if spec.axis is not None:
            joined = list(shape[0])
            joined[spec.axis] = sum(s[spec.axis] for s in shape)
            shape = [tuple(joined)]
        got = spec.shape or shape[0]
        assert int(np.prod(got)) == int(np.prod(shape[0])), name


def test_gate_and_up_are_joined_gate_first_and_experts_are_sliced_without_the_rest():
    gate = np.arange(4 * 3 * 2, dtype=np.float32).reshape(4, 3, 2)          # 4 experts, 3 outputs, 2 inputs
    up = -gate - 1
    down = np.arange(4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3)
    pk = FakePack({"blk.0.ffn_gate_exps.weight": gate, "blk.0.ffn_up_exps.weight": up, "blk.0.ffn_down_exps.weight": down})
    gu = P.build(pk, f"{P.LM}layers.0.mlp.experts.gate_up_proj", (1, 3))
    assert gu.shape == (2, 6, 2) and (gu[:, :3] == gate[1:3]).all() and (gu[:, 3:] == up[1:3]).all()
    assert (P.build(pk, f"{P.LM}layers.0.mlp.experts.down_proj") == down).all()


def test_transforms_alog_reshapes_and_split_indexer():
    a_log = np.linspace(-1.0, 2.0, 48)                                       # checkpoint order
    pack_order = [(i % 16) * 3 + i // 16 for i in range(48)]                 # pack head i holds checkpoint head pack_order[i]
    pk = FakePack({"blk.0.ssm_a": -np.exp(a_log[pack_order]), "blk.0.ssm_conv1d.weight": np.arange(4 * 10240, dtype=np.float32).reshape(4, 10240).T.copy(),
                   "blk.3.indexer.q_proj.weight": np.ones((512, 2560), np.float32), "blk.3.indexer.k_proj.weight": np.zeros((128, 2560), np.float32),
                   "blk.0.ffn_gate_inp_shexp.weight": np.arange(2560, dtype=np.float32)})
    assert np.allclose(P.build(pk, f"{P.LM}layers.0.linear_attn.A_log"), a_log)
    assert P.build(pk, f"{P.LM}layers.0.linear_attn.conv1d.weight").shape == (10240, 1, 4)
    qk = P.build(pk, f"{P.LM}layers.3.self_attn.indexer.index_qk_proj.weight")
    assert qk.shape == (640, 2560) and qk[:512].all() and not qk[512:].any()
    assert P.build(pk, f"{P.LM}layers.0.mlp.shared_expert_gate.weight").shape == (1, 2560)


def test_install_serves_pack_tensors_and_leaves_the_rest_to_the_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    import types
    mod = types.ModuleType("fake_ckpt_mod")
    sys.modules["fake_ckpt_mod"] = mod

    class Ckpt:
        def tensor(self, name):
            return torch.full((2,), 7.0, dtype=torch.bfloat16)

        def tensor_slice(self, name, selection):
            return torch.zeros(1)

        def tensor_rows(self, name, indices):
            return torch.zeros(1)
    Ckpt.__module__ = "fake_ckpt_mod"
    mod.Qwen38CheckpointRowReader = lambda checkpoint, name: ("checkpoint reader", name)
    ple = types.ModuleType("fake_ple")
    ple.Qwen38CheckpointRowReader = mod.Qwen38CheckpointRowReader

    # an n-gram table of F32 rows in a real file (the reader preads it), plus two small tensors
    table = (np.arange(3 * P.PLE_DIM, dtype=np.float32) / 7).reshape(3, P.PLE_DIM)
    f = tmp_path / "t.bin"
    f.write_bytes(b"\0" * 32 + table.tobytes())
    gate = np.arange(4 * 3 * 2, dtype=np.float32).reshape(4, 3, 2)
    pk = FakePack({"blk.0.ffn_gate_exps.weight": gate, "blk.0.ffn_up_exps.weight": gate + 100, "output.weight": np.eye(2, dtype=np.float32)})
    pk.entries[P.PLE_TABLE] = P._Entry(str(f), {"data_offset": 32}, {"ne": [P.PLE_DIM, 3], "type": 0, "type_name": "F32", "offset": 0})
    old_rows = P.PLE_PART_ROWS
    P.PLE_PART_ROWS = 1                                                     # 3 parts of one row each
    try:
        undo = P.install(Ckpt, ple, pk)
        c = Ckpt()
        t = c.tensor("lm_head.weight")
        assert t.dtype == torch.bfloat16 and t.tolist() == [[1.0, 0.0], [0.0, 1.0]]
        assert c.tensor("mtp.fc_hidden.weight").tolist() == [7.0, 7.0]                       # not in the pack: the checkpoint's
        gu = c.tensor_slice(f"{P.LM}layers.0.mlp.experts.gate_up_proj", (slice(1, 2), slice(None), slice(None)))
        assert gu.shape == (1, 6, 2) and gu[0, 3, 0].item() == 106.0
        part2 = f"{P.LM}layers.1.ple.ple_embedding.ngram_embedding.shard_2.weight"
        rows = c.tensor_rows(part2, torch.tensor([0, 0], dtype=torch.long))
        assert rows.shape == (2, P.PLE_DIM) and torch.equal(rows[0], torch.from_numpy(table[2]).to(torch.bfloat16))
        r = ple.Qwen38CheckpointRowReader(c, part2)
        assert r.rows == 1 and r.row_shape == (P.PLE_DIM,) and r.shard == "t.bin"
        r.prove_identity("test")
        got = torch.frombuffer(bytearray(b"".join(r.read_rows([0]))), dtype=torch.bfloat16)
        assert torch.equal(got, rows[0])                                    # the reader's own bf16 rounding equals torch's
        assert torch.equal(r.read(torch.tensor([[0]], dtype=torch.long))[0, 0], rows[0])
        r.close()
        assert ple.Qwen38CheckpointRowReader(c, "other")[0] == "checkpoint reader"
        undo()
        assert c.tensor("lm_head.weight").tolist() == [7.0, 7.0] and ple.Qwen38CheckpointRowReader(c, part2)[0] == "checkpoint reader"
    finally:
        P.PLE_PART_ROWS = old_rows
        sys.modules.pop("fake_ckpt_mod", None)


def test_value_heads_are_reordered_from_the_packs_tiling_to_the_checkpoints_grouping():
    # pack head i = key head i % 16, copy i // 16; checkpoint head c = 3 * key head + copy  (measured, tt/tools/verify_pack_map.py 2026-12-02)
    ck = np.arange(P.V_HEADS, dtype=np.float32)                              # a [48] tensor: value = checkpoint head index
    pack = np.array([(i % 16) * 3 + i // 16 for i in range(48)], dtype=np.float32)
    assert (P._v_heads(pack, 0, 0, 1) == ck).all()
    blocks = np.repeat(pack, 2)                                              # head blocks of 2 behind a 4-row prefix
    x = np.concatenate([np.full(4, -1.0, np.float32), blocks])
    y = P._v_heads(x, 0, 4, 2)
    assert (y[:4] == -1).all() and (y[4:] == np.repeat(ck, 2)).all()
    m = np.stack([blocks, blocks + 100])                                     # along axis 1 (out_proj's input columns)
    assert (P._v_heads(m, 1, 0, 2)[1] == np.repeat(ck, 2) + 100).all()


def test_zero_centred_norms_lose_the_stored_one_and_a_log_is_recovered():
    pk = FakePack({"blk.0.hc_attn_norm.weight": np.array([1.5, 0.75], np.float32),
                   "blk.0.ssm_a": -np.exp(np.array([(i % 16) * 3 + i // 16 for i in range(48)], np.float32) / 10)})
    assert np.allclose(P.build(pk, f"{P.LM}layers.0.attn_hyper_connection.hc_norm.weight"), [0.5, -0.25])
    assert np.allclose(P.build(pk, f"{P.LM}layers.0.linear_attn.A_log"), np.arange(48) / 10, atol=1e-6)


def test_the_row_reader_dequantizes_a_batch_in_one_call_with_the_bytes_of_one_row_at_a_time(tmp_path):
    """IQ4_NL rows (the pack's n-gram table type, 90 B per 160-value row) read in one batch: duplicates, any order, the same BF16 bytes as a
    dequantize call and a rounding per row (the reader's earlier form) and as torch's bf16 conversion."""
    torch = pytest.importorskip("torch")
    import types
    import dequant
    mod = types.ModuleType("fake_ckpt_mod2")
    sys.modules["fake_ckpt_mod2"] = mod

    class Ckpt:
        def tensor(self, name):
            raise KeyError(name)
        tensor_slice = tensor_rows = tensor
    Ckpt.__module__ = "fake_ckpt_mod2"
    mod.Qwen38CheckpointRowReader = lambda checkpoint, name: None
    ple = types.ModuleType("fake_ple2")
    blocks_per_row, block_bytes = P.PLE_DIM // 32, 18
    parts, part_rows = 3, 40
    rng = np.random.default_rng(7)
    raw = rng.integers(0, 256, size=(parts * part_rows, blocks_per_row, block_bytes), dtype=np.uint8)
    scales = rng.uniform(-2.0, 2.0, size=(parts * part_rows, blocks_per_row)).astype(np.float16)
    scales[0, 0] = np.float16(6.5e4)                                        # large values: rounding carries into the exponent
    raw[:, :, :2] = scales.view(np.uint8).reshape(parts * part_rows, blocks_per_row, 2)
    f = tmp_path / "iq4.bin"
    f.write_bytes(b"\0" * 64 + raw.tobytes())
    pk = FakePack({})
    pk.entries[P.PLE_TABLE] = P._Entry(str(f), {"data_offset": 64},
                                       {"ne": [P.PLE_DIM, parts * part_rows], "type": 20, "type_name": "IQ4_NL", "offset": 0})
    old_rows = P.PLE_PART_ROWS
    P.PLE_PART_ROWS = part_rows
    try:
        undo = P.install(Ckpt, ple, pk)
        part = 1
        r = ple.Qwen38CheckpointRowReader(Ckpt(), f"{P.LM}layers.1.ple.ple_embedding.ngram_embedding.shard_{part}.weight")
        assert r._raw_row == 90

        def one_row(row):                                                   # the reader's earlier form: a call per row
            v = dequant.dequantize("IQ4_NL", raw[part * part_rows + row].tobytes(), P.PLE_DIM)
            return (v.view(np.uint32) + 0x7FFF + ((v.view(np.uint32) >> 16) & 1) >> 16).astype("<u2").tobytes()

        def torch_row(row):
            v = dequant.dequantize("IQ4_NL", raw[part * part_rows + row].tobytes(), P.PLE_DIM)
            return torch.from_numpy(v).to(torch.bfloat16).view(torch.int16).numpy().tobytes()

        for request in ([5], [0, 39, 7, 39, 0, 12], list(range(part_rows))[::-1], [3, 3, 3]):
            got = r.read_rows(request)
            assert got == [one_row(i) for i in request] == [torch_row(i) for i in request]
            assert all(type(b) is bytes and len(b) == P.PLE_DIM * 2 for b in got)
        assert r.read_rows_proven([]) == []
        with pytest.raises(IndexError):
            r.read_rows_proven([1, part_rows])
        r.close()
        undo()
    finally:
        P.PLE_PART_ROWS = old_rows
        sys.modules.pop("fake_ckpt_mod2", None)
