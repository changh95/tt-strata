"""Q-L A1: the Strata pack -> tt-lab .ttq converter (tt/lab/convert/). CPU only.

- st_io: the streaming safetensors writer and BF16 rounding (round to nearest even, as torch and pack_source do);
- ttq_io: the record `convert-shard` writes for a tensor (routing rules of requant.cpp), the .ttq reader and the record-set check;
- convert_pack: the tensor list and groups from a checkpoint's names, a group's shard from a stand-in pack and checkpoint, the finalizer's
  vision placeholder, the PLE copy;
- (slow) tt-lab's own converter built from the vendored requant.cpp on a tiny shard: its .ttq read back by ttq_io equals ttq_io's plan;
- Q-L B1b: the header's expert count follows the backbone's routed-expert count E (64..512, a multiple of 64) and its reserved low byte
  holds the routed top-k K; a pack-sourced expert or router tensor takes E from the pack (the 256-expert Coder); check_values samples
  experts below each layer's E.
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT / "lab" / "convert"))
import st_io  # noqa: E402
import ttq_io  # noqa: E402

LM = "model.language_model."


def test_bf16_rounding_is_nearest_even_and_refuses_non_finite():
    x = np.array([1.0, 1.00390625, 1.01171875, -2.5, 3.0e-41, 65504.0], dtype=np.float32)
    # 1 + 2^-8 is a tie between 1.0 and 1 + 2^-7: even keeps 1.0; 1 + 3 * 2^-8 ties to 1 + 2^-6 (even)
    got = st_io.bf16_bits(x)
    assert got[0] == 0x3F80 and got[1] == 0x3F80 and got[2] == 0x3F82 and got[3] == 0xC020
    torch = pytest.importorskip("torch")
    r = np.random.default_rng(1).standard_normal(100_000).astype(np.float32) * 3
    want = torch.from_numpy(r).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(st_io.bf16_bits(r), want)
    with pytest.raises(ValueError):
        st_io.bf16_bits(np.array([np.nan], dtype=np.float32))


def test_the_shard_writer_streams_in_order_and_reads_back(tmp_path):
    p = tmp_path / "s.safetensors"
    w = st_io.ShardWriter(p, [("b", "BF16", (2, 3)), ("a", "I64", (2,))])
    w.write("b", np.arange(3, dtype=np.uint16))
    with pytest.raises(ValueError):
        w.write("a", np.zeros(2, dtype=np.int64))                          # b is not complete yet
    w.write("b", np.arange(3, 6, dtype=np.uint16))
    w.write("a", np.array([7, -1], dtype=np.int64))
    w.close()
    h, data = st_io.read_header(p)
    assert h["b"]["shape"] == [2, 3] and h["a"]["dtype"] == "I64" and data % 8 == 0
    assert np.frombuffer(st_io.tensor_bytes(p, "a"), dtype=np.int64).tolist() == [7, -1]
    assert np.frombuffer(st_io.tensor_bytes(p, "b"), dtype=np.uint16).tolist() == list(range(6))
    w = st_io.ShardWriter(tmp_path / "t.safetensors", [("x", "BF16", (4,))])
    w.write("x", np.zeros(2, dtype=np.uint16))
    with pytest.raises(ValueError):
        w.close()                                                           # incomplete


@pytest.mark.parametrize("name, dtype, shape, want", [
    (LM + "layers.0.mlp.experts.gate_up_proj", "BF16", (512, 1280, 2560), (3, 3, (512, 1280, 2560), 512 * 80 * 2560 * 9)),
    (LM + "layers.0.mlp.experts.down_proj", "BF16", (512, 2560, 640), (3, 3, (512, 2560, 640), 512 * 160 * 640 * 9)),
    ("mtp.layers.0.mlp.experts.down_proj", "BF16", (512, 2560, 640), (3, 3, (512, 2560, 640), 512 * 160 * 640 * 9)),
    (LM + "layers.3.self_attn.q_proj.weight", "BF16", (12288, 2560), (8, 2, (12288, 2560), 768 * 2560 * 17)),
    ("lm_head.weight", "BF16", (248320, 2560), (8, 2, (248320, 2560), 15520 * 2560 * 17)),
    (LM + "embed_tokens.weight", "BF16", (248320, 2560), (1, 2, (248320, 2560), 248320 * 2560 * 2)),
    (LM + "layers.0.mlp.gate.weight", "BF16", (512, 2560), (1, 2, (512, 2560), 512 * 2560 * 2)),
    (LM + "layers.0.mlp.shared_expert_gate.weight", "BF16", (1, 2560), (1, 2, (1, 2560), 2560 * 2)),
    (LM + "layers.0.mlp_hyper_connection.block_inject_weight.weight", "BF16", (32, 2560), (1, 2, (32, 2560), 32 * 2560 * 2)),
    (LM + "layers.0.linear_attn.conv1d.weight", "BF16", (10240, 1, 4), (1, 3, (10240, 1, 4), 10240 * 4 * 2)),
    (LM + "layers.1.ple.ple_embedding.layer_multipliers", "I64", (3,), (9, 1, (3,), 24)),
    (LM + "layers.0.linear_attn.A_log", "F32", (48,), (7, 1, (48,), 192)),
])
def test_the_plan_follows_convert_shards_routing(name, dtype, shape, want):
    assert ttq_io.plan_record(name, dtype, shape) == want


def test_the_plan_refuses_what_convert_shard_refuses():
    with pytest.raises(ValueError):
        ttq_io.plan_record(LM + "layers.0.mlp.experts.down_proj", "F32", (512, 2560, 640))
    with pytest.raises(ValueError):
        ttq_io.plan_record(LM + "layers.0.mlp.experts.down_proj", "BF16", (512, 2560, 600))     # K % 64
    with pytest.raises(ValueError):
        ttq_io.plan_record(LM + "layers.3.self_attn.q_proj.weight", "F32", (12288, 2560))
    with pytest.raises(ValueError):
        ttq_io.plan_record("x", "F16", (4,))
    assert ttq_io.destination(LM + "layers.1.ple.ple_embedding.ngram_embedding.shard_7.weight") == "ple"
    assert ttq_io.destination("model.visual.blocks.0.attn.qkv.weight") == "vision" and ttq_io.destination("lm_head.weight") == "model"


def _write_ttq(path, records, head=None, size=None):
    """A finalized .ttq as requant.cpp's finalize_one_ttq lays it out: header, directory, payload area from 1 MiB."""
    h = {"model": 43, "layers": 48, "experts": 512, "dim": 2560, "vocab": 248320, **(head or {})}
    raw = bytearray(size or (1 << 20) + 4096)
    raw[:ttq_io.HEADER.size] = ttq_io.HEADER.pack(ttq_io.MAGIC, 1, h["model"], len(records), 0, ttq_io.HEADER.size, 1 << 20,
                                                  h["layers"], h["experts"], h["dim"], h["vocab"])
    for i, (name, fmt, shape, off, sz) in enumerate(records):
        s = list(shape) + [0] * (4 - len(shape))
        raw[ttq_io.HEADER.size + i * ttq_io.RECORD.size: ttq_io.HEADER.size + (i + 1) * ttq_io.RECORD.size] = \
            ttq_io.RECORD.pack(name.encode(), fmt, len(shape), *s, off, sz)
    Path(path).write_bytes(bytes(raw))


def test_the_ttq_reader_and_the_record_check(tmp_path):
    p = tmp_path / "m.ttq"
    base = 1 << 20
    _write_ttq(p, [("a", 1, (4,), base, 8), ("b", 8, (16, 16), base + 64, 16 * 17)])
    head, recs = ttq_io.read(p)
    assert head["tensor_count"] == 2 and recs[1] == ttq_io.Record("b", 8, 2, (16, 16), base + 64, 272)
    plan = {"a": (1, 1, (4,), 8), "b": (8, 2, (16, 16), 272)}
    assert ttq_io.check_records(head, recs, plan, p.stat().st_size) == []
    bad = ttq_io.check_records(head, recs, {**plan, "c": (1, 1, (1,), 2), "b": (8, 2, (16, 16), 273)}, p.stat().st_size)
    assert any(x.startswith("missing c") for x in bad) and any(x.startswith("b:") for x in bad)
    _write_ttq(p, [("a", 1, (4,), base + 8, 8), ("b", 8, (16, 16), base + 64, 16 * 17)])
    head, recs = ttq_io.read(p)
    assert any("misplaced" in x for x in ttq_io.check_records(head, recs, plan, p.stat().st_size))
    _write_ttq(p, [("a", 1, (4,), base, 128), ("b", 8, (16, 16), base + 64, 16 * 17)])
    head, recs = ttq_io.read(p)
    assert any("overlap" in x for x in ttq_io.check_records(head, recs, {**plan, "a": (1, 1, (4,), 128)}, p.stat().st_size))
    _write_ttq(p, [], head={"experts": 256})
    head, recs = ttq_io.read(p)
    assert ttq_io.check_records(head, recs, {}, p.stat().st_size) == ["header experts = 256, expected 512"]


def test_the_record_check_follows_the_plans_expert_count_and_top_k(tmp_path):
    """Q-L B1b: a 256-expert backbone (the Coder) with top-8 in the header's reserved low byte (0 = 10)."""
    p = tmp_path / "m.ttq"
    base = 1 << 20
    ex, gate, mtp = LM + "layers.0.mlp.experts.down_proj", LM + "layers.0.mlp.gate.weight", "mtp.layers.0.mlp.experts.down_proj"
    plan = {ex: ttq_io.plan_record(ex, "BF16", (256, 32, 64)), gate: ttq_io.plan_record(gate, "BF16", (256, 64)),
            mtp: ttq_io.plan_record(mtp, "BF16", (512, 32, 64))}
    assert ttq_io.plan_experts(plan) == 256 and ttq_io.plan_experts({mtp: plan[mtp]}) == 512 and ttq_io.plan_experts({}) == 512
    recs, off = [], base
    for n in sorted(plan):
        fmt, _rank, shape, size = plan[n]
        recs.append((n, fmt, shape, off, size))
        off += (size + 63) // 64 * 64
    _write_ttq(p, recs, head={"experts": 256}, size=off + 64)
    raw = bytearray(p.read_bytes())
    struct.pack_into("<I", raw, 20, 8)                                  # TtqHeader.reserved: top_k = 8
    p.write_bytes(bytes(raw))
    head, got = ttq_io.read(p)
    assert head["experts"] == 256 and head["top_k"] == 8 and head["reserved"] == 8
    assert ttq_io.check_records(head, got, plan, p.stat().st_size) == []
    assert ttq_io.check_records(head, got, plan, p.stat().st_size, expected_top_k=8) == []
    assert ttq_io.check_records(head, got, plan, p.stat().st_size, expected_top_k=10) == ["header top_k = 8, expected 10"]
    assert ttq_io.check_records(head, got, plan, p.stat().st_size, expected_top_k=11) == ["expected top-k 11 is not in 1..10"]
    struct.pack_into("<I", raw, 20, 0)                                  # an older file: reserved 0 reads as top-10
    p.write_bytes(bytes(raw))
    head, got = ttq_io.read(p)
    assert head["top_k"] == 10 and ttq_io.check_records(head, got, plan, p.stat().st_size, expected_top_k=10) == []
    bad = dict(plan)
    bad[ex] = ttq_io.plan_record(ex, "BF16", (96, 32, 64))
    assert "plan expert count 96 is not a multiple of 64 in 64..512" in ttq_io.check_records(head, got, bad, p.stat().st_size)


def _fake_checkpoint(tmp_path, tensors):
    """A checkpoint directory: one safetensors shard per entry of `tensors` {shard: [(name, dtype, shape, raw bytes)]} and its index."""
    weight_map = {}
    for shard, items in tensors.items():
        w = st_io.ShardWriter(tmp_path / shard, [(n, d, s) for n, d, s, _ in items])
        for n, _d, _s, raw in items:
            w.write(n, raw)
            weight_map[n] = shard
        w.close()
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return tmp_path


@pytest.fixture
def cp(monkeypatch):
    import convert_pack as CP
    return CP


def test_text_names_and_groups(cp, tmp_path):
    names = ["lm_head.weight", LM + "embed_tokens.weight", LM + "layers.0.mlp.gate.weight", LM + "layers.12.mlp.gate.weight",
             LM + "layers.1.ple.ple_embedding.layer_multipliers", LM + "layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
             "mtp.fc.weight", "model.visual.blocks.0.norm1.weight"]
    ck = types.SimpleNamespace(names=lambda: names)
    got = cp.text_names(ck)
    assert got == sorted(n for n in names if "visual" not in n and "shard_" not in n)
    g = cp.groups(got)
    assert list(g) == ["global", "layer-00", "layer-01", "layer-12", "mtp"]
    assert g["global"] == ["lm_head.weight", LM + "embed_tokens.weight"] and g["layer-01"] == [LM + "layers.1.ple.ple_embedding.layer_multipliers"]
    with pytest.raises(ValueError):
        cp.text_names(types.SimpleNamespace(names=lambda: names + [LM + "layers.0.something_new.weight"]))


def test_a_group_shard_from_the_pack_and_the_checkpoint(cp, tmp_path, monkeypatch):
    """Pack tensors are the pack's values rounded to BF16 (experts built in chunks of experts, every chunk asked for by its lead); checkpoint
    tensors are copied byte for byte; a pack tensor whose shape differs from the checkpoint's is refused."""
    rng = np.random.default_rng(2)
    E, R, K = 5, 32, 64
    experts = rng.standard_normal((E, R, K)).astype(np.float32)
    dense = rng.standard_normal((32, 64)).astype(np.float32)
    mult = np.array([3, 1, 4], dtype=np.int64)
    ex, de, mu = LM + "layers.1.mlp.experts.down_proj", LM + "layers.1.mlp.shared_expert.down_proj.weight", cp.PLE_CONSTANTS[0]
    (tmp_path / "ck").mkdir()
    ck_dir = _fake_checkpoint(tmp_path / "ck", {
        "a.safetensors": [(ex, "BF16", (E, R, K), np.zeros(E * R * K, np.uint16)), (de, "BF16", (32, 64), np.zeros(32 * 64, np.uint16))],
        "b.safetensors": [(mu, "I64", (3,), mult)]})
    ck = cp.Checkpoint(ck_dir)
    leads = []

    def build(pack, name, lead=None):
        if name == ex:
            leads.append(lead)
            return experts[lead[0]:lead[1]].copy()
        assert name == de and lead is None
        return dense.copy()
    monkeypatch.setattr(cp.PS, "build", build)
    shard = tmp_path / "g.safetensors"
    stats = cp.write_group(shard, sorted([ex, de, mu]), None, ck, expert_chunk=2)
    assert leads == [(0, 2), (2, 4), (4, 5)] and stats["pack"] == 2 and stats["checkpoint"] == 1
    h, _ = st_io.read_header(shard)
    assert h[ex]["shape"] == [E, R, K] and h[mu]["dtype"] == "I64"
    assert np.array_equal(np.frombuffer(st_io.tensor_bytes(shard, ex), np.uint16), st_io.bf16_bits(experts).reshape(-1))
    assert np.array_equal(np.frombuffer(st_io.tensor_bytes(shard, de), np.uint16), st_io.bf16_bits(dense).reshape(-1))
    assert np.frombuffer(st_io.tensor_bytes(shard, mu), np.int64).tolist() == [3, 1, 4]
    monkeypatch.setattr(cp.PS, "build", lambda pack, name, lead=None: dense[:16].copy())
    with pytest.raises(ValueError):
        cp.write_group(tmp_path / "h.safetensors", [de], None, ck)


def test_finalize_makes_and_removes_the_vision_placeholder(cp, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / ttq_io.MODEL_DIR_FILE).write_bytes(b"")
    seen = tmp_path / "seen.txt"
    args = tmp_path / "args.txt"
    fake = tmp_path / "lab"
    fake.write_text(f"#!/bin/sh\nls {out} > {seen}\necho \"$@\" >> {args}\n")
    fake.chmod(0o755)
    cp.finalize(str(fake), out)
    assert ttq_io.VISION_DIR_FILE in seen.read_text() and ttq_io.VISION_FILE in seen.read_text().split()
    assert not (out / ttq_io.VISION_FILE).exists() and not (out / ttq_io.VISION_DIR_FILE).exists()
    assert not (out / ttq_io.MODEL_DIR_FILE).exists()
    (out / ttq_io.MODEL_DIR_FILE).write_bytes(b"")
    cp.finalize(str(fake), out, 8)                                      # Q-L B1b: the top-k goes to the finalizer
    assert args.read_text().splitlines() == [f"finalize-ttq {out}", f"finalize-ttq {out} 8"]


def test_a_coder_packs_expert_count_and_top_k(cp):
    """Q-L B1b: a pack-sourced expert or router tensor takes E from the pack's GGUF entry (an expert-pruned Coder: 256 of the
    checkpoint's 512), checkpoint-sourced ones (MTP) and non-routed tensors keep the checkpoint's shape; the top-k is the pack's
    `<arch>.expert_used_count`."""
    ex, gate, sh = LM + "layers.0.mlp.experts.gate_up_proj", LM + "layers.0.mlp.gate.weight", LM + "layers.0.mlp.shared_expert_gate.weight"
    mtp = "mtp.layers.0.mlp.experts.gate_up_proj"
    info = {ex: (None, "BF16", (512, 1280, 2560), 0, 0), gate: (None, "BF16", (512, 2560), 0, 0), sh: (None, "BF16", (1, 2560), 0, 0),
            mtp: (None, "BF16", (512, 1280, 2560), 0, 0)}
    ck = types.SimpleNamespace(info=info)
    kv = {"general.architecture": "qwen38", "qwen38.expert_used_count": 8}
    entries = {cp.PS.MAP[ex].parts[0]: types.SimpleNamespace(shape=(256, 640, 2560), header={"kv": kv}),
               cp.PS.MAP[gate].parts[0]: types.SimpleNamespace(shape=(256, 2560), header={"kv": kv})}
    pack = types.SimpleNamespace(entries=entries)
    assert cp.effective_shape(ex, pack, ck) == (256, 1280, 2560) and cp.effective_shape(gate, pack, ck) == (256, 2560)
    assert cp.effective_shape(sh, pack, ck) == (1, 2560) and cp.effective_shape(mtp, pack, ck) == (512, 1280, 2560)
    assert cp.effective_shape(ex, None, ck) == (512, 1280, 2560)
    p = cp.plan([ex, gate, mtp], ck, pack)
    assert p[ex][2] == (256, 1280, 2560) and p[mtp][2] == (512, 1280, 2560) and ttq_io.plan_experts(p) == 256
    assert cp.pack_top_k(pack) == 8 and cp.pack_top_k(None) is None
    assert cp.pack_top_k(types.SimpleNamespace(entries={"x": types.SimpleNamespace(header={"kv": {}})})) is None
    entries[cp.PS.MAP[gate].parts[0]] = types.SimpleNamespace(shape=(96, 2560), header={"kv": {"qwen38.expert_used_count": 6}})
    with pytest.raises(ValueError):
        cp.effective_shape(gate, pack, ck)                              # not a multiple of 64
    with pytest.raises(ValueError):
        cp.pack_top_k(pack)                                             # shards disagree


def test_check_values_samples_experts_below_each_layers_count():
    import check_values as CV
    assert CV.experts_for(512, None) == list(CV.DEFAULT_EXPERTS)
    assert CV.experts_for(256, None) == [0, 1, 63, 127, 128, 191, 255]
    assert CV.experts_for(64, None) == [0, 1, 63]
    assert CV.experts_for(256, [3, 200]) == [3, 200]
    with pytest.raises(ValueError):
        CV.experts_for(256, [0, 256])


def test_the_scratch_dir_is_cleared_at_the_end(cp, tmp_path):
    """A stopped run's group shards are deleted; the default OUT/scratch goes when empty; a --scratch dir of the user's stays, and so
    does anything in it that is not a group shard of ours."""
    s = tmp_path / "scratch"
    s.mkdir()
    (s / "layer-03.safetensors").write_bytes(b"x")
    cp.clear_scratch(s, ["global", "layer-03", "mtp"], remove_dir=True)
    assert not s.exists()
    cp.clear_scratch(s, ["global"], remove_dir=True)                    # a rerun after it is gone
    s.mkdir()
    (s / "global.safetensors").write_bytes(b"x")
    cp.clear_scratch(s, ["global"], remove_dir=False)
    assert s.is_dir() and not any(s.iterdir())
    (s / "notes.txt").write_text("keep")
    cp.clear_scratch(s, ["global"], remove_dir=True)
    assert (s / "notes.txt").read_text() == "keep"


def test_the_ple_copy_is_the_packs_bytes(cp, tmp_path, monkeypatch):
    monkeypatch.setattr(cp.PS, "PLE_PARTS", 2)
    monkeypatch.setattr(cp.PS, "PLE_PART_ROWS", 3)
    payload = bytes(range(256)) * 3
    payload = payload[:2 * 3 * 90]
    f = tmp_path / "pack.gguf"
    f.write_bytes(b"H" * 100 + b"x" * 28 + payload + b"tail")
    entry = types.SimpleNamespace(path=str(f), header={"data_offset": 100}, tensor={"offset": 28, "type_name": "IQ4_NL"}, shape=(6, 160))
    pack = types.SimpleNamespace(entries={cp.PS.PLE_TABLE: entry})
    out = tmp_path / "out"
    out.mkdir()
    info = cp.copy_ple(pack, out, log=lambda m: None)
    assert (out / cp.PLE_TABLE_FILE).read_bytes() == payload and (out / cp.PLE_FORMAT_FILE).read_text() == "iq4_nl\n"
    assert info["bytes"] == len(payload) and info["offset"] == 128
    entry.tensor["type_name"] = "Q8_0"
    with pytest.raises(ValueError):
        cp.copy_ple(pack, out, log=lambda m: None)


@pytest.mark.slow
def test_tt_labs_own_converter_writes_what_the_plan_says(tmp_path):
    """Build lab_convert from the vendored requant.cpp, convert a tiny shard (an expert tensor, a bfp8 dense, a BF16 router, an I64
    constant), finalize it, and read the .ttq back: every record equals ttq_io's plan, and the vision placeholder protocol works with the
    real finalizer (only the model .ttq is left)."""
    if shutil.which("g++") is None:
        pytest.skip("no g++")
    import convert_pack as CP
    exe = tmp_path / "lab-convert"
    subprocess.run([str(TT / "lab" / "convert" / "build_lab_convert.sh"), str(exe)], check=True)
    rng = np.random.default_rng(3)
    names = {LM + "layers.0.mlp.experts.down_proj": ("BF16", (64, 32, 128)), LM + "layers.0.linear_attn.out_proj.weight": ("BF16", (32, 64)),
             LM + "layers.0.mlp.gate.weight": ("BF16", (64, 64)), CP.PLE_CONSTANTS[0]: ("I64", (3,))}
    shard = tmp_path / "s.safetensors"
    w = st_io.ShardWriter(shard, [(n, d, s) for n, (d, s) in sorted(names.items())])
    values = {}
    for n, (d, s) in sorted(names.items()):
        if d == "I64":
            w.write(n, np.array([1, 2, 3], dtype=np.int64))
        else:
            values[n] = rng.standard_normal(s).astype(np.float32)
            w.write(n, st_io.bf16_bits(values[n]))
    w.close()
    out = tmp_path / "out"
    out.mkdir()
    subprocess.run([str(exe), "convert-shard", str(shard), str(out)], check=True)
    CP.finalize(str(exe), out, 8)
    head, recs = ttq_io.read(out / ttq_io.MODEL_FILE)
    plan = {n: ttq_io.plan_record(n, d, s) for n, (d, s) in names.items()}
    assert head["experts"] == 64 and head["top_k"] == 8                 # Q-L B1b: E from the records, K from the finalizer's argument
    assert ttq_io.check_records(head, recs, plan, (out / ttq_io.MODEL_FILE).stat().st_size, expected_top_k=8) == []
    assert sorted(os.listdir(out)) == [ttq_io.MODEL_FILE]
    bad = subprocess.run([str(exe), "finalize-ttq", str(out), "11"], capture_output=True)
    assert bad.returncode != 0


KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


def iq4nl_rows_reference(raw: bytes) -> np.ndarray:
    """ggml's dequantize_row_iq4_nl (d * kvalues_iq4nl[nibble], low nibbles first) on 90-byte rows, then nearest-even BF16: uint16 [rows, 160]."""
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
    qs = blocks[:, 2:]
    vals = np.concatenate([KVALUES_IQ4NL[qs & 0x0F], KVALUES_IQ4NL[qs >> 4]], axis=1) * d[:, None]
    return st_io.bf16_bits(vals).reshape(-1, 160)


@pytest.mark.slow
def test_tt_labs_iq4nl_row_decode_is_ggmls_rounded_to_bf16(tmp_path):
    """The patched tt-lab decodes a Strata pack's IQ4_NL PLE rows to the values our stack serves: ggml's dequant, then nearest-even BF16
    (pack_source's n-gram rows), bit for bit, on 4,096 random rows whose fp16 scales cover every finite exponent (subnormals and negative
    scales included); and through Strata's own ggml code (tt/tools/dequant.py) where it builds. The BFP4 path still decodes tt-lab's own
    rows as before (its packer's rows round-trip through the same switch)."""
    if shutil.which("g++") is None:
        pytest.skip("no g++")
    exe = tmp_path / "lab-convert"
    subprocess.run([str(TT / "lab" / "convert" / "build_lab_convert.sh"), str(exe)], check=True)
    rng = np.random.default_rng(4)
    rows = 4096
    raw = bytearray(rng.integers(0, 256, size=rows * 90, dtype=np.uint8).tobytes())
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    for i in range(blocks.shape[0]):                       # finite fp16 scales: exponent field 0..30, any sign and mantissa
        h = int(rng.integers(0, 0x7C00)) | (int(rng.integers(0, 2)) << 15)
        raw[i * 18: i * 18 + 2] = h.to_bytes(2, "little")
    raw = bytes(raw)
    src = tmp_path / "rows.bin"
    src.write_bytes(raw)
    out = tmp_path / "rows.bf16"
    subprocess.run([str(exe), "ple-decode", str(src), str(out), "iq4_nl"], check=True)
    got = np.fromfile(out, dtype=np.uint16).reshape(rows, 160)
    assert np.array_equal(got, iq4nl_rows_reference(raw))
    try:
        sys.path.insert(0, str(TT / "tools"))
        import dequant
        ggml = dequant.dequantize("IQ4_NL", raw, rows * 160)
    except Exception as e:                                  # noqa: BLE001  (no C compiler for Strata's ggml here)
        pytest.skip(f"Strata's ggml dequant not available: {e}")
    assert np.array_equal(got.reshape(-1), st_io.bf16_bits(ggml))


def test_the_ple_format_note_is_what_the_patched_reader_expects(tmp_path):
    """convert_pack writes `ple-table.format` = iq4_nl beside ple-table.bin; tt-lab's patch reads the first word of that file next to the
    table (requant.cpp ple_row_format_for): the two agree on the name and the word."""
    import convert_pack as CP
    src = (TT / "lab" / "extra_code" / "qwen38_flash_next_regen" / "src" / "requant.cpp").read_text()
    assert '"/ple-table.format"' in src and 'word == "iq4_nl"' in src
    assert CP.PLE_FORMAT_FILE == "ple-table.format" and CP.PLE_TABLE_FILE == "ple-table.bin"


def _tt_lab_section(values: np.ndarray, bits: int) -> np.ndarray:
    """tt-lab's pack_bfp_section and back (requant.cpp:34-81): the exponent is the section's largest, or one less where that has the smaller
    squared error; magnitudes round half up and clamp. float32 in, float32 out (16 values)."""
    def unpacked(e):
        scale = np.float32(np.ldexp(np.float32(1.0), int(e) - 127 - (bits - 1)))
        mag = np.minimum(np.floor(np.abs(values) / scale + np.float32(0.5)), (1 << bits) - 1)
        return np.where(np.signbit(values), -scale * mag, scale * mag).astype(np.float32)
    nz = values[values != 0]
    if nz.size == 0:
        return np.zeros(16, np.float32)
    emax = int(((np.abs(nz).view(np.uint32) >> 23) & 255).max())
    if emax <= 1:
        return unpacked(emax)
    err = lambda e: float(((unpacked(e).astype(np.float64) - values.astype(np.float64)) ** 2).sum())   # noqa: E731
    return unpacked(emax - 1) if err(emax - 1) < err(emax) else unpacked(emax)


@pytest.mark.slow
@pytest.mark.parametrize("fmt, bits, axis_group", [("bfp4", 3, 16), ("bfp8q", 7, 16)])
def test_the_strip_decoders_invert_tt_labs_packers(tmp_path, fmt, bits, axis_group):
    """ttq_io's decoders read tt-lab's own packer output (`lab_convert pack-strips`, pack_bfp4_strip / pack_bfp8_qstrip) back to exactly
    tt-lab's quantized values, with 16 consecutive columns of one row sharing an exponent; 2,560 columns cross the 2,048-column chunk."""
    if shutil.which("g++") is None:
        pytest.skip("no g++")
    exe = tmp_path / "lab-convert"
    subprocess.run([str(TT / "lab" / "convert" / "build_lab_convert.sh"), str(exe)], check=True)
    rows, cols = 32, 2560
    x = (np.random.default_rng(5).standard_normal((rows, cols)) * np.exp2(np.random.default_rng(6).integers(-4, 4, (rows, 1)))).astype(np.float32)
    x[3, 100:116] = 0.0
    (tmp_path / "x.f32").write_bytes(x.tobytes())
    subprocess.run([str(exe), "pack-strips", str(tmp_path / "x.f32"), str(rows), str(cols), fmt, str(tmp_path / "p.bin")], check=True)
    raw = (tmp_path / "p.bin").read_bytes()
    got = (ttq_io.decode_bfp4_strips if fmt == "bfp4" else ttq_io.decode_bfp8_qstrips)(raw, rows, cols)
    want = np.stack([np.concatenate([_tt_lab_section(x[r, c:c + 16], bits) for c in range(0, cols, 16)]) for r in range(rows)])
    assert np.array_equal(got, want)


@pytest.mark.slow
def test_the_ple_table_lives_in_anonymous_memory(tmp_path):
    """PleTableMemory (the one source of tt-lab's HostPleTable and BmFastPleTable): after load the process holds no mapping of the table
    file and no fd to it, and rows decoded after the file was overwritten are still the original rows (the reader never touches the
    file after open). The format note beside the table picks the IQ4_NL decode."""
    if shutil.which("g++") is None:
        pytest.skip("no g++")
    exe = tmp_path / "lab-convert"
    subprocess.run([str(TT / "lab" / "convert" / "build_lab_convert.sh"), str(exe)], check=True)
    rng = np.random.default_rng(7)
    rows = 3000
    raw = bytearray(rng.integers(0, 256, size=rows * 90, dtype=np.uint8).tobytes())
    for i in range(rows * 5):
        raw[i * 18: i * 18 + 2] = (int(rng.integers(0, 0x7C00)) | (int(rng.integers(0, 2)) << 15)).to_bytes(2, "little")
    raw = bytes(raw)
    table = tmp_path / "ple-table.bin"
    table.write_bytes(raw)
    (tmp_path / "ple-table.format").write_text("iq4_nl\n")
    out = tmp_path / "rows.bf16"
    p = subprocess.Popen([str(exe), "ple-mem-check", str(table), str(out)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    line = p.stdout.readline().split()
    assert line[:3] == ["loaded", "maps=0", "fds=0"] and line[3] == f"rows={rows}" and float(line[4].split("=")[1]) > 0
    with open(table, "r+b") as f:                         # the same file, its bytes all changed: any later file read would see them
        f.write(bytes(len(raw)))
    p.stdin.write("go\n")
    p.stdin.flush()
    assert p.wait(timeout=60) == 0
    got = np.fromfile(out, dtype=np.uint16).reshape(rows, 160)
    assert np.array_equal(got, iq4nl_rows_reference(raw))


def test_the_ple_readers_use_the_memory_copy_only():
    """tt-lab's two PLE table readers load through PleTableMemory and keep no file mapping, fd or madvise of their own."""
    src = TT / "lab" / "extra_code" / "qwen38_flash_next_regen" / "src"
    host = (src / "qwen38_weights.h").read_text()
    fast = (src / "qwen38_bm_dev_util.h").read_text()
    for name, text, cls in (("HostPleTable", host, "class HostPleTable"), ("BmFastPleTable", fast, "class BmFastPleTable")):
        body = text[text.index(cls):]
        body = body[:body.index("\n};\n")]
        assert "mem_.load(path" in body and "PleTableMemory mem_;" in body, name
        for banned in ("mmap(", "madvise(", "::open(", "MADV_"):
            assert banned not in body, (name, banned)
    assert "const PleTableMemory &memory() const" in fast                       # prefill2's C API reports its size, load time and format


@pytest.mark.slow
def test_the_ple_load_refuses_a_host_without_the_room(tmp_path):
    """PleTableMemory throws before allocating when MemAvailable is below the table plus the margin (here a margin of 1 EiB)."""
    if shutil.which("g++") is None:
        pytest.skip("no g++")
    exe = tmp_path / "lab-convert"
    subprocess.run([str(TT / "lab" / "convert" / "build_lab_convert.sh"), str(exe)], check=True)
    table = tmp_path / "ple-table.bin"
    table.write_bytes(bytes(90 * 4))
    r = subprocess.run([str(exe), "ple-mem-check", str(table), str(tmp_path / "o.bf16"), str(1 << 60)], capture_output=True, text=True,
                       input="go\n", timeout=60)
    assert r.returncode == 1 and "PLE table: needs 360 bytes of RAM" in r.stderr and "MemAvailable is" in r.stderr


def test_the_loader_literal_audit(tmp_path):
    """check_lab_dir: the names tt-lab's text loaders ask TtqFile::require for, as literals or prefix + literal, vision files left out;
    a literal is matched when some .ttq name contains it."""
    import check_lab_dir as CL
    (tmp_path / "a_weights.h").write_text('ttq.require(prefix + "linear_attn.A_log"); ttq.require("lm_head.weight"); ttq.require(name);')
    (tmp_path / "b_vision.h").write_text('ttq.require("model.visual.merger.weight");')
    lits = CL.require_literals(tmp_path)
    assert set(lits) == {"linear_attn.A_log", "lm_head.weight"}
    names = ["lm_head.weight", LM + "layers.0.linear_attn.A_log"]
    assert CL.unmatched(lits, names) == [] and CL.unmatched(lits, names[:1]) == ["linear_attn.A_log"]
    real = CL.require_literals()
    assert len(real) >= 40 and "mlp.experts.gate_up_proj" in real and not any("visual" in k for k in real)
