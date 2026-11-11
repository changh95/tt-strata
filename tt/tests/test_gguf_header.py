"""tt/tools/gguf_header.py on small synthetic GGUF files. Device-free."""
import struct

import pytest

import gguf_header as gh


def s(text: str) -> bytes:
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def build(path, tensors, alignment=32, extra_tail=b"", file_pad=0):
    """tensors: list of (name, ne, ggml type). Writes a GGUF v3 file with zeroed data; returns the offsets used."""
    kv = [(b"general.architecture", struct.pack("<I", 8) + s("qwen4exp")),
          (b"general.alignment", struct.pack("<I", 4) + struct.pack("<I", alignment)),
          (b"tokenizer.ggml.tokens", struct.pack("<I", 9) + struct.pack("<IQ", 8, 3) + s("a") + s("bb") + s("ccc")),
          (b"some.floats", struct.pack("<I", 9) + struct.pack("<IQ", 6, 4) + struct.pack("<4f", 1, 2, 3, 4))]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, v in kv:
        head += struct.pack("<Q", len(k)) + k + v
    offsets, pos = [], 0
    infos = b""
    for name, ne, gtype in tensors:
        nbytes = gh.tensor_nbytes(ne, gtype)
        offsets.append(pos)
        infos += s(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", d) for d in ne) + struct.pack("<IQ", gtype, pos)
        pos = (pos + nbytes + alignment - 1) // alignment * alignment
    body = head + infos
    pad = (-len(body)) % alignment
    data_len = max((o + gh.tensor_nbytes(ne, t) for o, (_n, ne, t) in zip(offsets, tensors)), default=0)
    with open(path, "wb") as f:
        f.write(body + b"\0" * pad + b"\0" * data_len + extra_tail + b"\0" * file_pad)
    return offsets


TENSORS = [("blk.0.ffn_gate_exps.weight", [128, 4, 2], 42),      # Q2_0: 64 values in 18 bytes
           ("blk.0.attn_q.weight", [64, 2], 8),                  # Q8_0: 32 values in 34 bytes
           ("blk.0.attn_norm.weight", [4], 0),                   # F32
           ("blk.1.ffn_down_exps.weight", [256, 3], 21),         # IQ3_S: 256 values in 110 bytes
           ("token_embd.weight", [512, 2], 20)]                  # IQ4_NL: 32 values in 18 bytes


def test_block_sizes_of_the_types_we_use():
    assert gh.tensor_nbytes([128, 4, 2], 42) == 1024 // 64 * 18
    assert gh.tensor_nbytes([64, 2], 8) == 4 * 34
    assert gh.tensor_nbytes([256, 3], 21) == 3 * 110
    assert gh.tensor_nbytes([512, 2], 20) == 32 * 18
    assert gh.TYPES[42][0] == "Q2_0" and gh.TYPES[30][0] == "BF16" and gh.TYPES[29][0] == "IQ1_M"


def test_header_roundtrip_and_layout_is_consistent(tmp_path):
    p = tmp_path / "t.gguf"
    offsets = build(p, TENSORS)
    h = gh.read_header(str(p))
    assert h["version"] == 3 and h["alignment"] == 32 and h["kv"]["general.architecture"] == "qwen4exp"
    assert h["kv"]["tokenizer.ggml.tokens"] == {"array_of": 8, "length": 3}
    assert [t["name"] for t in h["tensors"]] == [t[0] for t in TENSORS]
    assert [t["offset"] for t in h["tensors"]] == offsets
    assert [t["type_name"] for t in h["tensors"]] == ["Q2_0", "Q8_0", "F32", "IQ3_S", "IQ4_NL"]
    assert gh.check_layout(h) == []
    assert h["data_offset"] % 32 == 0


def test_a_wrong_block_size_table_is_caught_by_the_layout_check(tmp_path, monkeypatch):
    p = tmp_path / "t.gguf"
    build(p, TENSORS)
    monkeypatch.setitem(gh.TYPES, 8, ("Q8_0", 32, 50))             # pretend Q8_0 blocks were 50 bytes: 4 blocks = 200 B, past the 160 B slot
    problems = gh.check_layout(gh.read_header(str(p)))
    assert problems and any("starts at" in x or "data ends" in x for x in problems)


def test_the_check_has_a_known_blind_spot_inside_alignment_padding(tmp_path, monkeypatch):
    # documented limit: a 6-byte error on one 4-block tensor (136 B -> 160 B) still rounds to the same 32-byte slot
    p = tmp_path / "t.gguf"
    build(p, TENSORS)
    monkeypatch.setitem(gh.TYPES, 8, ("Q8_0", 32, 40))
    assert gh.check_layout(gh.read_header(str(p))) == []


def test_trailing_bytes_are_reported(tmp_path):
    p = tmp_path / "t.gguf"
    build(p, TENSORS, file_pad=64)
    assert any("data ends" in x for x in gh.check_layout(gh.read_header(str(p))))


def test_alignment_comes_from_the_metadata(tmp_path):
    p = tmp_path / "t.gguf"
    build(p, TENSORS, alignment=64)
    h = gh.read_header(str(p))
    assert h["alignment"] == 64 and gh.check_layout(h) == []


def test_errors(tmp_path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOPE" + b"\0" * 32)
    with pytest.raises(gh.GGUFError, match="not a GGUF"):
        gh.read_header(str(bad))
    short = tmp_path / "short.gguf"
    build(short, TENSORS)
    data = short.read_bytes()[:60]
    short.write_bytes(data)
    with pytest.raises(gh.GGUFError):
        gh.read_header(str(short))
    with pytest.raises(gh.GGUFError, match="multiple"):
        gh.tensor_nbytes([100], 42)                                 # 100 is not a multiple of 64


def test_summary_counts_bytes_per_type(tmp_path):
    p = tmp_path / "t.gguf"
    build(p, TENSORS)
    sm = gh.summarize(gh.read_header(str(p)))
    assert sm["tensors"] == 5 and sm["by_type"]["Q2_0"] == {"tensors": 1, "bytes": 1024 // 64 * 18}
