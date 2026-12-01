"""tt/serve/make_tokenizer_dir.py: the tokenizer directory Strata's server needs, built from a pack's GGUF metadata."""
import json
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "serve"))
import make_tokenizer_dir as M  # noqa: E402

sys.path.insert(0, str(ROOT / "tt" / "tools"))
import paths  # noqa: E402

PACK = paths.DATA / "packs" / "ista-qwen3.8-flash-next-gsq-rco" / "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"


def _str(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def tiny_gguf(path, tokens, merges, types, template="{{ x }}"):
    kv = []
    kv.append(_str("general.architecture") + struct.pack("<I", 8) + _str("qwen"))
    kv.append(_str("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens)) + b"".join(_str(t) for t in tokens))
    kv.append(_str("tokenizer.ggml.merges") + struct.pack("<IIQ", 9, 8, len(merges)) + b"".join(_str(t) for t in merges))
    kv.append(_str("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, len(types)) + b"".join(struct.pack("<i", t) for t in types))
    kv.append(_str("tokenizer.chat_template") + struct.pack("<I", 8) + _str(template))
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))


def test_file_formats_match_what_the_published_pack_uses(tmp_path):
    g = tmp_path / "t.gguf"
    tiny_gguf(g, ["a", "Ġb", "é"], ["a b", "Ġ b"], [1, 1, 3], template="T")
    files = M.build_files(M.read_tokenizer_metadata(str(g)))
    assert files["vocab.json"] == '{"a": 0, "Ġb": 1, "é": 2}'.encode()                 # default separators, not ASCII-escaped
    assert files["merges.txt"] == "a b\r\nĠ b".encode()                                  # CRLF between lines, none at the end
    assert files["token_type.json"] == b"[1, 1, 3]"
    assert files["chat_template.jinja"] == b"T"


def test_a_shard_without_tokenizer_metadata_is_refused(tmp_path):
    g = tmp_path / "shard2.gguf"
    g.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    with pytest.raises(M.G.GGUFError, match="shard 1"):
        M.read_tokenizer_metadata(str(g))


def test_duplicate_tokens_and_length_mismatch_are_refused(tmp_path):
    g = tmp_path / "t.gguf"
    tiny_gguf(g, ["a", "a"], [], [1, 1])
    with pytest.raises(M.G.GGUFError, match="duplicate"):
        M.build_files(M.read_tokenizer_metadata(str(g)))
    tiny_gguf(g, ["a", "b"], [], [1])
    with pytest.raises(M.G.GGUFError, match="token types"):
        M.build_files(M.read_tokenizer_metadata(str(g)))


def test_pins_are_read_from_setup_py():
    pins = M.pinned()
    assert set(pins) >= {"vocab.json", "merges.txt", "token_type.json"}
    assert pins["token_type.json"][0] == 744960 and len(pins["vocab.json"][1]) == 64


@pytest.mark.skipif(not PACK.exists(), reason="the ISTA Q2_0 pack (strata-data/packs) is not on this machine")
def test_real_pack_gives_byte_identical_files_and_a_tokenizer_that_round_trips(tmp_path):
    files = M.build_files(M.read_tokenizer_metadata(str(PACK)))
    assert M.verify(files) == {"vocab.json": "ok", "merges.txt": "ok", "token_type.json": "ok", "chat_template.jinja": "ok"}
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    sys.path.insert(0, str(ROOT / "tools"))
    pytest.importorskip("regex")
    import strata_tokenizer as ST
    vocab = json.loads((tmp_path / "vocab.json").read_text(encoding="utf-8"))
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    tok = ST.Tokenizer(toks, (tmp_path / "merges.txt").read_text(encoding="utf-8").split("\n"), json.loads((tmp_path / "token_type.json").read_text()))
    for text in ["Hello, world!", "def f(x):\n    return x * 2\n", "한국어 문장입니다. 🙂", "  spaces\t\ttabs  "]:
        assert tok.decode(tok.encode(text)) == text
