#!/usr/bin/env python3
"""Write the tokenizer directory that Strata's server needs (`vocab.json`, `merges.txt`, `token_type.json`, `chat_template.jinja`) from the
metadata of a Strata GGUF pack (Qwen3.8-Flash-Next, ISTA GSQ-RCO). Device-free, standard library only; reads the header of shard 1 and no tensor.

    python3 tt/serve/make_tokenizer_dir.py SHARD1.gguf OUT_DIR [--verify]

The GGUF carries the whole tokenizer in metadata (`tokenizer.ggml.tokens`, `.merges`, `.token_type`, `tokenizer.chat_template`). Strata's setup
fetches the same files as `pack/tokenizer/*` and pins their size and sha-256 (`setup.py:289-293`); `--verify` (and the test) compare our files with those
pins, so the directory is proven to be the one the published Strata packs use, not merely a plausible one.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import gguf_header as G  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
KEYS = ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type", "tokenizer.chat_template")


def read_tokenizer_metadata(path: str) -> dict:
    """The tokenizer keys of a GGUF, fully parsed (G.read_header skips arrays)."""
    out: dict = {}
    with open(path, "rb", buffering=1 << 20) as f:
        r = G._Reader(f)
        if r.take(4) != b"GGUF":
            raise G.GGUFError("not a GGUF file")
        r.unpack("<I"), r.unpack("<Q")
        n_kv = r.unpack("<Q")
        for _ in range(n_kv):
            key = r.string()
            t = r.unpack("<I")
            if key not in KEYS:
                r.value(t, keep=False)
            elif t == G.ARRAY:
                et, n = r.unpack("<I"), r.unpack("<Q")
                out[key] = [r.value(et) for _ in range(n)]
            else:
                out[key] = r.value(t)
    missing = [k for k in KEYS if k not in out]
    if missing:
        raise G.GGUFError(f"{path} has no {missing}: pass shard 1 of the pack")
    return out


def build_files(meta: dict) -> dict[str, bytes]:
    tokens, merges, types = meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.merges"], meta["tokenizer.ggml.token_type"]
    if not (len(tokens) == len(types)):
        raise G.GGUFError(f"{len(tokens)} tokens but {len(types)} token types")
    vocab = {t: i for i, t in enumerate(tokens)}
    if len(vocab) != len(tokens):
        raise G.GGUFError("duplicate tokens in the GGUF vocabulary")
    return {
        "vocab.json": json.dumps(vocab, ensure_ascii=False).encode("utf-8"),     # default separators: what Strata's published pack has
        "merges.txt": ("\r\n".join(merges)).encode("utf-8"),                   # CRLF, no trailing newline: byte-identical to the published pack (Strata reads it in text mode)
        "token_type.json": json.dumps(types).encode("utf-8"),
        "chat_template.jinja": meta["tokenizer.chat_template"].encode("utf-8"),
    }


def pinned() -> dict[str, tuple[int, str]]:
    """size and sha-256 that Strata's setup.py pins for pack/tokenizer/* (read from the file: one source of truth)."""
    text = (REPO / "setup.py").read_text(encoding="utf-8")
    pins = {}
    for name, size, sha in re.findall(r'"pack/tokenizer/([\w.]+)": \("pack", (\d+), "([0-9a-f]{64})"\)', text):
        pins[name] = (int(size), sha)
    return pins


def verify(files: dict[str, bytes]) -> dict[str, str]:
    """vocab.json, merges.txt and token_type.json must equal Strata's pinned files byte for byte; the chat template must equal the one Strata's
    server ships (serve/chat_template.jinja; the pack's pinned template file is an older, shorter variant that the server does not use)."""
    pins, result = pinned(), {}
    for name, data in files.items():
        if name == "chat_template.jinja":
            ours = (REPO / "serve" / "chat_template.jinja").read_bytes()
            result[name] = "ok" if data == ours else "MISMATCH with serve/chat_template.jinja"
            continue
        if name not in pins:
            result[name] = "no pin"
            continue
        size, sha = pins[name]
        got = hashlib.sha256(data).hexdigest()
        result[name] = "ok" if (len(data) == size and got == sha) else f"MISMATCH size {len(data)} vs {size}, sha {got[:12]} vs {sha[:12]}"
    return result


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = [a for a in argv if not a.startswith("--")]
    if len(args) != 2:
        print(__doc__)
        return 2
    files = build_files(read_tokenizer_metadata(args[0]))
    out = Path(args[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        tmp = out / (name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, out / name)
    report = verify(files)
    print(json.dumps({"out": str(out), "files": {n: len(d) for n, d in files.items()}, "pinned_check": report}, indent=1))
    if "--verify" in argv and any(v != "ok" for k, v in report.items() if v != "no pin"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
