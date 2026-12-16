#!/usr/bin/env python3
"""Q-D D4a-3: the Strata server's tokenizer directory for DeepSeek-V4.1-Flash from the 2.00 pack, written by Strata's own writer.

    python3 -I tt/serve/make_ds41_tokenizer_dir.py --pack <data>/packs/ista-dsv41-flash-1017-gsq-rco --out <data>/tokenizer-ds41

Reads the metadata of the pack's first shard (the one whose general.architecture is deepseek41) with upstream's GGUF reader and
hands it to upstream's `tools/dsv41/pack_gguf.py:write_tokenizer` (imported, not changed): vocab.json, merges.txt, token_type.json,
tokenizer.json (`{"pre": "deepseek3", "special_ids": {bos, eos, pad}}`, which makes the server tokenize the DeepSeek way and stop at
EOS) and the GGUF's chat template. Standard library only; run with -I (the pack is downloaded data).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
PACK_GGUF = REPO / "tools" / "dsv41" / "pack_gguf.py"


def upstream():
    """Upstream's pack_gguf module, loaded from its file (tools/dsv41 is not a package)."""
    spec = importlib.util.spec_from_file_location("strata_pack_gguf", PACK_GGUF)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def model_metadata(pg, pack: pathlib.Path) -> dict:
    shards = sorted(pack.glob("*.gguf"))
    for path in shards:
        if "engram" in path.name.lower():
            continue
        kv = pg.Gguf(path).kv
        if kv.get("general.architecture") == "deepseek41":
            return kv
    raise SystemExit(f"{pack}: no GGUF shard with general.architecture deepseek41")


def build(pack: pathlib.Path, out: pathlib.Path) -> dict:
    pg = upstream()
    kv = model_metadata(pg, pack)
    template = kv.get("tokenizer.chat_template")
    if not template:
        raise SystemExit(f"{pack}: the GGUF has no tokenizer.chat_template")
    pg.write_tokenizer(out, kv, template)
    return json.loads((out / "tokenizer.json").read_text())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", required=True, help="the 2.00 pack's directory (its GGUF shards)")
    ap.add_argument("--out", required=True, help="the tokenizer directory to write")
    ns = ap.parse_args(argv)
    tok = build(pathlib.Path(ns.pack), pathlib.Path(ns.out))
    print(f"wrote {ns.out}: pre {tok['pre']}, special ids {tok['special_ids']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
