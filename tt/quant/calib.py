#!/usr/bin/env python3
"""The calibration set of the expert quantizer (ADR-016 decision 4, `data/quant_calib/v1/`): ours, local, reproducible, and disjoint from the text the gate scores.

    calib.py build --checkpoint DIR --out data/quant_calib/v1 [--seed N]       needs the demo's interpreter (its tokenizer); CPU only

Recipe v1, token windows of 2,048 (the chat items keep their own length), a fixed seed, files chosen by the seed from fixed lists:
  prose         6 windows of the public-domain Moby Dick text of the demo's reference corpus (`long-moby-dick-32704`), plus its two 1,024-token book items
  docs          8 windows of English documentation: the upstream Strata `docs/*.md` (not `docs/tt`, `docs/adr`, `docs/recon`, `docs/incidents`)
  code          8 windows: Python (`serve/`), C++ (`src/`), JavaScript and TypeScript (`apps/`)   (never `tt/`: the gate's code segment is a file of ours)
  multilingual  6 windows, one per translated README (es, fr, ja, pl, pt-BR, zh-CN; not de: the gate's multilingual segment is German README text)
  chat          the tool-call items of the demo's reference corpus (`served-tools-*`, `served-tool-result`, `served-hermes`), each as its own segment. The `acceptance-*` and `served-*` prompts of the
                13 greedy records are left out: they are the prompts of the start-up replay (gate G5), which must stay independent of the calibration
A window that shares any 32-gram of token ids with the gate's text (`data/quant_quality/v1/set.ids.json`) or with the GSM8K-50 prompts (`strata-data/ref/gsm8k50.items.jsonl`, if present) is dropped before the
choice, and the count of dropped windows is in `recipe.json`. Output: `set.ids.json` (same layout as the gate's file: `segments` of `name` and `ids`), `recipe.json` (sources with sha256, seed, counts, digest).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

SEG = 2048
NGRAM = 32                                                                       # a copied passage, not the model-name URL and the badges every README translation shares (8 tokens drop them all)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tt" / "tools"))
import paths  # noqa: E402
CORPUS = paths.DEMO_DIR / "tools" / "reference" / "corpus-q38-ref-v1.jsonl"
DEMO = str(paths.TT_METAL)
PLAN = {"prose": 6, "docs": 8, "code": 8, "multilingual": 6}
LANGS = ("es", "fr", "ja", "pl", "pt-BR", "zh-CN")
DOC_SKIP = ("tt", "adr", "recon", "incidents", "data", "benchmarks")


def windows(ids: list[int], size: int = SEG) -> list[list[int]]:
    """Consecutive non-overlapping full windows of `ids`."""
    return [ids[i:i + size] for i in range(0, len(ids) - size + 1, size)]


def ngram_set(sequences, n: int = NGRAM) -> set:
    grams = set()
    for ids in sequences:
        for i in range(len(ids) - n + 1):
            grams.add(tuple(ids[i:i + n]))
    return grams


def overlaps(ids: list[int], grams: set, n: int = NGRAM) -> bool:
    return any(tuple(ids[i:i + n]) in grams for i in range(len(ids) - n + 1))


def choose(candidates: list, count: int, grams: set, rng: random.Random, n: int = NGRAM) -> tuple[list, int]:
    """Shuffle with `rng`, drop windows that share an n-gram with the gate's text (`grams` must have been built with the same `n`), take `count`. Returns (chosen, number dropped for overlap among those looked at)."""
    order = list(range(len(candidates)))
    rng.shuffle(order)
    chosen, dropped = [], 0
    for i in order:
        if len(chosen) == count:
            break
        if overlaps(candidates[i][1], grams, n):
            dropped += 1
            continue
        chosen.append(candidates[i])
    return chosen, dropped


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(segments) -> str:
    h = hashlib.sha256()
    for name, ids in segments:
        h.update(name.encode() + b"\0" + json.dumps(ids).encode() + b"\0")
    return h.hexdigest()


def gather_files(category: str) -> list[Path]:
    if category == "docs":
        return sorted(p for p in (ROOT / "docs").glob("*.md"))
    if category == "multilingual":
        return [ROOT / f"README.{lang}.md" for lang in LANGS]
    if category == "code":
        return (sorted((ROOT / "serve").glob("*.py")) + sorted((ROOT / "src").rglob("*.cpp")) + sorted((ROOT / "apps").rglob("*.js")) + sorted((ROOT / "apps").rglob("*.ts"))
                + sorted((ROOT / "apps").rglob("*.tsx")))
    raise ValueError(category)


def build(tokenize, out_dir: Path, seed: int, log=print) -> dict:
    rng = random.Random(seed)
    gate = json.loads((ROOT / "data/quant_quality/v1/set.ids.json").read_text())
    eval_seqs = [s["ids"] for s in gate["segments"]]
    extra = paths.DATA / "ref" / "gsm8k50.items.jsonl"
    if extra.exists():
        eval_seqs += [json.loads(line)["ids"] for line in extra.read_text().splitlines() if line.strip()]
    grams = ngram_set(eval_seqs)
    segments, sources, dropped = [], [], {}

    corpus = {r["item_id"]: r["token_ids"] for r in map(json.loads, CORPUS.read_text().splitlines()) if r}
    moby = windows(corpus["long-moby-dick-32704"])
    got, dropped["prose"] = choose([(f"moby-{i}", w) for i, w in enumerate(moby)], PLAN["prose"], grams, rng)
    segments += [(f"prose-{n}", w) for n, w in got]
    for book in ("book-tale-of-two-cities", "book-moby-dick"):
        segments.append((f"prose-{book}", corpus[book]))
    sources.append({"category": "prose", "source": "demo corpus long-moby-dick-32704, book-*", "sha256": sha256_file(CORPUS)})

    for category in ("docs", "code", "multilingual"):
        files = gather_files(category)
        if category != "multilingual":
            files = rng.sample(files, min(len(files), 40))
            files.sort()
        per_file = []
        for f in files:
            ids = tokenize(f.read_text(errors="replace"))
            sources.append({"category": category, "source": str(f.relative_to(ROOT)), "sha256": sha256_file(f), "tokens": len(ids)})
            per_file.append((f.name, ids))
        if category == "multilingual":
            cands = []
            for name, ids in per_file:
                w = windows(ids)
                cands.append([(f"{name}-{i}", x) for i, x in enumerate(w)])
            picked, d = [], 0
            for group in cands:                                                      # one window per language
                got, dd = choose(group, 1, grams, rng)
                picked += got
                d += dd
            got, dropped[category] = picked, d
        else:
            allw = [(f"{name}-{i}", w) for name, ids in per_file for i, w in enumerate(windows(ids))]
            got, dropped[category] = choose(allw, PLAN[category], grams, rng)
        if len(got) < PLAN[category]:
            log(f"warning: only {len(got)} of {PLAN[category]} {category} windows available")
        segments += [(f"{category}-{n}", w) for n, w in got]

    chat = [(f"chat-{k}", ids) for k, ids in corpus.items() if k.startswith(("served-tool", "served-hermes"))]
    kept = [(n, ids) for n, ids in chat if not overlaps(ids, grams)]
    dropped["chat"] = len(chat) - len(kept)
    segments += kept
    names = [n for n, _ in segments]
    assert len(set(names)) == len(names), "segment names must be unique"
    recipe = {"version": 1, "seed": seed, "seg_tokens": SEG, "ngram": NGRAM, "plan": PLAN, "segments": len(segments), "tokens": sum(len(i) for _, i in segments), "dropped_for_overlap": dropped,
              "sources": sources, "sha256": digest(segments)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "set.ids.json").write_text(json.dumps({"version": 1, "seg_tokens": SEG, "segments": [{"name": n, "ids": ids} for n, ids in segments]}))
    (out_dir / "recipe.json").write_text(json.dumps(recipe, indent=1))
    return recipe


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--checkpoint", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, default=20261111)
    ns = p.parse_args(argv)
    sys.path.insert(0, DEMO)
    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate
    tok = Qwen38OfficialChatTemplate(ns.checkpoint).tokenizer
    recipe = build(lambda text: tok(text, add_special_tokens=False).input_ids, Path(ns.out), ns.seed)
    print(json.dumps({k: v for k, v in recipe.items() if k != "sources"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
