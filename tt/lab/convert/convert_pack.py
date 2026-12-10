"""Q-L A1: a Strata GGUF pack -> tt-lab's `model-bfp4e-bfp8d-mtp.ttq` and its PLE table, through tt-lab's own converter. CPU only.

    convert_pack.py --pack-dir DIR --lab-convert BIN [--checkpoint DIR] [--tier Q2_0] [--out DIR] [--groups g1,g2] [--skip-ple]

1. Every text tensor in the checkpoint's names, shapes and dtypes (all BF16 but three I64 PLE constants; checkpoint index):
   - the 1,163 the pack holds: `tt/quant/pack_source.py` `build`, which is the pack's own values dequantized with Strata's ggml code,
     mapped and checked against the checkpoint (`tt/tools/verify_pack_map.py`). They are then rounded to nearest-even BF16, which is
     the value our stack serves (`pack_source.install` serves BF16);
   - the MTP head (31) and layer 1's three PLE constants from the BF16 checkpoint as they are (ADR-013, as pack_source does);
   - vision is left out (text only); the 128 PLE shards are not made (step 3).
2. One safetensors shard a group (`global`, `layer-NN`, `mtp`; a layer is about 5.3 GB), then tt-lab's own `convert-shard` (`lab_convert`,
   built from the vendored requant.cpp by `build_lab_convert.sh`), then the shard is deleted. Finished groups are listed in
   `convert-state.json`, and a rerun skips them (the CPU guard stops a long run when a timed device tool starts). Then `finalize-ttq`.
   tt-lab's finalizer also finalizes `vision-bfp8.ttq` (`requant.cpp:700-708`), so an empty placeholder is made for it and removed
   afterwards: tt-lab loads vision only when that file exists (`qwen38_engine.h:79-85`).
3. The PLE table: the pack's IQ4_NL `per_layer_token_embd` bytes copied as they are into `ple-table.bin` (90 B a row in the row order
   tt-lab indexes, part x 2,500,012 + row), and `ple-table.format` = `iq4_nl`, which tt-lab's patched lookup reads.
4. The checkpoint's `tokenizer.json` (tt-lab reads it from the model directory) and its `LICENSE` (the Qwen notice that stays with derived
   weights) are copied beside them.
5. Checks and records:
   - `check-records.json`: the model .ttq's directory against what `convert-shard` writes for these names (`ttq_io.plan_record`);
   - `convert.json`: the pack identity, the checkpoint revision (used for MTP, the PLE constants and the two files), the tree's commit
     and the md5 of tt/lab's source changes since its import (the PLE patch), the converter binary's hash, the timings;
   - `SHA256SUMS`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TT = HERE.parents[1]
sys.path.insert(0, str(TT / "quant"))
sys.path.insert(0, str(TT / "tools"))
sys.path.insert(0, str(HERE))
import pack_source as PS  # noqa: E402
import paths  # noqa: E402
import st_io  # noqa: E402
import ttq_io  # noqa: E402

LAYER = re.compile(r"^model\.language_model\.layers\.(\d+)\.")
PLE_CONSTANTS = tuple(f"model.language_model.layers.{PS.PLE_LAYER}.ple.ple_embedding.{n}"
                      for n in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"))
PLE_FORMAT_FILE, PLE_TABLE_FILE = "ple-table.format", "ple-table.bin"
STATE = "convert-state.json"
CHECKPOINT_FILES = ("tokenizer.json", "LICENSE")   # tt-lab reads tokenizer.json from the model directory (qwen38_engine.h:75); the Qwen
                                                   # licence notice stays with derived weights (CLAUDE.md, model facts)
TT_LAB_IMPORT = "f1a37679"                         # the commit that vendored tt-lab 719936ff (tt/lab/VENDOR.md)
TT_LAB_SRC = "tt/lab/extra_code/qwen38_flash_next_regen/src"


def tree_identity() -> dict:
    """The tree the converter runs from: its commit, whether tt/lab is changed past it, and the md5 of tt/lab's source changes since the
    import commit (the PLE patch)."""
    repo = TT.parent

    def git(*args):
        r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
        return r.stdout if r.returncode == 0 else None
    head = git("rev-parse", "HEAD")
    diff = git("diff", TT_LAB_IMPORT, "--", TT_LAB_SRC)
    dirty = git("status", "--porcelain", "--", "tt/lab")
    return {"commit": head.decode().strip() if head else None, "tt_lab_import": TT_LAB_IMPORT,
            "tt_lab_src_diff_md5": hashlib.md5(diff).hexdigest() if diff is not None else None,
            "tt_lab_dirty": bool(dirty.strip()) if dirty is not None else None}


class Checkpoint:
    """The BF16 checkpoint's tensor table: name -> (shard path, dtype, shape, byte span in the file)."""

    def __init__(self, directory):
        self.dir = Path(directory)
        index = json.loads((self.dir / "model.safetensors.index.json").read_text())["weight_map"]
        self.info = {}
        for shard in sorted(set(index.values())):
            header, data = st_io.read_header(self.dir / shard)
            for name, v in header.items():
                a, b = v["data_offsets"]
                self.info[name] = (self.dir / shard, v["dtype"], tuple(v["shape"]), data + a, b - a)
        missing = set(index) - set(self.info)
        if missing:
            raise ValueError(f"{len(missing)} indexed tensors missing from their shards, e.g. {sorted(missing)[:3]}")

    def names(self):
        return self.info.keys()

    def copy_into(self, writer: st_io.ShardWriter, name: str, chunk: int = 64 << 20) -> None:
        path, _dt, _sh, off, n = self.info[name]
        with open(path, "rb") as f:
            f.seek(off)
            left = n
            while left:
                data = f.read(min(chunk, left))
                if not data:
                    raise ValueError(f"short read of {name}")
                writer.write(name, data)
                left -= len(data)


def text_names(ckpt: Checkpoint) -> list[str]:
    """The names the model .ttq gets: the pack's, the MTP head's and the three PLE constants; never vision or the PLE shards."""
    names = sorted(n for n in ckpt.names() if n in PS.MAP or n.startswith("mtp.") or n in PLE_CONSTANTS)
    unknown = sorted(n for n in ckpt.names() if n not in names and not PS.PLE_PART.match(n) and not n.startswith("model.visual."))
    if unknown:
        raise ValueError(f"checkpoint tensors with no source: {unknown[:5]} ({len(unknown)})")
    return names


def groups(names: list[str]) -> dict[str, list[str]]:
    """`global` (outside the layers), `layer-NN` and `mtp`, each sorted."""
    out: dict[str, list[str]] = {}
    for n in names:
        m = LAYER.match(n)
        g = "mtp" if n.startswith("mtp.") else f"layer-{int(m.group(1)):02d}" if m else "global"
        out.setdefault(g, []).append(n)
    return {g: sorted(v) for g, v in sorted(out.items())}


def source(name: str) -> str:
    return "pack" if name in PS.MAP else "checkpoint"


def is_routed(name: str) -> bool:
    """A tensor whose outer dimension is the layer's routed-expert count E (the experts and the router)."""
    return bool(PS.EXPERTS.match(name)) or name.endswith(".mlp.gate.weight")


def effective_shape(name: str, pack, ckpt: Checkpoint) -> tuple[int, ...]:
    """The shape the converted tensor has (Q-L B1b). The checkpoint's, except that a pack-sourced expert or router tensor takes its
    outer dimension E from the pack (an expert-pruned Coder pack has E = 256 of the checkpoint's 512); MTP stays the checkpoint's."""
    shape = tuple(ckpt.info[name][2])
    if pack is None or source(name) != "pack" or not is_routed(name):
        return shape
    first = PS.MAP[name].parts[0]
    e = int(pack.entries[first].shape[0])
    if e not in ttq_io.VALID_EXPERTS or e > shape[0]:
        raise ValueError(f"{name}: the pack's {first} has {e} experts (need a multiple of 64 in 64..{shape[0]})")
    return (e, *shape[1:])


def pack_top_k(pack) -> int | None:
    """The routed top-k a pack names (a GGUF `<arch>.expert_used_count` key), or None."""
    if pack is None:
        return None
    seen = set()
    for e in pack.entries.values():
        for k, v in e.header.get("kv", {}).items():
            if k.endswith(".expert_used_count"):
                seen.add(int(v))
    if len(seen) > 1:
        raise ValueError(f"the pack's shards name different expert_used_count values {sorted(seen)}")
    return seen.pop() if seen else None


def write_group(path: Path, names: list[str], pack, ckpt: Checkpoint, expert_chunk: int = 32, log=print) -> dict:
    """One safetensors shard of `names`; returns per-source counts and bytes."""
    specs = []
    for n in names:
        _p, dtype, _shape, _o, _b = ckpt.info[n]
        shape = effective_shape(n, pack, ckpt)
        if source(n) == "pack" and dtype != "BF16":
            raise ValueError(f"{n}: the checkpoint holds {dtype}; the pack's values go in as BF16 only")
        specs.append((n, dtype, shape))
    w = st_io.ShardWriter(path, specs)
    stats = {"pack": 0, "checkpoint": 0, "bytes": 0}
    try:
        for n, dtype, shape in specs:
            if source(n) == "checkpoint":
                ckpt.copy_into(w, n)
            elif PS.EXPERTS.match(n):
                for a in range(0, shape[0], expert_chunk):
                    b = min(shape[0], a + expert_chunk)
                    x = PS.build(pack, n, (a, b))
                    if x.shape != (b - a, *shape[1:]):
                        raise ValueError(f"{n}[{a}:{b}]: pack value {x.shape}, checkpoint {(b - a, *shape[1:])}")
                    w.write(n, st_io.bf16_bits(x))
            else:
                x = PS.build(pack, n)
                if x.shape != tuple(shape):
                    raise ValueError(f"{n}: pack value {x.shape}, checkpoint {shape}")
                w.write(n, st_io.bf16_bits(x))
            stats[source(n)] += 1
            stats["bytes"] += w.sizes[n]
    finally:
        w.close()
    return stats


def plan(names: list[str], ckpt: Checkpoint, pack=None) -> dict:
    return {n: ttq_io.plan_record(n, ckpt.info[n][1], effective_shape(n, pack, ckpt)) for n in names}


def copy_range(fi, fo, start: int, nbytes: int, chunk: int = 64 << 20) -> None:
    """Bytes [start, start + nbytes) of `fi` to `fo` from its start: in the kernel (copy_file_range, else sendfile) where Python has it,
    else by reads and writes."""
    done = 0
    while done < nbytes:
        count = min(chunk, nbytes - done)
        if hasattr(os, "copy_file_range"):
            n = os.copy_file_range(fi.fileno(), fo.fileno(), count, start + done, done)
        elif hasattr(os, "sendfile"):
            n = os.sendfile(fo.fileno(), fi.fileno(), start + done, count)
        else:
            fi.seek(start + done)
            data = fi.read(count)
            fo.write(data)
            n = len(data)
        if n <= 0:
            raise OSError(f"copy stopped at {done} of {nbytes} bytes")
        done += n
    fo.flush()
    if os.fstat(fo.fileno()).st_size != nbytes:
        raise OSError(f"copied {os.fstat(fo.fileno()).st_size} of {nbytes} bytes")


def copy_ple(pack, out: Path, log=print) -> dict:
    """The pack's n-gram table bytes as they are -> ple-table.bin, and the format note the patched tt-lab lookup reads."""
    e = pack.entries[PS.PLE_TABLE]
    if e.tensor["type_name"] != "IQ4_NL" or tuple(e.shape) != (PS.PLE_PARTS * PS.PLE_PART_ROWS, PS.PLE_DIM):
        raise ValueError(f"unexpected n-gram table {e.tensor['type_name']} {e.shape}")
    nbytes = PS.PLE_PARTS * PS.PLE_PART_ROWS * 90
    start = e.header["data_offset"] + e.tensor["offset"]
    dst = out / PLE_TABLE_FILE
    t0 = time.monotonic()
    with open(e.path, "rb") as fi, open(dst, "wb") as fo:
        copy_range(fi, fo, start, nbytes)
    (out / PLE_FORMAT_FILE).write_text("iq4_nl\n")
    log(f"ple: {nbytes / 1e9:.1f} GB copied in {time.monotonic() - t0:.0f} s")
    return {"bytes": nbytes, "source": Path(e.path).name, "offset": start, "rows": PS.PLE_PARTS * PS.PLE_PART_ROWS}


def finalize(lab: str, out: Path, top_k: int | None = None) -> None:
    """tt-lab's finalizer, with an empty vision placeholder it needs (removed again), then the model's record list (now in the header).
    `top_k` (1..10) goes into the header (Q-L B1b); None leaves it unset, which readers take as 10."""
    vis, visdir = out / ttq_io.VISION_FILE, out / ttq_io.VISION_DIR_FILE
    made = not visdir.exists()
    if made:
        visdir.write_bytes(b"")
        vis.write_bytes(b"")
    subprocess.run([lab, "finalize-ttq", str(out), *([] if top_k is None else [str(top_k)])], check=True)
    if made:
        vis.unlink()
        visdir.unlink()
    (out / ttq_io.MODEL_DIR_FILE).unlink()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(64 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clear_scratch(scratch: Path, group_names, remove_dir: bool) -> None:
    """After every group is converted: delete the group shards a stopped run left, and the scratch dir itself when it is the default
    OUT/scratch and nothing else is in it."""
    for g in group_names:
        (scratch / f"{g}.safetensors").unlink(missing_ok=True)
    if remove_dir and scratch.is_dir() and not any(scratch.iterdir()):
        scratch.rmdir()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--tier", default="Q2_0")
    ap.add_argument("--checkpoint", default=str(paths.CHECKPOINT), help="the BF16 checkpoint directory (model.safetensors.index.json)")
    ap.add_argument("--lab-convert", required=True, help="the binary build_lab_convert.sh made")
    ap.add_argument("--out", default=None, help="default: <STRATA_DATA>/lab-weights/<tier>-<pack identity>")
    ap.add_argument("--scratch", default=None, help="where shards are written (default: OUT/scratch)")
    ap.add_argument("--groups", default=None, help="only these groups (a test run: no finalize, no PLE, no sums)")
    ap.add_argument("--skip-ple", action="store_true")
    ap.add_argument("--expert-chunk", type=int, default=32)
    ap.add_argument("--top-k", type=int, default=None,
                    help="routed top-k written into the .ttq header (1..10); default: the pack's expert_used_count, else unset (10)")
    ns = ap.parse_args(argv)
    if ns.top_k is not None and ns.top_k not in ttq_io.VALID_TOP_K:
        raise SystemExit(f"--top-k {ns.top_k} is not in 1..10")

    def log(msg):
        print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)

    pack = PS.Pack.from_dir(ns.pack_dir, ns.tier)
    ckpt = Checkpoint(ns.checkpoint)
    top_k = ns.top_k if ns.top_k is not None else pack_top_k(pack)
    if top_k is not None and top_k not in ttq_io.VALID_TOP_K:
        raise SystemExit(f"the pack's expert_used_count {top_k} is not in 1..10")
    ident = pack.identity()
    out = Path(ns.out) if ns.out else paths.data() / "lab-weights" / f"{ns.tier.lower()}-{ident}"
    out.mkdir(parents=True, exist_ok=True)
    scratch = Path(ns.scratch) if ns.scratch else out / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    names = text_names(ckpt)
    groups_all = groups(names)
    chosen = list(groups_all) if ns.groups is None else [g.strip() for g in ns.groups.split(",") if g.strip()]
    for g in chosen:
        if g not in groups_all:
            raise SystemExit(f"no group {g!r} (have {list(groups_all)[:4]} ...)")
    state_path = out / STATE
    state = json.loads(state_path.read_text()) if state_path.exists() else {"pack": ident, "tier": ns.tier, "done": {}}
    if state["pack"] != ident or state["tier"] != ns.tier:
        raise SystemExit(f"{out} holds a conversion of another pack ({state['pack']} {state['tier']}): use another --out")
    log(f"pack {ident} ({ns.tier}), {len(names)} tensors in {len(groups_all)} groups -> {out}")
    for g in chosen:
        if g in state["done"]:
            continue
        shard = scratch / f"{g}.safetensors"
        t0 = time.monotonic()
        stats = write_group(shard, groups_all[g], pack, ckpt, ns.expert_chunk, log)
        t1 = time.monotonic()
        subprocess.run([ns.lab_convert, "convert-shard", str(shard), str(out)], check=True)
        t2 = time.monotonic()
        shard.unlink()
        state["done"][g] = {**stats, "build_s": round(t1 - t0, 1), "convert_s": round(t2 - t1, 1)}
        state_path.write_text(json.dumps(state, indent=1) + "\n")
        log(f"{g}: {stats['pack']} pack + {stats['checkpoint']} checkpoint tensors, {stats['bytes'] / 1e9:.2f} GB, "
            f"built {t1 - t0:.0f} s, converted {t2 - t1:.0f} s")
    if ns.groups is not None:
        return 0
    clear_scratch(scratch, groups_all, remove_dir=ns.scratch is None)
    if not state.get("finalized"):                       # (a rerun after the finalizer skips it: the record list is gone by then)
        finalize(ns.lab_convert, out, top_k)
        state["finalized"] = True
        state_path.write_text(json.dumps(state, indent=1) + "\n")
    head, recs = ttq_io.read(out / ttq_io.MODEL_FILE)
    the_plan = plan(names, ckpt, pack)
    problems = ttq_io.check_records(head, recs, the_plan, (out / ttq_io.MODEL_FILE).stat().st_size,
                                    expected_top_k=top_k if top_k is not None else ttq_io.QWEN38["top_k"])
    (out / "check-records.json").write_text(json.dumps({"pass": not problems, "records": len(recs), "problems": problems}, indent=1) + "\n")
    log(f"records: {len(recs)}, problems: {len(problems)}")
    ple = None if ns.skip_ple else copy_ple(pack, out, log)
    for f in CHECKPOINT_FILES:
        shutil.copyfile(ckpt.dir / f, out / f)
    meta = {"tool": "tt/lab/convert/convert_pack.py", "pack": ident, "tier": ns.tier, "pack_files": [Path(f).name for f in pack.files],
            "checkpoint": {"dir": str(ckpt.dir), "revision": ckpt.dir.name, "used_for": ["mtp.*", *PLE_CONSTANTS, *CHECKPOINT_FILES]},
            "tree": tree_identity(), "tensors": len(names), "groups": state["done"], "ple": ple, "vision": "left out (text only)",
            "experts": ttq_io.plan_experts(the_plan), "top_k": head["top_k"],
            "lab_convert": {"path": ns.lab_convert, "sha256": sha256(Path(ns.lab_convert))}}
    (out / "convert.json").write_text(json.dumps(meta, indent=1) + "\n")
    files = [ttq_io.MODEL_FILE, "convert.json", "check-records.json", *CHECKPOINT_FILES] + \
        ([] if ns.skip_ple else [PLE_TABLE_FILE, PLE_FORMAT_FILE])
    (out / "SHA256SUMS").write_text("".join(f"{sha256(out / f)}  {f}\n" for f in files))
    log("done" if not problems else f"done with {len(problems)} record problems (check-records.json)")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
