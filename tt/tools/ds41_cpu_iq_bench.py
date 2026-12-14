#!/usr/bin/env python3
"""Q-D D2 (path A's misses): how fast the host CPU computes DeepSeek-V4.1-Flash routed experts from their pack codes.

    ds41_cpu_iq_bench.py build --lab-out DIR          compile tt/tools/ds41_cpu/ds41_cpu_iq_bench.cpp against a lab build's ggml-cpu
                                                      (DIR = .../qwen38_flash_next_regen/_out, which holds cpuk/ from tools/build_cpu_kernels.sh)
    ds41_cpu_iq_bench.py run [--layers 0,10,17] [--experts 64] [--threads 1,4,7,14] [--tokens 1,4] [--out FILE.json]

`run` copies --experts random experts of each layer ([gate | up | down] in the pack's types) from the 2.00 set into one blob a layer
(under <data>/build/ds41_cpu_bench/), then times the C++ bench on it: ms an expert and GB/s of expert bytes at 1..14 threads and
1..4 tokens. The bench uses ggml-cpu's vec_dot of each type (Strata's format kernels are compiled for Qwen's shape). Layers 0 / 10 /
17 have IQ1_M / IQ2_XXS / IQ2_XS gate and up. CPU only, memory-bound: run behind cpu.sh with nothing else running.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_header as gh  # noqa: E402
import paths  # noqa: E402

ROOT = HERE.parents[1]
SRC = HERE / "ds41_cpu" / "ds41_cpu_iq_bench.cpp"
GGML_INC = ROOT / "third_party" / "strata-ggml" / "ggml" / "include"
PACK = paths.DATA / "packs" / "ista-dsv41-flash-1017-gsq-rco"
WORK = paths.DATA / "build" / "ds41_cpu_bench"
EXE = WORK / "ds41_cpu_iq_bench"


def cmd_build(ns) -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    cpuk = Path(ns.lab_out) / "cpuk" / "ggml" / "src"
    libs = [cpuk / "libggml-cpu.a", cpuk / "libggml-base.a"]
    for lib in libs:
        if not lib.exists():
            raise FileNotFoundError(lib)
    cmd = ["g++", "-std=c++17", "-O2", "-march=native", f"-I{GGML_INC}", str(SRC), "-o", str(EXE), *map(str, libs), "-lpthread", "-lm",
           "-ldl"]
    subprocess.run(cmd, check=True)
    print(json.dumps({"built": str(EXE)}))
    return 0


def tensors(pack: Path) -> dict:
    where = {}
    for p in sorted(pack.glob("*.gguf")):
        h = gh.read_header(str(p))
        for t in h["tensors"]:
            where[t["name"]] = (str(p), h, t)
    return where


def prep(where: dict, layer: int, n: int, seed: int) -> tuple[Path, dict]:
    rng = np.random.default_rng(seed + layer)
    experts = sorted(rng.choice(384, size=n, replace=False).tolist())
    parts = {}
    for role in ("gate", "up", "down"):
        path, h, t = where[f"blk.{layer}.ffn_{role}_exps.weight"]
        _name, blck, tsize = gh.TYPES[t["type"]]
        per_e = int(np.prod(t["ne"][:-1])) // blck * tsize
        parts[role] = (path, h["data_offset"] + t["offset"], per_e, t)
    out = WORK / f"blob-layer{layer}-{n}.bin"
    with open(out, "wb") as w:
        for e in experts:
            for role in ("gate", "up", "down"):
                path, base, per_e, _t = parts[role]
                with open(path, "rb") as f:
                    f.seek(base + e * per_e)
                    w.write(f.read(per_e))
    g, d = parts["gate"][3], parts["down"][3]
    meta = {"layer": layer, "experts": experts, "gu_type": g["type"], "gu_type_name": g["type_name"], "d_type": d["type"],
            "d_type_name": d["type_name"], "n_embd": int(g["ne"][0]), "n_ff": int(g["ne"][1])}
    return out, meta


def cmd_run(ns) -> int:
    if not EXE.exists():
        raise FileNotFoundError(f"{EXE}: run `build` first")
    WORK.mkdir(parents=True, exist_ok=True)
    where = tensors(Path(ns.pack))
    res = {"runs": []}
    for layer in [int(x) for x in ns.layers.split(",")]:
        blob, meta = prep(where, layer, ns.experts, ns.seed)
        out = subprocess.run([str(EXE), str(blob), str(meta["gu_type"]), str(meta["d_type"]), str(meta["n_embd"]), str(meta["n_ff"]),
                              str(ns.experts), ns.threads, ns.tokens, str(ns.rounds)], check=True, capture_output=True, text=True).stdout
        rows = [json.loads(x) for x in out.splitlines() if x.strip()]
        entry = meta | {"header": rows[0], "results": rows[1:]}
        res["runs"].append(entry)
        print(json.dumps({k: v for k, v in entry.items() if k != "experts"}), flush=True)
        blob.unlink()
    if ns.out:
        Path(ns.out).write_text(json.dumps(res, indent=1))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--lab-out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--pack", default=str(PACK))
    r.add_argument("--layers", default="0,10,17")
    r.add_argument("--experts", type=int, default=64)
    r.add_argument("--threads", default="1,4,7,14")
    r.add_argument("--tokens", default="1,4")
    r.add_argument("--rounds", type=int, default=3)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--out")
    ns = p.parse_args(argv)
    return {"build": cmd_build, "run": cmd_run}[ns.cmd](ns)


if __name__ == "__main__":
    sys.exit(main())
