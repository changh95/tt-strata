#!/usr/bin/env python3
"""Q-D D2-d: what the Engram gather costs on this host. Per token DeepSeek-V4.1-Flash reads 2 layers x 24 hashed rows of its Engram
table (IQ4_NL, 256 values = 144 B a row; ds_ref.py "Engram"), at random places in a 110.6 GB file. 48 threads = one request per row of a token in flight (the SSD queue depth).

    ds41_engram_bench.py [--engram FILE] [--tokens 2000] [--threads 1,4,8,16,48] [--modes direct,buffered] [--out FILE.json]

Each mode reads --tokens tokens' worth of rows (48 a token, uniform over both layers' rows, as the hash spreads them), with the rows of
one token split over the threads (a token waits for its slowest thread), and reports rows/s and microseconds a token:
- direct: O_DIRECT pread of the 4 KiB page(s) that hold the row (the SSD's random-read cost, no page cache);
- buffered: plain pread through the page cache, first pass (whatever the cache holds now; run after a cold start for the cold number)
  and a second pass over the same rows (warm: the resident-in-RAM option, which needs the 110.6 GB in the page cache).
Reads only; the file is opened read-only. CPU only: run behind strata-data/handoff/2026-12-10/cpu.sh, not next to a ds_ref job
(it would compete for the page cache).
"""
from __future__ import annotations

import argparse
import json
import mmap
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_header as gh  # noqa: E402
import paths  # noqa: E402

ENGRAM = paths.DATA / "packs" / "ista-dsv41-flash-1017-gsq-rco" / "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
ROWS_PER_TOKEN = 48
PAGE = 4096


def tables(path: Path) -> list[tuple[int, int, int]]:
    """(file offset of row 0, row bytes, rows) of every engram_embd tensor."""
    h = gh.read_header(str(path))
    out = []
    for t in h["tensors"]:
        if t["name"].endswith("engram_embd.weight"):
            _n, blck, tsize = gh.TYPES[t["type"]]
            row_bytes = t["ne"][0] // blck * tsize
            out.append((h["data_offset"] + t["offset"], row_bytes, int(t["ne"][1])))
    if not out:
        raise ValueError(f"{path}: no engram_embd tensors")
    return out


def row_offsets(tabs, n_rows: int, rng) -> np.ndarray:
    sizes = np.array([r for _o, _b, r in tabs], dtype=np.int64)
    which = rng.choice(len(tabs), size=n_rows, p=sizes / sizes.sum())
    rows = (rng.random(n_rows) * sizes[which]).astype(np.int64)
    base = np.array([o for o, _b, _r in tabs], dtype=np.int64)[which]
    rb = np.array([b for _o, b, _r in tabs], dtype=np.int64)[which]
    return base + rows * rb


def run(path: Path, offs: np.ndarray, row_bytes: int, threads: int, direct: bool) -> dict:
    flags = os.O_RDONLY | (os.O_DIRECT if direct else 0)
    fd = os.open(str(path), flags)
    tokens = len(offs) // ROWS_PER_TOKEN
    per_token = []
    bufs = [mmap.mmap(-1, 2 * PAGE) for _ in range(threads)]                      # page aligned (O_DIRECT)
    barrier = threading.Barrier(threads + 1)
    slot = {"tok": 0, "stop": False}

    def worker(k: int):
        buf = memoryview(bufs[k])
        while True:
            barrier.wait()
            if slot["stop"]:
                return
            base = slot["tok"] * ROWS_PER_TOKEN
            for i in range(base + k, base + ROWS_PER_TOKEN, threads):
                o = int(offs[i])
                if direct:
                    a = o & ~(PAGE - 1)
                    n = PAGE if (o + row_bytes) <= a + PAGE else 2 * PAGE
                    os.preadv(fd, [buf[:n]], a)
                else:
                    os.pread(fd, row_bytes, o)
            barrier.wait()

    ts = [threading.Thread(target=worker, args=(k,), daemon=True) for k in range(threads)]
    for t in ts:
        t.start()
    t_all = time.perf_counter()
    for tok in range(tokens):
        slot["tok"] = tok
        t0 = time.perf_counter()
        barrier.wait()
        barrier.wait()
        per_token.append(time.perf_counter() - t0)
    total = time.perf_counter() - t_all
    slot["stop"] = True
    barrier.wait()
    for t in ts:
        t.join()
    os.close(fd)
    pt = np.array(per_token) * 1e6
    return {"threads": threads, "direct": direct, "tokens": tokens, "rows_per_s": round(tokens * ROWS_PER_TOKEN / total),
            "us_per_token_mean": round(float(pt.mean()), 1), "us_per_token_p50": round(float(np.percentile(pt, 50)), 1),
            "us_per_token_p99": round(float(np.percentile(pt, 99)), 1)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--engram", default=str(ENGRAM))
    p.add_argument("--tokens", type=int, default=2000)
    p.add_argument("--threads", default="1,4,8,16,48")
    p.add_argument("--modes", default="direct,buffered")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out")
    ns = p.parse_args(argv)
    path = Path(ns.engram)
    tabs = tables(path)
    row_bytes = tabs[0][1]
    if any(b != row_bytes for _o, b, _r in tabs):
        raise ValueError("engram tables with different row sizes")
    res = {"file": path.name, "file_bytes": path.stat().st_size, "tables": [{"rows": r, "row_bytes": b} for _o, b, r in tabs],
           "rows_per_token": ROWS_PER_TOKEN, "runs": []}
    rng = np.random.default_rng(ns.seed)
    for mode in ns.modes.split(","):
        for th in [int(x) for x in ns.threads.split(",")]:
            offs = row_offsets(tabs, ns.tokens * ROWS_PER_TOKEN, rng)           # fresh rows each run: nothing cached by an earlier run
            if mode == "direct":
                r = run(path, offs, row_bytes, th, True)
                res["runs"].append(r)
            else:
                first = run(path, offs, row_bytes, th, False) | {"pass": "first"}
                second = run(path, offs, row_bytes, th, False) | {"pass": "second (same rows: warm)"}
                res["runs"] += [first, second]
            for r in res["runs"][-2 if mode == "buffered" else -1:]:
                print(json.dumps(r), flush=True)
    if ns.out:
        Path(ns.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
