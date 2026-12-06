"""Q-L A1 check: tt-lab's patched IQ4_NL row decode against the n-gram rows our stack serves, on random rows of the real pack. CPU only.

    check_ple_rows.py --pack-dir DIR --lab-convert BIN [--tier Q2_0] [--rows 10000] [--seed 0] --out REPORT.json

Our stack's rows are `tt/quant/pack_source.py`'s: the pack's IQ4_NL bytes through Strata's ggml dequant, then nearest-even BF16
(`_PackRows.read_rows_proven`). tt-lab's come from `lab_convert ple-decode ... iq4_nl` (the patched requant.cpp). Pass: every value equal.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "quant"))
sys.path.insert(0, str(HERE.parents[1] / "tools"))
sys.path.insert(0, str(HERE))
import dequant  # noqa: E402
import pack_source as PS  # noqa: E402
import st_io  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--tier", default="Q2_0")
    ap.add_argument("--lab-convert", required=True)
    ap.add_argument("--rows", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ns = ap.parse_args(argv)
    pack = PS.Pack.from_dir(ns.pack_dir, ns.tier)
    e = pack.entries[PS.PLE_TABLE]
    base = e.header["data_offset"] + e.tensor["offset"]
    total = PS.PLE_PARTS * PS.PLE_PART_ROWS
    idx = np.random.default_rng(ns.seed).choice(total, size=ns.rows, replace=False)
    fd = os.open(e.path, os.O_RDONLY)
    try:
        raw = b"".join(os.pread(fd, 90, base + int(r) * 90) for r in idx)
    finally:
        os.close(fd)
    ours = st_io.bf16_bits(dequant.dequantize("IQ4_NL", raw, ns.rows * PS.PLE_DIM)).reshape(ns.rows, PS.PLE_DIM)
    with tempfile.TemporaryDirectory() as t:
        src, dst = Path(t) / "rows.bin", Path(t) / "rows.bf16"
        src.write_bytes(raw)
        subprocess.run([ns.lab_convert, "ple-decode", str(src), str(dst), "iq4_nl"], check=True)
        lab = np.fromfile(dst, dtype=np.uint16).reshape(ns.rows, PS.PLE_DIM)
    differ = int((lab != ours).sum())
    rep = {"pack": pack.identity(), "tier": ns.tier, "rows": ns.rows, "seed": ns.seed, "values": int(lab.size), "differ": differ,
           "pass": differ == 0, "first_rows": [int(r) for r in idx[:5]]}
    Path(ns.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep))
    return 0 if differ == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
