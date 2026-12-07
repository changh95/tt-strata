"""Q-L A1 check: tt-lab's own host-side loaders accept a converted model directory. CPU only, no chips.

    check_lab_dir.py --converted DIR --lab-check BIN [--checkpoint DIR] --out REPORT.json

1. The names: every text tensor `convert_pack` writes (from the checkpoint's headers, `convert_pack.text_names`), plus an audit of the
   string literals tt-lab's loaders pass to `require(...)` (`L/*.h`, `L/*.cpp`, vision files left out). Each literal must be contained in
   some name of the .ttq, because the loaders build most names as a layer prefix + a literal.
2. `lab_check` (tt/lab/convert/lab_check.cpp, built by build_lab_check.sh from the vendored host sources):
   - tt-lab's TtqFile opens the .ttq and finds every name;
   - HostPleTable and BmFastPleTable open ple-table.bin into memory, and their rows for the same tokens are equal and finite;
   - tt-lab's tokenizer loads tokenizer.json.
Pass: lab_check passes, every literal matches, and the .ttq's records are the planned names (no missing, no extra).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools"))
sys.path.insert(0, str(HERE))
import convert_pack as CP  # noqa: E402
import paths  # noqa: E402
import ttq_io  # noqa: E402

SRC = HERE.parent / "extra_code" / "qwen38_flash_next_regen" / "src"
REQUIRE = re.compile(r'require\(\s*(?:[A-Za-z_][A-Za-z_0-9]*\s*\+\s*)?"([^"]+)"')
VISION = re.compile(r"vis")


def require_literals(src: Path = SRC) -> dict[str, list[str]]:
    """{literal: [files]} of the names tt-lab's text loaders ask TtqFile::require for (a literal or prefix + literal)."""
    out: dict[str, list[str]] = {}
    for f in sorted(list(src.glob("*.h")) + list(src.glob("*.cpp"))):
        if VISION.search(f.name):
            continue
        for lit in REQUIRE.findall(f.read_text(errors="replace")):
            out.setdefault(lit, []).append(f.name)
    return out


def unmatched(literals, names) -> list[str]:
    names = list(names)
    return sorted(lit for lit in literals if not any(lit in n for n in names))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--converted", required=True)
    ap.add_argument("--lab-check", required=True)
    ap.add_argument("--checkpoint", default=str(paths.CHECKPOINT))
    ap.add_argument("--out", required=True)
    ns = ap.parse_args(argv)
    conv = Path(ns.converted)
    planned = CP.text_names(CP.Checkpoint(ns.checkpoint))
    _head, recs = ttq_io.read(conv / ttq_io.MODEL_FILE)
    have = {r.name for r in recs}
    lits = require_literals()
    report = {"converted": str(conv), "planned": len(planned), "records": len(recs),
              "missing": sorted(set(planned) - have), "extra": sorted(have - set(planned)),
              "require_literals": len(lits), "unmatched_literals": unmatched(lits, have)}
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("\n".join(planned) + "\n")
        names_file = f.name
    r = subprocess.run([ns.lab_check, str(conv), names_file], capture_output=True, text=True)
    Path(names_file).unlink()
    kv = {}
    for line in r.stdout.splitlines():
        if "=" in line and not line.startswith("LAB CHECK"):
            k, _, v = line.partition("=")
            kv.setdefault(k, []).append(v)
    report["lab_check"] = {"rc": r.returncode, "stdout": r.stdout.splitlines()[-30:], "stderr": r.stderr[-2000:],
                           **{k: v[0] if len(v) == 1 else v for k, v in kv.items()}}
    report["pass"] = (r.returncode == 0 and not report["missing"] and not report["extra"] and not report["unmatched_literals"])
    Path(ns.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("pass", "planned", "records", "missing", "extra", "require_literals", "unmatched_literals")}))
    print("\n".join(report["lab_check"]["stdout"]))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
