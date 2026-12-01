#!/usr/bin/env python3
"""Compile tt/bench/host_read_bench.cpp against the built, pinned tt-metal checkout. Device-free (a compile and a link, nothing runs).

    python3 tt/bench/build_host_read.py TT_METAL_DIR OUT_BINARY

The compiler flags are not invented: they are the defines and include paths of the first real libtt_metal compile command in the
checkout's ninja build (`ninja -t commands tt_metal/libtt_metal.so`), so headers and macros match the library. The checkout builds
with unity files, so compile_commands.json has no entry for a tt_metal source.
"""
from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tt" / "engine"))
import host_profiles  # noqa: E402


def library_flags(metal: Path) -> list[str]:
    out = subprocess.run(
        ["ninja", "-t", "commands", "tt_metal/libtt_metal.so"], cwd=metal / "build_Release", check=True, capture_output=True, text=True
    ).stdout
    for line in out.splitlines():
        if "clang++" in line and " -c " in line and "unity_" in line:
            toks = shlex.split(line)
            flags: list[str] = []
            i = 0
            while i < len(toks):
                t = toks[i]
                if t == "-isystem" and i + 1 < len(toks):
                    flags += [t, toks[i + 1]]
                    i += 1
                elif t.startswith(("-I", "-D")):
                    flags.append(t)
                i += 1
            return flags
    raise SystemExit("no libtt_metal compile command found in the ninja build")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    metal, out = Path(argv[0]).resolve(), Path(argv[1]).resolve()
    lib = metal / "build_Release" / "lib"
    cmd = (
        ["clang++-20", "-O2", "-std=c++20", "-fPIC", "-march=x86-64-v3", "-Wall", "-Wno-deprecated-declarations", f'-DTT_STRATA_KERNEL_DIR="{REPO}/tt/bench/kernels"']
        + library_flags(metal)
        + [str(REPO / "tt/bench/host_read_bench.cpp"), "-o", str(out), f"-L{lib}", "-ltt_metal", "-ltt-umd", f"-Wl,-rpath,{lib}", "-lpthread"]
    )
    print("compiling", out.name, flush=True)
    cpus = ",".join(str(c) for c in host_profiles.default_cpus())     # not core 0 (owner, 2026-12-01)
    return subprocess.run(["nice", "-n", "10", "taskset", "-c", cpus] + cmd).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
