#!/usr/bin/env python3
"""Run a module of the resident decode (tt/resident/, P1 stage 3) in the demo's device environment. Standard library only.

    resident_bench.py MODULE [ARGS...]      e.g. qwen36_resident.tests.e0_bringup random --layers 4 --steps 4 --batches 1

Sets what tt/serve/demo_env.py sets for every device run (the pinned tree, the profile's visible chips and mesh graph descriptor, the JIT cache,
pinned uploads off, an operation timeout) plus `tt/resident` on PYTHONPATH, then replaces itself with the demo's python running the module.
`STRATA_MESH_DESCRIPTOR=PATH` names another mesh graph descriptor than the profile's (e.g. tt/serve/ring-1x4-2links.textproto, with
RESIDENT_FABRIC_RING=1 and tt/patches/p1-fabric-ring built); the profile's own otherwise.
Run it under taskset -c 1-7,9-15, timeout -s KILL and tt/tools/thermal_log.py, with nothing else on the chips.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tt" / "engine"))
sys.path.insert(0, str(REPO / "tt" / "serve"))
sys.path.insert(0, str(REPO / "tt" / "tools"))
import demo_env  # noqa: E402
import host_profiles as H  # noqa: E402
import paths  # noqa: E402


def environment(run_dir: Path, environ=os.environ) -> dict[str, str]:
    override = environ.get("STRATA_MESH_DESCRIPTOR")
    if override and not Path(override).is_file():
        raise SystemExit(f"resident_bench: STRATA_MESH_DESCRIPTOR={override!r} is not a file")
    e = demo_env.env(paths.CACHE_ROOT, run_dir, H.detect(), mesh_descriptor=Path(override).resolve() if override else None)
    e["PYTHONPATH"] = f"{REPO / 'tt' / 'resident'}:{e['PYTHONPATH']}"
    return e


def main(argv: list[str]) -> int:
    if not argv or argv[0].startswith("-"):
        print(__doc__)
        return 2
    run_dir = paths.CACHE_ROOT / "runs" / f"resident-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}"
    for d in (run_dir / "tmp", run_dir / "metal-logs"):
        d.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **environment(run_dir)}
    py = str(paths.DEMO_PYTHON)
    os.execve(py, [py, "-m", argv[0], *argv[1:]], env)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
