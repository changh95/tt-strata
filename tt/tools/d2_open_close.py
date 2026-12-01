#!/usr/bin/env python3
"""Bring-up C1 (docs/tt/bringup.md): open the 4 chips of the host's profile as the demo's 1x4 mesh and close it again. Nothing else runs on the device.

It is the demo's own `open_partition_b_mesh` (fabric FABRIC_1D, the route the demo derives from the ring and records, identity checks of the opened
mesh) followed by our `DeviceRuntime._close` (the demo's cleanup order), so the two functions the engine depends on are exercised without the model.
Run it directly (no lease, ADR-017; one device process at a time), in the demo's interpreter:

    taskset -c 1-7,9-15 ../strata-deps/tt-metal/python_env/bin/python tt/tools/d2_open_close.py [--hardware-profile tt-quietbox-2] --out RESULT.json

It prints one JSON object (the last line of stdout) and exits 0 only when the mesh opened, the identity checks passed and every cleanup step succeeded.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "engine"))
sys.path.insert(0, str(ROOT / "tt" / "serve"))
sys.path.insert(0, str(ROOT / "tt" / "tools"))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hardware-profile", help="the demo's profile (default: the one sysfs identifies, tt/engine/host_profiles.py)")
    ap.add_argument("--cache-root", default=None)
    ap.add_argument("--mesh-descriptor", help="mesh graph descriptor (default: the profile's own)")
    ap.add_argument("--out", default=None, help="write the result object here as well")
    ns = ap.parse_args(argv)
    if "ttnn" in sys.modules:
        print("d2_open_close: ttnn was imported before the environment was set", file=sys.stderr)
        return 2
    import demo_env                                           # device-free: no ttnn yet
    import host_profiles
    profile = host_profiles.get(ns.hardware_profile) if ns.hardware_profile else host_profiles.detect()
    ns.hardware_profile = profile.name
    cache_root = Path(ns.cache_root or demo_env.paths.CACHE_ROOT)
    run_dir = Path(os.environ.get("STRATA_ENGINE_RUN_DIR") or cache_root / "runs" / f"d2-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}")
    e = demo_env.env(cache_root, run_dir, profile, mesh_descriptor=Path(ns.mesh_descriptor) if ns.mesh_descriptor else None)
    for k, v in e.items():
        if k != "PYTHONPATH":
            os.environ.setdefault(k, v)
    for d in (run_dir / "tmp", run_dir / "metal-logs", cache_root / "jit-cache"):
        d.mkdir(parents=True, exist_ok=True)
    os.environ["TT_VISIBLE_DEVICES"] = e["TT_VISIBLE_DEVICES"]          # the profile's chips, whatever the shell held
    for k in ("TT_METAL_HOME", "TT_METAL_RUNTIME_ROOT"):                 # the pinned tree, whatever the shell held
        os.environ[k] = e[k]
    os.environ["TT_MESH_GRAPH_DESC_PATH"] = ns.mesh_descriptor = e["TT_MESH_GRAPH_DESC_PATH"]

    import engine_demo
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[d2 {time.monotonic() - t0:7.1f}s] {msg}"
        log_lines.append(line)
        print(line, file=sys.stderr, flush=True)

    t0 = time.monotonic()
    runtime = engine_demo.DeviceRuntime(SimpleNamespace(mesh_descriptor=ns.mesh_descriptor))
    runtime._check_env()
    sys.path.insert(0, str(engine_demo.TT_METAL))
    import ttnn                                               # noqa: F401  (the checkout's own build)
    pkg = engine_demo.PKG
    hwp = importlib.import_module(f"{pkg}.tools.hardware_profiles")
    sess = importlib.import_module(f"{pkg}.tools.qwen38_chat_session")
    ev = importlib.import_module(f"{pkg}.tools.evidence_records")
    phase_log = run_dir / "phase-markers.jsonl"
    hp = hwp.resolve_hardware_profile(ns.hardware_profile)
    if os.environ.get("TT_VISIBLE_DEVICES") != hp.visible_devices:
        print(f"d2_open_close: TT_VISIBLE_DEVICES={os.environ.get('TT_VISIBLE_DEVICES')!r} differs from the profile's {hp.visible_devices!r}", file=sys.stderr)
        return 2
    result: dict = {"profile": ns.hardware_profile, "tt_visible_devices": os.environ.get("TT_VISIBLE_DEVICES"), "run_dir": str(run_dir), "opened": False, "closed": False}
    mesh = None
    opened_at = None
    rc = 1
    try:
        log("opening the mesh")
        mesh, topology = sess.open_partition_b_mesh(lambda phase: ev.append_marker(phase_log, phase), hp, command_queues=1)
        opened_at = time.monotonic() - t0
        result.update(opened=True, open_s=round(opened_at, 2), mesh_shape=[int(x) for x in mesh.shape], topology=topology)
        log(f"mesh open: shape {result['mesh_shape']} in {opened_at:.1f} s")
        rc = 0
    except BaseException as e:                                # noqa: BLE001 - the report must say what failed, whatever it was
        result["open_error"] = f"{type(e).__name__}: {e}"
        log(f"open FAILED: {result['open_error']}")
        # open_partition_b_mesh releases the mesh and the fabric itself when it fails after the fabric enable
    errors: list[str] = []
    if mesh is not None:
        t1 = time.monotonic()
        errors = runtime._close(ttnn, mesh, None, True, uncertain=False, log=log)
        result.update(closed=not errors, close_s=round(time.monotonic() - t1, 2), cleanup_errors=errors)
        log(f"closed in {result['close_s']:.1f} s, cleanup errors: {errors or 'none'}")
        if errors:
            rc = 1
    result["wall_s"] = round(time.monotonic() - t0, 2)
    text = json.dumps(result, default=str, sort_keys=True)
    if ns.out:
        Path(ns.out).write_text(text + "\n")
    print(text, flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
