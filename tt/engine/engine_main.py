"""Entry point of the engine process: `strata-tt-engine --serve [options]` (the `exe` of a Strata run-config, ADR-015).

The process the server starts must itself be the engine (the server's lifeline signals only that pid, docs/tt/protocol.md section 1).
For a device backend this process first leases the chips, pins the CPUs and enters the namespace sandbox through `chip exec`
(a process replacement, no fork), and then runs again as the engine. The two steps are one invocation of the same script:
the first has no TT_CHIP_LEASE_ID in its environment and replaces itself; the second serves.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools"))

DEFAULT_DEMO_PYTHON = "/home/ttuser/experiments/strata-deps/tt-metal/python_env/bin/python"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="strata-tt-engine", description="Strata engine for Qwen3.8-Flash-Next on Tenstorrent Blackhole")
    p.add_argument("--serve", action="store_true", help="the flag Strata's server always passes")
    p.add_argument("--backend", choices=("fake", "demo"), default="demo")
    p.add_argument("--context", type=int, default=None, help="tokens per request (prompt + new); default: the backend's")
    p.add_argument("--lease-chips", help="comma-separated BDFs to lease through `chip exec` (required for the demo backend)")
    p.add_argument("--lease-cores", type=int, default=None, help="physical cores of the CPU pool (default: host.yaml)")
    p.add_argument("--chip-config-dir", help="chip config directory (tests)")
    p.add_argument("--python", default=os.environ.get("STRATA_TT_PYTHON", DEFAULT_DEMO_PYTHON), help="interpreter for the demo backend (it must import ttnn)")
    d = p.add_argument_group("demo backend")
    d.add_argument("--hardware-profile", help="a line profile of tt/engine/engine_profiles.py, e.g. tray2-41-45-46-47")
    d.add_argument("--checkpoint", help="directory of the 131 shards at the demo's pinned revision")
    d.add_argument("--cache-root", help="the demo's cache root (BF4 expert cache, component caches, JIT cache)")
    d.add_argument("--quant-store", help="the quantized routed-expert store (ADR-016, tt/quant/): the experts come from it and the BF4 cache root is bf4-experts-<its directory name>")
    d.add_argument("--replay-gate", choices=("require", "report"), default="require",
                   help="require: the start-up replay (the demo's greedy records) must reproduce the json record 96/96 or the engine does not start; report: log the result and serve anyway (diagnosis)")
    d.add_argument("--allocated-context", type=int, default=32768, help="tokens of KV the chain allocates (usable: this minus 64)")
    d.add_argument("--mesh-descriptor", default=str(HERE.parent / "serve" / "line-1x4-2links.textproto"))
    d.add_argument("--score", help="instead of serving: teacher-force the items of this file (quality set or JSONL, see tt/ref/ref_a.py) and write the quality TSV")
    d.add_argument("--score-out", help="TSV path for --score (Ref A's format: tools/quant_quality.py compare reads it)")
    d.add_argument("--score-max-tokens", type=int, help="cut every item to this many tokens")
    d.add_argument("--score-limit", type=int, help="score only the first N items")
    f = p.add_argument_group("fake backend (tests)")
    f.add_argument("--fake-token-ms", type=float, default=0.0)
    f.add_argument("--fake-prefill-ms", type=float, default=0.0, help="ms per prompt token")
    f.add_argument("--fake-eos-after", type=int, default=None)
    f.add_argument("--fake-fail-at", type=int, default=None)
    f.add_argument("--fake-hang-after-chunks", type=int, default=None)
    f.add_argument("--fake-hang-s", type=float, default=0.0)
    f.add_argument("--fake-noise", action="store_true")
    f.add_argument("--fake-start-s", type=float, default=0.0)
    f.add_argument("--fake-eos-id", type=int, default=248046)
    f.add_argument("--fake-close-error", help="close() reports this error (the engine must then exit non-zero)")
    f.add_argument("--fake-close-hang-s", type=float, default=0.0, help="close() sleeps this long (a mesh that does not close: the engine's deadline must end the process)")
    f.add_argument("--fake-ascii", action="store_true", help="tokens are letters a-z (byte ids), for tests with a byte tokenizer")
    return p


def make_backend(ns: argparse.Namespace):
    if ns.backend == "fake":
        from engine_fake import FakeBackend
        kw = {}
        if ns.context is not None:
            kw["context"] = ns.context
        return FakeBackend(token_ms=ns.fake_token_ms, prefill_ms_per_token=ns.fake_prefill_ms, eos_after=ns.fake_eos_after,
                           fail_at=ns.fake_fail_at, hang_after_chunks=ns.fake_hang_after_chunks, hang_s=ns.fake_hang_s,
                           noise=ns.fake_noise, start_s=ns.fake_start_s, eos=ns.fake_eos_id, ascii_tokens=ns.fake_ascii, close_error=ns.fake_close_error,
                           close_hang_s=ns.fake_close_hang_s, **kw)
    from engine_demo import DemoBackend                     # imports ttnn: only inside a leased process
    return DemoBackend(ns)


def relaunch_under_lease(ns: argparse.Namespace, argv: list[str]) -> int:
    import chiplib
    if not ns.lease_chips:
        print("strata-tt-engine: the demo backend needs --lease-chips BDF[,BDF...] (it never opens a chip outside `chip exec`)", file=sys.stderr)
        return 2
    py = ns.python if ns.backend == "demo" else sys.executable
    inner = [a for a in argv]
    command = [py, str(Path(__file__).resolve()), *inner]
    try:
        plan = chiplib.make_plan(command, chips=[ns.lease_chips], cores=ns.lease_cores, cfg_dir=ns.chip_config_dir)
        return chiplib.exec_run(plan, ns.chip_config_dir, note="strata-tt-engine")
    except chiplib.ChipError as e:
        print(f"strata-tt-engine: {e}", file=sys.stderr)
        return 2


def demo_environment(ns: argparse.Namespace) -> None:
    """The demo's environment for this process (what its launcher script exports), without overriding what the run-config already set. Before the device library is imported."""
    if "ttnn" in sys.modules:
        raise SystemExit("strata-tt-engine: ttnn was imported before the demo environment was set (it reads TT_METAL_* once, at import): refusing to continue")
    sys.path.insert(0, str(HERE.parent / "serve"))
    import demo_env
    cache_root = Path(ns.cache_root or demo_env.DATA / "tt-cache")
    ns.cache_root = str(cache_root)                           # the device runtime reads the same value
    run_dir = cache_root / "runs" / f"engine-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}"
    for k, v in demo_env.env(cache_root, run_dir).items():
        if k != "PYTHONPATH":
            os.environ.setdefault(k, v)
    for d in (run_dir / "tmp", run_dir / "metal-logs", cache_root / "jit-cache"):
        d.mkdir(parents=True, exist_ok=True)
    os.environ["STRATA_ENGINE_RUN_DIR"] = str(run_dir)        # TMPDIR and the runtime's evidence files live in one directory
    os.environ["TT_MESH_GRAPH_DESC_PATH"] = ns.mesh_descriptor


def run_score(ns: argparse.Namespace, backend, log) -> int:
    if ns.backend != "demo":
        print("strata-tt-engine: --score needs the demo backend (a session that can teacher-force)", file=sys.stderr)
        return 2
    if not ns.score_out:
        print("strata-tt-engine: --score needs --score-out", file=sys.stderr)
        return 2
    sys.path.insert(0, str(HERE.parent / "ref"))
    import ref_a
    import engine_score
    import strata_tsv
    items = ref_a.load_items(ns.score, ns.score_limit, ns.score_max_tokens)
    backend.start(log)
    try:
        segments = engine_score.score_items(backend.session, items, log)
    finally:
        backend.close()
    counts = strata_tsv.write(ns.score_out, segments)
    log(f"wrote {ns.score_out}: {counts}")
    return 0


def run_serve(ns: argparse.Namespace) -> int:
    import engine_protocol as protocol
    out = protocol.claim_stdout()                             # before anything that may print
    t0 = time.monotonic()

    def log(msg: str) -> None:
        print(f"[tt-engine {time.monotonic() - t0:8.1f}s] {msg}", file=sys.stderr, flush=True)

    if ns.backend == "demo":
        demo_environment(ns)
    backend = make_backend(ns)
    import engine_lifeline as lifeline
    deadline = lifeline.Deadline(float(os.environ.get("TT_ENGINE_TERM_GRACE_S", lifeline.DEFAULT_GRACE_S)), log)
    if not ns.score and os.environ.get("TT_ENGINE_LIFELINE", "1") != "0":
        # the server's lifeline kills the engine with SIGKILL when the server dies: replace it with SIGTERM (graceful: the mesh is closed) and bound the graceful end with a deadline
        lifeline.parent_death_signal()
        lifeline.watch_parent(deadline, log)
    if ns.score:
        rc = 1
        try:
            rc = run_score(ns, backend, log)
        finally:
            try:
                import chiplib
                chiplib.record_end(rc)
            except Exception:                                 # noqa: BLE001
                pass
        return rc
    eng = protocol.Engine(backend, sys.stdin, protocol.LineWriter(out), log, deadline=deadline)
    rc = 1
    try:
        rc = eng.serve()
    finally:
        try:
            import chiplib
            chiplib.record_end(rc)
        except Exception:                                     # noqa: BLE001 - logging the end must never change the exit code
            pass
    return rc


def entry(argv: list[str]) -> int:
    ns, _unknown = build_parser().parse_known_args(argv)
    if _unknown:
        print(f"strata-tt-engine: ignoring unknown arguments {_unknown}", file=sys.stderr)
    if ns.backend == "demo":
        missing = [flag for flag, value in (("--hardware-profile", ns.hardware_profile), ("--checkpoint", ns.checkpoint)) if not value]
        if missing:
            print(f"strata-tt-engine: the demo backend needs {' and '.join(missing)}", file=sys.stderr)
            return 2
    needs_lease = ns.lease_chips is not None or ns.backend == "demo"
    if needs_lease and not os.environ.get("TT_CHIP_LEASE_ID"):
        inner = [a for a in argv]
        return relaunch_under_lease(ns, inner)
    return run_serve(ns)


if __name__ == "__main__":
    sys.exit(entry(sys.argv[1:]))
