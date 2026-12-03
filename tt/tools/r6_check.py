#!/usr/bin/env python3
"""R6 device checks (docs/tt/resident-r6-handoff.md 8.7): the engine's `--decode resident` opened in this process, then per prompt the resident's
greedy stream against the demo's own greedy stream from the same prefill.

    r6_check.py --out OUT.json [--prompts code-review-1000-r0,code-review-4000-r0] [--tokens 256] -- ENGINE OPTIONS (with --decode resident)
    r6_check.py --out OUT.json -- ENGINE OPTIONS with --decode resident-idle        (check 1 alone: built, captured, unused)

Run it with the demo's python, on cores 1-7 and 9-15, with nothing else on the chips (one device process at a time), under tt/tools/thermal_log.py.

1. Start (check 1): open, the demo's warm pass, the resident built in the warm hook, the demo's captures, the resident's capture, the start-up
   replay: through the resident path (gate: report), or with `--decode resident-idle` through the demo's decode (gate: require), so the demo is
   shown unchanged with the resident beside it. The report holds the engine's INFO pairs and the replay summary; resident-idle stops there.
2. Per prompt (check 3): the resident path (prefill_external -> hand-off -> resident steps, greedy, no stop tokens) and then the demo path
   (`session.complete`, greedy, no drafts: its own hand-off and decode traces) on the same prompt. The report holds both streams, the first
   index where they differ, and both decode speeds. The demo's greedy stream is the reference only up to its own ties: compare the
   divergence index with R5's agreement against Ref A' (docs/tt/evidence/p1-r5-2026-12-03.json).
The hand-off's exactness (check 2: the resident's state images after `start` against r6_handoff applied to the demo's tensors) needs a read of the
resident's images from the resident engine; it is added here once that call exists.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "engine"))
sys.path.insert(0, str(ROOT / "tt" / "tools"))


def first_difference(a: list[int], b: list[int]) -> int | None:
    i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return i if i is not None or len(a) == len(b) else min(len(a), len(b))


def main(argv: list[str]) -> int:
    if "--" in argv:
        i = argv.index("--")
        own, engine_argv = argv[:i], argv[i + 1:]
    else:
        own, engine_argv = argv, []
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt-ids", default=str(Path(os.environ.get("STRATA_DATA", ROOT.parent / "strata-data")) / "ref" / "speed-prompts-code-review.jsonl"))
    ap.add_argument("--prompts", default="code-review-1000-r0,code-review-4000-r0")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--no-demo", action="store_true", help="the resident path only (no demo stream to compare)")
    ns = ap.parse_args(own)

    import engine_main as M
    import host_profiles as H
    ens = M.build_parser().parse_args(["--serve", *engine_argv])
    if ens.decode not in ("resident", "resident-idle"):
        ap.error("give the engine options with --decode resident or resident-idle after --")
    ens.hardware_profile = ens.hardware_profile or H.detect().name
    ens.checkpoint = ens.checkpoint or str(M.paths.CHECKPOINT)
    M.pin_cpus(ens)
    M.demo_environment(ens)

    prompts = {json.loads(l)["name"]: json.loads(l)["ids"] for l in Path(ns.prompt_ids).read_text().splitlines() if l.strip()}
    names = [n for n in ns.prompts.split(",") if n]
    missing = [n for n in names if n not in prompts]
    if missing:
        ap.error(f"no such prompts in {ns.prompt_ids}: {missing}")

    from engine_demo import DemoBackend
    backend = DemoBackend(ens)
    logs: list[str] = []
    t0 = time.monotonic()
    report: dict = {"engine_args": engine_argv, "tokens": ns.tokens, "runs": []}
    rc = 0
    try:
        report["info"] = backend.start(lambda m: (logs.append(m), print(m, flush=True)))
        report["start_s"] = round(time.monotonic() - t0, 1)
        report["replay_log"] = [m for m in logs if "replay" in m]
        s, flow = backend.session, backend.flow
        for name in names if flow is not None else ():                               # resident-idle: check 1 only
            ids = prompts[name]
            row: dict = {"name": name, "prompt_tokens": len(ids)}
            r = flow.run(ids, ns.tokens, stop_ids=(), on_token=lambda t: None, should_stop=lambda: None)
            row["resident"] = {"tokens": r.token_ids, "prefill_s": round(r.prefill_seconds, 3), "decode_s": round(r.decode_seconds, 3),
                               "tok_s": round(len(r.token_ids) / r.decode_seconds, 2) if r.decode_seconds > 0 else None, "mode": r.prefill_mode}
            if not ns.no_demo:
                s.reset()
                t1 = time.monotonic()
                c = s.complete(ids, ns.tokens, stop_ids=(), on_token=lambda t: None, should_stop=lambda: None, sampling=None, speculative=False)
                row["demo"] = {"tokens": list(c.token_ids), "prefill_s": round(c.prefill_seconds, 3), "decode_s": round(c.decode_seconds, 3),
                               "tok_s": c.tokens_per_second, "wall_s": round(time.monotonic() - t1, 3)}
                row["first_difference"] = first_difference(r.token_ids, list(c.token_ids))
                s.reset()
            print(json.dumps({k: v for k, v in row.items() if k not in ("resident", "demo")} | {
                "resident_tok_s": row["resident"]["tok_s"], "demo_tok_s": row.get("demo", {}).get("tok_s")}), flush=True)
            report["runs"].append(row)
    except BaseException as e:                                                       # noqa: BLE001  (the report keeps what ran)
        report["error"] = f"{type(e).__name__}: {e}"
        rc = 1
        raise
    finally:
        report["close_errors"] = backend.close()
        Path(ns.out).write_text(json.dumps(report, indent=1) + "\n")
        print(f"wrote {ns.out}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
