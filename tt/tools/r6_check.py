#!/usr/bin/env python3
"""R6 device checks (docs/tt/resident-r6-handoff.md 8.7): the engine's `--decode resident` opened in this process, then per prompt the resident's
greedy stream against the demo's own greedy stream from the same prefill.

    r6_check.py --out OUT.json [--prompts code-review-1000-r0,code-review-4000-r0] [--tokens 256] -- ENGINE OPTIONS (with --decode resident)
    r6_check.py --out OUT.json -- ENGINE OPTIONS with --decode resident-idle        (check 1 alone: built, captured, unused)
    r6_check.py --out OUT.json --handoff -- ENGINE OPTIONS with --decode resident-idle   (checks 1 and 2: no resident step runs)

Run it with the demo's python, on cores 1-7 and 9-15, with nothing else on the chips (one device process at a time), under tt/tools/thermal_log.py.

1. Start (check 1): open, the demo's warm pass, the resident built in the warm hook, the demo's captures, the resident's capture, the start-up
   replay: through the resident path (gate: report), or with `--decode resident-idle` through the demo's decode (gate: require), so the demo is
   shown unchanged with the resident beside it. The report holds the engine's INFO pairs and the replay summary; resident-idle stops there.
2. Per prompt (check 3): the resident path (prefill_external -> hand-off -> resident steps, greedy, no stop tokens) and then the demo path
   (`session.complete`, greedy, no drafts: its own hand-off and decode traces) on the same prompt. The report holds both streams, the first
   index where they differ, and both decode speeds. The demo's greedy stream is the reference only up to its own ties: compare the
   divergence index with R5's agreement against Ref A' (docs/tt/evidence/p1-r5-2026-12-03.json).
3. `--handoff` (check 2), per prompt, before any resident step: `prefill_external`, the demo's state read back to the host (the GDN recurrent
   states, the conv history rows and the PLE history of `DemoStateView`, per chip), the resident's `start(P, last token, context, from_demo=True)`
   and `stop()`, then `read_images()` against `expected_images(demo, P)` (the resident's own host packers applied to the demo's copies), key by key,
   bit for bit. Then `reset()` on both. With `--decode resident-idle` no resident decode step runs before this check.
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


def bits(x):
    """The raw bits of an image (numpy array, torch tensor, nested lists/tuples/dicts of them, or a scalar) as nested lists of numpy arrays,
    so floats compare bit for bit (and -0.0 differs from 0.0)."""
    import numpy as np
    if isinstance(x, dict):
        return {k: bits(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [bits(v) for v in x]
    if hasattr(x, "detach"):                                                  # torch (bf16 has no numpy dtype: viewed as int16)
        import torch
        t = x.detach().cpu().contiguous()
        if t.is_floating_point():
            t = t.view({2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])
        return t.numpy()
    a = np.asarray(x)
    return a.view({1: np.int8, 2: np.int16, 4: np.int32, 8: np.int64}[a.itemsize]) if a.dtype.kind == "f" else a


def _as_got_dtype(got, want):
    """The expected image in the dtype the device holds: a float32 packer image against a bf16 device read is rounded to bf16 (torch rounds to
    nearest even, as the host-to-device conversion does) before the bit comparison (r6-s2-handoff-fix3: hist / ple_ring compared fp32 to bf16)."""
    if isinstance(want, dict) and isinstance(got, dict):
        return {k: _as_got_dtype(got.get(k), v) for k, v in want.items()}
    if isinstance(want, (list, tuple)) and isinstance(got, (list, tuple)) and len(got) == len(want):
        return [_as_got_dtype(g, w) for g, w in zip(got, want)]
    if hasattr(want, "detach") and hasattr(got, "detach") and want.is_floating_point() and got.is_floating_point() and want.dtype != got.dtype:
        return want.to(got.dtype)
    return want


def compare_images(got: dict, want: dict) -> dict:
    """Per key of `want`: equal, or the count of differing elements and the first one (flat index), bit for bit."""
    import numpy as np
    out = {}
    for key in want:
        if key not in got:
            out[key] = {"equal": False, "missing": True}
            continue
        g, w = bits(got[key]), bits(_as_got_dtype(got[key], want[key]))

        def flat(v):
            if isinstance(v, dict):
                return np.concatenate([flat(v[k]).ravel() for k in sorted(v)]) if v else np.zeros(0, np.int8)
            if isinstance(v, list):
                return np.concatenate([flat(e).ravel() for e in v]) if v else np.zeros(0, np.int8)
            return np.asarray(v).ravel()

        fg, fw = flat(g), flat(w)
        if fg.shape != fw.shape or fg.dtype.itemsize != fw.dtype.itemsize:
            out[key] = {"equal": False, "shape": [list(fg.shape), list(fw.shape)], "itemsize": [fg.dtype.itemsize, fw.dtype.itemsize]}
            continue
        diff = np.flatnonzero(fg.view(fw.dtype) != fw)
        out[key] = {"equal": diff.size == 0, "elements": int(fw.size), "differ": int(diff.size), "first": int(diff[0]) if diff.size else None}
    return out


def read_demo_state(view, per_chip) -> dict:
    """Host copies of the demo's state the hand-off reads (the shapes agreed with the resident engine): recurrent {L: [4,12,128,128] fp32},
    history {L: [4,32,cols] bf16}, ple_history [4,9,4,640] bf16. `per_chip(t)` -> the chips' torch tensors in mesh order (on the device:
    ttnn.to_torch over ttnn.get_device_tensors, as qwen36_resident/model.py:4300 reads one)."""
    import torch
    stack = lambda t, shape: torch.stack([x.reshape(shape) for x in per_chip(t)])          # noqa: E731
    return {"recurrent": {L: stack(t, (12, 128, 128)) for L, t in view.gdn_recurrent},
            "history": {L: stack(t, (32, -1)) for L, t in view.gdn_history},
            "ple_history": stack(view.ple_history, (9, 4, 640))}


def handoff_check(backend, ids: list[int], per_chip) -> dict:
    """Check 2 for one prompt (module docstring, item 3). Nothing of the resident's decode runs."""
    import engine_resident
    s, r = backend.session, backend.resident
    p = s.prefill_external(ids)
    if p is None:
        return {"skipped": f"{len(ids)} tokens: too short for the chunked prefill"}
    view = engine_resident.DemoStateView.from_chain(s.chain)
    demo = dict(read_demo_state(view, per_chip), ple_context=p.ple_context, token=ids[-1])
    r.start(int(p.position), ids[-1], p.ple_context, sampling=None, from_demo=True)
    r.stop()
    got, want = r.read_images(), r.expected_images(demo, int(p.position))      # an instance method: it needs the built layers and ring geometry
    res = {"position": int(p.position), "keys": compare_images(got, want)}
    res["equal"] = all(v.get("equal") for v in res["keys"].values())
    res["reset_errors"] = []                       # kept apart: a failed reset does not hide the comparison above
    for label, reset in (("resident.reset", r.reset), ("session.reset", s.reset)):
        try:
            reset()
        except Exception as e:                     # noqa: BLE001  (the caller stops after it and closes as after a failed request)
            res["reset_errors"].append(f"{label}: {type(e).__name__}: {e}")
    return res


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
    ap.add_argument("--handoff", action="store_true", help="check 2: the resident's images after the hand-off against its packers on the demo's state")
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
        if ns.handoff:
            import ttnn
            per_chip = lambda t: [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)]          # noqa: E731
            report["handoff"] = []
            for name in names:
                row = dict(name=name, **handoff_check(backend, prompts[name], per_chip))
                print(json.dumps({"handoff": name, "equal": row.get("equal"), "position": row.get("position"),
                                  "differ": {k: v.get("differ") for k, v in row.get("keys", {}).items() if not v.get("equal")},
                                  "reset_errors": row.get("reset_errors") or None}), flush=True)
                report["handoff"].append(row)
                rc = rc or (0 if row.get("equal", True) and not row.get("reset_errors") else 1)
                if row.get("reset_errors"):                                         # the device state is unknown: no further prompt, an uncertain close
                    backend._unclean = True
                    break
        for name in names if flow is not None else ():                               # resident-idle: checks 1 (and 2) only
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
