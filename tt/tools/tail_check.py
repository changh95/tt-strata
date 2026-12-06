#!/usr/bin/env python3
"""The tail fold's device checks (docs/tt/prefill-tail-fold.md §4): the engine opened in this process, a list of prompts (each the
first N tokens of a speed prompt), per prompt its greedy tokens and, with --handover, the open block's hand-over checked word for word.

    tail_check.py --out OUT.json --prompts NAME:N,... [--tokens 64] [--handover] [-- ENGINE OPTIONS]

- Per prompt: the plan the driver ran (tools/qwen38_prefill_driver.prefill_plan with the engine's switches: tt/tools/slab_check.py
  prefill_items), the greedy tokens (the resident decode), the prefill time.
- --handover (with --prefill-tail fold): after a prompt whose plan ends in a padded slab committing a count that is not a multiple of 32,
  every QSA layer's 32-row chunk state holds the slab's open block word for word: its kept [v|k] and raw index keys against the slab
  state's rows (accepted & ~31) .. + 31 (Qwen38TTNNTextModel.hand_over_open_block, tt/patches/p1-prefill-tail), and the MTP layer's
  32-row extension against its one-pass slab rows. verdict_handover.
Two runs on the same prompts, the fold and the chunk path (the same cost table), compare their tokens in the device script.
Run it with the demo's python, on cores 1-7 and 9-15, with nothing else on the chips, under tt/tools/thermal_log.py.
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


def parse_prompts(spec: str) -> list[tuple[str, int]]:
    """NAME:N,...: each prompt's first N tokens."""
    out = []
    for item in (x.strip() for x in spec.split(",") if x.strip()):
        name, _, n = item.partition(":")
        if not n.isdigit() or int(n) < 2:
            raise SystemExit(f"--prompts {item!r}: NAME:N with N >= 2")
        out.append((name, int(n)))
    if not out:
        raise SystemExit("--prompts: at least one NAME:N")
    return out


def open_block(items: list[dict]) -> dict | None:
    """The plan's last item when it is a padded slab whose prompt ends inside a block: its rows, accepted and the block's first row."""
    last = items[-1] if items else None
    if last is None or last["kind"] != "slab" or last["accepted"] >= last["rows"] or last["accepted"] % 32 == 0:
        return None
    return {"rows": last["rows"], "accepted": last["accepted"], "block_start": last["accepted"] - last["accepted"] % 32}


def slab_state_of(chain, rows: int):
    """The chain's chunk state of a slab form."""
    for state in (getattr(chain, "slab_state", None), *getattr(chain, "extra_slab_states", ())):
        if state is not None and int(state.rows) == rows:
            return state
    raise RuntimeError(f"the chain has no {rows}-row slab state")


def handover_report(ttnn, chain, block: dict) -> dict:
    """Every QSA layer's (and the MTP layer's) 32-row kept rows against the slab state's open block, per chip, word for word."""
    import torch
    slab, short = slab_state_of(chain, block["rows"]), chain.chunk_state
    a = block["block_start"]
    pairs = [(f"L{i}", s.attention, t.attention) for i, (s, t) in enumerate(zip(slab.layers, short.layers)) if hasattr(s.attention, "kept_kv")]
    mtp = getattr(chain, "mtp", None)
    if mtp is not None:
        slab_pass = mtp.long_chunk_extension.slab_passes.get(block["rows"])
        if slab_pass is not None:
            pairs.append(("mtp", slab_pass.layer_chunk_state.attention, mtp.chunk_extension.layer_chunk_state.attention))
    out: dict = {"layers": {}, "block": block}
    for name, src, dst in pairs:
        rec = {}
        for key in ("kept_kv", "kept_raw"):
            want = [ttnn.to_torch(d) for d in ttnn.get_device_tensors(getattr(src, key))]
            got = [ttnn.to_torch(d) for d in ttnn.get_device_tensors(getattr(dst, key))]
            rec[key] = all(torch.equal(g.reshape(-1, g.shape[-1])[:32], w.reshape(-1, w.shape[-1])[a:a + 32]) for g, w in zip(got, want))
        out["layers"][name] = rec
    out["pass"] = bool(pairs) and all(all(r.values()) for r in out["layers"].values())
    out["qsa_layers"] = len(pairs)
    return out


def main(argv: list[str]) -> int:
    own, engine_argv = (argv[: argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt-ids", default=str(Path(os.environ.get("STRATA_DATA", ROOT.parent / "strata-data")) / "ref" / "speed-prompts-code-review.jsonl"))
    ap.add_argument("--prompts", type=parse_prompts, required=True)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--handover", action="store_true")
    ns = ap.parse_args(own)
    import engine_main as M
    import host_profiles as H
    import slab_check as S
    ens = M.build_parser().parse_args(["--serve", *engine_argv])
    ens.hardware_profile = ens.hardware_profile or H.detect().name
    ens.checkpoint = ens.checkpoint or str(M.paths.CHECKPOINT)
    M.pin_cpus(ens)
    M.demo_environment(ens)
    by_name = {json.loads(l)["name"]: json.loads(l) for l in Path(ns.prompt_ids).read_text().splitlines() if l.strip()}
    from engine_backend import GenRequest
    from engine_demo import DemoBackend
    forms = tuple(ens.prefill_slab) if isinstance(ens.prefill_slab, tuple) else (int(ens.prefill_slab),)
    report: dict = {"engine_args": engine_argv, "tokens": ns.tokens, "prefill_tail": os.environ.get("QWEN38_SLAB_TAIL") or "chunk",
                    "prefill_costs": "measured" if os.environ.get("QWEN38_PREFILL_COSTS") else "demo", "prompts": {}}
    backend = DemoBackend(ens)
    t0 = time.monotonic()
    try:
        report["info"] = backend.start(lambda m: print(m, flush=True))
        report["start_s"] = round(time.monotonic() - t0, 1)
        import ttnn
        chain = backend.session.chain
        for name, n in ns.prompts:
            ids = by_name[name]["ids"][:n]
            items = S.prefill_items(len(ids), forms)
            got: list[int] = []

            class Hk:
                def on_progress(self, done, total):
                    pass

                def on_token(self, t):
                    got.append(int(t))

                def should_stop(self):
                    return None
            t1 = time.monotonic()
            res = backend.generate(GenRequest(max_new=ns.tokens, ids=list(ids), sampling=None, keys={}), Hk())
            rec = {"tokens_in": len(ids), "plan": items, "finish": res.finish, "tokens": got, "s": round(time.monotonic() - t1, 3)}
            block = open_block(items)
            if ns.handover and block is not None:
                rec["handover"] = handover_report(ttnn, chain, block)
            report["prompts"][f"{name}:{n}"] = rec
            print(json.dumps({"prompt": f"{name}:{n}", "plan": [(i["kind"][0], i["rows"], i["accepted"]) for i in items],
                              "handover": rec.get("handover", {}).get("pass"), "tokens": len(got)}), flush=True)
            backend.session.reset()
        if ns.handover:
            recs = [r["handover"] for r in report["prompts"].values() if "handover" in r]
            report["verdict_handover"] = {"pass": bool(recs) and all(r["pass"] for r in recs), "checked": len(recs)}
    except Exception as e:                                       # noqa: BLE001
        report["error"] = f"{type(e).__name__}: {str(e)[:600]}"
    finally:
        report["close_errors"] = backend.close()
        Path(ns.out).write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps({k: report.get(k) for k in ("verdict_handover", "error", "close_errors")}, default=str), flush=True)
    return 0 if not report.get("error") and not report.get("close_errors") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
