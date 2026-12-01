#!/usr/bin/env python3
"""Diagnosis of the D3 failure of the demo's `test_gdn_rows_device`: the gate `g` of the fused GDN rows kernel is not bit-identical to the op chain's.

Same inputs as the test (seeds 711 and 712, rows 32 and 128), same two programs (`pre.run` and `pre.chain_on_device`), then the numbers the test does not print:
how many elements differ, by how many fp32 ulp, and which side is closer to the exact value (float64 on the host: g = neg_exp_A * softplus(a + dt_bias),
beta = 1, threshold 20). Nothing else runs on the device. Directly (no lease, ADR-017), in the demo's interpreter:

    ../strata-deps/tt-metal/python_env/bin/python tt/tools/diag_gdn_rows_g.py [--hardware-profile tt-quietbox-2] --out RESULT.json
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


def ulps(x, ref):
    """|x - ref| in fp32 ulps of ref (torch tensors, fp32 x, float64 ref rounded to fp32 first)."""
    import torch
    r32 = ref.to(torch.float32)
    step = torch.nextafter(r32.abs(), torch.tensor(float("inf"))) - r32.abs()
    return ((x.to(torch.float64) - ref).abs() / step.to(torch.float64))


def stats(t):
    return {"max": float(t.max()), "mean": float(t.mean()), "n_over_1ulp": int((t > 1).sum()), "n_nonzero": int((t > 0).sum()), "n": int(t.numel())}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hardware-profile", help="the demo's profile (default: the one sysfs identifies, tt/engine/host_profiles.py)")
    ap.add_argument("--cache-root", default=None)
    ap.add_argument("--mesh-descriptor", help="mesh graph descriptor (default: the profile's own)")
    ap.add_argument("--out", default=None)
    ns = ap.parse_args(argv)
    import demo_env
    import host_profiles
    profile = host_profiles.get(ns.hardware_profile) if ns.hardware_profile else host_profiles.detect()
    ns.hardware_profile = profile.name
    cache_root = Path(ns.cache_root or demo_env.paths.CACHE_ROOT)
    run_dir = Path(os.environ.get("STRATA_ENGINE_RUN_DIR") or cache_root / "runs" / f"diag-g-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}")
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
    runtime = engine_demo.DeviceRuntime(SimpleNamespace(mesh_descriptor=ns.mesh_descriptor))
    runtime._check_env()
    sys.path.insert(0, str(engine_demo.TT_METAL))
    import torch
    import ttnn                                               # noqa: F401
    pkg = engine_demo.PKG
    hwp = importlib.import_module(f"{pkg}.tools.hardware_profiles")
    sess = importlib.import_module(f"{pkg}.tools.qwen38_chat_session")
    ev = importlib.import_module(f"{pkg}.tools.evidence_records")
    tp = importlib.import_module(f"{pkg}.tests.helpers.tp_harness")
    pre = importlib.import_module(f"{pkg}.ttnn.fused.gdn_pre_rows")
    hp = hwp.resolve_hardware_profile(ns.hardware_profile)
    if os.environ.get("TT_VISIBLE_DEVICES") != hp.visible_devices:
        print("diag_gdn_rows_g: TT_VISIBLE_DEVICES differs from the profile's", file=sys.stderr)
        return 2
    t0 = time.monotonic()
    log = lambda m: print(f"[diag {time.monotonic() - t0:7.1f}s] {m}", file=sys.stderr, flush=True)      # noqa: E731
    phase_log = run_dir / "phase-markers.jsonl"
    mesh, _topology = sess.open_partition_b_mesh(lambda phase: ev.append_marker(phase_log, phase), hp, command_queues=1)
    result: dict = {"cases": [], "run_dir": str(run_dir)}
    rc = 1
    try:
        mesh.enable_program_cache()
        for rows in (32, 128):
            for seed in (711, 712):
                rng = torch.Generator().manual_seed(seed)
                owned = []

                def rnd(shape, scale=0.2):
                    return torch.randn(shape, generator=rng) * scale

                def upload(value, dtype=ttnn.bfloat16):
                    t = ttnn.from_torch(value, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
                    owned.append(t)
                    return t

                try:
                    ph = rnd((1, 1, rows, pre.PROJECTION_WIDTH))
                    projected = upload(ph)
                    history = upload(rnd((1, 1, 32, pre.QKV_WIDTH)))
                    taps = tuple(upload(rnd((1, 1, 1, pre.QKV_WIDTH))) for _ in range(4))
                    dth = rnd((1, 1, 1, pre.HEADS))
                    dt = upload(dth, ttnn.float32)
                    nah = -torch.exp(rnd((1, 1, 1, pre.HEADS)))
                    neg_a = upload(nah, ttnn.float32)
                    constants = pre.upload_constants(mesh, dt, neg_a)
                    outputs = pre.allocate_outputs(mesh, rows)
                    owned.extend((*constants, *outputs))
                    reference = pre.chain_on_device(mesh, projected, history, taps, dt, neg_a)
                    owned.extend(reference)
                    pre.run(projected, history, taps, *constants, *outputs, rows=rows)
                    fused = tp.download_replica(outputs[4]).to(torch.float32)             # [12, chunks, 32, 1]
                    chain = tp.download_replica(reference[4]).to(torch.float32)
                    a = ph[..., pre.A_COLUMN:pre.A_COLUMN + pre.HEADS].to(torch.bfloat16).to(torch.float64).reshape(rows, pre.HEADS)
                    shifted = a + dth.to(torch.float32).to(torch.float64).reshape(1, pre.HEADS)
                    sp = torch.where(shifted > 20.0, shifted, torch.log1p(torch.exp(shifted)))
                    truth = nah.to(torch.float32).to(torch.float64).reshape(1, pre.HEADS) * sp          # [rows, 12]
                    natural = lambda g: g.reshape(pre.HEADS, rows).T.to(torch.float64)                 # noqa: E731
                    f, c = natural(fused), natural(chain)
                    differ = (fused != chain).reshape(pre.HEADS, rows).T
                    case = {"rows": rows, "seed": seed, "elements": int(f.numel()), "fused_vs_chain_differ": int(differ.sum()),
                            "fused_vs_chain_ulp": stats(ulps(f, c)), "fused_vs_truth_ulp": stats(ulps(f, truth)), "chain_vs_truth_ulp": stats(ulps(c, truth))}
                    idx = differ.nonzero()[:5].tolist()
                    case["examples"] = [{"row": r, "head": h, "shifted": float(shifted[r, h]), "fused": float(f[r, h]), "chain": float(c[r, h]), "truth": float(truth[r, h])} for r, h in idx]
                    result["cases"].append(case)
                    log(f"rows {rows} seed {seed}: {case['fused_vs_chain_differ']} of {case['elements']} differ; max ulp fused-vs-truth {case['fused_vs_truth_ulp']['max']:.2f}, chain-vs-truth {case['chain_vs_truth_ulp']['max']:.2f}")
                finally:
                    for t in owned:
                        try:
                            ttnn.deallocate(t)
                        except BaseException:                                             # noqa: BLE001
                            pass
        rc = 0
    except BaseException as e:                                                            # noqa: BLE001
        result["error"] = f"{type(e).__name__}: {e}"
        log(f"FAILED: {result['error']}")
    errors = runtime._close(ttnn, mesh, None, True, uncertain=False, log=log)
    result["cleanup_errors"] = errors
    text = json.dumps(result, default=str, sort_keys=True)
    if ns.out:
        Path(ns.out).write_text(text + "\n")
    print(text, flush=True)
    return rc if not errors else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
