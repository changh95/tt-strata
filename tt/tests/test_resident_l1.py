"""The resident's persistent L1 against the prefill's programs (docs/tt/moe-balance-plan.md §10; kernel_size.py PERSISTENT_L1_BUDGET): the
serving pair (kernel_size's fed build: the engine's resident-mtp models, on the fake mesh) keeps its l1_pack arena within the measured
budget over main's. Every byte of persistent L1 the resident adds is L1 the prefill's programs lose: the serving config clashed at 40 KB
more (probes/p1/l1edge-v4), and d17's +37.6 KB arena made the demo's prefill throw (probes/p1/d17). Device-free; a few minutes on the CPU."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
import paths  # noqa: E402

PACK = paths.data() / "packs" / "ista-qwen3.8-flash-next-gsq-rco"

# (one build in a fresh interpreter: kernel_size and model.py read the environment at import)
SCRIPT = r"""
import json, os, sys
import kernel_size as KS
os.environ.update(KS.program_env("fed", 40))
import r2_check
import fake_mesh
r2_check.cpu_quantize_everywhere()
with fake_mesh.fake_ttnn(11) as mesh:
    main_, draft = KS.fed_pair_fake(mesh, 131072, 48, sys.argv[1], "Q2_0", log=lambda m: None)
    out = {name: KS.persistent_l1(m) for name, m in (("main", main_), ("draft", draft))}
    out["limits"] = dict(main=KS.ARENA_MAIN_BYTES, budget=KS.PERSISTENT_L1_BUDGET, edge=KS.L1_EDGE_EVERY, edge_demo=KS.L1_EDGE_DEMO_PLE)
    print("L1JSON " + json.dumps(out))
"""


@pytest.mark.slow
def test_the_persistent_l1_stays_within_the_budget():
    if not PACK.exists():
        pytest.skip(f"no pack at {PACK}")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RESIDENT_")}
    env.update(TT_VISIBLE_DEVICES="", PYTHONPATH=":".join(str(ROOT / "tt" / p) for p in ("resident", "quant", "tools", "engine")))
    r = subprocess.run([sys.executable, "-c", SCRIPT, str(PACK)], cwd=ROOT / "tt" / "resident", env=env, capture_output=True, text=True,
                       timeout=1800)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("L1JSON ")]
    assert r.returncode == 0 and lines, (r.stdout[-2000:], r.stderr[-4000:])
    out = json.loads(lines[-1][len("L1JSON "):])
    lim = out["limits"]
    for name in ("main", "draft"):
        arena = out[name]
        assert arena is not None, f"{name}: no l1_pack arena (the fed build packs its L1)"
        assert arena - lim["main"] <= lim["budget"], (
            f"{name}: the l1_pack arena is {arena} B a bank, {arena - lim['main']:+} B against main's {lim['main']}: over the "
            f"{lim['budget']} B budget. Persistent L1 is L1 the prefill's programs need: with 40 KB more the serving config's slab QSA "
            f"program clashed (its edge {lim['edge']} B; the demo-PLE config's {lim['edge_demo']} B, where d17's +37.6 KB arena threw: "
            "tt-metal program.cpp:2677-2684). Put per-launch buffers in CBs; docs/tt/moe-balance-plan.md §10")
