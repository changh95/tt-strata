"""The engine's `--prefill-costs measured` and `--prefill-tail fold` (docs/tt/prefill-tail-fold.md; the demo's tt/patches/p1-prefill-tail):
what they set before ttnn is imported and what they refuse, their INFO pairs, and the run-config generator's flags and records (-costs,
-tail: the plan moves the bits). Device-free."""
import argparse
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in ("engine", "tools", "serve"):
    sys.path.insert(0, str(ROOT / "tt" / p))
sys.path.insert(0, str(ROOT / "tt"))
import engine_demo as D  # noqa: E402
import engine_main as E  # noqa: E402
import make_run_config as M  # noqa: E402


def patched_tree(tmp_path, patched=True):
    tree = tmp_path / "tree"
    for rel, text in ((E.DEMO_DRIVER_PY, "def plan_costs(environ):\n    pass\n"), (E.DEMO_MODEL_PY, "    def hand_over_open_block(self):\n")):
        f = tree / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text if patched else "def other():\n    pass\n")
    return tree


def ns(**kw):
    base = dict(prefill_slab=(2048, 1024, 512), prefill_costs="demo", prefill_tail="chunk", prefill_ple="every", decode="resident-mtp")
    return argparse.Namespace(**{**base, **kw})


SERVING_ENV = {"QWEN38_SLAB_PAD": "1", "QWEN38_MTP_SLAB_PASS": "1"}


def test_the_switches_and_what_they_set(tmp_path):
    p = E.build_parser()
    assert (p.parse_args(["--serve"]).prefill_costs, p.parse_args(["--serve"]).prefill_tail) == ("demo", "chunk")
    tree = patched_tree(tmp_path)
    env = dict(SERVING_ENV)
    E.apply_prefill_plan_env(env, ns(prefill_costs="measured", prefill_tail="fold"), tree)
    assert env == {**SERVING_ENV, "QWEN38_PREFILL_COSTS": E.MEASURED_COSTS, "QWEN38_SLAB_TAIL": "fold"}
    env = dict(SERVING_ENV)
    E.apply_prefill_plan_env(env, ns(prefill_costs="measured"), tree)
    assert env == {**SERVING_ENV, "QWEN38_PREFILL_COSTS": E.MEASURED_COSTS}
    # the measured table in the demo's own format (rows=seconds over its forms)
    table = dict(kv.split("=") for kv in E.MEASURED_COSTS.split(","))
    assert set(map(int, table)) == {2048, 1024, 512, 128, 32} and all(0 < float(v) < 1 for v in table.values())


def test_what_the_fold_refuses(tmp_path):
    tree = patched_tree(tmp_path)
    with pytest.raises(SystemExit, match="p1-prefill-tail"):
        E.apply_prefill_plan_env(dict(SERVING_ENV), ns(prefill_tail="fold"), patched_tree(tmp_path / "old", patched=False))
    with pytest.raises(SystemExit, match="QWEN38_SLAB_PAD"):
        E.apply_prefill_plan_env({"QWEN38_MTP_SLAB_PASS": "1"}, ns(prefill_tail="fold"), tree)
    with pytest.raises(SystemExit, match="--prefill-ple"):
        E.apply_prefill_plan_env(dict(SERVING_ENV), ns(prefill_tail="fold", prefill_ple="demo"), tree)
    with pytest.raises(SystemExit, match="QWEN38_MTP_SLAB_PASS"):
        E.apply_prefill_plan_env({"QWEN38_SLAB_PAD": "1"}, ns(prefill_tail="fold"), tree)
    E.apply_prefill_plan_env({"QWEN38_SLAB_PAD": "1"}, ns(prefill_tail="fold", decode="resident"), tree)   # no MTP: no slab pass needed
    with pytest.raises(SystemExit, match="--prefill-slab"):
        E.apply_prefill_plan_env(dict(SERVING_ENV), ns(prefill_tail="fold", prefill_slab=None), tree)
    with pytest.raises(SystemExit, match="already holds"):
        E.apply_prefill_plan_env({**SERVING_ENV, "QWEN38_SLAB_TAIL": "chunk"}, ns(prefill_tail="fold"), tree)
    E.apply_prefill_plan_env({**SERVING_ENV, "QWEN38_SLAB_TAIL": "fold"}, ns(prefill_tail="fold"), tree)   # the same value: taken over


def test_the_demo_environment_applies_them_only_when_asked(tmp_path, monkeypatch):
    env, seen = {}, []
    monkeypatch.setattr(E.os, "environ", env)
    monkeypatch.delitem(sys.modules, "ttnn", raising=False)
    monkeypatch.setattr(E, "apply_prefill_plan_env", lambda environ, n, tree: seen.append((environ is env, n.prefill_costs, n.prefill_tail)))
    saved = list(sys.path)
    try:
        base = dict(hardware_profile="tt-quietbox-2", cache_root=str(tmp_path), mesh_descriptor=None, decode="demo", prefill_slab=2048)
        E.demo_environment(argparse.Namespace(**base, prefill_costs="measured", prefill_tail="fold"))
        E.demo_environment(argparse.Namespace(**base, prefill_costs="demo", prefill_tail="fold"))
        assert seen == [(True, "measured", "fold"), (True, "demo", "fold")]
        seen.clear()
        E.demo_environment(argparse.Namespace(**base, prefill_costs="demo", prefill_tail="chunk"))
        E.demo_environment(argparse.Namespace(**base))                         # (callers that build their own namespace)
        assert seen == []
    finally:
        sys.path[:] = saved


def test_the_info_pairs():
    assert D.prefill_plan_info({}) == {"prefill_costs": "demo", "prefill_tail": "chunk"}
    assert D.prefill_plan_info({"QWEN38_PREFILL_COSTS": E.MEASURED_COSTS, "QWEN38_SLAB_TAIL": "fold"}) == {
        "prefill_costs": "measured", "prefill_tail": "fold"}


def test_the_run_config_writes_them_and_takes_their_own_records(tmp_path, monkeypatch):
    a = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab="2048,1024,512", prefill_costs="measured", prefill_tail="fold")["args"]
    assert a[a.index("--prefill-costs") + 1] == "measured" and a[a.index("--prefill-tail") + 1] == "fold"
    plain = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab="2048")["args"]
    assert "--prefill-costs" not in plain and "--prefill-tail" not in plain
    with pytest.raises(SystemExit, match="--prefill-slab"):
        M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab=None, prefill_tail="fold")
    assert M.pack_records_default("Q2_0", tmp_path, decode="resident-mtp", fabric="ring", prefill_costs="measured", prefill_tail="fold") is None
    (tmp_path / "ref").mkdir()
    own = tmp_path / "ref" / "pack-q2_0-resident-mtp-ring-costs-tail-greedy-records.jsonl"
    own.write_text("{}\n")
    assert M.pack_records_default("Q2_0", tmp_path, decode="resident-mtp", fabric="ring", prefill_costs="measured", prefill_tail="fold") == own
    # main: the combination's own records required when made, else every replay only reported
    t = tmp_path / "tt-metal-p1"
    (t / "ttnn" / "ttnn").mkdir(parents=True)
    (t / "ttnn" / "ttnn" / "_ttnn.so").write_bytes(b"")
    (t / "python_env").mkdir()
    monkeypatch.setattr(M, "PATCHED_TT_METAL", t)
    monkeypatch.setattr(M, "DATA", tmp_path)
    pack = tmp_path / "pack"
    pack.mkdir()
    out = tmp_path / "cfg.json"
    base = ["--tokenizer", "/t", "--profile", "tt-quietbox-2", "--pack", str(pack), "--cache-root", str(tmp_path / "c"),
            "--log", str(tmp_path / "l" / "e.log"), "--out", str(out), "--decode", "resident-mtp", "--fabric", "line",
            "--prefill-moe", "demo", "--prefill-qsa", "demo", "--prefill-ple", "demo", "--prefill-gr", "demo", "--prefill-indexer", "demo"]
    M.main([*base, "--prefill-costs", "measured", "--prefill-tail", "fold"])
    args = json.loads(out.read_text())["args"]
    assert args[args.index("--replay-gate") + 1] == "report"                              # no -costs-tail records for this combination
    mine = tmp_path / "ref" / "pack-q2_0-resident-mtp-costs-tail-greedy-records.jsonl"
    mine.write_text("{}\n")
    M.main([*base, "--prefill-costs", "measured", "--prefill-tail", "fold"])
    args = json.loads(out.read_text())["args"]
    assert args[args.index("--replay-records") + 1] == str(mine) and args[args.index("--replay-gate") + 1] == "require"
    with pytest.raises(SystemExit):
        M.main([*base, "--prefill-tail", "fold", "--tt-metal", "pinned"])                 # the pinned tree has no patch
