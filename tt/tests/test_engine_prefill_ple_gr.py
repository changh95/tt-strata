"""The engine's `--prefill-ple slab` (the PLE one pass, docs/tt/prefill-ple-onepass.md) and `--prefill-gr slab` (P1 RP2a-1,
docs/tt/prefill-rp2-gr.md §4): the switches, what they set before ttnn is imported and what they refuse, their INFO pairs, the drop-ins'
counters, and the run-config generator's defaults and records for them (decided together, after the slab MoE's and the slab QSA's).
Device-free."""
import argparse
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "engine"))
sys.path.insert(0, str(ROOT / "tt" / "tools"))
sys.path.insert(0, str(ROOT / "tt" / "serve"))
sys.path.insert(0, str(ROOT / "tt"))
import engine_demo as D  # noqa: E402
import engine_main as E  # noqa: E402
import make_run_config as M  # noqa: E402

SWITCHES = {"ple": (E.apply_slab_ple_env, E.SLAB_PLE_ENV, "slab.ple:inject_slab", E.DEMO_LAYER_PY, "def slab_ple_hook", "p1-slab-ple"),
            "gr": (E.apply_slab_gr_env, E.SLAB_GR_ENV, "slab.gr:HOOK", E.DEMO_GR_PY, "def slab_gr_hook", "p1-slab-gr")}


def demo_tree(tmp_path, which, hook=True):
    _, _, _, rel, marker, _ = SWITCHES[which]
    py = tmp_path / "tree" / rel
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text(f"{marker}(environ):\n    pass\n" if hook else "def other():\n    pass\n")
    return tmp_path / "tree"


def test_the_switches_and_their_defaults():
    ns = E.build_parser().parse_args(["--serve"])
    assert (ns.prefill_ple, ns.prefill_gr) == ("demo", "demo")
    ns = E.build_parser().parse_args(["--serve", "--prefill-ple", "slab", "--prefill-gr", "slab"])
    assert (ns.prefill_ple, ns.prefill_gr) == ("slab", "slab")
    for flag in ("--prefill-ple", "--prefill-gr"):
        with pytest.raises(SystemExit):
            E.build_parser().parse_args(["--serve", flag, "fast"])


@pytest.mark.parametrize("which", ["ple", "gr"])
def test_slab_sets_the_hook_and_puts_tt_last_on_the_path(tmp_path, which):
    apply, var, entry, _, _, _ = SWITCHES[which]
    tree = demo_tree(tmp_path, which)
    saved = list(sys.path)
    try:
        tt_dir = str(ROOT / "tt")
        sys.path[:] = [p for p in sys.path if p != tt_dir]
        env: dict = {}
        apply(env, argparse.Namespace(prefill_slab=(2048, 1024, 512)), tree)
        assert env == {var: entry} and sys.path[-1] == tt_dir
        env = {var: entry}                                                     # the same value (a run-config's env): taken over
        apply(env, argparse.Namespace(prefill_slab=2048), tree)
        assert env == {var: entry}
    finally:
        sys.path[:] = saved


@pytest.mark.parametrize("which", ["ple", "gr"])
def test_slab_is_refused_without_slabs_without_the_hook_or_with_another_function(tmp_path, which):
    apply, var, _, _, _, patch = SWITCHES[which]
    tree = demo_tree(tmp_path, which)
    with pytest.raises(SystemExit, match="--prefill-slab"):
        apply({}, argparse.Namespace(prefill_slab=None), tree)
    with pytest.raises(SystemExit, match=patch):
        apply({}, argparse.Namespace(prefill_slab=2048), tmp_path / "nowhere")
    with pytest.raises(SystemExit, match=patch):
        apply({}, argparse.Namespace(prefill_slab=2048), demo_tree(tmp_path / "old", which, hook=False))
    with pytest.raises(SystemExit, match="already holds"):
        apply({var: "slab.some_tap:fn"}, argparse.Namespace(prefill_slab=2048), tree)


def test_every_sets_the_chunk_hook_too(tmp_path):
    """--prefill-ple every: QWEN38_SLAB_PLE_CHUNK = slab.ple:inject_chunk beside the slab's (needs the demo patch's 0002); slab refuses
    an environment that names a chunk function."""
    assert E.build_parser().parse_args(["--serve", "--prefill-ple", "every"]).prefill_ple == "every"
    tree = demo_tree(tmp_path, "ple")
    saved = list(sys.path)
    try:
        with pytest.raises(SystemExit, match="0002"):
            E.apply_slab_ple_env({}, argparse.Namespace(prefill_slab=2048, prefill_ple="every"), tree)
        py = tree / E.DEMO_LAYER_PY
        py.write_text(py.read_text() + "def slab_ple_chunk_hook(environ):\n    pass\n")
        env: dict = {}
        E.apply_slab_ple_env(env, argparse.Namespace(prefill_slab=2048, prefill_ple="every"), tree)
        assert env == {"QWEN38_SLAB_PLE": "slab.ple:inject_slab", "QWEN38_SLAB_PLE_CHUNK": "slab.ple:inject_chunk"}
        E.apply_slab_ple_env(env, argparse.Namespace(prefill_slab=2048, prefill_ple="every"), tree)        # the same values: taken over
        with pytest.raises(SystemExit, match="QWEN38_SLAB_PLE_CHUNK"):
            E.apply_slab_ple_env(dict(env), argparse.Namespace(prefill_slab=2048, prefill_ple="slab"), tree)
        with pytest.raises(SystemExit, match="QWEN38_SLAB_PLE_CHUNK"):
            E.apply_slab_ple_env({"QWEN38_SLAB_PLE_CHUNK": "slab.other:fn"}, argparse.Namespace(prefill_slab=2048, prefill_ple="every"),
                                 tree)
    finally:
        sys.path[:] = saved
    assert D.prefill_ple_info({"QWEN38_SLAB_PLE": "slab.ple:inject_slab", "QWEN38_SLAB_PLE_CHUNK": "slab.ple:inject_chunk"}, {}) == {
        "prefill_ple": "slab.ple:inject_slab", "prefill_ple_chunks": "slab.ple:inject_chunk"}
    a = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab="2048", prefill_ple="every")["args"]
    assert a[a.index("--prefill-ple") + 1] == "every"
    assert M.pack_records_default("Q2_0", tmp_path, prefill_ple="every") is None
    (tmp_path / "ref").mkdir()
    rec = tmp_path / "ref" / "pack-q2_0-everyple-greedy-records.jsonl"
    rec.write_text("{}\n")
    assert M.pack_records_default("Q2_0", tmp_path, prefill_ple="every") == rec


def test_the_demo_environment_applies_them_after_the_moe_and_the_qsa(tmp_path, monkeypatch):
    env, seen = {}, []
    monkeypatch.setattr(E.os, "environ", env)
    monkeypatch.delitem(sys.modules, "ttnn", raising=False)
    for name in ("moe", "qsa", "ple", "gr"):
        monkeypatch.setattr(E, f"apply_slab_{name}_env", lambda environ, ns, tree, name=name: seen.append((name, environ is env, tree)))
    saved = list(sys.path)
    try:
        base = dict(hardware_profile="tt-quietbox-2", cache_root=str(tmp_path), mesh_descriptor=None, decode="demo", prefill_slab=2048)
        E.demo_environment(argparse.Namespace(**base, prefill_moe="slab", prefill_qsa="slab", prefill_ple="slab", prefill_gr="slab"))
        tree = Path(env["TT_METAL_HOME"])
        assert seen == [("moe", True, tree), ("qsa", True, tree), ("ple", True, tree), ("gr", True, tree)]
        seen.clear()
        E.demo_environment(argparse.Namespace(**base, prefill_moe="demo", prefill_qsa="demo", prefill_ple="slab", prefill_gr="demo"))
        assert seen == [("ple", True, tree)]
        seen.clear()
        E.demo_environment(argparse.Namespace(**base))                         # (callers that build their own namespace)
        assert seen == []
    finally:
        sys.path[:] = saved


def test_the_info_pairs():
    assert D.prefill_ple_info({}, {}) == {"prefill_ple": "demo"}
    assert D.prefill_gr_info({}, {}) == {"prefill_gr": "demo"}
    ple = types.SimpleNamespace(STATS={"calls": 6, "forms": [512, 1024, 2048], "gammas": ["reference"]})
    gr = types.SimpleNamespace(STATS={"reads": 600, "writes": 600, "forms": [512, 1024, 2048]})
    assert D.prefill_ple_info({"QWEN38_SLAB_PLE": "slab.ple:inject_slab"}, {"slab.ple": ple}) == {
        "prefill_ple": "slab.ple:inject_slab", "prefill_ple_calls": "6", "prefill_ple_forms": "512/1024/2048",
        "prefill_ple_gamma": "reference"}
    assert D.prefill_gr_info({"QWEN38_SLAB_GR": "slab.gr:HOOK"}, {"slab.gr": gr}) == {
        "prefill_gr": "slab.gr:HOOK", "prefill_gr_reads": "600", "prefill_gr_writes": "600", "prefill_gr_forms": "512/1024/2048",
        "prefill_gr_partials": "gather"}
    gr.PARTIALS = "allreduce"
    assert D.prefill_gr_info({"QWEN38_SLAB_GR": "slab.gr:HOOK"}, {"slab.gr": gr})["prefill_gr_partials"] == "allreduce"
    assert D.prefill_gr_info({"QWEN38_SLAB_GR": "slab.gr_other:HOOK"}, {}) == {"prefill_gr": "slab.gr_other:HOOK"}


def test_the_drop_ins_count_and_refuse_a_graph_capture(monkeypatch):
    """gr.py and ple.py keep the counters the INFO pairs read; both refuse to run under a graph capture (no real buffers)."""
    from slab import gr as GR
    from slab import ple as PLE
    assert set(GR.STATS) == {"reads", "writes", "forms"} and set(PLE.STATS) == {"calls", "forms", "gammas"}
    fake = types.ModuleType("ttnn")
    fake.graph = types.SimpleNamespace(is_graph_capture_active=lambda: True)
    fake.DRAM_MEMORY_CONFIG = "DRAM"
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    with pytest.raises(RuntimeError, match="graph capture"):
        GR.read_rows(types.SimpleNamespace(), types.SimpleNamespace(shape=[1, 4, 512, 640]))
    with pytest.raises(RuntimeError, match="graph capture"):
        GR.write_rows(types.SimpleNamespace(), None, types.SimpleNamespace(residual=types.SimpleNamespace(shape=[1, 4, 512, 640])))
    with pytest.raises(RuntimeError, match="graph capture"):
        PLE.inject_slab(types.SimpleNamespace(), None, None, None)
    with pytest.raises(RuntimeError, match="graph capture"):
        PLE.inject_chunk(types.SimpleNamespace(), None, None, None)


def test_the_run_config_passes_them_through():
    a = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab="2048,1024,512", prefill_moe="slab", prefill_qsa="slab",
                prefill_ple="slab", prefill_gr="slab")["args"]
    assert a[a.index("--prefill-ple") + 1] == "slab" and a[a.index("--prefill-gr") + 1] == "slab"
    a = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache")["args"]
    assert "--prefill-ple" not in a and "--prefill-gr" not in a
    for kw in ({"prefill_ple": "slab"}, {"prefill_gr": "slab"}):
        with pytest.raises(SystemExit, match="--prefill-slab"):
            M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab=None, **kw)


def test_the_run_config_picks_them_by_their_own_records(tmp_path, monkeypatch):
    tree = tmp_path / "tt-metal-p1"
    (tree / "ttnn" / "ttnn").mkdir(parents=True)
    (tree / "ttnn" / "ttnn" / "_ttnn.so").write_bytes(b"")
    (tree / "python_env").mkdir()
    monkeypatch.setattr(M, "PATCHED_TT_METAL", tree)
    pack = tmp_path / "pack"
    pack.mkdir()
    monkeypatch.setattr(M, "DATA", tmp_path)
    (tmp_path / "ref").mkdir()
    rec = lambda suffix: tmp_path / "ref" / f"pack-q2_0-resident-mtp{suffix}-greedy-records.jsonl"     # noqa: E731
    for suffix in ("", "-slabmoe", "-slabmoe-slabqsa"):
        rec(suffix).write_text("{}\n")
    out = tmp_path / "cfg.json"
    base = ["--tokenizer", "/t", "--profile", "tt-quietbox-2", "--pack", str(pack), "--cache-root", str(tmp_path / "c"), "--log",
            str(tmp_path / "l" / "e.log"), "--out", str(out), "--decode", "resident-mtp"]

    def args(*extra):
        M.main([*base, *extra])
        a = json.loads(out.read_text())["args"]
        get = lambda flag: a[a.index(flag) + 1] if flag in a else None                              # noqa: E731
        return get("--prefill-ple"), get("--prefill-gr"), get("--replay-records"), get("--replay-gate"), get("--prefill-qsa")
    qsa = str(rec("-slabmoe-slabqsa"))
    assert args() == (None, None, qsa, "require", "slab")                       # today's serving: no PLE / GR records, neither
    assert args("--prefill-ple", "slab", "--prefill-gr", "slab") == ("slab", "slab", qsa, "report", "slab")   # asked: QSA's, reported
    both = rec("-slabmoe-slabqsa-slabple-slabgr")
    both.write_text("{}\n")
    assert M.pack_records_default("Q2_0", tmp_path, decode="resident-mtp", prefill_moe="slab", prefill_qsa="slab", prefill_ple="slab",
                                  prefill_gr="slab") == both
    ring = rec("-slabmoe-slabqsa-slabple-slabgr-ring")                     # on the ring: the fabric's suffix last
    ring.write_text("{}\n")
    assert M.pack_records_default("Q2_0", tmp_path, decode="resident-mtp", prefill_moe="slab", prefill_qsa="slab", prefill_ple="slab",
                                  prefill_gr="slab", fabric="ring") == ring
    ring.unlink()
    assert args() == ("slab", "slab", str(both), "require", "slab")             # the shared round's records: both, required
    assert args("--prefill-gr", "demo") == (None, None, qsa, "require", "slab")    # GR off and no PLE-alone records: PLE off too
    ple_only = rec("-slabmoe-slabqsa-slabple")
    ple_only.write_text("{}\n")
    assert args("--prefill-gr", "demo") == ("slab", None, str(ple_only), "require", "slab")
    both.unlink()
    assert args() == ("slab", None, str(ple_only), "require", "slab")           # PLE shipped alone (RP2a-1 not yet): PLE
    ple_only.unlink()
    rec("-slabmoe-slabqsa-slabgr").write_text("{}\n")
    assert args() == (None, "slab", str(rec("-slabmoe-slabqsa-slabgr")), "require", "slab")
    assert args("--prefill-gr", "demo") == (None, None, qsa, "require", "slab")
    assert args("--replay-records", qsa)[:2] == (None, None)                   # records given: no default switch
    with pytest.raises(SystemExit):
        M.main([*base, "--prefill-gr", "slab", "--tt-metal", "pinned"])        # the pinned tree has no hook
    with pytest.raises(SystemExit):
        M.main([*base, "--prefill-ple", "slab", "--tt-metal", "pinned"])


def test_gr_partials_is_a_switch_with_its_own_records(tmp_path, monkeypatch):
    """--gr-partials allreduce (docs/tt/prefill-rp2-gr.md §9): the engine sets STRATA_GR_PARTIALS (gather, the default, sets nothing;
    a contrary environment is refused), gr.py takes it at import, and make_run_config writes it, names its records -grar and takes it
    (with the PLE on every form before slabs only) where those records exist."""
    import importlib
    assert E.build_parser().parse_args(["--serve"]).gr_partials == "gather"
    tree = demo_tree(tmp_path, "gr")
    saved = list(sys.path)
    try:
        env: dict = {}
        E.apply_slab_gr_env(env, argparse.Namespace(prefill_slab=2048, gr_partials="allreduce"), tree)
        assert env == {"QWEN38_SLAB_GR": "slab.gr:HOOK", "STRATA_GR_PARTIALS": "allreduce"}
        env = {}
        E.apply_slab_gr_env(env, argparse.Namespace(prefill_slab=2048, gr_partials="gather"), tree)
        assert env == {"QWEN38_SLAB_GR": "slab.gr:HOOK"}
        with pytest.raises(SystemExit, match="STRATA_GR_PARTIALS"):
            E.apply_slab_gr_env({"STRATA_GR_PARTIALS": "allreduce"}, argparse.Namespace(prefill_slab=2048, gr_partials="gather"), tree)
    finally:
        sys.path[:] = saved
    from slab import gr as GR
    try:
        monkeypatch.setenv("STRATA_GR_PARTIALS", "allreduce")
        assert importlib.reload(GR).PARTIALS == "allreduce"
        monkeypatch.setenv("STRATA_GR_PARTIALS", "sum")
        with pytest.raises(ValueError, match="STRATA_GR_PARTIALS"):
            importlib.reload(GR)
    finally:
        monkeypatch.delenv("STRATA_GR_PARTIALS", raising=False)
        assert importlib.reload(GR).PARTIALS == "gather"
    a = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab="2048", prefill_gr="slab", gr_partials="allreduce")["args"]
    assert a[a.index("--gr-partials") + 1] == "allreduce"
    assert "--gr-partials" not in M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab="2048", prefill_gr="slab")["args"]
    with pytest.raises(SystemExit, match="--prefill-gr slab"):
        M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab="2048", gr_partials="allreduce")
    # the run-config's default: (every, slab, allreduce) once its records exist, else today's (slab, slab, gather)
    t = tmp_path / "tt-metal-p1"
    (t / "ttnn" / "ttnn").mkdir(parents=True)
    (t / "ttnn" / "ttnn" / "_ttnn.so").write_bytes(b"")
    (t / "python_env").mkdir()
    monkeypatch.setattr(M, "PATCHED_TT_METAL", t)
    pack = tmp_path / "pack"
    pack.mkdir()
    monkeypatch.setattr(M, "DATA", tmp_path)
    (tmp_path / "ref").mkdir()
    rec = lambda suffix: tmp_path / "ref" / f"pack-q2_0-resident-mtp-slabmoe-slabqsa{suffix}-greedy-records.jsonl"     # noqa: E731
    for suffix in ("", "-slabple-slabgr"):
        rec(suffix).write_text("{}\n")
    (tmp_path / "ref" / "pack-q2_0-resident-mtp-slabmoe-greedy-records.jsonl").write_text("{}\n")
    out = tmp_path / "cfg.json"
    base = ["--tokenizer", "/t", "--profile", "tt-quietbox-2", "--pack", str(pack), "--cache-root", str(tmp_path / "c"), "--log",
            str(tmp_path / "l" / "e.log"), "--out", str(out), "--decode", "resident-mtp", "--fabric", "line"]

    def args(*extra):
        M.main([*base, *extra])
        a = json.loads(out.read_text())["args"]
        get = lambda flag: a[a.index(flag) + 1] if flag in a else None                              # noqa: E731
        return get("--prefill-ple"), get("--prefill-gr"), get("--gr-partials"), get("--replay-records"), get("--replay-gate")
    today = str(rec("-slabple-slabgr"))
    assert args() == ("slab", "slab", None, today, "require")
    assert args("--prefill-ple", "every", "--prefill-gr", "slab", "--gr-partials", "allreduce")[:3] == ("every", "slab", "allreduce")
    assert args("--prefill-ple", "every", "--prefill-gr", "slab", "--gr-partials", "allreduce")[4] == "report"   # no records of its own
    new = rec("-everyple-slabgr-grar")
    new.write_text("{}\n")
    assert M.pack_records_default("Q2_0", tmp_path, decode="resident-mtp", prefill_moe="slab", prefill_qsa="slab", prefill_ple="every",
                                  prefill_gr="slab", gr_partials="allreduce") == new
    assert args() == ("every", "slab", "allreduce", str(new), "require")            # the round's records: the new default
    assert args("--gr-partials", "gather") == ("slab", "slab", None, today, "require")
    with pytest.raises(SystemExit):
        M.main([*base, "--prefill-gr", "demo", "--gr-partials", "allreduce"])
