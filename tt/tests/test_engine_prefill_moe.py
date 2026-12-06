"""The engine's `--prefill-moe slab` (P1 RP1, docs/tt/prefill-rp1-slab-moe.md §18): the switch, what it sets before ttnn is imported and
what it refuses, its INFO pairs, and the run-config generator's records for it. Device-free."""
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
import engine_demo as D  # noqa: E402
import engine_main as E  # noqa: E402
import make_run_config as M  # noqa: E402


def demo_tree(tmp_path, hook=True):
    moe_py = tmp_path / "tree" / E.DEMO_MOE_PY
    moe_py.parent.mkdir(parents=True)
    moe_py.write_text("def slab_moe_hook(environ):\n    pass\n" if hook else "def other():\n    pass\n")
    return tmp_path / "tree"


def test_the_switch_and_its_default():
    assert E.build_parser().parse_args(["--serve"]).prefill_moe == "demo"
    assert E.build_parser().parse_args(["--serve", "--prefill-moe", "slab"]).prefill_moe == "slab"
    with pytest.raises(SystemExit):
        E.build_parser().parse_args(["--serve", "--prefill-moe", "fast"])


def test_slab_sets_the_hook_and_puts_tt_last_on_the_path(tmp_path, monkeypatch):
    saved = list(sys.path)
    try:
        tt_dir = str(ROOT / "tt")
        while tt_dir in sys.path:
            sys.path.remove(tt_dir)
        env = {}
        E.apply_slab_moe_env(env, argparse.Namespace(prefill_slab=(2048, 1024, 512)), demo_tree(tmp_path))
        assert env == {"QWEN38_SLAB_MOE": "slab.moe:routed_partial"} and sys.path[-1] == tt_dir
        env = {"QWEN38_SLAB_MOE": "slab.moe:routed_partial"}                       # the same value (a run-config's env): taken over
        E.apply_slab_moe_env(env, argparse.Namespace(prefill_slab=2048), tmp_path / "tree")
    finally:
        sys.path[:] = saved


def test_slab_is_refused_without_slabs_without_the_hook_or_with_another_function(tmp_path):
    tree = demo_tree(tmp_path)
    with pytest.raises(SystemExit, match="--prefill-slab"):
        E.apply_slab_moe_env({}, argparse.Namespace(prefill_slab=None), tree)
    with pytest.raises(SystemExit, match="p1-slab-moe"):
        E.apply_slab_moe_env({}, argparse.Namespace(prefill_slab=2048), tmp_path / "nowhere")
    with pytest.raises(SystemExit, match="p1-slab-moe"):
        E.apply_slab_moe_env({}, argparse.Namespace(prefill_slab=2048), demo_tree(tmp_path / "old", hook=False))
    with pytest.raises(SystemExit, match="already holds"):
        E.apply_slab_moe_env({"QWEN38_SLAB_MOE": "slab.moe_tap:routed_partial"}, argparse.Namespace(prefill_slab=2048), tree)


def test_the_column_layout_takes_every_form_through_the_cs_entry(tmp_path):
    """With the column-split expert layout (expert_layout "column", the MoE balance's switch) the entry is routed_partial_cs and
    QWEN38_SLAB_MOE_CHUNKS=1; refused without the demo's patch 0002 or against a contrary environment. The packed layout (or no such
    attribute) is today's."""
    tree = demo_tree(tmp_path)
    moe_py = tree / E.DEMO_MOE_PY
    column = argparse.Namespace(prefill_slab=2048, expert_layout="column")
    with pytest.raises(SystemExit, match="0002"):
        E.apply_slab_moe_env({}, column, tree)
    moe_py.write_text(moe_py.read_text() + "def slab_moe_chunks(rows, environ):\n    pass\n")
    saved = list(sys.path)
    try:
        env = {}
        E.apply_slab_moe_env(env, column, tree)
        assert env == {"QWEN38_SLAB_MOE": "slab.moe:routed_partial_cs", "QWEN38_SLAB_MOE_CHUNKS": "1"}
        E.apply_slab_moe_env(env, column, tree)                                     # the same values: taken over
        env = {}
        E.apply_slab_moe_env(env, argparse.Namespace(prefill_slab=2048, expert_layout="packed"), tree)
        assert env == {"QWEN38_SLAB_MOE": "slab.moe:routed_partial"}
        with pytest.raises(SystemExit, match="already holds"):
            E.apply_slab_moe_env({"QWEN38_SLAB_MOE": "slab.moe:routed_partial"}, column, tree)
        with pytest.raises(SystemExit, match="does not match"):
            E.apply_slab_moe_env({"QWEN38_SLAB_MOE_CHUNKS": "1"}, argparse.Namespace(prefill_slab=2048), tree)
        with pytest.raises(SystemExit, match="does not match"):
            E.apply_slab_moe_env({"QWEN38_SLAB_MOE_CHUNKS": "0"}, column, tree)
    finally:
        sys.path[:] = saved


def test_the_expert_layout_flag_and_what_column_refuses():
    """--expert-layout packed|column (default packed, the MoE balance's switch, plan §5 e): column refuses every option where the demo's
    moe_compute would run on the experts (its decode, resident-idle, --score) and needs the slab MoE; the INFO names the chunk switch."""
    ap = E.build_parser()
    assert ap.parse_args(["--serve"]).expert_layout == "packed"
    with pytest.raises(SystemExit):
        ap.parse_args(["--serve", "--expert-layout", "columns"])
    ok = ap.parse_args(["--serve", "--expert-layout", "column", "--decode", "resident-mtp", "--prefill-moe", "slab", "--prefill-slab", "2048"])
    assert E.expert_layout_refusal(ok) is None
    assert E.expert_layout_refusal(ap.parse_args(["--serve", "--decode", "demo"])) is None          # packed: nothing to refuse
    for argv, why in ((["--decode", "demo", "--prefill-moe", "slab"], "resident or resident-mtp"),
                      (["--decode", "resident-idle", "--prefill-moe", "slab"], "resident or resident-mtp"),
                      (["--decode", "resident"], "--prefill-moe slab"),
                      (["--decode", "resident", "--prefill-moe", "slab", "--score", "q.jsonl"], "--score"),
                      (["--backend", "fake", "--decode", "resident", "--prefill-moe", "slab"], "demo backend")):
        assert why in E.expert_layout_refusal(ap.parse_args(["--serve", "--expert-layout", "column", *argv]))
    assert D.prefill_moe_info({"QWEN38_SLAB_MOE": "slab.moe:routed_partial_cs", "QWEN38_SLAB_MOE_CHUNKS": "1"}, {}) == {
        "prefill_moe": "slab.moe:routed_partial_cs", "prefill_moe_chunks": "on", "prefill_moe_store": "off"}


def test_the_demo_environment_applies_it(tmp_path, monkeypatch):
    env, seen = {}, []
    monkeypatch.setattr(E.os, "environ", env)
    monkeypatch.delitem(sys.modules, "ttnn", raising=False)
    monkeypatch.setattr(E, "apply_slab_moe_env", lambda environ, ns, tree: seen.append((environ is env, ns.prefill_moe, tree)))
    saved = list(sys.path)
    try:
        base = dict(hardware_profile="tt-quietbox-2", cache_root=str(tmp_path), mesh_descriptor=None, decode="demo", prefill_slab=2048)
        E.demo_environment(argparse.Namespace(**base, prefill_moe="slab"))
        assert seen and seen[0][:2] == (True, "slab") and seen[0][2] == Path(env["TT_METAL_HOME"])
        seen.clear()
        E.demo_environment(argparse.Namespace(**base, prefill_moe="demo"))
        E.demo_environment(argparse.Namespace(**base))                         # (callers that build their own namespace)
        assert seen == []
    finally:
        sys.path[:] = saved


def test_the_info_pairs():
    assert D.prefill_moe_info({}, {}) == {"prefill_moe": "demo"}
    slab = types.SimpleNamespace(STATS={"calls": 1176, "forms": [512, 1024, 2048], "overflows": 0})
    assert D.prefill_moe_info({"QWEN38_SLAB_MOE": "slab.moe:routed_partial"}, {"slab.moe": slab}) == {
        "prefill_moe": "slab.moe:routed_partial", "prefill_moe_calls": "1176", "prefill_moe_forms": "512/1024/2048",
        "prefill_moe_overflows": "0", "prefill_moe_store": "off"}
    assert D.prefill_moe_info({"QWEN38_SLAB_MOE": "slab.moe_tap:routed_partial"}, {}) == {"prefill_moe": "slab.moe_tap:routed_partial",
                                                                                          "prefill_moe_store": "off"}


def test_the_store_switch_reaches_the_drop_in_and_its_info(tmp_path):
    """--prefill-moe-store KB (B'1, docs/tt/prefill-rp1-slab-moe.md §21): STRATA_SLAB_MOE_STORE_KB for tt/slab/moe.py's forms (the same
    name), refused against a contrary environment and without the slab MoE; INFO the KB a bank and each form's row tiles in L1."""
    sys.path.insert(0, str(ROOT / "tt"))
    from slab import moe as SM
    assert E.SLAB_MOE_STORE_ENV == SM.STORE_ENV
    assert E.build_parser().parse_args(["--serve"]).prefill_moe_store == 0
    assert E.build_parser().parse_args(["--serve", "--prefill-moe-store", "480"]).prefill_moe_store == 480
    tree = demo_tree(tmp_path)
    env = {}
    E.apply_slab_moe_env(env, argparse.Namespace(prefill_slab=2048, prefill_moe_store=480), tree)
    assert env == {"QWEN38_SLAB_MOE": "slab.moe:routed_partial", "STRATA_SLAB_MOE_STORE_KB": "480"}
    env = {"STRATA_SLAB_MOE_STORE_KB": "480"}                                          # the same value: taken over
    E.apply_slab_moe_env(env, argparse.Namespace(prefill_slab=2048, prefill_moe_store=480), tree)
    with pytest.raises(SystemExit, match="already holds"):
        E.apply_slab_moe_env({"STRATA_SLAB_MOE_STORE_KB": "300"}, argparse.Namespace(prefill_slab=2048, prefill_moe_store=480), tree)
    env = {"STRATA_SLAB_MOE_STORE_KB": "300"}                                          # without the flag the environment's stays (probes)
    E.apply_slab_moe_env(env, argparse.Namespace(prefill_slab=2048), tree)
    assert env["STRATA_SLAB_MOE_STORE_KB"] == "300"
    assert E.entry(["--serve", "--backend", "fake", "--prefill-moe-store", "480"]) == 2      # no --prefill-moe slab (the fake backend: no re-exec)
    assert E.entry(["--serve", "--backend", "fake", "--prefill-moe", "slab", "--prefill-moe-store", "-1"]) == 2
    slab = types.SimpleNamespace(STATS={"calls": 3, "forms": [512, 2048], "overflows": 0},
                                 STORE_VIEWS=[{"rows": 2048, "n": 330}, {"rows": 512, "n": 168}])
    info = D.prefill_moe_info({"QWEN38_SLAB_MOE": "slab.moe:routed_partial", "STRATA_SLAB_MOE_STORE_KB": "480"}, {"slab.moe": slab})
    assert info["prefill_moe_store"] == "480" and info["prefill_moe_store_n"] == "512:168/2048:330"


def test_the_run_config_takes_the_store_by_default_on_the_packed_slab_moe():
    a = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab="2048,1024,512", prefill_moe="slab", prefill_moe_store=480)["args"]
    assert a[a.index("--prefill-moe-store") + 1] == "480"
    assert "--prefill-moe-store" not in M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab="2048", prefill_moe="slab")["args"]
    with pytest.raises(SystemExit, match="--prefill-moe slab"):
        M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab="2048", prefill_moe_store=480)
    assert M.STORE_KB_DEFAULT == 480


def test_the_run_config_passes_it_through():
    a = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab="2048,1024,512", prefill_moe="slab")["args"]
    assert a[a.index("--prefill-moe") + 1] == "slab"
    assert "--prefill-moe" not in M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache")["args"]
    with pytest.raises(SystemExit):
        M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab=None, prefill_moe="slab")


def test_the_run_config_uses_the_slab_paths_records_or_only_reports(tmp_path, monkeypatch):
    tree = tmp_path / "tt-metal-p1"
    (tree / "ttnn" / "ttnn").mkdir(parents=True)
    (tree / "ttnn" / "ttnn" / "_ttnn.so").write_bytes(b"")
    (tree / "python_env").mkdir()
    monkeypatch.setattr(M, "PATCHED_TT_METAL", tree)
    pack = tmp_path / "pack"
    pack.mkdir()
    monkeypatch.setattr(M, "DATA", tmp_path)
    (tmp_path / "ref").mkdir()
    mtp_rec = tmp_path / "ref" / "pack-q2_0-resident-mtp-greedy-records.jsonl"
    mtp_rec.write_text("{}\n")
    out = tmp_path / "cfg.json"
    base = ["--tokenizer", "/t", "--profile", "tt-quietbox-2", "--pack", str(pack), "--cache-root", str(tmp_path / "c"), "--log", str(tmp_path / "l" / "e.log"),
            "--out", str(out), "--decode", "resident-mtp"]
    args = lambda: json.loads(out.read_text())["args"]  # noqa: E731
    M.main(base)                                                                     # the demo MoE: the decode path's records, required
    assert "--prefill-moe" not in args() and args()[args().index("--replay-gate") + 1] == "require"
    M.main([*base, "--prefill-moe", "slab"])                                         # no slab records yet: the same records, only reported
    a = args()
    assert a[a.index("--prefill-moe") + 1] == "slab" and a[a.index("--replay-records") + 1] == str(mtp_rec)
    assert a[a.index("--replay-gate") + 1] == "report" and a[a.index("--prefill-slab") + 1] == "2048,1024,512"
    slab_rec = tmp_path / "ref" / "pack-q2_0-resident-mtp-slabmoe-greedy-records.jsonl"
    slab_rec.write_text("{}\n")
    assert M.pack_records_default("Q2_0", tmp_path, decode="resident-mtp", prefill_moe="slab") == slab_rec
    M.main([*base, "--prefill-moe", "slab"])                                         # the slab path's own records: required
    a = args()
    assert a[a.index("--replay-records") + 1] == str(slab_rec) and a[a.index("--replay-gate") + 1] == "require"
    assert a[a.index("--prefill-moe-store") + 1] == str(M.STORE_KB_DEFAULT)         # B'1's store: the default on the packed slab MoE
    M.main([*base, "--prefill-moe", "slab", "--prefill-moe-store", "0"])
    assert "--prefill-moe-store" not in args()
    M.main([*base, "--prefill-moe", "slab", "--prefill-moe-store", "300"])
    assert args()[args().index("--prefill-moe-store") + 1] == "300"
    M.main([*base, "--prefill-moe", "slab", "--expert-layout", "column"])            # the column layout's bound is smaller: off by default
    assert "--prefill-moe-store" not in args()
    with pytest.raises(SystemExit):
        M.main([*base, "--prefill-moe", "slab", "--tt-metal", "pinned"])             # the pinned tree has no hook
    with pytest.raises(SystemExit):
        M.main([*base, "--prefill-moe", "slab", "--prefill-slab", "0"])


class SlabModule(types.ModuleType):
    class SlabMoeOverflow(RuntimeError):
        pass

    def __init__(self):
        super().__init__("slab.moe")
        self.checks = []
        self.STATS = {"calls": 3, "forms": [2048], "overflows": 0}

    def check_overflows(self, raise_new=True):
        self.checks.append(raise_new)


def test_the_check_runs_only_with_the_slab_moe(monkeypatch):
    slab = SlabModule()
    D.check_prefill_moe(True, {"QWEN38_SLAB_MOE": "slab.moe:routed_partial"}, {"slab.moe": slab})
    D.check_prefill_moe(False, {"QWEN38_SLAB_MOE": "slab.moe:routed_partial"}, {"slab.moe": slab})
    D.check_prefill_moe(True, {}, {"slab.moe": slab})                                    # the demo's MoE: nothing to read
    D.check_prefill_moe(True, {"QWEN38_SLAB_MOE": "slab.moe_tap:routed_partial"}, {"slab.moe": slab})   # slab_check's tap
    D.check_prefill_moe(True, {"QWEN38_SLAB_MOE": "slab.moe:routed_partial"}, {})       # not loaded yet: nothing ran
    assert slab.checks == [True, False]
    assert D.prefill_moe_info({"QWEN38_SLAB_MOE": "slab.moe:routed_partial"}, {"slab.moe": slab})["prefill_moe_overflows"] == "0"
    assert D.is_moe_overflow(slab.SlabMoeOverflow("x"), {"slab.moe": slab}) and not D.is_moe_overflow(RuntimeError("x"), {"slab.moe": slab})


def test_the_engine_session_checks_after_every_prefill(monkeypatch):
    calls = []

    class Base:
        committed = []

        def _prefill_chunked(self, token_ids, following_token, should_stop, vision=None, *, between_chunks=None, event_rows=None, **kw):
            calls.append("prefill")
            return "result"
    monkeypatch.setattr(D, "check_prefill_moe", lambda raise_new=True: calls.append(("check", raise_new)))
    cls = D._engine_session_class(types.SimpleNamespace(Qwen38ChatSession=Base), types.SimpleNamespace(alignment_steps=lambda a, b: 0))
    assert cls()._prefill_chunked([1, 2, 3], 4, lambda: None) == "result" and calls == ["prefill", ("check", True)]


def test_an_overflow_fails_the_request_and_the_session_serves_the_next(monkeypatch):
    sys.path.insert(0, str(ROOT / "tt" / "tests"))
    from test_engine_demo import FakeSession, Hk, backend, req
    slab = SlabModule()
    monkeypatch.setitem(sys.modules, "slab.moe", slab)

    class Session(FakeSession):
        resets = 0

        def complete(self, ids, *a, **k):
            if self.fail is not None:
                self.poisoned = True                                   # the demo marks the session on any error (qwen38_chat_session.py:1698-1700)
                err, self.fail = self.fail, None
                raise err
            return super().complete(ids, *a, **k)

        def reset(self):
            self.resets += 1
            self.committed = []

    s = Session(script=[5, 6], fail=slab.SlabMoeOverflow("the slab MoE's dispatch overflowed 1 time(s) in this prefill"))
    b, rt = backend(s)
    logs = []
    b.start(logs.append)
    with pytest.raises(slab.SlabMoeOverflow):
        b.generate(req(), Hk())
    assert s.poisoned is False and s.resets == 1 and b._unclean is False and any("the session is reset" in m for m in logs)
    hk = Hk()
    assert b.generate(req(), hk).finish == "length" and hk.tokens == [5, 6]   # the next request is served
    b.close()
    assert rt.closed is False
