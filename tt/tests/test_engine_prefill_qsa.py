"""The engine's `--prefill-qsa slab` (P1 RP3a step (c), docs/tt/prefill-rp3-qsa.md): the switch, what it sets before ttnn is imported and
what it refuses, its INFO pairs, and the run-config generator's records for it (with and without the slab MoE); and the refusal of
`--prefill-indexer blocks` (docs/tt/prefill-rp3-qsa.md §8) wherever the QSA hook is not ours. Device-free."""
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
    qsa_py = tmp_path / "tree" / E.DEMO_QSA_PY
    qsa_py.parent.mkdir(parents=True)
    qsa_py.write_text("def slab_qsa_hook(environ):\n    pass\n" if hook else "def other():\n    pass\n")
    return tmp_path / "tree"


def test_the_switch_and_its_default():
    assert E.build_parser().parse_args(["--serve"]).prefill_qsa == "demo"
    assert E.build_parser().parse_args(["--serve", "--prefill-qsa", "slab"]).prefill_qsa == "slab"
    with pytest.raises(SystemExit):
        E.build_parser().parse_args(["--serve", "--prefill-qsa", "fast"])


def test_slab_sets_the_hook_and_puts_tt_last_on_the_path(tmp_path):
    saved = list(sys.path)
    try:
        tt_dir = str(ROOT / "tt")
        while tt_dir in sys.path:
            sys.path.remove(tt_dir)
        env = {}
        E.apply_slab_qsa_env(env, argparse.Namespace(prefill_slab=(2048, 1024, 512)), demo_tree(tmp_path))
        assert env == {"QWEN38_SLAB_QSA": "slab.qsa:attention_rows"} and sys.path[-1] == tt_dir
        env = {"QWEN38_SLAB_QSA": "slab.qsa:attention_rows"}                        # the same value (a run-config's env): taken over
        E.apply_slab_qsa_env(env, argparse.Namespace(prefill_slab=2048), tmp_path / "tree")
    finally:
        sys.path[:] = saved


def test_slab_is_refused_without_slabs_without_the_hook_or_with_another_function(tmp_path):
    tree = demo_tree(tmp_path)
    with pytest.raises(SystemExit, match="--prefill-slab"):
        E.apply_slab_qsa_env({}, argparse.Namespace(prefill_slab=None), tree)
    with pytest.raises(SystemExit, match="p1-slab-qsa"):
        E.apply_slab_qsa_env({}, argparse.Namespace(prefill_slab=2048), tmp_path / "nowhere")
    with pytest.raises(SystemExit, match="p1-slab-qsa"):
        E.apply_slab_qsa_env({}, argparse.Namespace(prefill_slab=2048), demo_tree(tmp_path / "old", hook=False))
    with pytest.raises(SystemExit, match="already holds"):
        E.apply_slab_qsa_env({"QWEN38_SLAB_QSA": "slab.qsa_tap:attention_rows"}, argparse.Namespace(prefill_slab=2048), tree)


def test_the_demo_environment_applies_it_next_to_the_slab_moe(tmp_path, monkeypatch):
    env, seen = {}, []
    monkeypatch.setattr(E.os, "environ", env)
    monkeypatch.delitem(sys.modules, "ttnn", raising=False)
    monkeypatch.setattr(E, "apply_slab_qsa_env", lambda environ, ns, tree: seen.append(("qsa", environ is env, tree)))
    monkeypatch.setattr(E, "apply_slab_moe_env", lambda environ, ns, tree: seen.append(("moe", environ is env, tree)))
    saved = list(sys.path)
    try:
        base = dict(hardware_profile="tt-quietbox-2", cache_root=str(tmp_path), mesh_descriptor=None, decode="demo", prefill_slab=2048)
        E.demo_environment(argparse.Namespace(**base, prefill_moe="slab", prefill_qsa="slab"))
        tree = Path(env["TT_METAL_HOME"])
        assert seen == [("moe", True, tree), ("qsa", True, tree)]
        seen.clear()
        E.demo_environment(argparse.Namespace(**base, prefill_moe="demo", prefill_qsa="demo"))
        E.demo_environment(argparse.Namespace(**base))                         # (callers that build their own namespace)
        assert seen == []
    finally:
        sys.path[:] = saved


def both_hooks_tree(tmp_path, compact=True, name="both"):
    """A demo tree with both hooks (tt/patches/p1-slab-qsa, p1-slab-indexer 0001) and, with `compact`, the compact selection (0002)."""
    qsa_py = tmp_path / name / E.DEMO_QSA_PY
    qsa_py.parent.mkdir(parents=True)
    qsa_py.write_text("def slab_qsa_hook(environ):\n    pass\n\n\ndef slab_indexer_hook(environ):\n    pass\n"
                      + ("\n\nclass SlabSparseBlocks:\n    pass\n" if compact else ""))
    return tmp_path / name


def test_the_blocks_selection_is_refused_unless_the_qsa_hook_is_ours(tmp_path):
    """--prefill-indexer blocks gives the selection as block ids (the demo's compact form, tt/patches/p1-slab-indexer 0002), which only
    tt-strata's QSA kernel reads: the engine refuses it at start-up with any other QSA path (the demo's sparse_sdpa, slab_check's tap,
    another function) and on a tree without the compact form."""
    tree = both_hooks_tree(tmp_path)

    def ns(qsa):
        return argparse.Namespace(prefill_slab=2048, prefill_qsa=qsa, prefill_indexer="blocks")
    ours = {"QWEN38_SLAB_QSA": "slab.qsa:attention_rows"}
    with pytest.raises(SystemExit, match="--prefill-qsa slab"):                      # the demo's QSA
        E.apply_slab_indexer_env({}, ns("demo"), tree)
    with pytest.raises(SystemExit, match="--prefill-qsa slab"):                      # ours asked, the environment names the tap
        E.apply_slab_indexer_env({"QWEN38_SLAB_QSA": "slab.qsa_tap:attention_rows"}, ns("slab"), tree)
    with pytest.raises(SystemExit, match="--prefill-qsa slab"):                      # ours asked but not applied
        E.apply_slab_indexer_env({}, ns("slab"), tree)
    with pytest.raises(SystemExit, match="--prefill-qsa slab"):                      # the variable set by hand, the switch off
        E.apply_slab_indexer_env(dict(ours), ns("demo"), tree)
    env = dict(ours)
    E.apply_slab_indexer_env(env, ns("slab"), tree)
    assert env == {**ours, "QWEN38_SLAB_INDEXER": "slab.indexer:sparse_blocks"}
    with pytest.raises(SystemExit, match="already holds"):                           # an environment naming the index rows' hook
        E.apply_slab_indexer_env({**ours, "QWEN38_SLAB_INDEXER": "slab.indexer:sparse_indices"}, ns("slab"), tree)
    with pytest.raises(SystemExit, match="0002"):                                    # the hooks, but no compact form in the tree
        E.apply_slab_indexer_env(dict(ours), ns("slab"), both_hooks_tree(tmp_path, compact=False, name="no0002"))
    env = dict(ours)                                                                  # slab (index rows) needs no QSA of ours
    E.apply_slab_indexer_env(env, argparse.Namespace(prefill_slab=2048, prefill_qsa="demo", prefill_indexer="slab"), tree)
    assert env["QWEN38_SLAB_INDEXER"] == "slab.indexer:sparse_indices"


def test_the_demo_environment_applies_our_qsa_before_the_blocks_selection(tmp_path, monkeypatch):
    """demo_environment applies --prefill-qsa first, so the selection's check sees the QSA hook it set; without it the engine stops."""
    tree = both_hooks_tree(tmp_path)
    env: dict = {}
    monkeypatch.setattr(E.os, "environ", env)
    monkeypatch.delitem(sys.modules, "ttnn", raising=False)
    real_qsa, real_indexer = E.apply_slab_qsa_env, E.apply_slab_indexer_env
    monkeypatch.setattr(E, "apply_slab_qsa_env", lambda environ, ns, t: real_qsa(environ, ns, tree))
    monkeypatch.setattr(E, "apply_slab_indexer_env", lambda environ, ns, t: real_indexer(environ, ns, tree))
    saved = list(sys.path)
    try:
        base = dict(hardware_profile="tt-quietbox-2", cache_root=str(tmp_path), mesh_descriptor=None, decode="demo", prefill_slab=2048)
        E.demo_environment(argparse.Namespace(**base, prefill_qsa="slab", prefill_indexer="blocks"))
        assert env["QWEN38_SLAB_QSA"] == "slab.qsa:attention_rows" and env["QWEN38_SLAB_INDEXER"] == "slab.indexer:sparse_blocks"
        env.clear()
        with pytest.raises(SystemExit, match="--prefill-qsa slab"):
            E.demo_environment(argparse.Namespace(**base, prefill_qsa="demo", prefill_indexer="blocks"))
        assert "QWEN38_SLAB_INDEXER" not in env
    finally:
        sys.path[:] = saved


def test_the_run_config_refuses_the_blocks_selection_without_our_qsa():
    a = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab="2048,1024,512", prefill_qsa="slab", prefill_indexer="blocks")["args"]
    assert a[a.index("--prefill-indexer") + 1] == "blocks" and a[a.index("--prefill-qsa") + 1] == "slab"
    with pytest.raises(SystemExit, match="--prefill-qsa slab"):
        M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab="2048,1024,512", prefill_indexer="blocks")
    assert "--prefill-indexer" not in M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache")["args"]


def test_the_info_pairs():
    assert D.prefill_qsa_info({}, {}) == {"prefill_qsa": "demo"}
    slab = types.SimpleNamespace(STATS={"calls": 156, "forms": [512, 1024, 2048], "l1_queries": 156})
    assert D.prefill_qsa_info({"QWEN38_SLAB_QSA": "slab.qsa:attention_rows"}, {"slab.qsa": slab}) == {
        "prefill_qsa": "slab.qsa:attention_rows", "prefill_qsa_calls": "156", "prefill_qsa_forms": "512/1024/2048",
        "prefill_qsa_l1_queries": "156"}
    assert D.prefill_qsa_info({"QWEN38_SLAB_QSA": "slab.qsa_tap:attention_rows"}, {}) == {"prefill_qsa": "slab.qsa_tap:attention_rows"}
    slab.STATS["blocks"] = 156                                                        # --prefill-indexer blocks: the calls on block ids
    assert D.prefill_qsa_info({"QWEN38_SLAB_QSA": "slab.qsa:attention_rows"}, {"slab.qsa": slab})["prefill_qsa_blocks"] == "156"


def test_the_run_config_passes_it_through():
    a = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab="2048,1024,512", prefill_moe="slab", prefill_qsa="slab")["args"]
    assert a[a.index("--prefill-qsa") + 1] == "slab" and a[a.index("--prefill-moe") + 1] == "slab"
    assert "--prefill-qsa" not in M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache")["args"]
    with pytest.raises(SystemExit):
        M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab=None, prefill_qsa="slab")


def test_the_run_config_uses_the_paths_own_records_or_only_reports(tmp_path, monkeypatch):
    tree = tmp_path / "tt-metal-p1"
    (tree / "ttnn" / "ttnn").mkdir(parents=True)
    (tree / "ttnn" / "ttnn" / "_ttnn.so").write_bytes(b"")
    (tree / "python_env").mkdir()
    monkeypatch.setattr(M, "PATCHED_TT_METAL", tree)
    pack = tmp_path / "pack"
    pack.mkdir()
    monkeypatch.setattr(M, "DATA", tmp_path)
    (tmp_path / "ref").mkdir()
    for name in ("pack-q2_0-resident-mtp-greedy-records.jsonl", "pack-q2_0-resident-mtp-slabmoe-greedy-records.jsonl"):
        (tmp_path / "ref" / name).write_text("{}\n")
    moe_rec = tmp_path / "ref" / "pack-q2_0-resident-mtp-slabmoe-greedy-records.jsonl"
    out = tmp_path / "cfg.json"
    base = ["--tokenizer", "/t", "--profile", "tt-quietbox-2", "--pack", str(pack), "--cache-root", str(tmp_path / "c"), "--log", str(tmp_path / "l" / "e.log"),
            "--out", str(out), "--decode", "resident-mtp"]
    args = lambda: json.loads(out.read_text())["args"]  # noqa: E731
    M.main(base)                                                         # today's serving: the slab MoE with its records, the demo's QSA
    a = args()
    assert "--prefill-qsa" not in a and a[a.index("--prefill-moe") + 1] == "slab"
    assert a[a.index("--replay-records") + 1] == str(moe_rec) and a[a.index("--replay-gate") + 1] == "require"
    M.main([*base, "--prefill-qsa", "slab"])                             # no QSA records yet: the slab MoE's, only reported
    a = args()
    assert a[a.index("--prefill-qsa") + 1] == "slab" and a[a.index("--replay-records") + 1] == str(moe_rec)
    assert a[a.index("--replay-gate") + 1] == "report"
    qsa_rec = tmp_path / "ref" / "pack-q2_0-resident-mtp-slabmoe-slabqsa-greedy-records.jsonl"
    qsa_rec.write_text("{}\n")
    assert M.pack_records_default("Q2_0", tmp_path, decode="resident-mtp", prefill_moe="slab", prefill_qsa="slab") == qsa_rec
    M.main(base)                                                         # its own records exist: the default, required
    a = args()
    assert a[a.index("--prefill-qsa") + 1] == "slab" and a[a.index("--replay-records") + 1] == str(qsa_rec)
    assert a[a.index("--replay-gate") + 1] == "require"
    M.main([*base, "--prefill-qsa", "demo"])                             # asked off: back to the slab MoE's records
    a = args()
    assert "--prefill-qsa" not in a and a[a.index("--replay-records") + 1] == str(moe_rec)
    with pytest.raises(SystemExit):
        M.main([*base, "--prefill-qsa", "slab", "--tt-metal", "pinned"])  # the pinned tree has no hook


def test_the_split_switch_sets_its_variable_and_refuses_what_it_must():
    """--qsa-split on (qsa.slab option 2): STRATA_QSA_SPLIT=1 for tt/slab/qsa.py, only with --prefill-qsa slab; off refuses an environment
    that would turn it on behind the switch's back."""
    assert E.build_parser().parse_args(["--serve"]).qsa_split == "off"
    assert E.build_parser().parse_args(["--serve", "--qsa-split", "on"]).qsa_split == "on"
    env: dict = {}
    E.apply_qsa_split_env(env, argparse.Namespace(qsa_split="on", prefill_qsa="slab"))
    assert env == {"STRATA_QSA_SPLIT": "1"}
    E.apply_qsa_split_env({"STRATA_QSA_SPLIT": "1"}, argparse.Namespace(qsa_split="on", prefill_qsa="slab"))
    with pytest.raises(SystemExit, match="--prefill-qsa slab"):
        E.apply_qsa_split_env({}, argparse.Namespace(qsa_split="on", prefill_qsa="demo"))
    with pytest.raises(SystemExit, match="holds"):
        E.apply_qsa_split_env({"STRATA_QSA_SPLIT": "yes"}, argparse.Namespace(qsa_split="on", prefill_qsa="slab"))
    with pytest.raises(SystemExit, match="off"):
        E.apply_qsa_split_env({"STRATA_QSA_SPLIT": "1"}, argparse.Namespace(qsa_split="off", prefill_qsa="slab"))
    env = {}
    E.apply_qsa_split_env(env, argparse.Namespace())                     # (callers that build their own namespace: off)
    assert env == {}
    stats = types.SimpleNamespace(STATS={"calls": 3, "forms": [2048], "l1_queries": 3, "blocks": 0, "split": 3})
    assert D.prefill_qsa_info({"QWEN38_SLAB_QSA": "slab.qsa:attention_rows"}, {"slab.qsa": stats})["prefill_qsa_split"] == "3"


def test_the_run_config_takes_the_split_with_its_own_records_only(tmp_path, monkeypatch):
    tree = tmp_path / "tt-metal-p1"
    (tree / "ttnn" / "ttnn").mkdir(parents=True)
    (tree / "ttnn" / "ttnn" / "_ttnn.so").write_bytes(b"")
    (tree / "python_env").mkdir()
    monkeypatch.setattr(M, "PATCHED_TT_METAL", tree)
    pack = tmp_path / "pack"
    pack.mkdir()
    monkeypatch.setattr(M, "DATA", tmp_path)
    (tmp_path / "ref").mkdir()
    qsa_rec = tmp_path / "ref" / "pack-q2_0-resident-mtp-slabmoe-slabqsa-greedy-records.jsonl"
    for name in ("pack-q2_0-resident-mtp-slabmoe-greedy-records.jsonl", qsa_rec.name):
        (tmp_path / "ref" / name).write_text("{}\n")
    out = tmp_path / "cfg.json"
    base = ["--tokenizer", "/t", "--profile", "tt-quietbox-2", "--pack", str(pack), "--cache-root", str(tmp_path / "c"),
            "--log", str(tmp_path / "l" / "e.log"), "--out", str(out), "--decode", "resident-mtp", "--fabric", "line"]
    args = lambda: json.loads(out.read_text())["args"]  # noqa: E731
    M.main(base)                                                         # no split records: off
    a = args()
    assert "--qsa-split" not in a and a[a.index("--replay-records") + 1] == str(qsa_rec)
    M.main([*base, "--qsa-split", "on"])                                 # asked on without its records: every replay only reported
    a = args()
    assert a[a.index("--qsa-split") + 1] == "on" and a[a.index("--replay-gate") + 1] == "report"
    split_rec = tmp_path / "ref" / "pack-q2_0-resident-mtp-slabmoe-slabqsa-qsasplit-greedy-records.jsonl"
    split_rec.write_text("{}\n")
    assert M.pack_records_default("Q2_0", tmp_path, decode="resident-mtp", prefill_moe="slab", prefill_qsa="slab", qsa_split="on") == split_rec
    M.main(base)                                                         # its records exist: the default, required
    a = args()
    assert a[a.index("--qsa-split") + 1] == "on" and a[a.index("--replay-records") + 1] == str(split_rec)
    assert a[a.index("--replay-gate") + 1] == "require"
    M.main([*base, "--qsa-split", "off"])                                # asked off: the slab QSA's records
    a = args()
    assert "--qsa-split" not in a and a[a.index("--replay-records") + 1] == str(qsa_rec)
    with pytest.raises(SystemExit):
        M.main([*base, "--qsa-split", "on", "--prefill-qsa", "demo"])
    with pytest.raises(SystemExit, match="--prefill-qsa slab"):
        M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab="2048", qsa_split="on")


def test_the_run_config_defaults_to_block_ids_with_our_qsa_and_the_compact_form(tmp_path, monkeypatch):
    """--prefill-indexer's default (queue216): blocks where our QSA serves and the tree has p1-slab-indexer 0002; slab where only the
    hook is there or the QSA is the demo's; an explicit choice is kept; the records stay the combination's (bit-equal)."""
    tree = tmp_path / "tt-metal-p1"
    (tree / "ttnn" / "ttnn").mkdir(parents=True)
    (tree / "ttnn" / "ttnn" / "_ttnn.so").write_bytes(b"")
    (tree / "python_env").mkdir()
    qsa_py = tree / M.DEMO_QSA_REL
    qsa_py.parent.mkdir(parents=True)
    monkeypatch.setattr(M, "PATCHED_TT_METAL", tree)
    pack = tmp_path / "pack"
    pack.mkdir()
    monkeypatch.setattr(M, "DATA", tmp_path)
    (tmp_path / "ref").mkdir()
    qsa_rec = tmp_path / "ref" / "pack-q2_0-resident-mtp-slabmoe-slabqsa-greedy-records.jsonl"
    for name in ("pack-q2_0-resident-mtp-slabmoe-greedy-records.jsonl", qsa_rec.name):
        (tmp_path / "ref" / name).write_text("{}\n")
    out = tmp_path / "cfg.json"
    base = ["--tokenizer", "/t", "--profile", "tt-quietbox-2", "--pack", str(pack), "--cache-root", str(tmp_path / "c"),
            "--log", str(tmp_path / "l" / "e.log"), "--out", str(out), "--decode", "resident-mtp", "--fabric", "line"]

    def args(extra=()):
        M.main([*base, *extra])
        a = json.loads(out.read_text())["args"]
        return (a[a.index("--prefill-indexer") + 1] if "--prefill-indexer" in a else None), a
    qsa_py.write_text("def slab_qsa_hook(environ):\n    pass\n\n\ndef slab_indexer_hook(environ):\n    pass\n")
    assert args()[0] == "slab"                                           # the hook without 0002: index rows
    qsa_py.write_text(qsa_py.read_text() + "\n\nclass SlabSparseBlocks:\n    pass\n")
    sel, a = args()
    assert sel == "blocks" and a[a.index("--prefill-qsa") + 1] == "slab" and a[a.index("--replay-records") + 1] == str(qsa_rec)
    assert a[a.index("--replay-gate") + 1] == "require"                  # the same records as with index rows: bit-equal
    assert args(["--prefill-indexer", "slab"])[0] == "slab" and args(["--prefill-indexer", "demo"])[0] is None
    assert args(["--prefill-qsa", "demo"])[0] == "slab"                  # the demo's QSA reads index rows
    assert M.compact_in(tree) and not M.compact_in(None) and not M.compact_in(tmp_path / "nowhere")
