"""The engine's `--fabric line|ring` (owner 2026-12-05: the ring in serving; tt/engine/engine_fabric.py): the switch, what it sets before ttnn
is imported and what it refuses, the open's preset and restore, the wrap check, INFO, and the run-config generator's records and default.
Device-free (the open itself on fakes: test_engine_resident_e2e.py)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "engine"))
sys.path.insert(0, str(ROOT / "tt" / "tools"))
sys.path.insert(0, str(ROOT / "tt" / "serve"))
import engine_fabric as F  # noqa: E402
import engine_main as E  # noqa: E402
import engine_resident as R  # noqa: E402
import make_run_config as M  # noqa: E402


def ring_tree(tmp_path, patched=True, built_after=True):
    """A tt-metal tree with mesh_graph.cpp (the patch's mark or not) and a libtt_metal.so built after it or before."""
    tree = tmp_path / "tt-metal-p1"
    src, lib = tree / F.MESH_GRAPH_CPP, tree / F.LIBTT_METAL
    src.parent.mkdir(parents=True)
    lib.parent.mkdir(parents=True)
    src.write_text(f"// {F.RING_PATCH_MARK}: ...\n" if patched else "// the pin's\n")
    lib.write_bytes(b"")
    t = time.time()
    os.utime(src, (t - 100, t - 100))
    os.utime(lib, (t, t) if built_after else (t - 200, t - 200))
    return tree


# ---- engine_fabric --------------------------------------------------------------------------------------------------------------------------
def test_the_mode_and_the_ring_descriptor():
    assert F.mode(SimpleNamespace()) == "line" and F.mode(SimpleNamespace(fabric=None)) == "line"
    assert F.mode(SimpleNamespace(fabric="ring")) == "ring"
    with pytest.raises(F.FabricConfigError):
        F.mode(SimpleNamespace(fabric="torus"))
    assert F.RING_DESCRIPTOR == ROOT / "tt" / "serve" / "ring-1x4-2links.textproto" and F.RING_DESCRIPTOR.is_file()
    assert "dim_types: [ LINE, RING ]" in F.RING_DESCRIPTOR.read_text()


def test_the_ring_needs_the_patch_built(tmp_path):
    assert F.ring_built(ring_tree(tmp_path / "a")) is None
    assert "lacks tt/patches/p1-fabric-ring" in F.ring_built(ring_tree(tmp_path / "b", patched=False))
    assert "built before the patch" in F.ring_built(ring_tree(tmp_path / "c", built_after=False))
    assert "FileNotFoundError" in F.ring_built(tmp_path / "nowhere")


def test_the_mesh_descriptor_and_the_residents_variable():
    assert F.mesh_descriptor("line", None) is None and F.mesh_descriptor("line", "/x.textproto") == "/x.textproto"
    assert F.mesh_descriptor("ring", None) == str(F.RING_DESCRIPTOR) == F.mesh_descriptor("ring", str(F.RING_DESCRIPTOR))
    with pytest.raises(F.FabricConfigError, match="disagrees"):
        F.mesh_descriptor("ring", "/x.textproto")
    assert F.resident_ring_env("ring") == {"RESIDENT_FABRIC_RING": "1"} and F.resident_ring_env("line") == {"RESIDENT_FABRIC_RING": "0"}
    assert R.resident_env(40, {}, mode="resident-mtp", fabric="ring")["RESIDENT_FABRIC_RING"] == "1"
    with pytest.raises(R.ResidentConfigError, match="RESIDENT_FABRIC_RING"):            # a run whose env says ring on the line is refused
        R.apply_resident_env({"RESIDENT_FABRIC_RING": "1"}, 40, "resident-mtp")
    env = {}
    R.apply_resident_env(env, 40, "resident-mtp", fabric="ring")
    assert env["RESIDENT_FABRIC_RING"] == "1"


def test_preset_swaps_only_the_config_and_restore_gives_the_demos_back():
    calls = []
    ttnn = SimpleNamespace(FabricConfig=SimpleNamespace(FABRIC_1D_RING="RING"), set_fabric_config=lambda **kw: calls.append(kw))
    demo = {"config": "LINE", "reliability_mode": "STRICT_INIT", "fabric_tensix_config": "DISABLED"}
    sess = SimpleNamespace(FABRIC_CONFIG=demo)
    assert F.preset(ttnn, sess, "line") is None and calls == [] and sess.FABRIC_CONFIG is demo
    saved = F.preset(ttnn, sess, "ring")
    assert saved is demo and calls == [dict(demo, config="RING")] and sess.FABRIC_CONFIG == dict(demo, config="RING")
    F.restore(sess, saved)
    assert sess.FABRIC_CONFIG is demo
    F.restore(sess, None)
    assert sess.FABRIC_CONFIG is demo


def test_the_wrap_check_and_info():
    F.require_wrap(None, None, "line", wired=lambda t, m: False)                       # the line asks nothing
    F.require_wrap(None, None, "ring", wired=lambda t, m: True)
    with pytest.raises(F.FabricConfigError, match="not neighbours"):
        F.require_wrap(None, None, "ring", wired=lambda t, m: False)
    env = {"TT_MESH_GRAPH_DESC_PATH": str(F.RING_DESCRIPTOR)}
    assert F.info(SimpleNamespace(get_fabric_config=lambda: "FabricConfig.FABRIC_1D_RING"), "ring", env) == {
        "fabric": "FABRIC_1D_RING", "mesh_descriptor": "ring-1x4-2links.textproto"}
    assert F.info(SimpleNamespace(), "line", {}) == {"fabric": "FABRIC_1D", "mesh_descriptor": "profile"}
    assert F.info(SimpleNamespace(get_fabric_config=lambda: 1 / 0), "ring", {})["fabric"] == "FABRIC_1D_RING"


def test_wrap_wired_uses_the_residents_guard():
    rd = SimpleNamespace(**{d: d for d in "NESW"})
    ring = {0: {"E": [1], "W": [3]}, 1: {"E": [2], "W": [0]}, 2: {"E": [3], "W": [1]}, 3: {"E": [0], "W": [2]}}
    exp = SimpleNamespace(RoutingDirection=rd, get_chip_neighbors=lambda node, d: {0: ring[node.chip_id].get(d, [])})
    ttnn = SimpleNamespace(MeshCoordinate=lambda r, c: (r, c), _ttnn=SimpleNamespace(multi_device=SimpleNamespace(experimental=exp)))
    mesh = SimpleNamespace(get_fabric_node_id=lambda coord: SimpleNamespace(chip_id=coord[1], mesh_id=0))
    assert F.wrap_wired(ttnn, mesh)
    ring[3] = {"W": [2]}
    assert not F.wrap_wired(ttnn, mesh)


# ---- engine_main ----------------------------------------------------------------------------------------------------------------------------
def test_the_switch_and_its_default():
    assert E.build_parser().parse_args(["--serve"]).fabric == "line"
    assert E.build_parser().parse_args(["--serve", "--fabric", "ring"]).fabric == "ring"
    with pytest.raises(SystemExit):
        E.build_parser().parse_args(["--serve", "--fabric", "torus"])


def _environment(monkeypatch, tmp_path, **kw):
    env = {}
    monkeypatch.setattr(E.os, "environ", env)
    monkeypatch.delitem(sys.modules, "ttnn", raising=False)
    saved = list(sys.path)
    try:
        base = dict(hardware_profile="tt-quietbox-2", cache_root=str(tmp_path), mesh_descriptor=None, decode="resident-mtp", resident_kcb_kb=40,
                    prefill_slab=None, prefill_moe="demo", prefill_qsa="demo")
        E.demo_environment(argparse.Namespace(**dict(base, **kw)))
    finally:
        sys.path[:] = saved
    return env


def test_the_ring_exports_its_descriptor_and_the_residents_variable(tmp_path, monkeypatch):
    monkeypatch.setattr(E.engine_fabric, "ring_built", lambda tree: None)
    env = _environment(monkeypatch, tmp_path, fabric="ring")
    assert env["TT_MESH_GRAPH_DESC_PATH"] == str(F.RING_DESCRIPTOR) and env["RESIDENT_FABRIC_RING"] == "1"
    env = _environment(monkeypatch, tmp_path / "line", fabric="line")
    assert env["TT_MESH_GRAPH_DESC_PATH"].endswith("qb2_p300_1x4_line_mesh_graph_descriptor.textproto") and env["RESIDENT_FABRIC_RING"] == "0"
    env = _environment(monkeypatch, tmp_path / "none")                                   # (callers that build their own namespace: the line)
    assert env["RESIDENT_FABRIC_RING"] == "0"


def test_the_ring_is_refused_without_the_patch_or_with_another_descriptor(tmp_path, monkeypatch):
    monkeypatch.setattr(E.engine_fabric, "ring_built", lambda tree: f"{tree} lacks tt/patches/p1-fabric-ring")
    with pytest.raises(SystemExit, match="p1-fabric-ring"):
        _environment(monkeypatch, tmp_path, fabric="ring")
    monkeypatch.setattr(E.engine_fabric, "ring_built", lambda tree: None)
    with pytest.raises(SystemExit, match="disagrees"):
        _environment(monkeypatch, tmp_path / "b", fabric="ring", mesh_descriptor=str(tmp_path / "other.textproto"))


# ---- make_run_config --------------------------------------------------------------------------------------------------------------------------
def test_the_run_config_names_the_ring_only():
    a = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", fabric="ring")["args"]
    assert a[a.index("--fabric") + 1] == "ring"
    assert "--fabric" not in M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache")["args"]
    assert M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", fabric="line") == M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache")
    with pytest.raises(SystemExit):
        M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", fabric="torus")


def test_the_run_config_takes_the_rings_own_records_and_flips_only_with_them(tmp_path, monkeypatch):
    tree = ring_tree(tmp_path)
    (tree / "ttnn" / "ttnn").mkdir(parents=True)
    (tree / "ttnn" / "ttnn" / "_ttnn.so").write_bytes(b"")
    (tree / "python_env").mkdir()
    monkeypatch.setattr(M, "PATCHED_TT_METAL", tree)
    pack = tmp_path / "pack"
    pack.mkdir()
    monkeypatch.setattr(M, "DATA", tmp_path)
    (tmp_path / "ref").mkdir()
    for name in ("pack-q2_0-resident-mtp-greedy-records.jsonl", "pack-q2_0-resident-mtp-slabmoe-greedy-records.jsonl",
                 "pack-q2_0-resident-mtp-slabmoe-slabqsa-greedy-records.jsonl"):
        (tmp_path / "ref" / name).write_text("{}\n")
    line_rec = tmp_path / "ref" / "pack-q2_0-resident-mtp-slabmoe-slabqsa-greedy-records.jsonl"
    out = tmp_path / "cfg.json"
    base = ["--tokenizer", "/t", "--profile", "tt-quietbox-2", "--pack", str(pack), "--cache-root", str(tmp_path / "c"), "--log", str(tmp_path / "l" / "e.log"),
            "--out", str(out), "--resident-kcb-kb", "40"]
    args = lambda: json.loads(out.read_text())["args"]  # noqa: E731
    M.main(base)                                                         # today's serving: the line, its records required
    serving = out.read_text()
    a = args()
    assert "--fabric" not in a and a[a.index("--replay-records") + 1] == str(line_rec) and a[a.index("--replay-gate") + 1] == "require"
    M.main([*base, "--fabric", "line"])                                  # asked for the line: the same file
    assert out.read_text() == serving
    M.main([*base, "--fabric", "ring"])                                  # no ring records yet: the line's, only reported
    a = args()
    assert a[a.index("--fabric") + 1] == "ring" and a[a.index("--replay-records") + 1] == str(line_rec)
    assert a[a.index("--replay-gate") + 1] == "report" and a[a.index("--prefill-qsa") + 1] == "slab"
    ring_rec = tmp_path / "ref" / "pack-q2_0-resident-mtp-slabmoe-slabqsa-ring-greedy-records.jsonl"
    ring_rec.write_text("{}\n")
    assert M.pack_records_default("Q2_0", tmp_path, decode="resident-mtp", prefill_moe="slab", prefill_qsa="slab", fabric="ring") == ring_rec
    M.main(base)                                                         # its own records exist: the default, required
    a = args()
    assert a[a.index("--fabric") + 1] == "ring" and a[a.index("--replay-records") + 1] == str(ring_rec)
    assert a[a.index("--replay-gate") + 1] == "require"
    M.main([*base, "--fabric", "line"])                                  # asked for the line: today's file again
    assert out.read_text() == serving
    os.utime(tree / F.LIBTT_METAL, (time.time() - 1000, time.time() - 1000))          # a rebuild without the patch: the default is the line
    M.main(base)
    assert out.read_text() == serving
    with pytest.raises(SystemExit):
        M.main([*base, "--fabric", "ring"])
    with pytest.raises(SystemExit):
        M.main([*base, "--fabric", "ring", "--tt-metal", "pinned"])
