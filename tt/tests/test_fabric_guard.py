"""The resident hubs' fabric check (tt/resident/qwen36_resident/fabric_guard.py), its use in model.py and fake_mesh.py, resident_bench's
STRATA_MESH_DESCRIPTOR, and tt/patches/p1-fabric-ring. Device-free; no ttnn import."""
import os
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "resident"))
from qwen36_resident import fabric_guard as G  # noqa: E402

import host_profiles as H  # noqa: E402
import resident_bench as RB  # noqa: E402

PATCH_DIR = ROOT / "tt" / "patches" / "p1-fabric-ring"
P1_TREE = Path(os.environ.get("STRATA_TT_METAL") or ROOT.parent / "strata-deps" / "tt-metal").parent / "tt-metal-p1"   # (the patch's base)
ANCHOR = "            effective_fabric_type = get_fabric_type(mesh_fabric_config, is_ubb_galaxy);\n"


def test_the_hubs_take_a_1d_fabric_only():
    assert G.check_hub_fabric("FabricConfig.FABRIC_1D", 4, False) == "FABRIC_1D"
    assert G.check_hub_fabric("FABRIC_1D_RING", 4, False) == "FABRIC_1D_RING"          # the line's routes exist on a ring fabric
    for cfg in ("FabricConfig.FABRIC_2D", "FabricConfig.FABRIC_2D_TORUS_X", "FABRIC_2D_TORUS_Y", "FABRIC_2D_TORUS_XY",
                "FABRIC_1D_NEIGHBOR_EXCHANGE", "CUSTOM"):
        with pytest.raises(G.FabricGuardError, match="1D packet headers"):
            G.check_hub_fabric(cfg, 4, False)
    assert G.check_hub_fabric("FabricConfig.FABRIC_2D", 1, False) == "FABRIC_2D"        # one chip: no hub exchange
    assert G.check_hub_fabric("FabricConfig.DISABLED", 4, True) == "DISABLED"           # a host-only fake mesh


def test_the_ring_mode_needs_fabric_1d_ring_with_its_wrap():
    asked = []
    with pytest.raises(G.FabricGuardError, match="must be open with FABRIC_1D_RING"):
        G.check_hub_fabric("FABRIC_1D", 4, True, lambda: asked.append(1) or True)
    assert asked == []
    with pytest.raises(G.FabricGuardError, match="tt/patches/p1-fabric-ring"):
        G.check_hub_fabric("FABRIC_1D_RING", 4, True, lambda: False)
    assert G.check_hub_fabric("FABRIC_1D_RING", 4, True, lambda: True) == "FABRIC_1D_RING"
    assert G.check_hub_fabric("FABRIC_1D_RING", 4, False, lambda: asked.append(1) or False) == "FABRIC_1D_RING"
    assert asked == []                                                                     # the wrap is asked for the ring mode only


def _fake_ttnn(neighbours: dict):
    """A stand-in for the two ttnn queries wrap_wired makes: {chip: {direction: [chips]}} of mesh 0."""
    rd = types.SimpleNamespace(**{d: d for d in "NESW"})
    exp = types.SimpleNamespace(RoutingDirection=rd, get_chip_neighbors=lambda node, d: {0: neighbours.get(node.chip_id, {}).get(d, [])})
    ttnn = types.SimpleNamespace(MeshCoordinate=lambda r, c: (r, c), _ttnn=types.SimpleNamespace(multi_device=types.SimpleNamespace(experimental=exp)))
    mesh = types.SimpleNamespace(get_fabric_node_id=lambda coord: types.SimpleNamespace(chip_id=coord[1], mesh_id=0))
    return ttnn, mesh


def test_wrap_wired_reads_the_last_chips_neighbours():
    line = {0: {"E": [1, 1]}, 1: {"E": [2, 2], "W": [0, 0]}, 2: {"E": [3, 3], "W": [1, 1]}, 3: {"W": [2, 2]}}
    ring = {**line, 0: {"E": [1, 1], "W": [3, 3]}, 3: {"E": [0, 0], "W": [2, 2]}}
    assert not G.wrap_wired(*_fake_ttnn(line), 4)
    assert G.wrap_wired(*_fake_ttnn(ring), 4)


def test_model_checks_the_fabric_before_the_hubs_connections():
    model = (ROOT / "tt/resident/qwen36_resident/model.py").read_text()
    call = model.index("fabric_guard.check_hub_fabric(ttnn.get_fabric_config(), n, FABRIC_RING,")
    assert "from qwen36_resident import fabric_guard" in model
    assert call < model.index("self.hub_links = 1") < model.index("ttnn.setup_fabric_connection(")


def test_the_fake_mesh_answers_the_check():
    fake = (ROOT / "tt/resident/fake_mesh.py").read_text()
    assert 'patch(ttnn, "get_fabric_config", lambda: ttnn.FabricConfig.FABRIC_1D_RING if model_mod.FABRIC_RING else ttnn.FabricConfig.FABRIC_1D)' in fake
    assert 'patch(model_mod.fabric_guard, "wrap_wired", lambda *a, **kw: True)' in fake


def test_resident_bench_takes_another_mesh_descriptor(tmp_path, monkeypatch):
    monkeypatch.setattr(RB.H, "detect", lambda: H.get("tt-quietbox-2"))
    profile_own = RB.environment(tmp_path, environ={})["TT_MESH_GRAPH_DESC_PATH"]
    assert profile_own.endswith(H.get("tt-quietbox-2").mesh_descriptor)
    ring = ROOT / "tt/serve/ring-1x4-2links.textproto"
    assert RB.environment(tmp_path, environ={"STRATA_MESH_DESCRIPTOR": str(ring)})["TT_MESH_GRAPH_DESC_PATH"] == str(ring.resolve())
    with pytest.raises(SystemExit, match="not a file"):
        RB.environment(tmp_path, environ={"STRATA_MESH_DESCRIPTOR": str(tmp_path / "missing.textproto")})


def test_the_patch_adds_one_condition_after_get_fabric_type():
    patches = sorted(PATCH_DIR.glob("0001-*.patch"))
    assert len(patches) == 1 and patches[0].name in (PATCH_DIR / "README.md").read_text().replace("0001-*.patch", patches[0].name)
    text = patches[0].read_text().split("\n-- \n", 1)[0]                                # (the diff, not the signature after it)
    assert re.findall(r"^diff --git a/(\S+) b/", text, re.M) == ["tt_metal/fabric/mesh_graph.cpp"]
    added = [l[1:] for l in text.splitlines() if l.startswith("+") and not l.startswith("+++")]
    removed = [l for l in text.splitlines() if l.startswith("-") and not l.startswith("---")]
    code = [l.strip() for l in added if not l.strip().startswith("//")]
    assert removed == [] and code == ["if (mesh_fabric_config == FabricConfig::FABRIC_1D_RING && !is_ubb_galaxy) {",
                                      "effective_fabric_type = mgd_fabric_type;", "}"]
    assert " " + ANCHOR.rstrip("\n") in text.splitlines()                              # the context line it follows


@pytest.mark.skipif(not (P1_TREE / "tt_metal/fabric/mesh_graph.cpp").exists(), reason="the p1 worktree is not on this host")
def test_the_p1_tree_has_the_line_the_patch_follows():
    src = (P1_TREE / "tt_metal/fabric/mesh_graph.cpp").read_text()
    assert src.count(ANCHOR) == 1
