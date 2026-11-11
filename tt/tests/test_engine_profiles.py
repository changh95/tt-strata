"""Which 4-chip lines of tray 2 the demo can open, and the profile and descriptor we give it (R15, ADR-015). Device-free."""
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
import engine_profiles as P  # noqa: E402  (tt/engine is on the path: conftest)

CHIPS = yaml.safe_load((ROOT / "tt" / "config" / "chips.yaml").read_text())


def test_the_constants_equal_chips_yaml():
    assert P.TRAY2_NODES == {c["bdf"]: c["dev"] for c in CHIPS["chips"]}
    yaml_edges = {frozenset((a, b)): n for a, b, n in CHIPS["ethernet"]}
    assert set(yaml_edges) == P.GRID_EDGES and set(yaml_edges.values()) == {P.LINKS_PER_PAIR}
    assert {c: CHIPS["outside_links"].get(c, 0) for c in P.TRAY2_NODES} == P.OUTSIDE_LINKS


def test_induced_paths_only_rings_and_stars_are_out():
    assert P.line_order(["0000:45:00.0", "0000:46:00.0", "0000:47:00.0", "0000:48:00.0"]) == ["0000:45:00.0", "0000:46:00.0", "0000:47:00.0", "0000:48:00.0"]
    assert P.line_order(["0000:48:00.0", "0000:47:00.0", "0000:46:00.0", "0000:45:00.0"]) == ["0000:45:00.0", "0000:46:00.0", "0000:47:00.0", "0000:48:00.0"]
    assert P.line_order(["0000:41:00.0", "0000:42:00.0", "0000:46:00.0", "0000:45:00.0"]) is None      # a 4-cycle: a ring, not a line
    assert P.line_order(["0000:42:00.0", "0000:43:00.0", "0000:46:00.0", "0000:47:00.0"]) is None      # a 4-cycle
    assert P.line_order(["0000:42:00.0", "0000:45:00.0", "0000:46:00.0", "0000:47:00.0"]) is None      # a star around 46
    assert P.line_order(["0000:41:00.0", "0000:44:00.0", "0000:45:00.0", "0000:48:00.0"]) is None      # not connected
    assert P.line_order(["0000:41:00.0", "0000:42:00.0", "0000:43:00.0"]) is None


def test_the_minimum_is_eight_outward_links_and_four_lines_reach_it_all_with_the_x8_chip():
    lines = P.candidate_lines()
    assert len(lines) == 14
    best = [o for o in lines if P.outward_links(o) == 8]
    assert P.outward_links(lines[0]) == 8
    assert sorted(P.line_name(o) for o in best) == ["tray2-41-42-46-47", "tray2-41-45-46-47", "tray2-43-42-46-45", "tray2-43-47-46-45"]
    assert all("0000:46:00.0" in o for o in best)
    by_name = {P.line_name(o): P.outward_links(o) for o in lines}
    assert by_name["tray2-45-46-47-48"] == 10                  # row-b
    assert by_name["tray2-41-42-43-44"] == 14                  # row-a
    assert "tray2-41-42-46-45" not in by_name and "tray2-42-43-47-46" not in by_name


def test_profile_fields_follow_the_demos_rules():
    f = P.profile_fields(["0000:41:00.0", "0000:45:00.0", "0000:46:00.0", "0000:47:00.0"])
    assert f["visible_devices"] == "0000:41:00.0,0000:45:00.0,0000:46:00.0,0000:47:00.0"       # sorted: equals TT_VISIBLE_DEVICES from `chip exec`
    assert f["device_nodes"] == (8, 12, 13, 14) and f["ethernet_graph"] == "line" and f["system_mesh_local_shape"] == (1, 4)
    assert f["route"] is None and f["route_nodes"] is None and f["tested"] is False
    assert f["bdfs"] == {8: "0000:41:00.0", 12: "0000:45:00.0", 13: "0000:46:00.0", 14: "0000:47:00.0"}
    with pytest.raises(ValueError):
        P.profile_fields(["0000:41:00.0", "0000:42:00.0", "0000:46:00.0", "0000:45:00.0"])


def test_visible_devices_equals_what_chip_exec_exports():
    import chiplib
    for order in P.candidate_lines():
        plan = chiplib.make_plan(["true"], chips=[",".join(order)], cfg_dir=None)
        env = chiplib.build_env({}, plan["bdfs"], "x")
        assert env["TT_VISIBLE_DEVICES"] == P.profile_fields(order)["visible_devices"]
        assert sorted(plan["nodes"]) == sorted(str(P.TRAY2_NODES[c]) for c in order)


def test_build_table_uses_the_profile_class_and_adds_row_b():
    made = {}

    class Fake:
        def __init__(self, **kw):
            made.update({kw["partition"]: kw})

    table = P.build_table(Fake, max_outward=8)
    assert sorted(table) == ["tray2-41-42-46-47", "tray2-41-45-46-47", "tray2-43-42-46-45", "tray2-43-47-46-45", "tray2-45-46-47-48"]


def test_the_real_table_is_built_on_first_access_so_importing_the_module_never_imports_ttnn():
    """Found by the device-recipe review: demo_env imports this module before the TT_METAL_* variables are set, and the table's import of the demo's profile class pulls in ttnn, which reads them once."""
    import importlib.util
    import subprocess
    code = ("import sys; sys.path.insert(0, %r); import engine_profiles as P; "
            "assert 'HARDWARE_PROFILES' not in vars(P) and 'ttnn' not in sys.modules, 'imported eagerly'; "
            "t = P.HARDWARE_PROFILES; assert 'HARDWARE_PROFILES' in vars(P) and P.HARDWARE_PROFILES is t; print(len(t))") % str(ROOT / "tt" / "engine")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-600:]
    n = int(r.stdout.strip().splitlines()[-1])
    assert (n > 0) == (importlib.util.find_spec("ttnn") is not None)         # outside the demo's interpreter the real table is empty; inside it has the five lines
    with pytest.raises(AttributeError):
        P.no_such_name


def test_the_descriptor_is_a_1x4_line_with_two_links_per_pair():
    text = (ROOT / "tt" / "serve" / "line-1x4-2links.textproto").read_text()
    body = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    assert re.search(r"dims:\s*\[\s*1,\s*4\s*\]\s*dim_types:\s*\[\s*LINE,\s*LINE\s*\]", body)
    assert re.search(r"channels\s*\{\s*count:\s*2\s+policy:\s*RELAXED\s*\}", body)
    assert 'arch: BLACKHOLE' in body and "mesh_id: 0" in body


def test_chips_yaml_lists_row_b_as_a_connected_group():
    import chiplib
    chips = CHIPS
    for name, bdfs in chips["groups"].items():
        chiplib.check_connected(sorted(bdfs), chips)
