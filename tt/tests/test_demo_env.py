"""tt/serve/demo_env.py: the environment and command lines for the demo's own entry points on a leased line. Device-free."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "serve"))
import demo_env as D  # noqa: E402

CK, CR = Path("/ck"), Path("/cr")


def test_env_never_selects_chips_and_names_our_profiles_and_descriptor(tmp_path):
    e = D.env(tmp_path / "c", tmp_path / "r")
    assert "TT_VISIBLE_DEVICES" not in e and "TT_CHIP_LEASE_ID" not in e          # only `chip run|exec` sets them
    assert e["QWEN38_HARDWARE_PROFILE_TABLE"] == "engine_profiles" and e["TT_METAL_TRACE_ALLOC_TRACKING"] == "1"
    assert Path(e["TT_MESH_GRAPH_DESC_PATH"]).exists() and e["TT_MESH_GRAPH_DESC_PATH"].endswith("line-1x4-2links.textproto")
    assert e["PYTHONPATH"].split(":")[0] == str(D.TT_METAL) and str(ROOT / "tt" / "engine") in e["PYTHONPATH"]
    assert int(e["TT_METAL_OPERATION_TIMEOUT_SECONDS"]) > 0                          # a hung operation must raise
    assert e["PYTHONDONTWRITEBYTECODE"] == "1" and e["PYTHONNOUSERSITE"] == "1"


@pytest.mark.parametrize("mode, expect, absent", [
    ("validate", ["--validate-only"], ["--prepare-only", "--acceptance"]),
    ("prepare", ["--prepare-only"], ["--validate-only", "--acceptance"]),
    ("acceptance", ["--acceptance", "--require-json-96", "--acceptance-only"], ["--prepare-only", "--validate-only"]),
])
def test_server_args_per_mode(mode, expect, absent, tmp_path):
    a = D.server_args("tray2-41-45-46-47", CK, CR, tmp_path, mode)
    assert all(x in a for x in expect) and not any(x in a for x in absent)
    assert a[a.index("--hardware-profile") + 1] == "tray2-41-45-46-47" and a[a.index("--allocated-context") + 1] == "32768"
    assert "--mtp" not in a                                                           # M1: speculative decoding off
    assert a[a.index("--component-cache-root") + 1] == "/cr/caches/c32768-tray2-41-45-46-47/components"


def test_stage_limit_only_with_prepare(tmp_path):
    a = D.server_args("tray2-41-45-46-47", CK, CR, tmp_path, "prepare", stage_limit=2)
    assert a[a.index("--bf4-stage-limit") + 1] == "2"
    assert "--bf4-stage-limit" not in D.server_args("tray2-41-45-46-47", CK, CR, tmp_path, "validate", stage_limit=2)
    with pytest.raises(ValueError):
        D.server_args("tray2-41-45-46-47", CK, CR, tmp_path, "serve")


def test_command_is_env_then_the_demos_python_and_refuses_unknown_lines(tmp_path):
    argv, e, run_dir = D.command("tray2-41-45-46-47", "validate", CK, tmp_path / "cr")
    assert argv[0] == "env" and argv[argv.index("-m") + 1] == D.SERVER and argv[argv.index("-m") - 1].endswith("python_env/bin/python")
    assert any(x.startswith("TT_MESH_GRAPH_DESC_PATH=") for x in argv) and not any(x.startswith("TT_VISIBLE_DEVICES=") for x in argv)
    assert str(run_dir).startswith(str(tmp_path / "cr" / "runs"))
    with pytest.raises(ValueError):
        D.command("tray2-41-42-46-45", "validate", CK, tmp_path)                       # a ring
