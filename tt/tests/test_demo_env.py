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


def test_pytest_mode_runs_the_demos_device_tests_with_the_mesh_and_checkpoint_variables(tmp_path):
    argv, e, run_dir = D.pytest_command("tray2-41-45-46-47", ["test_gr_device.py", "test_gdn_tp.py::test_x[0-1]"], CK, tmp_path / "cr", extra=["-k", "rows"])
    assert argv[0] == "env" and argv[argv.index("-m") + 1] == "pytest" and argv[argv.index("-m") - 1].endswith("python_env/bin/python")
    assert "QWEN38_FUSED_DEVICE_TEST=1" in argv and "QWEN38_CHECKPOINT=/ck" in argv
    assert not any(x.startswith("TT_VISIBLE_DEVICES=") for x in argv)                                # only `chip run` sets it
    files = [x for x in argv if "/qwen38_flash_next/tests/" in x]
    assert files == [f"{D.TT_METAL}/{D.DEMO_TESTS}/test_gr_device.py", f"{D.TT_METAL}/{D.DEMO_TESTS}/test_gdn_tp.py::test_x[0-1]"]
    assert "-x" in argv and "no:cacheprovider" in argv and argv[-2:] == ["-k", "rows"]
    assert str(run_dir).startswith(str(tmp_path / "cr" / "runs"))
    for bad in ([], ["../x.py"], ["test_x.py; rm"], ["conftest.py"]):
        with pytest.raises(ValueError):
            D.pytest_command("tray2-41-45-46-47", bad, CK, tmp_path)
    with pytest.raises(ValueError):
        D.pytest_command("tray2-41-42-46-45", ["test_gr_device.py"], CK, tmp_path)                  # a ring


def test_pytest_mode_on_the_command_line_prints_one_command_and_refuses_quant_store(tmp_path, capsys):
    assert D.main(["--line", "tray2-41-45-46-47", "--mode", "pytest", "--tests", "test_gr_device.py", "--cache-root", str(tmp_path), "--mkdirs"]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and "test_gr_device.py" in out and (tmp_path / "jit-cache").is_dir()
    # a value that starts with "--" must be given as --pytest-args=VALUE (argparse reads the other form as a new option): tt/tools/run_demo_tests.sh does
    assert D.main(["--line", "tray2-41-45-46-47", "--mode", "pytest", "--tests", "test_gr_device.py", "--cache-root", str(tmp_path), "--pytest-args=--maxfail=100 -k rows"]) == 0
    assert capsys.readouterr().out.split()[-3:] == ["--maxfail=100", "-k", "rows"]
    assert "--pytest-args=\"$DEMO_PYTEST_ARGS\"" in (ROOT / "tt" / "tools" / "run_demo_tests.sh").read_text()
    with pytest.raises(SystemExit):
        D.main(["--line", "tray2-41-45-46-47", "--mode", "pytest", "--tests", "test_gr_device.py", "--quant-store", "/q/x"])


def test_a_quant_store_gets_its_own_bf4_cache_root_the_wrapper_entry_and_the_env_variable(tmp_path):
    store = Path("/q/gptq-bf4-v1-071b0d29")
    plain = D.server_args("tray2-41-45-46-47", CK, CR, tmp_path, "prepare")
    quant = D.server_args("tray2-41-45-46-47", CK, CR, tmp_path, "prepare", quant_store=store)
    assert plain[plain.index("--routed-bf4-scratch-root") + 1] == "/cr/caches/bf4-experts"
    assert quant[quant.index("--routed-bf4-scratch-root") + 1] == "/cr/caches/bf4-experts-gptq-bf4-v1-071b0d29"           # the demo's cache key does not contain the weights
    argv, e, _ = D.command("tray2-41-45-46-47", "prepare", CK, tmp_path / "cr", quant_store=store)
    assert argv[argv.index("-m") + 1] == "engine_quant_server" and e["STRATA_QUANT_STORE"] == str(store) and f"STRATA_QUANT_STORE={store}" in argv
    argv, e, _ = D.command("tray2-41-45-46-47", "acceptance", CK, tmp_path / "cr")
    assert argv[argv.index("-m") + 1] == D.SERVER and "STRATA_QUANT_STORE" not in e
    with pytest.raises(ValueError, match="prepare and acceptance"):
        D.command("tray2-41-45-46-47", "validate", CK, tmp_path / "cr", quant_store=store)
    D.make_dirs(tmp_path / "cr", tmp_path / "run", "tray2-41-45-46-47", 32768, store)
    assert (tmp_path / "cr" / "caches" / "bf4-experts-gptq-bf4-v1-071b0d29").is_dir() and not (tmp_path / "cr" / "caches" / "bf4-experts").exists()


def test_the_wrapper_entry_refuses_to_start_without_a_store(monkeypatch):
    sys.path.insert(0, str(ROOT / "tt" / "engine"))
    import engine_quant_server as W
    monkeypatch.delenv("STRATA_QUANT_STORE", raising=False)
    with pytest.raises(SystemExit, match="STRATA_QUANT_STORE"):
        W.main()
    monkeypatch.setenv("STRATA_QUANT_STORE", "/does/not/exist")
    with pytest.raises(SystemExit, match="STRATA_QUANT_STORE"):
        W.main()
