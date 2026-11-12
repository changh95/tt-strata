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
    ("acceptance", ["--acceptance-prompts", "--require-json-96", "--acceptance-only"], ["--prepare-only", "--validate-only", "--acceptance"]),
])
def test_server_args_per_mode(mode, expect, absent, tmp_path):
    a = D.server_args("tray2-41-45-46-47", CK, CR, tmp_path, mode)
    assert all(x in a for x in expect) and not any(x in a for x in absent)
    assert a[a.index("--hardware-profile") + 1] == "tray2-41-45-46-47" and a[a.index("--allocated-context") + 1] == "32768"
    assert "--mtp" not in a                                                           # M1: speculative decoding off
    assert a[a.index("--component-cache-root") + 1] == "/cr/caches/c32768-tray2-41-45-46-47/components"


@pytest.mark.parametrize("mode", ["validate", "prepare", "acceptance"])
def test_every_mode_parses_with_the_demos_own_argument_parser(mode, tmp_path):
    """The first acceptance run died in the demo's parser (`--acceptance` does not exist): our options were never checked against it. Runs where the demo imports (its interpreter, `chip run --none`)."""
    import importlib.util
    import json
    import os
    import subprocess
    if importlib.util.find_spec("ttnn") is None and not (D.TT_METAL / "ttnn").is_dir():
        pytest.skip("the demo is not available (run with the demo's python through chip run --none)")
    argv = D.server_args("tray2-41-45-46-47", CK, CR, tmp_path, mode, stage_limit=2 if mode == "prepare" else None)
    code = ("import json, sys\n"
            "from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_server as s\n"
            "p = s._parser(); p.allow_abbrev = False       # an abbreviation that works today is an ambiguity tomorrow\n"
            "a = p.parse_args(json.loads(sys.argv[1]))\n"
            "print(json.dumps({'profile': a.hardware_profile, 'mtp': a.mtp, 'only': a.acceptance_only, 'require': a.require_json_96, 'prompts': str(a.acceptance_prompts)}))\n")
    env = dict(os.environ, QWEN38_HARDWARE_PROFILE_TABLE="engine_profiles", PYTHONNOUSERSITE="1", TT_METAL_HOME=str(D.TT_METAL),
               PYTHONPATH=f"{D.TT_METAL}:{ROOT / 'tt' / 'engine'}")            # the parser lists the profiles of this table as its choices, as in the real runs
    py = D.TT_METAL / "python_env" / "bin" / "python"
    r = subprocess.run([str(py) if py.exists() else sys.executable, "-c", code, json.dumps(argv)], capture_output=True, text=True, timeout=300, env=env, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr[-800:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["profile"] == "tray2-41-45-46-47" and out["mtp"] is None
    if mode == "acceptance":
        assert out["only"] and out["require"] and out["prompts"] == str(D.ACCEPTANCE_RECORDS)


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
    assert f"QWEN38_CACHE_ROOT={tmp_path / 'cr'}" in argv                                           # the demo harness looks for the BF4 cache under <root>/caches/bf4-experts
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
