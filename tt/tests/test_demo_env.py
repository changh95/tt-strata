"""tt/serve/demo_env.py: the environment and command lines for the demo's own entry points on the host's profile (ADR-017). Device-free."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "serve"))
import demo_env as D  # noqa: E402

CK, CR = Path("/ck"), Path("/cr")
QB2 = "tt-quietbox-2"
HP = D.H.get(QB2)


def test_env_selects_the_profiles_chips_and_its_own_descriptor(tmp_path):
    e = D.env(tmp_path / "c", tmp_path / "r", HP)
    assert e["TT_VISIBLE_DEVICES"] == "0,1,2,3" and "TT_CHIP_LEASE_ID" not in e      # the demo compares TT_VISIBLE_DEVICES with the profile
    assert "QWEN38_HARDWARE_PROFILE_TABLE" not in e and e["TT_METAL_TRACE_ALLOC_TRACKING"] == "1"          # the demo's public table, unchanged
    assert e["TT_MESH_GRAPH_DESC_PATH"] == str(D.TT_METAL / D.DEMO_TESTS.replace("tests", "tools") / "qb2_p300_1x4_line_mesh_graph_descriptor.textproto")
    assert D.env(tmp_path / "c", tmp_path / "r", HP, mesh_descriptor=Path("/m.textproto"))["TT_MESH_GRAPH_DESC_PATH"] == "/m.textproto"
    assert e["PYTHONPATH"].split(":")[0] == str(D.TT_METAL) and str(ROOT / "tt" / "engine") in e["PYTHONPATH"]
    assert e["PYTHONPATH"].split(":")[1] == str(D.TT_METAL / "ttnn")             # the tree's ttnn before the venv's editable install
    assert int(e["TT_METAL_OPERATION_TIMEOUT_SECONDS"]) > 0                          # a hung operation must raise
    assert e["TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES"] == "0"                      # no pinned uploads (docs/incidents/2026-12-02.md)
    assert e["PYTHONDONTWRITEBYTECODE"] == "1" and e["PYTHONNOUSERSITE"] == "1"


@pytest.mark.parametrize("mode, expect, absent", [
    ("validate", ["--validate-only"], ["--prepare-only", "--acceptance"]),
    ("prepare", ["--prepare-only"], ["--validate-only", "--acceptance"]),
    ("acceptance", ["--acceptance-prompts", "--require-json-96", "--acceptance-only"], ["--prepare-only", "--validate-only", "--acceptance"]),
])
def test_server_args_per_mode(mode, expect, absent, tmp_path):
    a = D.server_args(QB2, CK, CR, tmp_path, mode)
    assert all(x in a for x in expect) and not any(x in a for x in absent)
    assert a[a.index("--hardware-profile") + 1] == QB2 and a[a.index("--allocated-context") + 1] == "32768"
    assert "--mtp" not in a                                                           # M1: speculative decoding off
    assert a[a.index("--component-cache-root") + 1] == "/cr/caches/c32768-tt-quietbox-2/components"


@pytest.mark.slow                                             # starts the demo's interpreter (ttnn import): about 1.3 s each
@pytest.mark.parametrize("mode", ["validate", "prepare", "acceptance"])
def test_every_mode_parses_with_the_demos_own_argument_parser(mode, tmp_path):
    """The first acceptance run died in the demo's parser (`--acceptance` does not exist): our options were never checked against it. Runs where the pinned demo is built."""
    import json
    import os
    import subprocess
    py = D.TT_METAL / "python_env" / "bin" / "python"
    if not py.exists():                                       # not find_spec("ttnn"): another test may have put the checkout on sys.path
        pytest.skip("the pinned tt-metal checkout is not built here (no python_env)")
    argv = D.server_args(QB2, CK, CR, tmp_path, mode, stage_limit=2 if mode == "prepare" else None)
    code = ("import json, sys\n"
            "from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_server as s\n"
            "p = s._parser(); p.allow_abbrev = False       # an abbreviation that works today is an ambiguity tomorrow\n"
            "a = p.parse_args(json.loads(sys.argv[1]))\n"
            "print(json.dumps({'profile': a.hardware_profile, 'mtp': a.mtp, 'only': a.acceptance_only, 'require': a.require_json_96, 'prompts': str(a.acceptance_prompts)}))\n")
    env = dict(os.environ, PYTHONNOUSERSITE="1", TT_METAL_HOME=str(D.TT_METAL), PYTHONPATH=f"{D.TT_METAL}:{ROOT / 'tt' / 'engine'}")
    r = subprocess.run([str(py), "-c", code, json.dumps(argv)], capture_output=True, text=True, timeout=300, env=env, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr[-800:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["profile"] == QB2 and out["mtp"] is None
    if mode == "acceptance":
        assert out["only"] and out["require"] and out["prompts"] == str(D.ACCEPTANCE_RECORDS)


def test_stage_limit_only_with_prepare(tmp_path):
    a = D.server_args(QB2, CK, CR, tmp_path, "prepare", stage_limit=2)
    assert a[a.index("--bf4-stage-limit") + 1] == "2"
    assert "--bf4-stage-limit" not in D.server_args(QB2, CK, CR, tmp_path, "validate", stage_limit=2)
    with pytest.raises(ValueError):
        D.server_args(QB2, CK, CR, tmp_path, "serve")


def test_command_is_taskset_env_then_the_demos_python_and_refuses_unknown_profiles(tmp_path):
    argv, e, run_dir = D.command(QB2, "validate", CK, tmp_path / "cr", cpus=[1, 2, 9, 10])
    assert argv[:4] == ["taskset", "-c", "1,2,9,10", "env"]
    assert argv[argv.index("-m") + 1] == D.SERVER and argv[argv.index("-m") - 1].endswith("python_env/bin/python")
    assert any(x.startswith("TT_MESH_GRAPH_DESC_PATH=") for x in argv) and "TT_VISIBLE_DEVICES=0,1,2,3" in argv
    assert str(run_dir).startswith(str(tmp_path / "cr" / "runs"))
    assert D.command(QB2, "validate", CK, tmp_path / "cr")[0][0] == "env"                # no CPUs given: no taskset
    with pytest.raises(D.H.HostError):
        D.command("tray2-41-45-46-47", "validate", CK, tmp_path)                       # a Galaxy line: not a profile of these hosts


def test_pytest_mode_runs_the_demos_device_tests_with_the_mesh_and_checkpoint_variables(tmp_path):
    argv, e, run_dir = D.pytest_command(QB2, ["test_gr_device.py", "test_gdn_tp.py::test_x[0-1]"], CK, tmp_path / "cr", extra=["-k", "rows"])
    assert argv[0] == "env" and argv[argv.index("-m") + 1] == "pytest" and argv[argv.index("-m") - 1].endswith("python_env/bin/python")
    assert "QWEN38_FUSED_DEVICE_TEST=1" in argv and "QWEN38_CHECKPOINT=/ck" in argv
    assert f"QWEN38_CACHE_ROOT={tmp_path / 'cr'}" in argv                                           # the demo harness looks for the BF4 cache under <root>/caches/bf4-experts
    assert "TT_VISIBLE_DEVICES=0,1,2,3" in argv
    files = [x for x in argv if "/qwen38_flash_next/tests/" in x]
    assert files == [f"{D.TT_METAL}/{D.DEMO_TESTS}/test_gr_device.py", f"{D.TT_METAL}/{D.DEMO_TESTS}/test_gdn_tp.py::test_x[0-1]"]
    assert "-x" in argv and "no:cacheprovider" in argv and argv[-2:] == ["-k", "rows"]
    assert str(run_dir).startswith(str(tmp_path / "cr" / "runs"))
    for bad in ([], ["../x.py"], ["test_x.py; rm"], ["conftest.py"]):
        with pytest.raises(ValueError):
            D.pytest_command(QB2, bad, CK, tmp_path)
    with pytest.raises(D.H.HostError):
        D.pytest_command("tray2-41-42-46-45", ["test_gr_device.py"], CK, tmp_path)


def test_pytest_mode_on_the_command_line_prints_one_command_and_refuses_quant_store(tmp_path, capsys):
    assert D.main(["--profile", QB2, "--mode", "pytest", "--tests", "test_gr_device.py", "--cache-root", str(tmp_path), "--mkdirs"]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and "test_gr_device.py" in out and (tmp_path / "jit-cache").is_dir()
    # a value that starts with "--" must be given as --pytest-args=VALUE (argparse reads the other form as a new option): tt/tools/run_demo_tests.sh does
    assert D.main(["--profile", QB2, "--mode", "pytest", "--tests", "test_gr_device.py", "--cache-root", str(tmp_path), "--pytest-args=--maxfail=100 -k rows"]) == 0
    assert capsys.readouterr().out.split()[-3:] == ["--maxfail=100", "-k", "rows"]
    assert "--pytest-args=\"$DEMO_PYTEST_ARGS\"" in (ROOT / "tt" / "tools" / "run_demo_tests.sh").read_text()
    with pytest.raises(SystemExit):
        D.main(["--profile", QB2, "--mode", "pytest", "--tests", "test_gr_device.py", "--quant-store", "/q/x"])


def test_a_quant_store_gets_its_own_bf4_cache_root_the_wrapper_entry_and_the_env_variable(tmp_path):
    store = Path("/q/gptq-bf4-v1-071b0d29")
    plain = D.server_args(QB2, CK, CR, tmp_path, "prepare")
    quant = D.server_args(QB2, CK, CR, tmp_path, "prepare", quant_store=store)
    assert plain[plain.index("--routed-bf4-scratch-root") + 1] == "/cr/caches/bf4-experts"
    assert quant[quant.index("--routed-bf4-scratch-root") + 1] == "/cr/caches/bf4-experts-gptq-bf4-v1-071b0d29"           # the demo's cache key does not contain the weights
    argv, e, _ = D.command(QB2, "prepare", CK, tmp_path / "cr", quant_store=store)
    assert argv[argv.index("-m") + 1] == "engine_quant_server" and e["STRATA_QUANT_STORE"] == str(store) and f"STRATA_QUANT_STORE={store}" in argv
    argv, e, _ = D.command(QB2, "acceptance", CK, tmp_path / "cr")
    assert argv[argv.index("-m") + 1] == D.SERVER and "STRATA_QUANT_STORE" not in e
    with pytest.raises(ValueError, match="prepare and acceptance"):
        D.command(QB2, "validate", CK, tmp_path / "cr", quant_store=store)
    D.make_dirs(tmp_path / "cr", tmp_path / "run", QB2, 32768, store)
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
