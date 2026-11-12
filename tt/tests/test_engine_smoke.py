"""tt/tools/engine_smoke.py against the fake backend: the driver's own logic (start, STOP, errors, QUIT) without a device."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "tt" / "tools" / "engine_smoke.py"
ENGINE = ROOT / "tt" / "engine" / "strata-tt-engine"
RECORDS = Path("/home/ttuser/experiments/strata-data/ref/records.jsonl")


def run_smoke(tmp_path, phases, extra_args=()):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"exe": str(ENGINE), "args": ["--backend", "fake", "--fake-token-ms", "20", *extra_args], "cwd": str(tmp_path)}))
    out = tmp_path / "report.json"
    r = subprocess.run([sys.executable, str(SMOKE), "--config", str(cfg), "--out", str(out), "--phases", phases, "--ready-timeout", "30"],
                       capture_output=True, text=True, timeout=120)
    return r, json.loads(out.read_text()) if out.exists() else None


@pytest.mark.skipif(not RECORDS.exists(), reason="the demo's records are not on this machine")
def test_start_stop_errors_and_quit_against_the_fake_engine(tmp_path):
    r, report = run_smoke(tmp_path, "start,stop,errors,quit")
    assert report is not None, r.stdout[-800:] + r.stderr[-800:]
    assert report["ok"], json.dumps(report["phases"], indent=1)[:1500]
    assert {"start", "stop", "errors", "quit"} <= set(report["phases"])
    stop = report["phases"]["stop"]["checks"]
    assert stop[0]["finish"] == "cancel" and stop[0]["stop_to_done_s"] < 5.0       # STOP after 5 tokens ends the request with cancel


def test_chip_list_parser_reads_the_state_column_not_the_link_width():
    """The first device smoke read column 4 ("x1") for the state, so the chips were never 'free'. Real `chip list` rows, including a busy one and the x8 chip."""
    sys.path.insert(0, str(ROOT / "tt" / "tools"))
    import engine_smoke
    text = ("dev  bdf           link     state\n"
            "  8  0000:41:00.0  Gen5 x1  free\n"
            "  9  0000:42:00.0  Gen5 x1  BUSY: lease 1a2b by strata-tt-engine pid 4242\n"
            " 13  0000:46:00.0  Gen5 x8  free  (x8)\n"
            " 14  0000:47:00.0  Gen5 x1  BUSY: lease c0ffee  (x8)\n")
    s = engine_smoke.parse_chip_list(text)
    assert s["0000:41:00.0"] == "free" and s["0000:46:00.0"] == "free"
    assert s["0000:42:00.0"].startswith("BUSY") and s["0000:47:00.0"].startswith("BUSY") and len(s) == 4
    live = engine_smoke.parse_chip_list(subprocess.run([str(ROOT / "tt" / "tools" / "chip"), "list"], capture_output=True, text=True).stdout)
    assert len(live) == 8 and set(live.values()) <= {"free"} | {v for v in live.values() if v.startswith("BUSY")}      # all eight rows of the real tool parse


@pytest.mark.skipif(not RECORDS.exists(), reason="the demo's records are not on this machine")
def test_bitexact_phase_checks_fresh_prefills_against_each_other(tmp_path):
    """With the fake engine (deterministic, no prefix reuse of its own) the runs are identical to each other but are not the CPU record: the two checks that do not need the record pass."""
    r, report = run_smoke(tmp_path, "start,bitexact,quit")
    checks = report["phases"]["bitexact"]["checks"]
    assert checks[0]["json_runs_identical"] is True and checks[0]["equals_cpu_record"] is False
    assert checks[1]["ok"] is True and checks[1]["chat_runs_identical"] is True


def test_a_wrong_answer_is_reported_as_a_failure(tmp_path):
    """The fake engine does not produce the CPU record's tokens, so the greedy phase must fail and the exit code must say so."""
    if not RECORDS.exists():
        pytest.skip("the demo's records are not on this machine")
    r, report = run_smoke(tmp_path, "start,greedy,quit")
    assert r.returncode == 1 and report["ok"] is False and report["phases"]["greedy"]["ok"] is False


def test_an_engine_that_never_says_ready_is_a_failure_not_a_hang(tmp_path):
    r, report = run_smoke(tmp_path, "start", extra_args=("--fake-start-s", "600"))
    assert r.returncode == 1 and report["phases"]["start"]["ok"] is False
