"""tt/tools/engine_smoke.py against the fake backend: the driver's own logic (start, STOP, errors, QUIT) without a device."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "tt" / "tools" / "engine_smoke.py"
ENGINE = ROOT / "tt" / "engine" / "strata-tt-engine"
sys.path.insert(0, str(ROOT / "tt" / "tools"))
import paths  # noqa: E402

RECORDS = paths.DATA / "ref" / "records.jsonl"


def fake_records(tmp_path) -> Path:
    """The three records the phases read, in the format of Ref A's records (name, prompt_tokens, prompt + 96 greedy ids). The ids are not
    the fake engine's tokens, so a test that compares streams with the record sees a mismatch, as it should."""
    path = tmp_path / "records.jsonl"
    with open(path, "w") as f:
        for k, name in enumerate(("acceptance-json", "acceptance-chat", "acceptance-document")):
            prompt = [1000 + 37 * k + i for i in range(40)]
            f.write(json.dumps({"name": name, "prompt_tokens": len(prompt), "ids": prompt + [5000 + i for i in range(96)]}) + "\n")
    return path


def run_smoke(tmp_path, phases, extra_args=()):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"exe": str(ENGINE), "args": ["--backend", "fake", "--fake-token-ms", "20", *extra_args], "cwd": str(tmp_path)}))
    out = tmp_path / "report.json"
    records = RECORDS if RECORDS.exists() else fake_records(tmp_path)
    r = subprocess.run([sys.executable, str(SMOKE), "--config", str(cfg), "--out", str(out), "--phases", phases, "--ready-timeout", "30", "--records", str(records)],
                       capture_output=True, text=True, timeout=120)
    return r, json.loads(out.read_text()) if out.exists() else None


@pytest.mark.slow                                             # a whole smoke run against the fake engine
def test_start_stop_errors_and_quit_against_the_fake_engine(tmp_path):
    r, report = run_smoke(tmp_path, "start,stop,errors,quit")
    assert report is not None, r.stdout[-800:] + r.stderr[-800:]
    assert report["ok"], json.dumps(report["phases"], indent=1)[:1500]
    assert {"start", "stop", "errors", "quit"} <= set(report["phases"])
    stop = report["phases"]["stop"]["checks"]
    assert stop[0]["finish"] == "cancel" and stop[0]["stop_to_done_s"] < 5.0       # STOP after 5 tokens ends the request with cancel


def test_device_holders_reads_the_fd_links_of_proc(tmp_path):
    """Without a lease, 'the chips are free again' means no process holds a /dev/tenstorrent node: a fake /proc with one holder and one non-holder."""
    sys.path.insert(0, str(ROOT / "tt" / "tools"))
    import engine_smoke
    for pid, target in (("4242", "/dev/tenstorrent/2"), ("77", "/dev/null")):
        fd = tmp_path / pid / "fd"
        fd.mkdir(parents=True)
        (fd / "3").symlink_to(target)
    (tmp_path / "self").mkdir()
    assert engine_smoke.device_holders(proc=tmp_path) == [4242]
    assert engine_smoke.device_holders(dev_dir="/dev/other", proc=tmp_path) == []


def test_chips_free_ignores_holders_from_before_the_engine(monkeypatch):
    """A fake-engine smoke beside a device job (a queue's script holds /dev/tenstorrent): the job's hold is not the engine's to release, so
    the quit / sigterm phases' "chips free" check counts only new holders. With none before (a device run's case), any holder fails it."""
    sys.path.insert(0, str(ROOT / "tt" / "tools"))
    import engine_smoke
    held = [[4242], [4242], [4242, 77]]
    monkeypatch.setattr(engine_smoke, "device_holders", lambda: held.pop(0))
    assert engine_smoke.chips_free(frozenset([4242])) is True
    assert engine_smoke.chips_free() is False
    assert engine_smoke.chips_free(frozenset([4242])) is False             # a new holder: the engine's (or its child's) hold


@pytest.mark.slow                                             # a whole smoke run against the fake engine
def test_bitexact_phase_checks_fresh_prefills_against_each_other(tmp_path):
    """With the fake engine (deterministic, no prefix reuse of its own) the runs are identical to each other but are not the CPU record: the two checks that do not need the record pass."""
    r, report = run_smoke(tmp_path, "start,bitexact,quit")
    checks = report["phases"]["bitexact"]["checks"]
    assert checks[0]["json_runs_identical"] is True and checks[0]["equals_cpu_record"] is False
    assert checks[1]["ok"] is True and checks[1]["chat_runs_identical"] is True


@pytest.mark.slow                                             # a whole smoke run against the fake engine
def test_a_wrong_answer_is_reported_as_a_failure(tmp_path):
    """The fake engine does not produce the CPU record's tokens, so the greedy phase must fail and the exit code must say so."""
    r, report = run_smoke(tmp_path, "start,greedy,quit")
    assert r.returncode == 1 and report["ok"] is False and report["phases"]["greedy"]["ok"] is False


@pytest.mark.slow
def test_an_engine_that_never_says_ready_is_a_failure_not_a_hang(tmp_path):
    r, report = run_smoke(tmp_path, "start", extra_args=("--fake-start-s", "600"))
    assert r.returncode == 1 and report["phases"]["start"]["ok"] is False


def test_the_ready_context_follows_the_allocated_context():
    import engine_smoke as S
    assert S.ready_context("READY 131008 stop") == 131008 and S.ready_context("READY x stop") is None and S.ready_context(None) is None
    demo = ["--backend", "demo", "--allocated-context", "131072"]
    assert S.expected_ready_context(demo) == 131008                       # the demo keeps 64 tokens back (tt/engine/engine_demo.py)
    assert S.expected_ready_context(["--backend", "demo"]) == 32704 and S.expected_ready_context(["--backend", "fake"]) == 32704
