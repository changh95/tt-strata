"""tt/tools/chip exec: the process-replacing launcher for programs that another program starts and stops (ADR-015). Device-free: stand-in nodes."""
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from test_chip_lib import CHIP, TOOLS, cfg, chip, runs  # noqa: F401  (cfg is a fixture)

X8 = "0000:46:00.0"


def _popen(cfg_dir, *args, **kw):
    return subprocess.Popen([sys.executable, str(CHIP), "--config-dir", str(cfg_dir), *args], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _wait(cond, seconds=15.0):
    t = time.monotonic() + seconds
    while time.monotonic() < t:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_exec_keeps_the_pid_of_the_process_that_was_started(cfg):
    p = _popen(cfg, "exec", "--chips", X8, "--", sys.executable, "-c", "import os; print(os.getpid())")
    out, err = p.communicate(timeout=60)
    assert p.returncode == 0, err
    assert int(out.strip()) == p.pid          # no fork, no waiting launcher: the engine is the exe process


def test_exec_sets_the_environment_and_shows_only_the_leased_node(cfg):
    code = "import os,sys; print(os.environ['TT_VISIBLE_DEVICES'], os.environ.get('TT_CHIP_LEASE_ID','-'), sorted(os.listdir(sys.argv[1])))"
    dev_dir = json.loads(chip(cfg, "plan", "--chips", X8, "--", "true").stdout)["dev_dir"]
    r = chip(cfg, "exec", "--chips", X8, "--", sys.executable, "-c", code, dev_dir)
    assert r.returncode == 0, r.stderr
    visible, lease, nodes = r.stdout.strip().split(" ", 2)
    assert visible == X8 and lease != "-" and nodes == "['13']"


def test_exec_writes_a_start_line_and_the_command_writes_the_end_line(cfg):
    code = textwrap.dedent(f"""
        import sys; sys.path.insert(0, {str(TOOLS)!r})
        import chiplib
        print(chiplib.record_end(0, {{"tokens": 7}}))
    """)
    r = chip(cfg, "exec", "--chips", X8, "--note", "unit", "--", sys.executable, "-c", code)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "True"
    lines = runs(cfg)
    assert [x["event"] for x in lines] == ["start", "end"]
    start, end = lines
    assert start["exec"] is True and start["bdfs"] == [X8] and start["note"] == "unit" and start["sandbox"] is True
    assert end["lease_id"] == start["lease_id"] and end["rc"] == 0 and end["tokens"] == 7 and end["wall_s"] >= 0


def test_record_end_is_a_no_op_outside_chip_exec(monkeypatch, tmp_path):
    sys.path.insert(0, str(TOOLS))
    import chiplib
    for k in ("TT_CHIP_RUNS_JSONL", "TT_CHIP_T0", "TT_CHIP_LEASE_ID"):
        monkeypatch.delenv(k, raising=False)
    assert chiplib.record_end(0) is False


def test_exec_lease_is_held_while_the_command_runs_and_freed_when_it_is_killed(cfg):
    p = _popen(cfg, "exec", "--chips", X8, "--", "sleep", "60")
    try:
        # the start line is written after the lease is taken and before the exec; polling the lease itself would race with it
        assert _wait(lambda: any(x.get("event") == "start" for x in runs(cfg))), "exec did not start"
        # the same chip cannot be leased while the exec'd command lives
        r = chip(cfg, "run", "--chips", X8, "--", "true")
        assert r.returncode != 0 and "busy" in r.stderr, r.stderr
        os.kill(p.pid, signal.SIGKILL)
        p.wait(timeout=10)
        assert _wait(lambda: chip(cfg, "run", "--chips", X8, "--", "true").returncode == 0)   # freed by the kernel, no cleanup code ran
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def test_exec_command_dies_with_its_parent_when_pdeathsig_was_set(cfg, tmp_path):
    """The Strata server starts the exe with PR_SET_PDEATHSIG=SIGKILL (serve/lifeline.py:85-93, 289-292). Through unshare + exec it must still apply."""
    helper = tmp_path / "parent.py"
    helper.write_text(textwrap.dedent(f"""
        import ctypes, os, signal, subprocess, sys, time
        libc = ctypes.CDLL(None, use_errno=True)
        def pre():
            libc.prctl(1, signal.SIGKILL, 0, 0, 0)       # PR_SET_PDEATHSIG
        p = subprocess.Popen([sys.executable, {str(CHIP)!r}, "--config-dir", {str(cfg)!r}, "exec", "--chips", {X8!r}, "--", "sleep", "60"],
                             preexec_fn=pre)
        print(p.pid, flush=True)
        time.sleep(120)
    """))
    parent = subprocess.Popen([sys.executable, str(helper)], text=True, stdout=subprocess.PIPE)
    child = int(parent.stdout.readline())
    try:
        assert _wait(lambda: Path(f"/proc/{child}/cmdline").exists() and b"sleep" in Path(f"/proc/{child}/cmdline").read_bytes())
        parent.kill()
        parent.wait(timeout=10)
        assert _wait(lambda: not _alive(child), 10), "the exec'd command survived the death of its parent"
    finally:
        for pid in (child,):
            if _alive(pid):
                os.kill(pid, signal.SIGKILL)
        if parent.poll() is None:
            parent.kill()


def test_exec_command_not_found_releases_the_lease_and_logs_the_end(cfg):
    r = chip(cfg, "exec", "--chips", X8, "--", "/nonexistent/engine")
    assert r.returncode == 127 and "not found" in r.stderr
    assert chip(cfg, "run", "--chips", X8, "--", "true").returncode == 0
    ev = [x.get("event") for x in runs(cfg)]
    assert ev[:2] == ["start", "end"]


def test_exec_refuses_what_run_refuses_and_has_no_timeout(cfg):
    assert chip(cfg, "exec", "--chips", "0000:01:00.0", "--", "true").returncode != 0
    assert chip(cfg, "exec", "--chips", X8, "--timeout", "5", "--", "true").returncode != 0      # argparse: unknown option
    assert chip(cfg, "exec", "--chips", X8, "--", "tt-smi", "-r").returncode != 0               # the command guard applies
    assert runs(cfg) == []                                                                       # nothing started, nothing logged
