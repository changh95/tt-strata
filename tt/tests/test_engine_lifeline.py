"""The engine's life line (tt/engine/engine_lifeline.py): when the server dies by kill -9 the engine closes its backend (SIGTERM path) instead of dying by SIGKILL,
and it never outlives the server (a deadline kills it if the graceful end hangs). Device-free: the fake backend stands in for the mesh."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "tt" / "engine" / "strata-tt-engine"
sys.path.insert(0, str(ROOT / "tt" / "engine"))
import engine_lifeline as L  # noqa: E402

# The server's way of starting the engine (serve/lifeline.py): PR_SET_PDEATHSIG = SIGKILL set in the child before exec, from the thread that forks.
SERVER = '''
import ctypes, os, signal, subprocess, sys, time
libc = ctypes.CDLL(None)
def pre():
    libc.prctl(1, int(signal.SIGKILL), 0, 0, 0)
p = subprocess.Popen([sys.argv[1], "--serve", "--backend", "fake", *sys.argv[4:]], stdin=int(sys.argv[2]), stdout=subprocess.PIPE, stderr=open(sys.argv[3], "w"), preexec_fn=pre)
print(p.pid, flush=True)
time.sleep(600)
'''


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        return "Z" not in Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]      # a zombie is gone for this purpose
    except OSError:
        return False


def wait_gone(pid, timeout):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if not alive(pid):
            return time.monotonic() - t0
        time.sleep(0.1)
    return None


def start_server(tmp_path, *engine_args, env=None):
    """A stand-in for Strata's server with an engine child; the test holds the write end of the engine's stdin so that the pipe does not close when the server dies (that would end
    the engine by EOF and hide the signal path this file is about). Returns (server process, engine pid, stderr path, write fd)."""
    r, w = os.pipe()
    err = tmp_path / "engine.err"
    e = dict(os.environ, **(env or {}))
    server = subprocess.Popen([sys.executable, "-c", SERVER, str(ENGINE), str(r), str(err), *engine_args], pass_fds=(r,), stdout=subprocess.PIPE, text=True, env=e)
    os.close(r)
    pid = int(server.stdout.readline())
    time.sleep(2.0)                                                           # the engine is up and has installed its handlers and the parent-death signal
    return server, pid, err, w


@pytest.mark.slow
def test_deadline_kills_after_the_grace_and_not_after_cancel():
    killed = []
    d = L.Deadline(0.2, kill=lambda pid, sig: killed.append((pid, sig)))
    d.start("test")
    d.start("again")                                                           # idempotent
    time.sleep(0.6)
    assert killed == [(os.getpid(), signal.SIGKILL)]
    killed.clear()
    d2 = L.Deadline(0.3, kill=lambda pid, sig: killed.append((pid, sig)))
    d2.start("test")
    d2.cancel()
    time.sleep(0.6)
    assert killed == []
    d3 = L.Deadline(0.1, kill=lambda pid, sig: killed.append(1))
    d3.cancel()
    d3.start("after cancel")                                                   # a cancelled deadline never arms
    time.sleep(0.4)
    assert killed == []


def test_parent_death_signal_is_set_to_sigterm_in_a_child_process():
    code = f"import sys; sys.path.insert(0, {str(ROOT / 'tt' / 'engine')!r}); import engine_lifeline as L; print(L.parent_death_signal(), L.get_parent_death_signal())"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert r.stdout.split() == ["True", str(int(signal.SIGTERM))], r.stdout + r.stderr


def test_watch_parent_starts_the_deadline_and_asks_for_the_graceful_end_when_the_parent_changes():
    ppid = {"v": 100}
    sent, started = [], []

    class FakeDeadline:
        def start(self, why):
            started.append(why)

    t = L.watch_parent(FakeDeadline(), lambda m: None, interval_s=0.05, getppid=lambda: ppid["v"], kill=lambda pid, sig: sent.append((pid, sig)))
    time.sleep(0.3)
    assert started == [] and sent == []
    ppid["v"] = 1                                                              # the server died: we were re-parented
    time.sleep(0.4)
    assert started == ["server gone"] and sent == [(os.getpid(), signal.SIGTERM)]
    t.join(timeout=2)


@pytest.mark.slow
def test_server_killed_with_sigkill_the_engine_closes_its_backend_and_exits(tmp_path):
    server, pid, err, w = start_server(tmp_path)
    try:
        assert alive(pid)
        server.kill()                                                          # kill -9: the kernel would have sent the engine SIGKILL
        gone = wait_gone(pid, 15)
        assert gone is not None, "the engine outlived the server"
        text = err.read_text()
        assert "shutting down: closing the backend" in text and "fake backend closed" in text, text[-600:]      # the graceful path ran
        assert "killing this process" not in text
    finally:
        os.close(w)
        server.kill()
        if alive(pid):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.slow
def test_a_close_that_hangs_is_ended_by_the_deadline_so_the_engine_never_outlives_the_server(tmp_path):
    server, pid, err, w = start_server(tmp_path, "--fake-close-hang-s", "120", env={"TT_ENGINE_TERM_GRACE_S": "2"})
    try:
        assert alive(pid)
        server.kill()
        gone = wait_gone(pid, 20)
        assert gone is not None, "the engine outlived the server although its deadline was 2 s"
        text = err.read_text()
        assert "shutting down: closing the backend" in text and "killing this process" in text and "fake backend closed" not in text, text[-600:]      # the graceful end began, the hung close was cut off
    finally:
        os.close(w)
        server.kill()
        if alive(pid):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.slow
def test_sigterm_with_a_hanging_close_ends_with_sigkill_after_the_grace(tmp_path):
    env = dict(os.environ, TT_ENGINE_TERM_GRACE_S="2")
    p = subprocess.Popen([str(ENGINE), "--serve", "--backend", "fake", "--fake-close-hang-s", "120"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        time.sleep(2.0)
        t0 = time.monotonic()
        p.send_signal(signal.SIGTERM)
        rc = p.wait(timeout=20)
        assert rc == -signal.SIGKILL and time.monotonic() - t0 < 12
    finally:
        if p.poll() is None:
            p.kill()
