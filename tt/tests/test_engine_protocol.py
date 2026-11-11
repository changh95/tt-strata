"""The engine's protocol layer, driven through a real process (the exe shim) with the fake backend: no device, no ttnn.

Every expectation is a rule from docs/tt/protocol.md; section numbers are in the test names' docstrings.
"""
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from test_chip_lib import cfg, runs  # noqa: F401  (cfg is a fixture)

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "tt" / "engine" / "strata-tt-engine"
PROTO_LINE = re.compile(r"^(INFO .*|READY \d+ stop|RESUME \d+|PP \d+ \d+( [\d.]+){0,2}|T \d+|DONE( \S+){5,}|ERR .+)$")


class Eng:
    """One engine process; stdout lines arrive with timestamps, stderr is collected."""

    def __init__(self, *args, env=None):
        e = dict(os.environ)
        e.update({"TT_ENGINE_HEARTBEAT_S": "0.3", "TT_ENGINE_ALIVE_S": "1.5"})
        e.update(env or {})
        self.p = subprocess.Popen([str(ENGINE), "--serve", "--backend", "fake", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, bufsize=1, env=e)
        self.q: queue.Queue = queue.Queue()
        self.err: list[str] = []
        self.all: list[tuple[float, str]] = []
        threading.Thread(target=self._out, daemon=True).start()
        threading.Thread(target=lambda: [self.err.append(x) for x in self.p.stderr], daemon=True).start()
        self.ready()

    def _out(self):
        for line in self.p.stdout:
            item = (time.monotonic(), line.rstrip("\n"))
            self.all.append(item)
            self.q.put(item)
        self.q.put(None)

    def send(self, text: str):
        self.p.stdin.write(text if text.endswith("\n") else text + "\n")
        self.p.stdin.flush()

    def next(self, timeout=10.0):
        item = self.q.get(timeout=timeout)
        assert item is not None, "engine closed stdout"
        return item[1]

    def ready(self, timeout=20.0):
        while True:
            line = self.next(timeout)
            if line.startswith("READY"):
                self.ready_line = line
                return

    def until_end(self, timeout=10.0):
        """Lines up to and including the DONE or ERR of the request."""
        out = []
        while True:
            line = self.next(timeout)
            out.append(line)
            if line.startswith(("DONE", "ERR")):
                return out

    def gen(self, text, timeout=10.0):
        self.send(text)
        return self.until_end(timeout)

    def stop_engine(self, timeout=10.0):
        self.send("STOP")
        self.send("QUIT")
        return self.p.wait(timeout=timeout)

    def stderr(self):
        time.sleep(0.2)
        return "".join(self.err)


@pytest.fixture
def engines():
    made = []

    def make(*args, **kw):
        e = Eng(*args, **kw)
        made.append(e)
        return e

    yield make
    for e in made:
        if e.p.poll() is None:
            e.p.kill()
            e.p.wait()


def parse_done(line: str) -> dict:
    """The server's own parser (serve/server.py:1568-1588), minimum of fields it reads without raising."""
    f = line.split()
    d = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]), "decode_ms": float(f[4]), "finish": f[5]}
    if len(f) >= 9:
        d.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
    d["fields"] = len(f)
    return d


def tokens(lines):
    return [int(x[2:]) for x in lines if x.startswith("T ")]


# ----------------------------------------------------------------------------------------------- handshake and a request
def test_handshake_then_one_greedy_request_then_quit(engines):
    """sections 2, 4, 7: INFO, READY <ctx> stop, one T per token, one DONE with 9 tokens, QUIT ends the process and frees the backend."""
    e = engines()
    assert e.ready_line == "READY 32704 stop"
    assert e.all[0][1] == "INFO engine=0.1.59"
    lines = e.gen("GEN 5 1,2,3,4")
    assert len(tokens(lines)) == 5 and lines[-1].startswith("DONE")
    d = parse_done(lines[-1])
    assert d["generated"] == 5 and d["prompt_tokens"] == 4 and d["finish"] == "length" and d["fields"] == 9
    assert d["prompt_ms"] >= 0 and d["decode_ms"] >= 0
    assert [l for l in lines if l.startswith(("DONE", "ERR"))] == [lines[-1]]            # exactly one terminator
    assert e.stop_engine() == 0
    assert "fake backend closed" in e.stderr()


def test_same_request_gives_the_same_tokens(engines):
    e = engines()
    a = tokens(e.gen("GEN 8 5,6,7"))
    e2 = engines()
    b = tokens(e2.gen("GEN 8 5,6,7"))
    assert a == b and len(a) == 8


def test_stdout_carries_protocol_lines_only(engines):
    """section 7: a backend that prints to stdout must not reach the server's stdout pipe."""
    e = engines("--fake-noise")
    e.gen("GEN 2 1,2,3")
    e.stop_engine()
    bad = [l for _, l in e.all if not PROTO_LINE.match(l)]
    assert bad == [], bad
    err = e.stderr()
    assert "DONE 0 0 0 0 stop 0 0 0" in err and "T 7" in err          # the noise went to stderr instead


def test_eof_on_stdin_ends_the_engine(engines):
    e = engines()
    e.p.stdin.close()
    assert e.p.wait(timeout=10) == 0
    assert "fake backend closed" in e.stderr()


def test_sigterm_ends_the_engine_and_frees_the_backend(engines):
    e = engines()
    e.p.send_signal(signal.SIGTERM)
    assert e.p.wait(timeout=10) == 0
    assert "fake backend closed" in e.stderr()


# ----------------------------------------------------------------------------------------------- the stop token and RESUME
def test_the_stop_token_is_sent_as_a_T_line_and_counted(engines):
    """section 4: an engine that swallows EOS is reported as `length` by the server."""
    e = engines("--fake-eos-after", "3")
    lines = e.gen("GEN 10 1,2,3")
    t = tokens(lines)
    assert len(t) == 4 and t[-1] == 248046
    d = parse_done(lines[-1])
    assert d["generated"] == 4 and d["finish"] == "stop"


def test_resume_is_sent_once_before_everything_else_and_matches_done(engines):
    e = engines()
    first = e.gen("GEN 4 11,12,13")
    out = tokens(first)
    second = e.gen("GEN 3 " + ",".join(str(i) for i in [11, 12, 13, *out, 99]))
    assert second[0] == "RESUME 7"                                    # 3 prompt + 4 generated tokens are kept
    assert sum(1 for l in second if l.startswith("RESUME")) == 1
    assert parse_done(second[-1])["reused"] == 7
    third = e.gen("GEN 2 1,2,3")                                       # unrelated prompt: no RESUME
    assert not any(l.startswith("RESUME") for l in third)


def test_pp_lines_come_per_chunk_with_the_fields_the_server_reads(engines):
    e = engines()
    lines = e.gen("GEN 1 " + ",".join(["5"] * 300))
    pp = [l for l in lines if l.startswith("PP ")]
    assert [l.split()[1:3] for l in pp] == [["128", "300"], ["256", "300"], ["300", "300"]]
    for l in pp:
        float(l.split()[3]), float(l.split()[4])                      # the server calls float() on fields 3 and 4


# ----------------------------------------------------------------------------------------------- STOP
def test_stop_during_decode_cancels_within_a_second_and_does_not_hit_the_next_request(engines):
    e = engines("--fake-token-ms", "20")
    e.send("GEN 1000 1,2,3")
    got = []
    while len(got) < 3:
        line = e.next()
        if line.startswith("T "):
            got.append(line)
    t0 = time.monotonic()
    e.send("STOP")
    rest = e.until_end(5)
    assert time.monotonic() - t0 < 1.0
    d = parse_done(rest[-1])
    assert d["finish"] == "cancel" and 3 <= d["generated"] < 1000
    again = e.gen("GEN 5 1,2,3")                                      # the STOP belonged to the first request only
    assert parse_done(again[-1])["finish"] == "length" and len(tokens(again)) == 5


def test_stop_written_right_after_gen_is_not_lost(engines):
    """The race the Inbox exists for: STOP arrives before the model thread has started its GEN (section 3)."""
    e = engines("--fake-prefill-ms", "5")
    e.send("GEN 50 " + ",".join(["5"] * 600))
    e.send("STOP")
    lines = e.until_end(10)
    d = parse_done(lines[-1])
    assert d["finish"] == "cancel" and d["generated"] == 0


def test_a_stop_between_requests_is_stale(engines):
    e = engines()
    e.gen("GEN 3 1,2,3")
    e.send("STOP")                                                   # the server sends this routinely right after EOS
    time.sleep(0.3)
    lines = e.gen("GEN 5 1,2,3")
    assert parse_done(lines[-1])["finish"] == "length" and len(tokens(lines)) == 5


def test_quit_during_a_request_cancels_it_and_exits(engines):
    e = engines("--fake-token-ms", "20")
    e.send("GEN 1000 1,2,3")
    while not e.next().startswith("T "):
        pass
    e.send("STOP")
    e.send("QUIT")
    lines = e.until_end(5)
    assert parse_done(lines[-1])["finish"] == "cancel"
    assert e.p.wait(timeout=10) == 0


# ----------------------------------------------------------------------------------------------- ERR
@pytest.mark.parametrize("line, why", [
    ("GEN 5 1,2,x", "comma-separated integers"),
    ("GEN 5 1,2,300000", "outside the vocabulary"),
    ("GEN 5 -3,2", "outside the vocabulary"),
    ("GEN 5", "max_new and token ids"),
    ("GEN 5 temperature=0.7", "without token ids"),
    ("GEN five 1,2,3", "bad value for max_new"),
    ("GENI 5 /tmp/x.bin 1,2,3", "text only"),
    ("GEN 5 logprobs=5 1,2,3", "logprobs"),
    ("GEN 5 logit_bias=7:2.0 1,2,3", "logit_bias"),
    ("GEN 5 penalty_present=1.5 1,2,3", "need temperature"),
    ("GEN 5 temperature=0.7 top_p=0 1,2,3", "top_p"),
    ("GEN 5 temperature=abc 1,2,3", "bad value for temperature"),
])
def test_bad_requests_get_one_err_and_the_engine_stays_up(engines, line, why):
    """section 4: ERR <text>, no DONE after it, the next request works."""
    e = engines()
    lines = e.gen(line)
    assert len(lines) == 1 and lines[0].startswith("ERR ") and why in lines[0], lines
    ok = e.gen("GEN 2 1,2,3")
    assert parse_done(ok[-1])["generated"] == 2


def test_prompt_plus_max_new_over_the_context_is_refused(engines):
    e = engines("--context", "100")
    lines = e.gen("GEN 50 " + ",".join(["5"] * 60))
    assert lines == ["ERR prompt (60 tokens) + max_new (50) exceeds the context (100)"]
    assert e.ready_line == "READY 100 stop"


def test_logprobs_zero_and_ignored_keys_are_accepted(engines):
    e = engines()
    lines = e.gen("GEN 2 logprobs=0 ckpt=0 pin=2 pcie_frac=0.3 spec_min_p=0.5 rid=7 1,2,3")
    assert parse_done(lines[-1])["generated"] == 2


# ----------------------------------------------------------------------------------------------- sampling keys
def test_sampling_keys_reach_the_backend_and_top_k_is_clamped(engines):
    e = engines()
    e.gen("GEN 2 temperature=0.7 top_p=0.8 top_k=64 penalty_present=1.5 penalty_last_n=64 seed=5 1,2,3")
    e.gen("GEN 2 1,2,3")
    e.gen("GEN 2 temperature=1.0 1,2,3")
    err = e.stderr()
    assert "Sampling(temperature=0.7, top_p=0.8, min_p=0.0, top_k=32, penalty_repeat=1.0, penalty_freq=0.0, penalty_present=1.5, penalty_last_n=64, seed=5)" in err
    assert "top_k=64 clamped to 32" in err
    assert "fake: sampling=None" in err                                 # a request without temperature is greedy
    assert "temperature=1.0, top_p=1.0, min_p=0.0, top_k=20" in err      # the reference engine's default top_k


# ----------------------------------------------------------------------------------------------- liveness (section 5)
def test_heartbeat_keeps_the_server_informed_during_a_long_device_step_but_not_forever(engines):
    """A healthy long prefill step is covered by repeated PP lines; a backend that stops polling for ALIVE_S is not hidden."""
    e = engines("--fake-hang-after-chunks", "1", "--fake-hang-s", "4")
    t_send = time.monotonic()
    e.send("GEN 3 " + ",".join(["5"] * 300))
    lines = e.until_end(15)
    pp = [(t, l) for t, l in e.all if l.startswith("PP ") and t >= t_send]
    assert pp[0][1].split()[1:3] == ["128", "300"]
    beats = [(t, l) for t, l in pp[1:] if l.split()[1:3] == ["128", "300"]]
    assert len(beats) >= 2, "no heartbeat while the backend was inside a long step"
    last_beat = beats[-1][0]
    first_pp = pp[0][0]
    assert last_beat - first_pp <= 1.5 + 0.7, "heartbeat went on after the backend stopped polling for ALIVE_S"
    after = [t for t, l in e.all if l.startswith("PP ") and l.split()[1:3] != ["128", "300"]]
    assert after and min(after) - last_beat >= 1.0                       # silence while hung (the real progress PP comes after the step returns)
    assert parse_done(lines[-1])["finish"] == "length"


def test_no_pp_after_the_done_of_its_request(engines):
    e = engines()
    e.gen("GEN 1 " + ",".join(["5"] * 200))
    time.sleep(1.0)
    after_done = False
    for _, l in e.all:
        if l.startswith("DONE"):
            after_done = True
        elif after_done:
            assert not l.startswith(("PP ", "T ")), l


# ----------------------------------------------------------------------------------------------- failure
def test_a_device_failure_is_fatal_and_exits_3(engines):
    """section 4: `fatal GPU error` makes the server restart the engine; the device state after an exception is unknown."""
    e = engines("--fake-fail-at", "2")
    e.send("GEN 10 1,2,3")
    lines = e.until_end(10)
    assert tokens(lines) and lines[-1].startswith("ERR fatal GPU error: RuntimeError")
    assert e.p.wait(timeout=10) == 3
    assert "fake backend closed" in e.stderr()
    assert not any(l.startswith("DONE") for _, l in e.all)


def test_startup_does_not_answer_a_request_before_ready(engines):
    e = engines("--fake-start-s", "1.0")
    assert e.ready_line == "READY 32704 stop"
    assert [l for _, l in e.all if l.startswith(("T ", "DONE", "PP "))] == []


# ----------------------------------------------------------------------------------------------- under a lease
def test_the_exe_leases_chips_through_chip_exec_and_logs_start_and_end(cfg):  # noqa: F811
    x8 = "0000:46:00.0"
    e = Eng("--lease-chips", x8, "--chip-config-dir", str(cfg), env={"PYTHONUNBUFFERED": "1"})
    info = [l for _, l in e.all if l.startswith("INFO backend=")][0]
    assert f"visible={x8}" in info and "lease=none" not in info
    lines = e.gen("GEN 2 1,2,3")
    assert len(tokens(lines)) == 2
    assert e.stop_engine() == 0
    rec = runs(cfg)
    assert [r["event"] for r in rec] == ["start", "end"]
    assert rec[0]["bdfs"] == [x8] and rec[0]["exec"] is True and rec[0]["pid"] == e.p.pid     # the engine IS the process the server started
    assert rec[1]["rc"] == 0 and rec[1]["lease_id"] == rec[0]["lease_id"]


DEMO_ARGS = ["--hardware-profile", "tray2-41-45-46-47", "--checkpoint", "/nonexistent"]


def test_the_demo_backend_refuses_to_start_without_a_lease():
    r = subprocess.run([str(ENGINE), "--serve", "--backend", "demo", *DEMO_ARGS], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
    assert r.returncode == 2 and "--lease-chips" in r.stderr
    assert "READY" not in r.stdout


def test_the_demo_backend_needs_a_profile_and_a_checkpoint_before_anything_else():
    r = subprocess.run([str(ENGINE), "--serve", "--backend", "demo"], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
    assert r.returncode == 2 and "--hardware-profile and --checkpoint" in r.stderr and "READY" not in r.stdout          # not a late TypeError inside the device runtime
    r = subprocess.run([str(ENGINE), "--serve", "--backend", "demo", "--hardware-profile", "x"], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
    assert r.returncode == 2 and "--checkpoint" in r.stderr and "--hardware-profile and" not in r.stderr


# ----------------------------------------------------------------------------------------------- found by the device-recipe review (2026-11-11)
def test_sigterm_during_startup_ends_it_at_once_instead_of_after_start_returns():
    e = os.environ | {"TT_ENGINE_HEARTBEAT_S": "0.3"}
    p = subprocess.Popen([str(ENGINE), "--serve", "--backend", "fake", "--fake-start-s", "30"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=e)
    try:
        assert p.stdout.readline().startswith("INFO engine=")                         # start-up has begun
        time.sleep(0.3)
        t0 = time.monotonic()
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=10) == 0
        assert time.monotonic() - t0 < 5, "the engine waited for start() to return"
        err = p.stderr.read()
        assert "stopped during start-up" in err and "READY" not in p.stdout.read()
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def test_a_backend_that_reports_cleanup_errors_makes_the_engine_exit_non_zero(engines):
    e = engines("--fake-close-error", "close_mesh_device: RuntimeError: timeout")
    e.gen("GEN 2 1,2,3")
    assert e.stop_engine() == 1
    assert "cleanup errors: close_mesh_device: RuntimeError: timeout" in e.stderr()


def test_a_clean_close_keeps_exit_zero(engines):
    e = engines()
    assert e.stop_engine() == 0


def test_the_signal_handler_cannot_deadlock_on_the_inbox_lock():
    import engine_protocol as P
    inbox = P.Inbox(lambda m: None)
    done = threading.Event()

    def run():
        with inbox._lock:                                                          # as if SIGTERM arrived on the main thread inside should_stop
            inbox.request_quit()
        done.set()

    threading.Thread(target=run, daemon=True).start()
    assert done.wait(3) and inbox.quit
