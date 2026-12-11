"""The engine's multi/rid dialect (Q-L C1; docs/tt/protocol.md section 10): several requests at once, driven through a real process (the exe
shim) with the fake backend's user slots (`--backend fake --batch N`), then behind the real, unmodified serve/server.py. No device.

The rules come from the server's side (serve/server.py: READY parse 1242-1246; per-rid routing 1423-1433; GEN ... rid=K and STOP <rid>
2759-2767, 2884-2888; DONE fields 1568-1580) and the reference engine (src/dsv41/ds4_main.cpp 1495-1960).
"""
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "tt" / "engine" / "strata-tt-engine"
MULTI_LINE = re.compile(r"^(INFO .*|READY \d+ stop multi=\d+|PP \d+ \d+ \d+ \d+ [\d.]+|T \d+ \d+|DONE \d+( \S+){8}|ERR .+)$")


class Eng:
    """One engine process in multi mode; stdout lines arrive with timestamps, stderr is collected."""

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
        while True:
            line = self.next(20)
            if line.startswith("READY"):
                self.ready_line = line
                break

    def _out(self):
        for line in self.p.stdout:
            item = (time.monotonic(), line.rstrip("\n"))
            self.all.append(item)
            self.q.put(item)
        self.q.put(None)

    def send(self, text: str):
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()

    def next(self, timeout=10.0):
        item = self.q.get(timeout=timeout)
        assert item is not None, "engine closed stdout"
        return item[1]

    def until_ended(self, rids, timeout=20.0) -> dict:
        """Every line per rid until each of `rids` has its terminator (DONE <rid> or ERR <rid>)."""
        rids = set(rids)
        per: dict = {}
        t_end = time.monotonic() + timeout
        while rids:
            line = self.next(max(0.1, t_end - time.monotonic()))
            head, _, rest = line.partition(" ")
            rid_s = rest.split(" ", 1)[0]
            if head in ("T", "PP", "DONE", "ERR") and rid_s.isdigit():
                rid = int(rid_s)
                per.setdefault(rid, []).append(line)
                if head in ("DONE", "ERR"):
                    rids.discard(rid)
        return per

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


def done_fields(line: str) -> dict:
    """The server's own parser after it took the rid out (serve/server.py:1426-1428, 1568-1575)."""
    head, _, rest = line.partition(" ")
    f = (head + " " + rest.partition(" ")[2]).split()
    return {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]), "decode_ms": float(f[4]), "finish": f[5],
            "drafts_accepted": int(f[6]), "drafts_offered": int(f[7]), "reused": int(f[8]), "fields": len(f)}


def toks(lines):
    return [int(x.split()[2]) for x in lines if x.startswith("T ")]


def terminators(e: Eng) -> dict:
    out: dict = {}
    for _, l in e.all:
        head, _, rest = l.partition(" ")
        rid_s = rest.split(" ", 1)[0]
        if head in ("DONE", "ERR") and rid_s.isdigit():
            out[int(rid_s)] = out.get(int(rid_s), 0) + 1
    return out


_SOLO: dict = {}


def solo_tokens(prompt: str, max_new: int) -> list[int]:
    """The same request on a one-at-a-time engine (READY without multi); QUIT only after its DONE (a QUIT read first cancels it)."""
    if (prompt, max_new) not in _SOLO:
        p = subprocess.Popen([str(ENGINE), "--serve", "--backend", "fake"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True, bufsize=1)
        try:
            p.stdin.write(f"GEN {max_new} {prompt}\n")
            p.stdin.flush()
            out = []
            for line in p.stdout:
                out.append(line.rstrip("\n"))
                if line.startswith(("DONE", "ERR")):
                    break
            p.stdin.write("QUIT\n")
            p.stdin.flush()
            p.wait(timeout=20)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
        _SOLO[(prompt, max_new)] = [int(x[2:]) for x in out if x.startswith("T ")]
    return _SOLO[(prompt, max_new)]


# ----------------------------------------------------------------------------------------------- handshake
def test_ready_says_multi_with_the_users_and_batch_one_stays_one_at_a_time(engines):
    assert engines("--batch", "3").ready_line == "READY 32704 stop multi=3"
    assert engines("--batch", "12").ready_line == "READY 32704 stop multi=8"     # the server passes 12 on with a warning; the engine runs 8
    one = engines("--batch", "1")
    assert one.ready_line == "READY 32704 stop"
    lines = []
    one.send("GEN 2 1,2,3")
    while not lines or not lines[-1].startswith("DONE"):
        lines.append(one.next())
    assert lines[-1].startswith("DONE 2 3 ")                                     # the one-at-a-time dialect, no rid


def test_the_demo_backend_says_it_runs_one_request_at_a_time():
    r = subprocess.run([str(ENGINE), "--serve", "--backend", "demo", "--batch", "4"], capture_output=True, text=True, timeout=30,
                       stdin=subprocess.DEVNULL)
    assert r.returncode == 2 and "--batch 4: this engine runs 1 request at a time" in r.stderr


# ----------------------------------------------------------------------------------------------- routing
def test_interleaved_requests_each_get_their_own_lines_and_tokens(engines):
    e = engines("--batch", "3", "--fake-token-ms", "5")
    prompts = {1: "1,2,3", 2: "4,5", 3: "7,8,9,10"}
    for rid, ids in prompts.items():
        e.send(f"GEN 12 rid={rid} {ids}")
    per = e.until_ended(prompts)
    for rid, ids in prompts.items():
        d = done_fields(per[rid][-1])
        assert d["finish"] == "length" and d["generated"] == 12 and d["prompt_tokens"] == len(ids.split(",")) and d["fields"] == 9
        assert toks(per[rid]) == solo_tokens(ids, 12)                            # a request's tokens are its own, alone or beside others
    order = [int(l.split()[1]) for _, l in e.all if l.startswith("T ")]
    first_last = {r: (order.index(r), len(order) - 1 - order[::-1].index(r)) for r in prompts}
    assert first_last[1][1] > first_last[2][0] and first_last[2][1] > first_last[3][0]   # they ran together, not one after the other
    assert all(MULTI_LINE.match(l) for _, l in e.all), [l for _, l in e.all if not MULTI_LINE.match(l)]
    assert not any(l.startswith("RESUME") for _, l in e.all)                     # RESUME is not routed per request in multi mode


def test_stop_rid_cancels_that_request_alone_with_one_done_cancel(engines):
    e = engines("--batch", "2", "--fake-token-ms", "10")
    e.send("GEN 1000 rid=1 1,2,3")
    e.send("GEN 60 rid=2 4,5,6")
    seen = 0
    while seen < 5:
        if e.next().startswith("T 1 "):
            seen += 1
    e.send("STOP 1")
    per = e.until_ended({1, 2})
    d1, d2 = done_fields(per[1][-1]), done_fields(per[2][-1])
    all_t = [l for _, l in e.all if l.startswith("T ")]
    assert d1["finish"] == "cancel" and 5 <= d1["generated"] < 1000 and d1["generated"] == sum(l.startswith("T 1 ") for l in all_t)
    assert d2["finish"] == "length" and d2["generated"] == 60 and sum(l.startswith("T 2 ") for l in all_t) == 60
    e.send("STOP 1")                                                              # a late STOP of an ended request changes nothing
    e.send("GEN 3 rid=3 1,2")
    per3 = e.until_ended({3})
    assert done_fields(per3[3][-1])["finish"] == "length"
    assert terminators(e) == {1: 1, 2: 1, 3: 1}


def test_a_bare_stop_ends_every_request(engines):
    e = engines("--batch", "2", "--fake-token-ms", "10")
    for rid in (1, 2, 3):
        e.send(f"GEN 1000 rid={rid} {rid},9")
    while not e.next().startswith("T "):
        pass
    e.send("STOP")
    per = e.until_ended({1, 2, 3})
    assert [done_fields(per[r][-1])["finish"] for r in (1, 2, 3)] == ["cancel"] * 3
    assert done_fields(per[3][-1])["generated"] == 0                             # the third waited for a slot: it ends without one


def test_more_requests_than_users_wait_their_turn_and_all_finish(engines):
    e = engines("--batch", "2", "--fake-token-ms", "5")
    for rid in range(1, 6):
        e.send(f"GEN 8 rid={rid} {rid},1,2")
    per = e.until_ended(set(range(1, 6)))
    for rid in range(1, 6):
        d = done_fields(per[rid][-1])
        assert d["finish"] == "length" and d["generated"] == 8 and toks(per[rid]) == solo_tokens(f"{rid},1,2", 8)
    running, most = set(), 0                                                      # never more than 2 decoding at once
    for _, l in e.all:
        if l.startswith("T "):
            running.add(int(l.split()[1]))
        elif l.startswith("DONE "):
            running.discard(int(l.split()[1]))
        most = max(most, len(running))
    assert most == 2
    assert terminators(e) == {r: 1 for r in range(1, 6)}


def test_a_queued_request_hears_pp_heartbeats_while_it_waits(engines):
    e = engines("--batch", "2", "--fake-token-ms", "10")
    e.send("GEN 150 rid=1 1,2")
    e.send("GEN 150 rid=2 3,4")
    e.send("GEN 2 rid=3 5,6,7")
    per = e.until_ended({1, 2, 3})
    waiting = [l for l in per[3] if l.startswith("PP 3 0 3 ")]
    assert len(waiting) >= 2, per[3][:5]                                          # every HEARTBEAT_S (0.3 s here) while queued
    assert all(float(l.split()[5]) == 0.0 for l in waiting)                       # rate 0: the server's allowance stays as it is
    assert done_fields(per[3][-1])["finish"] == "length"


# ----------------------------------------------------------------------------------------------- errors
def test_a_bad_gen_gets_err_rid_and_the_others_go_on(engines):
    e = engines("--batch", "2", "--fake-token-ms", "5", "--context", "100")
    e.send("GEN 40 rid=1 1,2,3")
    e.send("GEN 5 rid=2 1,2,x")
    e.send("GEN 5 rid=3 1,300000")
    e.send("GEN 90 rid=4 " + ",".join(["5"] * 20))
    e.send("GEN 5 rid=5 logprobs=3 1,2")
    e.send("GEN 5 1,2,3")                                                         # no rid: the server always sends one in multi mode
    per = e.until_ended({1, 2, 3, 4, 5})
    assert per[2] == ["ERR 2 token ids must be comma-separated integers"]
    assert len(per[3]) == 1 and per[3][0].startswith("ERR 3 ") and "outside the vocabulary" in per[3][0]
    assert per[4] == ["ERR 4 prompt (20 tokens) + max_new (90) exceeds the context (100)"]
    assert len(per[5]) == 1 and "logprobs" in per[5][0]
    d1 = done_fields(per[1][-1])
    assert d1["finish"] == "length" and d1["generated"] == 40
    assert any(l == "ERR this engine runs several requests at once: GEN needs rid=<id>" for _, l in e.all)
    assert terminators(e) == {1: 1, 2: 1, 3: 1, 4: 1, 5: 1}


def test_the_stop_token_is_sent_on_the_rid_and_counted(engines):
    e = engines("--batch", "2", "--fake-eos-after", "3")
    e.send("GEN 20 rid=1 1,2")
    e.send("GEN 2 rid=2 3,4")
    per = e.until_ended({1, 2})
    assert toks(per[1])[-1] == 248046 and len(toks(per[1])) == 4
    d = done_fields(per[1][-1])
    assert d["finish"] == "stop" and d["generated"] == 4
    assert done_fields(per[2][-1])["finish"] == "length"


def test_done_field_8_carries_the_reused_tokens(engines):
    e = engines("--batch", "2")
    e.send("GEN 4 rid=1 1,2,3")
    first = e.until_ended({1})[1]
    assert done_fields(first[-1])["reused"] == 0
    turn2 = [1, 2, 3] + toks(first) + [9, 9]
    e.send(f"GEN 3 rid=2 {','.join(map(str, turn2))}")
    second = e.until_ended({2})[2]
    d = done_fields(second[-1])
    assert d["reused"] == 7 and d["prompt_tokens"] == 9                          # 3 prompt + 4 generated tokens of turn 1
    e.send("GEN 3 rid=3 5,5,5")
    assert done_fields(e.until_ended({3})[3][-1])["reused"] == 0
    assert not any(l.startswith("RESUME") for _, l in e.all)


def test_a_device_failure_ends_every_request_with_a_fatal_err_and_exit_3(engines):
    e = engines("--batch", "3", "--fake-fail-at", "5", "--fake-token-ms", "20")
    e.send("GEN 50 rid=1 1,2")
    e.send("GEN 50 rid=2 3,4")
    per = e.until_ended({1, 2})
    for rid in (1, 2):
        assert per[rid][-1].startswith(f"ERR {rid} fatal GPU error: RuntimeError: fake device failure")
    assert e.p.wait(timeout=10) == 3
    assert e.all[-1][1].startswith("ERR fatal GPU error: RuntimeError")          # the last line, without a rid: the server's reason
    assert "fake backend closed" in e.stderr()
    assert not any(l.startswith("DONE") for _, l in e.all)


def test_vram_gets_its_refusal_without_a_rid(engines):
    e = engines("--batch", "2")
    e.send("VRAM 1024")
    assert e.next().startswith("ERR VRAM:")
    e.send("GEN 2 rid=1 1,2")
    assert done_fields(e.until_ended({1})[1][-1])["generated"] == 2


# ----------------------------------------------------------------------------------------------- the end
@pytest.mark.parametrize("how", ["quit", "eof", "sigterm"])
def test_quit_eof_or_sigterm_with_requests_in_flight_ends_each_and_exits_0(engines, how):
    e = engines("--batch", "2", "--fake-token-ms", "10")
    for rid in (1, 2, 3):
        e.send(f"GEN 1000 rid={rid} {rid},5")
    seen = set()
    while len(seen) < 2:
        l = e.next()
        if l.startswith("T "):
            seen.add(int(l.split()[1]))
    if how == "quit":
        e.send("QUIT")
    elif how == "eof":
        e.p.stdin.close()
    else:
        e.p.terminate()
    assert e.p.wait(timeout=15) == 0
    time.sleep(0.2)
    per = {}
    for _, l in e.all:
        if l.startswith(("DONE ", "ERR ")):
            per.setdefault(int(l.split()[1]), []).append(done_fields(l)["finish"])
    assert per == {1: ["cancel"], 2: ["cancel"], 3: ["cancel"]}                   # the queued one too: one terminator per rid
    assert "fake backend closed" in e.stderr()


# ----------------------------------------------------------------------------------------------- behind the real server
server = None


@pytest.fixture
def multi_engine():
    global server
    sys.path.insert(0, str(ROOT))
    server = pytest.importorskip("serve.server", reason="the Strata server needs jinja2 (and psutil)")
    made = []

    def make(*args):
        real = server.subprocess.Popen
        with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(ENGINE), *cmd[1:]], **kw)):
            eng = server.StrataEngine("strata", ["--backend", "fake", *args])
        made.append(eng)
        return eng

    yield make
    for eng in made:
        eng.unload()


def run_one(eng, ids, out, max_new=12, stop_after=None):
    cancel = threading.Event()
    got = []
    g = eng.generate(ids, max_new, {}, cancel)
    for t in g:
        if t is None:
            continue
        got.append(t)
        if stop_after is not None and len(got) >= stop_after:
            g.close()
            break
    out.append((got, dict(eng.last)))


def test_the_server_runs_our_requests_at_once_each_with_its_own_tokens_and_done(multi_engine):
    eng = multi_engine("--batch", "3", "--fake-token-ms", "20")
    assert eng.multi == 3 and eng.batch == 3
    outs = [[], [], []]
    prompts = [[11, 2, 3], [12, 2], [13, 4, 5, 6]]
    ths = [threading.Thread(target=run_one, args=(eng, prompts[i], outs[i])) for i in range(3)]
    t0 = time.monotonic()
    for t in ths:
        t.start()
    for t in ths:
        t.join(30)
    took = time.monotonic() - t0
    for i in range(3):
        got, last = outs[i][0]
        assert got == solo_tokens(",".join(map(str, prompts[i])), 12)
        assert last["generated"] == 12 and last["finish"] == "length" and last["reused"] == 0
    assert took < 12 * 0.02 * 3 * 0.9                                             # together, not one after the other
    assert eng.rid_q == {}                                                        # every request's queue taken down


def test_the_server_stops_a_request_that_leaves_alone(multi_engine):
    eng = multi_engine("--batch", "2", "--fake-token-ms", "10")
    outs = [[], []]
    a = threading.Thread(target=run_one, args=(eng, [70, 1, 2], outs[0]), kwargs={"max_new": 500, "stop_after": 3})
    b = threading.Thread(target=run_one, args=(eng, [71, 1, 2], outs[1]), kwargs={"max_new": 40})
    a.start()
    b.start()
    a.join(30)
    b.join(30)
    assert len(outs[0][0][0]) == 3 and outs[0][0][1]["finish"] == "cancel"      # the drain read its DONE ... cancel
    assert outs[1][0][0] == solo_tokens("71,1,2", 40) and outs[1][0][1]["finish"] == "length"
    assert eng.alive() and eng.rid_q == {}


def test_the_server_reads_reused_from_done_field_8(multi_engine):
    eng = multi_engine("--batch", "2")
    out = []
    run_one(eng, [1, 2, 3], out, max_new=4)
    turn2 = [1, 2, 3] + out[0][0] + [9]
    run_one(eng, turn2, out, max_new=2)
    assert out[1][1]["reused"] == 7


def test_the_server_sees_a_fatal_error_as_the_engines_death(multi_engine):
    eng = multi_engine("--batch", "2", "--fake-fail-at", "2")
    cancel = threading.Event()
    with pytest.raises(server.EngineDied):
        for _ in eng.generate([1, 2, 3], 10, {}, cancel):
            pass
    t_end = time.monotonic() + 10
    while eng.proc.poll() is None and time.monotonic() < t_end:
        time.sleep(0.05)
    assert eng.proc.poll() == 3 and (eng.last_err or "").startswith("fatal GPU error")
