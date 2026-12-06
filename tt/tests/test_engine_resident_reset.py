"""The demo session's reset after the request (C2, docs/tt/resident-handoff-cost.md §5; RESIDENT_RESET=after with demo patch 0017's
`prefill_external(..., reuse_reset=True)`), device-free. The rule these check: every prefill_external starts its work on a reset state,
whatever the request before it did — finished, cancelled in the prefill, in the teacher forcing or in the decode, failed, or a sampled
request on the demo's own decode. The fake session models patch 0017: `at_reset` turns True when a reset finishes and False when a request
entry runs; prefill_external(reuse_reset=True) skips its reset only while it holds (the device position 0 is the fake's at_reset too). The
fake resident writes the demo's state (as the real one writes the demo's QSA rings in place)."""
import pytest

import engine_demo as D
import engine_resident as R
from test_engine_resident import EOS, PROMPT, FakeResident, FakeSession, Hk, run


class ResetSession(FakeSession):
    """FakeSession with demo patch 0017: `state` is "reset" right after a reset and "dirty" once anything ran on the device"""

    def __init__(self, events, **kw):
        super().__init__(events, **kw)
        self.at_reset, self.state, self.starts = False, "dirty", []
        self.fail_reset = False

    def reset(self):
        self.at_reset = False
        self.events.append(("session.reset",))
        if self.fail_reset:
            raise RuntimeError("reset failed")
        self.state, self.at_reset = "reset", True

    def prefill_external(self, ids, should_stop=None, *, reuse_reset=False):
        if not (reuse_reset and self.at_reset):
            self.reset()
        else:
            self.events.append(("session.reset skipped",))
        self.at_reset = False
        self.starts.append(self.state)                       # the state the prefill's work starts on
        self.state = "dirty"
        return super().prefill_external(ids, should_stop)

    def complete(self, ids, max_tokens, **kw):
        self.at_reset, self.state = False, "dirty"
        return super().complete(ids, max_tokens, **kw)


class WritingResident(FakeResident):
    """the resident writes the demo's state (its QSA rings) on every start and step"""

    def __init__(self, events, session, **kw):
        super().__init__(events, **kw)
        self.session = session

    def start(self, *a, **kw):
        self.session.state = "dirty"
        return super().start(*a, **kw)

    def step(self, force=None):
        self.session.state = "dirty"
        return super().step(force)


def flow(script=(), reset="after", stop_in_prefill=False, fail_at=None):
    ev = []
    s = ResetSession(ev, stop_in_prefill=stop_in_prefill)
    r = WritingResident(ev, s, script=script, fail_at=fail_at)
    return R.ResidentFlow(s, r, vocab=D.VOCAB, reset=reset), s, ev


def request(f, ids, **kw):
    """one request as the protocol layer runs it: the flow, then (after its DONE) the backend's after_request -> finish_request"""
    r = run(f, ids, **kw)
    f.finish_request()
    return r


def again(f, s):
    """a second request on the same flow: its prefill must start on a reset state"""
    s.events.clear()
    f.resident.script = [5, EOS]
    request(f, PROMPT)
    return s.starts[-1]


def test_a_finished_request_leaves_the_reset_for_after_its_done_and_the_next_prefill_skips_its_own():
    f, s, ev = flow(script=[5, 6, EOS])
    assert f.reset_mode == "after" and f.reset_after
    run(f, PROMPT)
    assert [e[0] for e in ev][-2:] == ["resident.stop", "resident.reset"]          # nothing of the session's reset before the DONE
    assert f.reset_pending and not s.at_reset
    f.finish_request()                                                              # (the protocol layer, after the DONE)
    assert ev[-1] == ("session.reset",) and s.state == "reset" and s.at_reset and not f.reset_pending
    assert again(f, s) == "reset" and ("session.reset skipped",) in s.events


@pytest.mark.parametrize("case", ["prefill", "teacher_forcing", "decode", "length"])
def test_a_cancelled_or_cut_request_still_leaves_a_reset_state(case):
    if case == "prefill":                                    # cancelled at a prefill event: the resident never starts
        f, s, ev = flow(script=[5], stop_in_prefill=True)
        r = request(f, list(range(100, 300)), hooks=Hk(stop_after=0))
    elif case == "teacher_forcing":                          # a short prompt, cancelled while the resident forces it
        f, s, ev = flow(script=[5, EOS])
        r = request(f, list(range(200, 210)), hooks=Hk(stop_after=0))
    elif case == "decode":
        f, s, ev = flow(script=[5, 6, 7, 8])
        r = request(f, PROMPT, hooks=Hk(stop_after=1))
    else:
        f, s, ev = flow(script=[5, 6, 7, 8])
        r = request(f, PROMPT, max_new=2)
    r = r[0]
    assert r.finish in ("cancel", "length") and not f.unclean
    assert ev[-1] == ("session.reset",) and s.state == "reset" and s.at_reset
    assert again(f, s) == "reset"


def test_without_a_done_in_between_the_next_run_resets_first_unless_the_session_was_reset_since():
    f, s, ev = flow(script=[5, EOS])
    run(f, PROMPT)                                           # the start-up replay, an in-process tool: no DONE, no after_request
    f.resident.script = [5, EOS]
    ev.clear()
    run(f, PROMPT)
    assert [e[0] for e in ev][:2] == ["session.reset", "session.reset skipped"] and s.starts[-1] == "reset"
    s.reset()                                                # (decode_profile resets the session after each request)
    f.resident.script = [5, EOS]
    ev.clear()
    run(f, PROMPT)
    assert [e[0] for e in ev][0] == "session.reset skipped" and s.starts[-1] == "reset"


def test_a_failed_request_leaves_nothing_pending_and_the_next_prefill_resets_itself():
    f, s, ev = flow(script=[5, 6], fail_at=1)
    with pytest.raises(RuntimeError, match="resident step failed"):
        run(f, PROMPT)
    assert f.unclean and s.state == "dirty" and not s.at_reset and not f.reset_pending
    f.resident.fail_at = None
    assert again(f, s) == "reset" and ("session.reset skipped",) not in s.events


def test_a_failed_reset_is_fatal_and_the_next_prefill_resets_itself():
    f, s, ev = flow(script=[5, EOS])
    run(f, PROMPT)
    s.fail_reset = True
    with pytest.raises(RuntimeError, match="reset failed"):
        f.finish_request()
    assert f.unclean and not s.at_reset and not f.reset_pending
    s.fail_reset = False
    assert again(f, s) == "reset" and ("session.reset skipped",) not in s.events


def test_a_request_on_the_demos_own_decode_in_between_is_not_skipped_over():
    f, s, ev = flow(script=[5, EOS])
    request(f, PROMPT)
    assert s.at_reset
    s.complete(PROMPT, 4)                                    # a sampled request the backend sends to the demo's decode
    assert again(f, s) == "reset" and ("session.reset skipped",) not in s.events


def test_before_keeps_the_reset_in_prefill_external_and_a_session_without_patch_0017_runs_before():
    f, s, ev = flow(script=[5, EOS], reset="before")
    request(f, PROMPT)
    assert f.reset_mode == "before" and not f.reset_after and ev[-1] == ("resident.reset",)
    assert again(f, s) == "reset" and ("session.reset skipped",) not in s.events
    plain = R.ResidentFlow(FakeSession([]), FakeResident([]), vocab=D.VOCAB, reset="after")
    assert not plain.reset_after and plain.reset_mode == "before (demo patch 0017 missing)"


def test_the_protocol_sends_done_before_the_backends_after_request_and_a_failure_there_is_fatal():
    import engine_protocol as P
    from engine_backend import GenResult
    lines = []

    class W:
        last_write = 0.0

        def send(self, line):
            lines.append(line)

    class B:
        context, vocab, fail = 100, D.VOCAB, False

        def plan(self, ids):
            return 0

        def generate(self, req, hooks):
            return GenResult("length")

        def after_request(self):
            lines.append("after_request")
            if self.fail:
                raise RuntimeError("reset failed")

    b = B()
    eng = P.Engine(b, stdin=None, writer=W(), log=lambda m: None)
    eng._handle(1, "GEN 2 5,6,7")
    assert lines[-2].startswith("DONE ") and lines[-1] == "after_request"
    b.fail = True
    with pytest.raises(P._Fatal):
        eng._handle(2, "GEN 2 5,6,7")
    assert lines[-2].startswith("DONE ") and lines[-1] == "after_request"


def test_resident_reset_is_after_or_before(monkeypatch):
    monkeypatch.delenv("RESIDENT_RESET", raising=False)
    assert R.reset_mode() == "after"
    monkeypatch.setenv("RESIDENT_RESET", "before")
    assert R.reset_mode() == "before"
    monkeypatch.setenv("RESIDENT_RESET", "never")
    with pytest.raises(ValueError):
        R.reset_mode()
