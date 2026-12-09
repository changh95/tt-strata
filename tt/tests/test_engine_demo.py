"""The `demo` backend (tt/engine/engine_demo.py) with an injected runtime and a fake session: everything except the device recipe, device-free.

The device recipe (`DeviceRuntime.open`) is written from the demo's code and runs for the first time in stage D/E; these tests pin down the contract around it:
sampling mapping, the stop token, finish reasons, RESUME, progress hook wiring, error classes and the cleanup flag.
"""
import io
import os
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

import engine_demo as D
import engine_protocol as P
from engine_backend import GenRequest, Sampling


@dataclass
class FakeParams:
    temperature: float
    top_p: float
    top_k: int
    presence_penalty: float
    seed: int
    min_p: float
    frequency_penalty: float
    repetition_penalty: float


@dataclass
class FakeRequest:
    parameters: FakeParams


class FakeSession:
    context_limit = 100
    poisoned = False

    def __init__(self, script=(), finish="length", fail=None):
        self.committed, self.progress, self.calls = [], None, []
        self.script, self.finish, self.fail = list(script), finish, fail

    def reusable_prefix(self, ids):
        c = self.committed
        return (len(c), "extends") if c and list(ids[: len(c)]) == c else (0, "reset")

    def complete(self, ids, max_tokens, *, stop_ids, on_token, should_stop, sampling, speculative):
        self.calls.append(dict(ids=list(ids), max_tokens=max_tokens, stop_ids=stop_ids, sampling=sampling, speculative=speculative))
        if self.fail:
            raise self.fail
        reused = self.reusable_prefix(ids)[0]
        total = len(ids) - 1
        if self.progress and total:
            for done in range(min(32, total), total + 1, 32):
                self.progress(reused + done if reused + done <= total else total, total)
            self.progress(total, total)
        out = []
        for t in self.script:
            if should_stop():
                self.committed = list(ids) + out
                return SimpleNamespace(token_ids=out, finish_reason=should_stop(), prefix_reused=reused)
            if self.finish == "stop" and t == self.script[-1]:
                out.append(t)                                        # the stop token is returned but on_token is not called for it
                break
            on_token(t)
            out.append(t)
        self.committed = list(ids) + out
        return SimpleNamespace(token_ids=out, finish_reason=self.finish, prefix_reused=reused)


class FakeRuntime:
    def __init__(self, session, replay=None, info=None, errors=()):
        self.session, self.closed = session, None
        self._replay = {"gate_pass": True, "prompts": [{"divergence_index": None}], "summary": "ok"} if replay is None else replay
        self._info = info or {"profile": "tt-quietbox-2"}
        self._errors = list(errors)

    def sampling_modules(self):
        return SimpleNamespace(Parameters=FakeParams, Request=FakeRequest, MAX_SEED=(1 << 63) - 1)

    def open(self, log):
        def close(uncertain):
            self.closed = uncertain
            return list(self._errors)                                # the cleanup errors, as DeviceRuntime._close returns them
        return D._Opened(self.session, close, self._info, self._replay)


def backend(session, replay_gate=None, **kw):
    rt = FakeRuntime(session, **kw)
    ns = SimpleNamespace(allocated_context=32768, **({} if replay_gate is None else {"replay_gate": replay_gate}))
    b = D.DemoBackend(ns, runtime=rt)
    return b, rt


class Hk:
    def __init__(self, stop_after=None):
        self.tokens, self.progress, self.polls, self.stop_after = [], [], 0, stop_after

    def on_progress(self, done, total):
        self.progress.append((done, total))

    def on_token(self, t):
        self.tokens.append(t)

    def should_stop(self):
        self.polls += 1
        return "cancel" if self.stop_after is not None and len(self.tokens) >= self.stop_after else None


def req(ids=(1, 2, 3), max_new=4, sampling=None):
    return GenRequest(max_new=max_new, ids=list(ids), sampling=sampling, keys={})


def test_start_takes_the_context_from_the_session_and_reports_the_replay():
    b, rt = backend(FakeSession())
    info = b.start(lambda m: None)
    assert b.context == 100 and info["backend"] == "demo" and info["ctx"] == 100 and info["profile"] == "tt-quietbox-2" and info["mesh"] == "1x4"
    b.close()
    assert rt.closed is False


def test_a_failed_startup_replay_stops_the_engine():
    b, _ = backend(FakeSession(), replay={"gate_pass": False, "prompts": [], "summary": "json diverged at 40"})
    with pytest.raises(D.DemoStartupError, match="json diverged at 40"):
        b.start(lambda m: None)


def test_replay_gate_report_logs_the_miss_and_serves_anyway_for_diagnosis():
    failed = {"gate_pass": False, "prompts": [], "summary": "json diverged at 40"}
    b, _ = backend(FakeSession(), replay_gate="report", replay=failed)
    logs = []
    info = b.start(logs.append)
    assert info["backend"] == "demo" and any("did NOT match" in m and "json diverged at 40" in m for m in logs)
    b, _ = backend(FakeSession(), replay_gate="require", replay=failed)
    with pytest.raises(D.DemoStartupError):
        b.start(lambda m: None)


def test_close_hands_the_cleanup_errors_to_the_caller_and_a_clean_close_returns_none_of_them():
    b, rt = backend(FakeSession(), errors=["close_mesh_device: RuntimeError: timeout"])
    b.start(lambda m: None)
    assert b.close() == ["close_mesh_device: RuntimeError: timeout"] and rt.closed is False
    assert b.close() == []                                                         # a second close is a no-op
    b, _ = backend(FakeSession())
    b.start(lambda m: None)
    assert b.close() == []


def test_cleanup_errors_end_the_protocol_layer_with_exit_1():
    s = FakeSession(script=[1])
    b, rt = backend(s, errors=["fabric disable: RuntimeError: x"])
    h = Harness(b)
    h.wait_for("READY")
    assert h.finish() == 1 and rt.closed is False


def test_greedy_request_passes_the_demos_defaults_and_streams_tokens():
    s = FakeSession(script=[11, 12, 13])
    b, _ = backend(s)
    b.start(lambda m: None)
    h = Hk()
    r = b.generate(req(max_new=3), h)
    assert h.tokens == [11, 12, 13] and r.finish == "length" and r.stop_token is None
    c = s.calls[0]
    assert c["sampling"] is None and c["speculative"] is False and c["stop_ids"] == (248046, 248044) and c["max_tokens"] == 3


def test_the_stop_token_comes_back_as_stop_token_not_through_on_token():
    s = FakeSession(script=[11, 12, 248046], finish="stop")
    b, _ = backend(s)
    b.start(lambda m: None)
    h = Hk()
    r = b.generate(req(max_new=10), h)
    assert h.tokens == [11, 12] and r.finish == "stop" and r.stop_token == 248046


def test_should_stop_ends_the_request_as_cancel():
    s = FakeSession(script=[1, 2, 3, 4, 5, 6])
    b, _ = backend(s)
    b.start(lambda m: None)
    h = Hk(stop_after=2)
    r = b.generate(req(max_new=6), h)
    assert r.finish == "cancel" and h.tokens == [1, 2]


def test_plan_is_the_sessions_reusable_prefix_and_reuse_is_reported():
    s = FakeSession(script=[5, 6])
    b, _ = backend(s)
    b.start(lambda m: None)
    b.generate(req(ids=(1, 2, 3), max_new=2), Hk())
    assert b.plan([1, 2, 3, 5, 6, 9]) == 5 and b.plan([7, 7]) == 0
    r = b.generate(req(ids=(1, 2, 3, 5, 6, 9), max_new=2), Hk())
    assert r.reused == 5


def test_progress_callback_is_set_for_the_request_and_cleared_after():
    s = FakeSession(script=[1])
    b, _ = backend(s)
    b.start(lambda m: None)
    h = Hk()
    b.generate(req(ids=list(range(1, 90)), max_new=1), h)
    assert h.progress and h.progress[-1] == (88, 88) and all(d <= t for d, t in h.progress)
    assert s.progress is None


def test_sampling_is_mapped_field_by_field_and_a_missing_seed_is_filled():
    s = FakeSession(script=[1])
    b, _ = backend(s)
    b.start(lambda m: None)
    b.generate(req(sampling=Sampling(temperature=0.7, top_p=0.8, min_p=0.05, top_k=20, penalty_repeat=1.1, penalty_freq=0.2, penalty_present=1.5, seed=9)), Hk())
    p = s.calls[0]["sampling"].parameters
    assert (p.temperature, p.top_p, p.top_k, p.presence_penalty, p.seed, p.min_p, p.frequency_penalty, p.repetition_penalty) == (0.7, 0.8, 20, 1.5, 9, 0.05, 0.2, 1.1)
    b.generate(req(sampling=Sampling(temperature=1.0)), Hk())
    seed = s.calls[1]["sampling"].parameters.seed
    b.generate(req(sampling=Sampling(temperature=1.0)), Hk())
    assert 0 <= seed < 1 << 63 and seed != s.calls[2]["sampling"].parameters.seed


def test_to_demo_sampling_clamps_top_k_zero_and_above_32():
    s = FakeSession(script=[1])
    b, _ = backend(s)
    notes = []
    b.start(notes.append)
    b.generate(req(sampling=Sampling(temperature=0.7, top_k=64, seed=1)), Hk())
    b.generate(req(sampling=Sampling(temperature=0.7, top_k=0, seed=2)), Hk())
    b.generate(req(sampling=Sampling(temperature=0.7, top_k=32, seed=3)), Hk())
    assert [c["sampling"].parameters.top_k for c in s.calls] == [32, 32, 32]
    assert any("top_k=64 clamped to 32" in m for m in notes)
    assert any("top_k=0 clamped to 32" in m for m in notes)


def test_max_new_zero_is_an_invalid_request():
    b, _ = backend(FakeSession())
    b.start(lambda m: None)
    with pytest.raises(ValueError, match="at least 1"):
        b.generate(req(max_new=0), Hk())


def test_a_request_error_is_a_value_error_and_does_not_taint_the_device():
    b, rt = backend(FakeSession(fail=ValueError("context_length_exceeded")))
    b.start(lambda m: None)
    with pytest.raises(ValueError):
        b.generate(req(), Hk())
    b.close()
    assert rt.closed is False


def test_a_device_failure_taints_the_cleanup():
    s = FakeSession(fail=RuntimeError("device timeout"))
    s.poisoned = True
    b, rt = backend(s)
    b.start(lambda m: None)
    with pytest.raises(RuntimeError):
        b.generate(req(), Hk())
    b.close()
    assert rt.closed is True                                         # the demo's cleanup skips chain.close and the program-cache clear when uncertain


def test_an_error_finish_reason_is_fatal():
    s = FakeSession(script=[300000], finish="error")
    b, rt = backend(s)
    b.start(lambda m: None)
    with pytest.raises(RuntimeError, match="outside the tokenizer"):
        b.generate(req(), Hk())
    b.close()
    assert rt.closed is True


# ----------------------------------------------------------------------------------------------- with the protocol layer
class Harness:
    """The protocol Engine in a thread on pipes, with the demo backend and a fake session."""

    def __init__(self, backend):
        r, w = os.pipe()
        self.stdin_w = os.fdopen(w, "w", buffering=1)
        self.out = io.StringIO()
        self.engine = P.Engine(backend, os.fdopen(r, "r"), P.LineWriter(self.out), lambda m: None)
        self.rc = None
        self.thread = threading.Thread(target=lambda: setattr(self, "rc", self.engine.serve()), daemon=True)
        self.thread.start()

    def lines(self):
        return self.out.getvalue().splitlines()

    def wait_for(self, prefix, timeout=10):
        t = time.monotonic() + timeout
        while time.monotonic() < t:
            if any(l.startswith(prefix) for l in self.lines()):
                return
            time.sleep(0.01)
        raise AssertionError(f"no {prefix!r} in {self.lines()}")

    def finish(self):
        self.stdin_w.write("STOP\nQUIT\n")
        self.stdin_w.flush()
        self.thread.join(10)
        return self.rc


def test_the_protocol_layer_and_the_demo_backend_agree_on_stop_token_resume_and_done():
    s = FakeSession(script=[40, 41, 248046], finish="stop")
    b, rt = backend(s)
    h = Harness(b)
    h.wait_for("READY")
    assert h.lines()[-1] == "READY 100 stop"
    h.stdin_w.write("GEN 10 1,2,3\n")
    h.wait_for("DONE")
    lines = h.lines()
    assert [l for l in lines if l.startswith("T ")] == ["T 40", "T 41", "T 248046"]
    done = [l for l in lines if l.startswith("DONE")][0].split()
    assert done[1] == "3" and done[2] == "3" and done[5] == "stop" and len(done) == 9
    assert h.finish() == 0 and rt.closed is False


def test_a_fatal_session_error_ends_with_err_fatal_exit_3_and_an_uncertain_close():
    s = FakeSession(fail=RuntimeError("fabric timeout"))
    s.poisoned = True
    b, rt = backend(s)
    h = Harness(b)
    h.wait_for("READY")
    h.stdin_w.write("GEN 4 1,2,3\n")
    h.wait_for("ERR fatal GPU error")
    h.thread.join(10)
    assert h.rc == 3 and rt.closed is True


# ----------------------------------------------------------------------------------------------- the session subclass
def test_engine_session_reports_progress_with_the_alignment_steps_and_polls_every_chunk():
    seen = {}

    class Base:
        def __init__(self):
            self.committed = [0] * 5

        def _prefill_chunked(self, token_ids, following_token, should_stop, vision=None, *, between_chunks=None, event_rows=None):
            seen["event_rows"] = event_rows
            between_chunks(128, 256)
            return "result"

    sess_mod = SimpleNamespace(Qwen38ChatSession=Base)
    driver = SimpleNamespace(alignment_steps=lambda start, count: 27 if start == 5 else 0)
    cls = D._engine_session_class(sess_mod, driver)
    s = cls()
    calls = []
    s.progress = lambda done, total: calls.append((done, total))
    assert s._prefill_chunked(list(range(300)), 7, lambda: None) == "result"
    assert calls == [(27 + 128, 300)] and seen["event_rows"] == 32                    # the demo's default is every 4 chunks; we ask for every chunk
    s.progress = None
    s._prefill_chunked(list(range(300)), 7, lambda: None)                              # no callback set: nothing raised


def test_bf4_cache_root_is_per_quantizer_id_and_the_demo_env_and_the_engine_agree(tmp_path):
    from pathlib import Path
    assert D.bf4_root(Path("/cr"), None) == Path("/cr/caches/bf4-experts") and D.bf4_root(Path("/cr"), "") == Path("/cr/caches/bf4-experts")
    assert D.bf4_root(Path("/cr"), "/q/gptq-bf4-v1-071b0d29") == Path("/cr/caches/bf4-experts-gptq-bf4-v1-071b0d29")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "serve"))
    import demo_env
    assert demo_env.bf4_root is D.bf4_root                                                 # one definition


def test_engine_main_has_the_quant_store_option():
    import engine_main as M
    ns = M.build_parser().parse_args(["--serve", "--backend", "fake", "--quant-store", "/q/x"])
    assert ns.quant_store == "/q/x" and M.build_parser().parse_args(["--serve", "--backend", "fake"]).quant_store is None


# ----------------------------------------------------------------------------------------------- P1: MTP (ADR-018) and prefill slabs
def test_chain_options_follow_the_demo_servers_derivation():
    plain = D.chain_options(SimpleNamespace())
    assert plain["command_queues"] == 1
    assert plain["chain"]["mtp"] is None and plain["chain"]["slab_rows"] is None and plain["chain"]["device_sampler"] is True
    assert plain["chain"]["mtp_sampled"] is False and plain["chain"]["mtp_ple_early"] is False and plain["chain"]["sampling"] is True
    mtp = D.chain_options(SimpleNamespace(mtp=4, prefill_slab=2048))
    assert mtp["command_queues"] == 2                                                 # the early PLE read runs on the second queue
    assert mtp["chain"]["mtp"] == 4 and mtp["chain"]["slab_rows"] == 2048
    assert mtp["chain"]["device_sampler"] is False                                    # the demo refuses the device sampler with MTP
    assert mtp["chain"]["mtp_sampled"] is True and mtp["chain"]["mtp_ple_early"] is True and mtp["chain"]["long_chunks"] is True


def test_draft_counts_come_from_the_requests_mtp_summary():
    c = SimpleNamespace(mtp={"k": 4, "passes": 10, "accepted_drafts": 23})
    assert D.draft_counts(c, 4) == (23, 40)
    assert D.draft_counts(SimpleNamespace(mtp=None), 4) == (0, 0) and D.draft_counts(c, None) == (0, 0)
    assert D.draft_counts(SimpleNamespace(), 4) == (0, 0)


class MtpSession(FakeSession):
    def complete(self, *a, **k):
        c = super().complete(*a, **k)
        c.mtp = {"k": 4, "passes": 2, "accepted_drafts": 5}
        return c


def test_with_mtp_requests_draft_and_done_reports_accepted_and_offered():
    s = MtpSession(script=[40, 41, 42], finish="length")
    rt = FakeRuntime(s)
    b = D.DemoBackend(SimpleNamespace(allocated_context=32768, mtp=4), runtime=rt)
    h = Harness(b)
    h.wait_for("READY")
    h.stdin_w.write("GEN 3 1,2,3\n")
    h.wait_for("DONE")
    done = [l for l in h.lines() if l.startswith("DONE")][0].split()
    assert s.calls[-1]["speculative"] is True
    assert done[6] == "5" and done[7] == "8" and len(done) == 9                     # serve/server.py:1573 reads f[6] accepted, f[7] offered
    assert h.finish() == 0


def test_without_mtp_requests_never_draft():
    s = MtpSession(script=[40], finish="length")
    b, _ = backend(s)
    b.start(lambda m: None)
    r = b.generate(req(max_new=1), Hk())
    assert s.calls[-1]["speculative"] is False and (r.drafts_accepted, r.drafts_offered) == (0, 0)


def test_the_startup_replay_runs_without_drafts_whatever_the_chain_holds():
    seen = []

    class S:
        def complete(self, ids, n, *, stop_ids, speculative=True):
            seen.append(speculative)
            return "c"

    s = S()
    server_mod = SimpleNamespace(replay_acceptance=lambda session, records, require_gate: [session.complete([1], 2, stop_ids=()) for _ in records])
    assert D.replay_without_drafts(server_mod, s, [1, 2]) == ["c", "c"]
    assert seen == [False, False] and "complete" not in vars(s)                      # the instance is restored


def test_prefill_event_rows_zero_hands_the_cadence_back_to_the_demo():
    seen = {}

    class Base:
        committed = []

        def _prefill_chunked(self, token_ids, following_token, should_stop, vision=None, *, between_chunks=None, event_rows=None):
            seen["event_rows"] = event_rows

    driver = SimpleNamespace(alignment_steps=lambda start, count: 0)
    D._engine_session_class(SimpleNamespace(Qwen38ChatSession=Base), driver, event_rows=0)()._prefill_chunked([1, 2], 3, lambda: None)
    assert seen["event_rows"] is None
    D._engine_session_class(SimpleNamespace(Qwen38ChatSession=Base), driver, event_rows=128)()._prefill_chunked([1, 2], 3, lambda: None)
    assert seen["event_rows"] == 128


def test_engine_main_has_the_p1_options():
    import engine_main as M
    ns = M.build_parser().parse_args(["--serve", "--backend", "fake"])
    assert ns.mtp is None and ns.prefill_slab is None and ns.prefill_event_rows == 32
    ns = M.build_parser().parse_args(["--serve", "--mtp", "4", "--prefill-slab", "2048", "--prefill-event-rows", "0"])
    assert ns.mtp == 4 and ns.prefill_slab == 2048 and ns.prefill_event_rows == 0
    ns = M.build_parser().parse_args(["--serve", "--prefill-slab", "512,2048,1024"])
    assert ns.prefill_slab == (2048, 1024, 512) and D.chain_options(ns)["chain"]["slab_rows"] == (2048, 1024, 512)
    for refused in ("2048,2048", "4096", "2048,256", "x"):
        with pytest.raises(SystemExit):
            M.build_parser().parse_args(["--serve", "--prefill-slab", refused])
    with pytest.raises(SystemExit):
        M.build_parser().parse_args(["--serve", "--prefill-slab", "1000"])            # a multiple of 512 up to 2048 (docs/PREFILL.md)


def test_the_weights_source_names_the_caches_and_two_sources_are_refused():
    from pathlib import Path
    ns = SimpleNamespace(allocated_context=32768, hardware_profile="tt-quietbox-2")
    assert D.weights_source(ns) is None and D.cache_label(ns, None) == "c32768-tt-quietbox-2"
    ns.pack, ns.pack_tier = "/packs/x", "Q2_0"
    src = D.weights_source(ns, lambda: "abc123")
    assert src == "pack-Q2_0-abc123" and D.cache_label(ns, src) == "c32768-tt-quietbox-2-pack-Q2_0-abc123"
    assert D.bf4_root(Path("/cr"), src) == Path("/cr/caches/bf4-experts-pack-Q2_0-abc123")
    ns.quant_store = "/q/s"
    with pytest.raises(D.DemoStartupError, match="two weight sources"):
        D.weights_source(ns)
    import engine_main as M
    a = M.build_parser().parse_args(["--serve", "--pack", "/p", "--pack-tier", "IQ3_S"])
    assert a.pack == "/p" and a.pack_tier == "IQ3_S" and M.build_parser().parse_args(["--serve"]).pack is None
