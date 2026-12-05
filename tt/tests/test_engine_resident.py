"""`--decode resident` (tt/engine/engine_resident.py and its wiring in engine_demo / engine_main / make_run_config), device-free with a fake session,
a fake resident and a fake chain: the switches from one N, the view of the demo's state, the per-request flow (prefill_external -> start -> steps ->
stop and reset), the build order around construct_chain's warm hook, the close order, the start-up replay through the resident, and INFO."""
import argparse
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import engine_demo as D
import engine_resident as R
from engine_backend import GenRequest, Sampling

ROOT = Path(__file__).resolve().parents[2]
MIN_ROWS = 16                                    # the demo's CHUNK_PREFILL_MIN_ROWS (qwen38_chat_session.py:100; test_r6_demo_contract pins it)
EOS = D.EOS_IDS[0]


# ---- fakes ----------------------------------------------------------------------------------------------------------------------------------
class FakeSession:
    """The parts of the demo's Qwen38ChatSession the resident path calls."""

    def __init__(self, events, context_limit=1000, stop_in_prefill=False):
        self.events, self.context_limit, self.stop_in_prefill = events, context_limit, stop_in_prefill
        self.poisoned, self.progress, self.committed = False, None, []

    def require_budget(self, prompt_tokens, max_tokens):
        if max_tokens > self.context_limit - prompt_tokens:
            raise ValueError(f"context_length_exceeded: {prompt_tokens} + {max_tokens}")
        return max_tokens

    def reset(self):
        self.events.append(("session.reset",))

    def reusable_prefix(self, ids):
        return (len(self.committed), "extends") if self.committed and list(ids[: len(self.committed)]) == self.committed else (0, "reset")

    def prefill_external(self, ids, should_stop=None):
        self.events.append(("prefill_external", len(ids)))
        if len(ids) - 1 < MIN_ROWS:
            return None
        for done in range(32, len(ids) - 1, 32):
            if self.progress:
                self.progress(done, len(ids) - 1)
            if self.stop_in_prefill and should_stop is not None and should_stop():
                return SimpleNamespace(position=done, ple_context=(1, 2), timing=None, stopped="cancel")
        self.committed = list(ids[:-1])
        return SimpleNamespace(position=len(ids) - 1, ple_context=(ids[-3], ids[-2]), stopped=None,
                               timing=SimpleNamespace(chunks=3, long_chunks=1, slabs=2, handoff_ms=1.5))

    def complete(self, ids, max_tokens, *, stop_ids=(), on_token=None, should_stop=None, sampling=None, speculative=True):
        self.events.append(("session.complete", len(ids), speculative))
        if on_token is not None:
            on_token(7)
        return SimpleNamespace(token_ids=[7], finish_reason="length", prefix_reused=0)


class FakeResident:
    """The resident's calls (engine_resident module docstring). `script`: the tokens step() returns in turn."""

    def __init__(self, events, script=(), fail_at=None, error=RuntimeError):
        self.events, self.script, self.fail_at, self.error = events, list(script), fail_at, error
        self.steps, self.fed = 0, []
        self.info = {"l1_bytes": 1234, "resident_trace": "on"}
        self.samples = True                              # the fake draws sampled requests (the real v1 is greedy only)

    @classmethod
    def build(cls, view, *, log):
        view.chain.events.append(("resident.build", view))
        return cls(view.chain.events, script=[5, 6, EOS])

    def capture(self):
        self.events.append(("resident.capture",))

    def start(self, position, token, ple_context, *, sampling, from_demo):
        self.events.append(("resident.start", position, token, ple_context, sampling, from_demo))
        self.fed = [token]

    def step(self, force=None):
        if self.fail_at is not None and self.steps == self.fail_at:
            raise self.error("resident step failed")
        self.steps += 1
        if force is not None:
            self.fed.append(force)
            self.events.append(("resident.step", "force", force))
            return 0
        t = self.script.pop(0) if self.script else 9
        self.fed.append(t)
        self.events.append(("resident.step", t))
        return t

    def stop(self):
        self.events.append(("resident.stop",))

    def reset(self):
        self.events.append(("resident.reset",))

    def close(self):
        self.events.append(("resident.close",))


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


def names(events):
    return [e[0] for e in events]


def flow(script=(), **kw):
    ev = []
    s = FakeSession(ev, **{k: v for k, v in kw.items() if k in ("context_limit", "stop_in_prefill")})
    r = FakeResident(ev, script=script, **{k: v for k, v in kw.items() if k in ("fail_at", "error")})
    return R.ResidentFlow(s, r, vocab=D.VOCAB), ev


def run(f, ids, max_new=8, hooks=None, sampling=None):
    h = hooks or Hk()
    return f.run(ids, max_new, stop_ids=D.EOS_IDS, on_token=h.on_token, should_stop=h.should_stop, sampling=sampling, on_progress=h.on_progress), h


PROMPT = list(range(100, 140))                    # 40 tokens: the chunked prefill


# ---- switches -----------------------------------------------------------------------------------------------------------------------------
def test_one_n_gives_the_kernel_config_buffer_and_the_worker_l1(monkeypatch):
    monkeypatch.delenv("RESIDENT_QSA_CHIPSPLIT", raising=False)
    e = R.resident_env(48)
    assert e == {"QWEN38_PREFILL_HANDOFF": "external", "RESIDENT_MODEL": "flashnext", "RESIDENT_KCB_EXTRA_KB": "48",
                 "QWEN38_WORKER_L1_SIZE": str(1_460_288 - 48 * 1024), "RESIDENT_QSA_INPLACE": "1",
                 "RESIDENT_SIZE_OS": "0", "RESIDENT_QSA_DEBUG": "0", "RESIDENT_QSA_CHIPSPLIT": "1", "RESIDENT_FABRIC_RING": "0"}
    assert e["QWEN38_WORKER_L1_SIZE"] == "1411136"
    assert R.resident_env(48, fabric="ring") == dict(e, RESIDENT_FABRIC_RING="1")         # the hubs over the ring with --fabric ring
    assert R.resident_env(0)["QWEN38_WORKER_L1_SIZE"] == "1460288"
    assert all(int(R.resident_env(n)["QWEN38_WORKER_L1_SIZE"]) % 64 == 0 for n in range(0, 257, 8))    # the demo's switch wants a multiple of 64
    for bad in (-1, 257, 4.0, True, "48"):
        with pytest.raises(R.ResidentConfigError):
            R.resident_env(bad)


def test_the_worker_l1_base_is_the_residents():
    """BH_WORKER_L1 here is qwen36_resident/common.py's (that module imports ttnn, so it is read as text)."""
    src = (ROOT / "tt" / "resident" / "qwen36_resident" / "common.py").read_text()
    base = int(re.search(r"^BH_L1_UNRESERVED_BASE = (\d+)$", src, re.M).group(1))
    assert re.search(r"^BH_WORKER_L1 = 1536 \* 1024 - BH_L1_UNRESERVED_BASE$", src, re.M)
    assert R.BH_WORKER_L1 == 1536 * 1024 - base
    assert 'os.environ.get("RESIDENT_KCB_EXTRA_KB", "0")' in src and 'os.environ.get("RESIDENT_MODEL"' in src


def test_the_chip_split_is_on_unless_the_run_turns_it_off(monkeypatch):
    """RESIDENT_QSA_CHIPSPLIT: on by default (P1 R6 + R4.3d); "0" in the run's environment keeps it off (the split-on / split-off A/B), and
    the check before ttnn (engine_demo.open: os.environ against resident_env) agrees with what apply_resident_env set"""
    monkeypatch.delenv("RESIDENT_QSA_CHIPSPLIT", raising=False)
    env = {}
    assert R.apply_resident_env(env, 32)["RESIDENT_QSA_CHIPSPLIT"] == "1" and env["RESIDENT_QSA_CHIPSPLIT"] == "1"
    env = {"RESIDENT_QSA_CHIPSPLIT": "0"}
    assert R.apply_resident_env(env, 32)["RESIDENT_QSA_CHIPSPLIT"] == "0" and env["RESIDENT_QSA_CHIPSPLIT"] == "0"
    for v in ("", "1", "yes"):
        env = {"RESIDENT_QSA_CHIPSPLIT": v}
        if v in ("", "1"):
            assert R.apply_resident_env(env, 32)["RESIDENT_QSA_CHIPSPLIT"] == "1"
        else:
            with pytest.raises(R.ResidentConfigError, match="RESIDENT_QSA_CHIPSPLIT"):
                R.apply_resident_env(env, 32)
    monkeypatch.setenv("RESIDENT_QSA_CHIPSPLIT", "0")
    assert R.resident_env(32)["RESIDENT_QSA_CHIPSPLIT"] == "0"


def test_the_environment_takes_the_values_once_and_refuses_a_different_n(monkeypatch):
    monkeypatch.delenv("RESIDENT_QSA_CHIPSPLIT", raising=False)
    env = {"QWEN38_SLAB_PAD": "1"}
    R.apply_resident_env(env, 48)
    assert env["RESIDENT_KCB_EXTRA_KB"] == "48" and env["QWEN38_WORKER_L1_SIZE"] == "1411136" and env["QWEN38_SLAB_PAD"] == "1"
    R.apply_resident_env(env, 48)                                     # the same values again: fine
    with pytest.raises(R.ResidentConfigError, match="QWEN38_WORKER_L1_SIZE"):
        R.apply_resident_env({"QWEN38_WORKER_L1_SIZE": "1435712"}, 48)
    with pytest.raises(R.ResidentConfigError, match="QWEN38_PREFILL_HANDOFF"):
        R.apply_resident_env({"QWEN38_PREFILL_HANDOFF": "demo"}, 48)
    for k, bad in (("RESIDENT_QSA_INPLACE", "0"), ("RESIDENT_SIZE_OS", "1"), ("RESIDENT_QSA_DEBUG", "1")):     # the resident's build switches
        with pytest.raises(R.ResidentConfigError, match=k):
            R.apply_resident_env({k: bad}, 48)
    ok = {"RESIDENT_SIZE_OS": "", "RESIDENT_QSA_DEBUG": "0"}                     # empty or equal: taken over
    R.apply_resident_env(ok, 48)
    assert ok["RESIDENT_SIZE_OS"] == "0" and ok["RESIDENT_QSA_INPLACE"] == "1"


def test_engine_main_sets_the_resident_variables_before_ttnn(tmp_path, monkeypatch):
    import engine_main as M
    env = {}
    monkeypatch.setattr(os, "environ", env)
    monkeypatch.delitem(sys.modules, "ttnn", raising=False)                       # a demo test in this process may have imported it
    ns = argparse.Namespace(hardware_profile="tt-quietbox-2", cache_root=str(tmp_path), mesh_descriptor=None, decode="resident", resident_kcb_kb=32)
    saved = list(sys.path)
    try:
        M.demo_environment(ns)
        assert env["RESIDENT_KCB_EXTRA_KB"] == "32" and env["QWEN38_WORKER_L1_SIZE"] == str(1_460_288 - 32 * 1024)
        assert env["QWEN38_PREFILL_HANDOFF"] == "external" and env["RESIDENT_MODEL"] == "flashnext"
        env2 = {"QWEN38_WORKER_L1_SIZE": "1000000"}
        monkeypatch.setattr(os, "environ", env2)
        with pytest.raises(SystemExit, match="already holds"):
            M.demo_environment(ns)
        env4 = {}
        monkeypatch.setattr(os, "environ", env4)
        M.demo_environment(argparse.Namespace(hardware_profile="tt-quietbox-2", cache_root=str(tmp_path), mesh_descriptor=None, decode="resident-idle",
                                              resident_kcb_kb=48))
        assert env4["QWEN38_WORKER_L1_SIZE"] == "1411136" and env4["QWEN38_PREFILL_HANDOFF"] == "external"
        env3 = {}
        monkeypatch.setattr(os, "environ", env3)
        M.demo_environment(argparse.Namespace(hardware_profile="tt-quietbox-2", cache_root=str(tmp_path), mesh_descriptor=None, decode="demo"))
        assert "RESIDENT_KCB_EXTRA_KB" not in env3 and "QWEN38_PREFILL_HANDOFF" not in env3
    finally:
        sys.path[:] = saved


def test_engine_main_options_and_refusals(capsys):
    import engine_main as M
    ns = M.build_parser().parse_args(["--serve"])
    assert ns.decode == "demo" and ns.resident_kcb_kb is None and ns.replay_gate is None   # (entry() resolves N: 32, resident-mtp 48)
    ns = M.build_parser().parse_args(["--serve", "--decode", "resident", "--resident-kcb-kb", "24"])
    assert ns.decode == "resident" and ns.resident_kcb_kb == 24
    base = ["--serve", "--hardware-profile", "tt-quietbox-2", "--checkpoint", "/nonexistent", "--decode", "resident"]
    assert M.entry([*base, "--mtp", "4"]) == 2 and "--mtp" in capsys.readouterr().err
    assert M.entry([*base, "--resident-kcb-kb", "300"]) == 2
    assert M.entry(["--serve", "--backend", "fake", "--decode", "resident"]) == 2 and "demo backend" in capsys.readouterr().err
    assert M.entry([*base[:-1], "resident-idle", "--mtp", "4"]) == 2 and "resident-idle" in capsys.readouterr().err


def test_the_replay_gate_defaults_to_report_with_the_resident_decode_only():
    assert D.replay_gate_mode(SimpleNamespace()) == "require"
    assert D.replay_gate_mode(SimpleNamespace(decode="demo", replay_gate=None)) == "require"
    assert D.replay_gate_mode(SimpleNamespace(decode="resident", replay_gate=None)) == "report"
    assert D.replay_gate_mode(SimpleNamespace(decode="resident", replay_gate="require")) == "require"
    with pytest.raises(D.DemoStartupError):
        D.decode_mode(SimpleNamespace(decode="lanes"))


def test_the_chain_runs_without_mtp_under_the_resident_decode():
    opts = D.chain_options(SimpleNamespace(decode="resident", prefill_slab=(2048, 1024, 512)))
    assert opts["chain"]["mtp"] is None and opts["command_queues"] == 1 and opts["chain"]["chunked_prefill"] is True
    with pytest.raises(D.DemoStartupError, match="without MTP"):
        D.chain_options(SimpleNamespace(decode="resident", mtp=4))


def test_make_run_config_passes_the_decode_and_turns_mtp_off(tmp_path):
    sys.path.insert(0, str(ROOT / "tt" / "serve"))
    import make_run_config as M
    a = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", decode="resident", resident_kcb_kb=48)["args"]
    assert a[a.index("--decode") + 1] == "resident" and a[a.index("--resident-kcb-kb") + 1] == "48" and "--mtp" not in a
    assert "--decode" not in M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache")["args"]
    with pytest.raises(SystemExit):
        M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", decode="resident", mtp=4)


# ---- the view -----------------------------------------------------------------------------------------------------------------------------------
class FakeStreamer:
    def __init__(self):
        self.active, self.borrowed = None, []

    @contextmanager
    def layer(self, layer_index, *, namespace="backbone"):
        assert self.active is None
        self.active = layer_index
        self.borrowed.append(layer_index)
        try:
            yield (f"w01-{layer_index}", f"w2-{layer_index}")
        finally:
            self.active = None


def fake_chain(mtp=None, swap=None):
    def gen(L):
        if R.is_qsa(L):
            att = SimpleNamespace(packed_kv_cache=f"kv{L}", compressed_index_cache=f"ci{L}", raw_key_ring=f"ring{L}")
        else:
            att = SimpleNamespace(recurrent=f"rec{L}")
        return SimpleNamespace(layer_index=L, attention=att, ple=None)

    def rows(L):
        att = SimpleNamespace(kept_raw=f"kept{L}") if R.is_qsa(L) else SimpleNamespace(history=f"hist{L}")
        return SimpleNamespace(layer_index=L, attention=att, ple=SimpleNamespace(history="ple-hist") if L == 1 else None)

    layers = [gen(L) for L in range(48)]
    if swap:
        layers[swap[0]], layers[swap[1]] = layers[swap[1]], layers[swap[0]]
    lookup = SimpleNamespace(lookup_token=lambda token, context: (f"rows{token}", (context or (0, 0))[1:] + (token,)))
    model = SimpleNamespace(layers=[SimpleNamespace(ple=SimpleNamespace(resident_lookup=lookup) if L == 1 else None) for L in range(48)])
    return SimpleNamespace(mtp=mtp, state=SimpleNamespace(layers=tuple(layers)), chunk_state=SimpleNamespace(layers=tuple(rows(L) for L in range(48))),
                           mesh="mesh", allocated_context=131072, built_target=SimpleNamespace(model=model),
                           construction=SimpleNamespace(builder=SimpleNamespace(expert_streamer=FakeStreamer())), events=[])


def test_the_view_takes_the_tables_paths():
    c = fake_chain()
    v = R.DemoStateView.from_chain(c, pack="PACK")
    assert [q.layer for q in v.qsa] == list(range(3, 48, 4))
    assert v.qsa[0] == R.QsaView(3, "kv3", "ci3", "ring3", "kept3")
    assert [L for L, _ in v.gdn_recurrent] == [L for L in range(48) if L % 4 != 3] and len(v.gdn_recurrent) == 36
    assert v.gdn_recurrent[0] == (0, "rec0") and v.gdn_history[-1] == (46, "hist46")
    assert v.ple_history == "ple-hist" and v.mesh == "mesh" and v.allocated_context == 131072 and v.pack == "PACK"
    assert v.routed[0] == (0, "w01-0", "w2-0") and len(v.routed) == 48
    assert c.construction.builder.expert_streamer.active is None and c.construction.builder.expert_streamer.borrowed == list(range(48))
    assert v.ple_lookup(5, None) == ("rows5", (0, 5))
    import r6_handoff
    assert v.rope_rows is r6_handoff.rope_rows                                   # the demo's fp32 path (test_r6_handoff pins it against mrope)


def test_the_view_refuses_an_mtp_chain_and_a_shuffled_layer():
    with pytest.raises(R.ResidentConfigError, match="without MTP"):
        R.DemoStateView.from_chain(fake_chain(mtp=object()))
    with pytest.raises(R.ResidentConfigError, match="layer state 3"):
        R.DemoStateView.from_chain(fake_chain(swap=(3, 4)))


# ---- one request -------------------------------------------------------------------------------------------------------------------------
def test_a_prompt_is_prefilled_then_handed_to_the_resident_which_decodes_to_the_stop_token():
    f, ev = flow(script=[5, 6, EOS])
    r, h = run(f, PROMPT)
    assert names(ev) == ["prefill_external", "resident.start", "resident.step", "resident.step", "resident.step", "resident.stop", "resident.reset"]
    assert ev[1] == ("resident.start", 39, 139, (137, 138), None, True)          # P = the last prompt token's position, fed with its n-gram context
    assert r.finish == "stop" and r.stop_token == EOS and r.token_ids == [5, 6, EOS] and h.tokens == [5, 6]   # the stop token is not streamed
    assert r.prefill_mode == "chunked" and r.position == 39 and f.unclean is False
    assert h.polls >= 3                                                           # should_stop before every step


def test_max_new_ends_with_length_and_cancel_ends_the_loop():
    f, ev = flow(script=[5, 6, 7, 8])
    r, h = run(f, PROMPT, max_new=2)
    assert r.finish == "length" and h.tokens == [5, 6] and names(ev)[-2:] == ["resident.stop", "resident.reset"]
    f, ev = flow(script=[5, 6, 7, 8])
    r, h = run(f, PROMPT, hooks=Hk(stop_after=1))
    assert r.finish == "cancel" and h.tokens == [5] and names(ev)[-2:] == ["resident.stop", "resident.reset"]


def test_a_stop_during_the_prefill_never_starts_the_resident():
    f, ev = flow(script=[5], stop_in_prefill=True)
    r, h = run(f, list(range(100, 300)), hooks=Hk(stop_after=0))
    assert r.finish == "cancel" and r.token_ids == [] and "resident.start" not in names(ev)


def test_a_short_prompt_is_teacher_forced_on_the_resident_from_the_zero_state():
    f, ev = flow(script=[5, EOS])
    ids = list(range(200, 210))                                                    # 10 tokens: under the chunked prefill's 16 rows
    r, h = run(f, ids)
    assert ev[0] == ("prefill_external", 10) and ev[1] == ("resident.start", 0, 200, None, None, False)
    assert [e[2] for e in ev if e[:2] == ("resident.step", "force")] == ids[1:]
    assert r.prefill_mode == "teacher_forced" and r.forced_tokens == 9 and r.position == 9 and h.tokens == [5]
    assert h.progress[-1] == (9, 9)


def test_a_request_over_the_context_is_refused_before_the_device():
    f, ev = flow()
    with pytest.raises(ValueError, match="context_length_exceeded"):
        run(f, PROMPT, max_new=990)
    assert ev == [] and f.unclean is False


def test_a_failure_after_the_device_was_touched_is_fatal_and_unclean():
    f, ev = flow(script=[5, 6], fail_at=1)
    with pytest.raises(RuntimeError, match="resident step failed"):
        run(f, PROMPT)
    assert f.unclean is True
    f, ev = flow(script=[5, 6], fail_at=0, error=ValueError)
    with pytest.raises(RuntimeError, match="after the device was touched"):            # not a request error: the engine must exit
        run(f, PROMPT)
    assert f.unclean is True


def test_a_token_outside_the_vocabulary_is_fatal():
    f, ev = flow(script=[D.VOCAB])
    with pytest.raises(RuntimeError, match="outside the vocabulary"):
        run(f, PROMPT)
    assert f.unclean is True


def test_sampling_maps_to_the_residents_four_words_and_the_rest_goes_to_the_demo():
    assert R.resident_sampling(None) is None
    s = Sampling(temperature=0.7, top_p=0.9, top_k=40, seed=11)
    assert R.resident_sampling(s) == (0.7, 40, 0.9, 11)
    assert R.resident_sampling(Sampling(temperature=0.7), seed_source=lambda: 99)[3] == 99
    for extra in (dict(min_p=0.05), dict(penalty_repeat=1.1), dict(penalty_freq=0.2), dict(penalty_present=0.5)):
        assert R.needs_demo_decode(Sampling(temperature=0.7, **extra))
        with pytest.raises(ValueError):
            R.resident_sampling(Sampling(temperature=0.7, **extra))
    assert not R.needs_demo_decode(None) and not R.needs_demo_decode(s)
    assert R.needs_demo_decode(s, samples=False) and not R.needs_demo_decode(None, samples=False)     # v1: greedy only on the resident


# ---- the backend ------------------------------------------------------------------------------------------------------------------------------
class FakeRuntime:
    def __init__(self, session, flow_, info=None):
        self.session, self.flow, self.closed = session, flow_, None
        self.info = info or {"profile": "tt-quietbox-2", "decode": "resident"}

    def sampling_modules(self):
        class Params:
            def __init__(self, **kw):
                self.__dict__.update(kw)
        return SimpleNamespace(Parameters=Params, MAX_SEED=2**63 - 1, Request=lambda p: SimpleNamespace(parameters=p))

    def open(self, log):
        def close(uncertain):
            self.closed = uncertain
            return []
        return D._Opened(self.session, close, self.info, {"gate_pass": True, "prompts": [], "summary": "0/0"}, flow=self.flow)


def resident_backend(script=(EOS,), start=True, **kw):
    ev = []
    s = FakeSession(ev)
    f = R.ResidentFlow(s, FakeResident(ev, script=script, **kw), vocab=D.VOCAB)
    rt = FakeRuntime(s, f)
    b = D.DemoBackend(SimpleNamespace(allocated_context=32768, decode="resident"), runtime=rt)
    logs = []
    info = b.start(logs.append) if start else None
    return b, rt, ev, info, logs


def test_the_backend_runs_requests_through_the_flow_and_done_has_no_drafts_and_no_reuse():
    b, rt, ev, info, _ = resident_backend(script=[5, 6, EOS])
    assert info["decode"] == "resident"
    s = rt.session
    s.committed = PROMPT[:20]
    assert b.plan(PROMPT) == 0                                                    # prefix reuse is R6 8.8 (later)
    h = Hk()
    res = b.generate(GenRequest(max_new=8, ids=PROMPT, sampling=None, keys={}), h)
    assert res.finish == "stop" and res.stop_token == EOS and res.reused == 0 and (res.drafts_accepted, res.drafts_offered) == (0, 0)
    assert h.tokens == [5, 6] and s.progress is None and h.progress                # prefill progress reached the hooks
    assert b.close() == [] and rt.closed is False


def test_a_penalty_request_decodes_on_the_demo_after_a_reset_and_is_counted():
    b, rt, ev, _, logs = resident_backend()
    res = b.generate(GenRequest(max_new=2, ids=PROMPT, sampling=Sampling(temperature=0.8, penalty_repeat=1.1), keys={}), Hk())
    assert names(ev) == ["session.reset", "session.complete"] and ev[1][2] is False      # no drafts
    assert res.finish == "length" and b.fallbacks == 1 and any("resident_fallbacks=1" in m for m in logs)
    b.generate(GenRequest(max_new=2, ids=PROMPT, sampling=Sampling(temperature=0.8, min_p=0.05), keys={}), Hk())
    assert b.fallbacks == 2 and any("resident_fallbacks=2" in m for m in logs)


def test_a_greedy_only_resident_sends_every_sampled_request_to_the_demo():
    b, rt, ev, _, logs = resident_backend(script=[5, EOS])
    del b.flow.resident.samples                                                  # the v1 resident declares nothing: greedy only
    b.generate(GenRequest(max_new=2, ids=PROMPT, sampling=Sampling(temperature=0.8, seed=3), keys={}), Hk())
    assert names(ev) == ["session.reset", "session.complete"] and b.fallbacks == 1
    ev.clear()
    res = b.generate(GenRequest(max_new=4, ids=PROMPT, sampling=None, keys={}), Hk())
    assert res.finish == "stop" and "resident.start" in names(ev) and b.fallbacks == 1


def test_neutral_min_p_and_penalties_stay_on_the_resident():
    b, rt, ev, _, logs = resident_backend(script=[5, EOS])
    neutral = Sampling(temperature=0.8, top_p=0.95, top_k=20, min_p=0.0, penalty_repeat=1.0, penalty_freq=0.0, penalty_present=0.0, seed=3)
    res = b.generate(GenRequest(max_new=4, ids=PROMPT, sampling=neutral, keys={}), Hk())
    assert res.finish == "stop" and b.fallbacks == 0 and "session.complete" not in names(ev)
    assert [e for e in ev if e[0] == "resident.start"][0][4] == (0.8, 20, 0.95, 3)


def test_resident_idle_builds_the_resident_but_serves_on_the_demo():
    ev = []
    s = FakeSession(ev)
    rt = FakeRuntime(s, None, info={"decode": "resident-idle"})
    ns = SimpleNamespace(allocated_context=32768, decode="resident-idle")
    b = D.DemoBackend(ns, runtime=rt)
    assert b.start(lambda m: None)["decode"] == "resident-idle" and b.flow is None
    assert D.replay_gate_mode(ns) == "require"                                   # the demo's own records, the demo's decode
    s.committed = PROMPT[:10]
    assert b.plan(PROMPT) == 10                                                  # the demo's reuse is untouched
    b.generate(GenRequest(max_new=2, ids=PROMPT, sampling=None, keys={}), Hk())
    assert names(ev) == ["session.complete"]
    assert D.chain_options(ns)["chain"]["mtp"] is None
    with pytest.raises(D.DemoStartupError):
        D.chain_options(SimpleNamespace(decode="resident-idle", mtp=4))
    assert R.builds_resident("resident-idle") and R.builds_resident("resident") and not R.builds_resident("demo")


def test_a_resident_failure_makes_the_close_uncertain():
    b, rt, ev, _, _ = resident_backend(script=[5, 6], fail_at=1)
    with pytest.raises(RuntimeError):
        b.generate(GenRequest(max_new=8, ids=PROMPT, sampling=None, keys={}), Hk())
    b.close()
    assert rt.closed is True


def test_a_request_error_stays_a_request_error():
    b, rt, ev, _, _ = resident_backend()
    with pytest.raises(ValueError):
        b.generate(GenRequest(max_new=990, ids=PROMPT, sampling=None, keys={}), Hk())
    b.close()
    assert rt.closed is False


def test_a_runtime_without_the_flow_is_refused_under_the_resident_decode():
    ev = []
    rt = FakeRuntime(FakeSession(ev), None)
    with pytest.raises(D.DemoStartupError, match="did not build"):
        D.DemoBackend(SimpleNamespace(allocated_context=32768, decode="resident"), runtime=rt).start(lambda m: None)


# ---- build order, replay, close order, INFO ------------------------------------------------------------------------------------------------------
class FakeSessMod:
    """construct_chain as the demo orders it: warm pass, warm hook, misses forbidden, captures (qwen38_chat_session.py:2818-2836, 3145)."""

    def __init__(self, call_hook=True):
        self.call_hook = call_hook

    def construct_chain(self, prepared, mesh, *, marker, warm_hook, **kw):
        c = fake_chain()
        c.events.append(("demo.warm",))
        if warm_hook is not None and self.call_hook:
            warm_hook(c)
        c.events.append(("demo.misses_forbidden",))
        c.events.append(("demo.capture",))
        self.chain = c
        return c


def test_the_resident_is_built_in_the_warm_hook_and_captures_after_the_demo():
    sm, built, marks = FakeSessMod(), {}, []
    chain = D.construct_with_resident(sm, "prepared", "mesh", marker=marks.append, chain_opts={}, resident_cls=FakeResident, pack="PACK",
                                      log=lambda m: None, built=built)
    order = names(chain.events)
    assert order == ["demo.warm", "resident.build", "demo.misses_forbidden", "demo.capture", "resident.capture"]
    view = chain.events[1][1]
    assert view.pack == "PACK" and view.chain is chain and isinstance(built["resident"], FakeResident)
    assert marks == ["before-resident-build", "after-resident-build", "before-resident-capture", "after-resident-capture"]
    with pytest.raises(D.DemoStartupError, match="warm hook"):
        D.construct_with_resident(FakeSessMod(call_hook=False), "p", "m", marker=lambda m: None, chain_opts={}, resident_cls=FakeResident, pack=None,
                                  log=lambda m: None, built={})
    plain = D.construct_with_resident(FakeSessMod(), "p", "m", marker=lambda m: None, chain_opts={}, resident_cls=None, pack=None, log=lambda m: None,
                                      built={})
    assert names(plain.events) == ["demo.warm", "demo.misses_forbidden", "demo.capture"]


def test_the_startup_replay_goes_through_the_resident_path():
    ev = []
    s = FakeSession(ev)
    f = R.ResidentFlow(s, FakeResident(ev, script=[5, 6, 7, EOS, 8]), vocab=D.VOCAB)
    seen = {}

    def replay_acceptance(session, records, require_gate):
        session.reset()
        c = session.complete(records[0]["prompt_token_ids"], 5, stop_ids=())
        seen.update(tokens=c.token_ids, mode=c.prefill_mode, slabs=c.prefill_slabs, handoff=c.prefill_handoff_ms, mtp=c.mtp)
        return {"gate_pass": c.token_ids == records[0]["generated_token_ids"], "prompts": []}

    out = D.replay_through_resident(SimpleNamespace(replay_acceptance=replay_acceptance), s, f, [{"prompt_token_ids": PROMPT, "generated_token_ids": [5, 6, 7, EOS, 8]}])
    assert out["gate_pass"] and seen == {"tokens": [5, 6, 7, EOS, 8], "mode": "chunked", "slabs": 2, "handoff": 1.5, "mtp": None}   # stop_ids=(): no stop
    assert "complete" not in s.__dict__ and names(ev)[:3] == ["session.reset", "prefill_external", "resident.start"]


def test_the_resident_closes_before_the_chain_and_the_mesh_and_not_at_all_when_uncertain():
    ev = []
    ttnn = SimpleNamespace(synchronize_device=lambda m: ev.append("sync"), close_mesh_device=lambda m: ev.append("mesh.close"),
                           set_fabric_config=lambda c: ev.append("fabric.off"), FabricConfig=SimpleNamespace(DISABLED=0))
    mesh = SimpleNamespace(disable_and_clear_program_cache=lambda: ev.append("cache.clear"))
    chain = SimpleNamespace(close=lambda: ev.append("chain.close"))
    resident = SimpleNamespace(close=lambda: ev.append("resident.close"))
    assert D.DeviceRuntime._close(ttnn, mesh, chain, True, uncertain=False, log=lambda m: None, resident=resident) == []
    assert ev == ["resident.close", "chain.close", "sync", "cache.clear", "mesh.close", "fabric.off"]
    ev.clear()
    D.DeviceRuntime._close(ttnn, mesh, chain, True, uncertain=True, log=lambda m: None, resident=resident)
    assert ev == ["mesh.close", "fabric.off"]


def test_info_names_the_decode_the_one_n_the_worker_l1_and_the_buckets():
    env = dict(R.resident_env(48), QWEN38_QSA_BLOCK_BUCKETS="1")
    i = R.info_pairs(48, env, {"l1_bytes": 1234, "resident_trace": "on"})
    assert i == {"decode": "resident", "kcb_extra_kb": "48", "worker_l1": "1411136", "qsa_buckets": "on", "prefix_reuse": "off",
                 "resident_l1_bytes": "1234", "resident_trace": "on"}
    assert R.info_pairs(0, {})["qsa_buckets"] == "off" and R.info_pairs(0, {})["worker_l1"] == "default"


def test_the_resident_entry_is_module_colon_class(monkeypatch):
    with pytest.raises(R.ResidentConfigError):
        R.load_resident_class("no_colon")
    monkeypatch.setenv(R.RESIDENT_ENTRY_ENV, "engine_resident:ResidentFlow")
    assert R.load_resident_class() is R.ResidentFlow


def test_r6_check_reports_the_first_difference_of_two_streams():
    import r6_check
    assert r6_check.first_difference([1, 2, 3], [1, 2, 3]) is None
    assert r6_check.first_difference([1, 2, 3], [1, 5, 3]) == 1
    assert r6_check.first_difference([1, 2], [1, 2, 3]) == 2


def test_the_protocol_layer_streams_the_residents_tokens_and_done_keeps_nine_fields():
    from test_engine_demo import Harness
    b, rt, ev, _, _ = resident_backend(script=[40, 41, EOS], start=False)
    h = Harness(b)
    h.wait_for("READY")
    h.stdin_w.write(f"GEN 10 {','.join(map(str, PROMPT))}\n")
    h.wait_for("DONE")
    lines = h.lines()
    assert not any(l.startswith("RESUME") for l in lines)                        # no reuse in this mode
    assert [l for l in lines if l.startswith("T ")] == ["T 40", "T 41", f"T {EOS}"]
    done = [l for l in lines if l.startswith("DONE")][0].split()
    assert len(done) == 9 and done[1] == "3" and done[2] == str(len(PROMPT)) and done[5] == "stop" and done[6:] == ["0", "0", "0"]
    assert h.finish() == 0 and rt.closed is False
    assert names(ev)[-2:] == ["resident.stop", "resident.reset"]


def test_pack_records_takes_the_resident_paths_stream_when_the_engine_has_one():
    import pack_records as PR
    b, rt, ev, _, _ = resident_backend(script=[5, 6, EOS, 8])
    ids, finish = PR.device_stream(b, PROMPT)
    assert ids[:4] == [5, 6, EOS, 8] and finish == "length" and len(ids) == PR.CONTINUATION      # stops off: EOS does not end it
    assert names(ev)[:3] == ["session.reset", "prefill_external", "resident.start"]
    ev.clear()
    b.flow = None
    ids, finish = PR.device_stream(b, PROMPT)
    assert names(ev) == ["session.reset", "session.complete"] and ids == [7]
