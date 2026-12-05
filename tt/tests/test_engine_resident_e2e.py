"""`--decode resident` and `--decode resident-idle` end to end, device-free: the protocol layer, the demo backend and the real `DeviceRuntime.open`
over fake demo modules (a fake ttnn, mesh, chain, chat session with the demo's `_prefill_chunked` keywords, server replay) and a fake resident class
loaded through STRATA_RESIDENT_ENTRY. What this covers that test_engine_resident.py does not: the open recipe's wiring (environment check, resident
class import, warm-hook build, capture, the replay through the right path, INFO), the engine's session subclass on the prefill_external path, and the
close order from QUIT."""
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

import engine_demo as D
import engine_resident as R
import engine_protocol as P
from test_engine_demo import Harness
from test_engine_resident import fake_chain

EOS = D.EOS_IDS[0]
EVENTS: list = []
PROMPT = list(range(100, 160))                       # 60 tokens: the chunked prefill
SHORT = [7, 8, 9]                                    # under 17 tokens: teacher-forced on the resident
RECORD = {"prompt": "json", "prompt_token_ids": PROMPT, "generated_token_ids": [41, 42, 43]}


class E2EResident:
    """The resident class the engine imports (STRATA_RESIDENT_ENTRY=test_engine_resident_e2e:E2EResident): greedy only, like v1."""

    script = [41, 42, 43, 44, EOS]

    def __init__(self, view):
        self.view, self.queue = view, []
        self.info = {"l1_kb": "96"}

    @classmethod
    def build(cls, view, *, log):
        assert view.chain is not None and len(view.qsa) == 12 and len(view.routed) == 48
        EVENTS.append("resident.build")
        return cls(view)

    def capture(self):
        EVENTS.append("resident.capture")

    def start(self, position, token, ple_context, *, sampling, from_demo):
        EVENTS.append(("resident.start", position, token, from_demo))
        self.queue = list(self.script)

    def step(self, force=None):
        if force is not None:
            EVENTS.append(("resident.force", force))
            return 0
        return self.queue.pop(0) if self.queue else 9

    def stop(self):
        EVENTS.append("resident.stop")

    def reset(self):
        EVENTS.append("resident.reset")

    def close(self):
        EVENTS.append("resident.close")


class FakeChatSession:
    """The demo's Qwen38ChatSession surface the engine and its EngineSession subclass touch, with `_prefill_chunked`'s real keywords
    (qwen38_chat_session.py:947-957): an override that drops one fails here as on the device."""

    def __init__(self, chain, template, prefill_mode="chunked"):
        self.chain, self.prefill_mode = chain, prefill_mode
        self.sampling, self.mtp = SimpleNamespace(sampler=object()), None
        self.context_limit, self.committed, self.poisoned, self.ple_context = chain.allocated_context - 64, [], False, None

    def reset(self):
        EVENTS.append("session.reset")
        self.committed = []

    def reusable_prefix(self, ids):
        c = self.committed
        return (len(c), "extends") if c and list(ids[: len(c)]) == c else (0, "reset")

    def require_budget(self, prompt_tokens, max_tokens):
        if max_tokens > self.context_limit - prompt_tokens:
            raise ValueError("context_length_exceeded")
        return max_tokens

    def _prefill_chunked(self, token_ids, following_token, should_stop, vision=None, *, between_chunks=None, event_rows=None, handoff="demo"):
        EVENTS.append(("prefill", len(token_ids), handoff, event_rows))
        for done in range(32, len(token_ids) + 1, 32):
            if between_chunks is not None:
                between_chunks(done, 32)
        self.committed = list(token_ids)
        return SimpleNamespace(position=len(token_ids), ple_context=tuple(token_ids[-2:]), stopped=None,
                               timing=SimpleNamespace(chunks=2, long_chunks=0, slabs=0, handoff_ms=0.5))

    def prefill_external(self, token_ids, should_stop=None, *, extend_from=None, ple_context=None):
        self.reset()
        if len(token_ids) - 1 < 16:
            return None
        return self._prefill_chunked(token_ids[:-1], token_ids[-1], should_stop, handoff="external")

    def complete(self, ids, max_tokens, *, stop_ids=(), on_token=None, should_stop=None, sampling=None, speculative=True):
        self._prefill_chunked(ids[:-1], ids[-1], should_stop)
        EVENTS.append(("demo.decode", speculative))
        out = [41, 42, 43][:max_tokens]
        for t in out:
            if on_token is not None:
                on_token(t)
        return SimpleNamespace(token_ids=out, finish_reason="length", prefix_reused=0, mtp=None, prefill_seconds=0.1, prefill_mode="chunked",
                               prefill_chunks=2, prefill_long_chunks=0, prefill_slabs=0, prefill_forced_tokens=0, prefill_handoff_ms=0.5,
                               tokens_per_second=10.0)


def _replay_acceptance(session, records, *, require_gate):
    """The demo's replay loop (qwen38_chat_server.py:1734-1737): reset, complete(ids, n, stop_ids=()), first difference."""
    prompts = []
    for r in records:
        session.reset()
        c = session.complete(r["prompt_token_ids"], len(r["generated_token_ids"]), stop_ids=())
        prompts.append({"divergence_index": None if list(c.token_ids) == r["generated_token_ids"] else 0, "prompt": r["prompt"]})
    return {"gate_pass": prompts[0]["divergence_index"] is None, "prompts": prompts}


def _fake_demo(monkeypatch, tmp_path):
    ttnn = types.ModuleType("ttnn")
    ttnn.synchronize_device = lambda m: EVENTS.append("ttnn.sync")
    ttnn.close_mesh_device = lambda m: EVENTS.append("mesh.close")
    ttnn.set_fabric_config = lambda c: EVENTS.append("fabric.off")
    ttnn.FabricConfig = SimpleNamespace(DISABLED=0)
    mesh = SimpleNamespace(disable_and_clear_program_cache=lambda: EVENTS.append("cache.clear"))

    def construct_chain(prepared, mesh_, *, marker, warm_hook, **kw):
        assert kw["mtp"] is None and kw["chunked_prefill"] is True
        chain = fake_chain()
        chain.allocated_context = 131072
        chain.close = lambda: EVENTS.append("chain.close")
        EVENTS.append("demo.warm")
        if warm_hook is not None:
            warm_hook(chain)
        EVENTS.append("demo.capture")
        return chain

    mods = {
        "tools.hardware_profiles": SimpleNamespace(resolve_hardware_profile=lambda name: SimpleNamespace(visible_devices="0,1,2,3"),
                                                   verify_inherited_locks=lambda hp: None),
        "tools.runtime_admission": SimpleNamespace(admit_runtime=lambda args: "identity",
                                                   prepare_cpu=lambda args, **kw: SimpleNamespace(checkpoint=SimpleNamespace(root="/ckpt"))),
        "tools.qwen38_chat_session": SimpleNamespace(resolve_route=lambda hp: (hp, (0, 1, 2, 3)), Qwen38ChatSession=FakeChatSession,
                                                     open_partition_b_mesh=lambda marker, hp, command_queues: (mesh, {}), construct_chain=construct_chain),
        "tools.evidence_records": SimpleNamespace(append_marker=lambda path, phase: None),
        "tools.qwen38_chat_server": SimpleNamespace(refuse_unread_switches=lambda env: None, load_acceptance_records=lambda path: [RECORD],
                                                    slab_records_admitted=lambda records, slab_rows: records, replay_acceptance=_replay_acceptance),
        "chat": SimpleNamespace(Qwen38OfficialChatTemplate=lambda root: object()),
        "tools.qwen38_prefill_driver": SimpleNamespace(alignment_steps=lambda committed, total: 0),
        "ttnn.sampling": SimpleNamespace(Qwen38SamplingParameters=lambda **kw: kw, MAX_SEED=2**63 - 1),
        "tools.qwen38_sampling": SimpleNamespace(Qwen38SamplingRequest=lambda p: p),
    }
    real_import = D.importlib.import_module

    def import_module(name, package=None):
        if name.startswith(D.PKG + "."):
            return mods[name[len(D.PKG) + 1:]]
        return real_import(name, package)

    monkeypatch.setattr(D.importlib, "import_module", import_module)
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(D.DeviceRuntime, "_check_env", lambda self: None)            # its checks have their own tests (test_engine_demo)
    monkeypatch.setattr(D, "TT_METAL", tmp_path)                                       # open() puts it on sys.path
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("STRATA_ENGINE_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("TT_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv(R.RESIDENT_ENTRY_ENV, "test_engine_resident_e2e:E2EResident")
    for k, v in R.resident_env(48).items():
        monkeypatch.setenv(k, v)
    EVENTS.clear()


def _ns(tmp_path, decode):
    return SimpleNamespace(decode=decode, resident_kcb_kb=48, allocated_context=131072, hardware_profile="tt-quietbox-2", checkpoint="/ckpt",
                           cache_root=str(tmp_path / "cache"), prefill_slab=(2048, 1024, 512), prefill_event_rows=32, replay_records=None,
                           replay_gate=None, mtp=None)


def _serve(ns, lines):
    h = Harness(D.DemoBackend(ns))
    h.wait_for("READY")
    for line in lines:
        n = sum(1 for l in h.lines() if l.startswith(("DONE", "ERR")))
        h.stdin_w.write(line + "\n")
        h.stdin_w.flush()
        t = time.monotonic() + 10
        while sum(1 for l in h.lines() if l.startswith(("DONE", "ERR"))) == n and time.monotonic() < t:
            time.sleep(0.01)
    return h


def test_resident_end_to_end_through_the_protocol(monkeypatch, tmp_path):
    _fake_demo(monkeypatch, tmp_path)
    h = _serve(_ns(tmp_path, "resident"), [f"GEN 8 {','.join(map(str, PROMPT))}", f"GEN 8 {','.join(map(str, SHORT))}",
                                           f"GEN 2 temperature=0.7 seed=5 {','.join(map(str, PROMPT))}"])
    assert h.finish() == 0
    lines = h.lines()
    info = next(l for l in lines if l.startswith("INFO ") and " backend=" in l)        # (the first INFO line is the engine version)
    for kv in ("decode=resident", "kcb_extra_kb=48", "worker_l1=1411136", "prefix_reuse=off", "resident_l1_kb=96", "replay=pass"):
        assert kv in info.split(), (kv, info)                                        # the replay ran on the resident and matched the record
    dones = [l.split() for l in lines if l.startswith("DONE")]
    assert len(dones) == 3 and all(len(d) == 9 for d in dones) and not any(l.startswith("RESUME") for l in lines)
    assert [d[5] for d in dones] == ["stop", "stop", "length"] and dones[0][1] == "5" and dones[0][6:] == ["0", "0", "0"]
    # start-up: the demo's warm pass, the resident built in the hook, the demo's captures, the resident's capture, then the replay on the resident
    first = EVENTS.index("resident.build")
    assert EVENTS[first - 1: first + 3] == ["demo.warm", "resident.build", "demo.capture", "resident.capture"]
    assert ("prefill", len(PROMPT) - 1, "external", 32) in EVENTS                   # through the engine's session subclass, every 32 rows
    assert ("resident.start", len(PROMPT) - 1, PROMPT[-1], True) in EVENTS
    assert ("resident.start", 0, SHORT[0], False) in EVENTS and ("resident.force", SHORT[-1]) in EVENTS
    assert ("demo.decode", False) in EVENTS                                          # the sampled request: the demo's decode, no drafts
    tail = EVENTS[EVENTS.index("resident.close"):]
    assert tail == ["resident.close", "chain.close", "ttnn.sync", "cache.clear", "mesh.close", "fabric.off"]


def test_resident_idle_end_to_end_through_the_protocol(monkeypatch, tmp_path):
    _fake_demo(monkeypatch, tmp_path)
    h = _serve(_ns(tmp_path, "resident-idle"), [f"GEN 3 {','.join(map(str, PROMPT))}"])
    assert h.finish() == 0
    lines = h.lines()
    info = next(l for l in lines if l.startswith("INFO ") and " backend=" in l)        # (the first INFO line is the engine version)
    assert "decode=resident-idle" in info.split() and "replay=pass" in info.split()  # the demo's own decode reproduces the record (gate require)
    done = next(l for l in lines if l.startswith("DONE")).split()
    assert done[5] == "length" and done[1] == "3"
    assert "resident.build" in EVENTS and "resident.capture" in EVENTS
    assert not any(isinstance(e, tuple) and e[0] == "resident.start" for e in EVENTS)   # built, never used
    assert not any(isinstance(e, tuple) and e[0] == "prefill" and e[2] == "external" for e in EVENTS)
    assert EVENTS[EVENTS.index("resident.close"):] == ["resident.close", "chain.close", "ttnn.sync", "cache.clear", "mesh.close", "fabric.off"]


def test_a_resident_that_cannot_be_imported_stops_the_start_before_the_mesh(monkeypatch, tmp_path):
    _fake_demo(monkeypatch, tmp_path)
    monkeypatch.setenv(R.RESIDENT_ENTRY_ENV, "no_such_resident_module:ResidentDecode")
    with pytest.raises(ModuleNotFoundError):
        D.DemoBackend(_ns(tmp_path, "resident")).start(lambda m: None)
    assert "demo.warm" not in EVENTS and "mesh.close" not in EVENTS


def test_a_wrong_environment_is_refused_before_the_resident_is_imported(monkeypatch, tmp_path):
    _fake_demo(monkeypatch, tmp_path)
    monkeypatch.setenv("QWEN38_WORKER_L1_SIZE", "1435712")                             # N = 24 in the environment, N = 48 asked
    with pytest.raises(D.DemoStartupError, match="environment"):
        D.DemoBackend(_ns(tmp_path, "resident")).start(lambda m: None)


# ---- --fabric ring (tt/engine/engine_fabric.py): the open's preset, the demo's open on the ring's config, the wrap check, INFO ---------------
def _fake_ring(monkeypatch, tmp_path, wired=True):
    """_fake_demo plus the ring: the fake ttnn sets configs by keyword, the fake session module holds the demo's FABRIC_CONFIG and its open
    records the config it ran with; the wrap check answers `wired`."""
    import engine_fabric as F
    _fake_demo(monkeypatch, tmp_path)
    ttnn = sys.modules["ttnn"]
    ttnn.FabricConfig = SimpleNamespace(DISABLED=0, FABRIC_1D="FABRIC_1D", FABRIC_1D_RING="FABRIC_1D_RING")
    ttnn.set_fabric_config = lambda config=None, **kw: EVENTS.append("fabric.off" if config == 0 else ("fabric.set", config, kw.get("reliability_mode")))
    sess = D.importlib.import_module(D.PKG + ".tools.qwen38_chat_session")
    demo_cfg = {"config": "FABRIC_1D", "reliability_mode": "STRICT_INIT", "fabric_tensix_config": "DISABLED"}
    monkeypatch.setattr(sess, "FABRIC_CONFIG", demo_cfg, raising=False)
    mesh = SimpleNamespace(disable_and_clear_program_cache=lambda: EVENTS.append("cache.clear"))
    monkeypatch.setattr(sess, "open_partition_b_mesh",
                        lambda marker, hp, command_queues: (EVENTS.append(("open", sess.FABRIC_CONFIG["config"])), (mesh, {}))[1])
    monkeypatch.setattr(F, "wrap_wired", lambda ttnn_, mesh_, n=4: EVENTS.append("wrap.check") or wired)
    for k, v in R.resident_env(48, fabric="ring").items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("TT_MESH_GRAPH_DESC_PATH", str(F.RING_DESCRIPTOR))
    return sess, demo_cfg


def test_the_ring_opens_on_its_config_and_says_so(monkeypatch, tmp_path):
    sess, demo_cfg = _fake_ring(monkeypatch, tmp_path)
    ns = _ns(tmp_path, "resident")
    ns.fabric = "ring"
    h = _serve(ns, [f"GEN 4 {','.join(map(str, PROMPT))}"])
    assert h.finish() == 0
    info = next(l for l in h.lines() if l.startswith("INFO ") and " backend=" in l).split()
    assert "fabric=FABRIC_1D_RING" in info and "mesh_descriptor=ring-1x4-2links.textproto" in info and "replay=pass" in info
    first = EVENTS.index(("fabric.set", "FABRIC_1D_RING", "STRICT_INIT"))            # the ring set before the open, the demo's other keys kept
    assert EVENTS[first + 1] == ("open", "FABRIC_1D_RING") and EVENTS[first + 2] == "wrap.check"
    assert sess.FABRIC_CONFIG is demo_cfg                                            # the demo's own dict back after the open
    assert EVENTS[-1] == "fabric.off" and "mesh.close" in EVENTS


def test_a_ring_without_the_wrap_is_refused_and_closed(monkeypatch, tmp_path):
    import engine_fabric as F
    sess, demo_cfg = _fake_ring(monkeypatch, tmp_path, wired=False)
    ns = _ns(tmp_path, "resident")
    ns.fabric = "ring"
    with pytest.raises(F.FabricConfigError, match="not neighbours"):
        D.DemoBackend(ns).start(lambda m: None)
    assert "demo.warm" not in EVENTS and EVENTS[-2:] == ["mesh.close", "fabric.off"] and sess.FABRIC_CONFIG is demo_cfg


def test_the_line_sets_no_fabric_of_its_own(monkeypatch, tmp_path):
    sess, demo_cfg = _fake_ring(monkeypatch, tmp_path)
    for k, v in R.resident_env(48).items():                                          # (the line's RESIDENT_FABRIC_RING=0)
        monkeypatch.setenv(k, v)
    h = _serve(_ns(tmp_path, "resident"), [f"GEN 2 {','.join(map(str, PROMPT))}"])   # (no `fabric` in the namespace: the line)
    assert h.finish() == 0
    info = next(l for l in h.lines() if l.startswith("INFO ") and " backend=" in l).split()
    assert "fabric=FABRIC_1D" in info and not any(isinstance(e, tuple) and e[0] == "fabric.set" for e in EVENTS)
    assert ("open", "FABRIC_1D") in EVENTS and "wrap.check" not in EVENTS


def test_the_ring_needs_the_residents_ring_variable(monkeypatch, tmp_path):
    _fake_ring(monkeypatch, tmp_path)
    monkeypatch.setenv("RESIDENT_FABRIC_RING", "0")
    ns = _ns(tmp_path, "resident")
    ns.fabric = "ring"
    with pytest.raises(D.DemoStartupError, match="RESIDENT_FABRIC_RING"):
        D.DemoBackend(ns).start(lambda m: None)
    assert not any(isinstance(e, tuple) and e[0] == "fabric.set" for e in EVENTS)


# ---- tt/tools/r6_check.py's hand-off check (check 2), on the fakes ----------------------------------------------------------------------------
def test_r6_check_compares_images_bit_for_bit():
    torch = pytest.importorskip("torch")
    import numpy as np
    import r6_check
    a = {"state": torch.tensor([0.0, 1.5], dtype=torch.float32), "rows": [np.array([1, 2], np.int16)], "words": {"pos": 7}}
    same = r6_check.compare_images(a, {"state": torch.tensor([0.0, 1.5]), "rows": [np.array([1, 2], np.int16)], "words": {"pos": 7}})
    assert all(v["equal"] for v in same.values())
    neg = r6_check.compare_images(a, {"state": torch.tensor([-0.0, 1.5]), "rows": [np.array([1, 3], np.int16)], "words": {"pos": 7}})
    assert neg["state"] == {"equal": False, "elements": 2, "differ": 1, "first": 0}          # -0.0 is not 0.0 bit for bit
    assert neg["rows"]["first"] == 1 and neg["words"]["equal"]
    bf = r6_check.compare_images({"h": torch.ones(3, dtype=torch.bfloat16)}, {"h": torch.ones(3, dtype=torch.bfloat16)})
    assert bf["h"]["equal"]
    assert r6_check.compare_images({}, {"x": 1})["x"] == {"equal": False, "missing": True}
    assert r6_check.compare_images({"x": np.zeros(3)}, {"x": np.zeros(4)})["x"]["equal"] is False


class HandoffResident(E2EResident):
    """read_images / expected_images as agreed (r3-moe, 2026-12-03; both instance methods, keys state / hist / ple_ring / token): the fake's
    "image" is the demo state it was handed, unless `corrupt`."""

    corrupt = False

    def start(self, position, token, ple_context, *, sampling, from_demo):
        super().start(position, token, ple_context, sampling=sampling, from_demo=from_demo)
        self.position, self.token = position, token

    def read_images(self):
        import torch
        rec = {L: torch.full((4, 12, 128, 128), float(L)) for L, _ in self.view.gdn_recurrent}
        if self.corrupt:
            rec[0][1, 2, 3, 4] = -1.0
        return {"state": rec, "token": [self.position, self.token]}

    def expected_images(self, demo, position):
        assert set(demo) == {"recurrent", "history", "ple_history", "ple_context", "token"}
        assert demo["recurrent"][0].shape == (4, 12, 128, 128) and demo["history"][0].shape[:2] == (4, 32)
        assert demo["ple_history"].shape == (4, 9, 4, 640)
        return {"state": demo["recurrent"], "token": [position, demo["token"]]}


@pytest.mark.parametrize("corrupt", [False, True])
def test_r6_check_handoff_reads_the_demo_state_starts_the_resident_and_compares(monkeypatch, tmp_path, corrupt):
    torch = pytest.importorskip("torch")
    import r6_check
    _fake_demo(monkeypatch, tmp_path)
    monkeypatch.setenv(R.RESIDENT_ENTRY_ENV, "test_engine_resident_e2e:HandoffResident")
    monkeypatch.setattr(HandoffResident, "corrupt", corrupt)
    b = D.DemoBackend(_ns(tmp_path, "resident-idle"))
    b.start(lambda m: None)
    assert isinstance(b.resident, HandoffResident) and b.flow is None

    def per_chip(t):                                                   # the fake chain's tensors are names: L of "rec<L>", fixed shapes otherwise
        name = str(t)
        if name.startswith("rec"):
            return [torch.full((1, 12, 128, 128), float(int(name[3:])))] * 4
        if name.startswith("hist"):
            return [torch.zeros(1, 1, 32, 640, dtype=torch.bfloat16)] * 4
        return [torch.zeros(1, 9, 4, 640, dtype=torch.bfloat16)] * 4

    EVENTS.clear()
    res = r6_check.handoff_check(b, PROMPT, per_chip)
    assert res["position"] == len(PROMPT) - 1 and res["equal"] is (not corrupt)
    assert res["keys"]["token"]["equal"] and res["keys"]["state"]["equal"] is (not corrupt)
    if corrupt:
        assert res["keys"]["state"]["differ"] == 1
    assert EVENTS[:2] == ["session.reset", ("prefill", len(PROMPT) - 1, "external", 32)]
    assert ("resident.start", len(PROMPT) - 1, PROMPT[-1], True) in EVENTS and EVENTS[-3:] == ["resident.stop", "resident.reset", "session.reset"]
    assert not any(isinstance(e, tuple) and e[0] == "resident.force" for e in EVENTS)
    assert r6_check.handoff_check(b, SHORT, per_chip)["skipped"]
    b.close()



def test_r6_check_keeps_the_comparison_when_a_reset_fails(monkeypatch, tmp_path):
    """queue62 step 2: the session's reset raised after the resident's start/reset; the comparison must still be reported, the error apart."""
    torch = pytest.importorskip("torch")
    import r6_check
    _fake_demo(monkeypatch, tmp_path)
    monkeypatch.setenv(R.RESIDENT_ENTRY_ENV, "test_engine_resident_e2e:HandoffResident")
    b = D.DemoBackend(_ns(tmp_path, "resident-idle"))
    b.start(lambda m: None)

    calls = []

    def failing_reset():                                                             # prefill_external's own reset works; the one after the check fails
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("replicated tensor distribution (4,) must be (1, 4)")

    monkeypatch.setattr(b.session, "reset", failing_reset)
    per_chip = lambda t: ([torch.full((1, 12, 128, 128), float(int(str(t)[3:])))] * 4 if str(t).startswith("rec")      # noqa: E731
                          else [torch.zeros(1, 1, 32, 640, dtype=torch.bfloat16)] * 4 if str(t).startswith("hist")
                          else [torch.zeros(1, 9, 4, 640, dtype=torch.bfloat16)] * 4)
    res = r6_check.handoff_check(b, PROMPT, per_chip)
    assert res["equal"] is True and res["keys"]["state"]["equal"]
    assert res["reset_errors"] == ["session.reset: RuntimeError: replicated tensor distribution (4,) must be (1, 4)"]


def test_compare_images_rounds_a_float32_expectation_to_the_devices_bf16():
    torch = pytest.importorskip("torch")
    import r6_check
    want = {"hist": torch.tensor([1.0, 1.00390625, 3.14159], dtype=torch.float32)}
    got = {"hist": want["hist"].to(torch.bfloat16)}
    assert r6_check.compare_images(got, want)["hist"]["equal"]
    got_bad = {"hist": (want["hist"] + 1).to(torch.bfloat16)}
    assert not r6_check.compare_images(got_bad, want)["hist"]["equal"]
