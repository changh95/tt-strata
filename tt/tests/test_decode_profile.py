"""tt/tools/decode_profile.py (P1 RP0 D1) without a device: --drain-each-replay drains the device profiler before every prefill trace
replay, in order (synchronize, read, replay) and with the replay's own arguments."""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import decode_profile as D  # noqa: E402


def test_drain_before_replays_reads_the_profiler_before_every_replay():
    calls = []
    tt = types.SimpleNamespace(synchronize_device=lambda mesh: calls.append(("sync", mesh)),
                               ReadDeviceProfiler=lambda mesh: calls.append(("read", mesh)))

    class Driver:
        mesh = "mesh"

        def _replay_trace(self, trace_id, *, blocking):
            calls.append(("replay", trace_id, blocking))

    original = Driver._replay_trace
    D.drain_before_replays(tt, Driver)
    d = Driver()
    d._replay_trace(18, blocking=False)
    d._replay_trace(21, blocking=True)
    assert calls == [("sync", "mesh"), ("read", "mesh"), ("replay", 18, False), ("sync", "mesh"), ("read", "mesh"), ("replay", 21, True)]
    assert Driver._replay_trace.__wrapped__ is original


def test_the_raw_device_log_is_off_unless_asked():
    """RP0 D1c's 342 GB: the raw profile_log_device.csv is off by default (TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES); the per-op report the
    analysis reads is not affected by that switch."""
    env = D.profiler_env(Path("/x"), 20000)
    assert env["TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES"] == "1" and env["TT_METAL_PROFILER_CPP_POST_PROCESS"] == "1"
    assert "TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES" not in D.profiler_env(Path("/x"), 20000, raw_log=True)


def test_the_drain_window_drains_only_its_replays_per_request():
    calls, log, req = [], [], {"r": 0}
    tt = types.SimpleNamespace(synchronize_device=lambda mesh: calls.append("sync"), ReadDeviceProfiler=lambda mesh: calls.append("read"))

    class Driver:
        mesh = "mesh"

        def _replay_trace(self, trace_id, *, blocking):
            calls.append(trace_id)
    D.drain_before_replays(tt, Driver, window=D.parse_window("1-2"), log=log, request=lambda: req["r"])
    d = Driver()
    for r in (0, 1):
        req["r"] = r
        for t in (10, 11, 12, 13):
            d._replay_trace(t, blocking=False)
    assert calls == [10, "sync", "read", 11, "sync", "read", 12, 13] * 2
    assert [(r, i, t, dr) for r, i, t, dr in log][:4] == [(0, 0, 10, False), (0, 1, 11, True), (0, 2, 12, True), (0, 3, 13, False)]
    assert D.parse_window("all") is None and D.parse_window("5") == (5, 5)


def test_the_profiler_guard_stops_past_its_bound(tmp_path):
    root = tmp_path / "profiler"
    (root / ".logs").mkdir(parents=True)
    reads = []
    tt = types.SimpleNamespace(ReadDeviceProfiler=lambda mesh: reads.append(mesh))
    g = D.ProfilerGuard(tt, root, max_gb=1e-6, min_free_gb=0.0, log=lambda m: None)    # a 1 KB bound
    g.read("mesh", "the start-up")
    (root / ".logs" / "profile_log_device.csv").write_bytes(b"x" * 4096)
    import pytest
    with pytest.raises(D.ProfilerOverflow):
        g.read("mesh", "replay 3")
    with pytest.raises(D.ProfilerOverflow):                  # once stopped, no further reads
        g.read("mesh", "the end")
    assert len(reads) == 2 and g.summary()["reads"] == 2 and "replay 3" in g.summary()["stopped"]
    free = D.ProfilerGuard(tt, root, max_gb=100.0, min_free_gb=1e9, log=lambda m: None)    # the disk "nearly full"
    with pytest.raises(D.ProfilerOverflow):
        free.read("mesh", "x")


def test_a_prompt_name_may_carry_its_length():
    by_name = {"p": {"ids": list(range(100))}}
    assert D.prompt_ids(by_name, "p", None) == list(range(100)) and D.prompt_ids(by_name, "p", 7) == list(range(7))
    assert D.prompt_ids(by_name, "p:40", 7) == list(range(40))                         # NAME:N wins over --prompt-tokens
    for bad in ("p:0", "p:101", "p:x"):
        try:
            D.prompt_ids(by_name, bad, None)
        except SystemExit as e:
            assert "N must be" in str(e)
        else:
            raise AssertionError(bad)


def test_time_items_forces_the_drivers_blocking_timed_replays():
    seen = []

    class Driver:
        def run(self, tokens, *, start_position, ple_context, time_each_chunk=False):
            seen.append(time_each_chunk)
            return "result"
    D.time_items(Driver)
    assert Driver().run([1], start_position=0, ple_context=None) == "result"
    assert Driver().run([1], start_position=0, ple_context=None, time_each_chunk=False) == "result"
    assert seen == [True, True]


def test_replay_items_follow_the_plans_order_with_their_positions():
    t = {"alignment_steps": 0, "slab_sizes": [2048, 1024, 2048], "slab_accepts": [2048, 1024, 1824], "slab_replay_ms": [470.1, 285.2, 485.3],
         "long_chunk_replay_ms": [80.0], "chunk_replay_ms": [45.0, 44.0], "tail_rows": 22}
    items = D.replay_items(t)
    assert [(i["kind"], i["rows"], i["accepted"], i["start"]) for i in items] == [
        ("slab", 2048, 2048, 0), ("slab", 1024, 1024, 2048), ("slab", 2048, 1824, 3072), ("long", 128, 128, 4896),
        ("short", 32, 32, 5024), ("short", 32, 22, 5056)]
    assert [i["ms"] for i in items] == [470.1, 285.2, 485.3, 80.0, 45.0, 44.0]
    assert D.replay_items({"slab_sizes": [512], "slab_accepts": [512], "slab_replay_ms": [250.0], "chunk_replay_ms": [40.0],
                           "tail_rows": 0})[-1] == {"kind": "short", "rows": 32, "accepted": 32, "start": 512, "ms": 40.0}


def test_time_handoff_splits_the_residents_start():
    events = []
    ttnn = types.SimpleNamespace(synchronize_device=lambda mesh: events.append("sync"),
                                 copy_host_to_device_tensor=lambda host, dev: events.append(("upload", dev)),
                                 from_torch=lambda host, **k: events.append(("from_torch", host)) or host)

    class Model:
        def _page_copy(self, copies):
            events.append("page_copy")

    class Resident:
        mesh = "mesh"

        def __init__(self):
            self.model = Model()

        def _demo_host(self):
            events.append("demo_host")
            return {}

        def images_from_demo(self, demo, position):
            return {}

        def _first_state(self, position):
            events.append("first")

        def _handoff(self, position):
            self.model._page_copy([])
            self.images_from_demo(self._demo_host(), position)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch("h"), "a")
            ttnn.copy_host_to_device_tensor(ttnn.from_torch("r"), "b")

        def start(self, position, token, ple_context, from_demo=True):
            self._handoff(position)
            self._first_state(position)

    class Chain:
        def reset_and_seed(self, token_id):
            events.append(("reset", token_id))
    r, chain, in_flow = Resident(), Chain(), {"on": False}
    sink: dict = {}
    steps = D.time_handoff(ttnn, r, sink, chain=chain, in_flow=in_flow)
    assert steps == ["start", "_handoff", "_demo_host", "images_from_demo", "_first_state", "model._page_copy", "uploads", "from_torch",
                     "demo_reset"]
    ttnn.copy_host_to_device_tensor(ttnn.from_torch("x"), "outside")                 # not inside a start: not counted
    chain.reset_and_seed(7)                                                           # the session's reset after a request: not counted
    in_flow["on"] = True                                                              # the flow's request: its reset, then the start
    chain.reset_and_seed(5)
    r.start(5, 1, None)
    in_flow["on"] = False
    assert events == [("from_torch", "x"), ("upload", "outside"), ("reset", 7), ("reset", 5), "page_copy", "sync", "demo_host",
                      ("from_torch", "h"), ("upload", "a"), ("from_torch", "r"), ("upload", "b"), "first"]
    assert sink["upload_calls"] == 2 and sink["from_torch_calls"] == 2 and sink["demo_reset_calls"] == 1
    assert set(sink) == {"start", "_handoff", "_demo_host", "images_from_demo", "_first_state", "_page_copy", "uploads", "upload_calls",
                         "from_torch", "from_torch_calls", "demo_reset", "demo_reset_calls"}
    assert all(v >= 0 for v in sink.values())
    assert D.time_handoff(ttnn, Resident(), {})[-1] == "from_torch"                   # without a chain: no reset step
