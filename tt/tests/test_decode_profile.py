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
