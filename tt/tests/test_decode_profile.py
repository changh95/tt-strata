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
