"""tt/tools/speed_report.py and the device-free parts of tt/tools/decode_profile.py (step timing summary, profiler CSV analysis)."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
sys.path.insert(0, str(ROOT / "tt" / "engine"))
import decode_profile as DP  # noqa: E402
import speed_report as SR  # noqa: E402


def test_agreement_counts_equal_tokens_and_the_first_difference():
    assert SR.agreement([1, 2, 3, 4], [1, 2, 9, 4]) == (0.75, 2)
    assert SR.agreement([1, 2], [1, 2, 3]) == (1.0, None)
    assert SR.agreement([], [1]) == (None, None)


def test_the_report_joins_runs_with_their_thermal_window_and_the_base_streams(tmp_path):
    def run(name, toks, t0, t1, **kw):
        return {"name": name, "length": 10, "prompt_per_second": 1.0, "predicted_per_second": 2.0, "predicted_n": len(toks), "tokens": toks,
                "t_start": t0, "t_end": t1, **kw}
    (tmp_path / "base.json").write_text(json.dumps({"runs": [run("a", [1, 2, 3], "T1", "T2")]}))
    (tmp_path / "v.json").write_text(json.dumps({"runs": [run("a", [1, 5, 3], "2026-12-02T00:00:01", "2026-12-02T00:00:02",
                                                               drafts_accepted=4, drafts_offered=8)]}))
    s = lambda t, temp, clk: {"t": t, "cpu_tctl_c": 70.0, "chips": [{"chip": 0, "temp_c": temp, "aiclk_mhz": clk, "power_w": 50.0, "therm_trips": 0}]}  # noqa: E731
    (tmp_path / "v.thermal.jsonl").write_text("\n".join(json.dumps(x) for x in (s("2026-12-02T00:00:00", 99.0, 500), s("2026-12-02T00:00:01.5", 61.0, 1300))))
    base = {"a": [1, 2, 3]}
    (row,) = SR.rows(tmp_path / "v.json", base)
    assert row["agree"] == round(2 / 3, 4) and row["first_diff"] == 1 and row["drafts"] == "4/8"
    assert row["temp_max_c"] == 61.0 and row["aiclk_min_mhz"] == 1300 and row["cpu_max_c"] == 70.0      # the 99 C sample is outside the window


def test_step_summary_measures_the_host_part_between_the_wait_and_the_tail():
    calls = []
    t = 0.0
    for _ in range(3):
        for name, d in (("read_token_row_nonblocking", 0.0001), ("record_event", 0.0001), ("execute_head", 0.0002), ("event_synchronize", 0.020),
                        ("pending_value", 0.0001), ("refresh_ple_row", 0.001), ("execute_tail", 0.0003)):
            calls.append((name, t, t + d))
            t += d
    out = DP.summarize_steps(calls, [0.0, 0.0217, 0.0434])
    assert out["tokens"] == 3 and abs(out["ms_per_token_median"] - 21.7) < 1e-6
    assert abs(out["host_sync_to_tail_enqueue_ms_median"] - 1.4) < 1e-6           # pending 0.1 + PLE 1.0 + tail enqueue 0.3
    assert out["steps_ms"]["event_synchronize"]["n"] == 3


def test_profiler_csv_is_summed_per_chip_trace_kind_and_op(tmp_path):
    f = tmp_path / "r.csv"
    cols = ["GLOBAL CALL COUNT", "METAL TRACE ID", "METAL TRACE REPLAY SESSION ID", "DEVICE ID", "OP NAME", "DEVICE KERNEL DURATION [ns]", "OP TO OP LATENCY [ns]"]
    rows = []
    for sess in (1, 2):
        rows += [[1, 7, sess, 0, "Matmul", 1000, 100], [2, 7, sess, 0, "AllGatherAsync", 3000, 50], [3, 9, sess, 0, "Matmul", 500, 10],
                 [4, 99, sess, 0, "Prefill", 1_000_000, 1], [5, 99, sess, 0, "AllGatherAsync", 500_000, 1]]
    rows.append([6, "", "", 0, "Untraced", 2_000_000, 0])
    with f.open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(cols)
        w.writerows(rows)
    out = DP.analyze_device_csv(f, head_ids=["MeshTraceId(9)"], tail_ids=[7])
    c = out["chips"]["0"]
    assert c["TAIL"]["replays"] == 2 and c["TAIL"]["kernel_ms_median"] == 0.004 and c["HEAD"]["kernel_ms_median"] == 0.0005
    assert c["ccl_ms_per_token"] == 0.003 and c["all_ops_ms_per_token"] == 0.0045 and out["other_trace_rows"] == {"99": 4}
    pf = out["prefill"]["0"]
    t = pf["traces"]["99"]
    assert t["replays"] == 2 and t["kernel_ms_median"] == 1.5 and t["kernel_ms_total"] == 3.0 and t["ops_per_replay"] == 2
    assert t["ccl_ms_per_replay"] == 0.5 and t["top_ops"][0]["op"] == "Prefill"
    assert pf["untraced"]["ops"] == 1 and pf["untraced"]["kernel_ms"] == 2.0
