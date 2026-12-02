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


def test_prefill_op_dump_takes_a_complete_replay_and_rebuilds_a_trace_no_replay_holds_whole(tmp_path):
    f = tmp_path / "r.csv"
    cols = ["GLOBAL CALL COUNT", "METAL TRACE ID", "METAL TRACE REPLAY SESSION ID", "DEVICE ID", "OP NAME", "CORE COUNT", "DEVICE KERNEL DURATION [ns]",
            "OP TO OP LATENCY [ns]"]
    rows = [[1024, 7, 1, 0, "Tail", 110, 10, 1]]                                                      # a TAIL replay: not a prefill trace
    # trace 99 (a slab): three ops at call counts 2048, 3072, 4096; session 1 lost its middle op, session 2 is whole
    rows += [[2048, 99, 1, 0, "Slice", 110, 900, 5_000_000], [4096, 99, 1, 0, "Matmul", 60, 5000, 400]]
    rows += [[2048, 99, 2, 0, "Slice", 110, 1000, 7_000_000], [3072, 99, 2, 0, "Tilize", 98, 2000, 300], [4096, 99, 2, 0, "Matmul", 60, 6000, 500]]
    # trace 98 (a chunk): ops at 10240, 11264, 12288, 13312 and 14336; no session holds all, and none holds 13312
    rows += [[10240, 98, 3, 0, "Matmul", 60, 100, 9_000_000], [11264, 98, 3, 0, "Slice", 110, 10, 1000], [14336, 98, 3, 0, "Concat", 110, 30, 50]]
    rows += [[10240, 98, 4, 0, "Matmul", 60, 300, 8_000_000], [12288, 98, 4, 0, "Copy", 110, 20, 200], [14336, 98, 4, 0, "Concat", 110, 50, 70]]
    with f.open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(cols)
        w.writerows(rows)
    out = DP.analyze_device_csv(f, head_ids=[], tail_ids=["MeshTraceId(7)"], ops_dir=tmp_path / "ops")
    assert out["prefill"]["0"]["traces"]["99"]["ops_per_replay"] in (2, 3)                         # the existing summary is unchanged
    slab = out["prefill_ops"]["0"]["99"]
    assert slab["dumped"] == "2" and slab["ops"] == 3 and slab["ops_unseen"] == 0 and slab["complete_sessions"] == ["2"]
    assert slab["incomplete_sessions_missing_ops"] == {"1": 1} and slab["kernel_ms"] == 0.009
    assert slab["op_to_op_ms_in_trace"] == 0.0008                                                    # 300 + 500 ns: the first op's latency left out
    assert slab["top_ops"][0] == {"op": "Matmul", "n": 1, "kernel_ms": 0.006, "op_to_op_ms": 0.0005}
    table = list(csv.DictReader((tmp_path / "ops" / slab["file"]).open()))
    assert [r["op"] for r in table] == ["Slice", "Tilize", "Matmul"] and [r["kernel_ns"] for r in table] == ["1000", "2000", "6000"]
    assert table[1]["cores"] == "98" and table[1]["index"] == "1"
    chunk = out["prefill_ops"]["0"]["98"]
    assert chunk["dumped"] == "union" and chunk["complete_sessions"] == [] and chunk["ops"] == 4 and chunk["ops_unseen"] == 1
    assert chunk["incomplete_sessions_missing_ops"] == {"3": 2, "4": 2}
    table = list(csv.DictReader((tmp_path / "ops" / chunk["file"]).open()))
    assert [r["op"] for r in table] == ["Matmul", "Slice", "Copy", "Concat"]
    assert [r["kernel_ns"] for r in table] == ["200", "10", "20", "40"] and [r["sessions_holding"] for r in table] == ["2", "1", "1", "2"]
    assert not (tmp_path / "ops" / "dev0-trace7.csv").exists()


def test_a_session_holding_the_union_is_not_complete_while_call_counts_are_unseen(tmp_path):
    f = tmp_path / "r.csv"
    cols = ["GLOBAL CALL COUNT", "METAL TRACE ID", "METAL TRACE REPLAY SESSION ID", "DEVICE ID", "OP NAME", "CORE COUNT", "DEVICE KERNEL DURATION [ns]",
            "OP TO OP LATENCY [ns]"]
    rows = [[1024, 5, 1, 0, "Matmul", 60, 100_000, 9], [3072, 5, 1, 0, "Slice", 110, 10_000, 1], [3072, 5, 2, 0, "Slice", 110, 30_000, 3]]
    rows += [[8192, 6, 3, 0, "Copy", 110, 1000, 1], [9216, 6, 3, 0, "Copy", 110, 1000, 1]]          # trace 6 shows the step of one op: 1024
    with f.open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(cols)
        w.writerows(rows)
    t = DP.analyze_device_csv(f, head_ids=[], tail_ids=[], ops_dir=tmp_path / "ops")["prefill_ops"]["0"]["5"]
    assert t["ops"] == 2 and t["ops_unseen"] == 1 and t["dumped"] == "union" and t["complete_sessions"] == []
    assert t["incomplete_sessions_missing_ops"] == {"1": 1, "2": 2} and t["kernel_ms"] == 0.12                   # 100 us + the median 20 us
