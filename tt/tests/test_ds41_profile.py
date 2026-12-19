"""tt/tools/ds41_profile.py on a synthetic ds41-run --profile-out row (D5-0)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import ds41_profile as P  # noqa: E402

ROWS, NST, PER, NH = 41, 32, 16, 112
DEC = ["start", "engram", "mhc_a", "a4_partials", "m5_lane_wait", "head"]
PF = ["start", "att_sel", "moe_b2_cold"]
HB = ["b2_tasks", "b2_xload", "b2_pull", "b2_decode", "b2_fpu", "b2_tail", "d2_tasks", "d2_xload", "d2_pull", "d2_decode", "d2_fpu",
      "d2_tail", "list"]


def acc(n, host_ms, cycles, cells, hb=None, lane=0):
    b = [0] * (ROWS * NST)
    for (r, s), c in cells.items():
        b[r * NST + s] = c
    return {"n": n, "host_ms": host_ms, "dev_cycles": cycles, "lane_records": lane, "lane_experts": 2 * lane, "lane_ms": 3.0 * lane,
            "lane_read_ms": 0.5 * lane, "lane_compute_ms": 2.0 * lane, "lane_write_ms": 0.5 * lane, "bins": b, "hbins": hb or []}


def row():
    hb = [0] * (NH * PER)
    for h in range(NH):
        hb[h * PER + 0] = 2            # b2 tasks
        hb[h * PER + 3] = 1000 * (h + 1)   # b2 decode cycles
    pf = acc(2, 2000.0, 2_000_000, {(20, 1): 1_200_000, (40, 0): 200_000, (3, 2): 400_000}, hb)
    dec0 = acc(10, 1000.0, 1_000_000, {(5, 3): 600_000, (5, 4): 300_000}, lane=10)
    empty = acc(0, 0.0, 0, {})
    return {"name": "p", "n_prompt": 100, "n_gen": 10, "prefill_s": 2.0, "dec_stages": DEC, "pf_stages": PF, "helper_bins": HB,
            "rows": ROWS, "stages": NST, "hbins_per_helper": PER, "prefill": pf,
            "decode": [{"from": 0, "acc": dec0}] + [{"from": f, "acc": empty} for f in (512, 1024, 4096, 32768)]}


def test_stage_totals_sum_over_rows():
    r = row()
    tot = dict(P.stage_totals(r["prefill"], PF, ROWS, NST))
    assert tot == {"start": 200_000, "att_sel": 1_200_000, "moe_b2_cold": 400_000}


def test_report_scales_to_host_time(tmp_path):
    text = P.report(row(), layers=True)
    # prefill: 2 chunks, 2,000 ms host, 2 M cycles -> 1 us a cycle; att_sel 1.2 M cycles over 2 chunks = 0.6 s a chunk, 60%
    assert "| att_sel | 0.600 | 60.0% |" in text
    assert "| (unmarked) | 0.100 | 10.0% |" in text
    # decode: 10 tokens, 1 ms a 1,000 cycles; a4 0.6 M cycles / 10 tokens = 60 ms a token
    assert "| a4_partials | 60.000 | 60.0% |" in text
    assert "1.00 records and 2.00 experts a token" in text
    # helpers: b2 decode mean over 112 helpers of 1000 (h + 1) cycles, max 112,000 cycles; 1 us a cycle / 2 chunks
    assert "| b2 decode | 0.028 | 0.056 |" in text
    assert "| b2 tasks | 112.0 in all | 1.0 on one helper |" in text
    assert "positions from 512" not in text
    f = tmp_path / "p.jsonl"
    f.write_text(json.dumps(row()) + "\n")
    assert P.main([str(f)]) == 0
