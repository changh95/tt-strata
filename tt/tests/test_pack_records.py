"""tt/tools/pack_records.py, the device-free steps: items, the check against a Ref A' TSV, the records it writes."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
sys.path.insert(0, str(ROOT / "tt" / "ref"))
import pack_records as PR  # noqa: E402
import strata_tsv  # noqa: E402


def _streams():
    gate = {"prompt": "json", "prompt_token_ids": [1, 2, 3], "device_token_ids": list(range(100, 197)), "finish": "length"}
    eos = {"prompt": "sky", "prompt_token_ids": [4, 5], "device_token_ids": [7, 8, 248046, 9, 9], "finish": "length"}
    return [gate, eos]


def _tsv(tmp_path, streams, argmax_override=None):
    """Ref A' rows for prompt + stream; argmax_override[(name, gen index)] = (argmax id, logp gap of the device token)."""
    argmax_override = argmax_override or {}
    segs = []
    for s in streams:
        ids = s["prompt_token_ids"] + s["device_token_ids"]
        p = len(s["prompt_token_ids"])
        rows = []
        for q in range(len(ids) - 1):
            target = ids[q + 1]
            j = q + 1 - p
            best, gap = argmax_override.get((s["prompt"], j), (target, 0.0))
            top = [(best, -0.1)] + ([(target, -0.1 - gap)] if best != target else []) + [(900000 + k, -20.0 - k) for k in range(64)]
            rows.append(strata_tsv.Row(q, target, -0.1 - gap, top[:64], -5.0))
        segs.append((s["prompt"], rows))
    path = str(tmp_path / "ref.tsv")
    strata_tsv.write(path, segs)
    return path


def test_items_are_prompt_plus_device_stream():
    (a, b) = [json.loads(x) for x in PR.items_lines(_streams())]
    assert a["name"] == "json" and a["ids"][:3] == [1, 2, 3] and len(a["ids"]) == 100 and b["ids"] == [4, 5, 7, 8, 248046, 9, 9]


def test_check_passes_on_exact_streams_and_cuts_at_eos(tmp_path):
    s = _streams()
    res = PR.check(s, PR.read_tsv(_tsv(tmp_path, s)), 0.25)
    assert res["pass"] and res["gate_exact"]
    sky = next(r for r in res["records"] if r["prompt"] == "sky")
    assert sky["compared"] == 3 and sky["exact"] == 3                  # tokens after the EOS are not compared


def test_a_near_tie_is_allowed_off_the_gate_but_a_wide_miss_is_not(tmp_path):
    s = _streams()
    res = PR.check(s, PR.read_tsv(_tsv(tmp_path, s, {("sky", 1): (55, 0.1)})), 0.25)
    assert res["pass"] and res["records"][1]["near_ties"][0]["margin_nats"] == 0.1
    res = PR.check(s, PR.read_tsv(_tsv(tmp_path, s, {("sky", 1): (55, 1.5)})), 0.25)
    assert res["pass"] and res["hard_mismatches"] == 1 and res["first_hard_mismatch"] == {"sky": 1}     # reported, not blocking
    res = PR.check(s, PR.read_tsv(_tsv(tmp_path, s, {("json", 5): (55, 0.01)})), 0.25)
    assert res["pass"] and not res["gate_exact"]                        # a near-tie on the gate record is allowed
    res = PR.check(s, PR.read_tsv(_tsv(tmp_path, s, {("json", 5): (55, 0.9)})), 0.25)
    assert not res["pass"]                                              # a hard miss on the gate record is not


def test_records_have_the_demo_format():
    gate, sky = (json.loads(PR.record_line(x)) for x in _streams())
    assert gate["mode"] == "greedy" and gate["prompt_length"] == 3 and len(gate["generated_token_ids"]) == 97 and gate["stop_reason"] == "max_continuation"
    assert sky["generated_token_ids"] == [7, 8, 248046] and sky["stop_reason"] == "eos"
    assert len(sky["sha256"]) == 64 and set(sky["sha256"]) <= set("0123456789abcdef")


def test_the_streams_name_their_decode_and_write_keeps_the_resident_records_apart(tmp_path, capsys):
    """The resident decode (P1 R6) has its own records (pack-<tier>-resident-greedy-records.jsonl): `write` refuses a name that says the other path."""
    s = _streams()
    assert PR.streams_decode({"decode": "resident", "streams": s}) == "resident"
    assert PR.streams_decode({"engine_args": ["--pack", "/p", "--decode", "resident"], "streams": s}) == "resident"
    assert PR.streams_decode({"engine_args": ["--pack", "/p"], "streams": s}) == "demo"
    tsv = _tsv(tmp_path, s)
    for decode, name, rc in (("resident", "pack-q2_0-resident-greedy-records.jsonl", 0), ("resident", "pack-q2_0-greedy-records.jsonl", 1),
                             ("demo", "pack-q2_0-greedy-records.jsonl", 0), ("demo", "pack-q2_0-resident-greedy-records.jsonl", 1),
                             ("resident-mtp", "pack-q2_0-resident-mtp-greedy-records.jsonl", 0),
                             ("resident-mtp", "pack-q2_0-resident-greedy-records.jsonl", 1),
                             ("resident", "pack-q2_0-resident-mtp-greedy-records.jsonl", 1),
                             ("lab", "pack-q2_0-lab-bm-mtp4-greedy-records.jsonl", 0),       # the lab backend's (lab_streams: decode "lab")
                             ("lab", "pack-q2_0-greedy-records.jsonl", 1), ("demo", "pack-q2_0-lab-bm-mtp4-greedy-records.jsonl", 1)):
        streams = tmp_path / f"streams-{decode}.json"
        streams.write_text(json.dumps({"engine_args": [], "decode": decode, "streams": s}))
        check = tmp_path / "check.json"
        assert PR.main(["check", "--streams", str(streams), "--tsv", tsv, "--out", str(check)]) == 0
        out = tmp_path / name
        out.unlink(missing_ok=True)
        assert PR.main(["write", "--streams", str(streams), "--check", str(check), "--out", str(out)]) == rc
        assert out.exists() == (rc == 0)



def test_a_stream_that_does_not_repeat_writes_no_records(tmp_path):
    """`device --repeat N`: the records are a bit-for-bit start-up gate, so a decode that gives other tokens on a second round writes none."""
    s = _streams()
    assert PR.repeat_rounds([dict(x) for x in s], [[x["device_token_ids"] for x in s]]) is True
    marked = [dict(x) for x in s]
    other = [list(x["device_token_ids"]) for x in s]
    other[1][0] += 1
    assert PR.repeat_rounds(marked, [[x["device_token_ids"] for x in s], other]) is False
    assert [m["repeat_identical"] for m in marked] == [True, False]
    tsv = _tsv(tmp_path, s)
    streams = tmp_path / "streams.json"
    streams.write_text(json.dumps({"engine_args": [], "decode": "resident", "repeat": 2, "deterministic": False, "streams": s}))
    check = tmp_path / "check.json"
    assert PR.main(["check", "--streams", str(streams), "--tsv", tsv, "--out", str(check)]) == 0
    out = tmp_path / "pack-q2_0-resident-greedy-records.jsonl"
    assert PR.main(["write", "--streams", str(streams), "--check", str(check), "--out", str(out)]) == 1 and not out.exists()
