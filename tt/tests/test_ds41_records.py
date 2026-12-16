"""Q-D D4a-3: tt/tools/ds41_records.py writes records that tt/engine/records_replay.py loads with DeepSeek's vocabulary."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
sys.path.insert(0, str(ROOT / "tt" / "engine"))
import ds41_records as DR  # noqa: E402
import records_replay as RR  # noqa: E402


def streams_file(tmp_path):
    doc = {"streams": [{"prompt": "json", "prompt_token_ids": [0, 5, 129279], "device_token_ids": [7, 8, 1, 9], "finish": "stop"},
                       {"prompt": "chat", "prompt_token_ids": [0, 6], "device_token_ids": list(range(2, 102)), "finish": "length"}]}
    p = tmp_path / "streams.json"
    p.write_text(json.dumps(doc))
    return p


def test_prompts_convert_to_the_lab_streams_form(tmp_path):
    src = tmp_path / "p.jsonl"
    src.write_text(json.dumps({"name": "json", "prompt_ids": [0, 1, 2]}) + "\n")
    out = tmp_path / "o.jsonl"
    assert DR.main(["prompts", "--in", str(src), "--out", str(out)]) == 0
    assert json.loads(out.read_text()) == {"prompt": "json", "prompt_token_ids": [0, 1, 2]}


def test_streams_go_to_ds_compare_form_cut_after_eos(tmp_path):
    out = tmp_path / "ds.jsonl"
    assert DR.main(["to-ds", "--streams", str(streams_file(tmp_path)), "--out", str(out)]) == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert rows[0] == {"name": "json", "prompt_ids": [0, 5, 129279], "ids": [7, 8, 1], "eos": True}
    assert rows[1]["eos"] is False and len(rows[1]["ids"]) == 100


def test_records_are_written_only_under_the_hard_bar_and_load_with_deepseeks_vocabulary(tmp_path):
    s = streams_file(tmp_path)
    check = tmp_path / "check.json"
    out = tmp_path / "records.jsonl"
    check.write_text(json.dumps({"hard": 16}))
    assert DR.main(["write", "--streams", str(s), "--check", str(check), "--out", str(out)]) == 1 and not out.exists()
    check.write_text(json.dumps({"hard": 7}))
    assert DR.main(["write", "--streams", str(s), "--check", str(check), "--out", str(out)]) == 0
    recs = RR.load_records(out, vocab=129280)
    assert [r["prompt"] for r in recs] == ["json", "chat"]                     # the gate record first
    assert recs[0]["generated_token_ids"] == [7, 8, 1] and recs[0]["stop_reason"] == "eos"
    assert len(recs[1]["generated_token_ids"]) == 97 and recs[1]["stop_reason"] == "max_continuation"
