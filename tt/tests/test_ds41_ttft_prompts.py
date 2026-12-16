"""tt/tools/ds41_ttft_prompts.py: the standard-v1 layout and, when the DeepSeek tokenizer is present, the length rule."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ds41_ttft_prompts as tp  # noqa: E402


def test_text_layout_matches_standard_v1():
    build = json.loads(tp.BUILD.read_text())
    text = tp.text_for("ttft-1k", 3, build["record_format"], build["summary_question"])
    lines = text.split("\n")
    assert lines[0] == "[case ttft-1k]"
    assert lines[1] == "record000001: alpha beta gamma delta epsilon zeta eta theta."
    assert lines[3] == "record000003: alpha beta gamma delta epsilon zeta eta theta."
    assert lines[4] == build["summary_question"]


def test_chat_form_is_ds_refs():
    src = (Path(__file__).resolve().parents[1] / "ref" / "ds_ref.py").read_text(encoding="utf-8")
    assert 'return bos + "<｜User｜>" + text + "<｜Assistant｜></think>"' in src
    assert tp.BOS == "<｜begin▁of▁sentence｜>" and tp.USER == "<｜User｜>" and tp.ASSISTANT_NO_THINK == "<｜Assistant｜></think>"


def test_length_rule(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    if not tp.ORIG_TOKENIZER.exists():
        pytest.skip("no DeepSeek tokenizer.json")
    out = tmp_path / "p.jsonl"
    assert tp.main(["--out", str(out), "--targets", "1024"]) == 0
    row = json.loads(out.read_text().splitlines()[0])
    assert row["name"] == "ttft-1k" and abs(len(row["prompt_ids"]) - 1024) <= 0.02 * 1024
    tok = tokenizers.Tokenizer.from_file(str(tp.ORIG_TOKENIZER))
    longer = tp.ids_for(tok, tp.text_for("ttft-1k", row["records"] + 1, "record{:06d}: alpha beta gamma delta epsilon zeta eta theta.",
                                         "Summarize the structure of these records and explain how to look up a record by its ID."))
    assert len(longer) > 1024
