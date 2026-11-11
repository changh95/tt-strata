"""tt/ref/gsm8k.py: the answer extractor and the scorer (torch-free; `build` needs the demo's interpreter and the checkpoint)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ref"))
import gsm8k as G  # noqa: E402


@pytest.mark.parametrize("answer,want", [
    ("She makes 9 * 2 = $<<9*2=18>>18 every day.\n#### 18", "18"),
    ("x\n#### 1,234", "1234"),
    ("#### 7.50", "7.5"),
    ("#### -3", "-3"),
])
def test_gold_is_the_number_after_the_hashes(answer, want):
    assert G.gold(answer) == want


@pytest.mark.parametrize("text,want", [
    ("Step 1 ... so the total is 12.\n#### 18", "18"),
    ("works out.\n\n#### $1,234.00", "1234"),
    ("#### 5 then later #### 6", "6"),                                       # the last marker wins
    ("The result is \\boxed{42}.", "42"),
    ("So the answer is 3.5 dollars", "3.5"),
    ("I bought 3 apples and 4 pears, 7 in all", "7"),                         # fallback: the last number
    ("no number at all", None),
])
def test_extract_prefers_the_marker_then_boxed_then_answer_is_then_last_number(text, want):
    assert G.extract(text) == want


def test_correct_compares_numbers_not_strings():
    assert G.correct("#### 18.0", "18") and G.correct("#### 1,000", "1000") and G.correct("#### 0.50", "0.5")
    assert not G.correct("#### 19", "18") and not G.correct("nothing", "18")


def test_score_counts_hits_and_reports_unanswered_items(tmp_path, capsys):
    items = tmp_path / "items.jsonl"
    items.write_text("".join(json.dumps({"name": f"gsm8k-{i:03d}", "ids": [1], "gold": g}) + "\n" for i, g in enumerate(["18", "5", "7"])))
    ans = tmp_path / "ans.jsonl"
    ans.write_text(json.dumps({"name": "gsm8k-000", "text": "#### 18", "token_ids": [1, 2]}) + "\n" + json.dumps({"name": "gsm8k-001", "text": "#### 6", "token_ids": [3]}) + "\n")
    assert G.main(["score", "--items", str(items), "--answers", str(ans)]) == 1          # item 2 has no answer: not a clean run
    out = capsys.readouterr().out
    assert "accuracy 1/2" in out and "1 unanswered" in out and "gsm8k-001  BAD" in out
    ans.write_text(ans.read_text() + json.dumps({"name": "gsm8k-002", "text": "so 7\n#### 7"}) + "\n")
    assert G.main(["score", "--items", str(items), "--answers", str(ans)]) == 0
    assert "accuracy 2/3" in capsys.readouterr().out


# ----------------------------------------------------------------------------------------------- the greedy loop of ref_a_generate.py (the oracle itself needs the checkpoint)
import numpy as np  # noqa: E402
import ref_a_generate as R  # noqa: E402


def _step_script(tokens_out, V=300):
    """A fake model: the k-th call returns logits whose argmax is tokens_out[k]; it records what it was fed."""
    fed = []

    def step(tokens, state):
        k = 0 if state is None else state
        fed.append(list(tokens))
        logits = np.zeros(V, dtype=np.float32)
        logits[tokens_out[k]] = 1.0
        return logits, k + 1
    return step, fed


def test_greedy_feeds_the_prompt_once_then_one_token_at_a_time_and_ends_on_the_stop_token():
    stop = 299                                                                   # the fake vocabulary has 300 entries
    step, fed = _step_script([11, 12, stop])
    out, finish = R.greedy(step, [1, 2, 3], 10, stop_ids=(stop,))
    assert out == [11, 12, stop] and finish == "stop" and fed == [[1, 2, 3], [11], [12]]


def test_greedy_stops_at_the_length_limit_without_a_stop_token():
    step, fed = _step_script([5, 6, 7, 8])
    out, finish = R.greedy(step, [9], 3)
    assert out == [5, 6, 7] and finish == "length" and fed == [[9], [5], [6]]


def test_done_names_lets_an_interrupted_run_resume(tmp_path):
    p = tmp_path / "a.jsonl"
    assert R.done_names(p) == set()
    p.write_text(json.dumps({"name": "x"}) + "\n" + json.dumps({"name": "y"}) + "\n\n")
    assert R.done_names(p) == {"x", "y"}
