"""tt/tools/engine_gsm8k.py against the fake backend: one at a time and with N requests in flight (Q-L C1 gate C1-3). No device."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tt" / "tools" / "engine_gsm8k.py"
ENGINE = ROOT / "tt" / "engine" / "strata-tt-engine"


def _run(tmp_path, extra_args, tool_args):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"exe": str(ENGINE), "args": ["--backend", "fake", "--fake-token-ms", "1", *extra_args], "cwd": str(ROOT)}))
    items = tmp_path / "items.jsonl"
    with open(items, "w") as f:
        for k in range(7):
            f.write(json.dumps({"name": f"q{k}", "ids": [100 + k, 200 + k, 300 + k]}) + "\n")
    out = tmp_path / "answers.jsonl"
    r = subprocess.run([sys.executable, str(TOOL), "--config", str(cfg), "--items", str(items), "--out", str(out),
                        "--max-new", "12", *tool_args], capture_output=True, text=True, timeout=120)
    return r, [json.loads(l) for l in out.read_text().splitlines()] if out.exists() else []


def test_concurrent_answers_every_item_in_order(tmp_path):
    r, answers = _run(tmp_path, [], ["--concurrent", "3"])
    assert r.returncode == 0, r.stdout + r.stderr
    assert [a["name"] for a in answers] == [f"q{k}" for k in range(7)]
    assert all(a["token_ids"] and a["finish"] in ("stop", "length") for a in answers)
    assert "7 items, 3 in flight" in r.stdout


def test_concurrent_matches_one_at_a_time_on_the_fake(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one, a1 = _run(tmp_path / "a", [], [])
    many, a3 = _run(tmp_path / "b", [], ["--concurrent", "3"])
    assert one.returncode == 0 and many.returncode == 0
    assert [a["token_ids"] for a in a1] == [a["token_ids"] for a in a3]      # the fake's tokens depend on the history only


def test_concurrent_needs_two_to_eight(tmp_path):
    r, _ = _run(tmp_path, [], ["--concurrent", "9"])
    assert r.returncode == 2 and "2..8" in r.stderr
