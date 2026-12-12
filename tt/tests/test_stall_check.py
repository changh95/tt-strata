"""tt/tools/stall_check.py: the gap summary, and a run against the fake backend's user slots. No device."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tt" / "tools" / "stall_check.py"
ENGINE = ROOT / "tt" / "engine" / "strata-tt-engine"
sys.path.insert(0, str(ROOT / "tt" / "tools"))
import stall_check as SC  # noqa: E402


def test_summarize_splits_the_gaps_at_the_long_requests_arrival():
    s = SC.summarize({1: [0.0, 0.1, 0.2, 1.5, 1.6]}, 0.25, [1])
    assert s[1]["max_gap_before_s"] == 0.1 and s[1]["max_gap_after_s"] == 1.3 and s[1]["tokens"] == 5


def test_a_run_on_the_fake_engine(tmp_path):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"exe": str(ENGINE), "args": ["--backend", "fake", "--fake-token-ms", "2"], "cwd": str(ROOT)}))
    recs = tmp_path / "recs.jsonl"
    with open(recs, "w") as f:
        for k in range(3):
            f.write(json.dumps({"prompt": f"p{k}", "prompt_token_ids": [100 + k + i for i in range(20)]}) + "\n")
    out = tmp_path / "stall.json"
    r = subprocess.run([sys.executable, str(TOOL), "--config", str(cfg), "--out", str(out), "--users", "3", "--decoders", "2",
                        "--long", "500", "--warm", "4", "--prompts", str(recs)], capture_output=True, text=True, timeout=120)
    doc = json.loads(out.read_text())
    assert r.returncode == 0, (r.stdout, r.stderr, doc)
    assert doc["stall_s"] is not None and doc["long_first_token_s"] is not None and len(doc["decoders"]) == 2


def test_a_solo_run_with_a_then_suffix(tmp_path):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"exe": str(ENGINE), "args": ["--backend", "fake", "--fake-token-ms", "2"], "cwd": str(ROOT)}))
    recs = tmp_path / "recs.jsonl"
    with open(recs, "w") as f:
        for k in range(3):
            f.write(json.dumps({"prompt": f"p{k}", "prompt_token_ids": [100 + k + i for i in range(20)]}) + "\n")
    out = tmp_path / "stall.json"
    r = subprocess.run([sys.executable, str(TOOL), "--config", str(cfg), "--out", str(out), "--users", "2", "--decoders", "0",
                        "--long", "300", "--then-suffix", "40", "--prompts", str(recs)], capture_output=True, text=True, timeout=120)
    doc = json.loads(out.read_text())
    assert r.returncode == 0, (r.stdout, r.stderr, doc)
    assert doc["stall_s"] == 0.0 and doc["long_tokens"] and doc["then"]["tokens"]
