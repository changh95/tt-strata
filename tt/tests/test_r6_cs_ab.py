"""tt/resident/r6_cs_ab.py (P1 R6 + R4.3d): the chip-split A/B driver's logic with a fake engine, CPU only (no engine, no chip)."""
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "resident"))
import r6_cs_ab as AB  # noqa: E402


class _FakeEngine:
    runs = []
    tokens = {"1": [5, 6, 7, 8], "0": [5, 6, 7, 8]}

    def __init__(self, exe, args, cwd, err, env):
        self.mode = env["RESIDENT_QSA_CHIPSPLIT"]
        _FakeEngine.runs.append(dict(env))
        self.lines = []
        self.p = type("P", (), {"wait": lambda s, timeout=None: 0, "poll": lambda s: 0})()
        self.ready = False

    def get(self, timeout):
        self.ready = True
        return (time.monotonic(), "READY 131008 stop")

    def gen(self, ids, new, timeout=0):
        t0 = time.monotonic()
        toks = self.tokens[self.mode][:new]
        for i, t in enumerate(toks):
            self.lines.append((t0 + 0.01 * (i + 1), f"T {t}"))
        self.gen_ids = ids
        return dict(tokens=toks, done=["DONE"], err=None, t_first_token=0.5, t_start=t0)

    def send(self, text):
        pass


@pytest.fixture
def fake(monkeypatch, tmp_path):
    rec = tmp_path / "records.jsonl"
    rec.write_text(json.dumps({"name": "acceptance-document", "prompt_tokens": 3, "ids": [1, 2, 3, 9]}) + "\n")
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"exe": "x", "args": [], "env": {"QWEN38_SLAB_PAD": "1"}}))
    monkeypatch.setattr(AB.ES, "Engine", _FakeEngine)
    monkeypatch.setattr(AB.ES, "chips_free", lambda: True)
    _FakeEngine.runs = []
    return cfg, rec, tmp_path


def test_identical_tokens_pass_and_each_run_gets_its_switch(fake):
    cfg, rec, tmp = fake
    _FakeEngine.tokens = {"1": [5, 6, 7, 8], "0": [5, 6, 7, 8]}
    rc = AB.main(["--config", str(cfg), "--out", str(tmp / "ab.json"), "--records", str(rec), "--new", "4"])
    rep = json.loads((tmp / "ab.json").read_text())
    assert rc == 0 and rep["identical"] and rep["complete_blocks_at_first_step"] == 8250
    assert [r["RESIDENT_QSA_CHIPSPLIT"] for r in _FakeEngine.runs] == ["1", "0"]
    assert all(r["QWEN38_SLAB_PAD"] == "1" for r in _FakeEngine.runs)  # (the run-config's env kept)


def test_a_difference_fails_and_says_where(fake):
    cfg, rec, tmp = fake
    _FakeEngine.tokens = {"1": [5, 6, 7, 8], "0": [5, 6, 9, 8]}
    rc = AB.main(["--config", str(cfg), "--out", str(tmp / "ab.json"), "--records", str(rec), "--new", "4"])
    rep = json.loads((tmp / "ab.json").read_text())
    assert rc == 1 and not rep["identical"] and rep["first_difference"] == 2


def test_the_prompt_must_reach_the_split():
    with pytest.raises(AssertionError):
        AB.main(["--config", "x", "--out", "y", "--prompt-tokens", "32000"])
