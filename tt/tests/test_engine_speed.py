"""tt/tools/engine_speed.py: prompt fitting, the DONE parser (the server's own timings formula) and a run against the fake engine. Device-free."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
sys.path.insert(0, str(ROOT / "tt" / "tests"))
import engine_speed as E  # noqa: E402
from test_engine_smoke import ENGINE  # noqa: E402

# a toy tokenizer: one token per character; the "template" adds a 7-token head and a 5-token tail
DECODE = lambda ids: "".join(chr(97 + i % 26) for i in ids)             # noqa: E731
RENDER = lambda text: [0] * 7 + [ord(c) for c in text] + [1] * 5        # noqa: E731


def test_a_prompt_is_fitted_to_the_length_around_the_template():
    body = list(range(5000))
    ids, used = E.fit_prompt(body, 100, 1000, DECODE, RENDER)
    assert len(ids) == 1000 and used == 1000 - 12                          # the template's 12 tokens come off the body
    ids2, _ = E.fit_prompt(body, 2000, 1000, DECODE, RENDER)
    assert ids2[7] != ids[7]                                                # another offset, another body
    with pytest.raises(ValueError, match="too short"):
        E.fit_prompt(body, 4500, 1000, DECODE, RENDER)
    with pytest.raises(ValueError, match="outside"):
        E.fit_prompt(body, 5000, 10, DECODE, RENDER)


def test_the_corpus_is_this_repositorys_cpp_sources():
    text = E.corpus_text()
    assert text.startswith("// file: src/") and len(text) > 1_000_000       # 12.6 MB at the time of writing: room for many distinct 32K prompts


def test_done_gives_the_servers_timings():
    # serve/server.py:6911-6918: prompt_n = prompt - cache_n, prompt_per_second = prompt_n / prompt_ms, predicted_per_second = generated / decode_ms
    t = E.parse_done("DONE 96 85 268.1 2371.4 length 0 0 0".split())
    assert t["prompt_n"] == 85 and t["prompt_per_second"] == round(85 / 0.2681, 1) and t["predicted_per_second"] == round(96 / 2.3714, 2)
    t = E.parse_done("DONE 16 85 37.4 373.3 length 9 12 84".split())
    assert (t["drafts_accepted"], t["drafts_offered"]) == (9, 12)
    assert t["reused"] == 84 and t["prompt_n"] == 1


def test_a_run_against_the_fake_engine_reports_every_prompt_and_quits(tmp_path):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"exe": str(ENGINE), "args": ["--backend", "fake", "--fake-token-ms", "1"], "cwd": str(tmp_path)}))
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("".join(json.dumps({"name": f"p{k}", "ids": [100 * k + i for i in range(30 + 10 * k)]}) + "\n" for k in range(1, 4)))
    out = tmp_path / "speed.json"
    r = subprocess.run([sys.executable, str(ROOT / "tt" / "tools" / "engine_speed.py"), "run", "--config", str(cfg), "--prompts", str(prompts),
                        "--out", str(out), "--gen", "8", "--ready-timeout", "30"], capture_output=True, text=True, timeout=120)
    report = json.loads(out.read_text())
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    assert [x["name"] for x in report["runs"]] == ["p1", "p2", "p3"] and [x["length"] for x in report["runs"]] == [40, 50, 60]
    assert all(x["predicted_n"] == 8 and x["full_output"] and not x["body_reused"] for x in report["runs"]) and report["exit_code"] == 0
