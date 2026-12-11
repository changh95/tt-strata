"""tt/tools/prefix_check.py: the pure parts (prompt building, the gate's verdict) without a device."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
import prefix_check as PC  # noqa: E402


def test_tile_and_build_case():
    assert PC.tile([1, 2, 3], 7) == [1, 2, 3, 1, 2, 3, 1]
    with pytest.raises(ValueError):
        PC.tile([], 3)
    p, s = PC.build_case([{"prompt_token_ids": [5, 6]}, {"prompt_token_ids": [9]}], 5, 3)
    assert p == [5, 6, 5, 6, 5] and s == [9, 9, 9]
    with pytest.raises(ValueError):
        PC.build_case([{"prompt_token_ids": [5]}], 5, 3)


def test_leading_equal():
    assert PC.leading_equal([1, 2, 3], [1, 2, 4]) == 2
    assert PC.leading_equal([1, 2], [1, 2, 3]) == 2
    assert PC.leading_equal([], [1]) == 0


def _req(tokens, reused=None, resume=None, ttft=0.1):
    return {"tokens": tokens, "reused": reused, "resume": resume, "ttft_s": ttft}


def _case(L, r2, r3):
    return {"length": L, "r2": r2, "r3": r3}


def test_check_pass_and_reported_conversation():
    warm = {"cases": [_case(4096, _req([1, 2, 3], reused=4096, resume=4096), _req([7, 8, 9], reused=4150))]}
    cold = {"cases": [_case(4096, _req([1, 2, 3]), _req([7, 8, 0]))]}
    v = PC.check(warm, cold)
    assert v["pass"] is True
    row = v["lengths"][0]
    assert row["prompt_prefix_exact"] and row["conversation_leading_equal"] == 2 and row["conversation_reused"] == 4150


@pytest.mark.parametrize("w2,c2", [
    (_req([1, 2, 3], reused=4096), _req([1, 2, 4])),          # a token differs
    (_req([1, 2, 3], reused=0), _req([1, 2, 3])),             # nothing restored
    (_req([1, 2, 3], reused=4096, resume=10), _req([1, 2, 3])),  # RESUME disagrees with DONE
    (_req([], reused=4096), _req([])),                         # no tokens at all
])
def test_check_fails(w2, c2):
    warm = {"cases": [_case(4096, w2, _req([1]))]}
    cold = {"cases": [_case(4096, c2, _req([1]))]}
    assert PC.check(warm, cold)["pass"] is False


def test_check_needs_matching_cases():
    assert PC.check({"cases": []}, {"cases": []})["pass"] is False
    warm = {"cases": [_case(4096, _req([1], reused=4096), _req([1])), _case(8192, _req([1], reused=8192), _req([1]))]}
    cold = {"cases": [_case(4096, _req([1]), _req([1]))]}
    assert PC.check(warm, cold)["pass"] is False


def test_fillers_are_distinct_and_sized():
    prompts = [{"prompt_token_ids": [1, 2]}, {"prompt_token_ids": [3]}, {"prompt_token_ids": [4, 5, 6]}]
    a, b = PC.filler(prompts, 0, 10), PC.filler(prompts, 1, 10)
    assert len(a) == len(b) == 10 and a != b and a[0] != b[0]


def test_fillers_stay_in_the_vocabulary_for_every_case():
    prompts = [{"prompt_token_ids": [1, 2]}, {"prompt_token_ids": [3]}, {"prompt_token_ids": [4, 5, 6]}]
    for case in range(4):
        for k in range(4):
            assert all(0 <= t < 248320 for t in PC.filler(prompts, 16 * case + k, 300))
    with pytest.raises(ValueError):
        PC.filler(prompts, 100000, 10)


def _sess_case(L, saved_tok, r3, reused):
    return {"length": L, "saved": {"ok": True, "tokens": saved_tok, "bytes": 10, "ms": 1.0}, "r3": _req(r3, reused=reused)}


def test_check_session():
    saved = {"cases": [_sess_case(4096, 4100, [1, 2], 4100)]}
    ok = {"cases": [{"length": 4096, "restored": {"ok": True, "tokens": 4100, "ms": 2.0}, "r3": _req([1, 2], reused=4100)}]}
    assert PC.check_session(saved, ok)["pass"] is True
    for bad in ({"tokens": 4100, "r3": ([1, 3], 4100)}, {"tokens": 4000, "r3": ([1, 2], 4100)}, {"tokens": 4100, "r3": ([1, 2], 0)},
                {"tokens": 4100, "r3": ([1, 2], 4096)}):
        doc = {"cases": [{"length": 4096, "restored": {"ok": True, "tokens": bad["tokens"], "ms": 2.0},
                          "r3": _req(bad["r3"][0], reused=bad["r3"][1])}]}
        assert PC.check_session(saved, doc)["pass"] is False
    assert PC.check_session({"cases": []}, {"cases": []})["pass"] is False


def test_session_phases_against_the_lab_fake(tmp_path):
    """save then restore through the engine process with the fake library (prefix cache on): the tool's whole path."""
    import subprocess
    fake_lib = ROOT / "tt" / "tests" / "fake_strata_lab.c"
    so = tmp_path / "libfake_strata_lab.so"
    import shutil
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("no C compiler")
    subprocess.run([cc, "-shared", "-fPIC", "-O1", "-I", str(ROOT / "tt" / "lab" / "capi"), str(fake_lib), "-o", str(so), "-lpthread"],
                   check=True)
    engine = ROOT / "tt" / "engine" / "strata-tt-engine"
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"exe": str(engine), "cwd": str(ROOT), "env": {"FAKE_LAB_EOS_AFTER": "6"},
                               "args": ["--backend", "lab", "--lab-lib", str(so), "--lab-model", str(tmp_path), "--context", "8192",
                                        "--lab-prefix-slots", "-1"]}))
    recs = tmp_path / "recs.jsonl"
    with open(recs, "w") as f:
        for k in range(3):
            f.write(json.dumps({"prompt": f"p{k}", "prompt_token_ids": [100 + k + i for i in range(30)]}) + "\n")
    (tmp_path / "sess").mkdir()
    r = subprocess.run([sys.executable, str(ROOT / "tt" / "tools" / "prefix_check.py"), "save", "--config", str(cfg), "--prompts", str(recs),
                        "--lens", "64,128", "--suffix", "20", "--gen", "8", "--session-dir", str(tmp_path / "sess"),
                        "--out", str(tmp_path / "save.json")], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    saved = json.loads((tmp_path / "save.json").read_text())
    assert all(c["saved"]["ok"] for c in saved["cases"]) and len(list((tmp_path / "sess").glob("*.q38pfx"))) == 2
    r = subprocess.run([sys.executable, str(ROOT / "tt" / "tools" / "prefix_check.py"), "restore", "--config", str(cfg), "--prompts",
                        str(recs), "--saved", str(tmp_path / "save.json"), "--out", str(tmp_path / "restore.json")],
                       capture_output=True, text=True, timeout=120)
    doc = json.loads((tmp_path / "restore.json").read_text())
    assert all(c["restored"]["ok"] for c in doc["cases"]), r.stdout + r.stderr
