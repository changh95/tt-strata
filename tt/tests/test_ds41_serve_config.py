"""Q-D D4a-3: DeepSeek's run-config (tt/serve/make_ds41_run_config.py) and tokenizer directory (tt/serve/make_ds41_tokenizer_dir.py)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "serve"))
import make_ds41_run_config as RC  # noqa: E402
import make_ds41_tokenizer_dir as TD  # noqa: E402


def weights_dir(tmp_path):
    d = tmp_path / "w"
    d.mkdir()
    (d / "ds41-bfp4e-bfp8d.ttq").write_bytes(b"\0")
    return d


def test_the_run_config_starts_our_engine_on_deepseek_with_arch_deepseek41(tmp_path):
    w = weights_dir(tmp_path)
    cfg = RC.build("TOK", str(w), "PACK", context=131072, prefill_min=192, replay_records="R.jsonl", replay_gate="require")
    assert cfg["arch"] == "deepseek41" and cfg["model_name"] == "deepseek-v4.1-flash" and cfg["tokenizer"] == "TOK"
    assert cfg["exe"].endswith("tt/engine/strata-tt-engine") and "parallel" not in cfg and cfg["drafting"] == "off"
    a = cfg["args"]
    assert a[:2] == ["--backend", "lab"] and a[a.index("--lab-model") + 1] == str(w) and a[a.index("--lab-pack") + 1] == "PACK"
    assert a[a.index("--context") + 1] == "131072" and a[a.index("--lab-prefill-min") + 1] == "192"
    assert a[a.index("--replay-records") + 1] == "R.jsonl" and a[a.index("--replay-gate") + 1] == "require"
    assert cfg["engine_ready_s"] >= 3600 and cfg["env"]["STRATA_ENGINE_NICE"] == "0"


def test_the_run_config_refuses_a_bad_context_or_missing_weights(tmp_path):
    w = weights_dir(tmp_path)
    for ctx in (2048, 2097152):
        with pytest.raises(SystemExit):
            RC.build("TOK", str(w), "PACK", context=ctx)
    assert RC.build("TOK", str(w), "PACK", context=262144)["args"][-1] == "262144"
    assert RC.build("TOK", str(w), "PACK", context=1048576)["args"][-1] == "1048576"
    with pytest.raises(SystemExit):
        RC.build("TOK", str(tmp_path), "PACK")


def test_the_main_writes_json(tmp_path):
    w = weights_dir(tmp_path)
    out = tmp_path / "cfg.json"
    assert RC.main(["--tokenizer", "T", "--weights", str(w), "--pack", "P", "--out", str(out),
                    "--dspark", "D.gguf", "--dspark-conf", "0.5", "--dspark-block", "5",
                    "--adapt-every", "32", "--adapt-swaps", "1"]) == 0
    cfg = json.loads(out.read_text())
    a = cfg["args"]
    assert cfg["arch"] == "deepseek41" and cfg["drafting"] == "off"
    assert a[a.index("--lab-dspark") + 1] == "D.gguf" and a[a.index("--lab-dspark-conf") + 1] == "0.5"
    assert a[a.index("--lab-dspark-block") + 1] == "5"
    assert a[a.index("--lab-adapt-every") + 1] == "32" and a[a.index("--lab-adapt-swaps") + 1] == "1"
    out_p = tmp_path / "cfg_p4.json"
    assert RC.main(["--tokenizer", "T", "--weights", str(w), "--pack", "P", "--out", str(out_p), "--parallel", "4",
                    "--dspark", "D.gguf", "--prefix-ram-mib", "1024", "--prefix-spill-min", "256",
                    "--prefix-ssd-mib", "4096", "--prefix-ssd-dir", "/tmp/pfx",
                    "--prefill-segment", "2048", "--interleave-rounds", "2"]) == 0
    cfg_p = json.loads(out_p.read_text())
    ap = cfg_p["args"]
    assert cfg_p["parallel"] == 4 and cfg_p["arch"] == "deepseek41"
    assert ap[ap.index("--lab-dspark") + 1] == "D.gguf"
    assert ap[ap.index("--lab-prefix-ram-mib") + 1] == "1024" and ap[ap.index("--lab-prefix-spill-min") + 1] == "256"
    assert ap[ap.index("--lab-prefix-ssd-mib") + 1] == "4096" and ap[ap.index("--lab-prefix-ssd-dir") + 1] == "/tmp/pfx"
    assert ap[ap.index("--lab-prefill-segment") + 1] == "2048" and ap[ap.index("--lab-interleave-rounds") + 1] == "2"
    with pytest.raises(SystemExit):
        RC.build("T", str(w), "P", parallel=5)
    with pytest.raises(SystemExit):
        RC.build("T", str(w), "P", prefix_ssd_mib=1024)
    with pytest.raises(SystemExit):
        RC.build("T", str(w), "P", prefill_segment=1024)


def test_the_tokenizer_writer_is_upstreams_unchanged():
    pg = TD.upstream()
    assert callable(pg.write_tokenizer) and callable(pg.Gguf)


def test_the_tokenizer_dir_from_the_real_pack(tmp_path):
    pack = ROOT.parent / "strata-data" / "packs" / "ista-dsv41-flash-1017-gsq-rco"
    if not any(pack.glob("*.gguf")):
        pytest.skip("no 2.00 pack on this host")
    tok = TD.build(pack, tmp_path / "tok")
    assert tok["pre"] == "deepseek3" and tok["special_ids"]["eos"] == 1 and tok["special_ids"]["bos"] == 0
    vocab = json.loads((tmp_path / "tok" / "vocab.json").read_text())
    assert len(vocab) == 129280 and (tmp_path / "tok" / "chat_template.jinja").stat().st_size > 1000
    assert (tmp_path / "tok" / "merges.txt").stat().st_size > 0 and (tmp_path / "tok" / "token_type.json").is_file()
