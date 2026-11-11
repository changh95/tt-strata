"""tt/serve/make_run_config.py: the run-config that makes Strata's server start our engine. Device-free."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "serve"))
import make_run_config as M  # noqa: E402


def cfg(**kw):
    return M.build("tray2-41-45-46-47", "/tok", "/ckpt", "/cache", **kw)


def test_the_config_has_what_the_server_reads_and_nothing_that_wedges_it():
    c = cfg()
    assert c["exe"].endswith("tt/engine/strata-tt-engine") and Path(c["exe"]).is_absolute() and Path(c["exe"]).exists()
    assert c["args"][:4] == ["--backend", "demo", "--lease-chips", "0000:41:00.0,0000:45:00.0,0000:46:00.0,0000:47:00.0"]
    assert c["drafting"] == "off" and c["mtp"] is False
    assert "vision" not in c and "parallel" not in c
    assert c["engine_ready_s"] >= 900 and c["tokenizer"] == "/tok" and c["arch"] == "qwen4exp"
    assert c["model_name"].startswith("qwen3.8-flash-next")


def test_the_demo_args_name_the_profile_checkpoint_cache_and_context():
    a = cfg()["args"]
    assert a[a.index("--hardware-profile") + 1] == "tray2-41-45-46-47"
    assert a[a.index("--checkpoint") + 1] == "/ckpt" and a[a.index("--cache-root") + 1] == "/cache"
    assert a[a.index("--allocated-context") + 1] == "32768"


def test_an_unknown_or_ring_line_is_refused():
    with pytest.raises(SystemExit):
        M.build("tray2-41-42-46-45", "/t", "/c", "/k")


def test_cli_writes_valid_json_and_the_server_parses_it(tmp_path):
    out = tmp_path / "cfg.json"
    r = subprocess.run([sys.executable, str(ROOT / "tt/serve/make_run_config.py"), "--line", "tray2-45-46-47-48", "--tokenizer", "/t", "--backend", "fake",
                        "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    c = json.loads(out.read_text())
    assert c["args"] == ["--backend", "fake", "--lease-chips", "0000:45:00.0,0000:46:00.0,0000:47:00.0,0000:48:00.0"]
    sys.path.insert(0, str(ROOT))
    server = pytest.importorskip("serve.server")
    parsed = server.parse_config_text(out.read_text(), str(out))
    server.split_joined_args(parsed)
    assert parsed["exe"] == c["exe"] and parsed["args"] == c["args"]
