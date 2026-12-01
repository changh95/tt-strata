"""Bring-up C1 script (tt/tools/d2_open_close.py): the guards that need no device."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tt" / "tools" / "d2_open_close.py"


def run(env_extra=None, drop=()):
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(env_extra or {})
    return subprocess.run([sys.executable, str(SCRIPT), "--hardware-profile", "tray2-41-45-46-47"], capture_output=True, text=True, timeout=60, env=env)


def test_refuses_a_profile_these_hosts_do_not_have_before_any_device_library_is_imported():
    r = run()
    assert r.returncode != 0 and "unknown hardware profile 'tray2-41-45-46-47'" in r.stderr and "ttnn" not in r.stderr


def test_source_imports_the_device_library_only_after_the_environment_is_set():
    text = SCRIPT.read_text()
    code = [l for l in text.splitlines() if l.startswith("import ") or l.startswith("from ")]
    assert not any("ttnn" in l for l in code)                                   # no module-level import
    body = text[text.index("def main"):]
    assert body.index("os.environ.setdefault(k, v)") < body.index("import ttnn")
    assert body.index('os.environ["TT_VISIBLE_DEVICES"] = e["TT_VISIBLE_DEVICES"]') < body.index("import ttnn")
    assert body.index("runtime._check_env()") < body.index("import ttnn")


def test_the_result_says_what_failed_and_the_close_runs_even_when_the_open_failed_after_the_mesh_exists():
    text = SCRIPT.read_text()
    assert "open_error" in text and "cleanup_errors" in text and "_close(ttnn, mesh, None, True" in text
