"""Cases for the .claude hooks. Device-free: the guard only parses command strings."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HOOKS = ROOT / ".claude" / "hooks"

_spec = importlib.util.spec_from_file_location("pretool_bash_guard", HOOKS / "pretool_bash_guard.py")
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)

BLOCKED = [
    # tt-flash
    "tt-flash flash --fw fw.fwbundle",
    "sudo tt-flash --fw fw.fwbundle",
    "echo ok && sudo -E tt-flash x",
    # tt-smi resets
    "tt-smi -r",
    "tt-smi -r 0",
    "tt-smi --reset",
    "sudo tt-smi -glx_reset",
    "tt-smi -glx_reset_tray 2",
    "tt-smi -glx_reset_auto",
    "timeout 60 tt-smi --reset 0000:41:00.0",
    # ipmitool
    "ipmitool raw 0x30 0x8b 0xf 0xff 0x0 0xf",
    "sudo ipmitool -I lanplus -H bmc -U u -P p raw 0x30 0x8B 0x4 0xff 0x0 0xf",
    "ipmitool chassis power cycle",
    "ipmitool power off",
    "ipmitool mc reset cold",
    # driver unload
    "rmmod tenstorrent",
    "sudo rmmod -f tenstorrent",
    "sudo modprobe -r tenstorrent",
    "modprobe -rv tenstorrent",
    "modprobe --remove tenstorrent",
    "sudo dkms remove tenstorrent/2.10.0 --all",
    # host power
    "reboot",
    "sudo reboot",
    "sudo shutdown -h now",
    "poweroff",
    "systemctl reboot",
    "sudo systemctl poweroff",
    "init 6",
    # TT_VISIBLE_DEVICES by hand
    "TT_VISIBLE_DEVICES=0000:41:00.0 python3 x.py",
    "export TT_VISIBLE_DEVICES=8",
    "env TT_VISIBLE_DEVICES=8 python3 x.py",
    "sudo -E TT_VISIBLE_DEVICES=8 python3 x.py",
    'bash -c "TT_VISIBLE_DEVICES=8 python3 x.py"',
    "tt/tools/chip run -- env TT_VISIBLE_DEVICES=0000:01:00.0 python3 x.py",
    "python3 -c \"import os; os.environ['TT_VISIBLE_DEVICES']='8'\"",
    # pytest -m device outside tools/chip
    "pytest -m device",
    "pytest -mdevice",
    "python3 -m pytest tt/tests -m device",
    "python -m pytest -m 'device and not slow'",
    "pytest -m \"slow or device\"",
    # additional rules (ADR-012)
    "tt-smi -s",
    "tt-smi",
    "sudo tt-smi --list",
    "python3 -c 'import ttnn; ttnn.open_device(0)'",
    "python3 -c 'import tt_umd'",
    # nesting
    "echo hi && tt-smi -r",
    "true; sudo tt-flash x",
    "echo $(tt-smi -r)",
    'echo "$(sudo reboot)"',
    "bash -c 'echo a; sudo reboot'",
    "eval 'tt-flash x'",
    "bash <<'EOF'\nsudo reboot\nEOF",
    "python3 - <<'EOF'\nimport ttnn\nEOF",
    # forbidden even through the chip launcher
    "tt/tools/chip run -- tt-smi -r",
    "tt/tools/chip run -- sudo tt-flash x",
    # line continuations must not hide a forbidden command
    "echo hi \\\n&& sudo tt-flash x",
    "true \\\n; tt-smi -r",
    "ls \\\n  -la \\\n&& TT_VISIBLE_DEVICES=8 python3 x.py",
]

ALLOWED = [
    "ls -la",
    "git status",
    "git commit -m 'docs: explain why tt-flash and reboot are forbidden'",
    'grep -rn "tt-flash" docs/',
    'grep -n "TT_VISIBLE_DEVICES=" docs/phases.md',
    'echo "tt-smi -r is forbidden"',
    "echo $TT_VISIBLE_DEVICES",
    "cat /sys/module/tenstorrent/version",
    "cat /sys/class/tenstorrent/tenstorrent\\!8/tt_fw_bundle_ver",
    "ls /dev/tenstorrent/",
    "tt-smi --version",
    "tt-smi -h",
    "ipmitool sdr list",
    "modprobe -c",
    "systemctl status tenstorrent-dkms",
    'pytest -m "not device"',
    "python3 -m pytest tt/tests -m 'not device' -q",
    "python3 -m pytest tt/tests -m 'smoke and not device'",
    "pytest tt/tests",
    "python3 -c 'print(1)'",
    "taskset -c 0-7 python3 tt/tools/budget.py",
    "timeout 60 nice -n 10 python3 x.py",
    "bash script.sh",
    "cat > notes.md <<'EOF'\nnever run tt-smi -r or tt-flash\nEOF",
    # through the chip launcher
    "tt/tools/chip run --chips 8 -- python3 x.py",
    "tt/tools/chip run -- tt-smi -s",
    "python3 tt/tools/chip.py run -- python3 -m pytest -m device tt/tests",
    "timeout 600 tt/tools/chip run -- pytest -m device",
    "tt/tools/chip run -- python3 -c 'import ttnn'",
    # multi-line commands with line continuations and forbidden words only inside quotes (a real commit command)
    "git config user.name \"x\" \\\n&& git add .claude tt \\\n&& git commit -m \"guard blocks tt-flash and tt-smi resets\" \\\n  -m \"second paragraph about reboot\"",
    "git log --format='%h %an <%ae>%n    %s' -3 && echo '(clean if empty)'",
]


@pytest.mark.parametrize("cmd", BLOCKED)
def test_blocked(cmd):
    reason = guard.check_command(cmd)
    assert reason, f"should be blocked: {cmd!r}"


@pytest.mark.parametrize("cmd", ALLOWED)
def test_allowed(cmd):
    reason = guard.check_command(cmd)
    assert reason is None, f"should be allowed: {cmd!r} (got: {reason})"


def _run_guard(payload: str):
    return subprocess.run(["bash", str(HOOKS / "pretool_bash_guard.sh")], input=payload, text=True,
                          capture_output=True, timeout=30)


def test_guard_script_blocks_with_exit_2_and_reason_on_stderr():
    p = _run_guard(json.dumps({"tool_name": "Bash", "tool_input": {"command": "sudo tt-smi -r"}}))
    assert p.returncode == 2
    assert "BLOCKED" in p.stderr and "tt-smi" in p.stderr
    assert p.stdout == ""


def test_guard_script_allows_and_is_silent():
    p = _run_guard(json.dumps({"tool_name": "Bash", "tool_input": {"command": "ls"}}))
    assert p.returncode == 0 and p.stderr == "" and p.stdout == ""


@pytest.mark.parametrize("payload", ["", "not json", "{}", json.dumps({"tool_name": "Read", "tool_input": {}})])
def test_guard_script_never_breaks_other_input(payload):
    assert _run_guard(payload).returncode == 0


# ---- PostToolUse hook -------------------------------------------------------------------------------------------

def _post(proj: Path):
    env = dict(os.environ, CLAUDE_PROJECT_DIR=str(proj), TT_HOOK_PYTHON=sys.executable)
    return subprocess.run(["bash", str(HOOKS / "posttool_pytest.sh")], env=env, text=True, capture_output=True,
                          timeout=120)


def _mini_project(tmp_path: Path, test_body: str | None):
    (tmp_path / "tt").mkdir()
    shutil.copy(ROOT / "tt" / "pytest.ini", tmp_path / "tt" / "pytest.ini")
    if test_body is not None:
        (tmp_path / "tt" / "tests").mkdir()
        (tmp_path / "tt" / "tests" / "test_mini.py").write_text(test_body)
    return tmp_path


def test_post_hook_silent_when_no_tests_exist(tmp_path):
    p = _post(_mini_project(tmp_path, None))
    assert p.returncode == 0 and p.stderr == "" and p.stdout == ""


def test_post_hook_silent_when_tests_pass(tmp_path):
    p = _post(_mini_project(tmp_path, "def test_ok():\n    assert True\n"))
    assert p.returncode == 0 and p.stderr == ""


def test_post_hook_fails_with_last_30_lines(tmp_path):
    body = "def test_bad():\n" + "".join(f"    x{i} = {i}\n" for i in range(60)) + "    assert False, 'boom'\n"
    p = _post(_mini_project(tmp_path, body))
    assert p.returncode == 2
    assert "boom" in p.stderr
    assert len(p.stderr.rstrip("\n").splitlines()) <= 30


def test_post_hook_does_not_run_device_tests(tmp_path):
    body = "import pytest\n\n@pytest.mark.device\ndef test_dev():\n    assert False, 'device test ran'\n"
    p = _post(_mini_project(tmp_path, body))
    assert p.returncode == 0, p.stderr


def test_post_hook_silent_when_pytest_missing(tmp_path):
    env = dict(os.environ, CLAUDE_PROJECT_DIR=str(_mini_project(tmp_path, "def test_ok():\n    pass\n")),
               TT_HOOK_PYTHON="/bin/false")
    p = subprocess.run(["bash", str(HOOKS / "posttool_pytest.sh")], env=env, text=True, capture_output=True,
                       timeout=60)
    assert p.returncode == 0 and p.stderr == ""
