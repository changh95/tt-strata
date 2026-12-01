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
    # Galaxy-wide resets
    "sudo tt-smi -glx_reset",
    "tt-smi -glx_reset_tray 2",
    "tt-smi -glx_reset_auto",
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
    "sudo dkms remove tenstorrent/2.11.0 --all",
    # host power
    "reboot",
    "sudo reboot",
    "sudo shutdown -h now",
    "poweroff",
    "systemctl reboot",
    "sudo systemctl poweroff",
    "init 6",
    "sudo kexec -e",
    # PCI resets and removal, sysrq (found in the review of 2026-12-01)
    "sudo setpci -s 01:00.0 COMMAND=0",
    "echo 1 | sudo tee /sys/bus/pci/devices/0000:01:00.0/remove",
    "echo 1 > /sys/bus/pci/devices/0000:01:00.0/reset",
    "echo 1 | sudo tee /sys/bus/pci/rescan",
    "echo b > /proc/sysrq-trigger",
    "ls | xargs sudo reboot",
    "watch -n 1 reboot",
    "xargs -n 1 tt-flash",
    "xargs -I {} sudo reboot",
    "find . -exec reboot {} ;",
    "find / -name x -execdir tt-flash {} +",
    "sudo dd if=/dev/zero of=/sys/bus/pci/devices/0000:01:00.0/reset bs=1 count=1",
    "echo 0000:01:00.0 | sudo tee /sys/bus/pci/drivers/tenstorrent/unbind",
    "echo 1 >/sys/bus/pci/devices/0000:01:00.0/remove",
    # nesting
    "true; sudo tt-flash x",
    'echo "$(sudo reboot)"',
    "bash -c 'echo a; sudo reboot'",
    "eval 'tt-flash x'",
    "bash <<'EOF'\nsudo reboot\nEOF",
    # line continuations must not hide a forbidden command
    "echo hi \\\n&& sudo tt-flash x",
    "true \\\n; sudo tt-smi -glx_reset",
]

ALLOWED = [
    "ls -la",
    "git status",
    "git commit -m 'docs: explain why tt-flash and reboot are forbidden'",
    'grep -rn "tt-flash" docs/',
    'echo "tt-flash is forbidden"',
    "cat /sys/module/tenstorrent/version",
    "cat /sys/class/tenstorrent/tenstorrent\\!0/tt_fw_bundle_ver",
    "cat /sys/bus/pci/devices/0000:01:00.0/current_link_width",
    "find . -name '*.py' -exec grep -l reboot {} ;",
    "xargs grep -n reboot",
    "watch -n 5 tt-smi -s",
    'git commit -m "block tee /sys/bus/pci/rescan"',
    'grep -n "> /proc/sysrq-trigger" docs/x.md',
    "ls /dev/tenstorrent/",
    "ipmitool sdr list",
    "modprobe -c",
    "systemctl status tenstorrent-dkms",
    "taskset -c 1-7 python3 tt/tools/budget.py",
    "timeout 60 nice -n 10 python3 x.py",
    "bash script.sh",
    "cat > notes.md <<'EOF'\nnever run tt-flash\nEOF",
    # single-tenant hosts (ADR-017): the Galaxy launcher rules are gone, and the owner allows a reset of this host's chips after a hang
    "tt-smi -s",
    "tt-smi --version",
    "tt-smi -r",
    "sudo tt-smi --reset 0,1,2,3",
    "TT_VISIBLE_DEVICES=0,1,2,3 python3 x.py",
    "pytest -m device tt/tests",
    'pytest -m "not device and not slow"',
    "python3 -c 'import ttnn'",
    # multi-line commands with line continuations and forbidden words only inside quotes (a real commit command)
    "git config user.name \"x\" \\\n&& git add .claude tt \\\n&& git commit -m \"guard blocks tt-flash\" \\\n  -m \"second paragraph about reboot\"",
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
    p = _run_guard(json.dumps({"tool_name": "Bash", "tool_input": {"command": "sudo tt-flash x"}}))
    assert p.returncode == 2
    assert "BLOCKED" in p.stderr and "tt-flash" in p.stderr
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


def test_post_hook_does_not_run_slow_tests(tmp_path):
    body = "import pytest\n\n@pytest.mark.slow\ndef test_slow():\n    assert False, 'slow test ran'\n"
    p = _post(_mini_project(tmp_path, body))
    assert p.returncode == 0, p.stderr


def test_post_hook_silent_when_pytest_missing(tmp_path):
    env = dict(os.environ, CLAUDE_PROJECT_DIR=str(_mini_project(tmp_path, "def test_ok():\n    pass\n")),
               TT_HOOK_PYTHON="/bin/false")
    p = subprocess.run(["bash", str(HOOKS / "posttool_pytest.sh")], env=env, text=True, capture_output=True,
                       timeout=60)
    assert p.returncode == 0 and p.stderr == ""
