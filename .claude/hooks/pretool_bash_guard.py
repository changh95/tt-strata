#!/usr/bin/env python3
"""PreToolUse guard for the Bash tool (tt-strata).

Reads the hook JSON on stdin. Exit 0 = allow. Exit 2 = block: the reason goes to stderr and is shown to Claude.

This is a command-line guard, not a sandbox. It cannot see inside scripts or binaries it does not parse.
The real isolation is tt/tools/chip (lease + BDF allowlist for tray 2) plus working discipline.
See docs/adr/ADR-012-device-isolation.md.

Blocked (always):
  tt-flash; tt-smi -r/--reset/-glx_reset*; ipmitool raw 0x30 0x8b, chassis/power control, mc reset;
  rmmod/modprobe -r/dkms remove of the tenstorrent driver; reboot/shutdown/poweroff/halt and systemctl equivalents;
  any assignment of TT_VISIBLE_DEVICES (only tt/tools/chip sets it).
Blocked outside tt/tools/chip:
  pytest -m <expression that selects device tests>;
  tt-smi in any form except -h/--help/-v/--version (additional rule, see ADR-012: it opens every chip it can see);
  python -c code that imports ttnn/tt_umd/pyluwen/tt_lib/tt_metal (additional rule, same reason).
"""
from __future__ import annotations

import json
import os
import re
import shlex
import sys

ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}

# wrapper -> (options that take a value, positional arguments before the real command)
WRAPPERS = {
    "sudo": ({"-u", "-g", "-C", "-D", "-h", "-p", "-r", "-t", "-U", "-T", "--user", "--group", "--chdir",
              "--host", "--prompt", "--role", "--type"}, 0),
    "env": ({"-u", "--unset", "-C", "--chdir", "-S"}, 0),
    "nohup": (set(), 0),
    "setsid": (set(), 0),
    "time": (set(), 0),
    "command": (set(), 0),
    "exec": (set(), 0),
    "stdbuf": ({"-i", "-o", "-e"}, 0),
    "nice": ({"-n", "--adjustment"}, 0),
    "ionice": ({"-c", "-n", "-p", "-P", "-u"}, 0),
    "timeout": ({"-s", "--signal", "-k", "--kill-after"}, 1),
    "taskset": ({"-c"}, 1),  # the mask is positional unless -c gives a CPU list (handled in unwrap)
    "numactl": ({"-C", "-N", "-m", "-i", "-p", "--physcpubind", "--cpunodebind", "--membind", "--interleave",
                 "--preferred"}, 0),
}

R_FLASH = "tt-flash is forbidden (it rewrites firmware on every chip it can see)."
R_SMI_RESET = "tt-smi reset (-r/--reset/-glx_reset*) is forbidden: resets are tray-wide or Galaxy-wide and would hit other agents' chips."
R_SMI_SCOPE = ("tt-smi opens every chip it can see (also other trays) and is only allowed through tt/tools/chip, "
               "e.g. `tt/tools/chip run -- tt-smi -s`. -h/--help/-v/--version are fine.")
R_IPMI_RAW = "ipmitool raw 0x30 0x8b is the Galaxy tray/BMC reset and is forbidden."
R_IPMI_POWER = "ipmitool chassis/power/mc-reset control is forbidden."
R_UNLOAD = "Unloading or removing the tenstorrent driver is forbidden."
R_POWER = "Rebooting, shutting down or powering off the host is forbidden."
R_TVD = ("Setting TT_VISIBLE_DEVICES by hand is forbidden. tt/tools/chip sets it (from the BDF allowlist of tray 2) "
         "when it starts the process.")
R_PYTEST_DEVICE = ("pytest -m <device> is only allowed through tt/tools/chip: "
                   "`tt/tools/chip run -- python -m pytest -m device ...`. Use -m \"not device\" for device-free tests.")
R_PY_DEVICE = ("Importing ttnn/tt_umd/pyluwen/tt_lib/tt_metal from the command line opens devices; "
               "run it through tt/tools/chip.")

HEREDOC = re.compile(r"(<<-?\s*(['\"]?)(\w+)\2)([^\n]*)\n(.*?)\n[ \t]*\3[ \t]*(?=\n|$)", re.S)
SUBST = [re.compile(r"\$\(([^()]*)\)"), re.compile(r"`([^`]*)`")]
FALLBACK = re.compile(
    r"\b(tt-flash|glx_reset\w*|rmmod\s+\S*tenstorrent|modprobe\s+-\w*r\w*\s+\S*tenstorrent|reboot|poweroff|"
    r"shutdown|tt-smi\s+(?:-\w*\s+)*(?:-r\b|--reset)|ipmitool\b.*\b0x30\b.*\b0x8b\b)", re.I)
TVD_ASSIGN_IN_CODE = re.compile(
    r"(environ\s*\[\s*['\"]TT_VISIBLE_DEVICES['\"]\s*\]\s*=[^=])|(putenv\(\s*['\"]TT_VISIBLE_DEVICES)|"
    r"(setdefault\(\s*['\"]TT_VISIBLE_DEVICES)|(['\"]TT_VISIBLE_DEVICES['\"]\s*:)")
DEVICE_IMPORT = re.compile(r"\b(ttnn|tt_umd|pyluwen|tt_lib|tt_metal)\b")


def split_commands(cmd: str) -> list[str]:
    """Split on ; & | ( ) { } backtick and newline outside quotes (so $(...) bodies become their own commands)."""
    segs: list[str] = []
    buf: list[str] = []
    q: str | None = None
    i, n = 0, len(cmd)
    while i < n:
        c = cmd[i]
        if q:
            buf.append(c)
            if c == "\\" and q == '"' and i + 1 < n:
                buf.append(cmd[i + 1])
                i += 2
                continue
            if c == q:
                q = None
            i += 1
            continue
        if c == "\\" and i + 1 < n:
            buf.append(c)
            buf.append(cmd[i + 1])
            i += 2
            continue
        if c in "'\"":
            q = c
            buf.append(c)
            i += 1
            continue
        if c in ";\n|&(){}`":
            segs.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(c)
        i += 1
    segs.append("".join(buf))
    return [s.strip() for s in segs if s.strip()]


def unwrap(argv: list[str]) -> tuple[list[str], list[str]]:
    """Strip leading VAR=value assignments and wrappers (sudo, env, timeout, taskset, ...)."""
    argv = list(argv)
    assigns: list[str] = []
    while True:
        while argv and ENV_ASSIGN.match(argv[0]):
            assigns.append(argv.pop(0))
        if not argv:
            break
        head = os.path.basename(argv[0])
        if head not in WRAPPERS:
            break
        optvals, npos = WRAPPERS[head]
        argv = argv[1:]
        seen_c = False
        while argv and argv[0].startswith("-") and argv[0] != "--":
            opt = argv.pop(0)
            if opt == "-c":
                seen_c = True
            if opt in optvals and argv:
                argv.pop(0)
        if argv and argv[0] == "--":
            argv.pop(0)
        if head in ("sudo", "env"):
            while argv and ENV_ASSIGN.match(argv[0]):
                assigns.append(argv.pop(0))
        if head == "taskset" and seen_c:
            npos = 0
        for _ in range(npos):
            if argv:
                argv.pop(0)
    return argv, assigns


def is_chip_launcher(argv: list[str]) -> bool:
    if not argv:
        return False
    first = argv[0]
    if first.endswith(("tools/chip", "tools/chip.py", "tools/chip.sh")):
        return True
    if os.path.basename(first).startswith("python"):
        rest = argv[1:]
        if len(rest) >= 2 and rest[0] == "-m" and rest[1] in ("tt.tools.chip", "tools.chip"):
            return True
        for a in rest:
            if not a.startswith("-"):
                return a.endswith(("tools/chip", "tools/chip.py"))
    return False


def _tt_smi(args: list[str], in_chip: bool) -> str | None:
    for a in args:
        if (a in ("-r", "--reset") or a.startswith("--reset=") or a.startswith("-glx_reset")
                or a.startswith("--glx_reset") or (a.startswith("-r") and not a.startswith("--"))):
            return R_SMI_RESET
    if in_chip:
        return None
    if args and all(a in ("-h", "--help", "-v", "--version") for a in args):
        return None
    return R_SMI_SCOPE


def _ipmitool(args: list[str]) -> str | None:
    low = [a.lower() for a in args]
    if "raw" in low:
        rest = low[low.index("raw") + 1:low.index("raw") + 3]
        if rest in (["0x30", "0x8b"], ["48", "139"]):
            return R_IPMI_RAW
    if any(a in ("chassis", "power") for a in low):
        return R_IPMI_POWER
    if any(a in ("mc", "bmc") for a in low) and any(a in ("reset", "cold", "warm") for a in low):
        return R_IPMI_POWER
    return None


def _pytest(rest: list[str], in_chip: bool) -> str | None:
    exprs: list[str] = []
    for i, a in enumerate(rest):
        if a == "-m" and i + 1 < len(rest):
            exprs.append(rest[i + 1])
        elif a.startswith("-m") and not a.startswith("--") and len(a) > 2:
            exprs.append(a[2:])
    for e in exprs:
        e2 = re.sub(r"\bnot\s+\(?\s*device\b\)?", "", e)
        if re.search(r"\bdevice\b", e2) and not in_chip:
            return R_PYTEST_DEVICE
    return None


def check_argv(argv: list[str], in_chip: bool, depth: int) -> str | None:
    if depth > 6:
        return None
    argv, assigns = unwrap(argv)
    if any(a.startswith("TT_VISIBLE_DEVICES=") for a in assigns):
        return R_TVD
    if not argv:
        return None
    head = os.path.basename(argv[0])
    args = argv[1:]
    if is_chip_launcher(argv):
        if "--" in args:
            return check_argv(args[args.index("--") + 1:], True, depth + 1)
        return None
    if head in SHELLS:
        for i, a in enumerate(args):
            if re.fullmatch(r"-[A-Za-z]*c[A-Za-z]*", a) and i + 1 < len(args):
                return check_command(args[i + 1], in_chip, depth + 1)
        return None  # `bash script.sh`: cannot look inside
    if head == "eval":
        return check_command(" ".join(args), in_chip, depth + 1)
    if head in ("export", "declare", "typeset", "readonly", "local"):
        return R_TVD if any(a.startswith("TT_VISIBLE_DEVICES=") for a in args) else None
    if head == "tt-flash":
        return R_FLASH
    if head == "tt-smi":
        return _tt_smi(args, in_chip)
    if head == "ipmitool":
        return _ipmitool(args)
    if head == "rmmod":
        return R_UNLOAD if any("tenstorrent" in a.lower() for a in args) else None
    if head == "modprobe":
        removing = "--remove" in args or any(a.startswith("-") and not a.startswith("--") and "r" in a[1:] for a in args)
        return R_UNLOAD if removing and any("tenstorrent" in a.lower() for a in args) else None
    if head == "dkms":
        if any(a in ("remove", "uninstall") for a in args) and any("tenstorrent" in a.lower() for a in args):
            return R_UNLOAD
        return None
    if head in ("reboot", "shutdown", "poweroff", "halt", "telinit"):
        return R_POWER
    if head == "init":
        return R_POWER if any(a in ("0", "6") for a in args) else None
    if head == "systemctl":
        if any(a in ("reboot", "poweroff", "halt", "kexec", "suspend", "hibernate", "hybrid-sleep") for a in args):
            return R_POWER
        return None
    if head in ("pytest", "py.test"):
        return _pytest(args, in_chip)
    if head.startswith("python"):
        if "-m" in args and args.index("-m") + 1 < len(args) and args[args.index("-m") + 1] == "pytest":
            return _pytest(args[args.index("-m") + 2:], in_chip)
        if "-c" in args and args.index("-c") + 1 < len(args):
            code = args[args.index("-c") + 1]
            if TVD_ASSIGN_IN_CODE.search(code):
                return R_TVD
            if not in_chip and DEVICE_IMPORT.search(code):
                return R_PY_DEVICE
    return None


def check_command(cmd: str, in_chip: bool = False, depth: int = 0) -> str | None:
    """Return the reason to block `cmd`, or None to allow it."""
    if depth > 6:
        return None
    # a backslash-newline is a line continuation: join the lines (a dangling backslash would break shlex)
    cmd = cmd.replace("\\\r\n", " ").replace("\\\n", " ")
    # heredoc bodies: only inspect them when the command feeds them to a shell or python
    for m in HEREDOC.finditer(cmd):
        line_start = cmd.rfind("\n", 0, m.start()) + 1
        prefix = cmd[line_start:m.start()]
        chip = in_chip or "tools/chip" in prefix
        if re.search(r"\b(bash|sh|zsh|dash)\b", prefix):
            r = check_command(m.group(5), chip, depth + 1)
            if r:
                return r
        elif re.search(r"\bpython[0-9.]*\b", prefix):
            if TVD_ASSIGN_IN_CODE.search(m.group(5)):
                return R_TVD
            if not chip and DEVICE_IMPORT.search(m.group(5)):
                return R_PY_DEVICE
    cmd = HEREDOC.sub(r"\1\4", cmd)
    for rx in SUBST:  # substitutions inside double quotes are not split off by split_commands
        for inner in rx.findall(cmd):
            r = check_command(inner, in_chip, depth + 1)
            if r:
                return r
    for seg in split_commands(cmd):
        try:
            argv = shlex.split(seg, posix=True)
        except ValueError:
            m = FALLBACK.search(seg)
            if m:
                return f"unparseable command that contains a forbidden pattern ({m.group(0)!r})."
            continue
        r = check_argv(argv, in_chip, depth)
        if r:
            return r
    return None


def main() -> int:
    try:
        data = json.load(sys.stdin)
    except Exception:
        return 0
    if data.get("tool_name") not in (None, "Bash"):
        return 0
    cmd = (data.get("tool_input") or {}).get("command") or ""
    reason = check_command(cmd)
    if reason:
        sys.stderr.write(
            f"BLOCKED by .claude/hooks/pretool_bash_guard.py: {reason}\n"
            "Device commands go through tt/tools/chip (lease, BDF allowlist for tray 2). "
            "If this looks wrong, ask the owner; do not work around the hook.\n")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
