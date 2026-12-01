#!/usr/bin/env python3
"""PreToolUse guard for the Bash tool (tt-strata).

Reads the hook JSON on stdin. Exit 0 = allow. Exit 2 = block: the reason goes to stderr and is shown to Claude.

This is a command-line guard, not a sandbox. It cannot see inside scripts or binaries it does not parse. On the single-tenant
hosts (T1 one p150, T2 QuietBox 2; ADR-017) every chip belongs to this project, so the Galaxy rules that kept us off other trays
(TT_VISIBLE_DEVICES, tt-smi and device tests only through a launcher) are gone. What stays blocked is what can damage the host or
the cards, or end the work of everyone on the machine:

  tt-flash; tt-smi -glx_reset* (Galaxy-wide reset); ipmitool raw 0x30 0x8b, chassis/power control, mc reset;
  rmmod/modprobe -r/dkms remove of the tenstorrent driver; reboot/shutdown/poweroff/halt, kexec and systemctl equivalents;
  setpci; writes to /sys/bus/pci (reset, remove, rescan) and /proc/sysrq-trigger.

Allowed since 2026-12-01 (owner): `tt-smi -r` / `--reset` of this host's chips after a hang (then write docs/incidents/<date>.md).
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

VALUE_OPTS = {
    "xargs": {"-n", "-I", "-L", "-P", "-d", "-a", "-E", "-s", "--max-args", "--replace", "--max-lines", "--max-procs",
              "--delimiter", "--arg-file", "--eof", "--max-chars"},
    "watch": {"-n", "--interval", "-q", "--equexit"},
}

R_FLASH = "tt-flash is forbidden (it rewrites firmware on every chip it can see)."
R_GLX_RESET = "tt-smi -glx_reset* is a Galaxy-wide reset and is forbidden. A plain `tt-smi -r` of this host's chips is allowed after a hang (ADR-017)."
R_IPMI_RAW = "ipmitool raw 0x30 0x8b is the Galaxy tray/BMC reset and is forbidden."
R_IPMI_POWER = "ipmitool chassis/power/mc-reset control is forbidden."
R_UNLOAD = "Unloading or removing the tenstorrent driver is forbidden."
R_POWER = "Rebooting, shutting down, powering off or kexec of the host is forbidden."
R_PCI = "Resetting, removing or rescanning PCI devices (setpci, /sys/bus/pci writes, sysrq) is forbidden: use `tt-smi -r` for the chips."

HEREDOC = re.compile(r"(<<-?\s*(['\"]?)(\w+)\2)([^\n]*)\n(.*?)\n[ \t]*\3[ \t]*(?=\n|$)", re.S)
SUBST = [re.compile(r"\$\(([^()]*)\)"), re.compile(r"`([^`]*)`")]
FALLBACK = re.compile(
    r"\b(tt-flash|glx_reset\w*|rmmod\s+\S*tenstorrent|modprobe\s+-\w*r\w*\s+\S*tenstorrent|reboot|poweroff|"
    r"shutdown|kexec|setpci|ipmitool\b.*\b0x30\b.*\b0x8b\b)", re.I)
# a write (redirection, tee or dd of=) to a PCI reset/remove/rescan file, a PCI driver's unbind, or sysrq-trigger; quoted text is removed first
SYS_PATH = (r"(/sys/bus/pci/(?:devices/[^/\s]+/|slots/[^/\s]+/)?(?:reset|remove|rescan|power)\b|/sys/bus/pci/drivers/[^/\s]+/(?:unbind|remove_id)\b"
            r"|/proc/sysrq-trigger)")
SYS_WRITE = re.compile(r"(>\s*|\btee\b[^;&|]*?|\bof=)" + SYS_PATH)
QUOTED = re.compile(r"'[^']*'|\"(?:[^\"\\]|\\.)*\"")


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


def unwrap(argv: list[str]) -> list[str]:
    """Strip leading VAR=value assignments and wrappers (sudo, env, timeout, taskset, ...)."""
    argv = list(argv)
    while True:
        while argv and ENV_ASSIGN.match(argv[0]):
            argv.pop(0)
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
                argv.pop(0)
        if head == "taskset" and seen_c:
            npos = 0
        for _ in range(npos):
            if argv:
                argv.pop(0)
    return argv


def _tt_smi(args: list[str]) -> str | None:
    if any(a.startswith(("-glx_reset", "--glx_reset")) for a in args):
        return R_GLX_RESET
    return None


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


def check_argv(argv: list[str], depth: int) -> str | None:
    if depth > 6:
        return None
    argv = unwrap(argv)
    if not argv:
        return None
    head = os.path.basename(argv[0])
    args = argv[1:]
    if head in SHELLS:
        for i, a in enumerate(args):
            if re.fullmatch(r"-[A-Za-z]*c[A-Za-z]*", a) and i + 1 < len(args):
                return check_command(args[i + 1], depth + 1)
        return None  # `bash script.sh`: cannot look inside
    if head == "eval":
        return check_command(" ".join(args), depth + 1)
    if head in ("xargs", "watch"):
        # the command is the first word after the options; skip the options that take a value (`watch -n 1 cmd`, `xargs -I {} cmd`)
        i = 0
        while i < len(args) and args[i].startswith("-"):
            i += 2 if args[i] in VALUE_OPTS[head] else 1
        return check_argv(args[i:], depth + 1) if i < len(args) else None
    if head == "find":
        for i, a in enumerate(args):                  # `find ... -exec cmd {} ;` and the -execdir/-ok forms
            if a in ("-exec", "-execdir", "-ok", "-okdir"):
                end = next((j for j in range(i + 1, len(args)) if args[j] in (";", "+")), len(args))
                r = check_argv(args[i + 1:end], depth + 1)
                if r:
                    return r
        return None
    if head == "tt-flash":
        return R_FLASH
    if head == "tt-smi":
        return _tt_smi(args)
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
    if head in ("reboot", "shutdown", "poweroff", "halt", "telinit", "kexec"):
        return R_POWER
    if head == "init":
        return R_POWER if any(a in ("0", "6") for a in args) else None
    if head == "systemctl":
        if any(a in ("reboot", "poweroff", "halt", "kexec", "suspend", "hibernate", "hybrid-sleep") for a in args):
            return R_POWER
        return None
    if head == "setpci":
        return R_PCI
    return None


def check_command(cmd: str, depth: int = 0) -> str | None:
    """Return the reason to block `cmd`, or None to allow it."""
    if depth > 6:
        return None
    # a backslash-newline is a line continuation: join the lines (a dangling backslash would break shlex)
    cmd = cmd.replace("\\\r\n", " ").replace("\\\n", " ")
    # heredoc bodies: only inspect them when the command feeds them to a shell
    for m in HEREDOC.finditer(cmd):
        line_start = cmd.rfind("\n", 0, m.start()) + 1
        prefix = cmd[line_start:m.start()]
        if re.search(r"\b(bash|sh|zsh|dash)\b", prefix):
            r = check_command(m.group(5), depth + 1)
            if r:
                return r
    cmd = HEREDOC.sub(r"\1\4", cmd)
    for rx in SUBST:  # substitutions inside double quotes are not split off by split_commands
        for inner in rx.findall(cmd):
            r = check_command(inner, depth + 1)
            if r:
                return r
    for seg in split_commands(cmd):
        if SYS_WRITE.search(QUOTED.sub("", seg)):
            return R_PCI
        try:
            argv = shlex.split(seg, posix=True)
        except ValueError:
            m = FALLBACK.search(seg)
            if m:
                return f"unparseable command that contains a forbidden pattern ({m.group(0)!r})."
            continue
        r = check_argv(argv, depth)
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
            "If this looks wrong, ask the owner; do not work around the hook.\n")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
