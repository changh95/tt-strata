#!/usr/bin/env python3
"""chiplib: lease, sandbox and launch device processes on tray 2 (ADR-012, ADR-014). Use it through tt/tools/chip.

Standard library plus PyYAML. This module never opens a /dev/tenstorrent node itself. For the child process it bind-mounts
only the leased nodes into a private user+mount namespace (the other nodes do not exist there) and starts the command.

    chip list
    chip plan --chips 0000:46:00.0 -- python3 probe.py          (validates and prints the plan, touches nothing)
    chip run  --x8 --timeout 300 -- python3 probe.py
    chip run  --none -- python3 -m pytest tests/      (no chip at all: an empty /dev/tenstorrent inside)
    chip exec --chips A,B,C,D -- python3 engine.py     (lease, pin, sandbox, then REPLACE this process: no fork, no timeout; for a process
                                                        that another program starts and stops, such as the Strata engine, ADR-015)
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import fcntl
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import yaml

VERSION = 1
ROOT = Path(__file__).resolve().parents[2]
GUARD = ROOT / ".claude" / "hooks" / "pretool_bash_guard.py"
BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")


class ChipError(Exception):
    pass


class LeaseBusy(ChipError):
    pass


# ------------------------------------------------------------------------------------------------ configuration
def config_dir(override: str | None = None) -> Path:
    return Path(override or os.environ.get("TT_STRATA_CONFIG_DIR") or ROOT / "tt" / "config")


def load_config(override: str | None = None):
    d = config_dir(override)
    host = yaml.safe_load((d / "host.yaml").read_text())
    chips = yaml.safe_load((d / "chips.yaml").read_text())
    return host, chips


def _path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


# ------------------------------------------------------------------------------------------------ chip selection
def normalize_bdf(text: str) -> str:
    t = text.strip().lower()
    if not BDF_RE.match(t):
        raise ChipError(f"{text!r} is not a full PCI address like 0000:46:00.0 (chips are never selected by integer)")
    return t


def allowlist(chips_cfg) -> dict:
    return {normalize_bdf(c["bdf"]): c for c in chips_cfg["chips"]}


def resolve_chips(chips_cfg, chips=None, devs=None, x8=False, all_chips=False) -> list[str]:
    table = allowlist(chips_cfg)
    picked: list[str] = []
    for text in chips or []:
        picked += [normalize_bdf(x) for x in text.split(",") if x.strip()]
    by_dev = {int(c["dev"]): b for b, c in table.items()}
    for d in devs or []:
        if d not in by_dev:
            raise ChipError(f"/dev/tenstorrent/{d} is not in the tray-2 allowlist (allowed: {sorted(by_dev)})")
        picked.append(by_dev[d])
    if x8:
        picked += [b for b, c in table.items() if c.get("x8")]
    if all_chips:
        picked += list(table)
    picked = sorted(set(picked))
    if not picked:
        raise ChipError("no chips selected (use --chips, --dev, --x8 or --all)")
    outside = [b for b in picked if b not in table]
    if outside:
        raise ChipError(f"not in the tray-2 allowlist: {', '.join(outside)}")
    return picked


def check_connected(bdfs: list[str], chips_cfg, assume_connected: bool = False) -> None:
    if len(bdfs) == 1 or assume_connected:
        return
    edges = chips_cfg.get("ethernet") or []
    if not edges:
        raise ChipError("the Ethernet topology of tray 2 is not known yet (Stage B probe); "
                        "a multi-chip lease needs --assume-connected until then")
    adj = {b: set() for b in bdfs}
    for a, b, *_ in edges:
        a, b = normalize_bdf(a), normalize_bdf(b)
        if a in adj and b in adj:
            adj[a].add(b)
            adj[b].add(a)
    seen, todo = set(), [bdfs[0]]
    while todo:
        cur = todo.pop()
        if cur not in seen:
            seen.add(cur)
            todo += adj[cur] - seen
    if seen != set(bdfs):
        raise ChipError(f"these chips are not one connected group: {sorted(set(bdfs) - seen)} unreachable from {bdfs[0]}")


# ------------------------------------------------------------------------------------------------ leases and CPU slots
class Held:
    """Lock files held for the life of a run. The child inherits the fds, so a lock outlives a killed launcher."""

    def __init__(self):
        self.fds: list[int] = []
        self.meta_paths: list[Path] = []
        self.lease_id: str | None = None

    def add(self, fd: int, meta_path: Path):
        self.fds.append(fd)
        self.meta_paths.append(meta_path)

    def release(self):
        for p in self.meta_paths:
            try:
                if self.lease_id is None or json.loads(p.read_text()).get("lease_id") == self.lease_id:
                    p.unlink()
            except (OSError, ValueError):
                pass
        for fd in self.fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds, self.meta_paths = [], []


def _try_lock(path: Path):
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    os.set_inheritable(fd, True)
    return fd


def _holder(meta_path: Path) -> str:
    try:
        m = json.loads(meta_path.read_text())
        return f"lease {m.get('lease_id')} (pid {m.get('pid')}, since {m.get('started')}): {m.get('cmd')}"
    except (OSError, ValueError):
        return "another process"


def acquire(names: list[str], lock_dir: Path, meta: dict, prefix: str = "") -> Held:
    """Lock every name (sorted, so two launchers cannot deadlock). All or nothing."""
    lock_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    held = Held()
    held.lease_id = meta.get("lease_id")
    for name in sorted(names):
        fd = _try_lock(lock_dir / f"{prefix}{name}.lock")
        meta_path = lock_dir / f"{prefix}{name}.json"
        if fd is None:
            who = _holder(meta_path)
            held.release()
            raise LeaseBusy(f"{name} is busy: {who}")
        held.add(fd, meta_path)
        meta_path.write_text(json.dumps(meta))
    return held


def cpu_list(host, cores: list[int]) -> list[int]:
    smt = host["cpu_pool"].get("smt_offset")
    out = list(cores)
    if smt:
        out += [c + smt for c in cores]
    return sorted(out)


def allocate_cores(n: int, host, lock_dir: Path, meta: dict) -> tuple[list[int], Held]:
    pool = list(host["cpu_pool"]["cores"])
    if n < 1 or n > len(pool):
        raise ChipError(f"--cores must be between 1 and {len(pool)}")
    lock_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    held, got = Held(), []
    held.lease_id = meta.get("lease_id")
    for core in pool:
        if len(got) == n:
            break
        fd = _try_lock(lock_dir / f"cpu.{core}.lock")
        if fd is None:
            continue
        meta_path = lock_dir / f"cpu.{core}.json"
        held.add(fd, meta_path)
        meta_path.write_text(json.dumps(meta))
        got.append(core)
    if len(got) < n:
        held.release()
        raise LeaseBusy(f"only {len(got)} of {n} cores are free in the CPU pool")
    return got, held


# ------------------------------------------------------------------------------------------------ environment and safety
def build_env(base: dict, bdfs: list[str], lease_id: str) -> dict:
    env = dict(base)
    env["TT_VISIBLE_DEVICES"] = ",".join(bdfs)       # full BDFs: tokens match by substring, so never short forms
    if bdfs:
        env["TT_CHIP_LEASE_ID"] = lease_id           # device tests run only when this is set (tt/tests/conftest.py)
        env["TT_CHIP_BDFS"] = ",".join(bdfs)
    else:                                            # --none: no chip, so no lease id: device tests keep skipping
        env.pop("TT_CHIP_LEASE_ID", None)
        env.pop("TT_CHIP_BDFS", None)
    return env


def guard_reason(argv: list[str]) -> str | None:
    """The command guard of .claude/hooks, applied inside the launcher too (destructive commands stay forbidden)."""
    if not GUARD.exists():
        raise ChipError(f"command guard missing: {GUARD}")
    spec = importlib.util.spec_from_file_location("pretool_bash_guard", GUARD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check_argv(list(argv), True, 0)


# ------------------------------------------------------------------------------------------------ the namespace sandbox
MS_RDONLY, MS_NOSUID, MS_NOEXEC, MS_REMOUNT, MS_BIND, MS_REC, MS_PRIVATE = 1, 2, 8, 32, 4096, 16384, 1 << 18
CLONE_NEWNS, CLONE_NEWUSER = 0x00020000, 0x10000000


def _libc():
    lib = ctypes.CDLL(None, use_errno=True)
    lib.mount.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_ulong, ctypes.c_void_p]
    lib.unshare.argtypes = [ctypes.c_int]
    return lib


def _mount(lib, src, tgt, fstype, flags, data=None):
    rc = lib.mount(src.encode() if src else None, tgt.encode(), fstype.encode() if fstype else None, flags, data)
    if rc != 0:
        e = ctypes.get_errno()
        raise OSError(e, f"mount {src} -> {tgt}: {os.strerror(e)}")


def sandbox_exec(dev_dir: str, nodes: list[str], argv: list[str]) -> None:
    """Replace this process by argv, inside a private user+mount namespace where dev_dir holds only `nodes`.

    nodes: "N" (the node N of dev_dir) or "N=/abs/source" (stand-in for tests). The directory fd must be opened AFTER
    unshare: the kernel refuses a bind-mount source that belongs to another mount namespace (EINVAL).
    """
    lib = _libc()
    uid, gid = os.getuid(), os.getgid()
    if lib.unshare(CLONE_NEWUSER | CLONE_NEWNS) != 0:
        e = ctypes.get_errno()
        raise OSError(e, f"unshare(user+mount namespace) failed: {os.strerror(e)}")
    Path("/proc/self/setgroups").write_text("deny")
    Path("/proc/self/uid_map").write_text(f"{uid} {uid} 1")
    Path("/proc/self/gid_map").write_text(f"{gid} {gid} 1")
    _mount(lib, None, "/", None, MS_REC | MS_PRIVATE)
    fd = os.open(dev_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    _mount(lib, "tmpfs", dev_dir, "tmpfs", MS_NOSUID | MS_NOEXEC, b"mode=0755,size=64k")
    for spec in nodes:
        name, _, source = spec.partition("=")
        target = os.path.join(dev_dir, name)
        os.close(os.open(target, os.O_CREAT | os.O_WRONLY, 0o600))
        _mount(lib, source or f"/proc/self/fd/{fd}/{name}", target, None, MS_BIND)
    _mount(lib, None, dev_dir, None, MS_REMOUNT | MS_RDONLY | MS_NOSUID | MS_NOEXEC)
    os.close(fd)
    os.execvp(argv[0], argv)


def _sandbox_main(args: list[str]) -> int:
    if "--" not in args:
        print("chip _sandbox-exec: missing --", file=sys.stderr)
        return 2
    i = args.index("--")
    p = argparse.ArgumentParser(prog="chip _sandbox-exec")
    p.add_argument("--dev-dir", required=True)
    p.add_argument("--node", action="append", default=[])
    ns = p.parse_args(args[:i])
    cmd = args[i + 1:]
    if not cmd:
        print("chip _sandbox-exec: empty command", file=sys.stderr)
        return 2
    try:
        sandbox_exec(ns.dev_dir, ns.node, cmd)
    except OSError as e:
        print(f"chip: sandbox failed, nothing was started: {e}", file=sys.stderr)
        return 3
    return 0


# ------------------------------------------------------------------------------------------------ plan and run
def make_plan(argv, *, chips=None, devs=None, x8=False, all_chips=False, none=False, cores=None, timeout=None,
              sandbox=True, assume_connected=False, cfg_dir=None) -> dict:
    host, chips_cfg = load_config(cfg_dir)
    if not argv:
        raise ChipError("no command given (put it after --)")
    if none:
        if chips or devs or x8 or all_chips:
            raise ChipError("--none cannot be combined with a chip selection")
        if not sandbox:
            raise ChipError("--none needs the sandbox: the empty /dev/tenstorrent is what keeps the command off every chip")
        bdfs = []
    else:
        bdfs = resolve_chips(chips_cfg, chips, devs, x8, all_chips)
        check_connected(bdfs, chips_cfg, assume_connected)
    why = guard_reason(argv)
    if why:
        raise ChipError(f"refused by the command guard: {why}")
    table = allowlist(chips_cfg)
    cores = host.get("default_cores", 4) if cores is None else cores
    timeout = host.get("default_timeout_s", 600) if timeout is None else timeout
    if not 0 < timeout <= host.get("max_timeout_s", 86400):
        raise ChipError(f"--timeout must be between 1 and {host.get('max_timeout_s', 86400)} seconds")
    return {
        "bdfs": bdfs,
        "mode": "none" if not bdfs else ("single" if len(bdfs) == 1 else ("all" if len(bdfs) == len(table) else "group")),
        "nodes": [str(table[b]["dev"]) for b in bdfs],
        "dev_dir": host.get("dev_dir", "/dev/tenstorrent"),
        "lock_dir": str(_path(host.get("lock_dir", "/var/tmp/tt-strata/locks"))),
        "runs_jsonl": str(_path(host.get("runs_jsonl", "tt/bench/runs.jsonl"))),
        "cores": cores,
        "timeout_s": timeout,
        "sandbox": bool(sandbox),
        "assume_connected": bool(assume_connected),
        "command": list(argv),
    }


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def append_run(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (json.dumps(record, sort_keys=True) + "\n").encode())
    finally:
        os.close(fd)


def run(plan: dict, cfg_dir=None, note: str = "") -> int:
    host, _ = load_config(cfg_dir)
    lease_id = uuid.uuid4().hex[:12]
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    meta = {"lease_id": lease_id, "pid": os.getpid(), "started": started, "cmd": " ".join(plan["command"])[:200]}
    lock_dir = Path(plan["lock_dir"])
    held_chips = acquire(plan["bdfs"], lock_dir, meta)
    try:
        cores, held_cpu = allocate_cores(plan["cores"], host, lock_dir, meta)
    except ChipError:
        held_chips.release()
        raise
    cpus = cpu_list(host, cores)
    env = build_env(os.environ, plan["bdfs"], lease_id)
    argv = list(plan["command"])
    if plan["sandbox"]:
        argv = [sys.executable, "-I", str(Path(__file__).resolve()), "_sandbox-exec", "--dev-dir", plan["dev_dir"]]
        for n in plan["nodes"]:
            argv += ["--node", n]
        argv += ["--", *plan["command"]]
    else:
        print("chip: warning: running WITHOUT the namespace sandbox", file=sys.stderr)
    pass_fds = held_chips.fds + held_cpu.fds
    t0 = time.monotonic()
    killed, rc = False, None
    try:
        proc = subprocess.Popen(argv, env=env, start_new_session=True, pass_fds=pass_fds,
                                preexec_fn=lambda: os.sched_setaffinity(0, cpus))
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda s, f: os.killpg(proc.pid, s))
        try:
            rc = proc.wait(timeout=plan["timeout_s"])
        except subprocess.TimeoutExpired:
            killed = True
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            rc = 124
    finally:
        record = {
            "chip_tool_version": VERSION, "ts_start": started, "wall_s": round(time.monotonic() - t0, 3),
            "lease_id": lease_id, "bdfs": plan["bdfs"], "mode": plan["mode"], "cmd": plan["command"],
            "cwd": os.getcwd(), "git_sha": _git_sha(), "cpus": cpus, "timeout_s": plan["timeout_s"], "rc": rc,
            "killed": killed, "sandbox": plan["sandbox"], "note": note,
        }
        append_run(Path(plan["runs_jsonl"]), record)
        held_cpu.release()
        held_chips.release()
    return rc if rc is not None else 1


def exec_run(plan: dict, cfg_dir=None, note: str = "") -> int:
    """Lease, pin to the CPU pool, write a start line, then replace THIS process by the (sandboxed) command.

    There is no fork, no timeout and no waiting launcher: the command keeps our pid, so a program that starts it and later
    signals that pid (the Strata server's lifeline signals only the pid it spawned) reaches the real process. The lock fds are
    inheritable and stay open in the command, so the lease ends when the command ends, even on SIGKILL. The end line of
    runs.jsonl is written by the command itself through `record_end` (it finds the lease in the environment).
    Returns only when something failed before the exec; the exit code is then 3 (sandbox) or 127 (command not found).
    """
    host, _ = load_config(cfg_dir)
    lease_id = uuid.uuid4().hex[:12]
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    meta = {"lease_id": lease_id, "pid": os.getpid(), "started": started, "cmd": " ".join(plan["command"])[:200]}
    held_chips = acquire(plan["bdfs"], Path(plan["lock_dir"]), meta)
    try:
        cores, held_cpu = allocate_cores(plan["cores"], host, Path(plan["lock_dir"]), meta)
    except ChipError:
        held_chips.release()
        raise
    cpus = cpu_list(host, cores)
    env = build_env(os.environ, plan["bdfs"], lease_id)
    env["TT_CHIP_RUNS_JSONL"] = plan["runs_jsonl"]
    env["TT_CHIP_T0"] = repr(time.time())
    record = {
        "chip_tool_version": VERSION, "event": "start", "exec": True, "ts_start": started, "lease_id": lease_id,
        "bdfs": plan["bdfs"], "mode": plan["mode"], "cmd": plan["command"], "cwd": os.getcwd(), "git_sha": _git_sha(),
        "cpus": cpus, "pid": os.getpid(), "sandbox": plan["sandbox"], "note": note,
    }
    append_run(Path(plan["runs_jsonl"]), record)
    rc = 3
    try:
        os.sched_setaffinity(0, cpus)
        os.environ.clear()
        os.environ.update(env)
        if plan["sandbox"]:
            sandbox_exec(plan["dev_dir"], plan["nodes"], list(plan["command"]))
        print("chip: warning: running WITHOUT the namespace sandbox", file=sys.stderr)
        os.execvp(plan["command"][0], list(plan["command"]))
    except FileNotFoundError as e:
        print(f"chip: command not found: {e}", file=sys.stderr)
        rc = 127
    except OSError as e:
        print(f"chip: sandbox failed, nothing was started: {e}", file=sys.stderr)
    # only reached when the exec did not happen
    append_run(Path(plan["runs_jsonl"]), {"chip_tool_version": VERSION, "event": "end", "exec": True, "lease_id": lease_id,
                                          "rc": rc, "wall_s": 0.0, "note": "exec failed before the command started"})
    held_cpu.release()
    held_chips.release()
    return rc


def record_end(rc: int | None = None, extra: dict | None = None) -> bool:
    """Called by a command that was started with `chip exec`, once, at its end: writes the end line of its run.

    Finds the lease through the environment (TT_CHIP_LEASE_ID, TT_CHIP_RUNS_JSONL, TT_CHIP_T0). Returns False when the
    process was not started by `chip exec` (nothing is written)."""
    path, lease, t0 = os.environ.get("TT_CHIP_RUNS_JSONL"), os.environ.get("TT_CHIP_LEASE_ID"), os.environ.get("TT_CHIP_T0")
    if not (path and t0):
        return False
    try:
        wall = round(time.time() - float(t0), 3)
    except ValueError:
        return False
    rec = {"chip_tool_version": VERSION, "event": "end", "exec": True, "lease_id": lease, "rc": rc, "wall_s": wall}
    rec.update(extra or {})
    append_run(Path(path), rec)
    return True


def list_chips(cfg_dir=None) -> str:
    host, chips_cfg = load_config(cfg_dir)
    lock_dir = _path(host.get("lock_dir", "/var/tmp/tt-strata/locks"))
    lines = [f"{'dev':>3}  {'bdf':<13} {'link':<8} state"]
    for b, c in allowlist(chips_cfg).items():
        state = "free"
        lock = lock_dir / f"{b}.lock"
        if lock.exists():
            fd = _try_lock(lock)
            if fd is None:
                state = "BUSY: " + _holder(lock_dir / f"{b}.json")
            else:
                os.close(fd)
        lines.append(f"{c['dev']:>3}  {b:<13} {c.get('link', ''):<8} {state}" + ("  (x8)" if c.get("x8") else ""))
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ command line
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "_sandbox-exec":
        return _sandbox_main(argv[1:])
    cmd = []
    if "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(prog="chip", description="Lease and launch device processes on tray 2 (ADR-012, ADR-014).")
    p.add_argument("--config-dir", help="directory with host.yaml and chips.yaml (tests)")
    sub = p.add_subparsers(dest="sub", required=True)
    sub.add_parser("list", help="show the allowlisted chips and who holds them")
    for name, helptext in (("plan", "validate and print the plan; lease nothing, start nothing"),
                           ("run", "lease, sandbox, pin, time out, log; then run the command after --"),
                           ("exec", "lease, sandbox, pin, log a start line; then REPLACE this process by the command (no fork, no timeout)")):
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("--chips", action="append", help="comma-separated full PCI addresses (0000:46:00.0)")
        sp.add_argument("--dev", action="append", type=int, help="/dev/tenstorrent/N of an allowlisted chip (8..15)")
        sp.add_argument("--x8", action="store_true", help="the tray's x8 chip")
        sp.add_argument("--all", action="store_true", dest="all_chips", help="all eight chips of tray 2")
        sp.add_argument("--none", action="store_true", help="no chip: /dev/tenstorrent is empty inside (device-free tests that import ttnn)")
        sp.add_argument("--cores", type=int, help="physical cores from the CPU pool (default: host.yaml)")
        if name != "exec":
            sp.add_argument("--timeout", type=int, help="seconds before the process group is killed (default: host.yaml)")
        sp.add_argument("--no-sandbox", action="store_true", help="skip the namespace sandbox (needs the owner's OK)")
        sp.add_argument("--assume-connected", action="store_true", help="multi-chip lease before the topology is known")
        sp.add_argument("--note", default="", help="free text stored in runs.jsonl")
    ns = p.parse_args(argv)
    try:
        if ns.sub == "list":
            print(list_chips(ns.config_dir))
            return 0
        plan = make_plan(cmd, chips=ns.chips, devs=ns.dev, x8=ns.x8, all_chips=ns.all_chips, none=ns.none, cores=ns.cores,
                         timeout=getattr(ns, "timeout", None), sandbox=not ns.no_sandbox,
                         assume_connected=ns.assume_connected, cfg_dir=ns.config_dir)
        if ns.sub == "plan":
            print(json.dumps(plan, indent=2))
            return 0
        if ns.sub == "exec":
            return exec_run(plan, ns.config_dir, ns.note)
        return run(plan, ns.config_dir, ns.note)
    except ChipError as e:
        print(f"chip: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
