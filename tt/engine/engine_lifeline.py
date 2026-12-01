"""The engine's own life line to the server: graceful first, forced after a deadline.

Strata's server starts the engine with `PR_SET_PDEATHSIG = SIGKILL` (serve/lifeline.py): when the server dies by `kill -9` or a crash, the kernel kills the engine
on the spot. For an engine that holds four chips with the fabric enabled that is the worst way to end: the mesh is never closed. The server cannot be changed;
the engine is ours, so it replaces the signal with SIGTERM (the path that cancels the request, closes the mesh and exits) and keeps the server's guarantee
that the engine never outlives it with a deadline: if the graceful end has not finished `grace_s` seconds after the first sign, the process kills itself.

Three parts, none of them needs the main thread (it may sit inside a device call, where a Python signal handler cannot run):
- `parent_death_signal`: the kernel sends SIGTERM when the server's thread that started us ends;
- `watch_parent`: a thread that sees the parent pid change (the server is gone, whatever the kernel did), starts the deadline and sends SIGTERM to this process;
- `Deadline`: SIGKILL to this process after `grace_s`, unless `cancel()` ran first.
"""
from __future__ import annotations

import ctypes
import os
import signal
import sys
import threading
from typing import Callable

PR_SET_PDEATHSIG = 1
PR_GET_PDEATHSIG = 2
DEFAULT_GRACE_S = 120.0                    # a mesh close takes about a second, a decode step 25 ms, a prefill chunk 0.2 s: two minutes is a hang


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = (ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong)
    return libc


def parent_death_signal(sig: int = signal.SIGTERM) -> bool:
    """Make the kernel send `sig` to this process when its parent (thread) ends. Returns whether it was set (Linux only)."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        return _libc().prctl(PR_SET_PDEATHSIG, int(sig), 0, 0, 0) == 0
    except (OSError, AttributeError):
        return False


def get_parent_death_signal() -> int | None:
    if not sys.platform.startswith("linux"):
        return None
    try:
        out = ctypes.c_int(0)
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong)
        return int(out.value) if libc.prctl(PR_GET_PDEATHSIG, ctypes.addressof(out), 0, 0, 0) == 0 else None
    except (OSError, AttributeError):
        return None


class Deadline:
    """Kills this process (SIGKILL) `grace_s` after `start()`, unless `cancel()` was called first. `start` is idempotent. `kill` is replaceable for tests."""

    def __init__(self, grace_s: float = DEFAULT_GRACE_S, log: Callable[[str], None] | None = None, kill: Callable[[int, int], None] = os.kill):
        self.grace_s, self._log, self._kill = float(grace_s), log or (lambda m: None), kill
        self._cancelled = threading.Event()
        self._started = threading.RLock()                     # re-entrant: a second signal handler can run on the main thread inside start()
        self._thread: threading.Thread | None = None
        self.why: str | None = None

    def start(self, why: str) -> None:
        with self._started:
            if self._thread is not None or self._cancelled.is_set():
                return
            self.why = why
            self._thread = threading.Thread(target=self._run, name="engine-deadline", daemon=True)
            self._thread.start()
        self._log(f"{why}: the engine has {self.grace_s:.0f} s to close the mesh and exit")

    def _run(self) -> None:
        if self._cancelled.wait(self.grace_s):
            return
        self._log(f"{self.why}: not finished after {self.grace_s:.0f} s, killing this process (the server's guarantee: the engine never outlives it)")
        self._kill(os.getpid(), signal.SIGKILL)

    def cancel(self) -> None:
        self._cancelled.set()


def watch_parent(deadline: Deadline, log: Callable[[str], None], interval_s: float = 0.5, send_sigterm: bool = True,
                 getppid: Callable[[], int] = os.getppid, kill: Callable[[int, int], None] = os.kill) -> threading.Thread:
    """A thread that notices that the process which started us is gone (our parent pid changes when it dies), starts the deadline and asks this process to end."""
    parent = getppid()
    stop = threading.Event()

    def run() -> None:
        while not stop.wait(interval_s):
            if getppid() != parent:
                log(f"the server (pid {parent}) is gone")
                deadline.start("server gone")
                if send_sigterm:
                    kill(os.getpid(), signal.SIGTERM)
                return

    t = threading.Thread(target=run, name="engine-parent-watch", daemon=True)
    t.stop = stop.set                                                     # type: ignore[attr-defined]
    t.start()
    return t
