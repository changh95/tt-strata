"""Strata server <-> engine line protocol, engine side (docs/tt/protocol.md, pinned `dbb2d168`). Standard library only: no ttnn, no device.

What this module guarantees (each point is a rule of docs/tt/protocol.md, section numbers in brackets):
- stdout carries protocol lines only, one flushed line per event (claim_stdout, LineWriter) [4];
- one terminator per GEN: exactly one DONE or one ERR [4];
- STOP is read on its own thread and applies to the request that was current when it arrived, never to the next one (Inbox) [3];
- QUIT, EOF and SIGTERM end the engine after the current request was cancelled and the backend freed the device [1];
- during a long prompt a PP line goes out at least every HEARTBEAT_S while the backend is alive, so the server's stall watchdog and
  silence limit do not kill a healthy prefill; if the backend stops polling for ALIVE_S the heartbeat stops too and the server may
  kill us: a hung device must not be hidden [5];
- an exception that is not a ValueError leaves the device in an unknown state: `ERR fatal GPU error ...`, backend.close(), exit code 3 [4].
"""
from __future__ import annotations

import os
import queue
import signal
import sys
import threading
import time
import traceback
from typing import Callable, TextIO

from engine_backend import Backend, GenRequest, GenResult, Sampling

ENGINE_VERSION = "0.1.59"          # the protocol generation we speak (ADR-002); the build id goes to stderr and `INFO build=`
HEARTBEAT_S = float(os.environ.get("TT_ENGINE_HEARTBEAT_S", "20"))
ALIVE_S = float(os.environ.get("TT_ENGINE_ALIVE_S", "120"))
_HB_POLL_S = 0.05 if HEARTBEAT_S < 2 else 1.0

# keys the server may send that this engine does not use (docs/tt/protocol.md section 3): ignored without a note
IGNORED_KEYS = {"pcie_frac", "spec_min_p", "pipe", "aux_cpus", "img_keys", "marks", "tail", "shared", "ckpt", "pin", "cvec", "prefill",
                "rid", "pen_from", "seed_mode"}
SAMPLING_KEYS = {"temperature", "top_p", "min_p", "top_k", "penalty_repeat", "penalty_freq", "penalty_present", "penalty_last_n", "seed"}
TOP_K_MAX = 32                     # the demo's device sampler (ttnn/sampling.py:37)


class ProtocolError(ValueError):
    """A request this engine cannot take. The text goes to the server as `ERR <text>`; the engine stays up."""


# ------------------------------------------------------------------------------------------------ stdout
def claim_stdout() -> TextIO:
    """Return a private, line-buffered handle on the real stdout and point fd 1 at stderr.

    Call it BEFORE importing ttnn or anything that prints: the demo and tt-metal write JSON and log lines to stdout, and one stray line
    that starts with `T `, `PP `, `DONE` or `ERR` would confuse the server (docs/tt/protocol.md section 7)."""
    proto = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8", errors="replace", newline="\n")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return proto


class LineWriter:
    def __init__(self, f: TextIO):
        self._f, self._lock = f, threading.Lock()
        self.last_write = time.monotonic()

    def send(self, line: str) -> None:
        if "\n" in line or "\r" in line:
            line = line.replace("\r", " ").replace("\n", " ")
        with self._lock:
            self._f.write(line + "\n")
            self._f.flush()                      # BrokenPipeError here means the server is gone: the caller exits
            self.last_write = time.monotonic()


# ------------------------------------------------------------------------------------------------ parsing
def _num(kind, key: str, text: str):
    try:
        return kind(text)
    except ValueError:
        raise ProtocolError(f"bad value for {key}: {text[:40]!r}") from None


def parse_gen(line: str, vocab: int) -> tuple[GenRequest, list[str]]:
    """`GEN <max_new>[ k=v...][ rid=N] <id,id,...>` (docs/tt/protocol.md section 3). Returns the request and notes for stderr."""
    parts = line.split()
    if not parts or parts[0] not in ("GEN", "GENI"):
        raise ProtocolError("not a GEN line")
    if parts[0] == "GENI":
        raise ProtocolError("image requests (GENI) are not supported: this engine is text only")
    if len(parts) < 3:
        raise ProtocolError("GEN needs max_new and token ids")
    max_new = _num(int, "max_new", parts[1])
    if max_new < 0:
        raise ProtocolError("max_new must not be negative")
    keys: dict[str, str] = {}
    ids_text = None
    for tok in parts[2:]:
        k, eq, v = tok.partition("=")
        if eq:
            keys[k] = v
        elif ids_text is None:
            ids_text = tok
    if ids_text is None:
        raise ProtocolError("GEN without token ids")
    try:
        ids = [int(x) for x in ids_text.split(",") if x != ""]
    except ValueError:
        raise ProtocolError("token ids must be comma-separated integers") from None
    if not ids:
        raise ProtocolError("GEN needs at least one token id")
    bad = next((i for i in ids if i < 0 or i >= vocab), None)
    if bad is not None:
        raise ProtocolError(f"token id {bad} is outside the vocabulary (0..{vocab - 1})")
    sampling, notes = parse_sampling(keys)
    return GenRequest(max_new=max_new, ids=ids, sampling=sampling, keys=keys), notes


def parse_sampling(keys: dict[str, str]) -> tuple[Sampling | None, list[str]]:
    notes: list[str] = []
    if "logprobs" in keys and _num(int, "logprobs", keys["logprobs"]) > 0:
        raise ProtocolError("logprobs are not supported by this engine")           # a missing LP line would stall the server 0.5 s per token
    if "logit_bias" in keys:
        raise ProtocolError("logit_bias is not supported by this engine")
    for k in keys:
        if k not in SAMPLING_KEYS and k not in IGNORED_KEYS and k not in ("logprobs", "allowed"):
            notes.append(f"ignored unknown GEN key {k}")
    temperature = _num(float, "temperature", keys["temperature"]) if "temperature" in keys else 0.0
    top_p = _num(float, "top_p", keys["top_p"]) if "top_p" in keys else 1.0
    min_p = _num(float, "min_p", keys["min_p"]) if "min_p" in keys else 0.0
    rep = _num(float, "penalty_repeat", keys["penalty_repeat"]) if "penalty_repeat" in keys else 1.0
    freq = _num(float, "penalty_freq", keys["penalty_freq"]) if "penalty_freq" in keys else 0.0
    pres = _num(float, "penalty_present", keys["penalty_present"]) if "penalty_present" in keys else 0.0
    last_n = _num(int, "penalty_last_n", keys["penalty_last_n"]) if "penalty_last_n" in keys else 64
    top_k = _num(int, "top_k", keys["top_k"]) if "top_k" in keys else 20
    seed = _num(int, "seed", keys["seed"]) if "seed" in keys else None
    if temperature <= 0.0:
        if rep != 1.0 or freq != 0.0 or pres != 0.0:
            raise ProtocolError("repetition, frequency and presence penalties need temperature > 0 in this engine (greedy is plain argmax)")
        return None, notes                                                          # greedy: top_p, top_k, min_p do not change an argmax
    if not 0.0 < top_p <= 1.0:
        raise ProtocolError("top_p must be in (0, 1]")
    if not 0.0 <= min_p <= 1.0:
        raise ProtocolError("min_p must be in [0, 1]")
    if top_k < 0 or top_k > TOP_K_MAX or top_k == 0:
        notes.append(f"top_k={top_k} clamped to {TOP_K_MAX} (the device sampler's limit)")
        top_k = TOP_K_MAX
    if seed is not None and not 0 < seed < 2**63:
        raise ProtocolError("seed must be in 1..2^63-1")
    return Sampling(temperature=temperature, top_p=top_p, min_p=min_p, top_k=top_k, penalty_repeat=rep, penalty_freq=freq,
                    penalty_present=pres, penalty_last_n=last_n, seed=seed), notes


CONTROL = ("VRAM", "SAVE", "RESTORE")         # commands the server may send between requests; refused with the answer each one expects


# ------------------------------------------------------------------------------------------------ input thread
class Inbox:
    """Reads stdin on its own thread so that STOP and QUIT act at once, whatever the model thread is doing.

    STOP applies to the GEN that was the latest one read when it arrived (`stop_upto` = that GEN's number). The server writes
    STOP for request k before it consumes k's DONE, and writes GEN k+1 only after that, so a STOP can never belong to a GEN that
    was read after it: no flag has to be cleared and a STOP that races with the start of its own GEN is not lost."""

    def __init__(self, log: Callable[[str], None]):
        self.q: queue.Queue = queue.Queue()
        self._lock = threading.RLock()                            # the signal handler takes it on the main thread, which may already hold it inside should_stop
        self.gens_read = 0
        self.stop_upto = 0
        self.quit = False
        self.eof = False
        self._log = log

    def request_quit(self) -> None:
        with self._lock:
            self.quit = True
        self.q.put(None)

    def should_stop(self, k: int) -> str | None:
        with self._lock:
            if self.quit:
                return "quit"
            return "cancel" if self.stop_upto >= k else None

    def pump(self, f: TextIO) -> None:
        try:
            for raw in f:
                line = raw.rstrip("\r\n")
                head = line.split(None, 1)[0] if line.strip() else ""
                if head in ("GEN", "GENI"):
                    with self._lock:
                        self.gens_read += 1
                        k = self.gens_read
                    self.q.put((k, line))
                elif head == "STOP":
                    with self._lock:
                        self.stop_upto = self.gens_read
                elif head == "QUIT":
                    self.request_quit()
                    return
                elif head in CONTROL:
                    self.q.put((0, line))         # answered in order with the requests (the server sends them between requests)
                elif head:
                    self._log(f"ignored line from the server: {line[:80]!r}")
        except (OSError, ValueError):
            pass
        finally:
            with self._lock:
                self.eof = True
                self.quit = True                  # EOF on stdin = the server is gone or closed us: same as QUIT
            self.q.put(None)


# ------------------------------------------------------------------------------------------------ one request
class _Active:
    """State of the running request: read by the heartbeat thread, written by the model thread."""

    def __init__(self, k: int, total: int, reused: int):
        self.k, self.total, self.reused = k, total, reused
        self.t0 = time.monotonic()
        self.phase = "prefill"
        self.done = reused
        self.last_alive = self.t0
        self.t_first: float | None = None
        self.t_last: float | None = None
        self.tokens = 0
        self.stopped: str | None = None


class _Hooks:
    def __init__(self, eng: "Engine", act: _Active):
        self._eng, self._act = eng, act

    def on_progress(self, done: int, total: int) -> None:
        a = self._act
        a.done, a.total, a.last_alive = done, total, time.monotonic()
        self._eng._send_pp(a)

    def on_token(self, token: int) -> None:
        a = self._act
        now = time.monotonic()
        a.last_alive = now
        if a.t_first is None:
            a.t_first, a.phase = now, "decode"
        a.t_last = now
        a.tokens += 1
        self._eng.writer.send(f"T {int(token)}")

    def should_stop(self) -> str | None:
        a = self._act
        a.last_alive = time.monotonic()
        r = self._eng.inbox.should_stop(a.k)
        if r:
            a.stopped = r
        return r


class Engine:
    def __init__(self, backend: Backend, stdin: TextIO, writer: LineWriter, log: Callable[[str], None], deadline=None):
        self.backend, self.stdin, self.writer, self.log = backend, stdin, writer, log
        self.deadline = deadline                                  # engine_lifeline.Deadline: SIGKILL if the graceful end after a signal does not finish in time
        self.inbox = Inbox(log)
        self._active: _Active | None = None
        self._active_lock = threading.Lock()
        self._closing = threading.Event()

    # ---- PP lines
    def _send_pp(self, a: _Active) -> None:
        ms = (time.monotonic() - a.t0) * 1000.0
        fresh = max(a.done - a.reused, 0)
        rate = fresh / (ms / 1000.0) if ms > 0 and fresh > 0 else 0.0
        with self._active_lock:
            if self._active is a:                                  # never a PP after the DONE of its request
                self.writer.send(f"PP {a.done} {a.total} {ms:.0f} {rate:.1f}")

    def _heartbeat(self) -> None:
        while not self._closing.wait(_HB_POLL_S):
            a = self._active
            if a is None or a.phase != "prefill":
                continue
            now = time.monotonic()
            if now - self.writer.last_write < HEARTBEAT_S:
                continue
            if now - a.last_alive > ALIVE_S:
                continue                                           # the backend stopped polling: stay silent so the server can see a hang
            self._send_pp(a)

    # ---- one GEN
    def _handle(self, k: int, line: str) -> None:
        try:
            req, notes = parse_gen(line, self.backend.vocab)
            if len(req.ids) + req.max_new > self.backend.context:
                raise ProtocolError(f"prompt ({len(req.ids)} tokens) + max_new ({req.max_new}) exceeds the context ({self.backend.context})")
        except ProtocolError as e:
            self.writer.send(f"ERR {e}")
            return
        for n in notes:
            self.log(n)
        try:
            reused = max(0, min(self.backend.plan(req.ids), len(req.ids) - 1))
        except ValueError as e:
            self.writer.send(f"ERR {str(e) or 'invalid request'}")
            return
        except BaseException as e:                                # noqa: BLE001 - same rule as generate: the device state is unknown
            traceback.print_exc(file=sys.stderr)
            self.writer.send(f"ERR fatal GPU error: {type(e).__name__}: {str(e)[:200]}")
            raise _Fatal() from e
        act = _Active(k, len(req.ids), reused)
        if reused > 0:
            self.writer.send(f"RESUME {reused}")
        with self._active_lock:
            self._active = act
        result: GenResult | None = None
        err: str | None = None
        fatal: BaseException | None = None
        try:
            result = self.backend.generate(req, _Hooks(self, act))
        except ValueError as e:
            err = str(e) or "invalid request"
        except BaseException as e:                                # noqa: BLE001 - the device state is unknown
            fatal = e
            traceback.print_exc(file=sys.stderr)
        with self._active_lock:
            self._active = None                                   # from here on the heartbeat sends nothing for this request
        if fatal is not None:
            self.writer.send(f"ERR fatal GPU error: {type(fatal).__name__}: {str(fatal)[:200]}")
            raise _Fatal() from fatal
        if err is not None:
            self.writer.send(f"ERR {err}")
            return
        assert result is not None
        if result.stop_token is not None and result.finish == "stop":
            act.tokens += 1
            now = time.monotonic()
            act.t_first = act.t_first or now
            act.t_last = now
            self.writer.send(f"T {int(result.stop_token)}")       # the server counts the stop token and ends on it (docs/tt/protocol.md section 4)
        finish = result.finish
        if finish not in ("stop", "length", "cancel"):
            finish = "cancel" if act.stopped else "length"
        t_first = act.t_first if act.t_first is not None else time.monotonic()
        t_last = act.t_last if act.t_last is not None else t_first
        prompt_ms = (t_first - act.t0) * 1000.0
        decode_ms = (t_last - t_first) * 1000.0
        # DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <drafts_accepted> <drafts_offered> <reused>  (9 tokens: the server reads all of them)
        self.writer.send(f"DONE {act.tokens} {len(req.ids)} {prompt_ms:.1f} {decode_ms:.1f} {finish} {int(result.drafts_accepted)} {int(result.drafts_offered)} {result.reused or reused}")
        self._after_request()

    def _after_request(self) -> None:
        """the work a request leaves for after its DONE (the backend's after_request, if it has one: the resident flow's reset of the demo
        session, C2), so no request's end-to-end time includes it. A failure there leaves the device state unknown: fatal."""
        after = getattr(self.backend, "after_request", None)
        if after is None:
            return
        try:
            after()
        except BaseException as e:                                # noqa: BLE001 - the device state is unknown
            traceback.print_exc(file=sys.stderr)
            self.log(f"after the request: {type(e).__name__}: {str(e)[:200]}")
            raise _Fatal() from e

    # ---- commands between requests that this engine does not support
    def _control(self, line: str) -> None:
        head = line.split(None, 1)[0]
        if head == "VRAM":                                        # the server raises ValueError on ERR (serve/server.py:1628): a 400, the engine stays
            self.writer.send("ERR VRAM: this engine has no elastic expert cache")
        else:                                                     # SAVE / RESTORE: a bare ERR would make the server end the engine (serve/server.py:3093-3097)
            self.writer.send(f"SERR invalid 0 {head}: session files are not supported by this engine yet (M3)")
        self.log(f"refused {line[:80]!r}")

    # ---- the whole life of the engine
    def serve(self) -> int:
        threading.Thread(target=self.inbox.pump, args=(self.stdin,), name="stdin", daemon=True).start()
        def on_signal(signum=None, *_):
            if self.deadline is not None:
                self.deadline.start(f"signal {signum}")
            self.inbox.request_quit()

        interrupted = []

        def during_start(signum=None, *_):                        # like the demo: end the start-up now so its cleanup runs (the quit flag alone is read only after start returns, minutes later)
            if interrupted:                                       # a second signal (the server's death sends PDEATHSIG and the parent watcher both) must not cut that cleanup
                self.log(f"signal {signum} during the start-up cleanup: already ending")
                return
            interrupted.append(signum)
            self.inbox.request_quit()                             # if something inside the backend swallows the exception, the engine still ends instead of sending READY
            if self.deadline is not None:
                self.deadline.start(f"signal {signum} during start-up")
            raise _Interrupted()

        def set_handlers(handler) -> None:
            try:
                signal.signal(signal.SIGTERM, handler)
                signal.signal(signal.SIGINT, handler)
            except ValueError:
                pass                                              # not the main thread (tests)

        rc = 0
        started = False
        try:
            self.writer.send(f"INFO engine={ENGINE_VERSION}")
            set_handlers(during_start)
            try:
                info = self.backend.start(self.log)
            finally:
                set_handlers(on_signal)
            started = True
            if info:
                self.writer.send("INFO " + " ".join(f"{k}={str(v).replace(' ', '_')}" for k, v in info.items()))
            if self.inbox.quit:
                return 0
            self.writer.send(f"READY {self.backend.context} stop")
            threading.Thread(target=self._heartbeat, name="heartbeat", daemon=True).start()
            while True:
                item = self.inbox.q.get()
                if item is None:
                    break
                k, line = item
                if k == 0:
                    self._control(line)
                    continue
                if self.inbox.quit and self.inbox.should_stop(k) == "quit":
                    # QUIT arrived while this GEN waited: answer it so the server sees one terminator, then leave
                    self.writer.send("DONE 0 0 0.0 0.0 cancel 0 0 0")
                    break
                self._handle(k, line)
                if self.inbox.quit:
                    break
        except _Fatal:
            rc = 3
        except _Interrupted:                                      # SIGTERM or SIGINT during start-up: the backend has cleaned up, the server asked us to go
            self.log("stopped during start-up")
            rc = 0
        except BrokenPipeError:
            rc = 0                                                # the server is gone
        except BaseException:                                     # noqa: BLE001 - startup failure: the log tail goes to the server
            traceback.print_exc(file=sys.stderr)
            rc = 1
        finally:
            self._closing.set()
            self.log("shutting down: closing the backend" if (started or rc == 1) else "shutting down")
            if started or rc == 1:
                try:
                    errors = self.backend.close()
                    if errors:                                    # the device did not close cleanly: an incident, not a clean exit
                        self.log("cleanup errors: " + "; ".join(str(e) for e in errors))
                        rc = rc or 1
                except BaseException:                             # noqa: BLE001
                    traceback.print_exc(file=sys.stderr)
                    rc = rc or 1
            if self.deadline is not None:
                self.deadline.cancel()                            # the end was graceful and complete: nothing left to kill
        return rc


class _Fatal(Exception):
    pass


class _Interrupted(BaseException):
    """Raised by the signal handler while `backend.start` runs. A BaseException, so that no `except Exception` inside a backend swallows it."""
