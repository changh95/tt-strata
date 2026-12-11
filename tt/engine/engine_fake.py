"""A deterministic backend without a device, for protocol tests and for Strata-server tests (docs/tt/protocol.md section 8).

Tokens depend only on the history, so the same request gives the same answer. Behaviour knobs (all off by default) let a test
reproduce what the protocol layer must survive: slow prefill, a stop token, a hang that stops polling, a device failure,
a backend that prints to stdout.

With `users` > 1 it is a multi-user backend (engine_backend.MultiBackend; Q-L C1), as the lab backend's C API v2 is: submit queues a
request, step admits queued requests into free slots (oldest first; the prompt read in CHUNK pieces, prefill_ms_per_token each token,
with a progress event per piece), then runs one round in which every active slot makes one token (token_ms a round, for all slots
together). A request's tokens are the same alone or beside others. A request that ends normally (stop or length) leaves its prompt and
reply in a small prefix memory; a later prompt that continues one of them reports those tokens as reused (the prefix cache's figure).
eos_after and fail_at count each request's own tokens.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from typing import Callable

from engine_backend import GenRequest, GenResult, Hooks, StepEvent

CHUNK = 128
SAVED_MAX = 64                       # multi mode: entries of the prefix memory


class FakeBackend:
    def __init__(self, context: int = 32704, vocab: int = 248320, eos: int = 248046, token_ms: float = 0.0,
                 prefill_ms_per_token: float = 0.0, eos_after: int | None = None, fail_at: int | None = None,
                 hang_after_chunks: int | None = None, hang_s: float = 0.0, noise: bool = False, start_s: float = 0.0,
                 ascii_tokens: bool = False, close_error: str | None = None, close_hang_s: float = 0.0, start_cleanup_s: float = 0.0,
                 plan_fail: bool = False, users: int = 1):
        self.context, self.vocab, self.eos = context, vocab, eos
        self.users = max(1, int(users))
        self.start_cleanup_s, self.plan_fail = start_cleanup_s, plan_fail
        self.close_error, self.close_hang_s = close_error, close_hang_s
        self.token_ms, self.prefill_ms = token_ms, prefill_ms_per_token
        self.eos_after, self.fail_at = eos_after, fail_at
        self.hang_after_chunks, self.hang_s = hang_after_chunks, hang_s
        self.noise, self.start_s, self.ascii = noise, start_s, ascii_tokens
        self.committed: list[int] = []
        self.closed = False
        # multi mode
        self._cv = threading.Condition()
        self._queue: list[_Run] = []
        self._slots: list[_Run | None] = [None] * self.users
        self._known: set[int] = set()
        self._cancel: set[int] = set()
        self._saved: list[list[int]] = []

    def start(self, log: Callable[[str], None]) -> dict[str, str]:
        if self.noise:
            print("DONE 0 0 0 0 stop 0 0 0")                       # a stray stdout line: the protocol layer must have moved it to stderr
        try:
            time.sleep(self.start_s)
        except BaseException:
            time.sleep(self.start_cleanup_s)                      # the device runtime's own cleanup when start-up is interrupted (a mesh close takes seconds)
            log("fake start-up cleanup done")
            raise
        log("fake backend started")
        return {"backend": "fake", "visible": os.environ.get("TT_VISIBLE_DEVICES", "") or "none"}

    def plan(self, ids: list[int]) -> int:
        if self.plan_fail:
            raise RuntimeError("fake plan failure")
        c = self.committed
        return len(c) if c and ids[: len(c)] == c else 0

    def _next(self, history: list[int]) -> int:
        h = (len(history) * 2654435761 + history[-1] * 40503) % 100003
        return 97 + h % 26 if self.ascii else 1000 + h % 5000        # ascii: one byte id per letter, so a byte tokenizer can print it

    def generate(self, req: GenRequest, hooks: Hooks) -> GenResult:
        if self.noise:
            print("T 7")
        print(f"fake: sampling={req.sampling}", file=sys.stderr)
        reused = self.plan(req.ids)
        total = len(req.ids)
        done, chunks = reused, 0
        while done < total:
            n = min(CHUNK, total - done)
            time.sleep(self.prefill_ms * n / 1000.0)
            done += n
            chunks += 1
            hooks.on_progress(done, total)
            if self.hang_after_chunks is not None and chunks == self.hang_after_chunks:
                time.sleep(self.hang_s)                             # a device call that does not return and does not poll
            if hooks.should_stop():
                self.committed = []
                return GenResult("cancel", reused=reused)
        history = list(req.ids)
        for i in range(req.max_new):
            if hooks.should_stop():
                self.committed = history
                return GenResult("cancel", reused=reused)
            if self.fail_at == i:
                raise RuntimeError("fake device failure")
            if self.eos_after == i:
                self.committed = history
                return GenResult("stop", stop_token=self.eos, reused=reused)
            time.sleep(self.token_ms / 1000.0)
            t = self._next(history)
            hooks.on_token(t)
            history.append(t)
        self.committed = history
        return GenResult("length", reused=reused)

    # ---- several users (engine_backend.MultiBackend)
    def reuse(self, ids: list[int]) -> int:
        """The prefix memory's longest entry that the prompt continues (always fewer tokens than the prompt)."""
        with self._cv:
            return max((len(c) for c in self._saved if len(c) < len(ids) and ids[: len(c)] == c), default=0)

    def submit(self, rid: int, req: GenRequest) -> None:
        if not req.ids:
            raise ValueError("the prompt is empty")
        if req.max_new < 1:
            raise ValueError("max_new must be at least 1")
        if len(req.ids) + req.max_new > self.context:
            raise ValueError(f"prompt ({len(req.ids)}) + max_new ({req.max_new}) exceeds the context ({self.context})")
        bad = next((t for t in req.ids if not 0 <= t < self.vocab), None)
        if bad is not None:
            raise ValueError(f"token id {bad} is outside the vocabulary (0..{self.vocab - 1})")
        print(f"fake: rid={rid} sampling={req.sampling}", file=sys.stderr)
        with self._cv:
            if rid in self._known:
                raise ValueError(f"rid {rid} is in use")
            self._known.add(rid)
            self._queue.append(_Run(rid, req))
            self._cv.notify_all()

    def cancel(self, rid: int) -> None:
        with self._cv:
            if rid in self._known:
                self._cancel.add(rid)
                self._cv.notify_all()

    def _end(self, run: "_Run", slot: int | None, finish: str, stop_token: int | None = None) -> StepEvent:
        now = time.monotonic()
        t_first = run.t_first if run.t_first is not None else now
        prompt_ms = (t_first - run.t_admit) * 1000.0 if run.t_admit is not None else 0.0
        with self._cv:
            self._known.discard(run.rid)
            self._cancel.discard(run.rid)
            if slot is not None and self._slots[slot] is run:
                self._slots[slot] = None
            if finish in ("stop", "length"):
                self._saved.insert(0, list(run.history))
                del self._saved[SAVED_MAX:]
        return StepEvent("done", run.rid, slot, finish=finish, stop_token=stop_token, generated=run.generated, prompt_ms=prompt_ms,
                         decode_ms=(now - t_first) * 1000.0 if run.t_first is not None else 0.0, reused=run.reused)

    def step(self, on_event: Callable[[StepEvent], None], wait_ms: int = 100) -> tuple[int, int]:
        with self._cv:
            if not self._queue and not any(self._slots) and not self._cancel:
                self._cv.wait(wait_ms / 1000.0)
            cancelled = set(self._cancel)
            gone = [(r, None) for r in self._queue if r.rid in cancelled]
            self._queue = [r for r in self._queue if r.rid not in cancelled]
            gone += [(r, i) for i, r in enumerate(self._slots) if r is not None and r.rid in cancelled]
        # 1. the cancelled requests end (a queued one without a slot)
        for run, slot in gone:
            on_event(self._end(run, slot, "cancel"))
        # 2. queued requests into the free slots, oldest first; each prompt is read here
        admits = []
        with self._cv:
            for i in range(self.users):
                if self._slots[i] is None and self._queue:
                    run = self._queue.pop(0)
                    self._slots[i] = run
                    admits.append((i, run))
        for slot, run in admits:
            run.t_admit = time.monotonic()
            run.reused = self.reuse(run.req.ids)
            on_event(StepEvent("admit", run.rid, slot, reused=run.reused))
            done, total = run.reused, len(run.req.ids)
            while done < total:
                n = min(CHUNK, total - done)
                time.sleep(self.prefill_ms * n / 1000.0)
                done += n
                on_event(StepEvent("progress", run.rid, slot, done=done, total=total))
                with self._cv:
                    stop = run.rid in self._cancel
                if stop:
                    on_event(self._end(run, slot, "cancel"))
                    break
            else:
                run.t_first = time.monotonic()
        # 3. one round: every active slot makes one token (a cancel that came during the round ends its request at the next step)
        with self._cv:
            active = [(i, r) for i, r in enumerate(self._slots) if r is not None and r.t_first is not None]
        if active:
            time.sleep(self.token_ms / 1000.0)
        for slot, run in active:
            if self.fail_at == run.generated:
                raise RuntimeError("fake device failure")
            if self.eos_after == run.generated:
                on_event(self._end(run, slot, "stop", stop_token=self.eos))
                continue
            t = self._next(run.history)
            run.history.append(t)
            run.generated += 1
            on_event(StepEvent("token", run.rid, slot, token=t))
            if run.generated >= run.req.max_new:
                on_event(self._end(run, slot, "length"))
        with self._cv:
            return sum(1 for r in self._slots if r is not None), len(self._queue)

    def close(self) -> list[str] | None:
        if self.close_hang_s:
            time.sleep(self.close_hang_s)                         # a mesh that never closes (tests of the engine's deadline)
        self.closed = True
        print("fake backend closed", file=sys.stderr)
        return [self.close_error] if self.close_error else None


class _Run:
    """A request of multi mode in the fake: queued, then in a slot."""

    def __init__(self, rid: int, req: GenRequest):
        self.rid, self.req = rid, req
        self.history = list(req.ids)
        self.generated = 0
        self.reused = 0
        self.t_admit: float | None = None
        self.t_first: float | None = None
