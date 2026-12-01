"""A deterministic backend without a device, for protocol tests and for Strata-server tests (docs/tt/protocol.md section 8).

Tokens depend only on the history, so the same request gives the same answer. Behaviour knobs (all off by default) let a test
reproduce what the protocol layer must survive: slow prefill, a stop token, a hang that stops polling, a device failure,
a backend that prints to stdout.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Callable

from engine_backend import GenRequest, GenResult, Hooks

CHUNK = 128


class FakeBackend:
    def __init__(self, context: int = 32704, vocab: int = 248320, eos: int = 248046, token_ms: float = 0.0,
                 prefill_ms_per_token: float = 0.0, eos_after: int | None = None, fail_at: int | None = None,
                 hang_after_chunks: int | None = None, hang_s: float = 0.0, noise: bool = False, start_s: float = 0.0,
                 ascii_tokens: bool = False, close_error: str | None = None, close_hang_s: float = 0.0, start_cleanup_s: float = 0.0,
                 plan_fail: bool = False):
        self.context, self.vocab, self.eos = context, vocab, eos
        self.start_cleanup_s, self.plan_fail = start_cleanup_s, plan_fail
        self.close_error, self.close_hang_s = close_error, close_hang_s
        self.token_ms, self.prefill_ms = token_ms, prefill_ms_per_token
        self.eos_after, self.fail_at = eos_after, fail_at
        self.hang_after_chunks, self.hang_s = hang_after_chunks, hang_s
        self.noise, self.start_s, self.ascii = noise, start_s, ascii_tokens
        self.committed: list[int] = []
        self.closed = False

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

    def close(self) -> list[str] | None:
        if self.close_hang_s:
            time.sleep(self.close_hang_s)                         # a mesh that never closes (tests of the engine's deadline)
        self.closed = True
        print("fake backend closed", file=sys.stderr)
        return [self.close_error] if self.close_error else None
