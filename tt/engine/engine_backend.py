"""The interface between the protocol layer and a model backend (docs/tt/protocol.md, ADR-015). Standard library only.

The protocol layer (engine_protocol.py) knows lines, STOP flags, heartbeats and DONE fields. A backend knows the model: it turns token
ids into token ids. Two backends exist: `fake` (deterministic, no device, for tests) and `demo` (the upstream tt-metal demo's
session on the 4-chip mesh of the host's profile; imports ttnn, ADR-017).
"""
from __future__ import annotations

import dataclasses
from typing import Callable, Protocol


@dataclasses.dataclass(frozen=True)
class Sampling:
    """A sampled request. A greedy request has no Sampling (the request carries `sampling=None`): the bitwise argmax path."""
    temperature: float
    top_p: float = 1.0
    min_p: float = 0.0
    top_k: int = 20
    penalty_repeat: float = 1.0
    penalty_freq: float = 0.0
    penalty_present: float = 0.0
    penalty_last_n: int = 64
    seed: int | None = None


@dataclasses.dataclass(frozen=True)
class GenRequest:
    max_new: int
    ids: list[int]
    sampling: Sampling | None
    keys: dict[str, str]


@dataclasses.dataclass(frozen=True)
class GenResult:
    finish: str                       # "stop" (a stop token was produced), "length" (max_new reached) or "cancel" (should_stop answered)
    stop_token: int | None = None     # the stop token the model produced; the protocol layer sends it as a `T` line (the server counts it)
    reused: int = 0                   # prompt tokens that were not read again (the RESUME value that was announced)
    drafts_accepted: int = 0          # speculative decoding (MTP, ADR-018): draft tokens the verify accepted
    drafts_offered: int = 0           # draft tokens offered (passes x depth); the server reports both (serve/server.py:1573, 6920)


class Hooks(Protocol):
    """Called by the backend on the thread that runs the model. All three are cheap and never touch the device."""

    def on_progress(self, done: int, total: int) -> None: ...
    def on_token(self, token: int) -> None: ...
    def should_stop(self) -> str | None: ...        # a non-empty string means "end this request now"; poll often (about every 100 ms)


class Backend(Protocol):
    context: int                      # tokens a request may hold in all (prompt + new), the number after READY
    vocab: int                        # token ids must be below this

    def start(self, log: Callable[[str], None]) -> dict[str, str]:
        """Open the device, load, warm up, self-check. Returns extra `INFO k=v` pairs. Raises if the engine must not serve."""

    def plan(self, ids: list[int]) -> int:
        """How many leading prompt tokens will not be read again (the `RESUME` value). Pure: no state changes."""

    def generate(self, req: GenRequest, hooks: Hooks) -> GenResult:
        """Run one request. Must call hooks.on_token for every produced token except a stop token, hooks.on_progress during the
        prompt, and poll hooks.should_stop. A ValueError means "this request is invalid" (the engine stays usable); any other
        exception means the device state is unknown and the engine exits (the server restarts it)."""

    def close(self) -> list[str] | None:
        """Free the device. Called once, on QUIT, EOF, SIGTERM and after a fatal error (best effort). Returns the errors met on the way (empty or None: clean); the engine then exits non-zero."""
