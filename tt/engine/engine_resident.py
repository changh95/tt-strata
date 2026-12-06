"""`--decode resident` (P1 R6, docs/tt/resident-r6-handoff.md section 8): the demo prefill ends at its drain (`prefill_external`, demo patch 0010) and
the resident decode engine (tt/resident) takes the state over on the same mesh and decodes.

Device-free in this module: the switches (one N sets both the resident's kernel config buffer and the demo's worker L1), the view of the demo's
state that the resident reads and writes in place (`DemoStateView`), and the per-request flow over a session and a resident object (`ResidentFlow`).
The resident object belongs to the resident engine (tt/resident); the engine calls only this:

    R.build(view, *, log) -> r    inside construct_chain's warm hook: allocate, load and run every program once. No program-cache miss is
                                  allowed after the hook (qwen38_chat_session.py:3145) until the chain closes.
    r.capture()                   after construct_chain returns: the decode trace
    r.start(position, token, ple_context, *, sampling, from_demo)
                                  from_demo: the R6 hand-off from the demo's state at P, then `token` fed at P; else the zero state at 0
    r.step(force=None) -> int     one step on the fed token; returns the sampled next token and feeds it, or feeds `force` instead (teacher forcing);
                                  a speculative resident (resident-mtp, P1 R7) returns the list of tokens the step commits (one or two)
    r.stop()                      the request ends: nothing of it is left queued
    r.reset()                     the zero state (GDN, conv and PLE history, token state); the QSA caches are left as they are
    r.close()                     frees the resident's buffers and traces, before the demo chain closes
    r.info                        INFO pairs (str -> str)
    r.spec_counts() -> (a, o)     (optional, resident-mtp) the request's accepted and offered drafts
    R.samples                     True when the resident draws sampled requests; absent or False: greedy only (v1)

`sampling` is None (greedy: argmax) or (temperature, top_k, top_p, seed): the resident's sampler (`ResidentModel.sampling_words`). A request the
resident cannot draw (any sampled request while `samples` is False; min_p or a penalty always) runs on the demo's own decode instead
(`needs_demo_decode`); the demo's decode traces are still captured in this version (section 8.6).
"""
from __future__ import annotations

import dataclasses
import importlib
import inspect
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import engine_fabric  # (tt/engine: the fabric the engine opens, RESIDENT_FABRIC_RING)

# demo: the demo's own decode; resident: the resident engine decodes (R6); resident-idle: the resident is built and captured as for `resident` but
# unused (the replay and every request run on the demo's decode): the first bring-up step of docs/tt/resident-r6-handoff.md 8.7
DECODE_MODES = ("demo", "resident", "resident-idle", "resident-mtp")
# resident-mtp (P1 R7, ADR-018): the resident decodes with MTP speculative decoding (K = 1: tt/resident/r7_engine.py). The demo chain is opened
# with its MTP (MTP_CHAIN_DRAFTS, the fewest it takes) so that its prefill's slab pass fills the MTP layer's caches the resident's draft model
# reads in place; the demo's own MTP decode serves only the requests the resident sends to it (sampled ones)
MTP_CHAIN_DRAFTS = 3
MTP_KCB_KB = 48  # (resident-mtp's default N: the 2-row main model's streamer kernels need more than 32 KB of extra kernel config buffer)
# Blackhole's default worker L1: MEM_L1_SIZE 1,536 KB less the default L1 allocator base 112,576 B (tt/resident/qwen36_resident/common.py
# BH_WORKER_L1; bh_hal_tensix.cpp:44,71, dev_mem_map.h:33,187). N KB less worker L1 moves the base, and the end of the kernel config buffer, up by N KB.
BH_WORKER_L1 = 1_460_288
DEFAULT_KCB_KB = 32  # (P1 R6 bring-up 2026-12-03: at 48 the demo's 131K + levers slab warm pass did not fit next to the resident's L1; 32 fits)
MAX_KCB_KB = 256                      # bounds the worker L1 cut (the demo's 4K prefill ran at -160 KB, strata-data/probes/p1/queue24.log)
LAYERS = 48
QSA_EVERY = 4                         # layer L is QSA when L % 4 == 3 (12 layers); the other 36 are GDN
PLE_LAYER = 1
RESIDENT_ENTRY_ENV = "STRATA_RESIDENT_ENTRY"
RESIDENT_ENTRY = "r6_engine:ResidentDecode"     # module:Class under tt/resident (the resident engine's; STRATA_RESIDENT_ENTRY overrides)
RESIDENT_MTP_ENTRY = "r7_engine:ResidentSpecDecode"  # (resident-mtp's)
RESIDENT_DIR = Path(__file__).resolve().parents[1] / "resident"


class ResidentConfigError(RuntimeError):
    pass


# ---- switches -------------------------------------------------------------------------------------------------------------------------------
def builds_resident(mode: str) -> bool:
    return mode in ("resident", "resident-idle", "resident-mtp")


def decodes_resident(mode: str) -> bool:
    """the resident decodes the requests (resident-idle only builds it)"""
    return mode in ("resident", "resident-mtp")


def default_kcb_kb(mode: str) -> int:
    return MTP_KCB_KB if mode == "resident-mtp" else DEFAULT_KCB_KB


def resident_env(kcb_kb: int = DEFAULT_KCB_KB, environ=None, mode: str = "resident", fabric: str = "line") -> dict[str, str]:
    """The variables of `--decode resident`, the sizes from one N: the resident reads RESIDENT_KCB_EXTRA_KB at import and checks the L1 allocator
    base against it (qwen36_resident/common.py, tests/e0_bringup.py:44-52); the demo opens the mesh with QWEN38_WORKER_L1_SIZE (patch 0011).
    RESIDENT_QSA_INPLACE=1: the resident's QSA layers read and write the demo's caches in place (qwen36_resident/model.py:158-161, read at
    import; r6_engine.build refuses to build without it). RESIDENT_SIZE_OS=0 (O3 kernels: Os costs ~0.35 ms per step, and O3 fits at KCB 48)
    and RESIDENT_QSA_DEBUG=0 (no score/list debug buffers), as every R4/R5 device run used. RESIDENT_QSA_CHIPSPLIT=1: the QSA selection split
    over the 4 chips past 8,192 complete blocks (32K positions; the same block lists, 0.74 / 1.41 ms a step less at 131K / 262K); the one
    switch a run may set itself: "0" in `environ` (default os.environ: a run-config's env) keeps it off, for the split-on / split-off A/B
    (tt/resident/r6_cs_ab.py). resident-mtp: the split off (the 2-row verify step has no chip-split yet: model.py refuses it past 8,192
    blocks). RESIDENT_FABRIC_RING: "1" exactly when the engine opens the ring (`--fabric ring`, tt/engine/engine_fabric.py): the hubs then route
    over all four chips (mlp_hub.cpp kRing), "0" on the line."""
    if isinstance(kcb_kb, bool) or type(kcb_kb) is not int or not 0 <= kcb_kb <= MAX_KCB_KB:
        raise ResidentConfigError(f"the resident's extra kernel config KB must be an int in 0..{MAX_KCB_KB}, got {kcb_kb!r}")
    return {
        "QWEN38_PREFILL_HANDOFF": "external",
        "RESIDENT_MODEL": "flashnext",
        "RESIDENT_KCB_EXTRA_KB": str(kcb_kb),
        "QWEN38_WORKER_L1_SIZE": str(BH_WORKER_L1 - kcb_kb * 1024),
        "RESIDENT_QSA_INPLACE": "1",
        "RESIDENT_SIZE_OS": "0",
        "RESIDENT_QSA_DEBUG": "0",
        "RESIDENT_QSA_CHIPSPLIT": "0" if mode == "resident-mtp" or (os.environ if environ is None else environ).get("RESIDENT_QSA_CHIPSPLIT") == "0"
        else "1",
        **engine_fabric.resident_ring_env(fabric),
    }


def apply_resident_env(environ, kcb_kb: int = DEFAULT_KCB_KB, mode: str = "resident", fabric: str = "line") -> dict[str, str]:
    """Sets resident_env(kcb_kb) in `environ`. A value already there that differs (a run-config's env, a shell) is refused: the two engines must
    agree on one N, and a stale worker L1 would only show as a failed base check after minutes of loading."""
    want = resident_env(kcb_kb, environ, mode, fabric)
    clash = {k: environ[k] for k, v in want.items() if environ.get(k) not in (None, "", v)}
    if clash:
        raise ResidentConfigError(f"--decode {mode} sets {want}; the environment already holds {clash}")
    for k, v in want.items():
        environ[k] = v
    return want


def load_resident_class(entry: str | None = None, mode: str = "resident"):
    """The resident's class from `module:Class` (tt/resident on sys.path). Imported after the environment is set: qwen36_resident.common reads
    RESIDENT_MODEL and RESIDENT_KCB_EXTRA_KB once, at import. resident-mtp: R7's by default."""
    entry = entry or os.environ.get(RESIDENT_ENTRY_ENV) or (RESIDENT_MTP_ENTRY if mode == "resident-mtp" else RESIDENT_ENTRY)
    module, _, name = entry.partition(":")
    if not module or not name:
        raise ResidentConfigError(f"the resident entry must be module:Class, got {entry!r}")
    _resident_on_path()
    return getattr(importlib.import_module(module), name)


def _resident_on_path() -> None:
    if str(RESIDENT_DIR) not in sys.path:
        sys.path.insert(0, str(RESIDENT_DIR))


# ---- the demo's state, handed to the resident --------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class QsaView:
    layer: int
    packed_kv_cache: Any              # [C, 512] bf16 ROW_MAJOR, [V|K] rows, pair-grouped heads (chips 0,1: head 0; 2,3: head 1)
    compressed_index_cache: Any       # [C/4 + 32, 128] bf16 TILE, replicated; the last 32 rows the indexer's never-written window
    raw_key_ring: Any                 # [32, 128] bf16 TILE; rows 4..31 stay zero
    kept_raw: Any                     # the 32-row chunk state's raw index keys (the open block's ring slots after a prefill)


@dataclasses.dataclass(frozen=True)
class DemoStateView:
    """What the resident reads and writes of the demo's state (docs/tt/resident-r6-handoff.md 8.3). Addresses are fixed for the process: the demo
    allocates these once, before any capture, and never reallocates them."""

    mesh: Any
    allocated_context: int
    qsa: tuple[QsaView, ...]                          # 12, by layer
    gdn_recurrent: tuple[tuple[int, Any], ...]        # 36 (L, [1,12,128,128] fp32 TILE per chip)
    gdn_history: tuple[tuple[int, Any], ...]          # 36 (L, [1,1,32,QKV/4] bf16, rows 0..2 the conv history after a prefill)
    ple_history: Any                                  # [1,9,4,640] per chip, token-major: the nine conv input rows before P
    routed: tuple[tuple[int, Any, Any], ...]          # 48 (L, packed w0_w1, packed w2) bfloat4_b, expert-sharded: use in place
    ple_lookup: Callable[[int, Any], tuple[Any, Any]]  # the demo's host n-gram rows: (token, context) -> (payload, next context)
    rope_rows: Callable[[int], tuple[Any, Any]]       # P -> (cos, sin) [64] bf16 by the demo's fp32 path (r6_handoff.rope_rows)
    pack: Any = None                                  # pack_source.Pack (the embedding rows), None for the checkpoint's weights
    chain: Any = dataclasses.field(default=None, repr=False, compare=False)   # for diagnosis only
    # resident-mtp (P1 R7): the MTP layer's caches (chain.mtp.alignment's generic state, filled by the prefill's slab pass: rows < P; the
    # open block's raw keys in the 32-row chunk extension's kept_raw) and its routed experts (the demo MoE's MTP pair)
    mtp: QsaView | None = None
    mtp_routed: tuple[Any, Any] | None = None

    @classmethod
    def from_chain(cls, chain, *, pack=None, mtp: bool = False) -> "DemoStateView":
        has = getattr(chain, "mtp", None) is not None
        if has and not mtp:
            raise ResidentConfigError("the resident decode runs on a chain without MTP (resident-mtp decodes with the chain's MTP layer)")
        if mtp and not has:
            raise ResidentConfigError("resident-mtp needs the demo chain opened with its MTP (its slab pass fills the MTP layer's caches)")
        state, chunk = chain.state, chain.chunk_state
        if chunk is None:
            raise ResidentConfigError("the chain has no chunk state: prefill_external needs the chunked prefill")
        layers, rows = tuple(state.layers), tuple(chunk.layers)
        if len(layers) != LAYERS or len(rows) != LAYERS:
            raise ResidentConfigError(f"the chain has {len(layers)} generic and {len(rows)} chunk layer states, not {LAYERS}")
        for L, (g, c) in enumerate(zip(layers, rows)):
            if g.layer_index != L or c.layer_index != L:
                raise ResidentConfigError(f"layer state {L} holds layer {g.layer_index} (generic) / {c.layer_index} (chunk)")
        qsa = tuple(QsaView(L, layers[L].attention.packed_kv_cache, layers[L].attention.compressed_index_cache, layers[L].attention.raw_key_ring,
                            rows[L].attention.kept_raw) for L in range(LAYERS) if is_qsa(L))
        gdn = [L for L in range(LAYERS) if not is_qsa(L)]
        _resident_on_path()
        import r6_handoff
        return cls(
            mesh=chain.mesh,
            allocated_context=int(chain.allocated_context),
            qsa=qsa,
            gdn_recurrent=tuple((L, layers[L].attention.recurrent) for L in gdn),
            gdn_history=tuple((L, rows[L].attention.history) for L in gdn),
            ple_history=rows[PLE_LAYER].ple.history,
            routed=routed_pairs(chain.construction.builder.expert_streamer),
            ple_lookup=chain.built_target.model.layers[PLE_LAYER].ple.resident_lookup.lookup_token,
            rope_rows=r6_handoff.rope_rows,
            pack=pack,
            chain=chain,
            mtp=mtp_view(chain) if mtp else None,
            mtp_routed=mtp_routed_pair(chain.construction.builder.expert_streamer) if mtp else None,
        )


def mtp_view(chain) -> QsaView:
    """the MTP layer's caches (layer LAYERS: the one after the backbone's): the alignment state's generic QSA state (the demo's
    Qwen38ChainMTP.alignment, qwen38_chat_session.py:2052; mtp_v2.py Qwen38TTNNVerifyAlignment) and the 32-row chunk extension's kept raw keys
    (mtp_v2.py Qwen38TTNNMTPChunkExtension.layer_chunk_state)"""
    att = chain.mtp.alignment.generic_state.attention
    kept = chain.mtp.chunk_extension.layer_chunk_state.attention.kept_raw
    return QsaView(LAYERS, att.packed_kv_cache, att.compressed_index_cache, att.raw_key_ring, kept)


def mtp_routed_pair(streamer) -> tuple[Any, Any]:
    """the MTP layer's resident (packed w0_w1, packed w2) from the demo's BF4 owner (bf4.py layer(0, namespace="mtp"))"""
    with streamer.layer(0, namespace="mtp") as pair:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ResidentConfigError(f"the BF4 owner gave the MTP layer {type(pair).__name__}, not (w0_w1, w2)")
        return pair[0], pair[1]


def is_qsa(layer: int) -> bool:
    return layer % QSA_EVERY == QSA_EVERY - 1


def routed_pairs(streamer, layers: Sequence[int] = range(LAYERS)) -> tuple[tuple[int, Any, Any], ...]:
    """Each backbone layer's resident (packed w0_w1, packed w2) pair from the demo's BF4 owner (bf4.py Qwen38BF4ResidentSet.layer: a borrow that
    only marks the layer active; the owner keeps the tensors until the chain closes, and the resident closes first)."""
    out = []
    for L in layers:
        with streamer.layer(L) as pair:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ResidentConfigError(f"the BF4 owner gave layer {L} {type(pair).__name__}, not (w0_w1, w2)")
            out.append((L, pair[0], pair[1]))
    return tuple(out)


# ---- sampling ---------------------------------------------------------------------------------------------------------------------------
def needs_demo_decode(s, samples: bool = True) -> bool:
    """A sampled request the resident cannot draw: it runs on the demo's own decode. `samples` False (the resident is greedy only): every sampled
    request; else those with min_p or a penalty. min_p 0 and the neutral penalties (repeat 1, frequency and presence 0) count as absent."""
    if s is None:
        return False
    return not samples or s.min_p != 0.0 or s.penalty_repeat != 1.0 or s.penalty_freq != 0.0 or s.penalty_present != 0.0


def resident_sampling(s, seed_source: Callable[[], int] | None = None):
    """Our Sampling -> the resident's (temperature, top_k, top_p, seed), None for greedy. A missing seed is drawn here so a request is repeatable
    from the log."""
    if s is None:
        return None
    if needs_demo_decode(s):
        raise ValueError("min_p and the penalties run on the demo's decode, not the resident's sampler")
    seed = s.seed if s.seed is not None else (seed_source() if seed_source else int.from_bytes(os.urandom(4), "big") or 1)
    return (float(s.temperature), int(s.top_k), float(s.top_p), int(seed))


# ---- one request -------------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class FlowResult:
    token_ids: list[int]
    finish: str                       # "stop", "length" or "cancel"
    stop_token: int | None
    position: int                     # P: where the resident ran the last prompt token
    prefill_mode: str                 # "chunked" (prefill_external) or "teacher_forced" (a short prompt on the resident)
    forced_tokens: int
    prefill_seconds: float
    decode_seconds: float
    prefill: Any = None               # the driver's Qwen38PrefillResult (None when teacher-forced)
    drafts: tuple[int, int] | None = None   # resident-mtp: (accepted, offered) drafts


RESET_MODES = ("after", "before")


def reset_mode(environ=os.environ) -> str:
    """RESIDENT_RESET (docs/tt/resident-handoff-cost.md C2): "after" (the default) resets the demo's session at the end of each resident request
    and lets the next prefill_external skip its own reset; "before" keeps the reset inside prefill_external (the A/B's base)"""
    mode = environ.get("RESIDENT_RESET", "after")
    if mode not in RESET_MODES:
        raise ValueError(f"RESIDENT_RESET={mode}: after or before")
    return mode


class ResidentFlow:
    """prefill_external -> the resident's start (the R6 hand-off) -> its decode loop -> stop and reset (docs/tt/resident-r6-handoff.md 8.4).

    `unclean` turns True when the device state is unknown (any failure after the device was touched): the backend then closes without the
    release work, as after a poisoned session.

    The demo session's reset (C2, docs/tt/resident-handoff-cost.md §5): with RESIDENT_RESET=after and a session whose prefill_external takes
    `reuse_reset` (demo patch p1-prefill-levers 0017), every request that returns leaves the session's reset pending — after the resident's
    stop and reset, also when it was cancelled in the prefill, in the teacher forcing or in the decode — and `finish_request` runs it once
    the request's DONE is out (the protocol layer calls the backend's after_request, engine_protocol.py), so no request's end-to-end time
    includes it. A run that finds it still pending (no DONE in between: the start-up replay, an in-process tool) runs it before its own
    clock starts, unless the session was reset since (`at_reset`). Then prefill_external(reuse_reset=True) skips its reset while the session
    is still where that one left it. A request that raises leaves nothing pending (the device state is unknown: `unclean`); a reset that
    raises is fatal. `reset_mode` says which order runs."""

    def __init__(self, session, resident, *, vocab: int, log: Callable[[str], None] = lambda m: None, clock=time.monotonic,
                 reset: str | None = None):
        self.session, self.resident, self.vocab, self.log, self.clock = session, resident, vocab, log, clock
        self.unclean = False
        want = reset_mode() if reset is None else reset
        if want not in RESET_MODES:
            raise ValueError(f"reset={want}: after or before")
        try:
            takes = "reuse_reset" in inspect.signature(session.prefill_external).parameters
        except (TypeError, ValueError):
            takes = False
        self.reset_after = want == "after" and takes
        self.reset_mode = "after" if self.reset_after else ("before" if takes or want == "before" else "before (demo patch 0017 missing)")
        self.reset_pending = False

    def finish_request(self) -> None:
        """after the request's DONE (the backend's after_request): the session's reset a request left pending (RESIDENT_RESET=after). A reset
        that raises leaves the device state unknown: `unclean`, and the error goes on (the protocol layer ends the engine)."""
        if not self.reset_pending:
            return
        self.reset_pending = False
        try:
            if not getattr(self.session, "at_reset", False):        # (reset since by someone else: nothing ran after it)
                self.session.reset()
        except BaseException:
            self.unclean = True
            raise

    def run(self, ids: Sequence[int], max_new: int, *, stop_ids: Sequence[int], on_token: Callable[[int], None],
            should_stop: Callable[[], str | None], sampling=None, on_progress: Callable[[int, int], None] | None = None) -> FlowResult:
        ids = [int(t) for t in ids]
        if not ids:
            raise ValueError("the prompt needs at least one token")
        max_new = self.session.require_budget(len(ids), max_new)      # a ValueError before any device work: the request is refused
        stops = frozenset(int(t) for t in stop_ids)
        self.finish_request()                                          # (a reset still pending: no DONE came in between)
        t0 = self.clock()
        try:
            return self._run(ids, max_new, stops, on_token, should_stop, sampling, on_progress, t0)
        except BaseException as e:
            self.unclean = True
            if isinstance(e, ValueError):                              # the device was touched: not a request error any more
                raise RuntimeError(f"the resident request failed after the device was touched: {e}") from e
            raise

    def _run(self, ids, max_new, stops, on_token, should_stop, sampling, on_progress, t0) -> FlowResult:
        s, r = self.session, self.resident
        prefill = s.prefill_external(ids, should_stop, reuse_reset=True) if self.reset_after else s.prefill_external(ids, should_stop)
        forced = 0
        if prefill is not None and prefill.stopped:
            t1 = self.clock()
            self._reset_session()
            return FlowResult([], "cancel", None, int(prefill.position), "chunked", 0, t1 - t0, 0.0, prefill)
        if prefill is not None:
            P = int(prefill.position)
            if P != len(ids) - 1:
                raise RuntimeError(f"prefill_external ended at {P}, not at the last prompt token {len(ids) - 1}")
            r.start(P, ids[-1], prefill.ple_context, sampling=sampling, from_demo=True)
            mode = "chunked"
        else:                                                           # too short for the chunked prefill: the resident teacher-forces it
            r.start(0, ids[0], None, sampling=sampling, from_demo=False)
            for i, t in enumerate(ids[1:], start=1):
                if should_stop():
                    r.stop()
                    r.reset()
                    t1 = self.clock()
                    self._reset_session()
                    return FlowResult([], "cancel", None, i - 1, "teacher_forced", forced, t1 - t0, 0.0)
                r.step(force=t)
                forced += 1
                if on_progress is not None:
                    on_progress(i, len(ids) - 1)
            P, mode = len(ids) - 1, "teacher_forced"
        t1 = self.clock()
        out: list[int] = []
        finish, stop_token = "length", None
        while len(out) < max_new:
            if should_stop():
                finish = "cancel"
                break
            got = r.step()
            for t in (got if isinstance(got, (list, tuple)) else [got]):  # (resident-mtp: the step's one or two committed tokens)
                t = int(t)
                if not 0 <= t < self.vocab:
                    raise RuntimeError(f"the resident produced token id {t}, outside the vocabulary")
                out.append(t)
                if t in stops:
                    finish, stop_token = "stop", t
                    break
                on_token(t)
                if len(out) >= max_new:
                    break
            if finish == "stop":
                break
        r.stop()
        t2 = self.clock()
        drafts = tuple(r.spec_counts()) if hasattr(r, "spec_counts") else None
        r.reset()
        self._reset_session()
        return FlowResult(out, finish, stop_token, P, mode, forced, t1 - t0, t2 - t1, prefill, drafts)

    def _reset_session(self) -> None:
        """RESIDENT_RESET=after: the demo session's reset becomes pending, last in every request that returns (the resident may have written the
        demo's QSA rings in place, and the prefill left its state at the prompt's end); finish_request runs it after the DONE"""
        if self.reset_after:
            self.reset_pending = True


def completion(fr: FlowResult, prompt_tokens: int):
    """The fields of the demo's Qwen38ChatCompletion that its start-up replay reads (qwen38_chat_server.py:1735-1757), for a resident request."""
    from types import SimpleNamespace
    timing = getattr(fr.prefill, "timing", None)
    return SimpleNamespace(
        token_ids=list(fr.token_ids), finish_reason=fr.finish, prompt_tokens=prompt_tokens,
        prefix_reused=0, reset=True, prefill_tokens=prompt_tokens - 1, prefill_seconds=fr.prefill_seconds, decode_seconds=fr.decode_seconds,
        tokens_per_second=(len(fr.token_ids) / fr.decode_seconds) if fr.decode_seconds > 0 else None, position=fr.position + len(fr.token_ids),
        prefill_mode=fr.prefill_mode, prefill_forced_tokens=fr.forced_tokens, prefill_chunks=getattr(timing, "chunks", 0) or 0,
        prefill_long_chunks=getattr(timing, "long_chunks", 0) or 0, prefill_slabs=getattr(timing, "slabs", 0) or 0,
        prefill_handoff_ms=float(getattr(timing, "handoff_ms", 0.0) or 0.0), mtp=None)


def info_pairs(kcb_kb: int, environ=os.environ, resident_info: dict | None = None, decode: str = "resident") -> dict[str, str]:
    """INFO pairs of a resident engine: the decode, the one N and the worker L1 it gives, the prefill's bucket switch, prefix reuse, and the
    resident's own pairs (prefixed `resident_`). The server keeps the INFO pairs it reads before READY (serve/server.py:1238-1241) and skips
    later INFO lines (:3094), so a count that changes while serving (the demo-decode fallbacks) goes to the engine log instead."""
    out = {"decode": decode, "kcb_extra_kb": str(kcb_kb), "worker_l1": environ.get("QWEN38_WORKER_L1_SIZE", "default"),
           "qsa_buckets": "on" if environ.get("QWEN38_QSA_BLOCK_BUCKETS") == "1" else "off", "prefix_reuse": "off"}
    for k, v in (resident_info or {}).items():
        out[k if str(k).startswith("resident_") else f"resident_{k}"] = str(v)
    return out
