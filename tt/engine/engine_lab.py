"""The tt-lab backend (`--backend lab`; milestone Q-L item A2, docs/tt/ttlab-eval.md §9): tt-lab's serving engine (UnifiedEngine) behind
Strata's protocol, through the C API of tt/lab/capi (libstrata_lab.so) over ctypes. Standard library only.

- One user slot by default (C API version 1 calls: prefill, then decode). `--lab-users N` (or the server's `--batch N`) opens N slots
  (Q-L C1, C API version 2): the protocol then speaks the multi/rid dialect through submit / cancel / step (engine_backend.MultiBackend).
- tt-lab's GDDR6 prefix cache is off by default (`--lab-prefix-slots 0`): every prompt is read in full, plan() is 0, no RESUME. On
  (-1 auto, or N snapshot slots), plan() is the library's strata_lab_plan (the RESUME value) and DONE's reused the restored tokens.
- Decode: tt-lab's batch_mtp image at B = 1 with MTP-4 (its `--handoff t2-mtp4` track); prefill: Track 3 for 64 prompt tokens or
  more, in-band steps below.
- Greedy and sampled requests (temperature, top_k, top_p, min_p, repetition/presence/frequency penalties, seed). `penalty_last_n`
  has no counterpart in tt-lab (as in `engine_demo.to_demo_sampling`): tt-lab applies presence and frequency penalties over the
  generated tokens and repetition penalty over the prompt and generated tokens, across the full vocabulary.
- The stop tokens are <|im_end|> and <|endoftext|>, as the demo backend's (engine_demo.EOS_IDS); the library returns the one produced.
- The start-up replay (G5, tt/engine/records_replay.py) runs when the run-config names records (`--replay-records`).
- The PLE table is read whole into anonymous memory at open (tt-lab's PleTableMemory; INFO ple_resident=anon, ple_load_s).
The library prints its own log lines to stdout; the protocol layer has moved fd 1 to stderr before the backend starts
(engine_protocol.claim_stdout).
"""
from __future__ import annotations

import ctypes
import math
import os
import sys
import threading
from pathlib import Path
from typing import Callable

from engine_backend import GenRequest, GenResult, Hooks, Sampling, SessionError, StepEvent

HERE = Path(__file__).resolve().parent
LIB_ENV = "STRATA_LAB_LIB"
LIB_DEFAULT = HERE.parent / "lab" / "extra_code" / "qwen38_flash_next_regen" / "_out" / "libstrata_lab.so"
MODEL_SUBDIR = Path("external") / "tt-lab" / "Qwen3.8-Flash-Next-QB2-ttq-f7b1d598"      # tt-lab's own .ttq weights, in the data dir
API_VERSION = 4                       # the C API this backend speaks; version 1 libraries still serve one user without the prefix cache
API_VERSIONS = (1, 2, 3, 4)
DEFAULT_CONTEXT = 131072
DEFAULT_MTP = 4
VOCAB = 248320
EOS_IDS = (248046, 248044)            # <|im_end|>, <|endoftext|> (tt-lab src/qwen38_hf_tok.h:23-25; engine_demo.EOS_IDS)
DS41_WEIGHTS = "ds41-bfp4e-bfp8d.ttq"  # Q-D D4a: a --lab-model holding it is DeepSeek-V4.1-Flash (API version 4)
PREFILL_NEVER = 0xFFFFFFFF            # strata_lab.h STRATA_LAB_PREFILL_NEVER
POLL_MS = 100                         # should_stop at least this often during decode

OK, EINVAL, EFATAL, EABORTED, ESTATE = 0, 1, 2, 3, 4
ESTORAGE, EIO = 5, 6                  # API version 3: session files (Q-L C2-3)
SESSION_MIN_FREE_MIB = 4096           # a save keeps this much of the disk free (Strata's --session-min-free-mib default)
FINISH = {0: "length", 1: "stop", 2: "cancel"}
EV_ADMIT, EV_PROGRESS, EV_TOKEN, EV_DONE = 0, 1, 2, 3   # strata_lab.h enum strata_lab_event_kind
EV_KIND = {EV_ADMIT: "admit", EV_PROGRESS: "progress", EV_TOKEN: "token", EV_DONE: "done"}
NO_SLOT = 0xFFFFFFFF                  # strata_lab_event.slot of a queued request that ended before admission
MAX_USERS = 8
DS41_MAX_USERS = 4                    # Q-D D4b: DeepSeek concurrent user slots (1..4)
STEP_WAIT_MS = 100
REPLAY_RID0 = 1 << 62                 # rids of the start-up replay's requests on a multi-user engine (the server's start at 1)
ERR_LEN = 1024


class LabError(RuntimeError):
    """The library or the device failed (a device timeout included): the engine must end (the protocol layer's fatal path)."""


class LabAborted(RuntimeError):
    """strata_lab_abort() ended an open."""


class Opts(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("context", ctypes.c_uint32), ("mtp_k", ctypes.c_uint32),
                ("router_fmt", ctypes.c_uint32), ("shexp_fmt", ctypes.c_uint32), ("decode_precision", ctypes.c_uint32),
                ("expert_budget_pct", ctypes.c_uint32), ("expert_spares", ctypes.c_uint32),
                ("adapt_every", ctypes.c_uint32), ("adapt_swaps", ctypes.c_uint32),
                ("expert_profile_path", ctypes.c_char_p),
                ("users", ctypes.c_uint32), ("prefix_slots", ctypes.c_int32),                 # API version 2 (Q-L C1)
                ("prefix_ram_mib", ctypes.c_uint32), ("prefix_spill_min", ctypes.c_uint32),   # API version 3 (Q-L C2-1)
                ("prefix_ssd_mib", ctypes.c_uint32), ("prefix_ssd_dir", ctypes.c_char_p),     # API version 3 (Q-L C2-2)
                ("prefill_segment", ctypes.c_uint32), ("interleave_rounds", ctypes.c_uint32), # API version 3 (Q-L C3)
                ("pack_dir", ctypes.c_char_p), ("prefill_min", ctypes.c_uint32),              # API version 4 (Q-D D4a, DeepSeek)
                ("dspark_path", ctypes.c_char_p), ("dspark_conf", ctypes.c_float),            # Q-D D5-v2 Wave 2-2 (DSpark)
                ("dspark_cum", ctypes.c_float), ("dspark_block", ctypes.c_uint32)]


class PrefixStats(ctypes.Structure):                                                      # API version 3 (Q-L C2-1)
    _fields_ = [("struct_size", ctypes.c_uint32), ("gddr_slots", ctypes.c_uint32), ("gddr_used", ctypes.c_uint32),
                ("gddr_free_pages", ctypes.c_uint32), ("gddr_evictions", ctypes.c_uint64), ("ram_cap_bytes", ctypes.c_uint64),
                ("ram_bytes", ctypes.c_uint64), ("ram_entries", ctypes.c_uint64), ("spills", ctypes.c_uint64),
                ("spill_bytes", ctypes.c_uint64), ("restores", ctypes.c_uint64), ("restore_bytes", ctypes.c_uint64),
                ("dropped", ctypes.c_uint64), ("too_short", ctypes.c_uint64), ("spill_ms", ctypes.c_double),
                ("restore_ms", ctypes.c_double), ("ssd_cap_bytes", ctypes.c_uint64), ("ssd_bytes", ctypes.c_uint64),
                ("ssd_entries", ctypes.c_uint64), ("ssd_stored", ctypes.c_uint64), ("ssd_loaded", ctypes.c_uint64),
                ("ssd_dropped", ctypes.c_uint64), ("ssd_failed", ctypes.c_uint64), ("ssd_store_ms", ctypes.c_double),
                ("ssd_load_ms", ctypes.c_double)]


DEC_HIFI2 = 4                         # strata_lab.h STRATA_LAB_DEC_HIFI2
ADAPT_OFF = 0xFFFFFFFF                # strata_lab.h STRATA_LAB_ADAPT_OFF


class TierStats(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("budget_pct", ctypes.c_uint32), ("resident_slots", ctypes.c_uint32),
                ("spares", ctypes.c_uint32), ("host_arena_bytes", ctypes.c_uint64), ("picks_hit", ctypes.c_uint64),
                ("picks_miss", ctypes.c_uint64), ("unique_hit", ctypes.c_uint64), ("unique_miss", ctypes.c_uint64),
                ("swaps_total", ctypes.c_uint64), ("adapt_cycles", ctypes.c_uint64),
                ("swap_ms_total", ctypes.c_double), ("p2p_ms_avg", ctypes.c_double)]


class Info(ctypes.Structure):
    _fields_ = [("context", ctypes.c_uint32), ("vocab", ctypes.c_uint32), ("mtp_k", ctypes.c_uint32), ("users", ctypes.c_uint32),
                ("dram_mib_per_chip", ctypes.c_uint32), ("prefill_aiclk_mhz", ctypes.c_uint32), ("load_s", ctypes.c_double),
                ("decode_image", ctypes.c_char * 32), ("weights", ctypes.c_char * 128), ("build", ctypes.c_char * 64),
                ("ple_load_s", ctypes.c_double), ("ple_table_gib", ctypes.c_double), ("ple_resident", ctypes.c_char * 8),
                ("ple_format", ctypes.c_char * 8), ("ttq_ahead_s", ctypes.c_double),
                ("wt_slots_mib", ctypes.c_uint32), ("prefix_snap_slots", ctypes.c_uint32),        # API version 2 (Q-L C1)
                ("prefix_kv_pages", ctypes.c_uint32), ("prefix_mib", ctypes.c_uint32),
                ("model", ctypes.c_char * 32), ("n_eos", ctypes.c_uint32), ("eos_ids", ctypes.c_int32 * 4),   # API version 4
                ("max_users", ctypes.c_uint32), ("prefill_min", ctypes.c_uint32)]


class Sampler(ctypes.Structure):
    _fields_ = [("temperature", ctypes.c_float), ("top_k", ctypes.c_int32), ("top_p", ctypes.c_float), ("min_p", ctypes.c_float),
                ("repetition_penalty", ctypes.c_float), ("presence_penalty", ctypes.c_float), ("frequency_penalty", ctypes.c_float),
                ("seed", ctypes.c_uint64)]


class Result(ctypes.Structure):
    _fields_ = [("finish", ctypes.c_uint32), ("stop_token", ctypes.c_int32), ("generated", ctypes.c_uint32),
                ("drafts_accepted", ctypes.c_uint32), ("drafts_offered", ctypes.c_uint32), ("prompt_ms", ctypes.c_double),
                ("decode_ms", ctypes.c_double), ("reused", ctypes.c_uint32)]                    # reused: API version 2


class Request(ctypes.Structure):                                                              # API version 2
    _fields_ = [("struct_size", ctypes.c_uint32), ("max_new", ctypes.c_uint32), ("rid", ctypes.c_uint64),
                ("ids", ctypes.POINTER(ctypes.c_int32)), ("n_ids", ctypes.c_uint32), ("n_stop", ctypes.c_uint32),
                ("stop_ids", ctypes.POINTER(ctypes.c_int32)), ("sampler", Sampler), ("cache_key", ctypes.c_char_p)]


class Event(ctypes.Structure):                                                                # API version 2
    _fields_ = [("kind", ctypes.c_uint32), ("slot", ctypes.c_uint32), ("rid", ctypes.c_uint64), ("token", ctypes.c_int32),
                ("done", ctypes.c_uint32), ("total", ctypes.c_uint32), ("result", Result)]


PROGRESS_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32)
TOKEN_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int32)
STOP_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
EVENT_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(Event))


def step_event(ev: Event) -> StepEvent:
    """A library event as the protocol layer's (copied: the C event lives only during the callback)."""
    kind = EV_KIND.get(int(ev.kind), f"kind{int(ev.kind)}")
    slot = None if int(ev.slot) == NO_SLOT else int(ev.slot)
    rid = int(ev.rid)
    if kind == "token":
        return StepEvent(kind, rid, slot, token=int(ev.token))
    if kind == "progress":
        return StepEvent(kind, rid, slot, done=int(ev.done), total=int(ev.total))
    r = ev.result
    if kind == "admit":
        return StepEvent(kind, rid, slot, reused=int(r.reused))
    finish = FINISH.get(int(r.finish), "length")
    return StepEvent(kind, rid, slot, finish=finish, stop_token=int(r.stop_token) if finish == "stop" and r.stop_token >= 0 else None,
                     generated=int(r.generated), drafts_accepted=int(r.drafts_accepted), drafts_offered=int(r.drafts_offered),
                     prompt_ms=float(r.prompt_ms), decode_ms=float(r.decode_ms), reused=int(r.reused))


def raise_for(rc: int, err, what: str) -> None:
    if rc == OK:
        return
    msg = f"{what}: {err.value.decode('utf-8', 'replace') if err is not None else ''}".rstrip(": ")
    if rc == EINVAL:
        raise ValueError(msg)
    if rc == EABORTED:
        raise LabAborted(msg)
    raise LabError(f"{msg} (strata_lab rc {rc})")


class _Calls:
    """The callbacks of one library call: Python exceptions never cross into C. The first one is kept, the request is asked to stop
    (should_stop answers 1), and it is raised again when the call returns."""

    def __init__(self, on_progress=None, on_token=None, should_stop=None):
        self.error: BaseException | None = None

        def progress(_user, done, total):
            if self.error is None and on_progress is not None:
                try:
                    on_progress(int(done), int(total))
                except BaseException as e:                # noqa: BLE001
                    self.error = e

        def token(_user, tok):
            if self.error is None and on_token is not None:
                try:
                    on_token(int(tok))
                except BaseException as e:                # noqa: BLE001
                    self.error = e

        def stop(_user):
            if self.error is not None:
                return 1
            if should_stop is None:
                return 0
            try:
                return 1 if should_stop() else 0
            except BaseException as e:                    # noqa: BLE001
                self.error = e
                return 1

        self.progress, self.token, self.stop = PROGRESS_FN(progress), TOKEN_FN(token), STOP_FN(stop)

    def reraise(self) -> None:
        if self.error is not None:
            raise self.error


class CApi:
    """libstrata_lab.so (tt/lab/capi/strata_lab.h) over ctypes."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        lib = ctypes.CDLL(str(self.path))
        lib.strata_lab_version.restype = ctypes.c_char_p
        lib.strata_lab_version.argtypes = []
        lib.strata_lab_api_version.restype = ctypes.c_uint32
        lib.strata_lab_api_version.argtypes = []
        lib.strata_lab_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(Opts), ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t]
        lib.strata_lab_abort.restype = None
        lib.strata_lab_abort.argtypes = []
        lib.strata_lab_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(Info)]
        self._has_tier_stats = hasattr(lib, "strata_lab_get_tier_stats")
        if self._has_tier_stats:
            lib.strata_lab_get_tier_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(TierStats)]
            lib.strata_lab_get_tier_stats.restype = ctypes.c_int
        lib.strata_lab_reset.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.strata_lab_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_uint32,
                                           ctypes.POINTER(Sampler), PROGRESS_FN, STOP_FN, ctypes.c_void_p, ctypes.POINTER(Result),
                                           ctypes.c_char_p, ctypes.c_size_t]
        lib.strata_lab_decode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, TOKEN_FN, STOP_FN,
                                          ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(Result), ctypes.c_char_p, ctypes.c_size_t]
        lib.strata_lab_close.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        for name in ("strata_lab_open", "strata_lab_get_info", "strata_lab_reset", "strata_lab_prefill", "strata_lab_decode",
                     "strata_lab_close"):
            getattr(lib, name).restype = ctypes.c_int
        api = int(lib.strata_lab_api_version())
        if api not in API_VERSIONS:
            raise LabError(f"{self.path}: C API version {api}, this backend speaks {', '.join(map(str, API_VERSIONS))}")
        self.api = api
        if api >= 2:                                      # Q-L C1: several users, the prefix cache
            lib.strata_lab_submit.argtypes = [ctypes.c_void_p, ctypes.POINTER(Request), ctypes.c_char_p, ctypes.c_size_t]
            lib.strata_lab_cancel.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            lib.strata_lab_step.argtypes = [ctypes.c_void_p, EVENT_FN, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
                                            ctypes.POINTER(ctypes.c_uint32), ctypes.c_char_p, ctypes.c_size_t]
            lib.strata_lab_plan.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_char_p,
                                            ctypes.POINTER(ctypes.c_uint32)]
            for name in ("strata_lab_submit", "strata_lab_cancel", "strata_lab_step", "strata_lab_plan"):
                getattr(lib, name).restype = ctypes.c_int
        if api >= 3:
            lib.strata_lab_get_prefix_stats.restype = ctypes.c_int
            lib.strata_lab_get_prefix_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(PrefixStats)]
            lib.strata_lab_save_session.restype = ctypes.c_int
            lib.strata_lab_save_session.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32),
                                                    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_double),
                                                    ctypes.POINTER(ctypes.c_int), ctypes.c_char_p, ctypes.c_size_t]
            lib.strata_lab_restore_session.restype = ctypes.c_int
            lib.strata_lab_restore_session.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32),
                                                       ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_double), ctypes.c_char_p,
                                                       ctypes.c_size_t]
        self.lib = lib
        self.version = lib.strata_lab_version().decode("utf-8", "replace")
        # a submitted request's arrays, kept until its DONE event (the header does not say that submit copies them)
        self._held: dict[int, tuple] = {}

    def open(self, model_dir: str, context: int, mtp_k: int, router_fmt: int = 0, shexp_fmt: int = 0,
             decode_precision: int = 0, expert_budget_pct: int = 0, expert_spares: int = 0,
             adapt_every: int = 0, adapt_swaps: int = 0, expert_profile_path: str | None = None,
             users: int = 1, prefix_slots: int = 0, prefix_ram_mib: int = 0, prefix_spill_min: int = 0,
             prefix_ssd_mib: int = 0, prefix_ssd_dir: str | None = None, prefill_segment: int = 0, interleave_rounds: int = 0,
             pack_dir: str | None = None, prefill_min: int = 0,
             dspark_path: str | None = None, dspark_conf: float = 0.0, dspark_cum: float = 0.0, dspark_block: int = 0) -> int:
        if self.api < 2 and (users > 1 or prefix_slots != 0):
            raise LabError(f"{self.path}: C API version {self.api} has one user slot and no prefix cache (users {users}, prefix slots "
                           f"{prefix_slots} need version 2)")
        if self.api < 4 and pack_dir:
            raise LabError(f"{self.path}: C API version {self.api} has no DeepSeek engine (pack_dir needs version 4)")
        if self.api < 3 and prefix_ram_mib:
            raise LabError(f"{self.path}: C API version {self.api} has no host-RAM prefix tier (prefix_ram_mib needs version 3)")
        prof = expert_profile_path.encode() if expert_profile_path else None
        opts = Opts(ctypes.sizeof(Opts), context, mtp_k, router_fmt, shexp_fmt, decode_precision,
                    expert_budget_pct, expert_spares, adapt_every, adapt_swaps, prof, users, prefix_slots,
                    prefix_ram_mib, prefix_spill_min, prefix_ssd_mib, prefix_ssd_dir.encode() if prefix_ssd_dir else None,
                    prefill_segment, interleave_rounds, pack_dir.encode() if pack_dir else None, prefill_min,
                    dspark_path.encode() if dspark_path else None, float(dspark_conf), float(dspark_cum), int(dspark_block))
        if self.api < 3:                                  # an older library reads the struct up to its own size
            opts.struct_size = Opts.prefix_ram_mib.offset
        elif self.api < 4:
            opts.struct_size = Opts.pack_dir.offset
        h = ctypes.c_void_p()
        err = ctypes.create_string_buffer(ERR_LEN)
        raise_for(self.lib.strata_lab_open(model_dir.encode(), ctypes.byref(opts), ctypes.byref(h), err, ERR_LEN), err, "open")
        if not h.value:
            raise LabError("open: no engine handle")
        return h.value

    def abort(self) -> None:
        self.lib.strata_lab_abort()

    # ---- session files (API version 3, Q-L C2-3)
    @staticmethod
    def _session_rc(rc: int, err, what: str, published: bool) -> None:
        if rc == OK:
            return
        msg = f"{what}: {err.value.decode('utf-8', 'replace')}"
        if rc in (EINVAL, ESTATE):
            raise SessionError("invalid", msg, published)
        if rc == ESTORAGE:
            raise SessionError("storage", msg, published)
        if rc == EIO:
            raise SessionError("io", msg, published)
        raise LabError(f"{msg} (strata_lab rc {rc})")   # EFATAL: the device state is unknown

    def save_session(self, h: int, path: str, min_free_bytes: int) -> dict:
        if self.api < 3:
            raise SessionError("invalid", f"the library speaks C API version {self.api}; session files need version 3")
        tok, nbytes, ms, pub = ctypes.c_uint32(), ctypes.c_uint64(), ctypes.c_double(), ctypes.c_int()
        err = ctypes.create_string_buffer(ERR_LEN)
        rc = self.lib.strata_lab_save_session(h, path.encode(), min_free_bytes, ctypes.byref(tok), ctypes.byref(nbytes), ctypes.byref(ms),
                                              ctypes.byref(pub), err, ERR_LEN)
        self._session_rc(rc, err, "SAVE", bool(pub.value))
        return {"tokens": int(tok.value), "bytes": int(nbytes.value), "ms": float(ms.value)}

    def restore_session(self, h: int, path: str) -> dict:
        if self.api < 3:
            raise SessionError("invalid", f"the library speaks C API version {self.api}; session files need version 3")
        tok, nbytes, ms = ctypes.c_uint32(), ctypes.c_uint64(), ctypes.c_double()
        err = ctypes.create_string_buffer(ERR_LEN)
        rc = self.lib.strata_lab_restore_session(h, path.encode(), ctypes.byref(tok), ctypes.byref(nbytes), ctypes.byref(ms), err, ERR_LEN)
        self._session_rc(rc, err, "RESTORE", False)
        return {"tokens": int(tok.value), "bytes": int(nbytes.value), "ms": float(ms.value)}

    def prefix_stats(self, h: int) -> dict | None:
        """The prefix cache's GDDR6 and host-RAM figures (API version 3), else None."""
        if self.api < 3:
            return None
        out = PrefixStats()
        out.struct_size = ctypes.sizeof(PrefixStats)
        if self.lib.strata_lab_get_prefix_stats(h, ctypes.byref(out)) != OK:
            return None
        return {name: getattr(out, name) for name, _ in PrefixStats._fields_ if name != "struct_size"}

    def tier_stats(self, h: int) -> dict | None:
        if not self._has_tier_stats:
            return None
        out = TierStats()
        out.struct_size = ctypes.sizeof(TierStats)
        raise_for(self.lib.strata_lab_get_tier_stats(h, ctypes.byref(out)), None, "tier_stats")
        tot = out.picks_hit + out.picks_miss
        return {"budget_pct": int(out.budget_pct), "resident_slots": int(out.resident_slots), "spares": int(out.spares),
                "host_arena_gib": round(out.host_arena_bytes / float(1 << 30), 2),
                "picks_hit": int(out.picks_hit), "picks_miss": int(out.picks_miss),
                "hit_rate": round(out.picks_hit / tot, 4) if tot else 1.0,
                "unique_hit": int(out.unique_hit), "unique_miss": int(out.unique_miss),
                "swaps_total": int(out.swaps_total), "adapt_cycles": int(out.adapt_cycles),
                "swap_ms_total": round(out.swap_ms_total, 2), "p2p_ms_avg": round(out.p2p_ms_avg, 3)}

    def info(self, h: int) -> dict:
        out = Info()
        raise_for(self.lib.strata_lab_get_info(h, ctypes.byref(out)), None, "info")
        return {"context": out.context, "vocab": out.vocab, "mtp_k": out.mtp_k, "users": out.users,
                "dram_mib_per_chip": out.dram_mib_per_chip, "prefill_aiclk_mhz": out.prefill_aiclk_mhz, "load_s": round(out.load_s, 1),
                "decode_image": out.decode_image.decode(), "weights": out.weights.decode(), "build": out.build.decode(),
                "ple_load_s": round(out.ple_load_s, 1), "ple_table_gib": round(out.ple_table_gib, 2),
                "ple_resident": out.ple_resident.decode(), "ple_format": out.ple_format.decode(),
                "ttq_ahead_s": round(out.ttq_ahead_s, 1), "wt_slots_mib": out.wt_slots_mib,
                "prefix_snap_slots": out.prefix_snap_slots, "prefix_kv_pages": out.prefix_kv_pages, "prefix_mib": out.prefix_mib,
                # API version 4 (an older library leaves them zero: Qwen's)
                "model": out.model.decode() if self.api >= 4 else "qwen3.8-flash-next",
                "eos_ids": [int(out.eos_ids[i]) for i in range(min(int(out.n_eos), 4))] if self.api >= 4 else list(EOS_IDS),
                "max_users": int(out.max_users) if self.api >= 4 else int(out.users),
                "prefill_min": int(out.prefill_min) if self.api >= 4 else 0}

    def reset(self, h: int) -> None:
        err = ctypes.create_string_buffer(ERR_LEN)
        raise_for(self.lib.strata_lab_reset(h, err, ERR_LEN), err, "reset")

    def prefill(self, h: int, ids: list[int], max_new: int, sampler: Sampler | None, on_progress=None, should_stop=None) -> Result:
        arr = (ctypes.c_int32 * len(ids))(*ids)
        calls = _Calls(on_progress=on_progress, should_stop=should_stop)
        out = Result()
        err = ctypes.create_string_buffer(ERR_LEN)
        rc = self.lib.strata_lab_prefill(h, arr, len(ids), max_new, ctypes.byref(sampler) if sampler is not None else None,
                                         calls.progress, calls.stop, None, ctypes.byref(out), err, ERR_LEN)
        raise_for(rc, err, "prefill")
        calls.reraise()
        return out

    def decode(self, h: int, stop_ids: tuple[int, ...], on_token=None, should_stop=None, poll_ms: int = POLL_MS) -> Result:
        stops = (ctypes.c_int32 * max(1, len(stop_ids)))(*stop_ids)
        calls = _Calls(on_token=on_token, should_stop=should_stop)
        out = Result()
        err = ctypes.create_string_buffer(ERR_LEN)
        rc = self.lib.strata_lab_decode(h, stops, len(stop_ids), calls.token, calls.stop, poll_ms, None, ctypes.byref(out), err, ERR_LEN)
        raise_for(rc, err, "decode")
        calls.reraise()
        return out

    # ---- API version 2 (Q-L C1)
    def submit(self, h: int, rid: int, ids: list[int], max_new: int, sampler: Sampler | None, stop_ids: tuple[int, ...],
               cache_key: str | None = None) -> None:
        """Queue a request (any thread). ValueError for a bad one (EINVAL: nothing queued); LabError otherwise."""
        arr = (ctypes.c_int32 * len(ids))(*ids)
        stops = (ctypes.c_int32 * max(1, len(stop_ids)))(*stop_ids)
        key = cache_key.encode() if cache_key else None
        rq = Request(ctypes.sizeof(Request), max_new, rid, ctypes.cast(arr, ctypes.POINTER(ctypes.c_int32)), len(ids), len(stop_ids),
                     ctypes.cast(stops, ctypes.POINTER(ctypes.c_int32)),
                     sampler if sampler is not None else Sampler(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 0), key)
        err = ctypes.create_string_buffer(ERR_LEN)
        self._held[rid] = (arr, stops, key)
        rc = self.lib.strata_lab_submit(h, ctypes.byref(rq), err, ERR_LEN)
        if rc != OK:
            self._held.pop(rid, None)
        raise_for(rc, err, "submit")

    def cancel(self, h: int, rid: int) -> None:
        rc = self.lib.strata_lab_cancel(h, rid)
        if rc != OK:
            raise_for(rc, None, f"cancel {rid}")

    def step(self, h: int, on_event: Callable[[StepEvent], None], wait_ms: int = STEP_WAIT_MS) -> tuple[int, int]:
        """One scheduling round (the driving thread). Python exceptions never cross into C: the first one is kept, the events after it
        are dropped, and it is raised when the call returns (after a library error, which comes first)."""
        box: list[BaseException] = []

        def cb(_user, evp):
            ev = evp.contents
            if int(ev.kind) == EV_DONE:
                self._held.pop(int(ev.rid), None)
            if box:
                return
            try:
                on_event(step_event(ev))
            except BaseException as e:                    # noqa: BLE001
                box.append(e)

        fn = EVENT_FN(cb)
        active, queued = ctypes.c_uint32(), ctypes.c_uint32()
        err = ctypes.create_string_buffer(ERR_LEN)
        rc = self.lib.strata_lab_step(h, fn, None, wait_ms, ctypes.byref(active), ctypes.byref(queued), err, ERR_LEN)
        raise_for(rc, err, "step")
        if box:
            raise box[0]
        return int(active.value), int(queued.value)

    def plan(self, h: int, ids: list[int], cache_key: str | None = None) -> int:
        arr = (ctypes.c_int32 * max(1, len(ids)))(*ids)
        out = ctypes.c_uint32()
        rc = self.lib.strata_lab_plan(h, arr, len(ids), cache_key.encode() if cache_key else None, ctypes.byref(out))
        raise_for(rc, None, "plan")
        return int(out.value)

    def close(self, h: int | None) -> str | None:
        err = ctypes.create_string_buffer(ERR_LEN)
        rc = self.lib.strata_lab_close(h, err, ERR_LEN)
        return None if rc == OK else err.value.decode("utf-8", "replace") or f"close rc {rc}"


def decode_path(image: str, mtp_k: int) -> str:
    """The INFO `decode` value: bm-mtp<K> (tt-lab's batch_mtp image, B = 1, K drafts a round) or t1 (its decode image, no drafting)."""
    return f"bm-mtp{mtp_k}" if image == "batch_mtp" and mtp_k > 0 else "t1"


def sampler_of(s: Sampling | None) -> Sampler | None:
    """Our Sampling as tt-lab's (src/qwen38_sampler.h SamplerParams); None for a greedy request. ValueError for invalid values.
    `penalty_last_n` has no counterpart (as in engine_demo.to_demo_sampling): tt-lab applies presence and frequency penalties
    over generated tokens and repetition penalty over prompt + generated tokens."""
    if s is None:
        return None
    for name, val in (("temperature", s.temperature), ("top_p", s.top_p), ("min_p", s.min_p),
                      ("penalty_repeat", s.penalty_repeat), ("penalty_present", s.penalty_present),
                      ("penalty_freq", s.penalty_freq)):
        if not math.isfinite(val):
            raise ValueError(f"sampler {name} is not finite")
    if s.temperature <= 0.0:
        return None
    if s.penalty_repeat <= 0.0:
        raise ValueError("sampler penalty_repeat must be positive")
    seed = 42 if s.seed is None else int(s.seed) & 0xFFFFFFFFFFFFFFFF
    return Sampler(float(s.temperature), int(s.top_k), float(s.top_p), float(s.min_p),
                   float(s.penalty_repeat), float(s.penalty_present), float(s.penalty_freq), seed)


class LabBackend:
    """engine_backend.Backend over libstrata_lab.so. `api` builds the binding from a library path (tests pass a fake)."""

    def __init__(self, ns, api: Callable[[Path], CApi] = CApi):
        self.ns = ns
        self.context = int(getattr(ns, "context", None) or DEFAULT_CONTEXT)
        self.vocab = VOCAB
        self.mtp_k = int(getattr(ns, "lab_mtp", None) if getattr(ns, "lab_mtp", None) is not None else DEFAULT_MTP)
        self.router_fmt = 1 if getattr(ns, "lab_router_fmt", None) == "bf16" else 0      # C API router_fmt: 0 bfp8, 1 bf16
        self.shexp_fmt = 1 if getattr(ns, "lab_shexp_fmt", None) == "bfp8" else 0      # C API shexp_fmt: 0 bfp4, 1 bfp8
        self.decode_precision = DEC_HIFI2 if getattr(ns, "lab_decode_hifi2", False) else 0  # C API STRATA_LAB_DEC_HIFI2
        b = getattr(ns, "lab_expert_budget", None)
        if b is not None and not (1 <= int(b) <= 100):
            raise ValueError(f"--lab-expert-budget must be in 1..100, got {b}")
        self.expert_budget_pct = 0 if b is None else int(b)
        sp = getattr(ns, "lab_expert_spares", None)
        self.expert_spares = 0 if sp is None else int(sp)
        ae = getattr(ns, "lab_adapt_every", None)
        self.adapt_every = 0 if ae is None else (ADAPT_OFF if int(ae) == 0 else int(ae))
        asw = getattr(ns, "lab_adapt_swaps", None)
        if asw is not None and int(asw) == 0:
            self.adapt_every = ADAPT_OFF
            self.adapt_swaps = 0
        else:
            self.adapt_swaps = 0 if asw is None else int(asw)
        self.expert_profile_path = getattr(ns, "lab_expert_profile", None)
        self._has_qwen_tier_opts = any(x is not None for x in (b, sp, self.expert_profile_path))
        self._has_tier_opts = self._has_qwen_tier_opts or any(x is not None for x in (ae, asw))
        # Q-L C1 / Q-D D4b: user slots (--lab-users, else the server's --batch / --parallel N) and the prefix cache (--lab-prefix-slots)
        lu = getattr(ns, "lab_users", None)
        batch = getattr(ns, "batch", None)
        if batch is None:
            batch = getattr(ns, "parallel", None)
        if lu is not None and not 1 <= int(lu) <= MAX_USERS:
            raise ValueError(f"--lab-users must be in 1..{MAX_USERS}, got {lu}")
        self.users_asked = int(lu) if lu is not None else (int(batch) if batch is not None and int(batch) > 1 else 1)
        self.users = min(self.users_asked, MAX_USERS)
        self.lib_path = Path(getattr(ns, "lab_lib", None) or os.environ.get(LIB_ENV) or LIB_DEFAULT)
        model = getattr(ns, "lab_model", None)
        if not model:
            import paths
            model = paths.DATA / MODEL_SUBDIR
        self.model_dir = Path(model)
        # Q-D D4a/D4b/D4c/C3: DeepSeek-V4.1-Flash when the weights directory holds its .ttq (API version 4)
        self.eos_ids: tuple[int, ...] = EOS_IDS
        self.ds41 = (self.model_dir / DS41_WEIGHTS).is_file()
        ps = getattr(ns, "lab_prefix_slots", None)
        self.prefix_slots = 0 if ps is None else int(ps)
        if not (self.prefix_slots == -1 or 0 <= self.prefix_slots <= 48):
            raise ValueError(f"--lab-prefix-slots is -1 (auto), 0 (off) or 1..48, got {ps}")
        # Q-L C2-1 / Q-D D4c: the host-RAM prefix tier (--lab-prefix-ram-mib; 0 = off) and its spill threshold
        self.prefix_ram_mib = int(getattr(ns, "lab_prefix_ram_mib", None) or 0)
        self.prefix_spill_min = int(getattr(ns, "lab_prefix_spill_min", None) or 0)
        if self.prefix_ram_mib < 0 or self.prefix_spill_min < 0:
            raise ValueError("--lab-prefix-ram-mib and --lab-prefix-spill-min are >= 0")
        if self.prefix_ram_mib and self.prefix_slots == 0 and not self.ds41:
            raise ValueError("--lab-prefix-ram-mib needs the prefix cache (--lab-prefix-slots -1 or 1..48)")
        # Q-L C2-2 / Q-D D4c: the SSD tier under the RAM tier (--lab-prefix-ssd-mib; files in --lab-prefix-ssd-dir, default $STRATA_DATA/prefix-cache)
        self.prefix_ssd_mib = int(getattr(ns, "lab_prefix_ssd_mib", None) or 0)
        self.prefix_ssd_dir = getattr(ns, "lab_prefix_ssd_dir", None)
        if self.prefix_ssd_mib < 0:
            raise ValueError("--lab-prefix-ssd-mib is >= 0")
        if self.prefix_ssd_mib and not self.prefix_ram_mib:
            raise ValueError("--lab-prefix-ssd-mib needs --lab-prefix-ram-mib")
        if self.prefix_ssd_mib and not self.prefix_ssd_dir:
            import paths
            self.prefix_ssd_dir = str(paths.DATA / "prefix-cache")
        # Q-L C3 / Q-D C3: with other users decoding, read a long prompt in segments with decode rounds for them in between (0 = off)
        self.prefill_segment = int(getattr(ns, "lab_prefill_segment", None) or 0)
        self.interleave_rounds = int(getattr(ns, "lab_interleave_rounds", None) or 0)
        if self.prefill_segment < 0 or self.interleave_rounds < 0:
            raise ValueError("--lab-prefill-segment and --lab-interleave-rounds are >= 0")
        min_seg = 2048 if self.ds41 else 4096
        if self.prefill_segment and self.prefill_segment < min_seg:
            raise ValueError(f"--lab-prefill-segment is 0 (off) or at least {min_seg} (a multiple of the {min_seg}-token chunk)")
        self.session_min_free_mib = int(getattr(ns, "session_min_free_mib", None) if getattr(ns, "session_min_free_mib", None) is not None
                                        else SESSION_MIN_FREE_MIB)
        self.prefix_on = False
        self._replay_rid = REPLAY_RID0
        self.pack_dir = getattr(ns, "lab_pack", None)
        pm = getattr(ns, "lab_prefill_min", None)
        self.prefill_min = 0 if pm is None else (PREFILL_NEVER if int(pm) < 0 else int(pm))
        self.dspark_path = getattr(ns, "lab_dspark", None)
        dc = getattr(ns, "lab_dspark_conf", None)
        dcu = getattr(ns, "lab_dspark_cum", None)
        db = getattr(ns, "lab_dspark_block", None)
        self.dspark_conf = 0.0 if dc is None else float(dc)
        self.dspark_cum = 0.0 if dcu is None else float(dcu)
        self.dspark_block = 0 if db is None else int(db)
        if dc is not None and (not math.isfinite(self.dspark_conf) or not 0.0 <= self.dspark_conf <= 1.0):
            raise ValueError(f"--lab-dspark-conf must be in [0, 1], got {dc}")
        if dcu is not None and (not math.isfinite(self.dspark_cum) or not 0.0 <= self.dspark_cum <= 1.0):
            raise ValueError(f"--lab-dspark-cum must be in [0, 1], got {dcu}")
        if db is not None and not 1 <= self.dspark_block <= 5:
            raise ValueError(f"--lab-dspark-block must be in 1..5, got {db}")
        if self.ds41:
            asked_mtp = getattr(ns, "lab_mtp", None)
            bad = [why for why, cond in (("--lab-pack (the 2.00 pack's directory) is required", not self.pack_dir),
                                         ("MTP (--lab-mtp > 0)", asked_mtp is not None and int(asked_mtp) > 0),
                                         ("--lab-router-fmt / --lab-shexp-fmt / --lab-decode-hifi2",
                                          self.router_fmt != 0 or self.shexp_fmt != 0 or self.decode_precision != 0),
                                         ("the Qwen expert-tier flags", self._has_qwen_tier_opts),
                                         (f"{self.users} users (D4b serves 1..{DS41_MAX_USERS})", not 1 <= self.users <= DS41_MAX_USERS),
                                         ("GDDR6 prefix slots (--lab-prefix-slots must be 0; use --lab-prefix-ram-mib)",
                                          self.prefix_slots != 0)) if cond]
            if bad:
                raise ValueError(f"DeepSeek-V4.1-Flash ({self.model_dir / DS41_WEIGHTS}): {'; '.join(bad)}")
            self.mtp_k = 0
        elif self.pack_dir or pm is not None or any(x is not None for x in (self.dspark_path, dc, dcu, db)):
            raise ValueError("--lab-pack, --lab-prefill-min and --lab-dspark* are DeepSeek's (a --lab-model holding " + DS41_WEIGHTS + ")")
        self._make_api = api
        self.api: CApi | None = None
        self.h: int | None = None
        self.replay: dict | None = None
        self.decode = "lab"

    # ---- start: open in a worker thread, so a signal during the load still interrupts the main thread (engine_protocol during_start)
    def start(self, log: Callable[[str], None]) -> dict[str, str]:
        self.api = self._make_api(self.lib_path)
        if self.ds41:
            return self._start_ds41(log)
        log(f"lab: {self.api.version} from {self.lib_path}; opening {self.model_dir} (context {self.context}, MTP-{self.mtp_k}, router "
            f"{'bf16' if self.router_fmt else 'bfp8'}, shared expert {'bfp8' if self.shexp_fmt else 'bfp4'}, decode "
            f"{'hifi2' if self.decode_precision & DEC_HIFI2 else 'lofi'}, {self.users} user{'s' if self.users > 1 else ''}"
            f"{f' ({self.users_asked} asked, at most {MAX_USERS})' if self.users != self.users_asked else ''}, prefix cache "
            f"{'off' if self.prefix_slots == 0 else ('auto' if self.prefix_slots < 0 else f'{self.prefix_slots} slots')})")
        c1 = {"users": self.users, "prefix_slots": self.prefix_slots} if (self.users != 1 or self.prefix_slots != 0) else {}
        if self.prefix_ram_mib:
            c1.update(prefix_ram_mib=self.prefix_ram_mib, prefix_spill_min=self.prefix_spill_min)
        if self.prefix_ssd_mib:
            Path(self.prefix_ssd_dir).mkdir(parents=True, exist_ok=True)
            c1.update(prefix_ssd_mib=self.prefix_ssd_mib, prefix_ssd_dir=self.prefix_ssd_dir)
        if self.prefill_segment:
            c1.update(prefill_segment=self.prefill_segment, interleave_rounds=self.interleave_rounds)
        box: dict = {}
        aborted = threading.Event()

        def run():
            if aborted.is_set():
                return
            try:
                if self._has_tier_opts:
                    box["h"] = self.api.open(str(self.model_dir), self.context, self.mtp_k, self.router_fmt, self.shexp_fmt,
                                             self.decode_precision, self.expert_budget_pct, self.expert_spares,
                                             self.adapt_every, self.adapt_swaps, self.expert_profile_path, **c1)
                else:
                    box["h"] = self.api.open(str(self.model_dir), self.context, self.mtp_k, self.router_fmt, self.shexp_fmt,
                                             self.decode_precision, **c1)
            except BaseException as e:                    # noqa: BLE001
                box["error"] = e

        t = threading.Thread(target=run, name="lab-open", daemon=True)
        t.start()
        try:
            while t.is_alive():
                t.join(0.2)
        except BaseException:
            aborted.set()
            while t.is_alive():                           # re-assert in case open cleared g_load_abort after our first signal
                self.api.abort()
                t.join(0.05)
            if "h" in box:                                # open() finished just before abort landed: close cleanly before re-raising
                self.api.close(box["h"])
            raise
        if "error" in box:
            raise box["error"]
        self.h = box["h"]
        info = self.api.info(self.h)
        log(f"lab: loaded in {info['load_s']} s (the PLE table {info['ple_table_gib']} GiB of {info['ple_format']} rows read into "
            f"{info['ple_resident']} memory in {info['ple_load_s']} s; the .ttq read ahead in {info['ttq_ahead_s']} s), "
            f"{info['dram_mib_per_chip']} MiB a chip, decode on "
            f"{info['decode_image']}, prefill clock ceiling {info['prefill_aiclk_mhz'] or 'none'}")
        if info["vocab"] != VOCAB or info.get("model", "qwen3.8-flash-next") != "qwen3.8-flash-next":
            raise LabError(f"the library opened {info.get('model')} (vocabulary {info['vocab']}), not Qwen3.8-Flash-Next ({VOCAB})")
        if int(info["users"]) != self.users:
            raise LabError(f"the library opened {info['users']} user slots, not {self.users}")
        self.prefix_on = int(info.get("prefix_snap_slots", 0) or 0) > 0
        if self.prefix_slots != 0 or self.users > 1:
            log(f"lab: {self.users} user slots; GDDR6 a chip: {info.get('wt_slots_mib', 0)} MiB weights, expert slots and user state, prefix "
                f"cache {info.get('prefix_mib', 0)} MiB ({info.get('prefix_snap_slots', 0)} snapshot slots, {info.get('prefix_kv_pages', 0)} "
                f"KV pages of 128 tokens)")
        # every greedy run of this engine (requests, the start-up replay, lab_streams, engine_speed) takes this one decode path, so
        # records it writes replay bit for bit
        self.decode = decode_path(info["decode_image"], info["mtp_k"])
        pairs = {"backend": "lab", "decode": self.decode, "lab_build": info["build"].replace(" ", "_"),
                 "lab_weights": info["weights"].split()[0],
                 "lab_context": str(info["context"]), "lab_mtp_k": str(info["mtp_k"]), "lab_users": str(info["users"]),
                 "lab_decode_image": info["decode_image"], "lab_dram_mib_per_chip": str(info["dram_mib_per_chip"]),
                 "lab_prefill_aiclk": str(info["prefill_aiclk_mhz"] or "uncapped"), "lab_load_s": str(info["load_s"]),
                 "ple_resident": info["ple_resident"], "ple_format": info["ple_format"], "ple_table_gib": str(info["ple_table_gib"]),
                 "ple_load_s": str(info["ple_load_s"]), "lab_ttq_ahead_s": str(info["ttq_ahead_s"]),
                 "users": str(info["users"]), "prefix_cache": "on" if self.prefix_on else "off",
                 "prefix_snap_slots": str(info.get("prefix_snap_slots", 0)), "prefix_kv_pages": str(info.get("prefix_kv_pages", 0)),
                 "prefix_mib": str(info.get("prefix_mib", 0)), "wt_slots_mib": str(info.get("wt_slots_mib", 0)),
                 "prefix_ram_mib": str(self.prefix_ram_mib if self.prefix_on else 0),
                 "prefix_ssd_mib": str(self.prefix_ssd_mib if self.prefix_on else 0),
                 "prefill_segment": str(self.prefill_segment), "interleave_rounds": str(self.interleave_rounds or (2 if self.prefill_segment else 0)),
                 "lab_router_fmt": "bf16" if self.router_fmt else "bfp8", "lab_shexp_fmt": "bfp8" if self.shexp_fmt else "bfp4",
                 "lab_decode_fidelity": "hifi2" if self.decode_precision & DEC_HIFI2 else "lofi"}
        ts_fn = getattr(self.api, "tier_stats", None)
        ts = ts_fn(self.h) if ts_fn is not None else None
        if ts is not None:
            pairs["lab_expert_budget_pct"] = str(ts["budget_pct"])
            pairs["lab_resident_slots"] = str(ts["resident_slots"])
            pairs["lab_host_arena_gib"] = str(ts["host_arena_gib"])
        pairs.update(self._replay(log))
        return pairs

    def _start_ds41(self, log: Callable[[str], None]) -> dict[str, str]:
        """Q-D D4a/D4b/D4c/C3: open DeepSeek-V4.1-Flash (1..4 users, hybrid DSpark, RAM/SSD prefix cache, C3 segments), then replay."""
        if self.prefix_ssd_mib:
            Path(self.prefix_ssd_dir).mkdir(parents=True, exist_ok=True)
        log(f"lab: {self.api.version} from {self.lib_path}; opening DeepSeek-V4.1-Flash {self.model_dir} with the pack {self.pack_dir} "
            f"(context {self.context}, {self.users} user{'s' if self.users > 1 else ''}, prefill from "
            f"{'never (decode only)' if self.prefill_min == PREFILL_NEVER else (self.prefill_min or 'the default')} positions"
            f"{f', dspark {self.dspark_path}' if self.dspark_path else ''}"
            f"{f', prefix RAM {self.prefix_ram_mib} MiB' if self.prefix_ram_mib else ''}"
            f"{f', SSD {self.prefix_ssd_mib} MiB' if self.prefix_ssd_mib else ''}"
            f"{f', prefill_segment {self.prefill_segment}' if self.prefill_segment else ''}"
            f"{f', adapt_every {self.adapt_every}' if self.adapt_every not in (0, ADAPT_OFF) else ''})")
        box: dict = {}

        def run():
            try:
                box["h"] = self.api.open(str(self.model_dir), self.context, 0, adapt_every=self.adapt_every, adapt_swaps=self.adapt_swaps,
                                         users=self.users, prefix_ram_mib=self.prefix_ram_mib, prefix_spill_min=self.prefix_spill_min,
                                         prefix_ssd_mib=self.prefix_ssd_mib,
                                         prefix_ssd_dir=self.prefix_ssd_dir if self.prefix_ssd_mib else None,
                                         prefill_segment=self.prefill_segment, interleave_rounds=self.interleave_rounds,
                                         pack_dir=str(self.pack_dir), prefill_min=self.prefill_min,
                                         dspark_path=str(self.dspark_path) if self.dspark_path else None,
                                         dspark_conf=self.dspark_conf, dspark_cum=self.dspark_cum, dspark_block=self.dspark_block)
            except BaseException as e:                    # noqa: BLE001
                box["error"] = e

        t = threading.Thread(target=run, name="lab-open", daemon=True)
        t.start()
        while t.is_alive():
            t.join(0.2)
        if "error" in box:
            raise box["error"]
        self.h = box["h"]
        info = self.api.info(self.h)
        if info.get("model") != "deepseek-v4.1-flash" or int(info["users"]) != self.users:
            raise LabError(f"the library opened {info.get('model')} with {info['users']} users, not DeepSeek-V4.1-Flash with {self.users}")
        self.vocab = int(info["vocab"])
        self.eos_ids = tuple(info["eos_ids"]) or EOS_IDS
        ps_fn = getattr(self.api, "prefix_stats", None)
        ps = ps_fn(self.h) if ps_fn is not None else None
        self.prefix_on = bool(ps and ps.get("ram_cap_bytes", 0) > 0) if ps is not None else bool(self.prefix_ram_mib)
        dspark_blk = int(info.get("mtp_k") or 0)
        log(f"lab: DeepSeek loaded in {info['load_s']} s, {info['dram_mib_per_chip']} MB a chip, {info['users']} user slots, "
            f"vocabulary {self.vocab}, end tokens {list(self.eos_ids)}, prefill from {info['prefill_min']} positions"
            f"{f', DSpark block {dspark_blk}' if dspark_blk else ''}"
            f"{f', prefix RAM {self.prefix_ram_mib} MiB' if self.prefix_on else ''}")
        self.decode = "ds41-dspark" if self.dspark_path else "ds41"
        pairs = {"backend": "lab", "decode": self.decode, "lab_model": info["model"], "lab_build": info["build"].replace(" ", "_"),
                 "lab_weights": info["weights"].split()[0], "lab_context": str(info["context"]), "users": str(info["users"]),
                 "lab_users": str(info["users"]), "lab_decode_image": info["decode_image"],
                 "lab_dram_mib_per_chip": str(info["dram_mib_per_chip"]),
                 "lab_load_s": str(info["load_s"]), "lab_prefill_min": str(info["prefill_min"]),
                 "prefix_cache": "on" if self.prefix_on else "off",
                 "prefix_ram_mib": str(self.prefix_ram_mib if self.prefix_on else 0),
                 "prefix_ssd_mib": str(self.prefix_ssd_mib if self.prefix_on else 0),
                 "prefill_segment": str(self.prefill_segment),
                 "interleave_rounds": str(self.interleave_rounds or (2 if self.prefill_segment else 0))}
        if info.get("mtp_k"):
            pairs["lab_dspark_block"] = str(info["mtp_k"])
        if self.adapt_every not in (0, ADAPT_OFF):
            pairs["lab_adapt_every"] = str(self.adapt_every)
            if self.adapt_swaps:
                pairs["lab_adapt_swaps"] = str(self.adapt_swaps)
        pairs.update(self._replay(log))
        return pairs

    def _replay(self, log) -> dict[str, str]:
        records = getattr(self.ns, "replay_records", None)
        if not records:
            return {"replay": "none"}
        import records_replay as RR
        gate = getattr(self.ns, "replay_gate", None) or "require"
        recs = RR.load_records(Path(records), vocab=self.vocab)          # Qwen's or DeepSeek's (Q-D D4a), from the library
        self.replay = RR.replay(lambda ids, n: self.greedy_ids(ids, n, stop_ids=()), recs, log=log)
        summary = self.replay["summary"]
        if not self.replay["gate_pass"]:
            if gate == "require":
                raise LabError(f"the startup replay did not match the gate record 96/96: {summary}")
            log(f"startup replay did NOT match 96/96 ({summary}): serving anyway, --replay-gate report")
        return RR.info_pairs(self.replay)

    def plan(self, ids: list[int]) -> int:
        """The prompt tokens the prefix cache will restore (the RESUME value); 0 with the cache off: every prompt is read in full."""
        if not self.prefix_on or not ids or self.h is None or self.api is None:
            return 0
        return self.api.plan(self.h, list(ids))

    def _check(self, ids: list[int], max_new: int) -> None:
        if self.h is None or self.api is None:
            raise LabError("the lab engine is not open")
        if not ids:
            raise ValueError("the prompt is empty")
        if max_new < 1:
            raise ValueError("max_new must be at least 1")
        if len(ids) + max_new > self.context:
            raise ValueError(f"prompt ({len(ids)}) + max_new ({max_new}) exceeds the context ({self.context})")
        bad = next((t for t in ids if not 0 <= t < self.vocab), None)
        if bad is not None:
            raise ValueError(f"token id {bad} is outside the vocabulary (0..{self.vocab - 1})")

    def generate(self, req: GenRequest, hooks: Hooks) -> GenResult:
        self._check(req.ids, req.max_new)
        sampler = sampler_of(req.sampling)
        pre = self.api.prefill(self.h, list(req.ids), req.max_new, sampler, on_progress=hooks.on_progress, should_stop=hooks.should_stop)
        reused = int(pre.reused)                          # the prefix cache's restored tokens (0 with it off, or a version 1 library)
        if FINISH.get(pre.finish) == "cancel":
            return GenResult("cancel", reused=reused)
        out = self.api.decode(self.h, self.eos_ids, on_token=hooks.on_token, should_stop=hooks.should_stop)
        finish = FINISH.get(out.finish, "length")
        return GenResult(finish, stop_token=int(out.stop_token) if finish == "stop" else None, reused=reused,
                         drafts_accepted=int(out.drafts_accepted), drafts_offered=int(out.drafts_offered))

    # ---- session files (Strata's SAVE / RESTORE <path>; Q-L C2-3, Q-D D4c): a one-user engine with the prefix cache, between requests
    def _session_ready(self) -> None:
        if self.h is None or self.api is None:
            raise SessionError("invalid", "the lab engine is not open")
        if self.users > 1:
            raise SessionError("invalid", "session files are for a one-user engine (the server sends them only then)")
        if not self.prefix_on:
            hint = "--lab-prefix-ram-mib > 0" if self.ds41 else "--lab-prefix-slots -1 or 1..48"
            raise SessionError("invalid", f"session files need the prefix cache ({hint})")

    def save_session(self, path: str) -> dict:
        self._session_ready()
        return self.api.save_session(self.h, path, self.session_min_free_mib << 20)

    def restore_session(self, path: str) -> dict:
        self._session_ready()
        if not os.path.isfile(path):
            raise SessionError("io", f"RESTORE: no file {path}")
        return self.api.restore_session(self.h, path)

    # ---- several users (engine_backend.MultiBackend; Q-L C1, C API version 2)
    def submit(self, rid: int, req: GenRequest) -> None:
        self._check(req.ids, req.max_new)
        self.api.submit(self.h, rid, list(req.ids), req.max_new, sampler_of(req.sampling), self.eos_ids)

    def cancel(self, rid: int) -> None:
        if self.h is not None and self.api is not None:
            self.api.cancel(self.h, rid)

    def step(self, on_event, wait_ms: int = STEP_WAIT_MS) -> tuple[int, int]:
        if self.h is None or self.api is None:
            raise LabError("the lab engine is not open")
        return self.api.step(self.h, on_event, wait_ms)

    def _greedy_multi(self, ids: list[int], max_new: int, stop_ids: tuple[int, ...]) -> tuple[list[int], str, int | None]:
        """greedy_ids on a multi-user engine (its one-user calls are not allowed there): one request through submit and step."""
        rid = self._replay_rid
        self._replay_rid += 1
        self.api.submit(self.h, rid, list(ids), max_new, None, tuple(stop_ids))
        toks: list[int] = []
        end: list[StepEvent] = []

        def on_event(ev: StepEvent) -> None:
            if ev.rid != rid:
                return
            if ev.kind == "token":
                toks.append(ev.token)
            elif ev.kind == "done":
                end.append(ev)

        while not end:
            self.api.step(self.h, on_event, STEP_WAIT_MS)
        return toks, end[0].finish, end[0].stop_token

    def greedy_ids(self, ids: list[int], max_new: int, stop_ids: tuple[int, ...] | None = None) -> tuple[list[int], str, int | None]:
        stop_ids = self.eos_ids if stop_ids is None else stop_ids
        """One greedy stream outside the protocol (the start-up replay, its stops off): tokens, finish and the stop token."""
        self._check(ids, max_new)
        if self.users > 1:
            return self._greedy_multi(ids, max_new, stop_ids)
        toks: list[int] = []
        pre = self.api.prefill(self.h, list(ids), max_new, None)
        if FINISH.get(pre.finish) == "cancel":
            return toks, "cancel", None
        out = self.api.decode(self.h, tuple(stop_ids), on_token=toks.append)
        finish = FINISH.get(out.finish, "length")
        return toks, finish, int(out.stop_token) if finish == "stop" else None

    def close(self) -> list[str] | None:
        if self.api is None:
            return None
        h, self.h = self.h, None
        ps_fn = getattr(self.api, "prefix_stats", None)
        ps = ps_fn(h) if (ps_fn is not None and h is not None) else None
        if ps is not None and ps.get("ram_cap_bytes"):
            print(f"lab: prefix tiers: GDDR6 {ps['gddr_used']}/{ps['gddr_slots']} slots, {ps['gddr_evictions']} evictions; RAM "
                  f"{ps['ram_entries']} entries {ps['ram_bytes'] / 2**20:.0f} MiB of {ps['ram_cap_bytes'] / 2**20:.0f}; {ps['spills']} kept "
                  f"({ps['spill_bytes'] / 2**20:.0f} MiB, {ps['spill_ms']:.0f} ms), {ps['restores']} written back "
                  f"({ps['restore_bytes'] / 2**20:.0f} MiB, {ps['restore_ms']:.0f} ms), {ps['dropped']} dropped, {ps['too_short']} too short"
                  + (f"; SSD {ps['ssd_entries']} entries {ps['ssd_bytes'] / 2**20:.0f} MiB of {ps['ssd_cap_bytes'] / 2**20:.0f}, {ps['ssd_stored']} "
                     f"stored ({ps['ssd_store_ms']:.0f} ms), {ps['ssd_loaded']} read back ({ps['ssd_load_ms']:.0f} ms), {ps['ssd_dropped']} dropped, "
                     f"{ps['ssd_failed']} failed" if ps.get("ssd_cap_bytes") else ""),
                  file=sys.stderr, flush=True)
        err = self.api.close(h)
        return [err] if err else None
