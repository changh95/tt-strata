"""The tt-lab backend (`--backend lab`; milestone Q-L item A2, docs/tt/ttlab-eval.md §9): tt-lab's serving engine (UnifiedEngine) behind
Strata's protocol, through the C API of tt/lab/capi (libstrata_lab.so) over ctypes. Standard library only.

- One user slot. Every request starts at position 0 (tt-lab's prefix cache is off: plan() is always 0, no RESUME).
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
import threading
from pathlib import Path
from typing import Callable

from engine_backend import GenRequest, GenResult, Hooks, Sampling

HERE = Path(__file__).resolve().parent
LIB_ENV = "STRATA_LAB_LIB"
LIB_DEFAULT = HERE.parent / "lab" / "extra_code" / "qwen38_flash_next_regen" / "_out" / "libstrata_lab.so"
MODEL_SUBDIR = Path("external") / "tt-lab" / "Qwen3.8-Flash-Next-QB2-ttq-f7b1d598"      # tt-lab's own .ttq weights, in the data dir
API_VERSION = 1
DEFAULT_CONTEXT = 131072
DEFAULT_MTP = 4
VOCAB = 248320
EOS_IDS = (248046, 248044)            # <|im_end|>, <|endoftext|> (tt-lab src/qwen38_hf_tok.h:23-25; engine_demo.EOS_IDS)
POLL_MS = 100                         # should_stop at least this often during decode

OK, EINVAL, EFATAL, EABORTED, ESTATE = 0, 1, 2, 3, 4
FINISH = {0: "length", 1: "stop", 2: "cancel"}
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
                ("expert_profile_path", ctypes.c_char_p)]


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
                ("ple_format", ctypes.c_char * 8), ("ttq_ahead_s", ctypes.c_double)]


class Sampler(ctypes.Structure):
    _fields_ = [("temperature", ctypes.c_float), ("top_k", ctypes.c_int32), ("top_p", ctypes.c_float), ("min_p", ctypes.c_float),
                ("repetition_penalty", ctypes.c_float), ("presence_penalty", ctypes.c_float), ("frequency_penalty", ctypes.c_float),
                ("seed", ctypes.c_uint64)]


class Result(ctypes.Structure):
    _fields_ = [("finish", ctypes.c_uint32), ("stop_token", ctypes.c_int32), ("generated", ctypes.c_uint32),
                ("drafts_accepted", ctypes.c_uint32), ("drafts_offered", ctypes.c_uint32), ("prompt_ms", ctypes.c_double),
                ("decode_ms", ctypes.c_double)]


PROGRESS_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32)
TOKEN_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int32)
STOP_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)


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
        if api != API_VERSION:
            raise LabError(f"{self.path}: C API version {api}, this backend speaks {API_VERSION}")
        self.lib = lib
        self.version = lib.strata_lab_version().decode("utf-8", "replace")

    def open(self, model_dir: str, context: int, mtp_k: int, router_fmt: int = 0, shexp_fmt: int = 0,
             decode_precision: int = 0, expert_budget_pct: int = 0, expert_spares: int = 0,
             adapt_every: int = 0, adapt_swaps: int = 0, expert_profile_path: str | None = None) -> int:
        prof = expert_profile_path.encode() if expert_profile_path else None
        opts = Opts(ctypes.sizeof(Opts), context, mtp_k, router_fmt, shexp_fmt, decode_precision,
                    expert_budget_pct, expert_spares, adapt_every, adapt_swaps, prof)
        h = ctypes.c_void_p()
        err = ctypes.create_string_buffer(ERR_LEN)
        raise_for(self.lib.strata_lab_open(model_dir.encode(), ctypes.byref(opts), ctypes.byref(h), err, ERR_LEN), err, "open")
        if not h.value:
            raise LabError("open: no engine handle")
        return h.value

    def abort(self) -> None:
        self.lib.strata_lab_abort()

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
                "ttq_ahead_s": round(out.ttq_ahead_s, 1)}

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
        self._has_tier_opts = any(x is not None for x in (b, sp, ae, asw, self.expert_profile_path))
        self.lib_path = Path(getattr(ns, "lab_lib", None) or os.environ.get(LIB_ENV) or LIB_DEFAULT)
        model = getattr(ns, "lab_model", None)
        if not model:
            import paths
            model = paths.DATA / MODEL_SUBDIR
        self.model_dir = Path(model)
        self._make_api = api
        self.api: CApi | None = None
        self.h: int | None = None
        self.replay: dict | None = None
        self.decode = "lab"

    # ---- start: open in a worker thread, so a signal during the load still interrupts the main thread (engine_protocol during_start)
    def start(self, log: Callable[[str], None]) -> dict[str, str]:
        self.api = self._make_api(self.lib_path)
        log(f"lab: {self.api.version} from {self.lib_path}; opening {self.model_dir} (context {self.context}, MTP-{self.mtp_k}, router "
            f"{'bf16' if self.router_fmt else 'bfp8'}, shared expert {'bfp8' if self.shexp_fmt else 'bfp4'}, decode "
            f"{'hifi2' if self.decode_precision & DEC_HIFI2 else 'lofi'})")
        box: dict = {}
        aborted = threading.Event()

        def run():
            if aborted.is_set():
                return
            try:
                if self._has_tier_opts:
                    box["h"] = self.api.open(str(self.model_dir), self.context, self.mtp_k, self.router_fmt, self.shexp_fmt,
                                             self.decode_precision, self.expert_budget_pct, self.expert_spares,
                                             self.adapt_every, self.adapt_swaps, self.expert_profile_path)
                else:
                    box["h"] = self.api.open(str(self.model_dir), self.context, self.mtp_k, self.router_fmt, self.shexp_fmt,
                                             self.decode_precision)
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
        if info["vocab"] != VOCAB:
            raise LabError(f"the library's vocabulary is {info['vocab']}, not {VOCAB}")
        # every greedy run of this engine (requests, the start-up replay, lab_streams, engine_speed) takes this one decode path, so
        # records it writes replay bit for bit
        self.decode = decode_path(info["decode_image"], info["mtp_k"])
        pairs = {"backend": "lab", "decode": self.decode, "lab_build": info["build"].replace(" ", "_"),
                 "lab_weights": info["weights"].split()[0],
                 "lab_context": str(info["context"]), "lab_mtp_k": str(info["mtp_k"]), "lab_users": str(info["users"]),
                 "lab_decode_image": info["decode_image"], "lab_dram_mib_per_chip": str(info["dram_mib_per_chip"]),
                 "lab_prefill_aiclk": str(info["prefill_aiclk_mhz"] or "uncapped"), "lab_load_s": str(info["load_s"]),
                 "ple_resident": info["ple_resident"], "ple_format": info["ple_format"], "ple_table_gib": str(info["ple_table_gib"]),
                 "ple_load_s": str(info["ple_load_s"]), "lab_ttq_ahead_s": str(info["ttq_ahead_s"]), "prefix_cache": "off",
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

    def _replay(self, log) -> dict[str, str]:
        records = getattr(self.ns, "replay_records", None)
        if not records:
            return {"replay": "none"}
        import records_replay as RR
        gate = getattr(self.ns, "replay_gate", None) or "require"
        recs = RR.load_records(Path(records))
        self.replay = RR.replay(lambda ids, n: self.greedy_ids(ids, n, stop_ids=()), recs, log=log)
        summary = self.replay["summary"]
        if not self.replay["gate_pass"]:
            if gate == "require":
                raise LabError(f"the startup replay did not match the gate record 96/96: {summary}")
            log(f"startup replay did NOT match 96/96 ({summary}): serving anyway, --replay-gate report")
        return RR.info_pairs(self.replay)

    def plan(self, ids: list[int]) -> int:
        return 0                                          # tt-lab's prefix cache is off: every prompt is read in full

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
        if FINISH.get(pre.finish) == "cancel":
            return GenResult("cancel")
        out = self.api.decode(self.h, EOS_IDS, on_token=hooks.on_token, should_stop=hooks.should_stop)
        finish = FINISH.get(out.finish, "length")
        return GenResult(finish, stop_token=int(out.stop_token) if finish == "stop" else None, reused=0,
                         drafts_accepted=int(out.drafts_accepted), drafts_offered=int(out.drafts_offered))

    def greedy_ids(self, ids: list[int], max_new: int, stop_ids: tuple[int, ...] = EOS_IDS) -> tuple[list[int], str, int | None]:
        """One greedy stream outside the protocol (the start-up replay, its stops off): tokens, finish and the stop token."""
        self._check(ids, max_new)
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
        err = self.api.close(h)
        return [err] if err else None
