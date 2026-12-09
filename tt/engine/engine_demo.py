"""The `demo` backend: the upstream demo's resident session on the 4-chip mesh of the host's profile, driven in-process (ADR-015, ADR-017, docs/tt/engine.md).

The recipe is the demo server's `main()` (`tools/qwen38_chat_server.py:2277-2985`) cut down to text only: no HTTP server, no vision tower, no lanes.
MTP (`--mtp K`, ADR-018) and prefill slabs (`--prefill-slab ROWS`) are the demo server's own options, wired as it wires them (`chain_options`).
It ran on the Galaxy's 1x4 line in M1 (2026-11-12, docs/progress.md). Everything that needs ttnn lives in `DeviceRuntime`, so the rest of this module
(sampling and finish mapping, RESUME, stop token, progress hook wiring, error classes) is tested device-free with an injected runtime and a fake session.

The profile is one of the demo's public profiles (`tt/engine/host_profiles.py`); `engine_main.demo_environment` sets TT_VISIBLE_DEVICES and the mesh graph
descriptor before ttnn is imported. There is no lease (ADR-017): one device process at a time.

`--decode resident` (P1 R6, docs/tt/resident-r6-handoff.md section 8, `engine_resident.py`): the demo prefills (`prefill_external`) and the resident
engine (tt/resident) decodes on the same mesh. It is built in construct_chain's warm hook, before the demo's captures, and captures its own trace after them.
"""
from __future__ import annotations

import importlib
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import engine_fabric
import engine_resident
from engine_backend import GenRequest, GenResult, Hooks, Sampling

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import paths  # noqa: E402

PKG = paths.DEMO_PKG
TT_METAL = paths.TT_METAL
VOCAB = 248320                                  # token ids the session accepts (checks in Qwen38ChatSession.complete)
EOS_IDS = (248046, 248044)                      # <|im_end|>, <|endoftext|> (chat.py:33): the session's own default, kept explicit
GUARDED_ENV = ("TT_METAL_DEVICE_PROFILER", "TT_METAL_PROFILER_CPP_POST_PROCESS", "TTNN_OP_PROFILER")     # the demo refuses to start with these set
MTP_ENV = ("QWEN38_MTP_SAMPLED", "QWEN38_MTP_PLE_EARLY", "QWEN38_MTP_DRAFTS_PER_REQUEST", "QWEN38_MTP_MOE_ROWS")


class DemoStartupError(RuntimeError):
    pass


def bf4_root(cache_root: Path, quant_store) -> Path:
    """The routed-expert cache root: one per quantizer id (the store directory's name), `bf4-experts` for the checkpoint's own weights. The demo's cache key does not contain the weights (ADR-016)."""
    return Path(cache_root) / "caches" / ("bf4-experts" if not quant_store else f"bf4-experts-{Path(quant_store).name}")


def weights_source(ns, pack_identity: Callable[[], str] | None = None) -> str | None:
    """The id of the weights when they are not the checkpoint's own: a quantized store's directory name (ADR-016) or `pack-<tier>-<id>` for a
    Strata pack (tt/quant/pack_source.py, P1 stage 2). It names the BF4 cache root and is appended to the component and model-I/O cache label,
    because the demo's cache keys do not contain the weights (`bf4.py:615-632`, `builder.py:825`)."""
    store, pack = getattr(ns, "quant_store", None), getattr(ns, "pack", None)
    if store and pack:
        raise DemoStartupError("--quant-store and --pack are two weight sources; give one")
    if pack:
        return f"pack-{getattr(ns, 'pack_tier', None) or 'Q2_0'}-{pack_identity() if pack_identity else 'unknown'}"
    return Path(store).name if store else None


def cache_label(ns, source: str | None) -> str:
    return f"c{ns.allocated_context}-{ns.hardware_profile}" + (f"-{source}" if source else "")


def chain_options(ns) -> dict:
    """`construct_chain` keyword arguments and the mesh's command queues, as the demo server derives them from `--mtp`, `--prefill-slab` and
    `--sampling` (`tools/qwen38_chat_server.py:172-186, 2345, 2373, 2541, 2639-2654`): the engine always samples (`sampling=True`); an MTP chain
    samples on the host (the device sampler is refused with MTP), captures the split verify for sampled requests (`mtp_sampled`), and opens a
    second command queue for the early PLE read (`mtp_ple_early`)."""
    mtp = getattr(ns, "mtp", None)
    slab = getattr(ns, "prefill_slab", None)
    mode = decode_mode(ns)
    if mode == "resident-mtp":  # (P1 R7: the chain's MTP for its prefill's slab pass — the MTP layer's caches the resident's draft reads)
        if mtp is not None:
            raise DemoStartupError("--decode resident-mtp opens the chain's MTP itself: no --mtp")
        mtp = engine_resident.MTP_CHAIN_DRAFTS
    elif engine_resident.builds_resident(mode) and mtp is not None:
        raise DemoStartupError(f"--decode {mode} runs without MTP (resident-mtp decodes with the MTP layer)")
    return {
        "command_queues": 2 if mtp is not None else 1,
        "chain": dict(chunked_prefill=True, sampling=True, bf4_stage_limit=None, long_chunks=True, slab_rows=slab, mtp=mtp, mtp_gdn_anchor="off",
                      device_sampler=mtp is None, mtp_sampled=mtp is not None, mtp_device_accept=False, mtp_ple_early=mtp is not None),
    }


def prefill_moe_info(environ=os.environ, modules=sys.modules) -> dict[str, str]:
    """INFO pairs of the prefill slabs' MoE: `prefill_moe` = the QWEN38_SLAB_MOE function or "demo"; with tt-strata's slab MoE also its calls
    so far (the warm passes and the slab captures: 0 would mean the hook never ran) and the forms it built (tt/slab/moe.py STATS)."""
    entry = environ.get("QWEN38_SLAB_MOE") or "demo"
    out = {"prefill_moe": entry}
    if environ.get("QWEN38_SLAB_MOE_CHUNKS") == "1":           # the column-split layout: the 32- and 128-row forms take the hook too
        out["prefill_moe_chunks"] = "on"
    slab = modules.get("slab.moe")
    if entry != "demo" and slab is not None and hasattr(slab, "STATS"):
        out["prefill_moe_calls"] = str(slab.STATS["calls"])
        out["prefill_moe_forms"] = "/".join(str(r) for r in slab.STATS["forms"]) or "none"
        out["prefill_moe_overflows"] = str(slab.STATS.get("overflows", 0))
    if entry != "demo":
        # B'1's L1 contribution store (--prefill-moe-store): its KB a bank, and each form's row tiles in L1 (tt/slab/moe.py STORE_VIEWS,
        # one per form at its first store: the warm passes fill it before READY)
        out["prefill_moe_store"] = environ.get("STRATA_SLAB_MOE_STORE_KB") or "off"
        views = getattr(slab, "STORE_VIEWS", None) if slab is not None else None
        if views:
            out["prefill_moe_store_n"] = "/".join(f"{v['rows']}:{v['n']}" for v in sorted(views, key=lambda v: v["rows"]))
    return out


def prefill_qsa_info(environ=os.environ, modules=sys.modules) -> dict[str, str]:
    """INFO pairs of the prefill slabs' QSA attention: `prefill_qsa` = the QWEN38_SLAB_QSA function or "demo"; with tt-strata's union-tile
    kernel also its calls so far (0 would mean the hook never ran), the slab forms it built, and the calls that read block ids (the
    blocks select, --prefill-indexer blocks; tt/slab/qsa.py STATS)."""
    entry = environ.get("QWEN38_SLAB_QSA") or "demo"
    out = {"prefill_qsa": entry}
    slab = modules.get("slab.qsa")
    if entry != "demo" and slab is not None and hasattr(slab, "STATS"):
        out["prefill_qsa_calls"] = str(slab.STATS["calls"])
        out["prefill_qsa_forms"] = "/".join(str(r) for r in slab.STATS["forms"]) or "none"
        out["prefill_qsa_l1_queries"] = str(slab.STATS.get("l1_queries", 0))
        if "blocks" in slab.STATS:
            out["prefill_qsa_blocks"] = str(slab.STATS["blocks"])
        if "split" in slab.STATS:                    # --qsa-split: the calls that took the split (tt/slab/qsa_split.py)
            out["prefill_qsa_split"] = str(slab.STATS["split"])
    return out


def prefill_ple_info(environ=os.environ, modules=sys.modules) -> dict[str, str]:
    """INFO pairs of the PLE layer's slab pass: `prefill_ple` = the QWEN38_SLAB_PLE function or "demo"; with tt-strata's one pass also
    its calls so far (0 would mean the hook never ran), the slab forms it saw and the gammas it used (tt/slab/ple.py STATS: "reference",
    each branch its own gamma, is serving's; the demo's prefill gives all four branches branch 0's)."""
    entry = environ.get("QWEN38_SLAB_PLE") or "demo"
    out = {"prefill_ple": entry}
    if environ.get("QWEN38_SLAB_PLE_CHUNK"):                      # --prefill-ple every: the chunk forms' PLE too
        out["prefill_ple_chunks"] = environ["QWEN38_SLAB_PLE_CHUNK"]
    slab = modules.get("slab.ple")
    if entry != "demo" and slab is not None and hasattr(slab, "STATS"):
        out["prefill_ple_calls"] = str(slab.STATS["calls"])
        out["prefill_ple_forms"] = "/".join(str(r) for r in slab.STATS["forms"]) or "none"
        out["prefill_ple_gamma"] = "/".join(slab.STATS.get("gammas", [])) or "none"
    return out


def prefill_gr_info(environ=os.environ, modules=sys.modules) -> dict[str, str]:
    """INFO pairs of the prefill slabs' gated residual: `prefill_gr` = the QWEN38_SLAB_GR object or "demo"; with tt-strata's kernels
    also the reads and writes so far (0 would mean the hook never ran) and the slab forms it built (tt/slab/gr.py STATS)."""
    entry = environ.get("QWEN38_SLAB_GR") or "demo"
    out = {"prefill_gr": entry}
    slab = modules.get("slab.gr")
    if entry != "demo" and slab is not None and hasattr(slab, "STATS"):
        out["prefill_gr_reads"] = str(slab.STATS["reads"])
        out["prefill_gr_writes"] = str(slab.STATS["writes"])
        out["prefill_gr_forms"] = "/".join(str(r) for r in slab.STATS["forms"]) or "none"
        out["prefill_gr_partials"] = str(getattr(slab, "PARTIALS", "gather"))
    return out


def prefill_gdn_info(environ=os.environ, modules=sys.modules) -> dict[str, str]:
    """INFO pairs of the prefill slabs' GDN body: `prefill_gdn` = the QWEN38_SLAB_GDN object or "demo"; with tt-strata's programs also
    the slab bodies so far (0 would mean the hook never ran), the padded ones among them and the slab forms (tt/slab/gdn.py STATS);
    `gdn_softplus` = tree when the demo's fused GDN programs run the tree's softplus (QWEN38_GDN_TREE_SOFTPLUS=1), else demo."""
    entry = environ.get("QWEN38_SLAB_GDN") or "demo"
    out = {"prefill_gdn": entry, "gdn_softplus": "tree" if (environ.get("QWEN38_GDN_TREE_SOFTPLUS") or "").strip() == "1" else "demo"}
    slab = modules.get("slab.gdn")
    if entry != "demo" and slab is not None and hasattr(slab, "STATS"):
        out["prefill_gdn_calls"] = str(slab.STATS["calls"])
        out["prefill_gdn_padded_calls"] = str(slab.STATS["padded_calls"])
        out["prefill_gdn_forms"] = "/".join(str(r) for r in sorted(slab.STATS["forms"])) or "none"
    return out


def prefill_plan_info(environ=os.environ) -> dict[str, str]:
    """INFO pairs of the prefill plan (docs/tt/prefill-tail-fold.md): `prefill_costs` = "demo" or the measured table it was given,
    `prefill_tail` = chunk or fold."""
    return {"prefill_costs": "measured" if environ.get("QWEN38_PREFILL_COSTS") else "demo",
            "prefill_tail": environ.get("QWEN38_SLAB_TAIL") or "chunk"}


def prefill_indexer_info(environ=os.environ, modules=sys.modules) -> dict[str, str]:
    """INFO pairs of the prefill slabs' QSA block selection: `prefill_indexer` = the QWEN38_SLAB_INDEXER function or "demo"; with
    tt-strata's also the calls so far (0 would mean the hook never ran), the slab forms it took, its form (tt/slab/indexer.py FORM),
    the slabs it left to the demo's own selection, and the selections returned in the compact form (block ids, sparse_blocks;
    tt/slab/indexer.py STATS)."""
    entry = environ.get("QWEN38_SLAB_INDEXER") or "demo"
    out = {"prefill_indexer": entry}
    slab = modules.get("slab.indexer")
    if entry != "demo" and slab is not None and hasattr(slab, "STATS"):
        out["prefill_indexer_calls"] = str(slab.STATS["calls"])
        out["prefill_indexer_forms"] = "/".join(str(r) for r in slab.STATS["forms"]) or "none"
        out["prefill_indexer_form"] = str(slab.STATS.get("form", ""))
        out["prefill_indexer_fallbacks"] = str(slab.STATS.get("fallbacks", 0))
        if "compact" in slab.STATS:
            out["prefill_indexer_compact"] = str(slab.STATS["compact"])
    return out


def slab_moe(environ=os.environ, modules=sys.modules):
    """tt/slab/moe.py when the demo's slabs take their MoE from it (the engine's --prefill-moe slab) and it has been loaded, else None."""
    if not (environ.get("QWEN38_SLAB_MOE") or "").startswith("slab.moe:"):
        return None
    return modules.get("slab.moe")


def check_prefill_moe(raise_new: bool = True, environ=os.environ, modules=sys.modules) -> None:
    """The slab MoE's sticky dispatch overflow counts (tt/slab/moe.py check_overflows): after each prefill, a new overflow raises
    SlabMoeOverflow before any token of the request is sent; after the warm passes (raise_new False) the count is only recorded."""
    slab = slab_moe(environ, modules)
    if slab is not None and hasattr(slab, "check_overflows"):
        slab.check_overflows(raise_new)


def is_moe_overflow(error: BaseException, modules=sys.modules) -> bool:
    slab = modules.get("slab.moe")
    return slab is not None and isinstance(error, getattr(slab, "SlabMoeOverflow", ()))


def decode_mode(ns) -> str:
    """`--decode`: "demo" (the demo's own decode traces), "resident" (the resident engine decodes, R6) or "resident-idle" (built, unused)."""
    mode = getattr(ns, "decode", None) or "demo"
    if mode not in engine_resident.DECODE_MODES:
        raise DemoStartupError(f"--decode must be one of {engine_resident.DECODE_MODES}, got {mode!r}")
    return mode


def replay_gate_mode(ns) -> str:
    """`--replay-gate`, or its default: "require" for the demo decode; "report" for the resident decode, whose greedy tokens are not the demo's
    bit for bit (R5: about 95% agreement), until records made on the resident path exist."""
    return getattr(ns, "replay_gate", None) or ("report" if engine_resident.decodes_resident(decode_mode(ns)) else "require")


def draft_counts(completion, depth: int | None) -> tuple[int, int]:
    """(accepted, offered) draft tokens of one request from the session's per-request MTP summary (`Qwen38ChatCompletion.mtp`,
    `qwen38_chat_session.py:645-646, 1911-1925`): offered = passes x depth. (0, 0) without MTP or for a request that took the 1-row loop."""
    m = getattr(completion, "mtp", None)
    if not m or not depth:
        return 0, 0
    return int(m.get("accepted_drafts") or 0), int(m.get("passes") or 0) * int(depth)


TOP_K_MAX = 32                     # the demo's device sampler (ttnn/sampling.py:37)


def to_demo_sampling(s: Sampling | None, modules, log: Callable[[str], None] | None = None) -> object | None:
    """Our Sampling -> the demo's Qwen38SamplingRequest (None = greedy). `penalty_last_n` has no counterpart: the demo penalizes over its own history."""
    if s is None:
        return None
    top_k = s.top_k
    if top_k <= 0 or top_k > TOP_K_MAX:
        if log is not None:
            log(f"top_k={top_k} clamped to {TOP_K_MAX} (the demo device sampler's limit)")
        top_k = TOP_K_MAX
    seed = s.seed if s.seed is not None else int.from_bytes(os.urandom(8), "big") % modules.MAX_SEED
    params = modules.Parameters(temperature=s.temperature, top_p=s.top_p, top_k=top_k, presence_penalty=s.penalty_present, seed=seed,
                                min_p=s.min_p, frequency_penalty=s.penalty_freq, repetition_penalty=s.penalty_repeat)
    return modules.Request(params)


class DemoBackend:
    vocab = VOCAB

    def __init__(self, ns, runtime=None):
        self.ns = ns
        self.runtime = runtime or DeviceRuntime(ns)
        self.context = ns.allocated_context - 64          # Qwen38ResidentContext: usable context = allocated - 64 (ttnn/builder.py:120, 167)
        self.session = None
        self._opened = None
        self._unclean = False
        self.decode = decode_mode(ns)
        # ADR-018: requests draft with MTP when the chain has it; the start-up replay never does (resident-mtp: the demo decode's requests too)
        self.speculative = getattr(ns, "mtp", None) is not None or self.decode == "resident-mtp"
        self.flow = None                                               # engine_resident.ResidentFlow with --decode resident
        self.fallbacks = 0                                             # --decode resident: requests that decoded on the demo's traces (min_p, penalties)
        self._log: Callable[[str], None] = lambda m: None

    # ---- Backend interface
    def start(self, log: Callable[[str], None]) -> dict[str, str]:
        t0 = time.monotonic()
        self._log = log
        self._opened = self.runtime.open(log)
        self.session = self._opened.session
        self.flow = getattr(self._opened, "flow", None)
        self.resident = getattr(self._opened, "resident", None)       # also with resident-idle (built, unused): tt/tools/r6_check.py --handoff
        if (self.flow is not None) != engine_resident.decodes_resident(self.decode):
            raise DemoStartupError(f"--decode {self.decode}: the runtime {'built' if self.flow is not None else 'did not build'} the resident decode")
        self.context = int(self.session.context_limit)
        replay = self._opened.replay
        if replay is not None and not replay["gate_pass"]:
            if replay_gate_mode(self.ns) == "require":
                raise DemoStartupError(f"the startup replay did not match 96/96: {replay.get('summary')}")
            log(f"startup replay did NOT match 96/96 ({replay.get('summary')}): serving anyway, --replay-gate report")
        info = {"backend": "demo", "ctx": self.context, "mesh": "1x4", "startup_s": f"{time.monotonic() - t0:.0f}"}
        info.update(self._opened.info)
        return info

    def plan(self, ids: list[int]) -> int:
        if engine_resident.decodes_resident(self.decode):
            return 0                                        # prefix reuse with the resident decode is R6 8.8 (later): every request prefills whole
        n, _kind = self.session.reusable_prefix(ids)
        return int(n)

    def generate(self, req: GenRequest, hooks: Hooks) -> GenResult:
        if req.max_new < 1:
            raise ValueError("max_new must be at least 1")
        if engine_resident.decodes_resident(self.decode):
            if not engine_resident.needs_demo_decode(req.sampling, samples=bool(getattr(self.flow.resident, "samples", False))):
                return self._generate_resident(req, hooks)
            self.fallbacks += 1
            self._log(f"decode={self.decode}: a sampled request the resident does not draw: it decodes on the demo's own traces (resident_fallbacks={self.fallbacks})")
            self.session.reset()                            # no reuse (plan() announced none) and the demo's own hand-off
        sampling = to_demo_sampling(req.sampling, self.runtime.sampling_modules(), log=self._log)
        s = self.session
        s.progress = hooks.on_progress                      # called after every prefill chunk by the EngineSession override
        try:
            c = s.complete(req.ids, req.max_new, stop_ids=EOS_IDS, on_token=hooks.on_token, should_stop=hooks.should_stop, sampling=sampling,
                           speculative=self.speculative)
        except BaseException as e:
            if is_moe_overflow(e):
                self._recover_from_overflow(e)
            else:
                self._unclean = bool(getattr(s, "poisoned", True))
            raise
        finally:
            s.progress = None
        reused = int(c.prefix_reused)
        accepted, offered = draft_counts(c, getattr(self.ns, "mtp", None))
        drafts = dict(reused=reused, drafts_accepted=accepted, drafts_offered=offered)
        if c.finish_reason == "stop":
            return GenResult("stop", stop_token=int(c.token_ids[-1]), **drafts)        # the session returns the stop token but does not call on_token for it
        if c.finish_reason == "length":
            return GenResult("length", **drafts)
        if c.finish_reason == "error":
            self._unclean = True
            raise RuntimeError(f"the model produced token id {c.token_ids[-1] if c.token_ids else '?'}, outside the tokenizer")
        return GenResult("cancel", **drafts)                 # should_stop answered "cancel" or "quit"

    def _generate_resident(self, req: GenRequest, hooks: Hooks) -> GenResult:
        flow, s = self.flow, self.session
        s.progress = hooks.on_progress                      # the EngineSession override reports every prefill chunk
        try:
            r = flow.run(req.ids, req.max_new, stop_ids=EOS_IDS, on_token=hooks.on_token, should_stop=hooks.should_stop,
                         sampling=engine_resident.resident_sampling(req.sampling), on_progress=hooks.on_progress)
        except BaseException as e:
            if is_moe_overflow(e):
                self._recover_from_overflow(e)
            else:
                self._unclean = flow.unclean or bool(getattr(s, "poisoned", False))
            raise
        finally:
            s.progress = None
        drafts = dict(drafts_accepted=int(r.drafts[0]), drafts_offered=int(r.drafts[1])) if r.drafts else {}  # (resident-mtp)
        if r.finish == "stop":
            return GenResult("stop", stop_token=r.stop_token, **drafts)
        return GenResult(r.finish, **drafts)

    def after_request(self) -> None:
        """the work a request leaves for after its DONE (engine_protocol calls it): the resident flow's reset of the demo session (C2,
        RESIDENT_RESET=after). A failure leaves the engine unclean and goes on (fatal there)."""
        if self.flow is None:
            return
        try:
            self.flow.finish_request()
        except BaseException:
            self._unclean = True
            raise

    def _recover_from_overflow(self, error: BaseException) -> None:
        """A slab MoE dispatch overflow is found after the prefill, before any token: the device ran every program to its end, only this
        prompt's state is wrong. The demo marked the session poisoned (any error does); it is reset to position 0 and serves the next
        request, and this one fails. A reset that fails leaves the engine unclean."""
        s = self.session
        self._log(f"prefill_moe: {error}: the request fails, the session is reset")
        try:
            s.poisoned = False
            s.reset()
            if self.flow is not None:
                self.flow.unclean = False
        except BaseException:
            s.poisoned = True
            self._unclean = True
            raise

    def close(self) -> list[str]:
        """Closes the mesh; returns the cleanup errors (the protocol layer turns them into a non-zero exit: a mesh that did not close cleanly is an incident)."""
        errors: list[str] = []
        if self._opened is not None:
            errors = list(self._opened.close(uncertain=self._unclean or bool(getattr(self.session, "poisoned", False))) or [])
            self._opened = None
        return errors


class _Opened:
    def __init__(self, session, close, info, replay, flow=None, resident=None):
        self.session, self.close, self.info, self.replay, self.flow, self.resident = session, close, info, replay, flow, resident


class DeviceRuntime:
    """Everything that needs ttnn and the chips. `open` returns an _Opened (session, close(uncertain=...), INFO pairs, replay result)."""

    def __init__(self, ns):
        self.ns = ns
        self._modules = None

    def sampling_modules(self):
        if self._modules is None:
            samp = importlib.import_module(f"{PKG}.ttnn.sampling")
            self._modules = SimpleNamespace(Parameters=samp.Qwen38SamplingParameters, MAX_SEED=samp.MAX_SEED,
                                            Request=importlib.import_module(f"{PKG}.tools.qwen38_sampling").Qwen38SamplingRequest)
        return self._modules

    def _check_env(self):
        if os.environ.get("TT_METAL_TRACE_ALLOC_TRACKING") != "1":
            raise DemoStartupError("TT_METAL_TRACE_ALLOC_TRACKING=1 must be set before ttnn is imported (the demo refuses to start without it)")
        guarded = MTP_ENV if os.environ.get("STRATA_ENGINE_PROFILE") == "1" else GUARDED_ENV + MTP_ENV     # tt/tools/decode_profile.py only: never set by a run-config
        bad = [k for k in guarded if os.environ.get(k)]
        if bad or os.environ.get("QWEN38_MTP_DEVICE_ACCEPT", "0") not in ("", "0"):
            raise DemoStartupError(f"the demo refuses these variables: {bad}")
        if not os.environ.get("TT_VISIBLE_DEVICES") or not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
            raise DemoStartupError("TT_VISIBLE_DEVICES and TT_MESH_GRAPH_DESC_PATH must be the profile's before ttnn is imported (engine_main.demo_environment sets them)")
        if "ttnn" in sys.modules:
            raise DemoStartupError("ttnn was imported before the environment was set: it reads TT_METAL_* once, at import, so the operation timeout and the cache paths would be ignored")

    def open(self, log: Callable[[str], None]) -> _Opened:
        ns = self.ns
        self._check_env()
        if str(TT_METAL) not in sys.path:
            sys.path.insert(0, str(TT_METAL))
        import ttnn                                                                   # noqa: F401  (the checkout's own build; admit_runtime verifies it)
        m = lambda name: importlib.import_module(f"{PKG}.{name}")                     # noqa: E731
        resident_cls = None
        mode = decode_mode(ns)
        if engine_resident.builds_resident(mode):                                     # after the environment (engine_main.demo_environment): the resident reads it at import
            want = engine_resident.resident_env(getattr(ns, "resident_kcb_kb", None) or engine_resident.default_kcb_kb(mode), mode=mode,
                                                fabric=engine_fabric.mode(ns))
            if any(os.environ.get(k) != v for k, v in want.items()):
                raise DemoStartupError(f"--decode {mode} needs {want} in the environment before ttnn is imported (engine_main.demo_environment)")
            resident_cls = engine_resident.load_resident_class(mode=mode)
        if getattr(ns, "quant_store", None):                                          # ADR-016: the routed experts come from the quantized store (strict: every backbone layer), before any expert is read
            import engine_quant_server
            engine_quant_server.install_store(ns.quant_store)
        pack = None
        if getattr(ns, "pack", None):                                                 # P1 stage 2: every backbone weight and the n-gram rows come from Strata's pack
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quant"))
            import pack_source
            pack = pack_source.Pack.from_dir(ns.pack, getattr(ns, "pack_tier", None) or "Q2_0")
            pack_source.install(m("checkpoint").Qwen38Checkpoint, m("ttnn.ple"), pack)
            pack_source.prewarm(pack, log)
        source = weights_source(ns, pack.identity if pack is not None else None)
        hwp, adm, sess_mod, ev = m("tools.hardware_profiles"), m("tools.runtime_admission"), m("tools.qwen38_chat_session"), m("tools.evidence_records")
        server_mod, chat = m("tools.qwen38_chat_server"), m("chat")
        cache_root = Path(ns.cache_root)
        label = cache_label(ns, source)
        args = SimpleNamespace(checkpoint=Path(ns.checkpoint), component_cache_root=cache_root / "caches" / label / "components",
                               routed_bf4_scratch_root=bf4_root(cache_root, source), model_io_cache_root=cache_root / "caches" / label / "model-io",
                               allocated_context=ns.allocated_context)
        run_dir = Path(os.environ.get("STRATA_ENGINE_RUN_DIR") or cache_root / "runs" / f"engine-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}")
        (run_dir / "tmp").mkdir(parents=True, exist_ok=True)
        phase_log = run_dir / "phase-markers.jsonl"
        marker = lambda phase: ev.append_marker(phase_log, phase)                    # noqa: E731

        hp = hwp.resolve_hardware_profile(ns.hardware_profile)
        if os.environ.get("TT_VISIBLE_DEVICES") != hp.visible_devices:
            raise DemoStartupError(f"TT_VISIBLE_DEVICES={os.environ.get('TT_VISIBLE_DEVICES')!r} differs from the profile's {hp.visible_devices!r}")
        server_mod.refuse_unread_switches(os.environ)
        identity = adm.admit_runtime(args)
        hwp.verify_inherited_locks(hp)
        hp, _route = sess_mod.resolve_route(hp)
        prepared = adm.prepare_cpu(args, marker=marker, hardware_profile=hp, identity=identity)
        template = chat.Qwen38OfficialChatTemplate(prepared.checkpoint.root)
        opts = chain_options(ns)
        records = server_mod.slab_records_admitted(server_mod.load_acceptance_records(Path(getattr(ns, "replay_records", None) or paths.ACCEPTANCE_RECORDS)), slab_rows=opts["chain"]["slab_rows"])

        mesh = chain = session = flow = None
        fabric_enabled = False
        fabric = engine_fabric.mode(ns)
        built: dict = {}                                                              # {"resident": r} once the warm hook built it (the error path closes it)
        try:
            # --fabric ring: FABRIC_1D_RING set first and the demo's open swapped to it; its own route check then reads the ring's embedding
            # against `hp` (tt/engine/engine_fabric.py). From here the close path disables the fabric
            fabric_enabled = fabric == "ring"
            saved_fabric = engine_fabric.preset(ttnn, sess_mod, fabric)
            try:
                mesh, _topology = sess_mod.open_partition_b_mesh(marker, hp, command_queues=opts["command_queues"])
            finally:
                engine_fabric.restore(sess_mod, saved_fabric)
            fabric_enabled = True
            engine_fabric.require_wrap(ttnn, mesh, fabric)                                # (ring: the 3-0 wrap must be in the fabric's graph)
            chain = construct_with_resident(sess_mod, prepared, mesh, marker=marker, chain_opts=opts["chain"], resident_cls=resident_cls, pack=pack, mtp=mode == "resident-mtp",
                                            log=log, built=built)
            if chain.allocated_context != ns.allocated_context:
                raise DemoStartupError(f"the chain allocated {chain.allocated_context} tokens of context, {ns.allocated_context} were requested")
            check_prefill_moe(raise_new=False)                                        # the warm passes' own overflow count (INFO), never an error
            session = _engine_session_class(sess_mod, m("tools.qwen38_prefill_driver"), event_rows=getattr(ns, "prefill_event_rows", 32))(
                chain, template, prefill_mode="chunked")
            if session.prefill_mode != "chunked":
                raise DemoStartupError(f"the session's prefill mode is {session.prefill_mode}, not chunked (no chunk trace: no PP lines, slow prefill)")
            if session.sampling is None:
                raise DemoStartupError("the session has no sampling: sampled requests would fail")
            if (getattr(session.sampling, "sampler", None) is not None) != opts["chain"]["device_sampler"]:
                raise DemoStartupError(f"the session's device sampler differs from the requested {opts['chain']['device_sampler']} (an MTP chain samples on the host)")
            want_mtp = opts["chain"]["mtp"]                                            # (resident-mtp: the chain's own, for the slab pass)
            if (session.mtp is not None) != (want_mtp is not None):
                raise DemoStartupError(f"the session's MTP drafter ({session.mtp is not None}) differs from --mtp {want_mtp}")
            if engine_resident.decodes_resident(mode):                                # resident-idle: built and captured, the demo decodes
                flow = engine_resident.ResidentFlow(session, built["resident"], vocab=VOCAB, log=log)
                replay = replay_through_resident(server_mod, session, flow, records)
            else:
                replay = replay_without_drafts(server_mod, session, records)
            log(f"startup replay: gate_pass={replay['gate_pass']} prompts={len(replay['prompts'])}")
            session.reset()
        except BaseException:
            # the demo's error path (qwen38_chat_server.py:2910-2950): the release work is skipped only when the session is poisoned
            uncertain = bool(getattr(session, "poisoned", False)) or bool(flow is not None and flow.unclean)
            self._close(ttnn, mesh, chain, fabric_enabled, uncertain=uncertain, log=log, resident=built.get("resident"))
            raise

        def close(uncertain: bool) -> list[str]:
            return self._close(ttnn, mesh, chain, fabric_enabled, uncertain=uncertain, log=log, resident=built.get("resident"))

        summary = f"{sum(1 for p in replay['prompts'] if p.get('divergence_index') is None)}/{len(replay['prompts'])} records identical"
        replay = dict(replay, summary=summary)
        info = {"profile": ns.hardware_profile, "weights": source or "checkpoint", "tt_metal": paths.TT_METAL.name, "replay": "pass" if replay["gate_pass"] else "FAIL",
                "replay_records": summary, **prefill_moe_info(), **prefill_qsa_info(), **prefill_ple_info(), **prefill_gr_info(), **prefill_gdn_info(),
                **prefill_indexer_info(), **prefill_plan_info(),
                **engine_fabric.info(ttnn, fabric, os.environ)}
        if resident_cls is not None:
            info.update(engine_resident.info_pairs(getattr(ns, "resident_kcb_kb", None) or engine_resident.default_kcb_kb(mode), os.environ,
                                                   getattr(built["resident"], "info", None), decode=mode))
            if flow is not None:  # (C2: where the demo session's reset runs, RESIDENT_RESET)
                info["resident_reset"] = flow.reset_mode
                log(f"resident: the demo session's reset runs {flow.reset_mode} the request (RESIDENT_RESET; docs/tt/resident-handoff-cost.md C2)")
        return _Opened(session, close, info, replay, flow=flow, resident=built.get("resident"))

    @staticmethod
    def _close(ttnn, mesh, chain, fabric_enabled, *, uncertain, log, resident=None):
        """The demo's own cleanup order (qwen38_chat_server.py:2922-2962), the resident decode first (its buffers and trace sit beside the chain's
        and it borrows the chain's tensors); each step is attempted whatever happened before."""
        errors = []

        def attempt(label, fn):
            try:
                fn()
            except BaseException as e:                                                # noqa: BLE001
                errors.append(f"{label}: {type(e).__name__}: {e}")

        if resident is not None and not uncertain:
            attempt("resident.close", resident.close)
        if chain is not None and not uncertain:
            attempt("chain.close", chain.close)
        if mesh is not None:
            if not uncertain:
                def release():                                                        # one step in the demo: a failed synchronize is not followed by a cache clear on a wedged device
                    ttnn.synchronize_device(mesh)
                    mesh.disable_and_clear_program_cache()
                attempt("synchronize and clear program cache", release)
            attempt("close_mesh_device", lambda: ttnn.close_mesh_device(mesh))
        if fabric_enabled:
            attempt("fabric disable", lambda: ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED))
        for e in errors:
            log(f"cleanup error: {e}")
        return errors


def replay_without_drafts(server_mod, session, records):
    """The demo's start-up replay (G5) with speculative decoding off whatever the chain holds (ADR-018): `replay_acceptance` calls
    `session.complete` with the default `speculative=True` (`qwen38_chat_server.py:1725`, `qwen38_chat_session.py:1359`)."""
    complete = session.complete
    session.complete = lambda *a, **k: complete(*a, **{**k, "speculative": False})
    try:
        return server_mod.replay_acceptance(session, records, require_gate=False)
    finally:
        del session.complete


def construct_with_resident(sess_mod, prepared, mesh, *, marker, chain_opts, resident_cls, pack, log, built: dict, mtp: bool = False):
    """construct_chain, with the resident decode built in its warm hook when `resident_cls` is given (docs/tt/resident-r6-handoff.md 8.2):
    the hook runs after the demo's warm pass and before its captures (qwen38_chat_session.py:2832-2836), so the resident's DRAM buffers and
    persistent L1 are final before any demo trace bakes an address, and its programs compile while misses are still allowed (they are refused
    from the end of the hook, :3145). The resident captures its own trace after construct_chain returns."""

    def build_resident(chain) -> None:
        marker("before-resident-build")
        view = engine_resident.DemoStateView.from_chain(chain, pack=pack, mtp=mtp)  # (resident-mtp: with the MTP layer's caches and experts)
        built["resident"] = resident_cls.build(view, log=log)
        marker("after-resident-build")

    chain = sess_mod.construct_chain(prepared, mesh, marker=marker, warm_hook=build_resident if resident_cls is not None else None, **chain_opts)
    if resident_cls is not None:
        if built.get("resident") is None:
            raise DemoStartupError("construct_chain did not call the warm hook: the resident decode was not built")
        marker("before-resident-capture")
        built["resident"].capture()
        marker("after-resident-capture")
    return chain


def replay_through_resident(server_mod, session, flow, records):
    """The demo's start-up replay (G5) through the resident path: `replay_acceptance` resets the session and calls `session.complete(ids, n,
    stop_ids=())` per record (qwen38_chat_server.py:1734-1737); here that call is prefill_external + the resident's decode."""

    def complete(token_ids, max_tokens, stop_ids=(), **_kw):
        r = flow.run(token_ids, max_tokens, stop_ids=stop_ids, on_token=lambda t: None, should_stop=lambda: None)
        return engine_resident.completion(r, len(token_ids))

    session.complete = complete
    try:
        return server_mod.replay_acceptance(session, records, require_gate=False)
    finally:
        del session.complete


def _engine_session_class(sess_mod, driver_mod, event_rows: int = 32):
    """The demo's session with a progress callback after every prefill chunk and a stop poll every chunk (qwen38_chat_session.py:901-957, driver:470-487)."""
    base = sess_mod.Qwen38ChatSession

    class EngineSession(base):
        progress = None                                 # Callable[[done_tokens, total_tokens], None], set per request by DemoBackend.generate
        engine_event_rows = event_rows                  # --prefill-event-rows: 32 (a sync and a STOP poll every 32-row chunk) or 0 (the demo's cadence)

        def _prefill_chunked(self, token_ids, following_token, should_stop, vision=None, *, between_chunks=None, event_rows=None, **driver_kw):
            # driver_kw: the demo's other keywords, passed through (prefill_external calls this with handoff="external", demo patch 0010)
            total = len(token_ids)
            aligned = driver_mod.alignment_steps(len(self.committed), total)

            def hook(done, rows):
                if self.progress is not None:
                    self.progress(aligned + done, total)
                if between_chunks is not None:
                    between_chunks(done, rows)

            rows = event_rows if event_rows is not None else EngineSession.engine_event_rows
            result = super()._prefill_chunked(token_ids, following_token, should_stop, vision, between_chunks=hook,
                                              event_rows=rows or None, **driver_kw)   # 0 -> None: the driver's own cadence (qwen38_prefill_driver.py:36, 470-476)
            check_prefill_moe()                                                       # --prefill-moe slab: a dispatch overflow fails the request here
            return result

    return EngineSession
