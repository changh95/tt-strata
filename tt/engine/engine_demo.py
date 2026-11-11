"""The `demo` backend: the upstream demo's resident session on a leased 4-chip line, driven in-process (ADR-015, docs/tt/bringup.md, docs/tt/engine.md).

The recipe is the demo server's `main()` (`tools/qwen38_chat_server.py:2277-2985`) cut down to text only: no HTTP server, no vision tower, no MTP, no lanes.
It is written from a read of that code; it has NOT run on a device yet (stage D/E). Everything that needs ttnn lives in `DeviceRuntime`, so the rest of this
module (sampling and finish mapping, RESUME, stop token, progress hook wiring, error classes) is tested device-free with an injected runtime and a fake session.

Never import this module's `DeviceRuntime.open` outside a process started by `tt/tools/chip exec` (`engine_main.py` refuses to start the demo backend without a lease).
"""
from __future__ import annotations

import importlib
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from engine_backend import GenRequest, GenResult, Hooks, Sampling

PKG = "models.demos.blackhole.qwen38_flash_next"
TT_METAL = Path("/home/ttuser/experiments/strata-deps/tt-metal")
VOCAB = 248320                                  # token ids the session accepts (checks in Qwen38ChatSession.complete)
EOS_IDS = (248046, 248044)                      # <|im_end|>, <|endoftext|> (chat.py:33): the session's own default, kept explicit
GUARDED_ENV = ("TT_METAL_DEVICE_PROFILER", "TT_METAL_PROFILER_CPP_POST_PROCESS", "TTNN_OP_PROFILER")     # the demo refuses to start with these set
MTP_ENV = ("QWEN38_MTP_SAMPLED", "QWEN38_MTP_PLE_EARLY", "QWEN38_MTP_DRAFTS_PER_REQUEST", "QWEN38_MTP_MOE_ROWS")


class DemoStartupError(RuntimeError):
    pass


def bf4_root(cache_root: Path, quant_store) -> Path:
    """The routed-expert cache root: one per quantizer id (the store directory's name), `bf4-experts` for the checkpoint's own weights. The demo's cache key does not contain the weights (ADR-016)."""
    return Path(cache_root) / "caches" / ("bf4-experts" if not quant_store else f"bf4-experts-{Path(quant_store).name}")


def to_demo_sampling(s: Sampling | None, modules) -> object | None:
    """Our Sampling -> the demo's Qwen38SamplingRequest (None = greedy). `penalty_last_n` has no counterpart: the demo penalizes over its own history."""
    if s is None:
        return None
    seed = s.seed if s.seed is not None else int.from_bytes(os.urandom(8), "big") % modules.MAX_SEED
    params = modules.Parameters(temperature=s.temperature, top_p=s.top_p, top_k=s.top_k, presence_penalty=s.penalty_present, seed=seed,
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

    # ---- Backend interface
    def start(self, log: Callable[[str], None]) -> dict[str, str]:
        t0 = time.monotonic()
        self._opened = self.runtime.open(log)
        self.session = self._opened.session
        self.context = int(self.session.context_limit)
        replay = self._opened.replay
        if replay is not None and not replay["gate_pass"]:
            if getattr(self.ns, "replay_gate", "require") == "require":
                raise DemoStartupError(f"the startup replay did not match 96/96: {replay.get('summary')}")
            log(f"startup replay did NOT match 96/96 ({replay.get('summary')}): serving anyway, --replay-gate report")
        info = {"backend": "demo", "ctx": self.context, "mesh": "1x4", "startup_s": f"{time.monotonic() - t0:.0f}"}
        info.update(self._opened.info)
        return info

    def plan(self, ids: list[int]) -> int:
        n, _kind = self.session.reusable_prefix(ids)
        return int(n)

    def generate(self, req: GenRequest, hooks: Hooks) -> GenResult:
        if req.max_new < 1:
            raise ValueError("max_new must be at least 1")
        sampling = to_demo_sampling(req.sampling, self.runtime.sampling_modules())
        s = self.session
        s.progress = hooks.on_progress                      # called after every prefill chunk by the EngineSession override
        try:
            c = s.complete(req.ids, req.max_new, stop_ids=EOS_IDS, on_token=hooks.on_token, should_stop=hooks.should_stop, sampling=sampling,
                           speculative=False)
        except BaseException:
            self._unclean = bool(getattr(s, "poisoned", True))
            raise
        finally:
            s.progress = None
        reused = int(c.prefix_reused)
        if c.finish_reason == "stop":
            return GenResult("stop", stop_token=int(c.token_ids[-1]), reused=reused)        # the session returns the stop token but does not call on_token for it
        if c.finish_reason == "length":
            return GenResult("length", reused=reused)
        if c.finish_reason == "error":
            self._unclean = True
            raise RuntimeError(f"the model produced token id {c.token_ids[-1] if c.token_ids else '?'}, outside the tokenizer")
        return GenResult("cancel", reused=reused)            # should_stop answered "cancel" or "quit"

    def close(self) -> list[str]:
        """Closes the mesh; returns the cleanup errors (the protocol layer turns them into a non-zero exit: a mesh that did not close cleanly is an incident)."""
        errors: list[str] = []
        if self._opened is not None:
            errors = list(self._opened.close(uncertain=self._unclean or bool(getattr(self.session, "poisoned", False))) or [])
            self._opened = None
        return errors


class _Opened:
    def __init__(self, session, close, info, replay):
        self.session, self.close, self.info, self.replay = session, close, info, replay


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
        bad = [k for k in GUARDED_ENV + MTP_ENV if os.environ.get(k)]
        if bad or os.environ.get("QWEN38_MTP_DEVICE_ACCEPT", "0") not in ("", "0"):
            raise DemoStartupError(f"the demo refuses these variables: {bad}")
        if not os.environ.get("TT_CHIP_LEASE_ID"):
            raise DemoStartupError("not running under `chip exec`: refusing to open chips without a lease")
        if "ttnn" in sys.modules:
            raise DemoStartupError("ttnn was imported before the environment was set: it reads TT_METAL_* once, at import, so the operation timeout and the cache paths would be ignored")

    def open(self, log: Callable[[str], None]) -> _Opened:
        ns = self.ns
        self._check_env()
        os.environ.setdefault("QWEN38_HARDWARE_PROFILE_TABLE", "engine_profiles")
        os.environ.setdefault("TT_MESH_GRAPH_DESC_PATH", ns.mesh_descriptor)
        if str(TT_METAL) not in sys.path:
            sys.path.insert(0, str(TT_METAL))
        import ttnn                                                                   # noqa: F401  (the checkout's own build; admit_runtime verifies it)
        m = lambda name: importlib.import_module(f"{PKG}.{name}")                     # noqa: E731
        if getattr(ns, "quant_store", None):                                          # ADR-016: the routed experts come from the quantized store (strict: every backbone layer), before any expert is read
            import engine_quant_server
            engine_quant_server.install_store(ns.quant_store)
        hwp, adm, sess_mod, ev = m("tools.hardware_profiles"), m("tools.runtime_admission"), m("tools.qwen38_chat_session"), m("tools.evidence_records")
        server_mod, chat = m("tools.qwen38_chat_server"), m("chat")
        cache_root = Path(ns.cache_root)
        label = f"c{ns.allocated_context}-{ns.hardware_profile}"
        args = SimpleNamespace(checkpoint=Path(ns.checkpoint), component_cache_root=cache_root / "caches" / label / "components",
                               routed_bf4_scratch_root=bf4_root(cache_root, getattr(ns, "quant_store", None)), model_io_cache_root=cache_root / "caches" / label / "model-io",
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
        records = server_mod.slab_records_admitted(server_mod.load_acceptance_records(TT_METAL / "models/demos/blackhole/qwen38_flash_next/tools/acceptance/greedy-prompts.jsonl"), slab_rows=None)

        mesh = chain = session = None
        fabric_enabled = False
        try:
            mesh, _topology = sess_mod.open_partition_b_mesh(marker, hp, command_queues=1)
            fabric_enabled = True
            chain = sess_mod.construct_chain(prepared, mesh, marker=marker, chunked_prefill=True, sampling=True, bf4_stage_limit=None, long_chunks=True,
                                             slab_rows=None, mtp=None, mtp_gdn_anchor="off", device_sampler=True, mtp_sampled=False,
                                             mtp_device_accept=False, mtp_ple_early=False, warm_hook=None)
            if chain.allocated_context != ns.allocated_context:
                raise DemoStartupError(f"the chain allocated {chain.allocated_context} tokens of context, {ns.allocated_context} were requested")
            session = _engine_session_class(sess_mod, m("tools.qwen38_prefill_driver"))(chain, template, prefill_mode="chunked")
            if session.prefill_mode != "chunked":
                raise DemoStartupError(f"the session's prefill mode is {session.prefill_mode}, not chunked (no chunk trace: no PP lines, slow prefill)")
            if session.sampling is None or getattr(session.sampling, "sampler", None) is None:
                raise DemoStartupError("the session has no device sampler: sampled requests would fail")
            if session.mtp is not None:
                raise DemoStartupError("the session has an MTP drafter: M1 runs without speculative decoding")
            replay = server_mod.replay_acceptance(session, records, require_gate=False)
            log(f"startup replay: gate_pass={replay['gate_pass']} prompts={len(replay['prompts'])}")
            session.reset()
        except BaseException:
            # the demo's error path (qwen38_chat_server.py:2910-2950): the release work is skipped only when the session is poisoned
            self._close(ttnn, mesh, chain, fabric_enabled, uncertain=bool(getattr(session, "poisoned", False)), log=log)
            raise

        def close(uncertain: bool) -> list[str]:
            return self._close(ttnn, mesh, chain, fabric_enabled, uncertain=uncertain, log=log)

        summary = f"{sum(1 for p in replay['prompts'] if p.get('divergence_index') is None)}/{len(replay['prompts'])} records identical"
        replay = dict(replay, summary=summary)
        return _Opened(session, close, {"line": ns.hardware_profile, "replay": "pass" if replay["gate_pass"] else "FAIL", "replay_records": summary}, replay)

    @staticmethod
    def _close(ttnn, mesh, chain, fabric_enabled, *, uncertain, log):
        """The demo's own cleanup order (qwen38_chat_server.py:2922-2962); each step is attempted whatever happened before."""
        errors = []

        def attempt(label, fn):
            try:
                fn()
            except BaseException as e:                                                # noqa: BLE001
                errors.append(f"{label}: {type(e).__name__}: {e}")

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


def _engine_session_class(sess_mod, driver_mod):
    """The demo's session with a progress callback after every prefill chunk and a stop poll every chunk (qwen38_chat_session.py:901-957, driver:470-487)."""
    base = sess_mod.Qwen38ChatSession

    class EngineSession(base):
        progress = None                                 # Callable[[done_tokens, total_tokens], None], set per request by DemoBackend.generate

        def _prefill_chunked(self, token_ids, following_token, should_stop, vision=None, *, between_chunks=None, event_rows=None):
            total = len(token_ids)
            aligned = driver_mod.alignment_steps(len(self.committed), total)

            def hook(done, rows):
                if self.progress is not None:
                    self.progress(aligned + done, total)
                if between_chunks is not None:
                    between_chunks(done, rows)

            return super()._prefill_chunked(token_ids, following_token, should_stop, vision, between_chunks=hook,
                                            event_rows=32 if event_rows is None else event_rows)

    return EngineSession
