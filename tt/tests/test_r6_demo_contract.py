"""The demo surface `--decode resident` relies on (tt/engine/engine_resident.py, docs/tt/resident-r6-handoff.md 8.2-8.4), pinned against the demo
the engine runs (paths.TT_METAL: STRATA_TT_METAL, the patched tree with tt/patches/p1-prefill-levers). A demo update that renames a state field, moves
the warm hook after a capture or changes prefill_external's contract fails here first, on the CPU, before minutes of loading on the chips.

The checks import the demo's modules: they need its python with TT_VISIBLE_DEVICES= (empty) and skip elsewhere. Nothing here opens a chip or
creates a ttnn tensor."""
import dataclasses
import importlib
import inspect
import os
import sys

import pytest

import engine_resident as R
import paths

PKG = "models.demos.blackhole.qwen38_flash_next"


@pytest.fixture(scope="module", autouse=True)
def _forget_the_demo_oracles():
    """tt/ref/ref_oracle.install patches the demo's CPU oracle modules (`<demo>.tt.*`) and refuses when they were imported before it
    (test_ref_a, in the same pytest process): the oracle modules this file imported are dropped again after its tests."""
    before = set(sys.modules)
    yield
    for name in [m for m in sys.modules if m not in before and (m == f"{PKG}.tt" or m.startswith(f"{PKG}.tt."))]:
        del sys.modules[name]


def _demo(module: str):
    pytest.importorskip("torch")
    if not (paths.DEMO_DIR / "reference.py").exists():
        pytest.skip("the demo is not on this machine")
    if os.environ.get("TT_VISIBLE_DEVICES", None) != "":
        pytest.skip("importing the demo's ttnn modules needs TT_VISIBLE_DEVICES= (empty)")
    pytest.importorskip("ttnn")
    if str(paths.TT_METAL) not in sys.path:
        sys.path.insert(0, str(paths.TT_METAL))
    return importlib.import_module(f"{PKG}.{module}")


def _session():
    s = _demo("tools.qwen38_chat_session")
    if not hasattr(s.Qwen38ChatSession, "prefill_external"):
        pytest.skip(f"{paths.TT_METAL} has no prefill_external: --decode resident needs tt/patches/p1-prefill-levers (0010 on)")
    return s


def _fields(cls) -> set[str]:
    return {f.name for f in dataclasses.fields(cls)}


def test_the_layer_pattern_is_three_gdn_then_one_qsa():
    config = _demo("config")
    assert config.LAYER_PATTERN == ("linear_attention",) * 3 + ("full_attention",) + config.LAYER_PATTERN[4:]
    assert [i for i, kind in enumerate(config.LAYER_PATTERN) if kind == "full_attention"] == [L for L in range(R.LAYERS) if R.is_qsa(L)]
    assert len(config.LAYER_PATTERN) == R.LAYERS


def test_the_state_fields_the_view_reads():
    qsa, gdn, ple, layer, model = (_demo(f"ttnn.{m}") for m in ("qsa", "gdn", "ple", "layer", "model"))
    assert {"layer_index", "packed_kv_cache", "compressed_index_cache", "raw_key_ring"} <= _fields(qsa.Qwen38TTNNQSAGenericState)
    assert {"layer_index", "kept_raw"} <= _fields(qsa.Qwen38TTNNQSAChunkState)
    assert {"layer_index", "recurrent", "conv", "conv_phase"} <= _fields(gdn.Qwen38TTNNGDNState)
    assert {"layer_index", "history"} <= _fields(gdn.Qwen38TTNNGDNRowsState)
    assert {"history", "token_context"} <= _fields(ple.Qwen38TTNNPLERowsState)
    for cls in (layer.Qwen38TTNNDecoderLayerGenericState, layer.Qwen38TTNNDecoderLayerChunkState):
        assert {"layer_index", "attention", "ple"} <= _fields(cls)
    assert "layers" in _fields(model.Qwen38TTNNTextModelGenericState) and "layers" in _fields(model.Qwen38TTNNTextModelChunkState)
    # the 128-row and slab states share the 32-row state's GDN and PLE histories: chain.chunk_state holds the carry whatever form ran last
    assert "base" in inspect.signature(model.Qwen38TTNNTextModel.allocate_chunk_state).parameters
    assert "GDN and PLE histories they share" in " ".join(inspect.getdoc(model.Qwen38TTNNTextModel.allocate_chunk_state).split())


def test_the_chain_fields_and_the_borrowed_tensors():
    s = _session()
    bf4, ple = _demo("ttnn.bf4"), _demo("ttnn.ple")
    chain = s.Qwen38TracedChain
    assert {"state", "chunk_state", "mtp", "construction", "built_target", "external_handoff", "misses_forbidden"} <= _fields(chain)
    assert isinstance(inspect.getattr_static(chain, "mesh"), property) and isinstance(inspect.getattr_static(chain, "allocated_context"), property)
    assert "self.construction.builder.mesh_device" in inspect.getsource(chain.mesh.fget)
    # the PLE host lookup the demo's own decode uses (refresh_ple_row), and the routed experts' resident owner (a borrow per layer)
    assert "self.built_target.model.layers[1].ple" in inspect.getsource(chain.refresh_ple_row)
    assert isinstance(inspect.getattr_static(ple.Qwen38TTNNPLE, "resident_lookup"), property)
    assert list(inspect.signature(ple.Qwen38ResidentPLELookup.lookup_token).parameters) == ["self", "token_id", "context"]
    layer_fn = bf4.Qwen38BF4ResidentSet.layer
    assert hasattr(layer_fn, "__wrapped__") and "yield tensors" in inspect.getsource(layer_fn)        # a contextmanager yielding (w0_w1, w2)


def test_the_warm_hook_runs_after_the_warm_pass_and_before_the_miss_guard_and_every_capture():
    s = _session()
    assert "warm_hook" in inspect.signature(s.construct_chain).parameters
    code = [line for line in inspect.getsource(s.Qwen38TracedChain.open).splitlines() if not line.strip().startswith("#")]
    at = lambda text: next(i for i, line in enumerate(code) if text in line)        # noqa: E731  (the first code line holding it)
    hook, guard, warm = at("warm_hook(chain)"), at("set_misses_allowed(False)"), at('marker("after-chat-warm-pass")')
    first_capture = at("model.capture_")                                     # capture_decode_generic, capture_prefill_chunk, capture_prefill_seed
    assert warm < hook < guard, "the resident must build after the warm pass, while program-cache misses are still allowed"
    assert hook < first_capture, "the resident's L1 and DRAM must be final before the demo's first capture"


def test_prefill_external_is_the_contract_the_flow_calls():
    s, driver = _session(), _demo("tools.qwen38_prefill_driver")
    sig = inspect.signature(s.Qwen38ChatSession.prefill_external)
    assert list(sig.parameters)[:3] == ["self", "token_ids", "should_stop"]
    assert sig.parameters["extend_from"].kind is inspect.Parameter.KEYWORD_ONLY and sig.parameters["ple_context"].default is None
    assert s.CHUNK_PREFILL_MIN_ROWS == 16                                    # test_engine_resident's fake session refuses the same prompts
    assert {"position", "ple_context", "timing", "stopped"} <= _fields(driver.Qwen38PrefillResult)
    assert {"chunks", "long_chunks", "slabs", "handoff_ms", "handoff_external"} <= _fields(driver.Qwen38PrefillTiming)
    assert driver.prefill_handoff_mode({"QWEN38_PREFILL_HANDOFF": "external"}) == "external"
    assert driver.prefill_handoff_mode({}) == "demo"
    assert list(inspect.signature(s.Qwen38ChatSession.require_budget).parameters) == ["self", "prompt_tokens", "max_tokens"]
    src = inspect.getsource(s.Qwen38ChatSession.complete)
    assert "external_handoff" in src                                         # a demo request after a resident one resets first (the fallback)


def test_the_mesh_opens_with_the_worker_l1_the_engine_sets():
    s = _session()
    assert s.WORKER_L1_SIZE_ENV == "QWEN38_WORKER_L1_SIZE"
    want = int(R.resident_env(48)["QWEN38_WORKER_L1_SIZE"])
    assert s.worker_l1_size_request({"QWEN38_WORKER_L1_SIZE": str(want)}) == want
    src = inspect.getsource(s.open_partition_b_mesh)
    assert "trace_region_size=0" in src and "l1_small_size=24576" in src     # the resident captures into the same mesh (8.6: trace region)


def test_the_replay_resets_and_calls_complete_with_ids_count_and_no_stops():
    server = _demo("tools.qwen38_chat_server")
    src = inspect.getsource(server.replay_acceptance)
    assert "session.reset()" in src and 'session.complete(record["prompt_token_ids"], len(expected), stop_ids=())' in src
    for name in ("token_ids", "prefill_seconds", "prefill_mode", "prefill_chunks", "prefill_long_chunks", "prefill_slabs", "prefill_forced_tokens",
                 "prefill_handoff_ms", "tokens_per_second", "mtp"):
        assert f"completion.{name}" in src or name == "token_ids"


def test_the_engines_session_override_takes_every_keyword_of_the_demos_prefill():
    """prefill_external calls `self._prefill_chunked(..., handoff="external")`: the engine's EngineSession override (progress and STOP every
    chunk) must pass the demo's keywords on, or every resident request dies with a TypeError before its first chunk."""
    s, driver = _session(), _demo("tools.qwen38_prefill_driver")
    import engine_demo
    demo_kw = {n for n, p in inspect.signature(s.Qwen38ChatSession._prefill_chunked).parameters.items() if p.kind is inspect.Parameter.KEYWORD_ONLY}
    assert "handoff" in demo_kw
    override = engine_demo._engine_session_class(s, driver)._prefill_chunked
    params = inspect.signature(override).parameters
    assert any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()) or demo_kw <= set(params)
