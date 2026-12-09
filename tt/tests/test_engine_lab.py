"""The lab backend (tt/engine/engine_lab.py, `--backend lab`) and its start-up replay (tt/engine/records_replay.py), without a device:
a fake libstrata_lab.so (tt/tests/fake_strata_lab.c, built here from the real header tt/lab/capi/strata_lab.h) behind the ctypes
binding, the backend, engine_main's wiring and the protocol (the exe shim), and tt/tools/lab_streams.py through the protocol."""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "engine"))
sys.path.insert(0, str(ROOT / "tt" / "tools"))
import engine_lab as L  # noqa: E402
import records_replay as RR  # noqa: E402
from engine_backend import GenRequest, Sampling  # noqa: E402

ENGINE = ROOT / "tt" / "engine" / "strata-tt-engine"
FAKE_ENV = ("FAKE_LAB_OPEN_MS", "FAKE_LAB_OPEN_FAIL", "FAKE_LAB_EOS_AFTER", "FAKE_LAB_FAIL_AT", "FAKE_LAB_ROUND_MS",
            "FAKE_LAB_CLOSE_ERR", "FAKE_LAB_ASCII")


@pytest.fixture(scope="session")
def fake_lib(tmp_path_factory):
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("no C compiler for the fake library")
    out = tmp_path_factory.mktemp("lab") / "libfake_strata_lab.so"
    subprocess.run([cc, "-std=c11", "-O1", "-Wall", "-Werror", "-shared", "-fPIC", f"-I{ROOT / 'tt' / 'lab' / 'capi'}",
                    str(ROOT / "tt" / "tests" / "fake_strata_lab.c"), "-o", str(out)], check=True)
    return out


@pytest.fixture
def clean_env(monkeypatch):
    for k in FAKE_ENV + ("TT_Q38_PREFILL_AICLK",):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def ns_for(lib, model, **kw):
    base = dict(context=8192, lab_mtp=4, lab_lib=str(lib), lab_model=str(model), replay_records=None, replay_gate=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


class Hooks:
    def __init__(self, stop_after=None):
        self.tokens, self.progress, self.stop_after = [], [], stop_after

    def on_progress(self, done, total):
        self.progress.append((done, total))

    def on_token(self, t):
        self.tokens.append(t)

    def should_stop(self):
        return "stop" if self.stop_after is not None and len(self.tokens) >= self.stop_after else None


def started(lib, tmp_path, **kw):
    b = L.LabBackend(ns_for(lib, tmp_path, **kw))
    info = b.start(lambda m: None)
    return b, info


# ---- the C API's own token hand-on (strata_lab.cpp uses it on tt-lab's slot) ----------------------------------------------------------
def test_the_decode_hands_on_an_mtp_rounds_tokens_up_to_a_stop_and_nothing_after(tmp_path):
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    exe = tmp_path / "stream_check"
    subprocess.run([cxx, "-std=gnu++20", "-O1", "-Wall", "-Wextra", "-Wconversion", "-Werror", f"-I{ROOT / 'tt' / 'lab' / 'capi'}",
                    str(ROOT / "tt" / "tests" / "strata_lab_stream_check.cpp"), "-o", str(exe)], check=True)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and "PASS strata_lab_stream" in r.stdout, r.stdout


def test_the_ttq_read_ahead_reads_the_whole_file_and_stops_on_abort(tmp_path):
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    exe = tmp_path / "readahead_check"
    src = ROOT / "tt" / "lab" / "extra_code" / "qwen38_flash_next_regen" / "src"
    subprocess.run([cxx, "-std=gnu++20", "-O1", "-Wall", "-Wextra", "-Wconversion", "-Wshadow", "-Werror", f"-I{src}", "-pthread",
                    str(ROOT / "tt" / "tests" / "strata_lab_readahead_check.cpp"), "-o", str(exe)], check=True)
    f = tmp_path / "weights.ttq"
    with open(f, "wb") as out:                                  # three 64 MiB blocks and a partial one, real bytes, synced
        block = os.urandom(1 << 20)
        for _ in range(3 * 64):
            out.write(block)
        out.write(block[:12345])
        out.flush()
        os.fsync(out.fileno())
    r = subprocess.run([str(exe), str(f)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "PASS strata_ttq_readahead" in r.stdout, r.stdout


# ---- the binding and the backend, in process --------------------------------------------------------------------------------------
def test_the_binding_reads_the_library_and_has_the_headers_struct_sizes(fake_lib):
    import ctypes
    api = L.CApi(fake_lib)
    assert api.version == "fake strata_lab"
    sizeof = ctypes.CDLL(str(fake_lib)).fake_lab_sizeof
    sizeof.restype = ctypes.c_size_t
    sizeof.argtypes = [ctypes.c_int]
    assert [sizeof(i) for i in range(5)] == [ctypes.sizeof(c) for c in (L.Opts, L.Info, L.Sampler, L.Result, L.TierStats)]


def test_start_opens_and_reports_the_engine_in_info(fake_lib, tmp_path, clean_env):
    clean_env.setenv("TT_Q38_PREFILL_AICLK", "0")
    b, info = started(fake_lib, tmp_path)
    assert info["backend"] == "lab" and info["decode"] == "bm-mtp4" and info["lab_mtp_k"] == "4" and info["lab_decode_image"] == "batch_mtp"
    assert info["lab_context"] == "8192" and info["lab_prefill_aiclk"] == "uncapped" and info["prefix_cache"] == "off"
    assert info["replay"] == "none" and b.context == 8192 and b.plan([1, 2, 3]) == 0
    assert (info["ple_resident"], info["ple_format"], info["ple_table_gib"], info["ple_load_s"]) == ("anon", "bfp4", "26.82", "0.2")
    assert info["lab_ttq_ahead_s"] == "12.5" and info["lab_load_s"] == "0.1"
    assert b.close() is None


def test_greedy_requests_stream_every_token_and_repeat(fake_lib, tmp_path, clean_env):
    b, _ = started(fake_lib, tmp_path)
    runs = []
    for _ in range(2):
        h = Hooks()
        r = b.generate(GenRequest(max_new=9, ids=[5, 6, 7], sampling=None, keys={}), h)
        runs.append(h.tokens)
        assert r.finish == "length" and r.stop_token is None and len(h.tokens) == 9 and r.reused == 0
        assert r.drafts_offered == 4 * r.drafts_accepted // 2 and r.drafts_accepted > 0       # rounds of K = 4 offered, 2 accepted (fake)
        assert h.progress[-1] == (3, 3)
    assert runs[0] == runs[1]
    b.close()


def test_a_stop_token_ends_the_request_and_is_returned_not_streamed(fake_lib, tmp_path, clean_env):
    clean_env.setenv("FAKE_LAB_EOS_AFTER", "4")
    b, _ = started(fake_lib, tmp_path)
    h = Hooks()
    r = b.generate(GenRequest(max_new=20, ids=[1, 2], sampling=None, keys={}), h)
    assert r.finish == "stop" and r.stop_token == 248046 and len(h.tokens) == 4 and 248046 not in h.tokens
    toks, finish, stop = b.greedy_ids([1, 2], 8, stop_ids=())                              # the replay's stops off: EOS is a token
    assert finish == "length" and toks[4] == 248046 and stop is None
    b.close()


def test_should_stop_cancels_the_decode(fake_lib, tmp_path, clean_env):
    b, _ = started(fake_lib, tmp_path)
    h = Hooks(stop_after=3)
    r = b.generate(GenRequest(max_new=50, ids=[9, 9], sampling=None, keys={}), h)
    assert r.finish == "cancel" and 3 <= len(h.tokens) < 50
    b.close()


def test_bad_requests_are_value_errors_and_the_engine_stays_usable(fake_lib, tmp_path, clean_env):
    b, _ = started(fake_lib, tmp_path)
    for ids, max_new in (([], 4), ([248320], 4), ([-1], 4), ([1] * 8190, 4), ([1], 0)):
        with pytest.raises(ValueError):
            b.generate(GenRequest(max_new=max_new, ids=ids, sampling=None, keys={}), Hooks())
    with pytest.raises(ValueError, match="positive"):
        b.generate(GenRequest(max_new=2, ids=[1], sampling=Sampling(temperature=0.7, penalty_repeat=0.0), keys={}), Hooks())
    penalized = Sampling(temperature=0.7, penalty_repeat=1.1, penalty_freq=0.2, penalty_present=1.5, penalty_last_n=64)
    assert b.generate(GenRequest(max_new=2, ids=[1], sampling=penalized, keys={}), Hooks()).finish == "length"
    neutral = Sampling(temperature=0.7, penalty_repeat=1.0, penalty_freq=0.0, penalty_present=0.0, penalty_last_n=64)
    assert b.generate(GenRequest(max_new=2, ids=[1], sampling=neutral, keys={}), Hooks()).finish == "length"   # the server's defaults
    assert b.generate(GenRequest(max_new=2, ids=[1], sampling=None, keys={}), Hooks()).finish == "length"
    b.close()


def test_sampled_requests_reach_the_library_with_their_seed(fake_lib, tmp_path, clean_env):
    b, _ = started(fake_lib, tmp_path)
    g, s1, s2 = Hooks(), Hooks(), Hooks()
    b.generate(GenRequest(max_new=3, ids=[4, 5], sampling=None, keys={}), g)
    b.generate(GenRequest(max_new=3, ids=[4, 5], sampling=Sampling(temperature=0.8, top_k=20, seed=3), keys={}), s1)
    b.generate(GenRequest(max_new=3, ids=[4, 5], sampling=Sampling(temperature=0.8, top_k=20, seed=3), keys={}), s2)
    assert s1.tokens == s2.tokens != g.tokens
    assert L.sampler_of(Sampling(temperature=0.0)) is None and L.sampler_of(None) is None
    s = L.sampler_of(Sampling(temperature=0.5, top_k=0, top_p=0.9, min_p=0.05, seed=None))
    assert (s.top_k, round(s.top_p, 3), round(s.min_p, 3), s.seed) == (0, 0.9, 0.05, 42)
    b.close()


def test_a_device_failure_is_fatal_not_a_value_error(fake_lib, tmp_path, clean_env):
    clean_env.setenv("FAKE_LAB_FAIL_AT", "2")
    b, _ = started(fake_lib, tmp_path)
    with pytest.raises(L.LabError, match="fake device timeout"):
        b.generate(GenRequest(max_new=10, ids=[1, 2], sampling=None, keys={}), Hooks())
    b.close()


def test_a_callback_exception_ends_the_request_and_is_raised_again(fake_lib, tmp_path, clean_env):
    b, _ = started(fake_lib, tmp_path)

    class Boom(Hooks):
        def on_token(self, t):
            raise BrokenPipeError("stdout closed")

    with pytest.raises(BrokenPipeError):
        b.generate(GenRequest(max_new=30, ids=[1, 2], sampling=None, keys={}), Boom())
    assert b.generate(GenRequest(max_new=2, ids=[1], sampling=None, keys={}), Hooks()).finish == "length"
    b.close()


def test_router_and_shared_expert_formats_reach_the_open_and_info(tmp_path):
    seen = []

    class Api:                                                  # records what LabBackend hands to CApi.open
        version = "stub"

        def __init__(self, path):
            pass

        def open(self, model_dir, context, mtp_k, router_fmt=0, shexp_fmt=0, decode_precision=0):
            seen.append((router_fmt, shexp_fmt))
            return 1

        def info(self, h):
            return {"context": 8192, "vocab": L.VOCAB, "mtp_k": 4, "users": 1, "dram_mib_per_chip": 1, "prefill_aiclk_mhz": 0,
                    "load_s": 0.1, "decode_image": "batch_mtp", "weights": "w 1", "build": "stub", "ple_load_s": 0.1,
                    "ple_table_gib": 1.0, "ple_resident": "anon", "ple_format": "bfp4", "ttq_ahead_s": 0.0}

        def abort(self):
            pass

    for kw, fmts, names in (({}, (0, 0), ("bfp8", "bfp4")),
                            (dict(lab_router_fmt="bfp8", lab_shexp_fmt="bfp4"), (0, 0), ("bfp8", "bfp4")),
                            (dict(lab_router_fmt="bf16", lab_shexp_fmt="bfp8"), (1, 1), ("bf16", "bfp8")),
                            (dict(lab_router_fmt="bf16"), (1, 0), ("bf16", "bfp4"))):
        info = L.LabBackend(ns_for("unused.so", tmp_path, **kw), api=Api).start(lambda m: None)
        assert seen[-1] == fmts and (info["lab_router_fmt"], info["lab_shexp_fmt"]) == names


def test_decode_hifi2_reaches_the_open_and_info_and_old_opts_still_open(fake_lib, tmp_path, clean_env):
    import ctypes
    seen = []

    class Api:
        version = "stub"

        def __init__(self, path):
            pass

        def open(self, model_dir, context, mtp_k, router_fmt=0, shexp_fmt=0, decode_precision=0):
            seen.append(decode_precision)
            return 1

        def info(self, h):
            return {"context": 8192, "vocab": L.VOCAB, "mtp_k": 4, "users": 1, "dram_mib_per_chip": 1, "prefill_aiclk_mhz": 0,
                    "load_s": 0.1, "decode_image": "batch_mtp", "weights": "w 1", "build": "stub", "ple_load_s": 0.1,
                    "ple_table_gib": 1.0, "ple_resident": "anon", "ple_format": "bfp4", "ttq_ahead_s": 0.0}

        def abort(self):
            pass

    for kw, bits, name in (({}, 0, "lofi"), (dict(lab_decode_hifi2=False), 0, "lofi"),
                           (dict(lab_decode_hifi2=True), L.DEC_HIFI2, "hifi2")):
        info = L.LabBackend(ns_for("unused.so", tmp_path, **kw), api=Api).start(lambda m: None)
        assert seen[-1] == bits and info["lab_decode_fidelity"] == name
    assert L.DEC_HIFI2 == 4                                      # strata_lab.h STRATA_LAB_DEC_HIFI2

    api = L.CApi(fake_lib)
    h = api.open(str(tmp_path), 8192, 4, 1, 1, L.DEC_HIFI2)
    assert api.close(h) is None
    with pytest.raises(ValueError, match="decode_precision"):
        api.open(str(tmp_path), 8192, 4, 0, 0, 1)                # unknown bit rejected

    class OldOpts(ctypes.Structure):                             # 20-byte struct before decode_precision was added
        _fields_ = [("struct_size", ctypes.c_uint32), ("context", ctypes.c_uint32), ("mtp_k", ctypes.c_uint32),
                    ("router_fmt", ctypes.c_uint32), ("shexp_fmt", ctypes.c_uint32)]

    old = OldOpts(ctypes.sizeof(OldOpts), 8192, 4, 0, 0)
    assert ctypes.sizeof(OldOpts) == 20
    hv = ctypes.c_void_p()
    err = ctypes.create_string_buffer(L.ERR_LEN)
    rc = api.lib.strata_lab_open(str(tmp_path).encode(), ctypes.cast(ctypes.byref(old), ctypes.POINTER(L.Opts)),
                                 ctypes.byref(hv), err, L.ERR_LEN)
    assert rc == L.OK and hv.value
    assert api.close(hv.value) is None

    too_small = OldOpts(16, 8192, 4, 0, 0)                       # struct_size < 20 rejected
    hv2 = ctypes.c_void_p()
    rc2 = api.lib.strata_lab_open(str(tmp_path).encode(), ctypes.cast(ctypes.byref(too_small), ctypes.POINTER(L.Opts)),
                                  ctypes.byref(hv2), err, L.ERR_LEN)
    assert rc2 == L.EINVAL and not hv2.value


def test_b2_expert_tier_opts_and_tier_stats(fake_lib, tmp_path, clean_env):
    import ctypes
    b, info = started(fake_lib, tmp_path, lab_expert_budget=38, lab_expert_spares=4,
                      lab_expert_profile="data/expert-profile.bin", lab_adapt_every=0, lab_adapt_swaps=96)
    assert info["lab_expert_budget_pct"] == "38"
    assert info["lab_resident_slots"] == "195"
    assert float(info["lab_host_arena_gib"]) == pytest.approx(63.28, abs=0.05)
    ts = b.api.tier_stats(b.h)
    assert ts is not None and ts["budget_pct"] == 38 and ts["resident_slots"] == 195 and ts["spares"] == 4
    assert b.close() is None

    api = L.CApi(fake_lib)
    with pytest.raises(ValueError, match="expert_budget_pct"):
        api.open(str(tmp_path), 8192, 4, expert_budget_pct=101)
    with pytest.raises(ValueError, match="expert_spares"):
        api.open(str(tmp_path), 8192, 4, expert_spares=65)
    with pytest.raises(ValueError, match="adapt_every"):
        api.open(str(tmp_path), 8192, 4, adapt_every=2000)
    with pytest.raises(ValueError, match="adapt_swaps"):
        api.open(str(tmp_path), 8192, 4, adapt_swaps=513)
    with pytest.raises(ValueError, match="lab-expert-budget"):
        L.LabBackend(ns_for(fake_lib, tmp_path, lab_expert_budget=0))
    b_zero = L.LabBackend(ns_for(fake_lib, tmp_path, lab_expert_budget=50, lab_adapt_swaps=0))
    assert b_zero.adapt_every == L.ADAPT_OFF and b_zero.adapt_swaps == 0

    # 24-byte struct (with decode_precision, before B2 fields) is still accepted.
    class PreB2Opts(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_uint32), ("context", ctypes.c_uint32), ("mtp_k", ctypes.c_uint32),
                    ("router_fmt", ctypes.c_uint32), ("shexp_fmt", ctypes.c_uint32), ("decode_precision", ctypes.c_uint32)]
    old24 = PreB2Opts(ctypes.sizeof(PreB2Opts), 8192, 4, 0, 0, L.DEC_HIFI2)
    assert ctypes.sizeof(PreB2Opts) == 24
    hv = ctypes.c_void_p()
    err = ctypes.create_string_buffer(L.ERR_LEN)
    rc = api.lib.strata_lab_open(str(tmp_path).encode(), ctypes.cast(ctypes.byref(old24), ctypes.POINTER(L.Opts)),
                                 ctypes.byref(hv), err, L.ERR_LEN)
    assert rc == L.OK and hv.value
    assert api.close(hv.value) is None


def test_nan_and_inf_sampler_values_are_rejected(fake_lib, tmp_path, clean_env):
    b, _ = started(fake_lib, tmp_path)
    with pytest.raises(ValueError, match="finite"):
        L.sampler_of(Sampling(temperature=float("-inf")))
    with pytest.raises(ValueError, match="finite"):
        L.sampler_of(Sampling(temperature=float("nan")))
    for args in ((float("nan"), 20, 1.0, 0.0, 1.0, 0.0, 0.0, 1), (float("-inf"), 20, 1.0, 0.0, 1.0, 0.0, 0.0, 1),
                 (float("inf"), 20, 1.0, 0.0, 1.0, 0.0, 0.0, 1), (1e-40, 20, 1.0, 0.0, 1.0, 0.0, 0.0, 1),
                 (0.7, 20, float("nan"), 0.0, 1.0, 0.0, 0.0, 1), (0.7, 20, 1.0, float("nan"), 1.0, 0.0, 0.0, 1),
                 (0.7, 20, 1.0, 0.0, float("inf"), 0.0, 0.0, 1), (0.7, 20, 1.0, 0.0, 1.0, float("nan"), 0.0, 1),
                 (0.7, 20, 1.0, 0.0, 1.0, 0.0, float("inf"), 1)):
        with pytest.raises(ValueError):
            b.api.prefill(b.h, [1, 2], 4, L.Sampler(*args))
    b.close()


def test_open_failures_and_close_errors_surface(fake_lib, tmp_path, clean_env):
    clean_env.setenv("FAKE_LAB_OPEN_FAIL", "1")
    with pytest.raises(L.LabError, match="fake device failure"):
        L.LabBackend(ns_for(fake_lib, tmp_path)).start(lambda m: None)
    clean_env.delenv("FAKE_LAB_OPEN_FAIL")
    clean_env.setenv("FAKE_LAB_CLOSE_ERR", "hold_all_brisc: timeout")
    b, _ = started(fake_lib, tmp_path)
    assert b.close() == ["hold_all_brisc: timeout"]
    with pytest.raises(ValueError, match="context"):
        L.LabBackend(ns_for(fake_lib, tmp_path, context=100)).start(lambda m: None)


def test_an_interrupt_during_the_open_aborts_it_at_once(fake_lib, tmp_path, clean_env):
    clean_env.setenv("FAKE_LAB_OPEN_MS", "20000")
    b = L.LabBackend(ns_for(fake_lib, tmp_path))
    import threading
    t0 = time.monotonic()
    threading.Timer(0.3, lambda: os.kill(os.getpid(), signal.SIGUSR1)).start()
    old = signal.signal(signal.SIGUSR1, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        with pytest.raises(KeyboardInterrupt):
            b.start(lambda m: None)
    finally:
        signal.signal(signal.SIGUSR1, old)
    assert time.monotonic() - t0 < 5 and b.h is None


# ---- the start-up replay ------------------------------------------------------------------------------------------------------------
def record(prompt, ids, gen):
    gen = list(gen)
    digest = hashlib.sha256(json.dumps({"prompt_token_ids": ids, "generated_token_ids": gen}, separators=(",", ":")).encode()).hexdigest()
    return json.dumps({"prompt": prompt, "mode": "greedy", "prompt_length": len(ids), "prompt_token_ids": ids, "generated_token_ids": gen,
                       "stop_reason": "max_continuation", "sha256": digest})


def records_file(lib, tmp_path, corrupt=None):
    b, _ = started(lib, tmp_path)
    prompts = {"zeta": [3, 4, 5], "json": [7, 8], "alpha": [1]}
    lines = []
    for name, ids in prompts.items():
        gen = b.greedy_ids(ids, 97, stop_ids=())[0]
        if name == corrupt:
            gen[50] += 1
        lines.append(record(name, ids, gen))
    b.close()
    path = tmp_path / "records.jsonl"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_load_records_checks_them_as_the_demo_does_and_puts_the_gate_first(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text("\n".join([record("zeta", [1], [2] * 97), record("json", [3], [4] * 97), record("alpha", [5], [6] * 97)]) + "\n")
    assert [r["prompt"] for r in RR.load_records(p)] == ["json", "alpha", "zeta"]
    bad = json.loads(record("json", [3], [4]))
    for key, value in (("mode", "sampled"), ("prompt_length", 9), ("stop_reason", "x"), ("sha256", "z" * 64), ("prompt_token_ids", [248320])):
        p.write_text(json.dumps({**bad, key: value}) + "\n")
        with pytest.raises(ValueError):
            RR.load_records(p)
    assert RR.divergence([1, 2, 3], [1, 2, 3]) is None and RR.divergence([1, 9, 3], [1, 2, 3]) == 1 and RR.divergence([1, 2], [1, 2, 3]) == 2


def test_the_replay_compares_96_tokens_with_stops_off_and_gates_on_json(fake_lib, tmp_path, clean_env):
    path = records_file(fake_lib, tmp_path)
    b, info = started(fake_lib, tmp_path, replay_records=str(path))
    assert info["replay"] == "pass" and info["replay_records"] == "3/3 records identical"
    assert all(p["compared_tokens"] == 96 for p in b.replay["prompts"])
    b.close()


def test_a_replay_that_misses_the_gate_stops_the_start_unless_report(fake_lib, tmp_path, clean_env):
    path = records_file(fake_lib, tmp_path, corrupt="json")
    with pytest.raises(L.LabError, match="did not match"):
        started(fake_lib, tmp_path, replay_records=str(path))
    b, info = started(fake_lib, tmp_path, replay_records=str(path), replay_gate="report")
    assert info["replay"] == "FAIL" and info["replay_records"] == "2/3 records identical"
    b.close()
    path = records_file(fake_lib, tmp_path, corrupt="zeta")
    b, info = started(fake_lib, tmp_path, replay_records=str(path))
    assert info["replay"] == "pass" and info["replay_records"] == "2/3 records identical"
    b.close()


# ---- through the engine process and the protocol ---------------------------------------------------------------------------------
def engine(fake_lib, tmp_path, *args, env=None):
    e = dict(os.environ)
    for k in FAKE_ENV:
        e.pop(k, None)
    e.update({"TT_ENGINE_HEARTBEAT_S": "0.3", "TT_ENGINE_ALIVE_S": "1.5", **(env or {})})
    return subprocess.Popen([str(ENGINE), "--serve", "--backend", "lab", "--lab-lib", str(fake_lib), "--lab-model", str(tmp_path),
                             "--context", "8192", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            bufsize=1, env=e)


def read_until(p, prefixes, timeout=20.0):
    out, t0 = [], time.monotonic()
    while time.monotonic() - t0 < timeout:
        line = p.stdout.readline()
        if not line:
            break
        line = line.rstrip("\n")
        if line.startswith("INFO alive"):
            continue
        out.append(line)
        if line.startswith(prefixes):
            break
    return out


def test_the_engine_serves_the_lab_backend_through_the_protocol(fake_lib, tmp_path):
    p = engine(fake_lib, tmp_path, env={"FAKE_LAB_EOS_AFTER": "5"})
    try:
        head = read_until(p, ("READY",))
        assert head[-1] == "READY 8192 stop", head
        info = dict(w.split("=", 1) for x in head if x.startswith("INFO ") for w in x[5:].split() if "=" in w)
        assert info["backend"] == "lab" and info["lab_prefill_aiclk"] == "uncapped"      # engine_main sets TT_Q38_PREFILL_AICLK=0
        p.stdin.write("GEN 20 1,2,3\n"); p.stdin.flush()
        lines = read_until(p, ("DONE", "ERR"))
        toks = [int(x.split()[1]) for x in lines if x.startswith("T ")]
        done = lines[-1].split()
        assert toks[-1] == 248046 and len(toks) == 6 and done[0] == "DONE" and done[1] == "6" and done[5] == "stop"
        assert int(done[6]) > 0 and int(done[7]) == 2 * int(done[6]) and done[8] == "0"       # drafts accepted, offered; no RESUME
        p.stdin.write("GEN 4 248320\n"); p.stdin.flush()
        assert read_until(p, ("DONE", "ERR"))[-1].startswith("ERR")
        p.stdin.write("GEN 3 4,5\n"); p.stdin.flush()
        assert read_until(p, ("DONE", "ERR"))[-1].startswith("DONE 3 2")
        p.stdin.write("GEN 3 temperature=0.8 top_k=0 seed=7 1,2,3\n"); p.stdin.flush()
        assert read_until(p, ("DONE", "ERR"))[-1].startswith("DONE 3 3")
        p.stdin.write("GEN 3 temperature=0.8 top_k=64 penalty_present=1.5 penalty_repeat=1.1 penalty_freq=0.2 seed=9 1,2,3\n"); p.stdin.flush()
        assert read_until(p, ("DONE", "ERR"))[-1].startswith("DONE 3 3")
        p.stdin.write("QUIT\n"); p.stdin.flush()
        assert p.wait(timeout=20) == 0
        err = p.stderr.read()
        assert "fake_lab: temp=0.800 top_k=0 " in err
        assert "fake_lab: temp=0.800 top_k=64 top_p=1.000 min_p=0.000 rep=1.100 pres=1.500 freq=0.200 seed=9" in err
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def test_a_fatal_library_error_ends_the_engine_after_its_err(fake_lib, tmp_path):
    p = engine(fake_lib, tmp_path, env={"FAKE_LAB_FAIL_AT": "1"})
    try:
        read_until(p, ("READY",))
        p.stdin.write("GEN 5 1,2\n"); p.stdin.flush()
        last = read_until(p, ("DONE", "ERR"))[-1]
        assert last.startswith("ERR fatal") and "fake device timeout" in last
        assert p.wait(timeout=20) != 0
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def test_sigterm_during_the_lab_open_ends_the_start_at_once(fake_lib, tmp_path):
    p = engine(fake_lib, tmp_path, env={"FAKE_LAB_OPEN_MS": "30000"})
    try:
        assert p.stdout.readline().startswith("INFO engine=")
        time.sleep(0.5)
        t0 = time.monotonic()
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=10) == 0 and time.monotonic() - t0 < 5
        assert "READY" not in p.stdout.read()
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def test_the_lab_backend_refuses_demo_only_flags():
    r = subprocess.run([str(ENGINE), "--serve", "--backend", "lab", "--mtp", "4"], capture_output=True, text=True, timeout=30,
                       stdin=subprocess.DEVNULL)
    assert r.returncode == 2 and "--lab-mtp" in r.stderr
    r = subprocess.run([str(ENGINE), "--serve", "--backend", "lab", "--decode", "resident"], capture_output=True, text=True, timeout=30,
                       stdin=subprocess.DEVNULL)
    assert r.returncode == 2 and "needs the demo backend" in r.stderr


def test_lab_streams_writes_pack_records_streams_through_the_protocol(fake_lib, tmp_path):
    import lab_streams as LS
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"exe": str(ENGINE), "cwd": str(tmp_path), "env": {"FAKE_LAB_EOS_AFTER": "30"},
                               "args": ["--backend", "lab", "--lab-lib", str(fake_lib), "--lab-model", str(tmp_path), "--context", "8192"]}))
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("\n".join(json.dumps({"prompt": n, "prompt_token_ids": ids}) for n, ids in (("json", [7, 8]), ("chat", [1, 2, 3]))) + "\n")
    out = tmp_path / "streams.json"
    assert LS.main(["--config", str(cfg), "--out", str(out), "--prompts", str(prompts), "--repeat", "2"]) == 0
    doc = json.loads(out.read_text())
    assert doc["decode"] == "lab" and doc["deterministic"] is True and doc["info"]["backend"] == "lab" and not doc["close_errors"]
    s = {x["prompt"]: x for x in doc["streams"]}
    assert len(s["json"]["device_token_ids"]) == 31 and s["json"]["device_token_ids"][-1] == 248046 and s["json"]["finish"] == "stop"
    import pack_records as PR
    assert PR.items_lines(doc["streams"])[0].startswith('{"name": "json"')
    assert PR.cut_at_eos(s["chat"]["device_token_ids"])[1] == "eos"


def test_the_decode_path_is_named_in_info():
    assert L.decode_path("batch_mtp", 4) == "bm-mtp4" and L.decode_path("decode", 0) == "t1" and L.decode_path("batch_mtp", 0) == "t1"


def test_the_smoke_expects_the_lab_backends_context():
    import engine_smoke as S
    assert S.expected_ready_context(["--backend", "lab", "--context", "8192"]) == 8192
    assert S.expected_ready_context(["--backend", "lab"]) == 131072
    assert S.expected_ready_context(["--backend", "demo", "--allocated-context", "32768"]) == 32704
    assert S.expected_ready_context(["--backend", "fake"]) == 32704
