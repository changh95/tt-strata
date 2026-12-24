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
    assert [sizeof(i) for i in range(8)] == [ctypes.sizeof(c) for c in (L.Opts, L.Info, L.Sampler, L.Result, L.TierStats, L.Request, L.Event,
                                                                         L.PrefixStats)]
    assert api.api == L.API_VERSION == 4


def test_start_opens_and_reports_the_engine_in_info(fake_lib, tmp_path, clean_env):
    clean_env.setenv("TT_Q38_PREFILL_AICLK", "0")
    b, info = started(fake_lib, tmp_path)
    assert info["backend"] == "lab" and info["decode"] == "bm-mtp4" and info["lab_mtp_k"] == "4" and info["lab_decode_image"] == "batch_mtp"
    assert info["lab_context"] == "8192" and info["lab_prefill_aiclk"] == "uncapped" and info["prefix_cache"] == "off"
    assert info["replay"] == "none" and b.context == 8192 and b.plan([1, 2, 3]) == 0
    assert (info["users"], info["prefix_snap_slots"], info["prefix_kv_pages"], info["prefix_mib"]) == ("1", "0", "0", "0")   # C1 defaults
    assert info["wt_slots_mib"] == "21142" and b.users == 1 and b.prefix_on is False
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



# ---- Q-L C1: the C API version 2 (several users, the prefix cache) ------------------------------------------------------------------
C_STRUCTS = {"strata_lab_opts": "Opts", "strata_lab_info": "Info", "strata_lab_sampler": "Sampler", "strata_lab_result": "Result",
             "strata_lab_tier_stats": "TierStats", "strata_lab_request": "Request", "strata_lab_event": "Event", "strata_lab_prefix_stats": "PrefixStats"}
C_CONSTS = {"STRATA_LAB_API_VERSION": L.API_VERSION, "STRATA_LAB_OK": L.OK, "STRATA_LAB_EINVAL": L.EINVAL, "STRATA_LAB_EFATAL": L.EFATAL,
            "STRATA_LAB_EABORTED": L.EABORTED, "STRATA_LAB_ESTATE": L.ESTATE, "STRATA_LAB_FINISH_LENGTH": 0, "STRATA_LAB_FINISH_STOP": 1,
            "STRATA_LAB_FINISH_CANCEL": 2, "STRATA_LAB_EV_ADMIT": L.EV_ADMIT, "STRATA_LAB_EV_PROGRESS": L.EV_PROGRESS,
            "STRATA_LAB_EV_TOKEN": L.EV_TOKEN, "STRATA_LAB_EV_DONE": L.EV_DONE, "STRATA_LAB_DEC_HIFI2": L.DEC_HIFI2,
            "STRATA_LAB_ADAPT_OFF": L.ADAPT_OFF, "STRATA_LAB_PREFILL_NEVER": L.PREFILL_NEVER}


def test_the_ctypes_layouts_match_the_header_field_by_field(tmp_path):
    """A C program built against tt/lab/capi/strata_lab.h prints sizeof and every field's offset and size of each struct engine_lab.py
    binds, and the constants it mirrors; the ctypes classes must agree byte for byte."""
    import ctypes
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("no C compiler")
    src = ['#include <stdio.h>', '#include <stddef.h>', '#include "strata_lab.h"', "int main(void) {"]
    for cname, py in C_STRUCTS.items():
        src.append(f'    printf("{cname} sizeof %zu\\n", sizeof({cname}));')
        for fname, _ in getattr(L, py)._fields_:
            src.append(f'    printf("{cname}.{fname} %zu %zu\\n", offsetof({cname}, {fname}), sizeof((({cname} *)0)->{fname}));')
    for name in C_CONSTS:
        src.append(f'    printf("{name} %llu\\n", (unsigned long long)({name}));')
    src += ["    return 0;", "}"]
    c = tmp_path / "layout.c"
    c.write_text("\n".join(src) + "\n")
    exe = tmp_path / "layout"
    subprocess.run([cc, "-std=c11", "-Wall", "-Werror", f"-I{ROOT / 'tt' / 'lab' / 'capi'}", str(c), "-o", str(exe)], check=True)
    got = dict(line.split(" ", 1) for line in subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.splitlines())
    for cname, py in C_STRUCTS.items():
        cls = getattr(L, py)
        assert int(got[f"{cname}"].split()[1]) == ctypes.sizeof(cls), cname
        for fname, _ in cls._fields_:
            off, size = map(int, got[f"{cname}.{fname}"].split())
            field = getattr(cls, fname)
            assert (off, size) == (field.offset, field.size), f"{cname}.{fname}: C {off}+{size}, ctypes {field.offset}+{field.size}"
    for name, value in C_CONSTS.items():
        assert int(got[name]) == value, name


def test_users_and_the_prefix_cache_reach_the_open_and_info(fake_lib, tmp_path, clean_env):
    b, info = started(fake_lib, tmp_path, lab_users=4, lab_prefix_slots=-1)
    assert b.users == 4 and info["users"] == "4" and info["lab_users"] == "4" and info["prefix_cache"] == "on"
    assert (info["prefix_snap_slots"], info["prefix_kv_pages"], info["prefix_mib"], info["wt_slots_mib"]) == ("24", "4800", "5120", "21568")
    b.close()
    b, info = started(fake_lib, tmp_path, batch=12)                  # the server's --batch 12 ("parallel": 12): the engine runs 8
    assert b.users == 8 and b.users_asked == 12 and info["users"] == "8" and info["prefix_cache"] == "off"
    b.close()
    b, info = started(fake_lib, tmp_path, batch=4, lab_users=2)      # --lab-users wins over --batch
    assert b.users == 2
    b.close()
    with pytest.raises(ValueError, match="lab-users"):
        L.LabBackend(ns_for(fake_lib, tmp_path, lab_users=9))
    with pytest.raises(ValueError, match="lab-prefix-slots"):
        L.LabBackend(ns_for(fake_lib, tmp_path, lab_prefix_slots=-2))
    api = L.CApi(fake_lib)
    with pytest.raises(ValueError, match="users"):
        api.open(str(tmp_path), 8192, 4, users=9)


def test_a_version_1_library_serves_one_user_and_refuses_the_c1_options(fake_lib, tmp_path):
    api = L.CApi(fake_lib)
    api.api = 1                                                      # as a library from before Q-L C1 reports
    h = api.open(str(tmp_path), 8192, 4)
    assert api.close(h) is None
    with pytest.raises(L.LabError, match="version 2"):
        api.open(str(tmp_path), 8192, 4, users=2)
    with pytest.raises(L.LabError, match="version 2"):
        api.open(str(tmp_path), 8192, 4, prefix_slots=-1)


def drive(b, until, wait_ms=10, limit=2000):
    """Step a multi-user backend until `until(events)`; the events in order."""
    evs = []
    for _ in range(limit):
        b.step(evs.append, wait_ms)
        if until(evs):
            return evs
    raise AssertionError(f"not reached: {evs[-5:]}")


def ended(evs):
    return {e.rid: e for e in evs if e.kind == "done"}


def solo_stream(lib, tmp_path, ids, max_new, **kw):
    b, _ = started(lib, tmp_path, **kw)
    h = Hooks()
    r = b.generate(GenRequest(max_new=max_new, ids=ids, sampling=None, keys={}), h)
    b.close()
    return h.tokens, r


def test_several_users_run_through_submit_and_step_with_the_tokens_they_get_alone(fake_lib, tmp_path, clean_env):
    prompts = {1: [5, 6, 7], 2: [9, 9], 3: [1, 2, 3, 4], 4: [8]}
    solo = {rid: solo_stream(fake_lib, tmp_path, ids, 11)[0] for rid, ids in prompts.items()}
    b, _ = started(fake_lib, tmp_path, lab_users=2)
    for rid, ids in prompts.items():
        b.submit(rid, GenRequest(max_new=11, ids=ids, sampling=None, keys={}))
    evs = drive(b, lambda evs: len(ended(evs)) == 4)
    for rid in prompts:
        assert [e.token for e in evs if e.rid == rid and e.kind == "token"] == solo[rid]
        d = ended(evs)[rid]
        assert d.finish == "length" and d.generated == 11 and d.reused == 0 and d.drafts_offered == 4 * d.drafts_accepted // 2
    admits = [e for e in evs if e.kind == "admit"]
    assert [e.rid for e in admits] == [1, 2, 3, 4] and {e.slot for e in admits} == {0, 1}      # two slots, oldest first
    first_done = min(i for i, e in enumerate(evs) if e.kind == "done")
    assert all(i > first_done for i, e in enumerate(evs) if e.kind == "admit" and e.rid in (3, 4))   # 3 and 4 waited for a free slot
    progress = [e for e in evs if e.kind == "progress" and e.rid == 3]
    assert (progress[-1].done, progress[-1].total) == (4, 4)
    assert b.step(lambda e: None, 1) == (0, 0)
    b.close()


def test_a_stop_token_bad_requests_and_cancels_in_multi_mode(fake_lib, tmp_path, clean_env):
    clean_env.setenv("FAKE_LAB_EOS_AFTER", "4")
    b, _ = started(fake_lib, tmp_path, lab_users=2)
    b.submit(1, GenRequest(max_new=30, ids=[1, 2], sampling=None, keys={}))
    with pytest.raises(ValueError):
        b.submit(1, GenRequest(max_new=3, ids=[1], sampling=None, keys={}))          # a rid that is still running
    for ids, max_new in (([], 4), ([248320], 4), ([1] * 8190, 4), ([1], 0)):
        with pytest.raises(ValueError):
            b.submit(9, GenRequest(max_new=max_new, ids=ids, sampling=None, keys={}))
    evs = drive(b, lambda evs: 1 in ended(evs))
    d = ended(evs)[1]
    assert d.finish == "stop" and d.stop_token == 248046 and d.generated == 4
    assert 248046 not in [e.token for e in evs if e.kind == "token"]
    clean_env.delenv("FAKE_LAB_EOS_AFTER")
    b.close()
    b, _ = started(fake_lib, tmp_path, lab_users=2)
    for rid in (1, 2, 3):
        b.submit(rid, GenRequest(max_new=500, ids=[rid, 4], sampling=None, keys={}))
    evs = drive(b, lambda evs: sum(e.kind == "token" for e in evs) >= 10)
    b.cancel(3)                                                      # queued: it ends without a slot
    b.cancel(1)                                                      # running
    b.cancel(77)                                                     # unknown: ignored
    evs += drive(b, lambda more: {1, 3} <= set(ended(more)))
    assert ended(evs)[3].slot is None and ended(evs)[3].finish == "cancel" and ended(evs)[3].generated == 0
    assert ended(evs)[1].finish == "cancel" and 2 not in ended(evs)
    b.cancel(2)
    drive(b, lambda more: 2 in ended(more))
    b.close()


def test_sampled_requests_in_multi_mode_match_the_one_user_calls(fake_lib, tmp_path, clean_env):
    samp = Sampling(temperature=0.8, top_k=20, seed=3)
    b1, _ = started(fake_lib, tmp_path)
    h = Hooks()
    b1.generate(GenRequest(max_new=6, ids=[4, 5], sampling=samp, keys={}), h)
    b1.close()
    b, _ = started(fake_lib, tmp_path, lab_users=3)
    b.submit(5, GenRequest(max_new=6, ids=[4, 5], sampling=samp, keys={}))
    evs = drive(b, lambda evs: 5 in ended(evs))
    assert [e.token for e in evs if e.kind == "token"] == h.tokens
    b.close()


def test_the_prefix_cache_makes_plan_and_reused_real(fake_lib, tmp_path, clean_env):
    b, info = started(fake_lib, tmp_path, lab_prefix_slots=-1)
    assert info["prefix_cache"] == "on" and b.prefix_on
    turn1 = list(range(100, 120))                                    # 20 tokens: the fake keeps entries of 16 or more
    h1 = Hooks()
    r1 = b.generate(GenRequest(max_new=5, ids=turn1, sampling=None, keys={}), h1)
    assert r1.reused == 0
    turn2 = turn1 + h1.tokens + [7, 7]
    assert b.plan(turn2) == 25 and b.plan(turn1) == 0
    h2 = Hooks()
    r2 = b.generate(GenRequest(max_new=4, ids=turn2, sampling=None, keys={}), h2)
    assert r2.reused == 25 and h2.progress[-1] == (27, 27)
    assert h2.tokens == solo_stream(fake_lib, tmp_path, turn2, 4)[0]            # a restored prefix continues as a fresh read does
    b.close()
    b, _ = started(fake_lib, tmp_path, lab_users=2, lab_prefix_slots=8)
    b.submit(1, GenRequest(max_new=5, ids=turn1, sampling=None, keys={}))
    evs = drive(b, lambda evs: 1 in ended(evs))
    b.submit(2, GenRequest(max_new=4, ids=turn2, sampling=None, keys={}))
    evs = drive(b, lambda evs: 2 in ended(evs))
    assert [e.reused for e in evs if e.kind == "admit"] == [25] and ended(evs)[2].reused == 25
    b.close()


def test_the_replay_runs_on_a_multi_user_engine(fake_lib, tmp_path, clean_env):
    path = records_file(fake_lib, tmp_path)
    b, info = started(fake_lib, tmp_path, lab_users=3, replay_records=str(path))
    assert info["replay"] == "pass" and info["replay_records"] == "3/3 records identical"
    b.close()


def multi_engine(fake_lib, tmp_path, *args, env=None):
    return engine(fake_lib, tmp_path, *args, env=env)


def rid_lines(p, rids, timeout=20.0):
    rids, per, t0 = set(rids), {}, time.monotonic()
    while rids and time.monotonic() - t0 < timeout:
        line = p.stdout.readline()
        if not line:
            break
        f = line.split()
        if f and f[0] in ("T", "PP", "DONE", "ERR") and len(f) > 1 and f[1].isdigit():
            per.setdefault(int(f[1]), []).append(line.rstrip("\n"))
            if f[0] in ("DONE", "ERR"):
                rids.discard(int(f[1]))
    return per


def test_the_engine_serves_several_users_with_the_lab_backend_over_multi_rid(fake_lib, tmp_path):
    p = multi_engine(fake_lib, tmp_path, "--lab-users", "2", env={"FAKE_LAB_ROUND_MS": "5"})
    try:
        head = read_until(p, ("READY",))
        assert head[-1] == "READY 8192 stop multi=2", head
        info = dict(w.split("=", 1) for x in head if x.startswith("INFO ") for w in x[5:].split() if "=" in w)
        assert info["users"] == "2" and info["prefix_cache"] == "off"
        p.stdin.write("GEN 200 rid=1 1,2,3\nGEN 6 rid=2 4,5\nGEN 6 rid=3 6\nGEN 4 rid=4 248320\n")
        p.stdin.flush()
        per = rid_lines(p, {2, 3, 4})
        assert per[4] == ["ERR 4 token id 248320 is outside the vocabulary (0..248319)"]
        for rid in (2, 3):
            d = per[rid][-1].split()
            assert d[0] == "DONE" and d[2] == "6" and d[6] == "length" and len([x for x in per[rid] if x.startswith("T ")]) == 6
        p.stdin.write("STOP 1\n")
        p.stdin.flush()
        d1 = rid_lines(p, {1})[1][-1].split()
        assert d1[0] == "DONE" and d1[6] == "cancel"
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        assert p.wait(timeout=20) == 0
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def test_the_lab_stop_token_goes_out_on_its_rid_and_is_counted(fake_lib, tmp_path):
    p = multi_engine(fake_lib, tmp_path, "--lab-users", "2", env={"FAKE_LAB_EOS_AFTER": "4"})
    try:
        read_until(p, ("READY",))
        p.stdin.write("GEN 60 rid=5 1,2\nGEN 2 rid=6 3\n")
        p.stdin.flush()
        per = rid_lines(p, {5, 6})
        toks = [int(x.split()[2]) for x in per[5] if x.startswith("T ")]
        d5 = per[5][-1].split()
        assert toks[-1] == 248046 and len(toks) == 5 and d5[6] == "stop" and d5[2] == "5"
        assert per[6][-1].split()[6] == "length"
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        assert p.wait(timeout=20) == 0
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def test_the_servers_batch_flag_and_quit_with_requests_in_flight(fake_lib, tmp_path):
    p = multi_engine(fake_lib, tmp_path, "--batch", "3", env={"FAKE_LAB_ROUND_MS": "10"})
    try:
        assert read_until(p, ("READY",))[-1] == "READY 8192 stop multi=3"
        p.stdin.write("".join(f"GEN 2000 rid={r} {r},1\n" for r in range(1, 6)))
        p.stdin.flush()
        seen = set()
        while len(seen) < 3:
            f = p.stdout.readline().split()
            if f and f[0] == "T":
                seen.add(int(f[1]))
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        per = rid_lines(p, set(range(1, 6)))
        assert {r: per[r][-1].split()[6] for r in range(1, 6)} == {r: "cancel" for r in range(1, 6)}
        assert p.wait(timeout=20) == 0
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def test_a_fatal_step_ends_every_request_and_the_engine(fake_lib, tmp_path):
    p = multi_engine(fake_lib, tmp_path, "--lab-users", "2", env={"FAKE_LAB_FAIL_AT": "6", "FAKE_LAB_ROUND_MS": "20"})
    try:
        read_until(p, ("READY",))
        p.stdin.write("GEN 50 rid=1 1,2\nGEN 50 rid=2 3,4\n")
        p.stdin.flush()
        per = rid_lines(p, {1, 2})
        for rid in (1, 2):
            assert per[rid][-1].startswith(f"ERR {rid} fatal GPU error: LabError: step") and "fake device timeout" in per[rid][-1]
        assert p.stdout.readline().startswith("ERR fatal GPU error: LabError")
        assert p.wait(timeout=20) == 3
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def test_resume_is_real_with_the_prefix_cache_on_one_user(fake_lib, tmp_path):
    p = multi_engine(fake_lib, tmp_path, "--lab-prefix-slots", "-1")
    try:
        assert read_until(p, ("READY",))[-1] == "READY 8192 stop"
        turn1 = list(range(100, 120))
        p.stdin.write(f"GEN 5 {','.join(map(str, turn1))}\n")
        p.stdin.flush()
        first = read_until(p, ("DONE", "ERR"))
        toks = [int(x.split()[1]) for x in first if x.startswith("T ")]
        assert first[-1].split()[8] == "0" and not any(x.startswith("RESUME") for x in first)
        p.stdin.write(f"GEN 3 {','.join(map(str, turn1 + toks + [7]))}\n")
        p.stdin.flush()
        second = read_until(p, ("DONE", "ERR"))
        assert second[0] == "RESUME 25" and second[-1].split()[8] == "25"
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        assert p.wait(timeout=20) == 0
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def test_lab_streams_concurrent_waves_give_the_solo_streams(fake_lib, tmp_path):
    import lab_streams as LS
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"exe": str(ENGINE), "cwd": str(tmp_path), "env": {"FAKE_LAB_EOS_AFTER": "30", "FAKE_LAB_ROUND_MS": "2"},
                               "args": ["--backend", "lab", "--lab-lib", str(fake_lib), "--lab-model", str(tmp_path), "--context", "8192",
                                        "--lab-users", "1"]}))
    prompts = tmp_path / "prompts.jsonl"
    named = (("json", [7, 8]), ("chat", [1, 2, 3]), ("code", [4]), ("math", [9, 9, 9]), ("story", [5, 6]))
    prompts.write_text("\n".join(json.dumps({"prompt": n, "prompt_token_ids": ids}) for n, ids in named) + "\n")
    solo, conc = tmp_path / "solo.json", tmp_path / "conc.json"
    assert LS.main(["--config", str(cfg), "--out", str(solo), "--prompts", str(prompts)]) == 0
    assert LS.main(["--config", str(cfg), "--out", str(conc), "--prompts", str(prompts), "--concurrent", "2", "--repeat", "2"]) == 0
    a, b = json.loads(solo.read_text()), json.loads(conc.read_text())
    assert b["concurrent"] == 2 and b["deterministic"] is True and not b["close_errors"] and b["info"]["users"] == "2"
    assert b["engine_args"][-2:] == ["--batch", "2"] and "--lab-users" not in b["engine_args"]
    assert [s["wave"] for s in b["streams"]] == [0, 0, 1, 1, 2]
    assert [s["device_token_ids"] for s in b["streams"]] == [s["device_token_ids"] for s in a["streams"]]
    assert [s["finish"] for s in b["streams"]] == [s["finish"] for s in a["streams"]] == ["stop"] * 5
    assert LS.waves(5, 2) == [[0, 1], [2, 3], [4]] and LS.concurrent_args(["--batch", "4", "-x", "--lab-users=3"], 2) == ["-x", "--batch", "2"]


# ---- Q-L C2-3: session files through the protocol (SAVE / RESTORE <path>) --------------------------------------------------------
def test_save_and_restore_answer_as_the_server_expects(fake_lib, tmp_path):
    p = engine(fake_lib, tmp_path, "--lab-prefix-slots", "-1", env={"FAKE_LAB_EOS_AFTER": "5"})
    try:
        assert read_until(p, ("READY",))[-1] == "READY 8192 stop"
        p.stdin.write("SAVE " + str(tmp_path / "early.bin") + "\n"); p.stdin.flush()
        assert read_until(p, ("SAVED", "SERR", "FATAL"))[-1].startswith("SERR invalid 0 ")          # nothing to save yet
        p.stdin.write("GEN 20 1,2,3\n"); p.stdin.flush()
        assert read_until(p, ("DONE", "ERR"))[-1].startswith("DONE ")
        f = tmp_path / "s.bin"
        p.stdin.write(f"SAVE {f}\n"); p.stdin.flush()
        saved = read_until(p, ("SAVED", "SERR", "FATAL"))[-1].split()
        assert saved[0] == "SAVED" and int(saved[1]) > 0 and int(saved[2]) == f.stat().st_size and float(saved[3]) >= 0
        p.stdin.write(f"RESTORE {f}\n"); p.stdin.flush()
        restored = read_until(p, ("RESTORED", "SERR", "FATAL"))[-1].split()
        assert restored[0] == "RESTORED" and restored[1] == saved[1]
        p.stdin.write(f"RESTORE {tmp_path / 'missing.bin'}\n"); p.stdin.flush()
        assert read_until(p, ("RESTORED", "SERR", "FATAL"))[-1].startswith("SERR io 0 ")
        (tmp_path / "junk.bin").write_bytes(b"not a session")
        p.stdin.write(f"RESTORE {tmp_path / 'junk.bin'}\n"); p.stdin.flush()
        assert read_until(p, ("RESTORED", "SERR", "FATAL"))[-1].startswith("SERR invalid 0 ")
        p.stdin.write("GEN 20 1,2,3\n"); p.stdin.flush()                                            # still serving
        assert read_until(p, ("DONE", "ERR"))[-1].startswith("DONE ")
        p.stdin.write("QUIT\n"); p.stdin.flush()
        assert p.wait(timeout=30) == 0
    finally:
        if p.poll() is None:
            p.kill()


def test_save_without_the_prefix_cache_is_refused(fake_lib, tmp_path):
    p = engine(fake_lib, tmp_path)
    try:
        read_until(p, ("READY",))
        p.stdin.write(f"SAVE {tmp_path / 's.bin'}\n"); p.stdin.flush()
        assert read_until(p, ("SAVED", "SERR", "FATAL"))[-1].startswith("SERR invalid 0 ")
        p.stdin.write("QUIT\n"); p.stdin.flush()
        assert p.wait(timeout=30) == 0
    finally:
        if p.poll() is None:
            p.kill()


# ---- Q-D D4a: DeepSeek-V4.1-Flash through the same binding (API version 4) --------------------------------------------------------------
def ds41_dir(tmp_path):
    d = tmp_path / "ds41"
    d.mkdir()
    (d / L.DS41_WEIGHTS).write_bytes(b"\0")
    pack = tmp_path / "pack"
    pack.mkdir()
    return d, pack


def test_a_deepseek_weights_directory_opens_deepseek_with_its_vocabulary_and_end_token(fake_lib, tmp_path, clean_env):
    d, pack = ds41_dir(tmp_path)
    b = L.LabBackend(ns_for(fake_lib, d, lab_mtp=None, context=32768, lab_pack=str(pack)))
    info = b.start(lambda m: None)
    assert b.ds41 and b.mtp_k == 0 and b.vocab == 129280 and b.eos_ids == (1,)
    assert info["lab_model"] == "deepseek-v4.1-flash" and info["decode"] == "ds41" and info["lab_prefill_min"] == "224"
    assert info["users"] == "1" and info["prefix_cache"] == "off" and info["lab_decode_image"] == "ds41_bm"
    clean_env.setenv("FAKE_LAB_EOS_AFTER", "3")
    b.close()
    b = L.LabBackend(ns_for(fake_lib, d, lab_mtp=None, context=32768, lab_pack=str(pack), lab_prefill_min=-1))
    info = b.start(lambda m: None)
    assert info["lab_prefill_min"] == str(L.PREFILL_NEVER)
    h = Hooks()
    r = b.generate(GenRequest(max_new=20, ids=[5, 6], sampling=None, keys={}), h)
    assert r.finish == "stop" and r.stop_token == 1 and len(h.tokens) == 3 and 1 not in h.tokens
    with pytest.raises(ValueError):                                       # past DeepSeek's vocabulary
        b.generate(GenRequest(max_new=2, ids=[129280], sampling=None, keys={}), Hooks())
    b.close()


def test_deepseek_refuses_the_qwen_only_options(fake_lib, tmp_path):
    d, pack = ds41_dir(tmp_path)
    for kw in (dict(lab_pack=None), dict(lab_mtp=4), dict(lab_users=5), dict(lab_prefix_slots=4), dict(lab_router_fmt="bf16"),
               dict(lab_expert_budget=50), dict(lab_prefill_segment=1024), dict(lab_prefix_ssd_mib=64)):
        args = dict(lab_mtp=None, context=32768, lab_pack=str(pack))
        args.update(kw)
        with pytest.raises(ValueError):
            L.LabBackend(ns_for(fake_lib, d, **args))
    with pytest.raises(ValueError, match="DeepSeek's"):                  # a Qwen directory takes no DeepSeek flags
        L.LabBackend(ns_for(fake_lib, tmp_path, lab_pack=str(pack)))
    with pytest.raises(ValueError, match="DeepSeek's"):
        L.LabBackend(ns_for(fake_lib, tmp_path, lab_dspark="/tmp/dspark.gguf"))


def test_deepseek_multi_user_serves_concurrent_requests_via_parallel(fake_lib, tmp_path, clean_env):
    d, pack = ds41_dir(tmp_path)
    dsf = tmp_path / "dspark.gguf"
    dsf.write_bytes(b"\0")
    ssd_dir = tmp_path / "ds41_ssd"
    b = L.LabBackend(ns_for(fake_lib, d, lab_mtp=None, context=32768, lab_pack=str(pack), parallel=4,
                            lab_dspark=str(dsf), lab_prefix_ram_mib=512, lab_prefix_ssd_mib=1024,
                            lab_prefix_ssd_dir=str(ssd_dir), lab_prefill_segment=2048, lab_interleave_rounds=2))
    info = b.start(lambda m: None)
    assert b.ds41 and b.users == 4 and info["users"] == "4" and info["lab_users"] == "4"
    assert info["decode"] == "ds41-dspark" and info["prefix_cache"] == "on" and b.prefix_on
    assert info["prefix_ram_mib"] == "512" and info["prefix_ssd_mib"] == "1024"
    assert info["prefill_segment"] == "2048" and info["interleave_rounds"] == "2" and ssd_dir.is_dir()
    for rid, ids in ((1, [5, 6, 7]), (2, [8, 9]), (3, [10, 11, 12, 13]), (4, [14, 15])):
        b.submit(rid, GenRequest(max_new=5, ids=ids, sampling=None, keys={}))
    done, toks = {}, {1: [], 2: [], 3: [], 4: []}
    def on_ev(ev):
        if ev.kind == "token":
            toks[ev.rid].append(ev.token)
        elif ev.kind == "done":
            done[ev.rid] = ev
    for _ in range(50):
        act, q = b.step(on_ev, wait_ms=5)
        if act == 0 and q == 0 and len(done) == 4:
            break
    assert len(done) == 4 and all(done[r].finish == "length" and len(toks[r]) == 5 for r in (1, 2, 3, 4))
    b.close()


def test_deepseek_prefix_cache_resume_and_save_restore_over_protocol(fake_lib, tmp_path):
    d, pack = ds41_dir(tmp_path)
    p = subprocess.Popen([str(ENGINE), "--serve", "--backend", "lab", "--lab-lib", str(fake_lib), "--lab-model", str(d),
                          "--lab-pack", str(pack), "--context", "32768", "--lab-prefix-ram-mib", "512"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
                         env={k: v for k, v in os.environ.items() if k not in FAKE_ENV})
    try:
        head = read_until(p, ("READY",))
        assert head[-1] == "READY 32768 stop", head
        info = dict(w.split("=", 1) for x in head if x.startswith("INFO ") for w in x[5:].split() if "=" in w)
        assert info["lab_model"] == "deepseek-v4.1-flash" and info["prefix_cache"] == "on" and info["prefix_ram_mib"] == "512"
        turn1 = list(range(100, 120))
        p.stdin.write(f"GEN 5 {','.join(map(str, turn1))}\n"); p.stdin.flush()
        first = read_until(p, ("DONE", "ERR"))
        toks = [int(x.split()[1]) for x in first if x.startswith("T ")]
        assert first[-1].split()[8] == "0" and not any(x.startswith("RESUME") for x in first)
        p.stdin.write(f"GEN 3 {','.join(map(str, turn1 + toks + [7]))}\n"); p.stdin.flush()
        second = read_until(p, ("DONE", "ERR"))
        assert second[0] == "RESUME 25" and second[-1].split()[8] == "25"
        f = tmp_path / "ds41.sess"
        p.stdin.write(f"SAVE {f}\n"); p.stdin.flush()
        saved = read_until(p, ("SAVED", "SERR", "FATAL"))[-1].split()
        assert saved[0] == "SAVED" and int(saved[1]) > 0 and int(saved[2]) == f.stat().st_size
        p.stdin.write(f"RESTORE {f}\n"); p.stdin.flush()
        restored = read_until(p, ("RESTORED", "SERR", "FATAL"))[-1].split()
        assert restored[0] == "RESTORED" and restored[1] == saved[1]
        p.stdin.write("QUIT\n"); p.stdin.flush()
        assert p.wait(timeout=20) == 0
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def test_deepseek_accepts_dspark_and_adapt_options(fake_lib, tmp_path, clean_env):
    d, pack = ds41_dir(tmp_path)
    dsf = tmp_path / "dspark.gguf"
    dsf.write_bytes(b"\0")
    b = L.LabBackend(ns_for(fake_lib, d, lab_mtp=None, context=32768, lab_pack=str(pack),
                            lab_dspark=str(dsf), lab_dspark_conf=0.5, lab_dspark_cum=0.0, lab_dspark_block=5,
                            lab_adapt_every=32, lab_adapt_swaps=1))
    info = b.start(lambda m: None)
    assert info["decode"] == "ds41-dspark" and info["lab_dspark_block"] == "5"
    assert info["lab_adapt_every"] == "32" and info["lab_adapt_swaps"] == "1"
    b.close()
    for bad in (dict(lab_dspark_block=6), dict(lab_dspark_conf=1.5), dict(lab_dspark_cum=-0.1)):
        with pytest.raises(ValueError):
            L.LabBackend(ns_for(fake_lib, d, lab_mtp=None, context=32768, lab_pack=str(pack), lab_dspark=str(dsf), **bad))
