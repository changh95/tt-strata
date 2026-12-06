"""P1 RP2b step 1: the GDN block's CPU oracle and bit-level helpers (tt/slab/gdn_stats.py), the tap (tt/slab/gdn_tap.py) on a fake
demo class, and slab_check's gdn mode (tt/tools/slab_check_gdn.py) end to end on a fake engine. CPU only."""
import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
sys.path.insert(0, str(TT / "tools"))
sys.path.insert(0, str(TT / "engine"))
from slab import gdn_stats as G         # noqa: E402
from slab import gdn_tap as T           # noqa: E402

PKG = "models.demos.blackhole.qwen38_flash_next"


def demo_reference():
    """The demo's torch-only reference module (reference.py imports torch, math, dataclasses, typing only), loaded by file path."""
    import paths
    f = paths.DEMO_DIR / "reference.py"
    if not f.exists():
        pytest.skip("the demo is not on this machine")
    spec = importlib.util.spec_from_file_location("qwen38_reference_gdn", f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def random_chip(g, rows, scale=1.0):
    """One chip's projection [rows, 4160] (BF16 values; a / b only in their 12 columns), history [32, 2560] (rows 0..2), state, weights."""
    p = torch.zeros(rows, G.PROJECTION_WIDTH, dtype=torch.float64)
    p[:, :G.A_COLUMN] = torch.randn(rows, G.A_COLUMN, generator=g, dtype=torch.float64) * scale
    p[:, G.A_COLUMN:G.A_COLUMN + G.HEADS] = torch.randn(rows, G.HEADS, generator=g, dtype=torch.float64)
    p[:, G.B_COLUMN:G.B_COLUMN + G.HEADS] = torch.randn(rows, G.HEADS, generator=g, dtype=torch.float64)
    p = p.to(torch.bfloat16)
    hist = torch.zeros(G.TILE, G.QKV_WIDTH, dtype=torch.bfloat16)
    hist[:3] = (torch.randn(3, G.QKV_WIDTH, generator=g) * scale).to(torch.bfloat16)
    state = (torch.randn(G.HEADS, G.HEAD_DIM, G.HEAD_DIM, generator=g) * 0.05).float()
    taps = [(torch.randn(G.QKV_WIDTH, generator=g) * 0.5).to(torch.bfloat16) for _ in range(4)]
    dt = torch.randn(G.HEADS, generator=g).float()
    na = (-torch.exp(torch.randn(G.HEADS, generator=g))).float()
    norm = (1 + 0.1 * torch.randn(G.HEAD_DIM, generator=g)).to(torch.bfloat16)
    return p, hist, state, G.host_weights(taps, dt, na, norm), (taps, dt, na, norm)


def test_the_oracle_is_the_demos_reference_math():
    """conv + silu, the gates, the gated delta rule (normalized q / k, q scaled, value head h on key head h // 3) and the gate, against
    the demo's reference.py on the same values (it runs float32: agreement to float32; a wrong layout or convention is off by O(1))."""
    ref = demo_reference()
    g = torch.Generator().manual_seed(3)
    rows = 40
    p, hist, state, w, _ = random_chip(g, rows, scale=0.5)
    orc = G.oracle(p, hist, state, w)
    # conv: the reference's depthwise conv1d over [B, C, S] with the history as its initial state, silu
    conv, _ = ref.causal_depthwise_conv1d(p[:, :G.QKV_WIDTH].double().t().unsqueeze(0), w["taps"].t().contiguous(),
                                          initial_state=hist[:3].double().t().unsqueeze(0), activation="silu")
    x = conv[0].t()
    assert G.stats(torch.cat([orc["q"], orc["k"], orc["v"]], dim=1), x)["rel"] < 1e-12
    # the recurrence: the reference's serial float32 rule on [B, S, H, D] with the GQA expansion done as the torch model does
    q = x[:, :G.QK_WIDTH].reshape(1, rows, G.QK_HEADS, G.HEAD_DIM).repeat_interleave(G.GQA, dim=2)
    k = x[:, G.QK_WIDTH:2 * G.QK_WIDTH].reshape(1, rows, G.QK_HEADS, G.HEAD_DIM).repeat_interleave(G.GQA, dim=2)
    v = x[:, 2 * G.QK_WIDTH:].reshape(1, rows, G.HEADS, G.HEAD_DIM)
    a = p[:, G.A_COLUMN:G.A_COLUMN + G.HEADS].double()
    b = p[:, G.B_COLUMN:G.B_COLUMN + G.HEADS].double()
    log_decay = (w["neg_exp_A"] * torch.nn.functional.softplus(a + w["dt_bias"])).unsqueeze(0)
    out, fin = ref.gated_delta_recurrent(q.float(), k.float(), v.float(), log_decay.float(), torch.sigmoid(b).unsqueeze(0).float(),
                                         state.unsqueeze(0), l2_normalize_qk=True)
    assert G.stats(orc["o"], out[0].permute(1, 0, 2).double())["rel"] < 1e-5
    assert G.stats(orc["fin"], fin[0].double())["rel"] < 1e-5
    # the gate: per-head RMSNorm times the weight, times sigmoid(z), token-major
    o = out[0].double()                                                       # [T, 12, 128]
    n = o * torch.rsqrt(o.square().mean(-1, keepdim=True) + 1e-6) * w["norm"]
    z = p[:, G.QKV_WIDTH:G.QKV_WIDTH + G.VALUE_WIDTH].double().reshape(rows, G.HEADS, G.HEAD_DIM)
    assert G.stats(orc["gated"], (n * torch.sigmoid(z)).reshape(rows, -1))["rel"] < 1e-5


def test_the_padded_form_zeroes_beta_and_g_past_the_committed_rows():
    g = torch.Generator().manual_seed(4)
    rows, accepted = 64, 32
    p, hist, state, w, _ = random_chip(g, rows)
    full, padded = G.oracle(p, hist, state, w), G.oracle(p, hist, state, w, accepted)
    assert bool((padded["beta"][accepted:] == 0).all()) and bool((padded["g"][accepted:] == 0).all())
    assert torch.equal(padded["beta"][:accepted], full["beta"][:accepted])
    # identity updates past the committed rows: the final state is the state after `accepted` rows
    head = G.oracle(p[:accepted], hist, state, w)
    assert G.stats(padded["fin"], head["fin"])["rel"] < 1e-12
    mask = torch.zeros(rows)
    mask[:accepted] = 1.0
    assert G.accepted_of(mask, rows) == accepted and G.accepted_of(None, rows) == rows
    mask[40] = 1.0
    with pytest.raises(ValueError):
        G.accepted_of(mask, rows)


def test_history_and_bit_level_helpers():
    g = torch.Generator().manual_seed(5)
    p = torch.randn(96, G.PROJECTION_WIDTH, generator=g).to(torch.bfloat16)
    h = G.history(p, 64)
    assert torch.equal(h[:3], p[61:64, :G.QKV_WIDTH]) and bool((h[3:] == 0).all()) and h.shape == (32, G.QKV_WIDTH)
    a = torch.tensor([1.0, 0.0, -2.0], dtype=torch.bfloat16)
    b = torch.tensor([1.0, -0.0, -2.0], dtype=torch.bfloat16)
    assert torch.equal(a, b)                                     # values agree ...
    r = G.bitequal(a, b)
    assert not r["equal"] and r["differ"] == 1 and r["zero_sign_only"] == 1 and r["first"] == [1]   # ... bits do not
    assert G.bitequal(a, a.clone())["equal"]
    assert G.bitequal(a.float(), a.float())["equal"] and not G.bitequal(a, a.float())["equal"]
    assert G.zero_signs(torch.tensor([0.0, -0.0, -0.0, 3.0])) == {"pos_zero": 1, "neg_zero": 2, "nonzero": 1}
    hm = torch.arange(G.HEADS * 64, dtype=torch.float32).reshape(G.HEADS, 2, 32, 1)          # [12, NC, 32, 1]: head h, row t at h*T + t
    tm = G.heads_to_tokens(hm, 64)
    assert tm.shape == (64, G.HEADS) and float(tm[5, 3]) == 3 * 64 + 5


def test_gdn_layers_argument():
    import argparse
    import slab_check_gdn as SG
    assert SG.gdn_layers("0,22,46") == [0, 22, 46]
    for bad in ("3", "0,0", "47", "", "x", "48"):
        with pytest.raises(argparse.ArgumentTypeError):
            SG.gdn_layers(bad)


# ---------------------------------------------------------------------------------------------- a fake device and demo

class Dev:
    """A mesh tensor: per chip torch data (its own dtype), a device."""

    def __init__(self, chips, tag=""):
        self.chips, self.tag = list(chips), tag
        self.shape = list(chips[0].shape)

    def device(self):
        return "mesh"


def fake_ttnn(calls):
    t = types.ModuleType("ttnn")
    t.tracing, t.capture = [False], [False]
    t.DRAM_MEMORY_CONFIG, t.TILE_LAYOUT, t.bfloat16, t.float32 = "DRAM", "TILE", torch.bfloat16, torch.float32
    t.BufferType = types.SimpleNamespace(L1="L1", DRAM="DRAM")
    t.is_trace_capture_active = lambda mesh: t.tracing[0]
    t.graph = types.SimpleNamespace(is_graph_capture_active=lambda: t.capture[0])
    t.clone = lambda x, memory_config=None: (calls.append(("clone", x.tag)), Dev([c.clone() for c in x.chips], "copy-" + x.tag))[1]

    def copy(src, dst):
        calls.append(("copy", src.tag, dst.tag))
        for s, d in zip(src.chips, dst.chips):
            d.copy_(s)
    t.copy = copy
    t.deallocate = lambda x: calls.append(("free", x.tag))
    t.from_torch = lambda x, dtype=None, layout=None, device=None, memory_config=None: Dev([x.to(dtype) for _ in range(4)], "host")
    t.get_device_tensors = lambda x: x.chips
    t.to_torch = lambda d: d
    t.get_allocator_base_address = lambda mesh, kind: 153536
    t.get_memory_view = lambda mesh, kind: types.SimpleNamespace(
        block_table=[{"address": 1459776, "size": 68416, "allocated": "yes"}, {"address": 153536, "size": 1306240, "allocated": "no"}],
        total_bytes_allocated_per_bank=68416, total_bytes_free_per_bank=1306240, largest_contiguous_bytes_free_per_bank=1306240)
    t.synchronize_device = lambda mesh: None
    return t


def fake_demo(chips_of_layer, rows):
    """A fake demo gdn module: Qwen38TTNNGDN whose slab forward computes the chain from gdn_stats' oracle on its chips' projection (BF16 /
    fp32 outputs, as the device holds them), through the methods the tap wraps, and the module's prefill_linear / active_pad."""
    mod = types.ModuleType(f"{PKG}.ttnn.gdn")
    mod.calls = []

    def prefill_linear(activation, weight, *args, **kwargs):
        mod.calls.append(("linear", activation.shape[-1]))
        return Dev([torch.zeros(1, 1, rows, 4160 if activation.shape[-1] == 2560 else 2560, dtype=torch.bfloat16)] * 4)
    mod.prefill_linear = prefill_linear
    mod.active_pad = lambda constants: constants.pad

    class Qwen38TTNNGDN:
        def __init__(self, layer):
            self.layer = layer
            taps, dt, na, norm = zip(*[c[4] for c in chips_of_layer[layer]])          # per chip
            self.weights = types.SimpleNamespace(
                layer_index=layer, conv_taps=tuple(Dev([taps[c][i].reshape(1, 1, 1, -1) for c in range(4)]) for i in range(4)),
                dt_bias=Dev([d.reshape(1, 1, 1, -1) for d in dt]), neg_exp_A=Dev([a.reshape(1, 1, 1, -1) for a in na]),
                norm=Dev([n.reshape(1, 1, 1, -1) for n in norm]))
            self._w = [c[3] for c in chips_of_layer[layer]]
            self.mesh_device = "mesh"

        def _project_rows_linear(self, full_hidden, rows_state):
            return Dev([c[0].reshape(1, 1, rows, -1).clone() for c in chips_of_layer[self.layer]], "projected")

        def _chunk_rows(self, rows_state, initial_state, committed_mask=None, committed_mask_c=None):
            o, fin = [], []
            for c in range(4):
                q = G.l2norm(rows_state.q.chips[c][0, 0].double().reshape(rows, 4, 128)) / math.sqrt(128)
                k = G.l2norm(rows_state.k.chips[c][0, 0].double().reshape(rows, 4, 128))
                v = rows_state.v.chips[c][0, 0].double().reshape(rows, 12, 128)
                oo, ff = G.recurrence(q, k, v, rows_state.beta.chips[c][0, 0].double(), rows_state.g.chips[c][0, 0].double(),
                                      initial_state.chips[c][0])
                o.append(oo.float())
                fin.append(ff.float().unsqueeze(0))
            return Dev(o, "o"), Dev(fin, "fin")

        def forward_rows(self, hidden_rows, state, rows_state, *, full_tile=False):
            projected = self._project_rows_linear(None, rows_state)
            pad = mod.active_pad(rows_state.constants)
            accepted = G.accepted_of(None if pad is None else pad.mask_fp32.chips[0].reshape(-1), rows)
            for c in range(4):
                p, w = projected.chips[c][0, 0], self._w[c]
                x = G.conv_silu(p, rows_state.history.chips[c][0, 0], w["taps"]).to(torch.bfloat16)
                beta, g = G.gates(p, w, accepted if accepted < rows else None)
                rows_state.q.chips[c].copy_(x[:, :512].reshape(1, 1, rows, 512))
                rows_state.k.chips[c].copy_(x[:, 512:1024].reshape(1, 1, rows, 512))
                rows_state.v.chips[c].copy_(x[:, 1024:].reshape(1, 1, rows, 1536))
                rows_state.beta.chips[c].copy_(beta.float().reshape(1, 1, rows, 12))
                rows_state.g.chips[c].copy_(g.float().reshape(1, 1, rows, 12))
            o, fin = self._chunk_rows(rows_state, initial_state=state.recurrent)
            gated = Dev([G.gate(o.chips[c].double(), projected.chips[c][0, 0], self._w[c]).to(torch.bfloat16).reshape(1, 1, rows, -1)
                         for c in range(4)], "gated")
            mod.prefill_linear(gated, None)
            for c in range(4):
                rows_state.output.chips[c].copy_(gated.chips[c][..., :640])
            rows_state._last = (projected, accepted)
            return types.SimpleNamespace(hidden_rows=rows_state.output, final_state=fin)

        def commit_rows_full(self, state, rows_state, final_state):
            projected, accepted = rows_state._last
            for c in range(4):
                state.recurrent.chips[c].copy_(final_state.chips[c])
                rows_state.history.chips[c].copy_(G.history(projected.chips[c][0, 0], accepted).reshape(1, 1, 32, -1))
    mod.Qwen38TTNNGDN = Qwen38TTNNGDN
    return mod


def rows_state_of(rows, pad=None):
    z = lambda shape, dtype=torch.bfloat16: Dev([torch.zeros(*shape, dtype=dtype) for _ in range(4)])     # noqa: E731
    return types.SimpleNamespace(
        constants=types.SimpleNamespace(rows=rows, tile_rows=rows, pad=pad), history=z((1, 1, 32, 2560)),
        q=z((1, 1, rows, 512)), k=z((1, 1, rows, 512)), v=z((1, 1, rows, 1536)), beta=z((1, 1, rows, 12), torch.float32),
        g=z((1, 1, rows, 12), torch.float32), output=z((1, 1, rows, 640)))


def pad_of(rows, accepted):
    m = torch.zeros(1, 1, rows, 1)
    m[0, 0, :accepted] = 1.0
    return types.SimpleNamespace(mask_fp32=Dev([m.clone() for _ in range(4)], "mask"))


def test_the_tap_keeps_each_form_stamps_and_warms_once(monkeypatch):
    rows = 64
    g = torch.Generator().manual_seed(6)
    layers = {L: [random_chip(g, rows, 0.5) for _ in range(4)] for L in (0, 1)}
    mod = fake_demo(layers, rows)
    calls = []
    t = fake_ttnn(calls)
    monkeypatch.setenv("SLAB_TAP_GDN_LAYERS", "0")
    monkeypatch.setenv("SLAB_TAP_ROWS", str(rows))
    T.TAP.clear()
    T.INSTALLED.clear()
    orig = mod.Qwen38TTNNGDN.forward_rows
    info = T.install(lambda name: mod, t)
    assert T.install(lambda name: mod, t) is info and "gdn.prefill_linear" in info["installed"]
    warmed = []
    T.WARM.append(lambda gdn, key, entry: warmed.append(key))
    try:
        state = types.SimpleNamespace(recurrent=Dev([torch.zeros(1, 12, 128, 128) for _ in range(4)], "rec"))
        rs_full, rs_pad = rows_state_of(rows), rows_state_of(rows, pad_of(rows, 32))
        for layer in (0, 1):
            m = mod.Qwen38TTNNGDN(layer)
            for rs in (rs_full, rs_pad, rs_full):
                r = m.forward_rows(None, state, rs)
                m.commit_rows_full(state, rs, r.final_state)
        assert set(T.TAP) == {(0, "full"), (0, "padded")}
        e = T.TAP[(0, "full")]
        assert set(T.NAMES) - {"mask", "g_c"} <= set(e) and "mask" not in e and "g_c" not in e and "mask" in T.TAP[(0, "padded")]
        assert e["forwards"] == 2 and e["commits"] == 2 and warmed == [(0, "full"), (0, "padded")]
        assert e["l1"]["lowest_block"] == 1459776 and e["l1"]["base"] == 153536
        assert float(e["stamp"].chips[0][0, 0, 0, 0]) == 1.0
        assert T.reset_stamps(t) == 2 and float(e["stamp"].chips[0][0, 0, 0, 0]) == 0.0
        assert e["gated"].shape[-1] == 1536 and e["projected"].shape[-1] == 4160 and T.CURRENT[0] is None
        # a first call under a trace capture keeps nothing (a clone there would allocate inside the capture)
        monkeypatch.setenv("SLAB_TAP_GDN_LAYERS", "0,1")
        t.tracing[0] = True
        n = len([c for c in calls if c[0] == "clone"])
        m = mod.Qwen38TTNNGDN(1)
        r = m.forward_rows(None, state, rs_full)
        m.commit_rows_full(state, rs_full, r.final_state)
        assert T.LATE == [(1, "full")] and (1, "full") not in T.TAP and len([c for c in calls if c[0] == "clone"]) == n
        t.tracing[0] = False
    finally:
        monkeypatch.setitem(sys.modules, "ttnn", t)
        T.release()
        T.uninstall()
    assert not T.TAP and not T.INSTALLED and mod.Qwen38TTNNGDN.forward_rows is orig and not T.LATE


def test_the_gdn_mode_end_to_end_on_a_fake_engine(monkeypatch, tmp_path):
    """slab_check gdn on a fake engine: the tap goes in at the environment check; the warm pass runs a full and a padded slab of every
    GDN layer eagerly; the p0 request a full slab, the last request a full then a padded one; each fresh (layer, form) is read per chip,
    analyzed against the oracle (the fake demo is the oracle rounded to the device's dtypes) and passes the contract; the stale form of
    the p0 request is not read; the tap is released and uninstalled, the engine closed."""
    import engine_demo
    import engine_main as M
    import slab_check as S
    import slab_check_gdn as SG
    rows = 64
    g = torch.Generator().manual_seed(7)
    gdn_layers = [L for L in range(8) if L % 4 != 3]
    layers = {L: [random_chip(g, rows, 0.5) for _ in range(4)] for L in gdn_layers}
    mod = fake_demo(layers, rows)
    calls = []
    t = fake_ttnn(calls)
    monkeypatch.setitem(sys.modules, "ttnn", t)
    monkeypatch.setitem(sys.modules, f"{PKG}.ttnn.gdn", mod)
    mesh = types.SimpleNamespace(set_program_cache_misses_allowed=lambda v: None)
    state = types.SimpleNamespace(recurrent=Dev([torch.zeros(1, 12, 128, 128) for _ in range(4)], "rec"))
    rs = {"full": rows_state_of(rows), "padded": rows_state_of(rows, pad_of(rows, 32))}
    modules = [mod.Qwen38TTNNGDN(L) for L in gdn_layers]

    class Backend:
        def __init__(self, ens):
            self.session = types.SimpleNamespace(chain=types.SimpleNamespace(mesh=mesh, misses_forbidden=True))

        def start(self, log):
            engine_demo.DeviceRuntime._check_env(object())
            for form in ("full", "padded"):
                self.slab(form)
            return {"replay": "pass"}

        def slab(self, form):
            for m in modules:
                r = m.forward_rows(None, state, rs[form])
                m.commit_rows_full(state, rs[form], r.final_state)

        def generate(self, req, hooks):
            for form in (("full",) if len(req.ids) > 3 else ("full", "padded")):
                self.slab(form)
            return types.SimpleNamespace(finish="length")

        def close(self):
            return []
    monkeypatch.setattr(engine_demo.DeviceRuntime, "_check_env", lambda self: None)
    monkeypatch.setattr(engine_demo, "DemoBackend", Backend)
    monkeypatch.setattr(M, "pin_cpus", lambda ens: None)
    monkeypatch.setattr(M, "demo_environment", lambda ens: None)
    ids = tmp_path / "prompts.jsonl"
    ids.write_text('{"name": "a", "ids": [1, 2, 3, 4]}\n{"name": "b", "ids": [5, 6, 7]}\n')
    ns = types.SimpleNamespace(gdn_layers=[0, 6], rows=rows, prompt_ids=str(ids), p0_prompt_name="a", p0_tokens=2560, prompt_name="b",
                               engine_argv=[], gdn_fused=False, reps=2)
    T.TAP.clear()
    T.INSTALLED.clear()
    rep = SG.run_gdn(ns, types.SimpleNamespace(), lambda m: None)
    assert "error" not in rep and not rep["close_errors"] and "release_error" not in rep
    assert rep["verdict_contract"]["pass"], rep["verdict_contract"]
    assert set(rep["p0"]) == {"0:full", "0:padded", "6:full", "6:padded"}
    assert rep["p0"]["0:padded"] == {"fresh": False, "stamp": 0.0} and rep["last"]["0:padded"]["fresh"]
    a = rep["last"]["6:padded"]
    assert a["accepted"] == 32 and a["rows"] == rows and a["contract"]["pass"]
    o = a["oracle"]
    for name in ("q", "k", "v", "gated"):
        assert o[name][0] > 0.9999 and o[name][1] < 1e-2          # the fake is the oracle in BF16
    for name in ("beta", "g"):
        assert o[name][1] < 1e-5                                   # ... and fp32
    for name in ("o", "fin"):
        assert o[name][0] > 0.9999 and o[name][1] < 1e-2          # (the fake's recurrence reads the BF16 q / k / v)
    assert rep["l1"]["0:full"]["lowest_block"] == 1459776
    assert not T.TAP and not T.INSTALLED
    assert S.TAPPED["gdn"] == ("prefill_gdn", ("QWEN38_SLAB_GDN",))


def test_check_fused_compares_bits_in_each_layout(monkeypatch):
    """check_fused on fake fused programs that write the chain's own values in their layouts (v token-major, beta / g head-major
    [12, NC, 32, 1], the z sigmoid, gated, the history): every comparison equal; one flipped zero sign in v is caught."""
    import contextlib
    import slab_check_gdn as SG
    rows, accepted = 64, 32
    g = torch.Generator().manual_seed(8)
    dev = []
    for _ in range(4):
        p, hist, state, w, _raw = random_chip(g, rows, 0.5)
        orc = G.oracle(p, hist, state, w, accepted)
        dev.append({"projected": p, "v": orc["v"].to(torch.bfloat16), "beta": orc["beta"].float(), "g": orc["g"].float(),
                    "gated": orc["gated"].to(torch.bfloat16), "hist_out": G.history(p, accepted)})
    sig = [torch.sigmoid(d["projected"][:, 2560:4096].float()).to(torch.bfloat16) for d in dev]
    t = fake_ttnn([])
    monkeypatch.setitem(sys.modules, "ttnn", t)
    buf = lambda f: Dev([f(c) for c in range(4)])                                       # noqa: E731
    SG.FUSED[rows] = {"q_c": None, "k_c": None, "v": buf(lambda c: torch.zeros(rows, 1536, dtype=torch.bfloat16)),
                      "beta_c": buf(lambda c: torch.zeros(12, 2, 32, 1)), "g_c": buf(lambda c: torch.zeros(12, 2, 32, 1)),
                      "sig": buf(lambda c: torch.zeros(rows, 1536, dtype=torch.bfloat16)),
                      "gated_pre": buf(lambda c: torch.zeros(rows, 1536, dtype=torch.bfloat16)),
                      "gated_chain": buf(lambda c: torch.zeros(rows, 1536, dtype=torch.bfloat16)),
                      "hist_pre": buf(lambda c: torch.zeros(32, 2560, dtype=torch.bfloat16)),
                      "hist_chain": buf(lambda c: torch.zeros(32, 2560, dtype=torch.bfloat16))}
    flip = [False]

    def fake_pre(entry, f, rows_):
        b = SG.FUSED[rows_]
        for c, d in enumerate(dev):
            b["v"].chips[c].copy_(d["v"])
            if flip[0] and c == 2:                                # a SiLU -0.0 the chain's mask multiply would have made +0.0
                d["v"][5, 7] = 0.0
                b["v"].chips[c][5, 7] = -0.0
            full_beta = torch.sigmoid(d["projected"][:, 4128:4140].double()).float()          # pre does not mask the padded rows
            b["beta_c"].chips[c].copy_(full_beta.t().reshape(12, 2, 32, 1))
            b["g_c"].chips[c].copy_(torch.cat([d["g"][:accepted], torch.full((rows - accepted, 12), -1.0)]).t().reshape(12, 2, 32, 1))
            b["sig"].chips[c].copy_(sig[c])

    def fake_post(entry, rows_, s, which):
        b = SG.FUSED[rows_]
        for c, d in enumerate(dev):
            b[f"gated_{which}"].chips[c].copy_(d["gated"])
            b[f"hist_{which}"].chips[c].copy_(G.history(d["projected"], rows_))
    monkeypatch.setattr(SG, "run_pre", fake_pre)
    monkeypatch.setattr(SG, "run_post", fake_post)
    monkeypatch.setattr(SG, "chain_sigmoid", lambda ttnn, projected: Dev([s.clone() for s in sig]))
    monkeypatch.setattr(SG, "_mods", lambda: (None, None))
    monkeypatch.setattr(SG, "time_fused", lambda *a, **k: {"pre": 0.1, "post_cast": 0.02, "post_norm": 0.05, "a_slab": 6.12})
    guard = types.SimpleNamespace(allowed=contextlib.nullcontext, timed=contextlib.nullcontext)
    ns = types.SimpleNamespace(reps=2)
    entry = {"projected": None}
    rec = SG.check_fused(t, "mesh", entry, {"rows": rows}, dev, accepted, ns, lambda m: None, guard, "last 0:padded")
    assert rec["bitequal"]["pass"], rec["equal"]
    assert "history" not in rec["bitequal"]["gated_on"] and rec["equal"]["history_last_tile_row"]
    assert rec["chips"][0]["padded_g_zero_signs"]["pos_zero"] == (rows - accepted) * 12
    flip[0] = True
    rec = SG.check_fused(t, "mesh", entry, {"rows": rows}, dev, accepted, ns, lambda m: None, guard, "last 0:padded")
    assert not rec["bitequal"]["pass"] and rec["chips"][2]["v"]["zero_sign_only"] == 1
    SG.FUSED.clear()



def test_check_ours_compares_every_row_of_both_forms(monkeypatch):
    """check_ours on fake programs that write the chain's own tensors (the padded form's masked beta / g included) passes bit for bit;
    a history taken from the last tile row instead of the last committed one fails on `history` alone."""
    import contextlib
    import slab_check_gdn as SG
    rows, accepted = 64, 32
    g = torch.Generator().manual_seed(9)
    dev = []
    for _ in range(4):
        p, hist, state, w, _raw = random_chip(g, rows, 0.5)
        orc = G.oracle(p, hist, state, w, accepted)
        dev.append({"projected": p, "q": orc["q"].to(torch.bfloat16), "k": orc["k"].to(torch.bfloat16), "v": orc["v"].to(torch.bfloat16),
                    "beta": orc["beta"].float(), "g": orc["g"].float(), "gated": orc["gated"].to(torch.bfloat16),
                    "hist_out": G.history(p, accepted)})
    sig = [torch.sigmoid(d["projected"][:, 2560:4096].float()).to(torch.bfloat16) for d in dev]
    t = fake_ttnn([])
    monkeypatch.setitem(sys.modules, "ttnn", t)
    shapes = {"q": (rows, 512), "k": (rows, 512), "v": (rows, 1536), "beta": (rows, 12), "g": (rows, 12), "sig": (rows, 1536),
              "gated": (rows, 1536), "hist": (32, 2560)}
    SG.OURS[rows] = {n: Dev([torch.zeros(*s, dtype=torch.float32 if n in ("beta", "g") else torch.bfloat16) for _ in range(4)])
                     for n, s in shapes.items()}
    last_row = [False]

    def fake_pre(entry, f, rows_):
        b = SG.OURS[rows_]
        for c, d in enumerate(dev):
            for n in ("q", "k", "v", "beta", "g"):
                b[n].chips[c].copy_(d[n])
            b["sig"].chips[c].copy_(sig[c])

    def fake_post(entry, rows_, s):
        b = SG.OURS[rows_]
        for c, d in enumerate(dev):
            b["gated"].chips[c].copy_(d["gated"])
            b["hist"].chips[c].copy_(G.history(d["projected"], rows_ if last_row[0] else accepted))
    monkeypatch.setattr(SG, "run_ours_pre", fake_pre)
    monkeypatch.setattr(SG, "run_ours_post", fake_post)
    monkeypatch.setattr(SG, "chain_sigmoid", lambda ttnn, projected: Dev([s.clone() for s in sig]))
    monkeypatch.setattr(SG, "time_ours", lambda *a, **k: {"a_slab": 5.0})
    guard = types.SimpleNamespace(allowed=contextlib.nullcontext, timed=contextlib.nullcontext)
    ns = types.SimpleNamespace(reps=2)
    rec = SG.check_ours(t, "mesh", {"projected": None}, {"rows": rows}, dev, accepted, ns, lambda m: None, guard, "last 0:padded")
    assert rec["bitequal"]["pass"], rec["equal"]
    assert set(rec["bitequal"]["gated_on"]) == {"q", "k", "v", "beta", "g", "gated", "sig_vs_chain", "history"}
    assert rec["chips"][0]["padded_g_zero_signs"]["ours"] == rec["chips"][0]["padded_g_zero_signs"]["chain"]
    last_row[0] = True
    rec = SG.check_ours(t, "mesh", {"projected": None}, {"rows": rows}, dev, accepted, ns, lambda m: None, guard, "last 0:padded")
    assert not rec["bitequal"]["pass"] and [k for k, v in rec["equal"].items() if not v] == ["history"]
    SG.OURS.clear()


def test_the_tap_keeps_the_32_row_chunk_and_check_chunk32_compares_its_g(monkeypatch):
    """SLAB_TAP_GDN_CHUNK32=1: a tapped layer's 32-row chunk (the verify-rows wrap's state) keeps its projection and the wrap's g_c, WARM32
    runs once at its first eager call, the slab keys are untouched; check_chunk32 relays g_c head-major against the chain's g token-major,
    bit for bit."""
    import contextlib
    import slab_check_gdn as SG
    calls = []
    t = fake_ttnn(calls)
    rows = 32
    mod = types.ModuleType(f"{PKG}.ttnn.gdn")
    mod.active_pad = lambda constants: None
    mod.prefill_linear = lambda *a, **k: None
    g = torch.Generator().manual_seed(11)
    head_major = torch.randn(G.HEADS, 1, rows, 1, generator=g)

    class GDN:
        def __init__(self):
            self.weights = types.SimpleNamespace(layer_index=0)
            self.mesh_device = "mesh"

        def _project_rows_linear(self, full_hidden, rows_state):
            return Dev([torch.randn(1, 1, rows, 4160, generator=g).to(torch.bfloat16) for _ in range(4)], "projected")

        def _chunk_rows(self, rows_state, *a, **k):
            raise AssertionError("the wrap's chunk is not tapped")

        def forward_rows(self, hidden_rows, state, rows_state, *, full_tile=False):
            self._project_rows_linear(None, rows_state)
            for c in range(4):
                rows_state.wrap_buffers.g_c.chips[c].copy_(head_major)
            return types.SimpleNamespace(hidden_rows=None, final_state=None)

        def commit_rows_full(self, state, rows_state, final_state):
            raise AssertionError("a 32-row chunk commits through commit_rows")
    mod.Qwen38TTNNGDN = GDN
    monkeypatch.setenv("SLAB_TAP_GDN_LAYERS", "0")
    monkeypatch.setenv("SLAB_TAP_GDN_CHUNK32", "1")
    T.TAP.clear()
    T.INSTALLED.clear()
    T.install(lambda name: mod, t)
    warmed = []
    T.WARM32.append(lambda gdn, key, entry: warmed.append(key))
    try:
        rs = types.SimpleNamespace(constants=types.SimpleNamespace(rows=rows, tile_rows=rows),
                                   wrap_buffers=types.SimpleNamespace(g_c=Dev([torch.zeros(G.HEADS, 1, rows, 1) for _ in range(4)], "g_c")))
        state = types.SimpleNamespace(recurrent=Dev([torch.zeros(1, 12, 128, 128) for _ in range(4)], "rec"))
        for _ in range(2):
            GDN().forward_rows(None, state, rs)
        assert set(T.TAP) == {(0, "chunk32")} and warmed == [(0, "chunk32")]
        entry = T.TAP[(0, "chunk32")]
        assert {"projected", "g_c", "stamp"} <= set(entry) and entry["forwards"] == 2 and "q" not in entry
        token_major = head_major.reshape(G.HEADS, rows).t().contiguous()
        monkeypatch.setitem(sys.modules, "ttnn", t)
        monkeypatch.setattr(SG, "chain_g", lambda ttnn, projected, weights: Dev([token_major.reshape(1, 1, rows, G.HEADS).clone() for _ in range(4)]))
        guard = types.SimpleNamespace(allowed=contextlib.nullcontext)
        rec = SG.check_chunk32(t, "mesh", entry, lambda m: None, guard, "last 0:chunk32")
        assert rec["equal"] and rec["rel_max"] == 0.0
        off = token_major.clone()
        off[3, 5] = off[3, 5] * (1 + 1e-4)
        monkeypatch.setattr(SG, "chain_g", lambda ttnn, projected, weights: Dev([off.reshape(1, 1, rows, G.HEADS).clone() for _ in range(4)]))
        rec = SG.check_chunk32(t, "mesh", entry, lambda m: None, guard, "last 0:chunk32")
        assert not rec["equal"] and rec["chips"][0]["bits"]["first"] == [3, 5]
    finally:
        T.release()
        T.uninstall()
