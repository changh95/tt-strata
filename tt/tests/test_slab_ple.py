"""P1 PLE one-pass: the oracle against the demo's reference math (tt/slab/ple_stats.py), the one-pass op sequence (tt/slab/ple.py) on a
torch-backed stand-in for ttnn (every op it calls, per chip, with use-after-free checks) against that oracle for a full and a padded
slab, the tap (tt/slab/ple_tap.py) on a fake demo class, and slab_check's ple helpers. CPU only."""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
sys.path.insert(0, str(TT / "tools"))
from slab import ple as P                # noqa: E402
from slab import ple_stats as PS         # noqa: E402
from slab import ple_tap as T            # noqa: E402

B, HL, H = 4, 640, 2560


def demo_reference():
    import paths
    f = paths.DEMO_DIR / "reference.py"
    if not f.exists():
        pytest.skip("the demo is not on this machine")
    spec = importlib.util.spec_from_file_location("qwen38_reference_ple", f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def checkpoint_weights(g):
    """The checkpoint's PLE weights (tt/ple.py: key [4 * 2560, 2560], value [2560, 2560], norms [4 * 2560] zero-centred, conv
    [4 * 2560, 1, 4]), small values."""
    return {"key": torch.randn(B * H, H, generator=g, dtype=torch.float64) * 0.02,
            "value": torch.randn(H, H, generator=g, dtype=torch.float64) * 0.02,
            "norm_key": torch.randn(B * H, generator=g, dtype=torch.float64) * 0.1,
            "norm_query": torch.randn(B * H, generator=g, dtype=torch.float64) * 0.1,
            "norm_conv": torch.randn(B * H, generator=g, dtype=torch.float64) * 0.1,
            "conv": torch.randn(B * H, 1, 4, generator=g, dtype=torch.float64) * 0.3}


def device_chips(cw):
    """The device layout per chip (demo ttnn/ple.py:132-146 _prepare_key_weight, :177-217): key [2560, (branch, local 640)], value
    [2560, 640], gammas (1 + w) and taps [4, 640]."""
    out = []
    kb = cw["key"].reshape(B, H, H)                                  # [branch, out hidden, emb]
    for c in range(4):
        cols = slice(c * HL, (c + 1) * HL)
        out.append({"key": kb[:, cols, :].reshape(B * HL, H).t().contiguous(), "value": cw["value"].t()[:, cols].contiguous(),
                    **{n: (1.0 + cw[n]).reshape(B, H)[:, cols].contiguous() for n in ("norm_key", "norm_query", "norm_conv")},
                    "taps": [cw["conv"].reshape(B, H, 4)[:, cols, k].contiguous() for k in range(4)]})
    return out


def reference_pass(ref, cw, r, e, h):
    """tt/ple.py:195-237's equations through the demo's reference helpers, with the embedding given (no host lookup): r [rows, 4 * H],
    e [rows, H], h [4 * H, 9] (the conv state, channel-major)."""
    import torch.nn.functional as F
    key = ref.zero_centered_rms_norm(F.linear(e, cw["key"]), cw["norm_key"], 1e-6, group_size=H).unflatten(-1, (B, H))
    value = F.linear(e, cw["value"])
    query = ref.zero_centered_rms_norm(r, cw["norm_query"], 1e-6, group_size=H).unflatten(-1, (B, H))
    gate = (key * query).sum(dim=-1, keepdim=True) / H ** 0.5
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
    normalized = ref.zero_centered_rms_norm(gated, cw["norm_conv"], 1e-6, group_size=H)
    conv, state = ref.causal_depthwise_conv1d(normalized.t()[None], cw["conv"].squeeze(1), h[None], dilation=3, activation="silu")
    return gated + conv[0].t(), state[0]


def test_the_oracle_is_the_demos_reference_math():
    ref = demo_reference()
    g = torch.Generator().manual_seed(3)
    cw = checkpoint_weights(g)
    rows = 40
    r = torch.randn(rows, B * H, generator=g, dtype=torch.float64)
    e = torch.randn(rows, H, generator=g, dtype=torch.float64)
    h = torch.randn(B * H, 9, generator=g, dtype=torch.float64)
    delta_ref, state_ref = reference_pass(ref, cw, r, e, h)
    w = PS.full_weights(device_chips(cw))
    o = PS.oracle(r.reshape(rows, B, H), e, h.t().reshape(9, B, H), w, gamma="reference")
    # (the reference's norms run in float32, reference.py:26-37: agreement to float32; a wrong layout is off by O(1))
    assert PS.stats(o["delta"].reshape(rows, B * H), delta_ref)["rel"] < 1e-5
    assert PS.stats(o["history"].reshape(9, B * H).t(), state_ref)["rel"] < 1e-5
    o_pad = PS.oracle(r.reshape(rows, B, H), e, h.t().reshape(9, B, H), w, accepted=32, gamma="reference")
    assert torch.equal(o_pad["history"], o["n"][23:32])
    # gamma "demo" (what the demo's norm does): the reference with every branch's norm weights set to branch 0's
    cw0 = {**cw, **{n: cw[n].reshape(B, H)[:1].expand(B, H).reshape(B * H) for n in ("norm_key", "norm_query", "norm_conv")}}
    delta_0, _ = reference_pass(ref, cw0, r, e, h)
    o_demo = PS.oracle(r.reshape(rows, B, H), e, h.t().reshape(9, B, H), w, gamma="demo")
    assert PS.stats(o_demo["delta"].reshape(rows, B * H), delta_0)["rel"] < 1e-5
    assert PS.stats(o_demo["delta"], o["delta"])["rel"] > 0.01                    # and the two differ well beyond rounding
    # with one gamma for all branches the conv input is the same in every branch (rms takes out each branch's gate scale; eps aside)
    assert torch.allclose(o_demo["n"], o_demo["n"][:, :1].expand_as(o_demo["n"]), rtol=1e-4, atol=1e-6)


# ---- a torch-backed stand-in for the ttnn calls tt/slab/ple.py makes (per chip, float64) ----------------------------------------------
class FT:
    def __init__(self, chips, layout="TILE", topo="topo"):
        self.chips, self.layout, self.topo, self.freed = list(chips), layout, topo, False
        self.shape = list(self.chips[0].shape)

    @property
    def padded_shape(self):
        """TILE: the last two dims rounded up to 32 (the device's tiles); ROW_MAJOR: the logical shape."""
        if self.layout != "TILE":
            return list(self.shape)
        return [*self.shape[:-2], *(-(-d // 32) * 32 for d in self.shape[-2:])]

    def c(self):
        if self.freed:
            raise RuntimeError("use after free")
        return self.chips

    def tensor_topology(self):
        return self.topo

    def buffer_address(self):                                   # a view (torch shares the storage) has its source's address
        return self.chips[0].data_ptr()

    def update_tensor_topology(self, t):
        self.topo = t


def subtile_broadcast(a_h, a_w, b_h, b_w):
    """binary_ng's broadcast type from the last two logical dims (get_subtile_broadcast_type, ttnn/cpp/ttnn/operations/eltwise/
    binary_ng/device/binary_ng_device_operation.cpp:217-246, the pinned tree), or None where it throws "Invalid subtile broadcast
    type"."""
    if (a_h, a_w) == (b_h, b_w):
        return "NONE"
    if a_h == 1 and a_w == 1:
        return "SCALAR_A"
    if b_h == 1 and b_w == 1:
        return "SCALAR_B"
    if a_h == 1 and b_w == 1:
        return "ROW_A_COL_B"
    if a_w == 1 and b_h == 1:
        return "ROW_B_COL_A"
    for kind, ok in (("ROW_A", a_h == 1), ("COL_A", a_w == 1), ("ROW_B", b_h == 1), ("COL_B", b_w == 1)):
        if ok:
            return kind
    return None


def fake_ttnn(log):
    t = types.ModuleType("ttnn")
    t.DRAM_MEMORY_CONFIG, t.TILE_LAYOUT, t.ROW_MAJOR_LAYOUT, t.float32, t.bfloat16 = "DRAM", "TILE", "RM", "f32", "bf16"

    def op(name, fn):
        def run(*a, **k):
            log.append(name)
            return fn(*a, **k)
        setattr(t, name, run)
    each = lambda x, f: FT([f(c) for c in x.c()], x.layout)                     # noqa: E731
    op("to_layout", lambda x, layout, memory_config=None: FT([c.clone() for c in x.c()], layout))
    op("all_gather", lambda x, dim, cluster_axis=None, memory_config=None: FT([torch.cat(x.c(), dim=dim)] * len(x.c())))
    op("linear", lambda a, w, memory_config=None, compute_kernel_config=None: FT([x @ y for x, y in zip(a.c(), w.c())]))
    op("slice", lambda x, s, e, memory_config=None: each(x, lambda c: c[tuple(slice(i, j) for i, j in zip(s, e))].clone()))
    op("concat", lambda xs, dim, memory_config=None: FT([torch.cat(cs, dim=dim) for cs in zip(*(x.c() for x in xs))], xs[0].layout))
    op("rms_norm_pre_all_gather", lambda x, dtype=None, memory_config=None, compute_kernel_config=None: each(
        x, lambda c: torch.nn.functional.pad((c * c).sum(-1, keepdim=True), (0, 31))))
    def reshape(x, shape, padded=None):
        if padded is None:
            return each(x, lambda c: c.reshape(shape))
        # (logical, padded): the same tiles relabelled; the padded shape must be the tensor's own
        if list(padded) != x.padded_shape or len(shape) != len(padded) or any(s > p for s, p in zip(shape, padded)):
            raise RuntimeError(f"reshape: padded {list(padded)} is not {x.padded_shape}, or {list(shape)} exceeds it")
        return each(x, lambda c: c[tuple(slice(0, s) for s in shape)].clone())
    op("reshape", reshape)

    def post(x, stats, epsilon, weight=None, memory_config=None, compute_kernel_config=None, dtype=None):
        # a weight is applied as the device does: its first row broadcast down the rows (rmsnorm_post_allgather.cpp:118-133)
        ws = weight.c() if weight is not None else [None] * len(x.c())
        return FT([c * torch.rsqrt(s[..., ::32].sum(-1, keepdim=True) / (c.shape[-1] * len(x.c())) + epsilon)
                   * (1.0 if wt is None else wt[..., :1, :]) for c, s, wt in zip(x.c(), stats.c(), ws)])
    op("rms_norm_post_all_gather", post)

    def bin_(fn):
        def run(a, b, dtype=None, memory_config=None, output_tensor=None):
            if isinstance(b, FT):                      # binary_ng's rule on the last two logical dims; the device throws on the rest
                kind = subtile_broadcast(*a.shape[-2:], *b.shape[-2:])
                if kind is None:
                    raise RuntimeError(f"Invalid subtile broadcast type: {a.shape} by {b.shape}")
                log.append(f"broadcast:{kind}")
            bs = b.c() if isinstance(b, FT) else [b] * len(a.c())
            out = FT([fn(x, y) for x, y in zip(a.c(), bs)])
            if output_tensor is not None:
                output_tensor.chips = out.chips
                return output_tensor
            return out
        return run
    op("multiply", bin_(lambda x, y: x * y))
    op("add", bin_(lambda x, y: x + y))
    op("sum", lambda x, dim, keepdim=False, memory_config=None, compute_kernel_config=None: each(x, lambda c: c.sum(dim, keepdim=keepdim)))
    def fast_reduce_nc(x, dims, output=None, compute_kernel_config=None, memory_config=None):
        # its output's logical shape is the input's padded shape with the dim reduced (fast_reduce_nc_device_operation.cpp:121-127):
        # the tile's other columns become logical; what they hold is not defined (NaN here)
        log.append("fast_reduce_nc")
        padded = x.padded_shape

        def one(c):
            s = c.sum(dims[0], keepdim=True)
            out = torch.full([*s.shape[:-2], *padded[-2:]], float("nan"), dtype=s.dtype)
            out[..., :s.shape[-2], :s.shape[-1]] = s
            return out
        return each(x, one)
    t.experimental = types.SimpleNamespace(fast_reduce_nc=fast_reduce_nc)
    for name, fn in (("abs", torch.abs), ("sqrt", torch.sqrt), ("sign", torch.sign), ("sigmoid", torch.sigmoid),
                     ("silu", torch.nn.functional.silu)):
        op(name, (lambda f: lambda x, memory_config=None: each(x, f))(fn))
    op("clamp", lambda x, min=None, memory_config=None: each(x, lambda c: c.clamp_min(min)))
    op("repeat", lambda x, reps, memory_config=None: each(x, lambda c: c.repeat(*reps)))
    op("permute", lambda x, order, memory_config=None: each(x, lambda c: c.permute(*order).contiguous()))
    op("matmul", lambda a, b, memory_config=None, compute_kernel_config=None: FT([x @ y for x, y in zip(a.c(), b.c())]))

    def copy(src, dst):
        dst.c()
        dst.chips = [c.clone() for c in src.c()]
    op("copy", copy)

    def free(x):
        x.c()
        x.freed = True
    op("deallocate", free)
    op("clone", lambda x, memory_config=None: FT([c.clone() for c in x.c()], x.layout, x.topo))
    return t


def fake_demo_modules(monkeypatch, t):
    pad_mod = types.ModuleType("models.demos.blackhole.qwen38_flash_next.ttnn.slab_pad")
    pad_mod.active_pad = lambda holder: holder.slab_pad if getattr(holder, "slab_pad", None) is not None and holder.slab_pad.active else None
    monkeypatch.setitem(sys.modules, "ttnn", t)
    monkeypatch.setitem(sys.modules, "models.demos.blackhole.qwen38_flash_next.ttnn.slab_pad", pad_mod)


def make_layer(t, chips_w):
    """A PLE layer whose weights are the device layout per chip (FT), and the demo's padded-history commit (layer.py:1365-1393)."""
    def ft(name, shape):
        return FT([c[name].reshape(shape) for c in chips_w])
    w = types.SimpleNamespace(key=ft("key", (1, 1, H, B * HL)), value=ft("value", (1, 1, H, HL)),
                              **{n: ft(n, (1, 1, B, HL)) for n in ("norm_key", "norm_query", "norm_conv")},
                              conv_taps=tuple(FT([c["taps"][k].reshape(1, 1, B, HL) for c in chips_w]) for k in range(4)))
    layer = types.SimpleNamespace(ple=types.SimpleNamespace(weights=w, compute_config=None))

    def commit_padded(kept, pad, rows_state):                       # the demo's: one-hot over the 32-aligned ends of the kept block
        terms = [t.multiply(t.slice(kept, (0, end - 9, 0, 0), (1, end, B, HL)), pick) for end, pick in zip((32, 64, 96, 128), pad.ple_offset_pick)]
        total = terms[0]
        for x in terms[1:]:
            total = t.add(total, x)
        t.copy(total, rows_state.history)
        t.deallocate(kept)
    layer._commit_ple_padded_history = commit_padded
    return layer


def pad_for(accepted: int, rows: int):
    """The demo's slab_pad picks (slab_pad.py:88-102): one-hot on the 128-row block holding row accepted - 1 and on its 32-aligned end."""
    last = accepted - 1
    block, offset = last // 128, (32, 64, 96, 128).index(last % 128 + 1)
    one = lambda n, i: tuple(FT([torch.full((1, 1, 1, 1), float(j == i), dtype=torch.float64)] * 4) for j in range(n))      # noqa: E731
    return types.SimpleNamespace(active=True, accepted=accepted, ple_block_pick=one(rows // 128, block), ple_offset_pick=one(4, offset))


@pytest.mark.parametrize("accepted, gamma", [(None, "reference"), (1824, "reference"), (2048 - 32 * 3, "reference"), (32, "reference"),
                                             (None, "demo"), (1824, "demo")])
def test_the_one_pass_op_sequence_is_the_oracle(monkeypatch, accepted, gamma):
    log = []
    t = fake_ttnn(log)
    fake_demo_modules(monkeypatch, t)
    g = torch.Generator().manual_seed(17)
    chips_w = device_chips(checkpoint_weights(g))
    rows = 2048 if accepted is None or accepted > 128 else 256
    r_full = torch.randn(rows, B, H, generator=g, dtype=torch.float64)
    e_full = torch.randn(rows, H, generator=g, dtype=torch.float64)
    h_full = torch.randn(9, B, H, generator=g, dtype=torch.float64)
    residual = FT([x[None] for x in PS.to_chips(r_full)])
    prepared = types.SimpleNamespace(embedding_rows=FT([e_full[:, c * HL:(c + 1) * HL][None, None] for c in range(4)], "RM"))
    history = FT([h_full[:, :, c * HL:(c + 1) * HL][None] for c in range(4)])
    state = types.SimpleNamespace(history=history, slab_pad=pad_for(accepted, rows) if accepted else None)
    layer = make_layer(t, chips_w)
    monkeypatch.setitem(P.STATS, "gammas", [])
    out = P.inject_slab(layer, residual, prepared, state) if gamma == P.GAMMA else P.inject_slab_with(layer, residual, prepared, state, gamma)
    assert P.STATS["gammas"] == [gamma]                                                   # (the engine's INFO prefill_ple_gamma)
    o = PS.oracle(r_full, e_full, h_full, PS.full_weights(chips_w), accepted, gamma=gamma)
    got = torch.cat([c[0].permute(1, 0, 2) for c in out.c()], dim=2)
    assert PS.stats(got, o["out"])["rel"] < 1e-12 and out.topo == "topo"
    hist = torch.cat([c[0] for c in state.history.c()], dim=2)
    assert torch.allclose(hist, o["history"], rtol=1e-12, atol=1e-12)
    pos = PS.history_positions([c[0] for c in state.history.c()], o["n"], accepted or rows)          # the rows it holds, by position
    assert pos["pass"] and [r["expected"] for r in pos["rows"]] == list(range((accepted or rows) - 9, accepted or rows))
    assert all(r["distinct_neighbours"] > 0 and r["rel"] < 1e-12 for r in pos["rows"])
    assert not residual.freed and not prepared.embedding_rows.freed                     # the hook frees the residual; prepared is the caller's
    assert log.count("all_gather") == 1 + 3 + 1 and log.count("linear") == 2            # one embedding, three norms' stats, the gate
    kinds = {x.split(":")[1] for x in log if x.startswith("broadcast:")}               # binary_ng's broadcasts, each with a rule
    assert {"NONE", "ROW_B", "COL_B"} <= kinds <= {"NONE", "ROW_B", "COL_B", "SCALAR_B"} and ("SCALAR_B" in kinds) == bool(accepted)
    programs = [x for x in log if x != "deallocate" and not x.startswith("broadcast:")]   # (the 7 weight reshapes: once per module)
    # (the 10 weight programs a pass: 3 x (slice, repeat) for the gammas, 4 reshapes for the taps)
    assert len(programs) <= 74 + (3 * rows // 128 + 14 if accepted else 0), len(programs)      # the demo: 939 a slab (d1s)


@pytest.mark.parametrize("accepted, rows", [(1847, 2048), (33, 256), (100, 256), (2047, 2048), (1824, 2048)])
def test_the_tail_folds_commit_takes_the_nine_rows_ending_at_any_accept(monkeypatch, accepted, rows):
    """QWEN38_SLAB_TAIL=fold (docs/tt/prefill-tail-fold.md): a padded slab commits any count, so the history is the nine rows ending at
    row accepted - 1 wherever that falls in its 128-row block; the pad's ple_history_select (tt/patches/p1-prefill-tail) picks them by
    exact 0/1 matmuls, the demo's offset picks are not read. A 32-aligned accept gives the same rows as the demo's picks."""
    log = []
    t = fake_ttnn(log)
    fake_demo_modules(monkeypatch, t)
    monkeypatch.setenv(P.TAIL_ENV, "fold")
    g = torch.Generator().manual_seed(23)
    chips_w = device_chips(checkpoint_weights(g))
    r_full = torch.randn(rows, B, H, generator=g, dtype=torch.float64)
    e_full = torch.randn(rows, H, generator=g, dtype=torch.float64)
    h_full = torch.randn(9, B, H, generator=g, dtype=torch.float64)
    residual = FT([x[None] for x in PS.to_chips(r_full)])
    prepared = types.SimpleNamespace(embedding_rows=FT([e_full[:, c * HL:(c + 1) * HL][None, None] for c in range(4)], "RM"))
    history = FT([h_full[:, :, c * HL:(c + 1) * HL][None] for c in range(4)])
    select = torch.zeros(1, 1, 32, rows, dtype=torch.float64)
    for j in range(9):
        select[0, 0, j, accepted - 9 + j] = 1.0
    pad = types.SimpleNamespace(active=True, accepted=accepted, ple_history_select=FT([select] * 4), ple_block_pick=None, ple_offset_pick=None)
    state = types.SimpleNamespace(history=history, slab_pad=pad)
    layer = make_layer(t, chips_w)
    layer._commit_ple_padded_history = lambda *a: (_ for _ in ()).throw(AssertionError("the demo's offset picks under the fold"))
    out = P.inject_slab(layer, residual, prepared, state)
    o = PS.oracle(r_full, e_full, h_full, PS.full_weights(chips_w), accepted)
    got = torch.cat([c[0].permute(1, 0, 2) for c in out.c()], dim=2)
    assert PS.stats(got, o["out"])["rel"] < 1e-12
    hist = torch.cat([c[0] for c in state.history.c()], dim=2)
    assert torch.allclose(hist, o["history"], rtol=1e-12, atol=1e-12)
    pos = PS.history_positions([c[0] for c in state.history.c()], o["n"], accepted)
    assert pos["pass"] and [r["expected"] for r in pos["rows"]] == list(range(accepted - 9, accepted))
    assert log.count("matmul") == 4                                                    # one select a branch
    with pytest.raises(RuntimeError, match="ple_history_select"):
        P.commit_by_select(t, layer, FT([torch.zeros(1, 4, rows, HL)] * 4), None, state)


@pytest.mark.parametrize("rows, gamma", [(128, "reference"), (32, "reference"), (32, "demo")])
def test_the_chunk_forms_pass_is_the_oracle_and_leaves_the_commit_to_the_demo(monkeypatch, rows, gamma):
    """inject_chunk (the 32- and 128-row chunk forms, demo patch p1-slab-ple 0002): residual + delta as the oracle; rows_state.normalized
    the oracle's conv input rows, token-major [1, rows, 4, 640] (the chunk's own commit reads them); the history untouched; the residual
    rows consumed, the prepared rows the caller's; the same binary_ng broadcasts as the slab pass."""
    log = []
    t = fake_ttnn(log)
    fake_demo_modules(monkeypatch, t)
    g = torch.Generator().manual_seed(23)
    chips_w = device_chips(checkpoint_weights(g))
    r_full = torch.randn(rows, B, H, generator=g, dtype=torch.float64)
    e_full = torch.randn(rows, H, generator=g, dtype=torch.float64)
    h_full = torch.randn(9, B, H, generator=g, dtype=torch.float64)
    residual = FT([x[None] for x in PS.to_chips(r_full)])
    prepared = types.SimpleNamespace(embedding_rows=FT([e_full[:, c * HL:(c + 1) * HL][None, None] for c in range(4)], "RM"))
    history = FT([h_full[:, :, c * HL:(c + 1) * HL][None] for c in range(4)])
    normalized = FT([torch.zeros(1, rows, B, HL, dtype=torch.float64) for _ in range(4)])
    state = types.SimpleNamespace(history=history, normalized=normalized, slab_pad=None)
    layer = make_layer(t, chips_w)
    monkeypatch.setitem(P.STATS, "gammas", [])
    monkeypatch.setitem(P.STATS, "forms", [])
    out = P.inject_chunk(layer, residual, prepared, state) if gamma == P.GAMMA else P.inject_chunk_with(layer, residual, prepared, state,
                                                                                                         gamma)
    assert P.STATS["gammas"] == [gamma] and P.STATS["forms"] == [rows]
    o = PS.oracle(r_full, e_full, h_full, PS.full_weights(chips_w), None, gamma=gamma)
    got = torch.cat([c[0].permute(1, 0, 2) for c in out.c()], dim=2)
    assert PS.stats(got, o["out"])["rel"] < 1e-12 and out.topo == "topo"
    assert state.normalized is normalized and tuple(normalized.c()[0].shape) == (1, rows, B, HL)
    assert torch.allclose(torch.cat([c[0] for c in normalized.c()], dim=2), o["n"], rtol=1e-12, atol=1e-12)
    assert torch.equal(torch.cat([c[0] for c in history.c()], dim=2), h_full) and not history.freed     # the commit stays the demo's
    assert residual.freed and not prepared.embedding_rows.freed
    kinds = {x.split(":")[1] for x in log if x.startswith("broadcast:")}
    assert {"NONE", "ROW_B", "COL_B"} <= kinds <= {"NONE", "ROW_B", "COL_B"}


def test_the_stand_in_refuses_what_binary_ng_refuses():
    """The broadcast rule (binary_ng_device_operation.cpp:217-246) on the shapes inject_slab meets, and the device failure of
    queue168 (ple1, 2026-12-05: "Invalid subtile broadcast type" at the coefficient's multiply): fast_reduce_nc reports its input's
    padded shape (fast_reduce_nc_device_operation.cpp:121-127), so the summed gate was [1, 4, rows, 32], which has no rule against
    [1, 4, rows, 640]; relabelled [1, 4, rows, 1] over the same tiles (ple.py's reshape with the padded shape) it is a column broadcast."""
    rows = 64
    assert subtile_broadcast(rows, 640, rows, 640) == "NONE"
    assert subtile_broadcast(rows, 640, 1, 640) == "ROW_B"                   # the gammas, the taps
    assert subtile_broadcast(rows, 640, rows, 1) == "COL_B"                  # the coefficient
    assert subtile_broadcast(128, 640, 1, 1) == "SCALAR_B"                   # the padded slab's picks
    assert subtile_broadcast(rows, 640, rows, 32) is None and subtile_broadcast(rows, 640, 32, 640) is None
    assert subtile_broadcast(1, 640, rows, 1) == "ROW_A_COL_B" and subtile_broadcast(rows, 1, 1, 640) == "ROW_B_COL_A"
    log: list = []
    t = fake_ttnn(log)
    gathered = FT([torch.randn(4, B, rows, 1, dtype=torch.float64)] * 4)
    value_b = FT([torch.randn(1, B, rows, HL, dtype=torch.float64)] * 4)
    dot = t.experimental.fast_reduce_nc(gathered, dims=[0])
    assert dot.shape == [1, B, rows, 32]
    with pytest.raises(RuntimeError, match="Invalid subtile broadcast type"):
        t.multiply(value_b, dot)
    fixed = t.reshape(dot, (1, B, rows, 1), dot.padded_shape)
    assert fixed.shape == [1, B, rows, 1] and torch.equal(fixed.c()[0], gathered.c()[0].sum(0, keepdim=True))
    assert t.multiply(value_b, fixed).shape == [1, B, rows, HL] and log[-2:] == ["multiply", "broadcast:COL_B"]
    with pytest.raises(RuntimeError):
        t.reshape(dot, (1, B, rows, 1), [1, B, rows, 64])                     # only the tensor's own padded shape


def test_the_tap_keeps_each_slab_form_and_leaves_the_pass_the_demos(monkeypatch):
    monkeypatch.setenv("SLAB_TAP_ROWS", "2048")
    calls = []

    class FTT:
        def __init__(self, tag, shape=(1, 4, 2048, 640)):
            self.tag, self.shape = tag, list(shape)
    tt = types.SimpleNamespace(DRAM_MEMORY_CONFIG="DRAM", graph=types.SimpleNamespace(is_graph_capture_active=lambda: False))
    tt.clone = lambda x, memory_config=None: (calls.append(("clone", x.tag)), FTT("copy-" + x.tag))[1]
    tt.copy = lambda s, d: calls.append(("copy", s.tag))
    tt.deallocate = lambda x: calls.append(("free", x.tag))

    class Layer:
        def _inject_ple_slab(self, residual_rows, prepared, rows_state):
            calls.append(("demo", residual_rows.shape[2]))
            return FTT("out", residual_rows.shape)
    mod = types.SimpleNamespace(Qwen38TTNNDecoderLayer=Layer,
                                active_pad=lambda s: s.slab_pad if s.slab_pad is not None and s.slab_pad.active else None)
    T.TAP.clear()
    T.INSTALLED.clear()
    info = T.install(lambda name: mod, tt)
    try:
        assert info["installed"] == ["Layer._inject_ple_slab"]
        pad = types.SimpleNamespace(active=False)
        state = types.SimpleNamespace(history=FTT("hist", (1, 9, 4, 640)), slab_pad=pad, rows=128)
        prep = types.SimpleNamespace(embedding_rows=FTT("emb", (1, 1, 2048, 640)))
        layer = Layer()
        assert layer._inject_ple_slab(FTT("res"), prep, state).tag == "out"
        pad.active = True
        layer._inject_ple_slab(FTT("res"), prep, state)
        layer._inject_ple_slab(FTT("res", (1, 4, 1024, 640)), prep, state)              # another form's rows: not kept
        assert set(T.TAP) == {"full", "padded"} and T.TAP["full"]["calls"] == 1 and T.TAP["padded"]["calls"] == 1
        assert all(n in T.TAP["padded"] for n in T.NAMES) and T.TAP["padded"]["rows_state"] is state
        assert [c for c in calls if c[0] == "demo"] == [("demo", 2048)] * 2 + [("demo", 1024)]
        assert len([c for c in calls if c[0] == "clone"]) == 10                         # 5 buffers x 2 forms, once each
    finally:
        monkeypatch.setitem(sys.modules, "ttnn", tt)
        T.release()
        T.uninstall()
    assert Layer.__dict__["_inject_ple_slab"].__name__ == "_inject_ple_slab" and not T.TAP and not T.INSTALLED


def test_the_tap_warms_ours_once_a_form_in_its_first_eager_call(monkeypatch):
    """queue176: ours first built after the engine's captures hung on the far slab (the tiled reshape's mapping table, owned by its
    cached program, lay in a capture's freed intermediates). The tap's WARM runs once per form, at the first call, never under a
    trace capture, with the demo's pad still engaged for the padded form."""
    monkeypatch.setenv("SLAB_TAP_ROWS", "2048")
    tracing = {"on": False}
    seen = []

    class FTT:
        def __init__(self, tag, shape=(1, 4, 2048, 640)):
            self.tag, self.shape = tag, list(shape)

        def device(self):
            return "mesh"
    tt = types.SimpleNamespace(DRAM_MEMORY_CONFIG="DRAM", graph=types.SimpleNamespace(is_graph_capture_active=lambda: False),
                               is_trace_capture_active=lambda mesh: mesh == "mesh" and tracing["on"])
    tt.clone = lambda x, memory_config=None: FTT("copy-" + x.tag, x.shape)
    tt.copy = lambda s, d: None
    tt.deallocate = lambda x: None

    class Layer:
        def _inject_ple_slab(self, residual_rows, prepared, rows_state):
            return FTT("out", residual_rows.shape)
    mod = types.SimpleNamespace(Qwen38TTNNDecoderLayer=Layer,
                                active_pad=lambda s: s.slab_pad if s.slab_pad is not None and s.slab_pad.active else None)
    T.TAP.clear()
    T.INSTALLED.clear()
    T.install(lambda name: mod, tt)
    T.WARM.append(lambda layer, form, entry: seen.append((form, entry["rows_state"].slab_pad.active, entry["calls"],
                                                          sorted(n for n in T.NAMES if n in entry))))
    try:
        pad = types.SimpleNamespace(active=False)
        state = types.SimpleNamespace(history=FTT("hist", (1, 9, 4, 640)), slab_pad=pad, rows=128)
        prep = types.SimpleNamespace(embedding_rows=FTT("emb", (1, 1, 2048, 640)))
        layer = Layer()
        layer._inject_ple_slab(FTT("res"), prep, state)                                 # full: the first call warms
        layer._inject_ple_slab(FTT("res"), prep, state)                                 # a later call does not
        pad.active = True
        tracing["on"] = True
        layer._inject_ple_slab(FTT("res"), prep, state)                                 # padded, first call under a trace: no warm
        tracing["on"] = False
        layer._inject_ple_slab(FTT("res"), prep, state)                                 # its later calls do not either
        assert seen == [("full", False, 1, sorted(T.NAMES))]
        T.TAP.clear()
        layer._inject_ple_slab(FTT("res"), prep, state)                                 # padded, first and eager: warms, pad engaged
        assert seen[1:] == [("padded", True, 1, sorted(T.NAMES))]
    finally:
        monkeypatch.setitem(sys.modules, "ttnn", tt)
        T.release()
        T.uninstall()
    assert not T.WARM and not T.INSTALLED and not T.TAP


def test_slab_check_warms_ours_with_both_gammas_and_frees_what_it_made(monkeypatch):
    """slab_check's warm (ple_tap.WARM): ours with each gamma on copies of the tapped inputs, inside the demo's padded pass (the pad
    engaged as the demo left it), the copies and outputs freed, the tapped tensors untouched."""
    import slab_check as S
    log = []
    t = fake_ttnn(log)
    fake_demo_modules(monkeypatch, t)
    g = torch.Generator().manual_seed(23)
    chips_w = device_chips(checkpoint_weights(g))
    rows, accepted = 256, 224
    entry = {"res_in": FT([x[None] for x in PS.to_chips(torch.randn(rows, B, H, generator=g, dtype=torch.float64))]),
             "emb": FT([torch.randn(rows, H, generator=g, dtype=torch.float64)[:, c * HL:(c + 1) * HL][None, None] for c in range(4)], "RM"),
             "hist_in": FT([torch.randn(9, B, H, generator=g, dtype=torch.float64)[:, :, c * HL:(c + 1) * HL][None] for c in range(4)]),
             "layer": make_layer(t, chips_w), "rows_state": types.SimpleNamespace(slab_pad=pad_for(accepted, rows), rows=128)}
    made = []
    clone = t.clone
    monkeypatch.setattr(t, "clone", lambda x, memory_config=None: (made.append(clone(x, memory_config)), made[-1])[1])
    assert S.warm_ours_ple(t, entry, "padded") == "padded"
    assert len(made) == 2 * 3 and all(x.freed for x in made)                           # 2 gammas x (residual, rows, history)
    assert not any(entry[n].freed for n in ("res_in", "emb", "hist_in"))
    assert log.count("all_gather") == 2 * (1 + 3 + 1) and "repeat" in log               # both passes; the demo gamma's repeat


def test_compare_and_the_verdict():
    """The three comparisons: the demo's prefill output against oracle(gamma="demo") (oracle_is_demo), ours against
    oracle(gamma="reference") (kernel, history positions), the control (ours with the demo's gamma) against oracle(gamma="demo")."""
    g = torch.Generator().manual_seed(23)
    chips_w = device_chips(checkpoint_weights(g))
    w = PS.full_weights(chips_w)
    rows = 64
    r = torch.randn(rows, B, H, generator=g, dtype=torch.float64)
    e = torch.randn(rows, H, generator=g, dtype=torch.float64)
    h = torch.randn(9, B, H, generator=g, dtype=torch.float64)
    o_ref, o_demo = PS.oracle(r, e, h, w), PS.oracle(r, e, h, w, gamma="demo")
    chips = lambda t: [t[:, :, c * HL:(c + 1) * HL].float() for c in range(4)]           # noqa: E731
    noisy = lambda xs: [(x + 1e-3 * torch.randn(x.shape, generator=g, dtype=torch.float64)).float() for x in xs]     # noqa: E731
    dev = {"res_in": [x.float() for x in PS.to_chips(r)], "emb": [e[:, c * HL:(c + 1) * HL].float() for c in range(4)],
           "hist_in": chips(h), "accepted": None, "res_out": noisy(PS.to_chips(o_demo["out"])), "hist_out": chips(o_demo["history"])}
    ours = {"res_out": [x.float() for x in PS.to_chips(o_ref["out"])], "hist_out": chips(o_ref["history"])}
    control = {"res_out": [x.float() for x in PS.to_chips(o_demo["out"])], "hist_out": chips(o_demo["history"])}
    rep = PS.compare(dev, ours, w, control)
    v = PS.verdict(rep)
    assert v["pass"] and v["oracle_is_demo"] and v["kernel"] and v["control"] and v["history_positions"] and len(v["chips"]) == 8
    assert rep["ours"]["history_positions"]["pass"] and [r["expected"] for r in rep["ours"]["history_positions"]["rows"]] == list(range(55, 64))
    assert all(c["rel"] > 0.01 for c in rep["ours_vs_demo"]["delta"])               # ours and the demo differ by the gamma's effect
    # the demo read wrongly (its output is the reference's): the check refuses itself
    wrong = {**dev, "res_out": [x.float() for x in PS.to_chips(o_ref["out"])], "hist_out": chips(o_ref["history"])}
    assert not PS.verdict(PS.compare(wrong, ours, w, control))["oracle_is_demo"]
    # ours computing the demo's gammas instead of the reference's: not ours' oracle
    assert not PS.verdict(PS.compare(dev, control, w, control))["kernel"]
    shifted = {**ours, "hist_out": [torch.cat([x[1:], x[:1]], dim=0) for x in ours["hist_out"]]}     # one row off: values close, rows wrong
    rs = PS.compare(dev, shifted, w, control)
    assert not rs["ours"]["history_positions"]["pass"] and not PS.verdict(rs)["pass"] and not PS.verdict(rs)["history_positions"]
    columns = {**ours, "hist_out": [torch.roll(x, 1, dims=2) for x in ours["hist_out"]]}           # the hidden columns moved
    assert not PS.compare(dev, columns, w, control)["ours"]["history_positions"]["pass"]
    branches = {**ours, "hist_out": [x[:, [1, 0, 2, 3], :] for x in ours["hist_out"]]}            # a branch layout swapped
    assert not PS.compare(dev, branches, w, control)["ours"]["history_positions"]["pass"]
    bad = {**ours, "res_out": [x + 1.0 for x in ours["res_out"]]}                     # a broken kernel: far off, the stop
    v2 = PS.verdict(PS.compare(dev, bad, w, control))
    assert not v2["pass"] and not v2["kernel"]
    import slab_check as S
    assert S.ple_contract(dev, ours, rows) and not S.ple_contract({**dev, "emb": dev["emb"][:3] + [dev["emb"][3][:5]]}, ours, rows)
    assert S.ple_summary({"missing": True, "not_warmed": True}) == {"missing": True, "not_warmed": True}
    summ = S.ple_summary({**rep, "verdict": v, "contract": {"pass": True}, "ms": {"ours": 1.0, "demo": 2.0}, "repeat_equal": True})
    assert summ["verdict"] and summ["oracle_is_demo"] and summ["control"] and summ["ours_delta"][1] < 1e-6
    assert summ["control_delta"][1] < 1e-6 and 0 < summ["demo_delta"][1] < 0.01 and summ["demo_vs_reference"][1] > 0.01
    assert summ["ours_vs_demo"]["delta"][1] > summ["ours_vs_demo"]["res_out"][1]       # the delta: the change itself, not the sum


def test_history_positions_tolerate_repeated_rows_and_catch_a_shift():
    """Two identical n rows (a repeated n-gram) cannot tell a shift between them apart, and need not; a shift elsewhere is caught."""
    g = torch.Generator().manual_seed(29)
    n = torch.randn(40, B, H, generator=g, dtype=torch.float64)
    n[33] = n[32]                                                    # rows 32 and 33 the same
    good = [n[31:40, :, c * HL:(c + 1) * HL] for c in range(4)]
    assert PS.history_positions(good, n, 40)["pass"]
    swap = n[31:40].clone()
    swap[[1, 2]] = swap[[2, 1]]                                      # the two identical rows swapped: the same values, still right
    assert PS.history_positions([swap[:, :, c * HL:(c + 1) * HL] for c in range(4)], n, 40)["pass"]
    late = n[30:39]                                                  # one row early everywhere: caught
    assert not PS.history_positions([late[:, :, c * HL:(c + 1) * HL] for c in range(4)], n, 40)["pass"]


def test_compare_chunk_and_its_verdict():
    """ple_stats.compare_chunk / verdict_chunk: the demo's chunk pass against the demo-gamma oracle, ours against the reference's, the
    conv input rows (token-major, as rows_state.normalized holds them) in place of the history; a wrong row of ours fails the kernel."""
    g = torch.Generator().manual_seed(5)
    cw = checkpoint_weights(g)
    w = PS.full_weights(device_chips(cw))
    rows = 32
    r = torch.randn(rows, B, H, generator=g, dtype=torch.float64)
    e = torch.randn(rows, H, generator=g, dtype=torch.float64)
    h = torch.randn(9, B, H, generator=g, dtype=torch.float64)

    def run(gamma):
        o = PS.oracle(r, e, h, w, None, gamma=gamma)
        return {"res_out": PS.to_chips(o["out"]), "norm": [o["n"][:, :, c * HL:(c + 1) * HL] for c in range(4)]}
    dev = {"res_in": PS.to_chips(r), "emb": [e[:, c * HL:(c + 1) * HL] for c in range(4)], "hist_in": [h[:, :, c * HL:(c + 1) * HL]
                                                                                                    for c in range(4)], **run("demo")}
    ours, control = run("reference"), run("demo")
    rep = PS.compare_chunk(dev, ours, w, control)
    v = PS.verdict_chunk(rep)
    assert v["pass"] and v["oracle_is_demo"] and v["kernel"] and v["control"] and rep["rows"] == rows
    bad = {"res_out": ours["res_out"], "norm": [x.clone() for x in ours["norm"]]}
    bad["norm"][2][5] = bad["norm"][2][6]
    assert not PS.verdict_chunk(PS.compare_chunk(dev, bad, w, control))["kernel"]
