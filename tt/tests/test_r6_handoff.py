"""tt/resident/r6_handoff.py (P1 R6 groundwork, docs/tt/resident-r6-handoff.md section 6): the hand-off's mappings against both engines' own
code, device-free.

The plain checks need only numpy. The ones that read the demo (its CPU oracles, `mrope`, the QSA module) or the resident engine
(`qwen36_resident.model`) need torch, and those that import ttnn need the demo's python with TT_VISIBLE_DEVICES= (empty); they skip
elsewhere. Nothing here creates a ttnn tensor: a host-side bf8 conversion would enumerate the chips."""
import importlib
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "resident"))
import paths  # noqa: E402
import r6_handoff as R6  # noqa: E402

DEMO_PKG = "models.demos.blackhole.qwen38_flash_next"


@pytest.fixture(scope="module", autouse=True)
def _forget_the_demo_oracles():
    """tt/ref/ref_oracle.install patches the demo's CPU oracle modules (`<demo>.tt.*`) and refuses when they were imported before it
    (test_ref_a, in the same pytest process): the oracle modules this file imported are dropped again after its tests."""
    before = set(sys.modules)
    yield
    for name in [m for m in sys.modules if m not in before and (m == f"{DEMO_PKG}.tt" or m.startswith(f"{DEMO_PKG}.tt."))]:
        del sys.modules[name]


def _demo(module: str):
    """A module of the demo the engine runs (paths.TT_METAL: STRATA_TT_METAL or the pinned tree)."""
    pytest.importorskip("torch")
    if not (paths.DEMO_DIR / "reference.py").exists():
        pytest.skip("the demo is not on this machine")
    if str(paths.TT_METAL) not in sys.path:
        sys.path.insert(0, str(paths.TT_METAL))
    return importlib.import_module(f"{DEMO_PKG}.{module}")


def _resident():
    pytest.importorskip("torch")
    pytest.importorskip("ttnn")
    os.environ.setdefault("RESIDENT_MODEL", "flashnext")
    from qwen36_resident import common, model
    if common.MODEL != "flashnext":
        pytest.skip("qwen36_resident was imported for another model in this process")
    return model


# ---- plain checks ----------------------------------------------------------------------------------------------------------------------

def test_the_36_gdn_layers_take_copies_0_to_35_in_order():
    assert len(R6.GDN_LAYERS) == 36 and [R6.gdn_copy(layer) for layer in R6.GDN_LAYERS] == list(range(36))
    for layer in (3, 7, 47):
        with pytest.raises(ValueError):
            R6.gdn_copy(layer)


def test_every_chip_holds_its_own_conv_channels():
    chans = [R6.demo_conv_channels(c) for c in range(4)]
    assert all(len(ch) == 2560 and len(set(ch.tolist())) == 2560 for ch in chans)
    assert sorted(np.concatenate(chans).tolist()) == list(range(2 * R6.KEY_WIDTH + R6.VALUE_WIDTH))
    assert chans[1][0] == 512 and chans[1][512] == 2048 + 512 and chans[1][1024] == 4096 + 1536


@pytest.mark.parametrize("users,slot", [(1, 0), (2, 1), (4, 3)])
def test_the_gdn_jobs_move_every_page_once_and_keep_its_bank(users, slot):
    demo = [object() for _ in R6.GDN_LAYERS]
    resident = object()
    jobs = R6.gdn_state_copies(demo, resident, users=users, slot=slot)
    assert len(jobs) == (36 if users == 1 else 36 * 12)
    dst = []
    for src, src_page, to, dst_page, pages, page_bytes in jobs:
        assert to is resident and page_bytes == 4096 and src_page + pages <= R6.GDN_PAGES_PER_LAYER
        for i in range(pages):
            assert (src_page + i) % R6.BANKS == (dst_page + i) % R6.BANKS      # bank-local: an interleaved page p is in bank p % 8
            dst.append(dst_page + i)
    assert len(dst) == len(set(dst)) == 36 * 192
    expected = {((c * 12 + h) * users + slot) * 16 + t for c in range(36) for h in range(12) for t in range(16)}
    assert set(dst) == expected


def test_the_page_copies_move_the_pages():
    a, b = object(), object()
    pages = {id(a): np.arange(10), id(b): np.zeros(20, dtype=int)}
    R6.apply_page_copies(pages, [(a, 2, b, 5, 3, 4096)])
    assert pages[id(b)].tolist() == [0] * 5 + [2, 3, 4] + [0] * 12


@pytest.mark.parametrize("position", [40, 41, 42, 1000, 32767])
def test_the_compact_history_puts_each_age_in_its_ring_slot(position):
    rows = np.random.default_rng(position).standard_normal((36, 3, 2560)).astype(np.float32)
    compact = R6.compact_history(rows, position)
    for age in range(3):
        assert np.array_equal(compact[:, (position + age) % 3], rows[:, age])


def test_the_scatter_mirror_follows_the_pairs():
    order = np.random.default_rng(0).permutation(80)                        # a streamer order of the conv tiles
    rows_ = np.arange(80) // 3
    tiles_ = np.arange(80) % 3
    e = np.arange(32)
    hist_index = (rows_, (tiles_[:, None] * 32 + e).reshape(-1), (order[:, None] * 32 + e).reshape(-1))
    pairs = R6.natural_pairs(hist_index)
    assert pairs[order[7]] == (rows_[7], tiles_[7])
    compact = np.random.default_rng(1).standard_normal((2, 3, 2560)).astype(np.float32)
    hist = R6.scatter_history(compact, pairs, copies=2, slot_elems=1024, streamers=27)
    k = order[7]
    assert np.array_equal(hist[rows_[7] * 2 + 1, 2 * 1024 + tiles_[7] * 32:2 * 1024 + tiles_[7] * 32 + 32], compact[1, 2, k * 32:k * 32 + 32])


@pytest.mark.parametrize("position", [9, 10, 17, 1000, 32766])
def test_the_ple_ring_reads_what_the_demos_shift_register_reads(position):
    """The demo keeps 9 slots, slot 0 = t-9, taps slots 0, 3, 6 (ttnn/ple.py:1209-1224), and shifts every step; the ring of R2 keeps
    slot t mod 9, reads t-9, t-6, t-3, then writes t. Both see the same rows for 30 steps after the hand-off."""
    rng = np.random.default_rng(position)
    shift = [rng.standard_normal(8) for _ in range(9)]
    ring = R6.ple_ring_from_history(np.stack(shift), position)
    for t in range(position, position + 30):
        want = (shift[0], shift[3], shift[6])
        got = R6.ple_ring_taps(ring, t)
        assert all(np.array_equal(w, g) for w, g in zip(want, got))
        new = rng.standard_normal(8)
        shift = shift[1:] + [new]
        ring[R6.ple_ring_slot(t)] = new


@pytest.mark.parametrize("position", [9, 13, 1000, 32766])
def test_the_ple_ring_start_and_its_device_rows(position):
    """The resident ring's layout: start [9, 4, 2560] in slot order (slot = position mod 9) from the 4 chips' [9, 4, 640] histories; the
    device rows per chip [9, 4, 1024], the chip's slice in elements 0..639 and zeros in 640..1023."""
    rng = np.random.default_rng(position)
    chips = [rng.standard_normal((9, 4, 640)).astype(np.float32) for _ in range(4)]
    start = R6.ple_ring_start(chips, position)
    assert start.shape == (9, 4, 2560)
    for i in range(9):                                                       # row i = token P - 9 + i
        slot = (position - 9 + i) % 9
        for chip in range(4):
            assert np.array_equal(start[slot, :, 640 * chip:640 * chip + 640], chips[chip][i])
    image = R6.ple_ring_device_image(start)
    assert image.shape == (4, 9, 4, 1024) and image.nbytes // 4 * 2 == 4 * 73_728   # bf16 bytes per chip: 73,728
    assert not image[:, :, :, 640:].any()
    for chip in range(4):
        assert np.array_equal(image[chip, :, :, :640], start[:, :, 640 * chip:640 * chip + 640])
    taps = R6.ple_ring_taps(start, position)                                 # the first step reads tokens P-9, P-6, P-3
    assert all(np.array_equal(t, np.concatenate([c[k] for c in chips], axis=-1)) for t, k in zip(taps, (0, 3, 6)))
    with pytest.raises(ValueError):
        R6.ple_ring_start(chips[:3], position)


def test_the_ring_select_picks_the_open_blocks_keys():
    for position in (0, 4, 37, 63, 64, 1001):
        s = R6.ring_select_rows(position)
        open_keys = position % 4
        assert s.sum() == open_keys and not s[open_keys:].any()
        for j in range(open_keys):
            assert s[j, position % 32 - open_keys + j] == 1.0              # the kept row of position (P & ~3) + j


def test_the_plan_sizes():
    p = R6.handoff_plan(32000, 32768)
    assert (p["gdn_bytes"], p["conv_bytes"], p["ple_bytes"], p["gdn_jobs"]) == (28_311_552, 552_960, 73_728, 36)
    assert p["qsa_resident_bytes"] == 13 * 35_700_736 == 464_109_568 and p["qsa_read"] == 0
    big = R6.handoff_plan(262000, 262144, qsa_in_place=False)
    assert R6.handoff_plan(262000, 262144)["qsa_resident_bytes"] == 13 * 285_261_824
    assert big["extra_cache_bytes"] == 13 * 262_144 * 544 and big["qsa_written"] == 13 * 262_000 * 544
    assert big["dram_bound_ms"] > 20 * p["dram_bound_ms"]


def test_the_token_state_words():
    assert R6.token_state_words(4000) == {0: 4000, 1: 4000}


# ---- against the demo's own code -----------------------------------------------------------------------------------------------------

def _gdn_weights(seed=11):
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(seed)

    def rnd(*s, scale=1.0):
        return (scale * torch.randn(*s, generator=g)).bfloat16().float()
    return {
        "linear_attn.in_proj_qkv.weight": rnd(10240, 2560, scale=2560 ** -0.5),
        "linear_attn.in_proj_z.weight": rnd(6144, 2560, scale=2560 ** -0.5),
        "linear_attn.in_proj_a.weight": rnd(48, 2560, scale=2560 ** -0.5),
        "linear_attn.in_proj_b.weight": rnd(48, 2560, scale=2560 ** -0.5),
        "linear_attn.conv1d.weight": rnd(10240, 1, 4, scale=0.5),
        "linear_attn.dt_bias": rnd(48, scale=0.5),
        "linear_attn.A_log": (torch.rand(48, generator=g) * 2.0).bfloat16().float(),
        "linear_attn.norm.weight": (1 + rnd(128, scale=0.1)).bfloat16().float(),
        "linear_attn.out_proj.weight": rnd(2560, 6144, scale=6144 ** -0.5),
    }


class _Src:
    """Checkpoint-named tensors of one layer (what flashnext.PackSource.layer returns)."""

    def __init__(self, weights):
        self.w = weights

    def layer(self, i, name):
        return self.w[name].clone()


def _oracle(gdn, weights):
    dims = gdn.Qwen38GDNDimensions(hidden_size=2560, q_heads=16, value_heads=48, key_head_dim=128, value_head_dim=128, conv_kernel=4)
    t = {f: weights[f"linear_attn.{n}"].bfloat16() for f, n in (("qkv", "in_proj_qkv.weight"), ("z", "in_proj_z.weight"),
                                                                 ("a", "in_proj_a.weight"), ("b", "in_proj_b.weight"),
                                                                 ("out", "out_proj.weight"), ("conv", "conv1d.weight"),
                                                                 ("dt_bias", "dt_bias"), ("A_log", "A_log"), ("norm", "norm.weight"))}
    return gdn.Qwen38GDNWeights(layer_idx=0, dimensions=dims, rms_norm_eps=1e-6, output_gate="sigmoid", **t)


def test_the_demo_splits_the_gdn_columns_and_heads_as_r6_reads_them():
    gdn = _demo("tt.gdn")
    w = _oracle(gdn, _gdn_weights())
    rows = {bytes(w.conv[i].float().numpy().tobytes()): i for i in range(w.conv.shape[0])}
    assert len(rows) == 10240                                                # distinct rows: the match below is unambiguous
    for chip in range(4):
        shard = w.device_shard(chip)
        got = [rows[bytes(shard.conv[i].float().numpy().tobytes())] for i in range(shard.conv.shape[0])]
        assert got == R6.demo_conv_channels(chip).tolist()
        heads = list(R6.demo_value_heads(chip))
        assert (shard.a.float() == w.a.float()[heads]).all() and (shard.dt_bias.float() == w.dt_bias.float()[heads]).all()


def test_the_gdn_conv_ring_continues_the_demos_conv():
    """The resident ring (slot (s + age) mod 3 at ring step s; the input of step s replaces slot s mod 3), loaded at the hand-off from the
    demo's three history rows, gives the demo reference's causal conv for 12 more steps."""
    torch = pytest.importorskip("torch")
    ref = _demo("reference")
    g = torch.Generator().manual_seed(3)
    channels, prompt, more = 64, 41, 12
    x = torch.randn(1, channels, prompt + more, generator=g, dtype=torch.float64)
    weight = torch.randn(channels, 4, generator=g, dtype=torch.float64)
    _, state = ref.causal_depthwise_conv1d(x[..., :prompt], weight)          # [1, C, 3]: inputs prompt-3 .. prompt-1
    want, _ = ref.causal_depthwise_conv1d(x[..., prompt:], weight, initial_state=state)
    rows = np.zeros((1, 3, 2560))                                           # [1 copy, 3 ages (oldest first), the chip's columns]
    rows[0, :, :channels] = state[0].T.numpy()
    ring = R6.compact_history(rows, prompt)
    for step in range(more):
        s = prompt + step
        window = [ring[0, R6.conv_ring_slot(s, age), :channels] for age in range(3)] + [x[0, :, s].numpy()]
        got = sum(weight[:, tap].numpy() * window[tap] for tap in range(4))
        assert np.allclose(got, want[0, :, step].numpy(), rtol=1e-12, atol=1e-12)
        ring[0, s % 3, :channels] = x[0, :, s].numpy()


def test_the_ple_ring_continues_the_demos_dilated_conv():
    """The same for the PLE: the demo reference's conv (kernel 4, dilation 3, 9 history rows) against the ring of 9 at slot = position mod 9."""
    torch = pytest.importorskip("torch")
    ref = _demo("reference")
    g = torch.Generator().manual_seed(4)
    channels, prompt, more = 16, 23, 20
    x = torch.randn(1, channels, prompt + more, generator=g, dtype=torch.float64)
    weight = torch.randn(channels, 4, generator=g, dtype=torch.float64)
    _, state = ref.causal_depthwise_conv1d(x[..., :prompt], weight, dilation=R6.PLE_DILATION)
    assert state.shape[-1] == R6.PLE_HISTORY
    want, _ = ref.causal_depthwise_conv1d(x[..., prompt:], weight, initial_state=state, dilation=R6.PLE_DILATION)
    ring = R6.ple_ring_from_history(state[0].T.numpy(), prompt)              # rows = tokens prompt-9 .. prompt-1
    for step in range(more):
        t = prompt + step
        taps = R6.ple_ring_taps(ring, t)
        got = sum(weight[:, k].numpy() * taps[k] for k in range(3)) + weight[:, 3].numpy() * x[0, :, t].numpy()
        assert np.allclose(got, want[0, :, step].numpy(), rtol=1e-12, atol=1e-12)
        ring[R6.ple_ring_slot(t)] = x[0, :, t].numpy()


@pytest.mark.parametrize("position", [0, 1, 999, 2047, 4095, 32767, 131071, 262143])
def test_the_rope_rows_are_the_demos(position):
    torch = pytest.importorskip("torch")
    mrope = _demo("mrope")
    cos, sin = mrope.rope_row(position, mrope.rope_inverse_frequency())
    mine = R6.rope_rows(position)
    assert torch.equal(mine[0], cos.reshape(64)) and torch.equal(mine[1], sin.reshape(64))


def test_the_qsa_cache_contract_r4_reads_in_place():
    """The demo's QSA rules that a resident R4 reading the caches in place relies on (docs/tt/resident-r6-handoff.md section 4.3): a demo
    update that changes one fails here first."""
    pytest.importorskip("ttnn")
    qsa = _demo("ttnn.qsa")
    config = _demo("config")
    assert (qsa.KV_HEADS, qsa.HEAD_DIM, qsa.ROPE_DIM, qsa.INDEX_HEAD_DIM, qsa.COMPRESS_RATIO, qsa.TOKEN_BUDGET) == (2, 256, 64, 128, 4, 2048)
    assert (qsa.CACHE_WRITE_ROWS, qsa.QSA_CACHE_CAPACITY_ALIGNMENT, qsa.MAX_CONTEXT) == (32, 128, 262144)
    assert R6.QSA_KV_ROW_BYTES == 2 * qsa.HEAD_DIM * 2 and R6.QSA_INDEX_DIM == qsa.INDEX_HEAD_DIM
    assert np.isfinite(qsa.INDEXER_MASK_VALUE) and qsa.INDEXER_MASK_VALUE < -3e38                  # garbage rows must stay finite
    assert config.Qwen38Placement.qsa_kv_device_groups.fget(None) == ((0, 1), (2, 3))
    assert config.Qwen38Placement.index_key_replicas.fget(None) == (0, 1, 2, 3)
    qsa.validate_qsa_cache_capacity(32768)
    with pytest.raises(ValueError):
        qsa.validate_qsa_cache_capacity(32704)
    for position in range(0, 70):
        demo = qsa.chunk_handoff_ring_select_rows(position)[0, 0].float().numpy()
        assert np.array_equal(demo, R6.ring_select_rows(position))
    assert R6.qsa_real_rows(4003) == dict(kv_rows=4003, compressed_rows=1000, open_block_keys=3)


# ---- against the resident engine's own host layouts -----------------------------------------------------------------------------------

def _hist_stub(M):
    """The ResidentModel attributes `hist_index` and `_hist_host` read, at batch 1 on T2 (one row, no verify, 32 streamers, one copy per GDN
    layer), computed as ResidentModel.__init__ computes them (res:model.py:1143-1159, 1312-1313)."""
    d = M.Dims(4, 8)
    banks, per = d.banks, M.PER_BANK
    qg_bank, qa_bank, it_bank = d.g_cols // M.TILE // banks, d.a_cols // M.TILE // banks, d.It // banks
    nqg, nqa = M.split(qg_bank, per), M.split(qa_bank, per)
    ng = M.split(it_bank, per, qg_bank % per)
    widest = max(max(c for c, _ in nqg), max(c for c, _ in nqa), max(c for c, _ in ng))
    blk = M.TILE * -(-widest // M.TILE)
    stub = types.SimpleNamespace(d=d, _S=banks * per, _nqg_split=nqg, _qg_bank=qg_bank, _gdn_copies=36, n_gdn=36, _blk=blk,
                                 verify=False, vrows=False, R=0, groups=1, batch=1, launch_rows=1)
    stub.hist_index = types.MethodType(M.ResidentModel.hist_index, stub)
    return stub


def test_the_gdn_pages_land_where_the_engine_puts_them():
    """C1: each layer's demo state pages, copied by the R6 jobs, are the engine's own `state_t` image of the same states (_state_host)."""
    torch = pytest.importorskip("torch")
    M = _resident()
    stub = _hist_stub(M)
    st = M.State(stub.d, 36, 0, 40, 64, zero=True)
    g = torch.Generator().manual_seed(5)
    for c in range(36):
        for chip in range(4):
            st.gdn[c][chip] = torch.randn(12, 128, 128, generator=g)
    engine = M.ResidentModel._state_host(stub, st).reshape(4, 36 * 192, 32, 32).numpy()
    demo = [object() for _ in R6.GDN_LAYERS]
    resident = object()
    jobs = R6.gdn_state_copies(demo, resident)
    for chip in range(4):
        pages = {id(resident): np.full((36 * 192, 32, 32), np.nan, dtype=np.float32)}
        for c, src in enumerate(demo):
            pages[id(src)] = R6.demo_gdn_pages(st.gdn[c][chip].numpy())
        R6.apply_page_copies(pages, jobs)
        assert np.array_equal(pages[id(resident)], engine[chip])


@pytest.mark.parametrize("position", [40, 41, 42])
def test_the_conv_history_lands_where_the_engine_puts_it(position):
    """C2: the demo's three history rows per layer, packed by `compact_history` at the hand-off position and scattered with the natural-order
    pairs (the CPU mirror of hist_scatter.cpp), are the engine's own `hist_t` image (_hist_host) of a State at that position."""
    torch = pytest.importorskip("torch")
    M = _resident()
    stub = _hist_stub(M)
    st = M.State(stub.d, 36, 0, position, 64, zero=True)
    g = torch.Generator().manual_seed(position)
    for c in range(36):
        for chip in range(4):
            st.hist[c][chip] = M.bf16(torch.randn(3, 2560, generator=g))
    engine = M.ResidentModel._hist_host(stub, st).reshape(4, stub._S * 36, -1).numpy()
    pairs = R6.natural_pairs(stub.hist_index())
    for chip in range(4):
        rows3 = np.stack([st.hist[c][chip].numpy() for c in range(36)])
        got = R6.scatter_history(R6.compact_history(rows3, position), pairs, copies=36, slot_elems=stub._blk * M.TILE,
                                 streamers=stub._S)
        assert np.array_equal(got, engine[chip])


@pytest.mark.parametrize("variant,low,high", [("mapped", 0.9999, 1.0), ("transposed", -1.0, 0.95), ("ages reversed", -1.0, 0.9),
                                              ("zero", -1.0, 0.9)])
def test_a_decode_step_from_the_handed_off_state(monkeypatch, variant, low, high):
    """C3: the demo's GDN oracle prefills 40 tokens; its state, read per the R6 table into the engine's State, lets the engine's reference
    (torch_step, one GDN layer) compute token 41 as the oracle does (PCC >= 0.9999 with unrounded weights). The wrong readings (S
    transposed, history ages reversed, no state) are far off, so the check would catch them."""
    torch = pytest.importorskip("torch")
    M = _resident()
    gdn = _demo("tt.gdn")
    import flashnext as F
    from qwen36_resident.common import HIDDEN, HIDDEN_REAL
    monkeypatch.setattr(F, "quantize", lambda w, dtype: w.float())          # bf8 rounding needs ttnn with a cluster; the state mapping does not
    weights = _gdn_weights()
    src = _Src(weights)
    d = M.Dims(4, 8)
    w = dict(gdn=[F.gdn_layer(src, 0, d)], out=[F.out_proj(src, 0, d)], attn=[], mlp=[F.zero_attn_layer(d)[2]])
    oracle = gdn.Qwen38GDN(_oracle(gdn, weights))
    g = torch.Generator().manual_seed(12)
    prompt = 40
    xs = []
    for _ in range(prompt + 1):
        x = torch.zeros(HIDDEN)
        x[:HIDDEN_REAL] = torch.randn(HIDDEN_REAL, generator=g)
        xs.append(x)
    h = torch.stack([M.bf16(M.rmsnorm(x, n=HIDDEN_REAL))[:HIDDEN_REAL] for x in xs])
    _, state = oracle.forward(h[:prompt][None].bfloat16(), None)
    out, _ = oracle.forward(h[prompt][None, None].bfloat16(), state)
    st = M.State(d, 1, 0, prompt, 64, zero=True)
    for chip in range(4):
        rec = state.recurrent[0, list(R6.demo_value_heads(chip))].float()
        hist = state.conv[0][torch.from_numpy(R6.demo_conv_channels(chip)).long()].T.float()    # [3, 2560], oldest first
        if variant == "transposed":
            rec = rec.transpose(-1, -2).contiguous()
        elif variant == "ages reversed":
            hist = hist.flip(0)
        elif variant == "zero":
            rec, hist = torch.zeros_like(rec), torch.zeros_like(hist)
        st.gdn[0][chip], st.hist[0][chip] = rec, M.bf16(hist)
    mine = (M.torch_step(xs[prompt], d, w, st, 1, 4) - xs[prompt])[:HIDDEN_REAL].double()
    theirs = out[0, 0].double()
    mine, theirs = mine - mine.mean(), theirs - theirs.mean()
    pcc = float(mine @ theirs / (mine.norm() * theirs.norm()))
    assert low <= pcc <= high, f"{variant}: PCC {pcc}"


def test_the_resident_rope_table_is_the_demos():
    """(R4: rope_compact takes the demo's per-position fp32 path for Flash-Next, model.rope_angles)"""
    torch = pytest.importorskip("torch")
    M = _resident()
    positions = [1000, 32767, 131071, 262143]
    table = M.rope_compact(max(positions) + 1)
    for position in positions:
        cos, sin = R6.rope_rows(position)
        want = torch.cat([cos[:32], sin[:32]]).view(torch.int16).numpy().astype(np.uint16)
        assert np.array_equal(table[position], want), f"position {position}"
