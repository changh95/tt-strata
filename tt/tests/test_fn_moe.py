"""tt/resident/fn_moe.py (P1 R3): the MoE half in the resident engine's decomposition against the demo's CPU oracle, the ring geometry
against the demo's packer, and the block-level emulator of the planned kernels against the plain reference. Torch tests: run them with
the demo's interpreter (the repo's own has no torch), e.g.

    TT_VISIBLE_DEVICES= ../strata-deps/tt-metal/python_env/bin/python -m pytest -c tt/pytest.ini --confcutdir=tt --rootdir=tt tt/tests/test_fn_moe.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "resident"))
import fn_moe as M  # noqa: E402
import paths  # noqa: E402


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-30))


def unit_h(seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(M.H, generator=g) * 3.0
    return M.bf16(x * torch.rsqrt(x.pow(2).mean() + 1e-6))


@pytest.fixture(scope="module")
def mcu():
    return M.mcu()


@pytest.fixture(scope="module")
def layer():
    return M.random_layer(7)


# ---- geometry ----------------------------------------------------------------------------------------------------------------------

def test_role_columns_are_the_packers(mcu):
    assert list(M.COLS) == [mcu._shard_tiles(M.NT, r, M.RING) for r in range(M.RING)]
    w01, w2 = M.ring_maps(mcu)
    assert w01 == list(M.COLS) and w2 == [(2, 2)] * 8


def test_w01_blocks_hold_what_the_kernel_reads(mcu):
    """Tagged W0 / W1 tiles (k * 100 + n, 10000 + k * 100 + n) through the demo's packer: every block w01_blocks lists holds the
    tiles the kernel multiplies with (pair: [G_c, U_c, G_c+1, U_c+1] per K row; half: [G_c', U_c'] per K row, 20 rows)."""
    kt = torch.arange(M.HT).repeat_interleave(32)[:, None].float()
    nt = torch.arange(M.NT).repeat_interleave(32)[None, :].float()
    W0, W1 = (kt * 100 + nt)[None, None], (10000 + kt * 100 + nt)[None, None]
    P = mcu.prepare_w0_w1_tensor_for_moe_compute(W0, W1, 1, 1, M.H, M.I, list(M.COLS))
    assert tuple(P.shape) == (8, 1, 1, 10, 320, 128)
    seen = set()
    for r in range(M.RING):
        c = M.FIRST[r]
        for shard, blk, kind, idx in M.w01_blocks(r):
            seen.add((shard, blk))
            if kind == "pair":
                t = M._as_kt(P[shard, 0, 0, blk], 4)[:, :, 0, 0]
                for i in range(10):
                    k = 10 * idx + i
                    assert t[i].tolist() == [k * 100 + c, 10000 + k * 100 + c, k * 100 + c + 1, 10000 + k * 100 + c + 1], (r, blk, i)
            else:
                t = M._as_kt(P[shard, 0, 0, blk], 2)[:, :, 0, 0]
                for i in range(20):
                    k = 20 * idx + i
                    assert t[i].tolist() == [k * 100 + c + 2, 10000 + k * 100 + c + 2], (r, blk, i)
    assert seen == {(s, b) for s in range(8) for b in range(10)}      # every block of every shard read exactly by one role


def test_w2_blocks_and_rotated_k_order(mcu):
    """Tagged W2 tiles (n * 100 + h): role r's block b holds outputs 10 r + W2_ITERS and K rows in w2_k_order(r)."""
    n2 = torch.arange(M.NT).repeat_interleave(32)[:, None].float()
    h2 = torch.arange(M.HT).repeat_interleave(32)[None, :].float()
    W2 = (n2 * 100 + h2)[None, None]
    w01_map, w2_map = M.ring_maps(mcu)
    Q = mcu.prepare_w2_tensor_for_moe_compute(W2, 1, 1, M.I, M.H, w2_map, w01_map)
    assert tuple(Q.shape) == (8, 1, 1, 5, 320, 128)
    for r in range(M.RING):
        order = M.w2_k_order(r)
        assert sorted(order) == list(range(M.NT))
        for first, width, blocks in M.W2_ITERS:
            kt = 40 // width
            for n_idx, blk in enumerate(blocks):
                t = M._as_kt(Q[r, 0, 0, blk], width)[:, :, 0, 0]
                for i in range(kt):
                    n = order[n_idx * kt + i]
                    assert t[i].tolist() == [n * 100 + 10 * r + first + j for j in range(width)], (r, blk, i)
    assert M.w2_k_order(0) == [0, 1, 2, 18, 19, 15, 16, 17, 13, 14, 10, 11, 12, 8, 9, 5, 6, 7, 3, 4]
    for dst in range(8):
        for src in range(8):
            o = M.act_offset(dst, src)
            assert M.w2_k_order(dst)[o: o + M.COLS[src]] == list(range(M.FIRST[src], M.FIRST[src] + M.COLS[src]))


def test_ring_order_is_the_demos():
    """(y, x) descending, as bf4.dram_bank_ring_order; this host's manifest order [4, 0, 2, 6, 7, 3, 5, 1] from its worker cores."""
    cores = [SimpleNamespace(x=x, y=y) for x, y in [(6, 2), (6, 11), (6, 3), (6, 9), (6, 1), (6, 10), (6, 7), (6, 0)]]
    assert M.ring_order_of(cores) == tuple(sorted(range(8), key=lambda b: (cores[b].y, cores[b].x), reverse=True))


# ---- routing -----------------------------------------------------------------------------------------------------------------------

def test_ties_take_the_smaller_id_first():
    lay = M.random_layer(1)
    lay.router = torch.zeros(M.NE, M.H)
    lay.router[[5, 9, 300, 7], 0] = torch.tensor([1.0, 2.0, 2.0, 2.0])
    h = torch.zeros(M.H)
    h[0] = 1.0
    for dt in ("fp32", "bf16"):
        assert M.route(h, lay, topk=4, logit_dtype=dt).ids.tolist() == [7, 9, 300, 5]
    for b in (0x3F800000, 0xBF800000, 0x00000000, 0x80000000, 0x7F7FFFFF, 0xFF7FFFFF):
        assert M.f32_of_key(M.f32_key(b)) == b
    assert M.f32_key(0xBF800000) < M.f32_key(0x80000000) <= M.f32_key(0) < M.f32_key(0x3F800000)


def test_q16_weights_and_gate_match_fp32():
    """sampling.hpp's exp_q16 keeps ~1.5e-5 of the largest term (small terms truncate to Q16): weights within 1e-4 absolute,
    far below the bf16 rounding of the activations they scale (2^-9 relative)."""
    g = torch.Generator().manual_seed(3)
    for _ in range(20):
        l = M.bf16(torch.sort(torch.randn(10, generator=g) * 2, descending=True).values)
        e = torch.exp(l.double() - l.double().max())
        w = (e / e.sum()).float()
        assert float((M.hub_weights_q16(l) - w).abs().max()) < 1e-4
        v = float(torch.randn(1, generator=g) * 4)
        assert abs(M.hub_sigmoid_q16(v) - float(torch.sigmoid(torch.tensor(v)))) < 3e-5
        assert abs(M.hub_sigmoid_q16(v, fp32=False) - float(torch.sigmoid(M.bf16(torch.tensor(v))))) < 3e-5


def test_record_layout(layer):
    r = M.route(unit_h(2), layer)
    total = 0
    for c in range(M.CHIPS):
        w = M.record(r, c)
        assert len(w) == M.REC_WORDS and M.bits_f32(w[1]) == pytest.approx(r.gate)
        n = w[0]
        total += n
        for k in range(n):
            assert w[22 + k] // M.PER_CHIP == c and w[2 + k] == w[22 + k] - M.PER_CHIP * c
            assert M.bits_f32(w[12 + k]) == pytest.approx(float(r.weights[r.ids.tolist().index(w[22 + k])]))
    assert total == M.TOPK


# ---- the reference against the demo's oracle --------------------------------------------------------------------------------------

def demo_oracle(layer):
    if not (paths.DEMO_DIR / "tt" / "moe.py").exists():
        pytest.skip("the demo is not on this machine")
    sys.path.insert(0, str(paths.TT_METAL))
    try:
        from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38MoE
    except ImportError as e:
        pytest.skip(f"the demo's tt/moe.py does not import here: {e}")
    cfg = SimpleNamespace(hidden_size=M.H, num_experts=M.NE, top_k=M.TOPK, norm_topk_prob=True, expert_intermediate_size=M.I,
                          shared_expert_intermediate_size=M.I)
    s = layer.shared
    w = SimpleNamespace(config=cfg, router_weight=layer.router, shared_gate_proj=s["gate"], shared_up_proj=s["up"],
                        shared_down_proj=s["down"], shared_scalar_gate=layer.shared_gate[None],
                        owner=lambda e: e // M.PER_CHIP,
                        expert=lambda e: SimpleNamespace(gate_up=layer.expert(e)[0], down=layer.expert(e)[1]))
    return Qwen38MoE(w)


def test_reference_equals_the_demos_oracle(layer):
    """Routing: the oracle's route on bf16 inputs (bf16 logits, as the demo's device router produces them, ttnn/moe.py:799-802) picks
    our ten experts. Expert math: the oracle's routed sum (tt/moe.py:339-363) and shared expert (332-337) under our routing equal our
    four chips' partials summed. The oracle in fp32 (fp32 logits) may swap a near-tie at the tenth place; counted, not asserted."""
    oracle = demo_oracle(layer)
    from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38MoERouting
    bf = SimpleNamespace(**{**vars(oracle.weights), "router_weight": layer.router.bfloat16()})
    oracle_bf = type(oracle)(bf)
    swaps = 0
    for seed in range(8):
        h = unit_h(10 + seed)
        out, parts, r = M.moe_forward(h, layer)
        # fp32 logits (the default): the oracle's own fp32 routing of the same (bf16-valued) h
        assert sorted(r.ids.tolist()) == sorted(oracle.route(h[None]).indices[0].tolist()), seed
        # bf16 logits (logit_dtype="bf16", the demo's device router): the same ten logit values as the oracle on bf16 inputs; ids may
        # differ only within a tie class at the cut (torch.topk's tie order is unspecified, as is the demo's ttnn.topk(stable=False),
        # topk_nanobind.cpp:60; ours takes the lowest id, as stable=True does)
        rb = M.route(h, layer, logit_dtype="bf16")
        theirs_bf = oracle_bf.route(h.bfloat16()[None])
        lb = (h.bfloat16()[None] @ layer.router.bfloat16().T)[0].float()
        assert sorted(lb[theirs_bf.indices[0]].tolist()) == sorted(rb.logits.tolist()), seed
        differ = set(rb.ids.tolist()) ^ set(theirs_bf.indices[0].tolist())
        assert all(float(lb[e]) == float(rb.logits[-1]) for e in differ), seed
        routing = Qwen38MoERouting(r.logits[None], r.weights[None], r.ids[None])
        theirs = oracle._routed(h[None], routing)[0] + oracle._shared(h[None])[0]
        assert pcc(out, theirs) >= 0.999 and rel(out, theirs) < 0.02, (seed, pcc(out, theirs), rel(out, theirs))
        assert sum(len(r.local(c)) for c in range(M.CHIPS)) == M.TOPK
        full, fr = oracle(h[None])
        if sorted(fr.indices[0].tolist()) != sorted(rb.ids.tolist()):
            swaps += 1
        assert pcc(out, full[0]) >= 0.999, (seed, pcc(out, full[0]))
        out_q, _, rq = M.moe_forward(h, layer, q16_weights=True)
        assert rq.ids.tolist() == r.ids.tolist() and rel(out_q, out) < 1e-3
    print(f"bf16 logits chose another expert set than the fp32 oracle on {swaps} of 8 rows")


# ---- the planned kernels' block arithmetic on the packed tensors ------------------------------------------------------------------

def test_block_emulator_equals_the_reference(mcu, layer):
    E = 4
    w01, w2 = M.pack_routed(layer, E, m=mcu)
    h = unit_h(5)
    local = {0: [(0, 0.3), (3, 0.1)], 1: [(1, 0.25)], 2: [], 3: [(2, 0.2), (0, 0.1), (3, 0.05)]}
    for c in range(M.CHIPS):
        ids = [M.PER_CHIP * c + e for e, _ in local[c]]
        r = M.fixed_routing(ids, [w for _, w in local[c]])
        want = M.routed_partial(h, layer, r, c)
        got = M.emulate_chip(h, M.chip_slice(w01, c, E).float(), M.chip_slice(w2, c, E).float(), local[c])
        if not local[c]:
            assert float(got.abs().max()) == 0.0
            continue
        assert rel(got, want) < 2e-3 and pcc(got, want) > 0.99999, (c, rel(got, want))


def test_shared_blocks_equal_the_reference(layer):
    h = unit_h(6)
    for c in range(M.CHIPS):
        want = M.shared_partial(h, layer, 0.7, c)
        got = M.emulate_shared(h, M.shared_tiles(layer, c), 0.7)
        assert rel(got, want) < 2e-3 and pcc(got, want) > 0.99999, (c, rel(got, want))


# ---- slices 2 and 3 (planned kernels): the router on the bank cores + the hub, the shared expert from its bank streams ---------

def test_hub_integer_conversions():
    for v, frac in ((1, 0), (3, 1), ((1 << 30) - 1, 30), (12345, 16), (1 << 40, 30)):
        assert M.bits_f32(M.u_to_f32_bits(v, frac)) == pytest.approx(v / 2 ** frac, rel=2 ** -23)
    w = [M.bits_f32(b) for b in M.hub_weight_bits([M.bf16_bits(x) for x in (3.0, 2.5, 1.0, -0.5)])]
    assert abs(sum(w) - 1) < 1e-4 and w == sorted(w, reverse=True)
    assert M.bits_f32(M.hub_gate_bits(M.bf16_bits(0.0))) == 0.5


def _close_record(got, want, tol=2e-4):
    """Records equal but for the weights' and the gate's low bits (the K quarters' fp32 sums, the packed keys, the Q16 gate partials)."""
    assert got[0] == want[0] and got[2:12] == want[2:12] and got[22:] == want[22:], (got, want)
    for i in [1] + list(range(12, 12 + got[0])):
        assert abs(M.bits_f32(got[i]) - M.bits_f32(want[i])) <= tol * max(1.0, abs(M.bits_f32(want[i]))), (i, got[i], want[i])


def test_router_tp_equals_route():
    """The TP router (units' K quarters, the owners' fp32 sums and packed-key lists, the hubs' merges, exchange, weights and summed gate)
    gives route()'s ids and its record per chip up to the weights' low bits, at both fidelities (HiFi2: route's math 'split')."""
    lay = M.random_layer(11)
    streams = [[M.router_bank_stream([lay], r, c) for r in range(M.RING)] for c in range(M.CHIPS)]
    assert all(len(s_) == M.ROUTER_COPY_TILES for chip in streams for s_ in chip)
    for fid, math in (("HiFi2", "split"), ("HiFi4", "exact")):
        for seed in range(4):
            h = unit_h(40 + seed)
            recs, ids = M.emulate_routing(h, streams, fidelity=fid)
            r = M.route(h, lay, q16_weights=True, math=math)
            assert ids == r.ids.tolist(), (fid, seed)
            for c in range(M.CHIPS):
                _close_record(recs[c], M.record(r, c))
    units = sorted((u[1], u[2]) for role in range(M.RING) for j in (2, 3) if (u := M.router_unit_of(role, j)))
    assert units == [(t, q) for t in range(M.ROUTER_COLS) for q in range(4)]


def test_owner_list_bubble_and_packed_keys():
    g = torch.Generator().manual_seed(3)
    for trial in range(20):
        v = torch.randn(32, generator=g)
        if trial % 4 == 0:
            v[7] = v[20] = v[3]                              # equal logits: the smaller column first
        bits = [M.f32_bits(float(x)) for x in v]
        words = M.owner_list_words(bits, 5)
        assert words == M.owner_bubble_words(bits, 5)
        ids = words[M.ROUTE_K:]
        order = sorted(range(32), key=lambda c: (-float(v[c]), c))
        assert [i - 160 for i in ids] == order[:M.ROUTE_K]


def test_shared_stream_emulator_equals_the_reference():
    lay = M.random_layer(12)
    h = unit_h(7)
    for c in range(M.CHIPS):
        streams = [M.shared_bank_stream([lay, M.random_layer(13)], c, r) for r in range(M.RING)]
        assert all(len(s_) == 2 * M.SHARED_COPY_TILES for s_ in streams)
        for lofi in (False, True):
            want = M.shared_partial(h, lay, 0.6, c, lofi)
            got = M.emulate_shared_stream(h, streams, 0.6, copy=0, lofi=lofi)
            assert rel(got, want) < 2e-3 and pcc(got, want) > 0.99999, (c, lofi, rel(got, want))


def test_hub_merge_takes_the_smaller_id_on_a_tie_across_chips():
    """Equal logits at the cut in two chips' columns (same column offset c): the record holds the smaller expert id (route()'s rule)."""
    entries = []
    for chip in range(M.CHIPS):
        slots = []
        for t in range(M.ROUTER_COLS):
            g = M.ROUTER_COLS * chip + t
            bits = [M.f32_bits(-1.0 - 0.01 * c) for c in range(32)]
            if g in (3, 9):
                bits[5] = M.f32_bits(2.0)                    # experts 101 and 293: the tenth largest, tied
            if g < 9:
                bits[0] = M.f32_bits(3.0 + g)                # nine larger ones: experts 0, 32, .., 256
            slots.append(M.owner_list_words(bits, g))
        slots.append([M.f32_bits(0.0)] + [0] * (M.ROUTE_LIST_WORDS - 1))
        entries.append(M.hub_chip_entry(slots))
    recs = [M.hub_tp_record(entries, c) for c in range(M.CHIPS)]
    ids = [i for rec in recs for i in rec[22:22 + rec[0]]]
    assert sorted(ids) == sorted([32 * t for t in range(9)] + [101])
    assert M.bits_f32(recs[0][1]) == 0.5
    tile = [0] * 1024
    tile[0:16], tile[256:272] = list(range(16)), list(range(16, 32))
    assert M.router_logit_words(tile) == list(range(32))


# ---- R7.1(b): the routing of a verify of 2 rows --------------------------------------------------------------------------------------

def test_the_record_of_one_row_is_record(layer):
    """record_rows([r]) is record(r) word for word (the 1-row kernels' layout: gate 1, ids 2, weights 12, global ids 22)"""
    for seed in range(3):
        r = M.route(unit_h(60 + seed), layer)
        for c in range(M.CHIPS):
            assert M.record_rows([r], c) == M.record(r, c)
    lay = M.rec_layout(1)
    assert (lay["gate"], lay["ids"], lay["w"], lay["gid"], lay["words"]) == ([1], 2, [12], 22, M.REC_WORDS)


def test_the_record_of_two_rows_is_the_union_with_each_rows_weights(layer):
    """record_rows of 2 rows: the union of the rows' experts on each chip (row 0's in its order, then row 1's new ones), each row's weight
    of every union expert (0 where it did not pick it) and its own gate; the weights of a row sum to its routing's"""
    lay = M.rec_layout(2)
    assert lay["words"] == 96 and lay["gid"] + lay["max"] <= lay["words"]
    for seed in range(4):
        r0, r1 = M.route(unit_h(70 + seed), layer), M.route(unit_h(80 + seed), layer)
        both = set(r0.ids.tolist()) | set(r1.ids.tolist())
        seen = []
        for c in range(M.CHIPS):
            w = M.record_rows([r0, r1], c)
            n = w[0]
            assert M.bits_f32(w[1]) == pytest.approx(r0.gate) and M.bits_f32(w[2]) == pytest.approx(r1.gate)
            gids = w[lay["gid"]: lay["gid"] + n]
            assert all(g // M.PER_CHIP == c for g in gids) and len(set(gids)) == n
            seen += gids
            for k, g in enumerate(gids):
                assert w[lay["ids"] + k] == g - M.PER_CHIP * c
                for r, rt in enumerate((r0, r1)):
                    ids = rt.ids.tolist()
                    want = float(rt.weights[ids.index(g)]) if g in ids else 0.0
                    assert M.bits_f32(w[lay["w"][r] + k]) == pytest.approx(want)
        assert sorted(seen) == sorted(both)


def test_the_tp_router_of_two_rows_routes_each_row_alone():
    """emulate_routing_rows: per row the same ids as emulate_routing of that row alone, and per chip the union record of their routings"""
    lay = M.random_layer(13)
    streams = [[M.router_bank_stream([lay], r, c) for r in range(M.RING)] for c in range(M.CHIPS)]
    hs = torch.stack([unit_h(90), unit_h(91)])
    recs, ids = M.emulate_routing_rows(hs, streams)
    for r in range(2):
        one_recs, one_ids = M.emulate_routing(hs[r], streams)
        assert ids[r] == one_ids
    one = [M.emulate_routing(h, streams)[0] for h in hs]
    l2 = M.rec_layout(2)
    for c in range(M.CHIPS):
        n = recs[c][0]
        gids = recs[c][l2["gid"]: l2["gid"] + n]
        for r in range(2):
            o = one[r][c]
            for k in range(o[0]):
                g = o[22 + k]
                assert recs[c][l2["w"][r] + gids.index(g)] == o[12 + k]   # (the same hub weight bits as that row alone)
            assert recs[c][l2["gate"][r]] == o[1]


# ---- the column split (docs/tt/moe-balance-plan.md §3, §4.1) ---------------------------------------------------------------------

def test_column_split_quarters_sum_to_the_reference(mcu, layer):
    """Each chip's K quarter, computed as §4.1 plans from bf4_layout.cs_tensors' tensors, against routed_quarter; the four quarters
    against the four owners' routed_partial"""
    E = 4
    w01, w2 = M.pack_routed(layer, E, m=mcu)
    c01, c2 = M.BL.cs_tensors(w01, w2)
    assert c01.shape == w01.shape and c2.shape == w2.shape
    h = unit_h(9)
    sel = [(0, 0, 0.3), (0, 3, 0.1), (1, 1, 0.15), (2, 2, 0.2), (3, 0, 0.15), (3, 3, 0.1)]       # (chip, local, weight)
    r = M.fixed_routing([M.PER_CHIP * d + e for d, e, _ in sel], [w for *_, w in sel])
    experts = [(E * d + e, w) for d, e, w in sel]                                                  # (cs_tensors' global order)
    got, quarters = [], []
    for c in range(M.CHIPS):
        got.append(M.emulate_chip_cs(h, M.chip_slice(c01, c, E).float(), M.chip_slice(c2, c, E).float(), experts))
        quarters.append(M.routed_quarter(h, layer, r, c))
        assert rel(got[c], quarters[c]) < 2e-3 and pcc(got[c], quarters[c]) > 0.99999, (c, rel(got[c], quarters[c]))
    owners = sum(M.routed_partial(h, layer, r, c) for c in range(M.CHIPS))
    assert rel(sum(quarters), owners) < 1e-5, rel(sum(quarters), owners)
    assert rel(sum(got), owners) < 2e-3 and pcc(sum(got), owners) > 0.99999, rel(sum(got), owners)


def test_record_cs_lists_every_expert_globally():
    r0 = M.fixed_routing([5, 130, 300, 511], [0.4, 0.3, 0.2, 0.1], gate=0.25)
    w = M.record_rows_cs([r0])
    assert len(w) == M.REC_WORDS and w[:2] == [4, M.f32_bits(0.25)]
    assert w[2:6] == [5, 130, 300, 511] and w[22:26] == [5, 130, 300, 511]
    assert w[12:16] == [M.f32_bits(x) for x in r0.weights.tolist()]
    r1 = M.fixed_routing([130, 7], [0.6, 0.4], gate=0.5)
    lay = M.rec_layout(2)
    w = M.record_rows_cs([r0, r1])
    assert w[0] == 5 and w[lay["gate"][1]] == M.f32_bits(0.5)
    assert w[lay["ids"]: lay["ids"] + 5] == [5, 130, 300, 511, 7] == w[lay["gid"]: lay["gid"] + 5]
    assert w[lay["w"][1]: lay["w"][1] + 5] == [0, M.f32_bits(0.6), 0, 0, M.f32_bits(0.4)]
    # the union of the chips' own records (record_rows), by global id
    own = [M.record_rows([r0, r1], c) for c in range(M.CHIPS)]
    assert sorted(w[lay["gid"]: lay["gid"] + 5]) == sorted(g for o in own for g in o[lay["gid"]: lay["gid"] + o[0]])


@pytest.mark.slow
def test_pack_experts_are_the_demo_caches_bytes():
    """PackMoe's routed experts are the BF4 values the demo's cache of the pack holds: layer 0's experts 0, 325 and 511 decoded from the
    cache's tiles (tt/tools/bfp.py unpack_bfp4_tiles, bf4_layout.unpack_expert) equal PackMoe.layer(0).expert(e) bit for bit. The demo's
    converter takes the pack's values as bf16; rounding the fp32 values straight to BF4 (PackMoe before 2026-12-05) differs on ~0.6%
    of the weights by one BF4 step, which the last assertion shows on expert 325."""
    import numpy as np
    sys.path.insert(0, str(ROOT / "tt" / "tools"))
    import bfp
    cache = paths.data() / "tt-cache" / "caches" / "bf4-experts-pack-Q2_0-99f2c6a2f433"
    pack = paths.data() / "packs" / "ista-qwen3.8-flash-next-gsq-rco"
    ids = [p.parent for p in cache.glob("*/manifest.json")] if cache.exists() else []
    if len(ids) != 1 or not pack.exists():
        pytest.skip(f"no demo BF4 cache of the Q2_0 pack ({cache}) or no pack ({pack})")
    files = {}
    for name, blocks in (("w0_w1", M.W01_BLOCKS), ("w2", M.W2_BLOCKS)):
        f = ids[0] / "backbone" / "layer-00" / f"{name}_dtype_BFLOAT4_B_layout_TILE.tensorbin"
        with open(f, "rb") as fh:
            hs = int.from_bytes(fh.read(8), "little")
        files[name] = np.memmap(f, dtype=np.uint8, mode="r", offset=8 + hs).reshape(M.CHIPS, M.RING, M.PER_CHIP, blocks, 40, 576)
    pm = M.PackMoe(str(pack), "Q2_0")
    lay = pm.layer(0)
    for g in (0, 325, 511):
        d, e = divmod(g, M.PER_CHIP)
        t01 = torch.from_numpy(bfp.unpack_bfp4_tiles(np.asarray(files["w0_w1"][d, :, e])))[:, None]       # [8, 1, 10, 40, 32, 32]
        t2 = torch.from_numpy(bfp.unpack_bfp4_tiles(np.asarray(files["w2"][d, :, e])))[:, None]
        gu_c, dn_c = M.BL.unpack_expert(t01, t2, 0)
        gu, dn = lay.expert(g)
        assert torch.equal(gu_c, gu.float()) and torch.equal(dn_c, dn.float()), g
    raw = pm.get(f"{M.LM}layers.0.mlp.experts.gate_up_proj", (325, 326))[0]
    assert not torch.equal(M.bf4(raw), lay.expert(325)[0])                       # (the fp32-direct rounding is not the cache's)
