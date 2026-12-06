"""P1 RP3b step (a) without a device (docs/tt/prefill-rp3b-indexer.md): the slab selection by query rows across the chips
(tt/slab/indexer.py) on a stand-in 1 x 4 mesh against the demo's flow, the expansion model and closed form (tt/slab/indexer_stats.py) at
every position, the tap (tt/slab/indexer_tap.py), the CPU analysis and the verdicts of slab_check indexer.

The stand-in mesh keeps one torch tensor per chip and runs each op the chain uses with the arithmetic that matters for bit-equality:
the indexer score of one head rounds to bf16 (relu, then the gate), the merge adds the four heads' bf16 rows in device order with a
bf16 rounding per add and then the mask, the top-k ranks by value with ties by index, and breaks ties the other way when a call has
not 512 rows (a stand-in for a tie order that depends on the call's shape: the chain must keep the demo's [512, blocks] calls)."""
import dataclasses
import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
sys.path.insert(0, str(TT / "tools"))
from slab import indexer as IX  # noqa: E402
from slab import indexer_stats as XS  # noqa: E402

U32 = 0xFFFFFFFF
MASK_VALUE = -3.3895313892515355e38
CHIPS = 4


# ------------------------------------------------------------------------------------------------ the stand-in mesh

class MT:
    """A mesh tensor: one torch tensor per chip (bf16 values as torch.bfloat16, uint32 words as int64)."""
    made: list = []

    def __init__(self, per, dtype, layout="rm"):
        self.per, self.dtype, self.layout, self.alive = [p.clone() for p in per], dtype, layout, True
        MT.made.append(self)

    @property
    def shape(self):
        return tuple(self.per[0].shape)

    def device(self):
        return MESH

    def chip(self, c):
        assert self.alive, "use after deallocate"
        return self.per[c]


MESH = SimpleNamespace(name="mesh")


def rep(x, dtype, layout="rm"):
    return MT([x] * CHIPS, dtype, layout)


def score_standin(q, k, g):
    """indexer_score_dsa for one chip: q [Sq, H, D] heads, k [T, D], g [Sq, H]; Hi 1 rounds each head's relu(q.k) to bf16, then the
    gated product; Hi > 1 sums the heads in float32 first (not the demo's arithmetic)."""
    if q.shape[1] == 1:
        s = torch.relu(q[:, 0].float() @ k.float().T).bfloat16()
        return (s.float() * g[:, :1].float()).bfloat16()
    acc = sum(torch.relu(q[:, h].float() @ k.float().T) * g[:, h:h + 1].float() for h in range(q.shape[1]))
    return acc.bfloat16()


def merge_standin(heads, mask):
    """The demo's merge on one chip: heads [4][rows, W] bf16 added in order, a bf16 rounding per add, then the mask."""
    acc = heads[0]
    for h in heads[1:]:
        acc = (acc.float() + h.float()).bfloat16()
    return (acc.float() + mask.float()).bfloat16()


def topk_standin(x, k, calls):
    """Per row the k largest by value, ties by the lower index; a call of other than 512 rows breaks ties by the higher index."""
    rows, width = x.shape
    calls.append(rows)
    idx = torch.arange(width)
    by_tie = torch.argsort(idx if rows == 512 else -idx, stable=True)
    order = torch.argsort(-x.double()[:, by_tie], dim=1, stable=True)
    return by_tie[order][:, :k].to(torch.int64)


class FakeTTNN(types.ModuleType):
    def __init__(self):
        super().__init__("ttnn")
        self.DRAM_MEMORY_CONFIG = "dram"
        self.bfloat16, self.uint32, self.TILE_LAYOUT, self.ROW_MAJOR_LAYOUT = "bf16", "u32", "tile", "rm"
        self.graph = SimpleNamespace(is_graph_capture_active=lambda: False)
        self.tracing = False
        self.topk_rows: list = []
        self.score_calls: list = []
        self.slices_wide = 0
        self.experimental = SimpleNamespace(indexer_score_dsa=self._score, topk_large_indices=self._topk)

    def is_trace_capture_active(self, mesh):
        return self.tracing

    def synchronize_device(self, mesh):
        pass

    def deallocate(self, t):
        assert t.alive, "double deallocate"
        t.alive = False

    def all_gather(self, t, dim, cluster_axis=None, memory_config=None):
        assert cluster_axis == 1
        return rep(torch.cat([t.chip(c) for c in range(CHIPS)], dim), t.dtype, t.layout)

    def mesh_partition(self, t, dim, cluster_axis=None, memory_config=None):
        assert cluster_axis == 1
        n = t.shape[dim] // CHIPS
        return MT([t.chip(c).narrow(dim, c * n, n) for c in range(CHIPS)], t.dtype, t.layout)

    def concat(self, ts, dim, memory_config=None):
        return MT([torch.cat([t.chip(c) for t in ts], dim) for c in range(CHIPS)], ts[0].dtype, ts[0].layout)

    def slice(self, t, start, end, memory_config=None):
        if t.dtype == "bf16" and t.layout == "rm" and len(t.shape) == 4 and t.shape[-1] > 1024:      # a score row cut
            self.slices_wide += 1
        sl = tuple(slice(s, e) for s, e in zip(start, end))
        return MT([t.chip(c)[sl] for c in range(CHIPS)], t.dtype, t.layout)

    def reshape(self, t, shape):
        return MT([t.chip(c).reshape(shape) for c in range(CHIPS)], t.dtype, t.layout)

    def clone(self, t, memory_config=None):
        return MT([t.chip(c) for c in range(CHIPS)], t.dtype, t.layout)

    def copy(self, src, dst):
        assert src.shape == dst.shape and dst.alive
        dst.per = [src.chip(c).clone() for c in range(CHIPS)]

    def from_torch(self, x, dtype=None, layout=None, device=None, memory_config=None, mesh_mapper=None):
        return rep(x.bfloat16() if dtype == "bf16" else x, dtype, layout)

    def bitwise_left_shift(self, t, n, memory_config=None):
        return MT([(t.chip(c) << n) & U32 for c in range(CHIPS)], t.dtype)

    def repeat_interleave(self, t, repeats, dim, memory_config=None):
        return MT([t.chip(c).repeat_interleave(repeats, dim=dim) for c in range(CHIPS)], t.dtype)

    def add(self, a, b, memory_config=None, fast_and_approximate_mode=None):
        if a.dtype == "u32":
            assert a.shape == b.shape, "the demo adds same-shape uint32 templates"
            return MT([(a.chip(c) + b.chip(c)) & U32 for c in range(CHIPS)], "u32")
        return MT([(a.chip(c).float() + b.chip(c).float()).bfloat16() for c in range(CHIPS)], "bf16")

    def bitwise_and(self, a, b, memory_config=None):
        assert a.shape == b.shape
        return MT([a.chip(c) & b.chip(c) for c in range(CHIPS)], "u32")

    def bitwise_or(self, a, b, memory_config=None):
        assert a.shape == b.shape
        return MT([a.chip(c) | b.chip(c) for c in range(CHIPS)], "u32")

    def get_device_tensors(self, t):
        return [SimpleNamespace(data=t.chip(c), shape=tuple(t.chip(c).shape)) for c in range(CHIPS)]

    def to_torch(self, d):
        return d.data.clone()

    def begin_trace_capture(self, mesh, cq_id=0):
        self.tracing = True
        return "trace"

    def end_trace_capture(self, mesh, trace, cq_id=0):
        self.tracing = False

    def execute_trace(self, mesh, trace, cq_id=0, blocking=True):
        pass

    def release_trace(self, mesh, trace):
        pass

    def _score(self, q, keys, gate, chunk_start_idx=None, compute_kernel_config=None, seq_shard_axes=None):
        b, hi, sq, d = q.shape
        assert gate.shape == (1, 1, sq, hi), "weights must be [B, 1, Sq, Hi] matching q [B, Hi, Sq, D]"
        assert chunk_start_idx < keys.shape[2] and seq_shard_axes == [0]
        self.score_calls.append((sq, hi))
        out = [score_standin(q.chip(c)[0].permute(1, 0, 2), keys.chip(c)[0, 0], gate.chip(c)[0, 0])[None, None] for c in range(CHIPS)]
        return MT(out, "bf16")

    def _topk(self, x, k):
        return MT([topk_standin(x.chip(c)[0, 0], k, self.topk_rows)[None, None] for c in range(CHIPS)], "u32")


def fake_demo_qsa():
    def slab_block_mask(col, arange, start, value):
        lo = 0 if col.shape[2] == 512 else start                       # (the demo slices a longer column at the block's start)
        out = []
        for c in range(CHIPS):
            hidden = arange.chip(c)[0, 0, 0][None, :] >= col.chip(c)[0, 0, lo:lo + 512, :1]
            out.append(torch.where(hidden, torch.tensor(value), torch.tensor(-0.0)).bfloat16()[None, None])
        return MT(out, "bf16")
    return SimpleNamespace(STAGING_AXIS=0, TP_AXIS=1, INDEXER_MASK_VALUE=MASK_VALUE, slab_block_mask=slab_block_mask,
                           _scored_blocks_of=lambda a: a.blocks, _indexer_keys_of=keys_of, _release_indexer_keys=release_keys)


def keys_of(attention, state):
    """The demo's _indexer_keys_of in a bucket: a copy of the cache's first blocks + 32 rows (qsa.py:235-248)."""
    return MT([state.keys.chip(c) for c in range(CHIPS)], "bf16", "tile")


def release_keys(keys, state):
    if keys is not state.compressed_index_cache:
        keys.alive = False


def merge_fake(paged, mask):
    rows, width = mask.shape[2], mask.shape[3]
    out = []
    for c in range(CHIPS):
        x = paged.chip(c)[0, 0]
        assert tuple(x.shape) == (4 * rows * (width // 1024), 1024), "the demo's gathered page form"
        heads = list(x.reshape(4, rows, width))                     # device (head) d's row r chunk ch at page (d * rows + r) * chunks + ch
        out.append(merge_standin(heads, mask.chip(c)[0, 0])[None, None])
    return MT(out, "bf16")


def merge_rows_standin(tt, heads, col, blocks, mesh):
    """IX.merge_rows on the stand-in mesh: what its reader hands the demo's merge (heads' first `blocks` columns, the mask from the
    column with the valid bits as bf16 -0.0) through the merge stand-in."""
    out = []
    for c in range(CHIPS):
        complete = col.chip(c)[0, 0, :, 0]
        hidden = torch.arange(blocks)[None, :] >= complete[:, None]
        mask = torch.where(hidden, torch.tensor(MASK_VALUE), torch.tensor(-0.0)).bfloat16()
        out.append(merge_standin([h.chip(c)[0, 0, :, :blocks] for h in heads], mask)[None, None])
    return MT(out, "bf16")


def expand_rows_standin(tt, ids, pos, rows, mesh):
    """IX.expand_rows on the stand-in mesh: the closed form of rows [0, rows) of the ids at P = pos."""
    out = []
    for c in range(CHIPS):
        P = int(pos.chip(c).reshape(-1)[0])
        out.append(XS.closed_form(ids.chip(c)[0, 0, :rows], XS.positions(P, rows))[None, None])
    return MT(out, "u32")


@pytest.fixture
def mesh(monkeypatch):
    tt = FakeTTNN()
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(IX, "merge_rows", merge_rows_standin)
    monkeypatch.setattr(IX, "expand_rows", expand_rows_standin)
    Q = fake_demo_qsa()
    monkeypatch.setattr(IX, "demo_qsa", lambda: Q)
    contracts = types.ModuleType(f"{IX.PKG}.ttnn.contracts")
    contracts.replicate_tensor_2d_mesh_mapper = lambda mesh: None
    monkeypatch.setitem(sys.modules, f"{IX.PKG}.ttnn.contracts", contracts)
    monkeypatch.setattr(IX, "_GATES", {})
    MT.made = []
    return tt


@dataclasses.dataclass(frozen=True)
class Chunk:
    """The fields of the demo's frozen Qwen38TTNNQSAChunkInputs (qsa.py:1456-1480) the selection reads."""
    complete_blocks_col: object
    row_keep_bits: object
    row_fill: object
    block_masks: tuple = ()
    kv_block_start: object = None


def slab_case(rows, P, blocks, seed=0):
    """A slab's inputs on the stand-in mesh: per chip its index head's [1, 1, rows, 128] query (small integers: many tied scores), the
    replicated keys [1, 1, blocks + 32, 128], the chunk's complete column, keep and fill rows, the slab constants."""
    g = torch.Generator().manual_seed(seed)
    heads = [torch.randint(-2, 3, (rows, 128), generator=g).bfloat16() for _ in range(CHIPS)]
    keys = torch.randint(-1, 2, (blocks + 32, 128), generator=g).bfloat16()
    pos = XS.positions(P, rows)
    keep, fill = XS.chain_inputs(pos)
    iq = MT([h[None, None] for h in heads], "bf16", "tile")
    chunk = Chunk(complete_blocks_col=rep(((pos + 1) >> 2).reshape(1, 1, rows, 1), "u32", "tile"),
                  row_keep_bits=rep(keep[None, None], "u32"), row_fill=rep(fill[None, None], "u32"), block_masks=(),
                  kv_block_start=rep(torch.tensor([P], dtype=torch.int64).reshape(1, 1, 1, 1), "u32"))
    constants = SimpleNamespace(rows=rows, arange_blocks_row=rep(torch.arange(blocks).reshape(1, 1, 1, blocks), "u32", "tile"),
                                block_offsets_rows=rep(torch.arange(4).repeat(512).expand(1, 1, rows, 2048).clone(), "u32"),
                                sentinel_pad_rows=rep(torch.full((1, 1, rows, 32), U32, dtype=torch.int64), "u32"))
    state = SimpleNamespace(keys=rep(keys[None, None], "bf16", "tile"), compressed_index_cache=None)
    attention = SimpleNamespace(blocks=blocks, mesh_device=MESH, indexer_chunk_start=blocks, indexer_compute_config="cfg",
                                index_gate=rep(torch.full((1, 1, 32, 1), 128 ** -0.5).bfloat16(), "bf16", "tile"),
                                _slab_score_merge_fused=merge_fake)
    return SimpleNamespace(heads=heads, keys=keys, pos=pos, iq=iq, chunk=chunk, constants=constants, state=state, attention=attention,
                           rows=rows, P=P, blocks=blocks)


def demo_rows(case):
    """The demo's flow on the stand-in arithmetic (qsa.py _sparse_indices_slab_demo): per 512-row block, chip d scores head d over the
    block in 32-row calls, the four heads' rows merged in device order with the block's mask, the top-k; then the expansion of every row."""
    calls: list = []
    ids = []
    g = torch.full((32, 1), 128 ** -0.5).bfloat16()
    complete = (case.pos + 1) >> 2
    for start in range(0, case.rows, 512):
        heads = []
        for h in range(CHIPS):
            tiles = [score_standin(case.heads[h][t:t + 32][:, None], case.keys, g)[:, :case.blocks] for t in range(start, start + 512, 32)]
            heads.append(torch.cat(tiles))
        hidden = torch.arange(case.blocks)[None, :] >= complete[start:start + 512, None]
        mask = torch.where(hidden, torch.tensor(MASK_VALUE), torch.tensor(-0.0)).bfloat16()
        ids.append(topk_standin(merge_standin(heads, mask), 512, calls))
    assert set(calls) == {512}
    return XS.chain_model(torch.cat(ids), case.pos)


# ------------------------------------------------------------------------------------------------ the chain on the stand-in mesh

@pytest.mark.parametrize("rows, P", [(2048, 512), (1024, 1536), (512, 2048)])
@pytest.mark.parametrize("form", ["q512", "q32", "q512:all", "q512:kern", "q32:kern"])
def test_the_chain_gives_the_demos_rows_on_every_chip(mesh, rows, P, form):
    """Chip c takes block c mod nb with all four heads (the 1024- and 512-row slabs repeat blocks), the heads' rows land in the demo's
    page order, every top-k call has 512 rows, every chip ends with every row: equal to the demo's flow, tie order included."""
    case = slab_case(rows, P, blocks=1024, seed=rows + P)
    want = demo_rows(case)
    made_before = set(map(id, MT.made))
    out = IX.run(case.attention, case.iq, case.state, case.chunk, case.constants, form=form)
    assert out.shape == (1, 1, rows, 2080) and out.dtype == "u32"
    for c in range(CHIPS):
        assert torch.equal(out.chip(c)[0, 0], want), f"chip {c}"
    assert set(mesh.topk_rows) == {512}
    if form.endswith(":kern"):                                            # the uncut q512 rows go to the merge as they are
        assert mesh.slices_wide == (0 if form.startswith("q512") else CHIPS * 16)
    sq = 512 if form.startswith("q512") else 32
    assert {s for s, _ in mesh.score_calls} == {sq} and {h for _, h in mesh.score_calls} == {1}
    assert len(mesh.score_calls) == CHIPS * (1 if sq == 512 else 16)
    leaked = [t for t in MT.made if id(t) not in made_before and t.alive and t is not out
              and not any(t is v for _, v in IX._GATES.values())]
    assert leaked == [], f"{len(leaked)} intermediate tensors not freed"
    assert case.iq.alive and case.chunk.row_keep_bits.alive and case.constants.block_offsets_rows.alive      # the caller's stay


def test_a_split_by_256_rows_would_change_the_tie_order(mesh):
    """The stand-in's tie order depends on the top-k call's rows (as a core split could): the demo's rows need [512, blocks] calls."""
    x = torch.zeros(4, 64).bfloat16()
    a, b = topk_standin(x, 8, []), topk_standin(torch.cat([x] * 128), 8, [])
    assert not torch.equal(a, b[:4])


@dataclasses.dataclass(frozen=True)
class SlabSparseBlocks:
    """The demo's compact selection (ttnn/qsa.py, tt/patches/p1-slab-indexer 0002)."""
    ids: object
    kv_block_start: object
    rows: int


@pytest.fixture
def blocks(mesh, monkeypatch):
    """The compact selection on the stand-in mesh: the demo's tree has the form and its QSA hook is tt/slab/qsa.py's attention_rows."""
    from slab import qsa as SQ
    monkeypatch.setattr(IX, "STATS", {**IX.STATS, "compact": 0, "calls": 0, "forms": []})
    Q = IX.demo_qsa()
    Q.SlabSparseBlocks = SlabSparseBlocks
    Q.slab_qsa_hook = lambda: SQ.attention_rows
    return SimpleNamespace(SQ=SQ, Q=Q)


@pytest.mark.parametrize("rows, P", [(2048, 512), (1024, 1536), (512, 2048)])
@pytest.mark.parametrize("form", ["q512", "q512:kern", "q32"])
def test_the_compact_selection_holds_ids_whose_expansion_is_the_demos_rows(mesh, blocks, rows, P, form, monkeypatch):
    """sparse_blocks with our QSA hook: the demo's compact form, its gathered block ids (rows [0, rows) the slab's: their closed form
    is the demo's rows on every chip) and the slab's own kv_block_start; no expansion; nothing left alive but the ids, which the demo
    releases after the attention."""
    monkeypatch.setattr(IX, "FORM", form)
    case = slab_case(rows, P, blocks=1024, seed=rows + P + 7)
    want = demo_rows(case)
    made_before = set(map(id, MT.made))
    out = IX.sparse_blocks(case.attention, case.iq, case.state, case.chunk, case.constants)
    assert isinstance(out, SlabSparseBlocks) and out.rows == rows and out.kv_block_start is case.chunk.kv_block_start
    assert out.ids.shape[:2] == (1, 1) and out.ids.shape[2] >= rows and out.ids.shape[3] == 512 and out.ids.dtype == "u32"
    for c in range(CHIPS):
        assert torch.equal(XS.closed_form(out.ids.chip(c)[0, 0, :rows], XS.positions(P, rows)), want), f"chip {c}"
    assert IX.STATS["compact"] == 1 and IX.STATS["calls"] == 1 and set(mesh.topk_rows) == {512}
    leaked = [t for t in MT.made if id(t) not in made_before and t.alive and t is not out.ids
              and not any(t is v for _, v in IX._GATES.values())]
    assert leaked == [], f"{len(leaked)} intermediate tensors not freed"


def test_without_our_qsa_hook_the_blocks_switch_gives_the_index_rows(mesh, blocks):
    """Any other QSA path (the demo's sparse_sdpa, slab_check's tap, a tree without the compact form) reads token ids: sparse_blocks
    then returns FORM's index rows, exactly as sparse_indices."""
    case = slab_case(2048, 512, blocks=1024, seed=1)
    want = demo_rows(case)
    for hook, form in ((lambda: None, SlabSparseBlocks), (lambda: (lambda *a: None), SlabSparseBlocks),
                       (lambda: blocks.SQ.attention_rows, None)):
        blocks.Q.slab_qsa_hook = hook
        if form is None:
            del blocks.Q.SlabSparseBlocks
        out = IX.sparse_blocks(case.attention, case.iq, case.state, case.chunk, case.constants)
        assert not isinstance(out, SlabSparseBlocks) and out.shape == (1, 1, 2048, 2080)
        assert all(torch.equal(out.chip(c)[0, 0], want) for c in range(CHIPS))
    del blocks.Q.slab_qsa_hook                                           # a demo tree without the QSA hook
    assert IX.sparse_blocks(case.attention, case.iq, case.state, case.chunk, case.constants).shape == (1, 1, 2048, 2080)
    assert IX.STATS["compact"] == 0


def test_a_slab_the_chain_does_not_take_gets_the_demos_rows_either_way(mesh, blocks):
    case = slab_case(1536, 0, blocks=1024)
    case.attention._sparse_indices_slab_demo = lambda *a: "demo rows"
    assert IX.sparse_blocks(case.attention, case.iq, case.state, case.chunk, case.constants) == "demo rows"
    assert IX.STATS["compact"] == 0


def test_the_h4_form_sums_the_heads_in_one_call(mesh):
    case = slab_case(2048, 512, blocks=1024, seed=3)
    out = IX.run(case.attention, case.iq, case.state, case.chunk, case.constants, form="h4")
    assert out.shape == (1, 1, 2048, 2080) and set(mesh.score_calls) == {(512, 4)}


def test_slabs_it_does_not_take_go_to_the_demos_selection(mesh):
    case = slab_case(1536, 0, blocks=1024)
    calls = []
    case.attention._sparse_indices_slab_demo = lambda *a: calls.append(a) or "demo"
    assert IX.run(case.attention, case.iq, case.state, case.chunk, case.constants) == "demo" and calls
    case = slab_case(512, 0, blocks=1024)
    case.attention._slab_score_merge_fused = None
    case.attention._sparse_indices_slab_demo = lambda *a: "demo"
    assert IX.run(case.attention, case.iq, case.state, case.chunk, case.constants) == "demo"
    assert IX.unsupported(case.attention, 512).startswith("the demo's fused slab score merge is off")


def test_the_gate_is_uploaded_once_and_never_under_a_capture(mesh):
    g1 = IX.gate(mesh, MESH, 512, 1)
    assert IX.gate(mesh, MESH, 512, 1) is g1 and g1.shape == (1, 1, 512, 1)
    assert float(g1.chip(0)[0, 0, 0, 0]) == float(torch.tensor(128 ** -0.5).bfloat16())
    mesh.tracing = True
    with pytest.raises(IX.GateUnderCapture):
        IX.gate(mesh, MESH, 512, 4)


def test_forms_and_block_maps():
    assert IX.parse_form("q512") == ("q512", "chip") and IX.parse_form("q32:all") == ("q32", "all")
    assert IX.parse_form("q512:kern") == ("q512", "kern")
    for bad in ("q64", "q512:none", "h4:kern"):
        with pytest.raises(ValueError):
            IX.parse_form(bad)
    assert [IX.blocks_of_slab(r) for r in (512, 1024, 1536, 2048, 256)] == [1, 2, None, 4, None]
    assert IX.chip_blocks(2048) == [0, 1, 2, 3] and IX.chip_blocks(1024) == [0, 1, 0, 1] and IX.chip_blocks(512) == [0, 0, 0, 0]
    assert XS.chip_block_rows(1024) == [(0, 512), (512, 1024), (0, 512), (512, 1024)]
    assert IX.FORM in IX.SERVING_FORMS and IX.parse_form(IX.FORM)[0] in IX.BIT_EQUAL


# ------------------------------------------------------------------------------------------------ the expansion at every position

def test_the_closed_form_is_the_demos_chain_at_every_position():
    """Every absolute position of a 262,144-token context (a slab row's output depends on its position and its block ids only), with
    random block ids: the closed form step (b)'s kernel computes equals the demo's chain op for op."""
    g = torch.Generator().manual_seed(11)
    for p0 in range(0, 262144, 8192):
        pos = torch.arange(p0, p0 + 8192, dtype=torch.int64)
        ids = torch.randint(0, 1 << 16, (8192, 512), generator=g, dtype=torch.int64)
        assert torch.equal(XS.closed_form(ids, pos), XS.chain_model(ids, pos)), p0


def test_the_chain_rows_have_the_index_contract():
    from slab import qsa_stats as QS
    g = torch.Generator().manual_seed(2)
    P, rows = 1536, 1024
    pos = XS.positions(P, rows)
    ids = torch.zeros(rows, 512, dtype=torch.int64)
    for j, p in enumerate(pos.tolist()):
        c = (p + 1) >> 2
        pick = torch.randperm(c, generator=g)[:512]
        ids[j, :pick.numel()] = pick                                   # (a row with fewer than 512 blocks: the rest is cut by keep)
    out = XS.chain_model(ids, pos)
    c = QS.index_contract(out, rows)
    assert c["pass"] and c["P"] == P and c["blocks_whole"]
    assert XS.selected_blocks(out[0], P) == ids[0, :min(512, (P + 1) >> 2)].tolist()


# ------------------------------------------------------------------------------------------------ the CPU analysis

def test_bitequal_counts_rows_and_sets():
    d = torch.arange(40).reshape(4, 10)
    o = d.clone()
    o[1, [2, 3]] = o[1, [3, 2]]                                         # a reorder: the row differs, its set does not
    o[3, 0] = 99                                                        # a padding row (past the real rows) differs
    r = XS.bitequal([o, d], [d, d], real_rows=3)
    assert not r["pass"] and r["chips"][1]["equal"]
    c0 = r["chips"][0]
    assert c0["rows_differ"] == 2 and c0["real_rows_differ"] == 1 and c0["real_rows_set_differ"] == 0 and c0["first_row"] == 1
    assert XS.bitequal([d, d], [d, d], 4)["pass"]


def test_the_oracle_sees_a_selection_off_the_exact_top_k():
    g = torch.Generator().manual_seed(4)
    blocks, rows, P = 1024, 16, 4000                                    # complete 1000..1004 > 512
    q = torch.randn(4, rows, 128, generator=g).bfloat16().float()
    keys = torch.randn(blocks + 32, 128, generator=g).bfloat16().float()
    pos = XS.positions(P, rows)
    exact = torch.stack([torch.topk(XS.exact_scores(q, keys, [j], blocks)[0, :(int(p) + 1) >> 2], 512).indices
                         for j, p in enumerate(pos.tolist())])
    good = XS.chain_model(exact, pos)
    r = XS.oracle(q, keys, good, P, rows, blocks)
    assert r["rows"] == rows and r["overlap_min"] == 1.0 and r["mass_min"] == pytest.approx(1.0)
    worse = exact.clone()
    worse[:, -64:] = torch.arange(900, 964)                             # (not all exact: some of these are in the top 512 already)
    r = XS.oracle(q, keys, XS.chain_model(worse, pos), P, rows, blocks)
    assert r["overlap_min"] < 1.0 and r["mass_min"] < 1.0


def test_boundary_ties_counts_rows_whose_512th_value_is_shared():
    m = torch.zeros(2, 1024)
    m[0, :511] = 2.0                                                    # row 0: 511 at 2, then its other 239 complete blocks tied at 0
    m[1, :600] = torch.arange(600, 0, -1).float()                      # row 1: distinct values above the boundary
    r = XS.boundary_ties(m, P=3000, row0=0, real_rows=2)               # (3001 >> 2 = 750 complete blocks: 1 tied one taken, 238 not)
    assert r == {"rows": 2, "rows_tied_at_boundary": 1, "tied_left_out_max": 238, "tied_left_out_mean": 238.0}


def test_slab_check_reads_the_mask_bits_and_judges_the_verdicts():
    import slab_check as S
    P = 3000
    complete = ((torch.arange(512) + P + 1) >> 2)[:, None]
    hidden = torch.arange(1024)[None, :] >= complete
    mask = torch.where(hidden, torch.tensor(MASK_VALUE), torch.tensor(-0.0)).bfloat16()
    assert S.mask_bits(mask, P) == {"hidden": ["0xff7f"], "valid": ["0x8000"]}

    def slab(rows, forms, contract=True, equal=True):
        return {"rows": rows, "demo_replicated": True, "bitequal": {f: {"pass": equal or f == "h4"} for f in forms},
                **({"contract": {"pass": contract}} if rows == 2048 else {})}
    ok = {"slabs": {"2048": slab(2048, ["q512", "q32", "h4"]), "512": slab(512, ["q512", "q32"])},
          "repeat": {"q512": {"equal": True}, "q32": {"equal": True}}, "ms": {"a_slab": {"demo": 60.0}}}
    report = {"p0": ok, "last": ok, "warmed": ["demo", "ours:q512", "ours:q32"], "late": [], "info": {"replay": "pass"}}
    v = S.indexer_verdicts(report, ["p0", "last"])
    assert v["verdict_contract"]["pass"] and v["verdict_repeat"]["pass"] and v["verdict_bitequal"]["serving_form"] == "q512"
    q32_only = dict(ok, slabs={"2048": dict(slab(2048, ["q512", "q32"]), bitequal={"q512": {"pass": False}, "q32": {"pass": True}}),
                               "512": slab(512, ["q512", "q32"])})
    v = S.indexer_verdicts(dict(report, last=q32_only), ["p0", "last"])
    assert v["verdict_bitequal"]["pass"] and v["verdict_bitequal"]["serving_form"] == "q32"
    none = dict(ok, slabs={"2048": slab(2048, ["q512", "q32"], equal=False)})
    assert not S.indexer_verdicts(dict(report, last=none), ["p0", "last"])["verdict_bitequal"]["pass"]
    for bad in (dict(report, late=[2048]), dict(report, warmed=["demo"]), dict(report, info={"replay": "FAIL"}),
                dict(report, last=dict(ok, slabs={"2048": slab(2048, ["q512", "q32"], contract=False)}))):
        assert not S.indexer_verdicts(bad, ["p0", "last"])["verdict_contract"]["pass"]
    assert not S.indexer_verdicts(dict(report, last=dict(ok, repeat={"q512": {"equal": False}})), ["p0", "last"])["verdict_repeat"]["pass"]


def test_slab_check_analyzes_a_tapped_slab(monkeypatch):
    import slab_check as S
    case_rows, P, blocks = 2048, 512, 1024
    g = torch.Generator().manual_seed(8)
    pos = XS.positions(P, case_rows)
    ids = torch.zeros(case_rows, 512, dtype=torch.int64)
    for j, p in enumerate(pos.tolist()):
        c = (p + 1) >> 2
        ids[j, :min(c, 512)] = torch.randperm(c, generator=g)[:512]
    demo = XS.chain_model(ids, pos)
    dev = {2048: {"rows": 2048, "calls": 3, "errors": {}, "demo": [demo] * 4, "ours": {"q512": [demo] * 4, "q32": [demo] * 4},
                  "P": P, "real_rows": 2000, "iq": [torch.randn(2048, 128, generator=g).bfloat16().float() for _ in range(4)],
                  "masked": [torch.randn(512, blocks, generator=g) for _ in range(4)],
                  "keys": torch.randn(blocks + 32, 128, generator=g).bfloat16().float()}}
    rec = S.analyze_indexer(dev)["slabs"]["2048"]
    assert rec["contract"]["pass"] and rec["demo_replicated"] and rec["bitequal"]["q512"]["pass"] and rec["blocks"] == blocks
    assert rec["oracle"]["demo"]["rows"] == 2000 - 1539                # the real rows with more than 512 complete blocks: j >= 1539
    assert len(rec["ties"]) == 4


# ------------------------------------------------------------------------------------------------ the tap

def tap_attention(case, layer=23):
    calls = []
    a = case.attention
    a.layer_index, a.weights = layer, SimpleNamespace(source_kind="backbone")
    a._scored_blocks = case.blocks

    def set_scored_blocks(blocks):
        a._scored_blocks = blocks
        a.blocks = blocks if blocks is not None else 32768
        a.indexer_chunk_start = a.blocks
    a.set_scored_blocks = set_scored_blocks

    def demo(iq, state, chunk, constants):
        calls.append(("demo", constants.rows, a.blocks))
        return rep(demo_rows(case)[None, None], "u32")
    a._sparse_indices_slab_demo = demo
    return calls


@pytest.fixture
def tap(mesh, monkeypatch):
    from slab import indexer_tap as T
    monkeypatch.setattr(T, "TAP", {})
    monkeypatch.setattr(T, "LATE", [])
    monkeypatch.setenv(T.LAYER_ENV, "23")
    monkeypatch.setenv(T.BLOCKS_ENV, "1024")
    monkeypatch.setenv(T.FORMS_ENV, "q512,q32,h4")
    return T


def test_the_tap_returns_the_demos_rows_and_keeps_both(tap, mesh):
    """The demo's rows always come back; the tapped layer's slab in the tapped bucket keeps copies of the demo's rows, ours per form,
    the query, q512's masked scores and the chunk's inputs (cloned at the first, eager, call; copied at every later one, captures
    included); at the first call the tap runs every later timing and repeat call once (WARM), each in the tapped bucket."""
    case = slab_case(2048, 512, blocks=1024, seed=5)
    calls = tap_attention(case)
    out = tap.sparse_indices(case.attention, case.iq, case.state, case.chunk, case.constants)
    assert torch.equal(out.chip(0)[0, 0], demo_rows(case))
    e = tap.TAP[2048]
    assert set(e["ours"]) == {"q512", "q32", "h4"} and e["errors"] == {} and e["calls"] == 1
    for name in ("demo", "iq", "masked", "col", "keep", "fill"):
        assert e[name].alive, name
    assert torch.equal(e["ours"]["q512"].chip(2)[0, 0], demo_rows(case))
    assert sorted(e["warmed"]) == sorted(["demo", "ours:q512", "ours:q32", "ours:h4", "demo:scores", "demo:gather", "demo:merge",
                                          "demo:topk", "demo:expand"])
    assert {b for _, _, b in calls} == {1024}                          # every warm call in the tapped bucket
    assert case.attention._scored_blocks == 1024                       # and the bucket restored
    mesh.tracing = True                                                 # a capture: copies into the same buffers
    keep = e["demo"]
    tap.sparse_indices(case.attention, case.iq, case.state, case.chunk, case.constants)
    assert tap.TAP[2048]["demo"] is keep and tap.TAP[2048]["calls"] == 2


def test_the_tap_leaves_other_layers_buckets_and_forms_alone(tap, mesh):
    case = slab_case(2048, 512, blocks=1024)
    tap_attention(case, layer=27)
    tap.sparse_indices(case.attention, case.iq, case.state, case.chunk, case.constants)
    assert tap.TAP == {}
    case = slab_case(2048, 512, blocks=1024)
    tap_attention(case)
    case.attention.blocks = case.attention._scored_blocks = 2048        # another bucket
    tap.sparse_indices(case.attention, case.iq, case.state, case.chunk, case.constants)
    assert tap.TAP == {}
    mesh.tracing = True                                                 # a form first met in a capture: reported, no copies
    case = slab_case(1024, 1536, blocks=1024)
    tap_attention(case)
    tap.sparse_indices(case.attention, case.iq, case.state, case.chunk, case.constants)
    assert tap.TAP == {} and tap.LATE == [1024]


def test_a_form_that_fails_first_is_skipped_and_a_later_failure_is_not_swallowed(tap, mesh, monkeypatch):
    case = slab_case(1024, 1536, blocks=1024)
    tap_attention(case)
    run = IX.run

    def flaky(*a, form, keep=None):
        if form == "q32":
            raise RuntimeError("refused")
        return run(*a, form=form, keep=keep)
    monkeypatch.setattr(IX, "run", flaky)
    tap.sparse_indices(case.attention, case.iq, case.state, case.chunk, case.constants)
    e = tap.TAP[1024]
    assert set(e["ours"]) == {"q512", "q512:kern"} and "refused" in e["errors"]["q32"] and "warmed" not in e   # (1024: no WARM)
    tap.sparse_indices(case.attention, case.iq, case.state, case.chunk, case.constants)            # q32 skipped from then on
    monkeypatch.setattr(IX, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("later")))
    with pytest.raises(RuntimeError, match="later"):
        tap.sparse_indices(case.attention, case.iq, case.state, case.chunk, case.constants)


def test_slab_check_reads_repeats_and_times_the_tap(tap, mesh):
    """slab_check indexer's steps after a request, on the stand-in mesh: the read (to_torch of every copy and of each chip's keys), the
    analysis, our forms twice on the copies against the replayed rows, and every tap call timed in a trace."""
    import slab_check as S
    case = slab_case(2048, 512, blocks=1024, seed=6)
    tap_attention(case)
    case.state.compressed_index_cache = case.state.keys
    tap.sparse_indices(case.attention, case.iq, case.state, case.chunk, case.constants)
    dev = S.read_indexer_tap(mesh, tap.TAP, prefill_rows=2512)
    assert dev[2048]["P"] == 512 and dev[2048]["real_rows"] == 2000
    rec = S.analyze_indexer(dev)["slabs"]["2048"]
    assert rec["contract"]["pass"] and rec["keys_replicated"] and all(v["pass"] for f, v in rec["bitequal"].items() if f != "h4")
    rep_ = S.repeat_indexer(mesh, tap, dev[2048])
    assert all(rep_[f]["equal"] and rep_[f]["vs_replayed"] for f in ("q512", "q32")) and rep_["demo"]["vs_replayed"]
    ms = S.time_indexer(mesh, MESH, tap, 2, lambda m: None, None, "p0")
    assert "errors" not in ms and set(ms["a_slab"]) == {"demo", "ours:q512", "ours:q32", "ours:h4", "demo_split_sum"}
    assert set(ms["demo_split_a_layer"]) == set(tap.STAGES)


def test_the_taps_calls_after_the_request_read_only_the_taps_copies(tap, mesh, monkeypatch):
    """After the request the chunk's own tensors (the forward's: the complete column, keep, fill, kv_block_start, the hoisted masks) are
    freed; slab_check's repeat and timing calls run every form on the tap's copies, kern's expansion kernel (which reads kv_block_start's
    buffer) included. queue207 failed here: the tap kept no copy of kv_block_start, and kern read the freed tensor."""
    import slab_check as S
    monkeypatch.setenv(tap.FORMS_ENV, "q512,q32,q512:kern")
    case = slab_case(2048, 512, blocks=1024, seed=8)
    tap_attention(case)
    case.state.compressed_index_cache = case.state.keys
    tap.sparse_indices(case.attention, case.iq, case.state, case.chunk, case.constants)
    e = tap.TAP[2048]
    assert set(e["ours"]) == {"q512", "q32", "q512:kern"} and e["errors"] == {}
    for t in (case.chunk.complete_blocks_col, case.chunk.row_keep_bits, case.chunk.row_fill, case.chunk.kv_block_start):
        mesh.deallocate(t)                                       # the end of the forward: the demo's chunk inputs are gone
    fns, made = tap.calls(mesh, e)
    for form in ("q512", "q32", "q512:kern"):
        out = fns[f"ours:{form}"]()
        assert torch.equal(out.chip(1)[0, 0], demo_rows(case)), form
    tap.release_stages(mesh, made)
    assert e["pos"].alive and e["pos"] is not case.chunk.kv_block_start
    dev = S.read_indexer_tap(mesh, tap.TAP, prefill_rows=2512)
    rep_ = S.repeat_indexer(mesh, tap, dev[2048])
    assert rep_["q512:kern"]["equal"] and rep_["q512:kern"]["vs_replayed"]
    tap.release()
    assert not e.get("pos")


def test_the_tap_releases_its_copies(tap, mesh):
    case = slab_case(2048, 512, blocks=1024)
    tap_attention(case)
    tap.sparse_indices(case.attention, case.iq, case.state, case.chunk, case.constants)
    kept = [tap.TAP[2048][n] for n in ("demo", "iq", "masked")] + list(tap.TAP[2048]["ours"].values())
    tap.release()
    assert tap.TAP == {} and not any(t.alive for t in kept)


# ------------------------------------------------------------------------------------------------ the engine switch

def test_the_engine_switch_sets_the_hook_and_refuses_what_it_must(tmp_path):
    import argparse
    sys.path.insert(0, str(TT / "engine"))
    E = importlib.import_module("engine_main")
    ns = E.build_parser().parse_args(["--serve"])
    assert ns.prefill_indexer == "demo"
    assert E.build_parser().parse_args(["--serve", "--prefill-indexer", "slab"]).prefill_indexer == "slab"
    py = tmp_path / "tree" / E.DEMO_QSA_PY
    py.parent.mkdir(parents=True)
    py.write_text("def slab_indexer_hook(environ):\n    pass\n")
    env: dict = {}
    E.apply_slab_indexer_env(env, argparse.Namespace(prefill_slab=(2048, 1024, 512)), tmp_path / "tree")
    assert env == {"QWEN38_SLAB_INDEXER": "slab.indexer:sparse_indices"}
    with pytest.raises(SystemExit, match="--prefill-slab"):
        E.apply_slab_indexer_env({}, argparse.Namespace(prefill_slab=None), tmp_path / "tree")
    with pytest.raises(SystemExit, match="p1-slab-indexer"):
        E.apply_slab_indexer_env({}, argparse.Namespace(prefill_slab=2048), tmp_path / "nowhere")
    with pytest.raises(SystemExit, match="already holds"):
        E.apply_slab_indexer_env({"QWEN38_SLAB_INDEXER": "slab.indexer_tap:sparse_indices"}, argparse.Namespace(prefill_slab=2048),
                                 tmp_path / "tree")
    # blocks: sparse_blocks, with our QSA hook and the compact form only (tt/tests/test_engine_prefill_qsa.py checks the refusals)
    assert E.build_parser().parse_args(["--serve", "--prefill-indexer", "blocks"]).prefill_indexer == "blocks"
    py.write_text("def slab_indexer_hook(environ):\n    pass\n\n\nclass SlabSparseBlocks:\n    pass\n")
    env = {"QWEN38_SLAB_QSA": "slab.qsa:attention_rows"}
    E.apply_slab_indexer_env(env, argparse.Namespace(prefill_slab=2048, prefill_qsa="slab", prefill_indexer="blocks"), tmp_path / "tree")
    assert env["QWEN38_SLAB_INDEXER"] == "slab.indexer:sparse_blocks"


def test_the_engine_reports_the_selection():
    sys.path.insert(0, str(TT / "engine"))
    D = importlib.import_module("engine_demo")
    assert D.prefill_indexer_info({}, {}) == {"prefill_indexer": "demo"}
    stats = SimpleNamespace(STATS={"calls": 39, "forms": [512, 1024, 2048], "fallbacks": 0, "form": "q512"})
    got = D.prefill_indexer_info({"QWEN38_SLAB_INDEXER": "slab.indexer:sparse_indices"}, {"slab.indexer": stats})
    assert got == {"prefill_indexer": "slab.indexer:sparse_indices", "prefill_indexer_calls": "39", "prefill_indexer_forms": "512/1024/2048",
                   "prefill_indexer_form": "q512", "prefill_indexer_fallbacks": "0"}
    stats.STATS["compact"] = 39
    got = D.prefill_indexer_info({"QWEN38_SLAB_INDEXER": "slab.indexer:sparse_blocks"}, {"slab.indexer": stats})
    assert got["prefill_indexer"] == "slab.indexer:sparse_blocks" and got["prefill_indexer_compact"] == "39"


def test_the_run_config_writes_the_switch_and_keeps_the_records(tmp_path):
    sys.path.insert(0, str(TT / "serve"))
    M = importlib.import_module("make_run_config")
    base = dict(profile="tt-quietbox-2", tokenizer="tok", checkpoint="ck", cache_root="cr", prefill_slab="2048,1024,512",
                replay_records="rec.jsonl", replay_gate="require")
    off = M.build(**base)
    on = M.build(**base, prefill_indexer="slab")
    assert "--prefill-indexer" not in off["args"]
    assert on["args"] == off["args"] + ["--prefill-indexer", "slab"]
    with pytest.raises(SystemExit, match="--prefill-slab"):
        M.build(**dict(base, prefill_slab=None), prefill_indexer="slab")
    # blocks: written as given, with our QSA only (the engine would refuse it otherwise)
    blk = M.build(**base, prefill_qsa="slab", prefill_indexer="blocks")
    assert blk["args"][-2:] == ["--prefill-indexer", "blocks"] and blk["args"][blk["args"].index("--prefill-qsa") + 1] == "slab"
    with pytest.raises(SystemExit, match="--prefill-qsa slab"):
        M.build(**base, prefill_indexer="blocks")


def test_the_run_config_default_takes_the_selection_where_the_tree_has_its_hook(tmp_path, monkeypatch):
    """After its serving round (bit-equal: no records of its own) make_run_config's default is --prefill-indexer slab wherever the
    patched tree carries the demo hook and slabs are on; an explicit demo, slabs off or the pinned tree leave it out."""
    import json
    sys.path.insert(0, str(TT / "serve"))
    M = importlib.import_module("make_run_config")
    tree = tmp_path / "tt-metal-p1"
    (tree / "ttnn" / "ttnn").mkdir(parents=True)
    (tree / "ttnn" / "ttnn" / "_ttnn.so").write_bytes(b"")
    (tree / "python_env").mkdir()
    monkeypatch.setattr(M, "PATCHED_TT_METAL", tree)
    out = tmp_path / "cfg.json"
    base = ["--tokenizer", "/t", "--profile", "tt-quietbox-2", "--pack", "none", "--cache-root", str(tmp_path / "c"),
            "--log", str(tmp_path / "l" / "e.log"), "--out", str(out)]

    def args(extra=()):
        M.main([*base, *extra])
        return json.loads(out.read_text())["args"]
    assert "--prefill-indexer" not in args()                             # the tree has no hook yet
    qsa = tree / M.DEMO_QSA_REL
    qsa.parent.mkdir(parents=True)
    qsa.write_text("def slab_indexer_hook(environ=None):\n    pass\n")
    a = args()
    assert a[a.index("--prefill-indexer") + 1] == "slab" and a[a.index("--prefill-slab") + 1] == "2048,1024,512"
    for extra in (["--prefill-indexer", "demo"], ["--prefill-slab", "0"], ["--tt-metal", "pinned"]):
        assert "--prefill-indexer" not in args(extra), extra
    with pytest.raises(SystemExit):
        args(["--prefill-indexer", "slab", "--tt-metal", "pinned"])


def test_the_served_form_is_kern_unless_the_variable_names_another_checked_form():
    """q512:kern serves (step (b), bit-equal on the device); STRATA_INDEXER_FORM picks another of the checked forms (the serving round's
    base, a fallback) and nothing else."""
    assert IX.FORM == "q512:kern" and IX.serving_form({}) == "q512:kern" and IX.STATS["form"] == "q512:kern"
    assert IX.serving_form({IX.FORM_ENV: "q512"}) == "q512" and IX.STATS["form"] == "q512"
    assert IX.serving_form({IX.FORM_ENV: ""}) == "q512:kern"
    for bad in ("h4", "q512:all", "q64", "q512:chip:x"):
        with pytest.raises(ValueError, match="STRATA_INDEXER_FORM"):
            IX.serving_form({IX.FORM_ENV: bad})
    assert all(IX.parse_form(f)[0] in IX.BIT_EQUAL for f in IX.SERVING_FORMS)


def test_the_hook_serves_the_kern_form_on_the_stand_in_mesh(mesh, monkeypatch):
    monkeypatch.delenv(IX.FORM_ENV, raising=False)
    case = slab_case(1024, 1536, blocks=1024, seed=21)
    out = IX.sparse_indices(case.attention, case.iq, case.state, case.chunk, case.constants)
    assert all(torch.equal(out.chip(c)[0, 0], demo_rows(case)) for c in range(CHIPS)) and IX.STATS["form"] == "q512:kern"
    assert mesh.slices_wide == 0                                     # (kern's uncut q512 rows: no score cut)
