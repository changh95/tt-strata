"""The column-split layout's serving drop-in (tt/slab/moe.py routed_partial_cs, QWEN38_SLAB_MOE=slab.moe:routed_partial_cs with
QWEN38_SLAB_MOE_CHUNKS=1; docs/tt/prefill-rp1-slab-moe.md §20.5) without a device: every form of 32 to 2,048 rows on one DRAM scratch,
allocated at the first call only and never under a trace capture; x to an L1 shard from DRAM, to DRAM rows from the 32-row forms'
L1-sharded x; a fresh partial per call; D', A', B', C each call; what the kernels cannot read refused; the overflow check covers it."""
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
sys.path.insert(0, str(TT / "tests"))
from test_slab_dropin import RING, W01, W2, dram, dropin, inputs  # noqa: E402,F401  (dropin: the fixture)
from test_slab_moe_device_contract import FakeTensor  # noqa: E402


@pytest.fixture
def cs(dropin, monkeypatch):
    t, mesh, SM, allocs, uploads = dropin
    t.ShardSpec = lambda grid, shape, orient: types.SimpleNamespace(grid=grid, shape=shape, orientation=orient)
    t.ShardOrientation = types.SimpleNamespace(ROW_MAJOR="ROW_MAJOR")
    t.TensorMemoryLayout.WIDTH_SHARDED = "WIDTH_SHARDED"
    t.MemoryConfig = lambda layout, buffer, spec: types.SimpleNamespace(memory_layout=layout, buffer_type=buffer, spec=spec)
    t.is_trace_capture_active = lambda device: False
    untilized = []

    def untilize(x, memory_config=None):
        untilized.append((x.shape[2], getattr(memory_config, "buffer_type", "DRAM"), getattr(memory_config, "memory_layout", "INTERLEAVED")))
        out = FakeTensor(x.shape, "bfloat16", "ROW_MAJOR_LAYOUT")
        out.memory_config = lambda: memory_config
        return out
    t.untilize = untilize
    mesh.worker_core_from_logical_core = lambda c: types.SimpleNamespace(x=c.x + 1, y=c.y + 2)
    monkeypatch.setattr(SM, "_CS_SCRATCH", {})
    monkeypatch.setattr(SM, "_CS_FORMS", {})
    return t, mesh, SM, allocs, uploads, untilized


def l1_sharded(x):
    x.memory_config = lambda: types.SimpleNamespace(buffer_type="L1", memory_layout="WIDTH_SHARDED")
    return x


def test_every_form_shares_one_scratch_allocated_at_the_first_call(cs):
    t, mesh, SM, allocs, uploads, untilized = cs
    demo_moe = types.SimpleNamespace(mesh_device=mesh)
    outs = []
    # the warm passes: slabs, the 128-row chunk, the 32-row chunk (its x width-sharded in L1), the MTP layer's forms again
    for rows, sharded in ((2048, False), (512, False), (128, False), (32, True), (1536, False), (32, True), (128, False)):
        x, routing = inputs(rows)
        if sharded:
            l1_sharded(x)
        before, calls = len(allocs), len(t.calls)
        out = SM.routed_partial_cs(demo_moe, x, routing, W01, W2)
        assert out.shape == [1, 1, rows, 2560] and out.dtype == "bfloat16" and out.layout == "TILE_LAYOUT"
        outs.append(out)
        if len(outs) > 1:
            assert allocs[before:] == [[1, 1, rows, 2560]]                     # after the first call: only the call's own partial
        d, a, b, c = t.calls[calls:]                                           # D', A', B', C, one program each for the mesh
        assert d[0][0] is routing.indices and d[0][1] is routing.scores and c[0][-1] is out
        (pa,) = a[1].values()                                                   # A''s reader: the same per-core arg count every form
        lens = {len(args) for col in pa.kernels[0].runtime_args.values() for args in col.values()}
        assert lens == ({1 + SM.CS_X_SHARD_SLOTS} if not sharded else {1}), (rows, lens)
        if not sharded:
            shard = list(pa.kernels[0].runtime_args.values())[0]
            first = next(iter(shard.values()))
            assert all(v != 0 for v in first[1:1 + rows // 32]) and all(v == 0 for v in first[1 + rows // 32:])
        assert untilized[-1] == ((rows, "DRAM", "INTERLEAVED") if sharded else (rows, "L1", "HEIGHT_SHARDED"))
    assert len({id(o) for o in outs}) == len(outs)
    owner = SM._CS_SCRATCH[id(mesh)]
    assert isinstance(owner, SM.SlabMoeCs) and owner.rows == SM.ROWS_MAX and owner.partial is None and owner.x_src == 1
    tiles = owner.tiles_max
    assert tiles == owner.CS.tiles_bound(SM.ROWS_MAX)
    assert allocs[:2] == [[tiles * 32, 160], [tiles * 8, 32 * 10 * 32]]       # the scratch, once, for 2,048 rows
    assert len(uploads) == 8                                                   # the tables zeroed once
    forms = SM._CS_FORMS
    assert set(forms) == {(id(mesh), r, x) for r, x in ((2048, 1), (512, 1), (128, 1), (32, 0), (1536, 1))}
    assert all(f.a is owner.a and f.contrib is owner.contrib and f.tables is owner.tables and not f.keep_x for f in forms.values())
    assert forms[(id(mesh), 32, 0)].x_src == 0 and forms[(id(mesh), 128, 1)].x_src == 1
    assert SM.STATS["calls"] == 7 and SM.STATS["forms"] == [32, 128, 512, 1536, 2048]


def test_the_packed_and_column_drop_ins_count_together(cs):
    t, mesh, SM, allocs, uploads, untilized = cs
    demo_moe = types.SimpleNamespace(mesh_device=mesh)
    SM.routed_partial(demo_moe, *inputs(512), W01, W2)
    SM.routed_partial_cs(demo_moe, *inputs(256), W01, W2)
    assert SM.STATS["calls"] == 2 and SM.STATS["forms"] == [256, 512, 2048]
    packed, column = SM._SCRATCH[id(mesh)], SM._CS_SCRATCH[id(mesh)]
    counts = {"p": [[0, 0, 0]] * 4, "c": [[0, 0, 0]] * 4}
    packed.overflow_counts = lambda: counts["p"]
    column.overflow_counts = lambda: counts["c"]
    assert SM.check_overflows(raise_new=False) == 0
    counts["c"] = [[0, 1, 0]] + [[0, 0, 0]] * 3                                # the column-split dispatch overflowed once
    with pytest.raises(SM.SlabMoeOverflow, match="1 time"):
        SM.check_overflows()


def test_what_the_kernels_cannot_read_is_refused(cs):
    t, mesh, SM, allocs, uploads, untilized = cs
    demo_moe = types.SimpleNamespace(mesh_device=mesh)
    with pytest.raises(RuntimeError, match="steps of 32"):
        SM.routed_partial_cs(demo_moe, *inputs(48), W01, W2)
    with pytest.raises(RuntimeError, match="steps of 32"):
        SM.routed_partial_cs(demo_moe, *inputs(4096), W01, W2)
    x, routing = inputs(128)
    with pytest.raises(RuntimeError, match="L1 sharded at 32"):
        SM.routed_partial_cs(demo_moe, l1_sharded(x), routing, W01, W2)
    with pytest.raises(RuntimeError, match="full_hidden"):
        SM.routed_partial_cs(demo_moe, *inputs(256, x_dtype="bfloat8_b"), W01, W2)
    x, routing = inputs(32)
    routing.scores.memory_config = lambda: types.SimpleNamespace(buffer_type="L1", memory_layout="HEIGHT_SHARDED")
    with pytest.raises(RuntimeError, match="routing.scores"):
        SM.routed_partial_cs(demo_moe, x, routing, W01, W2)
    t.is_trace_capture_active = lambda device: True                           # the first call inside a capture: refused
    with pytest.raises(RuntimeError, match="trace capture"):
        SM.routed_partial_cs(demo_moe, *inputs(2048), W01, W2)
    t.graph.is_graph_capture_active = lambda: True
    with pytest.raises(RuntimeError, match="graph capture"):
        SM.routed_partial_cs(demo_moe, *inputs(2048), W01, W2)
    assert allocs == [] and uploads == [] and SM._CS_SCRATCH == {} and SM._CS_FORMS == {}


def test_a_capture_after_the_warm_pass_builds_no_scratch(cs):
    t, mesh, SM, allocs, uploads, untilized = cs
    demo_moe = types.SimpleNamespace(mesh_device=mesh)
    SM.routed_partial_cs(demo_moe, *inputs(2048), W01, W2)                     # the warm pass
    t.is_trace_capture_active = lambda device: True                           # then the captures: the forms reuse the scratch
    before = len(allocs)
    SM.routed_partial_cs(demo_moe, *inputs(512), W01, W2)
    assert allocs[before:] == [[1, 1, 512, 2560]] and len(uploads) == 8
