"""The slab MoE's serving drop-in (tt/slab/moe.py routed_partial, QWEN38_SLAB_MOE=slab.moe:routed_partial; docs/tt/prefill-rp1-slab-moe.md
§18) without a device: one DRAM scratch for every slab form, allocated at the first call only; a fresh partial per call; what the kernels
read checked and anything else refused; never under a graph capture."""
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
sys.path.insert(0, str(TT / "tests"))
from test_slab_moe_device_contract import FakeTensor, fake_ttnn  # noqa: E402

BF4 = "models.demos.blackhole.qwen38_flash_next.ttnn.bf4"
RING = (4, 0, 2, 6, 7, 3, 5, 1)


def dram(t):
    t.memory_config = lambda: types.SimpleNamespace(buffer_type="DRAM", memory_layout="INTERLEAVED")
    return t


@pytest.fixture
def dropin(monkeypatch):
    t, mesh = fake_ttnn()
    t.uint16 = "uint16"
    t.BufferType = types.SimpleNamespace(DRAM="DRAM", L1="L1")
    t.TensorMemoryLayout = types.SimpleNamespace(INTERLEAVED="INTERLEAVED", HEIGHT_SHARDED="HEIGHT_SHARDED")
    t.graph = types.SimpleNamespace(is_graph_capture_active=lambda: False)
    allocs, uploads = [], []
    alloc, upload = t.allocate_tensor_on_device, t.from_torch
    t.allocate_tensor_on_device = lambda shape, *a: allocs.append(list(shape)) or dram(alloc(shape, *a))
    t.from_torch = lambda host, **k: uploads.append(list(host.shape)) or upload(host, **k)
    t.untilize = lambda x, memory_config=None: dram(FakeTensor(x.shape, "bfloat16", "ROW_MAJOR_LAYOUT"))
    monkeypatch.setitem(sys.modules, "ttnn", t)
    monkeypatch.setitem(sys.modules, BF4, types.SimpleNamespace(qualify_live_bf4_ring=lambda m: RING))
    from slab import moe as SM
    monkeypatch.setattr(SM, "_SCRATCH", {})
    monkeypatch.setattr(SM, "_SLABS", {})
    monkeypatch.setattr(SM, "STATS", {"calls": 0, "forms": []})
    return t, mesh, SM, allocs, uploads


def inputs(rows, x_dtype="bfloat16", where="DRAM"):
    x = dram(FakeTensor([1, 1, rows, 2560], x_dtype, "TILE_LAYOUT"))
    if where != "DRAM":
        x.memory_config = lambda: types.SimpleNamespace(buffer_type=where, memory_layout="INTERLEAVED")
    routing = types.SimpleNamespace(scores=dram(FakeTensor([1, 1, rows, 10], "bfloat16", "ROW_MAJOR_LAYOUT")),
                                    indices=dram(FakeTensor([1, 1, rows, 10], "uint16", "ROW_MAJOR_LAYOUT")))
    return x, routing


W01, W2 = FakeTensor([8, 1, 128, 10, 320, 128], "bfloat4_b"), FakeTensor([8, 1, 128, 5, 320, 128], "bfloat4_b")


def test_every_slab_form_shares_one_scratch_allocated_at_the_first_call(dropin):
    t, mesh, SM, allocs, uploads = dropin
    demo_moe = types.SimpleNamespace(mesh_device=mesh)
    outs = []
    for rows in (512, 2048, 1024, 2048, 512):              # the warm passes in any order, then the MTP layer's pass of a form again
        x, routing = inputs(rows)
        before = len(allocs)
        out = SM.routed_partial(demo_moe, x, routing, W01, W2)
        assert out.shape == [1, 1, rows, 2560] and out.dtype == "bfloat16" and out.layout == "TILE_LAYOUT"
        outs.append(out)
        if rows != 512 or len(outs) > 1:
            assert allocs[before:] == [[1, 1, rows, 2560]]   # after the first call: only the call's own partial
    assert len({id(o) for o in outs}) == len(outs)           # a fresh partial per call (the demo frees it after its add)
    tiles = SM.W.tiles_bound(SM.ROWS_MAX)
    assert allocs[:2] == [[tiles * 32, 640], [tiles * 8, 32 * 10 * 32]]     # the scratch, once, for 2048 rows (the first call was 512)
    assert len(uploads) == 7 and [2048 // 32 * 4, 32 * SM.W.TOK_WORDS] in uploads       # the tables zeroed once; the token table for 2048
    owner = SM._SCRATCH[id(mesh)]
    assert owner.rows == SM.ROWS_MAX and owner.partial is None
    slabs = {r: SM._SLABS[(id(mesh), r)] for r in (512, 1024, 2048)}
    assert all(s.a is owner.a and s.contrib is owner.contrib and s.tables is owner.tables for s in slabs.values())
    assert SM.STATS == {"calls": 5, "forms": [512, 1024, 2048]}
    assert SM.scratch_bytes(owner) == tiles * 32 * 640 * 2 + tiles * 8 * 32 * 320 * 2          # about 157 MB per chip
    # every call: D (per chip), A, B, C on the shared buffers; C with both NOCs
    d, a, b, c = t.calls[-4:]
    assert d[0][-1] is owner.tables["status"] and a[0][-1] is owner.a and b[0][-1] is owner.contrib and c[0][-1] is outs[-1]
    (pc,) = c[1].values()
    assert all(dict(k.named_compile_time_args)["c_rd2"] == 1 and dict(k.named_compile_time_args)["c_wr2"] == 1 for k in pc.kernels)
    slabs[512].close()                                         # a form that shares frees nothing of the owner's
    assert owner.a is not None and "status" in owner.tables


def test_what_the_kernels_cannot_read_is_refused(dropin):
    t, mesh, SM, allocs, uploads = dropin
    demo_moe = types.SimpleNamespace(mesh_device=mesh)
    with pytest.raises(RuntimeError, match="DRAM INTERLEAVED"):
        SM.routed_partial(demo_moe, *inputs(2048, where="L1"), W01, W2)
    with pytest.raises(RuntimeError, match="full_hidden"):
        SM.routed_partial(demo_moe, *inputs(2048, x_dtype="bfloat8_b"), W01, W2)
    x, routing = inputs(2048)
    routing.indices.dtype = "uint32"
    with pytest.raises(RuntimeError, match="routing.indices"):
        SM.routed_partial(demo_moe, x, routing, W01, W2)
    with pytest.raises(RuntimeError, match="steps of 128"):
        SM.routed_partial(demo_moe, *inputs(4096), W01, W2)
    t.graph.is_graph_capture_active = lambda: True
    with pytest.raises(RuntimeError, match="graph capture"):
        SM.routed_partial(demo_moe, *inputs(2048), W01, W2)
    assert allocs == [] and uploads == [] and SM._SCRATCH == {}   # nothing was allocated for a refused call


def test_a_slab_cannot_share_a_smaller_scratch(dropin):
    t, mesh, SM, allocs, uploads = dropin
    small = SM.SlabMoe(mesh, 512, RING, own_partial=False)
    with pytest.raises(ValueError, match="scratch"):
        SM.SlabMoe(mesh, 1024, RING, scratch=small)
    with pytest.raises(RuntimeError, match="out"):
        small.ensure_tables()
        small.run(FakeTensor([1, 1, 512, 2560], "bfloat16", "TILE_LAYOUT"), W01, W2, phases="XABC")
