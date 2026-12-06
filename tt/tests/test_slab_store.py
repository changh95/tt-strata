"""The slab MoE's L1 contribution store (tt/slab/moe.py store_kb, STRATA_SLAB_MOE_STORE_KB; kernels/moe_store.hpp; docs/tt/
prefill-rp1-slab-moe.md §21) without a device: N from the KB a bank, the pages below 8 N exactly the row tiles below N, phase B's writer
and phase C's reader given the store, and its lifetime: allocated for phase B and freed after phase C inside every drop-in call, so a slab
trace that captures the call never holds it past the call (docs/incidents/2026-12-05.md, the rule's L1 side)."""
import math
import re
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
sys.path.insert(0, str(TT / "tests"))
from test_slab_dropin import RING, W01, W2, dropin, inputs  # noqa: E402,F401  (dropin: the fixture)
from test_slab_dropin_cs import cs, l1_sharded  # noqa: E402,F401  (cs: the fixture)
from test_slab_moe_device_contract import FakeTensor  # noqa: E402

BANKS = 110
KB = 600


def phase_of(pd) -> str:
    program = next(iter(pd.values()))                                # (the packed dispatch has one program per chip)
    stem = Path(program.kernels[0].kernel_source).stem               # moe_b_reader, moe_cs_b_reader, moe_dispatch, moe_cs_dispatch, ...
    return "D" if "dispatch" in stem else stem.split("_")[-2].upper()


def kernel(pd, role: str):
    program = next(iter(pd.values()))
    (k,) = [k for k in program.kernels if Path(k.kernel_source).stem.endswith(role)]
    return k


def record(t):
    """Every allocation (with its memory config), free and generic_op, in order."""
    events = []
    alloc, free, op = t.allocate_tensor_on_device, t.deallocate, t.generic_op

    def allocate(shape, dtype, layout, mesh, mc):
        out = alloc(shape, dtype, layout, mesh, mc)
        events.append(("alloc", mc, out))
        return out

    def deallocate(x):
        events.append(("free", x))
        return free(x)

    def generic_op(io, pd):
        events.append(("op", phase_of(pd), io, pd))
        return op(io, pd)
    t.allocate_tensor_on_device, t.deallocate, t.generic_op = allocate, deallocate, generic_op
    t.L1_MEMORY_CONFIG = "L1_MEMORY_CONFIG"
    t.get_memory_view = lambda mesh, buffer_type: types.SimpleNamespace(num_banks=BANKS) if buffer_type == "L1" else None
    return events


def check_call(SM, all_events, form, rows: int, bound: int):
    """One drop-in call's events: D, A, the store, B and C with it, the store freed after C; nothing of the store left. Between the
    store's allocation and its free nothing but B and C is enqueued, allocated or freed: they are the only programs that ever launch
    beside it (docs §21.1)."""
    n = SM.store_tiles(KB, BANKS, bound)
    events = [e for e in all_events if e[0] != "alloc" or e[1] == "L1_MEMORY_CONFIG"]
    ops = [e for e in events if e[0] == "op"]
    assert [e[1] for e in ops] == ["D", "A", "B", "C"]
    stores = [e for e in events if e[0] == "alloc" and e[1] == "L1_MEMORY_CONFIG"]
    assert len(stores) == 1
    store = stores[0][2]
    assert store.shape == [n * 8, 32 * 10 * 32]                                         # [8 N, 10,240] bf16, 20,480 B pages
    i_alloc, i_a, i_b, i_c = (events.index(stores[0]), *(events.index(e) for e in ops[1:]))
    i_free = events.index(("free", store))
    assert i_a < i_alloc < i_b < i_c < i_free                                           # alive only from before B to after C
    j_alloc, j_free = all_events.index(stores[0]), all_events.index(("free", store))
    between = all_events[j_alloc + 1:j_free]
    assert [e[:2] for e in between] == [("op", "B"), ("op", "C")]                       # nothing else enqueued, allocated or freed
    _, _, io_b, pd_b = ops[2]
    _, _, io_c, pd_c = ops[3]
    assert store in io_b and store in io_c and io_b[-1] is form.contrib
    assert kernel(pd_b, "writer").common_runtime_args == [form.contrib.addr, store.addr, 8 * n]
    assert kernel(pd_c, "reader").common_runtime_args[2:] == [form.contrib.addr, store.addr, 8 * n]
    assert form.store is None
    return n


def test_n_from_the_kb_a_bank_and_the_bound():
    from slab import moe as SM
    assert SM.CONTRIB_PAGE == 20480
    assert SM.store_tiles(0, BANKS, 768) == 0 and SM.store_tiles(19, BANKS, 768) == 0      # less than a page a bank: off
    assert SM.store_tiles(600, 110, 768) == 600 * 1024 // 20480 * 110 // 8 == 412
    assert SM.store_tiles(600, 110, 300) == 300                                            # never past the form's bound
    for kb in (20, 100, 333, 600, 777, 1000):
        for banks in (100, 110, 120, 130):
            n = SM.store_tiles(kb, banks, 10 ** 6)
            assert math.ceil(8 * n / banks) * 20480 <= kb * 1024                           # the most pages any bank holds fit
            assert 8 * (n + 1) > (kb * 1024 // 20480) * banks                              # and N is the largest that does


def test_the_variable_is_off_unless_set_and_refuses_junk():
    from slab import moe as SM
    assert SM.store_kb_env({}) == 0 and SM.store_kb_env({SM.STORE_ENV: ""}) == 0 and SM.store_kb_env({SM.STORE_ENV: "0"}) == 0
    assert SM.store_kb_env({SM.STORE_ENV: "512"}) == 512
    for bad in ("-1", "1.5", "lots"):
        with pytest.raises(ValueError, match=SM.STORE_ENV):
            SM.store_kb_env({SM.STORE_ENV: bad})


def test_the_pages_below_8n_are_the_row_tiles_below_n():
    """moe_common.hpp contrib_page(g, role) = g * 8 + (role + g) mod 8 lies in [8 g, 8 g + 8): page < 8 N exactly when g < N, so the
    store's test on the page (moe_store.hpp) puts whole row tiles in L1."""
    hdr = (TT / "slab" / "kernels" / "moe_common.hpp").read_text()
    assert "return g * kRing + ((role + g) & (kRing - 1));" in hdr
    page = lambda g, role: g * 8 + ((role + g) & 7)                                         # noqa: E731
    for n in (0, 1, 7, 300, 412, 1151):
        for g in range(0, 1152, 7):
            for role in range(8):
                assert (page(g, role) < 8 * n) == (g < n)


def test_the_kernels_take_the_store_from_their_common_args():
    kdir = TT / "slab" / "kernels"
    store = (kdir / "moe_store.hpp").read_text()
    assert "page < l1_pages ? l1.get_noc_addr(page, offset, noc) : dram.get_noc_addr(page, offset, noc)" in store
    assert "InterleavedAddrGen<true> dram" in store and "InterleavedAddrGen<false> l1" in store
    for name, args in (("moe_b_writer.cpp", (0, 1, 2)), ("moe_cs_b_writer.cpp", (0, 1, 2)), ("moe_c_reader.cpp", (2, 3, 4))):
        src = (kdir / name).read_text()
        assert '#include "moe_store.hpp"' in src, name
        want = "contrib_store(" + ", ".join(f"get_common_arg_val<uint32_t>({i})" for i in args) + ")"
        assert want in re.sub(r"\s+", " ", src).replace("( ", "("), name
        assert "InterleavedAddrGen<true> contrib" not in src, name                         # every contribution address via the store


def test_the_packed_drop_in_holds_the_store_only_inside_each_call(dropin, monkeypatch):
    t, mesh, SM, allocs, uploads = dropin
    events = record(t)
    monkeypatch.setenv(SM.STORE_ENV, str(KB))
    monkeypatch.setattr(SM, "STORE_VIEWS", [])
    t.get_allocator_base_address = lambda mesh, buffer_type: 100_000
    t.get_memory_view = lambda mesh, buffer_type: types.SimpleNamespace(
        num_banks=BANKS, largest_contiguous_bytes_free_per_bank=900_000, total_bytes_free_per_bank=1_000_000,
        block_table=[{"address": 1_392_512, "size": 180_000, "allocated": "yes"}, {"address": 100_000, "size": 900_000, "allocated": "no"}])
    demo_moe = types.SimpleNamespace(mesh_device=mesh)
    t.is_trace_capture_active = lambda device: False
    for rows in (2048, 512, 2048, 512):
        events.clear()
        x, routing = inputs(rows)
        SM.routed_partial(demo_moe, x, routing, W01, W2)
        t.is_trace_capture_active = lambda device: True        # the warm passes first, then as the slab traces' captures make them
        form = SM._SLABS[(id(mesh), rows)]
        assert form.store_n == SM.store_tiles(KB, BANKS, SM.W.tiles_bound(rows)) > 0
        check_call(SM, events, form, rows, SM.W.tiles_bound(rows))
    # the allocator's view at B's entry, once per form (the second 2048-row call adds none)
    assert [v["rows"] for v in SM.STORE_VIEWS] == [2048, 512]
    v = SM.STORE_VIEWS[0]
    assert v["before"] == {"lowest": 1_392_512, "largest_free": 900_000, "free": 1_000_000, "banks": BANKS, "base": 100_000}
    assert v["n"] == SM.store_tiles(KB, BANKS, SM.W.tiles_bound(2048)) and v["pages_a_bank"] == math.ceil(8 * v["n"] / BANKS)
    assert (v["cb_b"], v["cb_c"]) == (SM._SLABS[(id(mesh), 2048)].cb.b, SM._SLABS[(id(mesh), 2048)].cb.c)


def test_the_column_split_drop_in_holds_the_store_only_inside_each_call(cs, monkeypatch):
    t, mesh, SM, allocs, uploads, untilized = cs
    events = record(t)
    monkeypatch.setenv(SM.STORE_ENV, str(KB))
    demo_moe = types.SimpleNamespace(mesh_device=mesh)
    capture = {"on": False}
    t.is_trace_capture_active = lambda device: capture["on"]
    for rows, sharded in ((2048, False), (128, False), (32, True), (2048, False), (128, False)):
        events.clear()
        x, routing = inputs(rows)
        if sharded:
            l1_sharded(x)
        SM.routed_partial_cs(demo_moe, x, routing, W01, W2)
        capture["on"] = True                     # the later calls as the slab traces' captures make them: the same order, the same frees
        form = SM._CS_FORMS[(id(mesh), rows, 0 if sharded else 1)]
        check_call(SM, events, form, rows, form.CS.tiles_bound(rows))


def test_a_store_left_by_phase_b_alone_is_gone_before_the_next_d_x_or_a(dropin):
    """slab_check's phase-by-phase runs and timing traces: B alone keeps its store for C alone; any call with D, X or A frees it first;
    close() frees one left over."""
    t, mesh, SM, allocs, uploads = dropin
    events = record(t)
    moe = SM.SlabMoe(mesh, 512, RING, store_kb=KB)
    moe.ensure_tables()
    x = FakeTensor([1, 1, 512, 2560], "bfloat16", "TILE_LAYOUT")
    moe.run(x, W01, W2, phases="B")
    store = moe.store
    assert store is not None and ("free", store) not in events
    moe.run(x, W01, W2, phases="C")
    assert moe.store is None and ("free", store) in events
    for phases in ("A", "X", "XABC"):
        moe.run(x, W01, W2, phases="B")
        left = moe.store
        events.clear()
        moe.run(x, W01, W2, phases=phases)
        ops = [i for i, e in enumerate(events) if e[0] == "op"]
        assert events.index(("free", left)) < min(ops, default=len(events))                # freed before A (or X) runs
        assert moe.store is None
    moe.run(x, W01, W2, phases="B")
    left = moe.store
    moe.close()
    assert ("free", left) in events and moe.store is None


def test_a_call_of_b_or_c_alone_untilizes_nothing(dropin):
    """Only phase A reads x: a call of B or C alone (slab_check's phase timings, the store probe's) makes no x, so with keep_x off nothing
    is left behind (queue212: a column-split x shard left by B-alone timings sat in L1 below another object's phase A)."""
    t, mesh, SM, allocs, uploads = dropin
    made = []
    untilize = t.untilize
    t.untilize = lambda x, memory_config=None: made.append(1) or untilize(x, memory_config)
    moe = SM.SlabMoe(mesh, 512, RING)
    moe.keep_x = False
    moe.ensure_tables()
    x = FakeTensor([1, 1, 512, 2560], "bfloat16", "TILE_LAYOUT")
    for phases in ("B", "C", "BC"):
        moe.run(x, W01, W2, phases=phases)
        assert made == [] and moe.x_rm is None
    moe.run(x, W01, W2, phases="A")                                   # A without X: x made, then freed after A (keep_x off)
    assert made == [1] and moe.x_rm is None
    moe.keep_x = True
    moe.run(x, W01, W2, phases="XA")
    moe.run(x, W01, W2, phases="B")
    assert made == [1, 1] and moe.x_rm is not None                    # kept for the next A, not made again


def test_without_the_store_nothing_changes_but_two_zero_args(dropin):
    t, mesh, SM, allocs, uploads = dropin
    events = record(t)
    moe = SM.SlabMoe(mesh, 512, RING)
    assert moe.store_n == 0 and moe.l1_banks == 0                                           # no memory view asked for
    moe.ensure_tables()
    moe.run(FakeTensor([1, 1, 512, 2560], "bfloat16", "TILE_LAYOUT"), W01, W2, phases="XABC")
    assert not [e for e in events if e[0] == "alloc" and e[1] == "L1_MEMORY_CONFIG"]
    ops = {e[1]: e for e in events if e[0] == "op"}
    assert kernel(ops["B"][3], "writer").common_runtime_args == [moe.contrib.addr, 0, 0]
    assert kernel(ops["C"][3], "reader").common_runtime_args[2:] == [moe.contrib.addr, 0, 0]
    assert ops["B"][2] == [moe.a, W2, moe.tables["list_b"], moe.contrib]


def test_store_share_counts_the_valid_rows_in_the_first_n_tiles():
    from slab import moe as SM
    from slab import moe_work as W
    g = torch.Generator().manual_seed(3)
    ind = torch.stack([torch.randperm(512, generator=g)[:10] for _ in range(256)])
    sc = torch.rand(256, 10, generator=g)
    plan = W.build(ind, sc, 0, 110)
    whole = SM.store_share(plan, plan.tiles)
    assert whole == {"tiles": plan.tiles, "in_l1": plan.tiles, "rows_share": 1.0}
    assert SM.store_share(plan, 0)["rows_share"] == 0.0
    half = SM.store_share(plan, plan.tiles // 2)
    rows_in = sum(1 for t in plan.row_token[: plan.tiles // 2 * 32] if t != W.PAD)
    assert half["rows_share"] == round(rows_in / sum(1 for t in plan.row_token if t != W.PAD), 4)
