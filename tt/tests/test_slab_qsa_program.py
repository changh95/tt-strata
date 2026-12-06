"""tt/slab/qsa.py against tt/slab/kernels/qsa_*.cpp without a device (P1 RP3a (b), docs/tt/prefill-rp3-qsa.md §4): a fake ttnn records
the program; every kernel's named compile-time args and runtime args are provided, the CB indices agree with kernels/qsa_cbs.hpp, the
reader's scratch layout fits its CB, the work items cover the slab once, the circular buffers fit the L1 left at KCB 40, and the drop-in
refuses what the kernels cannot read."""
import re
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
sys.path.insert(0, str(TT / "tests"))
from test_slab_moe_device_contract import L1_FREE_KCB40, FakeTensor, fake_ttnn  # noqa: E402

KDIR = TT / "slab" / "kernels"


def dram(t):
    t.memory_config = lambda: types.SimpleNamespace(buffer_type="DRAM", memory_layout="INTERLEAVED")
    return t


@pytest.fixture
def qsa(monkeypatch):
    t, mesh = fake_ttnn()
    t.uint16, t.uint32 = "uint16", "uint32"
    t.MathFidelity.HiFi4 = "HiFi4"
    t.BufferType = types.SimpleNamespace(DRAM="DRAM", L1="L1")
    t.TensorMemoryLayout = types.SimpleNamespace(INTERLEAVED="INTERLEAVED")
    t.graph = types.SimpleNamespace(is_graph_capture_active=lambda: False)
    alloc = t.allocate_tensor_on_device
    t.allocate_tensor_on_device = lambda shape, *a: dram(alloc(shape, *a))
    t.deallocate = lambda x: t.calls.append(("free", x))
    monkeypatch.setitem(sys.modules, "ttnn", t)
    from slab import qsa as SQ
    monkeypatch.setattr(SQ, "_PROGRAMS", {})
    monkeypatch.setattr(SQ, "STATS", {"calls": 0, "forms": [], "l1_queries": 0, "blocks": 0, "split": 0})
    return t, mesh, SQ


def named_of(path: Path) -> set:
    return set(re.findall(r'get_named_compile_time_arg_val\("(\w+)"\)', path.read_text()))


def test_the_cb_indices_agree_with_the_kernels_header():
    from slab import qsa as SQ
    src = (KDIR / "qsa_cbs.hpp").read_text()
    header = {}
    for names, value in re.findall(r"constexpr uint32_t ([^;=]+?) = (\d+)", src):
        header[names.strip()] = int(value)
    for line in re.findall(r"constexpr uint32_t ([^;]+);", src):
        for part in line.split(","):
            name, _, value = part.partition("=")
            header[name.strip()] = int(value.strip())
    assert {f"cb_{k}": v for k, v in SQ.CB.items()} == {k: v for k, v in header.items() if k.startswith("cb_")}


@pytest.mark.parametrize("qh,skt", [(6, 4), (3, 2)])
def test_every_kernel_gets_what_it_reads_and_the_items_cover_the_slab(qsa, qh, skt):
    t, mesh, SQ = qsa
    rows, T = 2048, 131072
    shape = SQ.QsaShape(rows=rows, allocated=T, qh=qh, skt=skt)
    prog = SQ.SlabQsa(mesh, shape)
    q = dram(FakeTensor([1, 6, rows, 256], "bfloat16", "TILE_LAYOUT"))
    idx = dram(FakeTensor([1, 1, rows, 2080], "uint32", "ROW_MAJOR_LAYOUT"))
    cache = dram(FakeTensor([1, 1, T, 512], "bfloat16", "ROW_MAJOR_LAYOUT"))
    out = prog.run(q, idx, cache)
    assert out.shape == [1, 6, rows, 256]
    io, pd = t.calls[-1]
    assert io == [q, idx, cache, out]
    (program,) = pd.values()
    by_role = {Path(k.kernel_source).stem.split("_")[1]: k for k in program.kernels}
    assert set(by_role) == {"reader", "writer", "compute"}
    for role, k in by_role.items():
        assert named_of(KDIR / f"qsa_{role}.cpp") <= {n for n, _ in k.named_compile_time_args}, role
    assert by_role["reader"].common_runtime_args == [q.addr, idx.addr, cache.addr]
    assert by_role["writer"].common_runtime_args == [out.addr]
    named_c = dict(by_role["compute"].named_compile_time_args)
    assert named_c["qsb"] == 3 and named_c["k_off_16b"] == 32 and named_c["scale_fp32"] == 0x3D800000      # 256^-0.5 = 1/16
    assert by_role["compute"].config.math_fidelity == "HiFi4" and by_role["compute"].config.fp32_dest_acc_en
    lo = SQ.SlabQsa(mesh, SQ.QsaShape(rows=rows, allocated=T, qh=qh, skt=skt, fidelity="HiFi2"))
    lo.run(q, idx, cache)
    (lo_prog,) = t.calls[-1][1].values()
    assert [k.config.math_fidelity for k in lo_prog.kernels if hasattr(k.config, "math_fidelity")] == ["HiFi2"]
    assert lo.shape.key == f"{qh}:{skt}:HiFi2" and shape.key == f"{qh}:{skt}"
    with pytest.raises(ValueError, match="fidelity"):
        SQ.SlabQsa(mesh, SQ.QsaShape(rows=rows, allocated=T, qh=qh, skt=skt, fidelity="HiFi9"))
    # every item once, on the core whose runtime args list it
    seen = []
    for col in by_role["reader"].runtime_args.values():
        for args in col.values():
            n = args[0]
            seen += args[1:1 + n]
            assert len(args) == 1 + prog.max_items
    assert sorted(seen) == list(range(shape.items))
    # the reader's scratch layout (qsa_reader.cpp S_*) fits its CB
    blocks, cap, chunk = T // 4, 2080, skt * 32
    s_row = (blocks * 4 + 63) // 64 * 64
    s_end = s_row + 2 * cap * 4 + 32 * 4 + chunk * 4 + chunk * 4
    page, pages = shape.cb_pages()[SQ.CB["scratch"]]
    assert s_end <= page * pages
    with pytest.raises(ValueError, match="skt"):
        SQ.SlabQsa(mesh, SQ.QsaShape(rows=rows, allocated=T, qh=qh, skt=16))   # 256 reads per NOC under one id: refused
    for t_odd in (14396, 131076):                               # a context whose block words do not end on 64 bytes
        sh = SQ.QsaShape(rows=rows, allocated=t_odd, qh=qh, skt=skt)
        s_row = (t_odd // 4 * 4 + 63) // 64 * 64
        assert s_row % 64 == 0 and (s_row + cap * 4) % 64 == 0                   # both index rows: DRAM read destinations
        assert s_row + 2 * cap * 4 + 32 * 4 + 2 * chunk * 4 <= sh.cb_pages()[SQ.CB["scratch"]][0]
    cb_sizes = {fmt.buffer_index: cb.total_size for cb in program.cbs for fmt in cb.format_descriptors}
    assert sum(cb_sizes.values()) == shape.l1_bytes() <= L1_FREE_KCB40


def test_the_drop_in_refuses_what_the_kernels_cannot_read(qsa):
    t, mesh, SQ = qsa
    rows, T = 2048, 131072
    attention = types.SimpleNamespace(mesh_device=mesh)

    def call(q=None, idx=None, cache=None):
        q = q or dram(FakeTensor([1, 6, rows, 256], "bfloat16", "TILE_LAYOUT"))
        idx = idx or dram(FakeTensor([1, 1, rows, 2080], "uint32", "ROW_MAJOR_LAYOUT"))
        cache = cache or dram(FakeTensor([1, 1, T, 512], "bfloat16", "ROW_MAJOR_LAYOUT"))
        return SQ.attention_rows(attention, q, idx, types.SimpleNamespace(packed_kv_cache=cache), types.SimpleNamespace(rows=rows))
    q = dram(FakeTensor([1, 6, rows, 256], "bfloat16", "TILE_LAYOUT"))
    out = call(q=q)
    assert out.shape == [1, 6, rows, 256] and ("free", q) in t.calls
    assert SQ.STATS == {"calls": 1, "forms": [rows], "l1_queries": 0, "blocks": 0, "split": 0}
    (program,) = t.calls[-2][1].values()
    reader = next(k for k in program.kernels if "reader" in k.kernel_source)
    assert dict(reader.named_compile_time_args)["q_dram"] == 1 and dict(reader.named_compile_time_args)["idx_dram"] == 1
    # serving hands the query over in L1 (rp3x-smoke, 2026-12-04): read in place, q_dram 0 (its own program), then freed; no copy
    t.to_memory_config = lambda *a: pytest.fail("no copy: the reader takes L1 in place")
    ql1 = FakeTensor([1, 6, rows, 256], "bfloat16", "TILE_LAYOUT")
    ql1.memory_config = lambda: types.SimpleNamespace(buffer_type="L1", memory_layout="INTERLEAVED")
    il1 = FakeTensor([1, 1, rows, 2080], "uint32", "ROW_MAJOR_LAYOUT")
    il1.memory_config = lambda: types.SimpleNamespace(buffer_type="L1", memory_layout="INTERLEAVED")
    call(q=ql1, idx=il1)
    (io, pd), free = t.calls[-2], t.calls[-1]
    reader = next(k for k in pd[next(iter(pd))].kernels if "reader" in k.kernel_source)
    assert io[0] is ql1 and io[1] is il1 and free == ("free", ql1) and SQ.STATS["l1_queries"] == 1
    assert dict(reader.named_compile_time_args)["q_dram"] == 0 and dict(reader.named_compile_time_args)["idx_dram"] == 0
    sharded = FakeTensor([1, 6, rows, 256], "bfloat16", "TILE_LAYOUT")
    sharded.memory_config = lambda: types.SimpleNamespace(buffer_type="L1", memory_layout="HEIGHT_SHARDED")
    with pytest.raises(RuntimeError, match="query"):
        call(q=sharded)
    with pytest.raises(RuntimeError, match="sparse_indices"):
        call(idx=dram(FakeTensor([1, 1, rows, 2048], "uint32", "ROW_MAJOR_LAYOUT")))
    with pytest.raises(RuntimeError, match="query"):
        call(q=dram(FakeTensor([1, 6, rows, 256], "bfloat8_b", "TILE_LAYOUT")))
    l1 = FakeTensor([1, 1, T, 512], "bfloat16", "ROW_MAJOR_LAYOUT")
    l1.memory_config = lambda: types.SimpleNamespace(buffer_type="L1", memory_layout="INTERLEAVED")
    with pytest.raises(RuntimeError, match="packed_kv_cache"):
        call(cache=l1)
    t.graph.is_graph_capture_active = lambda: True
    with pytest.raises(RuntimeError, match="graph capture"):
        call()


def test_the_kernels_keep_the_noc_rules():
    """docs/tt/prefill-rp1-slab-moe.md §17: the reader reads only (the gather over both NOCs on transaction ids, each waited per id on
    both NOCs, the ids back to 0 before plain reads), the writer writes only, the compute issues no NOC traffic."""
    reader = re.sub(r"//[^\n]*", "", (KDIR / "qsa_reader.cpp").read_text())
    writer = re.sub(r"//[^\n]*", "", (KDIR / "qsa_writer.cpp").read_text())
    compute = re.sub(r"//[^\n]*", "", (KDIR / "qsa_compute.cpp").read_text())
    gather = re.sub(r"//[^\n]*", "", (KDIR / "qsa_read.hpp").read_text())
    assert "noc_async_write" not in reader + gather and "noc_semaphore" not in reader + gather
    assert "noc_async_read_barrier_with_trid(kTrid0 + g, noc_index);" in gather
    assert "noc_async_read_barrier_with_trid(kTrid0 + g, other());" in gather
    assert "G::begin();" in reader and "G::issued();" in reader and "G::wait(grp);" in reader and "reset_noc_trid_barrier_counter" in gather
    # the plain barrier only ever on the reader's own NOC (its default argument)
    assert all(m == "()" for m in re.findall(r"noc_async_read_barrier(\([^)]*\))", reader))
    assert "noc_async_read" not in writer and "Writes<false>" in writer and "Wr::end();" in writer
    assert "noc_async" not in compute and "noc_semaphore" not in compute


def test_the_synthetic_mode_checks_every_shape_on_both_cases(qsa, monkeypatch):
    """slab_check qsa-synthetic's flow on a fake mesh whose 'kernel' is the oracle on the real rows and zeros on the padding: the cases'
    inputs are sharded as the kernel reads them, every shape runs and is compared per chip, a shape that cannot be built is reported, the
    guard is restored and the mesh closed."""
    t, mesh, SQ = qsa
    sys.path.insert(0, str(TT / "tools"))
    import prefill_probe
    import slab_check as S
    from slab import qsa_stats as Q
    t.ReplicateTensorToMesh = lambda m: ("replicate",)
    t.L1_MEMORY_CONFIG = "L1_MEMORY_CONFIG"
    copied = []

    def to_memory_config(x, mc):                               # as the device: a program not compiled yet fails while misses are forbidden
        if allowed and allowed[-1] is False and not copied:
            raise RuntimeError("CopyDeviceOperation: program cache miss occurred, but cache misses are forbidden")
        copied.append(mc)
        return FakeTensor(list(x.shape), x.dtype, x.layout, x.data)
    t.to_memory_config = to_memory_config
    t.ShardTensorToMesh = lambda m, dim: ("shard", dim)
    t.from_torch = lambda host, dtype=None, layout=None, device=None, memory_config=None, mesh_mapper=None: dram(
        FakeTensor(list(host.shape) if mesh_mapper[0] == "replicate" else
                   [*host.shape[:mesh_mapper[1]], host.shape[mesh_mapper[1]] // 4, *host.shape[mesh_mapper[1] + 1:]], dtype, layout, host))
    t.synchronize_device = lambda m: None
    t.get_device_tensors = lambda x: x.data
    t.to_torch = lambda d: d[None]
    allowed = []
    mesh.set_program_cache_misses_allowed = allowed.append
    closed = []
    monkeypatch.setattr(prefill_probe, "open_mesh", lambda ens, log: (t, mesh))
    monkeypatch.setattr(prefill_probe, "close_mesh", lambda ttnn, m: closed.append(m) or [])
    def fake_time_trace(ttnn, m, call, reps, keep, log, what, guard):   # misses forbidden as the real one forbids them (MissGuard.timed)
        with guard.timed():
            keep.append(call())
        return 0.5
    monkeypatch.setattr(S, "time_trace", fake_time_trace)
    ran = []

    def fake_run(self, query, indices, cache, pos=None):
        if self.shape.skt == 99:
            raise RuntimeError("circular buffers do not fit")
        ran.append(self.shape.key)
        q, idx, c = query.data, indices.data.reshape(indices.data.shape[2], -1), cache.data
        real = int(((idx != Q.MASKED) & (idx < c.shape[2])).any(1).sum())       # (the stray id past the cache: not a real row)
        outs = []
        for d in range(4):
            o = torch.zeros(SQ.HEADS, self.shape.rows, SQ.HEAD_DIM)
            o[:, :real] = Q.oracle(q[0, d * 6:(d + 1) * 6].float(), idx, c[d, 0].float(), real).float()
            if self.shape.fidelity != "HiFi4":                    # a lower fidelity far off: reported, not the gate
                o = -o
            if c[d, 0, :, SQ.HEAD_DIM:].float().mean(0).norm() > 5:  # the case `common` (K shares a direction): 20% off, not the gate
                o = o * 1.2
            outs.append(o)
        return FakeTensor([1, 6, self.shape.rows, 256], "bfloat16", "TILE_LAYOUT", outs)
    monkeypatch.setattr(SQ.SlabQsa, "run", fake_run)
    monkeypatch.setattr(S, "QSA_PAD_ROWS", 40)
    ns = types.SimpleNamespace(rows=64, qsa_qh=6, qsa_skt=4, qsa_also="3:4,6:4:HiFi2", qsa_far=200, seed=3, reps=2, qsa_probes="8,4",
                               qsa_common=0.0, qsa_l1_query=True)
    rep = S.run_qsa_synthetic(ns, None, lambda m: None)
    assert set(rep["cases"]) == {"p0", "far"} and closed == [mesh] and allowed[-1] is True
    assert rep["cases"]["far"]["real_rows"] == 24 and rep["cases"]["p0"]["contract"]["pass"] and rep["verdict_contract"]["pass"]
    for case in rep["cases"].values():
        assert set(case["shapes"]) == {"6:4", "3:4", "6:4:HiFi2"}, case["shapes"]
        assert not any("error" in r for r in case["shapes"].values()), case["shapes"]
        assert all(len(r["vs_oracle"]) == 4 and r["repeat_equal"] and r["finite"] for r in case["shapes"].values())
    assert rep["verdict_kernels"]["pass"] and rep["verdict_repeat"]["pass"]
    assert not rep["verdict_kernels_lowfi"]["pass"]                 # HiFi2 wrong here: its own verdict fails, the gate does not
    for case in rep["cases"].values():                              # the probes: timed only, never in a verdict
        assert set(case["probes"]) == {"6:4:p8", "6:4:p4"} and all(r["ms"] == 0.5 for r in case["probes"].values())
        assert not any(k.endswith(("p8", "p4")) for k in case["shapes"])
    assert rep["verdict_kernels"]["rel_max"] == 0.05 and rep["verdict_kernels"]["pcc_min"] == 0.999
    l1 = rep["verdict_l1_query"]                                   # (the fake kernel ignores placement; the fake copy's time 0.5)
    assert l1["pass"] and l1["copy_to_dram_ms"] == 0.5 and l1["l1_query_ms"] == 0.5 and l1["dram_query_ms"] == 0.5
    assert sorted(set(ran)) == ["3:4", "6:4", "6:4:HiFi2", "6:4:p4", "6:4:p8"]
    ns.qsa_common = 20.0
    rep = S.run_qsa_synthetic(ns, None, lambda m: None)
    assert set(rep["cases"]) == {"p0", "far", "common"} and rep["cases"]["common"]["common"] == 20.0 and rep["verdict_kernels"]["pass"]
    vc = rep["verdict_common"]
    assert vc["common"] == 20.0 and set(vc["shapes"]) == {"6:4", "3:4", "6:4:HiFi2"} and vc["shapes"]["6:4"]["vs_oracle"][1] > 0.1
    assert len(vc["bf16_model_vs_oracle"]) == 2 and len(vc["shapes"]["6:4"]["vs_bf16_model"]) == 2
    assert all(len(c["bf16_model_vs_oracle"]) == 4 for c in rep["cases"].values())
    ns.qsa_common = 0.0
    ns.qsa_also = "3:99"
    rep = S.run_qsa_synthetic(ns, None, lambda m: None)
    assert "error" in rep["cases"]["p0"]["shapes"]["3:99"] and not rep["verdict_kernels"]["pass"]
    real_run = fake_run

    def noisy_run(self, query, indices, cache, pos=None):      # a lower fidelity that does not repeat: the repeat gate fails
        out = real_run(self, query, indices, cache)
        if self.shape.fidelity != "HiFi4":
            out.data = [x + torch.rand(x.shape) for x in out.data]
        return out
    monkeypatch.setattr(SQ.SlabQsa, "run", noisy_run)
    ns.qsa_also = "6:4:HiFi2"
    rep = S.run_qsa_synthetic(ns, None, lambda m: None)
    assert rep["verdict_kernels"]["pass"] and not rep["verdict_repeat"]["pass"]


def test_the_probe_bits_reach_the_kernels_and_name_the_shape(qsa):
    t, mesh, SQ = qsa
    rows, T = 2048, 131072
    prog = SQ.SlabQsa(mesh, SQ.QsaShape(rows=rows, allocated=T, probe=SQ.PROBE_NO_GATHER | SQ.PROBE_NO_MASKS))
    q = dram(FakeTensor([1, 6, rows, 256], "bfloat16", "TILE_LAYOUT"))
    idx = dram(FakeTensor([1, 1, rows, 2080], "uint32", "ROW_MAJOR_LAYOUT"))
    cache = dram(FakeTensor([1, 1, T, 512], "bfloat16", "ROW_MAJOR_LAYOUT"))
    prog.run(q, idx, cache)
    (program,) = t.calls[-1][1].values()
    by_role = {Path(k.kernel_source).stem.split("_")[1]: dict(k.named_compile_time_args) for k in program.kernels}
    assert by_role["reader"]["probe"] == 3 and by_role["compute"]["probe"] == 3 and prog.shape.key == "6:4:p3"
    assert SQ.QsaShape(rows=rows, allocated=T).key == "6:4"                       # the drop-in's shape: no probe
    with pytest.raises(ValueError, match="probe"):
        SQ.SlabQsa(mesh, SQ.QsaShape(rows=rows, allocated=T, probe=256))
    with pytest.raises(ValueError, match="kvd"):
        SQ.SlabQsa(mesh, SQ.QsaShape(rows=rows, allocated=T, kvd=4))
    d3 = SQ.QsaShape(rows=rows, allocated=T, kvd=3)
    assert d3.key == "6:4:d3" and d3.cb_pages()[SQ.CB["kv_rm"]][1] == 3 * 4 * 32 and d3.cb_pages()[SQ.CB["cols"]][1] == 3
    sys.path.insert(0, str(TT / "tools"))
    import slab_check as S
    assert S.qsa_probes("8,4,3") == [8, 4, 3] and S.qsa_probes("") == []
    for bad in ("0", "256", "-1"):
        with pytest.raises(ValueError):
            S.qsa_probes(bad)


def test_the_shape_list_parses_fidelity_and_refuses_the_rest():
    sys.path.insert(0, str(TT / "tools"))
    import slab_check as S
    assert S.qsa_shapes("3:4,6:2:HiFi2,6:4:LoFi,6:4:d3,3:2:HiFi2:d3") == [(3, 4, "HiFi4", 2), (6, 2, "HiFi2", 2), (6, 4, "LoFi", 2),
                                                                         (6, 4, "HiFi4", 3), (3, 2, "HiFi2", 3)]
    assert S.qsa_shapes("") == []
    for bad in ("4:4", "6", "6:4:HiFi9", "6:0", "6:4:HiFi2:x", "6:4:d4", "6:4:d"):
        with pytest.raises(ValueError):
            S.qsa_shapes(bad)


# ---- the blocks select (docs/tt/prefill-rp3-qsa.md §8) ----------------------------------------------------------------------------------
def blocks_inputs(rows, extra=0):
    ids = dram(FakeTensor([1, 1, rows + extra, SQ_TOPK], "uint32", "ROW_MAJOR_LAYOUT"))
    pos = dram(FakeTensor([1, 1, 1, 1], "uint32", "ROW_MAJOR_LAYOUT"))
    return ids, pos


SQ_TOPK = 512


def test_the_blocks_select_reads_the_ids_and_the_position(qsa):
    t, mesh, SQ = qsa
    rows, T = 2048, 131072
    assert SQ.TOPK == SQ_TOPK and SQ.SELECTS == ("rows", "blocks")
    shape = SQ.QsaShape(rows=rows, allocated=T, select="blocks")
    assert shape.key == "6:4:blocks" and shape.row_ids == 512
    prog = SQ.SlabQsa(mesh, shape)
    q = dram(FakeTensor([1, 6, rows, 256], "bfloat16", "TILE_LAYOUT"))
    cache = dram(FakeTensor([1, 1, T, 512], "bfloat16", "ROW_MAJOR_LAYOUT"))
    ids, pos = blocks_inputs(rows)
    out = prog.run(q, ids, cache, pos)
    io, pd = t.calls[-1]
    assert io == [q, ids, cache, out, pos]
    (program,) = pd.values()
    reader = next(k for k in program.kernels if "reader" in k.kernel_source)
    named = dict(reader.named_compile_time_args)
    assert named["idx_blocks"] == 1 and named["idx_cap"] == 2080 and named["idx_dram"] == 1
    assert reader.common_runtime_args == [q.addr, ids.addr, cache.addr, pos.addr]
    assert named_of(KDIR / "qsa_reader.cpp") <= set(named)
    # the reader's scratch layout for blocks (qsa_reader.cpp S_*: two 2 KB id rows, the position's 64 bytes) fits its CB
    blocks, chunk = T // 4, 4 * 32
    s_end = (blocks * 4 + 63) // 64 * 64 + 2 * 512 * 4 + 64 + 32 * 4 + 2 * chunk * 4
    page, pages = shape.cb_pages()[SQ.CB["scratch"]]
    assert s_end <= page * pages and shape.l1_bytes() < SQ.QsaShape(rows=rows, allocated=T).l1_bytes()
    # the rows select: no position, idx_blocks 0; either without its own input is refused
    rows_prog = SQ.SlabQsa(mesh, SQ.QsaShape(rows=rows, allocated=T))
    idx = dram(FakeTensor([1, 1, rows, 2080], "uint32", "ROW_MAJOR_LAYOUT"))
    rows_prog.run(q, idx, cache)
    (program,) = t.calls[-1][1].values()
    reader = next(k for k in program.kernels if "reader" in k.kernel_source)
    assert dict(reader.named_compile_time_args)["idx_blocks"] == 0 and len(reader.common_runtime_args) == 3
    with pytest.raises(ValueError, match="position"):
        rows_prog.run(q, idx, cache, pos)
    with pytest.raises(ValueError, match="position"):
        prog.run(q, ids, cache)
    with pytest.raises(ValueError, match="select"):
        SQ.SlabQsa(mesh, SQ.QsaShape(rows=rows, allocated=T, select="ids"))


def compact(rows, extra=0, start=None):
    """The demo's SlabSparseBlocks as the drop-in sees it (tt/patches/p1-slab-indexer 0002)."""
    ids, pos = blocks_inputs(rows, extra)
    return types.SimpleNamespace(ids=ids, kv_block_start=start or pos, rows=rows)


def test_the_drop_in_reads_a_compact_selection_and_leaves_its_ids_to_the_demo(qsa):
    t, mesh, SQ = qsa
    rows, T = 1024, 131072
    attention = types.SimpleNamespace(mesh_device=mesh)
    cache = dram(FakeTensor([1, 1, T, 512], "bfloat16", "ROW_MAJOR_LAYOUT"))
    state, constants = types.SimpleNamespace(packed_kv_cache=cache), types.SimpleNamespace(rows=rows)
    sel = compact(rows, extra=1024)                              # the gathered [2048, 512] of a 1024-row slab: rows [0, 1024) read
    q = dram(FakeTensor([1, 6, rows, 256], "bfloat16", "TILE_LAYOUT"))
    out = SQ.attention_rows(attention, q, sel, state, constants)
    (io, pd), free_q = t.calls[-2:]
    assert io == [q, sel.ids, cache, out, sel.kv_block_start] and free_q == ("free", q)
    assert ("free", sel.ids) not in t.calls and ("free", sel.kv_block_start) not in t.calls      # the demo releases the ids
    reader = next(k for k in pd[next(iter(pd))].kernels if "reader" in k.kernel_source)
    assert dict(reader.named_compile_time_args)["idx_blocks"] == 1
    assert reader.common_runtime_args == [q.addr, sel.ids.addr, cache.addr, sel.kv_block_start.addr]
    assert SQ.STATS["blocks"] == 1 and SQ.STATS["calls"] == 1 and SQ.STATS["forms"] == [rows]
    # token ids next: their own program (the select is in the key)
    q2 = dram(FakeTensor([1, 6, rows, 256], "bfloat16", "TILE_LAYOUT"))
    idx = dram(FakeTensor([1, 1, rows, 2080], "uint32", "ROW_MAJOR_LAYOUT"))
    SQ.attention_rows(attention, q2, idx, state, constants)
    io, pd = t.calls[-2]
    assert io[1] is idx and len(io) == 4 and SQ.STATS["blocks"] == 1 and len(SQ._PROGRAMS) == 2


def test_the_drop_in_refuses_a_compact_selection_it_cannot_read(qsa):
    t, mesh, SQ = qsa
    rows, T = 2048, 131072
    attention = types.SimpleNamespace(mesh_device=mesh)
    cache = dram(FakeTensor([1, 1, T, 512], "bfloat16", "ROW_MAJOR_LAYOUT"))
    state, constants = types.SimpleNamespace(packed_kv_cache=cache), types.SimpleNamespace(rows=rows)

    def call(sel):
        q = dram(FakeTensor([1, 6, rows, 256], "bfloat16", "TILE_LAYOUT"))
        return SQ.attention_rows(attention, q, sel, state, constants)
    with pytest.raises(RuntimeError, match="compact selection of 1024 rows"):
        call(compact(1024, extra=1024))
    l1_pos = FakeTensor([1, 1, 1, 1], "uint32", "ROW_MAJOR_LAYOUT")
    l1_pos.memory_config = lambda: types.SimpleNamespace(buffer_type="L1", memory_layout="INTERLEAVED")
    for sel, what in (
            (types.SimpleNamespace(ids=dram(FakeTensor([1, 1, rows - 32, 512], "uint32", "ROW_MAJOR_LAYOUT")),
                                   kv_block_start=blocks_inputs(rows)[1], rows=rows), "block ids"),
            (types.SimpleNamespace(ids=dram(FakeTensor([1, 1, rows, 2080], "uint32", "ROW_MAJOR_LAYOUT")),
                                   kv_block_start=blocks_inputs(rows)[1], rows=rows), "block ids"),
            (types.SimpleNamespace(ids=dram(FakeTensor([1, 1, rows, 512], "uint32", "TILE_LAYOUT")),
                                   kv_block_start=blocks_inputs(rows)[1], rows=rows), "block ids"),
            (compact(rows, start=dram(FakeTensor([1, 1, 1, 32], "uint32", "ROW_MAJOR_LAYOUT"))), "position"),
            (compact(rows, start=l1_pos), "position")):                  # the reader reads the position from DRAM
        with pytest.raises(RuntimeError, match=what):
            call(sel)
    assert not any(isinstance(c, tuple) and len(c) == 2 and isinstance(c[0], list) for c in t.calls)   # no program ran


def test_serves_blocks_needs_the_compact_form_and_this_modules_attention_rows(qsa):
    _, _, SQ = qsa
    form = object
    assert SQ.serves_blocks(types.SimpleNamespace(SlabSparseBlocks=form, slab_qsa_hook=lambda: SQ.attention_rows))
    assert not SQ.serves_blocks(types.SimpleNamespace(slab_qsa_hook=lambda: SQ.attention_rows))      # a tree without 0002
    assert not SQ.serves_blocks(types.SimpleNamespace(SlabSparseBlocks=form, slab_qsa_hook=lambda: None))
    assert not SQ.serves_blocks(types.SimpleNamespace(SlabSparseBlocks=form, slab_qsa_hook=lambda: (lambda *a: None)))
    assert not SQ.serves_blocks(types.SimpleNamespace(SlabSparseBlocks=form))                         # no QSA hook at all
    assert SQ.compact_of(types.SimpleNamespace(ids=1, kv_block_start=2, rows=512)) == (1, 2, 512)
    assert SQ.compact_of(dram(FakeTensor([1, 1, 512, 2080], "uint32", "ROW_MAJOR_LAYOUT"))) is None


# ---- the split (qsa.slab option 2, tt/slab/qsa_split.py, docs/tt/prefill-rp3-qsa.md §9) -----------------------------------------------
@pytest.mark.parametrize("rows, select", [(2048, "rows"), (1024, "blocks"), (512, "rows")])
def test_the_split_programs_give_every_kernel_what_it_reads(qsa, rows, select):
    t, mesh, SQ = qsa
    from slab import qsa_split as SS
    T = 131072
    shape = SS.SplitShape(rows=rows, allocated=T, cores=110, select=select)
    prog = SS.SlabQsaSplit(mesh, shape)
    q = dram(FakeTensor([1, 6, rows, 256], "bfloat16", "TILE_LAYOUT"))
    cache = dram(FakeTensor([1, 1, T, 512], "bfloat16", "ROW_MAJOR_LAYOUT"))
    if select == "blocks":
        idx, pos = blocks_inputs(rows)
    else:
        idx, pos = dram(FakeTensor([1, 1, rows, 2080], "uint32", "ROW_MAJOR_LAYOUT")), None
    t.calls.clear()
    out = prog.run(q, idx, cache, pos)
    ops = [c for c in t.calls if isinstance(c[0], list)]
    frees = [c[1] for c in t.calls if c[0] == "free"]
    assert len(ops) == 3 and len(frees) == 4 and out.shape == [1, 6, rows, 256]
    (mark_io, mark_pd), (attend_io, attend_pd), (merge_io, merge_pd) = ops
    lst, counts = mark_io[-1], mark_io[-2]
    assert lst.shape == [1, 1, shape.tiles * shape.cmax, 256] and counts.shape == [1, 1, shape.tiles, 16]
    part_o, part_ml = attend_io[4], attend_io[5]
    assert part_o.shape == [1, 1, shape.slots * 6 * 32, 256] and part_ml.shape == [1, 1, shape.slots * 12 * 32, 32]
    assert attend_io[-1] is out and merge_io[-1] is out and {id(x) for x in frees} == {id(lst), id(counts), id(part_o), id(part_ml)}
    progs = {name: next(iter(pd.values())) for name, pd in (("mark", mark_pd), ("attend", attend_pd), ("merge", merge_pd))}
    for name, program in progs.items():
        for k in program.kernels:
            src = Path(k.kernel_source)
            assert named_of(src) <= {n for n, _ in k.named_compile_time_args}, (name, src.name)
        cbs = {fmt.buffer_index: cb.total_size for cb in program.cbs for fmt in cb.format_descriptors}
        assert sum(cbs.values()) == shape.l1_bytes()[name] <= L1_FREE_KCB40, name
    mark = progs["mark"].kernels[0]
    assert dict(mark.named_compile_time_args)["idx_blocks"] == int(select == "blocks")
    assert mark.common_runtime_args == [idx.addr, lst.addr, counts.addr, *([pos.addr] if pos is not None else [])]
    reader, writer, compute = progs["attend"].kernels
    assert Path(reader.kernel_source).name == "qsa_split_reader.cpp" and Path(compute.kernel_source).name == "qsa_compute.cpp"
    assert dict(compute.named_compile_time_args)["split"] == 1 and dict(reader.named_compile_time_args)["cores"] == 110
    assert reader.common_runtime_args == [q.addr, lst.addr, counts.addr, cache.addr]
    assert writer.common_runtime_args == [out.addr, part_o.addr, part_ml.addr]
    seen = sorted(args[0] for col in reader.runtime_args.values() for args in col.values())
    assert seen == list(range(110))                                                  # every attend core its own index
    tiles = sorted(args[1] for col in mark.runtime_args.values() for args in col.values())
    assert tiles == list(range(shape.tiles))
    mreader = progs["merge"].kernels[0]
    assert sorted(args[0] for col in mreader.runtime_args.values() for args in col.values()) == list(range(shape.tiles))
    assert mreader.common_runtime_args == [counts.addr, part_o.addr, part_ml.addr]
    # the scratch layouts as the kernels lay them out (their S_END), and the merge's in-place max CB exactly QH tiles
    blocks_words = (T // 4 * 4 + 63) // 64 * 64
    ids = 512 if select == "blocks" else 2080
    assert shape.mark_scratch() == blocks_words + 2 * ids * 4 + (64 if select == "blocks" else 0) + 128 + 2 * 1024 + 64
    assert shape.merge_cb_pages()[SQ.CB["m_acc"]] == (2048, 6)


def test_the_drop_in_takes_the_split_when_its_switch_is_on(qsa, monkeypatch):
    t, mesh, SQ = qsa
    from slab import qsa_split as SS
    rows, T = 2048, 131072
    attention = types.SimpleNamespace(mesh_device=mesh)
    cache = dram(FakeTensor([1, 1, T, 512], "bfloat16", "ROW_MAJOR_LAYOUT"))
    state, constants = types.SimpleNamespace(packed_kv_cache=cache), types.SimpleNamespace(rows=rows)
    monkeypatch.setenv(SS.SPLIT_ENV, "1")
    q = dram(FakeTensor([1, 6, rows, 256], "bfloat16", "TILE_LAYOUT"))
    SQ.attention_rows(attention, q, dram(FakeTensor([1, 1, rows, 2080], "uint32", "ROW_MAJOR_LAYOUT")), state, constants)
    assert SQ.STATS["split"] == 1 and isinstance(next(iter(SQ._PROGRAMS.values())), SS.SlabQsaSplit)
    assert sum(isinstance(c[0], list) for c in t.calls) == 3
    monkeypatch.setenv(SS.SPLIT_ENV, "0")                                        # off again: the one program (its own cache entry)
    q = dram(FakeTensor([1, 6, rows, 256], "bfloat16", "TILE_LAYOUT"))
    SQ.attention_rows(attention, q, dram(FakeTensor([1, 1, rows, 2080], "uint32", "ROW_MAJOR_LAYOUT")), state, constants)
    assert SQ.STATS["split"] == 1 and len(SQ._PROGRAMS) == 2
    with pytest.raises(ValueError, match="cores"):
        SS.SlabQsaSplit(mesh, SS.SplitShape(rows=rows, allocated=T, cores=111))
