"""tt/slab/moe_cs.py (docs/tt/prefill-rp1-slab-moe.md §20): the column-split layout's map, the host image, the work lists of A', B'
and C, and the CPU mirror against the oracle. Device-free."""
import os
import re
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slab import moe_cs as CS  # noqa: E402
from slab import moe_work as W  # noqa: E402

CORES = 110
IDS = (3, 77, 128, 200, 255, 256, 300, 383, 384, 400, 450, 511)        # spread over all four of today's owners


def test_the_kernels_read_decode2s_map():
    """Cross-check of tt/slab/bf4_layout.py's cs_* (decode2's map) against what the kernels read, and against plan §3 as this probe
    pinned it: A' holds an expert's 8 W01 pieces in L1 at b * 100 tiles and reads gate / up tile (k, c) at 10 k + 2 j + up (c = 5 chip +
    j); B' reads down tile (n, h) of role r at 10 j + t (n = 5 chip + j, h = 10 r + t); the readers' DRAM offsets are e * 57,600 + t *
    576 (W01) and e * 28,800 + t * 576 (W2), every expert's piece contiguous in bank ring_order[b]."""
    from slab import bf4_layout as L
    for c in range(20):
        chip, j = divmod(c, 5)
        for k in range(80):
            b, i = divmod(k, 10)
            for up in (0, 1):
                got = L.cs_w01_slot(c, k, up)
                assert got == (chip, b, 10 * i + 2 * j + up)                      # plan §3: row i, [G c0, U c0, ..., G c4, U c4]
                assert 100 * got[1] + got[2] == 10 * k + 2 * j + up              # moe_cs_a_compute.cpp: in1 index 10 k + off
    for n in range(20):
        chip, j = divmod(n, 5)
        for h in range(80):
            b, t = divmod(h, 10)
            got = L.cs_w2_slot(n, h)
            assert got == (chip, b, 100 + 10 * j + t)                             # plan §3: row j, outputs 10 b .. 10 b + 9
            assert got[2] - 100 == 10 * j + t                                    # moe_cs_b_compute.cpp: in1 index 10 j + 5 half + t'
    for e in (0, 1, 77, 511):
        for t in (0, 37, 99):
            assert L.cs_w01_byte(e, t) == e * CS.W01_PIECE_BYTES + t * 576     # moe_cs_a_reader.cpp: w01 + e * kCsW01PieceBytes
        for t in (100, 123, 149):
            assert L.cs_w2_byte(e, t) == e * CS.W2_PIECE_BYTES + (t - 100) * 576   # moe_cs_b_reader.cpp: w2 + e * kCsW2PieceBytes
    assert (CS.W01_PIECE_BYTES, CS.W2_PIECE_BYTES, CS.W01_PIECE_TILES, CS.W2_PIECE_TILES) == (57_600, 28_800, 100, 50)
    assert CS.EXPERTS * CS.W01_PIECE_BYTES == 128 * L.W01_BANK_BYTES and CS.EXPERTS * CS.W2_PIECE_BYTES == 128 * L.W2_BANK_BYTES


def case(seed=0, rows=128, hot=40):
    """`rows` tokens over the experts IDS (each token 10 distinct ones; IDS[1] takes the first `hot` rows too), random small experts."""
    g = torch.Generator().manual_seed(seed)
    ind = torch.zeros(rows, 10, dtype=torch.long)
    for t in range(rows):
        order = torch.randperm(len(IDS), generator=g).tolist()
        picks = [IDS[1]] if t < hot else []
        picks += [IDS[i] for i in order if IDS[i] not in picks][: 10 - len(picks)]
        ind[t] = torch.tensor(picks)
    sc = torch.rand(rows, 10, generator=g) + 0.05
    sc = (sc / sc.sum(-1, keepdim=True)).bfloat16()
    x = torch.randn(rows, 2560, generator=g).bfloat16()
    experts = {e: (torch.randn(1280, 2560, generator=g) * 0.03, torch.randn(2560, 640, generator=g) * 0.05) for e in IDS}
    return x, ind, sc, experts


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def test_units_cover_once_and_the_mirror_equals_the_oracle():
    x, ind, sc, experts = case()
    plan = CS.build_cs(ind, sc, CORES)
    CS.check_cover(plan)
    assert plan.tiles <= CS.tiles_bound(128) and set(plan.first_tile) == set(IDS)
    assert all(len(r) == 10 for r in plan.tok_rows)                                     # every slot local
    assert {u.planes for units in plan.c for u in units} == {10}
    full = CS.oracle(x, ind, sc, experts)
    total = torch.zeros_like(full)
    for chip in range(CS.CHIPS):
        m = CS.mirror(plan, x, experts, chip, round_bf16=False)
        assert rel(m["partial"], CS.oracle(x, ind, sc, experts, chip)) < 1e-4
        total += m["partial"]
        mb = CS.mirror(plan, x, experts, chip)                                          # the kernels' bf16 scratch
        assert rel(mb["partial"], m["partial"]) < 1e-2
    assert rel(total, full) < 1e-4                                                      # the four K quarters sum to the output


def test_lists_and_tables_fit_the_device_images():
    x, ind, sc, experts = case(seed=3, rows=256, hot=200)
    for kw in ({}, {"x_l1": False, "wr_valid": False}, {"schedule": "snake"}, {"mt_b": 4}):
        plan = CS.build_cs(ind, sc, CORES, **kw)
        CS.check_cover(plan)
        for per_core in (plan.a, plan.b, plan.c):
            img = W.list_image(per_core, 128)
            assert int(img[:, 0].sum()) == sum(len(u) for u in per_core)
        rows = W.rows_image(plan, CS.tiles_bound(256))
        assert rows.shape == (CS.tiles_bound(256), W.ROWS_WORDS)
        tok = W.tok_image(plan)
        assert (tok.reshape(256, W.TOK_WORDS)[:, 0] == 10).all()
    # a hot expert (200 rows, 7 row tiles) is split into row blocks only while a block is over the target
    plan = CS.build_cs(ind, sc, CORES)
    hot = [u for units in plan.a for u in units if u.expert == IDS[1]]
    assert sum(u.mt for u in hot) == -(-sum(1 for t in range(256) if IDS[1] in ind[t].tolist()) // 32)


def test_the_build_is_deterministic():
    _, ind, sc, _ = case(seed=5, rows=256)
    a, b = CS.build_cs(ind, sc, CORES), CS.build_cs(ind, sc, CORES)
    for pa, pb in ((a.a, b.a), (a.b, b.b), (a.c, b.c)):
        assert [[u.words() for u in c] for c in pa] == [[u.words() for u in c] for c in pb]


@pytest.mark.slow
def test_real_routing_windows_and_the_byte_model():
    """RP0 D4's routing (the §20.3 model): layer 24 of prompt 0 fits the bounds and the lists, and its bytes are §20.3's."""
    path = Path(os.environ.get("STRATA_DATA", Path(__file__).resolve().parents[3] / "strata-data")) / "probes/p1/rp0-cpu/routing-code-review-4000.pt"
    if not path.exists():
        pytest.skip(f"no routing trace at {path}")
    d = torch.load(path, weights_only=False)
    ind, sc = d["indices"][0][24][:2048], d["scores"][0][24][:2048].float()
    plan = CS.build_cs(ind, sc, CORES)
    CS.check_cover(plan)
    assert plan.tiles == 909 and plan.tiles <= CS.tiles_bound(2048)
    for per_core in (plan.a, plan.b, plan.c):
        W.list_image(per_core, 128)
    s = CS.summary(plan, CORES)
    assert s["used"] == 431 and s["pairs"] == 20480
    assert 195 < s["A"]["mb"] < 225 and 205 < s["B"]["mb"] < 240 and abs(s["C"]["mb"] - 115.3) < 0.1
    dram = CS.summary(CS.build_cs(ind, sc, CORES, x_l1=False, wr_valid=False), CORES)
    assert dram["A"]["mb"] - s["A"]["mb"] > 100 and dram["B"]["mb"] - s["B"]["mb"] > 30


# ---- the programs against the kernels, without a device (as test_slab_moe_device_contract.py) ------------------------------------------
L1_BELOW_LOWEST_BUFFER = 1_392_512 - 152_512      # §20.2: the CB base to the lowest L1 buffer inside the serving engine at KCB 40


def built_cs(monkeypatch, **kw):
    import types
    import test_slab_moe_device_contract as C
    t, mesh = C.fake_ttnn()
    t.ShardSpec = lambda grid, shape, orient: types.SimpleNamespace(grid=grid, shape=shape, orientation=orient)
    t.ShardOrientation = types.SimpleNamespace(ROW_MAJOR="ROW_MAJOR")
    t.TensorMemoryLayout = types.SimpleNamespace(HEIGHT_SHARDED="HEIGHT_SHARDED")
    t.BufferType = types.SimpleNamespace(L1="L1")
    t.MemoryConfig = lambda layout, buffer, spec: types.SimpleNamespace(layout=layout, buffer=buffer, spec=spec)
    untilized = []
    t.untilize = lambda x, memory_config=None: untilized.append(memory_config) or C.FakeTensor(x.shape, "bfloat16", "ROW_MAJOR_LAYOUT")
    monkeypatch.setitem(sys.modules, "ttnn", t)
    from slab import moe as SM
    _, ind, sc, _ = case(seed=7, rows=256, hot=200)
    moe = SM.SlabMoeCs(mesh, 256, [4, 0, 2, 6, 7, 3, 5, 1], **kw)
    moe.plan(ind, sc)
    moe.upload()
    moe.run(C.FakeTensor([1, 1, 256, 2560], "bfloat16", "TILE_LAYOUT"), C.FakeTensor([8, 1, 128, 10, 320, 128], "bfloat4_b"),
            C.FakeTensor([8, 1, 128, 5, 320, 128], "bfloat4_b"))
    return t, moe, untilized, C


@pytest.mark.parametrize("kw", [{}, {"x_src": 0, "w_slots": 2, "wr_valid": 0}])
def test_every_cs_kernel_gets_what_it_reads(monkeypatch, kw):
    t, moe, untilized, C = built_cs(monkeypatch, **kw)
    from slab import moe as SM
    assert len(t.calls) == 3
    cbs = moe.cb_bytes()
    for (io, pd), phase in zip(t.calls, "abc"):
        (program,) = pd.values()
        cb_index = {}
        for cb in program.cbs:
            (fmt,) = cb.format_descriptors
            cb_index[fmt.buffer_index] = (fmt.data_format, fmt.page_size, cb.total_size)
            assert cb.total_size % fmt.page_size == 0
        for k in program.kernels:
            path = Path(k.kernel_source)
            assert path.exists(), path
            assert (phase == "c") == ("moe_cs_" not in path.name)
            facts = C.kernel_facts(path)
            assert facts["cbs"] <= set(cb_index), (path.name, facts["cbs"] - set(cb_index))
            assert facts["named"] <= {n for n, _ in k.named_compile_time_args}, (path.name, facts["named"])
            assert facts["common"] < len(k.common_runtime_args), path.name
            per_core = [len(v) for col in k.runtime_args.values() for v in col.values()]
            assert facts["rt"] < min(per_core), path.name
            if path.name == "moe_cs_a_reader.cpp":
                assert min(per_core) == max(per_core) == 1 + (SM.CS_X_SHARD_SLOTS if moe.x_src else 0)   # the slot, the shard cores
                if moe.x_src:                                                    # (padded: one count for every form, one program)
                    first = next(iter(next(iter(k.runtime_args.values())).values()))
                    assert all(first[1:1 + moe.rows // 32]) and not any(first[1 + moe.rows // 32:])
        total = sum(size for _, _, size in cb_index.values())
        assert total == cbs[phase]
        assert total + (cbs["x_shard"] if phase == "a" else 0) <= L1_BELOW_LOWEST_BUFFER
    a = {fmt.buffer_index: (fmt, cb.total_size) for cb in t.calls[0][1][next(iter(t.calls[0][1]))].cbs for fmt in cb.format_descriptors}
    assert a[3][0].data_format == "bfloat4_b" and a[3][1] == moe.w_slots * 800 * 576
    named_b = dict(next(k for k in t.calls[1][1][next(iter(t.calls[1][1]))].kernels if "writer" in k.kernel_source).named_compile_time_args)
    assert named_b["wr_valid"] == moe.wr_valid and named_b["rd_pkt"] == 14400
    if moe.x_src:
        (mc,) = untilized
        assert mc.buffer == "L1" and mc.spec.shape == [32, 2560] and len(mc.spec.grid) == 256 // 32
    else:
        assert untilized == ["DRAM_MEMORY_CONFIG"]


def test_the_cs_constants_equal_the_hosts():
    import test_slab_moe_device_contract as C
    src = (C.KDIR / "moe_common.hpp").read_text()

    def const(name):
        m = re.search(rf"constexpr uint32_t {name} = ([^;]+);", src)
        expr = m.group(1).split("//")[0]
        env = {k: const(k) for k in re.findall(r"\bk[A-Z]\w*", expr)}
        return eval(expr.replace("u", ""), {}, env)       # noqa: S307  (the header's own integer arithmetic)
    from slab import bf4_layout as L                                    # decode2's map: the kernels' constants are its CS_*
    assert (const("kCsCols"), const("kCsW01RowTiles")) == (L.CS_COLS, L.CS_ROW)
    assert (const("kCsW01PieceTiles"), const("kCsW2PieceTiles"), const("kCsW01Tiles")) == (L.CS_W01_TILES,
                                                                                         L.CS_PIECE_TILES - L.CS_W01_TILES, 800)
    assert (const("kCsW01PieceBytes"), const("kCsW2PieceBytes")) == (L.CS_W01_BYTES, L.CS_W2_BYTES)


def test_the_cs_kernels_keep_the_noc_rules():
    """The writers issue no NOC reads, the readers no NOC writes; no plain barrier names the other NOC (incident 2026-12-04)."""
    import test_slab_moe_device_contract as C
    for name in ("moe_cs_a_writer.cpp", "moe_cs_b_writer.cpp"):
        assert "noc_async_read" not in (C.KDIR / name).read_text()
    for name in ("moe_cs_a_reader.cpp", "moe_cs_b_reader.cpp"):
        src = (C.KDIR / name).read_text()
        assert "noc_async_write" not in src and "Wr::" not in src
    for name in ("moe_cs_a_reader.cpp", "moe_cs_b_reader.cpp", "moe_cs_a_writer.cpp", "moe_cs_b_writer.cpp"):
        src = (C.KDIR / name).read_text()
        assert not re.search(r"noc_async_(read|write)_barrier\(\s*\w", src), name


def test_the_dispatch_program_gets_what_its_kernel_reads(monkeypatch):
    """D' (kernels/moe_cs_dispatch.cpp): one program for the mesh on 3 + 8 + R / 64 cores with 4 semaphores and the scratch CB; every
    named arg and common arg the kernel reads; the roles in logical order; the marks tensor holds a page per dispatch core."""
    import test_slab_moe_device_contract as C
    t, moe, untilized, _ = built_cs(monkeypatch)
    from slab import moe as SM
    R = 256
    scores, indices = C.FakeTensor([1, 1, R, 10], "bfloat16"), C.FakeTensor([1, 1, R, 10], "uint16")
    t.calls.clear()
    moe.run(C.FakeTensor([1, 1, R, 2560], "bfloat16", "TILE_LAYOUT"), C.FakeTensor([8]), C.FakeTensor([8]), phases="DXABC",
            routing=(scores, indices))
    io, pd = t.calls[0]
    assert io[0] is indices and io[1] is scores and io[-1] is moe.tables["status"] and len(t.calls) == 4
    (program,) = pd.values()
    (k,) = program.kernels
    workers = R // 64
    facts = C.kernel_facts(SM.KDIR / "moe_cs_dispatch.cpp")
    assert facts["named"] <= {n for n, _ in k.named_compile_time_args}
    named = dict(k.named_compile_time_args)
    assert (named["tokens"], named["x_src"], named["wr_valid"], named["split_den"], named["mt_b"]) == (64, 1, 1, 2, 16)
    assert len(k.common_runtime_args) == 13 + 2 * (11 + workers) and k.common_runtime_args[:2] == [R, workers]
    assert k.common_runtime_args[3] == indices.addr and k.common_runtime_args[4] == scores.addr
    assert k.common_runtime_args[12] == moe.tables["marks"].addr and k.common_runtime_args[11] == len(moe.cores)
    roles = [v for col in k.runtime_args.values() for v in col.values()]
    assert sorted(map(tuple, roles)) == sorted([(0, 0), (2, 0), (3, 0)] + [(4, p) for p in range(8)] + [(1, w) for w in range(workers)])
    assert [s.kwargs["id"] for s in program.semaphores] == [0, 1, 2, 3]
    assert moe.tables["marks"].shape[0] == 4 * moe.mark_pages() and moe.mark_pages() == 3 + 8 + 64
    src = (SM.KDIR / "moe_cs_dispatch.cpp").read_text()
    assert "sem_slices = 0, sem_tiles = 1, sem_bases = 2, sem_totals = 3" in src and "kMaxWorkers = 64" in src
