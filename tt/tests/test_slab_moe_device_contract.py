"""tt/slab/moe.py against tt/slab/kernels/*.cpp without a device (P1 RP1): a fake ttnn records the three programs SlabMoe builds, and every
kernel's circular buffers, named compile-time args, runtime and common runtime args are provided by its program; the kernels' shared
constants equal the host's (moe_work, bf4_layout); the circular buffers fit the L1 left at KCB 40 beside the resident."""
import re
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
from slab import bf4_layout as L  # noqa: E402
from slab import moe_work as W  # noqa: E402

KDIR = TT / "slab" / "kernels"
L1_FREE_KCB40 = 1_326_336          # docs/tt/prefill-rp1-slab-moe.md §5: worker L1 at KCB 40, less l1_small and R7's persistent L1


class _Obj:
    def __init__(self, *a, **k):
        self.args, self.kwargs = a, k
        self.__dict__.update(k)


class FakeTensor:
    _next = [1 << 20]

    def __init__(self, shape=None, dtype=None, layout=None, data=None):
        self.shape, self.dtype, self.layout, self.data = shape, dtype, layout, data
        self.addr = FakeTensor._next[0]
        FakeTensor._next[0] += 1 << 20

    def buffer_address(self):
        return self.addr


class RuntimeArgs(dict):
    def __missing__(self, x):
        self[x] = {}
        return self[x]


class MeshProgramDescriptor(dict):
    pass


def fake_ttnn(grid=(11, 10), chips=4):
    t = types.ModuleType("ttnn")
    t.calls = []
    for name in ("bfloat16", "bfloat4_b", "uint32", "TILE_LAYOUT", "ROW_MAJOR_LAYOUT", "DRAM_MEMORY_CONFIG"):
        setattr(t, name, name)
    t.CoreCoord = lambda x, y: types.SimpleNamespace(x=x, y=y)
    t.CoreRange = lambda a, b: (a.x, a.y, b.x, b.y)
    t.CoreRangeSet = lambda ranges: list(ranges)
    t.CBFormatDescriptor = _Obj
    t.CBDescriptor = _Obj
    t.KernelDescriptor = _Obj
    t.KernelDescriptor.SourceType = types.SimpleNamespace(FILE_PATH="FILE_PATH")
    t.DataMovementConfigDescriptor = _Obj
    t.DataMovementProcessor = types.SimpleNamespace(RISCV_0="RISCV_0", RISCV_1="RISCV_1")
    t.NOC = types.SimpleNamespace(RISCV_0_default="NOC0", RISCV_1_default="NOC1")
    t.ComputeConfigDescriptor = lambda: types.SimpleNamespace()
    t.MathFidelity = types.SimpleNamespace(LoFi="LoFi", HiFi2="HiFi2", HiFi4="HiFi4")
    t.RuntimeArgs = RuntimeArgs
    t.ProgramDescriptor = _Obj
    t.MeshProgramDescriptor = MeshProgramDescriptor
    t.SemaphoreDescriptor = _Obj
    t.MeshCoordinate = lambda a, b: (a, b)
    t.MeshCoordinateRange = lambda a, b: (a, b)
    t.Shape = list
    t.allocate_tensor_on_device = lambda shape, dtype, layout, mesh, mc: FakeTensor(shape, dtype, layout)
    t.from_torch = lambda host, dtype=None, layout=None, device=None, memory_config=None, mesh_mapper=None: FakeTensor(list(host.shape), dtype, layout, host)
    t.ShardTensorToMesh = lambda mesh, dim: ("shard", dim)
    t.untilize = lambda x, memory_config=None: FakeTensor(x.shape, "bfloat16", "ROW_MAJOR_LAYOUT")
    t.deallocate = lambda x: None
    t.generic_op = lambda io, pd: t.calls.append((io, pd)) or io[-1]
    mesh = types.SimpleNamespace(get_num_devices=lambda: chips,
                                 compute_with_storage_grid_size=lambda: types.SimpleNamespace(x=grid[0], y=grid[1]),
                                 worker_core_from_logical_core=lambda c: types.SimpleNamespace(x=c.x + 1, y=c.y + 2))
    return t, mesh


@pytest.fixture
def built(monkeypatch):
    t, mesh = fake_ttnn()
    monkeypatch.setitem(sys.modules, "ttnn", t)
    from slab import moe as SM
    g = torch.Generator().manual_seed(1)
    R = 256
    ind = torch.stack([torch.randperm(512, generator=g)[:10] for _ in range(R)])
    ind[:200, 0] = 3                                         # a hot expert on chip 0 (7 row tiles: row blocks in phase A)
    ind[:200] = torch.where((ind[:200] == 3) & (torch.arange(10) > 0), 4, ind[:200])
    sc = torch.rand(R, 10, generator=g).bfloat16().float()
    moe = SM.SlabMoe(mesh, R, [4, 0, 2, 6, 7, 3, 5, 1])
    moe.plan(ind, sc)
    moe.upload()
    x = FakeTensor([1, 1, R, 2560], "bfloat16", "TILE_LAYOUT")
    moe.run(x, FakeTensor([8, 1, 128, 10, 320, 128], "bfloat4_b"), FakeTensor([8, 1, 128, 5, 320, 128], "bfloat4_b"))
    return t, moe


def kernel_facts(path: Path) -> dict:
    src = path.read_text()
    return {
        "cbs": {int(v) for v in re.findall(r"\bcb_\w+\s*=\s*(\d+)", src)},
        "named": set(re.findall(r'get_named_compile_time_arg_val\("(\w+)"\)', src)),
        "rt": max([int(v) for v in re.findall(r"get_arg_val<uint32_t>\((\d+)\)", src)] or [-1]),
        "common": max([int(v) for v in re.findall(r"get_common_arg_val<uint32_t>\((\d+)\)", src)] or [-1]),
    }


def test_every_kernel_gets_what_it_reads(built):
    t, moe = built
    assert len(t.calls) == 3
    for io, pd in t.calls:
        (program,) = pd.values()
        cb_index = {}
        for cb in program.cbs:
            (fmt,) = cb.format_descriptors
            cb_index[fmt.buffer_index] = (fmt.data_format, fmt.page_size, cb.total_size)
            assert cb.total_size % fmt.page_size == 0
        for k in program.kernels:
            path = Path(k.kernel_source)
            assert path.exists(), path
            facts = kernel_facts(path)
            assert facts["cbs"] <= set(cb_index), (path.name, facts["cbs"] - set(cb_index))
            assert facts["named"] <= {n for n, _ in k.named_compile_time_args}, (path.name, facts["named"])
            assert facts["common"] < len(k.common_runtime_args), path.name
            per_core = [len(v) for col in k.runtime_args.values() for v in col.values()]
            assert facts["rt"] < (min(per_core) if per_core else 0), path.name
            if facts["rt"] >= 0:
                assert len(per_core) == len(moe.cores)
        total = sum(size for _, _, size in cb_index.values())
        assert total <= L1_FREE_KCB40
        assert io[-1] in (moe.a, moe.contrib, moe.partial)
        phase = {id(moe.a): "a", id(moe.contrib): "b", id(moe.partial): "c"}[id(io[-1])]
        assert total == getattr(moe.cb, phase)                  # the report's CbPlan is what the programs allocate
    a_cbs = {fmt.buffer_index: fmt for cb in t.calls[0][1][next(iter(t.calls[0][1]))].cbs for fmt in cb.format_descriptors}
    assert a_cbs[3].data_format == "bfloat4_b" and a_cbs[3].page_size == L.TILE_BYTES


def test_kernel_constants_equal_the_hosts():
    src = (KDIR / "moe_common.hpp").read_text()

    def const(name):
        m = re.search(rf"constexpr uint32_t {name} = ([^;]+);", src)
        expr = m.group(1).split("//")[0]
        env = {k: const(k) for k in re.findall(r"\bk[A-Z]\w*", expr)}
        return eval(expr.replace("u", ""), {}, env)       # noqa: S307  (the header's own integer arithmetic)
    assert (const("kHt"), const("kNt"), const("kRing")) == (L.HT, L.NT, L.RING)
    assert (const("kBf4Tile"), const("kBlockTiles"), const("kBlockBytes")) == (L.TILE_BYTES, L.BLOCK_TILES, L.BLOCK_BYTES)
    assert (const("kW01BankBytes"), const("kW2BankBytes")) == (L.W01_BANK_BYTES, L.W2_BANK_BYTES)
    assert (const("kW01StripTiles"), const("kW2StripTiles"), const("kW2RoleTiles")) == (L.W01_STRIP_TILES, L.W2_STRIP_TILES, L.W2_ROLE_TILES)
    assert const("kPad") == W.PAD
    assert (const("kRowsWords"), const("kRowEntryWords"), const("kTokWords")) == (W.ROWS_WORDS, W.ROW_ENTRY_WORDS, W.TOK_WORDS)
    assert (const("kUnitWords"), const("kCombineWords")) == (W.UNIT_WORDS["A"], W.UNIT_WORDS["C"]) and W.UNIT_WORDS["B"] == W.UNIT_WORDS["A"]
    assert (const("kCombineTiles"), const("kMaxPlanes")) == (W.C_TILES, 10)
    assert const("kXRowBytes") == W.X_ROW_BYTES


def test_the_lists_uploaded_are_the_plans(built):
    t, moe = built
    lists = moe.tables["list_a"].data
    per = moe.cores_padded
    for c, plan in enumerate(moe.plans):
        img = W.list_image(plan.a, per)
        got = lists[c * per:(c + 1) * per].to(torch.int64) & 0xFFFFFFFF
        assert torch.equal(got, img)
    rows = moe.tables["rows"].data.to(torch.int64) & 0xFFFFFFFF
    assert rows.shape[0] == 4 * moe.tiles_max
    for c, plan in enumerate(moe.plans):
        assert torch.equal(rows[c * moe.tiles_max:(c + 1) * moe.tiles_max], W.rows_image(plan, moe.tiles_max))
    tok = moe.tables["tok"].data.to(torch.int64) & 0xFFFFFFFF
    assert torch.equal(tok[: moe.rows // 32], W.tok_image(moe.plans[0]))


def test_the_dispatch_program_gets_what_its_kernel_reads(monkeypatch):
    t, mesh = fake_ttnn()
    monkeypatch.setitem(sys.modules, "ttnn", t)
    from slab import moe as SM
    R = 2048
    moe = SM.SlabMoe(mesh, R, [4, 0, 2, 6, 7, 3, 5, 1])
    scores, indices = FakeTensor([1, 1, R, 10], "bfloat16"), FakeTensor([1, 1, R, 10], "uint16")
    moe.run(FakeTensor([1, 1, R, 2560], "bfloat16", "TILE_LAYOUT"), FakeTensor([8]), FakeTensor([8]), phases="DXABC", routing=(scores, indices))
    io, pd = t.calls[0]
    assert io[0] is indices and io[1] is scores and io[-1] is moe.tables["status"]
    assert len(pd) == 4 and len(t.calls) == 4                   # D (one program per chip), A, B, C; X is ttnn.untilize
    facts = kernel_facts(SM.KDIR / "moe_dispatch.cpp")
    workers = R // SM.DISPATCH_TOKENS
    for chip, ((coord, _), program) in enumerate(sorted(pd.items())):
        (k,) = program.kernels
        assert k.common_runtime_args[0] == chip and len(k.common_runtime_args) == 15 + 2 * (3 + workers)
        assert k.common_runtime_args[5] == indices.addr and k.common_runtime_args[6] == scores.addr and k.common_runtime_args[13] == 110
        assert k.common_runtime_args[14] == moe.tables["marks"].addr
        assert k.common_runtime_args[3] == moe.tables["errors"].addr and dict(k.named_compile_time_args)["cap"] == SM.DISPATCH_CAP
        assert facts["named"] <= {n for n, _ in k.named_compile_time_args} and facts["common"] < 15
        named = dict(k.named_compile_time_args)
        assert (named["dsort"], named["dcost"], named["dpack"], named["dlpt"]) == (1, 1, 1, 1) and named["scratch_bytes"] == SM.DISPATCH_SCRATCH
        roles = [v for col in k.runtime_args.values() for v in col.values()]
        assert len(roles) == 3 + workers and sorted(r[0] for r in roles) == [0] + [1] * workers + [2, 3]
        assert sorted(r[1] for r in roles if r[0] == 1) == list(range(workers))
        assert [sem.id for sem in program.semaphores] == [0]
        (cb,) = program.cbs
        assert facts["cbs"] == {0} and cb.total_size >= dispatch_scratch_bytes(SM.DISPATCH_CAP)
    assert moe.x_rm is not None


def dispatch_scratch_bytes(cap: int) -> int:
    """moe_dispatch.cpp's scratch layouts (the worker's and the leader's), the larger."""
    s_tok, report, workers, cores = 128, 576, 16, 128
    marks, table, pack, reports = 32 * 4, 2 * 9 * 15 * 4, 80 * 1024, workers * report
    worker = reports + s_tok * 64 * 2 + report + 3 * 512 + s_tok * 64 + s_tok * 10 * 16 + s_tok * 10 * 12 + marks
    builder = reports + 3 * 512 + 2 * 2048 + 64 + 64 + cap * 32 + cap * 4 * 2 + (cap + cores) * 4 + 4 * (cores + 1) * 4   # (status, errors)
    builder = -(-(-(-builder // 8) * 8 + cores * 8 + table) // 64) * 64 + pack + marks
    return max(worker, builder)
