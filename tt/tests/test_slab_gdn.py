"""P1 RP2b step 2: our GDN pre / post_norm programs (tt/slab/gdn.py) built on a fake device: the runtime-arg layout each kernel reads,
the compile-time args, the named `padded` arg, the CB table against the kernels' CB indices, and the io order. CPU only."""
import re
import sys
import types
from pathlib import Path

import pytest

TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
from slab import gdn as GD               # noqa: E402

KDIR = TT / "slab" / "kernels"


class T:
    def __init__(self, shape, dtype, addr):
        self.shape, self.dtype, self.addr = tuple(shape), dtype, addr

    def buffer_address(self):
        return self.addr

    def device(self):
        return Mesh()


class Mesh:
    def compute_with_storage_grid_size(self):
        return types.SimpleNamespace(x=11, y=10)


def fakes(monkeypatch):
    """A fake ttnn, the demo's fused program helpers recording what they are given, and the demo's split and post modules."""
    ttnn = types.ModuleType("ttnn")
    ttnn.bfloat16, ttnn.float32, ttnn.TILE_LAYOUT = "bf16", "fp32", "TILE"
    ttnn.MathFidelity = types.SimpleNamespace(HiFi4="HiFi4")
    ttnn.CoreCoord = lambda x, y: (x, y)
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    rec = {"runs": []}
    fp = types.SimpleNamespace(TILE_BYTES={"bf16": 2048, "fp32": 4096})
    fp.accessor_args = lambda t: [7, t.addr & 0xFF]                         # two words a tensor, tagged by the address
    fp.cb_descriptor = lambda index, dtype, page, pages, cores: ("cb", index, dtype, pages, cores)

    def kernel(kind):
        def make(source, cores, ct, rt=(), defines=(), named=(), **kw):
            return {"kind": kind, "source": Path(source).name, "cores": cores, "ct": list(ct), "rt": list(rt),
                    "named": dict(named), "kw": kw}
        return make
    fp.reader_kernel, fp.writer_kernel, fp.compute_kernel = kernel("reader"), kernel("writer"), kernel("compute")
    fp.program_descriptor = lambda kernels, cbs: {"kernels": kernels, "cbs": cbs}
    fp.run_program = lambda io, desc: rec["runs"].append((io, desc))
    fp.split_work = lambda units, mesh: [types.SimpleNamespace(core=(i, 0), start=i * 8, count=8) for i in range(units // 8)]
    fp.core_rectangle = lambda work, mesh: "post-cores"

    def split_units(mesh, chunks, group_b_cores):
        a_units = [(g, c) for g in range(20) for c in range(chunks)]
        b_units = [(c, k) for c in range(chunks) for k in range(13)]
        a_work = [types.SimpleNamespace(core=(0, i), start=i * 10, count=10) for i in range(len(a_units) // 10)]
        b_work = [types.SimpleNamespace(core=(9, i), start=i * 13, count=13) for i in range(len(b_units) // 13)]
        rec["b_cores"] = group_b_cores
        return types.SimpleNamespace(a_units=a_units, a_work=a_work, a_cores="A", b_units=b_units, b_work=b_work, b_cores="B")
    pre = types.SimpleNamespace(split_units=split_units)
    post = types.SimpleNamespace(NORM_CBS=((0, "bf16", 8), (1, "bf16", 8), (2, "bf16", 1), (3, "bf16", 1), (4, "bf16", 4), (5, "bf16", 16),
                                           (6, "bf16", 4), (7, "bf16", 1), (8, "bf16", 1), (9, "bf16", 4), (10, "bf16", 4), (16, "bf16", 8),
                                           (17, "bf16", 8)))
    monkeypatch.setattr(GD, "_mods", lambda: (fp, pre, post))
    return rec


def tensors(rows):
    n = iter(range(1, 100))
    t = lambda shape, dtype="bf16": T(shape, dtype, 0x1000 * next(n))      # noqa: E731
    return {"projected": t((1, 1, rows, 4160)), "history": t((1, 1, 32, 2560)), "taps": [t((1, 1, 1, 2560)) for _ in range(4)],
            "constants": t((1, 2, 32, 32), "fp32"), "selects": t((1, 9, 32, 32)), "q": t((1, 1, rows, 512)), "k": t((1, 1, rows, 512)),
            "v": t((1, 1, rows, 1536)), "beta": t((1, 1, rows, 12), "fp32"), "g": t((1, 1, rows, 12), "fp32"),
            "sig": t((1, 1, rows, 1536)), "mask": t((1, 1, rows, 1), "fp32"), "o16": t((12, rows, 128)),
            "norm": t((1, 1, 1, 128)), "scalars": t((1, 1, 32, 64)), "gated": t((1, 1, rows, 1536)), "hist": t((1, 1, 32, 2560))}


def kernel_cbs(name: str) -> set:
    """The CB indices a kernel source names (constexpr uint32_t cb_x = N)."""
    src = (KDIR / name).read_text()
    return {int(n) for n in re.findall(r"\bcb_\w+ = (\d+)", src)}


def kernel_rt(name: str) -> int:
    """The fixed runtime args a pre kernel reads before its pairs (the `arg = N` that starts them, or the units' index + 1)."""
    src = (KDIR / name).read_text()
    m = re.search(r"uint32_t arg = (\d+);", src)
    if m:
        return int(m.group(1))
    return int(re.search(r"first_pair_arg = (\d+)", src).group(1))


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("rows", [512, 2048])
def test_the_pre_program_matches_its_kernels(monkeypatch, rows, padded):
    rec = fakes(monkeypatch)
    x = tensors(rows)
    GD.run_pre(x["projected"], x["history"], x["taps"], x["constants"], x["selects"], x["q"], x["k"], x["v"], x["beta"], x["g"], x["sig"],
               x["mask"] if padded else None)
    io, desc = rec["runs"][-1]
    names = ["projected", "history", "taps", "constants", "selects"] + (["mask"] if padded else []) + ["q", "k", "v", "beta", "g", "sig"]
    flat = [t for n in names for t in (x[n] if n == "taps" else [x[n]])]
    assert io == flat                                                       # inputs first, the outputs last (run_program's rule)
    assert rec["b_cores"] == GD.GROUP_B_COLUMNS * 10
    k = {d["source"]: d for d in desc["kernels"]}
    assert set(k) == {f"gdn_pre_{r}.cpp" for r in ("reader_qkv", "compute_qkv", "writer_qkv", "reader_gates", "compute_gates", "writer_gates")}
    for name, kern in k.items():
        fixed = kernel_rt(name)
        for _core, args in kern["rt"]:
            n = args[fixed - 1]                                             # the units count is the last fixed arg
            assert len(args) == fixed + 2 * n, (name, fixed, len(args))
    chunks = rows // 32
    assert k["gdn_pre_writer_qkv.cpp"]["ct"][0] == chunks
    assert len(k["gdn_pre_reader_qkv.cpp"]["ct"]) == 2 * 7 and len(k["gdn_pre_reader_gates.cpp"]["ct"]) == 2 * 3
    mask_tensor = x["mask"] if padded else x["projected"]
    assert k["gdn_pre_reader_gates.cpp"]["rt"][0][1][2] == mask_tensor.addr and k["gdn_pre_reader_gates.cpp"]["ct"][-1] == mask_tensor.addr & 0xFF
    for name in ("gdn_pre_reader_gates.cpp", "gdn_pre_compute_gates.cpp"):
        assert k[name]["named"] == {"padded": int(padded)}
    assert k["gdn_pre_compute_gates.cpp"]["kw"]["unpack_to_dest_fp32"] == (22, 27) and k["gdn_pre_compute_gates.cpp"]["kw"]["fp32_dest"]
    assert not k["gdn_pre_compute_qkv.cpp"]["kw"]["fp32_dest"]
    a_cbs = {c[1] for c in desc["cbs"] if c[4] == "A"}
    b_cbs = {c[1] for c in desc["cbs"] if c[4] == "B"}
    assert kernel_cbs("gdn_pre_compute_qkv.cpp") | kernel_cbs("gdn_pre_reader_qkv.cpp") | kernel_cbs("gdn_pre_writer_qkv.cpp") <= a_cbs
    used_b = kernel_cbs("gdn_pre_compute_gates.cpp") | kernel_cbs("gdn_pre_reader_gates.cpp") | kernel_cbs("gdn_pre_writer_gates.cpp")
    assert used_b <= b_cbs and not a_cbs & b_cbs


@pytest.mark.parametrize("padded", [False, True])
def test_the_post_norm_program_matches_its_kernels(monkeypatch, padded):
    rec = fakes(monkeypatch)
    rows = 2048
    x = tensors(rows)
    GD.run_post_norm(x["o16"], x["sig"], x["norm"], x["scalars"], x["projected"], x["gated"], x["hist"], x["mask"] if padded else None)
    io, desc = rec["runs"][-1]
    assert io == [x[n] for n in ("o16", "sig", "norm", "scalars", "projected")] + ([x["mask"]] if padded else []) + [x["gated"], x["hist"]]
    k = {d["source"]: d for d in desc["kernels"]}
    mask_tensor = x["mask"] if padded else x["projected"]
    for name, count in (("gdn_post_reader_norm.cpp", 10), ("gdn_post_writer_norm.cpp", 8)):
        src = (KDIR / name).read_text()
        assert src.count("get_arg_val<uint32_t>(arg++)") == count
        assert all(len(args) == count and args[-1] == mask_tensor.addr for _c, args in k[name]["rt"])
        assert k[name]["named"] == {"padded": int(padded)} and k[name]["ct"][-1] == mask_tensor.addr & 0xFF
    assert all(args == [8] for _c, args in k["gdn_post_compute_norm.cpp"]["rt"])
    cbs = {c[1] for c in desc["cbs"]}
    assert {18, 19} <= cbs and kernel_cbs("gdn_post_reader_norm.cpp") | kernel_cbs("gdn_post_writer_norm.cpp") <= cbs


def test_the_programs_refuse_wrong_shapes(monkeypatch):
    fakes(monkeypatch)
    x = tensors(2048)
    with pytest.raises(ValueError):                                         # sig in g's place: a [T, 1536] BF16 log decay
        GD.run_pre(x["projected"], x["history"], x["taps"], x["constants"], x["selects"], x["q"], x["k"], x["v"], x["beta"], x["sig"],
                   x["sig"])
    with pytest.raises(ValueError):
        GD.run_post_norm(x["o16"], x["sig"], x["norm"], x["scalars"], x["projected"], x["gated"], x["gated"])


def test_the_cb_regions_fit_the_room_a_slab_leaves():
    """Pre's group A and B and post_norm against the allocator's room at KCB 40 (decode2: base 153,536; the resident's lowest buffer
    at base + 1,306,240): far below, as the doc says."""
    assert GD.cb_region("A") == 156 * 1024 and GD.cb_region("B") == 60 * 1024
    assert max(GD.cb_region("A"), GD.cb_region("B")) < 200 * 1024 < 1306240


def test_the_engine_switch_and_its_info(tmp_path, monkeypatch):
    """--prefill-gdn slab names slab.gdn:HOOK when the tree has the demo hook (tt/patches/p1-slab-gdn) and slabs are on; refused without
    either or against another object; make_run_config passes it only when given; INFO reports the hook's calls."""
    import argparse
    sys.path.insert(0, str(TT / "engine"))
    sys.path.insert(0, str(TT / "serve"))
    import engine_main as E
    import engine_demo as ED
    import make_run_config as MR
    tree = tmp_path / "tree"
    py = tree / E.DEMO_GDN_PY
    py.parent.mkdir(parents=True)
    py.write_text("def slab_gdn_hook(environ):\n    pass\n")
    ns = argparse.Namespace(prefill_slab=2048, prefill_gdn="slab")
    env = {}
    E.apply_slab_gdn_env(env, ns, tree)
    assert env == {"QWEN38_SLAB_GDN": "slab.gdn:HOOK"}
    with pytest.raises(SystemExit):
        E.apply_slab_gdn_env({}, argparse.Namespace(prefill_slab=None, prefill_gdn="slab"), tree)
    with pytest.raises(SystemExit):
        E.apply_slab_gdn_env({"QWEN38_SLAB_GDN": "other:HOOK"}, ns, tree)
    with pytest.raises(SystemExit):
        E.apply_slab_gdn_env({}, ns, tmp_path / "unpatched")
    assert E.build_parser().parse_args(["--serve"]).prefill_gdn == "demo"
    a = MR.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab="2048,1024,512", prefill_gdn="slab")["args"]
    assert a[a.index("--prefill-gdn") + 1] == "slab"
    assert "--prefill-gdn" not in MR.build("tt-quietbox-2", "/tok", "/ckpt", "/cache")["args"]
    with pytest.raises(SystemExit):
        MR.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab=None, prefill_gdn="slab")
    assert ED.prefill_gdn_info({}, {}) == {"prefill_gdn": "demo", "gdn_softplus": "demo"}
    stats = types.SimpleNamespace(STATS={"calls": 72, "padded_calls": 36, "forms": {2048, 512}})
    assert ED.prefill_gdn_info({"QWEN38_SLAB_GDN": "slab.gdn:HOOK"}, {"slab.gdn": stats}) == {
        "prefill_gdn": "slab.gdn:HOOK", "gdn_softplus": "demo", "prefill_gdn_calls": "72", "prefill_gdn_padded_calls": "36",
        "prefill_gdn_forms": "512/2048"}


def _tile(x):
    """A [32, 32] block in tile (face) order: faces (0, 0), (0, 1), (1, 0), (1, 1), each 16 rows of 16."""
    import torch
    return torch.cat([x[r:r + 16, c:c + 16].reshape(-1) for r in (0, 16) for c in (0, 16)])


def _untile(t):
    import torch
    out = torch.empty(32, 32, dtype=t.dtype)
    for f, (r, c) in enumerate(((0, 0), (0, 16), (16, 0), (16, 16))):
        out[r:r + 16, c:c + 16] = t[f * 256:(f + 1) * 256].reshape(16, 16)
    return out


@pytest.mark.parametrize("rows, accepted", [(2048, 2048), (2048, 33), (2048, 34), (2048, 64), (2048, 65), (2048, 66), (2048, 1847),
                                            (2048, 2047), (512, 98), (1024, 1000)])
def test_the_history_kernels_logic_on_the_host(rows, accepted):
    """gdn_history.hpp's committed_rows (binary search on each mask tile's first word, then the last tile's column 0 counted) and
    gdn_post_reader_norm / writer_norm's copy of rows A - 3 .. A - 1 from one or two tile rows into rows 0..2 of a zeroed tile, mirrored
    on host tiles (bf16 face order, the kernels' offsets): equal to gdn_stats.history for every committed count, the tail fold's
    (any count from 33) included."""
    import torch
    sys.path.insert(0, str(TT))
    from slab import gdn_stats as G
    g = torch.Generator().manual_seed(rows + accepted)
    projected = torch.randn(rows, 4160, generator=g).to(torch.bfloat16)
    chunks = rows // 32
    mask = (torch.arange(rows) < accepted).float()
    mask_tiles = [_tile(mask[32 * c:32 * c + 32].reshape(32, 1).expand(32, 32).contiguous()) for c in range(chunks)]
    padded = accepted < rows
    # committed_rows
    if padded:
        lo, hi = 0, chunks - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if float(mask_tiles[mid][0]) == 1.0:
                lo = mid
            else:
                hi = mid - 1
        column0 = lambda r: ((r >> 4) * 2) * 256 + (r & 15) * 16          # noqa: E731
        n = 0
        while n < 32 and float(mask_tiles[lo][column0(n)]) == 1.0:
            n += 1
        committed = lo * 32 + n
    else:
        committed = chunks * 32
    assert committed == accepted
    first_row, hist_chunk = committed - 3, (committed - 1) // 32
    first_chunk = first_row // 32
    want = G.history(projected, accepted)
    for head in range(10):                                                       # the history units: heads 0..9, 8 column tiles each
        blocks = [[_tile(projected[32 * c:32 * c + 32, 32 * (8 * head + j):32 * (8 * head + j) + 32]) for j in range(8)]
                  for c in (first_chunk, hist_chunk)]
        for j in range(8):
            hist = torch.zeros(1024, dtype=torch.bfloat16)
            for row in range(3):
                slab_row = first_row + row
                block = 1 if slab_row // 32 == hist_chunk else 0
                source = slab_row % 32
                for seg in range(2):                                                # row_half(row, seg): 16 values of one face row
                    dst = ((row >> 4) * 2 + seg) * 256 + (row & 15) * 16
                    src = ((source >> 4) * 2 + seg) * 256 + (source & 15) * 16
                    hist[dst:dst + 16] = blocks[block][j][src:src + 16]
            assert torch.equal(_untile(hist), want[:, 32 * (8 * head + j):32 * (8 * head + j) + 32])


class _Topo:
    """A device tensor as far as placements go: ("shard", dim) or ("rep",), stamped by every device op on its output from the first
    sharded tensor among the op's tensors (ttnn/core/device_operation_detail.cpp:46-100 through mesh_device_operation_utils.hpp:125-156:
    generic_op's output is its last io tensor, ttnn.copy's is its target)."""

    def __init__(self, topo=("rep",), shape=(1,)):
        self.topo, self.shape = topo, shape

    def device(self):
        return "mesh"


def _propagate(out, tensors):
    sharded = [t.topo for t in tensors if t is not None and t.topo[0] == "shard"]
    out.topo = sharded[0] if sharded else ("rep",)
    return out


@pytest.mark.parametrize("padded", [False, True])
def test_the_hook_keeps_the_rows_state_contract(monkeypatch, padded):
    """rows_body then commit_history on stand-ins that stamp placements as the device ops do: every rows-state tensor keeps the demo's
    contract (head-sharded on dim 3; the rows state's validate passes, as reset_chunk_state_inplace's sync needs), the history included.
    Without the hook's re-stamps the commit hands the history o16's dim 0 (queue224's smoke) and validate fails."""
    ttnn = types.ModuleType("ttnn")
    ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat16, ttnn.TILE_LAYOUT = "DRAM", "bf16", "TILE"
    ttnn.deallocate = lambda t: None
    ttnn.is_trace_capture_active = lambda mesh: False
    ttnn.graph = types.SimpleNamespace(is_graph_capture_active=lambda: False)
    ttnn.copy = lambda src, dst: _propagate(dst, [src, dst])
    ttnn.reduce_scatter = lambda partial, **kw: _propagate(_Topo(), [partial])
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    fp = types.SimpleNamespace(allocate=lambda *a, **k: _Topo(),
                               stamp_topology=lambda t, ref, shard_dim=None: setattr(t, "topo", ("shard", shard_dim) if shard_dim is not None else ("rep",)),
                               run_program=lambda io, desc: _propagate(io[-1], io))
    post = types.SimpleNamespace(post_cast=lambda o, o16: fp.run_program([o, o16], None), scalar_tensor=lambda mesh: _Topo())
    monkeypatch.setattr(GD, "_mods", lambda: (fp, None, post))
    monkeypatch.setattr(GD, "_CONSTANTS", {})
    monkeypatch.setattr(GD, "_HISTORY", {})
    monkeypatch.setattr(GD, "_SCALARS", {})
    monkeypatch.setattr(GD, "upload_constants", lambda mesh, dt, na: (_Topo(), _Topo()))
    monkeypatch.setattr(GD, "run_pre", lambda projected, history, taps, constants, selects, q, k, v, beta, g, sig, mask=None, **kw:
                        fp.run_program([projected, history, *taps, constants, selects, *([mask] if mask else []), q, k, v, beta, g, sig], None))
    monkeypatch.setattr(GD, "run_post_norm", lambda o16, sig, norm, scalars, projected, gated, history_next, mask=None:
                        fp.run_program([o16, sig, norm, scalars, projected, *([mask] if mask else []), gated, history_next], None))
    pad = types.SimpleNamespace(mask_fp32=_Topo(("shard", 3))) if padded else None
    demo = types.ModuleType(f"{GD.PKG}.ttnn.gdn")
    demo.active_pad = lambda constants: pad
    demo.TP_AXIS = 1
    demo.prefill_linear = lambda x, w, cfg, compute_kernel_config=None: _propagate(_Topo(), [x, w])
    demo._copy_inplace = lambda src, dst, label: ttnn.copy(src, dst)
    monkeypatch.setitem(sys.modules, f"{GD.PKG}.ttnn.gdn", demo)
    shard3 = lambda: _Topo(("shard", 3))                                                    # noqa: E731

    class RowsState:
        def __init__(self):
            self.constants = types.SimpleNamespace(rows=2048, tile_rows=2048)
            self.flat_qk = True
            self.history, self.q, self.k, self.v, self.beta, self.g, self.output = (shard3() for _ in range(7))

        def validate(self):                         # the demo's contract (gdn.py:1210-1233): every rows tensor head-sharded on dim 3
            for name in ("history", "q", "k", "v", "beta", "g", "output"):
                if getattr(self, name).topo != ("shard", 3):
                    raise RuntimeError(f"head_sharded tensor {name} shards {getattr(self, name).topo}, expected dim 3")
    contract = types.SimpleNamespace(mark_local_partial=lambda t, **k: setattr(t, "topo", ("rep",)),
                                     mark_collective_shard=lambda t, shard_dim, **k: setattr(t, "topo", ("shard", shard_dim)))
    gdn = types.SimpleNamespace(
        mesh_device="mesh", mesh_contract=contract, collective_topology="Linear", projection_compute_config=None,
        prefill_dense=types.SimpleNamespace(program_config=lambda *a: None),
        weights=types.SimpleNamespace(layer_index=0, dt_bias=_Topo(), neg_exp_A=_Topo(), conv_taps=(shard3(),) * 4, norm=_Topo(), out=shard3()),
        _project_rows_linear=lambda full_hidden, rows_state: shard3(),
        _chunk_rows=lambda rows_state, initial_state: (_Topo(("shard", 0)), _Topo(("shard", 1))))   # gdn.py:2821 retags o on dim 0
    rs = RowsState()
    output, final = GD.rows_body(gdn, shard3(), rs, types.SimpleNamespace(recurrent=_Topo(("shard", 1))))
    assert output is rs.output and final.topo == ("shard", 1)
    GD.commit_history(gdn, rs)
    assert rs.history.topo == ("shard", 3)
    rs.validate()
    # the control: without the re-stamps, the history takes o16's dim 0 through post_norm and the commit's copy
    monkeypatch.setattr(GD, "_HISTORY", {})
    fp.stamp_topology = lambda t, ref, shard_dim=None: None
    rs = RowsState()
    with pytest.raises(RuntimeError, match="history"):
        GD.rows_body(gdn, shard3(), rs, types.SimpleNamespace(recurrent=_Topo(("shard", 1))))
        GD.commit_history(gdn, rs)


def test_the_run_config_default_takes_our_gdn_where_the_tree_has_its_hook(tmp_path, monkeypatch):
    """After its serving round (queue226; bit-equal: no records of its own) make_run_config's default is --prefill-gdn slab wherever the
    patched tree carries the demo hook (tt/patches/p1-slab-gdn) and slabs are on; an explicit demo, slabs off or the pinned tree leave it
    out, and the switch is the only difference to the config without it."""
    import json
    sys.path.insert(0, str(TT / "serve"))
    import make_run_config as M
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
    assert "--prefill-gdn" not in args() and not M.gdn_hook_in(tree)          # the tree has no hook yet
    gdn = tree / M.DEMO_GDN_REL
    gdn.parent.mkdir(parents=True)
    gdn.write_text("def slab_gdn_hook(environ=os.environ):\n    pass\n")
    on = args()
    assert M.gdn_hook_in(tree) and on[on.index("--prefill-gdn") + 1] == "slab" and on[on.index("--prefill-slab") + 1] == "2048,1024,512"
    off = args(["--prefill-gdn", "demo"])
    assert "--prefill-gdn" not in off and on == off + ["--prefill-gdn", "slab"]
    for extra in (["--prefill-slab", "0"], ["--tt-metal", "pinned"]):
        assert "--prefill-gdn" not in args(extra), extra
    with pytest.raises(SystemExit):
        args(["--prefill-gdn", "slab", "--tt-metal", "pinned"])


def test_the_gdn_softplus_switch(tmp_path):
    """--gdn-softplus tree sets QWEN38_GDN_TREE_SOFTPLUS=1 only with the demo switch in the tree (tt/patches/p1-gdn-softplus); demo
    refuses a stray 1; make_run_config passes it only when given and names its records -tsp; INFO reports it."""
    import argparse
    sys.path.insert(0, str(TT / "engine"))
    sys.path.insert(0, str(TT / "serve"))
    import engine_main as E
    import engine_demo as ED
    import make_run_config as MR
    tree = tmp_path / "tree"
    py = tree / E.DEMO_FUSED_PROGRAM_PY
    py.parent.mkdir(parents=True)
    py.write_text('GDN_TREE_SOFTPLUS_ENV = "QWEN38_GDN_TREE_SOFTPLUS"\n')
    env = {}
    E.apply_gdn_softplus_env(env, argparse.Namespace(gdn_softplus="tree"), tree)
    assert env == {"QWEN38_GDN_TREE_SOFTPLUS": "1"}
    env = {}
    E.apply_gdn_softplus_env(env, argparse.Namespace(gdn_softplus="demo"), tree)
    assert env == {}
    with pytest.raises(SystemExit):
        E.apply_gdn_softplus_env({"QWEN38_GDN_TREE_SOFTPLUS": "1"}, argparse.Namespace(gdn_softplus="demo"), tree)
    with pytest.raises(SystemExit):
        E.apply_gdn_softplus_env({}, argparse.Namespace(gdn_softplus="tree"), tmp_path / "unpatched")
    assert E.build_parser().parse_args(["--serve"]).gdn_softplus == "demo"
    a = MR.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", gdn_softplus="tree")["args"]
    assert a[a.index("--gdn-softplus") + 1] == "tree" and "--gdn-softplus" not in MR.build("tt-quietbox-2", "/tok", "/ckpt", "/cache")["args"]
    (tmp_path / "ref").mkdir()
    want = tmp_path / "ref" / "pack-q2_0-resident-mtp-slabgr-grar-tsp-ring-greedy-records.jsonl"
    want.write_text("")
    assert MR.pack_records_default("Q2_0", data=tmp_path, decode="resident-mtp", prefill_gr="slab", gr_partials="allreduce",
                                   gdn_softplus="tree", fabric="ring") == want
    assert ED.prefill_gdn_info({"QWEN38_GDN_TREE_SOFTPLUS": "1"}, {})["gdn_softplus"] == "tree"
    assert ED.prefill_gdn_info({}, {})["gdn_softplus"] == "demo"


def test_the_softplus_records_join_the_plan_lookup(tmp_path, monkeypatch):
    """--gdn-softplus tree takes its records through the prefill plan's lookup (the last one, with --prefill-costs and --prefill-tail):
    -tsp after -grar, before -ring / -costs / -tail; required when made, else every replay only reported; the pinned tree refused."""
    import json
    sys.path.insert(0, str(TT / "serve"))
    import make_run_config as M
    t = tmp_path / "tt-metal-p1"
    (t / "ttnn" / "ttnn").mkdir(parents=True)
    (t / "ttnn" / "ttnn" / "_ttnn.so").write_bytes(b"")
    (t / "python_env").mkdir()
    monkeypatch.setattr(M, "PATCHED_TT_METAL", t)
    monkeypatch.setattr(M, "DATA", tmp_path)
    (tmp_path / "ref").mkdir()
    pack = tmp_path / "pack"
    pack.mkdir()
    out = tmp_path / "cfg.json"
    base = ["--tokenizer", "/t", "--profile", "tt-quietbox-2", "--pack", str(pack), "--cache-root", str(tmp_path / "c"),
            "--log", str(tmp_path / "l" / "e.log"), "--out", str(out), "--decode", "resident-mtp", "--fabric", "line",
            "--prefill-moe", "demo", "--prefill-qsa", "demo", "--prefill-ple", "demo", "--prefill-gr", "demo", "--prefill-indexer", "demo"]

    def run(*extra):
        M.main([*base, *extra])
        return json.loads(out.read_text())["args"]
    a = run("--gdn-softplus", "tree")
    assert a[a.index("--gdn-softplus") + 1] == "tree" and a[a.index("--replay-gate") + 1] == "report"     # no -tsp records yet
    tsp = tmp_path / "ref" / "pack-q2_0-resident-mtp-tsp-greedy-records.jsonl"
    tsp.write_text("{}\n")
    a = run("--gdn-softplus", "tree")
    assert a[a.index("--replay-records") + 1] == str(tsp) and a[a.index("--replay-gate") + 1] == "require"
    both = tmp_path / "ref" / "pack-q2_0-resident-mtp-tsp-costs-tail-greedy-records.jsonl"
    a = run("--gdn-softplus", "tree", "--prefill-costs", "measured", "--prefill-tail", "fold")
    assert a[a.index("--replay-gate") + 1] == "report"                                                    # not -tsp's: their own
    both.write_text("{}\n")
    a = run("--gdn-softplus", "tree", "--prefill-costs", "measured", "--prefill-tail", "fold")
    assert a[a.index("--replay-records") + 1] == str(both) and a[a.index("--replay-gate") + 1] == "require"
    assert M.pack_records_default("Q2_0", tmp_path, decode="resident-mtp", prefill_gr="slab", gr_partials="allreduce", fabric="ring",
                                  prefill_costs="measured", prefill_tail="fold", gdn_softplus="tree") is None
    named = tmp_path / "ref" / "pack-q2_0-resident-mtp-slabgr-grar-tsp-ring-costs-tail-greedy-records.jsonl"
    named.write_text("{}\n")
    assert M.pack_records_default("Q2_0", tmp_path, decode="resident-mtp", prefill_gr="slab", gr_partials="allreduce", fabric="ring",
                                  prefill_costs="measured", prefill_tail="fold", gdn_softplus="tree") == named
    with pytest.raises(SystemExit):
        run("--gdn-softplus", "tree", "--tt-metal", "pinned")


def test_the_four_record_switches_find_their_own_records_only_together(tmp_path, monkeypatch):
    """prefill2's merge check: --prefill-costs measured --prefill-tail fold --qsa-split on --gdn-softplus tree on the serving combination
    take ...-slabqsa-qsasplit-everyple-slabgr-grar-tsp-ring-costs-tail records, required; without any one of the four, report."""
    import json
    sys.path.insert(0, str(TT / "serve"))
    import make_run_config as M
    t = tmp_path / "tt-metal-p1"
    (t / "ttnn" / "ttnn").mkdir(parents=True)
    (t / "ttnn" / "ttnn" / "_ttnn.so").write_bytes(b"")
    (t / "python_env").mkdir()
    monkeypatch.setattr(M, "PATCHED_TT_METAL", t)
    monkeypatch.setattr(M, "DATA", tmp_path)
    monkeypatch.setattr(M.engine_fabric, "ring_built", lambda tree: None)
    (tmp_path / "ref").mkdir()
    own = tmp_path / "ref" / "pack-q2_0-resident-mtp-slabmoe-slabqsa-qsasplit-everyple-slabgr-grar-tsp-ring-costs-tail-greedy-records.jsonl"
    own.write_text("{}\n")
    pack = tmp_path / "pack"
    pack.mkdir()
    out = tmp_path / "cfg.json"
    base = ["--tokenizer", "/t", "--profile", "tt-quietbox-2", "--pack", str(pack), "--cache-root", str(tmp_path / "c"),
            "--log", str(tmp_path / "l" / "e.log"), "--out", str(out), "--decode", "resident-mtp", "--fabric", "ring",
            "--prefill-moe", "slab", "--prefill-qsa", "slab", "--prefill-ple", "every", "--prefill-gr", "slab", "--gr-partials", "allreduce",
            "--prefill-indexer", "slab"]
    four = {"costs": ["--prefill-costs", "measured"], "tail": ["--prefill-tail", "fold"], "split": ["--qsa-split", "on"],
            "tsp": ["--gdn-softplus", "tree"]}

    def gate(*leave_out):
        M.main([*base, *(a for k, v in four.items() if k not in leave_out for a in v)])
        a = json.loads(out.read_text())["args"]
        return a[a.index("--replay-gate") + 1], (a[a.index("--replay-records") + 1] if "--replay-records" in a else None)
    assert gate() == ("require", str(own))
    for k in four:
        assert gate(k)[0] == "report", k
