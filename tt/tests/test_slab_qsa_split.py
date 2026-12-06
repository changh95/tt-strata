"""qsa.slab option 2's partition (tt/slab/kernels/qsa_split.hpp, docs/tt/prefill-rp3-qsa.md §9) compiled on the host
(tt/tests/slab_qsa_split_harness.cpp, under AddressSanitizer): every core computes its segments on its own from the tiles' key counts;
together they must cover every chunk of every tile exactly once, in order, the ranges balanced to one chunk, each tile's cores
(tile_cores, what the merge program reads) exactly the cores that hold its segments, a tile held whole by one core never merged, and
the partial slots unique and inside the partial buffers. A mismatch would drop or double a chunk without an error, or (an idle core
between two cores of a tile) have the merge read a slot no core wrote, run-to-run garbage in the rows. Device-free."""
import random
import shutil
import subprocess
from pathlib import Path

import pytest

TT = Path(__file__).resolve().parents[1]
CHUNK = 128


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("no g++ on this host")
    exe = tmp_path_factory.mktemp("qsa-split") / "harness"
    for flags in (["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"], ["-O2"]):
        r = subprocess.run([gxx, "-std=c++17", "-Wall", "-Werror", *flags, "-o", str(exe), str(TT / "tests" / "slab_qsa_split_harness.cpp")],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return exe
    raise RuntimeError(r.stderr)


def run(exe, K, cores, chunk=CHUNK):
    lines = [f"{len(K)} {cores} {chunk}", " ".join(map(str, K))]
    out = subprocess.run([str(exe)], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout
    res = {"ranges": {}, "segs": [], "tiles": {}}
    for line in out.splitlines():
        f = line.split()
        if f[0] == "core":
            res["ranges"][int(f[1])] = (int(f[2]), int(f[3]))
        elif f[0] == "seg":
            res["segs"].append(dict(zip(("core", "tile", "c0", "c1", "slot", "whole"), map(int, f[1:]))))
        elif f[0] == "tile":
            res["tiles"][int(f[1])] = (int(f[2]), int(f[3]))
        elif f[0] == "total":
            res["total"] = int(f[1])
    return res


def chunks_of(k):
    return max(1, -(-k // CHUNK))


def check(res, K, cores):
    tiles = len(K)
    n = [chunks_of(k) for k in K]
    assert res["total"] == sum(n)
    sizes = [hi - lo for lo, hi in res["ranges"].values()]
    assert sorted(res["ranges"]) == list(range(cores)) and max(sizes) - min(sizes) <= 1 and sum(sizes) == sum(n)
    used = min(cores, sum(n))                                # the cores that take chunks, never an empty range among them
    assert all((hi > lo) == (k < used) for k, (lo, hi) in res["ranges"].items())
    idle = {k for k, (lo, hi) in res["ranges"].items() if hi == lo}
    for t, (first, last) in res["tiles"].items():            # no idle core inside any tile's range (what the merge reads)
        assert not [k for k in idle if first <= k <= last], (t, first, last, sorted(idle)[:8])
    covered = {t: [] for t in range(tiles)}
    for s in res["segs"]:
        assert 0 <= s["c0"] < s["c1"] <= n[s["tile"]]
        covered[s["tile"]].append((s["c0"], s["c1"], s["core"]))
    for t in range(tiles):                                   # every chunk exactly once, in core order
        spans = covered[t]
        assert [c for c0, c1, _ in spans for c in range(c0, c1)] == list(range(n[t])), (t, spans)
        assert [k for *_, k in spans] == sorted(k for *_, k in spans)
        cores_t = [k for *_, k in spans]
        # the merge reads slot k + t of every core k in tile_cores' first .. last: each of them wrote it (no idle core between)
        assert res["tiles"][t] == (cores_t[0], cores_t[-1]) and cores_t == list(range(cores_t[0], cores_t[-1] + 1))
        whole = [s["whole"] for s in res["segs"] if s["tile"] == t]
        assert whole == ([1] if len(spans) == 1 else [0] * len(spans))
    slots = [s["slot"] for s in res["segs"] if not s["whole"]]
    assert len(slots) == len(set(slots)) and all(0 <= x < cores + tiles - 1 for x in slots)
    assert all(s["slot"] == s["core"] + s["tile"] for s in res["segs"])
    return covered


@pytest.mark.parametrize("tiles", [16, 32, 64])
@pytest.mark.parametrize("cores", [1, 7, 64, 110, 130])
def test_every_core_derives_a_partition_that_covers_every_chunk_once(harness, tiles, cores):
    rng = random.Random(tiles * 1000 + cores)
    cases = [[0] * tiles,                                     # padding only: one masked chunk a tile
             [rng.randint(0, 14264) for _ in range(tiles)],   # near 30K: up to 3,566 blocks a tile
             [rng.randint(1500, 2048) for _ in range(tiles)], # a dense early slab
             [65632] + [1] * (tiles - 1),                     # one tile with the largest union, the rest tiny
             [128 * (t + 1) for t in range(tiles)]]           # exact chunk multiples, growing
    for K in cases:
        check(run(harness, K, cores), K, cores)


def test_random_counts_and_core_counts(harness):
    rng = random.Random(7)
    for _ in range(60):
        tiles = rng.choice([16, 32, 64])
        cores = rng.randint(1, 140)
        K = [rng.choice([0, rng.randint(1, 300), rng.randint(300, 15000), 65632]) for _ in range(tiles)]
        check(run(harness, K, cores), K, cores)


def test_the_serving_shape_near_30k_balances_the_chunks(harness):
    """64 tiles of 84 chunks at the median and 111 at most (rp3t-23 near 30K) over 110 cores: about 49 chunks a core instead of 111, at
    most 4 segments a tile (3 partial merges), and the slots inside N + tiles - 1."""
    rng = random.Random(3)
    K = [rng.randint(84 * 128 - 3000, 111 * 128) for _ in range(64)]
    res = run(harness, K, 110)
    covered = check(res, K, 110)
    sizes = [hi - lo for lo, hi in res["ranges"].values()]
    assert max(sizes) <= -(-sum(chunks_of(k) for k in K) // 110) and max(len(v) for v in covered.values()) <= 4


def p0_counts(rows: int, P: int = 0) -> list:
    """A slab's tile key counts where every row takes every token up to its own (unions below 2,048 tokens): 32 (t + 1) + P."""
    return [P + 32 * (t + 1) for t in range(rows // 32)]


@pytest.mark.parametrize("rows, P", [(256, 0), (512, 0), (768, 0), (1024, 0), (2048, 0), (512, 512), (256, 1536)])
def test_short_slabs_over_the_serving_grid_merge_only_slots_their_cores_wrote(harness, rows, P):
    """The serving grid's 110 cores on every slab form at P 0 and two short ones higher. Where a slab has fewer chunks than cores (the
    256- and 512-row forms at low positions: 12 to 108 chunks) each used core takes one chunk and the rest idle, so every tile's cores
    are consecutive and hold its segments. Before the fix an idle core sat between a tile's cores and the merge read its slot unwritten
    (512 rows at P 0: 40 such slots)."""
    K = p0_counts(rows, P)
    res = run(harness, K, 110)
    check(res, K, 110)
    assert any(first < last for first, last in res["tiles"].values())     # the case has merged tiles


def test_few_chunks_over_many_cores(harness):
    """Random layers with fewer chunks than cores: 4 to 24 tiles of 1 to 6 chunks, 1 to 100 cores more than chunks."""
    rng = random.Random(11)
    for _ in range(80):
        tiles = rng.choice([4, 8, 16, 24])
        K = [rng.randint(0, 6 * 128) for _ in range(tiles)]
        total = sum(chunks_of(k) for k in K)
        cores = rng.randint(total + 1, total + 100)
        check(run(harness, K, cores), K, cores)


@pytest.mark.parametrize("cores", [24, 110])
def test_every_total_below_the_core_count(harness, cores):
    """Every layer size T = 1 .. N - 1 chunks (tiles of random lengths, at most 64 tiles): no idle core inside any tile's range."""
    rng = random.Random(cores)
    for total in range(1, cores):
        tiles = rng.randint(1, min(64, total))
        cuts = sorted(rng.sample(range(1, total), tiles - 1)) if tiles > 1 else []
        n = [b - a for a, b in zip([0] + cuts, cuts + [total])]
        K = [x * CHUNK - rng.randint(0, CHUNK - 1) for x in n]
        check(run(harness, K, cores), K, cores)


def test_a_wrong_partition_would_be_caught():
    """Negative control: the checker refuses a partition that drops or doubles a chunk."""
    K = [300, 300]
    good = {"total": 6, "ranges": {0: (0, 3), 1: (3, 6)}, "tiles": {0: (0, 0), 1: (1, 1)},
            "segs": [dict(core=0, tile=0, c0=0, c1=3, slot=0, whole=1), dict(core=1, tile=1, c0=0, c1=3, slot=2, whole=1)]}
    check(good, K, 2)
    for bad_seg in (dict(core=0, tile=0, c0=0, c1=2, slot=0, whole=1), dict(core=0, tile=0, c0=0, c1=3, slot=0, whole=1)):
        bad = dict(good, segs=[bad_seg] + good["segs"][1:] + ([good["segs"][0]] if bad_seg["c1"] == 3 else []))
        with pytest.raises(AssertionError):
            check(bad, K, 2)
    # an idle core between a tile's two cores (the old partition of 2 chunks over 3 cores): the merge would read core 1's slot unwritten
    gap = {"total": 2, "ranges": {0: (0, 1), 1: (1, 1), 2: (1, 2)}, "tiles": {0: (0, 2)},
           "segs": [dict(core=0, tile=0, c0=0, c1=1, slot=0, whole=0), dict(core=2, tile=0, c0=1, c1=2, slot=2, whole=0)]}
    with pytest.raises(AssertionError):
        check(gap, [200], 3)


# ---- the three programs' kernels walked on the host (tt/tests/slab_qsa_split_walk.cpp) ---------------------------------------------------
import concurrent.futures  # noqa: E402
import sys  # noqa: E402

torch = pytest.importorskip("torch")
sys.path.insert(0, str(TT))
sys.path.insert(0, str(TT / "tests"))
from slab import indexer_stats as S  # noqa: E402
from slab import qsa as SQ  # noqa: E402
from slab import qsa_split as SS  # noqa: E402
from slab import qsa_stats as Q  # noqa: E402

TESTS = TT / "tests"
T, ROWS, TILES = 4352, 128, 4
FLAGS = ["-std=c++17", "-O0", "-g", "-Wall", "-Werror", "-Wno-unused-variable", "-Wno-unused-function",
         "-fsanitize=address,undefined", "-fno-sanitize-recover=all", f"-I{TESTS / 'qsa_host'}"]


def build_walk(out: Path, cores: int, blocks: bool) -> Path:
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("no g++ on this host")
    out.mkdir(parents=True, exist_ok=True)
    shape = SS.SplitShape(rows=ROWS, allocated=T, cores=cores, select="blocks" if blocks else "rows")
    defs = [f"-DQSA_QH=6", "-DQSA_SKT=4", f"-DQSA_ROWS={ROWS}", f"-DQSA_BLOCKS={T // 4}", f"-DQSA_CMAX={shape.cmax}",
            f"-DQSA_TILES={TILES}", f"-DQSA_CORES={cores}", f"-DQSA_IDX_BLOCKS={int(blocks)}"]
    units = [("slab_qsa_split_walk.cpp", []), ("slab_qsa_mark_host.cpp", ["-DQSA_NOC_INDEX=1"]),
             ("slab_qsa_split_reader_host.cpp", ["-DQSA_NOC_INDEX=1"]), ("slab_qsa_split_writer_host.cpp", ["-DQSA_NOC_INDEX=0"]),
             ("slab_qsa_merge_reader_host.cpp", ["-DQSA_NOC_INDEX=1"]), ("slab_qsa_merge_writer_host.cpp", ["-DQSA_NOC_INDEX=0"])]
    objs = []
    for i, (src, extra) in enumerate(units):
        obj = out / f"u{i}.o"
        r = subprocess.run([gxx, *FLAGS, *defs, *extra, "-c", str(TESTS / src), "-o", str(obj)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-3000:])
        objs.append(str(obj))
    exe = out / "walk"
    r = subprocess.run([gxx, *FLAGS, *objs, "-pthread", "-o", str(exe)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
    return exe


def walk(exe: Path, P: int, ids, cores: int, blocks: bool):
    shape = SS.SplitShape(rows=ROWS, allocated=T, cores=cores, select="blocks" if blocks else "rows")
    lines = [f"{T} {P} {ROWS}"] + [" ".join(map(str, row.tolist())) for row in ids]
    for name, pages in (("A", shape.mark_cb_pages()), ("B", shape.attend_cb_pages()), ("C", shape.merge_cb_pages())):
        lines += [f"cbs {name} {len(pages)}"] + [f"{i} {pg} {n}" for i, (pg, n) in sorted(pages.items())]
    r = subprocess.run([str(exe)], input="\n".join(lines) + "\n", capture_output=True, text=True)
    res = {"rc": r.returncode, "out": r.stdout[-3000:], "err": r.stderr[-3000:], "counts": {}, "segs": [], "chunks": set(), "merge": [],
           "outs": {}}
    for line in r.stdout.splitlines():
        f = line.split()
        if f[0] == "count":
            res["counts"][int(f[1])] = int(f[2])
        elif f[0] == "seg":
            res["segs"].append(tuple(map(int, f[1:])))
        elif f[0] == "chunk":
            res["chunks"].add((int(f[1]), int(f[2]), f[3], f[4]))
        elif f[0] == "merge":
            res["merge"].append((*map(int, f[1:7]), f[7]))
        elif f[0] == "out":
            res["outs"][int(f[1])] = (f[2], int(f[3]), int(f[4]))
    res["ok"] = r.returncode == 0 and r.stdout.strip().endswith("ok")
    return res


def one_program_chunks(tmp: Path, idx, P: int, blocks: bool):
    """The one-program kernel's reader on the same rows (tt/tests/slab_qsa_cb_harness.cpp): its per-tile, per-chunk hashes."""
    import test_slab_qsa_cb_walk as W
    exe = W.build(tmp, 6, 4, 0, blocks=blocks)
    res = W.walk_rows(exe, 6, 4, P, idx, select="blocks" if blocks else "rows")
    assert res["ok"], res["out"][-500:] + res["err"]
    return {(int(f[1]), int(f[2]), f[3], f[4]) for f in (line.split() for line in res["out"].splitlines()) if f and f[0] == "chunk"}


CASES = {"p0": (0, False), "far-rows": (4032, False), "far-blocks": (4032, True), "mid-blocks": (1000, True), "short": (300, False)}
# (case, cores) walked: every case on 3, 5 and 9 cores; "short" (tiles of 3 and 4 chunks, 14 chunks) also on 24 cores, more cores than
# chunks, where the old partition left idle cores between a tile's cores
WALKS = [(case, cores) for case in CASES for cores in (3, 5, 9)] + [("short", 24)]


def inputs(case):
    import test_slab_qsa_cb_walk as W
    P, blocks = CASES[case]
    if blocks:
        ids = W.block_ids(P, seed=11, stray=True)
        return P, ids, ids
    rows = Q.synthetic_indices(P, ROWS, ROWS - 20 if P else ROWS, blocks=512 if P else 512, seed=2, stray=T + 4096 if P else None)
    return P, rows, rows


@pytest.fixture(scope="module")
def walks(tmp_path_factory):
    root = tmp_path_factory.mktemp("qsa-split-walk")
    builds = sorted({(cores, CASES[case][1]) for case, cores in WALKS})
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        exes = dict(zip(builds, pool.map(lambda cb: build_walk(root / f"w{cb[0]}-{int(cb[1])}", *cb), builds)))
    out = {}
    for case, cores in WALKS:
        P, ids, _ = inputs(case)
        blocks = CASES[case][1]
        out[(case, cores)] = walk(exes[(cores, blocks)], P, ids, cores, blocks)
    out["one"] = {case: one_program_chunks(root / f"one-{case}", inputs(case)[1], CASES[case][0], CASES[case][1]) for case in CASES}
    return out


@pytest.mark.parametrize("case, cores", WALKS)
def test_the_split_programs_read_every_chunk_once_and_write_every_tile_once(walks, case, cores):
    res = walks[(case, cores)]
    assert res["ok"], res["out"][-800:] + res["err"]
    # the attend cores together took exactly the one-program kernel's chunks: the same keys and masks, each chunk once
    assert res["chunks"] == walks["one"][case]
    assert len(res["chunks"]) == sum(max(1, -(-k // CHUNK)) for k in res["counts"].values())
    # the segments are the partition of the mark program's counts
    K = [res["counts"][t] for t in range(TILES)]
    n = [max(1, -(-k // CHUNK)) for k in K]
    covered = {t: [] for t in range(TILES)}
    for k, t, c0, chunks, partial in res["segs"]:
        covered[t].append((c0, c0 + chunks, k, partial))
    for t in range(TILES):
        spans = covered[t]
        assert [c for c0, c1, *_ in spans for c in range(c0, c1)] == list(range(n[t]))
        split = len(spans) > 1
        assert all(p == int(split) for *_, p in spans)
        kind, tile, src = res["outs"][t]
        if split:                                            # merged: every segment's statistics and output read, slot k + t
            assert (kind, tile, src) == ("a11ce003", t, t)
            cores_t = [k for *_, k, _ in spans]
            for pass_ in (1, 2):
                got = [(s, tl, core) for tt, ps, s, cb, tl, core, kd in res["merge"] if tt == t and ps == pass_ and cb == SQ.CB["m_in"]]
                assert got == [(i, t, k) for i, k in enumerate(cores_t)]
            assert all(kd == "a11ce002" for tt, *_, kd in res["merge"] if tt == t)
        else:                                                # whole: the attend core's normalized rows, never merged
            assert (kind, tile, src) == ("a11ce001", t, spans[0][2])
            assert not [m for m in res["merge"] if m[0] == t]


def test_a_case_has_split_tiles_and_whole_ones(walks):
    """The walks cover both kinds: tiles one core holds whole and tiles merged from 2 or more segments."""
    kinds = {res["outs"][t][0] for key, res in walks.items() if key != "one" for t in range(TILES)}
    assert kinds == {"a11ce001", "a11ce003"}


# ---- the merge's numerics (qsa_stats.flash_split_model: the kernel's bf16 state, the merge as the merge compute does it) -----------------
def split_tile(n_chunks: int, seed: int, common: float = 0.0, gain: float = 1.0, heads: int = 2):
    """A tile's inputs as qsa-synthetic's (bf16 randn q and [V | K] rows; each row takes about 18% of the union's keys): `common` a
    direction q and K share (the MTP layer's large scores), `gain` the query's scale (0.3: the backbone's small scores)."""
    g = torch.Generator().manual_seed(seed)
    n = n_chunks * CHUNK
    q = torch.randn(heads, 32, Q.HEAD_DIM, generator=g)
    k = torch.randn(n, Q.HEAD_DIM, generator=g)
    v = torch.randn(n, Q.HEAD_DIM, generator=g)
    if common:
        u = torch.randn(Q.HEAD_DIM, generator=g)
        u = u / u.norm()
        q, k = q + common * u, k + common * u
    bf = lambda x: x.bfloat16().float()                      # noqa: E731
    take = torch.rand(32, n, generator=g) < 0.18
    take[:, -4:] = True
    return bf(q * gain), bf(k), bf(v), take


def tile_oracle(q, k, v, take):
    s = torch.einsum("hrd,kd->hrk", q.double(), k.double()) * Q.SCALE
    return torch.einsum("hrk,kd->hrd", torch.softmax(s.masked_fill(~take[None], -float("inf")), -1), v.double())


@pytest.mark.parametrize("case, kw", [("synthetic", {}), ("small", {"gain": 0.3}), ("common", {"common": 20.0})])
def test_the_merge_keeps_the_kernels_accuracy(case, kw):
    """Split into 2-4 segments and merged, a tile's rows are no further from the float64 oracle than the one-program kernel's (each segment
    accumulates fewer bf16 corrections; the merge corrects each once): within 5% of its rel, on the near-30K chunk count and a short one;
    the merge's bf16 accumulation against an fp32 one within 0.002 rel."""
    for n_chunks, seed in ((24, 1), (96, 2)):
        q, k, v, take = split_tile(n_chunks, seed, **kw)
        want = tile_oracle(q, k, v, take)
        one = Q.stats(Q.flash_split_model(q, k, v, take, [0, n_chunks]), want)["rel"]
        for parts in (2, 3, 4):
            bounds = [round(i * n_chunks / parts) for i in range(parts + 1)]
            split = Q.stats(Q.flash_split_model(q, k, v, take, bounds), want)["rel"]
            fp32 = Q.stats(Q.flash_split_model(q, k, v, take, bounds, merge_bf16=False), want)["rel"]
            assert split <= one * 1.05, (case, n_chunks, parts, split, one)
            assert abs(split - fp32) <= 0.002, (case, n_chunks, parts, split, fp32)


def test_poison_fills_every_partial_slot_before_the_attend_and_serving_never_poisons():
    """--qsa-split-poison (checks only): SlabQsaSplit.run(poison=True) writes NaN into the partial outputs and statistics, every chip, the
    buffers' own shapes, before the mark, attend and merge programs; run() without it (serving: tt/slab/qsa.py attention_rows) writes
    nothing."""
    import types
    log = []
    fake = types.SimpleNamespace(
        DRAM_MEMORY_CONFIG="dram", TILE_LAYOUT="tile", bfloat16="bf16", Shape=list,
        ShardTensorToMesh=lambda mesh, dim: ("shard", dim),
        from_torch=lambda t, dtype, layout, mesh_mapper: ("host", tuple(t.shape), bool(torch.isnan(t.float()).all()), layout, mesh_mapper),
        copy_host_to_device_tensor=lambda host, dev: log.append(("copy", host, dev)),
        allocate_tensor_on_device=lambda shape, dtype, layout, mesh, mem: ("out", tuple(shape)),
        generic_op=lambda tensors, program: log.append(("op", program)),
        deallocate=lambda t: log.append(("free", t)))
    part_o = types.SimpleNamespace(shape=(1, 1, 174 * 6 * 32, 256), name="part_o")
    part_ml = types.SimpleNamespace(shape=(1, 1, 174 * 12 * 32, 32), name="part_ml")
    me = types.SimpleNamespace(ttnn=fake, mesh=types.SimpleNamespace(get_num_devices=lambda: 4), shape=types.SimpleNamespace(rows=512),
                               buffers=lambda: ("lst", "counts", part_o, part_ml),
                               mark_program=lambda *a: "mark", attend_program=lambda *a: "attend", merge_program=lambda *a: "merge")
    me.poison = lambda o, ml: SS.SlabQsaSplit.poison(me, o, ml)
    SS.SlabQsaSplit.run(me, "q", "idx", "cache", poison=True)
    assert [e[0] for e in log[:2]] == ["copy", "copy"] and [e[1] for e in log if e[0] == "op"] == ["mark", "attend", "merge"]
    for (_, host, dev), want in zip(log[:2], (part_o, part_ml)):
        assert dev is want and host == ("host", (4, *want.shape[1:]), True, "tile", ("shard", 0))
    log.clear()
    SS.SlabQsaSplit.run(me, "q", "idx", "cache")
    assert not [e for e in log if e[0] == "copy"] and [e[1] for e in log if e[0] == "op"] == ["mark", "attend", "merge"]
