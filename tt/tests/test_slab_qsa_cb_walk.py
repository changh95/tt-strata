"""Every circular buffer the slab QSA kernels share, walked on the host for each timing probe and CB depth (P1 RP3a; tt/slab/qsa.py
PROBE_*, KV_DEPTHS). The real reader and writer kernels compile on the host (tt/tests/qsa_host/ stands in for tt-metal's dataflow API) and
run on their own threads next to the compute (the real pass-through, kernels/qsa_pass.hpp, for probe bit 4; the full path's page traffic
otherwise), through ring CBs of tt/slab/qsa.py's sizes with tt-metal's rules (slab_qsa_cb_harness.cpp). For every probe, shape and depth,
on a slab at 0 and a far one with padding rows and a stray id: nothing hangs (no state where every thread waits), no reserve or wait
exceeds its CB or straddles its end, every exchanged CB drains, the chunk counts are the full kernel's (one per item for bit 8; the
union left empty for bit 16), and nothing writes past the scratch, a CB or a tensor (each sits below a PROT_NONE page; AddressSanitizer
on). A writer that drops a page under a probe, and a ring that is not whole chunks, are caught (negative controls). The blocks select
(docs/tt/prefill-rp3-qsa.md §8): the reader on block ids and the position gives the compute the same chunk counts, gathered rows and
mask tiles as on the ids' expanded rows, in its own scratch layout. Device-free."""
import concurrent.futures
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
from slab import indexer_stats as S  # noqa: E402
from slab import qsa as SQ  # noqa: E402
from slab import qsa_stats as Q  # noqa: E402

TESTS = TT / "tests"
T, ROWS = 4352, 128
CASES = {"p0": (0, ROWS, 512, None), "far": (4096, 100, 64, T + 4096)}       # P, real rows, blocks a row, a stray id past the cache
CONFIGS = ([(6, 4, p, 2) for p in (0, 1, 2, 3, 4, 6, 7, 8, 15, 16, 24, 31)] + [(6, 4, p, 3) for p in (0, 4)]
           + [(3, 2, p, 2) for p in (0, 4, 31)])
FLAGS = ["-std=c++17", "-O0", "-g", "-Wall", "-Werror", "-Wno-unused-variable", "-Wno-unused-function",
         "-fsanitize=address,undefined", "-fno-sanitize-recover=all", f"-I{TESTS / 'qsa_host'}"]


def build(out: Path, qh: int, skt: int, probe: int, writer_src: Path | None = None, blocks: bool = False) -> Path:
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("no g++ on this host")
    out.mkdir(parents=True, exist_ok=True)
    defs = [f"-DQSA_QH={qh}", f"-DQSA_SKT={skt}", f"-DQSA_ROWS={ROWS}", f"-DQSA_BLOCKS={T // 4}", f"-DQSA_PROBE={probe}",
            f"-DQSA_IDX_BLOCKS={int(blocks)}"]
    units = [(TESTS / "slab_qsa_cb_harness.cpp", []), (TESTS / "slab_qsa_cb_reader.cpp", ["-DQSA_NOC_INDEX=1"]),
             (writer_src or TESTS / "slab_qsa_cb_writer.cpp", ["-DQSA_NOC_INDEX=0"])]
    objs = []
    for i, (src, extra) in enumerate(units):
        obj = out / f"u{i}.o"
        r = subprocess.run([gxx, *FLAGS, *defs, *extra, "-c", str(src), "-o", str(obj)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-3000:])
        objs.append(str(obj))
    exe = out / "walk"
    r = subprocess.run([gxx, *FLAGS, *objs, "-pthread", "-o", str(exe)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
    return exe


def walk(exe: Path, qh: int, skt: int, case: str, kvd: int = 2, scratch_short: int = 0, kv_extra: int = 0):
    P, real, blocks, stray = CASES[case]
    idx = Q.synthetic_indices(P, ROWS, real, blocks=blocks, seed=1, stray=stray)
    return walk_rows(exe, qh, skt, P, idx, kvd=kvd, scratch_short=scratch_short, kv_extra=kv_extra)


def walk_rows(exe: Path, qh: int, skt: int, P: int, idx, kvd: int = 2, scratch_short: int = 0, kv_extra: int = 0, select: str = "rows"):
    """One walk on given rows: index rows [ROWS, 2080], or block ids [ROWS, 512] for the blocks select (the exe built with blocks)."""
    cbs = SQ.QsaShape(rows=ROWS, allocated=T, qh=qh, skt=skt, kvd=kvd, select=select).cb_pages()
    page, pages = cbs[SQ.CB["scratch"]]
    cbs[SQ.CB["scratch"]] = (page - scratch_short, pages)
    page, pages = cbs[SQ.CB["kv_rm"]]
    cbs[SQ.CB["kv_rm"]] = (page, pages + kv_extra)
    lines = [f"{T} {P} {ROWS}"] + [" ".join(map(str, row.tolist())) for row in idx]
    lines += [f"cbs {len(cbs)}"] + [f"{i} {pg} {n}" for i, (pg, n) in sorted(cbs.items())]
    r = subprocess.run([str(exe)], input="\n".join(lines) + "\n", capture_output=True, text=True)
    res = {"rc": r.returncode, "out": r.stdout, "err": r.stderr[-2000:], "cb": {}}
    for line in r.stdout.splitlines():
        f = line.split()
        if f and f[0] == "ctrl":
            res["ctrl"] = [int(v) for v in f[1:]]
        elif f and f[0] == "cb":
            res["cb"][int(f[1])] = (int(f[2]), int(f[3]))
        elif f and f[0] == "hash":
            res["hash"] = (f[2], f[4])
    res["ok"] = r.returncode == 0 and r.stdout.strip().endswith("ok")
    return res


@pytest.fixture(scope="module")
def walks(tmp_path_factory):
    root = tmp_path_factory.mktemp("qsa-cb-walk")
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        exes = dict(zip(CONFIGS, pool.map(lambda c: build(root / f"{c[0]}-{c[1]}-{c[2]}-{c[3]}", *c[:3]), CONFIGS)))
    return {(c, case): walk(exe, c[0], c[1], case, kvd=c[3]) for c, exe in exes.items() for case in CASES}


@pytest.mark.parametrize("config", CONFIGS, ids=[f"{q}:{s}:p{p}:d{d}" for q, s, p, d in CONFIGS])
@pytest.mark.parametrize("case", list(CASES))
def test_every_probe_keeps_every_handshake(walks, config, case):
    qh, skt, probe, kvd = config
    res = walks[(config, case)]
    assert res["ok"], res["out"][-500:] + res["err"]
    full = walks[((qh, skt, 0, 2), case)]
    items = ROWS // 32 * (6 // qh)
    assert len(res["ctrl"]) == items
    one = probe & (SQ.PROBE_ONE_CHUNK | SQ.PROBE_NO_MARK)
    assert res["ctrl"] == ([1] * items if one else full["ctrl"])
    chunks = sum(res["ctrl"])
    cb = res["cb"]
    assert cb[SQ.CB["kv_rm"]] == (chunks * skt * 32,) * 2 and cb[SQ.CB["mask"]] == (chunks * skt,) * 2
    assert cb[SQ.CB["q"]] == (items * qh * SQ.DHT,) * 2 and cb[SQ.CB["out"]] == (items * qh * SQ.DHT,) * 2
    assert cb[SQ.CB["ctrl"]] == (items, items) and cb[SQ.CB["scale"]] == (1, 0) and cb[SQ.CB["col_identity"]] == (1, 0)
    assert cb[SQ.CB["cols"]] == (chunks, chunks) and cb[SQ.CB["wscratch"]] == (0, 0)


def test_the_far_case_has_padding_an_empty_tile_and_real_unions(walks):
    ctrl = walks[((6, 4, 0, 2), "far")]["ctrl"]
    assert len(ctrl) == 4 and min(ctrl[:3]) > 10 and ctrl[3] >= 1                 # the last tile: 4 real rows and padding


def test_a_scratch_one_unit_short_faults(tmp_path):
    """The scratch layout (qsa_reader.cpp S_*) against tt/slab/qsa.py's size: 64 bytes less and the reader writes into the guard page."""
    exe = build(tmp_path / "short", 6, 4, 0)
    assert walk(exe, 6, 4, "far")["ok"]
    assert not walk(exe, 6, 4, "far", scratch_short=64)["ok"]


def test_a_writer_that_drops_a_page_under_a_probe_is_caught(tmp_path):
    """Negative control: a writer whose mask push sits inside the probe's `if` leaves the compute waiting: the walk names a hang."""
    src = (TT / "slab" / "kernels" / "qsa_writer.cpp").read_text()
    a = "            cb_push_back(cb_mask, Skt);\n"
    assert src.count(a) == 1
    kdir = tmp_path / "k"
    shutil.copytree(TT / "slab" / "kernels", kdir)
    (kdir / "qsa_writer.cpp").write_text(src.replace(a, "            if constexpr (kMasks) {\n    " + a + "            }\n"))
    wrapper = tmp_path / "writer_bad.cpp"
    wrapper.write_text(f'#define kernel_main qsa_writer_main\n#include "{kdir / "qsa_writer.cpp"}"\n')
    bad = walk(build(tmp_path / "bad", 6, 4, SQ.PROBE_NO_MASKS, wrapper), 6, 4, "far")
    assert bad["ok"] is False and "hang" in bad["out"]
    assert walk(build(tmp_path / "ok0", 6, 4, 0, wrapper), 6, 4, "far")["ok"]          # without the probe it still balances


def test_a_ring_that_is_not_whole_chunks_is_caught(tmp_path):
    """Negative control: cb_kv_rm one row group longer than whole chunks: a chunk's reserve would straddle the ring's end."""
    exe = build(tmp_path / "ring", 6, 4, 0)
    bad = walk(exe, 6, 4, "far", kv_extra=32)
    assert bad["ok"] is False and "straddles" in bad["out"]


# ---- the blocks select (docs/tt/prefill-rp3-qsa.md §8) ----------------------------------------------------------------------------------
def block_ids(P: int, seed: int, stray: bool):
    """Top-k-like block ids [ROWS, 512] for a slab at P: row j's first min(complete, 512) ids distinct complete blocks in random order
    (all of them below 512), the rest junk the reader must not read (ids past the cache); `stray` puts ids past the cache among the
    read ones of a few rows (the reader passes them over, as mark_row passes over their expanded ids)."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(T // 4, 1 << 20, (ROWS, S.TOPK), generator=g)
    for j in range(ROWS):
        complete = (P + j + 1) >> 2
        n = min(complete, S.TOPK)
        ids[j, :n] = torch.randperm(complete, generator=g)[:n]
        if stray and j % 37 == 5 and n > 3:
            ids[j, 2] = T // 4 + 3
    return ids


BLOCK_CASES = {"p0": (0, False), "mid": (1000, True), "far": (4096 - ROWS + 64, True)}   # far: complete >= 512 from row 0 on
BLOCK_CONFIGS = [(6, 4), (3, 2)]


@pytest.fixture(scope="module")
def block_walks(tmp_path_factory):
    root = tmp_path_factory.mktemp("qsa-cb-blocks")
    jobs = [(qh, skt, blocks) for qh, skt in BLOCK_CONFIGS for blocks in (False, True)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        exes = dict(zip(jobs, pool.map(lambda j: build(root / f"{j[0]}-{j[1]}-{int(j[2])}", j[0], j[1], 0, blocks=j[2]), jobs)))
    out = {}
    for case, (P, stray) in BLOCK_CASES.items():
        ids = block_ids(P, seed=3, stray=stray)
        rows = S.closed_form(ids, S.positions(P, ROWS))
        for qh, skt in BLOCK_CONFIGS:
            out[(qh, skt, case)] = (walk_rows(exes[(qh, skt, False)], qh, skt, P, rows),
                                    walk_rows(exes[(qh, skt, True)], qh, skt, P, ids, select="blocks"))
    return out


@pytest.mark.parametrize("config", BLOCK_CONFIGS, ids=[f"{q}:{s}" for q, s in BLOCK_CONFIGS])
@pytest.mark.parametrize("case", list(BLOCK_CASES))
def test_the_blocks_select_feeds_the_compute_what_the_index_rows_do(block_walks, config, case):
    rows, blocks = block_walks[(*config, case)]
    assert rows["ok"], rows["out"][-500:] + rows["err"]
    assert blocks["ok"], blocks["out"][-500:] + blocks["err"]
    assert blocks["ctrl"] == rows["ctrl"] and blocks["cb"] == rows["cb"]
    assert blocks["hash"] == rows["hash"]                 # the same gathered rows and mask tiles, in the same order
    if case != "p0":                                      # real unions: more than one chunk an item (p0's 128 rows fit one 6:4 chunk)
        assert sum(rows["ctrl"]) > len(rows["ctrl"])


def test_the_blocks_select_scratch_is_its_own_layout(tmp_path):
    """The blocks select's scratch (two 2 KB id rows and the position's 64 bytes) against tt/slab/qsa.py: 64 bytes less and the reader
    writes into the guard page; the rows layout's size would not do either way (it is larger: no test needed)."""
    exe = build(tmp_path / "b", 6, 4, 0, blocks=True)
    P = 1000
    ids = block_ids(P, seed=5, stray=False)
    assert walk_rows(exe, 6, 4, P, ids, select="blocks")["ok"]
    assert not walk_rows(exe, 6, 4, P, ids, select="blocks", scratch_short=64)["ok"]
    sizes = {sel: SQ.QsaShape(rows=ROWS, allocated=T, select=sel).cb_pages()[SQ.CB["scratch"]][0] for sel in SQ.SELECTS}
    assert sizes["rows"] - sizes["blocks"] == 2 * (SQ.IDX_CAP - SQ.TOPK) * 4 - SQ.POS_BYTES


def test_the_walks_hash_sees_one_block_changed(tmp_path):
    """Negative control: one row's one block id changed to a complete block no row of its tile picks (the tile's base unchanged: the
    block is below every row's position) adds that block's keys: the gathered rows' hash changes."""
    exe = build(tmp_path / "h", 6, 4, 0, blocks=True)
    P = BLOCK_CASES["far"][0]                                              # 512 of about 1,010 complete blocks a row
    ids = block_ids(P, seed=5, stray=False)
    g = torch.Generator().manual_seed(9)
    for j in range(32):                                                    # tile 0's rows: block 77 picked by none
        perm = torch.randperm((P + j + 1) >> 2, generator=g)
        ids[j] = perm[perm != 77][:S.TOPK]
    base = walk_rows(exe, 6, 4, P, ids, select="blocks")
    ids[5, 0] = 77
    changed = walk_rows(exe, 6, 4, P, ids, select="blocks")
    assert base["ok"] and changed["ok"] and changed["hash"][0] != base["hash"][0]
