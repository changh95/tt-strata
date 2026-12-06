"""P1 RP3b step (b) without a device (docs/tt/prefill-rp3b-indexer.md §7): the indexer's data-movement kernels compiled and run on the
host (tt/tests/idx_host/ stands in for the dataflow API; tt/tests/slab_idx_harness.cpp; AddressSanitizer and guard pages on):
- kernels/idx_expand.cpp gives tt/slab/indexer_stats.py closed_form's rows (= the demo's chain at every position) for slabs at the
  context's start (fewer than 512 complete blocks), across the 512-block turn and deep, with the rows split over cores as
  tt/slab/indexer.py expand_rows splits them (cores with no rows included);
- kernels/idx_merge_reader.cpp hands the demo's merge compute, for every (row, chunk) unit, the four heads' chunks in head order and
  the mask the demo's slab_block_mask gives (hidden 0xFF7F at or past the row's complete blocks, the valid bits before them), read from
  the column tile's column 0 only, for the q512 (rows of blocks + 32) and q32 (rows of blocks) score widths;
- the program descriptors' shapes (tt/slab/indexer.py merge_program / expand_program on stand-ins of the demo's helper module).
Device-free."""
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
from slab import indexer as IX  # noqa: E402
from slab import indexer_stats as XS  # noqa: E402

TESTS = TT / "tests"
FLAGS = ["-std=c++17", "-O0", "-g", "-Wall", "-Werror", "-Wno-unused-variable", "-Wno-unused-function",
         "-fsanitize=address,undefined", "-fno-sanitize-recover=all", f"-I{TESTS / 'idx_host'}"]


def build(out: Path, kind: str, defs: list) -> Path:
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("no g++ on this host")
    out.mkdir(parents=True, exist_ok=True)
    kernel = {"expand": TESTS / "slab_idx_expand_host.cpp", "merge": TESTS / "slab_idx_merge_host.cpp"}[kind]
    flags = [*FLAGS, f"-DIDX_KERNEL_{kind.upper()}", *defs]
    objs = []
    for i, src in enumerate((TESTS / "slab_idx_harness.cpp", kernel)):
        obj = out / f"u{i}.o"
        r = subprocess.run(["g++", *flags, "-c", str(src), "-o", str(obj)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-3000:])
        objs.append(str(obj))
    exe = out / kind
    r = subprocess.run(["g++", *flags, *objs, "-o", str(exe)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
    return exe


def run(exe: Path, text: str) -> list:
    r = subprocess.run([str(exe)], input=text, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, (r.stdout[-500:], r.stderr[-2000:])
    return r.stdout.splitlines()


@pytest.fixture(scope="module")
def expand_exe(tmp_path_factory):
    return build(tmp_path_factory.mktemp("expand"), "expand", ["-DIDX_SCRATCH_CB=0"])


@pytest.mark.parametrize("rows, P, cores", [(96, 0, 3), (64, 1536, 7), (40, 30208, 1), (8, 262136, 11), (33, 2044, 2)])
def test_the_expansion_kernel_writes_the_closed_form(expand_exe, rows, P, cores):
    """Rows at P = 0 (no complete block for the first 3 rows), across complete = 512 (P 1536 + rows 0..63 and P 2044), deep, and the
    context's end; ids anywhere in 16 bits; a core count above the rows leaves cores without rows (they must write nothing)."""
    g = torch.Generator().manual_seed(rows + P)
    ids = torch.randint(0, 1 << 16, (rows, 512), generator=g, dtype=torch.int64)
    text = f"{rows} {P} {cores}\n" + "\n".join(" ".join(str(int(v)) for v in row) for row in ids) + "\n"
    out = torch.tensor([[int(v) for v in line.split()] for line in run(expand_exe, text)], dtype=torch.int64)
    want = XS.closed_form(ids, XS.positions(P, rows))
    assert out.shape == want.shape and torch.equal(out, want)


def column_tiles(complete: torch.Tensor, g) -> torch.Tensor:
    """A UINT32 TILE column [rows, 1] (rows padded to whole tiles): row r's count at face (r % 32 // 16) * 2, element (r % 16) * 16 of
    tile r // 32; every other word random (only column 0 may be read)."""
    tiles = (complete.numel() + 31) // 32
    out = torch.randint(0, 1 << 20, (tiles, 1024), generator=g, dtype=torch.int64)
    for r, c in enumerate(complete.tolist()):
        out[r // 32, (r % 32 // 16) * 2 * 256 + (r % 16) * 16] = c
    return out


@pytest.mark.parametrize("extra", [32, 0], ids=["q512 width", "q32 width"])
def test_the_merge_reader_hands_the_heads_in_order_and_the_demos_mask(tmp_path, extra):
    rows, blocks, chunks, cores, valid = 64, 2048, 2, 3, 0x8000
    width = blocks + extra
    exe = build(tmp_path / "merge", "merge", [f"-DIDX_CHUNKS={chunks}", f"-DIDX_HEAD_ROW_BYTES={width * 2}", f"-DIDX_VALID_BITS={valid}"])
    g = torch.Generator().manual_seed(extra)
    heads = torch.randint(0, 1 << 16, (4, rows, width), generator=g, dtype=torch.int64)
    complete = torch.tensor([[0, 1, 1023, 1024, 1025, 1500, 2047, 2048, 3000][r % 9] for r in range(rows)], dtype=torch.int64)
    text = (f"{rows} {blocks} {width} {chunks} {cores}\n" + "\n".join(" ".join(str(int(v)) for v in heads[h, r])
                                                                     for h in range(4) for r in range(rows)) + "\n"
            + "\n".join(" ".join(str(int(v)) for v in t) for t in column_tiles(complete, g)) + "\n")
    lines = run(exe, text)
    assert len(lines) == rows * chunks * 6
    for u in range(rows * chunks):
        head = lines[6 * u].split()
        r, c = int(head[1]), int(head[2])
        assert (int(head[0]), r, c) == (u, u // chunks, u % chunks)
        for h in range(4):
            got = torch.tensor([int(v) for v in lines[6 * u + 1 + h].split()], dtype=torch.int64)
            assert torch.equal(got, heads[h, r, c * 1024:(c + 1) * 1024]), (u, h)
        mask = torch.tensor([int(v) for v in lines[6 * u + 5].split()], dtype=torch.int64)
        b = torch.arange(c * 1024, (c + 1) * 1024)
        want = torch.where(b >= complete[r], torch.tensor(IX.MASK_HIDDEN_BITS), torch.tensor(valid))
        assert torch.equal(mask, want), (u, int(complete[r]))


class FakeFp:
    """The demo's fused/program.py helpers the descriptors use, recording what they are given."""
    TILE_BYTES = {"bf16": 2048, "u32": 4096}

    def split_work(self, units, mesh):
        cores = min(units, 110)
        base, extra = divmod(units, cores)
        out, start = [], 0
        for i in range(cores):
            n = base + (1 if i < extra else 0)
            out.append(SimpleNamespace(core=(i // 10, i % 10), start=start, count=n))
            start += n
        return out

    def core_rectangle(self, work, mesh):
        return "cores"

    def cb_descriptor(self, index, dtype, page, pages, cores):
        return ("cb", index, dtype, page, pages)

    def _k(self, kind, source, cores, cta, rt, named=(), **kw):
        return SimpleNamespace(kind=kind, source=source, rt=rt, named=dict(named), kw=kw)

    def reader_kernel(self, source, cores, cta, rt, defines=(), named=()):
        return self._k("reader", source, cores, cta, rt, named)

    def writer_kernel(self, source, cores, cta, rt, defines=(), named=()):
        return self._k("writer", source, cores, cta, rt, named)

    def compute_kernel(self, source, cores, cta, rt, **kw):
        return self._k("compute", source, cores, cta, rt, **kw)

    def program_descriptor(self, kernels, cbs=()):
        return SimpleNamespace(kernels=kernels, cbs=cbs)


def test_the_programs_cover_every_unit_and_row_once():
    fp = FakeFp()
    tt = SimpleNamespace(bfloat16="bf16", uint32="u32")
    qb = SimpleNamespace(SCORE_MERGE={"compute": "demo/score_merge_compute.cpp"})
    pd = IX.merge_program(tt, fp, qb, [10, 20, 30, 40], 50, 60, 8224, 8192, None)
    reader, compute, writer = pd.kernels
    assert reader.named == {"chunks": 8, "head_row_bytes": 16448, "valid_bits": IX.MASK_VALID_BITS}
    assert writer.named == {"chunks": 8, "out_row_bytes": 16384} and compute.source == "demo/score_merge_compute.cpp"
    assert compute.kw == {"fp32_dest": False}                   # the demo's score_merge_rows config (HiFi4, approx off: the defaults)
    spans = [(a[5], a[6]) for _, a in reader.rt]
    assert sorted(spans) == spans and spans[0][0] == 0 and sum(n for _, n in spans) == 512 * 8
    assert all(a[:5] == [10, 20, 30, 40, 50] for _, a in reader.rt) and [a[1:] for _, a in writer.rt] == [list(s) for s in spans]
    assert ("cb", 0, "bf16", 2048, 8) in pd.cbs and ("cb", 4, "u32", 4096, 1) in pd.cbs and ("cb", 16, "bf16", 2048, 2) in pd.cbs
    for rows in (2048, 1024, 512, 100):
        pd = IX.expand_program(tt, fp, 1, 2, 3, rows, None)
        first, second = pd.kernels
        assert first.named == {"scratch_cb": 0} and second.named == {"scratch_cb": 1}
        got = sorted(r for k in (first, second) for _, a in k.rt for r in range(a[3], a[3] + a[4]))
        assert got == list(range(rows)) and all(a[:3] == [1, 2, 3] for k in (first, second) for _, a in k.rt)
        assert all(c[3] == IX.EXPAND_SCRATCH for c in pd.cbs)
