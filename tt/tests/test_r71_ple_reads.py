"""P1 R7.1(a), incident 2026-12-03 (2): the verify step's PLE conv rows into the NR-row views (streamer_reader.cpp ple_stream), CPU only.
A DRAM read must keep its source's offset mod NOC_DRAM_READ_ALIGNMENT_BYTES = 64 (noc_parameters.h:379, sanitize.h:746): the reader
reads row u's whole 64 B tile to byte 64 u of its tiny tile, then moves 32 B chunk 2 u + h to h NR + u. Emulated on bytes here against
fn_hcb's tiny tile layout (Vec.put: face row h NR + u = row u's half h)."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "resident"))
import fn_hcb as HB  # noqa: E402

SLICE = 20  # (kHcSlice: a chip's hidden tiles of a branch)


def _fill_views(rows: torch.Tensor, nr: int):
    """the reader's fill of one (b, d): rows [nr, SLICE, 32] (bf16 bits as int16) -> the kHcRV views' bytes, and its DRAM reads"""
    tpv, rv = 32 // nr, HB.r_views(nr)
    tile_b = 64 * nr  # (kTileBytes)
    views = torch.zeros(rv, 2048, dtype=torch.uint8)
    reads = []
    for w in range(rv):
        used = min(SLICE - w * tpv, tpv)  # (ple_used)
        for u in range(nr):
            for jj in range(used):
                j = w * tpv + jj
                src, dst = j * 64, jj * tile_b + u * 64  # (the ring row's page is 2048 B aligned; a view 2048 B in the ring entry)
                reads.append((src, dst))
                views[w, dst: dst + 64] = rows[u, j].view(torch.uint8)
        for jj in range(used):  # (after the barrier: chunk 2 u + h -> h nr + u)
            c = views[w, jj * tile_b: (jj + 1) * tile_b].clone().view(2 * nr, 32)
            p = views[w, jj * tile_b: (jj + 1) * tile_b].view(2 * nr, 32)
            for u in range(nr):
                for h in range(2):
                    p[h * nr + u] = c[2 * u + h]
    return views, reads


@pytest.mark.parametrize("nr", (2, 4))
def test_the_conv_rows_land_in_the_tiny_tile_layout(nr):
    g = torch.Generator().manual_seed(nr)
    rows = torch.randint(-32768, 32767, (nr, SLICE, 32), generator=g, dtype=torch.int16)
    views, reads = _fill_views(rows, nr)
    vec = HB.Vec(HB.r_views(nr), nr)
    for j in range(SLICE):
        vec.put(j, rows[:, j].to(torch.float32))
    want = vec.fr.to(torch.int16).view(-1, 16)  # (face rows of 16 values: 32 B each)
    got = views.view(torch.int16).view(-1, 16)
    assert torch.equal(got, want)  # (the tails, tiny tiles SLICE .., stay zero in both)


@pytest.mark.parametrize("nr", (2, 4))
def test_every_dram_read_keeps_its_offset_mod_64(nr):
    _, reads = _fill_views(torch.zeros(nr, SLICE, 32, dtype=torch.int16), nr)
    assert reads and all(s % 64 == d % 64 for s, d in reads)
    # (the halves the kernel read before the fix: half h of row u to face row h nr + u, 32 B, broke it for u + h odd)
    tile_b = 64 * nr
    old = [(j * 64 + 32 * h, j * tile_b + (h * nr + u) * 32) for j in range(4) for u in range(nr) for h in range(2)]
    assert any(s % 64 != d % 64 for s, d in old)
