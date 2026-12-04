"""Device-free: the 2-row post-op's rv_i written by the pack thread (streamer_compute.cpp hc_post_rows, P1 R7) is bit for bit what the SFPU
path left: the Ind_{h,u} tiny tiles (streamer_reader.cpp: ones at row 0's columns R of half h with R mod NR = u) scaled by r_u,b and
summed in fp32, packed; and it is fn_hcb.post_rows' S rows (the spec): every T-view row that S uses gets r of its user and branch."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resident"))


def _halves(nr):
    return -(-6 // (8 // nr))


def _views(nr):
    return -(-4 * _halves(nr) // 2)


def _ind(h, u, nr):
    """row 0 of Ind_{h,u} (bf16 ones): the reader's r16[kHcIndPage .. (2 u + col / 16) ..] = 1 where col mod NR = u"""
    return torch.tensor([1.0 if c // 16 == h and c % nr == u else 0.0 for c in range(32)], dtype=torch.float32)


def _sfpu(i, r, nr):
    """the replaced path: the view's terms in the kernel's order (h, then u), each Ind_{h,u} . r[4 u + b], summed from the first"""
    terms = []
    for h in range(2):
        blk = 2 * i + h
        if blk >= 4 * _halves(nr):
            continue
        for u in range(nr):
            terms.append(_ind(h, u, nr) * r[4 * u + blk // _halves(nr)])
    acc = terms[0].clone()
    for t in terms[1:]:
        acc = acc + t
    return acc


def _pack_thread(i, r, nr):
    """the kernel's words: r[4 (R mod NR) + (2 i + R / 16) / kHcHalves], 0 past the half blocks"""
    out = torch.zeros(32, dtype=torch.float32)
    for R in range(32):
        blk = 2 * i + R // 16
        if blk < 4 * _halves(nr):
            out[R] = r[4 * (R % nr) + blk // _halves(nr)]
    return out


@pytest.mark.parametrize("nr", [2])
def test_the_pack_threads_rv_is_the_sfpu_paths_bit_for_bit(nr):
    g = torch.Generator().manual_seed(7)
    for _ in range(50):
        ss = torch.rand(4 * nr, generator=g, dtype=torch.float64) * 10 ** torch.randint(-6, 6, (4 * nr,), generator=g)
        r = torch.rsqrt(ss.float() / 2560 + 1e-6)  # (r > 0, fp32: the post-op's r_u,b)
        for i in range(_views(nr)):
            a, b = _sfpu(i, r, nr), _pack_thread(i, r, nr)
            assert torch.equal(a.view(torch.int32), b.view(torch.int32)), (i, a, b)


@pytest.mark.parametrize("nr", [2])
def test_the_rows_s_uses_get_their_users_and_branchs_r(nr):
    """fn_hcb.post_rows: S[o_row, t_row(b, t, u)] = r_u,b — every T-view row S reads carries r of its (u, b) in the pack thread's words"""
    import fn_hcb as B
    r = torch.arange(1, 4 * nr + 1, dtype=torch.float32)  # (distinct values: a wrong (u, b) shows)
    for b in range(4):
        for t in range(11):
            for u in range(nr):
                v, row = B.t_row(b, t, u, nr)
                assert _pack_thread(v, r, nr)[row] == r[4 * u + b], (b, t, u, v, row)


def test_the_mirrors_are_the_kernels():
    """the mirrors above are the sources': the reader's Ind ones and the compute's words"""
    k = Path(__file__).resolve().parents[1] / "resident" / "qwen36_resident" / "kernels"
    reader = " ".join((k / "streamer_reader.cpp").read_text().split())
    assert ("if (col % kNR == u) { r16[kHcOnesPage * 1024 + tiny_at(u, col)] = 0x3f80;" in reader
            and "r16[kHcIndPage * 1024 + (2 * u + col / 16) * 32 * kNR + tiny_at(0, col)] = 0x3f80;" in reader)
    comp = " ".join((k / "streamer_compute.cpp").read_text().split())
    assert ("const uint32_t blk = 2 * (i0 + k) + R / 16; p[(R / 16) * 256 + R % 16] = blk < 4 * kHcHalves ? "
            "r[4 * (R % kNR) + blk / kHcHalves] : 0u;") in comp
    assert "copy_tile(cb_hc_r16t, kHcIndPage" not in comp  # (the SFPU path is gone)
