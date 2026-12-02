"""tt/resident/fn_ple.py (P1 R2 D3): the PLE's device decomposition, its ring of conv rows, the column split (CPU only)."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "resident"))
import fn_hc  # noqa: E402
import fn_ple  # noqa: E402


def test_the_ring_holds_each_token_at_its_position_mod_9_and_reads_before_it_writes():
    ring = torch.full((9,), -1.0)
    for t in range(40):
        (r9, r6, r3), w = fn_ple.ring_slots(t)
        if t >= 9:
            assert (ring[r9], ring[r6], ring[r3]) == (t - 9, t - 6, t - 3)
        assert r9 == w  # (token t - 9's slot is token t's: read first, then written)
        ring[w] = t


def test_the_handoff_places_the_prefills_last_rows_where_the_ring_reads_them():
    for P in (9, 10, 17, 40, 262143):
        rows = torch.arange(P - 9, P, dtype=torch.float32)         # (row i = token P - 9 + i)
        ring = fn_ple.handoff_ring(rows, P)
        (r9, r6, r3), _ = fn_ple.ring_slots(P)
        assert (ring[r9], ring[r6], ring[r3]) == (P - 9, P - 6, P - 3)


def test_the_column_split_covers_every_column_once():
    ks, vs = fn_ple.k_split(), fn_ple.v_split()
    assert len(ks) == len(vs) == 32
    for b in range(4):
        tiles = sorted(j for bb, js in ks if bb == b for j in js)
        assert tiles == list(range(20))
    assert sorted(j for js in vs for j in js) == list(range(20))
    assert max(len(js) for _, js in ks) + max(len(js) for js in vs) <= 4


def _pw(seed):
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    return dict(key=fn_hc.bfp8_kn(rn(2560, 4 * 2560) / 50), value=fn_hc.bfp8_kn(rn(2560, 2560) / 50), nk=0.1 * rn(4, 2560),
                nq=0.1 * rn(4, 2560), nc=0.1 * rn(4, 2560), taps=fn_hc.bf16(0.3 * rn(4, 4, 2560)))


def test_the_device_scheme_follows_the_c1_decomposition():
    """fn_ple.ple_step (bf16 partials, the ring) against fn_hc.ple_device_step (C1: exact sums, a shift register) on the same inputs
    over 12 steps: the R updates agree to bf16 rounding."""
    pw = _pw(3)
    pd = fn_ple.ple_weights_device(pw)
    g = torch.Generator().manual_seed(4)
    ring = torch.zeros(9, 4, 2560)
    hist = [torch.zeros(4, 2560) for _ in range(9)]
    for t in range(12):
        R = torch.randn(4, 2560, generator=g) * torch.tensor([0.5, 2.0, 8.0, 1.0])[:, None]
        e = fn_hc.bf16(torch.randn(2560, generator=g))
        got, aux = fn_ple.ple_step(R, e, pd, ring, t, mm=lambda a, w: (fn_hc.act7(a).double() @ w.double()).float())
        want, nc = fn_hc.ple_device_step(R, e, pw, hist)
        hist = hist[1:] + [nc]
        d, dw = got - R, want - R
        assert float((d - dw).norm() / dw.norm()) < 2e-2, t
        assert float((aux["Nc"] - nc).norm() / nc.norm()) < 2e-2, t


# ---- the model's host side of D3 (model.py ple_*): the columns, the selection matrices, the DRAM tables -----------------------------------

def _model():
    pytest.importorskip("ttnn")
    import os
    os.environ.setdefault("RESIDENT_MODEL", "flashnext")
    from qwen36_resident import model
    return model


def _untile(v):
    """a 32 x 32 tile's memory [1024] (faces of 16 x 16) -> the matrix"""
    m = torch.zeros(32, 32)
    for r in range(32):
        for c in range(32):
            m[r, c] = v[((r // 16) * 2 + c // 16) * 256 + (r % 16) * 16 + c % 16]
    return m


def test_the_model_splits_the_ple_columns_as_the_mirror():
    M = _model()
    assert M.ple_k_split() == fn_ple.k_split()
    cols, vs = M.ple_core_cols(), fn_ple.v_split()
    for bk in range(8):
        for j in range(4):
            i = 4 * bk + j
            b, tiles = fn_ple.k_split()[i]
            assert cols[bk][j] == [20 * b + t for t in tiles] + [80 + v for v in vs[i]]


def test_the_selection_matrices_sum_the_segments_by_branch():
    """streamer i = 8 b + k writes (kk, kr, vv) at elements 8 b + 0..2 of tile 80 + k; in0 . M_q summed over the 8 tiles gives kk_b, kr_b
    at element b, vv at every element b < 4 (streamer_compute.cpp ple_post)"""
    M = _model()
    g = torch.Generator().manual_seed(3)
    seg = torch.randn(32, 3, generator=g)
    tiles = torch.zeros(8, 32)
    for i in range(32):
        b, k = divmod(i, 8)
        tiles[k, 8 * b: 8 * b + 3] = seg[i]
    sel = [_untile(v) for v in M.ple_sel_views()]
    out = [sum(tiles[k] @ sel[q] for k in range(8)) for q in range(3)]
    for b in range(4):
        assert torch.allclose(out[0][b], seg[8 * b: 8 * b + 8, 0].sum(), atol=1e-5)
        assert torch.allclose(out[1][b], seg[8 * b: 8 * b + 8, 1].sum(), atol=1e-5)
        assert torch.allclose(out[2][b], seg[:, 2].sum(), atol=1e-5)
    assert all(float(o[4:].abs().max()) == 0 for o in out)


def test_the_ple_tables_place_each_streamers_inputs():
    M = _model()
    g = torch.Generator().manual_seed(4)
    pd = dict(key=torch.randn(2560, 4 * 2560, generator=g), value=torch.randn(2560, 2560, generator=g), w=torch.randn(4, 2560, generator=g),
              g=torch.randn(4, 2560, generator=g), taps=torch.randn(4, 4, 2560, generator=g))
    ring = torch.randn(9, 4, 2560, generator=g)
    w, cst, hr = M.ple_host_tables(pd, 4, ring)
    w, cst, hr = w.reshape(4, 32, 128), cst.reshape(4, 23, 1024), hr.reshape(4, 36, 1024)
    for c in range(4):
        sl = slice(640 * c, 640 * c + 640)
        for i, (b, tiles) in enumerate(fn_ple.k_split()):
            for k, jj in enumerate(tiles):
                assert torch.equal(w[c, i, 32 * k: 32 * k + 32], pd["w"][b, sl][32 * jj: 32 * jj + 32])
        for b in range(4):
            assert torch.equal(cst[c, 3 + 5 * b, :640], pd["g"][b, sl]) and float(cst[c, 3 + 5 * b, 640:].abs().max()) == 0
            for k in range(4):
                assert torch.equal(cst[c, 3 + 5 * b + 1 + k, :640], pd["taps"][k, b, sl])
            for s in range(9):
                assert torch.equal(hr[c, 4 * s + b, :640], ring[s, b, sl]) and float(hr[c, 4 * s + b, 640:].abs().max()) == 0
        m = M.ple_mat(pd, c)
        for b in range(4):
            for j in range(20):
                k0 = 2560 * b + 640 * c + 32 * j
                assert torch.equal(m[:2560, 32 * (20 * b + j): 32 * (20 * b + j + 1)], pd["key"][:, k0: k0 + 32])
        assert torch.equal(m[:2560, 32 * 80:], pd["value"][:, sl]) and float(m[2560:].abs().max()) == 0
