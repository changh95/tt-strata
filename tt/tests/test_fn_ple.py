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
