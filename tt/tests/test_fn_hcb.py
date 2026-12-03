"""tt/resident/fn_hcb.py (P1 R7.1(a)): the hyper-connections' NR-row device layout (verify rows), CPU only."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "resident"))
import fn_hc as HC  # noqa: E402
import fn_hcb as HB  # noqa: E402

NRS = (1, 2, 4)


def _gw(seed: int, inject: bool = True) -> dict:
    g = torch.Generator().manual_seed(seed)
    w = {"norm": 0.1 * torch.randn(4 * 2560, generator=g), "down": 0.02 * torch.randn(320, 4 * 2560, generator=g),
         "up": 0.05 * torch.randn(4 * 2560, 320, generator=g)}
    if inject:
        w["inject"] = 0.02 * torch.randn(4, 4 * 2560, generator=g)
    return HC.gr_device(w)


def test_one_row_is_todays_layout():
    """NR = 1: the units' tiny tiles, ss tile 0, the T rows, the O rows and G's in0 chunks are fn_hc's (streamer_compute.cpp today)"""
    for slot, b, fl, k in HC.dj_units():
        assert HB.unit_place(b, fl, k, 1)[2] == slot
    assert HB.ss0(1) == HC.SS0 and HB.t_views(1) == 2 and HB.o_tiles(1) == 1
    for b in range(4):
        for t in range(11):
            assert HB.t_row(b, t, 0, 1) == (b // 2, t + 16 * (b % 2))
            assert HB.o_row(t, 0, 1) == (0, t)
    assert HB.in0_chunks(1) == [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]


@pytest.mark.parametrize("nr", NRS)
def test_the_places_are_disjoint_and_fit_the_hub_vector(nr):
    """every unit has its own tiny tile below the ss tiles, the ss tiles fit the vector (96 NR-row tiny tiles), every (b, t, u) its own T
    row, every (t, u) its own O row; a unit at its place puts P_u,b,t (its pair's two t, half fl) at t_row's face rows"""
    places = [HB.unit_place(b, fl, k, nr) for _, b, fl, k in HC.dj_units()]
    tiny = [p[2] for p in places]
    assert len(set(tiny)) == 48 and max(tiny) < HB.ss0(nr) and HB.ss0(nr) + 4 <= 96
    rows = {HB.t_row(b, t, u, nr) for b in range(4) for t in range(12) for u in range(nr)}
    assert len(rows) == 4 * 12 * nr and all(v < HB.t_views(nr) for v, _ in rows)
    assert len({HB.o_row(t, u, nr) for t in range(11) for u in range(nr)}) == 11 * nr
    for _, b, fl, k in HC.dj_units():
        v, q, _ = HB.unit_place(b, fl, k, nr)
        for u in range(nr):
            for par in range(2):
                # (the unit's face row of user u, half par, as a 32 x 32 row / column half)
                s = 2 * nr * q + nr * par + u
                f, fr = divmod(s, 16)
                assert f % 2 == fl and HB.t_row(b, 2 * k + par, u, nr) == (v, fr + 16 * (f // 2))


@pytest.mark.parametrize("nr", NRS)
def test_the_in0_chunks_are_each_users_L_in_the_up_weights_order(nr):
    """L written as O's rows rho(t, u) and read back as G's in0 chunks gives, for every user, the batch-1 in0 (fn_hc.up_k_order)"""
    g = torch.Generator().manual_seed(nr)
    L = torch.randn(nr, 12, 32, generator=g)                  # (L_u,t: rows t = 0..11 of user u)
    Lt = [torch.zeros(32, 32) for _ in range(HB.o_tiles(nr))]
    for u in range(nr):
        for t in range(11):
            o, row = HB.o_row(t, u, nr)
            Lt[o][row] = L[u, t]
    mem = HB.Vec(HB.o_tiles(nr), nr)
    mem.fr = torch.cat([HB.tile_rows(x) for x in Lt])
    in0 = torch.cat([mem.get(q) for q in HB.in0_chunks(nr)], dim=1)
    order = HC.up_k_order()
    for u in range(nr):
        want = L[u, :10].reshape(-1)[torch.tensor(order)]
        assert torch.equal(in0[u], want)


@pytest.mark.parametrize("nr", NRS)
def test_the_ss_of_each_user_is_its_own(nr):
    """ss_rows: user u's sums over its own view rows only (another user's R does not leak in); NR = 1 is fn_hc.ss_device exactly"""
    g = torch.Generator().manual_seed(10 + nr)
    R = HC.bf16(torch.randn(nr, 4, 640, generator=g))
    ss = HB.ss_rows(R, nr)
    for u in range(nr):
        want = HC.ss_device(R[u])
        if nr == 1:
            assert torch.equal(ss[u], want)
        else:  # (the same squares in another 32-column grouping before the bf16 column sums)
            assert torch.allclose(ss[u], want, rtol=2e-2)
        R2 = R.clone()
        R2[(u + 1) % nr] *= 3.0
        if nr > 1:
            assert torch.equal(HB.ss_rows(R2, nr)[u], ss[u])


@pytest.mark.parametrize("nr", NRS)
def test_nr_rows_read_as_nr_batch1_reads(nr):
    """the whole read for NR users with different R: the DJ round's vector holds each user's batch-1 P exactly (the layout), its ss
    (NR = 1: fn_hc's exactly; else the same squares grouped by other columns, < 1e-2); the post-op, G and x_in on that vector = each user's
    batch-1 post-op (fn_hc.post_device) on its own P and ss: r and a to fp32 noise, L and x_in bf16-equal but for rare last-bit flips (the
    fp32 summation order of O)"""
    gw = _gw(3)
    g = torch.Generator().manual_seed(20 + nr)
    R = torch.randn(nr, 4, 2560, generator=g) * (1 + torch.arange(nr)[:, None, None])
    vec = HB.dj_round(R, gw, nr)
    P, ss = HB.dj_unpack_rows(vec, nr)
    x, a, L, r, _ = HB.post_rows(R, vec, gw, nr)
    for u in range(nr):
        Pu, ssu = HC.dj_device(R[u], gw)
        assert torch.equal(P[u], Pu)
        assert torch.equal(ss[u], ssu) if nr == 1 else torch.allclose(ss[u], ssu, rtol=1e-2)
        xu, au, Lu, ru = HC.post_device(R[u], P[u], ss[u], gw)
        assert torch.allclose(r[u], ru, rtol=1e-6)
        assert torch.allclose(a[u], au, rtol=1e-5, atol=1e-6)
        lf = (L[u] != Lu).float().mean()
        xf = (x[u] != xu).float().mean()
        assert lf < 0.02 and xf < 0.02, (u, float(lf), float(xf))
        assert torch.allclose(x[u], xu, rtol=0.02, atol=1e-2)


def test_the_write_is_per_row():
    R = torch.randn(2, 4, 2560)
    a = torch.rand(2, 4)
    y = torch.randn(2, 3072)
    out = HB.write_rows(R, a, y)
    for u in range(2):
        assert torch.equal(out[u], HC.hc_write_device(R[u], a[u], y[u]))


@pytest.mark.parametrize("nr", (1, 2, 3))
def test_the_16_slot_ring_survives_rejected_rows(nr):
    """verify steps of NR rows with random acceptance: every tap any row reads (positions pos - 9, - 6, - 3 of its own position) holds
    that position's row of the accepted stream (stamped rows: the ring keeps the position number); a 9-slot ring fails this for NR >= 2"""
    g = torch.Generator().manual_seed(nr)
    for slots in (16, 9):
        ring = torch.full((slots,), -1, dtype=torch.long)
        p, bad = 0, 0
        for _ in range(400):
            for u in range(nr):
                for d in (9, 6, 3):
                    q = p + u - d
                    if q >= 0 and int(ring[q % slots]) != q:
                        bad += 1
            for u in range(nr):
                ring[(p + u) % slots] = p + u
            p += int(torch.randint(0, nr, (1,), generator=g)) + 1
        if slots == 16:
            assert bad == 0
        elif nr >= 2:
            assert bad > 0


def test_the_ple_rows_are_each_rows_step():
    """ple_rows (the 16-slot ring) = fn_ple.ple_step per row with the 9-slot ring of each row's position (the same taps)"""
    import fn_ple
    g = torch.Generator().manual_seed(7)
    pd = {"key": 0.02 * torch.randn(2560, 4 * 2560, generator=g), "value": 0.02 * torch.randn(2560, 2560, generator=g),
          "w": HC.bf16(1 + 0.1 * torch.randn(4, 2560, generator=g)), "g": HC.bf16(1 + 0.1 * torch.randn(4, 2560, generator=g)),
          "taps": HC.bf16(torch.randn(4, generator=g))}
    nr, p = 2, 40
    ring16 = HC.bf16(torch.randn(16, 4, 2560, generator=g))
    R = torch.randn(nr, 4, 2560, generator=g)
    e = HC.bf16(torch.randn(nr, 2560, generator=g))
    got, _ = HB.ple_rows(R, e, pd, ring16.clone(), p)
    for u in range(nr):
        ring9 = torch.zeros(9, 4, 2560)
        for d in (9, 6, 3):
            ring9[(p + u - d) % 9] = ring16[(p + u - d) % 16]
        want, _ = fn_ple.ple_step(R[u], e[u], pd, ring9, p + u)
        assert torch.equal(got[u], want)
