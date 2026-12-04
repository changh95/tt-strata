"""tt/slab/moe_work.py (P1 RP1): the device work lists cover every (row tile, role) and (row tile, chunk) once, respect the kernels' L1
limits, and their CPU mirror equals the oracle; the table and list images hold what the kernels read. Device-free."""
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slab import moe_plan as M  # noqa: E402
from slab import moe_work as W  # noqa: E402

CORES = 110


def case(seed=0, rows=256, chip=2, local=(0, 1, 2, 5, 77), hot=1, hot_share=0.9):
    """`rows` tokens; expert `hot` of `chip` takes most of them (several row tiles, split by the L1 limits), a few cold experts the
    rest, the other slots go to other chips."""
    g = torch.Generator().manual_seed(seed)
    base = chip * M.EXPERTS_PER_CHIP
    ind = torch.zeros(rows, M.TOP_K, dtype=torch.long)
    for t in range(rows):
        picks = [base + hot] if torch.rand(1, generator=g).item() < hot_share else []
        picks += [base + e for e in local if e != hot and (t + e) % 3 == 0]
        others = [e for e in torch.randperm(M.EXPERTS, generator=g).tolist() if e // M.EXPERTS_PER_CHIP != chip]
        picks = (picks + others)[: M.TOP_K]
        ind[t] = torch.tensor(picks)[torch.randperm(M.TOP_K, generator=g)]
    sc = torch.rand(rows, M.TOP_K, generator=g)
    sc = (sc / sc.sum(-1, keepdim=True)).bfloat16()
    x = (torch.randn(rows, M.HIDDEN, generator=g) * 0.5).bfloat16()
    experts = {e: (torch.randn(2 * M.INTER, M.HIDDEN, generator=g) * 0.02, torch.randn(M.HIDDEN, M.INTER, generator=g) * 0.02) for e in local}
    return x, ind, sc, experts, chip


def rel(a, b):
    return float((a - b).norm() / b.norm())


def test_units_cover_once_and_respect_the_l1_limits():
    x, ind, sc, experts, chip = case()
    plan = W.build(ind, sc.float(), chip, CORES)
    W.check_cover(plan)
    assert len(plan.a) == len(plan.b) == len(plan.c) == CORES
    a_units = [u for c in plan.a for u in c]
    b_units = [u for c in plan.b for u in c]
    assert all(1 <= u.mt <= W.MT_A for u in a_units) and all(1 <= u.mt <= W.MT_B for u in b_units)
    hot_tiles = -(-len(plan.experts[1].tokens) // 32)
    assert hot_tiles > W.MT_A                                   # the case has a hot expert: split into row blocks for A
    assert sorted(u.mt for u in a_units if u.expert == 1 and u.role_lo == 0) == sorted(W._splits(hot_tiles, -(-hot_tiles // W.MT_A)))
    assert all(0 <= u.role_lo < u.role_hi <= 8 for u in a_units + b_units)
    assert {u.planes for c in plan.c for u in c} <= set(range(1, 11))


def test_mirror_equals_the_oracle():
    x, ind, sc, experts, chip = case()
    plan = W.build(ind, sc.float(), chip, CORES)
    oracle = M.oracle_partial(x.float(), ind, sc.float(), {e: experts[e] for e in experts}, chip)
    exact = W.mirror(plan, x, experts, round_bf16=False)
    assert rel(exact["partial"], oracle) < 1e-5
    dev = W.mirror(plan, x, experts)
    assert rel(dev["partial"], oracle) < 1e-2


def test_images_hold_what_the_kernels_read():
    x, ind, sc, experts, chip = case(rows=128)
    plan = W.build(ind, sc.float(), chip, CORES)
    rows = W.rows_image(plan, W.tiles_bound(plan.rows))
    assert rows.shape == (W.tiles_bound(128), 128)
    entries = rows.reshape(-1, 4)
    for p in range(plan.tiles * 32):
        t, bits = int(entries[p, 0]), int(entries[p, 1])
        assert int(entries[p, 2]) == int(entries[p, 3]) == 0
        if t == W.PAD:
            assert plan.row_token[p] == W.PAD and bits == 0
        else:
            g = p // 32
            e = next(e for e, g0 in plan.first_tile.items() if g0 <= g < g0 + -(-len(plan.experts[e].tokens) // 32))
            k = [int(v) for v in ind[t]].index(chip * 128 + e)
            assert bits == int(sc[t, k].view(torch.int16)) & 0xFFFF
    assert (entries[plan.tiles * 32:, 0] == W.PAD).all()
    tok = W.tok_image(plan).reshape(128, 16)
    for t in range(128):
        n = int(tok[t, 0])
        assert n == sum(1 for e in ind[t] if int(e) // 128 == chip)
        for j in range(n):
            assert plan.row_token[int(tok[t, 1 + j])] == t
    lst = W.list_image(plan.a, 112)
    for i, units in enumerate(plan.a):
        assert int(lst[i, 0]) == len(units)
        assert lst[i, 1: 1 + W.UNIT_WORDS["A"] * len(units)].tolist() == [w for u in units for w in u.words()]
    assert (lst[CORES:] == 0).all()


def test_the_schedule_is_deterministic_and_balanced():
    x, ind, sc, experts, chip = case(seed=4, rows=512, hot_share=0.6)
    p1, p2 = W.build(ind, sc.float(), chip, CORES), W.build(ind, sc.float(), chip, CORES)
    assert [[u.words() for u in c] for c in p1.a] == [[u.words() for u in c] for c in p2.a]
    s = W.summary(p1, CORES)
    assert s["A"]["units"] >= len(p1.first_tile)
    assert s["C"]["units"] == 512 // 32 * W.C_CHUNKS


@pytest.mark.slow
def test_real_routing_windows_fit_the_bounds():
    """RP0 D4's routing (Ref A' on the 4K code-review prompt): every 2048-row window of a few layers fits the tables and the lists."""
    path = Path(os.environ.get("STRATA_DATA", Path(__file__).resolve().parents[3] / "strata-data")) / "probes/p1/rp0-cpu/routing-code-review-4000.pt"
    if not path.exists():
        pytest.skip(f"no routing trace at {path}")
    d = torch.load(path, weights_only=False)
    ind_layers, sc_layers = d["indices"][0], d["scores"][0]
    for layer in (0, 24, 47):
        ind, sc = ind_layers[layer][:2048], sc_layers[layer][:2048].float()
        for chip in range(4):
            plan = W.build(ind, sc, chip, CORES)
            W.check_cover(plan)
            assert plan.tiles <= W.tiles_bound(2048)
            for per_core in (plan.a, plan.b, plan.c):
                W.list_image(per_core, CORES)
