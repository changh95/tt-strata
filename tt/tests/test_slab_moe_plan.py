"""tt/slab/moe_plan.py (P1 RP1): the slab MoE's work units cover every (token, expert) pair and every weight column once, the mirror of the
kernel's arithmetic equals the oracle, and the schedule splits hot experts and balances the cores. Device-free."""
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slab import moe_plan as M  # noqa: E402


def small_case(seed=0, rows=96, chip=1, local=(0, 1, 2, 5), hot=0):
    """Rows routed over a few local experts of `chip` (expert `hot` takes most rows) and experts of the other chips."""
    g = torch.Generator().manual_seed(seed)
    base = chip * M.EXPERTS_PER_CHIP
    ind = torch.zeros(rows, M.TOP_K, dtype=torch.long)
    for t in range(rows):
        picks = [base + hot] if t % 3 else []
        picks += [base + e for e in local if e != hot and (t + e) % 4 == 0]
        others = [e for e in torch.randperm(M.EXPERTS, generator=g).tolist() if e // M.EXPERTS_PER_CHIP != chip]
        picks = (picks + others)[: M.TOP_K]
        ind[t] = torch.tensor(picks)[torch.randperm(M.TOP_K, generator=g)]
    sc = torch.rand(rows, M.TOP_K, generator=g)
    sc = sc / sc.sum(-1, keepdim=True)
    x = torch.randn(rows, M.HIDDEN, generator=g) * 0.5
    experts = {e: (torch.randn(2 * M.INTER, M.HIDDEN, generator=g) * 0.02, torch.randn(M.HIDDEN, M.INTER, generator=g) * 0.02) for e in local}
    return x, ind, sc, experts, chip


def test_local_rows_keeps_only_the_chips_experts_with_their_slots_and_scores():
    x, ind, sc, experts, chip = small_case()
    rows = M.local_rows(ind.tolist(), sc.tolist(), chip)
    assert len(rows) == M.EXPERTS_PER_CHIP
    pairs = {(t, k) for t in range(ind.shape[0]) for k in range(M.TOP_K) if ind[t, k] // M.EXPERTS_PER_CHIP == chip}
    got = {(t, k) for r in rows for t, k in zip(r.tokens, r.slots)}
    assert got == pairs
    for r in rows:
        for t, k, s in zip(r.tokens, r.slots, r.scores):
            assert int(ind[t, k]) == chip * M.EXPERTS_PER_CHIP + r.expert and s == pytest.approx(float(sc[t, k]))


def test_group_columns_cover_each_weight_column_once():
    a = M.group_cols("A", range(8))
    assert a == list(range(M.INTER))
    b = M.group_cols("B", range(8))
    assert b == list(range(M.HIDDEN))
    assert M.group_cols("A", (2, 3)) == list(range(5 * 32, 10 * 32))


def test_a_hot_expert_is_split_by_columns_and_every_expert_is_covered_once():
    x, ind, sc, experts, chip = small_case(rows=2048)
    rows = M.local_rows(ind.tolist(), sc.tolist(), chip)
    model = M.CostModel()
    for phase in ("A", "B"):
        units = M.split_units(rows, phase, model, 200.0)
        cover = {}
        for u in units:                                       # every (expert, column group, row) exactly once
            for g in u.groups:
                for i in range(u.row0, u.row0 + u.rows):
                    key = (u.expert, g, i)
                    assert key not in cover
                    cover[key] = True
        assert len(cover) == sum(8 * len(r.tokens) for r in rows)
        hot = [u for u in units if u.expert == 0]
        assert len(hot) > 8 and all(model.unit_us(u) <= 200.0 for u in hot)       # 1,365 rows: 8 column runs x row blocks
    # a cold expert's unit set reads its weights once; the hot one re-reads a run once per extra row block
    for e in (0, 5):
        relaxed = [u for u in M.split_units(rows, "A", model, 1e9) if u.expert == e]
        assert len(relaxed) == 1 and sum(u.weight_bytes() for u in relaxed) == M.W01_BYTES_PER_EXPERT
    a_units = M.split_units(rows, "A", model, 200.0)
    blocks = len({u.row0 for u in a_units if u.expert == 0})
    assert sum(u.weight_bytes() for u in a_units if u.expert == 0) == blocks * M.W01_BYTES_PER_EXPERT


def test_the_mirror_of_the_kernel_equals_the_oracle():
    x, ind, sc, experts, chip = small_case(rows=160)
    ref = M.oracle_partial(x, ind, sc, experts, chip)
    got = M.mirror_partial(x, ind, sc, experts, chip, cores=7)
    assert torch.allclose(got, ref, rtol=1e-4, atol=1e-5)
    rough = M.mirror_partial(x, ind, sc, experts, chip, cores=7, bf16_scratch=True)
    rel = ((rough - ref).norm() / ref.norm()).item()
    assert 0 < rel < 1e-2                                                       # the two bf16 scratch buffers


def test_assign_is_deterministic_longest_first():
    units = [M.Unit("A", e, (0, 1, 2, 3, 4, 5, 6, 7), n) for e, n in enumerate([900, 40, 40, 40, 5, 300, 300])]
    model = M.CostModel()
    p1, p2 = M.assign(units, 3, model), M.assign(list(reversed(units)), 3, model)
    assert p1 == p2 and p1[0][0].rows == 900


def test_layer_estimate_is_at_least_the_dram_floor():
    x, ind, sc, experts, chip = small_case(rows=2048)
    rows = M.local_rows(ind.tolist(), sc.tolist(), chip)
    e = M.layer_estimate(rows, 2048, cores=120)
    assert e["A"]["us"] >= e["A"]["dram_floor_us"] and e["layer_us"] >= e["A"]["us"] + e["B"]["us"]


@pytest.fixture
def forget_demo_oracles():
    before = set(sys.modules)
    yield
    pkg = "models.demos.blackhole.qwen38_flash_next"
    for name in [m for m in sys.modules if m not in before and (m == f"{pkg}.tt" or m.startswith(f"{pkg}.tt."))]:
        del sys.modules[name]


def test_the_oracle_is_the_demos_routed_partial(forget_demo_oracles):
    """M.oracle_partial against the demo's own CPU oracle (tt/moe.py Qwen38MoE._routed, owner=chip) on the same weights and routing."""
    import importlib
    import paths
    if not (paths.DEMO_DIR / "reference.py").exists():
        pytest.skip("the demo is not on this machine")
    if str(paths.TT_METAL) not in sys.path:
        sys.path.insert(0, str(paths.TT_METAL))
    try:
        moe = importlib.import_module("models.demos.blackhole.qwen38_flash_next.tt.moe")
    except ImportError as e:
        pytest.skip(f"the demo's oracle does not import here: {e}")
    import types
    x, ind, sc, experts, chip = small_case(rows=64)
    base = chip * M.EXPERTS_PER_CHIP
    weights = types.SimpleNamespace(
        owner=lambda e: e // M.EXPERTS_PER_CHIP,
        expert=lambda e: moe.Qwen38ExpertWeights(experts[e - base][0], experts[e - base][1], M.INTER) if e - base in experts
        else moe.Qwen38ExpertWeights(torch.zeros(2 * M.INTER, M.HIDDEN), torch.zeros(M.HIDDEN, M.INTER), M.INTER))
    oracle = object.__new__(moe.Qwen38MoE)
    oracle.weights, oracle.config = weights, types.SimpleNamespace(num_experts=M.EXPERTS)
    routing = moe.Qwen38MoERouting(torch.zeros(ind.shape[0], M.EXPERTS), sc, ind)
    demo = oracle._routed(x, routing, owner=chip)
    assert torch.allclose(M.oracle_partial(x, ind, sc, experts, chip), demo, rtol=1e-5, atol=1e-6)
