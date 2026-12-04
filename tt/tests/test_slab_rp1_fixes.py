"""The fixes after RP1's first device run (docs/tt/prefill-rp1-slab-moe.md §11), without a device: the LoFi model and the score
compensation in the mirror, the role rotation (same order in the three kernels, the banks spread), the program-cache miss guard of
slab_check, the timing variants, and the accuracy verdict."""
import math
import re
import struct
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
sys.path.insert(0, str(TT / "tools"))
sys.path.insert(0, str(TT / "tests"))
import slab_check as S  # noqa: E402
from slab import bf4_layout as L  # noqa: E402
from slab import moe_plan as P  # noqa: E402
from slab import moe_work as W  # noqa: E402

KDIR = TT / "slab" / "kernels"
CORES = 110


def rel(a, b):
    return float((a - b).norm() / b.norm())


def test_srcb_lofi_keeps_the_hidden_bit_and_six_mantissa_bits_toward_zero():
    v = torch.tensor([1.0, 1.0 + 2 ** -7, 1.0 + 2 ** -6 + 2 ** -7, -1.5 - 2 ** -7, 3.0 * 2 ** -20]).bfloat16().float()
    want = torch.tensor([1.0, 1.0, 1.0 + 2 ** -6, -1.5, 3.0 * 2 ** -20])
    assert torch.equal(W.srcb_lofi(v), want)
    x = torch.randn(4096).bfloat16().float()
    t = W.srcb_lofi(x)
    assert bool(((x - t).abs() <= x.abs() * 2 ** -6).all()) and bool((t.abs() <= x.abs()).all())
    assert W.LOFI_TRUNC_MEAN == pytest.approx(2 ** -8 / (2 * math.log(2))) and W.SCORE_COMP == pytest.approx(1.00851, abs=1e-5)


def synthetic(seed=3, rows=256, E=4, hot=80):
    x, ind, sc, experts = S.synthetic_case(rows=rows, E=E, hot=hot, seed=seed)
    return x, ind, sc, experts[0]


def test_the_lofi_model_and_the_score_compensation():
    """On random experts the LoFi model is about 1e-2 from the oracle; the score compensation takes off its systematic part (the first
    device run measured 0.0104, the model 0.0106, and 0.0059 compensated: §11)."""
    x, ind, sc, experts = synthetic()
    plan = W.build(ind, sc.float(), 0, CORES)
    oracle = P.oracle_partial(x.float(), ind, sc.float(), experts, 0)
    exact = rel(W.mirror(plan, x, experts)["partial"], oracle)
    lofi = rel(W.mirror(plan, x, experts, srcb_trunc=True)["partial"], oracle)
    comp = rel(W.mirror(plan, x, experts, srcb_trunc=True, score_scale=W.SCORE_COMP)["partial"], oracle)
    assert exact < 4e-3 < lofi < 1.5e-2
    assert comp < 0.7 * lofi


def unit_role(lo, hi, i, rot):
    return lo + (i + rot) % (hi - lo)


def test_the_rotation_is_the_headers_and_every_kernel_of_a_and_b_walks_it():
    src = (KDIR / "moe_common.hpp").read_text()
    assert "return lo + (i + rot) % (hi - lo);" in src and "return slot + (slot >> 3);" in src
    for lo, hi in ((0, 8), (0, 4), (4, 8), (2, 4), (6, 7)):
        for rot in range(17):
            assert sorted(unit_role(lo, hi, i, rot) for i in range(hi - lo)) == list(range(lo, hi))
    for phase in ("a", "b"):
        for role in ("reader", "compute", "writer"):
            k = (KDIR / f"moe_{phase}_{role}.cpp").read_text()
            assert "unit_role(role_lo, role_hi" in k and 'get_named_compile_time_arg_val("role_rot")' in k, (phase, role)
            assert not re.search(r"for \(uint32_t role = role_lo", k), (phase, role)     # no kernel walks the roles in plain order
            assert re.search(r"role_rot \? role_rotation\((slot|get_arg_val<uint32_t>\(0\))\) : 0", k), (phase, role)


def bank_load(per_core, ring, rot_on: bool) -> float:
    """Each core walks its units' roles in the kernels' order, one strip per step; per step, the busiest bank's readers over the fair
    share (all cores at one bank: 8.0), averaged over the steps where at least 40 cores still read."""
    walks = []
    for slot, units in enumerate(per_core):
        rot = slot + (slot >> 3) if rot_on else 0
        walks.append([ring[unit_role(u.role_lo, u.role_hi, i, rot)] for u in units for i in range(u.role_hi - u.role_lo)])
    loads = []
    for k in range(max(len(w) for w in walks)):
        banks = [w[k] for w in walks if k < len(w)]
        if len(banks) < 40:
            break
        loads.append(max(banks.count(b) for b in set(banks)) / (len(banks) / 8))
    return sum(loads) / len(loads)


def test_the_rotation_spreads_the_strip_reads_over_the_banks():
    """Without the rotation the cores read one bank at a time (the synthetic case: about 4.7x the fair share in A and 2x in B; RP0 D4's
    real routing: 8x in A, every unit a full run); with it each bank serves near its share."""
    x, ind, sc, experts = synthetic(seed=7, rows=2048, E=16, hot=600)
    ring = [4, 0, 2, 6, 7, 3, 5, 1]
    for chip in (0, 1):
        plan = W.build(ind, sc.float(), chip, CORES)
        for phase in ("a", "b"):
            per = getattr(plan, phase)
            assert bank_load(per, ring, False) >= 2.0, (chip, phase)
            assert bank_load(per, ring, True) <= 1.2, (chip, phase)


class FakeMesh:
    def __init__(self):
        self.allowed = []

    def set_program_cache_misses_allowed(self, v):
        self.allowed.append(bool(v))


def test_the_miss_guard_allows_compiles_and_forbids_them_in_timed_traces():
    mesh = FakeMesh()
    seen = []
    tt = types.SimpleNamespace(
        synchronize_device=lambda m: None, begin_trace_capture=lambda m, cq_id: 7, end_trace_capture=lambda m, t, cq_id: None,
        execute_trace=lambda m, t, cq_id, blocking: None, release_trace=lambda m, t: None)
    guard = S.MissGuard(mesh, engine_forbids=True)
    assert mesh.allowed == [True]

    def call():
        seen.append(mesh.allowed[-1])
        return None
    S.time_trace(tt, mesh, call, 3, [], print, "t", guard)
    assert seen == [False] * 4 and mesh.allowed[-1] is True          # every call of the timed trace with misses forbidden, allowed after
    guard.restore()
    assert mesh.allowed[-1] is False                                  # the engine's state again
    other = S.MissGuard(FakeMesh(), engine_forbids=False)
    other.restore()
    assert other.mesh.allowed == [True, True]


def test_the_variants_restore_the_knobs_and_report_errors():
    mesh = FakeMesh()
    guard = S.MissGuard(mesh, engine_forbids=False)
    tt = types.SimpleNamespace(
        synchronize_device=lambda m: None, begin_trace_capture=lambda m, cq_id: 7, end_trace_capture=lambda m, t, cq_id: None,
        execute_trace=lambda m, t, cq_id, blocking: None, release_trace=lambda m, t: None)
    runs = []

    class Moe:
        role_rot, probe, x_rm = True, 0, None

        def run(self, x, w01, w2, phases, routing=None):
            if self.probe == 2:
                raise RuntimeError("no")
            runs.append((phases, self.role_rot, self.probe, mesh.allowed[-1]))
    moe = Moe()
    out = S.time_variants(tt, mesh, moe, "x", "w01", "w2", 2, ["rot0", "nomath", "noreads"], lambda m: None, guard)
    assert set(out["rot0"]) == {"A", "B"} and set(out["nomath"]) == {"A", "B"} and "error" in out["noreads"]
    assert moe.role_rot is True and moe.probe == 0
    assert ("A", False, 0, True) in runs and ("A", False, 0, False) in runs      # warmed with misses allowed, timed with them forbidden
    assert ("B", True, 1, False) in runs
    with pytest.raises(SystemExit):
        S.variant_names(types.SimpleNamespace(variants="rot0,bogus"))


def test_the_accuracy_verdict():
    def chip(ours_rel, demo_rel, ours_pcc=0.99998, demo_pcc=0.9998, vs_demo_pcc=0.9997):
        f = lambda p, r: {"finite": True, "pcc": p, "rel": r}         # noqa: E731
        return {"partial_vs_oracle": f(ours_pcc, ours_rel), "demo_vs_oracle": f(demo_pcc, demo_rel), "vs_demo": f(vs_demo_pcc, 0.02)}
    assert S.verdict_accuracy([chip(0.006, 0.02)] * 4)["pass"]
    assert not S.verdict_accuracy([chip(0.006, 0.02)] * 3 + [chip(0.03, 0.02)])["pass"]
    assert not S.verdict_accuracy([chip(0.006, 0.02, vs_demo_pcc=0.99)])["pass"]
    assert not S.verdict_accuracy([{"vs_demo": {"finite": True, "pcc": 1.0, "rel": 0.0}}])["pass"]
    ms = {"X": 0.05, "A": 0.5, "B": 0.25, "C": 0.1}
    chips = [{"plan": {"X": {"mb": 21.0}, "A": {"mb": 200.0}, "B": {"mb": 100.0}, "C": {"mb": 40.0}}}]
    assert S.phase_rates(chips, ms)["A"] == {"mb": 200.0, "ms": 0.5, "gbps": 400.0}
    b = S.bounds(ms, {"nomath": {"A": 0.45, "B": 0.2}, "noreads": {"error": "x"}})
    assert b["A"] == {"full": 0.5, "nomath": 0.45}


def test_the_programs_carry_the_knobs(monkeypatch):
    from test_slab_moe_device_contract import FakeTensor, fake_ttnn
    t, mesh = fake_ttnn()
    t.MathFidelity.HiFi3 = "HiFi3"
    monkeypatch.setitem(sys.modules, "ttnn", t)
    from slab import moe as SM
    R = 128
    ind = torch.stack([torch.randperm(512, generator=torch.Generator().manual_seed(i))[:10] for i in range(R)])
    sc = torch.full((R, 10), 0.1)
    x = FakeTensor([1, 1, R, 2560], "bfloat16", "TILE_LAYOUT")
    w01, w2 = FakeTensor([8, 1, 128, 10, 320, 128], "bfloat4_b"), FakeTensor([8, 1, 128, 5, 320, 128], "bfloat4_b")
    comp = struct.unpack("<I", struct.pack("<f", W.SCORE_COMP))[0]
    for fidelity, kw, want in (("LoFi", {}, (1, 0, comp)), ("HiFi3", {}, (1, 0, 0)), ("LoFi", {"role_rot": False, "probe": 3}, (0, 3, comp))):
        t.calls.clear()
        moe = SM.SlabMoe(mesh, R, [4, 0, 2, 6, 7, 3, 5, 1], fidelity=fidelity, **kw)
        moe.plan(ind, sc)
        moe.upload()
        moe.run(x, w01, w2)
        (pa,), (pb,) = t.calls[0][1].values(), t.calls[1][1].values()
        for program, phase in ((pa, "a"), (pb, "b")):
            for k in program.kernels:
                named = dict(k.named_compile_time_args)
                assert (named["role_rot"], named["probe"]) == want[:2]
                if phase == "a":
                    assert named["score_comp"] == want[2]
                per_core = sorted(v[0] for col in k.runtime_args.values() for v in col.values())
                assert per_core == list(range(len(moe.cores)))                  # every kernel knows its slot


def test_the_calibrated_schedule_keeps_every_element():
    """With the compute rates the probes measure (here 0.6 and 0.5 TFLOPS per core) the schedule changes, the cover holds, and the
    partial is the same bit for bit (each element is computed by its single unit, whatever the split)."""
    x, ind, sc, experts = synthetic(seed=7, rows=2048, E=16, hot=600)
    plan = W.build(ind, sc.float(), 1, CORES)
    tm = W.tile_matmuls(plan)
    assert tm["A"]["max"] >= tm["A"]["mean"] and tm["B"]["max"] >= tm["B"]["mean"]
    ms = {"A": tm["A"]["max"] * W.TILE_MATMUL_FLOPS / 0.6e12 * 1e3, "B": tm["B"]["max"] * W.TILE_MATMUL_FLOPS / 0.5e12 * 1e3}
    rates = W.calibrated(W.Rates(), [plan], ms)
    assert W.tflops(rates.a_tile_ns, 160) == pytest.approx(0.6, rel=1e-3) and W.tflops(rates.b_tile_ns, 200) == pytest.approx(0.5, rel=1e-3)
    assert all(isinstance(v, int) for v in rates.words())
    cal = W.build(ind, sc.float(), 1, CORES, rates)
    W.check_cover(cal)
    assert [[u.words() for u in c] for c in cal.a] != [[u.words() for u in c] for c in plan.a]
    ref = W.mirror(plan, x, experts, srcb_trunc=True, score_scale=W.SCORE_COMP)["partial"]
    got = W.mirror(cal, x, experts, srcb_trunc=True, score_scale=W.SCORE_COMP)["partial"]
    assert torch.equal(ref, got)


def test_the_calibrated_schedule_balances_phase_b_on_real_routing():
    """RP0 D4's real routing, layer 24: the default rates leave phase B's busiest core at 8,000 tile products against a mean of about
    3,500; with measured compute rates it comes down to near the mean."""
    import os
    path = Path(os.environ.get("STRATA_DATA", TT.parents[1] / "strata-data")) / "probes/p1/rp0-cpu/routing-code-review-4000.pt"
    if not path.exists():
        pytest.skip(f"no routing trace at {path}")
    d = torch.load(path, weights_only=False)
    ind, sc = d["indices"][0][24][:2048], d["scores"][0][24][:2048].float()
    plans = [W.build(ind, sc, c, CORES) for c in range(4)]
    before = max(W.tile_matmuls(p)["B"]["max"] for p in plans)
    ms = {ph: max(W.tile_matmuls(p)[ph]["max"] for p in plans) * W.TILE_MATMUL_FLOPS / 0.6e12 * 1e3 for ph in "AB"}
    rates = W.calibrated(W.Rates(), plans, ms)
    cal = [W.build(ind, sc, c, CORES, rates) for c in range(4)]
    after = max(W.tile_matmuls(p)["B"]["max"] for p in cal)
    mean = max(W.tile_matmuls(p)["B"]["mean"] for p in cal)
    assert before >= 2 * mean and after <= 1.4 * mean
