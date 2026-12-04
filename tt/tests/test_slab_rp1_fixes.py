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
    for fidelity, kw, want in (("LoFi", {}, (1, 0, comp, 2, 11520, 1)), ("HiFi3", {}, (1, 0, 0, 2, 11520, 1)),
                               ("LoFi", {"role_rot": False, "probe": 3, "rd_mode": 0, "rd_pkt": 5760, "wr_noc2": 0}, (0, 3, comp, 0, 5760, 0))):
        t.calls.clear()
        moe = SM.SlabMoe(mesh, R, [4, 0, 2, 6, 7, 3, 5, 1], fidelity=fidelity, **kw)
        moe.plan(ind, sc)
        moe.upload()
        moe.run(x, w01, w2)
        (pa,), (pb,), (pc,) = t.calls[0][1].values(), t.calls[1][1].values(), t.calls[2][1].values()
        for k in pc.kernels:                                        # phase C: its own two-NOC switches, on by default (queue140, §18)
            named = dict(k.named_compile_time_args)
            assert (named["c_rd2"], named["c_wr2"]) == (1, 1) and "rd_mode" not in named and "wr_noc2" not in named
        for program, phase in ((pa, "a"), (pb, "b")):
            for k in program.kernels:
                named = dict(k.named_compile_time_args)
                assert (named["role_rot"], named["probe"], named["rd_mode"], named["rd_pkt"], named["wr_noc2"]) == want[:2] + want[3:]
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


def test_inline_variant_specs():
    assert S.variant_knobs("nomath") == {"probe": 1}
    assert S.variant_knobs("rd_mode=2:rd_pkt=11520:probe=1") == {"rd_mode": 2, "rd_pkt": 11520, "probe": 1}
    for bad in ("rd_mode", "speed=3", "bogus"):
        with pytest.raises(ValueError):
            S.variant_knobs(bad)
    S.variant_names(types.SimpleNamespace(variants="rot0,rd_mode=1:probe=1"))
    with pytest.raises(SystemExit):
        S.variant_names(types.SimpleNamespace(variants="rd_mode=1:speed=2"))


def test_a_real_variant_must_equal_the_default_partial():
    mesh = FakeMesh()
    guard = S.MissGuard(mesh, engine_forbids=False)
    state = {"partial": None}
    tt = types.SimpleNamespace(
        synchronize_device=lambda m: None, begin_trace_capture=lambda m, cq_id: 7, end_trace_capture=lambda m, t, cq_id: None,
        execute_trace=lambda m, t, cq_id, blocking: None, release_trace=lambda m, t: None,
        get_device_tensors=lambda t: t, to_torch=lambda d: d)
    ref = [torch.ones(4), torch.zeros(4)]

    class Moe:
        role_rot, probe, rd_mode, rd_pkt, x_rm = True, 0, 0, 5760, None
        partial = None

        def run(self, x, w01, w2, phases, routing=None):
            if "C" in phases:                                 # mode 2 is "broken" here: a different partial
                self.partial = [r + (1 if self.rd_mode == 2 else 0) for r in ref]
    moe = Moe()
    out = S.time_variants(tt, mesh, moe, "x", "w01", "w2", 2, ["rd_mode=1", "rd_mode=2", "rd_mode=2:probe=1"], lambda m: None, guard, ref)
    assert out["rd_mode=1"]["equal_default"] is True and out["rd_mode=2"]["equal_default"] is False
    assert "equal_default" not in out["rd_mode=2:probe=1"] and moe.rd_mode == 0


def test_the_a_and_b_writers_issue_no_noc_reads():
    """Two-NOC readers (rd_mode 2) own both NOCs' read counters: the writers on the same cores must issue no reads (incident
    2026-12-03 (3)); the read paths live in the readers' header only."""
    for f in ("moe_a_writer.cpp", "moe_b_writer.cpp", "moe_c_writer.cpp", "moe_write.hpp"):
        src = code(KDIR / f)
        assert "noc_async_read" not in src and '#include "moe_read.hpp"' not in src, f
    for f in ("moe_a_reader.cpp", "moe_b_reader.cpp"):
        src = (KDIR / f).read_text()
        assert '#include "moe_read.hpp"' in src and "R::begin();" in src and src.rstrip().endswith("R::end();\n}".rstrip()), f
    assert "noc_async_read" not in (KDIR / "moe_common.hpp").read_text()          # (included by the compute kernels)


NOC_WRITES = ("noc_async_write", "noc_semaphore_inc", "noc_semaphore_set_remote", "noc_inline_dw_write", "noc_async_atomic")


def test_the_a_and_b_readers_issue_no_noc_writes():
    """Two-NOC writers (wr_noc2) write on both NOCs: in dedicated-NOC mode a NOC's write-ack counter (NIU) is per core and the barrier
    compares it with the writing RISC-V's own count, so no other kernel on the core may issue NOC writes, posted or not, inline or
    atomic. The readers (and the read-path header they include) issue none: they fill their circular buffers through local L1 pointers.
    The compute kernels issue no NOC traffic at all."""
    for f in ("moe_a_reader.cpp", "moe_b_reader.cpp", "moe_c_reader.cpp", "moe_read.hpp", "moe_common.hpp"):
        src = (KDIR / f).read_text()
        assert not any(w in src for w in NOC_WRITES), f
    for f in ("moe_a_compute.cpp", "moe_b_compute.cpp", "moe_c_compute.cpp"):
        src = (KDIR / f).read_text()
        assert "noc_async" not in src and "noc_semaphore" not in src, f
    for f in ("moe_a_writer.cpp", "moe_b_writer.cpp", "moe_c_writer.cpp"):   # the writers own the writes, through moe_write.hpp
        src = (KDIR / f).read_text()
        assert '#include "moe_write.hpp"' in src and "Wr::begin();" in src and "Wr::write(" in src, f
        assert src.rstrip().endswith("Wr::end();\n}".rstrip()) and "noc_async_write" not in src, f


PLAIN_WAITS = ("noc_async_read_barrier", "noc_async_write_barrier", "noc_async_writes_flushed", "noc_async_posted_writes_flushed",
               "noc_async_atomic_barrier", "noc_async_full_barrier")


def code(path: Path) -> str:
    return re.sub(r"//[^\n]*", "", path.read_text())


def test_no_plain_barrier_on_the_other_noc():
    """Incident 2026-12-04 (phase C hung): a plain wait compares the NOC's status counter (one per NOC and core, both RISC-Vs' requests)
    with the RISC-V's own count, and the firmware syncs that count at launch only for the kernel's own NOC (brisck.cc:66-68,
    ncrisck.cc:60-62). On the other NOC it never matches (NCRISC: its count starts at zero) or only by luck (BRISC: what earlier kernels
    left). So every plain wait in our kernels is on the kernel's own NOC, and two-NOC traffic is waited for per transaction id
    (moe_read.hpp, moe_write.hpp)."""
    pat = re.compile(r"\b(" + "|".join(PLAIN_WAITS) + r")\s*\(([^)]*)\)")
    seen = 0
    for f in sorted(KDIR.glob("*.[ch]pp")):
        for m in pat.finditer(code(f)):
            seen += 1
            assert m.group(2).strip() in ("", "noc_index"), (f.name, m.group(0))
    assert seen >= 8
    for f in ("moe_read.hpp", "moe_write.hpp"):                 # the other NOC is only ever named in the two-NOC helpers
        assert "other()" in code(KDIR / f), f
    for f in KDIR.glob("*.cpp"):
        src = code(f)
        assert "noc_index == 0 ? 1 : 0" not in src and "1 - noc_index" not in src, f.name


def test_the_transaction_ids_are_the_cores_own():
    """Reads and writes share a NOC's per-id outstanding counters (noc_parameters.h:107-108): the readers' ids (1, 2) and the writers' (3)
    differ, the two-NOC paths start their ids from zero on both NOCs and end with id 0 on the command buffers."""
    rd, wr = code(KDIR / "moe_read.hpp"), code(KDIR / "moe_write.hpp")
    ids = {k: int(v) for k, v in re.findall(r"\b(kTridW|kTridX|kTridWr)\s*=\s*(\d+)", rd + wr)}
    assert ids == {"kTridW": 1, "kTridX": 2, "kTridWr": 3}
    assert "reset_noc_trid_barrier_counter(1u << kTridWr, noc_index);" in wr and "reset_noc_trid_barrier_counter(1u << kTridWr, other());" in wr
    assert "noc_async_write_set_trid(0, noc_index);" in wr and "noc_async_write_set_trid(0, other());" in wr
    assert "noc_async_write_one_packet_with_trid(" in wr and "NOC_MAX_BURST_SIZE" in wr        # 20 KB blocks go as packets
    assert "reset_noc_trid_barrier_counter(1u << kTridX, other());" in rd
    c = code(KDIR / "moe_c_reader.cpp")
    assert 'get_named_compile_time_arg_val("c_rd2")' in c and "R::begin();" in c and "R::start();" in c and "R::wait();" in c
    assert 'get_named_compile_time_arg_val("c_wr2")' in code(KDIR / "moe_c_writer.cpp")


def test_the_run_knobs_and_c_variants():
    assert S.run_knobs("") == {} and S.run_knobs("wr_noc2=0:c_rd2=1") == {"wr_noc2": 0, "c_rd2": 1}
    for bad in ("nomath", "c_rd3=1"):
        with pytest.raises(ValueError):
            S.run_knobs(bad)

    class M:
        role_rot, probe, rd_mode, rd_pkt, wr_noc2, c_rd2, c_wr2 = True, 0, 2, 11520, 1, 0, 0
    m = M()
    assert S.set_knobs(m, {"c_wr2": 1}) == {"role_rot": 1, "probe": 0, "rd_mode": 2, "rd_pkt": 11520, "wr_noc2": 1, "c_rd2": 0, "c_wr2": 1}
    mesh = FakeMesh()
    guard = S.MissGuard(mesh, engine_forbids=False)
    tt = types.SimpleNamespace(
        synchronize_device=lambda m: None, begin_trace_capture=lambda m, cq_id: 7, end_trace_capture=lambda m, t, cq_id: None,
        execute_trace=lambda m, t, cq_id, blocking: None, release_trace=lambda m, t: None)
    runs, logs = [], []

    class Moe(M):
        x_rm = None

        def run(self, x, w01, w2, phases, routing=None):
            runs.append((phases, self.c_rd2, self.c_wr2))
    moe = Moe()
    out = S.time_variants(tt, mesh, moe, "x", "w01", "w2", 2, ["c_rd2=1:c_wr2=1", "wr_noc2=0"], logs.append, guard)
    assert set(out["c_rd2=1:c_wr2=1"]) == {"A", "B", "C"} and set(out["wr_noc2=0"]) == {"A", "B"}
    assert ("C", 1, 1) in runs and moe.c_rd2 == 0 and moe.c_wr2 == 0
    assert logs[0] == "variant c_rd2=1:c_wr2=1: first run" and "first run, phase C" in logs[3]


def test_the_phases_never_run_on_lists_that_differ(monkeypatch):
    class Moe:
        indices = scores = None

        def plan(self, ind, sc):
            pass

        def ensure_tables(self):
            pass

        def dispatch(self, *routing):
            pass
    tt = types.SimpleNamespace(synchronize_device=lambda m: None)
    monkeypatch.setattr(S, "dispatch_report", lambda ttnn, moe: {"equal": False})
    with pytest.raises(S.ListsDiffer):
        S.prepare(tt, None, Moe(), None, None, ("s", "i"), "device", lambda m: None)
    monkeypatch.setattr(S, "dispatch_report", lambda ttnn, moe: {"equal": True})
    assert S.prepare(tt, None, Moe(), None, None, ("s", "i"), "device", lambda m: None) == {"equal": True}


def test_the_byte_calibration_and_rates_variants():
    """moe_work.calibrated_bytes: the slower phase's bytes over its nomath time give chip_bpns, over the cores core_bpns; with them the
    phase B schedule splits its big units (the busiest core's (row tile, role) slots come down) and the partial is unchanged."""
    x, ind, sc, experts = synthetic(seed=7, rows=2048, E=16, hot=600)
    plan = W.build(ind, sc.float(), 1, CORES)
    a_mb = sum(u.nbytes() for c in plan.a for u in c)
    b_mb = sum(u.nbytes() for c in plan.b for u in c)
    rates = W.calibrated_bytes(W.Rates(), [plan], {"A": a_mb / 340e6, "B": b_mb / 320e6}, CORES)   # 340 and 320 GB/s
    assert rates.chip_bpns == 320 and rates.core_bpns == 3
    cal = W.build(ind, sc.float(), 1, CORES, rates)
    W.check_cover(cal)
    slots = lambda p: max(sum(u.mt * (u.role_hi - u.role_lo) for u in units) for units in p.b)   # noqa: E731
    assert slots(cal) <= slots(plan)
    assert torch.equal(W.mirror(plan, x, experts)["partial"], W.mirror(cal, x, experts)["partial"])
    assert S.rates_knobs("core_bpns=3:chip_bpns=330") == {"core_bpns": 3, "chip_bpns": 330}
    with pytest.raises(ValueError):
        S.rates_knobs("cores=3")
    for f in ("moe_a_writer.cpp", "moe_b_writer.cpp"):
        src = (KDIR / f).read_text()
        assert 'get_named_compile_time_arg_val("wr_noc2")' in src and "kProbeNoWrites" in src, f


def test_the_contribution_blocks_and_their_readback():
    """Phase B writes each (row tile, role) block [32, 320] whole into page g * 8 + (role + g) mod 8 of the contribution buffer
    (moe_common.hpp contrib_page); moe.contrib_rows turns the device's pages back into the logical rows; phase C reads a row's role piece
    at row q % 32 of block (q / 32, role). The C units are one role each (8 chunks of 10 tiles), and the kernels' constants agree."""
    from slab import moe as SM
    src = (KDIR / "moe_common.hpp").read_text()
    assert "return g * kRing + ((role + g) & (kRing - 1));" in src and "kCombineTiles = kW2RoleTiles;" in src
    G = 5
    logical = torch.arange(G * 32 * 2560, dtype=torch.float32).reshape(G * 32, 2560)
    pages = torch.zeros(G * 8, 32 * 320)
    for g in range(G):
        for role in range(8):
            pages[g * 8 + (role + g) % 8] = logical[g * 32:(g + 1) * 32, role * 320:(role + 1) * 320].reshape(-1)
    assert torch.equal(SM.contrib_rows(pages), logical)
    assert torch.equal(SM.contrib_rows(torch.cat([pages, torch.zeros(16, 32 * 320)]), G), logical)
    q, role = 77, 5                                             # C's read of row q, role 5: block (2, 5), row 13
    page = pages[(q // 32) * 8 + (role + q // 32) % 8].reshape(32, 320)
    assert torch.equal(page[q % 32], logical[q, role * 320:(role + 1) * 320])
    assert W.C_TILES == 10 and W.C_CHUNKS == 8
    for f in ("moe_b_writer.cpp", "moe_c_reader.cpp"):
        assert "contrib_page(" in (KDIR / f).read_text(), f
