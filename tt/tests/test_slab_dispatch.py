"""tt/slab/kernels/moe_dispatch.hpp (P1 RP1, the device dispatch) compiled on the host (g++, tt/tests/slab_dispatch_harness.cpp, run in the
order the kernel runs it) against tt/slab/moe_work.py build: the gathered rows, the token table and the three per-core lists, word for
word, on synthetic routings and on real 2048-row windows. Device-free."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
from slab import moe_plan as M  # noqa: E402
from slab import moe_work as W  # noqa: E402

CORES = 110


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("no g++ on this host")
    exe = tmp_path_factory.mktemp("dispatch") / "harness"
    subprocess.run([gxx, "-std=c++17", "-O2", "-Wall", "-Werror", "-o", str(exe), str(TT / "tests" / "slab_dispatch_harness.cpp")],
                   check=True, capture_output=True, text=True)
    return exe


@pytest.fixture(scope="module")
def harness_asan(tmp_path_factory):
    """The harness under AddressSanitizer and UBSan: a builder step that indexes past the scratch buffer stops it (incident
    2026-12-04 (2): phase C's units ran past their region at a forced cap of 128 and the dispatch hung on the device)."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("no g++ on this host")
    exe = tmp_path_factory.mktemp("dispatch-asan") / "harness"
    r = subprocess.run([gxx, "-std=c++17", "-O1", "-g", "-Wall", "-Werror", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                        "-o", str(exe), str(TT / "tests" / "slab_dispatch_harness.cpp")], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"no sanitizer build here: {r.stderr[-300:]}")
    return exe


def run(exe, ind, bits, chip, K, rates=W.Rates(), mt_a=W.MT_A, mt_b=W.MT_B, dsort=1, dcost=1, dlpt=1, cap=None):
    lines = [" ".join(map(str, [len(ind), K, chip, CORES, mt_a, mt_b, *rates.words(), dsort, dcost, dlpt])) + (f" cap {cap}" if cap else "")]
    lines += [" ".join(map(str, list(map(int, i)) + list(map(int, b)))) for i, b in zip(ind, bits)]
    out = subprocess.run([str(exe)], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout
    res = {"rows": {}, "tok": {}, "lists": {"A": {}, "B": {}, "C": {}}, "overflow": []}
    for line in out.splitlines():
        f = line.split()
        if f[0] == "tiles":
            res["tiles"] = int(f[1])
        elif f[0] == "row":
            res["rows"][int(f[1])] = (int(f[2]), int(f[3]))
        elif f[0] == "tok":
            res["tok"][int(f[1])] = [int(v) for v in f[2:]]
        elif f[0] == "overflow":
            res["overflow"].append(f[1])
        elif f[0] == "list":
            res["lists"][f[1]][int(f[2])] = [int(v) for v in f[3:]]
    return res


def bf16_bits(sc):
    return (sc.bfloat16().view(torch.int16).to(torch.int64) & 0xFFFF)


def check(exe, ind, sc, chip, K, rates=W.Rates(), dsort=1, dcost=1, dlpt=1):
    plan = W.build(ind, sc.float(), chip, CORES, rates)
    dev = run(exe, ind, bf16_bits(sc), chip, K, rates, dsort=dsort, dcost=dcost, dlpt=dlpt)
    assert dev["tiles"] == plan.tiles
    want_rows = {p: (t, b) for p, (t, b) in enumerate(zip(plan.row_token, plan.row_score_bits)) if t != W.PAD}
    assert dev["rows"] == want_rows
    tok = W.tok_image(plan).reshape(len(ind), W.TOK_WORDS)
    assert all(dev["tok"][t] == tok[t].tolist() for t in range(len(ind)))
    for name, per_core in (("A", plan.a), ("B", plan.b), ("C", plan.c)):
        img = W.list_image(per_core, CORES)
        for c in range(CORES):
            words = dev["lists"][name][c]
            assert words == img[c, : len(words)].tolist() and words[0] == len(per_core[c]), (name, c)
    return plan


def synthetic(seed, rows, chip, hot=1, hot_share=0.8):
    g = torch.Generator().manual_seed(seed)
    base = chip * 128
    ind = torch.zeros(rows, 10, dtype=torch.long)
    for t in range(rows):
        picks = [base + hot] if torch.rand(1, generator=g).item() < hot_share else []
        for e in torch.randperm(512, generator=g).tolist():
            if len(picks) == 10:
                break
            if e not in picks:
                picks.append(e)
        ind[t] = torch.tensor(picks)[torch.randperm(10, generator=g)]
    sc = torch.rand(rows, 10, generator=g)
    return ind, (sc / sc.sum(-1, keepdim=True)).bfloat16()


@pytest.mark.parametrize("seed,rows,chip,K", [(0, 256, 0, 2), (1, 512, 3, 4), (2, 2048, 1, 16)])
def test_the_dispatch_equals_the_host_builder_on_synthetic_routings(harness, seed, rows, chip, K):
    ind, sc = synthetic(seed, rows, chip)
    plan = check(harness, ind, sc, chip, K)
    W.check_cover(plan)


def test_the_dispatch_equals_the_host_builder_with_measured_rates(harness):
    """slab_check's calibrated schedule (moe_work.calibrated): other compute costs, the same integer arithmetic on both sides."""
    ind, sc = synthetic(5, 2048, 2)
    plan = W.build(ind, sc.float(), 2, CORES)
    tm = W.tile_matmuls(plan)
    rates = W.calibrated(W.Rates(), [plan], {"A": tm["A"]["max"] * 120e-6, "B": tm["B"]["max"] * 95e-6})
    assert rates.a_tile_ns != W.Rates().a_tile_ns and rates.b_tile_ns != W.Rates().b_tile_ns
    cal = check(harness, ind, sc, 2, 16, rates)
    W.check_cover(cal)


@pytest.mark.parametrize("dsort,dcost,dlpt", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 1, 1)])
def test_every_dispatch_switch_gives_the_same_lists(harness, dsort, dcost, dlpt):
    """The radix sort, the cost table and lpt_fast with C's counting sort (moe_dispatch.cpp dsort, dcost, dlpt) build the host builder's
    lists word for word, as the first version's heapsort, direct costs and lpt do: a hot expert (row blocks, role splits), many equal
    costs (ties in emission order), fewer units than cores (R 256), and measured rates."""
    ind, sc = synthetic(7, 2048, 0, hot_share=0.6)
    check(harness, ind, sc, 0, 16, dsort=dsort, dcost=dcost, dlpt=dlpt)
    ind, sc = synthetic(8, 1024, 3, hot_share=0.0)
    check(harness, ind, sc, 3, 8, dsort=dsort, dcost=dcost, dlpt=dlpt)
    ind, sc = synthetic(9, 256, 1)
    check(harness, ind, sc, 1, 2, dsort=dsort, dcost=dcost, dlpt=dlpt)
    rates = W.Rates(chip_bpns=320, core_bpns=3, a_tile_ns=4143, b_tile_ns=6390)
    ind, sc = synthetic(10, 2048, 2, hot_share=0.3)
    check(harness, ind, sc, 2, 16, rates, dsort=dsort, dcost=dcost, dlpt=dlpt)


def test_a_chip_with_no_pairs_gets_empty_lists(harness):
    ind = torch.arange(10).repeat(64, 1)                     # every slot on chip 0
    sc = torch.full((64, 10), 0.1).bfloat16()
    plan = check(harness, ind, sc, 2, 2)
    assert plan.tiles == 0 and all(not units for units in plan.a)


@pytest.mark.slow
def test_the_dispatch_equals_the_host_builder_on_real_windows(harness):
    path = Path(os.environ.get("STRATA_DATA", TT.parents[1] / "strata-data")) / "probes/p1/rp0-cpu/routing-code-review-4000.pt"
    if not path.exists():
        pytest.skip(f"no routing trace at {path}")
    d = torch.load(path, weights_only=False)
    for layer in (0, 24, 47):
        ind, sc = d["indices"][0][layer][:2048], d["scores"][0][layer][:2048]
        for chip in range(4):
            check(harness, ind, sc, chip, 16)
    assert M.EXPERTS_PER_CHIP == 128


@pytest.mark.parametrize("cap", [128, 512])
def test_a_small_cap_overflows_safely_and_the_lists_of_a_phase_that_fits_are_the_hosts(harness_asan, cap):
    """slab_check --overflow-check forces the dispatch's cap down to 128. Every phase whose units exceed it (phase C: 8 per row tile,
    512 at 2048 rows) must stop at the cap and say so, with every list page of that phase at 0 units, and nothing may index past its
    region of the scratch (the harness runs the kernel's layout under AddressSanitizer). A phase that fits keeps the host's lists."""
    from slab import moe as SLAB
    assert SLAB.DISPATCH_CAP == 3072 and SLAB.DISPATCH_CAP_MIN == 128 and SLAB.DISPATCH_SCRATCH == 256 * 1024
    ind, sc = synthetic(2, 2048, 1)
    plan = W.build(ind, sc.float(), 1, CORES)
    dev = run(harness_asan, ind, bf16_bits(sc), 1, 16, cap=cap)
    for name, per_core in (("A", plan.a), ("B", plan.b), ("C", plan.c)):
        over = sum(len(units) for units in per_core) > cap
        assert (name in dev["overflow"]) == over, (name, cap)
        img = W.list_image(per_core, CORES)
        for c in range(CORES):
            words = dev["lists"][name][c]
            assert words == ([0] if over else img[c, : len(words)].tolist()), (name, c)
    assert "C" in dev["overflow"] if cap == 128 else "C" not in dev["overflow"]          # 512 C units: over 128, exactly 512 fit
