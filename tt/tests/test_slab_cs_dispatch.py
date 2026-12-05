"""tt/slab/kernels/moe_cs_dispatch.hpp (the column-split layout's dispatch D', docs/tt/prefill-rp1-slab-moe.md §20.4) compiled on the host
(g++, tt/tests/slab_cs_dispatch_harness.cpp, run in the order the kernel runs it) against tt/slab/moe_cs.py build_cs: the gathered rows,
the token table and the three per-core lists, word for word, on synthetic routings and on real 2048-row windows. Device-free."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
from slab import moe_cs as CS  # noqa: E402
from slab import moe_work as W  # noqa: E402

CORES = 110


def compile_harness(tmp, sanitize: bool):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("no g++ on this host")
    exe = tmp / "harness"
    flags = ["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"] if sanitize else ["-O2"]
    r = subprocess.run([gxx, "-std=c++17", "-Wall", "-Werror", *flags, "-o", str(exe), str(TT / "tests" / "slab_cs_dispatch_harness.cpp")],
                       capture_output=True, text=True)
    if r.returncode != 0:
        if sanitize:
            pytest.skip(f"no sanitizer build here: {r.stderr[-300:]}")
        raise AssertionError(r.stderr[-3000:])
    return exe


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    return compile_harness(tmp_path_factory.mktemp("csd"), False)


@pytest.fixture(scope="module")
def harness_asan(tmp_path_factory):
    return compile_harness(tmp_path_factory.mktemp("csd-asan"), True)


def run(exe, ind, bits, K, rates=W.Rates(), x_l1=1, wr_valid=1, mt_b=16, split_den=2, cap=3072):
    head = [len(ind), K, CORES, *rates.words(), x_l1, wr_valid, mt_b, split_den, cap]
    lines = [" ".join(map(str, head))]
    lines += [" ".join(map(str, list(map(int, i)) + list(map(int, b)))) for i, b in zip(ind, bits)]
    out = subprocess.run([str(exe)], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout
    res = {"rows": {}, "tok": {}, "runs": {}, "lists": {"A": {}, "B": {}, "C": {}}, "overflow": []}
    for line in out.splitlines():
        f = line.split()
        if f[0] == "tiles":
            res["tiles"] = int(f[1])
        elif f[0] == "row":
            res["rows"][int(f[1])] = (int(f[2]), int(f[3]))
        elif f[0] == "runs":
            res["runs"][int(f[1])] = int(f[2])
        elif f[0] == "tok":
            res["tok"][int(f[1])] = [int(v) for v in f[2:]]
        elif f[0] == "overflow":
            res["overflow"].append(f[1])
        elif f[0] == "list":
            res["lists"][f[1]][int(f[2])] = [int(v) for v in f[3:]]
    return res


def bf16_bits(sc):
    return sc.bfloat16().view(torch.int16).to(torch.int64) & 0xFFFF


def check(exe, ind, sc, K, rates=W.Rates(), **kw):
    knobs = {"x_l1": 1, "wr_valid": 1, "mt_b": 16, "split_den": 2, **kw}
    plan = CS.build_cs(ind, sc.float(), CORES, rates, mt_b=knobs["mt_b"], x_l1=bool(knobs["x_l1"]), wr_valid=bool(knobs["wr_valid"]),
                       split_den=knobs["split_den"])
    dev = run(exe, ind, bf16_bits(sc), K, rates, **knobs)
    assert dev["tiles"] == plan.tiles and not dev["overflow"]
    assert dev["rows"] == {p: (t, b) for p, (t, b) in enumerate(zip(plan.row_token, plan.row_score_bits)) if t != W.PAD}
    tok = W.tok_image(plan).reshape(len(ind), W.TOK_WORDS)
    assert all(dev["tok"][t] == tok[t].tolist() for t in range(len(ind)))
    for name, per_core in (("A", plan.a), ("B", plan.b), ("C", plan.c)):
        img = W.list_image(per_core, CORES)
        for c in range(CORES):
            n = 1 + int(img[c, 0]) * (3 if name == "C" else 6)
            assert dev["lists"][name][c] == img[c, :n].tolist(), (name, c)
    assert sum(dev["runs"].values()) <= 10 * len(ind)
    return plan, dev


def synthetic(seed, R, hot=0, pool=512):
    g = torch.Generator().manual_seed(seed)
    ind = torch.stack([torch.randperm(pool, generator=g)[:10] for _ in range(R)])
    if hot:                                                      # one expert in the first `hot` rows (slot 0), several row tiles
        ind[:hot] = torch.where(ind[:hot] == 7, ind[:hot, :1], ind[:hot])
        ind[:hot, 0] = 7
    sc = (torch.rand(R, 10, generator=g) + 0.05)
    return ind, (sc / sc.sum(-1, keepdim=True)).bfloat16()


@pytest.mark.parametrize("R, K", [(256, 4), (512, 8), (2048, 32), (2048, 16)])
def test_the_dispatch_equals_build_cs(harness, R, K):
    ind, sc = synthetic(R + K, R, hot=R // 3)
    check(harness, ind, sc, K)


def test_the_knobs_and_a_small_pool(harness):
    ind, sc = synthetic(5, 512, hot=300, pool=24)                # few experts, hot ones: row blocks in A', role runs in B'
    for kw in ({"x_l1": 0}, {"wr_valid": 0}, {"mt_b": 4}, {"split_den": 1}, {"split_den": 4}):
        check(harness, ind, sc, 8, **kw)
    check(harness, ind, sc, 8, rates=W.Rates(chip_bpns=330, core_bpns=3, a_tile_ns=5000, b_tile_ns=9000, unit_ns=1500))


def test_under_the_sanitizers(harness_asan):
    ind, sc = synthetic(9, 1024, hot=500)
    check(harness_asan, ind, sc, 16)


@pytest.mark.slow
def test_real_routing_windows(harness):
    path = Path(os.environ.get("STRATA_DATA", TT.parents[1] / "strata-data")) / "probes/p1/rp0-cpu/routing-code-review-4000.pt"
    if not path.exists():
        pytest.skip(f"no routing trace at {path}")
    d = torch.load(path, weights_only=False)
    for prompt, layer in ((0, 24), (0, 10), (1, 22)):
        ind = d["indices"][prompt][layer][:2048].to(torch.int64)
        sc = d["scores"][prompt][layer][:2048].bfloat16()
        plan, dev = check(harness, ind, sc, 32)
        assert sum(len(u) for u in plan.a) > 400                     # the A' units the builders sort and assign
        # D'2's one-pass sort key gives the exact cost order on real routing (the costs take a few values far apart)
        counts = [len(r.tokens) for r in plan.experts]
        ft = [plan.first_tile.get(e, 0) for e in range(512)]
        rates = W.Rates()
        for units in (CS.gate_up_units(counts, ft, CORES, rates, True, 2), CS.down_units(counts, ft, CORES, rates, 16, True, 2)):
            assert CS.lpt_order(units, rates) == sorted(units, key=lambda u: (-u.cost(rates), u.words()))


def test_the_sort_key_buckets_close_costs_in_emission_order(harness):
    """lpt_order (sort_units_qkey's mirror): costs in one of the 256 buckets keep their given order, farther ones go by cost descending;
    and on a routing whose costs crowd the buckets the device's lists still equal build_cs's."""
    class U:
        def __init__(self, name, c):
            self.name, self.c = name, c

        def cost(self, rates):
            return self.c

    units = [U("a", 10000), U("b", 10001), U("c", 1000), U("d", 5000)]   # range 9,001: shift 6, a and b share bucket 0
    assert [u.name for u in CS.lpt_order(units, None)] == ["a", "b", "d", "c"]
    assert [u.name for u in CS.lpt_order(units[:3], None)][:2] == ["a", "b"] and CS.lpt_order([], None) == []
    ind, sc = synthetic(8, 256, hot=256, pool=64)                # one expert in every row: B' costs over a wide range, by the row
    rates = W.Rates(chip_bpns=330, core_bpns=3, a_tile_ns=5000, b_tile_ns=9000, unit_ns=1500)
    plan = CS.build_cs(ind, sc.float(), CORES, rates)
    counts = [len(r.tokens) for r in plan.experts]
    ft = [plan.first_tile.get(e, 0) for e in range(512)]
    b = CS.down_units(counts, ft, CORES, rates, 16, True, 2)
    assert CS.lpt_order(b, rates) != sorted(b, key=lambda u: (-u.cost(rates), u.words()))   # the buckets matter here
    check(harness, ind, sc, 4, rates=rates)


def test_the_risc_local_arrays_fit_the_local_memory():
    """D'2's static arrays live in the data-movement core's 8 KB local memory beside the firmware's 3.2 KB: keep them at 2.5 KB or less
    (kMaxCores 128, kRangeExperts 64)."""
    import re
    src = (TT / "slab" / "kernels" / "moe_cs_dispatch.cpp").read_text()
    sizes = {"uint64_t": 8, "uint32_t": 4}
    dims = {"kMaxCores": 128, "kMaxCores + 1": 129, "kRangeExperts": 64}
    arrays = re.findall(r"^static (uint64_t|uint32_t) (\w+)\[([^\]]+)\];", src, re.M)
    assert {name for _, name, _ in arrays} == {"local_heap", "local_per_core", "local_fill", "local_totals"}
    assert sum(sizes[t] * dims[d] for t, _, d in arrays) <= 2560
