"""Device-free: the MoE-balance probe (timing only; streamer_common.hpp kMoeSlice, RESIDENT_MOE_SLICE, r2_check timing --loads slice:n).

- The skeleton's records give every chip n entries a layer (more than 10 in all when n > 2).
- Each role's reader pushes as many expert blocks an entry as its compute takes: W0/W1 3 (even role) or 2 (odd role), W2 one in the first
  iteration; an even role's third block comes from the odd bank on odd entries, so the two banks of a pair serve 5 blocks per 2 entries
  each: 2.5 a bank, a quarter of an expert's 10. With the switch off the kernels are today's (the probe's branches are `if constexpr`)."""
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "resident"
sys.path.insert(0, str(ROOT))
KDIR = ROOT / "qwen36_resident" / "kernels"


def test_slice_loads_give_every_chip_n_entries():
    pytest.importorskip("torch")
    os.environ.setdefault("RESIDENT_MODEL", "flashnext")
    import r2_check as RC
    import r3_check as R3
    import fn_moe as M
    loads = RC.parse_loads("slice:10", 6)
    assert loads == [[10] * 4] * 6
    routes = R3.fixed_routes(6, 10, seed=4, loads=loads)
    for r in routes:
        assert [len(r.local(c)) for c in range(4)] == [10] * 4
        assert M.record(r, 1)[0] == 10
    with pytest.raises(AssertionError):
        RC.parse_loads("slice:11", 2)


def _block_counts(even: bool, k: int) -> tuple:
    """the reader's slice loop, mirrored: (own-bank blocks, next-bank blocks)"""
    far = even and (k & 1)
    own = len(range(0 if even else 2, (2 if far else 3) if even else 4))
    return own, 1 if far else 0


def test_reader_pushes_what_compute_takes():
    reader = (KDIR / "streamer_reader.cpp").read_text()
    compute = (KDIR / "streamer_compute.cpp").read_text()
    assert "for (uint32_t b = even ? 0 : 2; b < (even ? (far ? 2 : 3) : 4); b++) {" in reader
    assert "const bool even = !(moe_role & 1), far = even && (k & 1);" in reader
    w01 = compute.split("if constexpr (kMoeSlice) {  // (the probe, streamer_common.hpp kMoeSlice: 2 pair blocks", 1)[1].split("} else {", 1)[0]
    takes_even, takes_odd = w01.count("with_moe_block"), w01.split("if (even) {", 1)[0].count("with_moe_block")
    assert (takes_even, takes_odd) == (3, 2)
    for k in range(4):
        assert sum(_block_counts(True, k)) == takes_even and sum(_block_counts(False, k)) == takes_odd
    # (a bank pair over 2 entries: the even bank 3 + 2, the odd bank 2 + 2 + 1: 5 each)
    even_bank = sum(_block_counts(True, k)[0] for k in range(2))
    odd_bank = sum(_block_counts(False, k)[0] + _block_counts(True, k)[1] for k in range(2))
    assert even_bank == odd_bank == 5
    w2 = compute.split("if constexpr (kMoeSlice) {  // (the probe: one block an entry, in the first iteration)", 1)[1].split("continue;", 1)[0]
    assert w2.count("if (it == 0) {") == 1 and w2.count("with_moe_block") == 2  # (one of the two: the last entry finalizes)
    assert re.search(r"if constexpr \(kMoeSlice\) \{  // \(the probe: one W2 block an entry, in the first iteration\)\s+if \(it == 0\) \{\s+"
                     r"moe\.block\(bank_id, base\);", reader)
