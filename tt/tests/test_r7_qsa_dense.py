"""P1 R7 (c), device-free: the QSA selection's round 2 dense (attn_worker_writer.cpp / attn_leader_writer.cpp qsa_select, attn_common.hpp
kSelSuf): each slot's suffix counts S(b) of bin B1 as 16-bit pairs, the slots' parallel sums by bin (8 bins a slot, widened), the leader's
bisection for B2 and its per-slot lookups for the counts above T and the ties; with the chip-split, each chip's T as its exchange entry
(16-bit pairs) and the four summed wide. Exactly fn_qsa.select(tie='low'), as R4.3e's sparse round 2 was."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resident"))

from test_qsa_inplace import _Participant, _slots_cs  # noqa: E402

K, BINS, SLOTS, SUF = 512, 256, 32, 4


def _pairs(S):
    """S(0) .. S(255) as the kernels' 128 words S(2 i) | S(2 i + 1) << 16 — every count must fit 16 bits"""
    assert all(0 <= s < 1 << 16 for s in S), max(S)
    return [S[2 * i] | (S[2 * i + 1] << 16) for i in range(BINS // 2)]


def _suf(words, b):
    """the leader's suf(): S(b) from a message's pairs, S(256) = 0"""
    return (words[b // 2] >> (16 * (b & 1))) & 0xFFFF if b < BINS else 0


def _slot_round2(p, B1):
    """a slot after its B1 chain walk: (its count above B1, its 128 suffix words)"""
    gt1, _ = p.round2(B1)
    h2 = [p.h2.get(b, 0) for b in range(BINS)]
    S, s = [0] * BINS, 0
    for b in range(BINS - 1, -1, -1):
        s += h2[b]
        S[b] = s
    return gt1, _pairs(S)


def _bin_sums(msgs):
    """the slots' parallel sums (attn_worker_writer.cpp, after the leader's go): slot w reads words 4 w .. 4 w + 3 of all 32 messages and
    writes bins 8 w .. 8 w + 7 (wide) into the leader's tot"""
    tot = [0] * BINS
    for w in range(SLOTS):
        acc = [0] * 8
        for _, words in msgs:
            for j in range(4):
                wd = words[4 * w + j]
                acc[2 * j] += wd & 0xFFFF
                acc[2 * j + 1] += wd >> 16
        tot[8 * w: 8 * w + 8] = acc
    return tot


def _b2(tot, above1):
    """the leader's bisection: the highest b with above1 + T(b) >= K (T falls with b; T(0) reaches K - above1)"""
    B2, hi = 0, BINS - 1
    while B2 < hi:
        mid = (B2 + hi + 1) // 2
        if above1 + tot[mid] >= K:
            B2 = mid
        else:
            hi = mid - 1
    return B2


def _select_dense(bits, chip_slots):
    """the kernels' selection with the dense round 2: chip_slots = one list of 32 (start, end) slices per chip (one chip: no split)"""
    assert all(len(sl) == SLOTS for sl in chip_slots) and BINS == 8 * SLOTS
    parts = [[_Participant(bits[a:b], a) for a, b in sl] for sl in chip_slots]
    # round 1 (R4.3a / R4.3e, sparse, unchanged): the high bytes summed over every slot of every chip
    tot1 = {}
    for ps in parts:
        for p in ps:
            for x in p.round1():
                tot1[x >> 16] = tot1.get(x >> 16, 0) + (x & 0xFFFF)
    cum, B1 = 0, None
    for b in range(max(tot1), -1, -1):
        if cum + tot1.get(b, 0) >= K:
            B1 = b
            break
        cum += tot1.get(b, 0)
    above1 = cum
    # round 2: per chip its slots' messages and T_c (the slots' parallel sums); with the split the chips' entries summed
    msgs = [[_slot_round2(p, B1) for p in ps] for ps in parts]
    tots = [_bin_sums(m) for m in msgs]
    cs = len(chip_slots) > 1
    if cs:
        ents = [(sum(g for g, _ in m), _pairs(t)) for m, t in zip(msgs, tots)]
        tot = [sum(_suf(e, b) for _, e in ents) for b in range(BINS)]
    else:
        tot = tots[0]
    B2 = _b2(tot, above1)
    gtT = above1 + (tot[B2 + 1] if B2 + 1 < BINS else 0)
    need, T = max(K - gtT, 0), (B1 << 8) | B2
    assert tot[B2] + above1 >= K and gtT < K
    chip_q, chip_off, go = [need], [0], 0
    if cs:
        chip_q, chip_off = [], []
        for gt1, e in ents:
            g, ties = gt1 + _suf(e, B2 + 1), _suf(e, B2) - _suf(e, B2 + 1)
            q = min(ties, need)
            need -= q
            chip_q.append(q)
            chip_off.append(go)
            go += g + q
    full = [None] * K
    for c, (ps, m) in enumerate(zip(parts, msgs)):
        need_c, off, part = chip_q[c], 0, []
        for p, (gt1, words) in zip(ps, m):
            g, ties = gt1 + _suf(words, B2 + 1), _suf(words, B2) - _suf(words, B2 + 1)
            q = min(ties, need_c)
            need_c -= q
            got = p.round3(T, q)
            assert len(got) == g + q and len(part) == off
            part += got
            off += g + q
        full[chip_off[c]:chip_off[c] + len(part)] = part
    assert None not in full
    return full


CASES = ["random", "zeros", "plateau", "one_bin", "tail_ties", "all_equal"]


def _scores(case, complete, seed):
    g = torch.Generator().manual_seed(seed)
    sc = torch.relu(torch.randn(complete, generator=g)).bfloat16()
    if case == "zeros":
        sc[torch.randperm(complete, generator=g)[: complete - 300]] = 0
    if case == "plateau":
        sc[torch.randperm(complete, generator=g)[:900]] = torch.tensor(0.75).bfloat16()
    if case == "one_bin":  # (every score in one high-byte bin: B1's chain is everything, many distinct low bytes)
        sc = (1.0 + torch.randint(0, 128, (complete,), generator=g) / 128.0).bfloat16()
    if case == "tail_ties":  # (the top ties in the last slots only)
        sc = (0.01 * torch.rand(complete, generator=g)).bfloat16()
        sc[-700:] = torch.tensor(1.0).bfloat16()
    if case == "all_equal":  # (every block in one bin and one low byte: the largest counts, T(0) = all blocks)
        sc = torch.full((complete,), 0.5).bfloat16()
    return sc


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("P", [2100, 32000, 40 * 1024 + 37, 262143])
def test_the_dense_round_2_gives_the_lowest_index_top_512(case, P):
    """single chip (31 chunk workers' slices, then the tail's row) and, past 512 complete blocks, the chip-split's slots: exactly
    fn_qsa.select(tie='low')"""
    import fn_qsa as Q
    complete = (P + 1) // 4
    sc = _scores(case, complete, 1000 * CASES.index(case) + P % 997)
    bits = [int(x) & 0xFFFF for x in sc.view(torch.int16).tolist()]
    want = sorted(Q.select(sc.float(), complete, tie="low").tolist())
    Rw = (P // 4) // 32
    one = [(32 * (w * Rw // 31), 32 * ((w + 1) * Rw // 31)) for w in range(31)] + [(32 * Rw, complete)]
    assert _select_dense(bits, [one]) == want
    assert _select_dense(bits, _slots_cs(P)) == want


def test_the_chip_split_ties_across_a_chip_boundary():
    """the ties at T straddle chip 1 / chip 2's boundary: the lowest ids win across chips (R4.3d's boundary case, dense round 2)"""
    import fn_qsa as Q
    P = 40 * 1024 + 37
    complete = (P + 1) // 4
    g = torch.Generator().manual_seed(4)
    slots = _slots_cs(P)
    b = slots[2][0][0]
    sc = (0.01 * torch.rand(complete, generator=g)).bfloat16()
    sc[b - 300:b + 300] = torch.tensor(1.0).bfloat16()
    sc[torch.randperm(b - 400, generator=g)[:200]] = torch.tensor(2.0).bfloat16()
    bits = [int(x) & 0xFFFF for x in sc.view(torch.int16).tolist()]
    got = _select_dense(bits, slots)
    assert got == sorted(Q.select(sc.float(), complete, tie="low").tolist())
    assert min(x for x in got if x >= b - 300) == b - 300 and any(x >= b for x in got)


def test_the_kernel_constants():
    """attn_common.hpp: the suffix words 16 B aligned and inside a slot's kSlotW, 8 bins a slot, 4 steps a selection"""
    import re
    src = (Path(__file__).resolve().parents[1] / "resident" / "qwen36_resident" / "kernels" / "attn_common.hpp").read_text()
    m = re.search(r"constexpr uint32_t kSelSuf = (\d+), kSelBufRd = (\d+), kSelBufTot = kSelBufRd \+ 4 \* kSelSlots, kSelSteps = (\d+);", src)
    assert m and int(m.group(1)) == SUF and int(m.group(3)) == 4
    assert int(re.search(r"constexpr uint32_t kSlotW = (\d+);", src).group(1)) >= SUF + BINS // 2
