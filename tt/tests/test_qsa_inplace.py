"""P1 R4.1b: the resident engine's QSA KV in the demo's layout (RESIDENT_QSA_INPLACE, kernels/attn_common.hpp kQsa), device-free.

The row-major staging and the tail writer's row extraction are checked on the layouts they index (a bf16 32 x 32 tile is four 16 x 16
faces, row-major within a face: faces 0 / 1 the top rows' left / right halves, 2 / 3 the bottom rows'). The model's host image needs the
demo's python (ttnn) with TT_VISIBLE_DEVICES= (empty); it skips elsewhere. Nothing here creates a ttnn tensor."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "resident"))

HD, DT = 256, 8  # head_dim, its 32-column tiles


def _faces(block):
    """a [32, 32] block as the device's bf16 tile: [4 faces][16 rows][16 cols] flattened"""
    return torch.stack([block[:16, :16], block[:16, 16:], block[16:, :16], block[16:, 16:]]).reshape(-1)


def _writer_row(tiles, r):
    """attn_worker_writer.cpp qsa_tile_row: per tile d, words base .. base + 7 and base + 128 .. (two bf16 a word), base = (r < 16 ? 0 :
    256) + (r & 15) * 8, into elements d * 32 .. of the row"""
    out = []
    for t in tiles:
        words = t.view(-1, 2)  # (element pairs = words)
        base = (0 if r < 16 else 256) + (r & 15) * 8
        out += [words[base:base + 8].reshape(-1), words[base + 128:base + 136].reshape(-1)]
    return torch.cat(out)


def test_the_tail_writer_takes_row_r_of_the_updated_tiles():
    g = torch.Generator().manual_seed(0)
    block = torch.randn(32, HD, generator=g).bfloat16()
    tiles = [_faces(block[:, 32 * d:32 * (d + 1)]) for d in range(DT)]
    for r in (0, 5, 15, 16, 17, 31):
        assert torch.equal(_writer_row(tiles, r), block[r])


def test_the_readers_staging_is_the_position_tiles_rows_row_major():
    """attn_worker_reader.cpp qsa_rows: row rho's V half (bytes 0 .. 511 of its 1 KB page) at rho * 512 of cb_vrm's Dt pages, its K
    half (bytes 512 ..) at rho * 512 of cb_krm's: each the [32, 256] row-major block tilize_block(icb, Dt, ..) takes (32 rows of Dt
    tiles' width)"""
    g = torch.Generator().manual_seed(1)
    rows = torch.randn(64, 2 * HD, generator=g).bfloat16()  # (the demo's rows [V | K])
    t = 1
    pages = rows.view(torch.uint8).reshape(64, 1024)
    vrm = torch.cat([pages[32 * t + rho, :512] for rho in range(32)])
    krm = torch.cat([pages[32 * t + rho, 512:] for rho in range(32)])
    assert vrm.numel() == krm.numel() == DT * 2048
    assert torch.equal(vrm.view(torch.bfloat16).reshape(32, HD), rows[32 * t:32 * t + 32, :HD])
    assert torch.equal(krm.view(torch.bfloat16).reshape(32, HD), rows[32 * t:32 * t + 32, HD:])


def _model():
    pytest.importorskip("ttnn")
    os.environ.setdefault("RESIDENT_MODEL", "flashnext")
    from qwen36_resident import common, model
    if common.MODEL != "flashnext":
        pytest.skip("qwen36_resident was imported for another model in this process")
    return model


def test_the_host_image_is_each_chips_v_then_k_rows_per_copy():
    M = _model()
    g = torch.Generator().manual_seed(2)
    n, copies, C, P = 4, 2, 64, 40
    st = SimpleNamespace(K=[[M.bf16(torch.randn(C, HD, generator=g)) for _ in range(n)] for _ in range(copies)],
                         V=[[M.bf16(torch.randn(C, HD, generator=g)) for _ in range(n)] for _ in range(copies)])
    stub = SimpleNamespace(d=SimpleNamespace(n=n), _attn_copies=copies, qsa_rows=C)
    img = M.ResidentModel._qsa_kv_host(stub, st).reshape(n, copies, C, 2 * HD)
    for chip in range(n):
        for c in range(copies):
            assert torch.equal(img[chip, c, :, :HD], st.V[c][chip])
            assert torch.equal(img[chip, c, :, HD:], st.K[c][chip])
    # (the kernels' page of row p of copy c on a chip: c * C + p, attn_worker_reader.cpp qsa_tiles / the writer's write)
    flat = M.ResidentModel._qsa_kv_host(stub, st).reshape(n, copies * C, 2 * HD)
    assert torch.equal(flat[3, 1 * C + P], torch.cat([st.V[1][3][P], st.K[1][3][P]]))


def test_the_qsa_rows_round_to_bf16():
    M = _model()
    x = torch.randn(5, HD)
    import ttnn
    assert torch.equal(M.quantize_rows(x, ttnn.bfloat16), x.bfloat16().float())


def test_the_bringup_imports_with_the_inplace_flag():
    """r41b-qsa12 died at import: prefill/pp_prefill.py looked bf16 up in common.TILE_BYTES (no bf16 entry by design)."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    code = "import qwen36_resident.tests.e0_bringup, qwen36_resident.prefill.pp_prefill as P; print(P.KV_TILE_BYTES)"
    env = {**__import__("os").environ, "RESIDENT_MODEL": "flashnext", "RESIDENT_QSA_INPLACE": "1", "TT_VISIBLE_DEVICES": "",
           "PYTHONPATH": f"{root / 'tt' / 'resident'}:" + __import__("os").environ.get("PYTHONPATH", "")}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "(2048, 2048)" in r.stdout


def test_the_reference_compressed_row_is_the_mirrors_once_the_block_is_complete():
    """model.qsa_comp_row (the demo decode's write: 0.25 x the ring's column sums, norm with (1 + w_ik) folded, rope at the block start)
    against fn_qsa.compressed_key (the oracle's: the mean of the 4 raw keys) for a complete block; rows 4 .. of the ring zero"""
    M = _model()
    import fn_qsa as Q
    g = torch.Generator().manual_seed(3)
    raw4 = (torch.randn(4, Q.ID, generator=g)).bfloat16()
    w = dict(index_k_norm=(0.1 * torch.randn(Q.ID, generator=g)).bfloat16())
    ring = torch.zeros(32, Q.ID)
    ring[:4] = raw4.float()
    wik = (1.0 + w["index_k_norm"].float()).bfloat16().float()
    for b in (0, 9, 513):
        got = M.qsa_comp_row(ring, wik, 4 * b)
        want = Q.compressed_key(raw4, w, 4 * b).float()
        rel = float((got - want).norm() / want.norm())
        assert rel < 1e-2, (b, rel)


def test_the_reference_block_scores_are_the_mirrors():
    """model.qsa_block_scores (the kernels' order: bf16 per-head ReLU scores, their sum x the bf16 scale) against fn_qsa.step's indexer
    (q' = rope(zc_rms(iq, w)), sum_h ReLU(q' . comp_b) / sqrt(128)): close values, and nearly the same top-512 of 2,000 blocks"""
    M = _model()
    import fn_qsa as Q
    g = torch.Generator().manual_seed(4)
    iq = torch.randn(Q.IH, Q.ID, generator=g).bfloat16()
    w = (0.1 * torch.randn(Q.ID, generator=g)).bfloat16()
    comp = torch.randn(2000, Q.ID, generator=g).bfloat16()
    P = 8003
    _, got = M.qsa_block_scores(iq.float(), (1.0 + w.float()).bfloat16().float(), comp.float(), P)
    cos, sin = Q.rope_rows([P])
    qi = Q.partial_rope(Q.zc_rms(iq, w), cos[0], sin[0])
    want = torch.relu(qi.float() @ comp.float().T).sum(0) / Q.ID ** 0.5
    rel = float((got.float() - want).norm() / want.norm())
    assert rel < 1e-2, rel
    overlap = len(set(got.float().topk(512).indices.tolist()) & set(want.topk(512).indices.tolist())) / 512
    assert overlap > 0.95, overlap


def _radix_select(bits, slots, K=512):
    """attn_worker_writer.cpp / attn_leader_writer.cpp qsa_select in Python (R4.3a's sparse messages): bits (uint16 bf16 patterns of
    scores >= 0) split into `slots` contiguous slices; round 1: each slot's nonzero high-byte bins (bin << 16 | count); round 2: its
    count above B1 and its nonzero low-byte bins within B1; the leader's sums, B1, B2, the quotas for the ties at T by slot, the
    offsets; round 3: the list"""
    def pairs(hist):
        out = [(b << 16) | hist[b] for b in range(255, -1, -1) if hist[b]]
        assert all((p & 0xFFFF) == hist[p >> 16] for p in out)  # (counts fit 16 bits)
        return out
    msgs1 = []
    for a, b in slots:
        h = [0] * 256
        for v in bits[a:b]:
            h[v >> 8] += 1
        msgs1.append(pairs(h))
    tot = [0] * 256
    for m in msgs1:
        for p in m:
            tot[p >> 16] += p & 0xFFFF
    cum, B1 = 0, 0
    for b in range(255, -1, -1):
        if cum + tot[b] >= K:
            B1 = b
            break
        cum += tot[b]
    above1 = cum
    msgs2 = []
    for a, b in slots:
        h, gt1 = [0] * 256, 0
        for v in bits[a:b]:
            if v >> 8 == B1:
                h[v & 0xFF] += 1
            gt1 += (v >> 8) > B1
        msgs2.append((gt1, pairs(h)))
    tot = [0] * 256
    for _, m in msgs2:
        for p in m:
            tot[p >> 16] += p & 0xFFFF
    cum2, B2 = 0, 0
    for b in range(255, -1, -1):
        if above1 + cum2 + tot[b] >= K:
            B2 = b
            break
        cum2 += tot[b]
    need, off, T = K - (above1 + cum2), 0, (B1 << 8) | B2
    out = [None] * K
    for w, (a, b) in enumerate(slots):
        gt1, m = msgs2[w]
        g = gt1 + sum(p & 0xFFFF for p in m if (p >> 16) > B2)
        ties = sum(p & 0xFFFF for p in m if (p >> 16) == B2)
        q = q0 = min(ties, need)
        need -= q
        k_out = 0
        for k in range(a, b):
            if bits[k] > T or (bits[k] == T and q > 0):
                q -= bits[k] == T
                out[off + k_out] = k
                k_out += 1
        assert k_out == g + q0  # (the leader's offset step: the slot's count above T and its quota)
        off += g + q0
    return out


@pytest.mark.parametrize("case", ["random", "zeros", "plateau"])
def test_the_kernels_radix_select_is_the_lowest_index_top_512(case):
    """R4.2b: the kernels' selection (as _radix_select mirrors it: 31 chunk-worker slices of whole tile rows, then the tail's row)
    equals fn_qsa.select(tie='low') — exactly, also when most scores tie at the threshold"""
    import fn_qsa as Q
    g = torch.Generator().manual_seed({"random": 5, "zeros": 6, "plateau": 7}[case])
    P = 8 * 1024 + 37
    complete = (P + 1) // 4
    sc = torch.relu(torch.randn(complete, generator=g)).bfloat16()
    if case == "zeros":
        sc[torch.randperm(complete, generator=g)[: complete - 300]] = 0  # (300 nonzero: 212 of the zeros are taken, lowest first)
    if case == "plateau":
        sc[torch.randperm(complete, generator=g)[:900]] = torch.tensor(0.75).bfloat16()
    bits = [int(x) & 0xFFFF for x in sc.view(torch.int16).tolist()]
    Rw = (P // 4) // 32
    slots = [(32 * (w * Rw // 31), 32 * ((w + 1) * Rw // 31)) for w in range(31)] + [(32 * Rw, complete)]
    got = _radix_select(bits, slots)
    want = sorted(Q.select(sc.float(), complete, tie="low").tolist())
    assert got == want


@pytest.mark.parametrize("P", [2100, 2111, 8 * 1024 + 35, 262143])
def test_the_sparse_rows_split_between_the_chunk_workers_and_the_tail(P):
    """R4.2c (attn_worker_reader.cpp, a sparse step): the chunk workers take the listed blocks below the tail tile, eligible entry e
    to worker e % 31 (at most 17 each); the tail its tile's listed blocks and the open rows 4 complete .. P. Together: exactly the
    selected blocks' rows and the open rows, each once"""
    g = torch.Generator().manual_seed(P)
    complete = (P + 1) // 4
    lst = sorted(torch.randperm(complete, generator=g)[:512].tolist())
    lst[-1] = complete - 1  # (the newest block listed: when P % 4 == 3 it holds row P)
    lst = sorted(set(lst))
    while len(lst) < 512:
        lst = sorted(set(lst) | {int(torch.randint(complete, (1,), generator=g))})
    tail0 = 32 * (P // 32)
    chunk_rows, per = [], []
    for w in range(31):
        ids = [b for e, b in enumerate(b for b in lst if 4 * b < tail0) if e % 31 == w]
        assert len(ids) <= 17
        per.append(len(ids))
        chunk_rows += [4 * b + r for b in ids for r in range(4)]
    bits = 0
    for b in lst:
        if 4 * b >= tail0:
            bits |= 0xF << (4 * b - tail0)
    for p in range(4 * complete, P + 1):
        bits |= 1 << (p - tail0)
    tail_rows = [tail0 + c for c in range(32) if bits >> c & 1]
    want = sorted([4 * b + r for b in lst for r in range(4)] + list(range(4 * complete, P + 1)))
    assert sorted(chunk_rows + tail_rows) == want
    assert not set(chunk_rows) & set(tail_rows)
    assert min(per) >= 1


def test_a_chunk_workers_whole_rows_tilize_into_v_then_k_tiles():
    """R4.3b (attn_worker_reader.cpp kv_tile, attn_compute_common.hpp qsa_tilize_kv): 32 whole [V | K] rows (1 KB each) row-major are a
    [32, 512] block; tilized 2 Dt = 16 tiles wide, tile t holds columns 32 t ..: tiles 0 .. 7 the V half, 8 .. 15 the K half — the
    scores read K at j 2 Dt + Dt + d, the PV reads V at j 2 Dt + d (kKBase, kKvStride)"""
    g = torch.Generator().manual_seed(9)
    rows = torch.randn(32, 2 * HD, generator=g).bfloat16()
    tiles = [rows[:, 32 * t:32 * (t + 1)] for t in range(2 * DT)]
    for d in range(DT):
        assert torch.equal(tiles[d], rows[:, :HD][:, 32 * d:32 * (d + 1)])          # V
        assert torch.equal(tiles[DT + d], rows[:, HD:][:, 32 * d:32 * (d + 1)])     # K


def _slots_cs(P, chips=4, workers=31):
    """R4.3d (attn_worker_reader.cpp, chip-split): per chip its 32 slots' block ranges — chip c's chunk workers share its quarter of the
    complete tile rows 0 .. Rw - 1, the tail row (Rw) on the last chip only"""
    complete, Rw = (P + 1) // 4, (P // 4) // 32
    out = []
    for c in range(chips):
        lo, cnt = c * Rw // chips, (c + 1) * Rw // chips - c * Rw // chips
        sl = []
        for w in range(workers):
            r0, n = lo + w * cnt // workers, (w + 1) * cnt // workers - w * cnt // workers
            sl.append((32 * r0, 32 * (r0 + n)))
        tail = complete > 32 * Rw and c == chips - 1
        sl.append((32 * Rw, complete) if tail else (32 * Rw, 32 * Rw))
        out.append(sl)
    return out


def _radix_select_cs(bits, chip_slots, K=512):
    """attn_leader_writer.cpp qsa_select with the chip-split exchange (mlp_hub.cpp qsa_phase relays the chips' entries) in Python: per
    chip the slots' sparse histograms summed into the chip's entry; the four entries summed — B1, then B2 / T with each chip's count
    above B1 — the ties at T to the chips in order, then to each chip's slots; the chips' parts at their offsets"""
    def hist(vals, f):
        h = [0] * 256
        for v in vals:
            k = f(v)
            if k is not None:
                h[k] += 1
        return h
    chips = len(chip_slots)
    # round 1
    e1 = [hist([v for a, b in sl for v in bits[a:b]], lambda v: v >> 8) for sl in chip_slots]
    assert all(max(h) < 1 << 16 for h in e1)
    tot = [sum(h[b] for h in e1) for b in range(256)]
    cum, B1 = 0, 0
    for b in range(255, -1, -1):
        if cum + tot[b] >= K:
            B1 = b
            break
        cum += tot[b]
    above1 = cum
    # round 2
    e2 = [(sum(1 for a, b in sl for v in bits[a:b] if v >> 8 > B1),
           hist([v for a, b in sl for v in bits[a:b]], lambda v: v & 0xFF if v >> 8 == B1 else None)) for sl in chip_slots]
    tot = [sum(h[b] for _, h in e2) for b in range(256)]
    cum2, B2 = 0, 0
    for b in range(255, -1, -1):
        if above1 + cum2 + tot[b] >= K:
            B2 = b
            break
        cum2 += tot[b]
    T, need = (B1 << 8) | B2, K - (above1 + cum2)
    chip_q, chip_off, go = [], [], 0
    for gt1, h in e2:
        g = gt1 + sum(h[b] for b in range(B2 + 1, 256))
        q = min(h[B2], need)
        need -= q
        chip_q.append(q)
        chip_off.append(go)
        go += g + q
    # round 3: per chip its slots (quotas from the chip's), its part; the parts at their offsets
    full = [None] * K
    for c, sl in enumerate(chip_slots):
        need_c, part = chip_q[c], []
        for a, b in sl:
            ties = sum(1 for v in bits[a:b] if v == T)
            q = min(ties, need_c)
            need_c -= q
            for k in range(a, b):
                if bits[k] > T or (bits[k] == T and q > 0):
                    q -= bits[k] == T
                    part.append(k)
        full[chip_off[c]:chip_off[c] + len(part)] = part
    return full


@pytest.mark.parametrize("case", ["random", "zeros", "plateau", "boundary_ties"])
def test_the_chip_split_selection_is_the_lowest_index_top_512(case):
    """R4.3d: the four chips' exchange (each chip a quarter of the rows, the tail row on the last chip) gives exactly
    fn_qsa.select(tie='low') — also with the ties at the threshold straddling a chip boundary (the lowest ids win across chips)"""
    import fn_qsa as Q
    P = 40 * 1024 + 37
    complete = (P + 1) // 4
    g = torch.Generator().manual_seed({"random": 1, "zeros": 2, "plateau": 3, "boundary_ties": 4}[case])
    sc = torch.relu(torch.randn(complete, generator=g)).bfloat16()
    slots = _slots_cs(P)
    if case == "zeros":
        sc[torch.randperm(complete, generator=g)[: complete - 300]] = 0
    if case == "plateau":
        sc[torch.randperm(complete, generator=g)[:900]] = torch.tensor(0.75).bfloat16()
    if case == "boundary_ties":
        # (a plateau of 600 equal top scores around chip 1 / chip 2's boundary, 200 strictly above it elsewhere: 312 of the 600 ties
        # are taken — the lowest ids, from chip 1's end into chip 2)
        b = slots[2][0][0]
        sc = (0.01 * torch.rand(complete, generator=g)).bfloat16()
        sc[b - 300:b + 300] = torch.tensor(1.0).bfloat16()
        sc[torch.randperm(b - 400, generator=g)[:200]] = torch.tensor(2.0).bfloat16()
    bits = [int(x) & 0xFFFF for x in sc.view(torch.int16).tolist()]
    assert sum(b - a for sl in slots for a, b in sl) == complete
    got = _radix_select_cs(bits, slots)
    want = sorted(Q.select(sc.float(), complete, tie="low").tolist())
    assert got == want
    if case == "boundary_ties":
        b = slots[2][0][0]
        assert min(x for x in got if x >= b - 300) == b - 300 and any(x >= b for x in got)


class _Participant:
    """R4.3e attn_worker_writer.cpp in Python: a participant's histogram, touched bins and per-bin chains built as its scores arrive
    (sel_add); round 1 the touched bins in touch order; round 2 the count above B1 from the histogram and bin B1's chain's low bytes;
    round 3 the bins above B1 and bin B1's chain (from the highest index down: the ties beyond the quota skipped first) into a bitmap,
    read out ascending"""

    def __init__(self, bits, block0=0):
        self.bits, self.block0 = bits, block0
        self.h1, self.last, self.t1, self.nx = {}, {}, [], {}
        for k, s in enumerate(bits):
            b = s >> 8
            if not self.h1.get(b):
                self.t1.append(b)
            self.h1[b] = self.h1.get(b, 0) + 1
            self.nx[k], self.last[b] = self.last.get(b), k

    def chain(self, b):
        k = self.last.get(b)
        while k is not None:
            yield k
            k = self.nx[k]

    def round1(self):
        return [(b << 16) | self.h1[b] for b in self.t1]

    def round2(self, B1):
        self.B1, self.h2, self.t2 = B1, {}, []
        for k in self.chain(B1):
            lo = self.bits[k] & 0xFF
            if not self.h2.get(lo):
                self.t2.append(lo)
            self.h2[lo] = self.h2.get(lo, 0) + 1
        gt1 = sum(self.h1[b] for b in self.t1 if b > B1)
        return gt1, [(b << 16) | self.h2[b] for b in self.t2]

    def round3(self, T, quota):
        B1, B2, bitmap = self.B1, T & 0xFF, 0
        for b in self.t1:
            if b > B1:
                for k in self.chain(b):
                    bitmap |= 1 << k
        skip = self.h2.get(B2, 0) - quota
        assert skip >= 0
        for k in self.chain(B1):
            lo = self.bits[k] & 0xFF
            if lo == B2 and skip > 0:
                skip -= 1
            elif lo >= B2:
                bitmap |= 1 << k
        return [self.block0 + k for k in range(len(self.bits)) if bitmap >> k & 1]


def _select_r43e(bits, slots, K=512):
    """R4.3e: the leader's sums over the participants' messages (touched bins, scans from the highest touched bin), its quotas and
    offsets; each participant's round 3 at its offset"""
    parts = [_Participant(bits[a:b], a) for a, b in slots]

    def total(msgs):
        tot = {}
        for m in msgs:
            for p in m:
                tot[p >> 16] = tot.get(p >> 16, 0) + (p & 0xFFFF)
        return tot

    tot = total(p.round1() for p in parts)
    cum, B1 = 0, None
    for b in range(max(tot), -1, -1):
        if cum + tot.get(b, 0) >= K:
            B1 = b
            break
        cum += tot.get(b, 0)
    above1 = cum
    msgs2 = [p.round2(B1) for p in parts]
    tot = total(m for _, m in msgs2)
    cum2, B2 = 0, None
    for b in range(max(tot), -1, -1):
        if above1 + cum2 + tot.get(b, 0) >= K:
            B2 = b
            break
        cum2 += tot.get(b, 0)
    need, off, T, out = K - (above1 + cum2), 0, (B1 << 8) | B2, []
    for p, (gt1, m) in zip(parts, msgs2):
        g = gt1 + sum(x & 0xFFFF for x in m if (x >> 16) > B2)
        ties = sum(x & 0xFFFF for x in m if (x >> 16) == B2)
        q = min(ties, need)
        need -= q
        part = p.round3(T, q)
        assert len(part) == g + q and len(out) == off
        out += part
        off += g + q
    return out


@pytest.mark.parametrize("case", ["random", "zeros", "plateau", "one_bin", "tail_ties"])
@pytest.mark.parametrize("P", [2100, 40 * 1024 + 37, 262143])
def test_the_participants_chains_give_the_lowest_index_top_512(case, P):
    """R4.3e: the histogram / chain participants (and the leader's touched-bin sums) give exactly fn_qsa.select(tie='low'), with the
    single-chip slots and the chip-split's, including all ties in one bin and ties that run past a slot's end"""
    import fn_qsa as Q
    complete = (P + 1) // 4
    g = torch.Generator().manual_seed(1000 * ["random", "zeros", "plateau", "one_bin", "tail_ties"].index(case) + P % 997)
    sc = torch.relu(torch.randn(complete, generator=g)).bfloat16()
    if case == "zeros":
        sc[torch.randperm(complete, generator=g)[: complete - 300]] = 0
    if case == "plateau":
        sc[torch.randperm(complete, generator=g)[:900]] = torch.tensor(0.75).bfloat16()
    if case == "one_bin":  # (every score in one high-byte bin: B1's chain is everything)
        sc = (1.0 + torch.randint(0, 128, (complete,), generator=g) / 128.0).bfloat16()
    if case == "tail_ties":  # (the top ties in the last slots only)
        sc = (0.01 * torch.rand(complete, generator=g)).bfloat16()
        sc[-700:] = torch.tensor(1.0).bfloat16()
    bits = [int(x) & 0xFFFF for x in sc.view(torch.int16).tolist()]
    want = sorted(Q.select(sc.float(), complete, tie="low").tolist())
    Rw = (P // 4) // 32
    one = [(32 * (w * Rw // 31), 32 * ((w + 1) * Rw // 31)) for w in range(31)] + [(32 * Rw, complete)]
    assert _select_r43e(bits, one) == want
    if complete > 8192:
        flat = [s for sl in _slots_cs(P) for s in sl]
        assert _select_r43e(bits, flat) == want


@pytest.mark.parametrize("P", [2100, 2111, 40 * 1024 + 37, 262143])
def test_a_chunk_workers_listed_blocks_are_entries_w_w31_of_the_eligible_prefix(P):
    """R4.3e attn_worker_reader.cpp: worker w's blocks — the list's eligible entries (below the tail tile) e with e % 31 == w — are the
    entries w, w + 31, ... of the list's first E (ascending: the tail tile's blocks last); the tail's are the entries from the end"""
    complete, tail0 = (P + 1) // 4, 32 * (P // 32)
    g = torch.Generator().manual_seed(P)
    for trial in range(20):
        lst = sorted(torch.randperm(complete, generator=g)[:512].tolist())
        if trial % 2:  # (the tail tile's complete blocks all listed)
            tb = [b for b in range(complete) if 4 * b >= tail0]
            lst = sorted(set(lst[: 512 - len(tb)]) | set(tb))
            lst = (lst + sorted(set(range(complete)) - set(lst))[: 512 - len(lst)])
            lst = sorted(lst)
        assert len(lst) == 512 and lst == sorted(lst)
        E = 512
        while E > 0 and 4 * lst[E - 1] >= tail0:
            E -= 1
        for w in range(31):
            old, e = [], 0
            for b in lst:
                if 4 * b >= tail0:
                    continue
                if e % 31 == w:
                    old.append(b)
                e += 1
            assert old == [lst[k] for k in range(w, E, 31)]
            assert len(old) <= 512 // 31 + 1
        bits_old = sum(0xF << (4 * b - tail0) for b in lst if 4 * b >= tail0)
        bits_new, k = 0, 511
        while k >= 0 and 4 * lst[k] >= tail0:
            bits_new |= 0xF << (4 * lst[k] - tail0)
            k -= 1
        assert bits_old == bits_new


@pytest.mark.parametrize("cols", [0x1, 0xF, 0xFFFF, 0xFFFFFFFF, 0x80000001, 0x0F0F00F0])
def test_the_column_mask_tile_is_fill_bf16s(cols):
    """R4.3e fill_cols_bf16 (16 words a row pattern, 4 faces x 16 rows x 8 words) writes the tile fill_bf16 did for a row-independent
    column predicate: element (row, col) at ((row / 16) 2 + col / 16) 256 + (row % 16) 16 + col % 16"""
    on, off = 0, 0xFF80
    old = [0] * 1024
    for row in range(32):
        for col in range(32):
            old[((row // 16) * 2 + col // 16) * 256 + (row % 16) * 16 + col % 16] = on if (cols >> col) & 1 else off
    row = [(on if (cols >> (2 * c)) & 1 else off) | ((on if (cols >> (2 * c + 1)) & 1 else off) << 16) for c in range(16)]
    words = [0] * 512
    for f in range(4):
        for r in range(16):
            for c in range(8):
                words[f * 128 + r * 8 + c] = row[(f & 1) * 8 + c]
    new = [h for wd in words for h in (wd & 0xFFFF, wd >> 16)]
    assert new == old


def test_the_leaders_selection_buffer_is_the_kernels_layout():
    """model.py's qsa_sel_lead_t words (12,544 with the chip-split, 9,392 without: P1 R6 drops the exchange areas) and QSA_SELX against
    attn_common.hpp's offsets, recomputed from its constants"""
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "tt" / "resident" / "qwen36_resident"
    hpp = (root / "kernels" / "attn_common.hpp").read_text()
    val = lambda name: int(re.search(rf"\b{name} = (\d+)", hpp).group(1))  # noqa: E731
    top_k, slots, bins, slot_w = val("kTopK"), val("kSelSlots"), val("kBins"), val("kSlotW")
    msg = slots * slot_w + top_k + bins + slots
    sel_x = (msg + 4 + 2 * slots + 15) & ~15
    full = sel_x + 4 * 528 + 528
    assert "kSelTouch = kQsaCs ? kSelFull + kTopK : kSelX" in hpp
    src = (root / "model.py").read_text()
    assert f"QSA_SELX = {sel_x}" in src
    assert f"sel_lead = ({full + top_k + bins // 4} if QSA_CHIPSPLIT else {sel_x + bins // 4})" in src
