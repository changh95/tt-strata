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
    """attn_worker_writer.cpp / attn_leader_writer.cpp qsa_select in Python: bits (uint16 bf16 patterns of scores >= 0) split into
    `slots` contiguous slices; rounds 1 / 2 (high / low byte histograms), quotas for the ties at T by slot, offsets; the list"""
    hist = [[0] * 256 for _ in slots]
    for w, (a, b) in enumerate(slots):
        for v in bits[a:b]:
            hist[w][v >> 8] += 1
    cum, B1 = 0, 0
    for b in range(255, -1, -1):
        tot = sum(h[b] for h in hist)
        if cum + tot >= K:
            B1 = b
            break
        cum += tot
    above1 = cum
    gt = [sum(h[b] for b in range(B1 + 1, 256)) for h in hist]
    hist = [[0] * 256 for _ in slots]
    for w, (a, b) in enumerate(slots):
        for v in bits[a:b]:
            if v >> 8 == B1:
                hist[w][v & 0xFF] += 1
    cum2, B2 = 0, 0
    for b in range(255, -1, -1):
        tot = sum(h[b] for h in hist)
        if above1 + cum2 + tot >= K:
            B2 = b
            break
        cum2 += tot
    need, off, T = K - (above1 + cum2), 0, (B1 << 8) | B2
    out = [None] * K
    for w, (a, b) in enumerate(slots):
        g = gt[w] + sum(hist[w][x] for x in range(B2 + 1, 256))
        q = min(hist[w][B2], need)
        need -= q
        m = 0
        for k in range(a, b):
            if bits[k] > T or (bits[k] == T and q > 0):
                q -= bits[k] == T
                out[off + m] = k
                m += 1
        off += m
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
