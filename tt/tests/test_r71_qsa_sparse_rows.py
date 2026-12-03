"""P1 R7.1(b2)(ii): the 2-row verify's sparse QSA step (rows at p, p + 1, each its own top-512), CPU only. Mirrors of the kernels'
index arithmetic: attn_worker_reader.cpp (the tile rows' split from row 0's position, kQsaPrevWord, the per-row list split),
attn_worker_writer.cpp qsa_head (the per-row valid count, kQsaRowCompleteWord), attn_worker_compute.cpp (row u scores row 0's tile row
when its own holds no complete block)."""
import pytest

torch = pytest.importorskip("torch")

WORKERS, TOPK = 31, 512


def _split(p):
    """the launch's split: Rw from row 0, the switch and the tail's count from the last row; per row the tail's scored tile row and
    its source (L1: the row's own upkeep copy, DRAM: row 0's tile row read back) and the valid blocks"""
    P = [p, p + 1]
    Rw, complete = (P[0] // 4) // 32, (P[1] + 1) // 4
    sparse = complete > TOPK
    qsa_n_tail = 1 if sparse and complete > 32 * Rw else 0
    prev = [qsa_n_tail > 0 and u > 0 and (P[u] // 4) // 32 != Rw for u in range(2)]
    chunk = [(w * Rw // WORKERS, (w + 1) * Rw // WORKERS - w * Rw // WORKERS) for w in range(WORKERS)]
    rows = []
    for u in range(2):
        cu = (P[u] + 1) // 4
        valid = cu - 32 * Rw if qsa_n_tail else 0
        rows.append(dict(P=P[u], complete=cu, valid=valid, prev=prev[u], own_row=(P[u] // 4) // 32))
    return dict(Rw=Rw, sparse=sparse, qsa_n_tail=qsa_n_tail, chunk=chunk, rows=rows)


CASES = [2049, 2050, 2051, 2175, 2176, 2177, 2178, 4094, 4095, 4096, 4097, 4127, 5000, 8191, 32767, 262142]


@pytest.mark.parametrize("p", CASES + list(range(4000, 4300)))
def test_each_row_scores_its_complete_blocks_once(p):
    s = _split(p)
    if not s["sparse"]:
        return
    for u, r in enumerate(s["rows"]):
        blocks = []
        for r0, n in s["chunk"]:  # (a chunk worker: whole tile rows, valid 32 n)
            blocks += list(range(32 * r0, 32 * (r0 + n)))
        if s["qsa_n_tail"]:  # (the tail: one tile row, Rw — its upkeep copy or, prev, row 0's read back — the row's own valid count)
            assert 0 <= r["valid"] <= 32
            blocks += list(range(32 * s["Rw"], 32 * s["Rw"] + r["valid"]))
        assert sorted(blocks) == list(range(r["complete"])), (p, u)
        if r["prev"]:  # (only row 1, only when p + 1 opens the next tile row: no complete block in its own, row 0's all complete)
            assert u == 1 and (p + 1) % 128 == 0
            assert r["complete"] == 32 * r["own_row"] == 32 * (s["Rw"] + 1)
        elif s["qsa_n_tail"]:
            assert r["own_row"] == s["Rw"]  # (the upkeep's copy is the scored tile row)


@pytest.mark.parametrize("p", CASES + [4095 + 2 * k for k in range(12)])
def test_each_rows_list_splits_between_the_chunk_workers_and_its_tail_tile(p):
    """attn_worker_reader.cpp stage1 (a sparse step), per row u: its list (the top-512 of its complete blocks, all of them when exactly 512)
    — the eligible entries below its tail tile to the chunk workers, entry e to worker e % 31; its tail tile's listed blocks and its open
    rows 4 complete_u .. P_u to the tail. Together exactly its selected rows and open rows, each once; a chunk worker at most 17 blocks"""
    s = _split(p)
    if not s["sparse"]:
        return
    g = torch.Generator().manual_seed(p)
    for u, r in enumerate(s["rows"]):
        cu, P = r["complete"], r["P"]
        lst = sorted(torch.randperm(cu, generator=g)[:TOPK].tolist()) if cu > TOPK else list(range(cu))
        assert len(lst) == TOPK
        tail0 = 32 * (P // 32)
        E = TOPK
        while E > 0 and 4 * lst[E - 1] >= tail0:
            E -= 1
        chunk_rows = []
        for w in range(WORKERS):
            ids = [lst[e] for e in range(w, E, WORKERS)]
            assert len(ids) <= TOPK // WORKERS + 1
            chunk_rows += [4 * b + q for b in ids for q in range(4)]
        bits = 0
        for k in range(TOPK - 1, -1, -1):
            if 4 * lst[k] < tail0:
                break
            bits |= 0xF << (4 * lst[k] - tail0)
        for q in range(4 * cu, P + 1):
            bits |= 1 << (q - tail0)
        tail_rows = [tail0 + c for c in range(32) if bits >> c & 1]
        want = sorted([4 * b + q for b in lst for q in range(4)] + list(range(4 * cu, P + 1)))
        assert sorted(chunk_rows + tail_rows) == want
        assert not set(chunk_rows) & set(tail_rows)
        if u == 1 and P % 32 == 0:  # (row 1 starts the next position tile: row 0's tile, row p included, goes to the chunk workers —
            # read after the list, which follows the tail's round 3 of row 1, which follows its write-back of row p)
            assert p in chunk_rows or (p // 4) not in lst
