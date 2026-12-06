"""tt/slab/kernels/qsa_union.hpp (P1 RP3a: a query tile's union and each row's membership, docs/tt/prefill-rp3-qsa.md §4) compiled on
the host (g++, tt/tests/slab_qsa_union_harness.cpp, under AddressSanitizer where it builds) against the rows' own lists; and the
union-tile flash attention as the kernel will run it (keys in union order, 128-key chunks, a finite mask) against the float64 oracle
(tt/slab/qsa_stats.py). Device-free."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
sys.path.insert(0, str(TT / "tests"))
from slab import qsa_stats as Q  # noqa: E402
from test_slab_qsa_tap import dense_indices, sparse_indices  # noqa: E402

NEG_BF16 = 0xCE6E


def build(tmp_path_factory, asan):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("no g++ on this host")
    exe = tmp_path_factory.mktemp("qsa-union") / "harness"
    flags = ["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"] if asan else ["-O2"]
    r = subprocess.run([gxx, "-std=c++17", "-Wall", "-Werror", *flags, "-o", str(exe), str(TT / "tests" / "slab_qsa_union_harness.cpp")],
                       capture_output=True, text=True)
    if r.returncode != 0:
        if asan:
            pytest.skip(f"no sanitizer build here: {r.stderr[-200:]}")
        raise RuntimeError(r.stderr)
    return exe


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    return build(tmp_path_factory, asan=True)


def run(exe, idx, base, blocks, chunk=128):
    lines = [f"{idx.shape[0]} {idx.shape[1]} {base} {blocks} {chunk}"] + [" ".join(map(str, row.tolist())) for row in idx]
    out = subprocess.run([str(exe)], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout
    res = {"chunks": [], "masks": {}, "full": {}, "mask32": {}}
    for line in out.splitlines():
        f = line.split()
        if f[0] == "count":
            res["count"] = int(f[1])
        elif f[0] in ("base", "keys", "nchunks", "slot0"):
            res[f[0]] = int(f[1])
        elif f[0] == "chunk":
            res["chunks"].append([])
        elif f[0] == "key":
            res["chunks"][-1].append((int(f[1]), int(f[2])))
        elif f[0] == "mask":
            res["masks"][(int(f[1]), int(f[2]))] = [int(v) for v in f[3:]]
        elif f[0] == "full":
            res["full"][(int(f[1]), int(f[2]))] = f[3] == "1"
        elif f[0] == "mask32":
            res["mask32"][(int(f[1]), int(f[2]))] = f[3] == "1"
        elif f[0] == "clear":
            res["clear"] = f[1] == "ok"
    return res


def expected(idx):
    """The union of the rows' lists in id order, each with its column word (bit r: row r lists the token)."""
    col = {}
    for r, row in enumerate(idx):
        for u in row[row != Q.MASKED].tolist():
            col[u] = col.get(u, 0) | (1 << r)
    return sorted(col.items())


def tile_layout(cols, n):
    vals = [0] * 1024
    for j in range(32):
        c = cols[j] if j < n else 0
        for r in range(32):
            vals[((r // 16) * 2 + j // 16) * 256 + (r % 16) * 16 + j % 16] = 0 if (c >> r) & 1 else NEG_BF16
    return vals


@pytest.mark.parametrize("case", ["dense", "sparse", "skipped_own_block"])
def test_the_union_and_the_membership_are_the_rows_lists(harness, case):
    if case == "dense":
        P = 0
        idx = dense_indices(P, 192)[160:192]                      # tile 5 of a slab at 0: rows 160 .. 191
        base = P + 160
    else:
        P = 1000
        idx = sparse_indices(P, 64, seed=7, blocks=40)[32:64]     # tile 1 of a slab at 1000
        base = P + 32
        if case == "skipped_own_block":                           # row 3 (position 1035): its complete own block not picked
            row = idx[3][idx[3] != Q.MASKED]
            keep = row[(row // 4) != (base + 3) // 4]
            idx[3] = Q.MASKED
            idx[3, : keep.numel()] = keep
    res = run(harness, idx, base, blocks=(P + 256) // 4 + 8)
    got = [kc for chunk in res["chunks"] for kc in chunk]
    assert got == expected(idx)
    assert res["count"] == int((idx != Q.MASKED).sum()) and res["clear"]
    assert res["base"] == base and res["keys"] == len(got)          # the tile's base from its rows; the chunk count's key count
    assert res["nchunks"] == len(res["chunks"])
    assert res["mask32"] and all(res["mask32"].values())          # the 32-bit fill writes the same tiles
    assert all(len(c) == 128 for c in res["chunks"][:-1]) and 0 < len(res["chunks"][-1]) <= 128
    first = res["chunks"][0]
    for t in range(4):
        part = first[t * 32:(t + 1) * 32]
        cols = [c for _, c in part]
        assert res["masks"][(0, t)] == tile_layout(cols, len(cols))
        assert res["full"][(0, t)] == (len(cols) == 32 and all(c == 0xFFFFFFFF for c in cols))
    if case == "dense":                                           # the causal prefix: tokens 0 .. 191, the first 160 taken by all rows
        assert [u for u, _ in got] == list(range(192)) and all(res["full"][(0, t)] for t in range(4))


def test_an_id_past_the_allocated_context_is_passed_over(harness):
    """Malformed lists (ids past the cache, as padding rows might carry) never write past the words: ASan would stop the harness."""
    idx = sparse_indices(1000, 32, seed=1)
    blocks = 200                                                  # tokens 0 .. 799 exist; the lists reach 1031
    res = run(harness, idx, 1000, blocks=blocks)
    inside = idx.clone()
    inside[inside >= blocks * 4] = Q.MASKED
    got = [kc for chunk in res["chunks"] for kc in chunk]
    assert got and got == expected(inside) and res["clear"]


@pytest.mark.parametrize("brk", ["mid_block", "unaligned", "repeat_block"])
def test_the_whole_block_path_falls_back_to_one_id_at_a_time(harness, brk):
    """mark_row's fast path takes 4 adjacent ids 4b .. 4b + 3 at once; any other pattern goes id by id with the same union."""
    idx = sparse_indices(1000, 32, seed=4, blocks=20)
    row = idx[5][idx[5] != Q.MASKED].clone()
    if brk == "mid_block":                                        # block 3's tokens out of order: 4b + 1, 4b, ..
        row[12], row[13] = row[13].clone(), row[12].clone()
    elif brk == "unaligned":                                      # the row starts with the own block's tail, then whole blocks
        row = torch.cat([row[-(1005 % 4 + 1):], row[: -(1005 % 4 + 1)]])
    else:                                                         # one whole block listed twice
        row = torch.cat([row[:8], row[4:8], row[8:]])
    idx[5] = Q.MASKED
    idx[5, : row.numel()] = row
    res = run(harness, idx, 1000, blocks=(1000 + 256) // 4 + 8)               # rows 0 .. 31 at positions 1000 .. 1031
    got = [kc for chunk in res["chunks"] for kc in chunk]
    assert got == expected(idx) and res["clear"] and res["count"] == int((idx != Q.MASKED).sum())
    assert res["base"] == 1000


@pytest.mark.parametrize("seed", range(12))
def test_the_union_holds_under_random_breaks_of_the_block_pattern(harness, seed):
    """Random breaks of the 4-adjacent-ids pattern mark_row's fast path takes (the lists stay sets of whole blocks plus the own tail):
    partial shuffles, swapped pairs, the tail moved first, repeated blocks, ids past the cache. The union is the rows' own lists, as
    with no break, and AddressSanitizer stays quiet."""
    g = torch.Generator().manual_seed(100 + seed)
    blocks = 300                                                  # tokens 0 .. 1199 exist
    idx = sparse_indices(1000, 32, seed=seed, blocks=24)
    for r in range(32):
        row = idx[r][idx[r] != Q.MASKED].clone()
        op = int(torch.randint(0, 5, (1,), generator=g))
        if op == 0:                                               # a shuffle of a random stretch
            a0 = int(torch.randint(0, row.numel() - 8, (1,), generator=g))
            stretch = row[a0:a0 + 8]
            row[a0:a0 + 8] = stretch[torch.randperm(8, generator=g)]
        elif op == 1:                                             # a few swapped pairs
            for _ in range(3):
                i, j = torch.randint(0, row.numel(), (2,), generator=g).tolist()
                row[i], row[j] = row[j].clone(), row[i].clone()
        elif op == 2:                                             # the tail first
            tail = int(row[-1]) % 4 + 1
            row = torch.cat([row[-tail:], row[:-tail]])
        elif op == 3:                                             # a whole block listed twice
            k = int(torch.randint(0, 20, (1,), generator=g)) * 4
            row = torch.cat([row[:k + 4], row[k:k + 4], row[k + 4:]])
        else:                                                     # ids past the cache, anywhere
            for _ in range(2):
                at = int(torch.randint(0, row.numel(), (1,), generator=g))
                row = torch.cat([row[:at], torch.tensor([blocks * 4 + int(torch.randint(0, 5000, (1,), generator=g))]), row[at:]])
        idx[r] = Q.MASKED
        idx[r, : row.numel()] = row
    res = run(harness, idx, 1000, blocks=blocks)
    inside = idx.clone()
    inside[(inside >= blocks * 4) & (inside != Q.MASKED)] = Q.MASKED
    got = [kc for chunk in res["chunks"] for kc in chunk]
    assert got == expected(inside) and res["clear"] and res["base"] == 1000
    assert res["mask32"] and all(res["mask32"].values())


def test_a_tile_with_no_key_still_gets_one_masked_chunk(harness):
    """Padding rows with only sentinels: no union key, yet one chunk (key 0, every slot masked), so the compute and the writer see the
    item and nothing waits forever."""
    idx = torch.full((32, 2080), Q.MASKED, dtype=torch.int64)
    res = run(harness, idx, 0, blocks=64)
    assert res["count"] == 0 and res["keys"] == 0 and res["chunks"] == []
    assert res["nchunks"] == 1 and res["slot0"] == 0 and res["clear"]


def union_flash(q, idx, cache, base_of, chunk=128, score_dtype=torch.float64):
    """The union-tile flash attention as the kernel runs it, on the CPU: per 32-row tile, keys in union order (the harness's order: blocks
    ascending, the rows' own lists), 128-key chunks, scores + a mask of NEG (-1e9, the kernel's bf16 value) where the row does not take
    the key or the key is padding, the online softmax (running max, correction exp((m_prev - m) * scale)), O / sum at the end."""
    neg = -998244352.0                                            # bf16 0xCE6E
    H, rows, D = q.shape
    out = torch.zeros(H, rows, D, dtype=torch.float64)
    k_all, v_all = cache[:, D:].to(score_dtype), cache[:, :D].to(score_dtype)
    for t0 in range(0, rows, 32):
        tile = idx[t0:t0 + 32]
        keys = expected(tile)
        m = torch.full((H, 32), -float("inf"), dtype=score_dtype)
        s_sum = torch.zeros(H, 32, dtype=score_dtype)
        o = torch.zeros(H, 32, D, dtype=score_dtype)
        qt = q[:, t0:t0 + 32].to(score_dtype)
        for c0 in range(0, len(keys), chunk):
            part = keys[c0:c0 + chunk]
            ids = torch.tensor([u for u, _ in part] + [part[-1][0]] * (chunk - len(part)))
            cols = [c for _, c in part] + [0] * (chunk - len(part))
            take = torch.tensor([[(c >> r) & 1 for c in cols] for r in range(32)], dtype=torch.bool)   # [32 rows, chunk]
            s = torch.einsum("hrd,kd->hrk", qt, k_all[ids])
            s = s + torch.where(take, 0.0, neg).to(score_dtype)
            m_new = torch.maximum(m, s.max(-1).values)
            corr = torch.exp((m - m_new) * Q.SCALE)
            p = torch.exp((s - m_new[..., None]) * Q.SCALE)
            s_sum = s_sum * corr + p.sum(-1)
            o = o * corr[..., None] + torch.einsum("hrk,kd->hrd", p, v_all[ids])
            m = m_new
        out[:, t0:t0 + 32] = (o / s_sum[..., None]).double()
    return out


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_the_union_tile_flash_equals_the_per_row_oracle(dtype):
    g = torch.Generator().manual_seed(11)
    for P, idx in ((0, dense_indices(0, 128)), (1200, sparse_indices(1200, 96, seed=3, blocks=30))):
        rows = idx.shape[0]
        q = torch.randn(3, rows, Q.HEAD_DIM, generator=g).bfloat16().float()
        cache = torch.randn(P + rows, 2 * Q.HEAD_DIM, generator=g).bfloat16().float() * 2
        want = Q.oracle(q, idx, cache, rows)
        got = union_flash(q, idx, cache, None, score_dtype=dtype)
        assert bool(torch.isfinite(got).all())
        tol = 1e-12 if dtype == torch.float64 else 2e-5
        assert float((got - want).abs().max()) < tol


# ---- the blocks select's marker (docs/tt/prefill-rp3-qsa.md §8) ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def blocks_harness(tmp_path_factory):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("no g++ on this host")
    exe = tmp_path_factory.mktemp("qsa-blocks") / "harness"
    for flags in (["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"], ["-O2"]):
        r = subprocess.run([gxx, "-std=c++17", "-Wall", "-Werror", *flags, "-o", str(exe), str(TT / "tests" / "slab_qsa_blocks_harness.cpp")],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return exe
    raise RuntimeError(r.stderr)


def run_blocks(exe, ids, P: int, limit: int):
    from slab import indexer_stats as S
    rows = ids.shape[0]
    expanded = S.closed_form(ids, S.positions(P, rows))
    lines = [f"{rows} {limit} {P}"] + [" ".join(map(str, row.tolist())) for row in ids] + [" ".join(map(str, row.tolist())) for row in expanded]
    out = subprocess.run([str(exe)], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout
    tops, tiles, clear = [], [], None
    for line in out.splitlines():
        f = line.split()
        if f[0] == "top":
            tops.append((int(f[2]), int(f[3])))
        elif f[0] == "tile":
            same, nset, la, ha, lb, hb, ba, bb = (int(v) for v in f[3:])
            tiles.append({"same": same == 1, "set": nset, "range": ((la, ha), (lb, hb)), "base": (ba, bb)})
        elif f[0] == "clear":
            clear = f[1] == "ok"
    return tops, tiles, clear


def topk_like(P: int, rows: int, seed: int, junk_hi: int = 1 << 24):
    """Block ids as the top-k leaves them: row j's first min(complete, 512) distinct complete blocks in score order (random), the rest
    whatever the masked blocks were (junk here: never read)."""
    from slab import indexer_stats as S
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, junk_hi, (rows, S.TOPK), generator=g)
    for j in range(rows):
        complete = (P + j + 1) >> 2
        n = min(complete, S.TOPK)
        ids[j, :n] = torch.randperm(max(complete, 1), generator=g)[:n]
    return ids


# P: every residue mod 4 and mod 32 at small positions, complete crossing 512 (p 2047), and far; the limit: everything inside, the own
# blocks inside but some selected blocks past it, and the own blocks of the last rows past it (a cache shorter than the slab)
@pytest.mark.parametrize("P", [0, 1, 2, 3, 5, 31, 2016, 2045, 4093, 30000])
@pytest.mark.parametrize("cut", ["inside", "selected_past", "own_past"])
def test_mark_blocks_equals_mark_row_on_the_expanded_rows(blocks_harness, P, cut):
    rows = 64
    ids = topk_like(P, rows, seed=P + len(cut))
    end = P + rows                                                       # tokens 0 .. P + 63
    limit = {"inside": (end + 3) // 4 * 4 + 64, "selected_past": max(4, (P // 2) // 4 * 4), "own_past": (P + 40) // 4 * 4}[cut]
    tops, tiles, clear = run_blocks(blocks_harness, ids, P, limit)
    assert clear and len(tops) == rows and len(tiles) == rows // 32
    assert all(a == b for a, b in tops), [(j, a, b) for j, (a, b) in enumerate(tops) if a != b][:4]
    for t in tiles:
        assert t["same"] and t["range"][0] == t["range"][1] and t["base"][0] == t["base"][1], t
    if cut == "inside":
        assert all(t["set"] > 0 for t in tiles)
        assert [t["base"][0] for t in tiles] == [P, P + 32]               # every row's own token in its list: the tile's base exact


@pytest.mark.parametrize("seed", range(6))
def test_mark_blocks_equals_mark_row_on_any_ids(blocks_harness, seed):
    """Not only top-k-like ids: repeats, the own block itself among the picks, ids past the cache, zeros. The two markers still agree
    (the ids stay below 2^30, as the top-k's indices into the scored blocks do: 4 b does not wrap)."""
    g = torch.Generator().manual_seed(200 + seed)
    P, rows = int(torch.randint(0, 9000, (1,), generator=g)), 96
    limit = int(torch.randint(1, (P + rows) // 4 + 40, (1,), generator=g)) * 4
    ids = torch.randint(0, (P + rows) // 4 + 80, (rows, 512), generator=g)
    ids[::7, :8] = ((P + torch.arange(0, rows, 7)) >> 2)[:, None]         # the own block picked, repeated
    tops, tiles, clear = run_blocks(blocks_harness, ids, P, limit)
    assert clear and all(a == b for a, b in tops)
    assert all(t["same"] and t["range"][0] == t["range"][1] and t["base"][0] == t["base"][1] for t in tiles)
