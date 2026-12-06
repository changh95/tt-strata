"""The CPU side of the QSA slab check (P1 RP3a, docs/tt/prefill-rp3-qsa.md): the sparse index contract, the query tiles' union sizes, and
the float oracle of one layer's slab attention from the device's own inputs. torch only, no device.

Inputs as the demo hands them to sparse_sdpa (demo ttnn/qsa.py `_sparse_value_attention_rows`; the op's contract,
ttnn/cpp/ttnn/operations/transformer/sdpa/sparse_sdpa.hpp): per row an index list of SPARSE_INDEX_CAPACITY (2080) absolute token ids,
MASKED (0xFFFFFFFF) as a contiguous tail; the cache row of a token is [V(256) | K(256)]; per local head
out = softmax(q . K_sel^T * 256^-0.5) . V_sel over exactly the row's valid ids.
"""
from __future__ import annotations

import math

MASKED = 0xFFFFFFFF
HEAD_DIM = 256
COMPRESS = 4                       # tokens per compressed block (demo qsa.py COMPRESS_RATIO)
SCALE = HEAD_DIM ** -0.5


def slab_position(idx, rows: int) -> int:
    """The slab's first position P from its index rows: row j's largest id is its own position P + j whenever its own token is in its
    list (always for the 3 positions of 4 whose block is incomplete: the causal tail), smaller otherwise (a complete own block the top-k
    did not pick); so P = max_j (largest id of row j - j)."""
    import torch
    x = idx[:rows]
    top = torch.where(x != MASKED, x, torch.full_like(x, -1)).max(1).values
    return int((top - torch.arange(rows)).max())


def index_contract(idx, real_rows: int) -> dict:
    """The rows [0, real_rows) of one slab's index tensor ([rows, CAP], int64 values of the uint32 words) against sparse_sdpa's contract
    and the structure the union-tile kernel relies on (demo ttnn/qsa.py: the selected complete blocks' 4 tokens, then the row's own
    incomplete block up to itself, then sentinels):
    - the valid ids form a prefix of the row (the sentinel tail), each row has one, no id repeats;
    - causal: every id <= P + j (P from slab_position);
    - own_in_tail: a row whose own block is incomplete ((P + j + 1) % 4 != 0) has its own token; a row whose own block is complete may
      not (the top-k may skip it): counted, not a failure (own_block_skipped);
    - blocks_whole: every block of the row other than its own incomplete one is there with all 4 tokens, so membership is
      (the row picked the block) and (id <= P + j)."""
    import torch
    x = idx[:real_rows]
    valid = x != MASKED
    counts = valid.sum(1)
    prefix = bool((valid.int().cummin(dim=1).values == valid.int()).all())
    P = slab_position(idx, real_rows)
    pos = P + torch.arange(real_rows)
    ids = torch.where(valid, x, torch.full_like(x, -1))
    causal = bool((ids.max(1).values <= pos).all())
    has_own = (x == pos[:, None]).any(1)
    tail_rows = (pos + 1) % 4 != 0
    own_in_tail = bool(has_own[tail_rows].all())
    srt = torch.sort(torch.where(valid, x, torch.full_like(x, 1 << 40)), dim=1).values
    dup = ((srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] < (1 << 40))).any(1)
    # whole blocks: per row, the count of each block's tokens; the own block (pos // 4) may be partial
    blk = torch.where(valid, x // COMPRESS, torch.full_like(x, -1))
    whole = True
    for j in range(real_rows):
        b = blk[j][blk[j] >= 0]
        ub, cnt = torch.unique(b, return_counts=True)
        other = ub != int(pos[j]) // COMPRESS
        if bool((cnt[other] != COMPRESS).any()):
            whole = False
            break
    ok = prefix and bool((counts >= 1).all()) and not bool(dup.any()) and causal and own_in_tail and whole
    return {"P": P, "rows": real_rows, "valid_min": int(counts.min()), "valid_max": int(counts.max()),
            "valid_mean": round(float(counts.float().mean()), 1), "sentinel_tail": prefix, "every_row_has_a_key": bool((counts >= 1).all()),
            "no_duplicates": not bool(dup.any()), "causal": causal, "own_in_tail": own_in_tail,
            "own_block_skipped": int((~has_own).sum()), "blocks_whole": whole, "pass": ok}


def union_sizes(idx, real_rows: int, tile_rows: int) -> dict:
    """Per tile of `tile_rows` consecutive rows (whole tiles within the real rows): the union of the rows' valid ids, in tokens and in
    4-token blocks; and the K/V bytes a tile that reads its union once moves, against per-row gathers (sparse_sdpa reads every row's own
    list: rows x valid ids x 1 KB)."""
    import torch
    sizes, blocks, ratio = [], [], []
    for t0 in range(0, real_rows - tile_rows + 1, tile_rows):
        x = idx[t0:t0 + tile_rows]
        v = x[x != MASKED]
        u = torch.unique(v)
        sizes.append(int(u.numel()))
        blocks.append(int(torch.unique(u // COMPRESS).numel()))
        ratio.append(u.numel() / max(1, v.numel()))
    if not sizes:
        return {"tiles": 0}
    s = torch.tensor(sizes, dtype=torch.float64)
    b = torch.tensor(blocks, dtype=torch.float64)

    def q(t, p):
        return int(torch.quantile(t, p).item())
    return {"tile_rows": tile_rows, "tiles": len(sizes), "union_tokens_median": q(s, 0.5), "union_tokens_p90": q(s, 0.9),
            "union_tokens_max": int(s.max()), "union_tokens_mean": round(float(s.mean()), 1), "union_blocks_median": q(b, 0.5),
            "union_blocks_p90": q(b, 0.9), "union_blocks_max": int(b.max()),
            "kv_read_vs_per_row_gather": round(float(sum(sizes)) / max(1.0, float((idx[:len(sizes) * tile_rows] != MASKED).sum())), 4),
            "kv_read_mb": round(sum(sizes) * 2 * HEAD_DIM * 2 / 1e6, 1),
            "per_row_gather_mb": round(float((idx[:len(sizes) * tile_rows] != MASKED).sum()) * 2 * HEAD_DIM * 2 / 1e6, 1)}


def synthetic_indices(P: int, rows: int, real_rows: int, blocks: int, seed: int = 0, cap: int = 2080, stray: int | None = None):
    """Index rows under the demo's contract for a slab at position P (slab_check qsa-synthetic): row j < real_rows (position P + j) lists
    `blocks` random complete blocks before its own block (all of them when there are fewer: at P = 0 the causal prefix, as the top-k
    gives it), in random order, then its own block's tokens up to itself, then sentinels. Rows past real_rows (a padded slab) hold only
    sentinels, except that `stray` (an id past the cache) leads the first padding row: the kernel must pass it over."""
    import torch
    g = torch.Generator().manual_seed(seed)
    idx = torch.full((rows, cap), MASKED, dtype=torch.int64)
    for j in range(real_rows):
        pos = P + j
        own = pos // COMPRESS
        picks = torch.randperm(own, generator=g)[:blocks]
        row = torch.cat([(picks[:, None] * COMPRESS + torch.arange(COMPRESS)[None, :]).flatten(), torch.arange(own * COMPRESS, pos + 1)])
        if row.numel() > cap:
            raise ValueError(f"row {j}: {row.numel()} ids past the capacity {cap}")
        idx[j, : row.numel()] = row
    if stray is not None and real_rows < rows:
        idx[real_rows, 0] = stray
    return idx


def oracle(q, idx, cache, real_rows: int, batch: int = 64, bf16_scores: bool = False):
    """The float64 attention of one device's local heads: q [H, rows, 256], idx [rows, CAP] (int64), cache [T, 512] ([V | K] rows);
    out [H, real_rows, 256] float64 over each row's valid ids only. bf16_scores: the scores rounded to bf16 before the exp and the
    probabilities to bf16 before P V, as both kernels keep them (sparse_sdpa's cb_qk_im, ours cb_qk), everything else float64: what
    the bf16 scores alone cost on these inputs (the MTP layer's hypothesis, docs/tt/prefill-rp3-qsa.md §7)."""
    import torch
    H = q.shape[0]
    out = torch.zeros(H, real_rows, HEAD_DIM, dtype=torch.float64)
    k_all = cache[:, HEAD_DIM:].double()
    v_all = cache[:, :HEAD_DIM].double()
    for r0 in range(0, real_rows, batch):
        r1 = min(real_rows, r0 + batch)
        x = idx[r0:r1]
        valid = x != MASKED
        ids = torch.where(valid, x, torch.zeros_like(x))
        k = k_all[ids]                                             # [b, CAP, 256]
        v = v_all[ids]
        s = torch.einsum("hbd,bkd->hbk", q[:, r0:r1].double(), k)
        if bf16_scores:
            s = s.float().bfloat16().double()
        s = (s * SCALE).masked_fill(~valid.unsqueeze(0), -math.inf)       # (SCALE = 1/16: exact in any format)
        if bf16_scores:
            e = torch.exp(s - s.max(-1, keepdim=True).values)
            pb = e.float().bfloat16().double()
            out[:, r0:r1] = torch.einsum("hbk,bkd->hbd", pb, v) / e.sum(-1, keepdim=True)
        else:
            p = torch.softmax(s, dim=-1)
            out[:, r0:r1] = torch.einsum("hbk,bkd->hbd", p, v)
    return out


def stats(got, want) -> dict:
    import torch
    g, w = got.double().flatten(), want.double().flatten()
    if not bool(torch.isfinite(g).all()):
        return {"finite": False}
    gc, wc = g - g.mean(), w - w.mean()
    return {"finite": True, "pcc": round(float((gc @ wc) / (gc.norm() * wc.norm() + 1e-300)), 7),
            "rel": float(f"{float((g - w).norm() / (w.norm() + 1e-300)):.4g}"), "max_abs": float(f"{float((g - w).abs().max()):.4g}")}


def flash_split_model(q, k, v, take, bounds, chunk: int = 128, merge_bf16: bool = True):
    """One 32-row query tile's union-tile flash attention as the device keeps its state (qsa.slab option 2's numerics, docs/tt/
    prefill-rp3-qsa.md §9): scores, probabilities, the running max, sum and output rounded to bf16 between key chunks (the kernel's CBs),
    P V and the corrections in fp32 within a chunk; the chunks [bounds[i], bounds[i + 1]) are separate segments (one: the one-program
    kernel), each keeping its own state, merged against the overall max (each corrected once; accumulated in bf16 as the merge compute's
    packer accumulates, or in fp32) and normalized, the result rounded to bf16. q [H, 32, D], k and v [n, D] (n a multiple of chunk),
    take [32, n] bool (the rows' keys). Returns [H, 32, D] float."""
    import torch
    bf = lambda x: x.float().bfloat16().float()                  # noqa: E731
    H, R, D = q.shape
    segs = []
    for c0, c1 in zip(bounds, bounds[1:]):
        m = torch.full((H, R), -1e30)
        s_sum = torch.zeros(H, R)
        o = torch.zeros(H, R, D)
        for c in range(c0, c1):
            ks = slice(c * chunk, (c + 1) * chunk)
            s = bf(torch.einsum("hrd,kd->hrk", q, k[ks]))
            s = bf(s + torch.where(take[:, ks], 0.0, -998244352.0)[None])
            m_new = bf(torch.maximum(m, s.max(-1).values))
            p = bf(torch.exp((s - m_new[..., None]) * SCALE))
            corr = bf(torch.exp((m - m_new) * SCALE))
            s_sum = bf(s_sum * corr + p.sum(-1))
            o = bf(o * corr[..., None] + torch.einsum("hrk,kd->hrd", p, v[ks]))
            m = m_new
        segs.append((m, s_sum, o))
    if len(segs) == 1:
        m, s_sum, o = segs[0]
        return bf(o / s_sum[..., None])
    acc = bf if merge_bf16 else (lambda x: x)
    m = torch.stack([s[0] for s in segs]).max(0).values
    s_sum, o = torch.zeros(H, R), torch.zeros(H, R, D)
    for ms, ls, os_ in segs:
        c = bf(torch.exp((ms - m) * SCALE))
        s_sum = acc(s_sum + ls * c)
        o = acc(o + os_ * c[..., None])
    return bf(o / s_sum[..., None])
