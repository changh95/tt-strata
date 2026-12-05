"""The CPU side of the slab indexer check (P1 RP3b step (a), docs/tt/prefill-rp3b-indexer.md): the demo's expansion of top-k block ids to
token ids as a torch model, the closed form step (b)'s kernel will compute, the bit-equality of our index rows with the demo's, the
float64 oracle of the block selection, and the ties at the top-k's boundary. torch only, no device.

The demo's chain (ttnn/qsa.py; row j of a slab at P is position p = P + j):
  per-row inputs, `derive_qsa_chunk_inputs` (:1626-1655): context = p + 1, complete = context >> 2, selected = min(complete, 512),
    lo = selected << 2, hi = lo + (context & 3); row_keep_bits = (slot < lo) * 0xFFFFFFFF; row_fill = (slot + ((complete - selected) << 2))
    * (lo <= slot < hi) | (slot >= hi) * 0xFFFFFFFF, over the 2080 slots;
  the expansion, `_sparse_indices_slab_demo`'s tail: ((ids << 2) repeated 4 times + [0, 1, 2, 3] ..., then 32 sentinels) & keep | fill.
The top-k's ids come sorted by score, descending (topk_large_indices_nanobind.cpp: "sorted descending"); a row with fewer than 512
complete blocks has its masked blocks last, and the keep window drops them.
"""
from __future__ import annotations

MASKED = 0xFFFFFFFF
TOPK = 512
RATIO = 4
BUDGET = TOPK * RATIO      # 2048
CAP = 2080
U32 = 0xFFFFFFFF


def positions(P: int, rows: int):
    import torch
    return torch.arange(rows, dtype=torch.int64) + int(P)


def chain_inputs(pos):
    """The demo's per-row keep and fill rows ([n, 2080] int64 of uint32 words) for absolute positions `pos` [n], op for op
    (derive_qsa_chunk_inputs, qsa.py:1626-1655)."""
    import torch
    slots = torch.arange(CAP, dtype=torch.int64)[None, :]
    context = (pos + 1)[:, None]
    complete = context >> 2
    selected = torch.clamp(complete, max=TOPK)
    lo = selected << 2
    tail_count = context & (RATIO - 1)
    hi = lo + tail_count
    keep = (slots < lo).long() * U32
    skipped = complete - selected
    tail_ids = slots + (skipped << 2)
    tail_bits = ((slots >= lo) & (slots < hi)).long()
    fill = (tail_ids * tail_bits) | ((slots >= hi).long() * U32)
    return keep & U32, fill & U32


def chain_model(ids, pos):
    """The demo's expansion chain on top-k block ids [n, 512] (int64) at absolute positions `pos` [n]: [n, 2080] uint32 words as int64."""
    import torch
    keep, fill = chain_inputs(pos)
    starts = (ids.long() << 2) & U32
    repeated = starts.repeat_interleave(RATIO, dim=1)
    offsets = torch.arange(RATIO, dtype=torch.int64).repeat(TOPK)[None, :]
    expanded = (repeated + offsets) & U32
    template = torch.cat([expanded, torch.full((ids.shape[0], CAP - BUDGET), MASKED, dtype=torch.int64)], dim=1)
    return ((template & keep) | fill) & U32


def closed_form(ids, pos):
    """The same rows from the block ids and the position alone (what step (b)'s expansion kernel computes): slot i < lo takes
    4 * ids[i / 4] + i % 4, lo <= i < hi the own incomplete block's tokens 4 * complete + (i - lo), the rest the sentinel."""
    import torch
    slots = torch.arange(CAP, dtype=torch.int64)[None, :]
    context = (pos + 1)[:, None]
    complete = context >> 2
    lo = torch.clamp(complete, max=TOPK) << 2
    hi = lo + (context & (RATIO - 1))
    picked = torch.cat([(ids.long() << 2).repeat_interleave(RATIO, dim=1)
                        + torch.arange(RATIO, dtype=torch.int64).repeat(TOPK)[None, :],
                        torch.zeros(ids.shape[0], CAP - BUDGET, dtype=torch.int64)], dim=1)
    tail = (complete << 2) + (slots - lo)
    return torch.where(slots < lo, picked, torch.where(slots < hi, tail, torch.full_like(picked, MASKED))) & U32


def chip_block_rows(rows: int, chips: int = 4, block_rows: int = 512) -> list[tuple[int, int]]:
    """Each chip's slab rows under tt/slab/indexer.py's split (block c mod nb), and where its rows land after the gather (the first
    `rows` rows of [b(0 mod nb), b(1 mod nb), ...] are the slab's own order)."""
    nb = rows // block_rows
    return [((c % nb) * block_rows, (c % nb + 1) * block_rows) for c in range(chips)]


def selected_blocks(row, pos: int) -> list[int]:
    """The complete blocks a demo index row selects: the first lo = 4 * min(complete, 512) slots hold them, 4 tokens each."""
    complete = (int(pos) + 1) >> 2
    lo = min(complete, TOPK) * RATIO
    return [int(x) >> 2 for x in row[:lo:RATIO].tolist()]


def bitequal(ours: list, demo: list, real_rows: int) -> dict:
    """Ours against the demo's index rows, per chip ([rows, 2080] int64 each): the rows that differ in any word (all rows, the padding
    of a padded slab included, and the real rows), the first such row, and the real rows whose selected set differs (the slab QSA reads
    a row's ids as a set: order alone would not change the prompt state)."""
    import torch
    chips = []
    for o, d in zip(ours, demo):
        if tuple(o.shape) != tuple(d.shape):
            chips.append({"shape": [list(o.shape), list(d.shape)], "equal": False})
            continue
        diff = (o != d).any(1)
        rr = min(real_rows, int(o.shape[0]))
        so = torch.sort(o[:rr], dim=1).values
        sd = torch.sort(d[:rr], dim=1).values
        chips.append({"equal": not bool(diff.any()), "rows_differ": int(diff.sum()), "real_rows_differ": int(diff[:rr].sum()),
                      "first_row": int(diff.nonzero()[0]) if bool(diff.any()) else None,
                      "real_rows_set_differ": int((so != sd).any(1).sum())})
    return {"pass": bool(chips) and len(chips) == len(demo) and all(c.get("equal") for c in chips), "chips": chips}


def exact_scores(q, keys, rows_sel, blocks: int):
    """Float64 scores sum_h relu(q_h . k_b) for the given rows: q [H, rows, 128] (the device's bf16 index queries), keys [>= blocks, 128];
    [len(rows_sel), blocks]. The gate (128^-0.5 for every head) scales every score alike, so it does not change any ranking: left out."""
    import torch
    k = keys[:blocks].double()
    out = torch.zeros(len(rows_sel), blocks, dtype=torch.float64)
    qs = q[:, rows_sel].double()
    for h in range(qs.shape[0]):
        out += torch.relu(qs[h] @ k.T)
    return out


def oracle(q, keys, idx, P: int, real_rows: int, blocks: int, batch: int = 128) -> dict:
    """The demo's selection against the exact one, over the real rows with more than 512 complete blocks (fewer: every block is taken):
    per row the overlap |S_demo & S_exact| / 512 and the exact score mass the demo's set keeps (sum over S_demo / sum over S_exact)."""
    import torch
    pos = positions(P, real_rows)
    complete = (pos + 1) >> 2
    rows = [j for j in range(real_rows) if int(complete[j]) > TOPK]
    if not rows:
        return {"rows": 0}
    overlap, mass = [], []
    for r0 in range(0, len(rows), batch):
        sel = rows[r0:r0 + batch]
        s = exact_scores(q, keys, sel, blocks)
        for i, j in enumerate(sel):
            c = int(complete[j])
            row = s[i, :c]
            exact = torch.topk(row, TOPK).indices
            demo = torch.tensor(selected_blocks(idx[j], int(pos[j])), dtype=torch.int64)
            inter = len(set(exact.tolist()) & set(demo.tolist()))
            overlap.append(inter / TOPK)
            mass.append(float(row[demo].sum() / row[exact].sum()))
    ov, ms = torch.tensor(overlap, dtype=torch.float64), torch.tensor(mass, dtype=torch.float64)
    return {"rows": len(rows), "overlap_median": round(float(ov.median()), 4), "overlap_p10": round(float(torch.quantile(ov, 0.1)), 4),
            "overlap_min": round(float(ov.min()), 4), "rows_exact": int((ov == 1.0).sum()),
            "mass_median": round(float(ms.median()), 6), "mass_min": round(float(ms.min()), 6)}


def boundary_ties(masked, P: int, row0: int, real_rows: int) -> dict:
    """In one chip's masked bf16 scores [512, blocks] (slab rows row0 .. row0 + 511): the real rows with more than 512 complete blocks
    whose 512th-largest score is shared by blocks the top-k could not all take (which of them it takes is its tie order)."""
    import torch
    rows = tied = 0
    spare = []
    for i in range(int(masked.shape[0])):
        j = row0 + i
        if j >= real_rows:
            break
        c = (P + j + 1) >> 2
        if c <= TOPK:
            continue
        rows += 1
        row = masked[i, :c].float()
        v = torch.sort(row, descending=True).values
        t = v[TOPK - 1]
        same = int((row == t).sum())
        inside = int((v[:TOPK] == t).sum())
        if same > inside:
            tied += 1
            spare.append(same - inside)
    return {"rows": rows, "rows_tied_at_boundary": tied, "tied_left_out_max": max(spare) if spare else 0,
            "tied_left_out_mean": round(sum(spare) / len(spare), 2) if spare else 0.0}
