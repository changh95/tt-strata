"""tt/tools/prefill_cpu_stats.py's statistics (RP0 C1 and D4) on hand-made selections and routing; no model is run."""
import pytest

torch = pytest.importorskip("torch")
import prefill_cpu_stats as S  # noqa: E402


def mask_of(rows: int, keys: int, picks: dict) -> "torch.Tensor":
    m = torch.zeros(rows, keys, dtype=torch.bool)
    for r, blocks in picks.items():
        for b in blocks:
            m[r, b * 4:(b + 1) * 4] = True
    return m


def test_a_tile_union_counts_distinct_complete_blocks_once():
    m = mask_of(8, 64, {0: [0, 1, 2], 1: [1, 2, 3], 2: [9], 3: [15]})   # row 3's block 15 is past the first row's complete blocks
    assert S.union_blocks(m[0:4], 10) == 2                              # first row 10: 2 complete blocks (0, 1)
    assert S.union_blocks(m[0:4], 39) == 5                              # first row 39: 10 complete blocks (0..9): {0,1,2,3,9}
    assert S.union_blocks(m[0:4], 63) == 6                              # all 16 blocks complete: block 15 counts too


def test_tile_unions_start_at_the_sparse_rows_and_use_full_tiles_only():
    rows = S.SPARSE_FROM + 70
    m = torch.zeros(rows, rows, dtype=torch.bool)
    m[S.SPARSE_FROM:, :4 * 512] = True                                  # every sparse row picks the first 512 blocks
    out = S.tile_unions(m, [32, 64])
    assert all(u == 512 for u in out[32]) and len(out[32]) == (rows - ((S.SPARSE_FROM + 31) // 32) * 32) // 32
    assert S.summarize_c1({"x/3": out})["32"]["union_over_512"]["median"] == 1.0
    assert S.summarize_c1({"x/3": out})["32"]["kv_read_vs_per_row"]["median"] == round(512 / (512 * 32), 4)


def test_window_load_counts_experts_and_chip_pairs():
    ind = torch.zeros(4096, 10, dtype=torch.int16)
    ind[:, :] = torch.arange(10, dtype=torch.int16)                     # every token picks experts 0..9: all on chip 0
    w = S.window_load(ind, 0, 2048)
    assert w["max_expert"] == 2048 and w["experts_used"] == 10 and w["chip_pairs"] == [20480, 0, 0, 0] and w["busiest_chip_share"] == 1.0
    assert w["experts_over"]["256"] == 10
    ind[:, 5:] += 128 * 3                                               # experts 384..388 on chip 3
    assert S.window_load(ind, 0, 2048)["chip_pairs"] == [10240, 0, 0, 10240]
    rows = S.routing_windows([ind, ind], 2048)
    assert [(r["layer"], r["start"], r["rows"]) for r in rows] == [(0, 0, 2048), (0, 2048, 2048), (1, 0, 2048), (1, 2048, 2048)]
    assert S.summarize_d4(rows)["windows"] == 4
