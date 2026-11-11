"""tt/quant/tune_layer.py: the train/validation split and the choice of experts under test (the rest needs the checkpoint)."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quant"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ref"))
import tune_layer as T  # noqa: E402


def test_every_fifth_segment_is_validation_and_nothing_is_lost_or_shared():
    items = [SimpleNamespace(name=f"s{i}") for i in range(12)]
    train, val = T.split(items, 5)
    assert [i.name for i in val] == ["s4", "s9"] and len(train) == 10
    assert {i.name for i in train} | {i.name for i in val} == {i.name for i in items} and not ({i.name for i in train} & {i.name for i in val})


def test_subset_is_spread_over_the_traffic_ranking_and_skips_experts_without_validation_rows():
    counts = [100 - e for e in range(64)]                                        # expert 0 is the busiest
    rows = {e: 20 for e in range(64)}
    rows[0] = 2                                                                  # too few validation rows: never chosen
    chosen = T.pick_subset(counts, 8, rows)
    assert len(chosen) == 8 and 0 not in chosen and chosen == sorted(chosen)    # busier first = lower index here
    assert chosen[0] <= 2 and chosen[-1] >= 50                                  # busy and quiet experts are both there
    assert T.pick_subset(counts, 100, rows) == [e for e in range(1, 64)]         # fewer eligible experts than asked: all of them, busiest first
    assert T.pick_subset([5, 5], 4, {0: 0, 1: 0}) == []
