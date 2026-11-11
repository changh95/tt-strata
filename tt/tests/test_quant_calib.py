"""tt/quant/calib.py: window cutting, the 8-gram disjointness and the seeded choice (torch-free; the tokenizer is a stand-in)."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quant"))
import calib as C  # noqa: E402


def test_windows_are_full_consecutive_and_the_tail_is_dropped():
    ids = list(range(10))
    assert C.windows(ids, 4) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert C.windows(ids[:3], 4) == []


def test_ngram_overlap_is_found_anywhere_in_a_window_and_short_sequences_never_overlap():
    grams = C.ngram_set([[1, 2, 3, 4, 5, 6, 7, 8, 9]], n=8)
    assert len(grams) == 2
    assert C.overlaps([0, 0, 2, 3, 4, 5, 6, 7, 8, 9, 0], grams, n=8)             # 2..9 is an 8-gram of the gate text
    assert not C.overlaps([1, 2, 3, 4, 5, 6, 7, 0, 9], grams, n=8)               # 7 of 8 equal is not shared
    assert not C.overlaps([1, 2, 3], grams, n=8) and C.ngram_set([[1, 2, 3]], n=8) == set()


def test_choose_drops_overlapping_windows_counts_them_and_is_seeded():
    gate = C.ngram_set([[7] * 9], n=8)
    cands = [(f"w{i}", [i] * 12) for i in range(6)] + [("bad", [7] * 12)]
    a, dropped_a = C.choose(cands, 4, gate, random.Random(5), n=8)
    b, dropped_b = C.choose(cands, 4, gate, random.Random(5), n=8)
    assert [n for n, _ in a] == [n for n, _ in b] and dropped_a == dropped_b                  # same seed, same choice
    assert "bad" not in [n for n, _ in a] and len(a) == 4
    everything, dropped = C.choose(cands, 99, gate, random.Random(1), n=8)
    assert len(everything) == 6 and dropped == 1                                                # asking for more than exist returns what is clean, and says one was dropped


def test_the_digest_depends_on_names_and_ids_and_the_gate_text_is_not_in_the_repo_sources():
    a = C.digest([("x", [1, 2]), ("y", [3])])
    assert a == C.digest([("x", [1, 2]), ("y", [3])]) and a != C.digest([("x", [1, 2]), ("y", [4])]) and a != C.digest([("z", [1, 2]), ("y", [3])])
    # the gate's code segment is tt/tools/gguf_header.py and its docs segment comes from docs/tt-style text: neither directory is a calibration source
    for category in ("docs", "code", "multilingual"):
        for f in C.gather_files(category):
            rel = f.relative_to(C.ROOT).parts
            assert rel[0] != "tt" and not (rel[0] == "docs" and len(rel) > 2), rel
    assert not any(f.name == "README.de.md" for f in C.gather_files("multilingual"))
