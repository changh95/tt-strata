"""tt/resident/r6_engine.py's host sampler (P1 R6.1): the streamers' top-K lists merged (merge_candidates) and the draw (draw:
temperature, top-k, top-p, the random number of (seed, position)). CPU only, no pack."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tt" / "resident"))
import r6_engine as R  # noqa: E402

K = 64


def _key_of(b):  # (sampling.hpp key_of: bf16 bits -> an unsigned key in the order of the values)
    return torch.where(b & 0x8000 != 0, ~b & 0xFFFF, b | 0x8000)


def _lists(logits, streamers, k=K):
    """the streamers' lists as streamer_writer.cpp writes them: each a contiguous vocab slice's top k (larger first, the smaller id
    first on equal keys), cleared entries key 0 / id 0xffffffff"""
    bits = logits.bfloat16().view(torch.int16).to(torch.int64) & 0xFFFF
    keys = _key_of(bits)
    V = len(logits)
    out_k, out_i = torch.zeros(streamers, k, dtype=torch.int64), torch.full((streamers, k), 0xFFFFFFFF, dtype=torch.int64)
    for s in range(streamers):
        lo, hi = s * V // streamers, (s + 1) * V // streamers
        kk, ii = keys[lo:hi], torch.arange(lo, hi)
        order = sorted(range(hi - lo), key=lambda j: (-int(kk[j]), int(ii[j])))[:k]
        out_k[s, : len(order)] = kk[order]
        out_i[s, : len(order)] = ii[order]
    return out_k, out_i


def test_the_merged_candidates_are_the_global_top_k_with_the_argmax_tie_rule():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(5000, generator=g) * 4
    logits[[17, 4000]] = 30.0  # (a tie at the top: the smaller id first)
    keys, ids = _lists(logits, 24)
    vals, got = R.merge_candidates(keys.numpy().astype("uint32"), ids.numpy().astype("uint32"), K)
    b = logits.bfloat16().float()
    want = sorted(range(len(b)), key=lambda j: (-float(b[j]), j))[:K]
    assert got.tolist() == want
    assert vals.tolist() == b[want].tolist()
    assert int(got[0]) == 17


def test_greedy_parameters_take_the_first_candidate():
    vals, ids = torch.tensor([3.0, 2.0, 1.0]), torch.tensor([7, 5, 9])
    assert R.draw(vals, ids, (0.0, 20, 1.0, 1), 10) == 7
    assert R.draw(vals, ids, (0.8, 1, 1.0, 1), 10) == 7
    assert R.draw(vals, ids, (0.8, 20, 1e-9, 1), 10) == 7  # (top-p: only the first)


def test_a_seeded_draw_repeats_and_depends_on_the_position():
    g = torch.Generator().manual_seed(1)
    vals, ids = torch.sort(torch.randn(K, generator=g), descending=True)[0], torch.arange(100, 100 + K)
    s = (1.0, 64, 1.0, 1234)
    a = [R.draw(vals, ids, s, p) for p in range(200)]
    assert a == [R.draw(vals, ids, s, p) for p in range(200)]
    assert len(set(a)) > 10


def test_the_draws_follow_temperature_top_k_then_top_p():
    vals = torch.tensor([2.0, 1.5, 1.0, 0.5, 0.0, -1.0])
    ids = torch.arange(len(vals))
    T, k, top_p = 0.7, 4, 0.9
    p = torch.softmax(vals[:k].double() / T, 0)
    c = torch.cumsum(p, 0)
    p = p * ((c - p) < top_p)
    p = p / p.sum()
    n = 20000
    cnt = torch.zeros(len(vals))
    for i in range(n):
        cnt[R.draw(vals, ids, (T, k, top_p, 1 + i), 0)] += 1
    assert cnt[k:].sum() == 0
    assert torch.allclose(cnt[:k].double() / n, p, atol=0.015), (cnt / n, p)


def test_the_host_path_of_a_sampled_token_is_fast():
    """R6.1b: the host's share of a sampled token — merging 4 chips x 32 streamers' top-64 lists and the draw — stays far below the
    device step (smoke-resident-b: 12.7 vs 8.5 ms a token came from reading the 32 streamers' L1 areas, now one DRAM read a chip)"""
    import time
    import numpy as np
    g = np.random.default_rng(3)
    keys = g.integers(0x8000, 0xC000, size=(128, K), dtype=np.uint32)
    ids = g.integers(0, 248320, size=(128, K), dtype=np.uint32)
    t0 = time.perf_counter()
    for p in range(200):
        vals, top = R.merge_candidates(keys, ids, K)
        R.draw(vals, top, (0.8, 20, 0.95, 7), p)
    per = (time.perf_counter() - t0) / 200
    assert per < 0.5e-3, per


def test_the_random_number_is_uniform_and_seeded():
    import numpy as np
    u = np.array([R.uniform(5, p) for p in range(20000)])
    assert 0.0 <= u.min() and u.max() < 1.0 and abs(u.mean() - 0.5) < 0.01
    assert R.uniform(5, 7) == R.uniform(5, 7) != R.uniform(6, 7)
