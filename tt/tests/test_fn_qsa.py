"""tt/resident/fn_qsa.py (P1 R4): the QSA decode mirror against the demo's value oracle (tt/qsa.py Qwen38QSA), CPU only."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "resident"))
import fn_qsa as Q  # noqa: E402
import r6_handoff as R6  # noqa: E402


def _weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *sh, s: (s * torch.randn(*sh, generator=g)).bfloat16()  # noqa: E731
    return dict(qg=r(2 * Q.NQ * Q.HD, Q.H, s=0.02), k=r(Q.NKV * Q.HD, Q.H, s=0.02), v=r(Q.NKV * Q.HD, Q.H, s=0.02),
                out=r(Q.H, Q.NQ * Q.HD, s=0.02), q_norm=r(Q.HD, s=0.1), k_norm=r(Q.HD, s=0.1),
                index_qk=r((Q.IH + 1) * Q.ID, Q.H, s=0.02), index_q_norm=r(Q.ID, s=0.1), index_k_norm=r(Q.ID, s=0.1))


def _oracle():
    try:
        return Q.oracle
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"the demo's QSA oracle: {e}")


def test_the_mirrors_rope_rows_are_the_demos():
    for p in (0, 1, 1000, 32767, 262143):
        cos, sin = Q.rope_rows([p])
        want = R6.rope_rows(p)
        assert torch.equal(cos[0], want[0]) and torch.equal(sin[0], want[1])


def test_the_engines_rope_table_is_the_mirrors():
    pytest.importorskip("ttnn")
    import os
    os.environ.setdefault("RESIDENT_MODEL", "flashnext")
    from qwen36_resident import model as M
    table = M.rope_compact(4097)
    for p in (0, 7, 4096):
        cos, sin = Q.rope_rows([p])
        want = torch.cat([cos[0, :32], sin[0, :32]]).view(torch.int16).numpy().astype("uint16")
        assert (table[p] == want).all()


def _decode_against_oracle(P0, steps, C, tie="low"):
    oracle = _oracle()
    w = _weights()
    orc = oracle(w)
    g = torch.Generator().manual_seed(1)
    xs = torch.randn(P0 + steps, Q.H, generator=g)
    _, st, _ = Q.oracle_run(orc, xs[:P0])
    cache = Q.Cache.from_oracle(st, w, C)
    rows = []
    for P in range(P0, P0 + steps):
        want, st, sel = Q.oracle_run(orc, xs[P:P + 1], st, P)
        got, info = Q.step(xs[P], w, cache, P, tie=tie)
        chosen = set(torch.nonzero(sel[0]).flatten().tolist())
        rel = float((got.float() - want[0].float()).norm() / want[0].float().norm())
        rows.append((P, rel, chosen == set(info["rows"].tolist()), len(chosen), info["ties"], chosen ^ set(info["rows"].tolist()),
                     info["scores"]))
        assert torch.equal(cache.kv[:, P, Q.HD:], st.keys[0, :, P]) and torch.equal(cache.kv[:, P, :Q.HD], st.values[0, :, P])
    return rows


def test_a_short_context_decode_is_the_oracles():
    """complete <= 512: every block and the tail; bit-exact (the output, and the K / V rows the mirror writes are the oracle's cache rows)"""
    for P, rel, same, n, _, _, _ in _decode_against_oracle(37, 6, 256):
        assert same and n == P + 1, (P, n)
        assert rel == 0.0, (P, rel)


def test_a_long_context_decode_selects_the_oracles_blocks():
    """complete > 512 (P >= 2051): the top-512 blocks and the tail, at the 4 phases of P % 4. With the oracle's own tie order
    (torch.topk) the mirror is the oracle; ReLU scores tie at 0 often (random weights: about 1 block in 10), so with another rule the
    sets differ, and only among the blocks tied at the 512th score."""
    for P, rel, same, n, ties, _, _ in _decode_against_oracle(2052, 4, 4096, tie="torch"):
        assert same, P
        assert n == 2048 + (P + 1) % 4, (P, n)
        # (0.0 at 3 of the 4 positions; up to ~1e-3 where the oracle's bf16 P . V over all P + 1 positions, the unselected masked to
        # exact zeros, groups its fp32 partial sums differently from the mirror's product over the selected rows)
        assert rel < 2e-3, (P, rel)
    for P, rel, same, n, ties, diff, scores in _decode_against_oracle(2052, 4, 4096, tie="low"):
        blocks = {r // 4 for r in diff if r < 4 * ((P + 1) // 4)}
        assert all(float(scores[b]) == ties["threshold"] for b in blocks), (P, ties)


def test_the_demo_row_harness_seeds_the_demos_layouts():
    """qsa_demo_rows.host_tensors: chip d's KV rows are head d // 2's [V | K] rows < P, the ring holds the open block's raw keys at
    slots p % 4 (the rest zero), the staging tile the cache rows of P's 32-row block, the compressed rows the blocks' keys"""
    import qsa_demo_rows as D
    w = _weights()
    orc = Q.oracle(w)
    g = torch.Generator().manual_seed(2)
    P = 70
    xs = torch.randn(P, Q.H, generator=g)
    _, st, _ = Q.oracle_run(orc, xs)
    t = D.host_tensors(st, P, 256, w)
    assert t["kv"].shape == (1, 4, 256, 512) and t["comp"].shape == (1, 1, 96, 128) and t["ring"].shape == (1, 1, 32, 128)
    for d in range(4):
        assert torch.equal(t["kv"][0, d, :P, 256:], st.keys[0, d // 2]) and torch.equal(t["kv"][0, d, :P, :256], st.values[0, d // 2])
    assert torch.equal(t["ring"][0, 0, :P % 4], st.raw_index_keys[0, P - P % 4:P]) and float(t["ring"][0, 0, P % 4:].abs().max()) == 0
    assert torch.equal(t["staging"][0, :, :P % 32], t["kv"][0, :, P - P % 32:P])
    assert torch.equal(t["comp"][0, 0, 5], Q.compressed_key(st.raw_index_keys[0, 20:24], w, 20))
