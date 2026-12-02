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


def test_the_engines_gated_attention_with_the_qsa_layer_is_qsa_below_2048():
    """flashnext.qsa_layer's per-chip weights (6 query heads | gates | the pair's KV head, (1 + w) norms, o_proj's columns) through
    torch_step's attention formula (dense over 0 .. P: QSA selects every token below 2,048) give the oracle's output"""
    pytest.importorskip("ttnn")
    import math
    import os
    os.environ.setdefault("RESIDENT_MODEL", "flashnext")
    import flashnext as FN
    from qwen36_resident import model as M
    w = _weights(3)
    names = dict(qg="q_proj", k="k_proj", v="v_proj", out="o_proj", q_norm="q_norm", k_norm="k_norm")

    class Src:
        def layer(self, i, name):
            part = name.split(".")
            if part[1] == "indexer":  # (R4.1b-2 with RESIDENT_QSA_INPLACE: the indexer's columns and norms)
                return w[{"index_qk_proj": "index_qk", "q_layernorm": "index_q_norm", "k_layernorm": "index_k_norm"}[part[2]]].float()
            key = part[1].removesuffix("_proj") if "_proj" in name else part[1]
            return w[{"q": "qg", "k": "k", "v": "v", "o": "out", "q_norm": "q_norm", "k_norm": "k_norm"}[key]].float()

    d = M.Dims(4, 8)
    quant, FN.quantize = FN.quantize, (lambda t, dt: t)
    try:
        attn, out = FN.qsa_layer(Src(), 3, d)
    finally:
        FN.quantize = quant
    orc = Q.oracle(w)
    g = torch.Generator().manual_seed(4)
    P = 41
    xs = torch.randn(P + 1, Q.H, generator=g)
    _, st, _ = Q.oracle_run(orc, xs[:P])
    want, st2, _ = Q.oracle_run(orc, xs[P:P + 1], st, P)
    cos, sin = M.rope_tables(P)
    h = torch.zeros(M.HIDDEN)
    h[:Q.H] = Q.bf16(xs[P]).float()
    tot = torch.zeros(M.HIDDEN)
    for chip, cw in enumerate(attn["chips"]):
        y = M.bf16(h @ cw["Wq"])
        q = y[: d.aq].view(d.h, M.HD)
        gate = y[d.gate0: d.k0].view(d.h, M.HD)
        k, v = y[d.k0: d.v0], y[d.v0: d.v0 + M.HD]
        qn = M.rope(M.rmsnorm(q, attn["wq"] / math.sqrt(M.HD)), cos, sin)
        kn = M.bf16(M.rope(M.rmsnorm(k, attn["wk"]), cos, sin))
        kv = chip // 2
        K = torch.cat([st.keys[0, kv].float(), kn[None]])
        V = torch.cat([st.values[0, kv].float(), v[None]])
        o = M.bf16((torch.softmax(qn @ K.T, dim=-1) @ V) * torch.sigmoid(gate)).flatten()
        tot += o @ out[chip]
        assert float((kn - st2.keys[0, kv, P].float()).norm() / st2.keys[0, kv, P].float().norm()) < 1e-2
    rel = float((tot[:Q.H] - want[0].float()).norm() / want[0].float().norm())
    print(f"engine attention vs QSA oracle: rel {rel:.2e}")
    assert rel < 2e-2, rel
