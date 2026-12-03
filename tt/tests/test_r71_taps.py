"""r2_check.verify_round_checks (P1 R7.1, verify2 --taps): the NR-row stage checks from hub taps, CPU only. Taps and R dumps built from
the per-row references themselves (fn_hc.HcRef, one per row) must check out: the DJ round and x_in from the device's own inputs exact, the
write and every stage against the references close, i.e. the plumbing (tap rows -> fn_hcb's tiny tiles, half and round indexing) holds."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "resident"))
import fn_hc as HC  # noqa: E402
import fn_hcb as HB  # noqa: E402
import r2_check as RC  # noqa: E402


def _gw(seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    w = {"norm": 0.1 * torch.randn(4 * 2560, generator=g), "down": 0.02 * torch.randn(320, 4 * 2560, generator=g),
         "up": 0.05 * torch.randn(4 * 2560, 320, generator=g), "inject": 0.02 * torch.randn(4, 4 * 2560, generator=g)}
    return HC.gr_device(w)


def test_taps_built_from_the_references_check_out():
    nr, L = 2, 0
    grs = {(L, "attn"): _gw(1), (L, "mlp"): _gw(2)}
    g = torch.Generator().manual_seed(3)
    refs = []
    for u in range(nr):
        rf = HC.HcRef(grs)
        rf.start(HC.bf16(torch.randn(3072, generator=g)))
        for block in ("attn", "mlp"):
            _, a = rf.read(L, block, 3072)
            rf.write(a, torch.randn(3072, generator=g))
        refs.append(rf)
    R_dev = torch.stack([torch.stack(rf.halves()) for rf in refs], dim=1)  # [halves, nr, 4, 2560]
    taps = {}
    for half, block in enumerate(("attn", "mlp")):
        h, r0 = 2 * L + half, RC.hc_r0(L) + 3 * half
        v = HB.dj_round(R_dev[h], grs[(L, block)], nr)
        t = torch.zeros(nr, 3072)
        for k in range(96):
            t[:, 32 * k: 32 * k + 32] = v.get(k)
        taps[r0] = t
        x, _, _, _, _ = HB.post_rows(R_dev[h], v, grs[(L, block)], nr, tf32=True)
        taps[r0 + 1] = torch.cat([x, torch.zeros(nr, 512)], dim=1)
        if half == 0:
            ys = [[e for e in rf.log if e["kind"] == "write"][h]["y"] for rf in refs]
            taps[r0 + 2] = torch.cat([torch.stack(ys), torch.zeros(nr, 512)], dim=1)
    out = RC.verify_round_checks(R_dev, taps, grs, L, False, refs)
    att, mlp = out["layer 0 attn"], out["layer 0 mlp"]
    for res in (att, mlp):
        assert res["DJ"]["P_rel"] == [0.0, 0.0] and res["DJ"]["ss_rel"] == [0.0, 0.0]
        assert max(res["DJ"]["P_rel_vs_ref"]) < 1e-2 and max(res["DJ"]["ss_rel_vs_ref"]) < 1e-2
        assert res["x_in"]["rel"] == [0.0, 0.0] and max(res["x_in"]["rel_vs_ref"]) < 2e-2 and res["x_in"]["pad_max"] == 0.0
    assert att["y"]["rel_vs_ref"] == [0.0, 0.0] and max(att["write"]["rel"]) < 1e-2
    assert "write" not in mlp  # (its y round, r0 + 5, is past the 5 taps)


def test_the_x_in_hypotheses_name_a_dropped_factor():
    """x_in_hypotheses: the device's x_in equal to post_rows' gives full ~ 0 and coefficients 1 on its own row; one built without r gives
    no_r ~ 0 and coefficients 1 / r"""
    nr, L = 2, 0
    gw = _gw(4)
    g = torch.Generator().manual_seed(5)
    R = torch.stack([HC.bf16(0.02 * torch.randn(3072, generator=g))[:2560][None].repeat(4, 1) for _ in range(nr)])  # [nr, 4, 2560]
    v = HB.dj_round(R, gw, nr)
    x, _, _, r, in0 = HB.post_rows(R, v, gw, nr, tf32=True)
    out = RC.x_in_hypotheses(R, v, gw, nr, x)
    assert max(out["hyp"]["full"]) < 1e-6 and min(out["hyp"]["no_r"]) > 0.5
    for u in range(nr):
        assert all(abs(c - 1) < 1e-2 for c in out["lstsq_coef_rows_branches"][u][u])
        assert all(abs(c) < 1e-2 for c in out["lstsq_coef_rows_branches"][u][1 - u])
    up = gw["up"][HC.up_k_order()]
    G = torch.sigmoid(torch.einsum("uk,kbj->ubj", HC.act7(in0).double(), up.double()).float())
    x_nor = HB.bf16((G * HC.gamma_device(gw["gamma"])[None] * HB.bf16(R)).sum(1))
    out = RC.x_in_hypotheses(R, v, gw, nr, x_nor)
    assert max(out["hyp"]["no_r"]) < 1e-6 and min(out["hyp"]["full"]) > 0.5
    for u in range(nr):
        assert all(abs(c * float(r[u, b]) - 1) < 2e-2 for b, c in enumerate(out["lstsq_coef_rows_branches"][u][u]))
