"""tt/resident/fn_hc.py: the engine's split hyper-connection read equals the demo's (reference.gated_residual_read) up to bf16 rounding."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "resident"))
import fn_hc  # noqa: E402
import fn_hc_check  # noqa: E402


@pytest.fixture(scope="module")
def ref():
    if not (fn_hc_check.DEMO / "reference.py").exists():
        pytest.skip("the demo's reference.py is not on this machine")
    return fn_hc_check.demo_reference()


def _w(seed, inject=True):
    g = torch.Generator().manual_seed(seed)
    w = {"norm": 0.1 * torch.randn(4 * 2560, generator=g), "down": 0.02 * torch.randn(320, 4 * 2560, generator=g),
         "up": 0.05 * torch.randn(4 * 2560, 320, generator=g)}
    if inject:
        w["inject"] = 0.02 * torch.randn(4, 4 * 2560, generator=g)
    return w


def test_the_split_read_equals_the_demos(ref):
    g = torch.Generator().manual_seed(1)
    R = torch.randn(4 * 2560, generator=g) * torch.tensor([0.5, 2.0, 8.0, 1.0]).repeat_interleave(2560)
    for inject in (True, False):
        w = _w(2, inject)
        x_ref, a_ref = fn_hc.read_demo(R, w, ref)
        x, a = fn_hc.read_engine(R, w, "fp32")
        assert fn_hc.pcc(x, x_ref) > 0.9999
        assert (a is None) == (a_ref is None)
        if a is not None:
            assert float((a - a_ref).abs().max()) < 0.02


def test_write_adds_the_scaled_output_to_every_branch():
    R = torch.zeros(4 * 2560)
    out = fn_hc.write(R, torch.tensor([1.0, 2.0, 0.0, 0.5]), torch.ones(2560)).reshape(4, 2560)
    assert out[:, 0].tolist() == [1.0, 2.0, 0.0, 0.5]


def test_block_float_rounding_matches_the_demos_bf4():
    w = torch.randn(32, 64)
    q = fn_hc.bfp_round(w, 3)
    assert q.reshape(2, 16, 64).abs().amax(1).ge(0).all()
    blocks = q.reshape(2, 16, 64)
    for i in range(2):
        for j in range(64):
            vals = blocks[i, :, j]
            scale = 2.0 ** (torch.frexp(w.reshape(2, 16, 64)[i, :, j].abs().max())[1].item() - 1 - 2)
            assert torch.allclose(vals / scale, torch.round(vals / scale))


# ---- R2 C1: the device decomposition (layout A) -------------------------------------------------------------------------------------

def _R(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(4, 2560, generator=g) * torch.tensor([0.5, 2.0, 8.0, 1.0])[:, None]


def test_the_device_read_equals_the_demos_without_rounding(ref):
    R = _R(3)
    for inject in (True, False):
        w = _w(4, inject)
        x_ref, a_ref = fn_hc.read_demo(R.reshape(-1), w, ref)
        x, a, _ = fn_hc.hc_read_device(R, fn_hc.gr_device(w, quant=lambda t: t.float()), fp32_slots=True)
        assert fn_hc.pcc(x, x_ref) > 0.9999
        if inject:
            assert float((a - a_ref).abs().max()) < 0.02
        xd, ad, _ = fn_hc.hc_read_device(R, fn_hc.gr_device(w))          # bfp8 weights, bf16 slots, HiFi2 operands
        assert fn_hc.pcc(xd, x_ref) > 0.999


def test_hi_lo_slots_keep_an_fp32_sum():
    v = torch.tensor([12345.678, 0.0012345, 3.3333333])
    assert torch.allclose(fn_hc._hilo(v), v, rtol=2 ** -15)


def test_the_ple_conv_taps_are_t9_t6_t3_t():
    pw = dict(key=torch.zeros(2560, 4 * 2560), value=torch.zeros(2560, 2560), nk=torch.zeros(4, 2560), nq=torch.zeros(4, 2560),
              nc=torch.zeros(4, 2560), taps=torch.zeros(4, 4, 2560))
    hist = [torch.full((4, 2560), float(i)) for i in range(9)]       # hist[i]: the row of t - 9 + i
    for k, want in enumerate((0.0, 3.0, 6.0)):
        pw["taps"] = torch.zeros(4, 4, 2560)
        pw["taps"][k] = 1.0
        R2, nc = fn_hc.ple_device_step(torch.zeros(4, 2560), torch.ones(2560), pw, hist)
        assert torch.allclose(R2, torch.nn.functional.silu(torch.tensor(want)).expand(4, 2560))   # V = 0: GV = 0, Nc = 0


def test_hcref_reads_writes_and_keeps_the_conv_rows():
    w = fn_hc.gr_device(_w(5), quant=lambda t: t.float())
    hc = fn_hc.HcRef({(0, "attn"): w, (0, "mlp"): w}, final=fn_hc.gr_device(_w(6, False), quant=lambda t: t.float()))
    x0 = torch.zeros(3072)
    x0[:2560] = torch.randn(2560)
    hc.start(x0)
    assert torch.equal(hc.R[2], x0[:2560])
    h, a = hc.read(0, "attn", 3072)
    assert h.shape == (3072,) and float(h[2560:].abs().max()) == 0 and a.shape == (4,)
    hc.write(a, torch.ones(3072))
    assert torch.allclose(hc.R[:, 0], x0[0] + a, atol=1e-6)
    assert hc.final(3072).shape == (3072,)


# ---- R2 D1: the device's own scheme and the model's weight layout (CPU) ---------------------------------------------------------------

def test_ss_device_is_the_sum_of_squares_at_bf16():
    R = _R(8)
    for c in range(4):
        R16 = fn_hc.bf16(R[:, 640 * c:640 * c + 640])
        exact = R16.double().pow(2).sum(-1).float()
        assert torch.allclose(fn_hc.ss_device(R16), exact, rtol=2 ** -7)
    # (640 elements: faces 0, 1 and half of face 2: columns 0..15 hold 24, columns 16..31 hold 16)
    assert torch.equal(torch.bincount(fn_hc._SS_COL), torch.tensor([24] * 16 + [16] * 16))


def test_the_ss_columns_are_the_32x32_tiles_columns():
    # a 32 x 32 bf16 tile in L1: faces 0..3 (16 x 16, row-major), face f at rows 16 (f // 2), columns 16 (f % 2); element e of the
    # linear order sits at face e // 256, face row (e % 256) // 16, face column e % 16
    col = torch.empty(1024, dtype=torch.long)
    for f in range(4):
        for r in range(16):
            for c in range(16):
                col[256 * f + 16 * r + c] = 16 * (f % 2) + c
    assert torch.equal(fn_hc._SS_COL, col[:640])


def test_the_dj_vector_round_trips():
    P, ss = torch.randn(4, 352), torch.randn(4)
    v = fn_hc.dj_vector(P, ss)
    assert v.shape == (3072,) and torch.equal(v[32 * (11 * 2 + 3): 32 * (11 * 2 + 3) + 32], P[2, 96:128])
    P2, ss2 = fn_hc.dj_unpack(v)
    assert torch.equal(P2, P) and torch.equal(ss2, ss)


def test_the_identity_preset_reads_the_plain_residual():
    """dj = 0, up = 0, gamma = 1 / 2: a = 2 sigmoid(0) = 1, G = 1 / 2, x_in = bf16(bf16(x) rsqrt(mean x^2 + eps)) (r2_check --preset)."""
    gw = dict(dj=torch.zeros(4, 2560, 352), up=torch.zeros(320, 4, 2560), gamma=torch.full((4, 2560), 0.5), inject=True)
    x = torch.randn(2560) * 3
    R = x[None].repeat(4, 1)
    xi, a, _ = fn_hc.hc_read_device(R, gw)
    assert torch.equal(a, torch.ones(4))
    plain = fn_hc.bf16(x * torch.rsqrt(x.pow(2).mean() + 1e-6))
    assert float((xi - plain).abs().max() / plain.abs().max()) < 2 ** -6


def _model():
    pytest.importorskip("ttnn")
    import os
    os.environ.setdefault("RESIDENT_MODEL", "flashnext")
    from qwen36_resident import model
    return model


def test_the_streamers_hc_weights_give_the_cpu_scheme():
    """Each streamer's view of the HC tensors (hc_core_cols, BankLayout of hc_dj_mat / hc_up_mat, its blocks j, j + 4, ... of its bank's
    shard; hc_gamma_rows) computes the CPU scheme's per-chip partials, G and x_in tiles (fn_hc.dj_device / post_device)."""
    M = _model()
    T = 32
    gw = fn_hc.gr_device(_w(9))
    R = _R(10)
    dj_cols, up_cols = M.hc_core_cols()
    assert sorted(u for bk in dj_cols for c in bk for u in c) == list(range(44)) and max(len(c) for bk in dj_cols for c in bk) == 2
    P, ss = fn_hc.dj_device(R, gw)
    xin, a, L, r = fn_hc.post_device(R, P, ss, gw)
    gam = M.hc_gamma_rows([gw]).reshape(4, 20, 4, 32)
    R16 = fn_hc.bf16(R)

    def blocks(mat, Kt, cols, bank, j, n_cols):
        sb = M.block_geometry(Kt, M.PROJ_DT)[0]
        lay = M.BankLayout(Kt, cols, sb)
        sh = lay(mat)[:, bank * lay.width * T:(bank + 1) * lay.width * T]          # the bank's shard [Kt 32, width 32]
        tiles = sh.reshape(Kt, T, lay.width, T).permute(0, 2, 1, 3).reshape(Kt * lay.width, T, T)   # row-major tile order
        nkb = Kt // sb
        return [[tiles[((t * nkb + kb) * 4 + j) * sb:((t * nkb + kb) * 4 + j + 1) * sb] for kb in range(nkb)] for t in range(n_cols)], sb

    for c in range(4):
        S = slice(640 * c, 640 * c + 640)
        Pc = fn_hc.bf16(torch.einsum("bj,bjn->bn", fn_hc.act7(R[:, S]).double(), gw["dj"][:, S].double()).float())
        for bank in range(8):
            for j in range(4):
                units = dj_cols[bank][j]
                blk, sb = blocks(M.hc_dj_mat(gw, c), 20, dj_cols, bank, j, len(units))
                for t, u in enumerate(units):
                    b = u // 11
                    in0 = fn_hc.act7(R16[b, S]).reshape(20, T)
                    got = sum(in0[kb * sb + k].double() @ blk[t][kb][k].double() for kb in range(len(blk[t])) for k in range(sb))
                    assert torch.allclose(fn_hc.bf16(got.float()), Pc[b, 32 * (u % 11): 32 * (u % 11) + 32], rtol=2 ** -7, atol=1e-6)
                i = 4 * bank + j
                if i < 12:
                    assert up_cols[bank][j] == []
                    continue
                jj = i - 12
                ublk, _ = blocks(M.hc_up_mat(gw, c), 10, up_cols, bank, j, 4)
                g = gam[c, jj]                                                         # bf16 g_b
                acc = 0
                for b in range(4):
                    G = torch.sigmoid((fn_hc.act7(L).reshape(10, T).double()[:, None, :] @ ublk[b][0].double()).sum(0)[0].float())
                    acc = acc + (G * g[b]) * (R16[b, 640 * c + 32 * jj: 640 * c + 32 * jj + 32] * r[b])
                want = xin[640 * c + 32 * jj: 640 * c + 32 * jj + 32]
                assert torch.allclose(fn_hc.bf16(acc), want, rtol=2 ** -7, atol=1e-5)
