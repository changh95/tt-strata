"""Device-free: the 2-row post-op's x_in in one acquire (streamer_compute.cpp hc_post_rows, P1 R7 (b)).

- The G matmuls' merged runs of in0 chunks issue the same (in0 tile, up tile) pairs in the same order as one call a chunk; at NR = 1 the
  runs are hc_post's own two calls of 5.
- The up section (with its branch passes, hc_xin_pass) has one acquire and no cb_hc_S. Its DEST plan, run in fp32 as the kernel's lines do (the lines are checked in the
  source), gives fn_hcb.post_rows' x_in bit for bit: (G_b g_b) (R16_b Rs_b), summed from branch 0. So no slot is overwritten while it is
  still needed.
- The replaced path read W_b = (R16_b g_b) Rs_b back from cb_hc_S as TF32. That changed some x_in values, which is why the records
  change.
- P1 R7 lever 3: Rs_b comes from a page the pack thread writes (rows 0..3: r of row R mod NR, every column) and the unpacker copies to
  DEST in fp32 (UnpackToDestFp32 on cb_hc_s, model.py, for NR > 1 only): the same bits as the U_u rows scaled by r and summed
  (r 1.0 + r' 0 = r); cb_hc_s is not unpacked anywhere else, so the flag changes no other read."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resident"))

SRC = Path(__file__).resolve().parents[1] / "resident" / "qwen36_resident" / "kernels" / "streamer_compute.cpp"
ORACLE = Path(__file__).resolve().parents[1] / "resident" / "fn_hcb.py"


def _in0_chunk(i, nr):
    """streamer_compute.cpp hc_in0_chunk"""
    tpv, per_face = 32 // nr, 8 // nr
    fl, k = i // 5, i % 5
    row = nr * 2 * k
    return (row // 32) * tpv + (2 * ((row % 32) // 16) + fl) * per_face + (row % 16) // (2 * nr)


def _runs(nr):
    """the kernel's merge: (in0 tile, up tile, count) per hc_mm call"""
    out, i = [], 0
    while i < 10:
        n = 1
        while i + n < 10 and _in0_chunk(i + n, nr) == _in0_chunk(i, nr) + n:
            n += 1
        out.append((_in0_chunk(i, nr), i, n))
        i += n
    return out


@pytest.mark.parametrize("nr", [1, 2])
def test_chunk_runs_issue_the_same_pairs(nr):
    pairs = [(a + k, w + k) for a, w, n in _runs(nr) for k in range(n)]
    assert pairs == [(_in0_chunk(i, nr), i) for i in range(10)]
    assert _runs(nr) == ([(0, 0, 5), (8, 5, 5)] if nr == 1 else [(0, 0, 4), (8, 4, 1), (4, 5, 4), (12, 9, 1)])


def _code(s):
    return "\n".join(line.split("//")[0] for line in s.splitlines())  # (code only)


def _up_section():
    """hc_post_rows' up section and the branch passes it calls (hc_xin_pass), code only"""
    t = SRC.read_text()
    body = t[t.index("void hc_post_rows("):]
    body = body[: body.index("\n}\n")]
    up = body[body.index("    if (up) {\n        hc_mark(4);"):]
    up = up[: up.index("hc_mark(5);")]
    passes = t[t.index("void hc_xin_pass("):]
    return _code(up), _code(passes[: passes.index("\n}\n")])


# the lines that the emulation below follows
KERNEL_LINES = (
    "copy_tile(cb_hc_g, b, 4 + b);",
    "hc_row_mul(b, 4 + b, b);",
    "hc_xin_pass(0, j, r);",
    "hc_xin_pass(2, j, r);",
    "const uint32_t v = r[4 * (R % kNR) + b0 + k];",
    "p[hc_fidx(R, c)] = v;",
    "copy_tile(cb_hc_s, k, 4 + 2 * k);",
    "copy_tile(cb_hc_r16t, hc_r16_tiny(b0 + k, j), 5 + 2 * k);",
    "hc_row_mul_ool(5 + 2 * k, 4 + 2 * k, 5 + 2 * k);",
    "hc_row_mul_ool(b0 + k, 5 + 2 * k, b0 + k);",
    "hc_row_add(0, b, 0);",
    "pack_tile(0, cb_hc_out);",
)
ORACLE_LINES = (
    "Gu = (G * HC.gamma_device(gw[\"gamma\"])[None]) * (bf16(R) * r[:, :, None])",
    "x = bf16(((Gu[:, 0] + Gu[:, 1]) + Gu[:, 2]) + Gu[:, 3])",
)


def test_up_section_is_one_acquire_without_cb_hc_s():
    up, passes = _up_section()
    assert up.count("tile_regs_acquire();") == 1 and up.count("tile_regs_release();") == 1
    assert "cb_hc_S" not in up + passes and "tile_regs_" not in passes
    for line in KERNEL_LINES:
        assert line in up + passes, line
    oracle = ORACLE.read_text()
    for line in ORACLE_LINES:
        assert line in oracle, line


def _inputs(nr, seed):
    g = torch.Generator().manual_seed(seed)
    G = torch.sigmoid(torch.randn(4, nr, 32, generator=g))                       # G_b rows (after the sigmoid)
    gam = (1 + 0.1 * torch.randn(4, 32, generator=g)).to(torch.bfloat16).float()  # g_b,j (bf16 weights)
    R16 = torch.randn(4, nr, 32, generator=g).to(torch.bfloat16).float()         # R16_b,j rows (bf16)
    r = torch.rand(nr, 4, generator=g) + 0.5                                      # r_u,b = rsqrt(...) > 0
    return G, gam, R16, r


def _bf16(x):
    return x.to(torch.bfloat16).float()


def _rs_old(r, b, nr):
    """D11b's Rs_b: the U_u rows (row R: 1 if R mod NR = u) scaled by r_u,b and summed from u = 0, in fp32"""
    U = [torch.tensor([[1.0 if row % nr == u else 0.0] * 32 for row in range(nr)]) for u in range(nr)]
    acc = U[0] * r[0, b]
    for u in range(1, nr):
        acc = acc + U[u] * r[u, b]
    return acc


def _rs_page(r, b, nr):
    """lever 3's page: row R = r of row R mod NR (the fp32 bits), every column"""
    return torch.stack([r[R % nr, b].expand(32) for R in range(nr)])


def _kernel(G, gam, R16, r, nr):
    """the up section's DEST plan in fp32 (rows 0..NR-1 of each slot)"""
    D = [torch.zeros(nr, 32) for _ in range(8)]
    for b in range(4):
        D[b] = G[b].clone()
    for b in range(4):
        D[4 + b] = gam[b].expand(nr, 32).clone()
    for b in range(4):
        D[b] = D[b] * D[4 + b]
    for b0 in (0, 2):
        for k in range(2):
            D[4 + 2 * k] = _rs_page(r, b0 + k, nr).clone()
        for k in range(2):
            D[5 + 2 * k] = R16[b0 + k].clone()
        for k in range(2):
            D[5 + 2 * k] = D[5 + 2 * k] * D[4 + 2 * k]
            D[b0 + k] = D[b0 + k] * D[5 + 2 * k]
    for b in range(1, 4):
        D[0] = D[0] + D[b]
    return _bf16(D[0])


def _oracle(G, gam, R16, r):
    """fn_hcb.post_rows' lines (ORACLE_LINES) on the same G"""
    Gu = (G.transpose(0, 1) * gam[None]) * (R16.transpose(0, 1) * r[:, :, None])
    return _bf16(((Gu[:, 0] + Gu[:, 1]) + Gu[:, 2]) + Gu[:, 3])


def _replaced(G, gam, R16, r, nr):
    """the replaced path: W_b = (R16_b g_b) Rs_b in fp32, read back from cb_hc_S as TF32, then G_b W_b summed"""
    tf32 = lambda x: (x.contiguous().view(torch.int32) & -(1 << 13)).view(torch.float32)  # noqa: E731
    W = [tf32((R16[b] * gam[b]) * r[:, b : b + 1]) for b in range(4)]
    acc = G[0] * W[0]
    for b in range(1, 4):
        acc = acc + G[b] * W[b]
    return _bf16(acc)


@pytest.mark.parametrize("nr", [1, 2])
def test_dest_plan_is_the_oracle_bit_for_bit(nr):
    for seed in range(4):
        G, gam, R16, r = _inputs(nr, seed)
        assert torch.equal(_kernel(G, gam, R16, r, nr), _oracle(G, gam, R16, r))


def test_replaced_path_differed():
    G, gam, R16, r = _inputs(2, 7)
    diff = (_replaced(G, gam, R16, r, 2) != _oracle(G, gam, R16, r)).float().mean()
    assert 0 < diff < 0.5


@pytest.mark.parametrize("nr", [1, 2])
def test_rs_page_is_the_old_rs_bit_for_bit(nr):
    for seed in range(8):
        _, _, _, r = _inputs(nr, seed)
        for b in range(4):
            assert torch.equal(_rs_page(r, b, nr), _rs_old(r, b, nr))


def test_cb_hc_s_is_unpacked_only_for_rs_and_fp32_at_two_rows():
    import re
    src = SRC.read_text()
    unpacks = [l for l in src.splitlines() if re.search(r"(?<!pack_)(copy_tile|hc_copy_from|copy_init|hc_mm\w*|reconfig\w*)\(cb_hc_s\b", l)]
    assert unpacks == ["    hc_copy_from(cb_hc_s);", "        copy_tile(cb_hc_s, k, 4 + 2 * k);"], unpacks
    model = (Path(__file__).resolve().parents[1] / "resident" / "qwen36_resident" / "model.py").read_text()
    assert "if self.hc is not None and B > 1:" in model and "streamer_unpack[45] = ttnn.UnpackToDestMode.UnpackToDestFp32" in model
