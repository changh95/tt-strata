"""P1 R7.2 (1), device-free: the MTP's input fusion as the draft model computes it on device (streamer_common.hpp kHcFuse) — per chip
the K slice's partials of the 4 branches through the per-branch matrices (model.hc_fuse_mat: (1 + nh_b) folded into fc_hidden), summed
over the chips in the hub's rounds, scaled per row by rsqrt(sum_b ss_b / 10240 + eps) from the chips' ss partials, plus E = fusion_e
— against fn_mtp.fusion; and the units' layout: every (branch, hidden tile) once, in each streamer's consumption order. Needs the demo's
python (ttnn) with TT_VISIBLE_DEVICES= (empty) for model.py; nothing here creates a ttnn tensor."""
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "resident"))
import fn_mtp  # noqa: E402

H = fn_mtp.H


def _model():
    pytest.importorskip("ttnn")
    os.environ.setdefault("RESIDENT_MODEL", "flashnext")
    from qwen36_resident import common, model
    if common.MODEL != "flashnext":
        pytest.skip("qwen36_resident was imported for another model in this process")
    return model


def _fw(seed):
    g = torch.Generator().manual_seed(seed)
    return dict(ne=0.1 * torch.randn(H, generator=g), nh=0.1 * torch.randn(4 * H, generator=g),
                fe=0.02 * torch.randn(H, H, generator=g), fh=0.02 * torch.randn(H, H, generator=g))


def test_the_chip_split_fusion_is_the_fusion():
    M = _model()
    fw = _fw(5)
    g = torch.Generator().manual_seed(6)
    e = torch.randn(2, H, generator=g)
    R = torch.randn(2, 4, H, generator=g) * torch.tensor([0.5, 2.0, 8.0, 1.0])[None, :, None]
    want = fn_mtp.fusion(e, R, fw)
    P = torch.zeros(2, 4, H, dtype=torch.float64)
    ss = torch.zeros(2, dtype=torch.float64)
    for c in range(4):  # (chip c: its K slice of every branch, all 2560 outputs of each; ss over its slice)
        sl = slice(640 * c, 640 * (c + 1))
        m = M.hc_fuse_mat(fw, c).double()  # [640, 4 x 2560]
        assert m.shape == (640, 4 * H)
        for b in range(4):
            P[:, b] += R[:, b, sl].double() @ m[:, H * b: H * (b + 1)]
        ss += R[:, :, sl].double().square().sum(dim=(1, 2))
    rs = torch.rsqrt(ss / (4 * H) + fn_mtp.EPS)
    got = rs[:, None, None] * P + fn_mtp.fusion_e(e, fw).double()[:, None, :]
    assert float((got - want.double()).norm() / want.double().norm()) < 1e-6


def test_the_fusion_units_cover_every_branch_tile_once_in_round_order():
    M = _model()
    tiles = [M.hc_fuse_tiles(i) for i in range(32)]
    assert sorted(j for t in tiles for j in t) == list(range(80))
    assert all(len(t) == (3 if i < 16 else 2) for i, t in enumerate(tiles))
    cols = M.hc_fuse_cols(32, 8)
    seen = []
    for bk in range(8):
        for j in range(M.PER_BANK):
            i = bk * M.PER_BANK + j
            c = cols[bk][j]
            # (round b's units, then round b + 1's: the reader's stream is compute's consumption order)
            assert c == [80 * b + t for b in range(4) for t in tiles[i]]
            seen += c
    assert sorted(seen) == list(range(320))
    # (the units' runtime word: tiles in bytes 0..2, the count in byte 3; tiles < 256)
    for t in tiles:
        w = sum(t_ << (8 * k) for k, t_ in enumerate(t)) | (len(t) << 24)
        assert [(w >> (8 * k)) & 0xFF for k in range(w >> 24)] == t


def test_the_fed_loops_ple_context_is_the_chained_lookups():
    """(R7.2 (1)(B)) r2_check._ctx_of(seq): the n-gram context PLEHostLookup.lookup chains to after seq — (c1, token) a step from (EOS,
    EOS) — so the fed loop can look a row up after any committed prefix, a rejected draft never entering it"""
    import r2_check as RC
    seq = [11, 7, 7, 248046, 3, 999]
    c0 = c1 = RC.EOS
    for k, t in enumerate(seq):
        c0, c1 = c1, t
        assert RC._ctx_of(seq[: k + 1]).tolist() == [[c0, c1]]
    assert RC._ctx_of([]) is None


def test_the_reduced_draft_vocabulary_keeps_the_first_ids_so_the_argmax_is_the_token(monkeypatch):
    """(R7 lever) fn_mtp.draft_dims / draft_head: the draft's LM head over the first N token ids, chip c its rows c N/4 .. — the streamers'
    global index (chip x vocab_chip + column) is then the token id; draft_head_args: N = 0 keeps the main model's head (head_share)"""
    M = _model()
    d = M.Dims(4, 8, vocab=248320)
    dd = fn_mtp.draft_dims(d, 32768)
    assert dd.vocab_chip == 8192 and dd.vocab == 8192 and dd.Ht == d.Ht and dd.g_cols == d.g_cols
    with pytest.raises(ValueError):
        fn_mtp.draft_dims(d, 1000)
    g = torch.Generator().manual_seed(9)
    W = torch.randn(1024, H, generator=g)
    src = type("Src", (), {"get": staticmethod(lambda name: W if name == "lm_head.weight" else None)})()
    monkeypatch.setattr(M, "quantize", lambda m, dt: m)
    d2 = fn_mtp.draft_dims(M.Dims(4, 8, vocab=4096), 512)
    head = fn_mtp.draft_head(src, d2)
    assert len(head) == 4 and tuple(head[0].shape) == (M.HIDDEN, d2.vocab)
    for c in range(4):
        for col in (0, 77, d2.vocab_chip - 1):
            assert torch.equal(head[c][:H, col], W[c * d2.vocab_chip + col])
        assert not head[c][:, d2.vocab_chip:].any() and not head[c][H:].any()
    main = object()
    assert fn_mtp.draft_head_args(src, d2, 0, main, ["h"]) == (d2, ["h"], {"head_share": main})
    dd3, h3, kw = fn_mtp.draft_head_args(src, d2, 512, main, ["h"])
    assert dd3.vocab_chip == 128 and len(h3) == 4 and kw == {}
