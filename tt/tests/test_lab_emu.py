"""tt/ref/lab_emu.py: the number formats against scalar ports of tt-lab's C code, the .ttq decoders against ttq_io's, the switches,
the attention hook and the source patches. Device-free; the last test reads the converted weights when they are on this host (slow)."""
from __future__ import annotations

import math
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "ref"))
sys.path.insert(0, str(ROOT / "tt" / "lab" / "convert"))
torch = pytest.importorskip("torch")
import lab_emu  # noqa: E402
import ttq_io  # noqa: E402

F32 = np.float32


def _bits(v) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _kv_ref(sec):
    """q38_pack_kv4_bfp8_half + q38_unpack_kv4_bfp8_half (qwen38_math.h:166-234) on one 16-value section, scalar."""
    bits = [_bits(v) for v in sec]
    max_exp = 0
    for b in bits:
        e = (b >> 23) & 0xFF
        if max_exp < e < 255:
            max_exp = e
    out = []
    for b in bits:
        e = (b >> 23) & 0xFF
        if max_exp == 0 or e == 0:
            out.append(F32(0.0))
            continue
        shift = (max_exp - e) & 0xFFFFFFFF
        if shift >= 8:
            out.append(F32(0.0))
            continue
        rs = 17 + shift
        mag = min(((0x800000 | (b & 0x7FFFFF)) + (1 << (rs - 1))) >> rs, 127)
        if mag == 0:
            out.append(F32(0.0))
            continue
        scale = F32(2.0 ** (max_exp - 133)) if max_exp > 6 else F32(0.0)
        v = scale * F32(mag)
        out.append(-v if (b >> 31) & 1 else v)
    return np.array(out, dtype=F32)


def _bfp_ref(sec, mbits):
    """choose_bfp_exponent + pack_bfp_value + unpack (requant.cpp:36-83) on one 16-value section, FP32 arithmetic as the C code."""
    max_exp = 0
    for v in sec:
        if v != 0:
            max_exp = max(max_exp, (_bits(abs(v)) >> 23) & 255)
    top = (1 << mbits) - 1

    def values(exp):
        scale = F32(math.ldexp(1.0, exp - 127 - (mbits - 1)))
        out = []
        for v in sec:
            m = min(int(np.floor(F32(abs(v)) / scale + F32(0.5))), top)
            u = scale * F32(m)
            out.append(-u if np.signbit(v) else u)
        return np.array(out, dtype=F32)

    def err(exp):
        return sum((float(u) - float(v)) ** 2 for u, v in zip(values(exp), sec))

    exp = max_exp
    if max_exp > 1 and err(max_exp - 1) < err(max_exp):
        exp = max_exp - 1
    return values(exp)


def _sections(rng, n):
    x = rng.standard_normal((n, 16)).astype(F32) * np.exp2(rng.integers(-20, 20, size=(n, 1))).astype(F32)
    x[0] = 0.0
    x[1, 3:] = 0.0
    x[2, 5] *= F32(300.0)                                               # one value far above the rest: small ones flush to 0
    x[3] = np.abs(x[3])
    x[4] = -np.abs(x[4])
    x[5, :8] *= F32(1e-3)
    return x


def test_bfp8_kv_matches_the_c_packer():
    rng = np.random.default_rng(1)
    x = _sections(rng, 400)
    got = lab_emu.bfp8_kv(torch.from_numpy(x.reshape(25, 256))).numpy().reshape(400, 16)
    want = np.stack([_kv_ref(s) for s in x])
    assert np.array_equal(got, want)


@pytest.mark.parametrize("mbits", [7, 3])
def test_lab_bfp_round_matches_the_c_packer(mbits):
    rng = np.random.default_rng(2 + mbits)
    x = _sections(rng, 300)
    got = lab_emu.lab_bfp_round(torch.from_numpy(x.reshape(10, 480)), mbits).numpy().reshape(300, 16)
    want = np.stack([_bfp_ref(s, mbits) for s in x])
    assert np.array_equal(got, want)


@pytest.mark.filterwarnings("ignore:overflow encountered")                      # random exponent bytes reach 255: inf in both
@pytest.mark.parametrize("rows,cols", [(32, 2560), (16, 640), (48, 4096)])
def test_strip_decoders_match_ttq_io(rows, cols):
    rng = np.random.default_rng(rows + cols)
    raw4 = rng.integers(0, 256, size=(rows // 16) * cols * 9, dtype=np.uint8)
    raw8 = rng.integers(0, 256, size=(rows // 16) * cols * 17, dtype=np.uint8)
    assert np.array_equal(lab_emu.decode_bfp4_strips(raw4, rows, cols).numpy(), ttq_io.decode_bfp4_strips(raw4.tobytes(), rows, cols))
    assert np.array_equal(lab_emu.decode_bfp8_qstrips(raw8, rows, cols).numpy(), ttq_io.decode_bfp8_qstrips(raw8.tobytes(), rows, cols))


def test_act7_and_lofi5_keep_the_fpu_bits():
    rng = np.random.default_rng(5)
    x = (rng.standard_normal(4096) * 10).astype(F32)
    a = lab_emu.act7(torch.from_numpy(x)).numpy()
    w = lab_emu.lofi5(torch.from_numpy(x)).numpy()
    bf = torch.from_numpy(x).to(torch.bfloat16).to(torch.float32).numpy()
    for v, b, av, wv in zip(x, bf, a, w):
        sb, sv = _bits(b), _bits(v)
        assert _bits(av) == sb & 0xFFFE0000                           # BF16, then hidden + 6 bits (qwen38_proxy.h:139)
        assert _bits(wv) == sv & 0xFFF80000                           # hidden + 4 bits (qwen38_proxy.h:138)
        assert abs(wv) <= abs(v) and abs(av - b) <= abs(b) * 2.0 ** -6
    m = np.array([127, 96, 65, 7, 3], dtype=F32) * F32(2.0 ** -6)        # BFP8 values: LoFi cuts the 7-bit magnitude to 5 bits
    assert lab_emu.lofi5(torch.from_numpy(m)).numpy().tolist() == (np.array([124, 96, 64, 7, 3], dtype=F32) * F32(2.0 ** -6)).tolist()


def test_switch_spec():
    e = lab_emu.Emu.parse("decode,-kv")
    assert e.on == frozenset(lab_emu.DECODE) - {"kv"}
    assert lab_emu.Emu.parse("decode,+rtrlog").on == frozenset(lab_emu.DECODE) | {"rtrlog"}
    assert lab_emu.Emu.parse("none").on == frozenset()
    assert lab_emu.Emu.parse("kv,res").label() == "kv,res;kv=decode;rtr=bf16;sh=bfp8"
    assert not lab_emu.Emu.parse("kv,res,act").needs_ttq() and lab_emu.Emu.parse("lofi").needs_ttq()
    with pytest.raises(ValueError):
        lab_emu.Emu.parse("decode,-nope")
    with pytest.raises(ValueError):
        lab_emu.Emu.parse("kv", kv_mode="tail")


class _Dims:
    head_dim, kv_repeat = 32, 3


def _oracle_attention(query, key, value, mask, dims):
    """tt/qsa.py's lines that the kv patch replaces (scores, mask, FP32 softmax, values), restated."""
    rk = key.repeat_interleave(dims.kv_repeat, dim=1)
    rv = value.repeat_interleave(dims.kv_repeat, dim=1)
    scores = torch.matmul(query, rk.transpose(2, 3)) * (dims.head_dim ** -0.5) + mask
    p = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    return torch.matmul(p, rv).transpose(1, 2).contiguous()


def _inputs(seq=11):
    g = torch.Generator().manual_seed(7)
    q = torch.randn(1, 6, seq, 32, generator=g)
    k = torch.randn(1, 2, seq, 32, generator=g)
    v = torch.randn(1, 2, seq, 32, generator=g)
    vis = torch.arange(seq).view(1, seq) <= torch.arange(seq).view(seq, 1)
    mask = torch.where(vis, 0.0, torch.finfo(torch.float32).min).view(1, 1, seq, seq)
    return q, k, v, mask


@pytest.mark.parametrize("mode", lab_emu.KV_MODES)
def test_attention_hook_without_packing_is_the_oracle(monkeypatch, mode):
    q, k, v, mask = _inputs()
    monkeypatch.setattr(lab_emu, "bfp8_kv", lambda x: x)
    got = lab_emu.attention(q, k, v, mask, _Dims, 0, mode)
    assert torch.allclose(got, _oracle_attention(q, k, v, mask, _Dims), rtol=1e-5, atol=1e-6)


def test_attention_hook_reads_packed_blocks_where_tt_lab_does(monkeypatch):
    """Mark packed reads with V = 1 (packed) or 0 (FP32), K = 0 (uniform softmax): the output is the share of packed keys a query reads."""
    seq = 12
    q, _, _, mask = _inputs(seq)
    k = torch.zeros(1, 2, seq, 32)
    v = torch.zeros(1, 2, seq, 32)
    monkeypatch.setattr(lab_emu, "bfp8_kv", lambda x: torch.ones_like(x) if x is v else x)
    share = {m: lab_emu.attention(q, k, v, mask, _Dims, 0, m)[0, :, 0, 0] for m in lab_emu.KV_MODES}
    for p in range(seq):
        decode = (p // 4) * 4                                           # complete blocks before the query's own
        bm = p + 1 if p % 4 == 3 else decode
        assert share["decode"][p] == pytest.approx(decode / (p + 1))
        assert share["bm"][p] == pytest.approx(bm / (p + 1))
        assert share["all"][p] == pytest.approx(1.0)


def test_weight_transform_by_tensor_class():
    x = torch.from_numpy(np.random.default_rng(9).standard_normal((4, 64)).astype(F32))
    emu = lab_emu.Emu.parse("decode", router_fmt="bfp8", shexp_fmt="bfp4")
    inj = lab_emu.weight_transform("model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight", x, emu, 1)
    assert torch.equal(inj, lab_emu.lofi5(lab_emu.lab_bfp_round(x, 7)))
    rtr = lab_emu.weight_transform("model.language_model.layers.0.mlp.gate.weight", x, emu, 1)
    assert torch.equal(rtr, lab_emu.lofi5(lab_emu.lab_bfp_round(x, 7)))
    sh = lab_emu.weight_transform("model.language_model.layers.0.mlp.shared_expert.up_proj.weight", x, emu, 8)
    assert torch.equal(sh, lab_emu.lab_bfp_round(x, 3))
    dense = lab_emu.weight_transform("model.language_model.layers.0.linear_attn.in_proj_z.weight", x, emu, 8)
    assert torch.equal(dense, lab_emu.lofi5(x))
    norm = lab_emu.weight_transform("model.language_model.layers.0.linear_attn.norm.weight", x, emu, 1)
    assert torch.equal(norm, x)
    plain = lab_emu.Emu.parse("decode,-inj,-lofi")
    assert torch.equal(lab_emu.weight_transform("model.language_model.layers.0.mlp.gate.weight", x, plain, 1), x)
    assert torch.equal(lab_emu.weight_transform("model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight", x, plain, 1), x)


def test_source_patches_apply_once():
    import ref_oracle
    root = Path(ref_oracle.DEFAULT_ROOT)
    if not (root / "models" / "demos" / "blackhole" / "qwen38_flash_next" / "tt" / "qsa.py").exists():
        pytest.skip("the pinned tt-metal checkout is not here")
    for mod, old, _new in lab_emu.text_patches(lab_emu.Emu.parse("decode")):
        text = ref_oracle.module_path(root, f"{ref_oracle.PKG}.{mod}").read_text()
        assert text.count(old) == 1, (mod, old[:60])
        assert all(old not in o and o not in old for m, o, _ in ref_oracle.PATCHES if m == mod)


@pytest.mark.slow
def test_lab_packer_port_reproduces_the_converted_weights():
    """The .ttq's BFP8 values of a dense tensor are tt-lab's packer on the pack's values in BF16: lab_bfp_round must give them exactly."""
    data = Path(os.environ.get("STRATA_DATA", Path(__file__).resolve().parents[3] / "strata-data"))
    ttq_path = data / "lab-weights" / "q2_0-99f2c6a2f433" / ttq_io.MODEL_FILE
    pack_dir = data / "packs" / "ista-qwen3.8-flash-next-gsq-rco"
    if not ttq_path.exists() or not pack_dir.exists():
        pytest.skip("the converted Q2_0 weights are not on this host")
    sys.path.insert(0, str(ROOT / "tt" / "quant"))
    import pack_source
    pack = pack_source.Pack.from_dir(str(pack_dir), "Q2_0")
    ttq = lab_emu.Ttq(str(ttq_path))
    for name in ("model.language_model.layers.0.linear_attn.in_proj_a.weight", "model.language_model.layers.3.self_attn.k_proj.weight"):
        x = torch.from_numpy(np.ascontiguousarray(pack_source.build(pack, name), dtype=F32))
        want = ttq.dense(name, tuple(x.shape))
        got = lab_emu.lab_bfp_round(lab_emu.bf16_rne(x), 7)
        assert torch.equal(got, want), (name, float((got != want).float().mean()))
