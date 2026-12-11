#!/usr/bin/env python3
"""tt-lab's decode roundings on the CPU reference (Q-L A3 precision study, items 0 and 0b). CPU only.

    lab_emu.py run   --checkpoint DIR --pack DIR [--pack-tier Q2_0] --ttq FILE.ttq --items ITEMS.jsonl --out EMU.tsv --work WORKDIR
                     --emu SPEC [--kv-mode decode|bm|all] [--router-fmt bf16|bfp8] [--shexp-fmt bfp8|bfp4] [--ref-tsv REF.tsv]
                     [--experts-bfp8 LAYERS] [--experts-bfp8-hot FRAC --hot-counts HOT.json] [--expert-fidelity auto|lofi|hifi2]
                     [--stop-after-layer L]
    lab_emu.py score --emu-tsv EMU.tsv --ref-tsv REF.tsv --streams STREAMS.json [--device LABEL=GLOB ...] [--base-tsv BASE.tsv]
                     [--all-exclude NAMES] [--json OUT]
    lab_emu.py hot   --routing TRACE.pt [--routing TRACE.pt ...] --out HOT.json
    lab_emu.py structure --pack DIR --ttq FILE.ttq [--layers L,...] [--experts E,...] [--json OUT]

`run` is Ref A' (tt/ref/ref_a.py with --pack: the demo's CPU oracle in float32 on the pack's weights, teacher-forced, layer-major) with
tt-lab's decode-image roundings switched on one by one. SPEC is a comma list of switches; `decode` stands for every rounding the decode
image makes (all but `rtrlog`), `-x` removes one, `+x` / `x` adds one, `none` is plain Ref A'. The switches:

- `kv`: BFP8 K and V. tt-lab packs every complete 4-token block of post-RoPE K and V (one exponent per 16 dims of a token, 7-bit
  magnitudes, round half up, clamp 127: `q38_pack_kv4_bfp8_half`, qwen38_math.h:164-208; unpack :210-234). `--kv-mode decode`: a query
  reads the tokens of its own block from the FP32 tail (`DecQsaTail`, qwen38_dec_qsa_sfpu.h:12-16; qwen38_dec_qsa_step.h:56-70,
  108-117); `bm`: as decode, but at pos % 4 == 3 the query reads its own block from the BFP8 just packed (the batch-MTP verify,
  qwen38_bm_qsa_tail.h:268-270); `all`: every key and value is BFP8. The hardware packer of the batch-MTP image is not modelled apart:
  prec5's V2 (software packer) gave the same argmax on every row.
- `res`: H_res rounded to BF16 at every residual write: the two GR writes of a layer (`sfpu_gr_write_half_sumsq`, qwen38_dec_sfpu.h:247-275,
  SFP_STOCH_RND to FP16B at :267-268) and the PLE update (qwen38_dec_ple_sfpu.h:198-215). Round to nearest even.
- `inj`: the GR inject weight (BF16 in the .ttq) packed to BFP8 at load (`upload_uni_gr`, qwen38_unified_wt.h:127-134, with tt-lab's packer
  `pack_bfp8_qstrip`, requant.cpp:36-83, 397-406, ported in `lab_bfp_round`); with `lofi` it then runs at LoFi like the other BFP8 strips.
- `lofi`: the BFP8 weights run at LoFi: the FPU takes the top 5 significant bits of a BFP8 weight (`mvmul_tile_16_srca` phase 0,
  qwen38_proxy.h:136-138; BFP8 to SrcA keeps the 7-bit value, :98-108). BFP4 (3 bits) and BF16 at HiFi2 (10 bits) are exact. Applied to every
  tensor the .ttq holds in BFP8 (format 8: dense projections, GR down/up, shared expert, indexer, PLE projections, LM head), to the inject
  weight with `inj` and to the router with `--router-fmt bfp8`.
- `experts`: the routed experts' values from the .ttq (BFP4, `pack_bfp4_strip`, requant.cpp:383-393), not the pack's.
- `dense`: every other tensor's values from the .ttq (format 8 BFP8 dense, format 1 BF16 for embeddings, norms, conv, router, inject), not
  the pack's float32.
- `act`: activations into every matmul (every F.linear of the oracle and the LM head) rounded to BF16 and then cut to the 7 significant bits
  SrcB keeps (`mb >>= 4` on the 11-bit significand, qwen38_proxy.h:139, all fidelities); the block outputs (attention, MoE) rounded to BF16
  before the GR write (`sub_bf16`, qwen38_dec_sfpu.h:257).
- `rtrlog`: router logits rounded to BF16 before the softmax. Not in `decode`: the decode and batch-MTP images keep them FP32
  (`moe_root_select_top10`, qwen38_dec_moe.h:39-49); Track 3 rounds them.

Formats chosen at load, as the C API's ServeOpts: `--router-fmt bf16` (router + shared gate BF16 at HiFi2: exact) or `bfp8` (packed to BFP8 at
load, LoFi; `upload_dec_moe_raw`, qwen38_dec_weights_moe.h:30-79); `--shexp-fmt bfp8` (the .ttq's BFP8) or `bfp4` (repacked at load,
`requant_bfp8_to_bfp4`, qwen38_dec_weights.h:145-156). prec2's streams ran bf16 / bfp8; A3's ran bfp8 / bfp4 (serving's defaults then).

Not modelled (each is a smaller rounding or acts on a few positions): the FPU's alignment of the 8 products of a half-tile to their largest
exponent (qwen38_proxy.h:156-163), BF16 activations inside GDN, QSA and PLE other than matmul inputs, LUT and SFPU approximations, the
indexer's BF16 pooled keys (they matter only beyond 2,048 positions: document's last rows), FP32 summation order, the BF16 n-gram rows.

`run` writes the quality TSV (strata_tsv.py, the same file Ref A' writes) and, with --ref-tsv, EMU.tsv.support.json: per scored row the
emulation's log-probabilities of Ref A''s top-64 tokens, for the KL in `score`. `score` judges the emulation's argmax against Ref A' at the
rows of the streams' generated tokens (the rule of tt/tools/pack_records.py check: a mismatch within 0.25 nats is a near tie, else hard), and
compares it with device runs given as score JSON files (`positions` with `index`, `dev`, `dev_judge`, as the precision study's score_tf.py
writes them). With --base-tsv (another emulation of the same items) it adds the paired KL change, with a 95% interval from a bootstrap
over the records, on the generated rows and on every position of the items (--all-exclude leaves records out of the latter).

Item 0b, the routed-expert format: `--experts-bfp8` holds the experts of some layers in BFP8 (`expert_bfp8`: tt-lab's packer on the pack's
values in BF16, as the converter writes dense BFP8; LoFi with `lofi` unless --expert-fidelity), `--experts-bfp8-hot` the most selected
fraction of every layer's experts by the counts of `hot` (ref_a.py --routing traces of other text). `structure` measures, on a sample,
where the BFP4 loss comes from: the pack's Q2_0 blocks (64 inputs, one FP16 d) against the .ttq's BFP4 sections (16 inputs of a row).

Run under `taskset -c 1-7,9-15` with TT_VISIBLE_DEVICES empty, with the demo's interpreter.
"""
from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "quant"))
sys.path.insert(0, str(HERE.parent / "lab" / "convert"))
import strata_tsv  # noqa: E402

SWITCHES = ("kv", "res", "inj", "lofi", "experts", "dense", "act", "rtrlog", "pfswi")
DECODE = ("kv", "res", "inj", "lofi", "experts", "dense", "act")
KV_MODES = ("decode", "bm", "all")
EOS = (248046, 248044)
COMPARED = 96
LM = "model.language_model."
EXPERT_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")
N_LAYERS, N_EXPERTS = 48, 512
FORMAT_BF16, FORMAT_BFP4, FORMAT_F32, FORMAT_BFP8, FORMAT_I64 = 1, 3, 7, 8, 9


# ------------------------------------------------------------------------------------------------ switches
@dataclass(frozen=True)
class Emu:
    on: frozenset = field(default_factory=frozenset)
    kv_mode: str = "decode"
    router_fmt: str = "bf16"
    shexp_fmt: str = "bfp8"
    expert8_layers: frozenset = field(default_factory=frozenset)
    expert8_hot: float = 0.0
    hot_counts: str | None = None
    hot_id: str = ""
    expert_fidelity: str = "auto"

    @classmethod
    def parse(cls, spec: str, kv_mode: str = "decode", router_fmt: str = "bf16", shexp_fmt: str = "bfp8", expert8_layers: str = "",
              expert8_hot: float = 0.0, hot_counts: str | None = None, expert_fidelity: str = "auto") -> "Emu":
        on: set[str] = set()
        for tok in (t.strip() for t in spec.split(",")):
            if not tok or tok == "none":
                continue
            if tok == "decode":
                on |= set(DECODE)
            elif tok.startswith("-"):
                if tok[1:] not in SWITCHES:
                    raise ValueError(f"unknown switch {tok[1:]!r} (known: {', '.join(SWITCHES)})")
                on.discard(tok[1:])
            else:
                name = tok[1:] if tok.startswith("+") else tok
                if name not in SWITCHES:
                    raise ValueError(f"unknown switch {name!r} (known: {', '.join(SWITCHES)})")
                on.add(name)
        if kv_mode not in KV_MODES:
            raise ValueError(f"--kv-mode: {kv_mode!r}")
        if router_fmt not in ("bf16", "bfp8") or shexp_fmt not in ("bfp8", "bfp4"):
            raise ValueError(f"formats: router {router_fmt!r}, shared expert {shexp_fmt!r}")
        layers = parse_layers(expert8_layers)
        if not 0.0 <= expert8_hot < 1.0:
            raise ValueError(f"--experts-bfp8-hot: a fraction in [0, 1), got {expert8_hot}")
        if (layers or expert8_hot) and "experts" not in on:
            raise ValueError("BFP8 experts replace the .ttq's BFP4 ones: they need the experts switch")
        hot_id = ""
        if expert8_hot:
            if not hot_counts:
                raise ValueError("--experts-bfp8-hot needs --hot-counts")
            hot_id = hashlib.sha256(Path(hot_counts).read_bytes()).hexdigest()[:12]
        if expert_fidelity not in ("auto", "lofi", "hifi2"):
            raise ValueError(f"--expert-fidelity: auto, lofi or hifi2, got {expert_fidelity!r}")
        return cls(frozenset(on), kv_mode, router_fmt, shexp_fmt, frozenset(layers), float(expert8_hot), hot_counts, hot_id, expert_fidelity)

    def label(self) -> str:
        sw = ",".join(s for s in SWITCHES if s in self.on) or "none"
        out = f"{sw};kv={self.kv_mode};rtr={self.router_fmt};sh={self.shexp_fmt}"
        if self.expert8_layers:
            out += f";e8={format_layers(self.expert8_layers)}"
        if self.expert8_hot:
            out += f";e8hot={self.expert8_hot:g}@{self.hot_id}"
        if self.expert_fidelity != "auto":
            out += f";ef={self.expert_fidelity}"
        return out

    def expert8_sets(self) -> dict[int, frozenset]:
        """{layer: experts held in BFP8}: every expert of --experts-bfp8's layers, and per layer the top --experts-bfp8-hot of the experts by
        the routing count in --hot-counts (ties to the lower index)."""
        out: dict[int, frozenset] = {L: frozenset(range(N_EXPERTS)) for L in self.expert8_layers}
        if self.expert8_hot:
            counts = json.loads(Path(self.hot_counts).read_text())["counts"]
            n = int(round(self.expert8_hot * N_EXPERTS))
            for L in range(N_LAYERS):
                c = counts[str(L)]
                top = sorted(range(N_EXPERTS), key=lambda e: (-c[e], e))[:n]
                out[L] = out.get(L, frozenset()) | frozenset(top)
        return out

    def needs_ttq(self) -> bool:
        return bool(self.on & {"dense", "experts", "lofi"})


def parse_layers(spec: str) -> set[int]:
    """"0-7,16-23" -> {0..7, 16..23}."""
    out: set[int] = set()
    for part in (p.strip() for p in (spec or "").split(",")):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        a, b = int(lo), int(hi or lo)
        if not 0 <= a <= b < N_LAYERS:
            raise ValueError(f"layer range {part!r} is outside 0-{N_LAYERS - 1}")
        out |= set(range(a, b + 1))
    return out


def format_layers(layers) -> str:
    s = sorted(layers)
    runs, start = [], None
    for i, x in enumerate(s):
        if start is None:
            start = x
        if i + 1 == len(s) or s[i + 1] != x + 1:
            runs.append(f"{start}-{x}" if x != start else f"{x}")
            start = None
    return ",".join(runs)


# ------------------------------------------------------------------------------------------------ number formats (torch)
def _pow2_f64(n):
    """2.0 ** n as float64 for an int64 tensor n in [-1022, 1023], built from the bits (exact)."""
    import torch
    return ((n.to(torch.int64) + 1023) << 52).view(torch.float64)


def bf16_rne(x):
    """FP32 -> BF16 -> FP32, round to nearest even (q38_f32_to_bf16, qwen38_math.h:32-40; SFP_STOCH_RND mode 0)."""
    import torch
    return x.to(torch.bfloat16).to(torch.float32)


def act7(x):
    """A matmul input as SrcB sees it: BF16 (nearest even), then the significand cut to 7 bits (hidden + 6), toward zero."""
    import torch
    b = bf16_rne(x.to(torch.float32)).contiguous().view(torch.int32)
    return (b & -131072).view(torch.float32)                                   # 0xFFFE0000


def lofi5(w):
    """A weight as LoFi's phase 0 sees it: the significand cut to 5 bits (hidden + 4), toward zero (qwen38_proxy.h:136-138)."""
    import torch
    b = w.to(torch.float32).contiguous().view(torch.int32)
    return (b & -524288).view(torch.float32)                                   # 0xFFF80000


def bfp8_kv(x):
    """`q38_pack_kv4_bfp8_half` then `q38_unpack_kv4_bfp8_half` (qwen38_math.h:164-234) on the last dim in sections of 16: the largest
    exponent of a section (255 excluded) is shared; each value keeps (mantissa + half) >> (17 + shift) as a 7-bit magnitude, clamped to 127,
    0 when its exponent is 0 or 8 or more below; the value back is magnitude x 2^(exponent - 133), 0 for exponents 6 or less."""
    import torch
    shape = x.shape
    if shape[-1] % 16:
        raise ValueError("bfp8_kv: the last dim must be a multiple of 16")
    u = x.to(torch.float32).contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    u = u.reshape(*shape[:-1], shape[-1] // 16, 16)
    e = (u >> 23) & 0xFF
    max_e = torch.where(e < 255, e, torch.zeros_like(e)).amax(dim=-1, keepdim=True)
    shift = max_e - e
    keep = (e != 0) & (shift >= 0) & (shift < 8) & (max_e > 6)
    rs = 17 + shift.clamp(0, 7)
    mant = (u & 0x7FFFFF) | 0x800000
    mag = torch.bitwise_right_shift(mant + torch.bitwise_left_shift(torch.ones_like(rs), rs - 1), rs).clamp(max=127)
    mag = torch.where(keep, mag, torch.zeros_like(mag))
    val = mag.to(torch.float64) * _pow2_f64((max_e - 133).clamp(min=-1022))
    val = torch.where(((u >> 31) & 1) == 1, -val, val)
    return val.to(torch.float32).reshape(shape)


def lab_bfp_round(x, magnitude_bits: int):
    """tt-lab's packer on the last dim in sections of 16 (`pack_bfp8_qstrip` / `pack_bfp4_strip` rows; `choose_bfp_exponent` and
    `pack_bfp_value`, requant.cpp:36-83): the exponent is the section's largest, or one less where that gives a smaller squared error;
    magnitude = floor(|v| / scale + 0.5) in FP32, clamped to 2^bits - 1; returns the values the packed section holds. (|v| / (scale / 2)
    is 2 (|v| / scale) exactly, so both candidates come from one division; the errors are summed in FP64, as the C code.)"""
    import torch
    shape = x.shape
    if shape[-1] % 16:
        raise ValueError("lab_bfp_round: the last dim must be a multiple of 16")
    g = x.to(torch.float32).contiguous().reshape(-1, 16)
    raw_e = (g.view(torch.int32) >> 23) & 0xFF
    max_e = torch.where(g != 0, raw_e, torch.zeros_like(raw_e)).amax(dim=-1, keepdim=True)
    top = float((1 << magnitude_bits) - 1)
    scale = _pow2_f64((max_e.to(torch.int64) - 127 - (magnitude_bits - 1)).clamp(min=-1022)).to(torch.float32)
    a = g.abs()
    r = a / scale
    v1 = torch.floor(r + 0.5).clamp_(max=top).mul_(scale)
    v2 = torch.floor(r.mul_(2.0).add_(0.5)).clamp_(max=top).mul_(scale * 0.5)
    ad = a.double()
    e1 = (v1.double() - ad).square_().sum(dim=-1, keepdim=True)
    e2 = (v2.double() - ad).square_().sum(dim=-1, keepdim=True)
    mag = torch.where((max_e > 1) & (e2 < e1), v2, v1)
    return torch.where(torch.signbit(g), -mag, mag).reshape(shape)


_LUTS: dict = {}


def _luts():
    """Byte tables: a BFP4 data byte -> its two values (low nibble first), a BFP8 data byte -> its value, an exponent byte -> the scale
    2^(e - 129) (BFP4) or 2^(e - 133) (BFP8). Every product of a table value and a scale is exact in FP32."""
    import torch
    if not _LUTS:
        byte = torch.arange(256)
        nib = torch.arange(16)
        m4 = (nib & 7).to(torch.float32)
        v4 = torch.where((nib & 8) != 0, -m4, m4)
        m8 = (byte & 0x7F).to(torch.float32)
        _LUTS.update(pair4=torch.stack((v4[byte & 15], v4[byte >> 4]), dim=-1).contiguous(),
                     val8=torch.where((byte & 0x80) != 0, -m8, m8), exp4=_pow2_f64(byte - 129).to(torch.float32),
                     exp8=_pow2_f64(byte - 133).to(torch.float32))
    return _LUTS


def decode_bfp4_strips(raw, rows: int, cols: int):
    """Format 3 payload [rows, cols] -> float32 torch, all strips at once (same layout and values as ttq_io.decode_bfp4_strips)."""
    import numpy as np
    import torch
    lut = _luts()
    s = rows // 16
    b = torch.from_numpy(np.ascontiguousarray(raw, dtype=np.uint8))
    if b.numel() != s * cols * 9:
        raise ValueError(f"bfp4 payload of {b.numel()} bytes for [{rows}, {cols}]")
    b = b.view(s, cols * 9)
    out = torch.empty((s, 16, cols), dtype=torch.float32)
    for first in range(0, cols, 2048):
        count = min(2048, cols - first)
        chunk = b[:, first * 9: first * 9 + count * 9]
        e = chunk[:, :count].reshape(s, count // 16, 16).long()                           # [strip, group, row]
        data = chunk[:, count:].reshape(s, count // 16, 16, 8).long()                     # [strip, group, row, byte]
        val = lut["pair4"][data].reshape(s, count // 16, 16, 16) * lut["exp4"][e][..., None]
        out[:, :, first:first + count] = val.permute(0, 2, 1, 3).reshape(s, 16, count)
    return out.reshape(rows, cols)


def decode_bfp8_qstrips(raw, rows: int, cols: int):
    """Format 8 payload [rows, cols] -> float32 torch, all strips at once (same layout and values as ttq_io.decode_bfp8_qstrips)."""
    import numpy as np
    import torch
    lut = _luts()
    s = rows // 16
    b = torch.from_numpy(np.ascontiguousarray(raw, dtype=np.uint8))
    if b.numel() != s * cols * 17:
        raise ValueError(f"bfp8 payload of {b.numel()} bytes for [{rows}, {cols}]")
    b = b.view(s, cols * 17)
    out = torch.empty((s, 16, cols), dtype=torch.float32)
    for first in range(0, cols, 2048):
        count = min(2048, cols - first)
        chunk = b[:, first * 17: first * 17 + count * 17]
        e = chunk[:, :count].reshape(s, count // 16, 16).long()                           # [strip, tile, row]
        data = chunk[:, count:].reshape(s, count // 16, 16, 16).long()                    # [strip, tile, row, value]
        val = lut["val8"][data] * lut["exp8"][e][..., None]
        out[:, :, first:first + count] = val.permute(0, 2, 1, 3).reshape(s, 16, count)
    return out.reshape(rows, cols)


# ------------------------------------------------------------------------------------------------ the .ttq as a weight source
class Ttq:
    """The converted .ttq: records by name (ttq_io.read) and their values as float32 torch tensors."""

    def __init__(self, path: str):
        import ttq_io
        self.path = str(path)
        self.head, recs = ttq_io.read(self.path)
        self.records = {r.name: r for r in recs}
        self._fh = open(self.path, "rb")

    def identity(self) -> str:
        st = os.stat(self.path)
        return hashlib.sha256(f"{Path(self.path).resolve()}:{st.st_size}:{int(st.st_mtime)}".encode()).hexdigest()[:12]

    def fmt(self, name: str) -> int | None:
        r = self.records.get(name)
        return None if r is None else r.format

    def _read(self, offset: int, size: int):
        import numpy as np
        self._fh.seek(offset)
        a = np.fromfile(self._fh, dtype=np.uint8, count=size)
        if a.size != size:
            raise ValueError(f"{self.path}: short read at {offset}")
        return a

    def dense(self, name: str, shape: tuple[int, ...]):
        """A non-expert tensor in the checkpoint's shape, float32."""
        import numpy as np
        import torch
        r = self.records[name]
        raw = self._read(r.offset, r.size)
        if r.format == FORMAT_BFP8:
            t = decode_bfp8_qstrips(raw, *r.shape)
        elif r.format == FORMAT_BF16:
            t = (torch.from_numpy(raw.view(np.uint16).astype(np.int32)) << 16).view(torch.float32)
        elif r.format == FORMAT_F32:
            t = torch.from_numpy(raw.view(np.float32).copy())
        else:
            raise ValueError(f"{name}: format {r.format} is not a dense float tensor")
        return t.reshape(shape)

    def bf16_rows(self, name: str, rows):
        """Rows of a format-1 [V, H] tensor (the embedding), float32 [len(rows), H]."""
        import numpy as np
        import torch
        r = self.records[name]
        if r.format != FORMAT_BF16 or len(r.shape) != 2:
            raise ValueError(f"{name}: not a 2-D BF16 record")
        width = r.shape[1]
        out = np.empty((len(rows), width), dtype=np.uint16)
        for i, row in enumerate(rows):
            out[i] = self._read(r.offset + int(row) * width * 2, width * 2).view(np.uint16)
        return (torch.from_numpy(out.astype(np.int32)) << 16).view(torch.float32)

    def expert(self, name: str, e: int):
        """One routed expert [R, K] of a format-3 [E, R, K] record, float32."""
        r = self.records[name]
        n_e, rows, cols = r.shape
        per = (rows // 16) * cols * 9
        return decode_bfp4_strips(self._read(r.offset + e * per, per), rows, cols)


# ------------------------------------------------------------------------------------------------ installing the emulation
def weight_transform(name: str, x, emu: Emu, ttq_fmt: int | None):
    """Load-time repacks and LoFi on a non-expert tensor's values (from the .ttq or the pack), as the decode image holds and runs them."""
    import torch
    if not x.is_floating_point():
        return x
    lofi = False
    if name.endswith(".block_inject_weight.weight"):
        if "inj" in emu.on:
            x, lofi = lab_bfp_round(x, 7), True
    elif name.endswith(".mlp.gate.weight") or name.endswith(".mlp.shared_expert_gate.weight"):
        if emu.router_fmt == "bfp8":
            x, lofi = lab_bfp_round(x, 7), True
    elif ".mlp.shared_expert." in name:
        if emu.shexp_fmt == "bfp4":
            x = lab_bfp_round(x, 3)
        else:
            lofi = ttq_fmt == FORMAT_BFP8
    elif ttq_fmt == FORMAT_BFP8:
        lofi = True
    if lofi and "lofi" in emu.on:
        x = lofi5(x)
    return x.to(torch.float32)


def expert_bfp8(x, emu: Emu):
    """A routed expert as the converter would write it in BFP8 (tt-lab's packer on the pack's values in BF16, as the dense BFP8 records,
    requant.cpp:397-406), and as the FPU would read it: LoFi (5 bits) with `lofi`, unless --expert-fidelity says otherwise (the fused
    expert kernels of all three images are LoFi only today, so `hifi2` there is a kernel change, not a knob)."""
    x = lab_bfp_round(bf16_rne(x), 7)
    lofi = emu.expert_fidelity == "lofi" or (emu.expert_fidelity == "auto" and "lofi" in emu.on)
    return lofi5(x) if lofi else x


def install_weights(checkpoint_class, ttq: Ttq | None, emu: Emu, expert8: dict | None = None, n_real: int = N_EXPERTS):
    """Serve the emulated weights through `checkpoint_class` (`tensor`, `tensor_slice`, `tensor_rows`), on top of the pack's (pack_source.install
    first). Backbone names only; the MTP layer and the n-gram rows stay as they were. `expert8` {layer: experts}: those routed experts in BFP8
    (`expert_bfp8`) instead of the .ttq's BFP4. `n_real` < N_EXPERTS (an expert-pruned pack, Q-L B4): the .ttq holds experts 0..n_real-1; experts
    n_real..N_EXPERTS-1 are served as zeros (the router keeps the pack's n_real rows, so they are never routed: see pack_source.install)."""
    import torch
    expert8 = expert8 or {}
    zero_expert: dict[str, object] = {}
    orig = {k: getattr(checkpoint_class, k) for k in ("tensor", "tensor_slice", "tensor_rows")}
    cache: dict[str, object] = {}
    use_dense, use_experts = "dense" in emu.on, "experts" in emu.on

    def fmt(name):
        return None if ttq is None else ttq.fmt(name)

    def ours(name):
        return name.startswith(LM) or name == "lm_head.weight"

    def full(self, name):
        got = cache.get(name)
        if got is not None:
            return got
        if use_dense and fmt(name) in (FORMAT_BF16, FORMAT_BFP8, FORMAT_F32):
            shape = tuple(self.metadata(name).shape)
            if name.endswith(".mlp.gate.weight") and tuple(ttq.records[name].shape) != shape:
                shape = tuple(ttq.records[name].shape)                               # an expert-pruned pack's router: its own E rows
            x = ttq.dense(name, shape)
        else:
            x = orig["tensor"](self, name)
        x = weight_transform(name, x, emu, fmt(name))
        cache.clear()                                                               # one tensor kept: the LM head's slices share it
        cache[name] = x
        return x

    def tensor(self, name):
        if not ours(name) or EXPERT_RE.match(name):
            return orig["tensor"](self, name)
        return full(self, name).clone()

    def one_expert(self, name, layer, e):
        if e >= n_real:                                                             # past an expert-pruned pack's E: never routed
            z = zero_expert.get(name)
            if z is None:
                z = torch.zeros_like(ttq.expert(name, 0))
                zero_expert.clear()
                zero_expert[name] = z
            return z
        if e in expert8.get(layer, ()):
            return expert_bfp8(orig["tensor_slice"](self, name, (slice(e, e + 1), slice(None), slice(None)))[0], emu)
        return ttq.expert(name, e)

    def tensor_slice(self, name, selection):
        m = EXPERT_RE.match(name)
        if m:
            if use_experts and isinstance(selection, tuple) and len(selection) == 3 and isinstance(selection[0], slice) \
                    and selection[1] == slice(None) and selection[2] == slice(None) and selection[0].step in (None, 1):
                a, b, _ = selection[0].indices(N_EXPERTS)
                return torch.stack([one_expert(self, name, int(m.group(1)), e) for e in range(a, b)], dim=0)
            if use_experts:
                raise ValueError(f"lab_emu: unexpected expert selection {selection!r} for {name}")
            return orig["tensor_slice"](self, name, selection)
        if not ours(name):
            return orig["tensor_slice"](self, name, selection)
        return full(self, name)[selection].clone()

    def tensor_rows(self, name, indices):
        if use_dense and ours(name) and fmt(name) == FORMAT_BF16 and not EXPERT_RE.match(name):
            flat = indices.reshape(-1).tolist()
            rows = ttq.bf16_rows(name, flat)
            return rows.reshape(*indices.shape, rows.shape[-1])
        return orig["tensor_rows"](self, name, indices)

    checkpoint_class.tensor = tensor
    checkpoint_class.tensor_slice = tensor_slice
    checkpoint_class.tensor_rows = tensor_rows


class _FShim:
    """`torch.nn.functional` for an oracle module, with `linear` rounding its input as SrcB does (act7)."""

    def __init__(self, real):
        self._real = real

    def linear(self, input, weight, bias=None):
        return self._real.linear(act7(input), weight, bias)

    def __getattr__(self, name):
        return getattr(self._real, name)


def attention(query, key, value, combined_mask, dims, previous_length: int, kv_mode: str):
    """The oracle's attention (tt/qsa.py: scores, mask, FP32 softmax, values) with BFP8 K/V where tt-lab reads them packed. query
    [B, Hq, S, D]; key and value [B, Hkv, T, D] (keys after RoPE). Returns [B, S, Hq, D]."""
    import torch
    seq, length = query.shape[-2], key.shape[-2]
    qpos = torch.arange(previous_length, previous_length + seq).view(seq, 1)
    kpos = torch.arange(length).view(1, length)
    if kv_mode == "all":
        packed = torch.ones((seq, length), dtype=torch.bool)
    else:
        packed = (kpos // 4) < (qpos // 4)
        if kv_mode == "bm":
            packed = packed | (((kpos // 4) == (qpos // 4)) & ((qpos % 4) == 3))
    scale = dims.head_dim ** -0.5
    k_f = key.repeat_interleave(dims.kv_repeat, dim=1)
    v_f = value.repeat_interleave(dims.kv_repeat, dim=1)
    k_q = bfp8_kv(key).to(key.dtype).repeat_interleave(dims.kv_repeat, dim=1)
    v_q = bfp8_kv(value).to(value.dtype).repeat_interleave(dims.kv_repeat, dim=1)
    scores = torch.where(packed, torch.matmul(query, k_q.transpose(2, 3)), torch.matmul(query, k_f.transpose(2, 3))) * scale
    if combined_mask.is_floating_point():
        scores = scores + combined_mask
    else:
        scores = scores.masked_fill(~combined_mask, torch.finfo(scores.dtype).min)
    p = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    zero = torch.zeros((), dtype=p.dtype)
    out = torch.matmul(torch.where(packed, p, zero), v_q) + torch.matmul(torch.where(packed, zero, p), v_f)
    return out.transpose(1, 2).contiguous()


_QSA_OLD = """        repeated_key = key.repeat_interleave(dims.kv_repeat, dim=1)
        repeated_value = value.repeat_interleave(dims.kv_repeat, dim=1)
        scores = torch.matmul(query, repeated_key.transpose(2, 3)) * (dims.head_dim**-0.5)
        if combined_mask.is_floating_point():
            scores = scores + combined_mask
        else:
            scores = scores.masked_fill(~combined_mask, torch.finfo(scores.dtype).min)
        probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        output = (
            torch.matmul(probabilities, repeated_value)
            .transpose(1, 2)
            .contiguous()
            .reshape(batch, sequence, dims.query_width)
        )
"""
_QSA_NEW = """        output = _lab_emu_attention(query, key, value, combined_mask, dims, previous_length).reshape(batch, sequence, dims.query_width)
"""


_MOE_SWI_OLD = """            current = F.silu(gate) * up
            current = F.linear(current, expert.down)
            current = current * routing.scores[token_index, top_k_position, None]
"""
_MOE_SWI_NEW = """            current = F.silu(gate) * up
            current = _lab_emu_swi(current, routing.scores[token_index, top_k_position, None], token_index)
            current = F.linear(current, expert.down)
"""
# `pfswi` (Q-L B4 attribution): the prefill image's routed SwiGLU in FP8-E4M3 (weight applied, x64 scale, layers >= 1;
# qwen38_pf_moe.h fill_wt wt_scale 64, qwen38_pf_sfpu.h:319-332 out_fp8_e4m3, pf_run_moe_full_layer swi_fp8 = l >= 1). It applies to the
# prompt positions only (the device prefilled them; generated positions come from the batch-MTP image). Set per (layer, item) in run().
_PF_CTX = {"layer": 0, "plen": 0}


def fp8_e4m3(v):
    """Round to FP8-E4M3 (3 mantissa bits, exponents -6..8, subnormals at 2^-9), round half to even, saturating at 448."""
    import torch
    a = v.abs().clamp(max=448.0)
    e = torch.floor(torch.log2(a.clamp(min=2.0 ** -9))).clamp(min=-6.0)
    step = torch.pow(2.0, e - 3.0)
    return torch.sign(v) * (torch.round(a / step) * step).clamp(max=448.0)


def _pf_swi(x, w, token_index):
    y = x * w
    if _PF_CTX["layer"] >= 1:
        m = token_index < _PF_CTX["plen"]
        if bool(m.any()):
            y = y.clone()
            y[m] = fp8_e4m3(y[m] * 64.0) / 64.0
    return y


def text_patches(emu: Emu) -> list[tuple[str, str, str]]:
    """Source patches (ref_oracle.PATCHES form) that give the hooks a place: identity functions unless a switch is on."""
    p = [
        ("tt.layer", "            hidden_states = hidden_states + ple_output\n",
                     "            hidden_states = _lab_emu_res(hidden_states + ple_output)\n"),
        ("tt.layer", "        hidden_states = self.attention_gr.write(attention_output, attention_gr_state)\n",
                     "        hidden_states = _lab_emu_res(self.attention_gr.write(_lab_emu_out(attention_output), attention_gr_state))\n"),
        ("tt.layer", "        hidden_states = self.mlp_gr.write(mlp_output, mlp_gr_state)\n",
                     "        hidden_states = _lab_emu_res(self.mlp_gr.write(_lab_emu_out(mlp_output), mlp_gr_state))\n"),
        ("tt.moe", "        logits = F.linear(flat, self.weights.router_weight)\n",
                   "        logits = _lab_emu_rtrlog(F.linear(flat, self.weights.router_weight))\n"),
    ]
    if "kv" in emu.on:
        p.append(("tt.qsa", _QSA_OLD, _QSA_NEW))
    if "pfswi" in emu.on:
        p.append(("tt.moe", _MOE_SWI_OLD, _MOE_SWI_NEW))
    return p


def install_hooks(emu: Emu, pkg: str) -> None:
    """Set the hook functions and the F shims in the imported oracle modules."""
    import torch.nn.functional as real_f
    mods = {m: sys.modules[f"{pkg}.{m}"] for m in ("tt.layer", "tt.moe", "tt.qsa", "tt.gdn", "tt.gr", "tt.ple", "tt.model", "reference")}

    def ident(x):
        return x

    mods["tt.layer"]._lab_emu_res = bf16_rne if "res" in emu.on else ident
    mods["tt.layer"]._lab_emu_out = bf16_rne if "act" in emu.on else ident
    mods["tt.moe"]._lab_emu_rtrlog = bf16_rne if "rtrlog" in emu.on else ident
    if "pfswi" in emu.on:
        mods["tt.moe"]._lab_emu_swi = _pf_swi
    if "kv" in emu.on:
        mode = emu.kv_mode
        mods["tt.qsa"]._lab_emu_attention = lambda q, k, v, m, d, prev: attention(q, k, v, m, d, prev, mode)
    if "act" in emu.on:
        shim = _FShim(real_f)
        for m in mods.values():
            if getattr(m, "F", None) is real_f:
                m.F = shim


# ------------------------------------------------------------------------------------------------ the pass
def head_rows(hidden, weight, targets, im_end: int, ref_top: list | None, k: int = strata_tsv.TOPK, chunk: int = 256):
    """As ref_a.topk_rows, plus (with ref_top: Ref A''s top-64 ids per row, or None) the log-probabilities of those ids."""
    import torch
    n = hidden.shape[0]
    top_ids = torch.empty((n, k), dtype=torch.long)
    top_lp = torch.empty((n, k), dtype=torch.float32)
    tgt_lp = torch.empty(n, dtype=torch.float32)
    end_lp = torch.empty(n, dtype=torch.float32)
    support: dict[int, list[float]] = {}
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        logits = hidden[a:b] @ weight.T
        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        vals, idx = torch.topk(logits, k, dim=-1)
        top_ids[a:b], top_lp[a:b] = idx, vals - lse
        tgt_lp[a:b] = logits.gather(1, targets[a:b].view(-1, 1)).squeeze(1) - lse.squeeze(1)
        end_lp[a:b] = logits[:, im_end] - lse.squeeze(1)
        if ref_top is not None:
            for q in range(a, b):
                ids = ref_top[q]
                if ids is not None:
                    support[q] = [round(float(v), 6) for v in (logits[q - a, ids] - lse[q - a, 0]).tolist()]
    return top_ids, top_lp, tgt_lp, end_lp, support


def read_tsv(path: str) -> dict[str, dict[int, tuple[int, list[tuple[int, float]]]]]:
    """{segment: {pos: (target, [(id, logp)] x 64)}} of a quality TSV and its .seg.json."""
    seg = json.loads(Path(path + ".seg.json").read_text())
    segs = seg["segments"] if isinstance(seg, dict) else seg
    by_line = {}
    for s in segs:
        for i in range(s["first_line"], s["end_line"]):
            by_line[i] = s["name"]
    out: dict[str, dict] = {s["name"]: {} for s in segs}
    with open(path) as f:
        for i, line in enumerate(f):
            name = by_line.get(i)
            if name is None:
                continue
            fl = line.rstrip("\n").split("\t")
            out[name][int(fl[0])] = (int(fl[1]), [(int(a), float(b)) for a, b in (x.split(":") for x in fl[8:])])
    return out


def run(checkpoint: str, items, out_tsv: str, work: str, emu: Emu, pack: tuple[str, str], ttq_path: str | None,
        ref_tsv: str | None = None, save_every: int = 4, stop_after_layer: int | None = None, root=None, prompt_lens: dict | None = None,
        log=lambda m: print(m, file=sys.stderr, flush=True)) -> dict:
    import torch
    import pack_source
    import ref_a
    import ref_oracle
    t_start = time.monotonic()
    the_pack = pack_source.Pack.from_dir(*pack)
    pack_id = f"pack-{pack[1]}-{the_pack.identity()}"
    if emu.needs_ttq() and not ttq_path:
        raise ValueError(f"switches {sorted(emu.on)} need --ttq")
    ttq = Ttq(ttq_path) if ttq_path else None
    extra = text_patches(emu)
    pack_e = pack_source.pack_experts(the_pack)                                       # 512, or 256 for the expert-pruned Coder (Q-L B4)

    def patch(ck):
        pack_source.install(ck.Qwen38Checkpoint, None, the_pack, torch.float32, pad_experts_to=N_EXPERTS if pack_e < N_EXPERTS else None)
        install_weights(ck.Qwen38Checkpoint, ttq, emu, emu.expert8_sets(), n_real=pack_e)
        install_hooks(emu, ref_oracle.PKG)

    saved = list(ref_oracle.PATCHES)
    ref_oracle.PATCHES.extend(extra)                                                  # this process only; ref_oracle.py is unchanged
    try:
        oracle, mods = ref_oracle.load(checkpoint, root or ref_oracle.DEFAULT_ROOT, patch=patch)
    finally:
        ref_oracle.PATCHES[:] = saved
    cfg, model = oracle.config, mods["model"]
    if pack_e < N_EXPERTS:
        log(f"pack {pack[1]}: {pack_e} routed experts a layer: routing over the pack's {pack_e} router rows, experts {pack_e}..{N_EXPERTS - 1} served as zeros")
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    layers = cfg.num_hidden_layers
    ids = [torch.tensor([i.ids], dtype=torch.long) for i in items]
    key = ref_a.items_digest(items) + f"+{pack_id}+lab_emu[{emu.label()}]" + (f"+ttq-{ttq.identity()}" if ttq else "")
    Path(work).mkdir(parents=True, exist_ok=True)
    state_path = Path(work) / "state.pt"
    hs, first = None, 0
    if state_path.exists():
        st = torch.load(state_path, weights_only=False)
        if st["key"] == key and st["checkpoint"] == str(Path(checkpoint).resolve()):
            hs, first = st["hs"], st["next_layer"]
            log(f"resuming at layer {first} from {state_path}")
    layer_s = []
    with torch.inference_mode():
        if hs is None:
            hs = [oracle.model_io.embed(x).repeat(1, 1, cfg.residual_branches) for x in ids]
        ropes = [model.text_rope(cfg, batch=1, length=x.shape[1], dtype=torch.float32) for x in ids]
        masks = [ref_a.causal_mask(x.shape[1]) for x in ids]
        for i in range(first, layers):
            t0 = time.monotonic()
            layer = oracle.layer(i)
            for k in range(len(items)):
                _PF_CTX["layer"], _PF_CTX["plen"] = i, (prompt_lens or {}).get(items[k].name, 0)
                h, state, aux = layer.forward(hs[k], input_ids=ids[k], position_embeddings=ropes[k], attention_mask=masks[k], state=None)
                hs[k] = h
                del state, aux
            oracle._layers.pop(i, None)
            del layer
            gc.collect()
            layer_s.append(round(time.monotonic() - t0, 1))
            log(f"layer {i + 1}/{layers} done in {layer_s[-1]:.1f} s ({sum(x.shape[1] for x in ids)} tokens) [{emu.label()}]")
            if stop_after_layer is not None and i >= stop_after_layer:
                log(f"stopping after layer {i} (--stop-after-layer); {time.monotonic() - t_start:.1f} s")
                return {"stopped_after_layer": i, "layer_s": layer_s, "wall_s": round(time.monotonic() - t_start, 1)}
            if (i + 1) % save_every == 0 and i + 1 < layers:
                tmp = state_path.with_suffix(".tmp")
                torch.save({"key": key, "checkpoint": str(Path(checkpoint).resolve()), "next_layer": i + 1, "hs": hs}, tmp)
                os.replace(tmp, state_path)
        finals = [oracle.final_mixer(h)[0] for h in hs]
        del hs
        if "act" in emu.on:
            finals = [act7(f) for f in finals]
        weight = torch.cat([oracle.model_io.lm_head_weight_shard(d) for d in range(4)], dim=0)
        ref = read_tsv(ref_tsv) if ref_tsv else None
        segments, support = [], {}
        for it, x, f in zip(items, ids, finals):
            n = len(it.ids) - 1
            ref_top = None
            if ref is not None:
                rows = ref.get(it.name, {})
                ref_top = [[i for i, _ in rows[q][1]] if q in rows else None for q in range(n)]
            top_ids, top_lp, tgt_lp, end_lp, sup = head_rows(f[:-1], weight, x[0, 1:], strata_tsv.IM_END, ref_top)
            segments.append((it.name, list(ref_a.rows_of(0, x[0, 1:].tolist(), top_ids, top_lp, tgt_lp, end_lp))))
            support[it.name] = {str(q): v for q, v in sup.items()}
            log(f"scored {it.name}: {n} positions")
    counts = strata_tsv.write(out_tsv, segments)
    if ref_tsv:
        Path(out_tsv + ".support.json").write_text(json.dumps({"ref_tsv": str(ref_tsv), "rows": support}))
    state_path.unlink(missing_ok=True)
    meta = {"tool": "tt/ref/lab_emu.py", "emu": emu.label(), "switches": sorted(emu.on), "checkpoint": str(Path(checkpoint).resolve()),
            "weights": pack_id, "ttq": None if ttq is None else {"path": ttq.path, "identity": ttq.identity()}, "items_sha256": key,
            "positions": counts, "torch": torch.__version__, "threads": torch.get_num_threads(), "layer_s": layer_s,
            "wall_s": round(time.monotonic() - t_start, 1), "patches_sha256": hashlib.sha256(json.dumps(ref_oracle.PATCHES + extra).encode()).hexdigest(),
            "bfp8_experts_per_layer": {str(L): len(s) for L, s in sorted(emu.expert8_sets().items())}, "hot_counts": emu.hot_counts}
    Path(out_tsv + ".meta.json").write_text(json.dumps(meta, indent=1))
    return meta


# ------------------------------------------------------------------------------------------------ scoring
def judge(tok: int, top, max_margin: float):
    best_id, best_lp = top[0]
    if tok == best_id:
        return "exact", 0.0
    lp = next((x for i, x in top if i == tok), None)
    m = None if lp is None else round(best_lp - lp, 6)
    return ("near" if m is not None and m <= max_margin else "hard"), m


def cut_at_eos(ids):
    for i, t in enumerate(ids):
        if t in EOS:
            return ids[: i + 1]
    return ids


def score(emu_tsv: str, ref_tsv: str, streams: str, devices: list[tuple[str, str]], max_margin: float = 0.25, all_exclude=()) -> dict:
    """The emulation's argmax at each generated row of the streams, judged against Ref A'; KL(ref || emu) on Ref A''s top-64; and per
    device run (LABEL, GLOB of score JSONs): argmax agreement and the overlap of hard positions."""
    import math
    emu, ref = read_tsv(emu_tsv), read_tsv(ref_tsv)
    sup_path = Path(emu_tsv + ".support.json")
    support = json.loads(sup_path.read_text())["rows"] if sup_path.exists() else {}
    dev_rows: dict[str, dict[str, dict[int, tuple[int, str]]]] = {}
    for label, pattern in devices:
        d: dict[str, dict] = {}
        for f in sorted(glob.glob(pattern)):
            j = json.loads(Path(f).read_text())
            d[j["name"]] = {p["index"]: (p["dev"], p["dev_judge"], p.get("kl_top64")) for p in j["positions"]}
        if not d:
            raise ValueError(f"--device {label}: no files match {pattern}")
        dev_rows[label] = d
    out = {"emu_tsv": emu_tsv, "ref_tsv": ref_tsv, "streams": streams, "max_margin": max_margin, "records": {}}
    tot = {"exact": 0, "near": 0, "hard": 0}
    kls, hard_all, row_kl = [], [], []
    cmp = {label: {"rows": 0, "argmax_equal": 0, "hard_both": 0, "hard_emu_only": 0, "hard_dev_only": 0, "dev_hard": 0, "dev_kl": []}
           for label in dev_rows}
    for s in json.loads(Path(streams).read_text())["streams"]:
        name, p = s["prompt"], len(s["prompt_token_ids"])
        gen = cut_at_eos(s["device_token_ids"])[:COMPARED]
        rec = {"rows": 0, "exact": 0, "near": 0, "hard": [], "kl": []}
        for r in range(len(gen)):
            q = p - 1 + r
            if q not in ref.get(name, {}) or q not in emu.get(name, {}):
                continue
            top = ref[name][q][1]
            e_top = emu[name][q][1]
            tok = e_top[0][0]
            j, m = judge(tok, top, max_margin)
            rec["rows"] += 1
            if j == "hard":
                rec["hard"].append((r, tok, top[0][0], m, round(e_top[0][1] - next((v for i, v in e_top if i == top[0][0]), float("nan")), 4)))
                hard_all.append((name, r))
            else:
                rec[j] += 1
            sp = support.get(name, {}).get(str(q))
            if sp is not None:
                kl = sum(math.exp(lp) * (lp - le) for (_, lp), le in zip(top, sp))
                rec["kl"].append(kl)
                kls.append(kl)
                row_kl.append((name, r, kl))
            for label, d in dev_rows.items():
                dv = d.get(name, {}).get(r)
                if dv is None:
                    continue
                c = cmp[label]
                c["rows"] += 1
                c["argmax_equal"] += int(dv[0] == tok)
                eh, dh = j == "hard", dv[1] == "hard"
                c["hard_both"] += int(eh and dh)
                c["hard_emu_only"] += int(eh and not dh)
                c["hard_dev_only"] += int(dh and not eh)
                c["dev_hard"] += int(dh)
                if dv[2] is not None:
                    c["dev_kl"].append(dv[2])
        tot["exact"] += rec["exact"]
        tot["near"] += rec["near"]
        tot["hard"] += len(rec["hard"])
        rec["mean_kl_top64"] = round(sum(rec["kl"]) / len(rec["kl"]), 5) if rec["kl"] else None
        del rec["kl"]
        out["records"][name] = rec
    out["counts"] = tot
    out["mean_kl_top64"] = round(sum(kls) / len(kls), 5) if kls else None
    out["hard_positions"] = hard_all
    for c in cmp.values():
        c["dev_mean_kl_top64"] = round(sum(c["dev_kl"]) / len(c["dev_kl"]), 5) if c["dev_kl"] else None
        del c["dev_kl"]
    out["devices"] = cmp
    out["row_kl"] = row_kl
    row_all = []                                              # every position of the items (prompts too: all are teacher-forced)
    for name, rows in support.items():
        if name in all_exclude:
            continue
        for q, sp in rows.items():
            top = ref.get(name, {}).get(int(q))
            if top is not None:
                row_all.append((name, int(q), sum(math.exp(lp) * (lp - le) for (_, lp), le in zip(top[1], sp))))
    out["row_kl_all"] = row_all
    out["all_positions_exclude"] = list(all_exclude)
    out["mean_kl_top64_all_positions"] = round(sum(k for *_, k in row_all) / len(row_all), 5) if row_all else None
    return out


def _paired_kl(rows, base_rows, boots: int, seed: int):
    import random
    bk = {(n, r): k for n, r, k in base_rows}
    per: dict[str, list[float]] = {}
    for n, r, k in rows:
        if (n, r) in bk:
            v = per.setdefault(n, [0.0, 0.0])
            v[0] += k
            v[1] += bk[(n, r)]
    names = sorted(per)
    if not names:
        raise ValueError("no common rows with KL: was --ref-tsv given to both runs?")
    rel = sum(per[n][0] for n in names) / sum(per[n][1] for n in names) - 1.0
    rng = random.Random(seed)
    samples = []
    for _ in range(boots):
        pick = [rng.choice(names) for _ in names]
        samples.append(sum(per[n][0] for n in pick) / sum(per[n][1] for n in pick) - 1.0)
    samples.sort()
    return round(rel, 4), [round(samples[int(0.025 * boots)], 4), round(samples[int(0.975 * boots) - 1], 4)]


def paired(out: dict, base: dict, boots: int = 4000, seed: int = 0) -> dict:
    """KL of `out` against `base` (two scores of the same streams) on their common rows: the relative change of the summed KL, a 95%
    interval from a bootstrap over the records (rows of one record move together), on the generated rows and on every position of the
    items; and the hard rows fixed and new."""
    rel, ci = _paired_kl(out["row_kl"], base["row_kl"], boots, seed)
    res = {"base": base["emu_tsv"], "kl_rel": rel, "kl_rel_ci95": ci}
    if out.get("row_kl_all") and base.get("row_kl_all"):
        res["kl_rel_all_positions"], res["kl_rel_all_positions_ci95"] = _paired_kl(out["row_kl_all"], base["row_kl_all"], boots, seed)
    hv, hb = {tuple(x) for x in out["hard_positions"]}, {tuple(x) for x in base["hard_positions"]}
    res.update(hard_fixed=sorted(hb - hv), hard_new=sorted(hv - hb))
    return res


# ------------------------------------------------------------------------------------------------ routed-expert studies
def hot_counts(routing: list[str], out: str) -> dict:
    """Per layer, how often each routed expert is selected (top-10 of every token) in ref_a.py --routing traces, summed over the traces;
    and how much of the selections the top 5 / 10 / 25% of the experts hold, in the traces themselves and across traces (ranked on one,
    counted on the other)."""
    import torch
    per = []
    sources = []
    for p in routing:
        r = torch.load(p, weights_only=False)
        c = torch.zeros((N_LAYERS, N_EXPERTS), dtype=torch.long)
        tokens = 0
        for item in r["indices"]:
            for L, ix in enumerate(item):
                c[L] += torch.bincount(ix.long().reshape(-1), minlength=N_EXPERTS)
            tokens += int(item[0].shape[0])
        per.append(c)
        sources.append({"path": str(Path(p).resolve()), "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12], "items": list(r["items"]),
                        "tokens": tokens})
    total = sum(per)

    def share(rank_by, count_on, frac):
        n = int(round(frac * N_EXPERTS))
        top = torch.argsort(-rank_by.double() + torch.arange(N_EXPERTS).double() * 1e-9, dim=1)[:, :n]
        return float((count_on.gather(1, top).sum(1).double() / count_on.sum(1).double()).mean())

    cover = {}
    for frac in (0.05, 0.10, 0.25):
        row = {"in_sample": round(share(total, total, frac), 4)}
        if len(per) == 2:
            row["rank_0_count_1"] = round(share(per[0], per[1], frac), 4)
            row["rank_1_count_0"] = round(share(per[1], per[0], frac), 4)
        cover[f"{frac:g}"] = row
    doc = {"tool": "tt/ref/lab_emu.py hot", "sources": sources, "counts": {str(L): total[L].tolist() for L in range(N_LAYERS)},
           "share_of_selections_by_top_fraction": cover}
    Path(out).write_text(json.dumps(doc))
    return {k: v for k, v in doc.items() if k != "counts"}


def q2_0_expert(pack, gguf_name: str, e: int):
    """(q [R, K] int8 in {-1, 0, 1, 2}, d [R, K / 64] float32) of expert e of a Q2_0 GGUF expert tensor, from its raw blocks
    (block_q2_0: an FP16 d, then 64 2-bit codes, code - 1 = q; dequantize_row_q2_0, ggml-quants.c:439-456). d may be negative (the
    block's levels are then {1, 0, -1, -2} x |d|)."""
    import numpy as np
    ent = pack.entries[gguf_name]
    if ent.tensor["type_name"] != "Q2_0":
        raise ValueError(f"{gguf_name} is {ent.tensor['type_name']}, not Q2_0")
    k, r, _e = ent.tensor["ne"]
    nblk = r * k // 64
    with open(ent.path, "rb") as f:
        f.seek(ent.header["data_offset"] + ent.tensor["offset"] + e * nblk * 18)
        raw = np.fromfile(f, dtype=np.uint8, count=nblk * 18).reshape(nblk, 18)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(r, k // 64)
    q = np.stack([(raw[:, 2:] >> (2 * i)) & 3 for i in range(4)], axis=-1).reshape(r, k).astype(np.int8) - 1
    return q, d


def structure(pack_dir: str, tier: str, ttq_path: str, layers: list[int], experts: list[int]) -> dict:
    """Where the BFP4 loss of the routed experts comes from (item 0b step 0), on a sample: the pack's Q2_0 codes and scales against the
    .ttq's BFP4 values, per BFP4 section (16 consecutive inputs of one output row, requant.cpp:383-393), with two other BFP4 roundings of
    the same values: the best exponent of every section over all exponents, and levels kept in proportion (|q| x round(d / s))."""
    import numpy as np
    import torch
    import pack_source
    pack = pack_source.Pack.from_dir(pack_dir, tier)
    ttq = Ttq(ttq_path)
    acc: dict[str, list[float]] = {}

    def add(key, err2, ref2):
        a = acc.setdefault(key, [0.0, 0.0])
        a[0] += float(err2)
        a[1] += float(ref2)

    counts = {"values": 0, "changed": 0, "nonzero": 0, "nonzero_to_zero": 0, "sections": 0, "sections_with_2": 0, "sections_one_d": 0,
              "sections_pure_scale": 0, "negative_d": 0, "blocks": 0}
    for L in layers:
        for which, parts in (("gate_up", ("ffn_gate_exps", "ffn_up_exps")), ("down", ("ffn_down_exps",))):
            name = f"{LM}layers.{L}.mlp.experts.{which}_proj"
            for e in experts:
                qs, ds = zip(*(q2_0_expert(pack, f"blk.{L}.{p}.weight", e) for p in parts))
                q, d = np.concatenate(qs, axis=0), np.concatenate(ds, axis=0)
                rows, cols = q.shape
                dv = np.repeat(d, 64, axis=1)
                counts["negative_d"] += int((d < 0).sum())
                counts["blocks"] += d.size
                x = q.astype(np.float32) * dv
                built = pack_source.build(pack, name, (e, e + 1))[0]
                if not np.array_equal(built, x):
                    raise ValueError(f"{name} expert {e}: the raw Q2_0 blocks do not give pack_source's values")
                lab = ttq.expert(name, e).numpy()
                sec = lambda a: a.reshape(rows, cols // 16, 16)                      # noqa: E731
                xs, ls, qsec, dsec = sec(x), sec(lab), sec(q), sec(dv)
                counts["values"] += x.size
                counts["changed"] += int((lab != x).sum())
                nz = x != 0
                counts["nonzero"] += int(nz.sum())
                counts["nonzero_to_zero"] += int((nz & (lab == 0)).sum())
                counts["sections"] += xs.shape[0] * xs.shape[1]
                has2 = (qsec == 2).any(-1)
                counts["sections_with_2"] += int(has2.sum())
                counts["sections_one_d"] += int((dsec.max(-1) == dsec.min(-1)).sum())
                ratio = np.where(xs != 0, ls / np.where(xs != 0, xs, 1), np.nan)
                with np.errstate(all="ignore"):
                    pure = np.nanmax(ratio, -1) == np.nanmin(ratio, -1)
                counts["sections_pure_scale"] += int(pure.sum())
                err2, ref2 = ((ls - xs) ** 2).sum(-1), (xs ** 2).sum(-1)
                add("all", err2.sum(), ref2.sum())
                add(f"{which}", err2.sum(), ref2.sum())
                add("sections_with_a_2", err2[has2].sum(), ref2[has2].sum())
                add("sections_without_2", err2[~has2].sum(), ref2[~has2].sum())
                # the d / max d split asked for (one d per section in this layout: every section reads 1.0)
                ad = np.abs(dsec)
                rmax = ad / np.maximum(ad.max(-1, keepdims=True), 1e-30)
                for lo, hi, key in ((0.999, 2.0, "|d|/max|d|=1"), (0.5, 0.999, "|d|/max|d|=[0.5,1)"), (0.0, 0.5, "|d|/max|d|<0.5")):
                    m = (rmax >= lo) & (rmax < hi)
                    add(key, ((ls - xs) ** 2)[m].sum(), (xs ** 2)[m].sum())
                # alternatives on the same values (FP32 arithmetic as tt-lab's packer)
                xt = torch.from_numpy(xs.reshape(-1, 16))
                add("alt_lab_port_fp32", ((lab_bfp_round(xt, 3) - xt) ** 2).sum().item(), (xt ** 2).sum().item())
                add("alt_lab_port_bf16", ((lab_bfp_round(bf16_rne(xt), 3) - xt) ** 2).sum().item(), (xt ** 2).sum().item())
                a = xt.abs()
                u = a.view(torch.int32).to(torch.int64)
                max_e = torch.where(a != 0, (u >> 23) & 0xFF, torch.zeros_like(u)).amax(-1, keepdim=True)
                best = None
                prop = None
                qt = torch.from_numpy(qsec.reshape(-1, 16).astype(np.float32))
                dt = torch.from_numpy(np.abs(dsec).reshape(-1, 16)[:, :1].copy())
                live = a.amax(-1, keepdim=True) > 0
                for off in range(-3, 3):
                    scale = _pow2_f64((max_e + off - 129).clamp(min=-1022)).to(torch.float32)
                    v = torch.sign(xt) * torch.floor(a / scale + 0.5).clamp(max=7.0) * scale
                    e2 = ((v - xt) ** 2).sum(-1, keepdim=True)
                    best = e2 if best is None else torch.minimum(best, e2)
                    md = torch.where(live, torch.floor(dt / scale + 0.5), torch.zeros_like(dt))
                    pv = torch.sign(xt) * (qt.abs() * md).clamp(max=7.0) * scale
                    p2 = ((pv - xt) ** 2).sum(-1, keepdim=True)
                    prop = p2 if prop is None else torch.minimum(prop, p2)
                add("alt_best_exponent", best.sum().item(), (xt ** 2).sum().item())
                add("alt_proportional_levels", prop.sum().item(), (xt ** 2).sum().item())
                add("alt_bfp8_lab", ((lab_bfp_round(bf16_rne(xt), 7) - xt) ** 2).sum().item(), (xt ** 2).sum().item())
                add("alt_bfp8_lab_lofi", ((lofi5(lab_bfp_round(bf16_rne(xt), 7)) - xt) ** 2).sum().item(), (xt ** 2).sum().item())
    rel = {k: round((v[0] / v[1]) ** 0.5, 5) if v[1] else None for k, v in acc.items()}
    frac = {"changed": counts["changed"] / counts["values"], "nonzero_to_zero": counts["nonzero_to_zero"] / max(1, counts["nonzero"]),
            "sections_with_a_2": counts["sections_with_2"] / counts["sections"], "sections_with_one_d": counts["sections_one_d"] / counts["sections"],
            "sections_pure_scale_error": counts["sections_pure_scale"] / counts["sections"], "blocks_negative_d": counts["negative_d"] / counts["blocks"]}
    return {"layers": layers, "experts": experts, "counts": counts, "fractions": {k: round(v, 5) for k, v in frac.items()},
            "relative_error": rel}


# ------------------------------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--pack", required=True)
    r.add_argument("--pack-tier", default="Q2_0")
    r.add_argument("--ttq", help="the converted model .ttq (model-bfp4e-bfp8d-mtp.ttq); needed by dense, experts, lofi")
    r.add_argument("--items", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--emu", required=True, help="switches: decode | none | a comma list of " + ", ".join(SWITCHES) + " with -x / +x")
    r.add_argument("--kv-mode", default="decode", choices=KV_MODES)
    r.add_argument("--router-fmt", default="bf16", choices=("bf16", "bfp8"))
    r.add_argument("--shexp-fmt", default="bfp8", choices=("bfp8", "bfp4"))
    r.add_argument("--ref-tsv", help="Ref A''s TSV of the same items: also write the emulation's log-probs of its top-64 (for KL)")
    r.add_argument("--limit", type=int)
    r.add_argument("--max-tokens", type=int)
    r.add_argument("--save-every", type=int, default=4)
    r.add_argument("--stop-after-layer", type=int, help="end after this layer (a timing and smoke check: no TSV)")
    r.add_argument("--experts-bfp8", default="", help="layers (e.g. 0-7,16-23) whose routed experts are BFP8 (expert_bfp8), not the .ttq's BFP4")
    r.add_argument("--experts-bfp8-hot", type=float, default=0.0, help="per layer, this fraction of the experts (most selected in --hot-counts) in BFP8")
    r.add_argument("--hot-counts", help="JSON from `lab_emu.py hot`")
    r.add_argument("--prompt-streams", help="streams JSON whose prompt_token_ids give each item's prompt length (needed by pfswi)")
    r.add_argument("--expert-fidelity", default="auto", choices=("auto", "lofi", "hifi2"),
                   help="BFP8 experts at LoFi or HiFi2 regardless of the lofi switch (auto: follow it)")
    s = sub.add_parser("score")
    s.add_argument("--emu-tsv", required=True)
    s.add_argument("--ref-tsv", required=True)
    s.add_argument("--streams", required=True)
    s.add_argument("--device", action="append", default=[], help="LABEL=GLOB of device score JSONs (repeatable)")
    s.add_argument("--max-margin", type=float, default=0.25)
    s.add_argument("--base-tsv", help="another emulation TSV of the same items (with its support file): KL change against it, paired")
    s.add_argument("--all-exclude", default="", help="records left out of the all-position KL (comma list), e.g. document: its prompt "
                   "holds a few positions with KL of 3-8 nats that move with any rounding")
    s.add_argument("--json")
    h = sub.add_parser("hot")
    h.add_argument("--routing", action="append", required=True, help="a ref_a.py --routing trace (repeatable; counts are summed)")
    h.add_argument("--out", required=True)
    st = sub.add_parser("structure")
    st.add_argument("--pack", required=True)
    st.add_argument("--pack-tier", default="Q2_0")
    st.add_argument("--ttq", required=True)
    st.add_argument("--layers", default="0,11,23,35,47")
    st.add_argument("--experts", default="0,1,63,127,128,191,255,256,300,383,384,400,447,448,500,511")
    st.add_argument("--json")
    ns = ap.parse_args(argv)
    if ns.cmd == "hot":
        print(json.dumps(hot_counts(ns.routing, ns.out), indent=1))
        return 0
    if ns.cmd == "structure":
        import torch
        torch.set_num_threads(len(os.sched_getaffinity(0)))
        rep_ = structure(ns.pack, ns.pack_tier, ns.ttq, [int(x) for x in ns.layers.split(",")], [int(x) for x in ns.experts.split(",")])
        print(json.dumps(rep_, indent=1))
        if ns.json:
            Path(ns.json).write_text(json.dumps(rep_, indent=1))
        return 0
    if ns.cmd == "run":
        import ref_a
        emu = Emu.parse(ns.emu, ns.kv_mode, ns.router_fmt, ns.shexp_fmt, ns.experts_bfp8, ns.experts_bfp8_hot, ns.hot_counts, ns.expert_fidelity)
        items = ref_a.load_items(ns.items, ns.limit, ns.max_tokens)
        print(f"{len(items)} items, {sum(len(i.ids) for i in items)} tokens; emulation {emu.label()}", file=sys.stderr)
        plens = None
        if ns.prompt_streams:
            plens = {s["prompt"]: len(s["prompt_token_ids"]) for s in json.loads(Path(ns.prompt_streams).read_text())["streams"]}
        if "pfswi" in emu.on and not plens:
            raise SystemExit("pfswi needs --prompt-streams")
        meta = run(ns.checkpoint, items, ns.out, ns.work, emu, (ns.pack, ns.pack_tier), ns.ttq, ns.ref_tsv, ns.save_every, ns.stop_after_layer,
                   prompt_lens=plens)
        print(json.dumps(meta, indent=1))
        return 0
    devices = []
    for d in ns.device:
        label, _, pattern = d.partition("=")
        if not pattern:
            ap.error(f"--device wants LABEL=GLOB, got {d!r}")
        devices.append((label, pattern))
    excl = tuple(x for x in ns.all_exclude.split(",") if x)
    out = score(ns.emu_tsv, ns.ref_tsv, ns.streams, devices, ns.max_margin, excl)
    if ns.base_tsv:
        out["paired"] = paired(out, score(ns.base_tsv, ns.ref_tsv, ns.streams, [], ns.max_margin, excl))
    c = out["counts"]
    print(f"{Path(ns.emu_tsv).name}: exact {c['exact']} near {c['near']} hard {c['hard']}; mean KL(top64) {out['mean_kl_top64']}; all positions"
          f"{' but ' + ','.join(excl) if excl else ''} {out['mean_kl_top64_all_positions']}")
    for name, rec in out["records"].items():
        if rec["hard"]:
            print(f"  {name}: hard {[(h[0], h[1], h[2], h[3]) for h in rec['hard']]}")
    for label, cc in out["devices"].items():
        print(f"  vs {label} (device hard {cc['dev_hard']}, mean KL {cc['dev_mean_kl_top64']}): argmax equal on {cc['argmax_equal']}/{cc['rows']} "
              f"rows; hard on both {cc['hard_both']}, emulation only {cc['hard_emu_only']}, device only {cc['hard_dev_only']}")
    if "paired" in out:
        pp = out["paired"]
        allp = (f"; all positions {pp['kl_rel_all_positions']:+.1%} (95% {pp['kl_rel_all_positions_ci95'][0]:+.1%} .. "
                f"{pp['kl_rel_all_positions_ci95'][1]:+.1%})") if "kl_rel_all_positions" in pp else ""
        print(f"  vs {Path(pp['base']).name}: KL {pp['kl_rel']:+.1%} (95% {pp['kl_rel_ci95'][0]:+.1%} .. {pp['kl_rel_ci95'][1]:+.1%}, records "
              f"resampled){allp}; hard fixed {len(pp['hard_fixed'])}, new {len(pp['hard_new'])}")
    if ns.json:
        Path(ns.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
