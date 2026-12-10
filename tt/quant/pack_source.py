"""Strata's GGUF pack as the demo's weight source (M1.5, ADR-013; P1 stage 2). Torch is imported inside the functions.

The demo reads every weight through `Qwen38Checkpoint.tensor`, `.tensor_slice` and `.tensor_rows` (`checkpoint.py:262-333`) and the n-gram table
through `Qwen38CheckpointRowReader` (`checkpoint.py:388-500`, imported by `ttnn/ple.py:24, 757`). `install` replaces those four for every backbone
tensor that the pack holds, so the cache builders, the start-up admission and the CPU reference all see the pack's weights:

- the value is the pack's own, dequantized on the host with Strata's ggml code (`tt/tools/dequant.py`), in the checkpoint's name, shape and
  convention (`SPECS`: GGUF `ne` is innermost-first, so a GGUF `[in, out]` matrix is the checkpoint's `[out, in]`; a few tensors are stored
  split or transformed, see `MAP`);
- the result is a new tensor in this process's own memory, never a view of a file mapping (so a pinned upload cannot meet the private-mapping
  livelock of docs/incidents/2026-12-02.md);
- the MTP head, the vision tower and the PLE constants (`layer_multipliers`, `ngram_heads_*`) are not in the pack and still come from the
  checkpoint (ADR-013: MTP from the original BF16), which must stay on disk (the demo checks its index, `checkpoint.py:135-137`);
- the n-gram table rows come from the pack's IQ4_NL `per_layer_token_embd` (128 checkpoint parts of 2,500,012 rows, concatenated), dequantized
  to the 320 BF16 bytes per row the demo expects (one dequantize call per batch of rows).

Every transform was checked against the original checkpoint with `tt/tools/verify_pack_map.py` (zero-centred norms stored + 1, the Gated DeltaNet
value heads stored in another order, `ssm_a` = -exp(A_log)).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import dequant  # noqa: E402
import gguf_header as gh  # noqa: E402

PLE_LAYER = 1
PLE_PARTS, PLE_PART_ROWS, PLE_DIM = 128, 2_500_012, 160
PLE_TABLE = "per_layer_token_embd.weight"
LM = "model.language_model."


def _identity(a: np.ndarray) -> np.ndarray:
    return a


# Measured against the original checkpoint (tt/tools/verify_pack_map.py, 2026-12-02, Q2_0):
# - zero-centred norms are stored as weight + 1 (relative error 0 after subtracting 1);
# - the Gated DeltaNet value heads are stored tiled by key head (pack head i = k + 16 j) where the checkpoint groups them per key head
#   (checkpoint head 3 k + j): checkpoint head c is pack head (c % 3) * 16 + c // 3 (in_proj_a rows match with cosine 0.9999997; A_log and
#   dt_bias then match exactly).
K_HEADS, V_HEADS, HEAD_DIM = 16, 48, 128
V_FROM_PACK = np.array([(c % (V_HEADS // K_HEADS)) * K_HEADS + c // (V_HEADS // K_HEADS) for c in range(V_HEADS)])


def _minus_one(a: np.ndarray) -> np.ndarray:
    return a - 1.0


def _v_heads(a: np.ndarray, axis: int = 0, start: int = 0, dim: int = HEAD_DIM) -> np.ndarray:
    """Reorder the value-head blocks (V_HEADS blocks of `dim` along `axis`, from `start`) from the pack's order to the checkpoint's."""
    a = np.moveaxis(a, axis, 0)
    blocks = a[start:start + V_HEADS * dim].reshape(V_HEADS, dim, *a.shape[1:])[V_FROM_PACK].reshape(V_HEADS * dim, *a.shape[1:])
    out = np.concatenate([a[:start], blocks, a[start + V_HEADS * dim:]], axis=0)
    return np.moveaxis(out, 0, axis)


QK_ROWS = 2 * K_HEADS * HEAD_DIM                                         # q and k ahead of v in in_proj_qkv and conv1d (4,096 rows)


@dataclass(frozen=True)
class Spec:
    """How one checkpoint tensor is made from pack tensors: `parts` (GGUF names, numpy shape = reversed `ne`) joined along `axis` (None: one part),
    then `post` (in numpy, float32), then reshaped to `shape` (None: as is)."""
    parts: tuple[str, ...]
    axis: int | None = None
    post: Callable[[np.ndarray], np.ndarray] = _identity
    shape: tuple[int, ...] | None = None
    note: str = ""


def _layer_map(L: int) -> dict[str, Spec]:
    b = f"blk.{L}."
    p = f"{LM}layers.{L}."
    m: dict[str, Spec] = {
        # routed experts: gate rows 0-639 then up rows 640-1279 (the demo splits gate_up so, `ttnn/bf4.py:849`; tt/quant/bf4_store.py)
        f"{p}mlp.experts.gate_up_proj": Spec((b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight"), axis=1),
        f"{p}mlp.experts.down_proj": Spec((b + "ffn_down_exps.weight",)),
        f"{p}mlp.gate.weight": Spec((b + "ffn_gate_inp.weight",)),
        f"{p}mlp.shared_expert.gate_proj.weight": Spec((b + "ffn_gate_shexp.weight",)),
        f"{p}mlp.shared_expert.up_proj.weight": Spec((b + "ffn_up_shexp.weight",)),
        f"{p}mlp.shared_expert.down_proj.weight": Spec((b + "ffn_down_shexp.weight",)),
        f"{p}mlp.shared_expert_gate.weight": Spec((b + "ffn_gate_inp_shexp.weight",), shape=(1, 2560)),
    }
    for hc, g in (("attn_hyper_connection", "hc_attn_"), ("mlp_hyper_connection", "hc_ffn_")):
        m[f"{p}{hc}.block_inject_weight.weight"] = Spec((b + g + "inject.weight",))
        m[f"{p}{hc}.hc_norm.weight"] = Spec((b + g + "norm.weight",), post=_minus_one)
        m[f"{p}{hc}.input_mix_weight_down.weight"] = Spec((b + g + "down.weight",))
        m[f"{p}{hc}.input_mix_weight_up.weight"] = Spec((b + g + "up.weight",))
    if L % 4 == 3:                                                      # QSA layers 3, 7, ..., 47 (full_attention_interval 4)
        a = f"{p}self_attn."
        m.update({
            a + "q_proj.weight": Spec((b + "attn_q.weight",)), a + "k_proj.weight": Spec((b + "attn_k.weight",)),
            a + "v_proj.weight": Spec((b + "attn_v.weight",)), a + "o_proj.weight": Spec((b + "attn_output.weight",)),
            a + "q_norm.weight": Spec((b + "attn_q_norm.weight",), post=_minus_one),
            a + "k_norm.weight": Spec((b + "attn_k_norm.weight",), post=_minus_one),
            a + "indexer.index_qk_proj.weight": Spec((b + "indexer.q_proj.weight", b + "indexer.k_proj.weight"), axis=0),
            a + "indexer.q_layernorm.weight": Spec((b + "indexer.q_norm.weight",), post=_minus_one),
            a + "indexer.k_layernorm.weight": Spec((b + "indexer.k_norm.weight",), post=_minus_one),
        })
    else:                                                               # Gated DeltaNet
        a = f"{p}linear_attn."
        m.update({
            a + "in_proj_qkv.weight": Spec((b + "attn_qkv.weight",), post=lambda x: _v_heads(x, 0, QK_ROWS)),
            a + "in_proj_z.weight": Spec((b + "attn_gate.weight",), post=lambda x: _v_heads(x, 0)),
            a + "out_proj.weight": Spec((b + "ssm_out.weight",), post=lambda x: _v_heads(x, 1)),
            a + "in_proj_a.weight": Spec((b + "ssm_alpha.weight",), post=lambda x: _v_heads(x, 0, 0, 1)),
            a + "in_proj_b.weight": Spec((b + "ssm_beta.weight",), post=lambda x: _v_heads(x, 0, 0, 1)),
            a + "conv1d.weight": Spec((b + "ssm_conv1d.weight",), post=lambda x: _v_heads(x, 0, QK_ROWS), shape=(10240, 1, 4)),
            a + "A_log": Spec((b + "ssm_a",), post=lambda x: _v_heads(np.log(-x), 0, 0, 1)),           # stored as -exp(A_log)
            a + "dt_bias": Spec((b + "ssm_dt.bias",), post=lambda x: _v_heads(x, 0, 0, 1)),
            a + "norm.weight": Spec((b + "ssm_norm.weight",)),
        })
    if L == PLE_LAYER:
        q = f"{p}ple."
        m.update({
            q + "key_proj.weight": Spec((b + "ple_key.weight",)), q + "value_proj.weight": Spec((b + "ple_value.weight",)),
            q + "conv1d.weight": Spec((b + "ple_conv1d.weight",), shape=(10240, 1, 4)),
            q + "norm_conv.weight": Spec((b + "ple_norm_conv.weight",), post=_minus_one),
            q + "norm_key.weight": Spec((b + "ple_norm_key.weight",), post=_minus_one),
            q + "norm_query.weight": Spec((b + "ple_norm_query.weight",), post=_minus_one),
        })
    return m


def build_map(layers: int = 48) -> dict[str, Spec]:
    m: dict[str, Spec] = {
        "lm_head.weight": Spec(("output.weight",)),
        f"{LM}embed_tokens.weight": Spec(("token_embd.weight",)),
        f"{LM}hyper_connection_mixer.hc_norm.weight": Spec(("output_hc_norm.weight",), post=_minus_one),
        f"{LM}hyper_connection_mixer.input_mix_weight_down.weight": Spec(("output_hc_down.weight",)),
        f"{LM}hyper_connection_mixer.input_mix_weight_up.weight": Spec(("output_hc_up.weight",)),
    }
    for L in range(layers):
        m.update(_layer_map(L))
    return m


MAP = build_map()
PLE_PART = re.compile(rf"^{re.escape(LM)}layers\.{PLE_LAYER}\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
EXPERTS = re.compile(rf"^{re.escape(LM)}layers\.(\d+)\.mlp\.experts\.(gate_up|down)_proj$")


@dataclass
class _Entry:
    path: str
    header: dict
    tensor: dict

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(reversed(self.tensor["ne"]))


@dataclass
class Pack:
    """The tensor tables of a pack's GGUF shards (headers only; data is read per request)."""
    files: tuple[str, ...]
    entries: dict[str, _Entry] = field(default_factory=dict)

    @classmethod
    def open(cls, files) -> "Pack":
        p = cls(tuple(str(Path(f).resolve()) for f in files))
        for f in p.files:
            h = gh.read_header(f)
            for t in h["tensors"]:
                if t["name"] in p.entries:
                    raise ValueError(f"tensor {t['name']} appears in two shards")
                p.entries[t["name"]] = _Entry(f, h, t)
        return p

    @classmethod
    def from_dir(cls, directory, tier: str = "Q2_0") -> "Pack":
        files = sorted(Path(directory).glob(f"*-{tier}-*-of-*.gguf"))
        if not files:
            raise FileNotFoundError(f"no {tier} shards in {directory}")
        return cls.open(files)

    def identity(self) -> str:
        """A short id of the pack's tensor tables (names, types, shapes, offsets of every shard): the cache roots are keyed by it."""
        h = hashlib.sha256()
        for name in sorted(self.entries):
            e = self.entries[name]
            h.update(json.dumps([name, e.tensor["type_name"], e.tensor["ne"], e.tensor["offset"], Path(e.path).name]).encode())
        return h.hexdigest()[:12]

    def array(self, name: str, start: int = 0, count: int | None = None) -> np.ndarray:
        """float32 of elements [start, start+count) of a tensor in GGUF element order (flat)."""
        e = self.entries[name]
        n = int(np.prod(e.tensor["ne"]))
        count = n - start if count is None else count
        return dequant.read_range(e.path, e.header, e.tensor, start, count)

    def full(self, name: str) -> np.ndarray:
        e = self.entries[name]
        return self.array(name).reshape(e.shape)

    def leading_slice(self, name: str, a: int, b: int) -> np.ndarray:
        """Rows [a, b) of the outermost dimension (for the experts: experts a..b-1), without reading the rest."""
        e = self.entries[name]
        inner = int(np.prod(e.shape[1:]))
        return self.array(name, a * inner, (b - a) * inner).reshape((b - a, *e.shape[1:]))


def build(pack: Pack, name: str, lead: tuple[int, int] | None = None) -> np.ndarray:
    """The checkpoint tensor `name` (float32, checkpoint convention), or only its outer rows `lead` (experts) when given."""
    spec = MAP[name]
    if lead is not None:
        parts = [pack.leading_slice(p, *lead) for p in spec.parts]
    else:
        parts = [pack.full(p) for p in spec.parts]
    x = parts[0] if spec.axis is None else np.concatenate(parts, axis=spec.axis)
    x = spec.post(x)
    if spec.shape is not None:
        x = x.reshape(spec.shape if lead is None else (lead[1] - lead[0], *spec.shape[1:]))
    return np.ascontiguousarray(x, dtype=np.float32)


def pack_experts(pack: Pack, layer: int = 0) -> int:
    """Routed experts a layer of the pack: the rows of its router (`blk.L.ffn_gate_inp.weight`, GGUF ne [2560, E]); 512 for the full
    model, 256 for the expert-pruned Coder."""
    return int(pack.entries[f"blk.{layer}.ffn_gate_inp.weight"].tensor["ne"][1])


def ple_rows(pack: Pack, part: int, rows) -> np.ndarray:
    """float32 [len(rows), 160]: rows of n-gram part `part` from the pack's IQ4_NL table (one 90-byte block row each)."""
    out = np.empty((len(rows), PLE_DIM), dtype=np.float32)
    for i, r in enumerate(rows):
        if not 0 <= r < PLE_PART_ROWS:
            raise IndexError(f"row {r} is outside [0, {PLE_PART_ROWS}) of n-gram part {part}")
        out[i] = pack.array(PLE_TABLE, (part * PLE_PART_ROWS + int(r)) * PLE_DIM, PLE_DIM)
    return out


def prewarm(pack: Pack, log=print) -> None:
    """Ask the kernel to read the n-gram table into the page cache now (one WILLNEED over the file, asynchronous): a decode token reads 16 rows of
    it, and a cold row is a disk read on the critical path between the HEAD and TAIL traces (the demo's `tools/prewarm_ple_table.py` docstring)."""
    if PLE_TABLE not in pack.entries:
        return
    e = pack.entries[PLE_TABLE]
    fd = os.open(e.path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
    finally:
        os.close(fd)
    log(f"pack: n-gram table {Path(e.path).name} ({os.path.getsize(e.path) / 1e9:.1f} GB) asked into the page cache")


def _to_torch(x: np.ndarray, dtype):
    import torch
    return torch.from_numpy(x).to(dtype)                    # a new tensor in our own memory (to(dtype) copies; float32 is copied below)


def install(checkpoint_class, ple_module, pack: Pack, dtype=None, pad_experts_to: int | None = None):
    """Serve the pack's tensors through `checkpoint_class` (`tensor`, `tensor_slice`, `tensor_rows`) and the n-gram rows through a row reader set on
    `ple_module.Qwen38CheckpointRowReader` (and the checkpoint module's). `dtype` defaults to bfloat16 (the checkpoint's); the CPU reference passes
    float32. Every other tensor still comes from the checkpoint. Returns a function that undoes it.

    `pad_experts_to` (Ref A' of an expert-pruned pack, Q-L B4; None = off): the routed-expert tensors (gate_up, down) are served with experts
    E..pad-1 as zeros, so readers that expect the checkpoint's expert count see it; expert ids 0..E-1 keep their meaning. The ROUTER is NOT padded:
    the CPU oracle computes logits = W x without a bias, so a padded row of any constant c gives c * sum(x), which is positive for some x and would
    route to a padded expert. With the pack's E rows the oracle's softmax over E, top-k and renormalisation equal the device's top-k softmax."""
    import torch
    out_dtype = torch.bfloat16 if dtype is None else dtype
    n_pack = pack_experts(pack) if pad_experts_to is not None else None
    if pad_experts_to is not None and not n_pack <= pad_experts_to:
        raise ValueError(f"pad_experts_to={pad_experts_to} is below the pack's {n_pack} experts")

    def padded_experts(name, lead=None):
        """The expert tensor `name` (all experts, or experts lead[0]..lead[1]-1) with experts >= the pack's E as zeros."""
        a, b = (0, pad_experts_to) if lead is None else lead
        real_b = min(b, n_pack)
        shape_tail = None
        parts = []
        if a < real_b:
            parts.append(build(pack, name, (a, real_b)))
            shape_tail = parts[0].shape[1:]
        if shape_tail is None:                                                       # only padded experts: take the shape from one real expert
            shape_tail = build(pack, name, (0, 1)).shape[1:]
        if b > max(a, n_pack):
            parts.append(np.zeros((b - max(a, n_pack), *shape_tail), dtype=np.float32))
        return np.ascontiguousarray(np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0])
    orig = {k: getattr(checkpoint_class, k) for k in ("tensor", "tensor_slice", "tensor_rows")}
    mod_ckpt = __import__(checkpoint_class.__module__, fromlist=["Qwen38CheckpointRowReader"])
    orig_reader = getattr(mod_ckpt, "Qwen38CheckpointRowReader")
    orig_ple_reader = getattr(ple_module, "Qwen38CheckpointRowReader", None) if ple_module is not None else None

    def as_torch(x):
        t = _to_torch(x, out_dtype)
        return t.clone() if t.data_ptr() == x.ctypes.data else t

    def tensor(self, name):
        if name in MAP:
            if n_pack is not None and EXPERTS.match(name):
                return as_torch(padded_experts(name))
            return as_torch(build(pack, name))
        return orig["tensor"](self, name)

    def tensor_slice(self, name, selection):
        if name not in MAP:
            return orig["tensor_slice"](self, name, selection)
        if EXPERTS.match(name) and isinstance(selection, tuple) and len(selection) == 3 and isinstance(selection[0], slice) \
                and selection[1] == slice(None) and selection[2] == slice(None) and selection[0].step in (None, 1):
            a, b, _ = selection[0].indices(512 if n_pack is None else pad_experts_to)
            if n_pack is not None:
                return as_torch(padded_experts(name, (a, b)))
            return as_torch(build(pack, name, (a, b)))
        if n_pack is not None and EXPERTS.match(name):
            return as_torch(np.ascontiguousarray(padded_experts(name)[selection]))
        return as_torch(np.ascontiguousarray(build(pack, name)[selection]))

    def tensor_rows(self, name, indices):
        m = PLE_PART.match(name)
        if m is None and name not in MAP:
            return orig["tensor_rows"](self, name, indices)
        flat = indices.reshape(-1).tolist()
        if m is not None:
            rows = ple_rows(pack, int(m.group(1)), flat)
            return as_torch(rows).reshape(*indices.shape, PLE_DIM)
        full = build(pack, name)
        return as_torch(full[np.asarray(flat, dtype=np.int64)]).reshape(*indices.shape, *full.shape[1:])

    class _PackRows:
        """`Qwen38CheckpointRowReader` for an n-gram part, read from the pack: the methods and attributes `ttnn/ple.py:756-800` uses, same results
        (raw BF16 row bytes). All parts share one file, so `shard` is that file: the demo proves its identity once per batch."""

        def __init__(self, name, part):
            self.name, self.part = name, part
            self.rows, self.row_shape, self.row_bytes = PLE_PART_ROWS, (PLE_DIM,), PLE_DIM * 2
            e = pack.entries[PLE_TABLE]
            self._path, self._base = e.path, e.header["data_offset"] + e.tensor["offset"]
            self.shard = Path(e.path).name
            _n, self._blck, self._tsize = gh.TYPES[e.tensor["type"]]
            self._raw_row = PLE_DIM // self._blck * self._tsize            # 90 B for IQ4_NL
            self._fd = os.open(self._path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
            self._identity = os.fstat(self._fd)[1:3] + (os.fstat(self._fd).st_size,)
            self._type = e.tensor["type_name"]

        def _offset(self, r):
            if not 0 <= r < self.rows:
                raise IndexError(f"row index {r} is outside [0, {self.rows}) for {self.name}")
            return self._base + (self.part * PLE_PART_ROWS + r) * self._raw_row

        def prove_identity(self, when):
            st = os.fstat(self._fd)
            if st[1:3] + (st.st_size,) != self._identity:
                raise RuntimeError(f"pack file identity drifted {when} sparse row read of {self.name}")

        def advise(self, row_indices):
            self.prove_identity("before advising")
            self.advise_proven(row_indices)

        def advise_proven(self, row_indices):
            for r in set(row_indices):
                os.posix_fadvise(self._fd, self._offset(r), self._raw_row, os.POSIX_FADV_WILLNEED)

        def read_rows(self, row_indices):
            self.prove_identity("before")
            out = self.read_rows_proven(row_indices)
            self.prove_identity("after")
            return out

        def read_rows_proven(self, row_indices):
            """The BF16 bytes of `row_indices` in request order: one pread per distinct row, then ONE dequantize call over all of them (a row is
            whole blocks, so the joined rows are a valid block stream) and one rounding pass. Same bytes as a row at a time; a 2048-row prefill
            slab reads ~20K distinct rows, where a call per row cost ~2.6 us of Python and ctypes overhead each."""
            distinct = list(dict.fromkeys(row_indices))
            if not distinct:
                return []
            fd, raw_row, offset = self._fd, self._raw_row, self._offset
            raws = []
            for r in distinct:
                raw = os.pread(fd, raw_row, offset(r))
                if len(raw) != raw_row:
                    raise ValueError(f"truncated pack row {r} of {self.name}")
                raws.append(raw)
            bits = dequant.dequantize(self._type, b"".join(raws), PLE_DIM * len(distinct)).view(np.uint32)
            payload = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2").tobytes()   # round to nearest even bf16
            n = self.row_bytes
            if len(distinct) == len(row_indices):                           # the demo's batches: distinct rows, in this order
                return [payload[i * n:(i + 1) * n] for i in range(len(distinct))]
            got = {r: payload[i * n:(i + 1) * n] for i, r in enumerate(distinct)}
            return [got[r] for r in row_indices]

        def read(self, indices):
            import torch
            flat = indices.reshape(-1).tolist()
            payload = bytearray().join(self.read_rows(flat))
            return torch.frombuffer(payload, dtype=torch.bfloat16).reshape(*indices.shape, PLE_DIM)

        def close(self):
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None

    def PackRowReader(checkpoint, name):                                    # noqa: N802  (stands in for the class name)
        m = PLE_PART.match(name)
        return _PackRows(name, int(m.group(1))) if m is not None else orig_reader(checkpoint, name)

    checkpoint_class.tensor, checkpoint_class.tensor_slice, checkpoint_class.tensor_rows = tensor, tensor_slice, tensor_rows
    mod_ckpt.Qwen38CheckpointRowReader = PackRowReader
    if ple_module is not None:
        ple_module.Qwen38CheckpointRowReader = PackRowReader

    def undo():
        for k, v in orig.items():
            setattr(checkpoint_class, k, v)
        mod_ckpt.Qwen38CheckpointRowReader = orig_reader
        if ple_module is not None and orig_ple_reader is not None:
            ple_module.Qwen38CheckpointRowReader = orig_ple_reader
    return undo
