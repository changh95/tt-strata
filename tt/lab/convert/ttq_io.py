"""tt-lab's .ttq file from Python (Q-L A1): its header and directory, and the record set tt-lab's own converter writes for a tensor list.

Layouts are `TtqHeader` and `TtqRecord` (`tt/lab/extra_code/qwen38_flash_next_regen/src/requant.h:42-62`), little-endian, natural alignment.
The routing rules are `convert_qwen38_safetensors_shard`'s (`requant.cpp:147-166, 546-663`), so `plan_record` gives, from a safetensors
header alone, the record `convert-shard` writes: the format, rank, shape and payload size.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

MAGIC = b"TTLBQNT1"
HEADER = struct.Struct("<8sIIIIQQIIII")              # 56 bytes
RECORD = struct.Struct("<128sII4QQQ")                # 184 bytes
NAME_BYTES = 128
FORMAT_BF16, FORMAT_BFP4_STRIP, FORMAT_F32, FORMAT_BFP8_QSTRIP, FORMAT_I64 = 1, 3, 7, 8, 9
LINEAR = {"BF16": FORMAT_BF16, "F32": FORMAT_F32, "I64": FORMAT_I64}
ITEM = {"BF16": 2, "F32": 4, "I64": 8}
PLE_PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
MODEL_FILE = "model-bfp4e-bfp8d-mtp.ttq"
MODEL_DIR_FILE = MODEL_FILE + ".dir"
VISION_FILE, VISION_DIR_FILE = "vision-bfp8.ttq", "vision-bfp8.ttq.dir"
QWEN38 = {"model": 43, "layers": 48, "experts": 512, "dim": 2560, "vocab": 248320, "top_k": 10}
VALID_EXPERTS = range(64, 513, 64)                   # Q-L B1b: a layer's routed-expert count E (the firmware's runtime E)
VALID_TOP_K = range(1, 11)


@dataclass(frozen=True)
class Record:
    name: str
    format: int
    rank: int
    shape: tuple[int, ...]
    offset: int
    size: int


def read(path) -> tuple[dict, list[Record]]:
    """(header fields, records in directory order) of a finalized .ttq."""
    with open(path, "rb") as f:
        raw = f.read(HEADER.size)
        magic, version, model, count, _res, dir_off, data_off, layers, experts, dim, vocab = HEADER.unpack(raw)
        if magic != MAGIC or version != 1:
            raise ValueError(f"{path}: not a version-1 TTQ file")
        f.seek(dir_off)
        body = f.read(count * RECORD.size)
    if len(body) != count * RECORD.size:
        raise ValueError(f"{path}: short directory")
    recs = []
    for i in range(count):
        name, fmt, rank, s0, s1, s2, s3, off, size = RECORD.unpack_from(body, i * RECORD.size)
        recs.append(Record(name.rstrip(b"\0").decode(), fmt, rank, (s0, s1, s2, s3)[:rank], off, size))
    head = {"model": model, "tensor_count": count, "directory_offset": dir_off, "data_offset": data_off, "layers": layers,
            "experts": experts, "dim": dim, "vocab": vocab, "reserved": _res,
            "top_k": (_res & 0xFF) or QWEN38["top_k"]}  # Q-L B1b: reserved bits [7:0] = routed top-k (0 = 10)
    return head, recs


def read_dir(path) -> list[Record]:
    """The records of a `.ttq.dir` record list that `convert-shard` appends to before `finalize-ttq` (the last record of a name wins, as
    the finalizer keeps it), for checks on a partial conversion."""
    raw = open(path, "rb").read()
    if len(raw) % RECORD.size:
        raise ValueError(f"{path}: not whole records")
    out: dict[str, Record] = {}
    for i in range(len(raw) // RECORD.size):
        name, fmt, rank, s0, s1, s2, s3, off, size = RECORD.unpack_from(raw, i * RECORD.size)
        r = Record(name.rstrip(b"\0").decode(), fmt, rank, (s0, s1, s2, s3)[:rank], off, size)
        out[r.name] = r
    return list(out.values())


def decode_bfp4_strips(raw: bytes, rows: int, cols: int):
    """Format 3 payload of one [rows, cols] matrix -> float32 [rows, cols]: strips of 16 rows, each in chunks of <= 2048 columns that hold
    an exponent byte per (16-column group, row) and then 8 nibble bytes per (group, row) (`pack_bfp4_strip`, requant.cpp:383-393); a value
    is sign x magnitude (3 bits) x 2^(exponent - 129) (`pack_bfp_value` with 3 magnitude bits)."""
    import numpy as np
    buf = np.frombuffer(raw, dtype=np.uint8)
    if buf.size != (rows // 16) * cols * 9:
        raise ValueError(f"bfp4 payload of {buf.size} bytes for [{rows}, {cols}]")
    out = np.empty((rows, cols), dtype=np.float32)
    for s in range(rows // 16):
        strip = buf[s * cols * 9:(s + 1) * cols * 9]
        for first in range(0, cols, 2048):
            count = min(2048, cols - first)
            chunk = strip[first * 9: first * 9 + count * 9]
            e = chunk[:count].reshape(count // 16, 16).astype(np.int32)                   # [group, row]
            data = chunk[count:].reshape(count // 16, 16, 8)                              # [group, row, byte]
            nib = np.stack((data & 0x0F, data >> 4), axis=-1).reshape(count // 16, 16, 16)  # [group, row, value]
            mag = (nib & 7).astype(np.float32)
            val = np.where(nib & 8, -mag, mag) * np.exp2((e - 129).astype(np.float32))[..., None]
            out[s * 16:(s + 1) * 16, first:first + count] = val.transpose(1, 0, 2).reshape(16, count)
    return out


def decode_bfp8_qstrips(raw: bytes, rows: int, cols: int):
    """Format 8 payload [rows, cols] -> float32: strips of 16 rows, chunks of <= 2048 columns with an exponent byte per (16-column tile, row)
    and 16 data bytes per (tile, row) (`pack_bfp8_qstrip`, requant.cpp:395-406); a value is sign x magnitude (7 bits) x 2^(exponent - 133)."""
    import numpy as np
    buf = np.frombuffer(raw, dtype=np.uint8)
    if buf.size != (rows // 16) * cols * 17:
        raise ValueError(f"bfp8 payload of {buf.size} bytes for [{rows}, {cols}]")
    out = np.empty((rows, cols), dtype=np.float32)
    for s in range(rows // 16):
        strip = buf[s * cols * 17:(s + 1) * cols * 17]
        for first in range(0, cols, 2048):
            count = min(2048, cols - first)
            chunk = strip[first * 17: first * 17 + count * 17]
            e = chunk[:count].reshape(count // 16, 16).astype(np.int32)                   # [tile, row]
            data = chunk[count:].reshape(count // 16, 16, 16)                             # [tile, row, value]
            mag = (data & 0x7F).astype(np.float32)
            val = np.where(data & 0x80, -mag, mag) * np.exp2((e - 133).astype(np.float32))[..., None]
            out[s * 16:(s + 1) * 16, first:first + count] = val.transpose(1, 0, 2).reshape(16, count)
    return out


def is_expert(name: str) -> bool:
    return name.endswith(".mlp.experts.gate_up_proj") or name.endswith(".mlp.experts.down_proj")


def is_dense_bfp8(name: str, shape) -> bool:
    if name == "model.visual.patch_embed.proj.weight":
        return True
    if len(shape) != 2:
        return False
    if name in ("model.language_model.embed_tokens.weight", "model.visual.pos_embed.weight"):
        return False
    if name.endswith((".mlp.gate.weight", ".mlp.shared_expert_gate.weight", ".block_inject_weight.weight")):
        return False
    return shape[0] % 16 == 0 and shape[1] % 16 == 0


def destination(name: str) -> str:
    """Where `convert-shard` sends a tensor: "ple", "vision" or "model"."""
    if name.startswith(PLE_PREFIX) and name.endswith(".weight"):
        return "ple"
    return "vision" if name.startswith("model.visual.") else "model"


def plan_record(name: str, dtype: str, shape) -> tuple[int, int, tuple[int, ...], int]:
    """(format, rank, shape, payload bytes) that `convert-shard` writes for a model tensor, or ValueError where it would refuse it."""
    shape = tuple(int(s) for s in shape)
    if is_expert(name):
        if dtype != "BF16" or len(shape) != 3 or shape[1] % 16 or shape[2] % 64:
            raise ValueError(f"convert-shard refuses expert tensor {name} {dtype} {shape}")
        e, r, k = shape
        return FORMAT_BFP4_STRIP, 3, shape, e * (r // 16) * k * 9
    if is_dense_bfp8(name, shape):
        if dtype != "BF16":
            raise ValueError(f"convert-shard wants BF16 for dense {name}, got {dtype}")
        r, k = shape[0], 1
        for d in shape[1:]:
            k *= d
        return FORMAT_BFP8_QSTRIP, 2, (r, k), (r // 16) * k * 17
    if dtype not in LINEAR:
        raise ValueError(f"convert-shard has no format for {dtype} ({name})")
    n = 1
    for d in shape:
        n *= d
    return LINEAR[dtype], min(len(shape), 4), shape[:4], n * ITEM[dtype]


BACKBONE_EXPERTS = "model.language_model.layers."


def plan_experts(plan: dict) -> int:
    """The backbone's routed-expert count E a plan implies (Q-L B1b): the outer dimension of its first backbone expert tensor, else
    QWEN38's 512 (the finalizer's own rule, requant.cpp qwen38_expert_count)."""
    for name in sorted(plan):
        if name.startswith(BACKBONE_EXPERTS) and is_expert(name):
            return int(plan[name][2][0])
    return QWEN38["experts"]


def check_records(head: dict, records: list[Record], plan: dict[str, tuple[int, int, tuple[int, ...], int]], file_size: int,
                  expected_top_k: int | None = None) -> list[str]:
    """Problems with a finalized model .ttq against `plan` {name: (format, rank, shape, size)}: missing or extra names, a different
    format, rank, shape or size, an offset that is not 64-aligned or runs past the file, overlapping payloads, a header that is not
    Qwen3.8's (its expert count is the plan's backbone E, `plan_experts`; its top-k is `expected_top_k` when given). Empty when it
    matches."""
    out = []
    expected_experts = plan_experts(plan)
    if expected_experts not in VALID_EXPERTS:
        out.append(f"plan expert count {expected_experts} is not a multiple of 64 in 64..512")
    for k, v in (("model", QWEN38["model"]), ("layers", QWEN38["layers"]), ("experts", expected_experts), ("dim", QWEN38["dim"]),
                 ("vocab", QWEN38["vocab"])):
        if head.get(k) != v:
            out.append(f"header {k} = {head.get(k)}, expected {v}")
    if expected_top_k is not None:
        if expected_top_k not in VALID_TOP_K:
            out.append(f"expected top-k {expected_top_k} is not in 1..10")
        elif head.get("top_k") != expected_top_k:
            out.append(f"header top_k = {head.get('top_k')}, expected {expected_top_k}")
    got = {r.name: r for r in records}
    if len(got) != len(records):
        out.append("duplicate names in the directory")
    for name in sorted(set(plan) - set(got)):
        out.append(f"missing {name}")
    for name in sorted(set(got) - set(plan)):
        out.append(f"extra {name}")
    spans = []
    for name in sorted(set(plan) & set(got)):
        r, (fmt, rank, shape, size) = got[name], plan[name]
        if (r.format, r.rank, tuple(r.shape), r.size) != (fmt, rank, tuple(shape), size):
            out.append(f"{name}: got format {r.format} rank {r.rank} shape {r.shape} size {r.size}, "
                       f"expected {fmt} {rank} {shape} {size}")
        if r.offset % 64 or r.offset < head["data_offset"] or r.offset + r.size > file_size:
            out.append(f"{name}: payload [{r.offset}, {r.offset + r.size}) misplaced in a {file_size}-byte file")
        spans.append((r.offset, r.offset + r.size, name))
    spans.sort()
    for (a0, a1, an), (b0, _b1, bn) in zip(spans, spans[1:]):
        if b0 < a1:
            out.append(f"payloads of {an} and {bn} overlap")
    return out
