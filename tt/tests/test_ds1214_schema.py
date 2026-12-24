"""Backward-compatible DeepSeek-V4.1-Flash-1214 mainline `llama.cpp --ple` GGUF schema tests (device-free).

Tests:
1. Pure-Python `gguf_header` inspection of real 1214 shard-1 (runs even without torch, e.g. `.venv-tt`).
2. Real shard-1 metadata (`DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf`, skipped if absent):
   every `DsConfig` field, exact Engram KV hash table shapes & normalized 0-based per-layer offsets, and parity with 1017.
3. `expert_gating_func` / `expert_scoring_func` & `--ple` metadata error cases.
4. Synthetic tiny 1214 `--ple` GGUF pack (0-tensor shard 1, `engram_kv.weight`, pre-folded `engram_gate.weight`,
   2-D & 3-D `attn_output_a.weight`, KV-metadata hash tables with global `ple.head_offsets`, separate combined Engram
   shard with `split.count=6` holding `per_layer_token_embd.weight`, plus ignored `dspark` & `mmproj` GGUFs):
   `GgufPack`, `DsConfig.from_gguf`, `PackWeights`, `DsModel` forward, `ds_ref.py check`, AND full
   `convert_ds41.py convert` + `check` round-trip (byte-for-byte identical TTQ vs 1017!).
"""
from __future__ import annotations

import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(TT / "ref"))
sys.path.insert(0, str(TT / "tools"))
sys.path.insert(0, str(TT / "lab" / "convert"))

import ds41_plan  # noqa: E402
import gguf_header as gh  # noqa: E402
import paths  # noqa: E402
import ttq_io  # noqa: E402

REAL_1214_DIR = paths.DATA / "packs" / "ista-dsv41-flash-1214-gsq-rco"
REAL_1214_SHARD1 = REAL_1214_DIR / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf"
REAL_1017_DIR = paths.DATA / "packs" / "ista-dsv41-flash-1017-gsq-rco"
REAL_1214_CONFIG = paths.DATA / "downloads" / "ds1214-peek" / "config.json"


def _require_torch():
    torch = pytest.importorskip("torch")
    import ds_ref
    import test_ds_ref as T
    return torch, ds_ref, T


def _assert_cfg_matches_f32(got, want) -> None:
    """Compare two DsConfig instances, allowing float32 GGUF round-trip on float fields."""
    f32_scalar = {"route_scale", "rope_theta", "compress_rope_theta", "rope_factor", "beta_fast", "beta_slow", "eps", "hc_eps"}
    f32_tuple = {"swiglu_exp", "swiglu_shexp"}
    for f in want.__dataclass_fields__:
        gv, wv = getattr(got, f), getattr(want, f)
        if f in f32_scalar:
            assert np.float32(gv) == np.float32(wv), (f, gv, wv)
        elif f in f32_tuple:
            assert np.array_equal(np.asarray(gv, dtype=np.float32), np.asarray(wv, dtype=np.float32)), (f, gv, wv)
        else:
            assert gv == wv, (f, gv, wv)


def write_gguf_v3(path: Path, kv: dict, tensors: list) -> None:
    """Minimal GGUF v3 writer supporting uint32/uint64/int32 arrays used by mainline `llama.cpp --ple`."""
    def s(x: str) -> bytes:
        b = x.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def val(kind: str, v) -> bytes:
        if kind == "u16":
            return struct.pack("<IH", 2, v)
        if kind == "u32":
            return struct.pack("<II", 4, v)
        if kind == "i32":
            return struct.pack("<Ii", 5, v)
        if kind == "f32":
            return struct.pack("<If", 6, v)
        if kind == "bool":
            return struct.pack("<I?", 7, v)
        if kind == "str":
            return struct.pack("<I", 8) + s(v)
        if kind == "au32":
            return struct.pack("<IIQ", 9, 4, len(v)) + struct.pack(f"<{len(v)}I", *v)
        if kind == "ai32":
            return struct.pack("<IIQ", 9, 5, len(v)) + struct.pack(f"<{len(v)}i", *v)
        if kind == "af32":
            return struct.pack("<IIQ", 9, 6, len(v)) + struct.pack(f"<{len(v)}f", *v)
        if kind == "au64":
            return struct.pack("<IIQ", 9, 10, len(v)) + struct.pack(f"<{len(v)}Q", *v)
        if kind == "astr":
            return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(s(x) for x in v)
        raise ValueError(kind)

    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for k, (kind, v) in kv.items():
        out += s(k) + val(kind, v)
    data, off = bytearray(), 0
    for name, arr, gt, *logical in tensors:
        ne = list(reversed(logical[0] if logical else arr.shape))
        out += s(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne) + struct.pack("<IQ", gt, off)
        b = arr.tobytes()
        b += b"\0" * (-len(b) % 32)
        data += b
        off += len(b)
    out += b"\0" * (-len(out) % 32)
    path.write_bytes(bytes(out + data))


def make_1214_kv(cfg, w: dict, split_count: int = 3) -> dict:
    """Build mainline `llama.cpp --ple` shard-1 GGUF KV metadata matching 1214's exact keys and types."""
    A = "deepseek41."
    L = len(cfg.engram_layers)
    # Global offsets across all Engram layers (layer 0 starts at 0, layer 1 starts at sum(layer 0 primes))
    global_offs = []
    base = 0
    for i in range(L):
        global_offs.extend(int(base + x) for x in w["offsets"][i].tolist())
        base += int(cfg.engram_rows[i])
    return {
        "general.architecture": ("str", "deepseek41"),
        A + "block_count": ("u32", cfg.n_layers),
        A + "embedding_length": ("u32", cfg.dim),
        A + "attention.head_count": ("u32", cfg.n_heads),
        A + "attention.key_length": ("u32", cfg.head_dim),
        A + "rope.dimension_count": ("u32", cfg.rope_dim),
        A + "attention.q_lora_rank": ("u32", cfg.q_lora),
        A + "attention.output_lora_rank": ("u32", cfg.o_lora),
        A + "attention.output_group_count": ("u32", cfg.o_groups),
        A + "expert_count": ("u32", cfg.n_experts),
        A + "expert_used_count": ("u32", cfg.topk),
        A + "expert_feed_forward_length": ("u32", cfg.moe_inter),
        A + "expert_weights_scale": ("f32", cfg.route_scale),
        A + "expert_weights_norm": ("bool", True),
        A + "expert_gating_func": ("u32", 4),
        A + "attention.sliding_window": ("u32", cfg.window),
        A + "attention.compress_ratios": ("ai32", list(cfg.compress_ratios)),
        A + "attention.kv_source_layers": ("au32", list(cfg.kv_sources)),
        A + "attention.indexer.source_layers": ("au32", list(cfg.index_sources)),
        A + "attention.indexer.head_count": ("u32", cfg.index_heads),
        A + "attention.indexer.key_length": ("u32", cfg.index_dim),
        A + "attention.indexer.top_k": ("u32", cfg.index_topk),
        A + "attention.indexer.candidate_source_layer": ("u32", cfg.cand_source),
        A + "attention.indexer.candidate_top_k_blocks": ("u32", cfg.cand_blocks),
        A + "attention.indexer.candidate_block_size": ("u32", cfg.cand_block),
        A + "rope.freq_base": ("f32", cfg.rope_theta),
        A + "attention.compress_rope_freq_base": ("f32", cfg.compress_rope_theta),
        A + "rope.scaling.original_context_length": ("u32", cfg.orig_ctx),
        A + "rope.scaling.factor": ("f32", cfg.rope_factor),
        A + "rope.scaling.yarn_beta_fast": ("f32", cfg.beta_fast),
        A + "rope.scaling.yarn_beta_slow": ("f32", cfg.beta_slow),
        A + "attention.layer_norm_rms_epsilon": ("f32", cfg.eps),
        A + "hyper_connection.count": ("u32", cfg.hc),
        A + "hyper_connection.sinkhorn_iterations": ("u32", cfg.hc_iters),
        A + "hyper_connection.epsilon": ("f32", cfg.hc_eps),
        A + "swiglu_clamp_exp": ("af32", list(cfg.swiglu_exp)),
        A + "swiglu_clamp_shexp": ("af32", list(cfg.swiglu_shexp)),
        A + "ple.layers": ("au32", list(cfg.engram_layers)),
        A + "ple.ngram_size": ("u32", cfg.engram_ngram),
        A + "ple.heads_per_ngram": ("u32", cfg.engram_heads),
        A + "embedding_length_per_layer_input": ("u32", cfg.engram_dim),
        A + "engram.pad_token_id": ("u32", cfg.engram_pad_id),
        A + "engram.token_map": ("ai32", [int(x) for x in w["token_map"].tolist()]),
        A + "ple.layer_multipliers": ("au64", [int(x) for x in w["mult"].reshape(-1).tolist()]),
        A + "ple.head_vocab_sizes": ("au64", [int(x) for x in w["primes"].reshape(-1).tolist()]),
        A + "ple.head_offsets": ("au64", global_offs),
        "tokenizer.ggml.tokens": ("astr", [f"t{i}" for i in range(cfg.vocab)]),
        "tokenizer.ggml.bos_token_id": ("u32", cfg.bos),
        "tokenizer.ggml.eos_token_id": ("u32", cfg.eos),
        "split.no": ("u16", 0),
        "split.count": ("u16", split_count),
    }


def write_synthetic_1214_pack(
    ds_ref,
    T,
    cfg,
    w: dict,
    d: Path,
    types: dict | None = None,
    wo_a_2d_layers: set[int] | None = None,
    engram_name: str = "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
    engram_split_count: int = 6,
    add_extras: bool = True,
) -> None:
    """Write a complete synthetic tiny 1214 `--ple` GGUF pack with 0-tensor shard 1, split shards 2..3,
    separate combined Engram shard (`per_layer_token_embd.weight`, `split.count=engram_split_count`),
    and optional unrelated `dspark` / `mmproj` GGUFs."""
    f32 = lambda t: t.numpy().astype("<f4")  # noqa: E731
    ts = [
        ("token_embd.weight", f32(w["embed"]), 0),
        ("output.weight", f32(w["head"]), 0),
        ("output_norm.weight", f32(w["out_norm"]), 0),
    ]
    wo_a_2d = wo_a_2d_layers or set()
    for li in range(cfg.n_layers):
        for k, t in w["layers"][li].items():
            if k in ("eg_q", "eg_k", "eg_qk"):
                continue
            if k == "eg_wkv":
                ts.append((f"blk.{li}.engram_kv.weight", f32(t), 0))
            elif k == "wo_a" and li in wo_a_2d:
                arr = f32(t).reshape(cfg.o_groups * cfg.o_lora, -1)
                ts.append((f"blk.{li}.attn_output_a.weight", arr, 0))
            elif k in ds_ref.LAYER_TENSORS:
                ts.append((f"blk.{li}.{ds_ref.LAYER_TENSORS[k]}", f32(t), 0))
        if li in cfg.engram_layers:
            # Pre-folded gate [hc, dim] -> GGUF ne=[dim, hc]
            ts.append((f"blk.{li}.engram_gate.weight", f32(w["layers"][li]["eg_qk"]), 0))
        if li == 0 and add_extras:
            # Vision routing bias present in 1214 packs (text path ignores it)
            ts.append(("blk.0.exp_probs_b_vl.bias", np.zeros(cfg.n_experts, dtype="<f4"), 0))
        for r, base in ds_ref.EXPERT_TENSORS.items():
            ts.append((f"blk.{li}.{base}", f32(w["experts"][li][r]), 0))
    for i, (name, arr, gt) in enumerate(ts):
        if name in (types or {}):
            gt = types[name]
            ts[i] = (name, T.q8_0_bytes(arr), 8, arr.shape) if gt == 8 else (name, T.bf16_bits(arr), 30)

    cut = next(i for i, t in enumerate(ts) if t[0].startswith("blk.4."))
    kv1 = make_1214_kv(cfg, w, split_count=3) | {"split.tensors.count": ("i32", len(ts))}
    # Shard 1: metadata only (0 tensors), matching real 1214 shard 1
    write_gguf_v3(d / "ds1214-00001-of-00003.gguf", kv1, [])
    write_gguf_v3(d / "ds1214-00002-of-00003.gguf",
                  {"split.no": ("u16", 1), "split.count": ("u16", 3), "split.tensors.count": ("i32", len(ts))}, ts[:cut])
    write_gguf_v3(d / "ds1214-00003-of-00003.gguf",
                  {"split.no": ("u16", 2), "split.count": ("u16", 3), "split.tensors.count": ("i32", len(ts))}, ts[cut:])

    # Combined Engram shard: NO general.architecture, different split.count (e.g. 6), single per_layer_token_embd.weight
    combined = np.concatenate([f32(tbl) for tbl in w["tables"]], axis=0)
    write_gguf_v3(
        d / engram_name,
        {"split.no": ("u16", engram_split_count - 1), "split.count": ("u16", engram_split_count), "split.tensors.count": ("i32", 1)},
        [("per_layer_token_embd.weight", combined, 0)],
    )

    if add_extras:
        # Unrelated dspark and mmproj GGUFs that must be ignored cleanly
        write_gguf_v3(
            d / "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf",
            {"general.architecture": ("str", "dflash"), "split.no": ("u16", 0), "split.count": ("u16", 2)},
            [("fc.weight", np.zeros((4, 4), dtype="<f4"), 0)],
        )
        write_gguf_v3(
            d / "mmproj-BF16.gguf",
            {"general.architecture": ("str", "clip"), "clip.projector_type": ("str", "deepseek41v")},
            [("v.post_ln.weight", np.ones(4, dtype="<f4"), 0)],
        )


# ------------------------------------------------------------------------------------------------ 1. Pure-Python header check
def test_real_1214_shard1_gguf_header_device_free():
    """Verify the real 1214 shard-1 GGUF header keys & array lengths using stdlib-only gguf_header (no torch required)."""
    if not REAL_1214_SHARD1.is_file():
        pytest.skip(f"real 1214 shard-1 not on disk: {REAL_1214_SHARD1}")

    h = gh.read_header(str(REAL_1214_SHARD1))
    kv = h["kv"]
    assert h["version"] == 3 and len(h["tensors"]) == 0
    assert kv["general.architecture"] == "deepseek41"
    assert kv["split.no"] == 0 and kv["split.count"] == 5
    assert "deepseek41.expert_scoring_func" not in kv
    assert kv["deepseek41.expert_gating_func"] == 4
    assert kv["deepseek41.attention.kv_source_layers"] == {"array_of": 4, "length": 4}
    assert kv["deepseek41.attention.indexer.source_layers"] == {"array_of": 4, "length": 8}
    assert kv["deepseek41.attention.indexer.candidate_source_layer"] == 20
    assert kv["deepseek41.attention.indexer.candidate_top_k_blocks"] == 2048
    assert kv["deepseek41.attention.indexer.candidate_block_size"] == 8
    assert kv["deepseek41.ple.layers"] == {"array_of": 4, "length": 2}
    assert kv["deepseek41.ple.ngram_size"] == 4
    assert kv["deepseek41.ple.heads_per_ngram"] == 8
    assert kv["deepseek41.embedding_length_per_layer_input"] == 256
    assert kv["deepseek41.engram.pad_token_id"] == 2
    assert kv["deepseek41.engram.token_map"] == {"array_of": 5, "length": 129280}
    assert kv["deepseek41.ple.layer_multipliers"] == {"array_of": 10, "length": 8}
    assert kv["deepseek41.ple.head_vocab_sizes"] == {"array_of": 10, "length": 48}
    assert kv["deepseek41.ple.head_offsets"] == {"array_of": 10, "length": 48}


# ------------------------------------------------------------------------------------------------ 2. Real 1214 shard-1 (ds_ref)
def test_real_1214_shard1_metadata_and_engram_tables():
    _torch, ds_ref, _T = _require_torch()
    if not REAL_1214_SHARD1.is_file():
        pytest.skip(f"real 1214 shard-1 not on disk: {REAL_1214_SHARD1}")

    pack = ds_ref.GgufPack(REAL_1214_DIR)
    assert pack.split_count == 5
    assert pack.shards[1] == REAL_1214_SHARD1.name
    assert pack.vocab == 129280
    assert "deepseek41.expert_scoring_func" not in pack.kv
    assert pack.kv["deepseek41.expert_gating_func"] == 4

    cfg = ds_ref.DsConfig.from_gguf(pack.kv, pack.vocab)
    assert cfg.vocab == 129280
    assert cfg.dim == 5120
    assert cfg.n_layers == 40
    assert cfg.n_heads == 64
    assert cfg.head_dim == 512
    assert cfg.rope_dim == 64
    assert cfg.q_lora == 1280
    assert cfg.o_lora == 1024
    assert cfg.o_groups == 8
    assert cfg.n_experts == 384
    assert cfg.topk == 6
    assert cfg.moe_inter == 2304
    assert cfg.route_scale == 1.5
    assert cfg.norm_topk is True
    assert cfg.window == 128
    assert cfg.compress_ratios == (0, 0) + (2,) * 18 + (1,) * 20 + (0, 0, 0)
    assert cfg.kv_sources == (2, 8, 14, 20)
    assert cfg.index_sources == (2, 8, 14, 20, 24, 28, 32, 36)
    assert cfg.index_heads == 32
    assert cfg.index_dim == 128
    assert cfg.index_topk == 512
    assert cfg.cand_source == 20
    assert cfg.cand_blocks == 2048
    assert cfg.cand_block == 8
    assert cfg.rope_theta == 10000.0
    assert cfg.compress_rope_theta == 160000.0
    assert cfg.orig_ctx == 65536
    assert cfg.rope_factor == 16.0
    assert cfg.beta_fast == 32.0
    assert cfg.beta_slow == 1.0
    assert np.float32(cfg.eps) == np.float32(1e-20)
    assert cfg.hc == 4
    assert cfg.hc_iters == 20
    assert np.float32(cfg.hc_eps) == np.float32(1e-6)
    assert cfg.swiglu_exp == (10.0,) * 40
    assert cfg.swiglu_shexp == (10.0,) * 40
    assert cfg.engram_layers == (1, 14)
    assert cfg.engram_rows == (384006168, 384016682)
    assert cfg.engram_ngram == 4
    assert cfg.engram_heads == 8
    assert cfg.engram_dim == 256
    assert cfg.engram_pad_id == 2
    assert (cfg.bos, cfg.eos) == (0, 1)

    # Engram KV hash tables and normalized per-layer 0-based offsets
    assert pack.has_engram_tables()
    raw_offs = pack.kv["deepseek41.ple.head_offsets"]
    assert len(raw_offs) == 48 and raw_offs[0] == 0 and raw_offs[24] == 384006168
    assert pack.engram_layer_offset(cfg, 0) == 0
    assert pack.engram_layer_offset(cfg, 1) == 384006168

    tabs = pack.engram_tables(cfg)
    tm = tabs["engram_token_map.weight"]
    mult = tabs["engram_multipliers.weight"]
    primes = tabs["engram_primes.weight"]
    offs = tabs["engram_offsets.weight"]
    assert tm.shape == (129280,) and tm.dtype == np.int64 and int(tm.min()) == 0 and int(tm.max()) == 99091
    assert mult.shape == (2, 4) and mult.dtype == np.int64 and bool((mult % 2 == 1).all()) and bool((mult > 0).all())
    assert primes.shape == (2, 24) and primes.dtype == np.int64
    assert primes.sum(axis=1).tolist() == [384006168, 384016682]
    assert offs.shape == (2, 24) and offs.dtype == np.int64
    assert offs[:, 0].tolist() == [0, 0]  # per-layer 0-based, matching 1017 TTQ convention
    hs = ds_ref.EngramHasher(tm, mult, primes, offs, cfg.engram_ngram, cfg.engram_heads, cfg.engram_pad_id)
    ds_ref.check_engram_params(hs, cfg)

    if REAL_1214_CONFIG.is_file():
        text = json.loads(REAL_1214_CONFIG.read_text()).get("text_config", {})
        assert cfg.check_against_hf(text) == []

    if (REAL_1017_DIR / "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00004.gguf").is_file():
        pack1017 = ds_ref.GgufPack(REAL_1017_DIR)
        cfg1017 = ds_ref.DsConfig.from_gguf(pack1017.kv, pack1017.vocab)
        assert cfg == cfg1017
        tabs1017 = pack1017.engram_tables(cfg1017)
        for name in ("engram_token_map.weight", "engram_multipliers.weight", "engram_primes.weight", "engram_offsets.weight"):
            assert np.array_equal(tabs[name], tabs1017[name]), name


# ------------------------------------------------------------------------------------------------ 3. Validation cases
def test_gating_func_and_ple_metadata_validation():
    _torch, ds_ref, T = _require_torch()
    cfg = T.tiny_cfg()
    w = T.make_weights(cfg)
    raw = {k: v for k, (_, v) in make_1214_kv(cfg, w).items()}

    # expert_gating_func == 4 or "sqrtsoftplus" accepted when expert_scoring_func is absent
    assert ds_ref.DsConfig.from_gguf(raw, cfg.vocab) == cfg
    raw_str = dict(raw)
    raw_str["deepseek41.expert_gating_func"] = "sqrtsoftplus"
    assert ds_ref.DsConfig.from_gguf(raw_str, cfg.vocab) == cfg

    # Invalid gating / scoring func or both absent fail loudly
    for bad in (1, 2, "softmax", True):
        bad_kv = dict(raw)
        bad_kv["deepseek41.expert_gating_func"] = bad
        with pytest.raises(ValueError):
            ds_ref.DsConfig.from_gguf(bad_kv, cfg.vocab)

    bad_sf = dict(raw)
    bad_sf["deepseek41.expert_scoring_func"] = "sigmoid"
    with pytest.raises(ValueError):
        ds_ref.DsConfig.from_gguf(bad_sf, cfg.vocab)

    no_fn = {k: v for k, v in raw.items() if k != "deepseek41.expert_gating_func"}
    with pytest.raises(KeyError):
        ds_ref.DsConfig.from_gguf(no_fn, cfg.vocab)

    bad_ple = dict(raw)
    bad_ple["deepseek41.ple.head_offsets"] = raw["deepseek41.ple.head_offsets"][:-1]
    with pytest.raises(ValueError):
        ds_ref.DsConfig.from_gguf(bad_ple, cfg.vocab)


# ------------------------------------------------------------------------------------------------ 4. Synthetic 1214 pack
def test_synthetic_1214_pack_gguf_pack_ds_ref_and_forward(tmp_path):
    torch, ds_ref, T = _require_torch()
    cfg = T.tiny_cfg()
    w = T.make_weights(cfg)
    pack_dir = tmp_path / "pack1214"
    pack_dir.mkdir()
    types = {
        "blk.0.attn_q_a.weight": 8,
        "blk.1.engram_kv.weight": 8,
        "blk.3.attn_output_a.weight": 8,
        "blk.5.engram_gate.weight": 30,  # BF16 pre-folded gate also works
        "output.weight": 8,
    }
    write_synthetic_1214_pack(ds_ref, T, cfg, w, pack_dir, types=types, wo_a_2d_layers={3})

    pack = ds_ref.GgufPack(pack_dir)
    assert pack.split_count == 3
    assert pack.shards == {
        1: "ds1214-00001-of-00003.gguf",
        2: "ds1214-00002-of-00003.gguf",
        3: "ds1214-00003-of-00003.gguf",
    }
    assert pack.engram_file == "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"
    assert pack.missing() == "all model shards present; Engram file present"
    assert "per_layer_token_embd.weight" in pack.where
    assert "fc.weight" not in pack.where and "v.post_ln.weight" not in pack.where

    got_cfg = ds_ref.DsConfig.from_gguf(pack.kv, pack.vocab)
    _assert_cfg_matches_f32(got_cfg, cfg)

    # Verify Engram tables extracted from KV metadata match 1017 convention (0-based per layer)
    assert pack.has_engram_tables()
    tabs = pack.engram_tables(got_cfg)
    assert np.array_equal(tabs["engram_token_map.weight"], w["token_map"])
    assert np.array_equal(tabs["engram_multipliers.weight"], w["mult"])
    assert np.array_equal(tabs["engram_primes.weight"], w["primes"])
    assert np.array_equal(tabs["engram_offsets.weight"], w["offsets"])
    assert tabs["engram_offsets.weight"][:, 0].tolist() == [0, 0]
    assert pack.engram_layer_offset(got_cfg, 0) == 0
    assert pack.engram_layer_offset(got_cfg, 1) == cfg.engram_rows[0]

    # Verify PackWeights reads combined per_layer_token_embd.weight with exact layer offsets & bounds
    pw = ds_ref.PackWeights(pack, got_cfg, expert_cache_bytes=10_000_000, threads=2)
    r0 = np.array([0, 5, cfg.engram_rows[0] - 1], dtype=np.int64)
    r1 = np.array([0, 7, cfg.engram_rows[1] - 1], dtype=np.int64)
    assert torch.equal(pw.engram_rows(cfg.engram_layers[0], r0), w["tables"][0][r0])
    assert torch.equal(pw.engram_rows(cfg.engram_layers[1], r1), w["tables"][1][r1])
    with pytest.raises(IndexError):
        pw.engram_rows(cfg.engram_layers[0], np.array([cfg.engram_rows[0]], dtype=np.int64))

    # Verify layer loading: engram_kv -> eg_wkv, engram_gate [ne=(dim, hc)] -> eg_qk [hc, dim], 2-D wo_a -> [G, o_lora, in]
    W1 = pw.layer(1)
    assert list(W1["eg_qk"].shape) == [cfg.hc, cfg.dim]
    assert torch.equal(W1["eg_qk"], w["layers"][1]["eg_qk"])
    assert list(W1["eg_wkv"].shape) == [(cfg.hc + 1) * cfg.dim, cfg.engram_cols * cfg.engram_dim]
    assert list(pw.layer(3)["wo_a"].shape) == [cfg.o_groups, cfg.o_lora, cfg.n_heads * cfg.head_dim // cfg.o_groups]

    # Verify ds_ref check works cleanly on 1214 (and does not read per_layer_token_embd.weight whole)
    out_check = tmp_path / "ds_check.json"
    assert ds_ref.main(["--pack", str(pack_dir), "--orig", "", "--threads", "2", "check", "--out", str(out_check)]) == 0
    check_doc = json.loads(out_check.read_text())
    assert check_doc["ok"] and check_doc["engram_tables"] == "primes and offsets agree with the geometry"
    assert not any(k.startswith("per_layer_token_embd.weight ") for k in check_doc["dense"])
    assert all(f"blk.{li}.engram_embd.weight rows" in check_doc["dense"] for li in cfg.engram_layers)

    # Verify unquantized 1214 pack forward matches MemWeights / 1017 reference to float32 precision
    pack_f32 = tmp_path / "pack1214_f32"
    pack_f32.mkdir()
    write_synthetic_1214_pack(ds_ref, T, cfg, w, pack_f32, wo_a_2d_layers={3})
    gp_f32 = ds_ref.GgufPack(pack_f32)
    pw_f32 = ds_ref.PackWeights(gp_f32, ds_ref.DsConfig.from_gguf(gp_f32.kv, gp_f32.vocab), expert_cache_bytes=10_000_000, threads=2)
    m1214 = ds_ref.DsModel(cfg, pw_f32, act_quant="model")
    x, _ = m1214.forward([(T.TOKENS, 0, m1214.new_state())])
    want = T.run_prefill(cfg, w, T.TOKENS, "model")
    assert T.rel_err(m1214.logits(x), want) < 1e-6

    # Adding an actual conflicting model shard (non-engram, wrong split.count) still raises ValueError
    write_gguf_v3(
        pack_dir / "ds1214-bad-00004-of-00004.gguf",
        {"split.no": ("u16", 3), "split.count": ("u16", 4), "split.tensors.count": ("i32", 1)},
        [("blk.0.attn_norm.weight", np.ones(cfg.dim, dtype="<f4"), 0)],
    )
    with pytest.raises(ValueError, match="shards of different splits"):
        ds_ref.GgufPack(pack_dir)


def test_engram_shard_detected_by_tensor_name_without_engram_filename(tmp_path):
    """A combined Engram shard without 'engram' in its filename and with a different split.count is still classified cleanly."""
    _torch, ds_ref, T = _require_torch()
    cfg = T.tiny_cfg()
    w = T.make_weights(cfg)
    pack_dir = tmp_path / "pack_anon_ple"
    pack_dir.mkdir()
    write_synthetic_1214_pack(ds_ref, T, cfg, w, pack_dir, engram_name="model-00006-of-00006.gguf", engram_split_count=6,
                              add_extras=False)
    pack = ds_ref.GgufPack(pack_dir)
    assert pack.split_count == 3 and sorted(pack.shards) == [1, 2, 3]
    assert pack.engram_file == "model-00006-of-00006.gguf"
    assert "per_layer_token_embd.weight" in pack.where


# ------------------------------------------------------------------------------------------------ 5. convert_ds41 round-trip
def test_synthetic_1214_convert_and_check_round_trip(tmp_path):
    _torch, ds_ref, T = _require_torch()
    if shutil.which("g++") is None:
        pytest.skip("no g++")
    import convert_ds41

    cfg = T.tiny_cfg()
    w = T.make_weights(cfg)
    # Quantize same dense matrices in both 1214 and 1017 packs to verify byte-identical TTQ output
    types_1214 = {
        "blk.0.attn_q_a.weight": 8,
        "blk.1.engram_kv.weight": 8,
        "blk.2.attn_output_b.weight": 8,
        "blk.3.attn_output_a.weight": 8,
        "blk.1.ffn_gate_inp.weight": 30,
        "blk.1.ffn_down_shexp.weight": 8,
        "output.weight": 8,
    }
    types_1017 = {
        ("blk.1.engram_wkv.weight" if k == "blk.1.engram_kv.weight" else k): v for k, v in types_1214.items()
    }

    pack1214 = tmp_path / "pack1214"
    pack1017 = tmp_path / "pack1017"
    pack1214.mkdir()
    pack1017.mkdir()
    write_synthetic_1214_pack(ds_ref, T, cfg, w, pack1214, types=types_1214, wo_a_2d_layers={3})
    T.gguf_of(cfg, w, pack1017, types=types_1017)

    prof = np.arange(cfg.n_layers * cfg.n_experts, dtype="<u4")[::-1].copy()
    prof.tofile(tmp_path / "prof.bin")
    plan = tmp_path / "plan.json"
    assert ds41_plan.main(["--profile", str(tmp_path / "prof.bin"), "--n", "20", "--layers", str(cfg.n_layers),
                           "--experts", str(cfg.n_experts), "--out", str(plan)]) == 0

    out1214 = tmp_path / "out1214"
    out1017 = tmp_path / "out1017"
    assert convert_ds41.main(["convert", "--pack", str(pack1214), "--plan", str(plan), "--out", str(out1214), "--threads", "2"]) == 0
    assert convert_ds41.main(["convert", "--pack", str(pack1017), "--plan", str(plan), "--out", str(out1017), "--threads", "2"]) == 0

    # Verify TTQ records on 1214 match 1017's canonical names, formats, shapes, and exact bytes
    head, recs = ttq_io.read(out1214 / convert_ds41.TTQ_FILE)
    assert (head["model"], head["layers"], head["experts"], head["dim"], head["vocab"], head["top_k"]) == (
        41, cfg.n_layers, cfg.n_experts, cfg.dim, cfg.vocab, cfg.topk
    )
    by = {r.name: r for r in recs}
    assert by["blk.1.engram_wkv.weight"].format == ttq_io.FORMAT_BFP8_QSTRIP
    assert by["blk.1.engram_qk.weight"].format == ttq_io.FORMAT_F32
    assert by["blk.1.engram_qk.weight"].shape == (cfg.hc, cfg.dim)
    assert by["blk.5.engram_qk.weight"].shape == (cfg.hc, cfg.dim)
    assert by["blk.3.attn_output_a.weight"].shape == (cfg.o_groups, cfg.o_lora, cfg.n_heads * cfg.head_dim // cfg.o_groups)
    assert "blk.1.engram_kv.weight" not in by and "blk.1.engram_gate.weight" not in by
    assert "per_layer_token_embd.weight" not in by and "blk.0.exp_probs_b_vl.bias" not in by
    for name in convert_ds41.HASH_TABLES:
        assert by[name].format == ttq_io.FORMAT_I64

    # Full `convert_ds41.py check` passes on 1214
    res_json = tmp_path / "check1214.json"
    assert convert_ds41.main(["check", "--pack", str(pack1214), "--plan", str(plan), "--out", str(out1214),
                              "--experts", "3", "--threads", "2", "--json", str(res_json)]) == 0
    doc = json.loads(res_json.read_text())
    assert doc["pass"] and doc["checked"] > 40 and all(c["equal"] for c in doc["checks"])

    # The TTQ converted from 1214 is byte-for-byte identical to the TTQ converted from 1017!
    assert (out1214 / convert_ds41.TTQ_FILE).read_bytes() == (out1017 / convert_ds41.TTQ_FILE).read_bytes()
