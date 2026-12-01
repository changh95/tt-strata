#!/usr/bin/env python3
"""Exact memory budget of a Hugging Face safetensors model from the shard headers (M0 item 5, ADR-013).

Fetches model.safetensors.index.json, config.json and the header of every shard with HTTP Range requests (about 180 KB for
Qwen3.8-Flash-Next), classifies every tensor, sums bytes and parameters per class, and derives the device footprint in
Blackhole tile formats. No weight data is downloaded and no device is touched.

    python3 tt/tools/budget.py --rev 812d96e10a0dd82b69d749e68693698cf6c36daa \
        --out-json tt/config/budget-qwen3.8-flash-next.json --out-md docs/tt/budget.md

Numbers marked "assumption" are not in the headers (reserve, formats per class); everything else is.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import struct
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

REPO = "Qwen/Qwen3.8-Flash-Next"
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
               "F8_E4M3": 1, "F8_E5M2": 1}
# bytes of one 32x32 tile (tt-metal tile_size(), tt_backend_api_types.hpp:122-129): bfp4_b 128*4+16*4, bfp8_b 1088, bf16 2048
TILE_BYTES = {"bfp4_b": 576, "bfp8_b": 1088, "bf16": 2048}
DRAM_BANK_BYTES = 4_278_190_080          # blackhole_140_arch.yaml: 8 channels of this size per chip
DRAM_CHANNELS = 8

# order matters: the first match wins
RULES = [
    ("vision", r"(^|\.)visual\.|vision"),
    ("ngram_table", r"ngram_embedding"),
    ("ple", r"\.ple\.|(^|\.)ple_|per_layer"),
    ("fc", r"(^|\.)fc_(embedding|hidden)|pre_fc_norm"),
    ("embed_tokens", r"embed_tokens"),
    ("lm_head", r"lm_head"),
    ("experts_routed", r"\.mlp\.experts\."),
    ("experts_shared", r"\.mlp\.shared_expert"),
    ("router", r"\.mlp\.gate\.weight"),
    ("hyper_conn", r"hc_norm|input_mix|block_inject|hyper_connection|(^|\.)hc_"),
    ("gdn", r"linear_attn"),
    ("qsa_indexer", r"indexer"),
    ("qsa_attn", r"self_attn"),
]
# device format plan for M1 (assumption, from the upstream demo's choices): experts bfp4_b, matmul weights bfp8_b, the rest bf16
FORMAT_PLAN = {"experts_routed": "bfp4_b", "experts_shared": "bfp8_b", "gdn": "bfp8_b", "qsa_attn": "bfp8_b",
               "qsa_indexer": "bf16", "router": "bf16", "hyper_conn": "bf16", "lm_head": "bfp8_b"}
HOST_ONLY = {"ngram_table", "embed_tokens", "vision"}   # assumption: the small PLE projections run on the device in bf16


def classify(name: str) -> str:
    prefix = "mtp_" if name.startswith("mtp.") or ".mtp." in name else ""
    for cls, rx in RULES:
        if re.search(rx, name):
            return prefix + cls
    return prefix + "other"


def parse_header(first: bytes, rest: bytes) -> dict:
    (n,) = struct.unpack("<Q", first[:8])
    if len(rest) < n:
        raise ValueError("short header")
    return json.loads(rest[:n].decode())


def fake_safetensors_header(tensors: dict) -> tuple[bytes, bytes]:
    """tensors: name -> (dtype, shape). Returns (first 8 bytes, header json bytes). Used by the tests."""
    off, hdr = 0, {}
    for name, (dtype, shape) in tensors.items():
        size = math.prod(shape) * DTYPE_BYTES[dtype]
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + size]}
        off += size
    body = json.dumps(hdr).encode()
    return struct.pack("<Q", len(body)), body


# ------------------------------------------------------------------------------------------------ arithmetic
def tiles(shape) -> int:
    if len(shape) < 2:
        return math.ceil(math.prod(shape) / 1024)
    return math.prod(shape[:-2]) * math.ceil(shape[-2] / 32) * math.ceil(shape[-1] / 32)


def device_bytes(shape, fmt: str) -> int:
    return tiles(shape) * TILE_BYTES[fmt]


def summarize(headers: dict[str, dict]) -> dict:
    """headers: shard -> parsed header. Returns per-class totals and the raw tensor list."""
    classes: dict[str, dict] = {}
    other_names = []
    for shard, hdr in headers.items():
        for name, t in hdr.items():
            if name == "__metadata__":
                continue
            lo, hi = t["data_offsets"]
            params = math.prod(t["shape"])
            cls = classify(name)
            base = cls[4:] if cls.startswith("mtp_") else cls
            fmt = "bf16" if base == "other" else FORMAT_PLAN.get(base, "bf16")
            if base in HOST_ONLY:
                dev = 0
            elif len(t["shape"]) >= 2 and fmt != "bf16":
                dev = device_bytes(t["shape"], fmt)
            else:
                dev = device_bytes(t["shape"], "bf16") if len(t["shape"]) >= 2 else params * 2
            c = classes.setdefault(cls, {"tensors": 0, "params": 0, "bytes": 0, "device_bytes": 0, "format": fmt})
            c["tensors"] += 1
            c["params"] += params
            c["bytes"] += hi - lo
            c["device_bytes"] += dev
            if cls in ("other", "mtp_other"):
                other_names.append(name)
    return {"classes": classes, "other_names": sorted(other_names)}


def kv_and_state(cfg: dict) -> dict:
    t = cfg.get("text_config", cfg)
    layers = t["layer_types"]
    qsa = [i for i, x in enumerate(layers) if x != "linear_attention"]
    kvh, hd = t["num_key_value_heads"], t["head_dim"]
    per_layer_bf16 = 2 * kvh * hd * 2                          # K and V, bf16
    per_layer_bfp8 = round(2 * kvh * hd * TILE_BYTES["bfp8_b"] / 1024)
    vh, kd, vd = t["linear_num_value_heads"], t["linear_key_head_dim"], t["linear_value_head_dim"]
    conv_dim = 2 * t["linear_num_key_heads"] * kd + vh * vd
    gdn_layers = len(layers) - len(qsa)
    return {
        "qsa_layers": len(qsa), "gdn_layers": gdn_layers, "kv_per_token_per_layer_bf16": per_layer_bf16,
        "kv_per_token_per_layer_bfp8": per_layer_bfp8, "kv_per_token_backbone_bf16": per_layer_bf16 * len(qsa),
        "kv_per_token_with_mtp_bf16": per_layer_bf16 * (len(qsa) + 1),
        "kv_per_token_with_mtp_bfp8": per_layer_bfp8 * (len(qsa) + 1),
        "gdn_state_bytes_fp32": gdn_layers * vh * kd * vd * 4,
        "gdn_conv_state_bytes_fp32": gdn_layers * conv_dim * (t["linear_conv_kernel_dim"] - 1) * 4,
    }


def chip_budget(total: dict, kv: dict, ctx: int, reserve_gib: float, kv_fmt: str = "bfp8", with_mtp: bool = False) -> dict:
    """Single-chip: what is left for resident routed experts. reserve_gib is an assumption (workspace, traces, fragmentation)."""
    chip = DRAM_BANK_BYTES * DRAM_CHANNELS
    cl = total["classes"]
    dense = sum(c["device_bytes"] for k, c in cl.items() if not k.startswith("mtp_") and k != "experts_routed")
    if with_mtp:
        dense += sum(c["device_bytes"] for k, c in cl.items() if k.startswith("mtp_") and k != "mtp_experts_routed")
    per_tok = kv["kv_per_token_with_mtp_bfp8"] if with_mtp else kv["kv_per_token_per_layer_bfp8"] * kv["qsa_layers"]
    if kv_fmt == "bf16":
        per_tok = kv["kv_per_token_with_mtp_bf16"] if with_mtp else kv["kv_per_token_backbone_bf16"]
    kv_bytes = per_tok * ctx
    state = kv["gdn_state_bytes_fp32"] + kv["gdn_conv_state_bytes_fp32"]
    reserve = int(reserve_gib * 2**30)
    free = chip - dense - kv_bytes - state - reserve
    expert_bytes = (cl["experts_routed"]["device_bytes"] // (cl["experts_routed"]["params"] // (3 * 2560 * 640))
                    if "experts_routed" in cl else 0)
    n = max(0, free // expert_bytes) if expert_bytes else 0
    total_experts = cl["experts_routed"]["params"] // (3 * 2560 * 640) if "experts_routed" in cl else 0
    return {"ctx": ctx, "chip_bytes": chip, "dense_device_bytes": dense, "kv_bytes": kv_bytes, "state_bytes": state,
            "reserve_bytes": reserve, "free_for_experts_bytes": free, "expert_bytes": expert_bytes,
            "experts_resident": int(n), "experts_total": int(total_experts),
            "coverage_of_experts": (n / total_experts) if total_experts else 0.0}


# ------------------------------------------------------------------------------------------------ network
UA = {"User-Agent": "tt-strata-budget/1"}


def _get(url: str, rng: tuple[int, int] | None = None, tries: int = 4) -> bytes:
    last = None
    for _ in range(tries):
        try:
            h = dict(UA)
            if rng:
                h["Range"] = f"bytes={rng[0]}-{rng[1]}"
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError(f"{url}: {last}")


def fetch_all(repo: str, rev: str, cache: Path | None, workers: int = 8):
    base = f"https://huggingface.co/{repo}/resolve/{rev}"
    index = json.loads(_get(f"{base}/model.safetensors.index.json"))
    cfg = json.loads(_get(f"{base}/config.json"))
    shards = sorted(set(index["weight_map"].values()))

    def one(shard):
        cp = cache / rev[:8] / f"{shard}.json" if cache else None
        if cp and cp.exists():
            return shard, json.loads(cp.read_text())
        first = _get(f"{base}/{shard}", (0, 7))
        (n,) = struct.unpack("<Q", first)
        hdr = parse_header(first, _get(f"{base}/{shard}", (8, 8 + n - 1)))
        if cp:
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps(hdr))
        return shard, hdr

    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        headers = dict(ex.map(one, shards))
    return index, cfg, headers


# ------------------------------------------------------------------------------------------------ report
def gb(x):
    return f"{x / 1e9:,.2f} GB"


def gib(x):
    return f"{x / 2**30:,.2f} GiB"


def render_md(repo, rev, index, summary, kv, budgets, cfg) -> str:
    cl = summary["classes"]
    rows = []
    for k in sorted(cl, key=lambda k: -cl[k]["bytes"]):
        c = cl[k]
        rows.append(f"| {k} | {c['tensors']:,} | {c['params'] / 1e9:,.3f} B | {gb(c['bytes'])} | {c['format'] if not k.endswith('table') else 'host'} | "
                    f"{gb(c['device_bytes']) if c['device_bytes'] else 'host only'} |")
    t = sum(c["bytes"] for c in cl.values())
    out = [f"# Memory budget: {repo} @ `{rev}`",
           "",
           "Generated by `tt/tools/budget.py` from the safetensors headers (no weights downloaded, no device touched). "
           f"Header bytes sum to {t:,} B; the index says `total_size` {int(index['metadata']['total_size']):,} B"
           f"{' (equal)' if t == int(index['metadata']['total_size']) else ' (DIFFERENT)'}.",
           "",
           "## Bytes per tensor class (as stored, BF16 unless noted) and the device footprint (M1 format plan, an assumption)",
           "",
           "| class | tensors | parameters | stored | device format | device bytes |",
           "| --- | ---: | ---: | ---: | --- | ---: |", *rows, "",
           f"Totals: stored {gb(t)}; on the device {gb(sum(c['device_bytes'] for c in cl.values()))} (tile padding to 32x32 included, "
           f"so small bf16 tensors count a little more than stored); host only {gb(sum(c['bytes'] for k, c in cl.items() if c['device_bytes'] == 0))}.", "",
           "Device format plan (assumption, from the upstream demo's choices): routed experts bfp4_b, matmul weights bfp8_b, router, indexer and "
           "hyper-connection weights bf16; embedding, n-gram table, vision and PLE tables stay on the host. Tile bytes: bfp4_b 576, bfp8_b 1,088, "
           "bf16 2,048 per 32x32 tile (`tt_backend_api_types.hpp:122-129`).", "",
           "## KV cache and recurrent state (from config.json)", "",
           f"- {kv['qsa_layers']} QSA layers and {kv['gdn_layers']} Gated DeltaNet layers in the backbone.",
           f"- KV per token per QSA layer: {kv['kv_per_token_per_layer_bf16']:,} B bf16, {kv['kv_per_token_per_layer_bfp8']:,} B bfp8_b. "
           f"Backbone only: {kv['kv_per_token_backbone_bf16']:,} B/token bf16; with the MTP layer {kv['kv_per_token_with_mtp_bf16']:,} B bf16 / "
           f"{kv['kv_per_token_with_mtp_bfp8']:,} B bfp8_b.",
           f"- GDN state (fp32): {kv['gdn_state_bytes_fp32'] / 1e6:,.1f} MB recurrent + {kv['gdn_conv_state_bytes_fp32'] / 1e6:,.2f} MB conv, "
           "for all GDN layers.", "",
           "## One chip (31.88 GiB of DRAM): what is left for resident routed experts", "",
           "Assumption: the reserve below (workspace, traces, fragmentation) is not in the headers. KV in bfp8_b, MTP layer excluded.", "",
           "| context | dense (device) | KV | state | reserve | free for experts | experts resident | share of 24,576 |",
           "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for b in budgets:
        out.append(f"| {b['ctx']:,} | {gib(b['dense_device_bytes'])} | {gib(b['kv_bytes'])} | {gib(b['state_bytes'])} | {gib(b['reserve_bytes'])} | "
                   f"{gib(b['free_for_experts_bytes'])} | {b['experts_resident']:,} | {100 * b['coverage_of_experts']:.1f}% |")
    if "experts_routed" in cl:
        e = cl["experts_routed"]["device_bytes"]
        chip = DRAM_BANK_BYTES * DRAM_CHANNELS
        out += ["", "## Several chips: all routed experts resident", "",
                f"All backbone routed experts in bfp4_b: {gib(e)} ({gb(e)}). Per-chip DRAM is {gib(chip)}."]
        for n in (2, 4, 8):
            out.append(f"- {n} chips: {gib(e / n)} of experts per chip ({100 * e / n / chip:.0f}% of a chip) before dense weights, KV and workspace.")
    if summary["other_names"]:
        out += ["", "## Tensors the classifier did not recognise", "", *[f"- `{n}`" for n in summary["other_names"][:40]]]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=REPO)
    p.add_argument("--rev", required=True)
    p.add_argument("--cache-dir", default=str(paths.DATA / "hf-headers"))
    p.add_argument("--out-json")
    p.add_argument("--out-md")
    p.add_argument("--reserve-gib", type=float, default=2.0, help="assumption: workspace/trace/fragmentation reserve per chip")
    ns = p.parse_args(argv)
    index, cfg, headers = fetch_all(ns.repo, ns.rev, Path(ns.cache_dir))
    summary = summarize(headers)
    kv = kv_and_state(cfg)
    budgets = [chip_budget(summary, kv, ctx, ns.reserve_gib) for ctx in (32768, 131072, 262144)]
    md = render_md(ns.repo, ns.rev, index, summary, kv, budgets, cfg)
    if ns.out_json:
        Path(ns.out_json).write_text(json.dumps({"repo": ns.repo, "rev": ns.rev, "classes": summary["classes"], "kv": kv,
                                                  "single_chip": budgets, "reserve_gib_assumption": ns.reserve_gib}, indent=1, sort_keys=True) + "\n")
    if ns.out_md:
        Path(ns.out_md).write_text(md)
    if not (ns.out_json or ns.out_md):
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
