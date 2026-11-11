"""tt/tools/budget.py: classification, tile arithmetic, KV/state numbers and the committed Qwen3.8-Flash-Next budget. Offline."""
import json
from pathlib import Path

import pytest

import budget

ROOT = Path(__file__).resolve().parents[2]
COMMITTED = ROOT / "tt" / "config" / "budget-qwen3.8-flash-next.json"

L = "model.language_model.layers"


@pytest.mark.parametrize("name,cls", [
    (f"{L}.5.mlp.experts.gate_up_proj", "experts_routed"),
    (f"{L}.5.mlp.experts.down_proj", "experts_routed"),
    (f"{L}.5.mlp.shared_expert.up_proj.weight", "experts_shared"),
    (f"{L}.5.mlp.shared_expert_gate.weight", "experts_shared"),
    (f"{L}.5.mlp.gate.weight", "router"),
    (f"{L}.0.linear_attn.in_proj_qkv.weight", "gdn"),
    (f"{L}.3.self_attn.q_proj.weight", "qsa_attn"),
    (f"{L}.3.self_attn.indexer.index_qk_proj.weight", "qsa_indexer"),
    (f"{L}.4.attn_hc.hc_norm.weight", "hyper_conn"),
    (f"{L}.4.mlp_hc.input_mix_weight_down", "hyper_conn"),
    (f"{L}.1.ple.ple_embedding.ngram_embedding.shard_3.weight", "ngram_table"),
    (f"{L}.1.ple.conv1d.weight", "ple"),
    ("model.language_model.embed_tokens.weight", "embed_tokens"),
    ("lm_head.weight", "lm_head"),
    ("model.visual.blocks.3.attn.qkv.weight", "vision"),
    ("mtp.layers.0.mlp.experts.gate_up_proj", "mtp_experts_routed"),
    ("mtp.fc_hidden.weight", "mtp_fc"),
    ("mtp.pre_fc_norm_embedding.weight", "mtp_fc"),
    ("something.unknown.weight", "other"),
])
def test_classify(name, cls):
    assert budget.classify(name) == cls


def test_tile_sizes_and_one_expert():
    assert budget.TILE_BYTES == {"bfp4_b": 576, "bfp8_b": 1088, "bf16": 2048}
    # one routed expert = gate + up [640x2560 each] + down [2560x640], 1600 tiles each, no padding
    per_expert = 2 * budget.device_bytes([640, 2560], "bfp4_b") + budget.device_bytes([2560, 640], "bfp4_b")
    assert per_expert == 2_764_800
    fused = budget.device_bytes([512, 1280, 2560], "bfp4_b") + budget.device_bytes([512, 2560, 640], "bfp4_b")
    assert fused == 512 * 2_764_800                         # the fused per-layer tensors hold 512 experts exactly
    assert budget.tiles([512, 1280, 2560]) == 512 * 40 * 80
    assert budget.tiles([512, 2560, 640]) == 512 * 80 * 20


def test_header_roundtrip_and_summary_counts_bytes_exactly():
    first, body = budget.fake_safetensors_header({
        f"{L}.0.mlp.experts.gate_up_proj": ("BF16", (4, 1280, 2560)),
        f"{L}.0.mlp.experts.down_proj": ("BF16", (4, 2560, 640)),
        f"{L}.0.mlp.gate.weight": ("BF16", (4, 2560)),
        "model.language_model.embed_tokens.weight": ("BF16", (100, 2560)),
    })
    hdr = budget.parse_header(first, body)
    s = budget.summarize({"shard-1": hdr})["classes"]
    assert s["experts_routed"]["bytes"] == 4 * 1280 * 2560 * 2 + 4 * 2560 * 640 * 2
    assert s["experts_routed"]["device_bytes"] == 4 * 2_764_800
    assert s["embed_tokens"]["device_bytes"] == 0           # host only
    assert s["router"]["format"] == "bf16"


CFG = {"text_config": {"layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 12, "num_key_value_heads": 2,
                       "head_dim": 256, "linear_num_value_heads": 48, "linear_num_key_heads": 16,
                       "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4}}


def test_kv_and_state_numbers_match_the_recon():
    kv = budget.kv_and_state(CFG)
    assert (kv["qsa_layers"], kv["gdn_layers"]) == (12, 36)
    assert kv["kv_per_token_per_layer_bf16"] == 2048
    assert kv["kv_per_token_backbone_bf16"] == 24_576 and kv["kv_per_token_with_mtp_bf16"] == 26_624
    assert kv["kv_per_token_with_mtp_bfp8"] == 14_144
    assert kv["gdn_state_bytes_fp32"] == 113_246_208 and kv["gdn_conv_state_bytes_fp32"] == 4_423_680


def test_committed_budget_matches_the_independently_computed_recon_numbers():
    d = json.loads(COMMITTED.read_text())
    c = d["classes"]
    assert d["rev"].startswith("812d96e1")
    assert c["experts_routed"]["bytes"] == 241_591_910_400
    assert c["experts_routed"]["device_bytes"] == 67_947_724_800            # 24,576 experts x 2,764,800 B
    assert c["mtp_experts_routed"]["bytes"] == 5_033_164_800
    assert c["ngram_table"]["bytes"] == 102_400_491_520
    assert c["ngram_table"]["device_bytes"] == 0
    assert sum(x["bytes"] for x in c.values()) == 359_999_963_128           # equals the index total_size
    assert "other" not in c and "mtp_other" not in c


def test_single_chip_budget_shrinks_with_context_and_two_chips_cannot_hold_the_experts():
    d = json.loads(COMMITTED.read_text())
    free = [b["free_for_experts_bytes"] for b in d["single_chip"]]
    assert free == sorted(free, reverse=True) and free[0] > free[-1]
    chip = budget.DRAM_BANK_BYTES * budget.DRAM_CHANNELS
    assert d["classes"]["experts_routed"]["device_bytes"] / 2 > chip * 0.9    # two chips: experts alone fill ~99% of each
    assert d["classes"]["experts_routed"]["device_bytes"] / 4 < chip * 0.6    # four chips: about half a chip
