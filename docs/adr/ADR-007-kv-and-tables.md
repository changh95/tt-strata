# ADR-007: KV in bfp8_b; embedding and n-gram tables on the host

Status: Proposed

## Context
- The upstream demo and sjettTT keep KV in bf16 only (`[1,1,ctx,512]` per device) and the compressed index cache in bf16.
- KV per token per QSA layer is 2,048 B in bf16; 13 layers (12 backbone + MTP) = 26,624 B/token, 6.98 GB at 262,144 tokens.
  In bfp8_b (1088 B per 1024-element tile) it is about 14,144 B/token, 3.71 GB.
- The index keys are mean-pooled 4:1 (832 B/token for 13 layers if only pooled keys are stored; the HF reference keeps raw keys).
- N-gram table: 102.4 GB BF16, 16 hash heads of ~20M x 160 in 128 shards, 5,120 B gathered per token. From a Strata pack it is the
  28.8 GB IQ4_NL `per_layer_token_embd` shard (same for every tier; ADR-013), dequantized per gathered row.
  `embed_tokens` and `lm_head` are 1.27 GB each.

## Decision
- KV and index keys in bfp8_b (bf16 stays available as a debug switch). bfp8 KV is new code (M3); M1 may use bf16 to start.
- Embedding rows and n-gram rows are gathered on the host and sent to the device; the n-gram table is a shared read-only
  mmap (page cache). Nothing from it is pinned for the device.

## Consequences
- bfp8 KV quality is measured by the long-context gates (M3) before it becomes the default.
- Single-chip residency depends on the KV size (ADR-009).
