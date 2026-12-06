---
license: apache-2.0
pipeline_tag: image-text-to-text
base_model:
- Qwen/Qwen3.8-Flash-Next
tags:
- blackhole
- mtp
- quietbox2
- qwen3.8
- qwen4_exp
- regen
- tenstorrent
- thin
- tt-model-cache
- tt-model-catalog
- tt-model-manager
- vllm
---

# Qwen3.8-Flash-Next Multimodal on Tenstorrent QuietBox 2 (`regen` / `tt-lab`)

Self-contained **bare-metal C++20 inference engine** (`tt-lab`, RC `8669a268`) for [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) with embedded Blackhole BRISC/TRISC/ERISC1 firmware — **zero Python, zero PyTorch, zero TT-Metal, zero Docker, zero SFPI, zero JIT compilation** — packaged as a [`tt-model-manager`](https://github.com/tenstorrent/tt-model-manager) **v6 bundle** with the complete inspectable C++20 and firmware source tree in [`extra_code/qwen38_flash_next_regen/`](extra_code/qwen38_flash_next_regen).

Runs across all **480 Tensix cores** and full **32 GiB GDDR6/chip** (`<= 30.81 GiB/chip` peak) on a 4-chip Tenstorrent QuietBox 2 (`2× p300c`) from a single unified GDDR6 weight copy, seamlessly combining:

- **Autonomous Parallel Multi-User QSA + Hybrid BFP8/BFP4 MTP-3/4 Speculative Decoding:** `270–381 tok/s` single-user decode, **`457.0 agg E2E` (`574.5 steady`)** on cold `SPEED-Bench 8K B=8` (`718 W` 2-card whole-board power, `0.636 tok/s/W`), and **`702.0 agg E2E` (`739.6` decode)** on warm multi-turn `8K B=8` (`686.1 agg E2E` at `32K B=8`, `1,013 agg` short CLI)
- **Packed Multi-User 3-TRISC TP4 Prefill + Power-Safe `1,150 MHz` P300c DVFS:** `1,150 MHz` single-knob prefill `HOST_FMAX` DVFS with `1,350 MHz` decode (`0` samples `>= 1,600 W` dual-card at 1 kHz ARC CSM, `0 ms` pure-prefill ARC `board_power` throttling); `8K` cold TTFT `698 ms` (`11.7K t/s`), `32K` `3.00 s`, `128K` `13.9 s`, `256K` `29.6 s`
- **`0.35–0.45 ms` On-Chip DRAM-Stub Firmware Switching (`70×` faster)** + **Auto-Sized CoW Paged GDDR6 Prefix Cache:** `~163–187 ms` warm TTFT from `2K` up to `128K` (`74×` TTFT speedup at `128K`)
- **480-Core Vision Tower (`PCC = 0.999843` vs. HF FP32):** multimodal `image_url` support alongside text
- **Zero-Overhead On-Device Grammar FSM (`ShardedStripMask`):** JSON Schema Draft 2020-12 (`response_format`) and native `<think>` / `qwen3_xml` tool calling (`45/45 = 100%` compliance, `+0.08%` to `+2.08%` decode overhead)

## Quickstart (`tt-model-manager` v6)

No Docker, Python runtime, PyTorch, TT-Metal, or SFPI toolchain is required on the host — only a Tenstorrent Blackhole QuietBox 2 (`4× p300c`) with KMD `≥ 2.11.0` and [`tt-model`](https://github.com/tenstorrent/tt-model-manager):

```bash
# Pull the ~16 MB v6 bare-metal bundle (+ pre-quantized 97.5 GiB weights from apbernalTT/Qwen3.8-Flash-Next-QB2-ttq):
tt-model pull apbernalTT/qwen3.8-flash-next-qb2-regen --with-weights

# Launch the OpenAI-compatible server on http://127.0.0.1:20000 (default: full 256K ctx, B=1..4, MTP-3, Vision, 133K Prefix Cache):
tt-model serve apbernalTT/qwen3.8-flash-next-qb2-regen

# Verify with tt-model check (text, vision, or tool calling):
tt-model check "Explain how Qwen Sparse Attention scales to 256K context."
tt-model check --task image-text-to-text
tt-model check --tools

# Cleanly stop and release all 4 chips:
tt-model stop apbernalTT/qwen3.8-flash-next-qb2-regen
```

> **LAN binding:** `tt-lab serve` binds `127.0.0.1:<port>` by default; pass `-- --host 0.0.0.0` to expose on all interfaces.

### Serving Profiles (CLI Overrides)

All serving flags are overridable after `--`:

- **Default full `256K` context + 4 concurrent users** (`--users 4 --context 262144 --mtp 3 --vision`, `133K`-tok prefix cache, `30.80 GiB/chip`):
  ```bash
  tt-model serve apbernalTT/qwen3.8-flash-next-qb2-regen
  ```
- **High-concurrency `B=8` + large prefix cache** (`--users 8 --context 36864 --mtp 3 --vision`, `737K`-tok prefix cache, `30.80 GiB/chip`):
  ```bash
  tt-model serve apbernalTT/qwen3.8-flash-next-qb2-regen -- --users 8 --context 36864
  ```
- **Single-user `256K` ultra-low-latency** (`--users 1 --context 262144 --mtp 4 --vision`, `~850K`-tok prefix cache; `5/5` needle recall at `256K`):
  ```bash
  tt-model serve apbernalTT/qwen3.8-flash-next-qb2-regen -- --users 1 --mtp 4
  ```
- **Plain `B=1` without speculative decoding** (`--users 1 --mtp 0`):
  ```bash
  tt-model serve apbernalTT/qwen3.8-flash-next-qb2-regen -- --users 1 --mtp 0
  ```

### Inspectable Source Code (`extra_code/qwen38_flash_next_regen/`)

This bundle ships the complete C++20 host engine, Blackhole RISC-V BRISC/TRISC/ERISC1 firmware, SFPU microkernels, `0.35 ms` DRAM-stub switcher, CoW paged prefix cache, grammar FSM, 480-core Vision Tower, and OpenAI HTTP/1.1 + SSE server source under [`extra_code/qwen38_flash_next_regen/`](extra_code/qwen38_flash_next_regen):

- `extra_code/qwen38_flash_next_regen/src/` — C++20 host engine, Blackhole firmware, linker scripts, and SFPU kernels
- `extra_code/qwen38_flash_next_regen/tools/` — SFPU assembler, test helpers, and streaming HF→TTQ converter (`stream_convert_qwen38.py`)
- `extra_code/qwen38_flash_next_regen/tests/` — Host C++ unit tests (`serve.cpp`, `host_dispatch.cpp`)
- `extra_code/qwen38_flash_next_regen/make.py` & `rules.py` — Standalone build rules
- `bin/tt-lab` + `runtime/*` — Prebuilt Linux `x86_64` binary with embedded firmware and bundled `glibc`/`libstdc++` loader, verified by `SHA256SUMS`

## Quantization & Precision

Converted directly from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (`de4b8e4d43b917e7706784d8bb445c9af86a3540`) using hardware-native RTN mixed BFP4/BFP8 block floating point (no calibration dataset or QAT):

| Component | File | Format | Size |
| --- | --- | --- | ---: |
| **Routed MoE experts** | `model-bfp4e-bfp8d-mtp.ttq` | **BFP4** (`BFP4_B`, 4.5 bpw) | — |
| **Dense / shared experts, QSA, GDN, LM head & MTP head** | `model-bfp4e-bfp8d-mtp.ttq` | **BFP8** (`BFP8_B`, 8.5 bpw) | — |
| **MoE router, embeddings & norms** | `model-bfp4e-bfp8d-mtp.ttq` | **BF16 / FP32** | — |
| **Main language model + MTP total** | `model-bfp4e-bfp8d-mtp.ttq` | Mixed BFP4/BFP8/BF16 | **70.2 GiB** |
| **Per-Layer Embedding (PLE) n-gram table** | `ple-table.bin` | **BFP4** (host-RAM `mmap`) | **26.8 GiB** |
| **Vision Tower** (ViT + spatial merger) | `vision-bfp8.ttq` | **BFP8** linear / BF16 & FP32 norms | **459 MiB** |
| **QSA KV Cache** | On-device GDDR6 | **BFP8** (default; optional `--kv-bfp4`) | Dynamic |
| **GDN Recurrent State & Activations** | On-device GDDR6 / L1 | **FP32** state / **BF16** residual | Dynamic |

## Measured Performance (QuietBox 2, Live HTTP/SSE, RC `8669a268`)

Measured end-to-end through `tt-lab serve` (`/v1/chat/completions`, SSE streaming, thinking ON) on a 4-chip Blackhole QuietBox 2 (`2× p300c`, 480 Tensix cores, 32 GiB GDDR6/chip, KMD `2.11.0`, compiled-in **`1,150 MHz` P300c prefill DVFS** + **`1,350 MHz` decode**):

### Official `SPEED-Bench 8K` (`low_entropy`, Cold Cache, Natural EOS, `max_tokens=1024`)

| Batch | OK | E2E (`tok/s/u`) | Decode (`tok/s/u`) | Aggregate E2E (`tok/s`) | Steady Aggregate (`tok/s`) | TTFT p50 | 2-Card Board Power | 4-Chip ASIC Power | `tok/s/W` (Board) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B=1** | 2/2 | **232.7** | **289.0** | **232.5** | — | **0.855 s** | 695.7 W | 234.6 W | 0.334 |
| **B=2** | 4/4 | **122.6** | **216.2** | **256.7** | **330.5** | **1.328 s** | 727.4 W | 229.5 W | 0.353 |
| **B=4** | 8/8 | **93.5** | **143.6** | **338.0** | **426.8** | **2.193 s** | 706.8 W | 236.5 W | 0.478 |
| **B=8** | 16/16 | **61.5** | **77.5** | **457.0** | **574.5** | **4.223 s** | 718.3 W | 243.5 W | **0.636** |

### Cold vs. Warm Multi-Turn Prefix Cache (`2K`, `8K` & `32K`, `T=0.0` / `T=1.0`, 512 Output Tokens, `u8_m3`)

| Workload | Cold TTFT p50 | Warm TTFT p50 (`99.7%+` hit) | Cold Agg E2E (`T=0` / `T=1.0`) | Warm Agg E2E (`T=0` / `T=1.0`) | Warm Agg Decode (`T=0`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **2K · B=8** | 1.380 s | — | **592.5 / 575.1 t/s** | — | — |
| **8K · B=1** | 698 ms | **165 ms** | 211.1 / 206.9 t/s | **264.8 / 254.2 t/s** | 289.5 t/s |
| **8K · B=4** | 2.755 s | **245 ms** | 319.0 / 310.8 t/s | **500.4 / 514.6 t/s** | 532.2 t/s |
| **8K · B=8** | 5.334 s | **297 ms** | 372.1 / 368.8 t/s | **702.0 / 681.1 t/s** | **739.6 t/s** |
| **32K · B=1** | 2.996 s | **168 ms** | 105.8 t/s | **267.8 / 276.3 t/s** | 293.7 t/s |
| **32K · B=4** | — | **262 ms** | — | **527.6 / 536.7 t/s** | 566.2 t/s |
| **32K · B=8** | — | **331 ms** | — | **686.1 / 683.1 t/s** | **726.6 t/s** |

### Single-User Context Scaling (`1K → 256K`, `B=1`, MTP-4, 512 Output Tokens)

| Context | Cold TTFT p50 | Warm TTFT p50 (`128K` cfg) | Cold Decode (`T=0` / `T=1.0`) | Cold E2E (`T=0`) | Warm E2E (`T=0` / `T=1.0`) | 2-Card Board Power |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1K** | 164 ms | — | 297.7 / 291.6 | 272.1 | — | 692.0 W |
| **2K** | 236 ms | **163 ms** | 282.0 / 272.0 | 249.7 | 263.8 / 267.1 | 649.0 W |
| **8K** | 702 ms | **166 ms** | 274.8 / 370.1 | 199.8 | 268.1 / 280.6 | 649.0 W |
| **32K** | 3.00 s | **170 ms** | 279.3 / 366.3 | 105.8 | **306.3** / 281.3 | 729.5 W |
| **64K** | 6.39 s | — | 298.9 | 63.7 | — | 696.8 W |
| **128K** | 13.87 s | **187 ms** (`74.4×`) | 260.9 / 246.5 | 32.3 | 246.2 / **286.8** | 651.9 W |
| **256K** | 29.62 s | — | **324.8** / 307.1 | 16.4 | — | 638.5 W |

## Accuracy, Multimodal & Stability Qualification

- **Quality Sanity Evals:** GSM8K `10/10`, STEM `6/6`, Tool Calling `3/3`, `rep_collapse=False`; teacher-forced KLD `0.0069` (`31/32` top-1 agreement vs. BF16/BFP8)
- **Long-Context 5-Needle Recall:** **`5/5 (100%)`** at `256,684` tokens (`25.42 s` wall, `23.51 GiB/chip`)
- **480-Core Vision Tower:** **`PCC = 0.999843`** vs. HF FP32 golden (`0.287 ms` repeat-media cache hit)
- **Grammar & Tool-Calling Compliance:** **`45/45 (100%)`** live JSON Schema Draft 2020-12 & `qwen3_xml` tool-calling cases (`+0.08%` to `+2.08%` decode overhead; `8/8` HTTP `400` rejections on malformed requests)
- **On-Chip Firmware Switch & Parity:** `0.35 / 0.39 / 0.45 ms` (`pf / dec / bm`, `100/100` bit-exact); `B=1,2,4,8` `K=0 == K=3/4` `8/8` bit-exact
- **Extended Production Soak:** `2,985` decode waves / `262` mixed requests (`B=1..14`, Vision + Grammar + Prefix Cache), `0` errors/leaks, clean `SIGTERM` shutdown

## Supported OpenAI API Surface

- `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions` (SSE streaming & non-streaming, `stream_options.include_usage`, `prompt_cache_key`, `chat_template_kwargs.enable_thinking`, `stop`, `ignore_eos`, `data:`-URI `image_url`, `<think>` → `reasoning_content`; chat completions default to `max_tokens = --context` when omitted)
- Sampling: `temperature`, `top_k`, `top_p`, `min_p`, `presence_penalty`, `repetition_penalty`, `frequency_penalty`, `seed`
- Constrained decoding: `response_format` (`text`, `json_object`, `json_schema`), `tools`, `tool_choice` (`auto`, `none`, `required`, named function), `parallel_tool_calls`
- Refused / unsupported fields return clean HTTP `400`: `n != 1`, unsupported JSON Schema keywords, chunked request bodies (`501`).

## Prerequisites & Limits

- **Hardware:** Tenstorrent Blackhole QuietBox 2 (`4× p300c`, 480 Tensix cores, 32 GiB GDDR6/chip) on Linux `x86_64` (AVX2 / `x86-64-v3`).
- **Driver:** Tenstorrent KMD `>= 2.11.0` (for KMD `2.10.0` on an idle box, set `TT_LAB_LEGACY_KMD=1`).
- **Power-safe prefill DVFS:** `1,150 MHz` prefill-only `HOST_FMAX` DVFS is enabled automatically on `p300c` cards (`TT_Q38_PREFILL_AICLK`, decode runs at full `1,350 MHz`).
- **Host RAM:** `>= 48 GiB` recommended (`ple-table.bin` mmaps `26.8 GiB` in host RAM).
- **Disk:** `~98 GiB` for the pre-quantized weights downloaded from [`apbernalTT/Qwen3.8-Flash-Next-QB2-ttq`](https://huggingface.co/apbernalTT/Qwen3.8-Flash-Next-QB2-ttq).

## License

- **Engine & firmware (`bin/tt-lab`, `extra_code/qwen38_flash_next_regen/`):** Apache-2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
- **Model weights (`apbernalTT/Qwen3.8-Flash-Next-QB2-ttq`):** Derived from `Qwen/Qwen3.8-Flash-Next` and governed by the **Qwen Community License 1.0**.
