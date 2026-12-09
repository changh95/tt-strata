# Qwen3.8-Flash-Next on QuietBox 2 with tt-lab (Q-L A4 Serving Results)

Status 2026-12-09. Milestone Q-L Phase A (A0–A4) passed on T2 (QuietBox 2: 4 Blackhole p300c chips in a 1x4 ring, PCIe Gen4 x4 per chip, 1,350 MHz AICLK, Ryzen 7 9700X, 249 GB DDR5). Strata's server, web app and APIs (`serve/`, `apps/`, `src/`, `include/`, `metal/`, `sycl/`) remain byte-identical to the pinned upstream commit. `probes/p1/pg-config.txt` now serves `--backend lab`.

## 1. The serving configuration

| Item | Value |
| --- | --- |
| Engine | `tt/engine/strata-tt-engine --backend lab` over `libstrata_lab.so` (`build/qla4-lab`, `3baf9d48`, from HEAD `4632d4cb`) |
| Weights | Strata Q2_0 pack (`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`), converted via A1 (`tt/lab/convert/`) to `lab-weights/q2_0-99f2c6a2f433`: BFP4 routed experts, BFP8 dense weights, BF16 MTP from checkpoint, raw IQ4_NL PLE table (`26.82 GiB`) loaded once into read-only `MADV_HUGEPAGE` anonymous RAM (`PleTableMemory`) |
| Precision & decode | `--lab-mtp 4 --lab-router-fmt bf16 --lab-shexp-fmt bfp8 --lab-decode-hifi2` (`decode=bm-mtp4`, full dense BFP8 HiFi2 across `batch_mtp` and Track 1 `decode`, BFP4 routed experts LoFi, BFP8 KV) |
| Expert slot tables | Q-L B1 (`a1972ae7`, `layout=identity`, 512 slots/layer in DRAM ch 0, read-back verified `4,704 / 4,704` at startup) |
| Context & DRAM | Serving config: **131,072 tokens**, **22,949 MiB/chip** (22.41 GiB <= 31.0 GiB safe cap). Also verified at **262,144 tokens**: **24,193 MiB/chip** (23.63 GiB) |
| Prefill clock | `TT_Q38_PREFILL_AICLK=0` (uncapped 1,350 MHz; matches P1 tt-metal measurements) |
| Startup | Warm ready in **44.9–52.1 s** (model load 38.0–45.1 s incl. 9.1–16.1 s PLE anonymous-RAM load + 11.0–12.5 s `.ttq` read-ahead, plus 13/13 greedy startup replay) |
| Run-config | `run-configs/t2-qwen-pack-lab-bm-mtp4-bf16rtr-bfp8sh-hifi2.json` (`--replay-records ref/pack-q2_0-lab-bm-mtp4-bf16rtr-bfp8sh-hifi2-greedy-records.jsonl --replay-gate require`) |

## 2. Speed vs. P1 tt-metal stack, stop line, and RTX 5090 bar

Measured on T2 (`queue258`, `probes/p1/ql/a4/speed-32k/` and `speed-131k/`), greedy, 256 generated tokens, 2 runs per length on `speed-prompts-code-review.jsonl` (1K / 4K / 32K) and `speed-prompts-code-review-128k.jsonl` (128,055–128,056 tokens), starting below 50 C, 1,350 MHz median AICLK, `ple_resident=anon`, `reused=0`.

| Context | **Q-L A4 (`--backend lab`, Q2_0, MTP-4, B1)** Prompt / Output | MTP-4 Accept / Round | P1 Final (tt-metal, Q2_0, K=1) Prompt / Output | Stop Line (90% of 5090) | RTX 5090 Bar (D5, IQ3_S, MTP) | vs. P1 Final (Prompt / Output) |
| --- | --- | --- | --- | --- | --- | --- |
| **1K** | **8,026** (8,032 / 8,019) / **232.8** (241.9 / 223.9) tok/s | 41.2% / 11.41 ms | 3,761 / 156.8 | 1,578 / 170 | 1,753 / 190.9 | **2.13x / 1.48x** |
| **4K** | **14,114** (14,104 / 14,124) / **268.4** (247.8 / 289.0) tok/s | 53.9% / 11.85 ms | 5,552 / 147.0 | 4,825 / 170 | 5,361 / 192.7 | **2.54x / 1.83x** |
| **32K** | **12,364** (12,376 / 12,351) / **228.5** (229.8 / 227.1) tok/s | 44.7% / 12.11 ms | 5,779 / 138.5 | 5,692 / 170 | 6,324 / 191.7 | **2.14x / 1.65x** |
| **128K** | **10,773** (10,715 / 10,831) / **227.7** (219.9 / 235.4) tok/s | 47.7% / 12.79 ms | — | — | — | **11.8–12.0 s TTFT** |

- **B1 overhead check:** comparing A4 (`queue258`, with B1 slot tables) against A3 (`queue257`, before B1: 8,035 / 14,139 / 12,387 prompt and 233.2 / 268.8 / 228.9 output), B1 costs **< 0.2%** in both prompt and output tok/s across all lengths.
- **Comparison against tt-lab's own RTN weights** (A3 `queue257`, identical flags): pack vs. own = +0.3% / +0.2% (1K), -0.2% / +9.9% (4K), -0.2% / -4.1% (32K) — within the 5% bar at every length.

## 3. Quality, protocol, and server gates

| Gate | Requirement | Result | Evidence |
| --- | --- | --- | --- |
| **A3 Bit-off parity** | New lib LoFi = old A3 lib 13/13 | **13/13 bit-identical** | `probes/p1/ql/a3-hifi2/parity-streams.json` |
| **A3 Determinism** | `--repeat 2` 13/13 | **13/13 identical** | `ref/pack-q2_0-lab-bm-mtp4-bf16rtr-bfp8sh-hifi2-records/streams.json` |
| **A3 Ref A'** | `hard <= 15`, `json` 96/96 | **11 hard**, 20 near ties, 1,079/1,110 exact, **`json` 96/96** | `ref/pack-q2_0-lab-bm-mtp4-bf16rtr-bfp8sh-hifi2-records/check.json` |
| **G7 (GSM8K-50)** | `>= 49/50` | **49/50** | `probes/p1/ql/a3-hifi2/g7.txt` |
| **G5 Startup replay** | 13/13 on fresh process | **13/13 identical** (`--replay-gate require`) | `probes/p1/ql/a4/smoke/smoke.json` |
| **G8 & Full Smoke (131K)** | All 11 phases incl. 32K long cancel & SIGTERM | **PASS** (32K prefill 2.6 s / 12,641 tok/s; prefill cancel 0.33 s; decode stop 0.10 s; SIGTERM exit 0 in 0.51 s, chips free 0.0 s; B1 read-back `4,704 / 4,704`) | `probes/p1/ql/a4/smoke/smoke.json`, `smoke-sigterm/smoke.json` |
| **G9 Unmodified Server E2E** | `serve`, `kill -9`, `--idle-unload 20` | **PASS** (greedy + SSE + `qwen4exp` default `presence_penalty=1.5` HTTP 200 "Paris"; `kill -9` graceful close in 0.6 s, no deadline fire; idle unload + 45.2 s reload) | `probes/p1/ql/a4/e2e/e2e.json` |
| **262K Context Smoke** | `READY 262144 stop`, bitexact, long, quit | **PASS** (`READY 262144 stop` in 44.9 s, 24,193 MiB/chip, 13/13 replay, 3/3 bitexact, 16K prefill 13,467 tok/s + cancel 0.33 s) | `probes/p1/ql/a4/smoke-262k/smoke.json` |

## 4. Thermal, power, clocks, and PCIe safety (`queue258`)

Every device step ran on cores 1–7, 9–15 under `tt/tools/thermal_log.py` (abort at 85 C) with kernel AER log and sysfs AER counter checks before and after every step.

| Step | Peak ASIC Temp | Peak Chip Power | Median AICLK | Thermal Trips | AER |
| --- | --- | --- | --- | --- | --- |
| `smoke` (131K full) | 58.2 C | 122 W | 1,350 MHz | 0 | 0 |
| `smoke-sigterm` | 57.9 C | 71 W | 1,350 MHz | 0 | 0 |
| `e2e` (G9 serve/kill/idle) | 63.2 C | 125 W | 1,350 MHz | 0 | 0 |
| `speed-32k` (1K / 4K / 32K) | 61.7 C | 193 W | 1,350 MHz | 0 | 0 |
| `speed-131k` (128K) | 62.6 C | 184 W | 1,350 MHz | 0 | 0 |
| `smoke-262k` (262K) | 61.0 C | 88 W | 1,350 MHz | 0 | 0 |

- Peak temperature across all 6 steps: **63.2 C** (`< 85 C`), **0 thermal trips**, **0 AER** kernel lines or counter deltas.
- `TtQb2Session::open()` now arms `TENSTORRENT_IOCTL_SET_NOC_CLEANUP` (`arm_shard0_reset_on_close()`, `de6de903`) on all silicon chips so unexpected process kills reset root cores cleanly.

## 5. Known limits and next steps

- **Current limits:** single user slot (`max_users = 1`), prefix cache off (`prefix_cache_slots = 0`, `RESUME` not emitted yet; Phase C), `SAVE`/`RESTORE` unsupported (returns `SERR`), penalties use tt-lab's full-history masks (without `penalty_last_n` windowing, matching `engine_demo.py`).
- **Rollback backup:** the previous tt-metal serving config path is preserved at `probes/p1/pg-config.txt.pre-lab`.
- **Next (Stage 2 / Phase B):** B1b runtime `E`/`K` generalization, B2 pinned host expert tier + device pulls + Strata policies (incl. B0 P2P+pull check), B3 Zen 5 AVX-512 CPU expert lane, and B4 Coder 256-expert pack; then Phase C (prefix reuse, multi-user batching, multi-tier KV), T1 single-chip p150a, and DeepSeek V4.1-Flash on T2.
