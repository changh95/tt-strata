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
- **Update (2026-12-11):** Phase B is done: B1b, B2, B3 (`docs/tt/expert-tier-lab.md` §3-§7) and B4 (§6 below, closed as measured). Next: Phase C, then T1 and DeepSeek V4.1-Flash.

## 6. Other packs: IQ3_S and the 256-expert Coder (B4, queue283-284, 2026-12-11)

Both packs were converted with the B1b converter (`fa47f30e`; IQ2_S dequant added there). The device runs routed experts as BFP4,
as for Q2_0. MTP-4, 131K, lane off, 1,350 MHz. Evidence: `probes/p1/ql/b4i/` (IQ3_S) and `probes/p1/ql/b4c/` (Coder).

| pack | experts | G7 | Ref A' hard (bound 15) | 13 records x 2 | output tok/s 1K / 4K / 32K | prompt tok/s 1K / 4K / 32K |
| --- | --- | ---: | ---: | --- | --- | --- |
| Q2_0 (A3/A4, queue272 speed) | 512 | 49/50 | 11 | identical | 232.0 / 267.5 / 227.8 | 8,032 / 14,132 / 12,377 |
| IQ3_S (`lab-weights/iq3_s-3973bdbd2b10`) | 512 | **50/50** | **22** | identical | 254.5 / 250.2 / 230.4 | 8,013 / 14,179 / 12,370 |
| Coder IQ1_M (`lab-weights/iq1_m-d0b5b7b37003`) | 256 (MTP 512) | **50/50** | **30** (json record fails) | identical | 242.2 / 247.6 / 235.5 | 8,784 / 14,923 / 12,884 |
| Coder at a 50% expert budget (coder profile, 64% hit rate) | 256 | - | - | - | 85.7 / 91.1 / 75.3 | 1,570 / 3,691 / 3,465 |

- **Both packs run correctly in the engine sense.**
  - Streams repeat bit-identically.
  - The Coder loads with `experts=256(mtp=512) top_k=10`, and its slot read-back is 4704/4704. This is B1b's runtime E on a real
    model.
  - G7 is 50/50 for both.
- **Both exceed the B4 plan's Ref A' bound.**
  - Ref A' compares the device with a CPU forward of each pack's own dequantized values.
  - The IQ packs' experts, at about 3.5 bits, lose more to BFP4 than Q2_0's 2-bit values do. That is the likely cause for IQ3_S:
    margins with a median of 0.40 nats, two above 0.8, none at the first token.
  - The Coder also has two first-token mismatches with large margins: json 3.35 nats, document 1.32. The first token comes from
    the prefill's last logits, so a 256-expert prefill path is not ruled out. pf-check moe-full covered E = 256 only with
    K = 8 and the sharded router.
  - **queue285 rules out the prefill MoE layer** (`probes/p1/ql/b4p/`). pf-check moe-full at E = 256, K = 10 passes on the sharded
    router (T 4096 and 2048) and on the unsharded one at V = 2228 of 4096 and V = 85 of 2048, the Coder records' lengths: max rel
    1.1e-2 (BF16 SwiGLU) / 3.3e-2 (FP8), route rows exact, partials right.
  - **Attribution: precision (routed experts requantized to BFP4), not a bug.** `tt/ref/lab_emu.py` reruns Ref A' with the
    device's roundings; it gained pruned-pack support and a `pfswi` switch for the prefill FP8 SwiGLU. Hard mismatches over the
    13 records:

    | run | IQ3_S emu vs ref | IQ3_S device = emu | Coder emu vs ref | Coder device = emu |
    | --- | ---: | ---: | ---: | ---: |
    | BFP4 expert values only | 23 | 97.1% | 25 | 97.4% |
    | all serving roundings | 19 | 98.1% | 29 | 98.3% |
    | + BFP8 experts in layers 0-7, 24-31 | 21 | - | 17 | - |
    | + BFP8 experts in all 48 layers | 5 | - | 6 | - |

    - IQ3_S: the BFP4 expert values alone reproduce the gap. 14 of the device's 22 mismatches come back token for token.
    - Coder: BFP4 experts reproduce the document record's first token exactly. The json one is a fragile prefill position: adding
      the prefill FP8 SwiGLU moves the emulation toward the device.
    - With BFP8 experts in every layer, both first tokens match the reference. Together with queue285, there is no sign of a
      256-expert bug.
  - **Options and their cost:** a BFP8 expert costs 614,400 B more per chip, and about 63 us per BFP8 layer per R = 5 round
    (A3 study).
    - Coder, all layers BFP8: +7.55 GB a chip. It fits (about the Q2_0 pack's footprint) and emulates to hard 6.
    - IQ3_S, all layers BFP8: +15.1 GB a chip, about 38 GB. It does not fit without the host tier. 16 layers alone gave no gain.
    - Either needs BFP8 routed-expert firmware in all three images. The A3 study estimated 300-400 lines; batch_mtp has 544 B
      left, and the speed cost is about 3 ms a round.
- **Closed as measured (owner, 2026-12-11).** Both packs run and are reported with their Ref A' numbers above. The gap is the
  BFP4 expert format that Q2_0 also uses, and G7 is 50/50 for both. BFP8 routed experts (Coder all-layer fits; IQ3_S needs the host
  tier) stay an open option for a later milestone.
- Speed at 100% matches Q2_0, since the device experts are the same size. The Coder's prompt is 6-9% faster with half the
  experts.
- The coder profile's 50% budget hits only 64% of picks on these code-review prompts; the Q2_0 pack at 50% hits 85%.
- The Coder gate script's final verdict step read the IQ3_S paths and crashed. The numbers above come from the result files.


## 7. Several users and prefix reuse (Phase C1, queue286-291, 2026-12-12)

Plan: `strata-data/handoff/2026-12-11/c-plan.md` (owner-approved 2026-12-12; the multi/rid engine dialect). Code: C API v2 and engine
shell multi mode `a2dd9c56`, tools `676b2b1d`, `e917e7a4`, `a6accd2c`. Q2_0, MTP-4, BF16 router, BFP8 shared expert, HiFi2,
1,350 MHz, 131K context unless stated. Evidence: `probes/p1/ql/c1s0/` .. `ql/c1c/`.

**How it runs.**
- With `"parallel": N` in the run config, the server passes `--batch N`. The engine runs N tt-lab user slots and answers
  `READY <ctx> stop multi=N`.
- Requests carry `rid=K`. The C library queues requests beyond N. It admits arrivals that come within 15 ms together, so tt-lab can
  pack their prefill, and each round runs every active slot (`strata_lab_step`).
- tt-lab's GDDR6 prefix cache (`--lab-prefix-slots -1`, auto) restores the longest cached exact prefix of at least 16 tokens. A request
  that ends normally saves its prompt and reply.
- Without `parallel`, nothing changes except `RESUME` and DONE's `reused`, which become real when the prefix cache is on.

**Gates (all pass):**

| gate | result |
| --- | --- |
| C1-0 device checks at 10..32 rows (queue286) | bm-check 83 PASS; cache-unit PASS; warm == cold bit-exact at 2K / 8K / 32K |
| C1-1 one user, prefix off (queue289) | 13/13 records == A4; 8,016 / 231.8, 14,122 / 267.3, 12,377 / 227.6 tok/s at 1K / 4K / 32K (99.9%) |
| C1-2 concurrency (queue289) | 4 and 8 users: repeat identical; Ref A' hard 10 / 11 (one user: 11); 8 of 13 streams equal the one-user ones |
| C1-3 G7, 8 requests in flight | 50/50 |
| C1-4 prefix reuse | P + S after P == P + S read cold at 4,096 / 8,192 / 32,768 / 126,976; reused == P |
| C1-5 unmodified server (queue290) | G9 phases (serve, kill, idle) pass with one user and with 8; 8 streams, cancel (one client hangs up), 12 requests queued over 8 slots, graceful stop: pass |
| C1-7 262K (queue290) | users 1: 259,944-token prompt 9,656 tok/s, output 206.8 tok/s; users 4 x 262K: four requests at once, one of them 259,943 tokens: pass |
| C1-8 | 0 AER; peak 63.7 C |

**Prefix reuse, first token (one user):**

| prompt prefix | cold | warm |
| ---: | ---: | ---: |
| 4,096 | 0.364 s | 0.102 s |
| 8,192 | 0.657 s | 0.103 s |
| 32,768 | 2.660 s | 0.125 s |
| 126,976 | 11.677 s | 0.191 s |

The warm requests restore a 4,096..126,976-token prefix and read 200 new tokens. Equal tokens were checked up to EOS, 22 tokens on
both sides. A conversation continuation (the prefix plus the first reply plus new text) is reported, not gated: the reply's KV comes
from decode rounds on one side and from the prefill on the other. It also matched, 22/22. It reused the prompt plus the reply when the
reply's last MTP round stopped at the reply's end; otherwise it reused the prompt only, because tt-lab cannot roll a saved state back.

**Throughput through the server (C1-6, reported):** 256 greedy tokens per request, prompts of about 1K / 4K tokens, all requests sent
at once (`tt/tools/multi_e2e.py` sweep).

| server | clients | 1K: total tok/s | 1K: per request | 1K: first token | 4K: total tok/s | 4K: per request | 4K: first token (max) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| one at a time | 1 | 231.2 | 259.4 | 0.12 s | 240.7 | 327.1 | 0.28 s |
| 8 user slots | 1 | 230.3 | 259.1 | 0.13 s | 224.1 | 298.2 | 0.29 s |
| 8 user slots | 2 | 316.7 | 192.1 | 0.26 s | 232.0 | 191.0 | 0.74 s |
| 8 user slots | 4 | 407.4 | 133.1 | 0.50 s | 310.3 | 145.6 | 1.40 s |
| 8 user slots | 8 | 515.7 | 94.7 | 0.99 s | 381.4 | 96.0 | 2.82 s |

- Eight users give 2.2x the output of one at 1K prompts and 1.6x at 4K. A request alone on the 8-slot engine runs at the one-user speed.
- Reference only (`docs/BATCHING.md`): Strata on four GPUs with IQ3_S, 8 concurrent requests, 360 tok/s in total.
- Everyone's first token waits for the whole admission. Requests that arrive together are read before any of them decodes.

**Batch rows are not position-free (tt-lab's own, queue287-288).**
- With one prompt in every row (`qwen38-bm-run`), rows differ from B = 3 on. tt-lab upstream 719936ff does the same.
- Rows are deterministic per schedule. Users u and u + B/2 match.
- A request's tokens can therefore depend on the requests running beside it, as Strata's GPU batches do by default.
- The Ref A' and G7 results above show no quality cost.

**GDDR6 per chip (131K context, all experts resident):**

| users | weights + user state | prefix pool |
| ---: | ---: | ---: |
| 1 | 22,550 MiB | 8,602 MiB (45 snapshots, 7,580 pages = 970K tokens) |
| 4 | 25,940 MiB | 5,211 MiB (27 snapshots, 4,600 pages) |
| 8 | 30,461 MiB | 691 MiB (4 snapshots, 597 pages) |
| 4 at 262K | 30,148 MiB | 5 snapshots, 891 pages |

**Limits.**
- SAVE / RESTORE are still refused. The server sends them only to a one-user engine (C2 adds them).
- In multi mode the server routes neither `RESUME` nor logprobs per request.
- The prefix cache lives in GDDR6 only. Host-RAM and SSD tiers are C2.
- A long prompt stops the decoding users while it is read; the stall is measured below; C3 (section 9) cuts it to under 0.9 s.

**The stall while a long prompt is read (queue291, `tt/tools/stall_check.py`, reported).** Three users decode on a 4-slot engine
(a token every 22 ms each, the largest gap before), then a long prompt arrives. Every decoding user stops for the whole read:

| new prompt | its first token | decoding users' largest gap |
| ---: | ---: | ---: |
| 4,096 | 0.29 s | 0.28 s |
| 32,768 | 2.56 s | 2.55 s |
| 126,976 | 11.52 s | 11.52 s |

Strata's GPU engine decodes its slots between a long prompt's chunks (`docs/BATCHING.md`). Doing the same here is C3 (a decode round
between Track 3 chunks costs two image switches, up to about 41 ms each).

## 8. Prefix tiers in host RAM and on SSD (Phase C2, from 2026-12-12)

Plan: `strata-data/handoff/2026-12-12/c2-plan.md` (owner-approved 2026-12-12; device-writable pins up to 64 MiB a chip for the probe;
tiers RAM 64 GiB, SSD 256 GiB).

**C2-0: the paths, measured (queue294, `probes/p1/ql/c20/`, b44477c4; every byte checked; 0 AER / IOMMU):**

| path | a chip | four chips |
| --- | ---: | ---: |
| host -> GDDR6, write-combined BAR4 writes (`bench-hostread --dram-bar-mib`) | 5.3-5.7 GB/s | 21.1 GB/s |
| GDDR6 -> host, streaming reads through BAR4 | 1.4-1.7 GB/s | 6.65 GB/s |
| device -> pinned writable host buffer, firmware mode 3 (`--bulk-mib 64`, 4 or 16 cores, 8 x 16 KiB in flight) | 7.36 GB/s | 29.4 GB/s |
| the same from 1 core, 15 writes in flight | 7.26 GB/s | 29.0 GB/s |
| host RAM -> device, device pulls (B0, for comparison) | 7.16 GB/s | 28.6 GB/s |
| NVMe, O_DIRECT, a 4 GiB file (CPU) | write 4.1 GB/s, read 5.4 GB/s | |

- Device writes into host memory reach the Gen4 x4 link's rate, the same as device pulls. The stepwise pins (2 -> 16 -> 64 MiB a
  chip) all passed.
- The plan's rule picks host BAR4 reads for the first version, since they pass 1 GB/s a chip, and needs no firmware change. A 128K
  prefix is about 1 GiB a chip: about 0.6 s to spill, about 0.2 s to write back.
- Device writes would spill 4x faster, if the spill time shows up on a request's path.

**C2-1: the host-RAM tier (code 4f7c830d, review fixes e24b7b84; queue295-297, `probes/p1/ql/c21*`).**
- **How it works.** Entries the GDDR6 cache evicts are copied, before the device overwrites them, into anonymous host RAM through
  the host's BAR4 path. The bytes are the cache firmware's own layout: GDN state and conv, QSA tails, PLE history, H_res, KV and idx_k
  pages. The tier is bounded at 64 GiB, LRU, and keeps entries of at least 2,048 tokens.
- **Write-back.** On admission, a RAM entry that beats the GDDR6 match by 256 tokens or more is written back into a slot that
  `prepare_save` plans, then restored as usual.
- **Options.** `--lab-prefix-ram-mib`, `--lab-prefix-spill-min`; C API v3.

| gate | result |
| --- | --- |
| C2-1a, restore from RAM is lossless (queue297) | GDDR6 cut to 4 snapshot slots, four fillers evict P before R2. R2 restored from RAM equals R2 read cold, token for token, with reused == P, at 4,096 / 8,192 / 32,768 / 126,976; written back from RAM at every length |
| C2-1b, first token at 126,976 | **0.47 s** from RAM (GDDR6 hit 0.19 s, cold 11.67 s) |
| C2-1c, 4 users while entries spill (queue295) | 40 entries kept in RAM during the run; the 13 records' streams equal C1 gate A's 4-user streams, repeat identical |
| C2-4, regression (queue295) | 13/13 records == A4 (one user, prefix off); speed with the prefix cache and RAM tier on: 8,039 / 231.8, 14,157 / 267.1, 12,393 / 227.1 tok/s (99.7-99.9%) |

**Transfer times (four chips, 126,976-token entry, 3.94 GiB):**
- write back from RAM: 214 ms (18.4 GB/s);
- spill to RAM: 1.47 s (2.7 GB/s). The pages are scattered, so the copy reads many blocks of about 125 KB a channel; the BAR4 bench
  reached 6.65 GB/s with 64 MiB blocks.
- The spill happens inside another request's save. The device-write path of C2-0 (7.36 GB/s a chip) would cut it to about 0.15 s,
  if needed.

queue295's prefix_check run failed: its fillers used token ids past the vocabulary (tool bug, fixed in 2a9b9277). In queue296, two
fillers left P in GDDR6 at 32K and 127K (exact, but restored from GDDR6); queue297 used four. Peak 59.3 C, 0 AER.

**C2-2: the SSD tier (code b134d95b; queue298, `probes/p1/ql/c22/`).**
- **How it works.** Entries the RAM tier lets go (LRU), or that never fit it, become files in one directory: 4 KiB-aligned parts,
  O_DIRECT, a 64 MiB staging buffer. Each file carries a model and layout fingerprint and is refused under another model or layout.
  The tier is LRU within 256 GiB.
- **A hit.** The file is read back and deleted, then written back into GDDR6.
- **Housekeeping.** The directory's `*.q38pfx` files are removed at start and at shutdown.
- **Options.** `--lab-prefix-ssd-mib`, `--lab-prefix-ssd-dir` (default `$STRATA_DATA/prefix-cache`).

| gate | result |
| --- | --- |
| C2-2, restore from SSD is lossless (RAM tier 1 MiB, so every entry goes straight to SSD) | R2 equals R2 read cold, token for token, with reused == P, at 4,096 / 8,192 / 32,768 / 126,976; read back from SSD and written back at every length |
| first token at 126,976 from SSD | **2.43 s** (RAM 0.47 s, GDDR6 0.19 s, cold 11.68 s) |
| files left after the engine quit | 0 |

- Store to SSD: a 4K entry (237 MiB) in about 75 ms, an 8K entry in about 110 ms.
- Read back: 3.94 GiB in 1.93 s (2.0 GB/s, single-threaded through one staging buffer; NVMe reads 5.4 GB/s by dd). Parallel reads
  per chip blob would bring it near 0.8 s.

**C2-3: SAVE / RESTORE session files (code 5c51598c, 393dc945, bb07bb4d; queue299-300, `probes/p1/ql/c23*`).**
- **What a session file holds.** Two entries:
  - the longest prefix-cache entry that is a prefix of the last request's prompt plus the tokens its client got (the conversation's
    end state);
  - the entry at the end of that request's prompt (the turn checkpoint), when it differs.
- **How SAVE writes it.** The prefix-file format, to `path.tmp-<pid>`, fdatasync, rename, folder fsync. It refuses (`SERR storage`)
  below the file plus `--session-min-free-mib` (default 4096).
- **How RESTORE loads it.** RESTORE puts the entries into the GDDR6 prefix cache, so the next turn that continues the conversation
  restores it.
- **Answers.** `SAVED|RESTORED <tokens> <bytes> <ms>`, or `SERR <invalid|storage|io> <published> <why>`, or FATAL when the device state
  is unknown. One-user engines only, as the server sends them.

| gate | result |
| --- | --- |
| SAVE in one process, RESTORE in a fresh one (queue300) | the continuation P + reply + S is equal token for token, with equal reuse, at 4,096 / 32,768 / 126,976 |
| the server's slot API across engine restarts (queue299, session_e2e) | turn 1 (8,574-token prompt) then `/slots/0?action=save` (785 MB, 0.78 s); a new server restores (0.40 s) and turn 2 reuses all 8,606 tokens (0.22 s against 0.75 s on a fresh server without the restore, same answer) |

**Session sizes and times, four chips:**

| conversation | file | save | restore |
| --- | ---: | ---: | ---: |
| 4K | 249 MB | 0.27 s | 0.14 s |
| 32K | 2.31 GB | 2.30 s | 1.17 s |
| 127K | 4.13 GB | 4.08 s | 2.08 s |

In multi-user mode the server answers 501 to the slot API, its own rule, so the serving default (4 users) does not use session files.
queue299's SAVE refused at 4K and 127K: when the end state and the turn checkpoint were the same entry, the export skipped both
(fixed in bb07bb4d).

**C2 in short.** A long conversation is no longer read again once it leaves GDDR6. First token at 126,976 tokens:

| restored from | first token |
| --- | ---: |
| GDDR6 | 0.19 s |
| RAM | 0.47 s |
| SSD | 2.43 s |
| a session file (2.1 s restore, then the turn) | about 2.3 s |
| cold | 11.7 s |

## 9. Decode rounds between a long prompt's segments (Phase C3, 2026-12-13)

Plan: `strata-data/handoff/2026-12-13/c3-plan.md` (owner-approved 2026-12-13). Section 7 measured the problem: while tt-lab reads a
new prompt, every other user waits for the whole read (11.5 s at 126,976 tokens; normal gap 22 ms).

**How it works (code 68badcca, f6c68d0a, 6858326b; off by default).**
- When other users are decoding, an admission reads a long Track 3 suffix in segments: `prefill_segment` tokens (8,192 in the
  gates), then 4,096-token pieces once a segment plus 4,096 or less is left, until 8,192 or fewer remain. The last part keeps the
  old path: the head, the overhang rule, sampling.
- Segment boundaries are 4,096 multiples from the suffix's start, so the chunks are the ones one read would make. Between two
  segments the state stays in DRAM, as after a prefix restore.
- After each segment, `on_interleave` runs `interleave_rounds` (2) decode rounds for the other users (`step_others`). The C API sends
  their tokens at once. A request that ends in such a round (stop id, max_new) ends at once.
- A single user, or `prefill_segment = 0`, keeps the one-read path.
- Options: `--lab-prefill-segment N`, `--lab-interleave-rounds R` (shell and `make_run_config.py`); C API v3 `prefill_segment`,
  `interleave_rounds`.

**Gates.** 4-slot engine, Q2_0, 131K context, prefix cache on (the gates ran without the RAM / SSD tiers), segment 8,192, 2 rounds.
`tt/tools/stall_check.py`: three users decode, then a long prompt arrives. Results from queue304 (`probes/p1/ql/c3c/`, 6858326b);
"off" and "solo" are queue302's (`ql/c3/`).

| gate | 32,768 | 126,976 |
| --- | --- | --- |
| C3-1, the long prompt's first token equals its first token read alone | 303 == 303 | 193197 == 193197 |
| C3-1, its prompt-end snapshot: P + 200 restored from it equals P + 200 cold (22 tokens), reused == P | equal | equal |
| C3-2, the decoding users' largest gap (bar 1.0 s) | **0.705 s** (off 2.549 s) | **0.866 s** (off 11.515 s) |
| C3-3, the long prompt's first token (bar 1.25x) | 2.662 s, off 2.554 s (**1.04x**) | 12.019 s, off 11.510 s (**1.04x**) |
| segments read between rounds | 3 | 15 |

| gate (queue302, `ql/c3/`, 68badcca) | result |
| --- | --- |
| C3-4, the 13 records with 4 users, interleave on | repeat identical; Ref A' hard 10 (bar 15); JSON passes |
| C3-4, one user, interleave on | 13/13 == A4; 1K 8,000 / 231.8, 4K 14,137 / 267.2, 32K 12,385 / 227.1 tok/s (99.7-99.9%) |
| C3-5, safety (queue302-304) | 0 AER / IOMMU lines; peak 59.1 C, 0 thermal trips |

- Neither the records nor the one-user runs enter the segment loop (no interleave line in their engine logs), so the C3-4 results
  hold for the later fixes, which change only that loop and the hook.
- **Time per segment (126,976):** an 8,192-token segment takes 556 ms at the start and 832 ms past 100K, since attention grows with
  the position. Two rounds for three users take 28-33 ms. The largest gap is the longest segment plus its image switches.
- **Cost:** +0.1 s at 32K and +0.5 s at 127K for the long prompt (1.04x). The plan's estimate was 1.2x; the rounds cost less than
  estimated.

**Fixes found by the gates.**
- queue302 (68badcca): 127K gap 1.29 s (FAIL). The suffix's last 12,288 tokens were read in one piece. f6c68d0a reads the tail in
  4,096-token pieces too.
- queue303 (f6c68d0a): users 1 and 2 had a 0.868 s gap. User 3 reached its stop id during the read, and its end was held to the
  admission's end: its client saw a 3.86 s gap (FAIL). 6858326b ends such a request at once.

**In the serving default from 2026-12-13 (owner).** `probes/p1/pg-config.txt` names
`run-configs/t2-qwen-pack-lab-bm-mtp4-bf16rtr-bfp8sh-hifi2-p4-pfx-tiers-c3.json`: the C2 tiers config plus `--lab-prefill-segment 8192
--lab-interleave-rounds 2`, library 6858326b (a copy in `build/serve-c3-6858326b`). Smoke (queue305, `ql/c3s/`): PASS.
- The Ethernet ring check passed, and the start-up replay matched before serving.
- `server_e2e` serve passed.
- `multi_e2e` with 4 clients: 393 tok/s in total at 1K prompts; cancel isolation and 6 requests over 4 slots passed.
- Both tiers were reported (64 GiB / 256 GiB).
- On the serving config, stall_check at 126,976: the largest gap was 0.884 s over 15 segments. The first token came after 12.16 s,
  equal to the solo read, and P + 200 was equal, with reused == P.
- 0 AER.
