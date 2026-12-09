# DeepSeek V4.1-Flash on T2: a fit study (draft, 2026-12-06)

A paper study. No device runs and no tree edits. It asks what fits where on T2 (QuietBox 2: 4 Blackhole chips on 2 p300c cards, one
ring) for each pack, how many bytes a decoded token pulls from the host, and what bounds decode and prompt speed.

Kinds of numbers:
- **measured**: measured on T2 or by Strata, with the source;
- **derived**: my arithmetic from cited constants;
- **assumed**: an assumption; I say so.

Every bound below is a bandwidth or FLOP ceiling with perfect overlap, not a prediction.

Sources:
- Strata: `docs/DEEPSEEK41.md` (cited `DS41:n`), `src/dsv41/*` (`ds4_*:n`), `strata_control/dsv41_fit.py` (`fit:n`), `data/dsv41/`.
- Ours: `docs/recon/2026-11-11-models.md` (`recon:n`), `docs/tt/host-t2.md` (`host-t2:n`), `docs/tt/qb2-regen-lessons.md`, `docs/incidents/2026-12-02.md`.
- Tenstorrent's DeepSeek work: branch `origin/ssinghal/dsv4p1-release-0.25.0` of `strata-deps/tt-metal`, read with `git show`. `R:` is
  `models/demos/blackhole/deepseek_v41_flash/` and `S:` is `docs/superpowers/specs/` on that branch.

## 0. Summary

- **Device DRAM on T2 (measured):** 34.18 GB (31.83 GiB) of allocatable DRAM per chip, 136.7 GB for the four. After the dense weights
  (about 8.8 GB in bfp8_b), the KV and an assumed 3 GB per chip for traces and workspace, about **115 GB is left for routed experts**.
- **No 2-bit or MXFP4 matmul format on Blackhole today.**
  - MXFP4 exists in the tree only for Quasar (`tt_metal/api/tt-metalium/tensor/tensor_types.hpp:33-38`; `api/compute/matmul.h:125-133`).
  - Bfp2_b exists in the LLK (`tt-llk/tt_llk_blackhole/common/inc/cpack_common.h:212`) but has no ttnn dtype. It is 2 bits per value
    with one exponent per 16 values, which is near-ternary.
  - So there are two paths:
    - **A**, the routed experts as bfp4_b (existing kernels; 19.91 MB an expert, `recon:66`). Every 2-bit set then costs the same
      device bytes, and only its quality differs.
    - **B**, the packs' own 2-bit codes kept on the device, decoded by a new Tensix kernel. No such kernel exists in tt-metal, and its
      speed is unknown.
- **Fits** (32K context; the full tables are in §2.4):

  | set | A (bfp4_b): experts on device | B (native codes): experts on device |
  |---|---|---|
  | 1.75 / 2.00 / 2.25 | 5,810 of 15,360 (38%) each | 15,360 (100%, 1.1 GB spare) / 13,454 (88%) / 11,921 (78%) |
  | Coder (192 experts a layer) | 5,810 of 7,680 (76%) | 7,680 (100%), about 50 GB spare |
  | UD-Q8 (508 GB, MXFP4 experts) | as A, a lossy conversion | not possible (no MXFP4 on Blackhole) |

- **Decode bounds** (batch 1, 6 experts, no drafter; Q-L B0 measured **28.65 GB/s** across all four links at once, [expert-tier-lab.md](expert-tier-lab.md) §1, so the 4-link figures apply and the 1-link fallback 4.6 / 51 / 27 tok/s does not):
  - A on any official set: **18.5 tok/s** at 28.65 GB/s (4 x 7.16 GB/s, measured in B0). Limit: PCIe.
  - B 1.75, 2.00 and the Coder: **about 140 tok/s**. Limit: the dense weights' DRAM stream (2.2 GB per chip a token).
  - B 2.25: **about 140 tok/s** with four links.
  - The Coder on A: **110 tok/s** with four links.
  - For scale, Strata on 4 x R9700: 48 tok/s on 2.00, 80 on 2.25, 59 on the Coder (DS41:64-65, :88-89).
- **The Strata way** (the CPU computes the cold experts from RAM in 2-bit form, §3.1) on the same 5,810-expert placement: about
  **30-34 ms of cold work a token, a 29-33 tok/s ceiling**.
  - Rate: Strata's IQ2_XXS rows scale to about 19-26 GB/s of weights on the 9700X. They are compute-bound, below the measured ~40 GB/s
    of DDR5. That is about 0.39 ms an expert.
  - On the numbers it is T2's fastest cold path: about 1.8x four aggregated links.
  - It reads 0.67 GB a token from RAM and needs 193 GB, which fits.
  - **Allowed (owner, 2026-12-06):** CPU expert compute is allowed where measurements choose it (`CLAUDE.md` "Goal"). B3-0
    ([expert-tier-lab.md](expert-tier-lab.md) §4.3) later measured concurrent DDR5 contention on Qwen Q2_0 experts: 4-chip pulls + CPU
    lane reach ~48 GB/s total, cutting the CPU lane by 33% and pulls by 7-11%.
  - Agreed with [strata-techniques.md](strata-techniques.md) §2.3.
- **Prompt bounds:** about 1,000-2,200 tok/s compute-bound (a scaling of Qwen's present T2 prefill efficiency), wherever the host tier
  holds few experts. A is PCIe-bound below about 8K tokens: about 620 tok/s at 4K with four links.
- **Resolved and open unknowns:**
  - *Resolved (Q-L B0):* the four PCIe links add up to **28.65 GB/s** (7.16 GB/s a chip, [expert-tier-lab.md](expert-tier-lab.md) §1).
  - *Partly resolved (Q-L §1.7):* read-only anonymous `MADV_HUGEPAGE` pins worked up to **4 x 16 GiB (64 GiB total)** above 4 GiB IOVA
    at **28.64 GB/s**, 0 AER ([expert-tier-lab.md](expert-tier-lab.md) §1.7), covering Path B (16-33 GB) and Coder Path A (37 GB);
    full Path A's 190 GB remains unmeasured.
  - *Open:* the speed of a codebook-decode kernel on Tensix (path B);
  - *Open:* the profiles' hit rates on real traffic (the numbers here are in-sample);
  - *Open:* the quality of re-quantizing to bfp4_b (path A).

## 1. The architecture, per layer

| part | what it is | source |
|---|---|---|
| size | 40 layers, hidden 5120, vocab 129,280; 763.2B parameters (routed experts 543.6B, Engram 196.6B, drafter 13.6B), 16.13B active a token | `recon:53`; `fit:34` |
| layer order | Engram (layers 1 and 14), mHC mix, attention, mHC, MoE | `ds4_model.cu:5-14` |
| attention | MQA: 64 query heads of 512 (rope 64), one shared K = V latent row a token; q low-rank 1280; grouped output (o_lora 1024 x 8 groups); a 128-token sliding window plus up to 512 compressed rows picked by an indexer (index head dim 128); a learned sink per head | `ds4_model.cu:8-10`; `ds4_attn_split.cuh:4`; `ds4_model.cu:2660`; `recon:55-56`; `R:tt/attention.py:4-17` |
| compression | ratios 0, 0, 2 x 18, 1 x 20; only layers 2, 8, 14 and 20 store latents, the others read them; index keys from 2, 8, 14, 20, 24, 28, 32, 36 | `recon:56`; `R:PAGED_PREFILL_APC_DESIGN.md:599-601` |
| cache (Strata) | window ring FP8, 528 B a row, a fixed 128 rows a layer; compressed KV FP4, 288 B a row; index keys FP4, 80 B a row; `ctx/ratio + 1` rows a source layer. About 920 B a token (derived; recon says about 890) | `ds4_kernels.cuh:20-33`; `ds4_model.cu:2907, 5141` |
| cache (TT plan) | "lean": fp8 latents 1,280 B + bfp8 index keys 340 B = 1,620 B a token, plus 5 MiB of window rings a user; 3,200 B a token in bf16 | `S:2026-10-02-dsv41-kv-paged-capacity-design.md:13-14, 53-58` |
| mHC | 4 streams: the residual is 4 x 5120 fp32 a token; two mixes a layer, (2 + hc) x hc values each, 20 Sinkhorn iterations | `ds4_model.cu:3194, 5095-5098, 11419-11423`; `recon:57`; `R:tt/mhc.py:16-17` |
| MoE | 384 routed experts, top 6, plus 1 shared; intermediate 2304, so 35.4M parameters an expert (3 x 5120 x 2304, derived); scores sqrt(softplus(logit)); the bias is used for selection only; weights renormalized and x 1.5 | `ds4_model.cu:12`; `ds4_kernels.cuh:99-101`; `recon:54`; `R:configs/deepseek_v41_flash.yaml:7-20` |
| Engram | layers 1 and 14, 24 rows a layer a token (48 a token): (max n-gram - 1) x 8 heads, rows of 256 values. Tables of 110.6 GB (IQ4_NL, 144 B a row) or 202.8 GB (MXFP8, 264 B a row) | `ds4_model.cu:6, 7820, 7877-7890`; `fit:32, 60`; `recon:57-58`; `R:tt/engram.py:149` |
| drafter | DSpark, not MTP: 3 blocks of 128 experts top-3, block size 5, window attention only; acceptance 31-32% of 5 drafts a round (measured by Strata); 8 GB as Q8_0 | `ds4_model.cu:1208-1211, 2889`; `ds4_model.hpp:56, 155-161`; `R:tt/mtp.py:4-7, 44-46`; DS41:30, 40 |
| context | 1,048,576 native; Strata has tested up to 256K | DS41:112-114 |

## 2. Memory

### 2.1 T2's memories
- **Device DRAM: 34,178,731,008 B a chip (31.83 GiB), measured.** That is the allocator's total on T2: 8 banks of 4,272,341,376 B
  (`strata-data/probes/t2-c5-acceptance-2.out`, event `dram_after_captures`, 2026-12-01). Tenstorrent's DeepSeek notes give
  31.2 GiB allocatable on a Galaxy Blackhole chip, with a 700 MB trace region carved out (`S:...capacity-design.md:8-10`).
- **Device DRAM bandwidth:**
  - about 384 GB/s a chip, measured by our resident decode (48 GB/s a bank, `docs/tt/prefill-rp1-slab-moe.md:90`);
  - 511.6 GB/s measured by Tenstorrent's roofline test (`R:tests/prefill_roofline_v2.py:5`).
  - The bounds below use 384.
- **Host link: 7.16-7.2 GB/s a chip, 28.65 GB/s over four chips at once, measured.** Tensix cores read pinned anonymous host memory over
  each chip's PCIe Gen4 x4 (`host-t2:23-32`; Q-L B0, queue244, [expert-tier-lab.md](expert-tier-lab.md) §1: 7.16 GB/s on 1 chip and
  **28.65 GB/s** across all four chips simultaneously, 1 core saturating each chip, 2 MiB THP low window, 0 AER).
- **Host RAM:** 249 GB (Ryzen 7 9700X, 8 cores) (`host-t2:3-4`).
- **NVMe:** one WD Blue SN5000 4 TB on Gen4 x4, 1.7 TB free (sysfs and df on 2026-12-06). Its read speed was not measured here.

### 2.2 What the device can hold an expert as
- **bfp4_b** (path A): 19.91 MB an expert, 305.8 GB for all 15,360 (`recon:66`). This is the format our Qwen experts use (67.95 GB on
  T2, `docs/tt/budget.md:9`). It is a re-quantization of every source, so its quality must be measured:
  - from the GSQ 2-bit codes, the codes' values are rounded to bfp4's 16-value blocks;
  - from the original MXFP4, a 16-value block whose largest value is 4 or 6 times its scale loses the 0.5 and 1.5 steps (derived from
    the two formats).
  The Coder plus bfp8 dense would fit one 8-chip tray but not T2 (`recon:67-68`).
- **Native codes** (path B): the 1.75 / 2.00 / 2.25 sets average 7.46 / 8.60 / 9.70 MB an expert (`fit:65, 70, 74` divided by 15,360;
  the Coder 8.60 MB, `fit:91`).
  - Each set mixes IQ types per tensor and layer: the 2.00 set runs IQ1_S..IQ3_XXS, about 1.94 bpw (`recon:62`).
  - An all-IQ2_XXS expert would be 9.12 MB (derived). This needs a Tensix kernel that decodes the lattice codebooks before the FPU matmul.
  - The lookup is a gather, which the SFPU does not do from L1, so the data-movement RISC-Vs would probably do it.
  - Whether that keeps up with a decode step (about 0.5 GB of codes a chip a token) is the first thing to measure.
- **MXFP4 / MXFP8:** Quasar only in this tree. **Bfp2_b:** about 2.5 bits a value, near-ternary; its quality is unknown and likely poor
  without retraining.

### 2.3 Dense weights, KV and the reserve
- **Dense** (attention, shared experts, head; the embedding stays on the host as Strata keeps it, `fit:41`): about 8.2 GiB = 8.8 GB in
  bfp8_b (`recon:68`). Tenstorrent's Galaxy build uses bfp8 attention too (`R:tt/attention.py:21`).
- **KV** (TT's lean layout, replicated on the 4 chips because attention is split by heads and the latent is shared, derived):
  - 0.23 GB at 32K, 0.87 GB at 131K, 6.8 GB at 1M;
  - window rings: 5 MiB a user a chip.
  - Strata's denser layout (about 920 B a token) would roughly halve these.
- **Reserve:** 3 GB a chip, an assumption, for traces, the prompt path's buffers and fragmentation. Qwen's 32K build leaves 12.5 GB a chip
  free after its captures (the same probe file). Tenstorrent plans 7 GiB a chip for KV, drafter and prefill at batch 16
  (`S:...capacity-design.md:10`).
- **Left for experts:** 136.7 - 12.0 - 8.8 - KV = **115.7 GB at 32K, 115.0 GB at 131K**, 109 GB at 1M.

### 2.4 Where each set goes

The device holds the most-used experts (§2.5); the rest sit in host RAM, pinned for device reads.

Engram placement:
- the official sets and the Coder share the IQ4_NL Engram (110.6 GB, `fit:60`), in host RAM where it fits;
- the UD-Q8 set's Engram is MXFP8, 202.8 GB (`fit:31-32`), and it goes to the NVMe.

Path A (bfp4_b experts), 32K context; 131K holds about 30 experts fewer:

| set | experts on device | in host RAM (bfp4_b) | Engram | RAM total | NVMe |
|---|---|---|---|---|---|
| 1.75, 2.00 or 2.25 | 5,810 (37.8%) | 9,550 = 190.1 GB | 110.6 GB: does not fit beside them, so on the NVMe | 190 GB + system | Engram 110.6 GB |
| Coder | 5,810 of 7,680 (75.7%) | 1,870 = 37.2 GB | 110.6 GB in RAM | 148 GB | - |
| UD-Q8 (MXFP4 converted to bfp4_b) | 5,810 | 190.1 GB | 202.8 GB on the NVMe | 190 GB | Engram 202.8 GB |

Path B (native codes), 32K context:

| set | experts on device | in host RAM | Engram | RAM total |
|---|---|---|---|---|
| 1.75 (114.56 GB) | all 15,360, 1.1 GB spare (0.5 GB at 131K); Strata counts on-card experts x 1.025 (`fit:140`), which would leave about 220 out | 0-2 GB | 110.6 GB | about 113 GB |
| 2.00 (132.07 GB) | 13,454 (87.6%) | 1,906 = 16.4 GB | 110.6 GB | 127 GB |
| 2.25 (149.06 GB) | 11,921 (77.6%) | 3,439 = 33.4 GB | 110.6 GB | 144 GB |
| Coder (66.04 GB) | all 7,680, about 50 GB spare (room for 1M context) | - | 110.6 GB | 111 GB |
| UD-Q8 | not possible on Blackhole | | | |

On the bfp8_b alternative for UD-Q8: 37.6 MB an expert, 577.6 GB in all (`recon:66`). It leaves about 460 GB for the host and the
NVMe, so most experts would be read from the disk every token. It is not a serving option on T2.

### 2.5 The hot-expert profile's hit rates

Strata ships three profiles: `data/dsv41/profile-2.00.bin` (also used for 1.75, `fit:70`), `-2.25.bin` and `-coder.bin`. Each is a bare
array of u32 counts, one row of n_exp a layer, with the drafter's rows after the 40 layers (`ds4_experts_rule.hpp:53-59`). The 384-expert
files hold 10,661,238 picks a layer, which is 1.78M tokens x 6. The Coder's holds 2,597,410, about 519K tokens x 5. No expert has a
count of 0.

The share of routed picks that land on the N experts with the most counts (global ranking over the 40 layers) was computed for this study
(`scratchpad/gdn/ds/profile_hits.py`, output `profile_hits.json`):

| N on device | 2.00 profile | 2.25 profile | Coder profile |
|---|---|---|---|
| 3,000 | 46.9% | 46.9% | 72.9% |
| 5,000 | 62.4% | 62.3% | 90.2% |
| 5,810 (path A) | **67.5%** | 67.4% | **94.5%** |
| 7,000 | 74.4% | 74.3% | 98.9% |
| 10,000 | 87.9% | 87.8% | |
| 11,921 (B 2.25) | | **94.0%** | |
| 13,454 (B 2.00) | **97.6%** | | |
| 15,000 | 99.8% | 99.8% | |

An equal share per layer gives nearly the same: the top 150 a layer (6,000 in all) covers 68.7%, the same as the global top 6,000, and the
top 64 a layer (2,560) covers 42.8%.

These rates are **in-sample**: the counts and the hits come from the same calibration text. Real traffic is lower. Strata's own evidence:
- On one R9700 with 2.00, misses fell from 15.4 to 1.5 a token when the whole set sat in RAM (`ds4_model.cu:6462-6463`).
- The engine reports `vram_hit` a token (`ds4_main.cpp:975`), which is the number to collect on real prompts.

## 3. Per-token host traffic in decode

A decoded token makes 40 x 6 = 240 routed picks (200 with `--experts 5`, `ds4_experts_rule.hpp:3-6`). The table below bounds the
pure-PCIe path where every miss crosses PCIe; §3.1 gives the CPU-lane path (allowed by the owner on 2026-12-06 where measurements
choose it, `CLAUDE.md` "Goal"). Q-L B0 measured **28.65 GB/s** across all four links at once ([expert-tier-lab.md](expert-tier-lab.md)
§1), so the 4-link column applies and the 7.2 GB/s single-link column is kept only as a historical comparison.

| set, path | misses a token (in-sample) | bytes from host a token | at 4 x 7.2 GB/s | at 7.2 GB/s |
|---|---|---|---|---|
| any official set, A | 78 | 1.55 GB | 53.9 ms (18.5 tok/s) | 216 ms (4.6 tok/s) |
| Coder, A | 13.2 | 263 MB | 9.1 ms (110 tok/s) | 36.5 ms (27 tok/s) |
| 2.00, B | 5.8 | 50 MB | 1.7 ms | 6.9 ms |
| 2.25, B | 14.4 | 140 MB | 4.9 ms | 19.4 ms (51 tok/s) |
| 1.75 or Coder, B | about 0 | 0 | - | - |
| Engram rows (every set) | 48 rows | 6.9 KB read (IQ4_NL; 12.7 KB MXFP8) and 24.6 KB of bf16 rows uploaded (`S:2026-10-02-dsv41-device-prefill-design.md:188`) | negligible | negligible |

The bandwidth at a target speed is host bytes a token x tok/s:
- A needs 31 GB/s for 20 tok/s, more than four links give.
- B 2.25 needs 7 GB/s for 50 tok/s: one link.
- B 2.00 needs 5 GB/s for 100 tok/s.

**Pinned uploads are off on T2** (`TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0`). A long-term pin of a private file mapping livelocked in
the driver (`docs/incidents/2026-12-02.md`). Because of that:
- The host tier cannot use tt-metal's pinned upload path. It has to be anonymous memory that the process wrote, pinned explicitly and
  read by device kernels, which is the path E1/E2 measured (`host-t2:7-21, 23-34`). Pin it from that memory, never from a view of the
  pack file.
- **Measured up to 64 GiB (Q-L §1.7, queue248; [expert-tier-lab.md](expert-tier-lab.md) §1.7):** read-only anonymous `MADV_HUGEPAGE`
  pins worked stepwise at 1, 4, and 16 GiB on one chip and **4 x 16 GiB (64 GiB total)** on all four chips at once, with IOVAs above
  4 GiB and across 4 GiB multiples, every word verified at **28.64 GB/s**, 0 AER.
- That covers B 2.00 (16 GB), B 2.25 (33 GB) and Coder A (37 GB). Path A's 190 GB remains unmeasured.
- Splitting each expert over the four chips (2304 = 4 x 576) spreads a miss over all four links (5.0 MB a chip of a 19.9 MB expert, qb2
  lessons L4; B0 measured 2.79 ms for a full 19.9 MB DeepSeek expert on one chip, giving ~0.70 ms split over all four). Only that layout
  uses the links' sum.

### 3.1 The Strata way: the CPU computes the cold experts

Strata does not move cold experts to the accelerator. Its CPU computes them from RAM, in the pack's own 2-bit form (DS41:11-17;
`ds4_model.cu:1223, 7969-7973`). **Allowed on T2 (owner, 2026-12-06):** CPU expert compute is permitted where measurements choose it
(`CLAUDE.md` "Goal"; lifted after this study's first draft).

**The host's memory (measured 2026-12-06).**
- 4 x 64 GB DDR5-5600 DIMMs (Crucial CT64G56C46U5), run at 3,600 MT/s (two per channel; udev's DMI records). Two channels at 3,600 MT/s
  give 57.6 GB/s peak (derived).
- A read test reached about **40 GB/s** (`scratchpad/gdn/ds/membw.py`, `membw.json`). It summed 1 GiB float32 arrays in 1-14 processes
  (24.4 GB/s with 1, 41.1 with 14), once, at nice 19, on cores 1-7 and 9-15, with other jobs possibly running. Treat it as a lower bound.

**The CPU lane's cost of an expert.**
- Memory alone would allow 0.215 ms for a 2.00-set expert at 40 GB/s (it averages 8.60 MB; 2.25: 9.70 MB, 0.24 ms; 1.75: 7.46 MB,
  0.19 ms).
- The dot is the limit. At one token the IQ rows wait for their codebook lookups, so they are compute-bound (`ds4_gg_cpu.cpp:88-90`;
  `ds4_model.cu:5869-5871`). Strata measured, in GB/s of weights at one token with its AVX-512 rows (`ds4_gg_cpu.cpp:189-192`):

  | CPU | IQ2_XXS | IQ2_XS | IQ1_M |
  |---|---|---|---|
  | Zen 5, Strix Halo, 16 threads | 44 | 48 | 36 |
  | Zen 4, Ryzen 5 7600, 6 threads | 19.7 | 24.2 | 17.6-18.2 |

  That is about 2.75-3.3 GB/s a core.
- **The 9700X (derived):** 7 engine cores (core 0 is the OS's) give about 19-23 GB/s of IQ2_XXS, or 22-26 GB/s with all 8. This is below
  the DDR5's ~40 GB/s.
  - 2.00 set: about **0.39 ms an expert** (0.33-0.45; its 8.60 MB average at the IQ2_XXS rate; the set's IQ1 types run slower).
  - 2.25 set: about 0.46 ms (9.70 MB at the IQ2_XS rate, about 21 GB/s).
  - 1.75 set: about 0.47 ms (7.46 MB at the IQ1_M rate, about 16 GB/s).
- The multi-token rows run 2.5-3.5x faster at 4 tokens (`ds4_gg_cpu.cpp:191`), which helps a DSpark verify window.
- Only a run of Strata's CPU lane on this host settles the number.
- A cross-check: Strata's one-R9700 Coder run (26 tok/s, 2,859 of 7,680 experts on the card, 5 picks a token, DS41:88-89) leaves about
  58 picks a token to the CPU at the profile's in-sample rate. That is about 1,500 experts a second, about 0.66 ms each, on a CPU the doc
  does not name.

**The two paths side by side.** Both use 5,810 experts on the device in bfp4_b, so h = 0.675 in-sample and 78 cold picks a token.

| | PCIe streaming (path A) | CPU lane (Strata's way) |
|---|---|---|
| bytes a token from host RAM | 78 x 19.91 MB = 1.55 GB (bfp4_b) | 78 x 8.60 MB = 0.67 GB (the 2.00 set's codes) |
| rate | 28.8 GB/s if the four links add up, 7.2 if not | about 19-26 GB/s of IQ2_XXS weights (compute-bound, derived); the DDR5 reads ~40 GB/s (measured) |
| time a token | 54 ms / 216 ms | about 30 ms (26-35 ms) |
| decode bound | 18.5 / 4.6 tok/s | about 29-33 tok/s |
| host RAM | 190 GB of bfp4_b experts, pinned; the Engram (110.6 GB) moves to the NVMe | 82 GB of 2-bit experts plus the Engram: 193 GB, fits in 249 |
| other costs | none on the CPU | each layer's activation (10 KB) to the host and the expert sum back: 40 synchronizations a token, which Strata hides with a mailbox (`ds4_model.cu:1304-1323`). On T2 that would mean device kernels polling pinned host memory, which nothing does today |

**The hit rate each path needs** for a target speed (misses a token <= 1 / (target x time a miss), with 240 picks):

| target | PCIe, 4 links (0.69 ms a miss) | PCIe, 1 link (2.77 ms) | CPU at 0.33 ms | CPU at 0.39 ms | CPU at 0.45 ms |
|---|---|---|---|---|---|
| 20 tok/s | h >= 0.70 | 0.92 | 0.37 | 0.47 | 0.54 |
| 50 tok/s | 0.88 | 0.97 | 0.75 | 0.79 | 0.82 |
| 100 tok/s | 0.94 | 0.985 | 0.87 | 0.89 | 0.91 |

The PCIe columns use 19.91 MB a miss.
- A device that holds the global top 5,810 bfp4_b experts gives about 0.675 in-sample.
- An equal share per layer, as Strata's placement fills slots, gives a little less: the top 128 a layer (33%) gives 0.631 and the top 150
  (39%) gives 0.687.
- Real traffic gives less.
- These ceilings leave out the device step (about 8 ms, partly overlapped) and the per-layer hand-offs: the device waits for each layer's
  CPU partial sums before the next layer.
- **Neither path reaches 50 tok/s on 2.00 at that placement.** The CPU lane needs h of about 0.79, and the placement gives 0.675.
- **The CPU lane beats four aggregated PCIe links** wherever its expert time is under about 0.7 ms (54 ms / 78). At about 0.39 ms it is
  about 1.8x faster, and about 7x faster than one link.
- **Both lanes together** are capped by the DDR5, not by their sum. The CPU at about 22 GB/s plus PCIe pulls of bfp4 at about 18 GB/s
  fill the ~40 GB/s (about 3,450 cold experts a second, 22.5 ms a token, about 44 tok/s; four links measured at 28.65 GB/s in B0).
  B3-0 ([expert-tier-lab.md](expert-tier-lab.md) §4.3, queue245) confirmed this contention on Qwen Q2_0 experts: 4-chip pulls + CPU lane
  reached ~48 GB/s total DDR5 bandwidth, cutting the CPU lane by 33% (32.3 -> 21.8 GB/s) and pulls by 7-11% (28.65 -> 25.4-26.7 GB/s).
  Strata splits the picks between its lanes by measured cost (`ds4_pcie.hpp:1-60`).
- **Path B** (native codes on the device, §2.2) makes both questions small: 2.00 leaves 5.8 misses a token, 2.25 leaves 14.4.

**decode2's carry-over arithmetic, checked.**
- About 1/3 of the 15,360 experts fit on the device in bfp4_b: yes. This study gets 5,810 (37.8%) with its 3 GB a chip reserve.
- At h = 0.5, a token needs 120 x 19.91 MB = 2.39 GB from the host, 83 ms at 28.8 GB/s: right. The shipped profiles put h higher:
  - **at about 5,000 resident experts, 62.4% (2.00 profile) and 62.3% (2.25)**, so 1.80 GB and 62.5 ms a token;
  - at 5,810, 67.5%, so 1.55 GB and 54 ms;
  - for the Coder, 5,000 resident experts are 65% of its 7,680 and cover 90.2%.
  - All of these are in-sample.
- Decode is host-bound about 10x over a 10 ms step: about 7-8x by this study's numbers (54-62 ms against a 7.8 ms device step), and
  30x on one link.
- Host RAM is short for bfp4_b cold experts (about 190-200 GB) plus the Engram (111 GB) in 249 GB: yes, about 301 GB. The fix is to put
  the Engram on the NVMe (48 random rows a token) or to keep the cold experts in 2-bit form, which needs path B or the CPU lane.

## 4. What Strata's GPU engine does that a T2 engine should copy

| technique | what it does | where | on T2 |
|---|---|---|---|
| hot-expert profile | VRAM slots go to the most-counted experts; the profile seeds the cache's heat and preloads the RAM store; counts are written back on exit | `ds4_model.cu:893, 5545-5550, 6651`; `ds4_model.hpp:36-39`; format `ds4_experts_rule.hpp:53-59` | the device holds the hottest set; the shipped profiles work as they are (§2.5) |
| RAM store | whole experts in a slot arena (O_DIRECT reads, LRU or LFU), which the GPU reads in place over PCIe (24 GB/s on a 5070) | `ds4_store.hpp:1-16`; auto size `ds4_model.cu:6487-6507` | the pinned host tier, read by device kernels |
| lookahead | the next layer's gate runs on this layer's input and its guessed experts are fetched early; the guess is right 97 / 91 / 81 / 70 / 57 / 41% by rank | `ds4_model.cu:1324-1331` | start the PCIe reads of layer L+1's misses during layer L, which hides most of the link time |
| PCIe lane | from measured costs, each request decides which picks to stream and which to compute on the CPU, so both finish together | `ds4_pcie.hpp:1-8, 17-40`; `ds4_pcie.cuh:1-5` | no CPU lane here; the analog is splitting misses over the four links |
| layer-major prompt path | each layer runs over all chunks, so an expert is read once a prompt; chunks of 2048, or 8192 when experts are read in place | `ds4_model.cu:786-789, 1085`; `ds4_model.hpp:64-67` | on path A, 190 GB of host traffic a prompt (6.6 s on four links) instead of 190 GB a chunk |
| Faster mode | `--experts 5`: the router's top 5, renormalized; +4% decode, KL 0.1099 against 0.1083 | `ds4_experts_rule.hpp:3-6, 30-31, 36-38` | a sixth fewer misses on path A |
| DSpark auto | the drafter is not loaded when the experts are over 1.5 x the device's room: a verify round reads 3.3 x a token's bytes | `ds4_model.cu:2838-2846` | worth it on B 1.75 and the Coder (about 1.8 x, derived in §5); off on A |
| Engram reads ahead | rows are asked for as soon as the tokens are known, on reader threads, and collected just before layers 1 and 14; a row cache; in prefill one chunk ahead | `ds4_engram_io.hpp:1-10`; `ds4_model.cu:3409, 3417-3420, 7962-7967` | the same; the gathered rows are 24.6 KB a token to upload |
| compact KV | window FP8, compressed and index keys FP4, all on DeepSeek's own rounding grids, so lossless | `ds4_kernels.cuh:20-33` | about half of TT's lean layout; matters only past 131K |
| slots and checkpoints | a conversation's state is set aside and restored (about 17 MB per 6.5K tokens) | `ds4_model.hpp:5-13, 237-266`; DS41:132-135 | for agents; the engine protocol has no state commands yet (`recon:73-75`) |
| plan before download | the fit says where things go and how fast, before anything is fetched | `fit:341-396` | a T2 plan with these tables |

What transfers and what does not:
- **Transfers (allowed since 2026-12-06):** the CPU expert lane and its mailbox (`ds4_model.cu:1223, 1304-1323`), where measurements
  choose it (`CLAUDE.md` "Goal"). On the numbers, it is T2's fastest cold path (§3.1), and its mailbox pattern (a device that waits on
  host flags and publishes routing to host memory) is reusable.
- **Does not transfer:** the multi-GPU layer split with host hand-offs (`ds4_model.cu:641-648, 2945-2994`), because T2 has a ring
  fabric and runs tensor parallel, as Qwen does.

Tenstorrent's own DeepSeek code targets a 32-chip Galaxy only, with all experts resident as bfp8 at 12 a chip (`R:tt/moe_place.py:5-7,
24`; `R:GETTING_STARTED.md:3`). Its notes reject expert offloading for that system (`S:2026-10-03-dsv41-dram-overlap-research.md:60`).
Nothing there runs on fewer chips. Its kernels and layouts can be a source, but not its placement.

## 5. First bounds on T2

**Decode** (batch 1, 6 experts). The time per token is the larger of the device's DRAM stream and the host stream:
- The device stream is the dense weights (2.2 GB a chip, 5.7 ms at 384 GB/s) plus the hit experts, split over the chips.
- The host stream is the misses at 28.8 or 7.2 GB/s, both overlapped.
- Attention and indexer reads at 131K add about 0.2-0.9 ms a token (index keys of 8 source layers, derived) and are left out.

| set, path | device ms | host ms (4 links / 1) | bound tok/s (4 links / 1) | limit |
|---|---|---|---|---|
| official set, A | 7.8 | 53.9 / 216 | **18.5 / 4.6** | PCIe |
| Coder, A | 8.7 | 9.1 / 36.5 | 110 / 27 | PCIe |
| 1.75, B | 6.9 | 0 | **145** | dense weight stream |
| 2.00, B | 7.0 | 1.7 / 6.9 | **142 / 142** | dense weight stream |
| 2.25, B | 7.2 | 4.9 / 19.4 | 140 / 51 | dense stream, or PCIe on one link |
| Coder, B (6 experts; 5: 146) | 7.1 | 0 | 141 | dense weight stream |

- On B the dense weights are 80% of the bytes. Dense in bfp4_b (quality to measure) would lift the bound to about 230 tok/s.
- DSpark on B 1.75 or the Coder reads the dense weights once a round plus 3.3 x the experts. Accepting 1 + 5 x 0.315 = 2.6 tokens a
  round gives about 270 tok/s (derived; the drafter's own cost is left out).
- These are ceilings. Strata's GPUs run well below theirs; for scale: 4 x R9700 at 48 / 80 / 59 tok/s (2.00 / 2.25 / Coder) and an
  RTX 4090 48 GB at 40 tok/s (DS41:64-65, :69, :88-89).

**Prompt.**
- With few experts in the host tier, a prompt is bound by compute.
  - Qwen3.8 reads 32K prompts on T2 at about 5,315 tok/s (`docs/tt/prefill-rp2b-gdn.md:125`) with about 6.6B active parameters a token
    (derived from `docs/tt/budget.md:9-27`). That is about 70 TFLOPS of useful work.
  - DeepSeek has 16.13B active (32.3 GFLOP a token), so at that efficiency it would read about 2,200 tok/s.
  - I give 1,000-2,200, because its mHC (20 Sinkhorn iterations on 4 streams of 5,120), MLA-style attention and indexer are new work and
    Qwen's efficiency took months.
- On path A the layer-major path still streams every cold expert once a prompt: 190 GB, which is 6.6 s on four links or 26 s on one.

("compute" is the 1,000-2,200 tok/s above.)

| set, path | cold bytes a prompt | 4K prompt (4 links / 1) | 32K prompt (4 links / 1) | limit |
|---|---|---|---|---|
| official set, A | 190 GB | about 620 / 155 tok/s | compute / 1,000-1,240 | PCIe below about 8K tokens |
| Coder, A | 37 GB | compute / 790 | compute | |
| 2.00, B | 16 GB | compute / 1,000-1,780 | compute | |
| 2.25, B | 33 GB | compute / 890 | compute | |
| 1.75 or Coder, B | 0 | compute | compute | compute |

- For scale: Strata on 4 x R9700 reads 330-373 tok/s at 8K on 2.00 (`fit:59`) and 93,000 tokens of the Coder in 80 s (DS41:88-89).
- The prompt path also needs room to stage a layer's cold experts on the device: up to 4.8 GB (1.2 GB a chip) on path A. That comes out
  of the expert room.
- The indexer's work grows with the square of the prompt length (DS41:116-117). It is a few percent at 32K (derived) and dominant near 1M.

## 6. What to measure first (status as of 2026-12-09)

1. **The four links at once — DONE (Q-L B0, queue244; [expert-tier-lab.md](expert-tier-lab.md) §1):** measured **28.65 GB/s** across
   all four chips simultaneously (7.16 GB/s a chip, 0 AER); the 7.2 GB/s shared-limit case is ruled out.
2. **Big pins — DONE to 64 GiB (Q-L §1.7, queue248; [expert-tier-lab.md](expert-tier-lab.md) §1.7):** 1, 4, and 16 GiB on one chip and
   **4 x 16 GiB (64 GiB total)** on all four chips verified above 4 GiB IOVA at **28.64 GB/s**, 0 AER. Covers Path B (16-33 GB) and
   Coder Path A (37 GB); 190 GB for full Path A remains open if ever pursued.
3. **A codebook kernel's rate on Tensix:** decode IQ2_XXS / IQ2_XS / IQ1_M groups into bf16 tiles in L1 at a decode step's rate (about
   0.5 GB of codes a chip a token at 140 tok/s). Path B rests on it. If it is too slow, path A with the Coder (110 tok/s) is the near
   one.
4. **Quality of bfp4_b experts** from the 2.25 codes and from the original MXFP4, against Ref A', as Qwen's packs were measured (KL,
   top-1).
5. **Real hit rates:** route real prompts (Strata's `vram_hit`, `ds4_main.cpp:975`, on a GPU box, or our own CPU reference) against the
   placements in §2.5.
6. **Strata's CPU lane on this host** (allowed since 2026-12-06): measure its time per expert for IQ2_XXS / IQ2_XS on the 9700X (the
   0.39 ms estimate in §3.1, setting the 29-33 tok/s ceiling). Qwen Q2_0 CPU-lane throughput (32.3 GB/s alone, 21.8 GB/s alongside
   4-chip pulls) was measured in B3-0 ([expert-tier-lab.md](expert-tier-lab.md) §4.3).
7. **The NVMe's random 4 KiB read rate** for the Engram on path A (48 rows a token; at 20 tok/s about 1,000 reads a second).
