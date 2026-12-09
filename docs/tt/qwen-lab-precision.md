# Precision diagnosis and Gate A3 on the lab backend (milestone Q-L)

This document records why milestone Q-L gate A3 first failed on the converted Strata Q2_0 pack (`queue246`, 2026-12-07), how device
bisection and CPU rounding emulation isolated the causes, why per-layer BFP8 routed experts were evaluated and skipped, and how gate A3
passed on `queue257` (2026-12-09) with MTP-4 and full dense BFP8 HiFi2.

## 0. Summary

- **Initial A3 failure (`queue246`, 2026-12-07):** the converted Q2_0 pack (`lab-weights/q2_0-99f2c6a2f433`) on `--backend lab` with
  tt-lab's serving defaults (router BFP8 at LoFi, shared expert repacked to BFP4, dense BFP8 matmuls at LoFi) failed Ref A' with **23
  hard mismatches** (gate `<= 15`), missed `json` at index 0, and trailed tt-lab's own weights by **-8.2%** in 4K output (lower MTP
  acceptance: 44.3% vs 47.2%). Determinism (13/13), G7 (50/50), and the stop line passed.
- **Root causes (measured on device, `prec1`-`prec5`, queues 251-256):**
  1. **Serving format repacks:** tt-lab's `.ttq` stores the router in BF16 and the shared expert in BFP8, but serving repacked them to
     BFP8 LoFi and BFP4. Switching the shared expert back to BFP8 alone fixed `json` token 0 (+1.56 nats margin, 12x lower KL on Track 3)
     and cut Track 1 teacher-forced hard mismatches from 22 to 11 (8 with BF16 router too).
  2. **Shared decode numerics vs routed experts:** with both `.ttq` formats enabled (`prec2`, `queue252`), MTP-4 landed at 17 hard
     (`json` 96/96) and lifted pack draft acceptance to 47.1% (ahead of own weights' 43.4%, closing the 5% output gap). The batch-MTP
     verify path's KV packing and slot-3 differences did not move the count (`prec5`, `queue256`).
  3. **CPU rounding emulation (`tt/ref/lab_emu.py`, 2026-12-08/09):** neither BFP8 KV nor BF16 residual rounding moved KL outside noise
     (±4%). The pack's Q2_0 routed experts repacked to BFP4 owned the remaining misses (-42.5% KL when exact), with dense LoFi a distant
     second (-8.0% KL).
- **Gate A3 PASS (`queue257`, 2026-12-09):** adding opt-in serving dense BFP8 HiFi2 (`STRATA_LAB_DEC_HIFI2` / `--lab-decode-hifi2`,
  covering every dense BFP8 matvec on `batch_mtp` and Track 1 `decode`, `4af0df5d`) alongside `--lab-router-fmt bf16 --lab-shexp-fmt
  bfp8` passed every gate with MTP-4 at 131K, 1,350 MHz, 0 AER:
  - **Ref A': 11 hard mismatches** (`<= 15`), 20 near ties, 1,079/1,110 exact, `json` 96/96 (matching our frozen tt-metal stack's 11
    hard without needing BFP8 routed experts).
  - **G7 (GSM8K-50): 49/50** (`>= 49/50`).
  - **Speed (2 runs each, 256 greedy tokens, same flags on both weights):** prompt **8,035 / 14,139 / 12,387 tok/s** and output
    **233.2 / 268.8 / 228.9 tok/s** at 1K / 4K / 32K (+0.2% / +9.9% / -4.1% vs own weights in output; within 0.3% in prompt). Passes the
    stop line and within-5% bar at every length.

**Setup used throughout:** converted Q2_0 pack (`lab-weights/q2_0-99f2c6a2f433`, [lab-convert.md](lab-convert.md)) on T2 (QuietBox 2, 4
Blackhole chips, 1,350 MHz, greedy). Ref A' is the pack's FP32 CPU reference (`tt/tools/pack_records.py` rule: a mismatch is **hard**
when the device token is more than 0.25 nats below Ref A''s argmax; otherwise a near tie). Evidence directories live under
`probes/p1/ql/` in the data directory. Paths under `src/` below are in `tt/lab/extra_code/qwen38_flash_next_regen/src/`.

## 1. Initial A3 failure and prefill-path routing

In `queue246` (`probes/p1/ql/a3/`, MTP-4, context 131,072):
- **Ref A':** 23 hard positions (gate `<= 15`). The `json` record failed at index 0: the lab backend emitted `71093` (`"```"`) where
  Ref A' put `90` (`"{"`) ahead by 1.71 nats. `refactor` also missed at index 0 (0.33 nats).
- **Speed vs tt-lab's own weights:** prompt matched within 0.5% (8,078 / 14,263 / 12,418 tok/s at 1K / 4K / 32K), and per-round time
  matched (11.14 / 11.57 / 11.83 ms), but 4K output was -8.2% (236 vs 257 tok/s) because draft acceptance was lower on the pack (44.3%
  vs 47.2%).

### Where token 0 comes from
- **With MTP-4:** prompts of 64 tokens or more run on tt-lab's prefill image, Track 3 (`src/qwen38_engine_ops.h:463-464`). For a greedy
  request, Track 3's own LM head produces token 0 (`:560-569`, `:162-165`), and `strata_lab_prefill` returns before any batch-MTP command
  (`capi/strata_lab.cpp:267-273`). Prompts under 64 tokens run in-band on the `batch_mtp` image.
- **With MTP-0:** the Track 3 threshold is 128 tokens (`src/qwen38_engine_ops.h:463`). Shorter prompts run one token per command on the
  decode image, Track 1 (`src/qwen38_engine_decode.h:22-34`). Only `json` (85 tokens) and `math` (99) change path between MTP-4 and
  MTP-0.

### Three readings corrected during diagnosis (`D1`, `D2`)
- **D1 (`queue249`, `a3d/`) compared Track 3 against the wrong image.** `qwen38-run` produced `90` on `json` every time, but it runs
  tt-lab's older full-forward image (`brisc_qwen38.cpp`, `src/qwen38_dev.cpp:168`), which loads the router in BF16 at HiFi2, the shared
  expert in BFP8, and BFP8 matmuls at HiFi2 by default. Serving loads the router in BFP8 at LoFi and repacks the shared expert to BFP4
  (`src/qwen38_unified_wt.h:235-297`). D1 therefore mixed image and weight-format differences.
- **D2 (`queue250`, `a3d/pack-mtp0`, `a3d/own-mtp4`):** the pack at MTP-0 had 26 hard mismatches and passed `json`; tt-lab's own weights
  at MTP-4 had 19 hard against the BF16 checkpoint reference (Ref A). Because `json` is under 128 tokens, MTP-0 ran it on Track 1 with
  serving formats, isolating Track 3 vs Track 1 at fixed formats. All later stream divergences (`chat` 12, `document` 9, `multilingual`
  61, `prose` 19, `summary` 69) showed that `batch_mtp` verify and Track 1 share their decode numerics.
- **12 of A3's 23 hard rows never touch Track 3.** `fact`, `multilingual`, `prose`, and `story` have prompts under 64 tokens.

## 2. Device bisection (`prec1`-`prec5`, `D3`, queues 251-256)

### `prec1` (`queue251`, `prec1/`): Track 3 knobs and Track 1 weight formats

**Part A — Track 3 first token on `json` (`qwen38-pf-run`, knobs build v1; Ref A' margin +1.71 nats, Track 1 +0.35 nats):**

| Change on Track 3 | Token 0 | `logit[90] - logit[71093]` | KL (top-64) |
| --- | ---: | ---: | ---: |
| Baseline (tt-lab defaults, bit-equal to unmodified binary) | 71093 | -0.522 | 0.430 |
| FP8 SwiGLU off | 71093 | -0.199 | 0.309 |
| FP8 SwiGLU kept from layer 12 / 24 / 36 | 90 / 71093 / 71093 | +0.312 / -0.603 / -0.160 | 0.157 / 0.478 / 0.300 |
| `X_act` BF16 | 90 | +0.384 | 0.157 |
| `out_proj` partial sums BF16 | 71093 | -0.460 | 0.425 |
| BFP8 matmuls HiFi2 | 71093 | -0.264 | 0.337 |
| `X_act` + partial sums BF16 | 90 | +0.746 | 0.079 |
| `X_act` + partial sums BF16, FP8 off | 71093 | -1.258 | 0.802 |
| **Shared expert BFP8 (baseline Track 3)** | **90** | **+1.041** | **0.034** |

Single Track 3 activation knobs moved the margin by ±0.3-0.8 nats in no consistent direction: `json` was a near tie under Track 3's
rounding noise. Keeping the **shared expert in BFP8** instead of repacking it to BFP4 moved the margin from -0.522 to +1.041, cut KL
12x (0.430 -> 0.034), and kept `json` at `90` when other switches were added. This matches our earlier pack measurement: MoE-output
relative error is 13.1% with a BF4 shared expert against 0.83% with BF8 ([resident-r3-moe.md](resident-r3-moe.md):46).

**Part B — Track 1 teacher-forced along A3's 13 streams (`qwen38-dec-run`, 1,114 positions):**

| Configuration | Exact | Near | Hard | Mean KL (top-64) |
| --- | ---: | ---: | ---: | ---: |
| Track 1, serving formats (router BFP8 LoFi, shared expert BFP4) | 1,064 | 28 | 22 | 0.0128 |
| Track 1, `.ttq` formats (router BF16, shared expert BFP8) | 1,080 | 26 | **8** | **0.0074** (-42%) |
| A3 `batch_mtp` stream on the same contexts | 1,062 | 29 | 23 | — |

Switching to the `.ttq`'s router and shared-expert formats cut decode-side hard mismatches from 22 to 8 and lowered KL on every record.

### `prec2` (`queue252`, `prec2/`): serving path with C API format switches (`bc7dca6b`)

**Part 1 — First token through the serving library (`router_fmt` / `shexp_fmt`), greedy and sampled `top_k=1` (where Track 3 stops one
token short and the last prompt token runs on `batch_mtp`):**

| Router / shared expert | `json` token 0 (greedy, top-1) | `refactor` | `chat` |
| --- | --- | ---: | ---: |
| bfp8 / bfp4 (A3 default) | 71093, 71093 | 8160 | 8160 |
| bf16 / bfp8 | **90, 90** | 8160 | 8160 |
| bf16 / bfp4 | 71093, 71093 | 8160 | 8160 |
| bfp8 / bfp8 | **90, 90** | 8160 | 8160 |

The shared expert's format alone decided `json` on the serving path, and `top_k=1` agreed with greedy, showing the error was already in
Track 3's earlier-position state.

**Parts 2-3 — Serving MTP-4 with `--lab-router-fmt bf16 --lab-shexp-fmt bfp8`:**
- **Ref A':** **17 hard** (down from 23), `json` **96/96** passes. Remaining hard: `chat` 6, `summary` 3, `refactor` 2, `document` 2,
  `math` 2, `multilingual` 1, `story` 1.
- **Speed & acceptance:** MTP round time grew by ~0.15 ms (11.28 / 11.72 / 12.0 ms at 1K / 4K / 32K vs 11.14 / 11.57 / 11.83); prompt
  rate stayed within 1%. Pack draft acceptance rose to **47.1%** against **43.4%** on tt-lab's own weights under the same flags, putting
  the pack ahead at every length.

### `D3`, `prec4`, `prec3`, and `prec5` (queues 253-256)

- **D3 (`queue253`, MTP-0 free-running, same formats):** **12 hard**.
- **prec4 (`queue254`, Track 1 teacher-forced along `prec2`'s streams, same formats):** **15 hard** — 13 hard on both images (shared
  numerics), 4 `batch_mtp`-only (all near ties of 0.06-0.10 nats on Track 1, all in Track-3-prefilled prompts >= 64 tokens), and 2
  decode-only.
- **prec3 (`queue255`, Track 1 teacher-forced along A3's streams, per-knob):** serving formats 22 hard; router BF16 alone 25; **shared
  expert BFP8 alone 11**; HiFi2 alone 18; both formats 8; both + HiFi2 11. Track 3 prefix sweeps gave 3-5 hard per 89 positions under
  every activation mask. The shared expert's format was the decisive format lever; router BF16 and HiFi2 moved the Track 1 count within
  noise (±3).
- **prec5 (`queue256`, tool-only knobs in `batch_mtp`, teacher-forced verify along `prec2`'s streams, formats on):**

  | `batch_mtp` verify knob | Hard | Mean verify time (R = 5) |
  | --- | ---: | ---: |
  | Base (formats on, no verify knob) | 19 | 8.93 ms |
  | Software KV packing (round half up, matching Track 1) | 19 | +1.15 ms |
  | Completing token's own block read from FP32 tail (`pos % 4 == 3`) | 19 | +0 ms |
  | Partial dense HiFi2 (left 2-seg `out_proj` & GR `up_proj` at LoFi) | 16 | +0.03 ms |
  | All three | 15 | — |

  The verify path's two KV differences from Track 1 did not move the hard count.

## 3. CPU emulation of tt-lab's decode roundings (`tt/ref/lab_emu.py`)

Before changing serving firmware (FP32 residual vs BF16 KV), we added tt-lab's decode roundings as switches to Ref A' in
`tt/ref/lab_emu.py` (`824d6e6d`, CPU only, ~430 s per variant on 14 threads): `kv` (BFP8 K/V + FP32 tail; `--kv-mode bm` packs slot 3),
`res` (BF16 `H_res` writes), `inj` (BFP8 inject weight), `lofi` (5 significand bits on BFP8 weights), `experts` (`.ttq` BFP4 values),
`dense` (`.ttq` BFP8/BF16 dense values), `act` (BF16 + SrcB 7-bit cut), and `rtrlog`. With all switches off it reproduces Ref A'
exactly (0 hard, KL 0).

**Validation against the device (teacher-forced, scored with `pack_records.py` rule):**

| Streams & formats | Emulation hard / KL | Device hard / KL | Argmax equal | Device-hard rows reproduced |
| --- | --- | --- | ---: | ---: |
| `prec2`, router bf16 + shared bfp8 | 18 / 0.0093 | `prec4` decode 15 / 0.0090 | 1,114 / 1,127 | 14 of 15 |
| A3, serving (router bfp8, shared bfp4) | 24 / 0.0130 | `prec1` B 22 / 0.0128 | 1,107 / 1,114 | 21 of 22 |
| A3, `.ttq` formats | 9 / 0.0077 | `prec1` B 8 / 0.0074 | 1,102 / 1,114 | 7 of 8 |

The emulation tracks the device's KL closely and reads about 3 hard rows higher than the device.

**Single-rounding ablation (`prec2`'s 1,127 generated rows, router bf16 + shared bfp8; all-on base = 18 hard, KL 0.00930):**

| Rounding turned off | Exact / near / hard | Mean KL | KL vs all on [95% CI] | Fixed / new hard |
| --- | --- | ---: | --- | ---: |
| `kv` (BFP8 KV) | 1,084 / 23 / 20 | 0.00941 | +1.2% [-6, +7] | 2 / 4 |
| `res` (BF16 `H_res`) | 1,085 / 26 / 16 | 0.00966 | +3.9% [-3, +10] | 4 / 2 |
| `inj` (BFP8 inject) | 1,085 / 24 / 18 | 0.00919 | -1.2% [-5, +4] | 5 / 5 |
| `dense` (`.ttq` BFP8 values) | 1,086 / 24 / 17 | 0.00921 | -1.0% | 7 / 6 |
| `act` (activation rounding) | 1,089 / 23 / 15 | 0.00898 | -3.4% [-8, +4] | 4 / 1 |
| `lofi` (dense HiFi2) | 1,088 / 22 / 17 | 0.00856 | -8.0% [-24, +14] | 5 / 4 |
| **`experts` (BFP4 routed experts)** | **1,100 / 19 / 8** | **0.00535** | **-42.5% [-56, -29]** | **11 / 1** |
| All on, `--kv-mode bm` | 1,089 / 22 / 16 | 0.00934 | +0.4% | 4 / 2 |

**Decision:** neither an FP32 residual (+3.9% KL when off) nor BF16 KV (+1.2% KL when off) had evidence; both sat inside the ±2 hard /
±4% KL noise band, so neither firmware change was built. Routed experts' BFP4 values owned the misses (-42.5% KL, 11 of 18 hard rows
fixed), with dense LoFi a distant second (-8.0% KL).

## 4. Routed-expert format options (`lab_emu.py` v2, 2026-12-09)

`tt/ref/lab_emu.py` v2 (`362ec223`) analysed the pack's Q2_0 structure and tested BFP8 expert options with paired 95% bootstrap
confidence intervals over the 13 records (same `prec2` base: 18 hard, KL 0.00930).

### Why Q2_0-aware BFP4 requantization was skipped
Measured across layers 0, 11, 23, 35, 47 (16 experts each, 393M values):
- Every BFP4 section of 16 inputs (`src/requant.cpp:383-393`) lies **100% inside one Q2_0 block** of 64 inputs (`QK2_0 = 64`, one FP16
  scale `d`, values `q * d` for `q in {-1, 0, 1, 2}`). Section axis re-orientation is therefore moot.
- The loss is not one exponent shared across different `d` values; it is BFP4's 3-bit magnitude + power-of-two scale copy of `d`. BFP4
  changes 58.9% of values (0 nonzeros flushed to zero), giving **7.55%** relative weight error (`gate_up` 7.59%, `down` 7.45%).
- Trying the best of all 6 exponents per section only lowers weight error to **7.17%** (-5%, ~-4% expected KL, inside noise); keeping
  levels proportional is worse (**8.15%**). BFP8 lowers weight error to **0.55%** (**1.75%** at LoFi).

### Options ranked by gain vs cost (`prec2`'s 1,127 generated rows)

DRAM cap is 31.0 GiB a chip; `batch_mtp` uses 19,379 MiB a chip (~13 GB free, shared with prefix cache). One BFP8 layer adds +314.6 MB
a chip (+614,400 B per expert per chip) and an estimated +63 us per R = 5 round (30.8 unique experts/layer, 71 us MoE stage, assuming
DRAM-byte bound).

| Option | Hard | KL vs all on [95% CI] | +DRAM / chip | +ms / round (R = 5) | Notes |
| --- | ---: | --- | ---: | ---: | --- |
| Dense HiFi2 only (`-lofi`) | 17 | -8.0% [-24, +14] | 0 | +0.03 (prec5) | Free; no DRAM cost |
| 8 layers BFP8 at LoFi (6 disjoint groups) | 14-18 | -4.6 to -11.7% (sum -47%) | +2.52 GB | +0.50 (est.) | No layer group stands out |
| 16 layers BFP8 at LoFi (`0-7, 24-31` / `24-31, 40-47`) | 15 / 17 | -16.5% / -16.1% | +5.03 GB | +1.01 (est.) | Scales linearly (~-8% per 8 layers) |
| 16 layers BFP8 at LoFi + dense HiFi2 | **11** | **-26.9% [-43, -7]** | +5.03 GB | +1.04 (est.) | BFP8 experts at LoFi capture the expert gain |
| 16 layers BFP8 + HiFi2 on experts & dense | 13 / 16 | -34.4% / -31.6% | +5.03 GB | > +1.04 | No HiFi2 expert kernel exists |
| All 48 layers BFP8 at LoFi (upper bound) | 12 | -44.2% [-53, -33] | +15.1 GB | +3.03 (est.) | Does not fit in device DRAM |
| Hottest 5% / 10% / 25% experts in BFP8 | 17 / 18 / 16 | -0.6% / -2.1% / -9.4% | 0.77 / 1.50 / 3.78 GB | up to +1.6 .. +3.0 | Hotness does not transfer across texts; load imbalance |

- **Hot experts ruled out:** ranked on disjoint code + quality routing traces, the top 5 / 10 / 25% accounted for only 5.5 / 10.9 /
  29.5% of the gate's own selections (near-proportional), and any single hot expert in a layer-window slowed the whole layer.
- **Per-layer BFP8 firmware cost (read-only study):** expert format is fixed to BFP4 across all three images (`decode` 60-80 lines,
  `batch_mtp` 100-130 lines, `prefill` 150-200 lines plus re-planning prefill's L1 arena where +113 KB staging exceeds ~94 KB free).
- **Owner decision (2026-12-09):** retry A3 first with the free fixes (serving format flags + full dense BFP8 HiFi2); only build
  8-layer BFP8 routed experts if Ref A' still misses.

## 5. Serving dense BFP8 HiFi2 and Gate A3 PASS (`queue257`, 2026-12-09)

### What changed (`4af0df5d`, `c5cacb7d`)
- **Opt-in `STRATA_LAB_DEC_HIFI2` (`--lab-decode-hifi2`, default off):** covers **every** dense BFP8 matvec on both `batch_mtp` and
  Track 1 `decode` — GDN/QSA projections, 2-segment GDN/QSA `out_proj`, GR `down` and `up_proj`, BFP8 shared expert `gate_up` and
  `down_proj`, PLE, LM head, and MTP `fc`. (Unlike `prec5`'s partial dev knob, this includes 2-segment `out_proj` and GR `up_proj`.)
  Routed BFP4 experts remain LoFi because BFP4 is exact under LoFi.
- **Firmware space:** pure component-test ops were split into `brisc_qwen38_batch_mtp_test.inc` (`BENCH_MVMUL` kept for Vision), leaving
  1,912 B free in the serving `batch_mtp` image (160,904 / 162,816 B; 1,768 B free after B1 slot tables landed in `a1972ae7`).

### Gate A3 results (`queue257`, `probes/p1/ql/a3-hifi2/`, library `ded26308`)

Run configuration: converted Q2_0 pack (`lab-weights/q2_0-99f2c6a2f433`), `--lab-mtp 4 --lab-router-fmt bf16 --lab-shexp-fmt bfp8
--lab-decode-hifi2`, context 131,072, 1,350 MHz, `ple_resident=anon`, `ple_format=iq4_nl` (26.82 GiB), `lab_dram_mib_per_chip=22948`.
0 AER at every step; max chip temperature 62.1 C (tt-lab) / 64.7 C (tt-metal back); 0 thermal trips.

| Gate | Requirement | Result (`queue257`) | Status |
| --- | --- | --- | --- |
| Bit-off parity | New lib with `--lab-decode-hifi2` off equals `prec2` (`050d85fd`) | **13/13 streams bit-identical** | PASS |
| Determinism (G8) | `--repeat 2` in one engine | **13/13 identical** | PASS |
| Ref A' | Hard mismatches `<= 15`, `json` 96/96 | **11 hard**, 20 near ties, 1,079/1,110 exact, **`json` 96/96** | PASS |
| Start-up replay (G5) | Fresh process replays new records | **13/13 identical** (`ref/pack-q2_0-lab-bm-mtp4-bf16rtr-bfp8sh-hifi2-greedy-records.jsonl`) | PASS |
| G7 (GSM8K-50) | Accuracy `>= 49/50` | **49/50** | PASS |
| Stop line & 5% bar | Prompt `>= 1,578 / 4,825 / 5,692`; output `>= 170`; within 5% of own weights | See speed table below | PASS |
| tt-metal return | `tt-smi -r`, then frozen serving smoke (`pg-config.txt`) | `start,bitexact,quit` ok, **13/13 replay** | PASS |

**Ref A' per-record hard mismatches (11 total):** `chat` 2 (indices 22, 65), `document` 1 (59), `multilingual` 3 (9, 27, 64), `prose` 1
(90), `refactor` 1 (0, 0.332 nats), `story` 2 (51, 59), `summary` 1 (27). Zero hard mismatches on `code`, `fact`, `json`, `list`,
`math`, and `sky`.

**Speed and 5% bar** (2 runs each on `ref/speed-prompts-code-review.jsonl`, 256 greedy tokens, same flags on both weights; per-round
cost +0.10-0.12 ms over `prec2`):

| Length | Pack prompt (tok/s) | Own prompt (tok/s) | Delta | Pack output (tok/s) | Own output (tok/s) | Delta | Pack acc / ms per round | Stop line |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1K | **8,035** | 8,013 | +0.3% | **233.2** | 232.8 | +0.2% | 41.2% / 11.40 ms | 1,578 / 170 (PASS) |
| 4K | **14,139** | 14,167 | -0.2% | **268.8** | 244.7 | +9.9% | 53.9% / 11.83 ms | 4,825 / 170 (PASS) |
| 32K | **12,387** | 12,415 | -0.2% | **228.9** | 238.6 | -4.1% | 44.7% / 12.10 ms | 5,692 / 170 (PASS) |

## 6. Adopted serving defaults and shelved items

- **Serving defaults (`make_run_config.py --backend lab`, `f5d0d0f7`):** `--lab-mtp 4 --lab-router-fmt bf16 --lab-shexp-fmt bfp8
  --lab-decode-hifi2` (all opt-in in the C API so default-off parity is preserved).
- **Shelved because A3 passed without them:** per-layer BFP8 routed experts (8 or 16 layers), FP32 residual, BF16 KV, Track 3
  activation-format switches (`e8-prefill-precision`), and Track 3 FP32 router logits (P2).
- **Future packs (IQ2_XS, IQ3_XXS, IQ3_S, Coder):** each pack gets its own `.ttq`, Ref A', records, and G7 check. `tt/ref/lab_emu.py`
  remains in-tree as a CPU diagnostic if another pack shows precision regressions.
