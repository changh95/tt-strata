# Qwen3.8-Flash-Next on T2 (QuietBox 2): final results

P1 is closed (owner, 2026-12-06). Qwen speed work stops here, and DeepSeek V4.1-Flash is next. This page records the last serving state,
how far it is from the RTX 5090 bar, how it was measured, and how it got there. The bar and its sources are in
[speed-bar.md](speed-bar.md); the day-by-day record is in [../progress.md](../progress.md).

## 1. The serving configuration

- **Hardware:** a Tenstorrent QuietBox 2, four Blackhole chips, opened as a ring (`--fabric ring`, all four links).
- **Engine:** strata-tt-engine 0.1.59 on the pinned tt-metal tree with tt-strata's demo patches (`tt/patches/`).
- **Weights:** the ISTA GSQ-RCO pack, tier Q2_0. The routed experts run as BF4 on the device.
- **Decode:** tt-strata's resident decode with MTP (`--decode resident-mtp`, one draft a step).
- **Prefill:** the demo's slab prefill (2048 / 1024 / 512-row slabs, padded slabs), with tt-strata's programs in its hooks:
  - the slab MoE, with B'1's L1 contribution store (`--prefill-moe slab`, `--prefill-moe-store 480`);
  - the slab QSA attention (`--prefill-qsa slab`), its selection as block ids (`--prefill-indexer blocks`), spread over every core
    (`--qsa-split on`);
  - the PLE in one pass on every form (`--prefill-ple every`);
  - the gated residual, its partials all-reduced (`--prefill-gr slab`, `--gr-partials allreduce`);
  - the GDN body (`--prefill-gdn slab`), the fused programs' softplus as the tree's (`--gdn-softplus tree`);
  - the plan from measured costs (`--prefill-costs measured`), the prompt's last rows folded into the padded slab (`--prefill-tail fold`).
- **Run-config:** `run-configs/t2-qwen-pack-resident-mtp-slabmoe-slabqsa-qsasplit-everyple-slabgr-grar-tsp-ring-costs-tail.json` in the
  data directory, written by make_run_config with the four switches explicit. Its records,
  `ref/pack-q2_0-resident-mtp-slabmoe-slabqsa-qsasplit-everyple-slabgr-grar-tsp-ring-costs-tail-greedy-records.jsonl`, are required at
  every start. The serving pointer (`probes/p1/pg-config.txt`) names this config. make_run_config's default stays the previous serving
  config (the four switches are explicit only), and the stack is frozen here.

## 2. Against the stop line

The bar is the RTX 5090's best desktop median per length ([speed-bar.md](speed-bar.md), "Bar"). No desktop 5090 run measured the Q2_0
pack, so the Q2_0 bar uses the IQ3_S numbers as a stand-in. The stop line is 90% of the bar for prompt, and 170 tok/s for output with
MTP on (owner, 2026-12-02).

| Length | Prompt tok/s, ours | Stop line | 5090 bar (IQ3_S stand-in) | Output tok/s, ours | Stop line | 5090 bar |
| --- | --- | --- | --- | --- | --- | --- |
| 1K | 3,747-3,774 | 1,578 | 1,753.0 | 156.3-157.3 | 170 | 190.9 |
| 4K | 5,542-5,561 | 4,825 | 5,361.3 | 140.9-153.7 | 170 | 192.7 |
| 32K | 5,758-5,800 | 5,692 | 6,324.0 | 136.1-141.0 | 170 | 191.7 |

Ours: the two runs of each length in the records round's speed step (2026-12-06, `probes/p1/loo/speed-full`). Prompt is over the stop
line at every length: 2.1x the bar at 1K, 1.04x at 4K, 0.91x at 32K. Output is under it: the mean ms a token gives 156.8 / 147.0 /
138.5 tok/s, 92% / 86% / 81% of 170 (82% / 76% / 72% of the bar).

## 3. Quality

- **Records:** 13 greedy streams, made with `--repeat 2` in one engine process: 13/13 identical. Every start replays them and requires
  them. The round's first run was not repeatable (9/13): the QSA split read partial slots no core had written on short slabs. The fix
  (8adf8f64) came before these records ([prefill-tail-fold.md](prefill-tail-fold.md) §6).
- **Ref A'** (the CPU reference on the same pack, teacher-forced on the device's tokens; a mismatch counts as a near tie when the
  device's token is within 0.25 nat of Ref A''s argmax): 11 hard mismatches and 22 near ties, 1,089 of 1,122 tokens exact, against the
  previous serving config's 13 hard / 25 near ties, 1,072 of 1,110 exact.
- **G7** (gsm8k, 50 items, at least 49/50 required): 50/50.
- **Each lever's share** (leave-one-out: the full combination and four configs with one lever off, each with its own records, all
  13/13 repeatable, and its own Ref A'; `ref/pack-q2_0-...-costs-tail-loo/summary.md`):

| Config | Lever off | Hard | Near ties | Exact / compared | Hard, the lever's share | Streams equal to full's |
| --- | --- | --- | --- | --- | --- | --- |
| previous serving | | 13 | 25 | 1,072 / 1,110 | | |
| full | | 11 | 22 | 1,089 / 1,122 | | |
| no-costs | the measured costs | 14 | 19 | 1,089 / 1,122 | -3 | 10 / 13 |
| no-tail | the fold | 14 | 19 | 1,070 / 1,103 | -3 | 9 / 13 |
| no-qsasplit | the QSA split | 15 | 17 | 1,081 / 1,113 | -4 | 9 / 13 |
| no-tsp | the tree softplus | 13 | 28 | 1,088 / 1,129 | -2 | 6 / 13 |

  "The lever's share" is full's count minus the count with that lever off. Every lever lowers the hard mismatches. For three of them
  the near ties rise as the hard mismatches fall. The counts are small (13 records, up to 97 tokens each), so one record can move them
  by several.
- The device's BF4 experts are not the pack's exact values, so some hard mismatches against Ref A' are expected; the gate is no more
  hard mismatches than the previous serving config.

## 4. How it was measured

- **Tool:** `tt/tools/engine_speed.py run` against the run-config. Prompt tok/s = prompt tokens / `prompt_ms`, output tok/s =
  generated tokens / `decode_ms`, both from the engine's DONE line, the same formula as the 5090 runs' engine figures.
- **Prompts:** `ref/speed-prompts-code-review.jsonl`: a code review request over this repo's sources, 1,000, 4,000 and 32,055-32,056
  tokens, two prompts a length, fresh (no reused prefix). 256 greedy tokens each (finish `length`).
- **Runs:** each A/B runs the base and the change back to back on the same build. Every run starts below 50 C (`tt/tools/thermal_log.py
  wait-cool`), a thermal log aborts at 85 C, the engine runs on host cores 1-7 and 9-15, and nothing else runs on the CPU meanwhile.
- **Gates for a speed change:** the speed prompts' tokens identical to the base (or, for a lever that moves the bits, its own records,
  Ref A' and G7); the 32K prompt faster on both runs; the output ms a token within the base's own run-to-run spread; the resident's L1
  report identical.
- **Output and MTP:** output tok/s counts accepted drafts, so it moves with the generated text. When a lever changes the text, the
  decode steps (`drafts_offered`) and the time a step are read apart.
- **Not the same as the 5090 runs:** their prompts and drafting settings differ (most use `--spec 4` and prompt lookup; ours drafts one
  token), they take three runs and a median, and they drop a warm-up request ([speed-bar.md](speed-bar.md), "Method differences").

## 5. The path

Each row is its own back-to-back A/B (prompt tok/s at 1K / 4K / 32K, means of two runs). The rows do not chain exactly: each pair ran on
its own build and start-up. The start is the serving state after records round 2.

| Step | Commits | Prompt 1K / 4K / 32K, before -> after | Notes |
| --- | --- | --- | --- |
| Start: records round 2 | cc63c067 | 2,292 / 3,775 / 4,260 | output 151 / 144 / 137 tok/s |
| The slab QSA selection by query rows across the chips | 03ebf286, dd140a20 | 2,280 / 3,763 / 4,259 -> 2,325 / 4,075 / 4,620 | bit-equal; selection 64 -> 25 ms a slab |
| Its merge and expansion as kernels | 3f6762bf, 606b6c57 | 2,327 / 4,070 / 4,620 -> 2,415 / 4,196 / 4,805 | bit-equal; 25 -> 9 ms a slab |
| The selection as block ids for our QSA kernel | 0ff8c233, a2f7fd83 | 2,431 / 4,209 / 4,801 -> 2,434 / 4,254 / 4,872 | bit-equal; -4.2 ms a slab |
| The resident hand-off's history image as a scatter | 30f14b47 | 2,417 / 4,192 / 4,806 -> 2,714 / 4,408 / 4,840 | the resident's start 62 -> 17 ms |
| The demo session's reset after the request | 1e0b88e0 | 2,717 / 4,412 / 4,838 -> 2,842 / 4,494 / 4,850 | 15 ms moved out of TTFT |
| The slab GDN body | 5dce3007, b1aa15db, 099ef3da, ad939259 | 2,828 / 4,494 / 4,851 -> 3,004 / 4,884 / 5,316 | bit-equal; 4K over the line |
| B'1: the slab MoE's contributions in L1 | 936e6b36, 8b349221 | 3,013 / 4,945 / 5,394 -> 3,111 / 5,079 / 5,560 | bit-equal |
| The tail fold, with the measured plan costs on both sides | 187334f3 | 3,110 / 5,079 / 5,645 -> 3,776 / 5,517 / 5,707 | TTFT -56 .. -66 ms |
| The records round: costs, fold, the QSA split, the tree softplus | 187334f3, bce80c22, 8adf8f64, a11f69e4 | 3,092 / 5,079 / 5,564 -> 3,760 / 5,551 / 5,779 | own records; Ref A' 11 / 22, G7 50/50 |

Output went from 151 / 144 / 137 tok/s at the start to 157 / 147 / 139 at the end (the records round's means; base 151 / 143 / 137 in
the same A/B). No lever here changed a decode program: a verify step still takes 11.2-11.3 / 12.2 / 12.7 ms at 1K / 4K / 32K (11.30 /
12.17 / 12.65 at the start, [decode-output-parked.md](decode-output-parked.md)). The gain is fewer steps: the new prompt state gives
other text, and MTP accepts more of its drafts.

The lever docs: [prefill-rp3b-indexer.md](prefill-rp3b-indexer.md), [prefill-rp3-qsa.md](prefill-rp3-qsa.md) (§8 block ids, §9 the
split), [resident-handoff-cost.md](resident-handoff-cost.md), [prefill-rp2b-gdn.md](prefill-rp2b-gdn.md),
[prefill-rp1-slab-moe.md](prefill-rp1-slab-moe.md) (§21 B'1), [prefill-tail-fold.md](prefill-tail-fold.md). The levers before this
day (the ring, the PLE one pass, the fused gated residual, records round 2) are in [../progress.md](../progress.md).

## 6. Levers that did not make it

- **The column layout for the routed experts (G1).** It spread every expert's intermediate over the four chips to balance the MoE. It
  was correct on the device, but the 2-row step that serves MTP's verify was only 0.004 / 0.022 ms faster at 1K / 32K, against the
  0.4 ms the gate needed: the partial exchange ate the balance gain. The layout stops there; nothing of it serves.
  [moe-balance-plan.md](moe-balance-plan.md) §6.2.1.
- **Output toward 170 tok/s.** Output stayed at 151 / 144 / 137 tok/s at 1K / 4K / 32K with K = 1 MTP (11.30 / 12.17 / 12.65 ms a
  verify step, 2026-12-05). Reaching 170 needs the step 1.26 / 1.86 / 2.47 ms shorter. The column split above was the planned lever.
  The levers left are estimates that need weeks of work. Modelled, not measured: K = 1 with the trims gives about 156 / 151 / 148;
  K = 2 with the trims and Alt G gives 172-179 / 163-169 / 161-167. No combination reaches 170 at 32K, so the output work is parked:
  [decode-output-parked.md](decode-output-parked.md).
- **2b, a sparse verify's stage 1 shared by its rows.** Correct, faster at 4K, slower at 32K (-0.078 / -0.074 / +0.112 ms a 2-row step
  at 1K / 4K / 32K). Parked: `tt/resident/README.md` (2b).
- **The demo's reduce-scatters on the ring.** About 28 ms a 2,048-row slab near 30K still run on the line topology; moving them needs a
  demo patch and a cache rebuild. Not started ([../progress.md](../progress.md), 2026-12-05, the ring).

## 7. Known limits

- **Output is under the stop line** at every length (92% / 86% / 81% of 170). It is a property of the decode step, not of the
  prefill work above (§6).
- **The Q2_0 bar is a stand-in.** No desktop RTX 5090 run of the Q2_0 pack exists; a current engine on that pack may be faster than
  the IQ3_S numbers used here.
- **Two runs a length.** The bar's runs take a median of three. Output moves with MTP's acceptance, which moves with the text.
- **Records gate every start.** A lever that moves the bits needs its own records, Ref A' and G7 before it serves (§3).
- **Measured to 32K.** The engine allocates 131,072 tokens of context; longer prompts were not part of this bar.
- **The upstream demo.** Deviations found in it, and how tt-strata avoids them, are recorded in the internal lever docs above
  ([prefill-ple-onepass.md](prefill-ple-onepass.md), [prefill-tail-fold.md](prefill-tail-fold.md) §5).
