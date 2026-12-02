# M1 gates: what is measured, with which tool, and where it stands

Written 2026-11-11 (M1 stage C). The thresholds come from CLAUDE.md "Gates"; this page says how each one is measured and keeps the numbers measured so far.
A line is only marked **done** when the number is in `docs/progress.md` with an evidence path. Device gates (G5-G9) were run from 2026-11-12 on the line 41-45-46-47 (bring-up D1-D6, stage E; evidence in `docs/tt/evidence/`).
**T2 (QuietBox 2), 2026-12-02:** G5-G9 measured again on the QuietBox 2 with the same results (G5 pass at every start, G6 87.37% / 0.1420 with every segment equal to the Galaxy's, G7 49/50, G8 and G9 pass): `docs/tt/evidence/t2-gates-2026-12-02.json`. The table below keeps the Galaxy's runs.

## Scope note (2026-11-11)
The goal is Strata's engine running on Blackhole, not better model quality. So: G0-G3 (the reference is trustworthy) are done and stay as they are. **G4 and G6 are numbers we report, not targets we optimize**: Ref B4 (the demo's plain rounding of the original weights) measured top-1 90.31% / KL 0.0923 against Ref A, which is below the initial 92% / 0.06;
Strata's own recommended 3-bit pack scores 87.9% / 0.142 against Q8_0 by Strata's own tool (`docs/MAC.md:184`), so the initial bar is stricter than what Strata ships. The thresholds stay as written until the owner changes them by ADR. What decides whether the engine is correct is G5 and G8-G9 (the device reproduces the CPU reference of the same weights, repeats are bit-identical, the server path works).
The quantizer work of ADR-016 (GPTQ on the BF4 grid) is shelved; its pilot numbers are in `docs/progress.md`.

## References
| Name | What it is | Files (outside the repo: `strata-data/ref/`) |
| --- | --- | --- |
| Ref A | float32 forward of the original BF16 checkpoint on the host CPU, teacher-forced, layer-major (`tt/ref/ref_a.py`, FP32 patches of the demo's oracle in `ref_oracle.py`) | `ref-a-quality.tsv` (5 x 1,000 tokens), `ref-a-records.tsv` (the demo's 13 greedy records), `ref-a-quality.routing.pt` |
| Ref B4 | Ref A with the routed experts rounded to the BF4 values the device holds (`--experts bf4`, the demo's own `bfp4_round`). A CPU estimate of the quantization error, a lower bound of the device's error (the device also rounds other ops) | `ref-b4-quality.tsv` |

## Gates
| # | Gate | Threshold | Tool | Status |
| --- | --- | --- | --- | --- |
| G0 | Checkpoint is the pinned revision | 145/145 files sha256-verified | the demo's `tools/download_checkpoint.py` | **done** (progress.md, 2026-11-11) |
| G1 | The demo's CPU components equal the official `qwen4_exp` of Transformers 5.16.1 on the real weights | all pass | the demo's no-device tests with `QWEN38_CHECKPOINT` and `QWEN38_TRANSFORMERS_SRC` | **done**: 67 passed, 0 skipped; whole suite 1,489 passed |
| G2 | Ref A is the demo's oracle with only its dtype guards changed | layer-wise PCC of FP32 vs the demo's BF16 run near 1; the same-code FP32 runs equal | `tt/ref/check_ref_a.py layers` + `compare` (layers 0-3, 96 tokens) | **done**: FP32 stock vs driver loop relative error 0.00000; BF16 vs FP32 PCC 0.99994-0.99997 (relative error 0.9-1.1%) |
| G3 | Ref A agrees with the demo's CPU greedy records (a different run of the same model) | `json` record 96/96; every record at least 94% | `check_ref_a.py record-agree --record all` | **done**: 1,110 / 1,128 (98.4%); `json` 96/96; all 18 misses are near-ties (gap at most 0.32 nat) |
| G4 | Estimate of the BF4 error on the quality set (Ref B4 vs Ref A) | same as G6, as an early warning | `tools/quant_quality.py compare ref-a-quality.tsv ref-b4-quality.tsv` | **measured: FAILS the G6 thresholds** (top-1 90.31%, mean KL 0.0923; see below) |
| G5 | The demo's startup replay on the line | `json` record 96/96 (`--acceptance --require-json-96`), speculative decoding off | bringup D6, and at every engine start | **done** (2026-11-12): the demo's acceptance run passes (`json` 96/96, `gate_pass: True`); every engine start repeats the replay (12 records, the `json` gate) and logs it: all 10 engine starts of 2026-11-12 up to the GSM8K run (the four starts of the real-server run, four smoke runs, two scoring runs) logged `gate_pass=True`, none failed |
| G6 | Short-context quality on the device | top-1 >= 0.92 and mean KL <= 0.06 vs Ref A on `data/quant_quality/v1` | `strata-tt-engine --score .../set.ids.json --score-out run.tsv`, then `quant_quality.py compare ref-a-quality.tsv run.tsv` | **measured: FAILS the thresholds** (2026-11-12: top-1 87.37%, mean KL 0.1420, PPL 4.084 vs Ref A's 4.030; see "G6 result"). A reported number, not a target we optimize |
| G7 | GSM8K first 50 | engine >= Ref A - 2 | `tt/tools/engine_gsm8k.py` (the engine, greedy, token ids from `tt/ref/gsm8k.py build`) and `tt/ref/gsm8k.py score` | **measured: 49 of 50 correct** (2026-11-12, non-thinking template, up to 1,024 new tokens, 600 s for the 50 on the line; 49 ended by themselves, the one miss, `gsm8k-012`, hit the 1,024-token limit and was cut). The comparison the gate asks for, with Ref A's own answers, was **not run**: Ref A is a float32 CPU forward and free-running generation with it (50 answers of about 300 tokens, each token a pass over all layers) was not attempted; the number stands on its own (`strata-data/ref/dev-gsm8k50-answers.jsonl`) |
| G8 | Repeated greedy runs are bit-identical | identical token streams | `tt/tools/engine_smoke.py --phases start,bitexact,quit` | **done** (2026-11-12): the `json` and the `chat` request, three times each with the other prompt in between so that every run prefills afresh (no `RESUME`), give identical 96-token streams; the `json` stream equals the CPU record. Also: the same request repeated with prefix reuse is identical, and the startup replay and the real-server runs reproduce their answers at every one of the engine starts |
| G9 | Strata's unmodified server end to end | tokens in OpenAI response; STOP, QUIT and server kill behave | `tt/tools/server_e2e.py`: Strata's real server in front of the real engine | **done** (2026-11-12): correct answers over HTTP (greedy, streamed, server defaults), server stopped by SIGTERM takes the engine down, server `kill -9` ends the engine gracefully in 1.2 s, idle unload frees the chips and the next request reloads (`docs/tt/evidence/m1-e-2026-11-12.json`) |
| N/A | speculative decoding on and off: greedy agreement **reported** (ADR-018, 2026-12-02) | share of agreeing tokens, first divergence and its logit gap | P1 Stage 1 | MTP was off in M1 |

## How to rerun the CPU part
With the demo's interpreter (`strata-deps/tt-metal/python_env`), `TT_VISIBLE_DEVICES=` (empty: no chip) and `taskset -c 1-7,9-15`, never while the engine serves (ADR-017; on the Galaxy this went through `tt/tools/chip run --none`).
On T2 (2026-12-02) Ref A for the quality set took 357 s (14 threads, cold page cache).
Ref A for the quality set took 5 min 15 s, for the 13 records 7 min 36 s (16 cores, page cache warm); one layer for 96 tokens takes about 1 s.

    ref_a.py --checkpoint CK --items data/quant_quality/v1/set.ids.json --out ref-a-quality.tsv --work WORK --routing ref-a-quality.routing.pt
    check_ref_a.py record-items --record all --out records.jsonl ; ref_a.py ... --items records.jsonl --out ref-a-records.tsv ; check_ref_a.py record-agree --tsv ref-a-records.tsv --record all
    ref_a.py --experts bf4 ... --out ref-b4-quality.tsv

## G4 result (2026-11-11): RTN BF4 of the original weights misses the gate
`quant_quality.py compare --segments ref-a-quality.tsv ref-b4-quality.tsv` (4,995 positions, routed experts of all 48 layers rounded with the demo's `bfp4_round`, everything else float32):

| segment | top-1 | mean KL | PPL (B4 / A) |
| --- | ---: | ---: | ---: |
| code | 95.10% | 0.0497 | 2.012 / 2.046 |
| docs | 84.88% | 0.1221 | 9.994 / 10.073 |
| english | 89.99% | 0.0426 | 4.241 / 4.225 |
| multilingual | 94.49% | 0.0343 | 2.701 / 2.704 |
| agent | 87.09% | 0.2126 | 4.442 / 4.514 |
| **all** | **90.31%** | **0.0923** (p99 1.31) | 3.999 / 4.030 |

Best exponent per block (`--experts bf4best`, the shared exponent chosen for the smallest weight error; 8 min 17 s): **all 90.19% / 0.0932** (p99 1.53), PPL 3.924; code 95.8 / 0.042, docs 82.6 / 0.125, english 90.5 / 0.044, multilingual 94.9 / 0.032, agent 87.2 / 0.222.
No gain: the weight error is not what the output feels. Verified on the CPU that the block structure of the emulation is the device's (`tt/quant/check_layout.py`: all 204,800 W0/W1 and 102,400 W2 runs of 16 values per expert are 16 consecutive outputs at one input index, both rings) and, by reading `bfp_simd.hpp`, that grid values pack without loss. ADR-016 decides the remedy.

Gate: top-1 >= 0.92 and mean KL <= 0.06. Both miss, by 1.7 points of top-1 and by 1.5x in KL. The perplexity on the true next token does not get worse, so the loss is in the argmax of near-ties and in the tail of the distribution, mostly in `docs` and `agent`.
This is a lower bound for the device (the device also runs bfloat16 activations and fused kernels). The gate stays as it is. Remedies that keep the device format (the packer is lossless for values already on its grid, so any better quantizer can feed it): an error-minimizing choice of the shared exponent
per block, then GPTQ with calibration (ADR-003); per-class formats and a gate change by ADR are the other two options and need the owner. See ADR-016.

## Reading G4 (Ref B4)
If Ref B4 already misses the G6 thresholds, the device cannot pass them with this weight format: the rounding of the experts alone costs too much. Then the next steps are the ones listed in the M1 plan:
report the numbers, then per-class formats (for example bfp8_b for the experts that matter most), a GPTQ CPU port (ADR-003), or a gate change by ADR with the owner's OK. The gate is not loosened silently.
If Ref B4 passes, G6 on the device can still fail for other reasons (bfloat16 activations, fused kernels), so G6 stays a device measurement.

## G6 result (2026-11-12): the engine on the device, against Ref A
`strata-tt-engine --score data/quant_quality/v1/set.ids.json` on the line 41-45-46-47 (five segments of 1,000 tokens, teacher-forced, full logits for every position, 5 min 53 s including start-up), then `tools/quant_quality.py compare --segments ref-a-quality.tsv dev-quality.tsv` (`strata-data/ref/dev-quality.tsv`):

| segment | top-1 | mean KL | PPL (device / Ref A) | Ref B4 for comparison (top-1 / KL) |
| --- | ---: | ---: | ---: | ---: |
| code | 93.99% | 0.0711 | 2.087 / 2.046 | 95.10% / 0.0497 |
| docs | 76.78% | 0.2187 | 10.616 / 10.073 | 84.88% / 0.1221 |
| english | 88.89% | 0.0664 | 4.273 / 4.225 | 89.99% / 0.0426 |
| multilingual | 92.59% | 0.0532 | 2.774 / 2.704 | 94.49% / 0.0343 |
| agent | 84.58% | 0.3006 | 4.326 / 4.514 | 87.09% / 0.2126 |
| **all (4,995 positions)** | **87.37%** | **0.1420** (p99 2.23) | 4.084 / 4.030 | 90.31% / 0.0923 |

The gate (top-1 >= 92%, mean KL <= 0.06) is missed, by 4.6 points and a factor 2.4. The device is below Ref B4 in every segment, as expected for a lower bound (B4 rounds only the experts and computes in float32), but the whole of the extra loss (B4 to device, 90.3% to 87.4%) is not explained: it is some mix of bfloat16 activations, the fused kernels (including the frozen softplus of `docs/progress.md` 2026-11-12, D3) and the other ops' precision, and no experiment has separated them. The perplexity on the true next token is 1.3% above Ref A's (B4: 0.8% below), so the model is not broken; the loss is again in near-ties and in the tail.
Evidence that the device computes the model it should: layers match the demo's torch oracle at PCC 0.99 and above (D4), the demo's startup replay passes at every start, the `json` record is reproduced 96/96, and the ten places where the device leaves a CPU record are near-ties of Ref A (logprob gap at most 0.62 nat).
The threshold is not changed. Strata's own pack of 3 bits scores 87.9% / 0.142 against Q8_0 by the same tool (`docs/MAC.md:184`); this device run sits at 87.4% / 0.142 against a float32 reference, so what Strata ships on other hardware is in the same range, but the references differ and the comparison is for scale only.
