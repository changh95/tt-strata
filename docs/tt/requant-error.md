# Requantization error of the Q2_0 pack in bfp4_b and bfp8_b (M0 item 11, part 2; risk R11)

Measured 2026-11-11, on the CPU, with no chip: `tt/tools/requant_error.py` (run through `tt/tools/chip run --none`, log `/home/ttuser/experiments/strata-data/logs/requant-error-q2_0.log`; raw numbers `docs/tt/evidence/requant-error-q2_0.json`;
this table `tt/tools/requant_report.py`).

## Method
- `W` = a tensor of the ISTA Q2_0 pack (`ed59f92`), dequantized with Strata's own ggml code (`tt/tools/dequant.py`: Q2_0 equals a numpy formula of the documented layout, nine other types equal the independent `gguf-py`, and on 12 real pack tensors the maximum
  difference is 0.0). `W` is the weight of Ref A', the "pack function" of ADR-013.
- `Wq` = `W` through the block-float format with `tt/tools/bfp.py`: 16 consecutive values share an exponent; bfp4_b keeps a sign and 3 mantissa bits, bfp8_b a sign and 7. The encoder is **bit-exact with tt-metal's C++ row packer** (`bfp_simd.hpp`, scalar, AVX2 and AVX-512;
  `tt/tests/test_bfp.py`) and decodes by `convert_bfp_to_u32`. The table is the relative Frobenius error `||W - Wq|| / ||W||`.
- "Along K" groups the 16 values along the input dimension (contiguous in the pack); "along N" along the output dimension (the layout of a transposed weight). The Gaussian column is the same format applied to a Gaussian tensor of the same shape and standard deviation
  (what a continuous BF16 weight would see). "Zeroed" is the share of non-zero weights that become exactly zero in bfp4_b.
- Sample: 45 expert matrices (gate, up, down; layers 0, 11, 23, 35, 47; experts 0, 255, 511), the dense tensors of 3 to 5 layers each (GDN, QSA, shared experts), the first 4,096 rows of `output.weight`, and `ple_key`. It is a sample of the model, not every tensor.

## Result
| class | tensors | pack types | bfp4_b, groups along K: mean (max) | bfp4_b, along N | bfp8_b, along K | bfp8_b, along N | bfp4_b on a Gaussian | zeroed by bfp4_b |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| experts.down | 15 | Q2_0 | 7.5% (7.9%) | 8.4% (9.0%) | 0.5% (0.5%) | 0.5% (0.6%) | 11.2% | 0.0% |
| experts.gate | 15 | Q2_0 | 7.5% (8.1%) | 8.8% (10.4%) | 0.5% (0.5%) | 0.5% (0.7%) | 11.3% | 0.0% |
| experts.up | 15 | Q2_0 | 7.6% (8.4%) | 8.7% (9.4%) | 0.5% (0.5%) | 0.5% (0.6%) | 11.3% | 0.0% |
| gdn.out | 4 | IQ4_XS, Q4_K, Q5_K | 12.2% (12.8%) | 12.6% (13.3%) | 0.8% (0.8%) | 0.8% (0.8%) | 11.5% | 15.9% |
| gdn.qkv | 4 | IQ4_XS, Q3_K | 10.6% (12.4%) | 11.1% (11.9%) | 0.7% (0.8%) | 0.7% (0.7%) | 11.3% | 3.9% |
| gdn.z | 4 | IQ4_XS, Q2_0, Q3_K, Q4_K | 10.6% (12.5%) | 11.0% (12.9%) | 0.7% (0.8%) | 0.7% (0.8%) | 11.5% | 7.9% |
| lm_head | 1 | Q5_K | 12.0% (12.0%) | 11.9% (11.9%) | 0.7% (0.7%) | 0.7% (0.7%) | 11.7% | 15.9% |
| ple.key | 1 | Q2_0 | 8.1% (8.1%) | 9.4% (9.4%) | 0.5% (0.5%) | 0.6% (0.6%) | 11.3% | 0.0% |
| qsa.k | 3 | IQ4_XS, Q3_K, Q6_K | 13.2% (15.6%) | 11.2% (12.0%) | 0.8% (1.0%) | 0.7% (0.7%) | 11.4% | 15.4% |
| qsa.o | 3 | Q4_K, Q5_K | 12.2% (12.3%) | 12.5% (12.6%) | 0.8% (0.8%) | 0.8% (0.8%) | 11.3% | 16.2% |
| qsa.q | 3 | IQ4_XS, Q2_0, Q3_K | 10.4% (13.2%) | 10.5% (12.2%) | 0.7% (0.8%) | 0.7% (0.8%) | 11.6% | 6.0% |
| qsa.v | 3 | Q4_K, Q5_K | 14.1% (14.6%) | 12.9% (12.9%) | 0.9% (1.0%) | 0.8% (0.9%) | 11.2% | 23.4% |
| shared.down | 5 | IQ4_NL, Q2_0, Q5_0, Q8_0 | 11.0% (14.2%) | 11.4% (13.4%) | 0.7% (0.9%) | 0.7% (0.9%) | 11.2% | 9.6% |
| shared.gate | 5 | IQ4_XS, Q2_0, Q3_K, Q4_K | 11.1% (13.1%) | 11.7% (13.2%) | 0.7% (0.9%) | 0.7% (0.9%) | 11.3% | 9.6% |
| shared.up | 5 | Q3_K, Q4_K, Q5_K | 11.0% (13.1%) | 11.8% (14.0%) | 0.7% (0.8%) | 0.7% (0.9%) | 11.2% | 7.1% |

## What it says
1. **Routed experts in bfp4_b: 7.5% on average (at most 8.4% over the 45 sampled matrices), against 11.3% for a continuous Gaussian.** The three-level lattice of Q2_0 sits well on the block-float grid, and no non-zero weight is flushed to zero. The estimate of R11
   ("up to about 14% on the +-d levels") was a worst case per level, not the matrix average. Grouping along K is a little better than along N (7.5% against 8.4-8.8%).
2. **The dense tensors must not be held in bfp4_b.** Their pack types (Q3_K to Q6_K, IQ4_XS) are not lattices; bfp4_b gives 10-14% error and **flushes 4-23% of the non-zero weights to zero** (qsa.v 23%, lm_head and gdn.out 16%): too coarse. In bfp8_b they cost 0.7-0.9%, which
   is negligible next to a 3-5-bit pack. This is the format plan already in `docs/tt/budget.md` (experts bfp4_b; everything else bfp8_b).
3. **bfp8_b for the experts costs 0.5%**: near-lossless, at 5.2 MB per expert (all 24,576 experts about 128 GB, so it only fits on 8 chips). A faithful 8-chip mode is therefore possible for correctness testing of the engine against Ref A', separate from the capacity modes.
4. What this does not show: the effect on the model's output (KL, top-1). A 7.5% relative weight error on top of a 2-bit pack's own error (not known here: it needs the original checkpoint) may or may not move the logits visibly: that is the M1.5 gate against Ref A'.
5. Layout: along K is the better grouping for the experts, but the demo's own expert layout will decide it in M1; the difference is about one percentage point.

## Limits
A sample, not the whole model (5 of 48 layers for the experts, 3 to 5 for the dense tensors, 4,096 of 248,320 rows of the head); weight error only; one pack tier (Q2_0). IQ3_S and the other tiers have different lattices and are not measured.
