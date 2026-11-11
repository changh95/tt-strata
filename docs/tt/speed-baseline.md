# Speed baseline: what Strata publishes and how we compare (M0 item 10)

Read on 2026-11-11 in the clone at `dbb2d168`. Nothing here was measured by us.

## The published numbers
`docs/DETAILS.md:43-73`, "Speed (measured)": prompt and output tokens/s at 1K, 4K, 32K, 64K, 128K, 262K for the ISTA packs Q2_0, IQ3_XXS,
IQ3_S, the IQ2_XS row (Swift 1.5's IQ2_XS, `DETAILS.md:48`) and Coder. Raw data: `bench/results/2026-09-29-speed-0126/matrix.json`
(25 records: 5 packs x 1K, 4K, 32K, 64K, 128K; the 262K cells are carried over from 0.1.22). The README (`README.md:75-83`) lists only
DeepSeek V4.1-Flash values, so it is not a Qwen baseline.

Rows that matter to us (tokens/s; engine 0.1.26; prompt / output):

| Pack | 1K | 4K | 32K | 64K | 128K | 262K |
| --- | --- | --- | --- | --- | --- | --- |
| Q2_0 | 536 / 87.3 | 1,299 / 93.0 | 2,171 / 81.8 | 2,126 / 76.2 | 2,107 / 73.7 | 1,304 / 60.3 (0.1.22) |
| IQ3_S | 427 / 52.4 | 913 / 53.3 | 1,624 / 48.3 | 1,640 / 46.3 | 1,443 / 45.5 | not measured |

Hardware of every published row: RTX 5070 12 GB on PCIe 5.0 x16, Ryzen 5 7600 (6 cores), 64 GB DDR5-5200, Windows 10
(`bench/results/2026-09-29-speed-0126/README.md:3`). Experts that do not fit in the 12 GB card are computed on the CPU.

## The method
`bench/results/2026-09-29-speed-0126/README.md:3-6` (same as 0122, 0114): one-shot runs with what setup writes: `--prefill auto`, the shipped
expert profile, `--expert-cache auto`, 8-bit KV above 4K, KV streaming (`--kv-resident 32768`) from 64K, MTP (`--spec 4 --spec-min-p 0.5`),
greedy, 256 generated tokens, images off, one code-agent prompt per length. Prompt sizes in `matrix.json` for Q2_0: 1,017 / 3,562 / 31,566 /
64,162 / 128,478 tokens; the 262K row is a 259,943-token prompt (`DETAILS.md:45-48`). Per record: `decode_tok_s`, `prefill_tok_s`, `ttft_s`,
`spec_accept`, `tokens_per_round`, `decoded`, `wall_s`. Output speed moves by several percent with the text (draft acceptance,
`0126 README:34-35`).

## What cannot be reproduced exactly
The prompts are token-id files `bench/prompts/*/...-code-agent.ids` (`bench/results/2026-09-28-speed-0114/README.md:3-6`). They are not in the
repo (the only `.ids` files are `tools/qwen35/parity_prompts.ids` and two community `benchy-*.ids`). The frozen fixtures that do exist,
`bench/prompts/standard-v1` (`strata bench run`, thinking on), have only a short prompt, 4K and 16K.

## What we do
- Same tiers (1K, 4K, 32K, 64K, 128K, 262K), same prompt sizes within 2% (`standard-v1` uses the same 2% tolerance), same 256 generated tokens,
  greedy, speculative decoding on and off.
- Our own deterministic code-agent prompts: built from files of this repo with a fixed recipe, tokenized with the model's tokenizer; the recipe
  and the SHA-256 of the token ids are stored with the results, so the workload is frozen and repeatable, but **equivalent, not identical**.
  The table says so.
- Speeds from Strata's own fields: prefill tok/s = prompt tokens read / `prompt_ms` and decode tok/s = generated / `decode_ms` of the `DONE` line
  (`serve/server.py:1568-1590`), TTFT as the server reports it. `strata bench run` (`docs/BENCHMARK_PROTOCOL.md`) is run too where it applies.
- Every row of the final table states, for both sides: hardware, link width, weight source and format (pack tier; device format bfp4_b/bfp8_b),
  engine version, speculative decoding, prompt source. Ours reads about twice the bytes per token of a 2-bit pack in tiered mode (R11).
