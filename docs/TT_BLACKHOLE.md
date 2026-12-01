# Strata on Tenstorrent Blackhole (experimental)

> **Hosts after 2026-12-01 (ADR-017):** this page describes the Galaxy run of M1 (tray 2, `tt/tools/chip`, line 41-45-46-47). On T1/T2 there is no lease tool or sandbox, the demo's public profile (`tt-quietbox-2` on T2) decides the chips, and commands run directly; the T2 bring-up is in `docs/phases.md` ("T2 bring-up") and `docs/progress.md`.

Status 2026-11-12, milestone M1. Strata's server, web app and APIs are unchanged; only the engine process is new (`tt/engine/`).
It serves **Qwen3.8-Flash-Next** (text only, all 512 routed experts) on a **line of four connected Blackhole chips**, started from a normal Strata run-config.
Every number below was measured on one machine, a Blackhole Galaxy (tray 2, chips `41-45-46-47`), and the evidence files are named. Speed numbers come from a line whose chips have x1 PCIe links (one has x8) and are a reference, not a result.

## What works
| | |
| --- | --- |
| Model | `Qwen/Qwen3.8-Flash-Next` at revision `f5d08274bafd` (the original BF16 weights), experts packed to bfp4_b by the demo's own converter |
| Chips | four connected chips in a 1x4 line (tensor parallel 4, fabric 1D). `tt/engine/engine_profiles.py` offers five lines of tray 2 (induced paths with the fewest links to other trays, plus `45-46-47-48`); only `41-45-46-47` has been run |
| Context | up to 32,704 tokens per request (allocated 32,768); 262,144 is a later milestone |
| Requests | one at a time (batch 1); greedy and sampled (temperature, top_p, top_k up to 32, min_p, penalties with temperature above 0, seed); no images, no `logprobs`, no `logit_bias`, no speculative decoding |
| Server | Strata's unmodified `serve/server.py`: OpenAI and Anthropic APIs, streaming, STOP, `--idle-unload` |

## Measured (2026-11-12)
| What | Result | Evidence |
| --- | --- | --- |
| The demo's start-up replay (12 CPU greedy records, no MTP) | `json` record 96/96 at every start; 2 of 12 records identical, the others leave the CPU stream at a near-tie (Ref A logprob gap at most 0.62 nat) | `docs/tt/evidence/m1-d6-e1-2026-11-12.json` |
| Real layers against the demo's torch oracle | PCC 0.99 and above (GDN and QSA layers, MoE with BF4 experts 0.986-0.989) | `m1-d4-d5-2026-11-12.json` |
| Real server, HTTP | correct answers (greedy, streamed, the server's own sampling defaults with penalties); server `kill -9` ends the engine gracefully in 1.2 s; `--idle-unload` frees the chips and the next request reloads the engine (105 s) | `m1-e-2026-11-12.json` |
| Repeated greedy runs from fresh prefills | identical (3 x 2 prompts, 96 tokens each) | `docs/tt/gates.md` G8 |
| GSM8K, first 50 problems (greedy, non-thinking template, up to 1,024 new tokens) | **49 of 50** (the miss was cut at the token limit) | `docs/tt/gates.md` G7 |
| Short-context quality against the float32 CPU reference (`data/quant_quality/v1`, 4,995 positions) | top-1 **87.37%**, mean KL **0.1420**, perplexity 4.084 vs 4.030; the initial thresholds (92%, 0.06) are **not met**; reported, not optimized | `docs/tt/gates.md` G6 |
| Time to start | 101-108 s with warm JIT caches, 527 s the first time | `docs/progress.md` |
| Prefill of a 32,000-token prompt (x1 chips, reference only) | 42.4 s (756 tok/s); `PP` lines at most 0.2 s apart; STOP inside it takes 0.205 s | `m1-e-2026-11-12.json` |
| Decode (x1 chips, short context, reference only) | about 40 tok/s | `m1-d6-e1-2026-11-12.json` |

The quality numbers are what this weight format gives (the demo rounds the original BF16 experts to 4 bits with a shared exponent per 16 values, nothing calibrated). Strata's own recommended 3-bit pack scores 87.9% / 0.142 against Q8_0 by the same tool (`docs/MAC.md:184`), so the result is in the range Strata ships on other hardware; the references differ and this is for scale only.

## Run it
Everything that touches a chip goes through `tt/tools/chip` (lease of the chips, `TT_VISIBLE_DEVICES`, CPU pinning, namespace sandbox); the engine does this itself. The runbook with every step and its expected output is `docs/tt/bringup.md`.
1. **Software.** tt-metal at tag `v0.83.0-dev20261107` (`PINS.md`, `docs/tt/tt-metal-pin.md` has the build recipe); the demo's Python environment. Host firmware 19.13.1.0 and KMD 2.10.0 are what this was run on (older than the tested stack of tt-metal, and it worked).
2. **Checkpoint** (360 GB, 131 shards): the demo's `tools/download_checkpoint.py`, which verifies every shard's SHA-256.
3. **Tokenizer directory** for Strata's server, from the header of a Strata GGUF pack: `python3 tt/serve/make_tokenizer_dir.py SHARD1.gguf OUT_DIR --verify`.
4. **BF4 expert cache** (65 GiB, 49 layers, 13 s per layer, resumable; it binds to the line, so choose the line first): `tt/tools/run_demo_mode.sh LABEL 3600 prepare --stage-limit 16`, repeated until the inventory reports 0 missing (it refuses to start with less than 60 GB free).
5. **Run-config:** `python3 tt/serve/make_run_config.py --line tray2-41-45-46-47 --tokenizer OUT_DIR --checkpoint CK --cache-root ROOT --out cfg.json` (speculative decoding off, no vision, a long READY deadline).
6. **Serve:** `python -m serve.server --engine strata --config cfg.json --port 8080`. The server starts the engine, which leases the chips and takes about two minutes to be ready.
7. **Check it:** `tt/tools/engine_smoke.py` (protocol), `tt/tools/server_e2e.py` (through the real server), `strata-tt-engine --serve --backend demo ... --score set.ids.json --score-out run.tsv` and `tools/quant_quality.py compare` (quality).

## Things to know
- **Other trays share Ethernet links with this one.** Opening or closing the mesh resets the Ethernet cores of the four chips, including the 8 links that lead to other trays (`docs/tt/ethernet-r15.md`). Tell the owners of the neighbouring trays before the first start; the line with the fewest such links (8) was chosen. Never use `tt-smi` resets or `tt-flash` from this repo (`CLAUDE.md`).
- **The server's `kill -9` is survivable.** Strata's server sets the engine to die by SIGKILL when the server dies; the engine replaces that with SIGTERM plus a 120 s deadline so that the mesh is closed first (`tt/engine/engine_lifeline.py`, ADR-015 decision 7).
- **Penalties need a temperature.** Greedy requests with a presence, frequency or repetition penalty are refused by the server (plain argmax); the server's non-thinking defaults (temperature 0.7, presence penalty 1.5) work.
- **`top_k` above 32 is clamped to 32** (the demo's device sampler limit); `penalty_last_n` is ignored (the demo's sampler penalizes over its own history).
- **A prefix is reused** when a request starts with the previous one (`RESUME n`); a stopped request leaves the engine usable.

## Known issues
- The quality gate G6 is missed (above). The cause of the loss beyond the 4-bit experts (Ref B4 alone: 90.31% / 0.0923) is not separated: bfloat16 activations, fused kernels and other ops' precision all contribute.
- The demo's own test `test_gdn_rows_device` fails at this tag: its fused kernel uses a frozen copy of an older softplus (about 1e-4 relative from exact) and the test wants bit equality with this tree's improved stock softplus. The device reproduces the frozen numerics exactly; the test is not edited (`docs/progress.md`, 2026-11-12, D3).
- Not done yet: context above 32,704 tokens, speculative decoding (MTP), the 8-chip and single-chip modes, the Q2_0 and IQ3_S packs (M1.5), a comparison of GSM8K with the float32 reference's own answers.

## Where things are
`tt/engine/` the engine (`engine_protocol.py` the line protocol, `engine_demo.py` the upstream session, `engine_lifeline.py`, `engine_profiles.py`), `tt/tools/` the lease tool and the test drivers, `tt/serve/` run-config and environment helpers, `tt/ref/` the float32 CPU reference,
`docs/tt/` the notes (protocol, bring-up, gates, ethernet), `docs/adr/ADR-015-engine-process-and-line.md` the decisions, `docs/progress.md` the dated log with evidence paths, `PINS.md` the pins.
