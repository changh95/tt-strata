# CLAUDE.md: Strata on Tenstorrent Blackhole (tt-strata)

This repo is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT). Upstream's own conventions are in
`AGENTS.md` and `CONTRIBUTING.md`; read them before anything goes upstream. This file covers only the Tenstorrent work.
Plan and status: `docs/phases.md`, `docs/progress.md`. Decisions: `docs/adr/`. Pins: `PINS.md`.

## Goal
A Strata **engine** that serves Qwen3.8-Flash-Next (text only, all 512 routed experts) and DeepSeek V4.1-Flash-1017 on Tenstorrent Blackhole.
Strata's server, web app and OpenAI/Anthropic APIs stay unmodified; only the engine process changes. First a WORKING,
CORRECT engine; speed after that. Goal = the engine runs correctly on the device; model quality is reported as a number, not tuned (owner, 2026-11-11).

Target hardware (owner, 2026-11-19 and 2026-12-01; `docs/phases.md`). The Galaxy of M0/M1 was only a fast development machine.
| Target | Hardware | Must run |
| --- | --- | --- |
| **T2** | **QuietBox 2**: 2x p300c = 4 Blackhole chips in one ring; demo profile `tt-quietbox-2` (this host) | Qwen3.8-Flash-Next (all experts resident, 1x4; the FABRIC_1D_RING fabric in serving from 2026-12-05) and DeepSeek V4.1-Flash (host tier) |
| **T1** | one **p150a** (PCIe Gen5 x16) in a desktop with an RTX 5090 | Qwen3.8-Flash-Next (single chip, tiered experts) |

- Priorities, in order: correct output > works in BOTH single-chip and multi-chip mode > 262,144-token context >
  decode tok/s > TTFT.
- **Current focus (owner, 2026-12-02): milestone P1** (`docs/phases.md`): Qwen3.8-Flash-Next on T2 from Strata's packs (Q2_0, then
  IQ3_S), faster than Strata on ONE RTX 5090 with the same pack at 1K/4K/32K. **Stop rule (owner, 2026-12-02): once the speed comes close to
  the 5090, stop P1 and move to DeepSeek V4.1-Flash from its Strata pack.** "Close" (owner, 2026-12-02): BOTH prompt and output tok/s
  at 1K, 4K and 32K reach about 90% of the 5090 values (output >= 170 tok/s with MTP on; prompt >= 1,578 / 4,825 / 5,692 tok/s;
  `docs/tt/speed-bar.md` "Stop line"). Order (owner, 2026-12-03): decode (resident engine) first; prefill keeps its demo-level
  levers; a structural prefill redesign is planned after decode. MTP allowed (ADR-018). The owner suggests a *resident engine* (one persistent
  program per chip per decode step; `https://huggingface.co/changh95/qwen3.8-27b-p300x2`, the owner's own, same hardware) as one option:
  use it if the measurements say it is the better route, not because it was suggested.
  Changes to the pinned demo are allowed as patch files in `tt/patches/`, applied on a branch of `strata-deps/tt-metal` (never `~/tt-metal`).
  **DeepSeek V4.1-Flash on T2 comes later and stays in scope:** no choice may block it (host tier, pins, fabric, DRAM and host RAM budget).
- **P1 closed (owner, 2026-12-06):** Qwen speed work on this stack stops. Prompt passed the stop line at 1K/4K/32K (the LOO round's
  full config serves); output stayed ~150 tok/s (`docs/tt/decode-output-parked.md`). **Next (owner, 2026-12-06):** an engine on the
  tt-lab base (apbernalTT's bare-metal engine; the owner's teammate, permission given) with Strata's system techniques (expert
  offloading across device / host / CPU / SSD, multi-tier KV, prefix reuse, batching), for Qwen3.8-Flash-Next first, then DeepSeek
  V4.1-Flash, after an evaluation of tt-lab on T2. Models are Strata's packs (incl. the expert-pruned Coders), not the original.
  Results are published in our own repo; a new GitHub / HF repo for the new engine is the owner's later call.
- **tt-lab adopted, with a gate (owner, 2026-12-07; `docs/tt/ttlab-eval.md`):** milestone Q-L builds the new engine in this tree.
  tt-lab's source is vendored in `tt/lab/` (from 719936ff; our changes are ordinary commits on top), wrapped by a C API and driven by our
  Python engine shell as `--backend lab` (the process stays `strata-tt-engine`). Phase A: a Strata-pack converter, the shell, and gate A3:
  the converted Q2_0 pack on tt-lab must reach G7 >= 49/50, Ref A' hard <= 15, the stop line and within 5% of tt-lab's own weights,
  or we stop and report. Phase B (owner: before multi-user) is the expert tier: device pulls of pinned host RAM, expert slot tables,
  host fills with Strata's policies, the CPU expert lane, then the Coder pack (256 experts). Phase C (batching, multi-tier KV, prefix
  reuse) and DeepSeek get their own plans. Our tt-metal stack keeps serving (`pg-config.txt`) until A4 passes.
- Every model op runs on Blackhole, except that **CPU expert compute is allowed (owner, 2026-12-06)** where measurements choose it (the
  DeepSeek cold-expert CPU lane). The host runs the server and tokenizer, gathers embedding and n-gram rows, and may be a memory tier
  (pinned RAM read by device kernels over PCIe). **Batch > 1 is in scope (owner, 2026-12-06):** several users, batching, multi-tier KV.
- Out of scope: vision, YaRN beyond 262,144, X280/L2CPU, models other than these two.

## Language and style
- Talk to the owner in Korean (technical terms in English). Code, docs, ADRs and commit messages are English.
- Upstream's doc style: plain words, short sentences. No claim without a measurement; give numbers with what they were
  measured on. Speed is compared with the values Strata publishes: `docs/DETAILS.md` "Speed (measured)" (prompt and
  output tokens/s at 1K-262K; the README itself lists only DeepSeek values). Same prompts and method as
  `bench/results/2026-09-29-speed-0126`, and always state hardware, weight precision and engine version of both sides.
  Numbers from fnx, sjettTT or papers are references and are labelled as such.
- Small commits. `docs/progress.md` is append-only, with evidence paths. No new tags: a milestone's end is its `docs/progress.md`
  entry and commit (owner, 2026-12-02; `m0` and `m1` stay).
- Push small commits to `main` of the private tt-strata as work lands, without asking each time (owner, 2026-12-02; this replaces
  ADR-011's push on request). Check the diff for secrets and large files first. Publish nothing else without asking: the public fork,
  upstream, and issues or posts outside the private repo.
- Plan mode at the start of every milestone: restate acceptance criteria and the files to touch; wait for approval.
- Ask when something is ambiguous, expensive to reverse, or a fact here turns out false. Never guess silently.
- Never invent tt-metal, ttnn or fnx APIs: grep the pinned headers or package first and cite file:line.
- Use subagents to read big codebases (Strata, fnx, tt-metal); keep the main context for decisions.

## Device safety (hard rules, ADR-017)
T1 and T2 are single-tenant: every chip of the host is ours and there is no lease tool or sandbox (the Galaxy's `tt/tools/chip`,
ADR-012 and ADR-014 are superseded; they live at tag `m1`). The demo's public hardware profile decides the chips; `tt/engine/host_profiles.py`
detects it from sysfs. Facts of this host: `PINS.md` ("Host stack, T2").

- **One device process at a time.** UMD's per-chip `CHIP_IN_USE` lock makes a second process wait, which looks like a hang. Before a
  device run check that nothing holds `/dev/tenstorrent/*` (`tt/tools/run_demo_*.sh` and the engine smoke tools do it).
- Device tests carry `@pytest.mark.device` and run only when selected with `-m device`. Device-free runs of code that imports ttnn use
  `TT_VISIBLE_DEVICES=` (empty).
- **After a hang** (owner, 2026-12-01): kill our job, run `tt-smi -r` on this host's chips, write `docs/incidents/<date>.md`, then retry
  or report. Never kill a process that is not ours.
- **Never run:** `tt-flash`; `tt-smi -glx_reset*`; ipmitool power control or `raw 0x30 0x8b`; unloading the tenstorrent driver;
  reboot, shutdown, poweroff or kexec of the host; `setpci`; writes to `/sys/bus/pci` (reset, remove, rescan) or `/proc/sysrq-trigger`.
  The hooks in `.claude/hooks/` block these (best effort; they read command lines, not scripts). Start Claude Code in this repository's
  root so that the hooks load.
- Large pinned-memory tests (Stage E) go in steps (R3).
- **tt-lab on the device (owner, 2026-12-06/07):** allowed are its runtime L1 firmware (incl. its ERISC1 firmware), the KMD ioctls it
  calls (`docs/tt/ttlab-eval.md` §5), MAP_PEER_BAR PCIe peer-to-peer, ARC messages 0x23 (clock ceiling) and 0x34 (clock read), and
  its DRAM endpoint setting. Run `tt-smi -r` whenever the chips pass between tt-lab and tt-metal, in either direction (queue scripts do
  it, as `probes/p1/ttlab/ttlab-p3c-runs.sh`). Pins for device pulls use anonymous memory only. Pins over 1 GiB a chip (owner,
  2026-12-07, for B2's host copy: up to about 17 GB a chip, 68 GB in all; owner, 2026-12-16, for DeepSeek's cold IQ codes in
  prefill, D3-5: up to about 20.4 GB a chip, 81.6 GB in all) only after a stepwise probe (1 -> 4 -> 17 or 20.4 GB a chip),
  every word verified and AER/IOMMU checked at each step, stopping at the first error. The "Never run" list below still holds.
- **T2 has a broken fan (owner, 2026-12-02):** heat can lower speed. Every device run that measures speed runs under
  `tt/tools/thermal_log.py` (sysfs only): start below 50 C, log temperature, power and AICLK each second, SIGTERM our engine at 85 C or
  on a thermal trip. Report every speed number with its temperature and clock window.
- **Pinned uploads stay off** (`TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0`, set by `tt/serve/demo_env.py` and forced by the engine): a pin of the
  checkpoint's private file mapping livelocked in the kernel on T2, where only SIGKILL ends it (`docs/incidents/2026-12-02.md`).
- CPU (T2): 8 cores / 16 threads. Core 0 (+ sibling 8) is left to the OS and Strata's server; our jobs use `taskset -c 1-7,9-15` and the
  engine pins itself there by default. Keep weights in long-lived processes; never reload tens of GB per experiment.

## Model facts (checked at HF revision 812d96e1; evidence in `docs/recon/2026-11-10.md` and `docs/recon/2026-11-11-models.md`)
- `Qwen/Qwen3.8-Flash-Next` is the **post-trained** model (no base checkpoint is public) and it thinks by default.
  Qwen Community License 1.0: keep its notice with derived weights. Checkpoint: 131 BF16 shards, 360.0 GB (identical at three HF revisions).
- Weights (ADR-013): the reference models are the ones Strata ships, not the original checkpoint. Qwen: ISTA-DASLab GSQ-RCO GGUF packs
  (Q2_0 first, IQ3_S second): post-training quantization with learned grids and per-tensor IQ types, no fine-tuning. Staged: M1 runs from
  the original BF16, M1.5 switches to the pack through a host dequant -> device-format converter, with a pack-based reference (Ref A').
  Strata's own quality yardstick is Unsloth Q8_0, and Strata has no CPU-only engine, so our references are CPU forwards of our own.
- hidden 2560; 48 layers = 12 x (3 Gated DeltaNet + 1 QSA), each followed by MoE; vocab 248,320; untied embeddings;
  262,144 positions; 4 hyper-connection branches (hc_lowrank 320).
- QSA: 24 Q / 2 KV heads, head_dim 256, partial RoPE (64 dims); indexer 4 query heads + 1 key head, dim 128, keys mean-pooled
  4:1; budget 512 blocks = 2,048 tokens. Up to 2,048 tokens QSA equals dense attention.
- GDN: 16 QK / 48 V heads, dim 128, conv kernel 4, fp32 state 113.2 MB (+ 4.4 MB conv state) for all 36 layers.
- MoE: 512 routed experts, top-10 (fp32 softmax, renormalised, no bias), plus a shared expert; intermediate 640.
  One routed expert = 2,764,800 B in bfp4_b; 48 layers = 67.95 GB (69.36 GB with MTP).
- N-gram embedding: on layer index 1; 16 hash heads of ~20M x 160 values (128 shards), BF16, 102.4 GB (28.8 GB IQ4_NL in the packs); 5,120 B per
  token, gathered on the host.
- MTP: 1 QSA layer with its own 512-expert MoE; shares embed and lm_head; needs the 4 x 2560 = 10,240-wide backbone state.
- KV: 2,048 B per token per QSA layer in bf16 (13 layers with MTP = 26,624 B/token; backbone only 24,576).

## Strata integration
- The server starts the engine as `[exe, "--serve", *args]` from a run-config JSON (`serve/server.py:1212-1214`,
  `--engine strata --config cfg.json` at `10003-10005`) and talks to it in plain text lines over stdin/stdout. Our engine
  is the `exe`: no server change is needed. Protocol notes: `docs/tt/protocol.md` (M0), ADR-002.
- Fork rule (ADR-011): we add files under `tt/`, `docs/`, `.claude/`, `CLAUDE.md`, `PINS.md`. Outside those only the README
  hardware row (and a Tenstorrent setup guide) may change. `serve/ apps/ src/ include/ metal/ sycl/` stay
  byte-identical to the pinned upstream commit.

## Layout
```
<parent>/tt-strata          this repository
<parent>/strata-deps/tt-metal  the pinned tt-metal checkout with its python_env (PINS.md); tt/tools/paths.py, STRATA_TT_METAL
<parent>/strata-data        checkpoint, caches, tokenizer dir, logs, reference outputs (never in git); STRATA_DATA
tt/                 everything we add to the code base
  engine/           the engine process (strata-tt-engine -> engine_main.py), protocol layer, demo backend, host_profiles.py
  serve/            run-config and tokenizer-dir generators, the demo's environment (demo_env.py)
  ref/ quant/       Ref A (CPU forward), gates tooling; quant/ is shelved (ADR-016)
  tools/            paths.py, bring-up and smoke tools, dequant/bfp/gguf helpers
  tests/            device-free tests; device tests are marked and run only with -m device
docs/{phases.md, progress.md, adr/, incidents/, recon/, tt/, agent-memory/}
.claude/            hooks (settings.json, hooks/)
```
Device-free tests: `.venv-tt/bin/python -m pytest -c tt/pytest.ini --confcutdir=tt --rootdir=tt -m "not device" tt`
(the PostToolUse hook runs `-m "not device and not slow"` after every Write/Edit; run the full set before a commit).

## Gates (initial; tighten later via ADR)
Since 2026-11-11 the quality gates (G4, G6) are numbers to report, not targets (owner: the goal is a correct engine; `docs/tt/gates.md`).
Short context: top-1 >= 0.92 and mean KL <= 0.06 vs the reference of the weights in use (Ref A or A'); GSM8K first 50 >= Ref A - 2; greedy agreement with
speculative decoding on and off reported (ADR-018); repeated runs of a mode are bit-identical. Long context: passkey/needle at 4K, 32K,
128K, 256K (>= 95% initially); agreement vs Ref A on one 32K and one 128K record, scored after token 2,048; continuing a
saved 128K session equals a fresh prefill for 64 greedy tokens. Ref A = float32 forward of the original checkpoint on
the host CPU, streamed layer by layer, teacher-forced; Ref A' = the same for the dequantized Strata pack (ADR-013). Run them when
workers are idle.
Every perf report: chips, link widths, mode, context length, drafter, decode tok/s at 1K/32K/128K/256K (speculative
on/off), TTFT for 32K and 256K prompts, a per-token time split.

## Agent memory
Durable notes for Claude Code (owner preferences, project state, lessons) are in `docs/agent-memory/` — read `MEMORY.md` there at the start of a session and keep it updated (no machine identifiers, see its README).
@docs/agent-memory/MEMORY.md
