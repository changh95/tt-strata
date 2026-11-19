# CLAUDE.md: Strata on Tenstorrent Blackhole (tt-strata)

This repo is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT). Upstream's own conventions are in
`AGENTS.md` and `CONTRIBUTING.md`; read them before anything goes upstream. This file covers only the Tenstorrent work.
Plan and status: `docs/phases.md`, `docs/progress.md`. Decisions: `docs/adr/`. Pins: `PINS.md`.

## Goal
A Strata **engine** that serves Qwen3.8-Flash-Next (text only, all 512 routed experts; DeepSeek V4.1-Flash-1017 later, ADR-013) on Tenstorrent Blackhole.
Strata's server, web app and OpenAI/Anthropic APIs stay unmodified; only the engine process changes. First a WORKING,
CORRECT engine; speed after that. The final benchmark runs later on the owner's P150 desktop (PCIe Gen5 x16); our part
is to have the tooling ready.

- Priorities, in order: correct output > works in BOTH single-chip and multi-chip mode > 262,144-token context >
  decode tok/s > TTFT.
- Batch 1. Every model op runs on Blackhole. The host runs the server and tokenizer, gathers embedding and n-gram rows,
  and may be a memory tier (pinned RAM read by device kernels over PCIe). No CPU expert compute.
- Out of scope: batch > 1, chips outside tray 2, vision, YaRN beyond 262,144, X280/L2CPU, other models (DeepSeek V4.1-Flash-1017 only after Qwen M5, ADR-013).

## Language and style
- Talk to the owner in Korean (technical terms in English). Code, docs, ADRs and commit messages are English.
- Upstream's doc style: plain words, short sentences. No claim without a measurement; give numbers with what they were
  measured on. Speed is compared with the values Strata publishes: `docs/DETAILS.md` "Speed (measured)" (prompt and
  output tokens/s at 1K-262K; the README itself lists only DeepSeek values). Same prompts and method as
  `bench/results/2026-09-29-speed-0126`, and always state hardware, weight precision and engine version of both sides.
  Numbers from fnx, sjettTT or papers are references and are labelled as such.
- Small commits. `docs/progress.md` is append-only, with evidence paths. Tag milestone ends.
- Commit and push only when the owner asks (ADR-011). Publish nothing without asking.
- Plan mode at the start of every milestone: restate acceptance criteria and the files to touch; wait for approval.
- Ask when something is ambiguous, expensive to reverse, or a fact here turns out false. Never guess silently.
- Never invent tt-metal, ttnn or fnx APIs: grep the pinned headers or package first and cite file:line.
- Use subagents to read big codebases (Strata, fnx, tt-metal); keep the main context for decisions.

## Device safety (hard rules)
The dev machine is a Blackhole Galaxy (4 trays x 8 chips). **Only tray 2 is ours: PCI bus 0x40, BDFs
`0000:41:00.0` ... `0000:48:00.0` = `/dev/tenstorrent/8..15`.** Other Claude agents work on the other trays at the same
time. `/dev/tenstorrent/*` is world-writable, so isolation rests on `tt/tools/chip`, these rules and the hooks.
Mapping checked read-only on 2026-11-10 (sysfs only; tt-smi was not run). tt-smi numbers Blackhole trays by bus:
tray 1 = 0x00, 2 = 0x40, 3 = 0xC0, 4 = 0x80 (`tt_smi/constants.py:183-185`, tt-smi 6.8.1).

| /dev node | BDF | PCIe link now | note |
| --- | --- | --- | --- |
| 8, 9, 10, 11, 12 | 0000:41 .. 0000:45 :00.0 | Gen5 x1 | |
| **13** | **0000:46:00.0** | **Gen5 x8** | the only x8 chip of the tray: use it for speed-representative single-chip work |
| 14, 15 | 0000:47, 0000:48 :00.0 | Gen5 x1 | |

Other trays: `0000:01`-`08` (tray 1), `0000:c1`-`c8` (tray 3), `0000:81`-`88` (tray 4). Never open, reset or touch them.
The /dev numbers of trays 3 and 4 do not follow BDF order, so always use BDFs, never integers.

- Every device command goes through `tt/tools/chip`: flock lease of a chip or a connected group -> `TT_VISIBLE_DEVICES`
  set (BDF list) before the process starts -> CPU pinning -> timeout -> one line in `tt/bench/runs.jsonl`.
  `tt/tools/chip` does not exist until M0. Until then run NO device command (reading sysfs is fine).
- Device-free tests of code that imports ttnn (the tt-metal demo's no-device tests) run as `tt/tools/chip run --none -- ...`: an empty `/dev/tenstorrent`, nothing can be opened (ADR-014).
- Never set `TT_VISIBLE_DEVICES` by hand. Never run device tests outside `tt/tools/chip`. Device tests carry
  `@pytest.mark.device` and skip unless `TT_CHIP_LEASE_ID` is set by `tt/tools/chip`.
- Never run: `tt-flash`; `tt-smi -r/--reset`; `tt-smi -glx_reset*`; `ipmitool raw 0x30 0x8b` or any ipmitool power
  control; unloading the tenstorrent driver; reboot, shutdown or poweroff of the host. The hooks in `.claude/hooks/`
  block these (best effort; they read command lines, not scripts).
- If something hangs: kill our own job, mark the chips suspect, stop all our jobs on tray 2, write
  `docs/incidents/<date>.md`, and ask the owner. Never kill or touch another agent's process.
- Resets are tray-wide. One hang can take down the tray, so large pinned-memory tests go in steps and need the owner's
  OK first (`docs/phases.md`, R3).
- CPU: 64 logical CPUs shared with other agents and builds. Pin per instance, stagger starts. Keep weights in
  long-lived warm workers; never reload ~30 GB per experiment.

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

## Layout (planned)
```
tt/                 everything we add to the code base
  tools/chip        lease + launcher (M0)        tools/sim   placement and bandwidth simulator (ADR-004)
  config/chips.yaml tray-2 allowlist by BDF, links, topology (M0)
  tests/            device-free tests (pytest -m "not device"); device tests are marked and lease-gated
  bench/runs.jsonl  one line per device run
docs/{phases.md, progress.md, adr/, incidents/, recon/, tt/}
.claude/            hooks (settings.json, hooks/)
```
Device-free tests: `.venv-tt/bin/python -m pytest -c tt/pytest.ini --confcutdir=tt --rootdir=tt -m "not device" tt`
(a PostToolUse hook runs them after every Write/Edit).

## Gates (initial; tighten later via ADR)
Short context: top-1 >= 0.92 and mean KL <= 0.06 vs the reference of the weights in use (Ref A or A'); GSM8K first 50 >= Ref A - 2; greedy output identical with
speculative decoding on and off; repeated runs of a mode are bit-identical. Long context: passkey/needle at 4K, 32K,
128K, 256K (>= 95% initially); agreement vs Ref A on one 32K and one 128K record, scored after token 2,048; continuing a
saved 128K session equals a fresh prefill for 64 greedy tokens. Ref A = float32 forward of the original checkpoint on
the host CPU, streamed layer by layer, teacher-forced; Ref A' = the same for the dequantized Strata pack (ADR-013). Run them when
workers are idle.
Every perf report: chips, link widths, mode, context length, drafter, decode tok/s at 1K/32K/128K/256K (speculative
on/off), TTFT for 32K and 256K prompts, a per-token time split.

## Agent memory
Durable notes for Claude Code (owner preferences, project state, lessons) are in `docs/agent-memory/` — read `MEMORY.md` there at the start of a session and keep it updated (no machine identifiers, see its README).
@docs/agent-memory/MEMORY.md
