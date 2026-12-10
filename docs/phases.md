# Phases

**Status 2026-12-02: the M1 acceptance passes on T2, the QuietBox 2 (stages A-E of the T2 bring-up done).**
Strata's unmodified server runs in front of our engine on the 4 chips of the QuietBox 2 (demo profile `tt-quietbox-2`, the ring opened as the
1x4 line) and answers correctly. G5, G8 and G9 pass; G7 is 49 of 50; G6 is reported (87.37% / 0.1420). Every layer PCC, every acceptance
divergence point and every G6 segment equals the Galaxy's. Two host problems were found and fixed: the driver's pin of the checkpoint's file
mapping livelocked in the kernel (`docs/incidents/2026-12-02.md`; pinned uploads are now off), and the engine inherited its parent's core-0
affinity. Reference speed: prompt 700-800 tok/s, output 38.1 (1K) / 36.3 (4K, 32K) tok/s. See "T2 bring-up" and `docs/TT_BLACKHOLE.md`.
**Next (owner, 2026-12-02): milestone P1 (plan approved, section "P1" below).** The bar is to beat Strata on one RTX card comfortably; the owner then chose the RTX 5090. Strata's
own table (RTX 5070, Q2_0, MTP on, `docs/DETAILS.md`) is prompt 536 / 1,299 / 2,171 and output 87.3 / 93.0 / 81.8 tok/s at 1K / 4K / 32K;
community RTX 5090 runs give about 3,800-6,400 prompt and 170-180 output tok/s (`bench/results/2026-10-04-community-rtx-5090-9700x`,
IQ3_XXS, MTP on). Which card is the bar is the owner's call. DeepSeek V4.1-Flash on T2 comes later and must not be blocked by choices
made for Qwen. The speed milestone starts in plan mode.
Earlier, 2026-12-01: T2 bring-up started. The owner confirmed the targets: T2 = QuietBox 2 (Qwen3.8-Flash-Next and DeepSeek V4.1-Flash),
T1 = one p150 (Qwen); the Galaxy was only a fast development machine. ADR-017 replaces the Galaxy's lease tool and sandbox (single-tenant hosts).

**Status 2026-11-12: M1 is done (tag `m1`, pushed with `main` to the private tt-strata at the milestone end).** Strata's unmodified server runs in front of our engine on the 4-chip line 41-45-46-47 and answers correctly (stage D bring-up and stage E, `docs/progress.md`, `docs/TT_BLACKHOLE.md`). The gates that decide whether the engine is correct pass (start-up replay 96/96, repeated greedy runs identical, the server path with STOP, QUIT and server kill); the quality gate G6 is **missed and reported** (top-1 87.37%, KL 0.1420 against Ref A; `docs/tt/gates.md`), GSM8K-50 is 49 of 50. Next: M2 (context beyond 32K) and the 8-chip and single-chip modes.
Earlier status 2026-11-11: M0 closed (tag `m0`, pushed to the private tt-strata). M1: plan approved, stage A (device-free groundwork: `chip exec`, engine protocol layer tested against Strata's real server, tokenizer dir, line profiles, Ref A code, demo backend and scoring mode; `docs/tt/engine.md`) done, stage B (checkpoint download) running, stage D waits for the owner's R15 word. M0 record: done: Stages A, B and C (tt-metal built and tested; chips probed read-only, topology known, isolation shown). Stage E done (pack verified, requantization measured). Stage D1 done (pin limits measured on the x8 chip: `docs/tt/host-pin.md`). Stage D2 done (x8 chip: 28.4 GB/s host read, `docs/tt/host-read.md`; the x1 bandwidth was dropped by the owner). All twelve M0 items have their evidence; open: storage (R13) and the M0 closeout. Where the owner did not answer a
question, the default stated in the matching ADR applies; ADRs marked *Proposed* are not yet confirmed.
Every milestone starts in plan mode: restate the acceptance criteria and the files below, then wait for approval.

## Standing risks (read before every plan)
- **R1 Host stack older than the docs' tested set.** tt-kmd 2.10.0, FW 19.13.1.0, tt-smi 4.1.2 vs KMD 2.11.0, FW 19.17.1,
  tt-smi 6.8.0. We never flash or update. M0 must show that the pinned tt-metal runs on this stack (sjettTT's proof host
  ran FW >= 19.4.1.0 with KMD 2.6.0-rc1, so it is plausible, not proven).
- **R2 `iommu=pt` (verified read-only).** The tray-2 chips sit in single-device IOMMU groups 101-108, all `type=identity`
  (default domain: Passthrough). tt-kmd 2.10.0 returns `-EOPNOTSUPP` for `PIN_PAGES_READ_ONLY` on an identity domain
  (`memory.c:576-580`, `636-642`), so the read-only pin fails on every tray-2 chip as the host is configured. This comes
  from sysfs and the installed source; M0 confirms it with one small probe through `tt/tools/chip`. Plain `PIN_PAGES`
  (flags 0) has no such condition: Plan A is fnx-style `PIN_PAGES` on anonymous memory (ADR-006). A translating domain
  would need a host change (boot parameter and reboot, or the kernel's per-group type switch, which needs the device
  unbound from its driver): owner only, not done.
- **R3 Large pins can hang Blackhole.** tt-metal#56613: a pinned write of >= 768 MiB from file-backed `mmap` hangs (KMD
  2.9.0 report). A hang can take tray 2 down. Test pin sizes in steps, on the x8 chip first, only with the owner's OK. **Measured 2026-11-11 (`docs/tt/host-pin.md`):** on this host a plain pin of ordinary memory is limited to one physically contiguous piece, 2 MiB on THP; 4 MiB failed with `-EINVAL`, so the ladder stopped there and 64 MiB to 1 GiB were not tried.
- **R4 Shared machine.** Other agents use the other trays, the same host CPUs and the same kernel driver.
  `/dev/tenstorrent/*` is world-writable. Never touch or kill their processes.
- **R5 UMD enumeration.** UMD briefly opens every chip's `/dev` node (reads BDF and attributes; no reset, no power vote),
  also outside `TT_VISIBLE_DEVICES`. The owner accepts this if no other process is affected. ADR-014 removes it for leased
  runs: the process runs in a namespace that holds only the leased nodes. The M0 isolation test records exactly which nodes
  are opened (strace).
- **R6 No GPU.** Expert quantization starts with RTN bfp4_b; GPTQ only through a CPU port if RTN misses the gate (ADR-003).
- **R7 Protocol drift.** fnx speaks engine 0.1.40.4; upstream is 0.1.59.
- **R8 CPU.** 64 logical CPUs are shared. Pin per instance, stagger starts; tt-metal builds are limited to 16 threads.
- **R9 Ref A cost.** A float32 CPU forward of a 360 GB BF16 checkpoint, streamed per layer, is slow. Run it when workers
  are idle and cache everything it produces. Ref A' (the same for a dequantized pack, ADR-013) costs the same again.
- **R10 Upstream demo is 4-chip only.** It is a 1x4 line with TP4/EP4 and TP is hard-coded in many modules; single-chip,
  2-chip and 8-chip need real work. A mesh of 2 chips cannot hold 69.4 GB of experts, so 2 chips are tiered only.
- **R11 Pack -> device format.** Strata's packs are about 2-3 bits per weight; bfp4_b is 4.5 bits, so single-chip tiered mode reads about
  twice the bytes per token that Strata's own numbers read. Converting a 2-bit grid into bfp4_b (16 values share one exponent, 3 mantissa
  bits) can add error on top of the pack's own: up to about 14% on the +-d levels of Q2_0, by estimate, not measured. M0 measures it
  offline on the CPU before M1.5 fixes a format per tensor class. **Measured 2026-11-11 (`docs/tt/requant-error.md`):** routed experts (Q2_0) in bfp4_b: 7.5% mean relative weight error (max 8.4%),
  below the 11.3% of a continuous Gaussian, nothing flushed to zero; dense tensors in bfp4_b: 10-14% with 4-23% of the weights flushed to zero, so they stay in bfp8_b (0.7-0.9%); experts in bfp8_b: 0.5%. The effect on the
  logits is the M1.5 gate against Ref A'.
- **R12 DeepSeek later.** V4.1-Flash-1017 is 763B parameters with Engram, DSpark and mHC, and tt-metal has only V4 prefill code. It gets
  its own plan after Qwen M5 (ADR-013); until then only the design constraints in ADR-013 apply.
- **R13 Storage.** `/` has 323 GB free; the original checkpoint is 360 GB, plus about 69 GB of converted experts and the pack (66 GB for
  Q2_0). Four 7 TB NVMe drives and one 894 GB NVMe are present but unmounted; their content is unknown and they were not touched. The
  owner decides (`docs/tt/reference-plan.md`). It blocks M1's weight cache and Ref A, not Stages A, C or E. Update 2026-11-11: `lsblk -f` shows
  `ceph_bluestore` on all five unmounted drives, so they belong to someone's Ceph storage and are not available; `/` is the only usable filesystem. The demo
  alone needs about 452 GB (checkpoint 360 + BF4 expert cache 69 + other caches 23) and the pack 66 GB more: short by about 130-195 GB. Update 2026-11-11 (M1): after the owner-approved deletions free space is 525 GB, enough for the demo's steady state (about 452-460 GB) with about 65 GB of margin; the pack (62 GB) is on disk too. Check `df` before each large step.
- **R14 The demo's launcher can reach another tray.** `tools/run_qwen38_chat_server.sh` with the `p150-line` profile and no `--devices` exports `0,1,2,3` = the first four
  chips in BDF order (tray 1), and `--devices` assumes node number = index (`docs/tt/tt-metal-pin.md`). We never run the launcher: `qwen38_chat_server.py` starts through `tt/tools/chip`
  with a custom hardware-profile table holding BDF tokens. The demo also pins HF revision `f5d08274bafd` (it refuses `main`'s tokenizer files), and `--prepare-only` (BF4 cache build) opens the
  mesh, so that step is a device run on four chips.
- **R15 Shared ethernet links.** Stage B found 24 ethernet links from tray 2 to chips outside it (`tt/config/chips.yaml`, `outside_links`; the x8 chip has none). M1's mesh open configures the ethernet cores of our
  chips (`FABRIC_1D`), and other agents' fabric jobs may route over the same cross-tray links. Answered by source reading (`docs/tt/ethernet-r15.md`): the default open of a chip resets and reloads the active ETH cores of that chip, the
  outward-facing ones included, and the 1x4 fabric init writes routing tables to all of them; no source shows a link retrain, and no configuration avoids it (only a patch would). **The x8 chip `0000:46` has no outward link**,
  so opening it alone is not affected; a 4-chip line has at least 8 outward links (row-b: 10). The owner decides how to proceed for multi-chip (coordination, the least-exposed line, a patch, or only the x8 chip).

## M0 Discovery (no engine changes)
Acceptance:
1. `tt/config/chips.yaml`: tray-2 allowlist by BDF (not integers), link widths, Ethernet topology (which chips are
   linked, which sub-meshes work), core grids, the x8 chip.
2. `tt/tools/chip` with device-free tests: flock lease per chip or connected group, `TT_VISIBLE_DEVICES` from BDFs,
   `TT_CHIP_LEASE_ID`, CPU pinning, timeout, one line per run in `tt/bench/runs.jsonl`; refuses anything outside the
   allowlist; a 4-chip lease and single-chip leases can run at the same time.
3. Isolation smoke test: each chip, then a group, then all 8 at once. Evidence (strace of every open/ioctl on
   `/dev/tenstorrent/*`) that nothing outside the lease is accessed except the documented UMD enumeration open (R5).
4. Host checks: kmd params, IOMMU mode, RLIMIT_MEMLOCK, THP and hugepages (read-only part done, see `PINS.md`); a pin test
   only with the owner's OK (R3). **Done 2026-11-11** (`docs/tt/host-pin.md`): the read-only pin gives `-EOPNOTSUPP`; a plain pin works up to one physically contiguous piece (2 MiB).
5. Exact memory budget from the safetensors headers, as a script in `tt/tools/` (numbers in `docs/recon/2026-11-10.md`).
6. fnx located: **done** (`LottoLottoLotto/Strata`, branch `tt-p150`).
7. `docs/tt/protocol.md` from the pinned `serve/server.py`, with file:line for every line type.
8. Host-read microbenchmark with our own kernel on the x8 chip (`0000:46:00.0`) and one x1 chip; compare with the
   reported 6.2-6.5 GB/s (x8) and 1.46 GB/s (x1) from tt-metal#64622. **x8 part done 2026-11-11** (`docs/tt/host-read.md`): 28.4 GB/s on the x8 chip (Gen5 x8) through 2 MiB chunk pins, all samples verified; **the x1 bandwidth is dropped (owner, 2026-11-11): users run x16 or x8, so x1 chips serve only build and hang checks; opening one still needs the owner's word that the other tray owners are told (R15).**
9. Pin tt-metal (ADR-001, ADR-005): build from source in a directory outside the repo with at most 16 threads, run the demo's
   device-free tests, and list which of sjettTT's tt-metal patches are already upstream. Decide Python vs C++ for the
   engine process.
10. Baseline method: read how `bench/results/2026-09-29-speed-0126` was produced (prompts from `...-0122`, greedy, 256
    generated tokens, MTP `--spec 4 --spec-min-p 0.5`, one code-agent prompt per length) so that our M5 table uses the same
    workload as the values in `docs/DETAILS.md` "Speed (measured)".
11. Offline pack check (CPU only, no device; needs the owner's OK for the ~66 GB download of the ISTA Q2_0 pack): read the GGUF header into
    `docs/tt/weights.md` (tensor names, types per layer, mapping to the HF names); build the host dequantizer from Strata's ggml code
    (`ggml-quants.c`, `metal/src/ref_quant.cpp`) and check it on a few tensors; measure the requantization error pack -> bfp4_b and
    bfp8_b per tensor class and per layer (R11). IQ3_S (+54.8 GB) only after the first result.
12. Reference plan: size Ref A and Ref A' (R9): which layers and tokens, what is cached (top-k logits, routing traces), how many hours.
Files: `tt/config/`, `tt/tools/`, `tt/tests/`, `docs/tt/`, `PINS.md`, `docs/progress.md`.

## M1 First working engine
Route (default, ADR-001/010): 4 chips of tray 2 on a connected 1x4 line, all experts resident, from the upstream
tt-metal demo; context <= 32K; speculative decoding off.
Acceptance:
1. Strata's unmodified server -> our engine process (`exe` in a run-config) -> correct tokens on tray 2.
2. Engine speaks the pinned protocol (INFO, READY, GEN, PP, T, DONE, ERR, STOP, QUIT, RESUME).
3. Startup greedy replay of a record made with Ref A at the pinned checkpoint; every start must match (96/96).
4. Short-context gates (`CLAUDE.md`).
5. README hardware table gets a Tenstorrent Blackhole row, marked *experimental*, with a setup guide `docs/TT_BLACKHOLE.md`.
   Nothing is claimed beyond what the gates show.
Files: `tt/engine/`, `tt/serve/`, `tt/quant/`, `tt/ref/`, `tt/tests/`, `README.md` (one row), `docs/TT_BLACKHOLE.md`.

## M1.5 Pack weights (ADR-013)
Same engine and protocol; only the weight source changes.
Acceptance:
1. Converter: ISTA GSQ-RCO GGUF (Q2_0 first) -> host dequantization (Strata's ggml code) -> device formats. The MTP head comes from the
   original BF16; the n-gram table is read from the pack's 28.8 GB IQ4_NL `per_layer_token_embd` and dequantized per gathered row on the host.
2. Ref A': float32 forward of the dequantized pack on the CPU; top-k logits and routing traces cached.
3. Gates (`CLAUDE.md`) pass against Ref A'. Informational: the pack's distance to Ref A (original) and to Unsloth Q8_0 (Strata's yardstick).
4. The pack becomes the default weights only after the gates pass; the original-checkpoint path stays as the debug path.
5. IQ3_S as the quality sibling once Q2_0 works.
Files: `tt/quant/` (GGUF reader, dequant bridge, device packers), `tt/ref/`, `tt/tests/`, `docs/tt/weights.md`.

## M2 Both modes from the same engine
- Single-chip tiered: hot experts resident in device DRAM, cold experts read from pinned host memory by the MoE kernels,
  placement from routing traces (ADR-004). Representative speed only on the x8 chip; x1 chips are correct but slow.
- Multi-chip: 4 and 8 chips all-resident (TP/EP, measure replicated vs tensor-parallel dense layers); 2 chips use the tiered path.
- Gates per mode against Ref A, not against each other bit for bit.
Files: `tt/engine/`, `tt/tools/sim/`, `tt/tests/`.

## M3 Long context to 262,144
bfp8 KV (the demo is bf16 only), indexer + top-512 selection beyond 2,048 tokens, large-chunk prefill, prefix reuse and
SAVE/RESTORE (ADR-009), long-context gates. Single-chip residency shrinks as KV grows (about 24 GB at 32K down to about
20.5 GB at 256K with bfp8 KV).

## M4 Decode speed
Drafter and depth (ADR-008), per-op fixed cost (whole step under trace, fusions, indexed MoE), host bytes in single-chip
mode, LM head precision, QSA kernels. Every idea: predict -> measure -> keep or drop, logged in `docs/progress.md`.

## M5 Hand-off for the owner's P150 desktop
Install and run steps for one P150; a bench script whose final table has the layout of `docs/DETAILS.md` "Speed (measured)"
(prompt and output tokens/s at 1K, 4K, 32K, 64K, 128K, 262K; same prompts and method as speed-0126; speculative decoding on
and off), printed next to the published Strata values with the hardware and weight precision of both sides (the published
rows are an RTX 5070 12 GB on PCIe 5.0 x16 with 2-3-bit packs; ours is the pack tier named in the row, held as bfp4_b on the device), plus the per-token time split (and
`strata bench run` output if the engine passes it, `docs/BENCHMARK_PROTOCOL.md`); an x16 prediction from `tt/tools/sim`
calibrated on the x8 and x1 measurements. Numbers are measured here; anything else is labelled as a prediction.

## Phase 2: DeepSeek V4.1-Flash-1017 (after Qwen M5)
Own plan, written after Qwen M5 and approved first (ADR-013). Facts: `docs/recon/2026-11-11-models.md`. 763B parameters, 40 layers, 384 routed
experts (top-6) + 1 shared, attention with 1 KV head of dim 512 plus a sliding window and top-512 compressed sparse attention, mHC, Engram
(110.6 GB, host gather), DSpark drafter. Tray 2 (255 GiB) holds the Coder pack in bfp4_b (about 151 GiB); the full model needs a host tier.
tt-metal has V4 prefill code only (no V4.1, Engram or DSpark). The Strata protocol differs for this engine (ds4). Until this phase starts,
the only obligations are the design constraints in ADR-013.

## Owner requirements 2026-11-19: target hardware after the Galaxy
Context: the working tree on the Galaxy was deleted on 2026-11-12 and restored from `track` (M1, tag `m1`) with nothing uncommitted.
Work moves to two machines; tray 2 rules (R-list, `CLAUDE.md`, hooks, `tt/config/chips.yaml`, `tt/engine/engine_profiles.py`) are rewritten
per host before any device is opened (lease tool and guards stay, only the allowed chips change).

| Target | Hardware | Must run |
| --- | --- | --- |
| T1 | one **p150a** (Blackhole, 32 GB DRAM, PCIe Gen5 x16) in a desktop with an RTX 5090 | **Qwen3.8-Flash-Next** |
| T2 | **QuietBox2** (chip count and Ethernet topology to be confirmed at bring-up; planned as 4 Blackhole chips) | **Qwen3.8-Flash-Next** and **DeepSeek V4.1-Flash** |

T1, Qwen on one p150a (required; this pulls the single-chip work of M2 and the hand-off of M5 forward):
- One chip cannot hold the BF4 experts (~69 GB), so this is the tiered path of M2: hot experts resident, cold experts read from pinned
  host memory by the MoE kernels (ADR-004), placement from routing traces. x16 is the link this design was meant for (the Galaxy only had x1/x8).
- Acceptance: the M1 acceptance list on one p150a (unmodified server, protocol, startup replay, gates G6-G8 reported) plus the M5 speed table
  (1K/4K/32K tokens at least) measured on this machine. Host RAM and pin limits of the desktop are checked first (R-list entry for the new host).
- The RTX 5090 is not used by the engine. It may run Strata's own CUDA build as a same-machine reference for the speed table (labelled as such).

T2, QuietBox2 (required):
- Qwen3.8-Flash-Next: the M1 route (all experts resident, TP over a connected 1x4 line). New line profile for this machine; the BF4 cache is
  rebuilt because it binds to the line. Acceptance: M1 acceptance list on T2.
- DeepSeek V4.1-Flash: Phase 2 below, with T2 as its target instead of tray 2. 4 x 32 GB = 128 GB of device DRAM is below even the Coder pack in
  bfp4_b (~151 GiB), so a host tier is required from the start (cold experts and Engram on the host), sharing the tiered machinery of T1.
  The Phase 2 plan is written against T2 and approved before work starts (ADR-013 constraints still apply).

Order: host bring-up (T1, T2) -> T2 Qwen (re-run M1) -> T1 Qwen tiered (M2 single-chip) -> M1.5 packs as needed -> T2 DeepSeek (Phase 2).

## T2 bring-up (plan approved 2026-12-01)
Goal: the M1 acceptance list on T2 (unmodified Strata server -> our engine -> Qwen3.8-Flash-Next on the 4 chips of the QuietBox 2, demo profile
`tt-quietbox-2`), then the host measurements that T1 and DeepSeek need. Gates G5, G7, G8 measured; G6 reported against Ref A.
- **A, host port (device-free):** ADR-017, `tt/tools/paths.py`, `tt/engine/host_profiles.py`, engine without `chip exec`, hooks, tests, docs.
  Exit: the device-free tests pass on this host and the PostToolUse hook stays short.
- **B, dependencies (device-free):** tt-metal pin built in `strata-deps/tt-metal` with its venv; checkpoint `f5d08274bafd` (360 GB) in
  `strata-data/checkpoint/`; tokenizer directory; the demo's device-free tests with the checkpoint; Ref A recomputed (quality set and records),
  never while the engine serves (RAM 249 GB).
- **C, first device contact (4 chips, one process at a time):** mesh open and close with the profile (`tt/tools/d2_open_close.py`, the ring's
  derived route recorded); the demo's device tests (`test_gdn_rows_device` is known to fail at this tag); layers against the torch oracle; the
  BF4 expert cache (`--prepare-only`, about 65 GiB; it binds to the mesh, so it is rebuilt here); the acceptance replay 96/96.
- **D, engine and server:** `engine_smoke.py`, `server_e2e.py` with the unmodified server; gates; reference speed (1K, 4K, 32K decode, 32K
  prefill; labelled QB2, Gen4 x4, BF4 experts, MTP off); `docs/TT_BLACKHOLE.md` QuietBox 2 section and README row.
- **E, host tier facts for T1 and DeepSeek:** `pin_probe` (read-only pin, pin sizes in steps; the 2 MiB limit was the Galaxy's identity
  IOMMU domain), `host_read_bench` on one chip and on all four at once (Gen4 x4 each), RAM and memlock against DeepSeek's host tier.
Risks: the QB2 profile is untested upstream; Gen4 x4 links slow weight loading and host reads; RAM is half the Galaxy's.
Results (2026-12-02; `docs/progress.md` has each step with its evidence):
- **A and B done.** Device-free suite 0 failed on this host; the demo's device-free tests with the checkpoint 1,476 passed; G1 (the demo's CPU
  components against Transformers' `qwen4_exp`) 67 passed.
- **C done.** Mesh open 8.9 s (first) / 5.4 s; kernel tests 47 passed (the known `gdn_rows` pair fails); layers against the oracle with the
  Galaxy's exact PCC values; BF4 cache in 5.7 min (its key does not bind the tray: the Galaxy's key again); acceptance `json` 96/96 after the
  PIN_PAGES livelock was found and pinned uploads were turned off (`docs/incidents/2026-12-02.md`).
- **D done.** `engine_smoke.py` all phases (start 82 s, 32K prompt 42.4 s), SIGTERM 1.2 s; `server_e2e.py`: Paris over HTTP, `kill -9` handled in
  1.2 s, idle unload; G7 49/50; G6 87.37% / 0.1420; reference speed in `docs/tt/evidence/t2-d4-speed-2026-12-02.json`.
- **E done** (`docs/tt/host-t2.md`): read-only and non-contiguous pins work, pins up to 1 GiB in under 0.5 ms; 7.2 GB/s host read per chip
  (Gen4 x4, all four chips, one at a time); driver pins are not limited by memlock. Not measured: four chips reading at once.

## P1: Qwen3.8-Flash-Next on T2 from Strata's packs, faster than one RTX 5090 (plan approved 2026-12-02)
Stop rule (owner, 2026-12-02, later): once the speed comes close to the RTX 5090, stop P1 and move to DeepSeek V4.1-Flash from its Strata
pack. T2 has a broken fan: speed is measured under a thermal log (`tt/tools/thermal_log.py`). The owner suggests a resident engine
(`https://huggingface.co/changh95/qwen3.8-27b-p300x2`) as one option, to be used if the measurements favour it.
Parallel work (owner, 2026-12-02): the owner may run Qwen3.8-Flash-Next from the pack on one p150 (T1) on another machine at the same time.
T2 work goes to `main`; T1 work goes to a branch (e.g. `t1-p150`) that takes `main` in whenever a shared module changes and is merged when
it is stable. Shared modules: `tt/quant/pack_source.py`, `tt/tools/dequant.py`, `tt/tools/verify_pack_map.py`, `tt/engine/engine_demo.py`,
`tt/engine/engine_main.py`, `tt/serve/make_run_config.py`. Host facts differ per machine: T1's go to `PINS.md` "Host stack, T1".
Owner decisions (2026-12-02): focus on Qwen on T2 and its speed; DeepSeek V4.1-Flash later and never blocked; weights = Strata's packs, Q2_0
first, then IQ3_S (ADR-013); the bar is Strata on one RTX 5090 with the same pack (nearest pack where none exists), target 1.5x; MTP allowed
with its greedy agreement reported (ADR-018); demo changes allowed as patches (`tt/patches/`, a branch of `strata-deps/tt-metal`); pinned
memory: measure and apply whatever is fastest and safe.
Owner decisions (2026-12-02, later): the stop line is about 90% of the 5090 for BOTH prompt and output tok/s at 1K, 4K and 32K (output
>= 170 tok/s with MTP on, as the 5090 runs use MTP; prompt >= 1,578 / 4,825 / 5,692 tok/s; `docs/tt/speed-bar.md` "Stop line"); the order
of decode and prefill work is ours. MTP 4 becomes the engine's default once G7 (GSM8K-50 with MTP, against MTP off on the same pack) and the
server end to end pass (both passed on 2026-12-02 with the Q2_0 pack: run-configs now default to the pack, its own start-up records and
MTP 4). The pinned-upload livelock is not reported upstream.
Owner decision (2026-12-03): decode first. Finish the resident decode (R2-R7) to the output stop line; prefill keeps only the demo-level
levers already in flight (multi-size slabs, flat GDN q/k, padded last slab, QSA score merge, MTP slab pass, traced hand-off, batched
n-gram reads); a structural prefill redesign (the demo's slab body reaches at most ~85-90% of the 32K stop line even with every C++
candidate: docs/tt/prefill-outlook.md) is planned separately after decode.
Owner direction (2026-12-03): serve with a 131,072 or 262,144-token context, as the RTX 5090 runs do (the bar's run D5 uses 131,072,
INT8 KV, 32,768 resident): T2 has far more memory. The engine allocated 32,768 so far; 131K/262K speed tables are queued (the demo's
QSA indexer scores every allocated compressed block, so a larger allocation may cost speed: measure). The resident decode (R4/R5)
targets 262,144.
Facts behind the plan: the demo's MoE kernel takes bfloat4_b experts only (`moe.py:1013-1014`), so the pack sets quality, not device speed;
no per-token time split has been measured yet; pins can save at most about 4 s of the 81.5 s start and nothing per token.
Acceptance:
1. Both packs serve through the unmodified server. G5 (start-up replay, records from Ref A'), G8 and G9 pass; G6, G7 and the MTP agreement
   are reported against Ref A' (the same pack's float32 CPU forward).
2. Greedy, 256 tokens, prompt and output tok/s at 1K, 4K and 32K above the RTX 5090 values of `docs/tt/speed-bar.md` at every length.
3. Every speed number has its per-token time split and evidence (`docs/tt/evidence/p1-*.json`).
4. Nothing blocks DeepSeek (host tier, explicit pins, DRAM and RAM budget).
Stages:
- **0, bar and instruments:** `docs/tt/speed-bar.md` (the 5090 results by pack); `tt/tools/decode_profile.py` (per-token split: HEAD,
  TAIL, host gap, ops by layer type, collectives); a roofline from bytes per token and measured DRAM bandwidth.
- **1, engine-only levers:** prefill slab 2048 and the demo's event cadence; PLE page-cache prewarm; greedy without the sampler epilogue;
  MTP `--mtp 4` (ADR-018); pinned uploads measured (warm start 0 vs 4 GiB, a pin of a shared `.tensorbin`) and turned on only where faster
  and safe.
- **2, M1.5a Q2_0:** download and verify; `tt/quant/pack_source.py` (the demo's checkpoint answered from the dequantized pack; MTP from
  BF16; IQ4_NL n-gram rows dequantized on the host; cache roots per pack); Ref A' (quality set, GSM8K-50, replay records); device gates and
  speed.
- **3, profile-led demo patches:** ring fabric, fewer or fused collectives, matmul readers, host gap, prefill MoE limits; each patch
  checked by layer PCC, replay and G8, measured before and after.
- **4, M1.5b IQ3_S:** IQ dequant routines wired and tested, requantization error, Ref A', gates, speed against the 5090 IQ3_S results.
- **5, start time (low priority):** the BF4 inventory hash (28 s) and the replay (29 s; changing it is the owner's call).

## Q-L: tt-lab base + Strata pack + Strata techniques on T2 (updated 2026-12-10)
Adopted after closing P1 (`docs/tt/qwen-t2-results.md`): vendored bare-metal C++20 `tt-lab` (`tt/lab/`, built from source with SFPI 7.76.0) wrapped behind C API `libstrata_lab.so` and `--backend lab` in `strata-tt-engine`, keeping upstream Strata (`serve/ apps/ src/ include/ metal/ sycl/`) untouched.

- **Phase A (A0–A4) — DONE & PASSED:**
  - **A0–A2:** vendored build, pack-to-`.ttq` converter (`tt/lab/convert/`), IQ4_NL `PleTableMemory` (`26.82 GiB` anon RAM), `TtqReadAhead`, C API, `LabBackend`, `records_replay.py`, `lab_streams.py`.
  - **A3 (`queue257`, PASS):** opt-in serving dense BFP8 HiFi2 (`STRATA_LAB_DEC_HIFI2` / `--lab-decode-hifi2`) + `batch_mtp` test-op split (`docs/tt/qwen-lab-precision.md`): Ref A' **11 hard** (`<= 15`, `json` 96/96), G7 **49/50**, 1K/4K/32K `8,035/233.2`, `14,139/268.8`, `12,387/228.9 tok/s`, peak 62.1 C, 0 AER.
  - **A4 (`queue258`, PASS):** full 131K `engine_smoke` (10 phases + B1 4,704/4,704 read-back), G9 `server_e2e`, 1K/4K/32K/128K speed (`8,026/232.8`, `14,114/268.4`, `12,364/228.5`, `10,773/227.7 tok/s`), 262K smoke (`24,193 MiB/chip`), peak 63.2 C, 0 AER (`docs/tt/qwen-lab-results.md`). Serving flipped to `--backend lab`.
- **Phase B (Expert tiering on Qwen, carrying directly to DeepSeek and T1) — B0/B1/B2/B1b PASSED; B3/B4 next:**
  - **B0 (`queue244`, `queue248`, `queue260`, PASS):** 4-chip simultaneous device pull **28.65 GB/s** (7.16 GB/s/chip), 4 × 16 GiB (64 GiB) read-only anonymous pins **28.64 GB/s**, P2P + nonstop 7.16 GB/s/chip pull stress **256/256 bit-identical** (`+0.065 ms/rnd` P2P AG, 0 AER).
  - **B1 (`a1972ae7`, `queue247`, `queue258`, PASS):** per-layer 2-generation `uint16_t[512]` expert slot tables across `decode`, `batch_mtp`, and `prefill`.
  - **B2 (`ff19b610..80070286`, `queue260`, PASS):** 48-layer backbone pinned read-only in anonymous host RAM (`4 × 15.82 GiB = 63.28 GiB`; MTP L48 100% resident in GDDR6), Direct-to-L1 PCIe pulls (0 extra DRAM staging), Chip 0 routing log / prefill histogram, STRP v1 + Strata LFU-decay 2-generation swaps (`~0.135 ms/swap`, per-generation `dram_dirty_[2]` sync), bounded `.ttq` page cache + `/proc/buddyinfo` THP guard (`PSI avg10 = 0.00`). **13/13 bit-identical** across `100/75/50/38%` (MTP-4 + Track 1 50%; 1.45M `VERIFY_SWAPS` read-backs 0 err), 4K output `267.8 / 220.5 / 137.9 / 99.0 tok/s` (+25.3% over 79.0 static at 38%; saving 15.3 / 31.1 / 38.7 GiB cluster GDDR6), peak 61.7 C, 0 AER (`docs/tt/expert-tier-lab.md`).
  - **B1b PASSED (`848d563c`..`5229d085`, queue261 + queue265, 2026-12-10):** runtime `E` (`64..512` mult. of 64) and runtime `K` (`1..10`) per layer across `dec`/`bm`/`pf`/`trisc`, loaders, host tier, `requant`, and `tt/lab/convert/`; (512, 10) bit-identical, synthetic E/K checks pass on all three images, speed 100% of B2 (`docs/tt/expert-tier-lab.md` §3).
  - **B3:** Zen 5 AVX-512 CPU expert lane (`ExpertPool` on Q2_0 + Device→Host PCIe write mailbox + `pick[layer][n_miss]` + `p3` FP32 sum + `PcieModel`/`Costs`).
  - **B4:** Qwen Coder 256-expert pack (and IQ3_S) conversion, Ref A', G7, speed curve.
- **Phase C (separate plan mode):** prefix reuse (`SAVE`/`RESTORE`/`RESUME`), `B=1..8` continuous batching, multi-tier KV, 262K serving.
- **T1 & DeepSeek V4.1-Flash (separate plan modes):** single-p150a Gen5 ×16 tiered Qwen, then 763B DeepSeek V4.1-Flash (`ds4` protocol, Coder 192E → Full 384E + Engram + DSpark + O_DIRECT SSD).
