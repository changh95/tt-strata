# Progress log (append-only)

Add a dated entry for every step that matters, with evidence paths. Never edit an old entry; add a correction entry.

## 2026-11-10: read-only recon, owner answers, docs and hooks
- Five read-only recon passes (Strata server/protocol; fnx source; sjettTT and the 8x package; Qwen model card and
  safetensors headers; tt-metal/kmd/Galaxy docs) are consolidated in `docs/recon/2026-11-10.md`. The raw clones lived in
  a session scratchpad and are not kept; every claim there carries its source revision.
- **No `/dev/tenstorrent/*` node was opened and no tool was run against a chip.** Host reads were sysfs and `/proc` only
  (the kmd attributes below are answered by the driver, which may read device telemetry; they were read for tray 2 only): PCI vendor/device ids and symlinks for
  all 32 devices (cached attributes), then link width/speed and the kmd attributes `tt_card_type`, `tt_fw_bundle_ver`,
  `tt_m3app_fw_ver`, `tt_aiclk`, `tt_axiclk` for the eight tray-2 devices only. `tt-smi` was not run: version 4.1.2
  enumerates through UMD (`tt_smi/tt_smi.py:853-854`) and would open every chip, including the other trays that other
  agents use. Results are in `PINS.md` and `CLAUDE.md`.
- Owner answers: another Claude agent develops on the other trays (so tray 2 is ours alone and the other trays are
  hands-off); touching anything is fine if it affects no other process; the host state is ours to check; work happens in a
  Strata fork and the README's hardware list should be able to include Tenstorrent; no GPU server exists and only values
  measured with Strata should be used (read as: Strata's own benchmark protocol and result format; ADR-003, phases M5).
- Working tree: clone of the fork `changh95/Strata` at `dbb2d168`, `upstream` remote added. Nothing committed or pushed.
- Written: `CLAUDE.md`, `PINS.md`, `docs/phases.md`, `docs/adr/*`, `.claude/settings.json` and hooks, `tt/pytest.ini`,
  `tt/tests/` (95 device-free tests, all pass). Evidence: `tt/tests/test_claude_hooks.py`.
- Waiting for the owner's approval before M0.

## 2026-11-10 (later): owner answers, round 2; IOMMU check; one correction
- Owner: the push policy is accepted (private `tt-strata` on request and at milestone ends; the public fork only when told);
  the hook additions in ADR-012 are accepted; the other agents will not use tray 2; "check the IOMMU" (below, read-only).
- **Correction to the entry above:** "only values measured with Strata" does not mean our own `strata bench run` format.
  The owner means speed is compared with the values Strata publishes. The README lists only DeepSeek V4.1-Flash speeds
  (`README.md:75-83`). The Qwen3.8-Flash-Next values are in `docs/DETAILS.md:43-73` ("Speed (measured)": prompt and output
  tokens/s at 1K, 4K, 32K, 64K, 128K, 262K for Q2_0, IQ2_XS, IQ3_XXS, IQ3_S and Coder; RTX 5070 12 GB on PCIe 5.0 x16,
  Ryzen 5 7600, 64 GB DDR5, engine 0.1.26, greedy, 256 generated tokens, MTP `--spec 4 --spec-min-p 0.5`; raw data and method
  in `bench/results/2026-09-29-speed-0126/`). ADR-003, `docs/phases.md` (M0 item 10, M5) and `CLAUDE.md` now say this.
  Still to confirm with the owner: that `docs/DETAILS.md`, not the README, is the baseline table.
- IOMMU check (read-only; no device opened): AMD EPYC 9354P, AMD-Vi, boot log "Default domain type: Passthrough (set via
  kernel command line)". The tray-2 chips are in single-device IOMMU groups 101-108, each `type=identity`
  (`/sys/kernel/iommu_groups/{101..108}/type`). tt-kmd 2.10.0 (`/usr/src/tenstorrent-2.10.0/memory.c:576-580, 636-642`) rejects
  `PIN_PAGES_READ_ONLY` with `-EOPNOTSUPP` on an identity domain, so ADR-006 Plan B (read-only pin) fails as configured;
  Plan A (plain `PIN_PAGES`) needs no host change. The 58-bit DMA cap is built in (`blackhole.c:814`, `enumerate.c:338-339`).
  Static result: M0 confirms it with one small probe through `tt/tools/chip`. No host change was made.
- Updated: `CLAUDE.md`, `PINS.md`, `docs/phases.md`, ADR-003, ADR-006, ADR-011, ADR-012, `docs/adr/README.md`,
  `docs/recon/2026-11-10.md`.

## 2026-11-11: model scope and weight source (owner chose option C)
- The owner widened the scope: Qwen3.8-Flash-Next first, DeepSeek V4.1-Flash-1017 later, and "the models Strata uses" as the basis. Two
  read-only recon passes (Strata's Qwen packs and tooling; DeepSeek V4.1-Flash-1017) are in `docs/recon/2026-11-11-models.md`.
- Findings that shaped the decision: no Strata pack is BF16 (ISTA packs are GSQ-RCO post-training quantization, others are fine-tunes or
  retrains); Strata's yardstick is Unsloth Q8_0; Strata has no CPU-only engine; the checkpoint shards are identical at three revisions;
  the packs hold the n-gram table as 28.8 GB IQ4_NL; a 2-bit pack held as bfp4_b is about twice as large and may add error.
- Decision (ADR-013): staged. M1 from the original BF16 with Ref A; M1.5 from the ISTA pack (Q2_0 first, IQ3_S second) with Ref A' (the
  dequantized pack on the CPU); the pack becomes the default only after its gates pass; DeepSeek gets its own plan after Qwen M5, with design
  constraints only until then. ADR-003 item 3 is superseded.
- Updated: `CLAUDE.md`, `PINS.md`, `docs/phases.md` (M0 items 11-12, new M1.5, R11, R12, Phase 2), ADR-003, ADR-007, `docs/adr/README.md`;
  new ADR-013. Open for M0: the pack download (about 66 GB for Q2_0) needs the owner's OK.

## 2026-11-11: M0 Stage A (device-free)
- Hook bug found and fixed: a command with backslash-newline continuations made the guard fail to parse and then block on a forbidden word that
  was only inside a quoted commit message. The parser now joins continuations; five regression tests added (`tt/tests/test_claude_hooks.py`).
- `tt/tools/chip` (`chiplib.py`, `tt/config/{host,chips}.yaml`): allowlist by BDF, flock leases, whole-core CPU pool (16-31 plus siblings 48-63),
  timeout by process group, `runs.jsonl`, namespace sandbox (ADR-014). 43 tests. The sandbox was tried with stand-in nodes only; no Tenstorrent
  device was opened and nothing was written to `tt/bench/runs.jsonl`. Gotcha found: the bind-source directory fd must be opened after `unshare`.
- `tt/tools/budget.py` read the 131 shard headers of Qwen3.8-Flash-Next @ 812d96e1 (about 180 KB; header bytes equal the index `total_size`):
  `docs/tt/budget.md`, `tt/config/budget-qwen3.8-flash-next.json`. It reproduces the recon numbers: routed experts 67,947,724,800 B in bfp4_b
  (24,576 x 2,764,800 B); on one chip 24.07 GiB (9,348 experts, 38%) are left at 32K context and 21.28 GiB (8,265, 34%) at 262K, with a 2 GiB reserve that is
  an assumption; two chips would need 99% of each chip for experts alone. 24 tests.
- `docs/tt/speed-baseline.md`: the published rows are `docs/DETAILS.md:43-73`; the code-agent prompts of those rows (`bench/prompts/*/...-code-agent.ids`) are not in the repo, so our
  table uses equivalent prompts of the same sizes and says so.
- `docs/tt/reference-plan.md`: gates use Strata's own yardstick (`tools/quant_quality.py` on `data/quant_quality/v1`, top-1 and KL over the 64 most likely tokens).
  **Blocking finding: storage.** 323 GB free vs a 360 GB checkpoint plus caches (R13); not touched, the owner decides.
- ADR-014 written. Still open in Stage A: `docs/tt/protocol.md` (drafted by a read-only agent, citations to be spot-checked).
- Evidence: `git log` (commits e05be6f1, 3b8efcf0), `.venv-tt/bin/python -m pytest ... tt` (167 passed).
- Waiting for the owner: Stage B (first device contact), Stage D (pin ladder), Stage E (66 GB download), the storage question.

## 2026-11-11: M0 Stage C research and `docs/tt/protocol.md`
- `docs/tt/protocol.md` (M0 item 7): drafted by a read-only agent from the clone; 52 key citations checked by script (51 literal hits, the 52nd explained). Facts that shape the engine: the server starts only the `exe` (no interpreter, no
  wrapper); READY without `stop` means the server never stops a request; a DONE with fewer than 6 numeric fields wedges the request up to 300 s; the stall watchdog kills an engine that is silent and idle for ~90 s, so print `PP` every
  30 s; `end_leftover_engines` probably does not match a shebang script. ADR-002 updated.
- `docs/tt/tt-metal-pin.md` (M0 item 9, research only; nothing built): pin `v0.83.0-dev20261107` (`0652853d`). The demo needs none of sjettTT's patches. FW 19.13.1.0 and KMD 2.10.0 pass every version gate found (UMD minimum bundle 18.5);
  the ETH FW inside bundle 19.13.1 is unverified. The demo pins HF revision `f5d08274bafd` and refuses `main`'s tokenizer files; its launcher can select the first four chips in BDF order (tray 1), so it is never run (R14); BF4 cache
  generation opens the mesh (a device run).
- Host reads: all five unmounted NVMe drives are `ceph_bluestore` (not available; R13 updated); 1 GiB hugepages: 32, all in use, 2 MiB: 0 (ADR-006 updated).
- Updated: `PINS.md` (tt-metal and checkpoint rows), `docs/phases.md` (R13, R14), ADR-001, ADR-006, `docs/tt/reference-plan.md`.
- Next: clone the pinned tag into `/home/ttuser/experiments/strata-deps/tt-metal` and build (8 cores plus siblings, 16 jobs, `nice`).

## 2026-11-11: M0 Stage C done (tt-metal built and tested; no chip opened)
- Pinned tag `v0.83.0-dev20261107` (`0652853d`) cloned to `/home/ttuser/experiments/strata-deps/tt-metal`; the cited lines of the research were re-opened there (all hold, details in `docs/tt/tt-metal-pin.md`).
- Build: `./build_metal.sh --release`, 16 jobs on 8 cores plus siblings, `nice -n 10`: `build exit: 0`. Python env created, Transformers 5.16.1 installed.
- `tt/tools/chip run --none` added (empty `/dev/tenstorrent`, no lease): `import ttnn` works with no chip visible; the demo's device-free tests ran through it: **1,381 passed, 114 skipped (all need the checkpoint), 0 failed, 9 min 6 s**.
  Evidence: `tt/bench/runs.jsonl` (2 lines, mode `none`, bdfs `[]`), log `/home/ttuser/experiments/strata-data/logs/demo-device-free-tests-0652853d.log`.
- Decision: Python on ttnn for the engine process (`docs/tt/tt-metal-pin.md`). 169 device-free tests in this repo pass.
- M0 status: items 5-7, 9, 10, 12 done; items 1 and 3 (topology, isolation test) need Stage B, 4 and 8 need Stage D, 11 needs Stage E; storage (R13) is open.
- Waiting for the owner: which caches to delete (the list of 2026-11-11), Stage E (66 GB download), then Stage B and D.

## 2026-11-11: Stage B prepared; correction about the empty `TT_VISIBLE_DEVICES`
- **Correction:** the commit message of `9bc57523` and the first text of ADR-014's zero-chip section said that UMD opens nodes even with an empty `TT_VISIBLE_DEVICES`. Wrong: the pinned UMD returns an empty list before touching any node
  (`pci_device.cpp:253-266`), and a strace of the probe with zero chips shows no `/dev/tenstorrent` or `/sys` access. UMD opens every node it finds only for a non-empty list (`get_bdf_to_device_id_map`, :1232-1244). ADR-014 is corrected;
  the empty directory of `--none` remains a second layer. The commit message stays as it is (unpushed history is not rewritten); this entry is the record.
- Pinned UMD Python bindings (0.9.16, built from the submodule `5da9fe5a`) installed in `/home/ttuser/experiments/strata-deps/venv-umd`, apart from the tt-metal venv (which carries a PyPI `tt_umd` 0.9.12, not the pinned one).
- New device-free tools with tests (180 pass): `tt/tools/probe_topology.py`, `tt/tools/topology.py`, `tt/tools/strace_devices.py`. Dry run of the probe with zero chips under strace: empty result, no TT path touched.
- Source reading that shapes Stage B: the ttnn init path (`MetalContext` -> `Cluster`) starts the device and asserts RISC reset, so it is not "read-only"; the probe uses UMD's topology discovery instead, which on Blackhole only reads
  (retrain is a no-op, no remote devices, no writes). Details and the procedure: `docs/tt/stage-b-plan.md`.
- Waiting for the owner's OK for Stage B (that plan), Stage E, the storage question and the list of caches to delete.

## 2026-11-11: M0 Stage B done (first device contact, read-only) and the approved cleanup
- Owner approved Stage B in full, Stage E, and the deletion of four items. Deleted: docker image `upstream-tests-bh-glx:v0.70.0-dev20260418` (20 GB), HF `lerobot/pi05_base` and `pi05_libero` (28 GB, no other entry referenced the two blobs),
  `qwen3-32b/tt_cache_serve` and `tt_metal_cache_rel` (83 GB; none in use, last modified 2026-10-14). `uv cache prune` removed 12 GiB of cache files but **freed no disk space** (the files are hardlinked into venvs); the "36 GB" estimate was wrong.
  Free space: 332 GB -> 464 GB. Not deleted: `qwen3-32b/models/Qwen3-32B` (62 GB weights, not a cache) and the rest of that directory (logs 16 GB, wt 16 GB, tt-inference-server 13 GB, tt-metal 10 GB).
- Stage B (`docs/tt/isolation-2026-11-11.md`): B1 the x8 chip, B2/B3 the other seven chips one by one, B4/B4b all eight, B5 a 4-chip group with four single leases at once plus a refused lease: 15 runs, every one opened only its leased nodes
  (strace verdicts in `docs/tt/evidence/`, independent grep over all logs, tray-2 sysfs state unchanged). Topology: a 2x4 grid, 2 links per adjacent pair, 24 links to chips outside the tray; row-b (`0000:45-48`) holds the x8 chip.
- Mistakes found and fixed: the strace analyzer missed every open of a `-y` run (found by comparing with the raw log; fixed with regression tests and an independent grep); the first probe turned the ethernet scan off by setting
  `discover_remote_devices` false (B1-B4 found no links; B4b and B5 used the corrected probe).
- New in the repo: `chips.yaml` topology fields, `tt/tools/{probe_topology.py,topology.py,strace_devices.py,stage_b_run.sh,stage_b_concurrency.sh,fetch_pack.sh}`, `docs/tt/evidence/`; 185 device-free tests.
- Stage E: the first download attempt failed with HTTP 404 (the files live under `Q2_0/` in the repo); the script is fixed and the download is running/verified (see the next entry).
- New risk R15 (shared ethernet links with other trays). Still open: Stage D (pin ladder), the 360 GB checkpoint for M1 (disk: 464 GB free vs about 452 GB needed plus the 66 GB pack), R13.

## 2026-11-11: R15 answered by source reading; Stage E tools
- R15 (`docs/tt/ethernet-r15.md`, agent research over the pinned checkout): the default tt-metal open of a Blackhole chip writes to and resets/reloads the active ethernet cores of that chip, including those facing other trays
  (no link retrain found in source); the 1x4 fabric init also writes routing tables to all of them; teardown repeats the return-to-base and reset. UMD's own comment says those cores should be left alone, tt-metal does not honour it
  (`control_plane.cpp:3112-3121`). The x8 chip `0000:46` has no outward link; the least exposed 4-chip lines have 8. No rtoption avoids it; `TT_METAL_DISABLE_MULTI_AERISC=1` reduces the hand-off; the real fix is a source patch.
  Effect on the owner's Stage D approval: the x8 part is not affected; the x1 part (a chip with outward links) waits for the owner's decision.
- Pack Q2_0 downloaded and verified (sizes and SHA-256 equal Strata's pins), then deleted `qwen3-32b/models/Qwen3-32B` (approved; 65 GB): free space 463 GB.
- Stage E tools, all device-free with tests (221 pass): `gguf_header.py` (headers; layout checks of both shards pass; `docs/tt/weights.md`), `dequant.py` (Strata's own ggml dequantizers built from `ggml-quants.c`; Q2_0 equals a numpy formula, nine other
  types equal the independent `gguf-py`; on 12 real pack tensors they match it with max difference 0.0), `bfp.py` (bfp4_b/bfp8_b round trip, **bit-exact with tt-metal's C++ row packer**, scalar, AVX2 and AVX-512), `requant_error.py`.
- Found on the way: `ttnn.from_torch` needs a cluster even for host-side packing ("No chips detected" with an empty `/dev/tenstorrent`), so the block-float encoder was reproduced from `bfp_simd.hpp` instead; and the GGUF layout check cannot see an error
  smaller than the alignment padding of one small tensor (documented, tested).

## 2026-11-11: M0 item 11 done (offline pack check)
- `docs/tt/weights.md` (pack structure and name map), `docs/tt/requant-error.md` (measured on the CPU, no chip): the Q2_0 experts cost 7.5% relative weight error in bfp4_b (11.3% for a Gaussian, nothing zeroed) and 0.5% in bfp8_b; the dense
  tensors (Q3_K..Q6_K, IQ4_XS) lose 4-23% of their weights to zero in bfp4_b and need bfp8_b (0.7-0.9%). R11 is answered for the weights; the effect on the logits is the M1.5 gate.
- Device-free evidence: `docs/tt/evidence/{pack-dequant-check,requant-error-q2_0}.json`; log of the measurement in `strata-data/logs/`; run recorded in `tt/bench/runs.jsonl` (mode `none`).

## 2026-11-11: M0 Stage D1 done (what a host pin can be)
- Raw KMD probe `tt/bench/pin_probe.c` on the x8 chip `0000:46:00.0` through `tt/tools/chip run --x8` under strace (no UMD, no tt-metal, no firmware or Ethernet contact; verdict of all four runs: node 13 only, no violation). Results in `docs/tt/host-pin.md`,
  evidence `docs/tt/evidence/stage-d1-*.jsonl`: `PIN_PAGES_READ_ONLY` gives `-EOPNOTSUPP` (M0 item 4 done); a plain pin of 4 KiB pages gives `-EINVAL`; one THP (2 MiB) pins in 0.036 ms; **4 MiB of THP gives `-EINVAL`**; 32 separate 2 MiB pins over 64 MiB all work and
  their physical addresses are unrelated (longest contiguous run 2 MiB). The ladder stopped at 4 MiB by design, so 64 MiB, 256 MiB and 1 GiB were not tried.
- Cause, from the installed tt-kmd source (read before the run): on an identity IOMMU domain the driver accepts a pin only if the pages are physically contiguous (`memory.c:739-742`). This corrects ADR-006, which said a plain pin has no condition (amended).
  Consequence: the host tier is a pool of 2 MiB pins plus a chunk table, unless the owner switches the chips to translated domains (not decided; options in `docs/tt/host-pin.md`).
- Read from the tt-metal/UMD source, not yet run: UMD treats an identity domain as "IOMMU disabled" (`pci_device.cpp:103-109`), so `GetMemoryPinningParameters` returns zeros (`pinned_memory.cpp:457-459`); D2 shows what the pinned-memory API really does.
- Next: D2, the host-read bandwidth through 2 MiB chunk pins with a Tensix NOC-read kernel on the x8 chip; the x1 part waits for the owner's confirmation that the other tray owners are told (R15).

## 2026-11-11: M0 Stage D2 done for the x8 chip (host-read bandwidth)
- `tt/bench/host_read_bench.cpp` + `kernels/host_read.cpp` + `build_host_read.py` (flags taken from the checkout's own ninja compile command): a pool of 2 MiB pins (`PinnedMemory::Create`, `get_noc_addr`), read by Tensix cores over PCIe, chunk bus addresses as runtime arguments. First full tt-metal open/close
  of a chip on this stack (chip 13 / `0000:46:00.0`, link Gen5 x8 read from sysfs); six device runs under strace, every verdict clean (node 13 only), no hang, nothing killed. Results in `docs/tt/host-read.md`, evidence `docs/tt/evidence/stage-d2*.jsonl`.
- **28.4 GB/s** from 2 cores up with 16 KiB reads (90% of the 31.5 GB/s theory), the same with a 256 MiB pool and with the host L3 flushed; 4 KiB reads need 4 cores for the same rate; 1 KiB reads give 12.9 GB/s with 4 cores. Reference (other method, not measured here): tt-metal#64622 6.2-6.5 GB/s.
  All 43 correctness checks (first and last 1 KiB of every chunk) matched. Arithmetic, not decode: reading all 10 experts of 48 layers (1.327 GB per token) from the host at this rate takes 46.7 ms, so about 21 tokens/s at most on the x8 chip without an on-chip expert cache.
- tt-metal facts seen by running: `GetMemoryPinningParameters` = `{0, 0, false, false}` and `IOMMU: disabled` (identity domain), yet 2 MiB `PinnedMemory::Create(map_to_noc=true)` works and the kernel reads the right bytes.
- The x1 part of Stage D2 is not done: opening a chip with outward links resets and reloads its Ethernet cores (R15). It waits for the owner's word that the other tray owners are told. The notice text is in `docs/tt/notice-tray-owners.md`.

## 2026-11-11: owner decision, no x1 bandwidth measurement
- The owner dropped the x1 part of M0 item 8: most users run x16 or x8, so x1 chips are used only for build and hang checks, not for performance numbers. The x1 reference value (1.46 GB/s, tt-metal#64622) stays a reference only; nothing of ours is measured on x1.
- Opening any chip with outward links (an x1 functional check, or a multi-chip line) still waits for the owner's confirmation that the other tray owners are told (R15, draft in `docs/tt/notice-tray-owners.md`).
- With this, every M0 acceptance item has its evidence (items 1-12 in `docs/phases.md`); the M0 closeout (tag `m0`) and the M1 plan are next, and the M1 plan is shown to the owner before any M1 work.

## 2026-11-11: M0 closed, M1 plan approved, disk made room, first push
- M0 closed: local annotated tag `m0` on `ec1678e9` after the fork-rule check (`git diff dbb2d168 -- serve apps src include metal sycl` empty) and 221 passing device-free tests. Pushed to the private `changh95/tt-strata` (remote `track`, verified private before the push) on the owner's word: branch `main` and tag `m0`. The public fork `origin` was not pushed.
- M1 plan (plan mode, three read-only studies of the demo: session API, weights/caches/disk, mesh/profiles/tests) approved by the owner; the plan file is `~/.claude/plans/moonlit-gathering-raven.md`. Facts that shaped it: `Qwen38ChatSession.complete` takes and returns token ids with `on_token` and `should_stop`; serving needs all 131 checkpoint shards (expert shards cannot be deleted);
  the BF4 cache key binds to the mesh, so the 4-chip line is chosen before it is built; the demo's QuietBox mesh descriptor has `count: 4` and tray 2 has 2 links per pair; a line must be an induced path, which rules out the two 8-link "lines" that close a square (the minimum is 8 for 41-45-46-47, 41-42-46-47, 45-46-42-43, 45-46-47-43; row-b has 10).
- Disk (R13): the owner approved deleting `pi05/runs/galaxy`, `qwen3-32b/logs` and `qwen3-32b/wt`. Done: `qwen3-32b/logs` (16 GB), `pi05/runs/galaxy` except 3.0 GB of read-only files in `wp0-golden` and `wp2-golden` (`rm` was refused, mode `r--`; they look protected on purpose, so I did not change their permissions), and 12 clean git worktrees of `qwen3-32b/wt` (`git worktree remove`, no force; commits stay in the repo).
  Kept: 11 worktrees with one untracked directory `models/demos/qwen3/` each, `s4-pf-run` (not a git tree) and 5 tiny `plugin-*` trees of another repo. Free space on `/`: 424 GB -> 525 GB (needed: about 480 GB).

## 2026-11-11: M1 Stage A (device-free groundwork), first part
- **`chip exec`** (`tt/tools/chiplib.py`, `tt/tests/test_chip_exec.py`, 8 tests): lease, CPU pin, start line, sandbox, then `exec` in the same process. Tested with stand-in nodes: pid kept, lease held while the command runs and freed by a SIGKILL, a parent-death signal set before the exec survives unshare + exec, same refusals as `run`.
- **Engine process** (`tt/engine/`): `engine_protocol.py` (stdout claimed before imports, one flushed line per event, one terminator per GEN, STOP bound to the GEN that was current, QUIT/EOF/SIGTERM, PP heartbeat that stops when the backend stops polling, fatal path exit 3), `engine_backend.py` (the interface), `engine_fake.py`, `engine_main.py`, the `strata-tt-engine` shim.
  `tt/tests/test_engine_protocol.py` (33) drives a real process; `tt/tests/test_engine_server.py` (6) puts **Strata's real, unmodified `serve/server.py`** in front of it: handshake, a full request, the stop token, sampling keys, logprobs -> HTTP 400, client disconnect -> STOP -> next request, fatal -> 503 and exit 3. No device was touched.
  `.venv-tt` got jinja2, psutil and regex (the server and its tokenizer import them).
- **Tokenizer directory** (`tt/serve/make_tokenizer_dir.py`): from the pack's GGUF metadata. `vocab.json` (default JSON separators, not ASCII-escaped), `merges.txt` (CRLF, no trailing newline) and `token_type.json` equal Strata's pins in `setup.py:289-293` byte for byte (size and sha-256); the GGUF's chat template equals `serve/chat_template.jinja`. Written to `strata-data/tokenizer-ista-q2_0` (outside the repo).
- **Lines** (`tt/engine/engine_profiles.py`, `tt/serve/line-1x4-2links.textproto`, `chips.yaml` groups): of the 14 induced 4-chip paths of tray 2 the minimum is **8 outward links**, reached by 41-45-46-47, 41-42-46-47, 43-42-46-45 and 43-47-46-45 (all contain the x8 chip); the two 8-link "lines" of `ethernet-r15.md` that close a square are rings and cannot be a demo line.
  The demo's QuietBox descriptor asks for 4 links per pair and STRICT fabric mode throws below that; ours says 2. Profile fields come from reading `hardware_profiles.py` and `physical_route.py`; **not yet run on a device**.
- `tt/serve/make_run_config.py` writes the Strata run-config (drafting off, `mtp` false, no vision/parallel, READY deadline 3600 s). ADR-015 records the process model. The tray-owner notice now names the line (8 links to other trays) and the steps.
- 285 device-free tests pass. Still open in Stage A: `tt/ref/ref_a.py` (Ref A, waits for a read-only study of the demo's CPU oracle).

## 2026-11-11: M1 Stage A done (device-free groundwork); Stage B started (checkpoint download, owner's go)
- **Ref A code** (`tt/ref/ref_oracle.py`, `ref_a.py`, `strata_tsv.py`; 14 + 5 tests, the torch ones run with the demo's interpreter through `chip run --none`): the demo's CPU oracle with 12 exact-text patches that turn its BF16 guards into FP32 guards (applied while importing, each must match exactly once in the pinned sources, checked by a test), weights converted to float32 at the three checkpoint reads;
  a layer-major driver (all items through layer 0, then 1, ...; state saved every 4 layers, resumable), a float32 head over the full 248,320 vocabulary with top-64 log-probabilities per position, and the routing trace (10 expert ids and weights per token per layer). Output is the quality TSV that Strata's own `tools/quant_quality.py compare` reads (tested through its `read_run` and `compare`).
  Not yet run on the real checkpoint: the checks of stage C (against the demo's BF16 oracle on a few layers, and against the 96 tokens of the demo's `json` greedy record) come first.
- **Found in the demo** (read-only): a ModelScope downloader with per-shard SHA-256 verification and resumable 128 MiB segments (`tools/download_checkpoint.py`, release revision `2741eec1...`, byte-identical to the pinned HF revision `f5d08274`); its listing has 145 files, 360,023,351,829 B, with the 131 safetensors shards summing to 360,000,192,888 B (the pinned total).
  A reference corpus `Q38-REF-v1` (36 items: 12 acceptance, 2 books, 4 evals including 2 GSM8K prompts, 2 long, 16 served; 55,897 positions, 15,163 scored) as token ids, with stamps for the HF, BF16-oracle and BF4-oracle columns but not the columns themselves.
- `tt/serve/demo_env.py` (environment and command lines for the demo's server in `validate`, `prepare` and `acceptance` modes, never `TT_VISIBLE_DEVICES`), `docs/tt/bringup.md` (stage D steps D0-D6, what to expect, when to stop).
- **Checkpoint download started** (owner's go: the demo's downloader, through `chip run --none --cores 4`, log `strata-data/logs/checkpoint-download.log`, target `strata-data/checkpoint/f5d08274bafd`): about 150-270 MB/s, every shard hashed on arrival.
- 300 device-free tests pass (4 skip without torch).

## 2026-11-11: M1 stage B done (checkpoint in place and verified); stage C checks of the demo's own tests
- **Checkpoint**: 145/145 files verified by the demo's downloader (131 safetensors shards, 360.02 GB with the config and tokenizer files), revision `f5d08274bafd...`, `strata-data/checkpoint/f5d08274bafd`. 11,124 s wall, 32 MB/s on average (150-270 MB/s at first, 20-40 MB/s later). Log: `strata-data/logs/checkpoint-download.log`. Free disk after: 187 GB.
- **Correction to `docs/tt/bringup.md`**: the demo's `--validate-only` is not device-free. It requires `TT_VISIBLE_DEVICES` equal to the profile's BDF list and calls `ttnn.cluster.serialize_cluster_descriptor()` (UMD reads the chips). Under `chip run --none` it stops at the first check (`TT_VISIBLE_DEVICES is '', expected ...`, rc 1, nothing opened). Its provenance and CPU-preparation part is now step D1 (after the UMD-only cluster check, needs the owner's word, R15). D0 is now the demo's no-device test suite with the real checkpoint.
- **D0 result, the demo's no-device tests with the real checkpoint** (`QWEN38_CHECKPOINT=...`, `chip run --none --cores 8`, demo interpreter, tt-metal `v0.83.0-dev20261107`): 1,489 passed, 96 skipped, 0 failed, 9 min 49 s (before the checkpoint: 1,381 passed, 114 skipped). Log: `strata-data/logs/demo-tests-ckpt.log`.
  Of the 96 skips, 71 need a mesh device (`mesh_device` fixture; stage D) and 25 need `QWEN38_TRANSFORMERS_SRC`. Those 25 compare the demo's mrope, GDN, QSA, MoE, GR, final mixer and PLE code with the official `qwen4_exp` of Transformers 5.16.1 on the real checkpoint. 5.16.1 is the version the demo's README pins and the one installed in the demo interpreter, so `QWEN38_TRANSFORMERS_SRC` points at its site-packages (no download). Rerun of those files: **67 passed, 0 skipped**, 17 s (`strata-data/logs/demo-tests-transformers.log`).
  What this tells us: the demo's CPU components, the base of Ref A's oracle, equal the official implementation on layer 0 and a few more layers of the real weights (these tests are per component, not a whole-model forward). It does not yet test Ref A's FP32 patches; that is `check_ref_a.py` (stage C, not started).
- Evidence: `tt/bench/runs.jsonl` (the download, the failed validate, the three test runs; all `--none`, no chip opened).

## 2026-11-11: M1 stage C done: Ref A measured; **Ref B4 shows the BF4 gate is missed with plain rounding**
- **Ref A** (float32, original checkpoint, host CPU, `chip run --none --cores 16`): quality set 5 x 1,000 tokens in 5 min 15 s (about 5 s per layer, 5,000 tokens), the demo's 13 greedy records in 7 min 36 s. TSVs, routing trace and metadata in `strata-data/ref/` (`ref-a-quality.tsv`, `ref-a-records.tsv`, `ref-a-quality.routing.pt`). Strata's `quant_quality.py` reads the TSV unchanged (self-compare: top-1 100%, KL 0, PPL 4.030).
- **Layer check** (`check_ref_a.py layers`, layers 0-3, 96 tokens): FP32 with the demo's loop vs Ref A's layer-major loop: relative error 0.00000 (same math); demo BF16 vs FP32: PCC 0.99994-0.99997, relative error 0.9-1.1%.
- **Record agreement** (`record-agree --record all`): Ref A's top-1 equals the demo's CPU greedy token at 1,110 of 1,128 positions (98.4%); the gate record `json` 96/96; all 18 misses are near-ties (at most 0.32 nat). So Ref A is the model the demo's records come from, in float32.
- **Two bugs found by the first run on the real files**, fixed with tests: the records are named by their `prompt` field (every `mode` is "greedy"; the tool looked at `mode`), and `ref_oracle` cast the int64 PLE hash constants to float32 (the demo compares them exactly: `layer multipliers disagree with the pinned hash algorithm`). The records count is 13, not 12.
- **Ref B4** (`ref_a.py --experts bf4`, the routed experts rounded with the demo's own `bfp4_round`, 6 min 17 s): vs Ref A top-1 **90.31%**, mean KL **0.0923**; gate is 92% and 0.06. Per segment: code 95.1/0.050, multilingual 94.5/0.034, english 90.0/0.043, docs 84.9/0.122, agent 87.1/0.213 (`docs/tt/gates.md`).
  This is the early warning the M1 plan named. The gate is not changed. Next: a better quantizer on the same device grid (ADR-016) before the device runs, because the cache key and the cache itself depend on the weights that go in.
- Also: `tt/ref/gsm8k.py` (prompts as token ids with the demo's official template, answer extractor and scorer; the public test split is in `strata-data/gsm8k/`, sha256 3730d312...) and `tt/ref/ref_a_generate.py` (greedy float32 generator for Ref A's GSM8K answers), `docs/tt/gates.md`.

## 2026-11-11: BF4 quality: exponent choice does not help; the device block structure is verified on the CPU; ADR-016 (calibrated quantizer)
- **Ref B4best** (shared exponent per block chosen for the smallest squared weight error, `tt/quant/bf4_grid.py`, 8 min 17 s): top-1 **90.19%**, KL **0.0932** vs RTN's 90.31% / 0.0923. Same failure of the gate; weight-space error is not the right measure. (`strata-data/ref/ref-b4best-quality.tsv`)
- **Packer and layout facts, no device**: read `tt_metal/impl/data_format/bfp_simd.hpp` (one shared exponent = the largest of 16 values of a tile row, value `q * 2^(E-2)`, q 0..7, nearest-even, saturating): bfloat16 inputs round exactly like `bfp4_round`, and grid values re-pack without loss. `tt/quant/check_layout.py` fed the real `prepare_w0_w1_tensor_for_moe_compute` and `prepare_w2_tensor_for_moe_compute` coordinates:
  in both ring sizes every aligned run of 16 packed values is 16 consecutive output elements at one input index, never across gate and up (204,800 W0/W1 and 102,400 W2 runs per expert, 0 exceptions). So the BF4 blocks of Ref B4 are the device's.
  The host BFP4 packer itself cannot run in the empty namespace (`from_torch` to bfloat4_b: "No chips detected", first attempt of `tt/quant/check_packer.py`); that check moves to bring-up step D1b.
- **ADR-016** (Accepted: ADR-003 item 2 had already decided GPTQ through a CPU port if RTN misses the gate): a quantizer on the device grid whose output the demo's own cache builder packs, an injection at `Qwen38Checkpoint.tensor_slice`, one cache root per quantizer id, calibration data of our own disjoint from the gate text, validation through Ref A's driver before any device time. The cache build waits for the store.

## 2026-11-11: scope clarified by the owner; the quantizer work (ADR-016) is shelved
- The owner said the goal is the Strata engine running on Tenstorrent Blackhole, not improving the model. I had grown the BF4 quality gate into a quantizer project; it is stopped (the tuning job was killed, the 48-layer run was never started) and ADR-016 is marked Shelved. Memory note added so it does not come back.
- What was measured before the stop, kept as numbers: RTN BF4 vs Ref A top-1 90.31% / KL 0.0923 (gate 92% / 0.06); best-exponent rounding 90.19% / 0.0932; GPTQ pilot on layers 0-1 only: KL 0.0313 vs RTN's 0.0353 (top-1 94.19% vs 94.69%), in-sample Hessian error 7-11x lower, which shows the fit to the calibration text did not carry over; RTN KL by layer range (only that range quantized): 0-1 0.0353, 2-5 0.0398, 6-11 0.0409, 12-23 0.0564, 24-35 0.0338, 36-47 0.0155 (not additive: the sum exceeds the 0.0923 of all 48).
  Strata's own numbers for scale: Unsloth IQ3_S 87.9% / 0.142 and UD-Q4_K_XL 92.8% / 0.055 against Q8_0 (`docs/MAC.md:184`); same pack on two backends 95.8% / 0.019 (noise floor, `docs/MAC.md:318-327`).
- Code kept and tested, not on the path: `tt/quant/` (BF4 grid, GPTQ, store, calibration builder, tuning tool), `tt/engine/engine_quant_server.py`, the `--quant-store` options of `demo_env.py` and the engine (default off), `data/quant_calib/v1`.
- The M1 device path is the demo's own conversion. The one thing between here and a running engine is the owner's word that the other tray owners were told (R15); everything that needs no chip is done.

## 2026-11-11: device recipe reviewed against the demo's main(); seven fixes before the first chip is opened
- A read-only review of `DeviceRuntime.open/_close` against `qwen38_chat_server.main()` found, among others, that the device library was imported before the environment variables were set (its operation timeout, cache paths and trace tracking would have been ignored), SIGTERM during start-up was only honoured after start returned, the error path skipped the release work the demo does, cleanup errors left the exit code 0, and the demo's post-build checks (context, chunked prefill, sampler, no drafter) were missing. All fixed with tests; list and reasons in `docs/tt/engine.md` ("Device recipe review").
- Tests: 365 pass in the repo interpreter; the profile, demo-backend and demo_env tests (37) also pass in the demo's interpreter through `chip run --none`, where the lazy profile table is checked against the real import.
- Still the same state: nothing of ours has opened a chip. Next step is the owner's word that the other tray owners were told (R15), then bring-up D1.

## 2026-11-12: bring-up D1 and D2 done on tray2-41-45-46-47 (the owner confirmed the tray owners were told)
- **D1, UMD only** (`m1-d1-line-41-45-46-47`, 0.4 s, `strace` shows only nodes 8, 12, 13, 14): 4 chips, links 41-45, 45-46, 46-47 with 2 links per pair, nothing else between them (an induced line); active ethernet channels 8, 6, 6, 8, as `chips.yaml` predicts; firmware bundle 19.13.1. **Demo `--mode validate`: pass** (about 12 s): the demo derived the line route [0,1,2,3] over nodes [8,12,13,14] from our profile, `context_limit` 32,704, chunked prefill, no MTP, runtime tt-metal `0652853d` (clean tree). This was the first real check that the demo accepts our profile fields; before it was read from code.
- **D2, first tt-metal open of the line** (`tt/tools/d2_open_close.py`: the demo's own `open_partition_b_mesh`, then our `DeviceRuntime._close`; nothing else on the device): the 1x4 mesh opened in 13.9 s (FABRIC_1D, Linear collective topology, identity and live-mapping checks passed), closed in 0.01 s, no cleanup errors, rc 0, `strace` only the leased nodes (and their hugepage files), all 8 chips `free` afterwards. The 2-link descriptor (`count: 2`) was accepted by STRICT mode. Warnings, both harmless: "no PGD grouping could be placed" (no pinning hints) and the Inspector RPC port 127.0.0.1:50051 was already bound by another process of this host (we did not take it).
- **One observation for the tray owners.** Between D1 (03:26) and D2 (08:55) channels 6 and 7 of chips 45, 46, 47 became active (active channels 6/6/8 -> 8/8/10). Their peers are chips that are not in tray 2 (all 8 tray-2 chip ids are known), one remote chip per chip, two channels each. UMD writes its cluster descriptor at discovery, before our process initialised anything: the descriptor of D2 (written 08:55:21, mesh open began at about 08:55:20 and ended at about 08:55:32) already lists these channels, and the probe after the close equals it. So these links were already up when D2 began; most likely a neighbouring tray was brought up in the meantime (the owners were told). Nothing in our runs created them. It does show that our fabric init, which writes routing tables to all ethernet cores of each mesh chip (`docs/tt/ethernet-r15.md`), touches cores with live peers on other trays. Nothing went wrong from our side; we cannot see the other side.
- D1b (`check_packer`) is not run: it belongs to the shelved quantizer path (ADR-016). Evidence: `docs/tt/evidence/m1-d1-d2-2026-11-12.json`; raw files in `strata-data/{probes,strace}/m1-d1-*`, `m1-d2*`; `tt/bench/runs.jsonl`.
- Next: D3 (the demo's single-op tests on the line).

## 2026-11-12: bring-up D3 on tray2-41-45-46-47: 44 device tests pass, one test fails for a reason that is not the hardware
- **Passed** (each file one lease, `strace` clean: only nodes 8, 12, 13, 14): `test_gr_device` 3, `test_router_tail_device` 3, `test_gdn_step_device` 2, `test_qsa_block_device` 15 (77 s), `test_gdn_public_device` 19 (80 s), `test_sampling_tails_device` 2, and `test_ttnn_source_sfpu_rounding` 3 (the demo's check that its frozen SFPU reciprocal and softplus reproduce exact words recorded on its source commit). First real kernels on the line: gated-residual, router tail, GDN step and public path, QSA block, sampling tails, with trace replay and program-cache checks.
- **Failed: `test_gdn_rows_device` (rows 32 and 128, seed 711; the same on every run).** The test compares the fused GDN rows kernel with the stock op chain with `torch.equal`; q, k, v and beta are equal, the gate `g` is not. Diagnosis (`tt/tools/diag_gdn_rows_g.py`, same inputs, float64 on the host as the exact value; `docs/tt/evidence/m1-d3-2026-11-12.json`): nearly every element differs; the fused kernel is up to about 990 fp32 ulp (about 1e-4 relative) from the exact value, the chain's stock softplus within 2 ulp.
  **Cause (from the code, and the passing source-rounding test):** the fused kernel uses the demo's frozen copy of the older stock softplus (`ttnn/fused/kernels/source_softplus.h`, recorded on source commit `cd9a1177` with SFPI 7.74, accepted against FP64 only at rtol 1e-3). This tt-metal tree's own Blackhole softplus was rewritten since (its header says the old fit "was thousands of ULP on [0, 5]"). The device reproduces the frozen numerics exactly (3 of 3 source-word tests), so it is not the hardware, firmware, KMD, descriptor or compiler (SFPI 7.95.0 is this tree's pin; `/opt/tenstorrent/sfpi` is 7.67.0 and is not used). The test's premise, stock op equals frozen copy bit for bit, does not hold at this tag.
  **What it means:** a relative error of 1e-4 in the decay gate is far below bf16 resolution (4e-3) and the BF4 weight error, so it does not threaten the goal; the decisive checks stay D6 (startup replay 96/96) and the quality numbers. The demo's test is not edited or skipped; it is reported as failing on this tag.
- New: `tt/serve/demo_env.py --mode pytest` and `tt/tools/run_demo_tests.sh` (one lease, `strace`, isolation verdict), `tt/tools/diag_gdn_rows_g.py`. A first attempt to rerun without `-x` died in argument parsing before any chip was opened (a value starting with `--` must be given as `--pytest-args=VALUE`); fixed and tested.
- Next: D4 (layer tests: `test_gdn_tp` layers 0 and 46, `test_qsa_tp`, `test_layer_tp`).

## 2026-11-12: bring-up D4 and D5: real model layers match the torch oracle on the line; the whole BF4 expert cache is built (65 GiB, 11 minutes)
- **D4, layers against the demo's torch oracle** (real checkpoint weights, 4 chips, `strace` clean; PCC floors from `tests/pcc_thresholds.json`; `docs/tt/evidence/m1-d4-d5-2026-11-12.json`): `test_gdn_tp` layers 0 and 46: PCC 0.99997-0.99999 (floor 0.99); `test_qsa_tp` layers 3 and 47: 0.9999 (floor 0.99); `test_layer_tp` with the routed experts from the BF4 cache: layer 3 (QSA + MoE) 0.9994-0.9996, layer 0 (GDN + MoE) 0.9988, 0.9940, 0.9897 (floor 0.98) and the harder injection score (the layer's own contribution) 0.9964, 0.9849, 0.9750 (floor 0.95); `test_moe_tp` (layer 0, BF4 experts, plus slab 512 and 2048): 0.986-0.989 (floor 0.98), 5 tests. Layer 0 is lower than layer 3 because its MoE output is a larger part of the result, and the BF4 rounding of the experts shows there; it is above every floor. This is the first evidence that real model layers compute correctly on Blackhole.
- **D5, the BF4 expert cache** (the demo's own builder, the checkpoint's weights rounded as the demo does; five `prepare` runs, 1, 3, 16, 16 and 13 layers): **12.9-13.1 s per layer, 1.4 GB each**, constant for all 49 (48 backbone layers and the MTP layer, which the demo builds although we run without MTP). Total 65 GiB (69.8 GB; predicted 69.4 GB on the 8-bank ring), 11 minutes of builder time plus about 12 s of mesh open and close per run. Host RAM was never a constraint (566 GB; the build is one layer at a time). Disk 192 GB free before, 127 GB after (the stop line was 60 GB). `strace`: only nodes 8, 12, 13, 14. The cache key directory is `8e711cb2...`; it binds the line, so a different line needs a rebuild.
- `tt/tools/run_demo_mode.sh` runs `validate`, `prepare` and `acceptance` the same way (lease, `strace`, verdict) and refuses to start with less than 60 GB free.
- **First D6 attempt died in the demo's argument parser, before any chip was opened:** `demo_env.py` passed `--acceptance`, an option the demo does not have (it is `--acceptance-prompts FILE`, with `--require-json-96` and `--acceptance-only`). `validate` and `prepare` had been checked by real runs; `acceptance` never was, and its unit test asserted my wrong belief. Fixed; three new tests parse every mode's arguments with the demo's own parser (abbreviations off).
- **Correction of the D4 entry above:** it says layer 0's PCC is lower than layer 3's "because its MoE output is a larger part of the result". That was a guess; nothing measured it. What is measured: layer 0 (GDN + BF4 MoE) 0.9897-0.9988, layer 3 (QSA + BF4 MoE) 0.9994-0.9996, both above the floors.

## 2026-11-12: D6 passes; our engine runs on the line and speaks the protocol; the engine's own life line replaces the server's SIGKILL
- **D6, the demo's acceptance run without MTP** (`tt/tools/run_demo_mode.sh m1-d6-acceptance`, 527 s for the first full start: the cache inventory found 0 missing BF4 layers, JIT cold, trace capture, replay 30 s, clean close; `strace` clean): **`gate_pass: True`, the `json` record matches 96/96.** `code` is identical too. The other ten leave the CPU record's greedy stream at token 6 to 63 (chat 26, fact 15, list 46, math 63, multilingual 39, prose 13, refactor 24, sky 19, story 6, summary 34); the records are CPU streams of the unquantized model, the device runs BF4 experts, so near-ties flip. Replay timing (four x1 chips, short context; a reference only, no performance claim): decode 39-40 tok/s, prefill of 37-434 tokens 0.2-0.7 s.
- **Cross-check against our own CPU models** (`strata-data/probes/m1-d6-device-vs-refs.json`; Ref B4 on the 13 records, `ref-b4-records.tsv`, 411 s): at the ten positions where the device leaves the record, Ref A (float32, original weights) gives the CPU token and the device token logprobs that differ by at most 0.615 nat (median 0.33); the device's token is Ref A's rank 1 to 3 (rank 1 for `summary`). Ref B4's first teacher-forced miss is at the same index as the device's in 6 of 12 records (json, code, fact 15, prose 13, refactor 24, sky 19) and one apart in a seventh (multilingual 39 vs 40); in the others they differ (B4 later or earlier by 1 to 47 tokens; `math` B4 never). Reading: every device divergence is a near-tie of the same kind the float32 model has with the CPU stream, none is early or large, and the device agrees with the host BF4 model where that model has a miss. It does not prove the device equals B4 bit for bit (B4 rounds only the experts and computes in float32), and G4 (top-1 and KL against Ref A over the quality set, through the engine's scoring mode) is still to be measured.
- **Stage E, our engine on the device** (`tt/tools/engine_smoke.py`: starts `strata-tt-engine --serve` from the run-config like Strata's server, speaks the protocol; `docs/tt/evidence/m1-d6-e1-2026-11-12.json`): start-up 101-108 s with warm JIT caches, start-up replay `pass`, `READY 32704 stop`; greedy `json` and `code` equal the CPU records through the protocol; the same request again gives identical tokens and `RESUME 84` (prefix reuse, first token in 47 ms); sampled requests with the same seed are identical, another seed differs; STOP during decode ends with `cancel` in 49 ms, nothing arrives after the DONE, the next request works; a token outside the vocabulary and prompt + max_new above the context get one `ERR` each and the engine stays usable; QUIT exits 0 and the run record has its end line.
  **32,000-token prompt:** 42.4 s to the first token (756 tok/s; M1, x1 chips, not a performance result), 252 `PP` lines with a largest gap of 0.2 s (the server's silence limit is tens of seconds); STOP during that prefill (a prompt with no common prefix; a repeated prompt reuses its prefix and has no prefill) ends with `cancel` in 0.205 s and the engine is usable after it.
  Three bugs of the driver itself were found and fixed on the way (a repeated prompt for the STOP-in-prefill check, the `chip list` column that holds the state, an argument that starts with `--`); the device runs were right each time.
- **The server's life line would have killed the engine with SIGKILL.** `serve/lifeline.py` sets `PR_SET_PDEATHSIG = SIGKILL` on the engine: when the server dies by `kill -9` or a crash the engine is killed at once and never closes the mesh, the worst way to end for a process that holds four chips with the fabric enabled, and a reset after it would be tray-wide and not ours to run. The server cannot change; the engine can: `tt/engine/engine_lifeline.py` sets the signal to SIGTERM (the path that cancels the request, closes the mesh and exits), a thread watches the parent pid, and a deadline (120 s, `TT_ENGINE_TERM_GRACE_S`) kills the process itself if the graceful end hangs, so the server's guarantee that the engine never outlives it stays. Tested with the fake backend: a Strata-style parent killed with SIGKILL, the engine runs its shutdown and exits; with a close that hangs, the deadline ends it; SIGTERM with a hanging close ends with SIGKILL after the grace. 383 tests pass.
