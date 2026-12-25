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

## 2026-11-12: M1 is done: Strata's unmodified server answers correctly in front of our engine on the line 41-45-46-47; the quality gate is missed and reported
- **Real server, real engine, HTTP** (`tt/tools/server_e2e.py`, `docs/tt/evidence/m1-e-2026-11-12.json`): the chat request "What is the capital of France?" is answered `Paris` (greedy, again identically, streamed, and with the server's own non-thinking defaults: temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5). The server stopped by SIGTERM takes the engine down (exit 0, chips free at once). **The server killed with `kill -9`: the engine closes its mesh and exits in 1.2 s, the deadline did not fire, the chips are free** (the engine's own life line, ADR-015 decision 7; the server alone would have killed it with SIGKILL). `--idle-unload 20`: the engine was gone after 26 s and the chips free; the next request loaded it again (105 s) and was answered. SIGTERM during generation on the bare engine: `DONE ... cancel`, exit 0 in 1.47 s.
- **G6, quality of the device against Ref A** (`strata-tt-engine --score` on the quality set, 4,995 positions, 5 min 53 s including start-up; `docs/tt/evidence/m1-g6-g7-g8-2026-11-12.json`): top-1 **87.37%**, mean KL **0.1420** (p99 2.23), perplexity 4.084 against Ref A's 4.030; by segment code 93.99% / 0.0711, docs 76.78% / 0.2187, english 88.89% / 0.0664, multilingual 92.59% / 0.0532, agent 84.58% / 0.3006. **The initial thresholds (92%, 0.06) are missed**, and the device is below Ref B4 (90.31% / 0.0923) in every segment. The part of the loss beyond the 4-bit experts is not separated (bfloat16 activations, fused kernels including the frozen softplus, other ops); no experiment has isolated it, and the model is not broken (perplexity 1.3% above Ref A's; layers at PCC 0.99+; the start-up replay passes at every start). Reported, not optimized (the owner's scope note); the thresholds are unchanged, a change needs an ADR and the owner's OK.
- **G7, GSM8K first 50** (`tt/tools/engine_gsm8k.py`, greedy, the demo's non-thinking template, up to 1,024 new tokens, 600 s for all 50): **49 of 50 correct**; 49 problems ended by themselves (median 337 new tokens), the one miss (`gsm8k-012`) was cut at the 1,024-token limit. The comparison with Ref A's own answers was not run: free-running generation with the float32 CPU reference was not attempted, so "engine >= Ref A - 2" is not evaluated and the number stands alone.
- **G8, repeated greedy runs** (`engine_smoke.py --phases start,bitexact,quit`): the `json` and the `chat` request three times each, with the other prompt in between so that every run prefills afresh (no `RESUME`): identical 96-token streams; `json` equals the CPU record.
- **G5 and G9** are met (start-up replay `gate_pass=True` at all 10 engine starts; the server path above). Open gates: none unevaluated except the Ref A comparison of G7; G6 is a measured miss.
- Docs and pins updated: `docs/TT_BLACKHOLE.md` (new), the README hardware row (*experimental*, the only change outside `tt/`, `docs/`, `.claude/`, `CLAUDE.md`, `PINS.md`), `docs/phases.md`, `docs/tt/gates.md`, `docs/tt/engine.md`, `docs/tt/bringup.md`, `PINS.md`, ADR-015. Fork-rule diff of `serve apps src include metal sycl` against the pinned upstream: 0 lines. 384 device-free tests pass.
- Tag `m1` is made locally; only `main` and `m1` go to the private `track` remote.

## 2026-11-19: owner requirements: the targets after the Galaxy (entry added on 2026-12-01; the plan text was committed on 2026-11-19)
- The Galaxy working tree was deleted on 2026-11-12 and restored from `track` (M1, tag `m1`); nothing was uncommitted.
- Targets (`docs/phases.md`, "Owner requirements 2026-11-19"): **T1** one p150a (Qwen3.8-Flash-Next, single chip with tiered experts, the M5 speed table on that machine); **T2** QuietBox 2 (Qwen3.8-Flash-Next on the M1 route, and DeepSeek V4.1-Flash with a host tier). Order: host bring-up, T2 Qwen, T1 Qwen, packs as needed, T2 DeepSeek.

## 2026-12-01: T2 bring-up starts on the QuietBox 2; the Galaxy tooling is replaced (ADR-017)
- **Owner, 2026-12-01:** this host is T2. The Galaxy was only a fast development machine; the real targets are QuietBox 2 (Qwen and DeepSeek) and one p150 (Qwen). On QB2 all four chips are ours: no chip tool, no sandbox; the agent may run `tt-smi -r` after a hang (then an incident note); the host is ours, cores 1-7 (+ siblings 9-15) for our jobs, core 0 for the OS and the server. Bring-up plan approved (stages A-E below).
- **Host facts, read-only** (sysfs, `/proc`; no chip opened; `PINS.md` "Host stack, T2"): 4 Blackhole chips on 2 p300c cards, nodes 0-3, each on **PCIe Gen4 x4** (device maximum x8, the root port is x4); KMD 2.11.0, firmware 19.15.0.0; IOMMU `DMA-FQ` (translating, unlike the Galaxy's identity domain); Ryzen 7 9700X 8C/16T, 249 GB RAM, memlock 31 GiB; Ubuntu 24.04 with `apparmor_restrict_unprivileged_userns=1`; an AMD integrated GPU. No other process held a `/dev/tenstorrent` node.
- **The pinned demo already has a QuietBox 2 profile:** `tt-quietbox-2` (2x p300c, one ring, opened as a 1x4 LINE with `tools/qb2_p300_1x4_line_mesh_graph_descriptor.textproto`, 2 channels per link) in `tools/hardware_profiles.py` at `v0.83.0-dev20261107`, marked `tested=False` there and on tt-metal main (`b093e768`, 2026-12-01; the file has had one commit). Our bring-up is its first real test.
- **Before the port, the device-free suite on this host:** 374 passed, 16 failed, 19 skipped (system python 3.12). Causes: the CPU pool 16-31 does not exist here (`sched_setaffinity` EINVAL), the namespace sandbox is refused (`/proc/self/setgroups`: permission denied), and four tests imported the demo without the checkout present.
- **Stage A, the port (device-free):**
  - Removed (kept at tag `m1`): `tt/tools/chip`, `chiplib.py`, `tt/config/{chips,host}.yaml`, `engine_profiles.py`, the Stage B probe and strace tools, `line-1x4-2links.textproto`, and their tests. `tt/bench/runs.jsonl` stays as the Galaxy record.
  - New: `tt/tools/paths.py` (repo, `strata-deps/tt-metal` and `strata-data` are siblings; `STRATA_TT_METAL`, `STRATA_DATA`; `TT_METAL_HOME` deliberately not read, a shell here carries the owner's other tree), `tt/engine/host_profiles.py` (profile from sysfs card type and count; default CPUs = all but core 0 and its siblings) and its tests.
  - Engine: no re-exec through `chip exec`; it re-execs itself under the demo's interpreter when needed (same pid), pins its CPUs, sets `TT_VISIBLE_DEVICES` and the profile's own mesh descriptor before ttnn is imported, and uses the demo's public profile. Run-configs carry `STRATA_ENGINE_NICE=0` (the server would start any engine at nice +5 on a host with built-in Radeon graphics, `serve/server.py:4186-4201`).
  - UMD already serializes two processes on one chip: `CHIP_IN_USE` (KMD resource lock 20 plus a robust mutex) is held from `start_device` to `close_device` (`umd/tt-umd-workload/src/chip/local_chip.cpp:99,138-143,158`). So no busy check was added to the engine; the bring-up scripts refuse to start while a `/dev/tenstorrent` node is held (read from `/proc`).
  - Fixes from the 2026-12-01 review: the engine answers `VRAM` with `ERR` (the server used to hold its queue for 120 s and then answer 503) and `SAVE`/`RESTORE` with `SERR invalid 0 ...` (a bare `ERR` there makes the server end the engine, `serve/server.py:3078-3097`); an exception in `plan()` now ends the request with one `ERR fatal GPU error` instead of no terminator; a second signal during the start-up cleanup no longer interrupts it.
  - Hooks: the Galaxy rules are gone (`TT_VISIBLE_DEVICES`, tt-smi and device tests only through the launcher); `tt-smi -r` is allowed; `setpci`, `kexec`, writes to `/sys/bus/pci` and `/proc/sysrq-trigger`, and `xargs`/`watch` wrapping are now checked. The PostToolUse hook runs `-m "not device and not slow"`; six timing tests and the four tests that start the demo's interpreter are marked `slow` (the hook took 13.5 s on this host).
  - Docs: ADR-017 (supersedes ADR-012, ADR-014 and the lease part of ADR-015), `CLAUDE.md`, `PINS.md` (T2 host stack), `docs/phases.md`, agent memory.
- **Stage B, started (device-free):**
  - tt-metal `v0.83.0-dev20261107` cloned to `strata-deps/tt-metal`: HEAD `0652853dd15c`, UMD `5da9fe5a`, tracy `a8a54219`, cluster descriptors `187a384d`, SFPI 7.95.0, as pinned. Build running (`./build_metal.sh --release`, 12 jobs on cores 1-7 and 9-15, nice 10; log `strata-data/logs/tt-metal-build.log`).
  - Checkpoint `f5d08274bafd` downloading with the demo's own downloader (ModelScope, SHA-256 per file) to `strata-data/checkpoint/f5d08274bafd`: about 20 MB/s, so about 5 hours (`strata-data/logs/checkpoint-download.log`). A single HF stream measured 6.5 MB/s at the same time, so the source was not switched.
  - Tokenizer directory without the 37.6 GB pack: the first 64 MiB of the ISTA Q2_0 shard 1 (HTTP range) hold the whole GGUF metadata; `make_tokenizer_dir.py --verify` wrote `strata-data/tokenizer-ista-q2_0`; `vocab.json`, `merges.txt` and `token_type.json` equal Strata's pins and the chat template equals `serve/chat_template.jinja`.
  - tt-metal build finished: `build exit: 0`, 881 s; `create_venv.sh` (Python 3.10, torch 2.11.0+cpu), then `transformers==5.16.1` with `uv pip` (the venv has no pip). `import ttnn` works from the checkout with `TT_VISIBLE_DEVICES=` empty.
- **Exit A:** the device-free suite passes on this host: `.venv-tt` (Python 3.12, Strata's `requirements.txt`, pytest, gguf; `.venv-tt/` and `.omc/` are excluded in `.git/info/exclude`, not in the upstream `.gitignore`) 291 passed, 29 skipped; the shell's `python3` (with torch) 316 passed, 4 skipped; 0 failed in both. `test_host_profiles` checks our profile table against the pinned demo's (`tt-quietbox-2`: `0,1,2,3`, the QB2 descriptor exists), and the demo's own argument parser accepts our `--hardware-profile tt-quietbox-2` commands. Fork-rule diff of `serve apps src include metal sycl` against the upstream pin: 0 lines.
- **B4 (part 1), the demo's device-free tests without the checkpoint** (demo interpreter, `TT_VISIBLE_DEVICES=` empty, cores 1-7 and 9-15): **1,381 passed, 114 skipped, 0 failed in 7 min 54 s**, the same counts as on the Galaxy (all 114 skips need the checkpoint); no process held a `/dev/tenstorrent` node afterwards. Log: `strata-data/logs/demo-device-free-tests-0652853d-nockpt.log`. The run with the checkpoint follows the download.
- **Review of the Stage A change** (an independent read-only review, then fixes):
  - **High, fixed:** the engine decided whether to switch to the demo's interpreter by comparing resolved binaries. On this host the shell's venv and the demo's `python_env` are built on the same uv CPython, so they compared equal and the engine would have started without ttnn. It now compares the environment prefix (`sys.prefix` against the `--python` environment) and switches at most once (`STRATA_TT_REEXEC`; a second mismatch is a clean refusal, not a loop).
  - Fixed: the engine and the bring-up tools force `TT_METAL_HOME` and `TT_METAL_RUNTIME_ROOT` (read first by the runtime, `rtoptions.cpp:357`) to the pinned tree; a signal during start-up also sets the quit flag, so a backend that swallows the interrupt cannot lead to READY; `Deadline` uses a re-entrant lock (a second signal inside `start()` could block the main thread); an empty `ValueError` from `plan()` no longer gives a bare `ERR `; `make_run_config.py` creates the run-config's `cwd` and log directory; the guard finds the real command in `watch`/`xargs` (options with values) and `find -exec`, catches `dd of=` and PCI driver `unbind` writes, and no longer reads quoted text as a redirection.
  - The three fake-engine smoke tests that were skipped here (they needed Ref A's records from the Galaxy) now run with a small records fixture (`engine_smoke.py --records`).
  - Result: `.venv-tt` 310 passed, 26 skipped; the shell's `python3` 335 passed, 1 skipped; 0 failed. PostToolUse hook 13.5 s.

## 2026-12-01: T2 C1: the QuietBox 2 opens as the demo's 1x4 mesh (first test of the `tt-quietbox-2` profile)
- `tt/tools/d2_open_close.py` (default profile from sysfs = `tt-quietbox-2`, the demo's own QB2 descriptor, no lease; nothing held a `/dev/tenstorrent` node before or after): **mesh `[1, 4]` open in 8.9 s, closed in 0.02 s, no cleanup errors**, exit 0. `FABRIC_1D` on 4 devices, `Linear` collectives, route `0-1-2-3` derived by the demo from the ring. The profile is marked untested upstream; this is its first run that we know of.
- UMD's cluster descriptor: the ring 0-1, 1-2, 2-3, 3-0 with **2 ethernet links per pair** (what the descriptor's `channels count: 2` assumes); DRAM harvesting mask 0 on all four chips; firmware bundle 19.15.0 accepted (UMD only logs a bundle newer than its latest tested). Two informational warnings: an unknown motherboard model (bus id used as the tray id) and no physical-grouping hints.
- Evidence: `docs/tt/evidence/t2-c1-2026-12-01.json`; raw output in `strata-data/probes/t2-c1-open-close.*`.

## 2026-12-01: T2 C2: the demo's kernel device tests pass on the QuietBox 2, except the known `test_gdn_rows_device`
- `tt/tools/run_demo_tests.sh` with the eight kernel-level device test files that need no checkpoint (gated residual, router tail, GDN step, QSA block, GDN public path, sampling tails, the frozen SFPU rounding words, GDN rows): **47 passed, 2 failed in 204 s**. The 47 are the same tests that passed on the Galaxy line.
- The two failures are `test_gdn_rows_device` at rows 32 and 128, with the same message as on the Galaxy (`g, rows=32, seed=711`; the gate differs in the 4th decimal): the demo's frozen softplus copy against this tag's improved stock softplus (2026-11-12 entry). Not the hardware; the test is not edited.
- Evidence: `docs/tt/evidence/t2-c2-2026-12-01.json`; raw in `strata-data/probes/t2-c2-kernels.*`. Next: C3 (layers against the torch oracle), C4 (BF4 cache) and C5 (acceptance replay) need the checkpoint, which is still downloading.

## 2026-12-02: T2 C3 and C4: real layers match the torch oracle on the QuietBox 2 with the Galaxy's exact PCC values; the BF4 cache is built in 5.7 min
- **Checkpoint** `f5d08274bafd` downloaded with the demo's own downloader: 145/145 files SHA-256 verified, 360.02 GB in 13,518 s (26.6 MB/s from ModelScope; log `strata-data/logs/checkpoint-download.log`).
- **B4 (part 2), the demo's device-free tests with the checkpoint** (same files as part 1, `QWEN38_CHECKPOINT` set, `TT_VISIBLE_DEVICES=` empty): **1,476 passed, 19 skipped, 0 failed in 8 min 56 s** (`strata-data/logs/demo-device-free-tests-0652853d-ckpt.log`). The same file set as part 1 (1,381 + 114 = 1,476 + 19 = 1,495 tests); the Galaxy's 1,489 of 2026-11-11 counted a wider set of files. **G1 again:** the seven files that compare the demo's CPU components with the official `qwen4_exp` of Transformers 5.16.1 on the real weights (`QWEN38_TRANSFORMERS_SRC` = the demo interpreter's site-packages): **67 passed, 0 skipped** in 17 s, as on the Galaxy (`strata-data/logs/demo-tests-transformers-t2.log`).
- **C3 (part 1), layers without the routed experts** (`DEMO_PYTEST_ARGS=-s tt/tools/run_demo_tests.sh t2-c3-gdn-qsa 1800 test_gdn_tp.py test_qsa_tp.py`): **4 passed in 28 s**. `test_gdn_tp` layers 0 and 46: PCC 0.999973-0.999988; `test_qsa_tp` layers 3 and 47: 0.999894-0.999990 (floor 0.99 for both). The GDN values equal the Galaxy line's to six decimals.
- **C4, the BF4 expert cache** (the demo's own builder, `tt/tools/run_demo_mode.sh ... prepare`, first one layer, then the other 48): all 49 layers (48 backbone + MTP), **6.5-8.4 s per layer (mean 7.0), 337 s of builder time**, 65 GiB; the admission check (expert 511 of layer 0 read back and compared, 2,764,800 bytes) passed. The Galaxy needed 12.9-14.0 s per layer. **The cache key is the Galaxy's (`8e711cb2...`)**: it hashes the mesh shape, the device ids as the process sees them (`device.get_device_ids()`, `ttnn/contracts.py:197-200`), the DRAM bank ring order, the routed shape and the encoding (`BF4CacheIdentity`, `ttnn/bf4.py:614-722`), not the tray position. The 2026-11-12 entry's "it binds the line, so a different line needs a rebuild" was wrong in that sense: a different line of the same shape gives the same key.
- **C3 (part 2), layers and MoE with the routed experts from the BF4 cache** (`test_layer_tp.py test_moe_tp.py`): **7 passed in 56 s**. `test_layer_tp` layer 0 (GDN + MoE) 0.998777 / 0.994014 / 0.989675 (injection 0.996368 / 0.984886 / 0.974952), layer 3 (QSA + MoE) 0.999442-0.999638; `test_moe_tp` 0.986030-0.989072, slabs 512 and 2048: 0.986399, 0.986678 (floors 0.98, injection 0.95). **All 11 values and the selected experts equal the Galaxy line's to six decimals.** A different host, PCIe width and fabric (ring opened as a line, 2 links per pair) give the same numbers.
- Evidence: `docs/tt/evidence/t2-c3-2026-12-02.json`, `docs/tt/evidence/t2-c4-2026-12-02.json`; raw in `strata-data/probes/t2-c3-*`, `t2-c4-*`.
- Fix on the way: `make_run_config.py` wrote the tokenizer path as given (relative). The server opens it relative to its own cwd (`serve/server.py:10182-10188`), so the generator now writes absolute paths for the tokenizer, checkpoint, cache root and log (test added). `strata-data/ref/records.jsonl` (the 13 CPU greedy records as items for the smoke tool) made with `check_ref_a.py record-items --record all`.

## 2026-12-02: T2 C5, first attempt: the demo's start-up livelocked in the driver's PIN_PAGES ioctl; chips reset; pinned uploads are now off
- `tt/tools/run_demo_mode.sh t2-c5-acceptance 3600 acceptance`: mesh open, BF4 inventory and admission passed, then the start stopped right after the demo wrote its model-I/O cache file for the embedding. For 40 min the main thread looped in the kernel: `ioctl_pin_pages` → `pin_user_pages_fast` (long-term) → `handle_mm_fault` → `__split_huge_pmd`, 2.1 M minor faults/s, RSS constant, no signal but SIGKILL could end it. Killed (SIGKILL), `tt-smi -r` on the four chips, mesh open/close healthy after it (5.4 s).
- Cause, from the pinned source: with a translating IOMMU (`DMA-FQ` here, identity on the Galaxy) tt-metal pins the host buffer of every upload over 32 MB (read-only pin). The demo's embedding upload borrows the safetensors checkpoint's private file mapping, and a long-term pin of that copy-on-write mapping never completes on this kernel (6.17). Details and citations: `docs/incidents/2026-12-02.md`.
- Fix (no tt-metal change): `TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0` in `tt/serve/demo_env.py` for every device run, forced by the engine; every pin attempt then returns null before the ioctl and the upload takes the copy path, as on the Galaxy. Two tests added.

## 2026-12-02: T2 C5 passes: the demo's acceptance replay on the QuietBox 2 (`json` 96/96), with the Galaxy's exact divergence points
- `tt/tools/run_demo_mode.sh t2-c5-acceptance-2 3600 acceptance` with pinned uploads off: **`gate_pass: True`, `json` 96/96**, `code` 96/96. The other ten records leave the CPU record's greedy stream at the same index as on the Galaxy line, every one of them (chat 26, fact 15, list 46, math 63, multilingual 39, prose 13, refactor 24, sky 19, story 6, summary 34). Route `0-1-2-3` derived from the ring (`route_ring_walk_agrees: true`), mesh closed, no cleanup errors.
- Start-up, the first full start on this host: 283 s to the replay (mesh open 3.9 s, BF4 inventory 28 s, target build 15 s with the component and model-I/O caches written, warm passes and hooks 249 s), 312 s in all. The Galaxy's first full start was 527 s. Replay timing (reference only): decode 39.4-40.4 tok/s, prefill of 37-434 tokens 0.18-0.64 s.
- Evidence: `docs/tt/evidence/t2-c5-2026-12-02.json`. **Stage C is done.** Next: Stage D (our engine through the protocol, then Strata's unmodified server).

## 2026-12-02: T2 D: the M1 acceptance passes on the QuietBox 2: Strata's unmodified server answers in front of our engine; gates as on the Galaxy
- **Fix first: the engine's CPUs.** The first `engine_smoke.py` start (driver on core 0, as Strata's server will run) put the engine on core 0 alone: `default_cpus()` started from the inherited affinity, removed core 0 and fell back to it. Stopped with SIGTERM during start-up (closed in 2 s). Now `host_profiles.host_cpus()` starts from the online CPUs within the cgroup's cpuset, so the engine widens itself to 1-7, 9-15 whatever its parent's affinity; two tests (one runs a child pinned to core 0).
- **D1, the engine through the line protocol** (`taskset -c 0 python3 tt/tools/engine_smoke.py --config strata-data/run-configs/t2-qwen-demo.json --long-tokens 32000`): every phase passes. `READY 32704 stop` in 82.9 s with warm caches (Galaxy 101-108 s), start-up replay `pass`; greedy `json` and `code` equal the CPU records; the repeat is identical with `RESUME 84`; G8 (json and chat three times each from fresh prefills) identical; same seed identical, other seed differs; STOP `cancel` in 0.05 s and the next request works; one `ERR` each for a bad token and an over-long request; 32,000-token prompt 42.4 s to the first token (757 tok/s; Galaxy 42.4 s, 756), 252 `PP` lines at most 0.2 s apart, STOP inside the prefill `cancel` in 0.18 s; QUIT exit 0, chips free at once. `--phases start,sigterm`: SIGTERM during generation, `DONE ... cancel`, exit 0 in 1.21 s.
- **D2, Strata's unmodified server** (`taskset -c 0 .venv-tt/bin/python tt/tools/server_e2e.py --phases serve,kill,idle`): `Paris` greedy, again identically, streamed (first content 37 ms) and with the server's own sampling defaults; `/v1/models`; SIGTERM to the server: exit 0, engine gone, chips free. **`kill -9` of the server: the engine closed its mesh and exited in 1.2 s, the deadline did not fire, chips free.** `--idle-unload`: engine gone after 26 s, the next request reloaded it (81.9 s) and was answered. Evidence: `docs/tt/evidence/t2-d1-d2-2026-12-02.json`.
- **D3, gates** (`docs/tt/evidence/t2-gates-2026-12-02.json`): **G5** pass at all 10 starts with logs (the demo's C5 run and 9 engine starts). **G7** GSM8K-50 (public test split, sha256 `3730d312...`): **49 of 50** in 574 s, the miss `gsm8k-012` cut at the 1,024-token limit, median 336.5 new tokens: the Galaxy's result. **G6** (`--score` 247 s; Ref A recomputed on this host, 357 s on cores 1-7, 9-15): **top-1 87.37%, mean KL 0.14203, PPL 4.084 vs 4.030**; every segment's device numbers equal the Galaxy's. Ref A itself moved in one segment (english PPL 4.229 vs 4.225, so KL 0.0666 vs 0.0664): the float32 CPU forward on another CPU. **G8** and **G9** pass (D1, D2).
- **D4, reference speed** (`tt/tools/engine_speed.py`, new: the engine's DONE timings, the formula of the server's `timings`; greedy, 256 tokens; chat prompts that ask for a review of a slice of this repository's C++ sources, two per length): prompt **701-704 / 792-801 / 784-804 tok/s**, output **38.1 / 36.3 / 36.3 tok/s**, first token 1.4 / 5.0 / 40-41 s at 1K / 4K / 32K. Every run wrote 256 tokens with no prefix reuse. A first attempt with a prose record cut at arbitrary tokens gave the same prompt speeds, but four of six answers ended after 1-8 tokens; it was replaced. Label: QuietBox 2, Gen4 x4 per chip, BF4 experts, MTP off, engine 0.1.59. Strata's table (RTX 5070, Q2_0, MTP on) is 536 / 1,299 / 2,171 and 87.3 / 93.0 / 81.8 tok/s; for scale only. Evidence: `docs/tt/evidence/t2-d4-speed-2026-12-02.json`.
- **D5, docs:** `docs/TT_BLACKHOLE.md` is now the QuietBox 2 page (the Galaxy run is its history section); the README row reads "Tenstorrent Blackhole · QuietBox 2 (4 chips) · experimental" (the only line changed outside `tt/`, `docs/`, `.claude/`, `CLAUDE.md`, `PINS.md`); `CLAUDE.md` gains the rule that pinned uploads stay off; `docs/phases.md` status.
- **Stage D is done; the M1 acceptance list holds on T2.** Open: Stage E (host tier measurements for T1 and DeepSeek). Tag proposal: `t2-m1` on the commit that closes this entry (not made; the owner decides).

## 2026-12-02: T2 E: host tier facts: pins of any size up to 1 GiB work here; each chip reads host memory at 7.2 GB/s; driver pins are not limited by memlock
- **E1, pins** (`tt/bench/pin_probe.c` on chip 0, anonymous memory written before the pin, each run under `timeout -s KILL`): a 4 MiB read-only pin and a 4 MiB pin on 4 KiB pages both work (both refused on the Galaxy's identity domain); the ladder 2, 4, 16, 64, 256, 1024 MiB works, 0.008-0.46 ms per pin; the IOMMU addresses are below 4 GiB. Larger pins were not tried (the approved range ends at 1 GiB).
- **E2, host-read bandwidth** (`tt/bench/host_read_bench.cpp`, 128 MiB pool of 2 MiB pins, 16 KiB reads, 4 GiB per point; one board visible, because a single visible p300 chip makes UMD ask for a custom mesh descriptor): **7.2 GB/s per chip from 2 cores up, the same on chips 0, 1, 2 and 3** (one at a time), about 91% of Gen4 x4; one core 5.3-6.9 GB/s; every sample check matched. Four chips at once was not measured (the bench opens one device; one device process at a time).
- **E3, memlock:** `ulimit -l` is 31.2 GiB, but KMD 2.11.0 does no `locked_vm`/`pinned_vm` accounting, so the driver's pins are not limited by it; host RAM (249 GB) is. DeepSeek's Coder pack in bfp4_b (about 151 GiB) plus its Engram (110.6 GB) would exceed the host's RAM if both were on the host (recon numbers, not measured).
- Notes and the table: `docs/tt/host-t2.md`; evidence `docs/tt/evidence/t2-e-2026-12-02.json`. **The T2 bring-up plan (stages A-E) is done**, except the four-chips-at-once host read, which needs a bench that drives four devices from one process.

## 2026-12-02: owner decisions after the T2 bring-up
- The nine T2 commits (`d902a6e8`..`54d88b15`) are pushed to `main` of the private tt-strata. The diff was checked first: no secrets,
  e-mail addresses, host identifiers or large files; `serve/ apps/ src/ include/ metal/ sycl/` unchanged.
- No tag `t2-m1`, and no new tags from now on: small commits go to `main` as work lands (`CLAUDE.md`, replaces ADR-011's push on
  request for the private repo). The public fork and anything outside the private repo still need the owner's word.

## 2026-12-02: P1 planned and approved (Qwen on T2 from Strata's packs, faster than one RTX 5090)
- Owner decisions: weights = Strata's packs (Q2_0 first, then IQ3_S); bar = Strata on one RTX 5090 with the same pack, target 1.5x; MTP
  allowed with its agreement reported (ADR-018, new); demo patches allowed as patch files; pinned memory: fastest safe option, measured.
- Research behind the plan (read-only, file:line in `docs/phases.md` P1 and the plan): the MoE kernel takes bfloat4_b experts only, so a pack
  does not change device speed; decode already runs two traces (HEAD, TAIL) with device sampling and one host sync per token; about 8-9
  collectives per layer on a 1D line; our engine runs with MTP off, no prefill slab and a sync after every 32-row chunk; pins could save at
  most about 4 s of the 81.5 s start (BF4 inventory hash 28.3 s and replay 29.2 s are the large parts) and nothing per token.
- Started: the Q2_0 pack download (`tt/tools/fetch_pack.sh`, 66.4 GB, SHA-256 pinned; log `strata-data/logs/fetch-q2_0-2026-12-02.log`).

## 2026-12-02: P1 stages 0 and 1 measured; the Q2_0 pack map checked against the checkpoint
- **Stage 1, engine-only levers** (`docs/tt/evidence/p1-s1-speed-2026-12-02.json`; every run started below 50 C under `tt/tools/thermal_log.py`,
  chips at most 68 C, AICLK at least 1,281 MHz, no thermal trip; start-up replay passed at every start):
  - prefill slab 2048: prompt 711 / 1,011 / 1,359 tok/s at 1K / 4K / 32K (base 711 / 798 / 794), output unchanged, greedy streams identical.
    Now the run-config default (`make_run_config.py --prefill-slab`, 0 = off).
  - MTP 4: output 56.5 / 63.4 / 58.3 tok/s (base 38.1 / 36.3 / 36.3), 39-52% of drafts accepted; greedy streams diverge from MTP-off at
    tokens 66-187 in 5 of 6 prompts (ADR-018: reported). MTP + slab combine. MTP stays opt-in until G7 and the server path are rechecked with it.
  - the demo's own event cadence: no change.
- **Stage 0.2, where a decode token goes** (`docs/tt/evidence/p1-s0-profile-2026-12-02.json`, `docs/tt/profile.md`): the host waits 26.09 of
  26.24 ms; its own part is 0.11 ms. The device runs 1,143 kernels per token back to back (24.1 ms kernel time, 0.7 ms gaps; median op 14 us):
  the demo's fused GenericOps 11.9 ms, Matmul 4.8, MoE 3.0, collectives 3.4. Removing every collective would leave about 21 ms; the RTX 5090 bar
  is about 5.2 ms per token. Conclusion: the gap is the number and size of kernels, which the resident-engine design removes.
- **Stage 2, the Q2_0 pack map** (`docs/tt/evidence/p1-pack-map-q2_0-2026-12-02.json`): shard 1 downloaded and SHA-checked; the first check found
  zero-centred norms stored + 1 and the Gated DeltaNet value heads in another order; after the fix every float tensor matches exactly and
  every quantized one by its bit depth (`docs/tt/weights.md`).
- **Stage 2.4, first device run from the Q2_0 pack** (`docs/tt/evidence/p1-s2-pack-q2_0-2026-12-02.json`): `--pack` serves all backbone weights and the
  n-gram rows from the pack (n-gram rows checked too: cosine 0.997, IQ4_NL). First start 629 s with the pack's own caches. Answers are coherent and
  close to the checkpoint's; speed equals the checkpoint's (bfp4_b experts on the device either way). The start-up replay diverges from the
  original model's records at tokens 0-38, as expected: G5 for the pack needs Ref A' records.

## 2026-12-02: P1 stage 3 approved: resident decode; R0 done (the owner's engine runs on our pin at its speed)
- Plan (approved): decode as one persistent program per chip per step (the owner's resident design), prefill stays the demo's; one copy of
  the experts (the resident MoE reads the demo's bfp4 layout); R0 platform, R1 GDN, R2 hyper-connections, R3 MoE, R4 QSA, R5 48 layers,
  R6 engine with the state hand-off, R7 MTP; stop near the RTX 5090.
- R0 (`docs/tt/evidence/p1-r0-resident-platform-2026-12-02.json`): `tt/resident/qwen36_resident` vendored from tt-metal `cd580b3db93` with three
  API changes for v0.83 (`tt/resident/README.md`). Random 4-layer bring-up: PCC 0.9985 (batch 1) / 0.9971 (batch 8) against the fp32 torch
  step. The 64-layer 27B step runs traced in **10.67 ms** on T2 (the owner's 11.55 ms TPOT), contiguous and paged KV bit-identical.
- R1 (`docs/tt/evidence/p1-r1-gdn-2026-12-02.json`): Flash-Next's GDN layers run in the resident engine from the Q2_0 pack. The engine's
  reference matches the demo's own GDN oracle (PCC 0.9998-0.9999 over 6 steps); the device matches the reference over 3 real GDN layers with their
  shared experts (PCC >= 0.99993, padded hidden exactly 0). A 48-layer skeleton at Flash-Next's widths (no routed experts, hyper-connections or
  QSA yet) steps in 3.57 ms.

## 2026-12-02 (evening): owner decisions; Q2_0 pack gates G6 and G7; R2 and R3 design studies
- **Owner decisions:** P1's stop line is about 90% of the RTX 5090 for prompt AND output at 1K/4K/32K (output >= 170 tok/s with MTP; prompt
  >= 1,578 / 4,825 / 5,692 tok/s; `docs/tt/speed-bar.md` "Stop line"); decode and prefill order is ours. MTP 4 becomes the default after G7
  and the server end to end pass. The pinned-upload livelock is not reported upstream.
- **G6 for the pack** (`docs/tt/evidence/p1-pack-gates-q2_0-2026-12-02.json`): device against Ref A' (same pack, CPU float32): top-1 90.13%,
  mean KL 0.084, PPL 4.762 vs 4.467. Closer to its reference than the original checkpoint was to Ref A (87.37% / 0.142); the rest is the
  device's bfloat4_b requantization of the experts (widest in the agent segment). The pack itself against the original: 80.18% / 0.320.
- **G7 for the pack:** 49/50 without MTP (the same miss as the original model), **50/50 with MTP 4 in 198 s instead of 416 s**; 31 of 50
  answers token-identical between the two (ADR-018). G7 passes.
- **Tools:** `decode_profile.py` reports the prefill too (the demo's per-request record, progress times, prefill traces per replay);
  `pack_records.py` makes a pack's own start-up replay records (device greedy streams checked token by token against Ref A'); the engine and
  run-config take `--replay-records FILE`.
- **R3 study** (`docs/tt/resident-r3-moe.md`): the resident MoE can read the demo's bfloat4_b experts in place (one contiguous run per
  expert per bank, addresses computed on the device from the routing record); estimate 1.5 ms per token for the MoE half. Measured: real
  routing loads the busiest chip with 4.19 of 10 experts per layer (uniform: 4.18); the streamer kernels have room (41.7 of 69 KB).
- **R2 study** (`docs/tt/resident-r2-hc.md`): hyper-connections cost 640M weights per token (about 0.4 ms per chip at bfp8) and, in the
  recommended layout, 3 hub rounds per half-layer instead of 1; the round latency decides between it and replicating `up`. Next on the device:
  the 48-layer skeleton's timelines (D0), the prefill split at 4K and 32K, the pack's replay records, and the server with MTP 4.

## 2026-12-02 (evening): where prefill time goes; packed-routing patches building
- **Prefill split** (`docs/tt/evidence/p1-prefill-profile-2026-12-02.json`): 32K = 15 slabs of 2,048 (about 1.3-1.4 s each) + 1,335 tokens
  in 128-row chunks (1.6 s), 23.05 s; 4K = 1 slab (1.44 s) + 15 chunks of 128 (2.4 s), 3.94 s. Per token: 0.70 ms in a slab, 1.25 ms in a
  128-row chunk; the stop line needs about 0.18 ms.
- **Device profile of a slab (4K):** 1,359 ms of kernel time per chip, 18,657 ops; **moe_compute is 605 ms (45%), 768 calls**: the pinned op
  takes at most 128 tokens per call, so each layer routes the slab in 16 calls, and each call streams nearly all of the chip's experts.
  Then SparseSDPA 81 ms, tilize 80, MoE reduce 64, matmul 63, collectives 134 in total.
- **Fix under way:** upstream's packed routing (`834e1a17acb`, port of PR #60469, on branch `atupe/qwen38-flash-next`) with its base
  (`f0404f1e30d`, #59945) cherry-pick onto the pin with one trivial conflict; they do not touch the BF4 cache's hashed sources. Kept as
  `tt/patches/p1-packed-routing/`, built in a separate worktree `strata-deps/tt-metal-p1` (the pinned build untouched); the engine selects it
  with `STRATA_TT_METAL` (demo_env now puts the tree's `ttnn` first on PYTHONPATH). The demo asks moe_compute at start whether one call
  takes the slab, so it needs no change.
- Also found: tt-metal branch `atupe/qwen38-flash-next` is the demo's 8-chip (1x8, TP=8) form for a Galaxy group; it does not run on 4 chips.
- **MTP 4 is the default** (owner's condition met): G7 50/50 with MTP (49/50 without), and Strata's unmodified server end to end with the pack
  and MTP 4 passes (`serve`: Paris, identical repeat, stream, server sampling, models, SIGTERM; `kill`: the engine exits 1.2 s after the
  server's `kill -9`, chips free). `make_run_config.py` now writes Strata's pack (when on disk), its own start-up records and `--mtp 4` by
  default (`--pack none`, `--mtp 0` turn them off). Serving config: `strata-data/run-configs/t2-qwen-pack-mtp4.json`.
- **Pack start-up records** (`strata-data/ref/pack-q2_0-greedy-records.jsonl`, evidence `p1-pack-gates-q2_0-2026-12-02.json` G5_records):
  the gate record `json` matches Ref A''s argmax 95/96 plus one near-tie; 1,113 of 1,213 tokens over the 13 records.
- **R2 D0** (`p1-r2-d0-rounds-2026-12-02.json`): one hub round is about 5-6.5 us; hyper-connections start with the replicated-`up` layout.

## 2026-12-02 (night): R3 MoE in the resident engine (slices 1-3); packed routing measured; serving defaults pass G5/G8
- **R3** (`docs/tt/evidence/p1-r3-moe-slices-2026-12-02.json`, code by a sub-agent, every device run by the lead): the routed experts are
  read in place from the demo's BF4 layout (one MoE core per DRAM bank, about 5.5 us per expert, the bank's rate), the shared expert is an
  unpadded bf8 TP/4 slice (bf4 would be 13% off), and the router runs on device (HiFi4 `matmul_tiles` with 1x32 in0, fp32 logits: 99.27%
  top-10 agreement with Ref A' on real inputs vs 87.9% with bf16 logits; hub merge, Q16 weights, record multicast). 48-layer skeleton:
  3.51 ms (R1) -> 4.97 ms (MoE + shared, fixed records) -> 6.04 ms (device router; routing waits about 22 us per layer, being cut).
  Record mismatches against the reference (12-16 of 16) are 10th/11th-place near-ties of the device's own input.
- **Precision finding** (probes 1-2): the engine's `custom_mm` keeps 5 significand bits of the weights (LoFi): bf8 projections are about
  1.3% off per matmul, most of the 2-3% gap to the exact reference, in R1 and in the owner's 27B engine too. `matmul_block` at HiFi2 takes
  that to 0.28% at about 23 ticks per tile against a DRAM budget of about 80: planned as an option after the router work.
- **R2 numerics** (`p1-r2-hc-numerics-2026-12-02.json`): the split hyper-connection read matches the demo on real residuals; HC weights
  must be bfp8.
- **Prefill with packed routing:** 32K 2,017 tok/s (was 1,391); a slab is 890 ms of device time, now spread over layout ops (about
  220 ms), collectives (112), sparse attention (81), MoE (164) and more. The stop line needs about 0.36 s per slab.
- **Serving defaults** (pack, its records, MTP 4) pass G5 (13/13 records identical) and G8 on the pinned build.
- Incident: one R3 timing run blocked after a TT_FATAL during trace capture; stopped, chips reset (`docs/incidents/2026-12-02.md`).

## 2026-12-03: 131K serving with the demo's prefill levers; the resident decode (R4-R6) serves and becomes the default
- **Prefill levers** (`tt/patches/p1-prefill-levers`, `docs/tt/evidence/p1-prefill-levers-2026-12-03.json`): slab sizes 2048/1024/512, GDN flat
  q/k, padded last slab, QSA slab score merge, MTP slab pass, traced hand-off; greedy streams unchanged against Ref A' (teacher-forced).
- **131K and 262K context** (owner: serve like the RTX 5090 runs; `p1-context-2026-12-03.json`): the larger allocation cost 15-24% (131K) and
  38-41% (262K) of prompt speed until QSA block buckets scored only the reachable blocks: demo with MTP 4 at 131K, prompt 1,733-1,780 /
  2,102-2,109 / 2,259-2,265 tok/s at 1K / 4K / 32K, output 50-60. Top-k tie order at 32K+ columns: ties only (`p1-r4-qsa-ties-2026-12-03.json`).
- **R4 QSA in the resident step** (`p1-r4-qsa-2026-12-03.json`): KV, raw-key ring and compressed rows in place in the demo's caches; scores,
  radix top-512 selection and sparse attention on device; 48 layers at 2K / 131K / 262K: 7.7 / 9.1 / 10.2 ms. The chip-split variant hung
  (`docs/incidents/2026-12-03.md`); cause found (the hub's token read was not 64 B-aligned), fix committed (aec2ae49), device probe pending.
- **R5 full decode** (`p1-r5-2026-12-03.json`): real Q2_0 weights, 48 layers + full LM head; teacher-forced argmax agreement with Ref A' on
  generated tokens equal to the demo's or better (95.7 / 96.5 / 94.9% vs 94.5 / 96.5 / 92.2%); TPOT 8.4 / 10.0 / 11.6 / 11.3 ms at 1K / 4K /
  32K / 131K.
- **R6 in the engine** (`p1-r6-bringup-2026-12-03.json`): `strata-tt-engine --decode resident` takes the demo's prefill state on device
  (hand-off images bit-equal) and decodes with the resident engine. Serving at 131K with the levers: prompt 1,731-1,734 / 2,160-2,167 /
  2,343-2,348 tok/s, output 117.7-118.0 / 107.3-107.5 / 94.0-95.8 tok/s at 1K / 4K / 32K (start below 50 C, max 65.5 C, AICLK 1300-1350 MHz).
  Its own start-up records (13/13 deterministic, Ref A' check pass) are required at start. Engine smoke incl. seeded sampling: ok.
  G7 (GSM8K-50): 50/50 in 153 s (demo: 49/50 in 416 s, MTP 4 50/50 in 198 s).
- **Serving default:** `tt/serve/make_run_config.py` now writes the resident decode where the patched tree, a pack and its resident records
  are there (`strata-data/run-configs/t2-qwen-pack-resident.json`); `--mtp 4` or `--decode demo` keep the demo decode with MTP 4
  (`t2-qwen-pack-mtp4.json`).
- **Against the stop line:** prompt 1K passes (1,731 vs 1,578); 4K and 32K are at 45% and 41%; output 94-118 vs 170. Next: resident MTP (R7),
  then the prefill redesign.

## 2026-12-03 (later): chip-split QSA in serving, a faster sampler, the 2-row verify (R7.1) runs on device
- **Chip-split QSA** (`p1-r4-qsa-2026-12-03.json` r43d_chip_split_after_fix, `p1-r6-bringup-2026-12-03.json` chip_split_in_serving): the hang
  was a 32 B-misaligned DRAM read on the hub (aec2ae49); after the fix the split passes without the probe (lists equal on all chips, ties
  across chips) and saves 0.74 / 1.41 ms per 48-layer step at 131K / 262K. It is on in the serving build since 1e48ff1f (+12.6 KB of L1
  arena; a KCB 45 start showed the room); split on/off give identical greedy tokens at 33K and 120K prompts, 120K decode 13.0 -> 12.1 ms.
- **Sampler** (R6.1b/c): each chip's candidate lists in one DRAM page: sampled decode 12.7 -> 8.65 ms/token (greedy 7.9).
- **Serving speed table at 8a6f10af** (s13): prompt 1,721-1,728 / 2,158-2,165 / 2,343-2,348 tok/s, output 116.7-118.1 / 106.8-107.1 /
  94.0-95.4 tok/s at 1K / 4K / 32K; replay 13/13. The 32K point (8,013 complete blocks) is just below the split's switch.
- **R7.1, the 2-row verify** (`p1-r6-bringup-2026-12-03.json` r71_verify2_bringup): the first device runs hung (incident 2026-12-03 (2):
  a prologue wait only the 1-row reader satisfies) and then gave wrong numbers; four fixes later (a92ba9a5, 4f77eb68, d406c599, 4d489833:
  the last one a format-only unpacker reconfig that kept the previous tile geometry) both rows run at the 1-row model's accuracy, with the
  MoE and with QSA in place (dense): row-0 argmax equal to the 1-row model 11/11 (QSA) and 9/11 (QSA + MoE, the 1-row model is 9/11 vs the
  reference too). Bit-exactness against the 1-row step would need a redesign of the 2-row post-op's summation order, so the target is
  ADR-018's (greedy agreement reported; MTP-on gets its own records and G7). Next: the sparse 2-row QSA, then the draft layer (R7.2).

## 2026-12-03 (night): the resident MTP decode (R7) serves by default; the prefill redesign plan approved
Evidence: `docs/tt/evidence/p1-r6-bringup-2026-12-03.json` (keys r7_hc_rewrite, r72_*, r7_engine_bringup, speed_table_s15_mtp,
r7_reduced_draft_vocab, r7_mixer_by_type, resident_mtp_serving_default).
- **R7.2, the MTP draft on the resident engine:** the 1-layer draft (its own QSA caches, the 512-expert MoE from the demo's BF4 MTP cache,
  the shared LM head) beside the 2-row verify; the draft's input fused on the device (hub-fed); acceptance on device 0.76-0.79 on the
  code-review stream (0.66-0.86 by text); the reject path exact (the fed draft equals a host reference draft at 255/255 positions).
  K = 1 step: 12.3 / 15.3 / 18.4 ms at 1K / 32K / 131K (main 2-row 11.0 / 14.0 / 16.7, draft 1.0 / 1.26 / 1.53).
  A draft head over the first 64K ids was measured and kept off (-0.34 ms per step, -3.5 points of acceptance).
- **Engine `--decode resident-mtp`** (KCB 40 at 131K): speed table s15 (code-review prompts, 256 generated): output 141 / 130 / 109 tok/s
  at 1K / 4K / 32K (no MTP, s14: 127 / 115 / 101); prompt 1,616-1,623 / 2,062 / 2,254-2,259 tok/s.
- **Its own gates (ADR-018):** start-up records made through the resident-mtp path (13, `--repeat 2` identical; Ref A' pass: 11 hard
  mismatches, 27 near-ties within 0.25 nat); G7 GSM8K first 50: **50/50**. `make_run_config` without `--decode` now writes the
  resident-mtp run-config (KCB 40, records required); with it the engine smoke passes (replay 13/13, bitexact, sampled, STOP 0.15 s,
  errors, quit) and so does Strata's unmodified server in front (serve; kill -9 of the server -> graceful engine end in 2.4 s).
- **Where the 2-row step's time goes** (r7_mixer_by_type): at 32K the per-row top-512 selection (~104 us per row per QSA layer; the scores
  are done at 12.7 us) adds ~1.8 ms per step; at 1K the extra row costs ~2.9 ms (hyper-connections 1.33, MoE union 0.59, MoE imbalance
  0.41, mixers 0.45). Next: the chip-split threshold and a selection probe (r7cs), a selection whose serial part does not grow with
  context, the 2-row hyper-connection pass, the 2-row chip-split.
- **Prefill redesign** (`docs/tt/prefill-redesign-plan.md`, approved by the owner): Option 2a, our own slab program of few large programs
  (bfp8 activations, a sequence-parallel residual in L1, a slab MoE that reads each expert once, prefill writing the decode's state);
  RP0 (measurements) started. Prompt is 43% / 40% of the stop line at 4K / 32K.
- **Lessons from a bare-metal QB2 engine** (`docs/tt/qb2-regen-lessons.md`): 15 principles with our measured costs and their DeepSeek
  relevance; no code or mechanism of that engine is adopted (owner).

## 2026-12-03 (late): the QSA selection off the serial path (+20% output at 32K); two decode deltas reverted on the gates; prefill RP0 done
Evidence: `docs/tt/evidence/p1-r6-bringup-2026-12-03.json` (r7cs_threshold_and_selection_probe, r7sel3_dense_selection,
speed_table_s17_r7sel3), `docs/tt/evidence/p1-prefill-rp0-2026-12-04.json`, `docs/incidents/2026-12-03.md` (incident 3).
- **QSA selection:** a probe found that ~83 of the ~104 us per row per QSA layer at 32K was the leader core's serial sum of the
  slots' round-2 histograms (the chip-split helps little and its threshold stays 8,192). The dense round 2 (slots send suffix counts,
  sum them by bin in parallel; the leader bisects) first hung the device in the serving smoke (incident 3: the workers' writers issued
  NOC reads in two-NOC mode; reverted, chips reset). The fixed version (55d61580, writes only) passed a sparse -> dense -> sparse
  repro, lists equal on all chips, and both serving gates bit-identical. Leader round 2: 83 -> 8 us; 32K step 9.40 -> 8.52 ms (1 row),
  14.25 -> 12.66 ms (2 rows).
- **Serving speed table s17** (resident-mtp, 131K, KCB 40): output 141.8 / 140.2, 132.7 / 139.7, 127.0 / 136.9 tok/s at 1K / 4K /
  32K (s15: 142.0 / 140.7, 126.0 / 133.1, 105.9 / 112.5), the same tokens as s15 on all six streams; prompt unchanged (1.62K /
  2.06K / 2.26K). Against the stop line (output 170): 83% / 80% / 78%.
- **Lever (1), the HC write split** (bit-identical on R6): reverted (7aa8880f) because the fed main's streamer program overflowed KCB
  40 by 144 B on the device; the fake-mesh size check had left out runtime args, semaphores and CB config. It returns with a size
  check calibrated on that failure.
- **Prefill RP0:** the gate passes (SP <-> TP switches 29.6 ms per slab in bfp8, projections 177 TFLOPS); one 2048-row slab at
  context 0 is 833 ms, of which the MoE is 368 ms (44%), layout ops 187 ms, collectives 142 ms, matmuls 57 ms. RP1 (the slab MoE,
  version 0) is written and queued for the device; the ring fabric measurement is approved (owner) and being written.

## 2026-12-04: the slab MoE prefill serves by default (+23-33% prompt); the 1D ring patched in tt-metal; QSA attention tapped
Evidence: `docs/tt/evidence/p1-prefill-rp1-2026-12-04.json` (dropin_serving), `docs/tt/evidence/p1-fabric-ring-2026-12-04.json`,
`docs/tt/evidence/p1-r6-bringup-2026-12-03.json` (lever1_hc_write_split, d7_s_rows_by_pack_thread, d9_w_pass_timeline,
mtp_chained_acceptance), `docs/tt/evidence/p1-prefill-rp3-2026-12-04.json`, `docs/incidents/2026-12-04.md` (incidents 1 and 2).
- **Serving default** (make_run_config, c0d9a468): resident-mtp (KCB 40) with the RP1 slab MoE as the demo's prefill MoE
  (`--prefill-moe slab`, `run-configs/t2-qwen-pack-resident-mtp-slabmoe.json`, its own records required). Prompt 1,616 / 2,065 /
  2,255 -> 1,998 / 2,690 / 3,009 tok/s at 1K / 4K / 32K (+23% / +30% / +33%); output per step unchanged; records `--repeat 2`
  identical, Ref A' 10 hard mismatches (11 before), G7 50/50. Against the stop line: prompt 1K passes, 4K 56%, 32K 53%; output
  ~150 / 145 / 140 tok/s (88% / 85% / 82% of 170).
- **Decode:** lever (1) returns within KCB 40 by a calibrated program-size check (2-row step -0.75 ms); D7 (the 2-row post-op's S
  rows by the pack thread, bit-exact) -0.10 / -0.06 ms a 2-row step at 1K / 32K; D9 measured the 2-row W pass at 3.05 us a
  half-layer, so D11 (fold it, -0.1 to -0.2 ms expected, new records and G7) is being prepared. MTP with two drafts (K = 2) is
  shelved: chained acceptance 0.78-0.79, but an extra verify row costs ~2.8 ms. Balanced experts are estimated at -0.43 / -0.84
  ms a 1- / 2-row step before the slices' own cost (input to the owner's later expert-layout review).
- **Fabric ring** (owner approved the tt-metal C++ patch): FABRIC_1D_RING now wires the 3-0 link on T2 (tt/patches/p1-fabric-ring,
  libtt_metal.so rebuilt); prefill-sized collectives 0.525x, decode hub -0.05 to -0.10 ms a step, same tokens. Serving keeps
  FABRIC_1D until the owner decides on the ring in serving.
- **Incidents** (both reset with `tt-smi -r`, reverted, fixed): the slab MoE's phase C hung on a plain wait on the other NOC (rule:
  every two-NOC wait goes per transaction id, now checked by `noc_rules.py`); the sticky-overflow dispatch hung at cap 128 (C units
  uncapped; fixed with a builder layout under ASan tests).
- **RP3a (QSA attention):** the tap (four layers) shows the index contract holds and the demo's own error against the float64
  oracle is rel 0.027-0.091. Near 30K a 32-row tile's union is 2.2-2.9K blocks (3-4x the plan's assumption), so a union tile is
  compute-bound there. Our kernel's first device run (synthetic) is correct (PCC >= 0.9996, bit-equal repeats) but no faster than
  the demo far out (10.8 against ~10.6 ms a layer; 3.2 against 6.7 near the start), and HiFi2 does not help: the per-chunk
  bottleneck is being found before the per-layer runs.

## 2026-12-05: the ring fabric serves by default (prompt +3 / +7 / +7%)
Evidence: `docs/tt/evidence/p1-fabric-ring-serving-2026-12-05.json` (queue171).
- **Serving** (owner 2026-12-05, 9cce934f): the engine opens T2's four chips as a ring (`--fabric ring`: FABRIC_1D_RING with
  `tt/serve/ring-1x4-2links.textproto` on the tt-metal-p1 build with `tt/patches/p1-fabric-ring`), so the 3-0 links carry traffic
  too. The demo's all-gathers follow the fabric and run as a ring; the resident's hubs route over it (`RESIDENT_FABRIC_RING=1`).
  make_run_config's default is the ring where its records exist: `run-configs/t2-qwen-pack-resident-mtp-slabmoe-slabqsa-ring.json`,
  records required. `--fabric line` gives the earlier config, whose records still replay 13/13.
- **Same tokens:** the ring's records (`--repeat 2`) are byte-identical to the line's; Ref A' 14 hard mismatches and 30 near ties
  (as the line); G7 49/50; every speed prompt's 256 tokens equal on both.
- **Speed** (same build, back to back, start below 50 C, max 66.5 C, AICLK 1350 MHz): prompt 2,039 / 3,115 / 3,464 ->
  2,109 / 3,320 / 3,720 tok/s at 1K / 4K / 32K (+3.4% / +6.6% / +7.4%); the 32K first token 9.26 -> 8.62 s, ~41 ms a 2,048-row
  slab (estimated -40 from the all-gathers). Output 154.5 / 143.5 / 141.5 tok/s (+0.5-1.1%, within the spread). Against the stop line:
  prompt 1K passes, 4K 69%, 32K 65%; output 91% / 84% / 83% of 170.
- **Left on the line:** the demo's reduce-scatters (the MoE output's and the GDN / QSA o_proj's), ~28 ms a 2,048-row slab near
  30K. Moving them needs the demo's collective topology set to Ring (several modules accept only Linear; the topology is part of
  the component cache identity): a demo patch and a cache rebuild for ~12-18 ms a slab, a candidate for later.
- **Checks on the CPU:** the resident-mtp programs at KCB 40 are byte-identical on the ring and the line (margin 2,032 B, D11b);
  only the hub's code changes, and it is far below the streamers' (kernel_size --fabric).

## 2026-12-05: the PLE one pass and the fused gated residual serve by default (prompt +4 / +9 / +9%)
Evidence: `docs/tt/evidence/p1-prefill-ple-gr-serving-2026-12-05.json` (queue181); incident `docs/incidents/2026-12-05.md`.
- **Serving** (e156ceba): make_run_config's default adds `--prefill-ple slab` and `--prefill-gr slab` to the ring serving config:
  `run-configs/t2-qwen-pack-resident-mtp-slabmoe-slabqsa-slabple-slabgr-ring.json`, its own records required. The demo hooks
  `tt/patches/p1-slab-ple` and `p1-slab-gr` (Python only) are on the tt-metal-p1 branch. rp3k4 rides along: the slab QSA reader
  takes the query in L1 where the demo leaves it (the same bits; the ring config's records still replay 13/13).
- **PLE one pass** (21d6eb5d): layer 1's per-layer embedding over a whole slab in one branch-major pass instead of 16 passes of
  128 rows: 3.7 / 4.1 ms against 30.7 / 32.0 ms a slab (full / padded), about -27 ms a slab.
- **The demo's PLE deviation:** its prefill (and its own decode) PLE gives all four branches branch 0's gamma
  (rms_norm_post_all_gather broadcasts the gamma tile's row 0 over token-major rows). Ours applies each branch's own gamma, as the
  reference, the resident decode (fn_hc.py) and Ref A' do, so the prefill and the decode now agree. The prompt state changes:
  the new records, Ref A' and G7 carry it.
- **RP2a-1** (6709a450): the hyper-connection read and write as our kernels with fp32 statistics and one BF16 rounding per
  output: read 0.91 against 1.09 ms, write 0.109 against 0.152 ms, about -22 ms a slab, and half the demo's error against the
  float64 oracle (block rel 0.0017-0.0023 against 0.0035-0.0047; the MTP layer's checked too).
- **Gates:** records `--repeat 2` deterministic; Ref A' 15 hard mismatches / 28 near ties, exact 1,047 of 1,090 (the ring config:
  14 / 30, 1,046); G7 49/50 (gsm8k-012 hits the 1,024-token limit, as before).
- **Speed** (same build, back to back, start below 50 C, max 66.5 C, AICLK 1350 MHz): prompt 2,114 / 3,326 / 3,723 ->
  2,201 / 3,621 / 4,072 tok/s at 1K / 4K / 32K (+4.1% / +8.9% / +9.4%); the 32K first token 8.61 -> 7.88 s, ~47 ms a 2,048-row
  slab (PLE ~27 + GR ~22 expected). Output unchanged within the spread (154 / 141 / 142 tok/s). Against the stop line: prompt 1K
  passes, 4K 75%, 32K 72%; output 91% / 83% / 84% of 170.
- **Incident (the PLE's first device check):** our pass hung on the 32K prompt's far slab in slab_check; the chips were reset.
  The tiled reshape's program keeps a DRAM page table; slab_check built it after the engine's trace captures, and the next
  request's replays wrote over it. Serving builds ours in the warm passes, before the captures. Fixed in the check (ours warmed in
  the engine's warm passes); the rule for every check tool: no program that owns device memory is first built after the captures.
- **Next:** RP2a-2 (the same bits, the GR kernels' units and batches, estimated -15 to -19 ms a slab) and a probe of the GR
  projections' configs and per-call weight copy are queued; bit-changing levers wait for the next records round.

## 2026-12-05: records round 2: the GR partials all-reduced and the PLE one pass on every form serve by default (prompt +1 / +2 / +1.5%)
Evidence: `docs/tt/evidence/p1-prefill-round2-2026-12-05.json` (queue197-199).
- **Serving** (cc63c067): make_run_config's default is now
  `run-configs/t2-qwen-pack-resident-mtp-slabmoe-slabqsa-everyple-slabgr-grar-ring.json` (`--prefill-ple every --gr-partials allreduce`
  on the previous serving config). It requires its own records,
  `ref/pack-q2_0-resident-mtp-slabmoe-slabqsa-everyple-slabgr-grar-ring-greedy-records.jsonl`. The previous serving config
  (`...-slabple-slabgr-ring`) and its records are superseded, kept on disk: they still replay, since gather is the engine's default.
- **The GR partials** (`--gr-partials allreduce`, a records-gated switch): ttnn.all_reduce sums the gate's 4 chips' fp32 partials
  instead of an all-gather and a chip-order sum. Read 0.60 against 0.67 ms, about -7 ms a 2,048-row slab. The MTP layer's one-pass
  GR checked in this round: block rel 0.0019-0.0023 against the float64 oracle, the demo's 0.0038-0.0046.
- **The PLE on every form** (ac4c538c; demo hook p1-slab-ple 0002): the one pass also on the 32- and 128-row chunks: 0.39 against the
  demo's 0.73 ms at 32 rows, 0.57 against 1.91 ms at 128. The chunk forms take the reference's per-branch gammas, as the slabs do,
  and the demo's chunk gate (three token-major fp32 L1 tensors, about 1.1 MB a bank at 128 rows) no longer serves. decode2
  re-measures the persistent-L1 edge on it (`probes/p1/l1edge`).
- **The checks' taps** (ac4c538c): every engine mode of slab_check now puts its own drop-in back on the demo's path
  (`slab_check.tap_engine`). With the serving config's switches on, the PLE tap had wrapped our own pass (queue197).
- **Gates:** the smoke (start, bitexact, stop, quit; startup 226 s); records `--repeat 2` 13/13 identical; Ref A' 13 hard
  mismatches / 25 near ties, exact 1,072 of 1,110 (the previous serving config: 15 / 28, 1,047 of 1,090); G7 49/50.
- **Speed** (same build, back to back, start below 50 C, max 66.5 C, AICLK 1350 MHz): prompt 2,272 / 3,715 / 4,197 -> 2,292 / 3,775
  / 4,260 tok/s at 1K / 4K / 32K (+0.9% / +1.6% / +1.5%); the 32K prompt 7.64 -> 7.52 s (-113 ms). Output 151 / 144 / 137 against 155 /
  141 / 143 tok/s: the generated text differs from the first tokens on (the prompt state moved), so MTP's acceptance differs; the
  per-token time moves by -2.5% to +4.9% by prompt, +1.5% on the mean, inside the previous config's own spread (3.8%), and the
  resident's L1 report is identical (no decode program changed). Against the stop line: prompt 1K passes, 4K 78%, 32K 75%; output
  89% / 85% / 80% of 170.
- **Next:** a fresh device profile of the new serving slab, then the column-split slab MoE's in-place combine in B' with a G2 probe.

## 2026-12-06: 2b (a sparse verify's stage 1 shared by its rows) parked: correct, faster at 4K, slower at 32K
Evidence: `probes/p1/d17b` (queue203, d17b-device-v3.sh: speed-gate.json, verify2-bits-{off,short,on}.json); the timelines
`probes/p1/r0/d17b-{base,cand}-*-r2.json`.
- D17b (RESIDENT_QSA_JOINT, off by default; row 1's leader selection copy in CB 38, persistent L1 = main's) passed every correctness
  step (smokes against records, verify2 per row bit for bit) and missed the speed gate: 2-row tpot -0.078 / -0.074 / +0.112 ms at 1K /
  4K / 32K. The QSA layers' attention round is 8.7 us shorter a layer at 4K and 13.7 us longer at 32K: the joint iteration's second
  scoring and doubled selection work outgrow the row-1 iteration they remove. Not committed; tt/resident/README.md (2b) has the
  analysis and two variants (a position cap near 15K, small; the joint selection's cost, not small).

## 2026-12-06: the slab QSA selection by query rows across the chips serves by default (prompt +2.0 / +8.3 / +8.5%, bit-equal)
Evidence: `docs/tt/evidence/p1-prefill-indexer-2026-12-06.json` (queue205: `probes/p1/rp3b/idx-a-{23,mtp,3,47}`; queue206:
`probes/p1/rp3b/ix-{smoke,base,speed}`).
- **What** (RP3b step (a), 03ebf286; docs/tt/prefill-rp3b-indexer.md): a slab's QSA block selection with each chip taking the rows
  of one 512-row score block with all four index heads, instead of one head over every row with the heads' partial score rows
  all-gathered (25 MB a chip per block at 8192 blocks). The demo's ops and arguments on the same bytes in the same order, ttnn ops
  only, through the demo hook `tt/patches/p1-slab-indexer` 0001 (`777d56de66d` on the tt-metal-p1 branch, Python only).
- **Bit-equal** (queue205, slab_check indexer on layers 23, mtp, 3 and 47, p0 and the 32K prompt's far slab, every slab form): the
  serving form q512 (one score call a head) and q32 (the demo's 16 calls) give the demo's index rows bit for bit on every chip; q512:all
  too; h4 (the heads summed inside the op) is not the demo's arithmetic and differs, as expected. The demo mask's valid-block bits are
  +0.0 (0x0000), not the -0.0 step (b) had assumed: step (b) is corrected before its device run (rp3b-b2).
- **Speed:** a 2048-row slab's selection (13 QSA layers, ring) 64.1-64.2 -> 25.1 ms (-39 ms). In serving (queue206, same build,
  back to back): prompt 2,280 / 3,763 / 4,259 -> 2,325 / 4,075 / 4,620 tok/s at 1K / 4K / 32K (+2.0% / +8.3% / +8.5%); the 32K
  first token 7.53 -> 6.94 s. The tokens are identical on every speed prompt, the smoke replays 13/13 records, the decode is the
  same work (6.987 -> 6.978 ms a token, inside the base's 1.6% spread), the resident's L1 report is identical.
- **Serving** (dd140a20): make_run_config adds `--prefill-indexer slab` where the demo has the hook:
  `run-configs/t2-qwen-pack-resident-mtp-slabmoe-slabqsa-everyple-slabgr-grar-slabidx-ring.json`, with the same records as the
  previous serving config (`...-grar-ring.json`, kept on disk).
- **Next:** step (b) (queue207: the merge's reads and mask and the expansion as kernels, q512:kern), then qsa.slab option 1 (queue211:
  the selection handed to our QSA kernel as block ids, demo patch 0002) and option 2 (the QSA chunks spread over every core).

## 2026-12-06: the slab selection's merge and expansion as kernels serve (q512:kern: 25 -> 9 ms a slab; prompt +3.8 / +3.1 / +4.0%)
Evidence: `docs/tt/evidence/p1-prefill-indexer-kern-2026-12-06.json` (queue214: `probes/p1/rp3b/idx-b-{23,mtp,3,47}`; queue215:
`probes/p1/rp3b/kx-{smoke,base,speed}`).
- **What** (RP3b step (b), 3f6762bf; docs/tt/prefill-rp3b-indexer.md §7): the score merge's reads and mask as our reader and writer
  around the demo's own merge compute (no head concat, page reshape or mask ops), and the block expansion as one data-movement
  kernel (the demo's chain in closed form). Bit-equal: q512:kern gives the demo's index rows on every chip, slab form and request of
  layers 23, mtp, 3 and 47, and repeats.
- **Two fixes before it ran:** the demo mask's valid-block bits are +0.0 (queue205 read 0x0000; the kernel had assumed -0.0); and
  queue207 stopped in slab_check's tap after the request, where kern's expansion read the forward's freed kv_block_start ("Tensor is
  not allocated"): the tap now keeps a copy, with a test that fails the same way without it. Serving was never affected.
- **Speed:** a 2048-row slab's selection (13 QSA layers, ring, near 30K) 64.1-64.3 (the demo) -> 25.0-25.1 (step (a)) -> 9.0 ms. In
  serving (queue215, 606b6c57, same build back to back, the base with `STRATA_INDEXER_FORM=q512`): prompt 2,327 / 4,070 / 4,620 ->
  2,415 / 4,196 / 4,805 tok/s at 1K / 4K / 32K (+3.8% / +3.1% / +4.0%); the 32K first token 6.94 -> 6.67 s. Tokens identical on every
  speed prompt, the smoke replays 13/13 records, the decode is the same work (6.977 -> 6.946 ms a token, inside the base's 1.65%
  spread), the resident's L1 report is identical.
- **Start-up:** the smoke took 305 s against queue206's 247 s, a first start on new code (the weights' load and the resident build
  slower, two merge kernel variants compiled once). The four later starts on the same builds are 177-183 s with or without kern.
- **Serving:** the configs and records do not change (the form is the code's: `FORM = "q512:kern"`; `STRATA_INDEXER_FORM` picks another
  checked form for an A/B or as a fallback).
- **Next:** qsa.slab option 1 (queue216: the selection handed to our QSA kernel as block ids, demo patch 0002) and option 2 (queue217:
  the QSA chunks spread over every core).

## 2026-12-07: tt-lab evaluated on T2 and adopted with a gate; milestone Q-L starts

- **Evaluation** (`docs/tt/ttlab-eval.md`, a6c78d1a; queue237 p3a, queue238 p3c; logs in `probes/p1/ttlab/` of the data directory):
  - tt-lab 719936ff, built from source, on its own bfp4/bfp8 RTN weights (not a Strata pack), at 1,350 MHz, B=1, greedy.
  - Prompt 8,338 / 14,567 tok/s on our 1K / 4K ids and about 10,570 HF tok/s on a 26.7K-token code prompt; ours at the P1 close is
    3,774 / 5,542 / 5,800.
  - Output 209 / 190 / 185 tok/s without drafting and 231 / 233 / 250 with MTP-4; ours is 156 / 141 / 136.
  - Hottest chip 61.2 C. No AER at any step. `tt-smi -r` was clean in both directions, and our engine replayed 13/13 records right
    after.
- **Owner decisions** (plan Q-L; CLAUDE.md "Goal", d1f6c71a):
  - Adopt tt-lab as the engine base, with gate A3: the converted Q2_0 pack on tt-lab reaches G7 >= 49/50, Ref A' hard <= 15, the
    stop line and within 5% of tt-lab's own weights, or we stop and report.
  - Its source lives in `tt/lab/` (f1a37679).
  - The expert tier comes before multi-user work.
- **Phase A:**
  - A0: the in-tree build and a device check.
  - A1: a Strata pack to `.ttq` converter.
  - A2: a C API and `--backend lab` behind our Python engine shell, records replay, and a Ref A' streams harness.
  - A3: the gate.
  - A4: serving through Strata's server.
- **Phase B:** device pulls of pinned host RAM, expert slot tables, a host tier with Strata's policies, the CPU expert lane, and the
  Coder pack.
- **Unchanged:** our tt-metal stack serves (`pg-config.txt`) until A4 passes.

## 2026-12-07: gate A3 fails on Ref A' and on the 5% output bar; diagnosis and a retry (owner)

- **The run** (queue246, `probes/p1/ql/a3/` in the data directory): the converted Q2_0 pack (`lab-weights/q2_0-99f2c6a2f433`) on
  `--backend lab` (A2, f45f071c; A3 patches 953a65e9, 055bf2c7), MTP-4, context 131,072, 1,350 MHz. No AER.
- **Passed:**
  - determinism 13/13 (every stream the same twice in one engine);
  - G7 50/50;
  - the stop line: prompt 8,078 / 14,263 / 12,418 tok/s at 1K / 4K / 32K, output 248 / 236 / 242.
- **Missed:**
  - **Ref A': 23 hard mismatches (gate <= 15), and the json record fails at index 0.** The lab backend starts json with 71093
    ("```json") where the pack's CPU reference puts 90 ("{") 1.71 nats ahead; refactor also differs at index 0 (0.33 nats). Our
    tt-metal stack on the same pack and tt-lab on its own weights (queue242) both start json with "{". So the converted pack's path is
    the outlier: the conversion's values or tt-lab's prefill-image numerics on them. Not diagnosed yet.
  - **Within 5% of tt-lab's own weights: 4K output -8.2%** (1K +1.9%, 32K -4.2%; prompt within 0.5%). Each MTP round costs the same
    on both weights (11.1 / 11.6 / 11.8 ms at 1K / 4K / 32K); the gap is the drafts' acceptance, 44.3% on the pack against 47.2%
    (the MTP head comes from the BF16 checkpoint, ADR-013).
- **Owner decisions:**
  - Diagnose and fix, then run A3 again (the plan's precision step).
  - The 5% bar stays on tok/s as written: the retry has to close the acceptance gap too, not only the per-round cost.
- **Next:**
  - D1 (queue249): tt-lab's `qwen38-run` prefills the same ids through its decode image (8 rows, 1 row, LoFi) on both weights, to
    tell the prefill image's numerics from the converted values.
  - Then a CPU reference on the converted values if needed, and the fix.
- **Meanwhile, phase B on the device:** B0 (`docs/tt/expert-tier-lab.md` §1: four chips pull 28.65 GB/s), B3-0 (§4), B1 (queue247)
  and the large-pin probe (queue248, after D1). Nothing from phase B is committed to tt/lab's serving path before A3 passes.

## 2026-12-08: A3 diagnosis: tt-lab's serving formats cause most of it; MTP-4's verify adds near-ties; owner: fix MTP-4, then retry

- **Serving formats** (prec1, queue251): tt-lab's serving defaults repack the router to BFP8 (LoFi) and the shared expert to BFP4;
  the `.ttq` keeps BF16 / BFP8. Teacher-forced on the decode image along A3's streams: 22 hard (serving formats) against 8 (the
  `.ttq`'s). The shared expert's format alone decides json's first token. Engine flags `--lab-router-fmt` / `--lab-shexp-fmt`
  (bc7dca6b) pass the C API's existing switches.
- **On the serving path** with router BF16 + shared expert BFP8 (prec2, queue252): Ref A' hard 17 on MTP-4, json 96/96; per MTP
  round +0.15 ms (about 1.5%), prompt within 1%; acceptance 47.1% (pack) against 43.4% (tt-lab's own weights, same flags).
  On MTP-0 (D3, queue253): hard 12.
- **Where the 17 come from** (prec4, queue254, the decode image teacher-forced along the same streams): 13 hard on both images
  (shared numerics), 4 only on the batch-MTP verify (all near-ties on the decode side), 2 only on the decode image.
- **Owner decision:** fix the MTP-4 path and run A3 again with MTP-4 (not MTP-0). Next: the verify path's own-block BFP8 read and
  hardware KV packing, and HiFi2 for the shared numerics (prec3, queue255; then a bm-image knob run).
- D1's earlier reading ("Track 3's numerics") was wrong: `qwen38-run` is tt-lab's older full-forward image with other formats.

## 2026-12-08: the MTP-4 verify path's own knobs do not help; owner: keep working on MTP-4 precision

- **prec3** (queue255, the decode image teacher-forced along A3's streams): serving formats 22 hard; router BF16 alone 25; shared
  expert BFP8 alone 11; HiFi2 18; router BF16 + shared expert BFP8 8, with HiFi2 11. The shared expert's format is the one lever;
  router BF16 and HiFi2 move the count within noise (about +-3). Track 3's knobs (FP8 SwiGLU, BF16 activations and partials, HiFi2):
  3-5 hard per 89 positions under every setting.
- **prec5** (queue256, tool-only knobs in the batch-MTP image, teacher-forced verify along prec2's streams, formats on): no knob 19
  hard (verify 8.93 ms); software KV packing 19 (+1.15 ms); the completing token's own block from the FP32 tail 19; HiFi2 16
  (+0.03 ms); all three 15. The verify path's two differences from the decode image do not move the count; HiFi2 is cheap but
  noise-sized (json's first token flips with it).
- **Where it stands:** with the formats, tt-lab's MTP-4 path lands at 15-19 hard depending on the run and path, MTP-0 at 12 (our
  tt-metal stack 11; tt-lab's own weights against BF16 19). The remaining misses are near ties shared by both images.
- **Owner decision:** keep working on MTP-4 precision before the retry; A4 and phase-B commits wait. Next: a CPU emulation of
  tt-lab's decode roundings in our reference (BFP8 KV, BF16 residual, BFP8 inject, LoFi weights, BFP4 experts), one at a time, to
  choose between an FP32 residual (small firmware change) and BF16 KV (large).

## 2026-12-08: CPU emulation of tt-lab's decode roundings: the routed experts' BFP4 values own the misses

- **Tool** (`tt/ref/lab_emu.py`, 824d6e6d): Ref A' on the pack with tt-lab's decode-image roundings as switches. It matches the
  device on teacher-forced streams: 18 hard against prec4's 15; 24 against 22 with the serving formats; 9 against 8 with the
  `.ttq` formats. Argmax is equal on 1,102-1,114 rows of 1,114-1,127. With every switch off it is Ref A' exactly.
- **Each rounding off in turn** (prec2's streams, router BF16 + shared expert BFP8; 1,127 rows, all on 18 hard, KL 0.0093).
  The noise band is +-2 hard and +-4% KL.

  | Rounding off | Hard | KL change |
  | --- | --- | --- |
  | BFP8 KV | 20 | +1% |
  | BF16 residual | 16 | +4% |
  | BFP8 inject | 18 | -1% |
  | BFP8 dense values | 17 | -1% |
  | Activation rounding | 15 | -3% |
  | LoFi | 17 | -8% |
  | **Routed experts' BFP4 values** | **8** | **-42%** (11 of the 18 hard rows fixed) |

- **Decision:** neither an FP32 residual nor BF16 KV is built for A3; no evidence for either.
- **The lever is the routed-expert format.** BFP4 does not hold the pack's Q2_0 values: {-1, 0, 1, 2} x d with an FP16 d per
  block, against BFP4's 3-bit magnitudes and power-of-two shared exponents.
- **Next** (CPU only, same tool), each option with its memory and speed cost:
  - a Q2_0-aware requant in the current layout;
  - sections along the Q2_0 block axis;
  - BFP8 experts in selected layers;
  - BFP8 for the hottest experts;
  - the best of these with HiFi2.

  Then the firmware change it needs, and the A3 retry with MTP-4.

## 2026-12-09: routed-expert format options on the CPU; owner: retry A3 with the free fixes first, then BFP8 experts in 8 layers

- **Tool** (`tt/ref/lab_emu.py` v2, 362ec223): prec2's streams, router BF16 + shared expert BFP8. The base with every rounding on is
  18 hard, KL 0.0093; the device gave 15, so the emulation reads about 3 high. KL is the paired change with a 95% interval
  bootstrapped over the 13 records.
- **Structure:** every BFP4 section of 16 lies inside one Q2_0 block. The loss is BFP4's 3-bit copy of each block's d (7.55% weight
  error), not a shared exponent. The best exponent of all six only brings it to 7.17%. A Q2_0-aware requant is therefore not
  worth doing.
- **Options:**

  | Variant | Hard | KL vs all on | Cost a chip | Cost a round (estimate) |
  | --- | --- | --- | --- | --- |
  | Dense HiFi2 only | 17 | -8% [-24, +14] | 0 | +0.03 ms (prec5) |
  | BFP8 experts, one 8-layer group (six runs) | 14-18 | -4.6 .. -11.7% (sum -47%) | +2.5 GB | +0.5 ms |
  | BFP8 experts, 16 layers | 15 / 17 | about -16% | +5.0 GB | +1.0 ms |
  | BFP8 experts, 16 layers + dense HiFi2 | 11 | -27% [-43, -7] | +5.0 GB | +1.0 ms |
  | BFP8 experts, all 48 layers (bound) | 12 | -44% [-53, -33] | +15.1 GB, does not fit | +3.0 ms |
  | BFP8 for the hottest 5 / 10 / 25% | 17 / 18 / 16 | -1 / -2 / -9% | 0.8 / 1.5 / 3.8 GB | up to +3 ms (imbalance) |

  - BFP8 at LoFi already recovers the whole expert gain.
  - No layer group stands out.
  - Hotness does not carry over between texts.
  - The round cost assumes the MoE is bound by DRAM bytes: +63 µs per BFP8 layer, not measured.
- **Firmware** (read-only study):
  - A per-layer expert format needs changes in all three images: decode about 60-80 lines, batch-MTP 100-130, and prefill 150-200.
    Prefill's L1 staging needs about +113 KB against about 94 KB free, so its arena must be re-planned.
  - The fused expert kernels are LoFi only.
- **Speed room:** with the format flags the pack is 3-8% faster than tt-lab's own weights in output (prec2, same flags), because of
  its higher MTP acceptance. So the round may grow by about 8% at 4K and still stay within the 5% bar. 8 BFP8 layers fit; 16 do not.
- **Owner decision:** retry A3 first with the free fixes: the format flags plus dense HiFi2, in serving form, as an opt-in C API bit.
  If Ref A' still misses, add BFP8 experts in 8 layers with HiFi2 and retry.

## 2026-12-09: gate A3 PASSES with MTP-4 and the free fixes (Ref A' 11 hard, G7 49/50, 229-269 tok/s)

- **Serving HiFi2** (4af0df5d, c5cacb7d): opt-in `STRATA_LAB_DEC_HIFI2` (`--lab-decode-hifi2`, default off) covering every dense
  BFP8 matvec on both `batch_mtp` and Track 1 `decode` (projections, 2-segment GDN/QSA `out_proj`, GR `down` and `up_proj`, BFP8
  shared expert `gate_up` and `down_proj`, PLE, LM head, MTP `fc`; routed BFP4 experts stay LoFi). Pure component-test ops split
  into `brisc_qwen38_batch_mtp_test.inc` (`BENCH_MVMUL` kept for Vision), leaving 1,912 B free in the serving `batch_mtp` image
  (160,904 / 162,816 B).
- **The run** (queue257, `probes/p1/ql/a3-hifi2/` in the data directory; library `build/qla3-hifi2`, `ded26308`): converted Q2_0
  pack (`lab-weights/q2_0-99f2c6a2f433`) with `--lab-mtp 4 --lab-router-fmt bf16 --lab-shexp-fmt bfp8 --lab-decode-hifi2`,
  context 131,072, 1,350 MHz. No AER at any step; max chip temperature 62.1 C (tt-lab) / 64.7 C (tt-metal back), 0 thermal trips.
- **Passed every gate:**
  - **Bit-off parity:** new library without `--lab-decode-hifi2` equals prec2's streams (old A3 library `050d85fd`) **13/13 bit-identical**.
  - **Determinism:** **13/13** identical on `--repeat 2`; `decode=bm-mtp4`, `ple_resident=anon`, `ple_format=iq4_nl`, `lab_decode_fidelity=hifi2`.
  - **Ref A': 11 hard mismatches** (`<= 15`), 20 near ties, 1,079/1,110 exact, **`json` 96/96 passes** — matching our P1 tt-metal
    stack's final 11 hard without needing 8-layer BFP8 routed experts. Records written to
    `ref/pack-q2_0-lab-bm-mtp4-bf16rtr-bfp8sh-hifi2-greedy-records.jsonl` and verified 13/13 on start-up replay in a fresh process.
  - **G7 (GSM8K-50):** **49/50** (`>= 49/50`).
  - **Speed & 5% bar** (2 runs each, 256 greedy tokens, same flags on both weights; per-round cost `+0.10-0.12 ms` over prec2):
    - 1K: pack prompt **8,035** / output **233.2** tok/s (acc 41.2%, 11.40 ms/rnd) vs own 8,013 / 232.8 (**+0.3% / +0.2%**);
    - 4K: pack prompt **14,139** / output **268.8** tok/s (acc 53.9%, 11.83 ms/rnd) vs own 14,167 / 244.7 (**-0.2% / +9.9%**);
    - 32K: pack prompt **12,387** / output **228.9** tok/s (acc 44.7%, 12.10 ms/rnd) vs own 12,415 / 238.6 (**-0.2% / -4.1%**).
    - Stop line (1,578 / 4,825 / 5,692 prompt, 170 output): passed at every length. Within 5% of own weights: passed at every length.
  - **tt-metal back (`pg-config.txt`):** `engine_smoke start,bitexact,quit` ok after `tt-smi -r`, 13/13 replay.
- **Next (Stage 1):** commit B1 (`b1-slot-tables.diff` rebased on HEAD), land Stage 1 fixes (`arm_shard0_reset_on_close`, IQ2_XS/IQ3_XXS/IQ3_S dequant, protocol `top_k` & lab penalty parity, `make_run_config.py --backend lab`), and run A4 (`queue258`) to switch `pg-config.txt` to `--backend lab`.

## 2026-12-09: Q-L B1 committed, gate A4 PASSES (`queue258`), and `pg-config.txt` switched to `--backend lab`

- **Landed on `main` (Stage 1):**
  - `a1972ae7`: Q-L B1 per-layer expert slot tables across `decode`, `batch_mtp`, and `prefill` (`batch_mtp` serving `161,048 / 162,816 B`, 1,768 B free; `core-test` `expert slots: pass`).
  - `de6de903`: `arm_shard0_reset_on_close()` on silicon in `TtQb2Session::open()` + `IQ2_XS`, `IQ3_XXS`, `IQ3_S` in `tt/tools/dequant.py` (16/16 pass).
  - `c04fde68`: move `TOP_K_MAX = 32` clamp from `engine_protocol.py` into `engine_demo.py`; forward non-neutral penalties in `engine_lab.py` (unblocking `qwen4exp` instruct defaults `presence_penalty=1.5` and Gate G9); 6 unmodified `serve/server.py` + `fake_strata_lab.so` E2E tests (114/114 pass).
  - `f5d0d0f7`, `4632d4cb`: `tt/serve/make_run_config.py --backend lab` (19/19 pass).
- **Gate A4 (`queue258`, `probes/p1/ql/a4/`, library `build/qla4-lab` `3baf9d48`, `VERDICT A4: PASS`, 0 AER, peak 63.2 C, 0 trips):**
  - **Full `engine_smoke` (131K):** all 10 phases (`start` 52.1 s, `READY 131072 stop`, 13/13 replay, `greedy`/`repeat`/`records`/`bitexact` 96/96, `sampled`, `stop` 0.10 s, `errors`, 32K `long` 12,641 tok/s + cancel 0.33 s, `quit` chips free 0.0 s) + B1 slot read-back **4,704 / 4,704**; separate `sigterm` exit 0 in 0.51 s.
  - **Gate G9 (`server_e2e`):** `serve` (greedy + SSE + `qwen4exp` default `presence_penalty=1.5` HTTP 200 "Paris"), `kill -9` (0.6 s graceful close, no deadline fire), `idle` (`--idle-unload 20`, unload + 45.2 s reload) all PASS.
  - **Speed (131K config, 1,350 MHz, 2 runs each, 256 greedy tokens; `< 0.2%` delta from B1):**
    - 1K: **8,026** prompt / **232.8** output tok/s (41.2% acc, 11.41 ms/rnd);
    - 4K: **14,114** prompt / **268.4** output tok/s (53.9% acc, 11.85 ms/rnd);
    - 32K: **12,364** prompt / **228.5** output tok/s (44.7% acc, 12.11 ms/rnd);
    - 128K: **10,773** prompt / **227.7** output tok/s (47.7% acc, 12.79 ms/rnd, 11.8–12.0 s TTFT).
  - **262K smoke:** `READY 262144 stop` in 44.9 s (24,193 MiB/chip <= 31.0 GiB), 13/13 replay, 3/3 bitexact, 16K prefill 13,467 tok/s + cancel 0.33 s, quit ok.
- **Serving switched:** `probes/p1/pg-config.txt` flipped atomically to `run-configs/t2-qwen-pack-lab-bm-mtp4-bf16rtr-bfp8sh-hifi2.json` (backup at `pg-config.txt.pre-lab`). Results published in `docs/tt/qwen-lab-results.md` and precision study folded into `docs/tt/qwen-lab-precision.md`.
- **Next (Stage 2 / Phase B):** B1b runtime `E`/`K`, B2 host expert tier + device pulls + Strata policies (incl. P2P+pull check), B3 CPU expert lane, B4 Coder 256-expert pack.

## 2026-12-09: Q-L B2 PASSES (`queue260`) — pinned host expert tier, direct-to-L1 device pulls, STRP + LFU-decay swaps, and B0 P2P+pull verification

- **Landed on `main` (`ff19b610`, `6a2b297c`, `dce47536`, `80070286`):**
  - `TtQb2Session` anonymous 2 MiB-aligned `MADV_DONTFORK` read-only host arena pinning (`16,200 MiB/chip`, `63.28 GiB` total for 48 backbone layers; MTP L48 stays 100% resident in GDDR6; `MemAvailable >= total + 64 GiB` guard; `hold_all_brisc()` + 10 ms PCIe drain + `UNPIN_PAGES` before fd close).
  - Direct-to-L1 (`W_STAGE` / `W_PREFETCH` / `w_ring`) 64-bit PCIe pulls (`noc_read_pcie_async`, 4 GiB IOVA crossing safe, `NOC_TARG_ADDR_MID = 0` restore) across `decode`, `batch_mtp`, and `prefill` using `(TT_Q38_SLOT_MISS | e)` encoding (0 extra DRAM staging, 0 extra barriers; `batch_mtp.elf` `162,456 / 162,816 B`, `batch_mtp_test.elf` `162,332 / 162,816 B`).
  - Chip 0 compact routing log (`dec`/`bm`) + prefill histogram (`pf`), Strata `STRP v1` reader + LFU-decay 2-generation swap engine (`HostExpertTier`, per-generation `dram_dirty_[2]` ping-pong sync, 4-chip parallel BAR4 WC writes at `~0.135 ms/swap`), C API (`strata_lab_get_tier_stats`), CLI flags (`--lab-expert-budget`, `--lab-expert-profile`, `--lab-expert-spares`, `--lab-adapt-every`, `--lab-adapt-swaps`), and bounded `.ttq` page-cache streaming + `/proc/buddyinfo` THP guard fixing `queue259`'s `systemd-oomd` compaction PSI stall.
- **Gate `queue260` (`probes/p1/ql/b2-r2/`, `HEAD 80070286`, `VERDICT B2: PASS`, peak 61.7 C, 0 trips, 0 AER, 0 IOMMU faults, `PSI avg10=0.00`, `MemAvailable` reclaimed after every step):**
  - **B0 P2P+pull check (4K x 2, 256 greedy tokens):** `P2P-0` (`247.3 / 288.4 tok/s`, P2P `0.198 ms/rnd`) == `P2P-1` (nonstop 7.16 GB/s/chip pull stress on helper 55, `205.8 / 239.8 tok/s`, P2P `0.263 ms/rnd`) == `P2P-2` (38% real misses, `90.1 / 99.0 tok/s`, P2P `0.210 ms/rnd`) — **256/256 bit-identical**, 0 AER.
  - **13-record bit-equality:** `100%`, `75%`, `50%`, and `38%` (with `TT_Q38_VERIFY_SWAPS=1`: **1,445,856** full slot-piece read-backs, 0 mismatches) all **13/13** bit-identical to A4; Track 1 (`--lab-mtp 0`) `50% == 100%` **13/13**.
  - **Speed & hit-rate curve (`1K / 4K / 32K`, 256 greedy tokens, all 6/6 bit-identical, `ple_resident=anon`):**
    - `100%` (`22,949 MiB/chip`): `8,029 / 232.2`, `14,142 / 267.8`, `12,387 / 228.1` (`< 0.2%` vs A4);
    - `75%` (`19,026 MiB/chip`, **-15.3 GiB** cluster GDDR6): `2,948 / 192.6`, `6,143 / 220.5`, `5,700 / 166.4` (**97.13%** pick hit rate);
    - `50%` (`14,976 MiB/chip`, **-31.1 GiB** cluster GDDR6): `1,348 / 127.0`, `3,210 / 137.9`, `3,116 / 96.9` (**85.09%** pick hit rate);
    - `38%` LFU (`13,046 MiB/chip`, **-38.7 GiB** cluster GDDR6): `1,007 / 88.9`, `2,429 / 99.0`, `2,408 / 73.1` (**71.08%** pick hit rate) vs `38%` static 4K `2,278 / 79.0` (61.22% hit rate -> **+25.3%** output lift from LFU-decay!).
  - Serving smoke on `pg-config.txt` after `tt-smi -r`: PASS. Results recorded in `docs/tt/expert-tier-lab.md` §1.8 and §2.
- **Next (Stage 2 continued):** B1b runtime `E`/`K` (`64..512` mult. of 64, `K = 1..10`) -> B3 Zen 5 AVX-512 CPU expert lane -> B4 Coder 256-expert pack / IQ3_S.

## 2026-12-10: Q-L B1b passes (`queue261` + `queue265`) — runtime routed-expert count E and top-k K per layer

- **Landed on `main` (`848d563c`, `583876d6`, `5505a7da`, `5229d085`):** every MoE layer descriptor's `moe_ek = E | K << 16`
  (E a multiple of 64 in 64..512, K in 1..10; 0 = 512 / 10) drives the decode, batch_mtp and prefill + TRISC images; the loader
  reads E per layer from `mlp.gate.weight` and K from the `.ttq` header (or `TT_Q38_TOP_K_OVERRIDE`); uploads, slot tables, host
  arena, host tier, requant/finalize and the converter follow E; the dec/bm/pf MoE device checks gained E/K cases. Details:
  `docs/tt/expert-tier-lab.md` §3. `batch_mtp` has 164 B of code left (B3 reclaims first).
- **Gate (`probes/p1/ql/b1b/`, library `5505a7da`; peak 61.7 C, 0 trips, 0 AER, 0 IOMMU):**
  - synthetic MoE checks: decode 11/11, batch 35/35 (E = 64..512, K = 1..10, unions of 1..182 experts), top-k exact;
  - (512, 10) bit-equality: MTP-4 100% identity / permuted / 38% host tier 13/13 vs A4 records, Track 1 13/13 vs B2, route check 0
    diffs;
  - K = 8 override at E = 512: 13/13 records end, repeat bit-identical, 0 route diffs, `top_k=8` logged;
  - speed vs B2: MTP-4 1K/4K/32K 8,029 / 232.3, 14,162 / 267.8, 12,368 / 228.0 tok/s (output 100.0%, tokens equal); Track 1 4K
    100.1% of B2's library; serving smoke pass.
- **Prefill bench check:** the frozen script's `VERDICT B1b: FAIL` came from (1) its thermal-summary call (one file per call) and
  (2) the prefill bench check at T = 4096. Follow-ups `ql/b1b-pfdiag*`, `ql/b1b-pfbase` (queue262-264): the checked route output is
  an exact multiple of the reference (factor 0.981 at T = 2048, 0.90-1.11 at 3072 / 4096), identically at (512, 10) on the library
  before B1b, while the device's route rows are exact: the bench's own route/weight pairing, not B1b's. The check now verifies the
  route row and the expert math after that factor (`5229d085`); queue265 (`ql/b1b-pf2/`): 10/10 PASS. Open: whether the serving
  prefill path shares the pairing (not measured).
- **Next:** B3 (Zen 5 AVX-512 CPU expert lane), then B4 (Coder 256-expert pack / IQ3_S).

## 2026-12-11: the serving prefill MoE layer pairs every route with its own weight (queue266-271)

- **Question (B1b's open item):** the prefill bench check's route output was a multiple of its reference. Does serving prefill
  share a route/weight pairing error?
- **Answer: no.**
  - That bench cannot tell routes apart: all its expert strips hold the same bytes, and it groups routes without the sharded
    router's merge.
  - So the serving layer itself (`pf_run_moe_full_layer`, through bit 0 of the bench command's `arg0`) was checked on random
    experts against a float host forward per token: `qwen38-pf-check --only moe-full`.
  - queue271 (`probes/p1/ql/pfmoe-full/check-pf6/`): 9/9 PASS. Max rel error 1.1-1.4e-2 with BF16 SwiGLU and 3.1-3.3e-2 with
    FP8 SwiGLU (bounds 0.02 / 0.06); a reference with the route weights rotated by one rank misses by 0.67-0.77.
  - The cases cover E 512 / 256 / 192, K 1 / 6 / 8 / 10, T 2048 / 4096, a sharded and an unsharded router, and BFP8 and BF16 x.
  - Also: route rows exact, repeat bit-identical, tokens 0..15's routed partials right per (token, k, chip, half), and zero experts
    give exactly 0.
  - The hooked library replays the 13 records equal to A4 (queue266).
- **Found:** a BFP4 nibble 0x8 (sign bit, zero magnitude) decodes as inf on the device (queue270). Our packer never writes it
  (`requant.cpp` `pack_bfp_value`); new packers must not either.
- **Way there:**
  - queue266-268 gave inf everywhere. Checks for magnitude, shared-expert intermediates, BF16 x and a zero-expert case narrowed it
    to the routed partials.
  - queue270's expert-byte variants found the nibble.
- Details: `docs/tt/expert-tier-lab.md` §3.3.

## 2026-12-11: B3 step 0 passes (queue272): 2,200 B of code headroom in the serving batch-MTP image

- The B0 pull-stress helper is now an opt-in build (`make.py --env TT_BM_PULL_STRESS=1`; a default build refuses
  `TT_Q38_P2P_PULL_STRESS`). `q38_expf` / `q38_sigmoid` / `q38_rsqrtf` are out of line in the two batch_mtp images only.
- Serving batch_mtp text+data 162,652 -> 160,616 B (2,200 B free of 162,816 B); every other image is byte-identical.
- Gate (`probes/p1/ql/b3r/`; peak 62.0 C, 0 AER):
  - device checks: bm-check moe (35 cases) PASS; sample-check and grammar-check ALL PASS; pf-check moe-full 9/9;
  - 13 records, MTP-4: identity, permuted and 38% host tier 13/13 == A4, with 0 route diffs;
  - speed 1K / 4K / 32K: 8,032 / 232.0, 14,132 / 267.5, 12,377 / 227.8 tok/s (99.9% of B1b, tokens equal).
- Details: `docs/tt/expert-tier-lab.md` §5.
- **Next:** B3 proper (CPU expert lane F1-F5, H1-H3), after the owner approves the plan.

## 2026-12-11: B3 step 1: device writes into pinned host memory work (queue273)

- **Owner-approved probe:** `tt-lab bench-hostread --write-bytes N [--exchange M]`. Each chip pins a 1 MiB anonymous buffer
  device-writable (`PIN_PAGES` with flags 0, the IOVA in the low window). A core writes records with acked NoC writes, a fence read
  and a trailer carrying the sequence number. The host checks every byte and answers with an MMIO partial.
- **Result** (`probes/p1/ql/b3p/`): 7/7 steps PASS, 0 AER, 0 IOMMU, peak 48.4 C.
  - The host sees a 64 B record after 7.4 us and a 43 KiB record after 58-60 us, on 1 chip and on 4.
  - Device round trip with a 12,800 B partial back: **40.4 us median** (p99 55 us) over 1,000 iterations on 4 chips.
- **For B3:** the lane overhead is about 40 us, against a MoE window of about 71 us. So the activation block goes out at the
  start of the MoE stage. Details: `docs/tt/expert-tier-lab.md` §6.

## 2026-12-11: B3 CPU expert lane works end to end; +9-26% at 50% / 38% budgets (queue274-277)

- **Landed** (`849edb03`): an opt-in lane in the batch-MTP firmware.
  - Firmware: lane split in the union, a per-layer record to a pinned host buffer, and a partial added before the BF16 rounding.
  - Host: a loop that answers every record.
  - Compute: Strata's ExpertPool on the pack's GGUF experts.
  - It is off by default; with it off the outputs are bit-identical.
- **Results:**
  - Lane off: 13/13 equal to A4 and speed 99.9% (queue274); tokens equal to B2's at 75 / 50 / 38% (queue277).
  - Forced plumbing (experts 0..63 on the CPU; queue276): every stream ends, repeats are bit-identical, G7 49/50, Ref A' hard 14
    (bound 15).
  - Speed with 2 CPU experts a layer against the lane off, at 1K / 4K / 32K:
    - 75%: +3 / -1 / +11%;
    - 50%: +12 / +9 / +21% (142.7 / 150.4 / 117.3 tok/s);
    - 38%: +17 / +13 / +26% (104.0 / 111.9 / 91.7 tok/s).
  - The host's time per record (160-300 us) is mostly the serial partial writes, not the compute.
- Details: `docs/tt/expert-tier-lab.md` §7.
- **Next:** parallel partial writes, a cost model for N, and the plan's Ref A' / G7 at 50% and 38% with the lane on.

## 2026-12-11: B3 lane quality on real misses (queue281-282): passes at 50% / 2 CPU experts and 38% / 1, not at 38% / 2

- **G7 is 49/50 in every run.**
- **Ref A' hard mismatches** (bound 15):
  - 50% with 2 CPU experts: 9;
  - 38% with 2: 19, twice;
  - 38% with 1: 11, the same as A3 without the lane.
- The mismatches grow with the number of experts the CPU computes (int8 activations): about 4,700 / 7,400 / 4,200 CPU experts a
  request.
- **Settings that pass, and their speed against the lane off at 1K / 4K / 32K:**
  - 50% with N = 2: +12 / +9 / +21%;
  - 38% with N = 1: +13 / +11 / +14%.
- Both queues printed wrong `PASS` verdict lines: a pipe status in one, a heredoc slip in the other. The numbers above come from
  the check files (`probes/p1/ql/b3q*/refa-*/check.json`).
- Details: `docs/tt/expert-tier-lab.md` §7.

## 2026-12-11: B3 closes (owner): the CPU lane picks its expert count from the budget

- With `TT_Q38_CPU_LANE=1` and no `TT_Q38_CPU_LANE_CPU`, the engine sets the CPU experts a layer from the expert budget:
  - 75% or more: 0 (the lane stays off);
  - 50-74%: 2;
  - under 50%: 1.
- These are the settings that met the plan's quality bounds in queue281-282, with output tok/s at 1K / 4K / 32K:
  - 50%: 142.7 / 150.4 / 117.3 against 126.9 / 137.8 / 96.9 with the lane off;
  - 38%: 100.4 / 109.9 / 83.0 against 88.8 / 98.9 / 73.0.
- Wider CPU activations are left for DeepSeek.
- **Next: B4** (Coder 256-expert pack and IQ3_S; plan approved 2026-12-11).

## 2026-12-11: B4 runs: IQ3_S and the 256-expert Coder work, G7 50/50 each; Ref A' above the bound (22 / 30)

- **IQ3_S** (512 experts; queue284):
  - 13/13 streams, repeat bit-identical;
  - G7 50/50;
  - speed equals Q2_0's: 254.5 / 250.2 / 230.4 tok/s at 1K / 4K / 32K;
  - Ref A' hard 22 (bound 15); the json record passes.
- **Coder** (256 of 512 experts kept; queue283): the first real 256-expert run.
  - `experts=256(mtp=512) top_k=10`, slot read-back 4704/4704;
  - 13/13 streams, repeat bit-identical;
  - G7 50/50;
  - speed 242.2 / 247.6 / 235.5 tok/s at 1K / 4K / 32K, and prompt 6-9% faster than Q2_0;
  - Ref A' hard 30, and the json record fails;
  - at a 50% budget with the coder profile: 85.7 / 91.1 / 75.3 tok/s (64% hit rate).
- **Reading:**
  - BFP4 device experts follow the 3.5-bit IQ packs less closely than the 2-bit Q2_0. That explains IQ3_S.
  - The Coder also has two large first-token mismatches (json 3.35 nats, document 1.32). Its 256-expert prefill path still needs
    a check: `lab_emu`, and moe-full at E = 256, K = 10 with an unsharded router.
- New tooling (`839081da`): Ref A' for expert-pruned packs. It routes over the pack's 256 router rows, with zero experts above
  them.
- Details: `docs/tt/qwen-lab-results.md` §6.
- 2026-12-12, queue285: pf-check moe-full with the Coder's shape (E = 256, K = 10) passes on the sharded router and on the unsharded
  router at the Coder records' lengths (V = 2228, V = 85). The prefill MoE layer is not the cause of its first-token mismatches; the
  `lab_emu` attribution is next.
- 2026-12-12, attribution (`tt/ref/lab_emu.py`, CPU): B4's Ref A' gap is precision, not a bug. BFP4 expert values alone reproduce
  it: IQ3_S emulated hard 23 against 22 on the device, with device = emulation on 97-98% of rows for both packs. BFP8 experts in
  all layers emulate to hard 5 (IQ3_S) / 6 (Coder). Cost: +15.1 / +7.55 GB a chip (IQ3_S does not fit without the host tier),
  plus BFP8 expert firmware in three images. Details: `docs/tt/qwen-lab-results.md` §6.

## 2026-12-11 (late): B4 closed as measured; Phase B done
- **Owner decision:** close B4 with the measured numbers (`docs/tt/qwen-lab-results.md` §6). IQ3_S and the 256-expert Coder run,
  stream bit-identically and score G7 50/50; Ref A' hard is 22 / 30 against the plan's 15 because the device requantizes routed
  experts to BFP4 (the same format as Q2_0). BFP8 routed experts stay an option for a later milestone (Coder all-layer +7.55 GB a
  chip fits; IQ3_S +15.1 GB needs the host tier; firmware in three images).
- Phase B is done (B1b, B2, B3, B4). Next: Phase C (multi-user batching, prefix reuse, multi-tier KV), under its own plan.
- **Correction:** the two entries above dated 2026-12-12 (queue285 and the attribution) happened on 2026-12-11.

## 2026-12-12: Phase C plan approved; C1 step 0 device checks (queue286-288)
- **Owner decisions (2026-12-12):** Phase C plan approved (`strata-data/handoff/2026-12-11/c-plan.md`): the multi/rid engine dialect
  (`READY ... multi=N`, `GEN ... rid=K`, `T|PP|DONE|ERR <rid>`, `STOP <rid>`), C1 = several users (B = 1..8) plus tt-lab's GDDR6
  prefix cache plus the 262K row, with gates C1-0..C1-8; C2 (host-RAM/SSD prefix tiers, SAVE/RESTORE) and C3 (decode between a long
  prompt's chunks) are an outline only.
- **queue286 (HEAD 0afc53f1, no code change; `probes/p1/ql/c1s0/`):** `qwen38-bm-check` all suites PASS (83 PASS lines: gr 1..32
  rows, qsa 8 users, moe incl. 35 E/K cases, head); `qwen38-t5-check` cache-unit PASS (save 0.09 ms, restore 0.11 ms) and warm-cold
  BIT-EXACT at 2K / 8K / 32K with MTP-4 (32K first token: cold 3,090 ms, warm 104 ms). `qwen38-bm-run` with one prompt in every
  row (serving batch_mtp image, BF16 router, BFP8 shared expert, 128 tokens): rows equal at B = 1 and 2, not at B = 4 / 6 / 8.
  Total output 247 / 341 / 489 / 547 / 778 tok/s at B = 1 / 2 / 4 / 6 / 8 (bm-run's own loop, no host scheduling).
- **queue287 (`ql/c1s1/`):** tt-lab upstream 719936ff (the evaluation build) on tt-lab's own weights and formats: also unequal rows
  at B = 4, K = 4. The row differences are tt-lab's own, not from our Phase A/B changes.
- **queue288 (`ql/c1s2/`, bm-run prints each user's first token that differs from user 0):** deterministic (the same B = 4 run twice:
  identical). Users u and u + B/2 match, and the first user of each half matches the one-user run; the others leave user 0's stream
  at tokens 2..97 depending on B and K (B = 8 plain: u4 equal, u1/u5 from token 2, u2/u3/u6/u7 from token 68; B = 3: from token 97).
  Read as position-dependent rounding, not yet proven: C1-2 (Ref A' of concurrent streams) and C1-3 (G7 with 8 clients) decide
  whether it costs quality. A request's tokens can therefore depend on the other requests in flight (as Strata's GPU batches do by
  default, `docs/BATCHING.md` "Exactness").
- C1 code in progress: C API v2 (`strata_lab_submit/step/cancel/plan`, users, prefix_slots), `tt/tools/prefix_check.py` (C1-4).
- **C1-4 refined:** the gated check is a prompt prefix restored through the engine (R1 = P, then R2 = P + S with |P| a multiple of
  4,096 and |S| > 96, so both sides read S with Track 3 from |P|): warm R2 must equal cold R2 token for token. A conversation
  continuation (P + reply + S) is reported only: the reply's KV came from decode rounds in the warm run and from the prefill in the
  cold one, so the two differ by rounding by construction.

## 2026-12-12: C1 gate A PASS (queue289, `probes/p1/ql/c1a/`, whole tree 676b2b1d)
Q2_0, MTP-4, BF16 router, BFP8 shared expert, HiFi2, 131K context, through our engine (no server). `VERDICT C1-A: PASS (9/9)`:
- **C1-1 one user, prefix cache off:** the 13 records equal A4's (route check: 1,129 commands, 0 chips differ); speed 8,016 / 231.8,
  14,122 / 267.3, 12,377 / 227.6 tok/s at 1K / 4K / 32K (99.9% of B3 step 0, same tokens).
- **One user, prefix cache auto:** the 13 records equal A4's. GDDR6 plan: 22,550 MiB weights + user state, prefix pool 8,602 MiB
  (45 snapshots, 7,580 pages of 128 tokens).
- **C1-4 prefix reuse (`tt/tools/prefix_check.py`):** R2 = P + S after R1 = P equals R2 read cold, token for token, at |P| = 4,096 /
  8,192 / 32,768 / 126,976 (22 tokens each: both sides end at EOS there); reused = |P| in DONE and RESUME. First token at 126,976:
  0.191 s warm against 11.68 s cold (4,096: 0.102 / 0.364 s; 32,768: 0.125 / 2.660 s). The conversation case (P + reply + S) also
  matched 22/22; it reused P + reply when R1's last MTP round stopped at the reply's end (32K), else P only.
- **C1-2 concurrency (`lab_streams --concurrent`):** 4 and 8 users, the 13 records in waves, run twice: identical both times
  (deterministic per schedule); 8 of 13 streams equal the one-user records. Ref A' hard **10** (4 users) and **11** (8 users), the json
  record passes (one user, A3/A4: 11). The row-position differences of queue288 cost no measurable quality.
- **C1-3 G7 with 8 requests in flight (`engine_gsm8k --concurrent 8`): 50/50.**
- GDDR6 plans at 131K: 4 users 25,940 MiB + pool 5,211 MiB (27 snapshots, 4,600 pages); 8 users 30,461 MiB + pool 691 MiB
  (4 snapshots, 597 pages). 0 AER.
- Next: gate B (queue290): the unmodified server with 8 users (G9 phases, cancel, queue, throughput sweep) and 262K.

## 2026-12-12: C1 gate B PASS (queue290) and the stall measurement (queue291); C1 done pending the serving default
- **queue290 (`probes/p1/ql/c1b/`, whole tree e917e7a4), `VERDICT C1-B: PASS (7/7)`:** the unmodified server's G9 phases (serve, kill,
  idle) pass on the one-user config and on `"parallel": 8`; multi_e2e with 8 users: 8 streams, one client hangs up and the others
  finish, 12 requests over 8 slots all answered, graceful stop frees the chips. Throughput sweep (256 tokens): 1 / 2 / 4 / 8 clients
  give 230 / 317 / 407 / 516 tok/s in total at 1K prompts (one at a time: 231) and 224 / 232 / 310 / 381 at 4K. 262K: a 259,944-token
  prompt at 9,656 tok/s, output 206.8 tok/s (one user, 262,144 context); 4 users x 262K context serve four requests at once (one of
  259,943 tokens). Peak 63.7 C over gates A and B, 0 AER.
- **queue291 (`ql/c1c/`):** a long prompt stops decoding users for its whole read: 0.28 / 2.55 / 11.52 s at 4K / 32K / 127K (their
  normal gap: 22 ms). C3's subject.
- Results: `docs/tt/qwen-lab-results.md` section 7. C1's gates all pass. Open: the owner's serving default (users x context, prefix
  cache) for `probes/p1/pg-config.txt`; then C2 (host-RAM / SSD prefix tiers, SAVE/RESTORE) and/or C3 (decode between prompt chunks).

## 2026-12-12: serving default switched to 4 users x 131K with the prefix cache (owner); C2 next (owner)
- **Owner decisions (2026-12-12):** the serving default is 4 users x 131K, prefix cache auto; Phase C continues with C2 (host-RAM / SSD
  prefix tiers, SAVE/RESTORE) before C3.
- `probes/p1/pg-config.txt` now names `run-configs/t2-qwen-pack-lab-bm-mtp4-bf16rtr-bfp8sh-hifi2-p4-pfx.json`: library C1 (a copy of
  queue290's build of e917e7a4), `"parallel": 4`, `--lab-prefix-slots -1`, the start-up replay of the 13 records with
  `--replay-gate require`. The previous config is kept in `pg-config.txt.pre-c1`.
- **Smoke (queue293, `ql/c1e/`): PASS.** Start-up replay 13/13, server_e2e serve phase, multi_e2e with 4 clients (394 tok/s in total
  at 1K prompts, cancel isolation, 6 requests over 4 slots) and the graceful stop. GDDR6: 31,551 MiB a chip in all (30.81 GiB).
- queue292 (`ql/c1d/`) could not open the chips: "4-chip QB2 2-link Ethernet ring not found", twice, right after `tt-smi -r`; its
  verdict code also had an f-string error (results read by hand). queue293 waited 60 s after the reset and ran
  `qwen38-bm-check --only eth` first (all PASS); the ring came up. Read as links still training after the reset; noted, not yet seen
  again.

## 2026-12-12: C2 plan approved; C2-0 PASS (queue294)
- **Owner decisions (2026-12-12):** the C2 plan (`strata-data/handoff/2026-12-12/c2-plan.md`) is approved: host-RAM and SSD prefix
  tiers, then SAVE/RESTORE; device-writable pinned host buffers up to 64 MiB a chip for the C2-0 probe (stepwise); tier bounds 64 GiB
  RAM, 256 GiB SSD.
- **C2-0 (queue294, `probes/p1/ql/c20/`, b44477c4), `VERDICT C2-0: PASS (8/8)`, every byte checked, 0 AER/IOMMU:** host BAR4 writes
  to GDDR6 5.3-5.7 GB/s a chip (21.1 in all), host BAR4 streaming reads 1.4-1.7 GB/s a chip (6.65 in all); bulk device -> host writes
  (new firmware mode 3 of the hostread probe, `bench-hostread --bulk-mib`) 7.36 GB/s a chip, 29.4 GB/s over four chips (pins 2 ->
  16 -> 64 MiB a chip, 1..16 cores); NVMe O_DIRECT 4.1 GB/s write, 5.4 GB/s read. By the plan's rule (BAR reads >= 1 GB/s a chip)
  the first version spills with host BAR4 reads and restores with BAR4 writes, no firmware change. Next: C2-1, the host-RAM tier.

## 2026-12-12: C2-1 PASS (queue295-297): the host-RAM prefix tier
- Code: `4f7c830d` (tier, engine hooks, C API v3, shell options), `e24b7b84` (review fixes: spills never throw, thread join on spawn
  failure, write-back read-back on every channel, the RAM bound vs MemAvailable, plan() counts RAM entries), `2a9b9277` (prefix_check
  filler fix).
- queue295 (`ql/c21/`): C2-1c PASS (4 users, 40 entries spilled, streams == C1's 4-user streams, deterministic), C2-4 PASS (13/13; speed
  99.7-99.9% with the tiers on); C2-1a could not run (fillers out of the vocabulary). queue296 (`ql/c21b/`): exact at all lengths but only
  4K/8K restored from RAM (2 fillers too few). **queue297 (`ql/c21c/`): C2-1a PASS**, written back from RAM and exact at 4,096 / 8,192 /
  32,768 / 126,976; first token at 126,976 from RAM 0.47 s (cold 11.67 s); write-back 3.94 GiB in 214 ms, spill in 1.47 s.
- Details: `docs/tt/qwen-lab-results.md` section 8. Next: C2-2 (SSD tier), then C2-3 (SAVE/RESTORE).

## 2026-12-12: C2-2 PASS (queue298): the SSD prefix tier
- Code `b134d95b` (prefix files with a model/layout fingerprint, O_DIRECT; the SSD tier under the RAM tier; C API/shell options).
- queue298 (`ql/c22/`): with the RAM tier at 1 MiB every entry went straight to SSD; restores from SSD exact at 4,096 / 8,192 / 32,768
  / 126,976 (R2 == cold, reused == P), first token at 126,976 from SSD 2.43 s (cold 11.68 s); 0 files left after the engine quit.
  Details: `docs/tt/qwen-lab-results.md` section 8. Next: C2-3 (SAVE/RESTORE session files).

## 2026-12-12: C2-3 PASS (queue299-300): SAVE / RESTORE session files; C2 done
- Code `5c51598c`, `393dc945` (a session file holds the end state and the turn checkpoint), `bb07bb4d` (export fix).
- queue299 (`ql/c23/`): the server's slot API across engine restarts PASS (save 785 MB / 0.78 s, restore 0.40 s, turn 2 reused all
  8,606 tokens); SAVE refused at 4K / 127K (export bug). queue300 (`ql/c23b/`): SAVE in one process, RESTORE in a fresh one, the
  continuation equal token for token with equal reuse at 4,096 / 32,768 / 126,976 (127K: 4.13 GB, save 4.08 s, restore 2.08 s).
- **C2 is done** (C2-0..C2-3 and the regression gate of queue295; 0 AER over queue294-300). Details: `docs/tt/qwen-lab-results.md`
  section 8. Open: whether the serving default turns the RAM / SSD tiers on (owner), and C3 (decode between a long prompt's chunks).

## 2026-12-13: serving default gains the RAM / SSD prefix tiers (owner); C3 next (owner)
- **Owner decisions (2026-12-13):** turn the host-RAM tier (64 GiB) and the SSD tier (256 GiB, `$STRATA_DATA/prefix-cache`) on in the
  4-user serving default after a smoke; next is C3 (decode rounds between a long prompt's chunks), under its own plan.
- `probes/p1/pg-config.txt` now names `run-configs/t2-qwen-pack-lab-bm-mtp4-bf16rtr-bfp8sh-hifi2-p4-pfx-tiers.json` (library C2
  bb07bb4d, a copy in `build/serve-c2-bb07bb4d`; `"parallel": 4`, prefix auto, `--lab-prefix-ram-mib 65536`, `--lab-prefix-ssd-mib
  262144`); the previous config is in `pg-config.txt.pre-c2`.
- **Smoke (queue301, `ql/c2s/`): PASS.** The Ethernet ring check, start-up replay 13/13, server_e2e serve, multi_e2e with 4 clients
  (399 tok/s in total at 1K prompts, cancel isolation, 6 requests over 4 slots), both tiers reported at close (64 GiB / 256 GiB), the
  graceful stop; no prefix file left behind.

## 2026-12-13: C3 PASS (queue302-304): decode rounds between a long prompt's segments
- Code `68badcca` (segments, `step_others`, the C API hook; off by default), `c8cb7e38` (stall_check: solo runs, `--then-suffix`),
  `f6c68d0a` (the tail in 4,096-token pieces), `6858326b` (a request that ends during another prompt's read ends at once).
- queue302 (`ql/c3/`, 68badcca): 8/9. C3-1 / C3-3 PASS at 32K and 127K, C3-2 PASS at 32K (0.70 s) but 1.29 s at 127K (a 12,288-token
  tail read in one piece); C3-4 PASS (4 users: repeat identical, Ref A' hard 10; one user: 13/13 == A4, speed 99.7-99.9%).
  queue303 (`ql/c3b/`, f6c68d0a): 5/6; the others' gap 0.868 s, but a user that hit its stop id during the read was held to the
  admission's end (3.86 s).
- **queue304 (`ql/c3c/`, 6858326b): PASS 6/6.** The decoding users' largest gap 0.705 s at 32,768 and 0.866 s at 126,976 (from 2.55 /
  11.52 s); the long prompt's first token unchanged (equal to a solo read, prompt-end snapshot exact) and 1.04x slower (2.66 / 12.02 s).
  0 AER over queue302-304, peak 59.1 C. Details: `docs/tt/qwen-lab-results.md` section 9.
- **C3 is done.** Open (owner): whether the serving default turns it on (segment 8,192, 2 rounds).

## 2026-12-13: serving default gains C3 (owner); smoke PASS (queue305); next: Q-L U (tt-lab upstream fixes), then DeepSeek
- **Owner decisions (2026-12-13):**
  - C3 goes on in the serving default after a smoke.
  - Next: take tt-lab upstream's fixes (plan `strata-data/handoff/2026-12-13/u-plan.md`, approved in full: U1 correctness items and
    U2 prefill speed items), then DeepSeek V4.1-Flash.
- `probes/p1/pg-config.txt` names `run-configs/t2-qwen-pack-lab-bm-mtp4-bf16rtr-bfp8sh-hifi2-p4-pfx-tiers-c3.json`. That is the tiers
  config plus `--lab-prefill-segment 8192 --lab-interleave-rounds 2`, library 6858326b in `build/serve-c3-6858326b`. The previous config
  is in `pg-config.txt.pre-c3`.
- **Smoke (queue305, `ql/c3s/`): PASS.**
  - The Ethernet ring check passed, the start-up replay matched, and server_e2e serve passed.
  - multi_e2e with 4 clients: 393 tok/s at 1K prompts; cancel and the 4-slot queue passed.
  - Both tiers were reported.
  - stall_check on the serving config at 126,976: largest gap 0.884 s, the first token equal to the solo read, P + 200 equal.
  - 0 AER.

## 2026-12-14: Q-L U1 (tt-lab upstream's correctness fixes) accepted by the owner, cost included
- **Plan:** `strata-data/handoff/2026-12-13/u-plan.md`, approved in full 2026-12-13 (U1, then U2).
- **Commits:**
  - `6780be5d` U1-2: no FP contraction on the host; requant uses `std::fma`; converted bytes identical.
  - `48f64741` U1-3: scalar BAR read fences.
  - `8523d26d` U1-4: NIU command FIFOs.
  - `15db8945` U1-5: ARC L1 scratch, reset read-back.
  - `091effdc` and `cf62b370` U1-6: Ethernet ring retry, six tries 15 s apart.
  - `b18231e3` U1-1: `FENCE_L1()` at 256 audited store-then-read sites plus 3 that had no fence; one shared out-of-line copy.
- **Gate (queue306, `ql/u1/`): 5/7.**
  - Passed:
    - the ring at once after 3 resets;
    - bm-check;
    - the 4-user streams equal queue302's 13/13;
    - 13/13 == A4;
    - C3 at 127K 0.869 s and exact;
    - 0 AER, peak 60.7 C.
  - dec-check failed `async-slot3`. The library before U1 fails it the same way (queue307, `ql/u1d/`), so it is a known issue of the
    MTP-0 decode image, not of serving.
  - Speed failed the 99% bar at 32K (98.9% of B3-0). The A/B (queue308, `ql/u1s/`) puts all of the cost on U1-1: output 99.13% of
    the library before U1; without U1-1, 99.99%; tokens equal.
- **Owner (2026-12-14):**
  - accept U1 with its cost;
  - swap the serving library after a smoke;
  - investigate the async-slot3 failure now, then U2.
- Details: `docs/tt/ttlab-upstream-2026-12.md` section "Taken".
- **2026-12-14, later:**
  - **The serving default takes the U1 library (owner).** `pg-config.txt` names `...-p4-pfx-tiers-c3-u1.json` (b18231e3). Smoke
    (queue309, `ql/u1v/`): PASS; 4 clients 398.6 tok/s; stall at 127K 0.885 s and exact.
  - **The async-slot3 failure was a check bug** (733e3f9a). The check read the transposed idx_k strip as contiguous; the original
    719936f fails the same way (queue310, `ql/u1o/`). Fixed check (queue311, `ql/u1f/`): ik_max 0 and every dec-check suite
    passes, twice. With this, U1-C passes in full.
  - Next: U2 (prefill speed; U2-0 probe first), then DeepSeek V4.1-Flash.

## 2026-12-14: U2-0 (prefill flash probe, queue313): the KV-span split is not built
- Opt-in per-core flash probe (fb731ece, df032f59) and `qwen38-pf-run --tokens-file` (e4eef5db). queue312 did not start: the probe
  image was 148 B over the prefill code budget; df032f59 fits.
- queue313 (`ql/u20b/`, code-review prompts, 2 identical runs each):
  - **32K: flash tail 13.9% = 2.5% of prefill. 128K: 15.2% = 3.0% of prefill.** That is the most a perfect balancer could save; U2-0's
    bar for U2-1 was 3% at 32K, so U2-1 is not built.
  - KV DMA wait about 1%.
  - Above 32K, the w < 64 group runs about 10% longer than the w >= 64 group.
  - The indexer takes 16.4% of prefill at 128K.
- Details: `docs/tt/ttlab-upstream-2026-12.md` section "U2-0".
- **Owner (2026-12-14): U2 closed; next DeepSeek V4.1-Flash** (its own plan, plan mode).
  - U2-2 (prefill matmul weight prefetch), each tile's start-up hidden behind the last slab, and the 128K indexer (16% of prefill)
    stay as candidates in `docs/tt/ttlab-upstream-2026-12.md`.
  - Q-L U ends here: U1 in serving, U2-0 measured, U2-1/U2-2 not built.

## 2026-12-14: milestone Q-D (DeepSeek V4.1-Flash on T2, tt-lab base) approved; D0 started
- **Plan:** `strata-data/handoff/2026-12-14/ds-plan.md`. Research behind it was read-only:
  - model and pack facts (docs/DEEPSEEK41.md, docs/tt/deepseek-t2-fit.md, Strata's src/dsv41);
  - Tenstorrent's 32-chip Galaxy port (tt-metal branches `ssinghal/dsv4p1-*`; its exact model math, KV budget and a list of
    numerical pitfalls);
  - our engine's reuse map: host and infrastructure about 70-80% reusable; about two thirds of the model firmware is new.
- **Phases:**
  - D0: recon and data.
  - D1: CPU reference Ref A'-DS from the pack.
  - D2: feasibility probes: experts in their own 2-bit codes on the device (a Tensix codebook-decode kernel) vs. BFP4; DRAM fit;
    Engram.
  - D3: the single-user engine.
  - D4: serving.
  - D5: speed.
  - D3-D5 get their own plans.
- **Owner (2026-12-14):**
  - plan approved;
  - **the official 2.00 bpw set first** (not the Coder);
  - D0 downloads approved.
- **D0 downloads**, `strata-data/downloads/ds/dl-ds0.sh` (md5 30b176ad), about 257 GB at the revisions Strata pins:
  - the 2.00 shards (138.24 GB);
  - the Engram IQ4_NL table (110.6 GB);
  - the DSpark drafter (7.98 GB);
  - Unsloth's metadata shard;
  - config.json and inference/model.py.

## 2026-12-14 (late): Q-D D1 done on the real pack; D2 approved and started

- **D0:** every download arrived with its SHA-256 checked (`downloads/ds/dl-ds0b.sh`, `done FAIL=0`): 2.00 shards 1-4, the Engram
  table, DSpark, the metadata shard, config.json, tokenizer files, inference/model.py.
- **D1 (`tt/ref/ds_ref.py`) on real data** (`handoff/2026-12-14/d1-realc.sh`, outputs `<data>/ref/ds/`; docs/tt/deepseek-lab.md
  "D1 on the real pack"):
  - two fixes found by the real runs: gguf-split shards 2-4 were skipped (b2de71e6); missed experts now load in row chunks on all
    threads (5f65b598: 12.25 -> 6.51 s a token, same tokens);
  - `check`: every expert and dense type dequantizes finite with the right shape; Engram tables agree with the geometry;
  - full model, greedy, chat: `The capital of France is **Paris**.` + EOS;
  - **GSM8K first 10: 10 / 10**, every answer ends with EOS (56843d72).
- **Owner (2026-12-14): D2 approved** (`handoff/2026-12-14/ds-d2-plan.md`).
  - D2-c (835a529c): per-chip DRAM budget: experts get 29.2 GB a chip: path A (BFP4) 5,869 experts resident (38.2%), path B (IQ
    codes) 13,585 (88.4%).
  - D2-a step 0 (4f4dacc4): `ds41_iqdec.h` IQ2_XXS / IQ2_XS / IQ1_M decoders for Tensix RISC-V, bit-exact with ggml on 204 M values.
    Step 1 (8c1ee809): `TT_BM_OP_IQDEC_TEST` (opt-in build `TT_BM_IQDEC=1`; the serving image is bit-identical), queue314.
  - D2-b / D2-e tools (7f02d5a0, 8c91c6b2, bc3e12ac): `ds_ref --experts bfp4` (requant.cpp's packer in C, pinned to lab_emu),
    `streams`, `logits --routes`, `tt/ref/ds_compare.py`; runner `handoff/2026-12-14/d2b.sh` (CPU, about 8 h).
  - D2-d tool (ea5c8766): `tt/tools/ds41_engram_bench.py`.

## 2026-12-15: Q-D D2 measured; path A / B choice written for the owner

Details and tables: docs/tt/deepseek-lab.md, sections D2-a to D2-e, "DeepSeek experts on the host CPU" and "D2: the choice".
Evidence: `<data>/probes/p1/ql/d2a/`, `<data>/ref/ds/d2b/`.

- **D2-a step 1 (queue314, PASS, 5765fbd3).** The Tensix IQ decode is bit-exact on all 4 chips.
  - BRISC cycles a value: 22.1 (IQ2_XXS fp32), 22.9 (IQ2_XS), 19.3 (IQ1_M), 5.57 (IQ2_XXS byte form).
  - A batch-1 token's 8.49 G expert values take 78-320 ms to decode, against 2.7 ms for path A's resident read.
- **D2-b (BFP4 quality).**
  - With `--act-quant model` (the FP8 simulation on), BFP4 experts give 41 hard mismatches per about 1,050 tokens, in both
    directions. The self-check floor is 17: model.py's FP8 activation rounding amplifies float32 order noise (`tt/ref/ds_pfdec.py`,
    c434ec04).
  - With `--act-quant off`, the self-check is 1,055 of 1,055 exact. BFP4 alone gives **34 hard**; the FP8 simulation alone gives 17
    (a8c5960f, d1c2d4de).
- **D2-e (routing, 141978ed, 3d1f77f9).** A static resident set serves 61-74% of picks cross-sample at path A's 5,869, and 65-69%
  with Strata's shipped profile (1.78 M positions). At path B's 13,585 it serves 94-98%.
- **D2-d (Engram, d1c2d4de).** A token's 48 random rows take 0.71 ms from the SSD (O_DIRECT, 16 threads) and 0.05 ms from the page
  cache. Proposal: keep the file on the SSD, prefetched per token.
- **CPU lane (0c0d0d71).** Seven cores compute a DeepSeek expert from its pack codes in 0.23 ms (34-40 GB/s, ggml `vec_dot`).
- **Choice (0c0d0d71), awaiting the owner:**
  - Recommended: path A (BFP4 experts on the device, misses on the CPU lane from IQ codes in host RAM). About 20-25 ms a token at
    batch 1, bound by the CPU lane; 34 hard from BFP4.
  - Path B: 85-330 ms a token at today's decode speed.
  - A mix gains nothing until the Tensix decode is 6-22x faster.
- **Owner (2026-12-15): path A + CPU lane; BFP4 quality reported as measured.** D2 is done. Next: the D3 plan (single-user engine,
  plan mode).

## 2026-12-16: Q-D D3-0 to D3-4 done; gate D3a PASS (the decode engine)

Plan: `<data>/handoff/2026-12-15/ds-d3-plan.md` (owner-approved 2026-12-15: decode and prefill images; gates hard ≤ 15 against ds_ref
with the device's weights, GSM8K-10 ≥ 9, repeat runs bit-identical). Details: docs/tt/deepseek-lab.md, sections D3-0 to D3a.
Evidence: `<data>/probes/p1/ql/d3a/` to `ql/d3i/`, `<data>/ref/ds/d3ref/`, `<data>/ref/ds/d3judge/`.

- **D3-0 (5d812e5e):** the design note (TP4 split per op, numerics, L1 / DRAM maps, the CPU lane, the Engram, the image budget).
- **D3-1 (fa4167a7):** `tt/tools/ds41_plan.py` (the resident plan: Strata's profile's top 5,869 pairs, 129-176 a layer) and
  ds_ref `--weights device --resident PLAN` (the judge: dense BFP8 by tt-lab's packer, the plan's experts BFP4, the rest the pack's
  values).
- **D3-2 (eebc5f13):** `tt/lab/convert/convert_ds41.py`: the 2.00 GGUF to `ds41-bfp4e-bfp8d.ttq` (125 GB, 1,045 records); the
  check against ds_ref's device weights PASS (246 tensors equal).
- **D3-3 (queue315-325):** every decode op on 4 chips, bit-exact against its host proxy and within about 1% of ds_ref's formulas in
  double: matvec (446d2269), mHC (b54e9bd1), window attention (0f31be4b), compressed attention with the compressor and indexer
  (9ff1cf8a), MoE (5faefd69), Engram and head (576f90fb).
- **D3-4 (4b948340, f27646b8):** the decode engine end to end (`TT_DS41_OP_FORWARD`, the host engine, the CPU lane on the pack's
  IQ codes, `tt-lab ds41-run`). queue326 stopped at open (the GGUF reader could not size I32 tensors; fixed in f27646b8).
  queue327 smoke PASS: 'fact' 16 / 16 tokens equal ds_ref's greedy picks.
- **Gate D3a: PASS** (queue328 + `handoff/2026-12-16/d3-judge.sh`):
  - 13 streams (1,052 tokens) against the judge: **6 hard**, 10 near, 1,036 exact;
  - GSM8K first 10: **10 / 10**;
  - two runs bit-identical.
  - Reported: decode **9.2-9.7 tok/s** at batch 1 (103-108 ms a token, 35-41 ms of it the CPU lane; the 2,119-token prompt 167-170
    ms), with the prompt fed through decode; chips ≤ 71 C, AICLK 1,350 MHz.
- Next: D3-5a (the cold experts in prefill: options and a choice for the owner), then the prefill image and gate D3b.
- Reported with D3a: the device's streams judged by the pack's own values: 21 hard of 1,052.
- **Owner (2026-12-16), D3-5a:** cold experts in prefill by P3 (the cold IQ codes pulled per prompt and decoded on the Tensix cores
  into BFP8 tiles), with the CPU lane for short prompts; the cold codes pinned (81.6 GB, about 20.4 GB a chip) after a stepwise
  probe (1 -> 4 -> 20.4 GB a chip).
- **D3-5 pin probe PASS (queue329, c4fc834c):** 1 GiB -> 4 GiB -> 19,460 MiB on one chip, then 19,460 MiB on each of the 4 chips
  (81.62 GB pinned): every word matched, 28.64 GB/s over the 4 chips (the whole cold set in 2.85 s), memory back, no AER / IOMMU line
  (`<data>/probes/p1/ql/d5p/`).
- **D3-5b-1 PASS (queue330, a79971b8):** the prefill strip matmul in the DeepSeek image (passes of 32 tokens on batch_mtp's multi-row
  mvmul, decode-layout strips): bit-exact against the proxy at every DeepSeek shape on 4 chips; 10.4 (BFP8) / 17.1 (BFP4) T
  multiply-adds a second a chip.
- **D3-5b-2 PASS (queue331, 901a86c4):** mHC over a chunk's tokens, bit-exact with decode's per-token arithmetic at n up to 2,048;
  93.5 us a token a sub-block (scalar partials; to be sped up).
- **D3-5b-3a PASS (queue334, d30bd642):** attention's KV step over a chunk: the caches (ring, compressed rows, index keys,
  compressor state) equal decode's byte for byte for all four layer kinds. queue332/333 hung until every chip ran the same rounds
  before the gather.
- **D3-5b-3e PASS (queue338) and D3-5b-4 PASS (queue339):** attention over a chunk end to end (y within 9.0e-3 rel L2 of decode's)
  and MoE over a chunk (y bit-exact with decode for resident and shared experts).
- **D3-5b-6 (queue340-343):** the prefill forward runs end to end (FORWARD_PF in the main image, `ds41-run --prefill`) after a stack
  overflow was found with phase markers; on 'fact' with the lane off, layers 0-6 agree with decode to 0.3-0.7% and the first 6 tokens
  match; a layer-7 step (5.9%, likely the pick flip seen in D3-4 at the same place) failed the smoke's 5% bar. Next: cold experts.
- **D3-5b-5a PASS (queue345):** cold-expert IQ strips pulled from a pinned host arena and decoded on the helpers into BF16 strips,
  bit-exact (3 formats x 2 widths); PCIe reads need 64-byte-aligned sources. About 2.9 ms a strip a helper.
- **D3-5b (2026-12-16): the prefill, as ops of the decode image** (`docs/tt/deepseek-lab.md` D3-5b-*):
  - 5b-5b (f69c419f, 21011cfe, 20bc5777): the cold experts in the prefill forward. The engine pins one arena a chip (the cold
    experts' IQ codes, 20.4 GB a chip) at load. The MoE decodes each cold expert's strips once per batch of picks on the helpers.
    - queue346 was killed by systemd-oomd while the arenas filled (`docs/incidents/2026-12-16.md`). The TTQ's page cache is now
      dropped after the load, and the lane reads the arenas.
    - queue347 hung: the cold stages cleared 8 times too much L1.
    - queue348 ran: the 16 tokens match decode, and both paths are equally far from ds_ref.
  - 5b-3c (c4cbefe0, queue349 PASS): the prefill indexer. Queries with more than 512 compressed rows get decode's top-512 selection
    (scalar scoring, the same set); the selecting check kinds are as close to decode as the rest (5.6e-3 mean rel L2).
  - **Gate D3b: PASS** (queue350 + `handoff/2026-12-16/d3b-judge.sh`). Every prompt's positions 0..N-2 went through the prefill:
    - 13 streams against the judge: **7 hard**, 12 near, 1,034 exact of 1,053 (D3a with the prompt through decode: 6);
    - GSM8K first 10: **10 / 10**;
    - two runs bit-identical.
    - Reported: decode 9.64 tok/s (103.7 ms a token, lane 35.6 ms), 66-71 C, AICLK 1,350 MHz. The streams judged by the pack's own
      values: 18 hard (D3a: 21).
    - Prefill (queue350, build efeaa3c7): 13.5-14.1 s at 18-37 tokens, 38.2 s at 386, 180-198 s at 2,119.
    - 'document' at position 2,100, prefill vs decode-fed: 0.3-1.4% up to layer 8, then a step (a pick flip). The first 4 tokens
      are the same.
  - d37fb650: the cold work dealt as (expert, batch of 32 picks) tasks. The 2,119-token prefill took 90.2 s instead of 198 s, with
    the state at 2,100 byte-identical (queue351).
  - TTFT (queue351, build d37fb650, reported): 1K **43.1 s**, 4K **146.3 s**, 32K **2,305 s** (prompt 24 / 28 / 14 tok/s; decode
    after them 148 / 170 / 259 ms a token; chips ≤ 79.6 C). Strata's published 2.00-set prompt speed is about 110 tok/s at 4K on
    one RTX 5070 and 400-450 at 8K on 4x R9700, so the prefill is the D5 work.
- **D3 done (2026-12-16):** gates D3a and D3b PASS. Evidence: `<data>/probes/p1/ql/d3i`, `ql/d5v`, `ql/d5w`,
  `<data>/ref/ds/d3judge`, `<data>/ref/ds/d3bjudge`; `docs/tt/deepseek-lab.md` D3-*.
- Next: the D4 plan (serving: the C API, the shell, the server, users), in plan mode. Speed items for D5: the IQ decode into the
  tile layout, the indexer on the FPU, the mHC partials.
- **Owner (2026-12-17), after D3:** D4a first: one user served by the unmodified Strata server (C API v4 with model dispatch,
  shell, run-config `arch: deepseek41`, tokenizer dir, host sampling on the read-back logits, records replay), context up to
  131,072 for one user (the 16,384-row score cap and layer 20's candidate-block filter). Multi-user comes later as batched R = 4
  decode (D4b); prefix cache and tiers are D4c; speed is D5. Plan: `<data>/handoff/2026-12-17/ds-d4a-plan.md`.
- **Upstream check (2026-12-17):**
  - Strata main is at 0.2.33 (4f07a6b1, 2026-12-16), 5,607 commits past our pin.
  - **Upstream removed DeepSeek V4.1-Flash on 2026-11-11** ("DeepSeek out (1/7)-(7/7)"): its server stops on a deepseek41 config
    before the engine starts (`terminal/strata_control/retired.py`). 0.2.13, our pin, is the last Strata that sets up and serves
    DeepSeek; its 0.1.59 DeepSeek engines stay frozen on the 0.2.13 release. No reason is given in the commits, docs or release
    notes.
  - deepseek-ai published **DeepSeek-V4.1-Flash-1214** (created 2026-12-12, sha 1589ebaa). Its `config.json`,
    `inference/model.py`, `engram.py`, `kernel.py` and tokenizer files are byte-identical to 1017's; only the weights changed (the
    model card: Terminal-Bench 4.1 39.2 -> 61.1, parallel tool calls). The chat template differs in tool results and content
    blocks; the server renders it.
  - ISTA-DASLab has no 1214 GSQ-RCO pack yet. unsloth's 1214 GGUF sets are 250 GB (UD-IQ1_M) to 395 GB (UD-IQ3_XXS), too big for
    the 81.6 GB cold-pin design built on the 138 GB 2.00 set. Files read: `<data>/downloads/ds1214-peek/`.
- **Owner (2026-12-17):** keep the Strata pin at 0.2.13 (the new versions are a reference only); D4a runs on 1017's 2.00 set, and
  DeepSeek moves to 1214 once ISTA-DASLab publishes a 1214 GSQ-RCO pack (same architecture: convert, then re-run the D3 gates).
- **D4a (2026-12-17): DeepSeek V4.1-Flash served by the unmodified Strata server (our pin 0.2.13), one user, context 131,072.**
  Plan: `<data>/handoff/2026-12-17/ds-d4a-plan.md`. Code: d4239a70 (design), d2eed7d1 (D4a-1), 7a2fd603, 5c5e3f40, 7554868c,
  2f039c10, dcc29356. Build qld6b-5c5e3f40. Run-configs `<data>/run-configs/t2-ds41-lab-2.00-131k.json` and `-records.json`.
  - D4a-1 (queue352): decode selection without the 16,384-row cap (scores in DRAM, radix top-512 at the root) and layer 20's
    candidate blocks for layers 24-36 in decode and prefill. Device checks bit-exact; D3's streams unchanged.
  - D4a-2/3 (queue353): C API v4 (the model picked from the weights directory), the shell, host sampling on read-back logits, the
    tokenizer dir and run-config, the short-prompt threshold (192). Protocol smoke and the server smoke passed.
  - **Gate D4a PASS:**
    - Records: the serving engine's 13 greedy streams, **4 hard / 1,060** against ds_ref `--weights device` (bar <= 15); written to
      `<data>/ref/ds41-lab-2.00-greedy-records.jsonl` and replayed at start-up 13/13 (`--replay-gate require`).
    - Server (queue355): every server_e2e check (greedy, repeat, stream, default sampling at temperature 1.0, /v1/models, graceful
      stop); **GSM8K-10 through the server 10 / 10** (bar >= 9). Run 1 (queue354) was stopped by our own memory guard while a CPU
      judge job ran beside the load; not the engine.
    - Long context (queue356): needles at 32K (depth 10 / 50 / 90%) and 128K (50%) **4 / 4 right**.
    - Cancel / queue / 1K (queue357): a client hang-up cancels the request in the engine at once (the server logs
      `cancel=True`, the next request answers in 1.1 s); two requests at once queue for the one slot; both answered.
  - Reported: TTFT 32K 2,163 s (no throttling) and **128K 26,606 s (7.39 h**, chip 1 throttled to a mean 1,024 MHz). Decode a token:
    about 300 positions 103 ms (9.7 tok/s); 1.1K 168 ms (6.0 tok/s, through the server; TTFT 41.6 s); 32K 182 ms; 128K 291 ms
    (the last two from the two steps after the prompt). Chips at most 80.5 C.
  - Evidence: `<data>/probes/p1/ql/d6b`, `ql/d6c`, `ql/d6d`, `ql/d6e`, `<data>/ref/ds/d4ajudge`; `docs/tt/deepseek-lab.md` D4a-*.
- Next: the owner picks the order of D4b (batched R = 4 decode for several users), D4c (prefix cache and tiers) and D5 (speed: the
  prefill is 24-28 tok/s, 128K takes hours; decode falls from 9.7 tok/s at 300 positions to 6.0 at 1.1K). DeepSeek moves to 1214
  when ISTA-DASLab publishes its GSQ-RCO pack.
- **Owner (2026-12-19), after D4a:** D5 (speed) next, before D4b and D4c. It starts with a per-phase profile of decode and the
  prefill, then the biggest levers first. The plan comes in plan mode.
- **D5 plan approved (owner, 2026-12-19):** `<data>/handoff/2026-12-19/ds-d5-plan.md`. D5-0 profile (decode bins, prefill trace,
  64-bit clock, an ILP microbench), then levers that keep the arithmetic (radix merge of the indexer lists, the lane pool with the
  device MoE, ILP in the scalar math, the prefill cold experts, the rest of the prefill), each bit-identical. Then a report, and
  the owner sets the D5 bar from it. Levers that change the arithmetic (FPU indexer, row-gather attention, FPU mHC) are allowed
  when they pass the judge gate (hard <= 15, GSM8K-10 >= 9 through the server, needles, new records).
- **D5-0 / D5-1 / D5-2 lane (queue359, 2026-12-19): PASS.** All bit-exact checks, the 2,100 states and the 13 streams equal;
  the profile is 100% marked. D5-1's radix merge took decode at 1K-4K positions from 163.9 to 132.1 ms a token (7.6 tok/s) and
  at 4K-32K from 159.3 to 135.1 ms. Ranked decode stages: attention partials 49 ms (36%), the root's SwiGLU 22 ms (17%, fixed by
  the untested device MoE ea98ccf0), then MoE down, indexer, routing, mHC. Prefill: cold IQ decode is 59% of a 1K prompt,
  attention core + indexer 62% of a 32K chunk.   ILP: 2 chains give 1.56x, so D5-3's 3x estimate is cut to about 1.5x. Details:
  `docs/tt/deepseek-lab.md` D5. The owner asked to stop after this queue; nothing further launched.

## 2026-12-22: D5-v2 pivot approved (DeepSeek batch=1, full context, fast decode, 1->2->3->4); Phase 1 PASS
- **Owner (2026-12-22):** Qwen dropped from priority; DeepSeek V4.1-Flash (1017 / 1214) is top priority; #1 = batch=1, full
  context length, fast decode. Approved 4-phase pivot (1 FPU decode -> 2 full context 1M + sparse prefill + streaming cold -> 3
  fast decode CPU lane / dynamic swaps / DSpark -> 4 1214 / general GGUF packs), skipping scalar ILP (D5-3).
- **Phase 1 PASS (queue362 + d8c-judge, build `qld8c-323976ce`, commits `516abe5f`..`323976ce`):**
  - All unit checks PASS (4 chips, 0 bit_diffs vs FPU proxy): `mhc`, `pfmhc` (24.6 us/tok, 3.8x), `attn` (13/13 incl. 20K/70K),
    `pfattn` (6/6), `moe` (297 us, 3.9x), `pfmoe`.
  - Determinism **13/13**; **GSM8K-10 10/10**; CPU judge (`ds_compare` vs `ds_ref --weights device --act-quant off`): **5 hard /
    1,049** (1,034 exact, 10 near; bar <= 15); 0 AER, peak 66.6 C, 1,350 MHz.
  - Decode speed (1,350 MHz): 0-511 **53.4 ms (18.7 tok/s)**, 1K-4K **55.6 ms (18.0 tok/s, 2.95x vs D5-0 / 2.38x vs Build B)**,
    4K-32K **58.7 ms (17.0 tok/s, 2.71x / 2.30x)**; short prompts ~49-51 ms (~20 tok/s). CPU lane (`m5_lane_wait` 13.1 ms) is now
    the #1 decode bottleneck.
  - Bonus 4K prefill: `att_sel` **8.126 -> 0.261 s/chunk (31.1x)**, `mhc_pre` **13.42 -> 2.17 s/chunk (6.2x)**, chunk 67.0 -> 47.9 s.
  - Evidence: `<data>/probes/p1/ql/d8c`, `<data>/ref/ds/d8cjudge`; `docs/tt/deepseek-lab.md` "D5-v2 Phase 1". Next: Phase 2.
- **Phase 2 Wave 2A PASS (queue363, build `qld9a-ca1930b5d`, commit `ca1930b5d`):**
  - Direct-to-BF16 3-entry-LUT IQ2_XXS/IQ2_XS/IQ1_M decoders (`ds41_iqdec.h`), streaming 32-way union-gather sparse prefill
    (`ds41_pf_attn_core`), 3-way B2 / 4-way D2 strip-split cold MoE, Shell sort replacing the 163K row bitmap, 32-bit M5 `m5_down`
    + 32-helper `a5_merge` decode cleanups.
  - All 6 unit suites PASS (4 chips, **0 bit diffs**, 0 AER, peak 73.4 C, 1,350 MHz, 100.00% profile marked): `attn`, `pfattn`
    (20K cand 0.68 s), `moe` (218 us), `pfmoe`, `pfcold` (6/6 real pack blocks, ~5.5-6x faster). Decode `s13` **13/13 bit-identical**
    to Phase 1.
  - Prefill speed: `refactor` **9.5 s** (2.72x vs P1), `ttft-1k` **17.8 s** (2.20x vs B), `ttft-4k` **62.1 s** (2.23x vs B; cold
    MoE 29.6 -> **8.84 s/chunk** = 3.35x), **`ttft-32k` 567.7 s (9.46 min, 3.81x vs D4a; `att_core` 14.34 s/chunk, `att_sel` 1.26 s)**.
  - Decode speed (1,350 MHz): 0-511 **49.8 ms (20.1 tok/s)**, 1K-4K **53.4 ms (18.7 tok/s)**, 4K-32K **54.9 ms (18.2 tok/s)**,
    **32K+ (`ttft-32k`) 61.8 ms (16.2 tok/s)**; short `list` 47.4 ms (**21.1 tok/s**).
  - Evidence: `<data>/probes/p1/ql/d9a`; `docs/tt/deepseek-lab.md` "D5-v2 Phase 2 Wave 2A". Next: Wave 2B (256K -> 1M context +
    5 GB ping-pong cold streaming replacing 81.6 GB permanent pin).
- **Phase 2 Wave 2B PASS (queue364, build `qld9b-6b3bb4532`, commit `6b3bb4532`):**
  - Host-computed per-step (768 B) & chunk-relative (1.0 MB) RoPE, BF16 `ik_dram` (256 B/row), sorted `u32[2048]` candidate
    blocks (8 KB fixed to 1M+) + L1 running top-2048 (0 B `pf_cand_scr_`) + O(1) decode/prefill filters, dynamic resident expert
    trimming up to `1,048,576` context within 31.0 GiB/chip, 2-slot ping-pong layer-streaming cold staging (**81.6 GB → 4.73 GB**,
    17.2x reduction, 0.00 ms stall), C API & run-config cap raised to `1,048,576`.
  - All gates PASS (0 AER, peak 73.4 C, 1,350 MHz, 100.00% marked): `attn` (cand filter O(1): 20K 1,500 us / 70K 1,505 us,
    0 bit diffs), `pfkv` (4/4, 0 diffs), `pfattn` (6/6), `s13` **13/13 bit-identical** vs Phase 1, 32K `prof` **4/4 bit-identical**
    vs Wave 2A.
  - **Full 1,048,576 (1M) context smoke (`smoke1m`) PASS**: 3,201 MiB KV + prefill + 5,306 / 5,869 resident experts (90.4%) in
    **31,287 MiB/chip**, `1.258 GB/chip` staging, loaded in **92.4 s**, prefilled + decoded 32 coherent tokens at 59.4 ms/tok.
  - **32K+ decode**: `61.84 → 58.96 ms/tok (17.0 tok/s)` (`a3b_radix` 4.96 → 3.56 ms, `a3b_score` 2.95 → 2.03 ms); 0-511 **49.38 ms
    (20.3 tok/s)**, 4K-32K **54.36 ms (18.4 tok/s)**; 32K prefill `att_sel` 1.26 → 1.08 s/chunk (**33.84 s/chunk**).
  - Evidence: `<data>/probes/p1/ql/d9b`; `docs/tt/deepseek-lab.md` "D5-v2 Phase 2 Wave 2B". Next: `queue365` 32K/128K/256K needle
    gate + Phase 3 (CPU lane / dynamic swaps / DSpark).
- **Phase 2 Long-Context Needles PASS (queue365, `qld9b-6b3bb4532/libstrata_lab.so` via `strata-tt-engine`):**
  - **3 / 3 PASS** (exact 5-digit passkey): `needle-32k-50` **587.7 s (9.8 min) / 14.35 tok/s** (vs D4a 2,163 s / 5.49 tok/s),
    `needle-128k-50` **2,592.9 s (43.2 min, 10.26x vs D4a's 7.39 h!) / 13.24 tok/s (3.85x)**, **`needle-256k-50` (262,088 tok)
    5,685.5 s (94.8 min) / 11.40 tok/s**.
  - Ready `103-104 s`, **0 AER / 0 IOMMU**, peak 79.3 C, all 4 chips held **1,350 MHz median** across the full 256K run.
  - Evidence: `<data>/probes/p1/ql/d9c`; `docs/tt/deepseek-lab.md` "D5-v2 Phase 2 Long-Context Needle Gate". **Phase 2 complete.**
    Next: Phase 3 (CPU lane / dynamic swaps / device decode speedups).
- **Phase 3 Wave 3A PASS (queue366, build `qld10a-1689202c5`, commit `1689202c5`):**
  - Strata AVX-512 `iq512x_rows` + `q8k_quant_avx2` CPU lane (14-thread lock-free `seq_cst` spin pool, `j`-outer `phase_b`), 2 MiB
    pinned device-writable host mailbox on chip 0 (`pin_host_arena_rw` + PCIe read-fence), parallel Engram dequant, parallel
    `a2_root` (Helper 0 `kv_norm`, Helpers 1..16 16x `ix_wk`), 80-helper 16-slice FPU PV, fast `a3b_merge`, opt-in BF16 logits.
  - All gates PASS (0 AER, peak 72.8 C, 1,350 MHz, 100.00% marked): `attn` 13/13 (`ratio-2 kv+index pos 1` 1,272 → **434 us**,
    0 bit diffs), `moe`, `tail`; `s13` **13/13 bit-identical** vs Phase 1; 32K `prof` **4/4 bit-identical** vs Wave 2B.
  - **Decode speed (1,350 MHz)**: 0-511 **40.8 ms (24.5 tok/s)**, 1K-4K **43.6 ms (22.9 tok/s, 3.76x vs D5-0)**, 4K-32K
    **44.6 ms (22.4 tok/s, 3.57x)**, **32K+ 49.2 ms (20.3 tok/s, 3.70x vs D4a)**; short `fact` **40.5 ms (24.7 tok/s)**,
    `chat` 99.3 → **59.7 ms**. `m5_lane_wait` 14.59 → **9.34 ms** (mailbox x read 0.176 → **0.035 ms**), `a2_root` 5.25 →
    **2.31 ms**.
  - Evidence: `<data>/probes/p1/ql/d10a`; `docs/tt/deepseek-lab.md` "D5-v2 Phase 3 Wave 3A". Next: Wave 3B (dynamic LFU-decay
    expert swaps) -> Phase 4 (1214 / general GGUF packs).
- **Phase 3 Wave 3B & Phase 4 PASS (queue367 `qld10b-df6b930d0` & queue368 `qld10c-e618037cb`, commits `df6b930d0`, `e618037cb`):**
  - Dynamic LFU-decay resident expert swaps (`--adapt-every`/`--adapt-swaps`, C API forwarded, prefill cold table refresh),
    bit-exact AVX-512 `pack_bfp4_strip_avx512()` (0 / 737,280 bit diffs vs scalar, **14.9x** faster on 144 strips 109.2 -> 7.3 ms,
    accelerating both live swaps and `convert_ds41.py`), 4-chip parallel BAR4 WC `write_dram` (**62.10 -> 11.95 ms/swap**, **5.20x**),
    global gain-ranked anti-thrash LFU (`decay = 0.95`, hysteresis `1.5x + 2.0`).
  - General GGUF/1214 support: removed hardcoded 1017 ggml types/row sizes (`16/17/29`, 176 B embed, 144 B Engram) via
    `ds41_ggml_row_bytes()`, allowed Engram tensors inside main shards, added universal `TT_DS41_COLD_BFP4 = 0xFE` prefill staging
    (auto for any non-{16,17,29} ggml type, opt-in `--cold-bfp4`).
  - Gates (all PASS, 0 AER / 0 IOMMU, 1,350 MHz median, peak 64.2 C in queue368, 100.00% marked):
    - `static_s13` **13 / 13 bit-identical** vs Wave 3A (`fact`/`list` **40.2 ms = 24.9 tok/s**).
    - `adapt_gsm10` (`--adapt-every 32 --adapt-swaps 1`): **10 / 10 PASS** (gate >= 9/10), wall-clock average **42.1 ms/tok
      (23.7 tok/s)** including all 560 swaps, converging to **`gsm8k-005..008` 39.1 ms (25.6 tok/s)** and **`gsm8k-009` 37.2 ms
      (26.9 tok/s wall-clock, lane 9.6 ms)**!
    - `adapt_prof`: device decode beat static Wave 3A at 1K+ (**42.58 ms = 23.5 tok/s**) and 4K+ (**43.48 ms = 23.0 tok/s**,
      misses 61.9 -> **46.7 experts/tok**, `m5_lane_wait` 10.8 -> **8.10 ms**).
    - `bfp4_cold` (`--cold-bfp4`): `refactor` **64 / 64** & `ttft-1k` **64 / 64** exact match vs IQ, device helper busy time
      1.4-1.5x faster than IQ; AVX-512 `pack_bfp4_strip` cut `refactor` prefill **481.5 -> 83.0 s (5.80x faster)**, **64 / 64
      bit-identical** to scalar BFP4 and IQ.
  - Evidence: `<data>/probes/p1/ql/d10b`, `<data>/probes/p1/ql/d10c`; `docs/tt/deepseek-lab.md` "D5-v2 Phase 3 Wave 3B & Phase 4".
    **D5-v2 Phases 1-4 complete.**

## 2026-12-23: D5-v2 Speculative Decoding (Wave 2-1 & Wave 2-2 DSpark) and Serving Promotion PASS
- **Hardware & weights:** QuietBox 2 (2x p300c, 4 Blackhole chips, 1,350 MHz median), DeepSeek-V4.1-Flash-1017 ISTA-DASLab GSQ-RCO
  2.00 bpw pack (`ds41-bfp4e-bfp8d.ttq`, 5,869/15,360 resident BFP4 experts + 9,491 cold pack experts) + Unsloth DSpark drafter
  (`dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf`, 3 blocks, `T=5`, `sliding_window=128`, 128 MXFP4 experts top-3, Markov rank 256).
- **Wave 2-1 Multi-Token Verify + Rollback PASS (queue371, build `qld11c-2faf68089`, commit `2faf68089`):**
  - `OP_FORWARD_VERIFY` (`T=1..6`) + `OP_ROLLBACK`, `n_cmp` off-by-one fixed (`(pos_t + 1u) / ratio`).
  - Gates PASS (0 AER/IOMMU, 0 hangs, 1,350 MHz, peak 68.4 C, 100.00% profile marked): `ver_t4` (`T=4` oracle) **13 / 13
    bit-identical** vs `T=1` Wave 3A (13-prompt avg **26.2 tok/s**, `list` 34.5, `math` 33.4, `refactor` 30.9, `document` 27.7);
    `ver_t6_rb` (`T=6` forced mismatch + rollback every window) **13 / 13 bit-identical**; `ver_prof_t6` (`refactor` + LFU)
    **29.7 tok/s** (212/212 accept, LFU swap avg 12.00 ms).
  - Evidence: `<data>/probes/p1/ql/d11c`.
- **Wave 2-2 DSpark Speculative Drafter PASS (queue375, build `qld12d-f41284001`, commits `c4fd46b24`..`f41284001`):**
  - On-chip `OP_DSPARK_SEED (0x54)` + `OP_DSPARK_DRAFT (0x55)` with auto-taps in `OP_FORWARD`, `OP_FORWARD_VERIFY`, `OP_FORWARD_PF`;
    hybrid GDDR6 + pinned host DSpark experts (95/128 in GDDR6 at 4K decode, 36/128 at 32K prefill, 0 trunk expert trimming ->
    draft **9.4-10.3 ms/rnd**, 2.2x); `T`-parallel `a2_root` (**4.4 ms/win**, 3.3x); 64-byte-aligned `16*n_pv_blk` KV-shared
    multi-query verify attention (`a4_partials` **14.8-18.7 ms**, `a5_merge` **2.6 ms**, 7.0x).
  - Gates (0 AER/IOMMU, 0 hangs, 1,350 MHz, peak 67.0 C, 100.00% marked):
    - CPU Float32 DSpark oracle (`ds41_dspark_oracle.py`, 8 rounds, `--head`): **PASS** (`mean_cos=0.99733`, `min_cos=0.98509`,
      `mean_conf_diff=0.0080`, `drafts_agree=39/40 = 97.5%`).
    - `dspark_gsm10` (GSM8K-10, 512 new, `--dspark-conf 0.5 --adapt-every 32 --adapt-swaps 1`): **10 / 10 correct**, wall-clock
      average **28.4 tok/s (`35.2 ms/tok`)**, peaking at **`gsm8k-006` 35.6 tok/s** (4.90 tok/rnd, 85.4% accept), `gsm8k-009`
      **34.0 tok/s**, `gsm8k-008` **32.5 tok/s** (+20% avg / +32% peak over `T=1` + LFU).
    - `dspark_prof_lfu` (32K prefill + DSpark + LFU): `refactor` **27.1 tok/s** (88.3% acc, 4.40 tok/rnd), `ttft-1k` **21.2 tok/s**,
      `ttft-4k` **20.4 tok/s**.
    - `dspark_s13` vs `T=1` Wave 3A: 5/13 full streams bit-identical, 718/1,049 (68.4%) prefix match before benign 1-ULP `P*V`
      lane-shift tie-flips (0 corruption).
  - Evidence: `<data>/probes/p1/ql/d12d`.
- **DSpark Determinism & Serving Promotion PASS (queue376, build `qld13a-946135f49`, commit `946135f49`):**
  - Wired DSpark (`dspark_path`, `dspark_conf`, `dspark_cum`, `dspark_block`) and LFU (`adapt_every`, `adapt_swaps`) into
    `libstrata_lab.so` (`strata_lab.h`, `strata_lab_ds41.h`, `ds41_serve.h`), `engine_lab.py`, `engine_main.py`, and
    `make_ds41_run_config.py`; added SSE streaming + sampled check + `/metrics` reporting to `ds41_server_gsm8k.py`.
  - Gates (all PASS, 0 AER/IOMMU, 0 hangs, 1,350 MHz median, peak 67.8 C det2 / 65.0 C server):
    - **Repeated-run determinism (`dspark_det1` vs `dspark_det2`)**: **13 / 13 bit-identical** (and **13 / 13 bit-identical**
      cross-run vs `d12d/dspark_s13`).
    - **Unmodified Strata 0.2.13 HTTP Server E2E (`serve/server.py`, context 32K, `--prefill-min 192`, DSpark + LFU)**:
      ready in `109.1 s` (`30,953 MB/chip` GDDR6), SSE streaming **PASS**, sampled logits (`T=0.7`) **PASS**, **GSM8K-10 10 / 10
      correct**, `/metrics` decode throughput **25.9 tok/s average** (`1,426 tok / 55.08 s` decode, peaking at `gsm8k-006` **34.1
      tok/s**, `gsm8k-009` **30.7 tok/s**, `gsm8k-008` **28.3 tok/s**; wall-clock avg including short token-by-token prefill
      14.4 tok/s), `drafts_accepted = 1,060 / 1,441 (73.6%)`, graceful `SIGTERM` (`server_rc=0`, `chips_free_s=0.0 s`).
  - Evidence: `<data>/probes/p1/ql/d13a`. Next: **#4 (`D4b` multi-user batching, `R = 4`)** (or DeepSeek-V4.1-Flash-1214 once its
    GGUF pack is downloaded).
- **Short-Prompt TTFT Optimization & Measured `prefill_min` PASS (queue377, build `qld13b-b67d4f702`, commit `b67d4f702`):**
  - Replaced `T=1` short-prompt loop in `ds41_serve.h::prefill()` with `T=6` batched `verify_window(..., backup=false, head=false)`
    (no firmware change; `brisc_ds41_bm.bin` byte-identical).
  - Measured threshold sweep (`ds41_threshold.py`, static, 1,350 MHz, peak 66.2 C, 0 AER/IOMMU): `doc64` **4.74 s** (`T=6`) vs
    12.13 s (first-call `prefill_chunk`), `doc128` **5.04 s (25.4 tok/s)** vs 6.68 s (`T=6` 1.33x), `doc256` 8.91 s vs **7.38 s
    (34.7 tok/s)** (`prefill_chunk` wins), `doc384` **8.68 s (44.3 tok/s)**, `doc512` **10.35 s (49.5 tok/s)**, `doc768` **13.58 s
    (56.5 tok/s)**, `doc1024` **16.51 s (62.0 tok/s)** -> exact break-even **256 tokens (`kDefaultPrefillMin = 224`)**.
  - Unmodified Strata 0.2.13 HTTP Server E2E (`serve_gsm10`, 1,350 MHz, peak 64.3 C, 0 AER/IOMMU): **GSM8K-10 10 / 10**,
    SSE streaming **PASS**, sampled logits **PASS**, `prompt_ms` sum **46.69 s -> 30.28 s (1.54x faster TTFT)**, end-to-end
    HTTP wall-clock **14.4 -> 16.8 tok/s** (peak `gsm8k-008` **21.2 tok/s**, `gsm8k-009` **20.5 tok/s**), decode **24.7 tok/s**,
    `drafts_accepted = 1,073 / 1,496 (71.7%)`, `server_rc=0`, `chips_free_s=0.0 s`.
  - Evidence: `<data>/probes/p1/ql/d13b`. Next: **#4 (`D4b` multi-user batching, `R = 4`)** (plan mode).
- **Q-D D4b Multi-User Batching (`users = 1..4`) PASS (queue378, build `qld14a-d2e6e8e6b`, commit `d2e6e8e6b`):**
  - Generalized `OP_FORWARD_VERIFY` (`TT_DS41_VER_MULTI`, per-token `tok_pos[6]`/`tok_slot[6]`, Attention Step 4 `T_sub = 1` per
    distinct slot) and added `BmCmd::flags` slot offset (`ds41_patch_slot_kv`) to `OP_FORWARD` / `OP_FORWARD_PF` (`brisc_ds41_bm.bin`
    `153,260 B`, +1,544 B, 10.5 KB below 160 KB cap, 0 `fdiv`/`fsqrt`).
  - Wired contiguous `users x` KV allocation, `Engine::step_batch()`, DeepSeek 1..4 user `strata_lab_submit`/`cancel`/`step`
    scheduler, `engine_lab.py` `--parallel` plumbing, `make_ds41_run_config.py --parallel 1..4`, and `ds41_server_multi.py`.
  - Gates (all PASS, 0 AER/IOMMU, 0 hangs, 1,350 MHz median on all 4 chips, peak 67.5 C, 100.0% profile marked):
    - **`batch4_s13` (`B = 4`, continuous batching on `prompts13`) vs `B = 1` Wave 3A**: **13 / 13 bit-identical**!
    - **`batch4_s13_rep` repeated-run determinism**: **13 / 13 bit-identical**!
    - **`batch2_s13` (`B = 2`) vs `B = 1` Wave 3A**: **13 / 13 bit-identical**!
    - **Measured aggregate throughput (`prompts13`, static)**: `B = 1` **19.6 tok/s** (50.9 ms/rnd), `B = 2` **23.2-23.9 tok/s**
      (83.7-86.1 ms/rnd, 11.6-12.0 tok/s/user), `B = 3` **25.3-25.8 tok/s** (116.3-118.4 ms/rnd), `B = 4` **28.4-28.6 tok/s**
      (139.7-140.9 ms/rnd, 7.1-7.2 tok/s/user; up to **31.2 tok/s** effective on `fact`; `m5_lane_wait` = 46.4% of round).
    - **Unmodified Strata 0.2.13 HTTP Server E2E (`serve_multi4`, `"parallel": 4`, context 32K, LFU adapt)**: loaded in `103.6 s`
      (`105.1 s` HTTP ready, `30,518 MB/chip` GDDR6), **Phase A** (4 concurrent GSM8K) **4 / 4 correct** (`overlap=True`, 413 tok /
      31.28 s = 13.2 agg tok/s incl. all 4 prompts), **Phase B** (4 concurrent mixed: 2 greedy GSM8K + 1 SSE stream + 1 sampled
      `T=0.7`) **4 / 4 PASS** in 17.07 s (slot reuse + mixed sampling verified), **Phase C** (mid-stream cancel + recovery GSM8K
      `gsm8k-006`) **PASS** (`23.6 tok/s` solo decode), graceful `SIGTERM` (`server_rc=0`, `chips_free_s=0.0 s`, peak 63.3 C).
  - Evidence: `<data>/probes/p1/ql/d14a`. **Q-D D4b complete.**
- **2026-12-24 — Track A-1 (`Q-D D4c` Prefix Tiers + `SAVE`/`RESTORE` + `C3` Interleaved Prefill) & Track A-2 (Speed Wave 2 + Hybrid `D4b`+DSpark) PASS (queue379 `qld15a-0568f733a` & queue380 `qld15b-cc8dd36f3`, commits `dc7f99500`..`cc8dd36f3`):**
  - **Track A-3 prep (`dc7f99500`)**: Added backward-compatible mainline `llama.cpp --ple` GGUF schema support for
    `DeepSeek-V4.1-Flash-1214` in `tt/ref/ds_ref.py`, `tt/lab/convert/convert_ds41.py`, `ds41_engine.h`, and
    `tt/tests/test_ds1214_schema.py` (39/39 pytest PASS including real 1214 shard-1 header verification + synthetic byte-for-byte
    TTQ round-trip; `tokenizer-ds41-1214` generated cleanly). Background download `dl-ds1214` in progress.
  - **Track A-2 CPU Lane AVX-512 `IQ1_M` Overhaul (`b6960c3bb`, queue379 `qld15a-0568f733a`)**:
    - Replaced upstream `rows_m_nt`'s register-spilling `IQ1_M` path (167 vector stack ops) with `NT<=3` register-tiled / L1d-wide
      AVX-512 `ds41_iq1m_rows_nt` (0 ZMM spills for `NT<=4`), layer-shared `iq1m_pre`, `tok_count`-ordered 256-row `phase_a` with
      fused `q8k_quant_avx2`, and 64B-aligned `phase_b` (`_out/test-ds41-lane` 0 bit diffs across `nt=1..8`, `types 29/29` `T=6`
      window **2.803 -> 1.296 ms**, **2.16x faster**).
    - Silicon `batch4_s13` (`ds41-run --batch 4 --profile`, 1,350 MHz, peak 63.8 C, 0 AER/IOMMU): **13 / 13 bit-identical** vs
      Wave 3A; **`B = 4` agg 28.4 -> 29.5 tok/s** (`140.9 -> 135.6 ms/round`, `-5.3 ms/round`), `m5_lane_wait` **29.0 -> 25.0 ms
      (-13.8%, pos>=0)** / **25.3 -> 21.5 ms (-15.3%, pos>=512)**.
  - **Track A-1 + A-2 Serving Integration (`c7aab0ad5`, `0568f733a`, `cc8dd36f3`, queue380 `qld15b-cc8dd36f3`)**:
    - Implemented `ds41_prefix_tier.h` (4-chip striped save / parallel broadcast restore + read-back fence for replicated MQA KV/rings,
      0 GDDR6 cost: 1K=8.15 MiB, 4K=17.5 MiB, 32K=105 MiB, 128K=405 MiB; RAM LRU, `*.ds41pfx` SSD tier with `O_DIRECT` + `tmpfs`
      fallback, `DS41PFX1` `SAVE`/`RESTORE` session files with FNV-1a checksum), exact even-boundary snapshotting (`on_before_last`
      + `commit_tail`), `C3` interleaved prefill (`--lab-prefill-segment >= 2048 --lab-interleave-rounds 1..16`, zero firmware image
      switch), Hybrid `D4b` + DSpark (`users = 1..4` with per-slot 16 KB DSpark rings, `+68 B` firmware, lazy host tap ring during
      `B>=2` + auto-flush when `B==1`), zero-eviction `drop_record_cache()`, and 14-thread `lane_pool`-parallelized LFU swap
      `swap_expert_parallel()` (replacing a 15th spin-yielding `swap_thr_` that preempted `lane_pool` workers in queue379).
    - **Unmodified Strata 0.2.13 HTTP Server E2E (`serve_hybrid`, `"parallel": 4` + DSpark + parallel LFU + RAM prefix 1 GiB + `C3`
      `prefill_segment=2048 --interleave-rounds 2`, 1,350 MHz, peak 63.8 C, 0 AER/IOMMU)**:
      - Loaded in `105.0 s` (`106.1 s` HTTP ready, `30,957 MB/chip` GDDR6).
      - **Phase 0 (solo `B=1` DSpark on `parallel=4`)**: **4 / 4 GSM8K**, E2E avg **18.9 tok/s** / peak **23.4 tok/s** (decode
        **30.6 tok/s** on req 3, **31.3 tok/s** on recovery req 13).
      - **Phase A (`B=1 -> B=4 -> B=1` hybrid concurrent GSM8K)**: **4 / 4 GSM8K**, `overlap=True`, **543 tok / 24.33 s = 22.3 agg
        tok/s** E2E incl. prompts (3.0x faster than queue379's 77.96 s).
      - **Phase B (`C3` interleaved prefill)**: 6,199-token cold prefill (`pf_ttft=90.81 s`), active SSE decoder streamed **18 chunks
        during prefill** (`max_gap=30.7 s` vs 90.8 s stall, 3.0x lower stall).
      - **Phase C (multi-turn `D4c` RAM prefix reuse + cancel + recovery)**: `6,210 / 6,230` tokens reused -> **warm TTFT 0.69 s vs
        cold 90.81 s (131.61x speedup)**; 24 MiB 4-chip restore in **6 ms (4.0 GB/s)**, 220 MiB save in **44 ms (5.0 GB/s)**;
        cancel + recovery GSM8K PASS (`23.0 tok/s` E2E / `31.3 tok/s` decode), `server_rc=0`, `chips_free_s=0.0 s`.
    - **`D4c` Exact Prefix + SSD Spill + `SAVE`/`RESTORE` Gate (`ds41_prefix_gate.py`, DSpark ON, 1,350 MHz, peak 64.3 C, 0 AER/IOMMU)**:
      - **RAM hit (`L=2048+256` & `L=4096+256`)**: `RESUME == reused == L`, **64/64 & 37/37 tokens bit-exact** vs cold (`ttft 6.32 s`
        vs `29.39 s` / `6.34 s` vs `54.49 s`, 4.65x / 8.59x; decode 25.1 / 23.8 tok/s).
      - **SSD tier spill & reload (`RAM 40 MiB`, `SSD 256 MiB`, `*.ds41pfx`)**: `11 stored (212 ms)`, `2 read back (32 ms)`, `0 dropped`,
        `0 failed`, `L=2048+256` restored from SSD **64/64 bit-exact** vs cold (`ttft 6.38 s`), `keep.q38pfx` sentinel **untouched**.
      - **`SAVE` + fresh process `RESTORE` (`DS41PFX1`)**: `SAVED 4118 37654528 43.6 ms` (864 MB/s), fresh process `RESTORED 4118
        37654528 45.4 ms` (829 MB/s), `R2(4096+256)` **37/37 bit-exact vs cold** (`reused=4096`, `ttft 6.43 s`), `R3(4097+reply+256)`
        **37/37 bit-exact vs warm** (`reused=4118`, `ttft 6.34 s`, decode 27.4 tok/s, DSpark 87.9% accept).
  - Evidence: `<data>/probes/p1/ql/d15a`, `<data>/probes/p1/ql/d15b`. **Track A-1 & A-2 complete.** Next: Track A-3 (`DeepSeek-V4.1-Flash-1214` conversion & silicon gate once `dl-ds1214` completes).
- **2026-12-25 — Track A-3 (`DeepSeek-V4.1-Flash-1214`, mainline `--ple` GGUF + `dspark-MXFP4`) PASS (queue382 `qld16b-17844791d`, commit `17844791d`):**
  - **Artifacts & host verification**:
    - Downloaded `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` (5 `IQ2_XXS` shards + `Engram-IQ4_NL.gguf`, 233 GB;
      `ds_ref.py check` -> `ok: true, problems: []`) and `dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf` (8.0 GB, 78/78 matching
      tensors, `dflash.target_layers = [37, 38, 39]`).
    - Converted to `<data>/lab-weights/ds41-1214-2.00-plan5869-55face45/ds41-bfp4e-bfp8d.ttq` (`125,196,972,928 B`, `1,045`
      records); `convert_ds41.py check` **246 / 246 tensors bit-equal PASS**.
    - Fixed 0-tensor metadata-only GGUF split shard handling in `src/gguf.cpp` (`17844791d` + `test_gguf_zero_tensors` in
      `src/tests.cpp`, fixing `queue381` `qld16a` load failure on unaligned shard 1 `00001-of-00005.gguf`).
  - **4-chip QuietBox 2 Silicon Gate (`queue382`, `qld16b-17844791d`, 1,350 MHz median across all 4 chips, peak 66.6 C, 0/0/0 AER/IOMMU across all 8 transitions, 0 hangs)**:
    - **`ping`**: `PASS (4 chips, 8 leads + 112 helpers/chip)`.
    - **`dspark_det1` & `dspark_det2` (`ds41-run --dspark dspark-1214-MXFP4 --dspark-conf 0.5 --dspark-block 5`, `prompts13`)**:
      **13 / 13 bit-identical** repeated-run determinism (`1,140` tokens); DSpark loaded in `4.56-4.71 s` (`95/128 exp/blk` in
      GDDR6, `31,629 MB/chip`, `0.56 GB/chip` pinned); warm-cache `dspark_det2` **17.7-36.4 tok/s** (`code` **36.4 tok/s**,
      `json` **31.5 tok/s** at `97.3%` accept / `5.50 tok/rnd`, `refactor` **30.4 tok/s**, `math` **28.9 tok/s**, `fact`
      **25.6 tok/s**, `draft` `9.2-12.3 ms/rnd`).
    - **`batch4_s13` (`ds41-run --batch 4`, `prompts13`, `30,152 MB/chip`)**: `B = 1` **19.5 tok/s** (`51.3 ms/rnd`), `B = 3`
      **26.9 tok/s agg** (`111.7 ms/rnd`), `B = 4` **28.5 tok/s agg** (`140.3 ms/rnd`, `245` rounds, up to `30.8 tok/s` eff on `fact`).
    - **`serve_gsm10` (Unmodified Strata 0.2.13 HTTP server + `tokenizer-ds41-1214` + `1214 .ttq` + `dspark-MXFP4` + parallel LFU +
      RAM prefix 1 GiB, `30,953 MB/chip`)**: **GSM8K-10 10 / 10**, SSE streaming **PASS** (`"56"`, `0.504 s`), sampled `T=0.7`
      **PASS** (`"Hello!"`), decode **26.8 tok/s** avg (`1,469` tok / `54.82 s`, peak `gsm8k-006` **30.2 tok/s**, `gsm8k-005`
      **29.7 tok/s**, `gsm8k-009` **29.6 tok/s**), DSpark accept **`1,090 / 1,580 = 69.0%`**, prefix RAM `22` entries (`129 MiB`,
      `32 ms`), `server_rc=0`, `chips_free_s=0.0 s`.
    - **`serve_hybrid` (Unmodified Strata 0.2.13 HTTP server: `"parallel": 4` + `dspark-MXFP4` + parallel LFU + RAM prefix 1 GiB +
      `C3` `prefill_segment=2048 --interleave-rounds 2`, `30,957 -> 31,644 MB/chip`)**:
      - **Phase 0 (solo `B=1` DSpark on `parallel=4`)**: **4 / 4 GSM8K**, E2E `19.7` avg / `21.7` peak tok/s (**25.4-28.9 tok/s decode**).
      - **Phase A (`B=1 -> B=4 -> B=1` 4 concurrent GSM8K)**: **4 / 4 GSM8K**, `overlap=True`, **556 tok / 25.25 s = 22.0 agg tok/s E2E**.
      - **Phase B (`C3` interleaved prefill)**: 6,199-token cold prefill (`pf_ttft=93.87 s`), active SSE decoder streamed **18 chunks
        during prefill** (`max_gap=31.75 s` vs `93.87 s`, 3.0x lower stall).
      - **Phase C (`D4c` RAM prefix + cancel + recovery)**: `6,210 / 6,230` tokens reused -> **warm TTFT 0.73 s vs cold 93.87 s
        (128.59x speedup)**; 24 MiB 4-chip restore **`6 ms` (`4.0 GB/s`)**, 221 MiB save **`41 ms` (`5.4 GB/s`)**; cancel + recovery
        PASS (`gsm8k-008` `"45"` correct, `23.5 tok/s` E2E / **`31.0 tok/s` decode**, DSpark `223/283 = 78.8%` accept),
        `server_rc=0`, `chips_free_s=0.0 s`.
  - Evidence: `<data>/probes/p1/ql/d16b` (`qld16a` failure fixed in `17844791d`). **All Track A pillars (A-1, A-2, A-3) complete.**
- **2026-12-25 — DeepSeek-V4.1-Flash-1214 Speed Overhaul Phase S1 PASS (queue383 `qls1a` + queue384 `qls1b`):**
  - **Firmware & engine changes (`brisc_ds41_bm.elf` `154,696 B <= 162,816 B`, `brisc_ds41_bm_test.elf` `106,488 B`, 0 `fdiv/fsqrt`):**
    - **S1-1 Zero-DRAM L1-to-L1 Verify Attention (`ds41_verify.h`, `ds41_bm_fw.h`)**: `wq_b` fuses RoPE+BF16 directly into helpers `0..31`
      private L1 (`0x140000`, removing `v.q_scr_dram`), `4a` caches transposed K/V in `0x142000` (`VER_V_CACHE`), `4c` eliminates
      573,440 64-byte DRAM V reads via L1-to-L1 NoC reads + packs PV directly into `0x144000` (`VER_PV_OUT`, removing `v.o_scr_dram`),
      and `4d` doubles to 64 helpers reading `VER_PV_OUT` over L1 NoC into Root `wo_a` `X_ACT`.
    - **S1-2 Double-Buffered MoE (`ds41_verify.h`, `ds41_moe_math.h`)**: overlapped `slot_dram` read + Chip 0 `X_ACT` PCIe write during
      `M1`, registerized `ds41_route_from_scores`, removed dead 40 KB `h_ag` zeroing, 2-slot double-buffered `M3`, and 2-slot `W_STAGE`
      + 2-slot `VER_XH` (`0x137000`/`0x148000`) `wait_pack=false` overlapped `M5` (incl. `shdn` prefetch).
    - **S1-3 `mHC`, `a2_root`, `a3b`, `engram` (`ds41_verify.h`, `ds41_mhc_math.h`, `ds41_desc.h`)**: overlapped `ds41_mhc_owner_load`
      with registerized `ds41_mhc_owner_post`, registerized 4x4 `ds41_hc_split_sinkhorn`, direct owner->helper `0..T-1` mHC partials
      (`0x154000`), batched `2b` compressor + 64-helper 1-round `ix_wk`, T-batched `a3b` (`score_ver_dram` + T-parallel radix/merge,
      zero Shell sort), and 1-pass 2-half batched `ds41_ver_engram`.
    - **S1-4 Fast DSpark (`ds41_dspark_fw.h`, `ds41_engine.h`)**: 5-round KV-shared Zero-DRAM L1-to-L1 `ds41_dspark_attn`,
      double-buffered `ds41_dspark_moe` `M3`/`M5`, **BFP8 LoFi `markov_w2`** (`4,352 B/strip`), and **128/128 DSpark experts in GDDR6**
      (`dspark_mb = 2060 MiB`).
  - **4-chip QuietBox 2 Silicon Gates (`queue383` `qls1a` + `queue384` `qls1b`, 1,350 MHz median all 4 chips, peak 65.5 C, 0/0/0 AER/IOMMU):**
    - `ds41-bm-check --only mhc`: **3 / 3 PASS (`bit_diffs = 0`, 4 chips, `62.2 us`)**.
    - `batch4_s13` (`B=4`, `prompts13`): **13 / 13 bit-exact** vs `d16b/batch4_s13`, **33.0 tok/s agg** (`121.1 ms/rnd`, device-only `38.8 ms`).
    - `dspark_det1` & `dspark_det2` (`1214` MXFP4, `prompts13`): **13 / 13 bit-identical** determinism; **DSpark draft `3.8-4.0 ms/rnd`**
      (vs `10.4-17.7 ms`, **3.5x-4.5x faster**); `code` **44.5-45.4 tok/s** (**2.11x** vs `d16b`'s `21.1`, device-only `8.7 ms/tok = 115 tok/s`),
      `json` **35.8 tok/s** (device-only `7.6 ms/tok = 132 tok/s`), `math` **36.0 tok/s**, 13-prompt mean `20.5 -> 27.9 tok/s` (**1.37x**).
    - `dspark_prof` (`1214` MXFP4, `prompts-prof3` 386/1K/4K, `--max-ctx 33792`, `--profile`): `m5_down` `16.78 -> 4.88 ms` (**3.43x**;
      `3.44 ms` @ 4K), `a3b_merge` `4.59 -> 0.46 ms` (**9.95x**), `a3b_radix` `0.23 -> 0.026 ms` (**8.85x**), `engram` `1.87 -> 0.52 ms`
      (**3.58x**), `mhc_a+f` `15.12 -> 8.86 ms` (**1.71x**; `6.32 ms` @ 4K), `a4_partials` `24.05 -> 15.66 ms` (`13.30 ms` @ 4K),
      device-only verify `99.0 -> 62.9 ms/win` (`51.0 ms` @ 4K), `m5_lane_wait` = `56.8-72.2 ms` (**53-55% of total** -> Phase S2 target).
    - Unmodified Strata 0.2.13 HTTP server `serve_gsm10`: **10 / 10 GSM8K PASS**, SSE + sampled PASS, `server_rc=0`, `chips_free_s=0.0 s`.
  - Evidence: `<data>/probes/p1/ql/s1a`, `<data>/probes/p1/ql/s1b`. Next: **Phase S2** (on-chip `1.95 bpw` IQ residency -> `86%` resident -> `0 ms` CPU wait) + **Phase S1.5** (SFPU `4b`/`M3`, zero-root-zeroing `a4`, active-only `a3b` -> `~20 ms` device-only).
- **2026-12-25 — DeepSeek-V4.1-Flash-1214 Speed Overhaul Phase S2-Fast + S1.5 + S3 PASS (`qls2_s15`, `qls3_c2`, `qls3g`):**
  - **Firmware & engine changes (`brisc_ds41_bm.bin` `160,480 B <= 162,816 B`, `brisc_ds41_bm_test.bin` `113,124 B`, 0 `fdiv/fsqrt`):**
    - **Phase S2-Fast (`src/ds41_sfpu_iq.h`, `ds41_desc.h`, `ds41_engine.h`, `ds41_verify.h`, `ds41_moe.h`, `ds41_pf.h`)**:
      zero-division, zero-straddle 32-lane Tensix SFPU `Fast-SIQ` compressed weight format (`IQ1_M` 2-bit `2.50 bpw` `cos_w=0.999999`,
      `rel_y=0.0041`; `IQ2_XXS` 3-bit `3.25 bpw` `cos_w=0.999737`, `rel_y=0.0239`; `IQ2_XS` 3-bit `3.50 bpw` `cos_w=0.999736`,
      `rel_y=0.0243` — 4x-20x more accurate than Hot BFP4), full-replay `IQ1_M` unpack (slots `0..5, 6..11, 12..15, 27..31`, HiFi2
      `16..26` untouched), 2-tier on-device residency (`TT_DS41_SLOT_WARM = 0x4000`, `Ds41WarmDesc`) packing **`982` Hot BFP4 + `7,230`
      Warm SFPU-IQ = `8,212 / 15,360` experts resident** (`53.5%` vs `38%`) within `30,884 MiB/chip`, 112-helper load-balanced `M5a`
      Warm down + rotated `M3` Warm helper remainder.
    - **Phase S1.5 + S3-B Tensix SFPU Vectorization & Zero-Split Attention (`ds41_verify.h`, `ds41_bm_fw.h`)**:
      upgraded `TT_DS41_MAX_VER = 8u` (full `Row8` FPU, `+1024 B` batched CPU lane mailbox), 32-lane SFPU `mhc_post` + `mhc_pre`
      (round 1 `pre@h`/`ss`/`sx` + round 2 `xn = x*rx*w -> BF16`), 32-lane SFPU `a2_root` (`q_norm` 20 blks + `kv_norm` 8 blks),
      32-lane SFPU `4b` softmax + `4d` (`a5_merge` block sum + `* rden -> BF16`), zero-split `4p/4a/4b` (`Q` in dead `X_ACT` on single
      pass, `kSubCap = 0x5C000`, 2-pass `VER_V_CACHE`/`VER_PV_OUT` up to `n_tot <= 1024`), 10x parallel `a3b` `kQs` pack, `T`-parallel
      `M2` routing (`3.68 -> 0.90 ms`) + early `round_release` overlapping Root's PCIe mailbox handshake with `M3`.
    - **Phase S3-C Fast Device-DMA Expert Swap + Prefill-Warmed Cache + Lossless Verbatim Suffix (`brisc_ds41_bm.cpp`, `ds41_pf.h`,
      `ds41_engine.h`, `ds41_run.cpp`, `ds41_serve.h`)**: `TT_DS41_OP_WARM_SWAP` (`0x56`) 112-helper PCIe DMA swap from `32 MiB/chip`
      pinned staging (**`0.51-0.58 ms/swap`**, 20x faster than BAR4 WC `write_dram`), zero-contention `13+1` async background packer
      (`pack = 0.00 ms` critical-path stall), `[40][384]` prefill expert histogram (`pf_.hist`) warming prompt Cold experts into
      Warm/Hot GDDR6 right after prefill (only when `adapt_every > 0`, keeping `adapt_every = 0` static bit-exact), and lossless
      verbatim suffix lookup (`min_len = 6`, up to `T = 8`).
  - **4-chip QuietBox 2 Silicon Gates (`qls3_c2` + `qls3g`, 1,350 MHz median all 4 chips, peak 62.1 C, 0/0/0 AER/IOMMU, 0 trips):**
    - `ds41-bm-check --device --chips 4 --only sfpu_real`: **6 / 6 PASS** (`IQ1_M` 40L 20e `15.0 ms gu + 8.0 ms dn`, `IQ2_XXS` `13.0 + 7.0 ms`, `IQ2_XS` `13.3 + 7.1 ms`).
    - `prompts-prof3` (`qls3_c2`, `--max-ctx 33792`, `dspark-MXFP4`, `conf=0.55`, `cum=0.25`, `adapt_every=12`, `adapt_swaps=2`):
      - `refactor` (`386+256`): **`63.7 tok/s`** (`15.7 ms/tok`, `ver 73.4 ms/win`, `acc 87.1%`, `4.90 tok/rnd`, `draft 3.7 ms`, **1.95x** vs `qls1b` `32.6 tok/s`, **3.1x** vs `d16b`!).
      - `ttft-1k` (`1011+256`): **`40.8 tok/s`** (`ver 59.4 ms/win`, device-only **`39.0-48.9 ms/win`**; **1.62x** vs `qls1b` `25.2 tok/s`).
      - `ttft-4k` (`4091+256`): **`42.5 tok/s`** (`ver 69.3 ms/win`, device-only **`43.9-52.6 ms/win`**, `acc 76.6%`, `3.00 tok/rnd`; **1.61x** vs `qls1b` `26.4 tok/s`).
      - Stage reductions vs `qls1b`: `m5_lane_wait` `72.2 -> 11.3-17.4 ms` (**4.1x-6.4x**), `mhc_a+f` `8.86 -> 5.11-6.34 ms`, `a2_root` `6.35 -> 2.32-3.20 ms`, `a5_merge` `3.32 -> 1.15-1.55 ms`, `m2_route` `3.68 -> 0.69-1.03 ms`, async LFU swaps **`0.58 ms/swap`** (`pack 0.00, dma 0.58, slot 0.00`).
    - Unmodified Strata 0.2.13 HTTP server `serve_gsm10` (`qls3g`): **10 / 10 GSM8K PASS**, SSE streaming (`"56"`) + sampled (`"Hello!"`) PASS, **`35.4 tok/s` end-to-end avg** (`1,425 tok / 40.25 s`, peak `gsm8k-007` **`40.6 tok/s`**, **1.52x** vs `qls1b`'s `23.3 tok/s` E2E), `server_rc=0`, `chips_free_s=0.0 s`.
  - Evidence: `<data>/probes/p1/ql/s2_s15`, `<data>/probes/p1/ql/s3_c2`, `<data>/probes/p1/ql/s3g`.
