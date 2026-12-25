# Project state (as of 2026-12-24, night)

- **M0** done (tag `m0`). **M1** done on the Galaxy (tag `m1`, 2026-11-12) and verified on T2 QuietBox 2 (2026-12-02, stages A-E): unmodified Strata server -> `strata-tt-engine` -> 4 Blackhole chips (2x p300c in a ring, using the demo's public QuietBox 2 profile per ADR-017), Qwen3.8-Flash-Next (all 512 experts, BF4), G5 replay 96/96, G7 49/50, G8/G9 pass, G6 reported (top-1 87.37%, KL 0.142). Stage E (`docs/tt/host-t2.md`): 7.2 GB/s per-chip host read on Gen4 x4, read-only anon pins work, KMD pins not limited by `ulimit -l`. No new tags (owner, 2026-12-02: push small commits to `main` of the private repo).
- **Targets (owner, 2026-11-19 and 2026-12-01):** T2 = QuietBox 2 (4 Blackhole chips in one ring; Qwen3.8-Flash-Next first, then DeepSeek V4.1-Flash with a host tier); T1 = one p150a (Qwen, single chip, tiered experts, PCIe Gen5 x16). The Galaxy was only a dev machine and is no longer used.
- **Two T2 traps (fixed):** (1) with a translating IOMMU, tt-metal pins upload buffers >32 MB; pinning a private file mapping livelocked the kernel (only SIGKILL ends it) -> `TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0` always (`docs/incidents/2026-12-02.md`); all host-tier pins must use anonymous memory written by the process. (2) the engine's default CPUs came from inherited affinity -> now derived from online CPUs within the cgroup cpuset, excluding core 0 and its SMT sibling.
- **T2 thermal rule:** T2 has a broken fan. Measure speed under `tt/tools/thermal_log.py` (start <50 C for speed, <53 C for correctness, abort at 85 C).
- **P1 closed on the tt-metal stack (owner, 2026-12-06; `docs/tt/qwen-t2-results.md`):** final frozen serving config (`run-configs/t2-qwen-pack-resident-mtp-slabmoe-slabqsa-qsasplit-everyple-slabgr-grar-tsp-ring-costs-tail.json`, FABRIC_1D_RING, Q2_0 pack, resident-mtp K=1, slab prefill levers) reached prompt **3,747-3,774 / 5,542-5,561 / 5,758-5,800 tok/s** at 1K / 4K / 32K (passing the stop line 1,578 / 4,825 / 5,692 at every length), output **156-157 / 141-154 / 136-141 tok/s** (under 170; parked in `docs/tt/decode-output-parked.md`), Ref A' 11 hard / 22 near ties, G7 50/50. The column-split MoE (G1) missed its speed gate. This stack remains frozen (backed up at `probes/p1/pg-config.txt.pre-lab`) now that Q-L A4 switched `probes/p1/pg-config.txt` to `--backend lab`.
- **Focus from 2026-12-06/07 (owner): milestone Q-L (tt-lab base + Strata system techniques).**
  - Scope updates (2026-12-06): Strata packs (including expert-pruned Coders), batch > 1 in scope, and **CPU expert compute allowed** where measurements choose it (`CLAUDE.md` "Goal"). Order: Qwen3.8-Flash-Next first, then DeepSeek V4.1-Flash.
  - Evaluation (`docs/tt/ttlab-eval.md`, 2026-12-07): bare-metal C++20 tt-lab (`719936ff`, built from source with SFPI 7.76.0) measured 8,338 / 14,567 / ~10,570 HF tok/s prompt and 231 / 233 / 250 tok/s MTP-4 output (warm PLE) on its own RTN weights at 1,350 MHz, max 61.2 C, 0 AER, clean `tt-smi -r` back to tt-metal. Always run `tt-smi -r` when switching chips between tt-lab and tt-metal.
  - Adopted with gate A3 (owner, 2026-12-07): source vendored in `tt/lab/`; wrapped by C API (`_out/libstrata_lab.so`) behind `--backend lab` in `strata-tt-engine`; expert tier (Phase B) comes before multi-user work (Phase C).
- **Q-L Phase A status (2026-12-09 — A0-A4 PASSED):**
  - **A0 done:** in-tree build and device check.
  - **A1 done (`docs/tt/lab-convert.md`):** Strata pack -> `.ttq` converter (`tt/lab/convert/`), IQ4_NL PLE decoder, and `PleTableMemory` (`757f4c02`), which loads the 28.8 GB (26.82 GiB) PLE table once at open into read-only `MADV_HUGEPAGE` anonymous RAM (fixing cold page-cache stalls that dropped 1K decode from 209 to 151 tok/s). Q2_0 pack converted (`lab-weights/q2_0-99f2c6a2f433`).
  - **A2 done (`docs/tt/lab-engine-shell.md`):** C API + `--backend lab` (`tt/engine/engine_lab.py`), `TtqReadAhead` (64 MiB `pread`, cutting cold open to 78.3 s), `records_replay.py`, and `lab_streams.py`.
  - **A3 PASSES (2026-12-09, queue257; `docs/tt/qwen-lab-precision.md`):** after initial A3 failure (`queue246`: 23 hard, `json` failed at token 0, 4K output -8.2%), diagnosis and CPU rounding emulation (`tt/ref/lab_emu.py`) traced the gap to tt-lab's serving format defaults (BFP8 LoFi router, BFP4 shared expert) and LoFi dense matmuls. Adding opt-in serving dense BFP8 HiFi2 (`STRATA_LAB_DEC_HIFI2` / `--lab-decode-hifi2`, covering every dense BFP8 matvec on `batch_mtp` and Track 1 `decode`, with test ops split out of serving `batch_mtp`; commits `4af0df5d`, `c5cacb7d`) passed every gate with `--lab-mtp 4 --lab-router-fmt bf16 --lab-shexp-fmt bfp8 --lab-decode-hifi2` at 131K, 1,350 MHz, 0 AER, max 62.1 C:
    - Bit-off parity: 13/13 identical to the previous library; determinism 13/13 on `--repeat 2`.
    - Ref A': **11 hard mismatches** (`<= 15`), 20 near ties, 1,079/1,110 exact, `json` 96/96; records (`ref/pack-q2_0-lab-bm-mtp4-bf16rtr-bfp8sh-hifi2-greedy-records.jsonl`) verified 13/13 on start-up replay in a fresh process.
    - G7 (GSM8K-50): **49/50** (`>= 49/50`).
    - Speed (2 runs each, 256 greedy tokens, same flags on both weights): 1K **8,035 / 233.2** tok/s (+0.3% / +0.2% vs own), 4K **14,139 / 268.8** tok/s (-0.2% / +9.9%), 32K **12,387 / 228.9** tok/s (-0.2% / -4.1%). Passes the stop line and within-5% bar at every length.
    - tt-metal serving smoke back after `tt-smi -r`: 13/13 replay ok.
  - **Stage 1 prep landed on `main` (2026-12-09, through `4632d4cb`):** B1 slot tables committed (`a1972ae7`), `arm_shard0_reset_on_close()` on silicon + IQ2_XS/IQ3_XXS/IQ3_S dequant wired (`de6de903`), protocol `top_k` unclamped for lab + lab penalties forwarded + 6 HTTP server E2E lab tests (`c04fde68`), `make_run_config.py --backend lab` (`f5d0d0f7`, `4632d4cb`).
  - **A4 PASSES (2026-12-09, `queue258`; `docs/tt/qwen-lab-results.md`):** unmodified Strata server end-to-end with `--backend lab` (MTP-4 + B1 slot tables) passed every gate and switched `probes/p1/pg-config.txt` to `--backend lab`: 1K/4K/32K/128K speed **8,026 / 14,114 / 12,364 / 10,773** prompt and **232.8 / 268.4 / 228.5 / 227.7** output tok/s, **262K** smoke PASS at **24,193 MiB/chip**, G9 `server_e2e` PASS, B1 **4,704/4,704** read-back PASS, peak **63.2 C**, **0 AER**.
- **Q-L Phase B measurements and groundwork (`docs/tt/expert-tier-lab.md`):**
  - **B0 (2026-12-07, queue244):** 4-chip simultaneous device pull of pinned anonymous host RAM measured **28.65 GB/s** (7.16 GB/s a chip, 91% of Gen4 x4; 1 core with >= 2 reads in flight saturates a chip; 2 MiB THP low window, 0 AER).
  - **Large pins (§1.7, 2026-12-07, queue248):** stepwise 1 -> 4 -> 16 GiB on 1 chip, then **4 x 16 GiB (64 GiB total)** read-only anonymous `MADV_HUGEPAGE` pins above 4 GiB IOVA verified 0 errors at **28.64 GB/s**, 0 AER; 4-chip quarter-expert fetch (691,200 B/chip) took 108-109 us host wall.
  - **B1 (`a1972ae7`, device-passed queue247):** per-layer two-generation `uint16_t[512]` expert slot tables across `decode`, `batch_mtp`, and `prefill` (identity and permuted layouts bit-equal, >= 98% speed, 0 AER).
  - **B2 PASSES (`ff19b610`, `6a2b297c`, `dce47536`, `80070286`; queue260, 2026-12-09):** 48-layer backbone pinned read-only in anonymous host RAM (`4 x 15.82 GiB = 63.28 GiB`, MTP L48 100% resident in GDDR6), Direct-to-L1 PCIe pulls (0 extra DRAM staging), Chip 0 compact route log / prefill hist, STRP v1 + Strata LFU-decay 2-gen swaps (`~0.135 ms/swap`), bounded `.ttq` page cache + `/proc/buddyinfo` THP guard (`PSI 0.00%`). B0 P2P+pull check (`P2P-0/1/2` 256/256 bit-exact, `+0.065 ms` under 7.16 GB/s stress), 13/13 bit-identical across `100/75/50/38%` (MTP-4 + Track 1 50%, 1.45M `VERIFY_SWAPS` read-backs 0 err), 4K output `267.8 / 220.5 / 137.9 / 99.0 tok/s` (vs 79.0 static at 38%, +25.3% LFU lift; saving 15.3 / 31.1 / 38.7 GiB cluster GDDR6), peak 61.7 C, 0 AER.
  - **B3-0 (§4, 2026-12-07, queue245):** resident expert costs ~1.24 us on device; R=5 MoE window is ~71 us/layer (~31 unique experts/layer); concurrent 4-chip pulls + Qwen Q2_0 CPU lane reach ~48 GB/s total DDR5 (CPU lane -33% from 32.3 to 21.8 GB/s; pulls -7 to -11%).
  - **B1b PASSES (`848d563c`..`5229d085`; queue261 + queue265, 2026-12-10; `docs/tt/expert-tier-lab.md` §3):** runtime routed-expert count E (64..512, step 64) and top-k K (1..10) per layer via `moe_ek` in decode / batch_mtp / prefill + TRISC, loaders, host tier, requant and converter (`TT_Q38_TOP_K_OVERRIDE`, `.ttq` header reserved[7:0] = K). Synthetic E/K MoE checks dec 11/11, bm 35/35, pf 10/10; (512,10) 13/13 bit-identical (identity, permuted, 38% host tier, Track 1); K=8 smoke pass; speed 100.0% of B2. B3 CPU expert lane landed (`849edb03`, opt-in `TT_Q38_CPU_LANE=1`; forced-lane plumbing G7 49/50, Ref A' 14; +9-26% output tok/s at 50/38% budgets with 2 CPU experts/layer; `docs/tt/expert-tier-lab.md` §7); batch_mtp now 544 B free (was 2,200 B after B3 step 0 (queue272, 2026-12-11: pull stress opt-in via `make.py --env TT_BM_PULL_STRESS=1`, math helpers out of line; 13/13 bit-equal, speed 99.9%)). The prefill bench check's route factor (0.90-1.11) was the bench's own blind spot (identical expert bytes, no sharded-router merge); the serving prefill MoE layer itself pairs every route with its own weight (`qwen38-pf-check --only moe-full`, queue271 9/9, 2026-12-11; `docs/tt/expert-tier-lab.md` §3.3). Device fact: a BFP4 nibble 0x8 (sign-only zero) decodes as inf; packers must write 0x0.
  - **B3 closed (owner, 2026-12-11):** CPU lane with N CPU experts a layer by budget (>= 75% -> lane off, 50-74% -> 2, < 50% -> 1; `17f3a08e`). Parallel p3 writers hung and were dropped (`docs/incidents/2026-12-11.md`, root cause open).
  - **B4 closed as measured (owner, 2026-12-11; `docs/tt/qwen-lab-results.md` §6):** IQ3_S and the 256-expert Coder (`experts=256(mtp=512)`) run, stream bit-identically, G7 50/50 each, speed at Q2_0's; Ref A' hard 22 / 30 (> 15) is BFP4 expert precision, not a bug (queue285 moe-full E=256 K=10 13/13; `tt/ref/lab_emu.py` reproduces it; all-layer BFP8 experts emulate to 5 / 6). BFP8 routed experts remain an option (Coder fits, IQ3_S needs the host tier).
- **Q-L Phase C (`docs/tt/qwen-lab-results.md` §7-9):**
  - **C1 PASS (2026-12-12):** multi/rid engine protocol, up to 8 users, GDDR6 prefix cache; serving default (owner) 4 users x 131K with the prefix cache; 1K throughput 230 / 317 / 407 / 516 tok/s for 1 / 2 / 4 / 8 clients. Batch rows are deterministic per schedule but not position-free (tt-lab's own; no quality cost).
  - **C2 PASS (2026-12-12):** host-RAM prefix tier (64 GiB) and SSD tier (256 GiB, `*.q38pfx`, model/layout fingerprint); 127K first token GDDR6 0.19 s / RAM 0.47 s / SSD 2.43 s / cold 11.7 s; SAVE/RESTORE session files (one-user engines). Both tiers on in the serving default (owner, 2026-12-13).
  - **C3 PASS (2026-12-13, queue304):** decode rounds for the other users between a long prompt's 8,192-token Track 3 segments (`--lab-prefill-segment`, `--lab-interleave-rounds`; off by default); the decoding users' largest gap 0.71 s at 32K and 0.87 s at 127K (from 2.55 / 11.5 s), the long prompt 1.04x slower and exact. On in the serving default from 2026-12-13 (owner; smoke queue305 PASS, pg-config `...-p4-pfx-tiers-c3.json`).
- **Q-L U (tt-lab upstream intake, `docs/tt/ttlab-upstream-2026-12.md` "Taken"):**
  - **U1 accepted (owner, 2026-12-14):** FENCE_L1 drain at 259 firmware sites (-0.87% output speed, the only cost), no host FP contraction (bytes identical), BAR read fences, ERISC1 NIU FIFOs off, ARC L1 scratch kept, Ethernet ring retry. In serving since 2026-12-14 (smoke queue309). The async-slot3 dec-check failure was a check bug present since tt-lab 719936f (fixed in 733e3f9a; every dec-check suite passes).
  - **U2 closed (owner, 2026-12-14):** U2-0 probe (queue313): the flash tail is 2.5% of 32K / 3.0% of 128K prefill at best, so no KV split; U2-2 and other prefill items left as candidates.
  - **Next (owner, 2026-12-14):** DeepSeek V4.1-Flash on T2 (its own plan, plan mode); T1 not yet scheduled.
- **Q-D: DeepSeek V4.1-Flash on T2 from Strata's 2.00 set (`docs/tt/deepseek-lab.md`):**
  - D0/D1: CPU reference `tt/ref/ds_ref.py` (GSM8K-10 10/10). D2 (owner, 2026-12-15): path A = 5,869 BFP4 experts resident (Strata's
    profile), misses on the host CPU lane from the pack's IQ codes, Engram rows read from the SSD.
  - D3 plan (owner, 2026-12-15, `<data>/handoff/2026-12-15/ds-d3-plan.md`): decode and prefill images; gates hard <= 15 against ds_ref
    `--weights device --resident plan --act-quant off`, GSM8K-10 >= 9, repeat runs bit-identical.
  - **Gate D3a PASS (2026-12-16, queue328):** decode engine (`brisc_ds41_bm`, `tt-lab ds41-run`): 6 hard / 1,052, GSM8K-10 10/10,
    bit-identical; 9.2-9.7 tok/s at batch 1 with the prompt fed through decode.
  - **D3-5a (owner, 2026-12-16):** cold experts in prefill decoded on Tensix from IQ codes pulled per prompt (CPU lane for short prompts);
    the cold codes pinned, 81.6 GB (~20.4 GB a chip), after a stepwise probe.
  - **Gate D3b PASS (2026-12-16, queue350 + d3b-judge):** prefill as ops of the decode image (FORWARD_PF, chunks of 2,048, cold
    experts decoded on the helpers from the pinned arenas, the indexer's selection past 512 rows): 7 hard / 1,053, GSM8K-10 10/10,
    bit-identical. Prefill is slow (13.5 s at ~20 tokens, 180-198 s at 2,119; cold-expert decode and scalar indexer dominate).
    Lessons: systemd-oomd kills the session scope on host-RAM pressure (queues run in their own `systemd-run --user --scope`);
    drop page cache after big loads. TTFT 1K 43 s / 4K 146 s / 32K 2,305 s (reported).
  - **Owner (2026-12-17):** D4a next (one-user serving through the 0.2.13 server, context to 131K); D4b batched R = 4; D4c
    prefix/tiers; D5 speed. Upstream Strata removed DeepSeek after 0.2.13 (our pin, kept on purpose; 0.2.33 = reference only).
    DeepSeek-V4.1-Flash-1214 has 1017's architecture; switch once ISTA-DASLab publishes a 1214 GSQ-RCO pack.
  - **D4a done (2026-12-17):** the unmodified 0.2.13 server serves DeepSeek to one user at context 131,072 (C API v4 picks the
    model from the weights dir). Gate PASS: records 4 hard / 1,060 (replayed 13/13 at start), GSM8K-10 through the server 10/10,
    needles 32K x3 + 128K right, client hang-up cancels. TTFT 1K 42 s, 32K 36 min, 128K 7.4 h (chip 1 throttled); decode 9.7 tok/s
    near 300 positions, 6.0 at 1.1K. Next: the owner picks the order of D4b / D4c / D5.
  - **D5 (speed), owner 2026-12-19:** before D4b / D4c; bar set after the profile; arithmetic-changing levers allowed if judged.
    queue359 PASS: profile (D5-0), radix merge (D5-1: decode at 1K-4K positions 164 -> 132 ms a token), lane pool (D5-2).
  - **D5-v2 pivot (owner, 2026-12-22):** Qwen dropped from priority; DeepSeek V4.1-Flash (1017 / 1214) is top priority; #1 =
    batch=1, full context length, fast decode. Order: 1 (FPU decode) -> 2 (full context 1M + sparse prefill + streaming cold) ->
    3 (CPU lane / dynamic swaps / DSpark) -> 4 (1214 / general GGUF packs).
  - **D5-v2 Phase 1 PASS (2026-12-22, queue362 + d8c-judge, build `qld8c-323976ce`):** D5-2 device MoE + FPU MQA attention +
    FPU decode & prefill indexer + FPU mHC + parallel wo_b repack. All unit checks PASS (0 bit diffs), determinism 13/13,
    GSM8K-10 **10/10**, judge **5 hard / 1,049** (<= 15), 0 AER, 66.6 C, 1,350 MHz. Decode: 0-511 **53.4 ms (18.7 tok/s)**,
    1K-4K **55.6 ms (18.0 tok/s, 2.95x vs D5-0)**, 4K-32K **58.7 ms (17.0 tok/s, 2.71x)**; short prompts ~49-51 ms (~20 tok/s).
    Bonus 4K prefill: `att_sel` 8.13 -> 0.26 s/chunk (31.1x), `mhc_pre` 13.42 -> 2.17 s/chunk (6.2x).
  - **D5-v2 Phase 2 Wave 2A PASS (2026-12-22, queue363, build `qld9a-ca1930b5d`):** direct-to-BF16 IQ decoders, union-gather
    prefill attention, 3-way B2 / 4-way D2 strip-split cold MoE, Shell sort row sorting, M5/a5 decode cleanups. 6/6 unit suites
    PASS (0 bit diffs), `s13` 13/13 bit-identical to Phase 1, 0 AER, peak 73.4 C, 1,350 MHz. Prefill: 4K **62.1 s** (cold MoE
    3.35x -> 8.84 s/chunk), **32K 567.7 s (9.46 min, 3.81x vs D4a)**. Decode: 0-511 **49.8 ms (20.1 tok/s)**, 4K-32K **54.9 ms
    (18.2 tok/s)**, 32K+ **61.8 ms (16.2 tok/s)**.
  - **D5-v2 Phase 2 Wave 2B PASS (2026-12-22, queue364, build `qld9b-6b3bb4532`):** host-computed chunk/step RoPE (1 MB fixed),
    BF16 `ik` (256 B/row), sorted `u32[2048]` candidate blocks + L1 running top-2048 (0 B `pf_cand_scr_`) + O(1) filters (20K
    1,500 us / 70K 1,505 us), dynamic resident trimming to **1,048,576 (1M)** context, **4.73 GB** ping-pong cold staging
    (replacing 81.6 GB permanent pin, 0.00 ms stall). All units PASS (0 diffs), `s13` 13/13, 32K `prof` 4/4 bit-identical vs 2A,
    **1M smoke PASS** (5,306 res experts in 31,287 MiB/chip, loaded 92.4 s, 0 AER). Decode 0-511 **49.4 ms (20.3 tok/s)**, 4K-32K
    **54.4 ms (18.4 tok/s)**, **32K+ 59.0 ms (17.0 tok/s)**.
  - **D5-v2 Phase 2 Needles PASS (2026-12-22, queue365, `qld9b-6b3bb4532/libstrata_lab.so`):** **3 / 3 PASS** (`needle-32k-50`
    587.7 s / 14.35 tok/s; `needle-128k-50` **2,592.9 s = 43.2 min (10.26x vs D4a's 7.39 h)** / 13.24 tok/s; **`needle-256k-50`
    (262,088 tok) 5,685.5 s = 94.8 min / 11.40 tok/s**), 0 AER, peak 79.3 C, 1,350 MHz median. **Phase 2 complete.**
  - **D5-v2 Phase 3 Wave 3A PASS (2026-12-22, queue366, build `qld10a-1689202c5`):** AVX-512 `iq512x_rows` + `q8k_quant_avx2`
    CPU lane (14t lock-free spin pool), 2 MiB pinned host RAM mailbox on chip 0 (`pin_host_arena_rw`), parallel Engram dequant,
    parallel `a2_root` (16x `ix_wk` + Helper 0 `kv_norm`), 80-helper PV, fast `a3b_merge`, opt-in BF16 logits. All units PASS
    (0 diffs), `s13` 13/13, 32K `prof` 4/4 bit-identical, 0 AER, peak 72.8 C, 1,350 MHz. **Decode**: 0-511 **40.8 ms (24.5 tok/s)**,
    1K-4K **43.6 ms (22.9 tok/s, 3.76x vs D5-0)**, 4K-32K **44.6 ms (22.4 tok/s, 3.57x)**, **32K+ 49.2 ms (20.3 tok/s, 3.70x)**;
    short `fact` **40.5 ms (24.7 tok/s)**.
  - **D5-v2 Phase 3 Wave 3B & Phase 4 PASS (2026-12-23, queue367 `qld10b-df6b930d0` & queue368 `qld10c-e618037cb`):** dynamic
    LFU-decay resident expert swaps (`--adapt-every`/`--adapt-swaps`, C API forwarded, prefill cold table refresh), bit-exact
    AVX-512 `pack_bfp4_strip_avx512` (14.9x faster, 0 bit diffs), 4-chip parallel BAR4 WC swap DRAM upload (**62.10 -> 11.95 ms/swap**,
    5.20x), global gain-ranked anti-thrash LFU (`decay = 0.95`, hysteresis `1.5x + 2.0`), plus general GGUF/1214 support
    (`ds41_ggml_row_bytes()`, integrated Engram shards, universal `TT_DS41_COLD_BFP4 = 0xFE` prefill). All PASS, 0 AER, 1,350 MHz,
    peak 64.2 C: `static_s13` **13/13** (`fact`/`list` **40.2 ms = 24.9 tok/s**), `adapt_gsm10` **10/10** wall avg **42.1 ms/tok
    (23.7 tok/s)** converging to **`gsm8k-009` 37.2 ms (26.9 tok/s wall-clock, lane 9.6 ms)**, `adapt_prof` 1K+ **42.58 ms (23.5 tok/s)**
    & 4K+ **43.48 ms (23.0 tok/s)**, `bfp4_cold_ref` **64/64 exact** (481.5 -> **83.0 s**, 5.80x). **Phases 1-4 complete.**
  - **D5-v2 Speculative Decoding (Wave 2-1 & Wave 2-2 DSpark) PASS (2026-12-23, queue371 `qld11c`, queue375 `qld12d`, queue376 `qld13a`):**
    `OP_FORWARD_VERIFY` (`T=1..6`) + `OP_ROLLBACK` (13/13 bit-identical vs Wave 3A, 29.7 tok/s oracle+LFU); on-chip DSpark drafter
    (`OP_DSPARK_SEED`/`OP_DSPARK_DRAFT`, 3 blocks, `T=5`, hybrid GDDR6/pinned experts -> 9.4-10.3 ms/rnd, `T`-parallel `a2_root`,
    64B-aligned KV-shared multi-query verify attention): CPU float32 oracle PASS (`mean_cos=0.99733`, 39/40 drafts), repeated-run
    determinism **13/13 bit-identical**, **GSM8K-10 10/10** at **28.4 tok/s wall avg / 35.6 tok/s peak** (`gsm8k-006`, 85.4% accept),
    0 AER, 1,350 MHz, peak 67.8 C.
  - **Serving Promotion & Short-Prompt TTFT PASS (2026-12-23, queue376 `qld13a`, queue377 `qld13b`):** DSpark + LFU wired into
    `libstrata_lab.so` / `engine_lab.py` / `make_ds41_run_config.py`; short-prompt prefill batched via `T=6` `verify_window(head=false)`
    with measured break-even **256 tok (`kDefaultPrefillMin = 224`)**. Unmodified Strata 0.2.13 HTTP Server E2E: **GSM8K-10 10/10**,
    SSE streaming + sampled logits PASS, `prompt_ms` sum **46.69 -> 30.28 s (1.54x faster)**, decode **24.7-25.9 tok/s avg / 34.1 peak**,
    HTTP wall avg **16.8 tok/s** (peak 21.2 tok/s), `drafts_accepted = 71.7-73.6%`, `server_rc=0`, `chips_free_s=0.0 s`, 0 AER.
  - **Q-D D4b Multi-User Batching (`users = 1..4`) PASS (2026-12-23, queue378 `qld14a-d2e6e8e6b`):** `TT_DS41_VER_MULTI` + slot KV offsets
    (`brisc_ds41_bm.bin` `153,260 B`), `Engine::step_batch()`, DeepSeek 1..4 user `submit`/`cancel`/`step`, `--parallel 1..4`.
    **`B = 4` & `B = 2` 13/13 bit-identical** vs `B = 1` Wave 3A, **13/13 repeated-run determinism**, static agg throughput
    **19.6 / 23.9 / 25.8 / 28.6 tok/s** (`B = 1 / 2 / 3 / 4`, up to 31.2 tok/s eff); unmodified Strata 0.2.13 HTTP Server `"parallel": 4`
    E2E PASS (4 concurrent GSM8K 4/4 `overlap=True`, 4 mixed greedy/SSE/sampled 4/4, mid-stream cancel + recovery PASS, `server_rc=0`,
    `chips_free_s=0.0 s`, 0 AER, 1,350 MHz, peak 67.5 C).
  - **Track A-1 (`Q-D D4c` Prefix Tiers + `SAVE`/`RESTORE` + `C3` Interleave) & Track A-2 (AVX-512 `IQ1_M` + Parallel LFU + Hybrid `D4b`+DSpark) PASS (2026-12-24, queue379 `qld15a-0568f733a` & queue380 `qld15b-cc8dd36f3`):**
    - Spill-free AVX-512 `ds41_iq1m_rows_nt` + fused `phase_a`/`quant_h` (`_out/test-ds41-lane` 0 diffs, `IQ1_M` `T=6` **2.16x faster**);
      silicon `batch4_s13` **13/13 bit-identical** vs Wave 3A, `B=4` **29.5 tok/s agg** (`135.6 ms/rnd`, `m5_lane_wait` -13.8 to -15.3%).
    - `ds41_prefix_tier.h` (0 GDDR6 cost: 1K=8.15 MiB, 32K=105 MiB, 128K=405 MiB; RAM LRU, `*.ds41pfx` SSD tier, `DS41PFX1` `SAVE`/`RESTORE`,
      exact even-boundary snapshots), `C3` `--lab-prefill-segment >= 2048`, Hybrid `users=1..4` + DSpark (`+68 B` firmware), 14-thread
      `lane_pool`-parallelized LFU swap (`swap_expert_parallel()`).
    - Unmodified Strata 0.2.13 HTTP Server (`serve_hybrid`, `"parallel": 4` + DSpark + parallel LFU + RAM prefix 1 GiB + `C3` `prefill_segment=2048`):
      Phase 0 solo B=1 DSpark 4/4 (30.6-31.3 tok/s decode, 23.4 peak E2E), Phase A B=4 4/4 (`22.3 agg tok/s` E2E, `overlap=True`),
      Phase B `C3` 18 SSE chunks streamed during 6.2K prefill (`max_gap=30.7 s` vs 90.8 s), Phase C multi-turn `6,210/6,230` reused
      (**warm TTFT 0.69 s vs cold 90.81 s = 131.6x**; 24 MiB 4-chip restore 6 ms), `server_rc=0`, `chips_free_s=0.0 s`, 0 AER, peak 63.8 C.
    - `ds41_prefix_gate.py` (DSpark ON): RAM hit (`L=2048,4096`) **64/64 & 37/37 bit-exact**, SSD spill/reload (`11 stored`, `2 loaded`,
      `keep.q38pfx` untouched) **64/64 bit-exact**, `SAVE` + fresh process `RESTORE` (`DS41PFX1`, 43.6 / 45.4 ms) **37/37 bit-exact**
      vs cold & warm, 0 AER, 1,350 MHz, peak 64.3 C.
    - **Track A-3 (`DeepSeek-V4.1-Flash-1214`, mainline `--ple` GGUF + `dspark-MXFP4`) PASS (2026-12-25, queue382 `qld16b-17844791d`):**
      converted `1214` GSQ-RCO `IQ2_XXS` + `Engram-IQ4_NL` (`ds41-bfp4e-bfp8d.ttq`, `246/246` tensors bit-equal PASS) and fixed
      unaligned 0-tensor metadata-only shard handling in `src/gguf.cpp` (`17844791d`). Silicon gate (4 chips, 1,350 MHz median,
      peak 66.6 C, 0 AER/IOMMU): `dspark-MXFP4` determinism **13/13 bit-identical** (17.7-36.4 tok/s warm, `code` 36.4, `json`
      31.5 @ 97.3% accept), `batch4_s13` **28.5 tok/s agg** (`140.3 ms/rnd`), unmodified Strata 0.2.13 HTTP server `serve_gsm10`
      **10/10 GSM8K** (SSE + sampled PASS, **26.8 tok/s decode** avg / 30.2 peak, 69.0% accept, `server_rc=0`, `chips_free_s=0.0 s`),
      and full Track A `serve_hybrid` (`"parallel": 4` + `dspark-MXFP4` + parallel LFU + RAM prefix 1 GiB + `C3` `prefill_segment=2048`):
      Phase 0 4/4 (25.4-28.9 decode), Phase A B=4 4/4 (`22.0 agg tok/s` E2E, `overlap=True`), Phase B `C3` 18 SSE chunks during 6.2K
      prefill (`max_gap=31.75 s` vs 93.87 s), Phase C `6,210/6,230` reused (**warm TTFT 0.73 s vs 93.87 s = 128.6x**, 6 ms restore,
      cancel + recovery PASS at **31.0 tok/s decode**). **Track A (A-1, A-2, A-3) 100% complete.**
    - **DeepSeek-V4.1-Flash-1214 Speed Overhaul Phase S1 PASS (2026-12-25, queue383 `qls1a` + queue384 `qls1b`):**
      Zero-DRAM L1-to-L1 verify attention (`wq_b->0x140000`, `4a->0x142000`, `4c->0x144000`, 64-helper `4d`), 2-slot double-buffered
      `M3`/`M5` (`VER_XH1` `0x148000`, `wait_pack=false`), registerized Sinkhorn/post + direct owner->helper `mHC`, 64-helper `ix_wk`,
      T-batched `a3b`, 1-pass `engram`, and 5-round Zero-DRAM DSpark + BFP8 LoFi `markov_w2` + 128/128 GDDR6 DSpark experts
      (`brisc_ds41_bm.elf` `154,696 B`, `brisc_ds41_bm_test.elf` `106,488 B`). Silicon (1,350 MHz, peak 65.5 C, 0 AER): `mhc` 3/3
      `bit_diffs=0`, `batch4_s13` **13/13 bit-exact** (**33.0 tok/s agg**), `dspark_det` **13/13 determinism**, **DSpark draft
      `3.8-4.0 ms/rnd`** (**4.3x faster**), `code` **45.4 tok/s** (device-only `8.7 ms/tok`), `m5_down` `16.8->4.9 ms` (**3.4x**),
      `a3b_merge` `4.6->0.46 ms` (**10x**), `engram` `1.87->0.52 ms` (**3.6x**), unmodified server `serve_gsm10` **10/10 GSM8K PASS**.
    - **DeepSeek-V4.1-Flash-1214 Speed Overhaul Phase S2-Fast + S1.5 + S3 PASS (2026-12-25, `qls2_s15` + `qls3_c2` + `qls3g`):**
      32-lane Tensix SFPU `Fast-SIQ` compressed Warm expert tier (`src/ds41_sfpu_iq.h`: `IQ1_M` 2.50 bpw `cos=0.999999`/`rel_y=0.0041`,
      `IQ2_XXS` 3.25 bpw `cos=0.999737`, `IQ2_XS` 3.50 bpw `cos=0.999736`; full-replay `IQ1_M`; `982 Hot + 7,230 Warm = 8,212/15,360`
      resident in `30,884 MiB/chip`), `TT_DS41_MAX_VER = 8u`, 32-lane SFPU `mhc_post`/`mhc_pre`/`a2_root`/`4b`/`4d`, zero-split
      `4a/4b` up to `n_tot <= 1024`, `T`-parallel `M2` + early `round_release`, `TT_DS41_OP_WARM_SWAP` 112-helper PCIe DMA
      (**`0.51-0.58 ms/swap`**, `13+1` zero-contention async background packer, `pack=0.00 ms`), `[40][384]` prefill-warmed cache,
      and lossless verbatim suffix (`min_len=6`) (`brisc_ds41_bm.bin` `160,480 B`). Silicon (1,350 MHz, peak 62.1 C, 0 AER):
      `sfpu_real` **6/6 PASS**, `refactor` **`63.7 tok/s`** (`ver 73.4 ms/win`, 1.95x vs S1 / 3.1x vs `d16b`), `ttft-1k` **`40.8 tok/s`**
      (`ver 59.4 ms`, device-only `39.0-48.9 ms`), `ttft-4k` **`42.5 tok/s`** (`ver 69.3 ms`, device-only `43.9-52.6 ms`), unmodified
      Strata 0.2.13 HTTP server `serve_gsm10` **10/10 GSM8K PASS** at **`35.4 tok/s` E2E avg / `40.6 tok/s` peak** (1.52x vs S1 `23.3`).
  - Lesson: no big CPU job (ds_ref) beside a DeepSeek engine load: our PSI guard stops the load (queue354). Long runs: chip 1
    throttles near 80 C to 800-1,150 MHz; report the slowest chip's mean clock.
- **Known & parallel work:** the demo's own `test_gdn_rows_device` fails at the pinned tt-metal tag (frozen softplus copy vs stock softplus; not edited). Parallel T1 work (one p150a) may run on its own branch (`t1-p150`); note changes to shared modules (`tt/quant/pack_source.py`, `tt/tools/dequant.py`, engine options) in commit messages, and record T1 host facts in `PINS.md` "Host stack, T1".
