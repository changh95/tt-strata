# tt-lab on T2: an evaluation as a base for Strata's techniques

2026-12-07. prefill3, for the lead. tt-lab is a bare-metal C++20 engine for Qwen3.8-Flash-Next on a QuietBox 2, with its own Blackhole
firmware and no tt-metal. Its author is a teammate of the owner, who allowed this evaluation (owner, 2026-12-06). We built it from its
source, ran it on T2 through our queue, and read its code against the requirements in [strata-techniques.md](strata-techniques.md) §7.
Nothing from it was in this tree at evaluation time; it lived in `strata-deps/tt-lab-eval/`, and nothing was sent anywhere.

*Update (2026-12-09):* Following this evaluation, tt-lab was adopted and vendored in `tt/lab/` for milestone Q-L (owner, 2026-12-07).
The original evaluation measurements stay unchanged below; follow-up Q-L measurements and landed items (A1 `PleTableMemory`, A2
`--backend lab`, A3 PASS, B0 28.65 GB/s four-chip pull, §1.7 4x16 GiB pins, B1 slot tables) are noted inline.

Labels used below:
- **Measured:** our runs on T2.
- **Claim:** tt-lab's own README or code comments; we did not reproduce these.
- **Estimate:** our reasoning, not a measurement.

Paths:
- `X/` = `strata-deps/tt-lab-eval/src/extra_code/qwen38_flash_next_regen/`; `src/` below means `X/src/`.
- `README` = `strata-deps/tt-lab-eval/src/README.md`.
- `P/` = `probes/p1/ttlab/` in the data directory.

## 0. Summary

- **Speed (measured, B=1, greedy, 256 output tokens, at 1,350 MHz):**
  - prompt 8,338 / 14,567 tok/s on our 1K / 4K prompts, and about 10,570 HF tok/s on a 26.7K-token code prompt;
  - output 209 / 190 / 185 tok/s without drafting, and 231 / 233 / 250 tok/s with MTP-4.
  - Ours at the close of P1: prompt 3,774 / 5,542 / 5,800 and output (MTP) 156 / 141 / 136.
  - That is 2.2-2.6x our prompt rate. Its decode without drafting already beats our MTP decode, by 1.3-1.4x; with MTP-4, by 1.5-1.8x.
  - These output rates need its 26.8 GiB host PLE table in RAM. The first decode of a text whose PLE rows are not in the page cache
    runs about 1.4x slower: 151 against 209 tok/s at 1K (§3).
- **Safety:** no forbidden operation, in the source or in the runs.
  - Its firmware is loaded into L1 at runtime.
  - It sends two ARC messages (a clock ceiling, and a clock read).
  - It maps every chip's BAR into the others for PCIe peer-to-peer.
  - `tt-smi -r` cleanly returns the chips to tt-metal, and our engine passed its required records replay right after.
- **Tokenizer:** its own pre-split differs from Hugging Face's. It makes 4-27% more tokens on the same text (§4). An engine behind
  Strata's server gets token ids, so this only matters for its own server and its published rates.
- **As a base:** batching (8 slots), MTP with batching, a paged on-device prefix cache, host flags, the PLE on the host and a
  layer-range command interface exist. Missing are expert slot tables, a device pull of pinned host memory, a paged live KV, a host or
  SSD KV tier wired to serving, a CPU expert lane, a runtime expert count and top-k, and our engine protocol. Most of these are firmware
  work in three firmware images per model (§6).
- **Strata packs:** a converter to its `.ttq` is about 2 weeks of host code. Experts become bfp4, the same device format our stack
  serves with Ref A' and G7 50/50. Its other numerics differ from ours and need our gates (§7, §8). The Coder's 256 experts need a
  rebuild and an audit of a compile-time 512.
- **Effort (estimate):** for Qwen on T2 on the tt-lab base with Strata packs and the T2 techniques, about 16-28 weeks. This starts
  above our speed today. Doing the same techniques on our stack is of a similar size, but starts 2-2.6x slower on prompt (§10).

## 1. What was run

- **Source:**
  - `huggingface.co/apbernalTT/qwen3.8-flash-next-qb2-regen` at `719936ff`: two commits after `7e96a76c`, the commit
    [qb2-regen-lessons.md](qb2-regen-lessons.md) read.
  - We built it ourselves: its make rules, unchanged, with SFPI 7.76.0 (the version it expects, from tenstorrent/sfpi's release,
    checksum checked). That is 79 targets, and its CPU tests (`:test`) all pass.
  - We never fetched its prebuilt binary: it is not tied to the source (`PROVENANCE.json` names release candidate `8669a268`).
- **Weights:**
  - `apbernalTT/Qwen3.8-Flash-Next-QB2-ttq` at `f7b1d598`: 97.5 GiB, Qwen Community License 1.0. Every file matches the bundle's
    SHA256s.
  - These are RTN conversions of the BF16 original: bfp4 routed experts, bfp8 dense layers, BF16/FP32 norms and router, plus a
    28.8 GB host-side PLE table.
  - They are not a Strata pack. We used them only to reproduce its engine numbers.
- **Device runs (queue237, queue238; each started below 50 C):**
  - Under our thermal log (abort at 85 C), a KILL timeout per step and cores 1-7,9-15.
  - The chips' AER counters and the kernel log were read before and after every step.
  - `tt-smi -r` was run before tt-lab and after it.
  - Our engine smoke ran on the serving config last.
- **Its runs:**
  - `tt-lab check --device --tiles 32`;
  - `bench-eth --device`;
  - `qwen38-pf-run --device --context 131072 --chunk-size 4096 --runs 3|1 --max-tokens 256 --handoff t1|t2-mtp4`. This is its prefill,
    timed over 3 runs (median), then its own decode hand-off: t1 = B=1 without drafting, t2-mtp4 = B=1 with MTP-4.
- **Prompts:**
  - Our speed prompts (`code-review-*`).
  - 1K and 4K were passed as our own token ids (`--tokens`).
  - At 32K the id list exceeds Linux's 128 KiB argument limit. That run used our 32K prompt text, cut to 32,012 tokens of its
    tokenizer, which is 26,697 HF tokens.
- **Clock:**
  - Each run ran twice: with its default prefill ceiling of 1,150 MHz on p300c cards (ARC message 0x23), and with
    `TT_Q38_PREFILL_AICLK=0`, at 1,350 MHz as our engine runs.
- **Our host program `hostbw`** (strata-deps/tt-lab-eval/hostbw, outside its tree):
  - It links tt-lab's device layer and times host writes and reads of GDDR6 through tt-lab's own path, with every buffer checked.

## 2. Measured results

| Prompt | Clock | PLE rows in the decode | Prompt tok/s (median of 3) | Output tok/s, t1 (no drafting) | Output tok/s, MTP-4 | MTP-4 acceptance |
| --- | --- | --- | --- | --- | --- | --- |
| 1K (our ids, 1,000) | 1,350 MHz | warm | 8,338 | 208.6 | 231.2 | 42.8%, 2.71 tok a round |
| 4K (our ids, 4,000) | 1,350 MHz | warm | 14,567 | 189.9 | 233.2 | 46.2%, 2.85 |
| 32K text (32,012 its tokens = 26,697 HF) | 1,350 MHz | warm | 12,679 its tokens/s = 10,573 HF tokens/s | 185.4 | 249.8 | 52.7%, 3.11 |
| 1K | 1,150 MHz prefill ceiling | cold | 7,488 | 147.6 | 164.9 | 42.8% |
| 4K | 1,150 MHz ceiling | cold | 12,973 | 140.9 | 160.7 | 46.2% |
| 32K text | 1,150 MHz ceiling | cold | 11,233 its = 9,368 HF tokens/s | 139.0 | 164.4 | 52.7% |
| 1K / 4K / 32K text, A0 rerun (queue239, tt/lab build) | 1,350 MHz | cold | 8,330 / 14,540 / 12,674 | 151.3 / 147.1 / 145.6 | 171.1 / 166.5 / 170.2 | same as above |
| 1K, A/B (queue240): table evicted first | 1,350 MHz | cold | 3,860 (one run, cold) | 151.3 | | |
| 1K, A/B (queue240): whole table read first | 1,350 MHz | warm (100% resident) | 8,150 (one run) | 208.6 | 228.7 | 42.8% |
| **Ours, P1 close** ([qwen-t2-results.md](qwen-t2-results.md)) | 1,350 MHz | | 3,747-3,774 / 5,542-5,561 / 5,758-5,800 | | MTP, one draft: 156-157 / 141-154 / 136-141 | |

- **PLE rows:** whether the rows of its host PLE table that this decode reads were in the page cache (§3).
  - p3c ran the 1,150 MHz runs first. Each of them was the first decode of its text, so its rows were cold.
  - The 1,350 MHz runs came next and decoded the same greedy text, so their rows were warm.
  - A0 (queue239) ran after the page cache had been emptied (its first weight load took 260 s, not 31 s), so every decode was cold.
  - The A/B (queue240, `probes/p1/ql/a0b/`) evicted the table, or read all of it, and checked residency with mincore.

- **Prompt rate:**
  - It is the prompt's tokens over the median wall time of its prefill commands. This excludes tokenizing and HTTP, as our DONE
    `prompt_ms` does.
  - The first run of each prompt is cold: the host's first touch of the mmap'd PLE table costs 145-437 ms (`ple_host_ovl`; 142-567 ms
    in A0), and 1K ran 3,597 tok/s. Runs 2 and 3 are warm, and the median is warm.
- **Output rate:** its hand-off decode over 256 greedy tokens. It runs once, so a cold table shows in full (§3).
- **Text:** the first token matches ours (1919) at 1K and 4K. The text agrees for about the first 10 characters, then the two outputs
  diverge (different weights: its RTN bfp4/bfp8 conversion against our Q2_0 pack in BF4), and both are coherent reviews of the code.
- **Thermal and power** (1 Hz samples, all four chips; we did not reach the power limits the README claims):
  - Hottest chip: 61.2 C without the ceiling, 59.4 C with it. No thermal trips.
  - Without the ceiling, the firmware's own arbiters held 1,300-1,343 MHz during the 32K prefill.
  - Per-chip peak power: 135 W without the ceiling, 180 W with it. The 1 Hz samples are spiky and are not higher without the ceiling.
- **Weight load:** 31-34 s each time (from the page cache after the first run), 21.5-22.1 GiB of DRAM a chip for the prefill and decode
  images (`Loaded 48L ... DRAM: 22016 MiB/chip`).
- **`check --device --tiles 32`:** 7 checks PASS in 5 s (dram, barrier, rms, matvec-bf16, matvec-bfp8, swiglu, add-f32). barrier is the
  one that crosses chips.
- **`bench-eth`** (its Ethernet collectives; these are its own measurements, run by us):
  - L1 collectives: 2.84 µs for 5 KB, up to 67.8 GB/s a chip at 320 KB.
  - DRAM all-gather: 70.7-72.2 GB/s on the wire. Reduce-scatter: 80.6-80.8 GB/s.
- **Host path (hostbw; CPU MMIO through the KMD's BAR4 write-combining windows):**
  - Write: 5.68 GB/s a chip alone, 21.5 GB/s over four chips at once (5.4 a chip).
  - Read: 1.81 GB/s a chip alone, 6.5 over four.
  - A 4-byte MMIO read takes 0.67 µs and a posted write 0.135 µs.
  - Compare device pulls from pinned host memory: 7.2 GB/s from one chip through tt-metal ([host-t2.md](host-t2.md)). Four chips at
    once were unmeasured at evaluation time and have since been measured in Q-L B0 using tt-lab BRISC firmware (`tt-lab bench-hostread`,
    queue244; [expert-tier-lab.md](expert-tier-lab.md) §1): **7.16 GB/s** on one chip and **28.65 GB/s** across all four chips at once
    (91% of each Gen4 x4 link; 1 core saturates a chip; 2 MiB THP low window, 0 AER). Q-L §1.7 (queue248) verified single read-only
    anonymous pins up to **4 x 16 GiB (64 GiB total)** above 4 GiB IOVA at **28.64 GB/s** (0 AER).
- **Afterwards:**
  - Both `tt-smi -r` came back clean (heartbeat, AICLK 800).
  - No AER line and no counter change at any step.
  - Our serving config then started with its records replay required (13/13), bitexact ok, quit ok.

Against its claims (README, single user, MTP-4, through its server with thinking on):
- 1K: 164 ms TTFT and 297.7 tok/s decode. 32K: 3.00 s TTFT and 279.3 tok/s.
- Our 32K text prefill took 2.52 s for 32,012 of its tokens, which is consistent.
- Our MTP-4 decode is lower (231-250 tok/s). We used our code-review prompts (acceptance 43-53%); its numbers come from "low_entropy"
  benchmark prompts.
- Its "Track1 B=1 213 t/s" comment (src/qwen38_engine_decode.h:5) matches our measured t1 at 1K (208.6).

## 3. Why the default-ceiling runs decode about 30% slower: cold PLE rows

The 1,150 MHz runs decode 147.6 tok/s at 1K against 208.6 without the ceiling, and similarly at 4K and 32K. The cause is the page
cache of its host PLE table, not mainly the clock.

**How the decode uses the table.**
- Its B=1 decode is a host loop: one command a token. For each token the host looks up the token's PLE vector and writes it to the
  device (src/qwen38_pf_handoff_run.h:62-66, and :126 for MTP).
- A lookup reads 16 rows of 90 B (`kPleHeads`, src/qwen38_ref.h:52) at hashed, random places in `ple-table.bin`
  (src/qwen38_weights.h:185-189).
- The table is 28.8 GB (26.8 GiB), mapped from the file with `MADV_RANDOM` (src/qwen38_weights.h:147, :154).
- A row that is not in the page cache costs a random disk read, and the loop waits for it.

**Measured.**
- Cold against warm, both at 1,350 MHz on 1K t1: 151.3 against 208.6 tok/s, that is 6.61 against 4.79 ms a token. The extra 1.8 ms
  fits 16 random disk reads of about 110 µs each (an estimate; we did not trace the reads).
- The A/B (queue240) shows the table state alone moves decode from the cold rate to the warm one:
  - table evicted: 151.3;
  - whole table read first: 208.6, and 228.7 with MTP-4, within 1.1% of p3c's no-ceiling runs.
- A0 (queue239) ran cold throughout. Its 1,350 MHz decode rates match the 1,150 MHz runs of p3c within 2.5-4.7% (§2).
- The MTP path looks up rows once a round (src/qwen38_pf_handoff_run.h:126), and each lookup advances the table's n-gram history
  (src/qwen38_weights.h:192-195). So on the same text it reads other rows than t1 does. A t2-mtp4 run right after the t1 run of the
  same prompt is still cold: 165 / 161 / 164 in p3c and 171 / 167 / 170 in A0, against 231 / 233 / 250 warm.

**What the clock does to decode alone: not measured.**
- The CLI's hand-off does leave the ceiling on:
  - The prefill runtime sets 1,150 MHz for every prefill chunk of 129 rows or more (`Qwen38PfRuntime::start_cmd`,
    src/qwen38_pf_rt.h:341-345; `prefill_aiclk_mhz_` defaults to 1,150 on p300c, :79-80), and clears it only at shutdown (:300).
  - The decode hand-off (src/qwen38_pf_dev.cpp:507-513, src/qwen38_pf_handoff_run.h:28 and :81) never calls `apply_dvfs(0)`.
  - Our 1 Hz log shows 1,150 MHz through the decode in every default run.
- No run compares warm decode at 1,150 MHz with warm decode at 1,350 MHz.
- Cold against cold (p3c default against A0), the ceiling's runs are 2.5-4.7% slower. Cold runs depend on the disk, so this is not
  a measurement of the clock either.
- An earlier version of this section put the whole slowdown on the ceiling: 1.41x the time a token against 1,350/1,150 = 1.17x.
  That compared cold with warm.
- Its server clears the ceiling for decode:
  - `switch_image` clears it on every switch to a decode image (src/qwen38_unified_rt.h:314-316);
  - the last prefill chunk clears it before the head (src/qwen38_engine_ops.h:163-166).

**Host RAM.**
- The warm rates above need the whole 26.8 GiB table in RAM.
- At evaluation time that relied on the page cache, which anything reading large files could evict (before A0, something emptied it);
  its batched path prefetched rows with `MADV_WILLNEED` (src/qwen38_bm_dev_util.h:110, :194), which still stalled on disk when cold.
- An engine on this base has to hold the table resident: read it once at open, into anonymous RAM (26.8 GiB of the host's 249 GB).
- *Landed in Q-L A1 (`757f4c02`, [lab-convert.md](lab-convert.md)):* `PleTableMemory` reads the 28.8 GB (26.82 GiB) table once at open
  with 64 MiB `pread` into one read-only `MADV_HUGEPAGE` anonymous mapping (refusing if `MemAvailable < table + 4 GiB`), drops the file's
  page cache and closes the fd, serving IQ4_NL or BFP4 rows directly from anonymous RAM.

## 4. Its tokenizer is not Hugging Face's

- **What differs.** `tt-lab serve` tokenizes prompt text with its own `HfBpeTokenizer` (src/qwen38_hf_tok.h, loaded at
  src/qwen38_engine.h:71-75). It reads the same `tokenizer.json`: byte-identical to ours (SHA256 0997f410…). Its pre-split is a
  hand-written approximation of Qwen's regex (src/qwen38_hf_tok.h:285-318): every ASCII punctuation character becomes its own word,
  so "```" becomes three tokens.
- **Measured** (its tokenizer, linked into our `tokcheck`, against HF `tokenizers` on the same text):
  - Apache-2.0 license text: +3.8% (2,330 → 2,419).
  - JSON: +12.7% (82,299 → 92,725).
  - C++ source: +26.2% (51,744 → 65,281).
  - Our code-review prompts: +16% to +27% (1,000 → 1,273; 4,000 → 4,866 and 4,684; 32,055 → 38,516 and 40,189).
  - HF tokenizes all six of our prompts back to the same ids.
- **Its published prompt rates in HF tokens.** Its tok/s count its own tokens. On text like its benchmark the HF count is 0.79-0.96x
  its count (code to prose), so the 11.7K tok/s it claims at 8K is about 9.2-11.2K in HF tokens. Our measured 1K and 4K rates used HF
  ids directly, so they need no recount. The 32K row is given both ways in §2.
- **Quality.**
  - The model sees token boundaries it was not trained on: more, shorter tokens for punctuation-heavy text. We have not measured the
    effect.
  - Its own quality evidence (README: GSM8K 10/10, KLD 0.0069) was taken through this tokenizer. That is a small sample, and the KLD is
    against its own BF16/BFP8 reference, not HF's tokenization.
  - A check is cheap with its own tools: teacher-forced logits (§8) on the same texts, once as HF ids and once as its tokens, compared on
    the shared continuation.
- **For us.** Strata's server tokenizes and sends ids (`GEN … <ids>`), so an engine on the tt-lab base never runs this tokenizer. It
  matters only if its own server is used, and for reading its published numbers.

## 5. Safety

From the source, then the runs:
- **Firmware:** compiled into the host binary and written into Tensix and Ethernet L1 through KMD-allocated BAR0 windows. RISC soft
  resets are then released (src/tt_backend.cpp:72-74, :1737-1752). An on-chip stub can later copy firmware images from GDDR6 into L1.
  It never writes ARC, M3, SPI or the base Ethernet firmware, and it never calls tt-flash.
- **KMD ioctls:**
  - Used: GET_DRIVER_INFO (requires KMD ≥ 2.11.0; ours is 2.11.0), LOCK_CTL, ALLOCATE_TLB and FREE_TLB, GET_DEVICE_INFO,
    QUERY_MAPPINGS, SET_POWER_STATE (as our UMD does), SET_NOC_CLEANUP (the KMD resets shard 0's RISCs when its fd closes), MAP_PEER_BAR
    and SMC_MSG (src/tt_backend.cpp:942-1032, :1105-1257).
  - RESET_DEVICE, PIN_PAGES, ALLOCATE_DMA_BUF and NOC_READ/WRITE are declared in src/ioctl.h but never called.
  - It takes lock 63 and UMD's CHIP_IN_USE lock 20 without waiting, so it refuses to start beside tt-metal (:1105-1116, :1167-1171).
- **ARC messages:**
  - 0x23 SET_ASIC_HOST_FMAX: a clock ceiling under the firmware's own thermal and power arbiters (src/tt_backend.cpp:986-998).
  - 0x34 GET_AICLK: a read (:1000-1011).
  - The ceiling is cleared at the next start (:1028-1032), on close (:3724-3746) or by a chip reset.
- **PCIe peer-to-peer:**
  - MAP_PEER_BAR maps each chip's BAR0 windows into the others (:1434-1461).
  - The batch/MTP decode firmware does its all-gathers of up to 4 KB that way, and its Ethernet ring above 4 KB
    (src/qwen38_bm_eth.h:134-170; src/qwen38_bm_fw.h:90). There is no switch to turn it off.
  - On T2 each chip sits on its own CPU root port, behind the translating IOMMU. The owner allowed this for the evaluation. No AER
    appeared in any run.
- **Ethernet:** its own firmware on ERISC1 of the eight ring links; ERISC0's base firmware is left alone (:2462-2560). It refuses to
  start while a link runs tt-metal's fabric router (:2282-2288).
- **DRAM:** it turns AXI subordinate access back on at the DRAM endpoints that tt-metal's DRAM firmware leaves in stream mode
  (:1465-1510).
- **Host:**
  - No pinned memory, hugepages, sudo, setpci or PCI config writes on silicon.
  - Nothing is written under /sys or /proc. It reads tt_card_type, tt_aiclk, hwmon and the KMD's pids file.
  - The iATU is programmed from user space only on the legacy-KMD path (`TT_LAB_LEGACY_KMD=1`, :1393-1432), which we never set.
- **On a hang:**
  - Every device command has a 60 s host timeout and throws (src/qwen38_dec_rt.h:317-350, src/qwen38_bm_rt.h:331-364).
  - Close then restores the clock, stops ERISC1, holds every BRISC and closes the fds.
  - After SIGKILL, the KMD frees the windows, locks and peer mappings and resets shard 0. The rest stays until `tt-smi -r`.
- **Between tt-lab and tt-metal:** `tt-smi -r` in both directions. It worked twice here.
- **Runs:** no forbidden command in our scripts; no AER line or counter change; both resets clean; our engine healthy afterwards.

## 6. As a base for Strata's techniques

Its structure:
- **Generic base, about 13,000 lines:**
  - the device layer: `src/tt_backend.cpp` and `src/tt_qb2_session.h`, with the ioctls, TLB windows, Ethernet ring, P2P and DVFS;
  - firmware primitives: `fw.h`, `ckernel_ops.h`, its own SFPU assembler `tools/sfpu.py`, and the mm kernels;
  - host libraries: OpenAI server, sampling, grammar, the tokenizer, JSON, and a RAM/SSD session store.
- **Qwen-specific, about 71,000 lines in 172 files** (`qwen38_*`, `brisc_qwen38_*`, `trisc_{moe,qsa,gr,gdn}.h`):
  - Three firmware images per model: prefill, B=1 decode, batch-MTP decode.
  - An on-chip image switch of 0.35-0.45 ms (claim).
  - Per-layer descriptors in DRAM that the host writes once (src/qwen38_unified_cfg.h:111-113, :262-265).
  - Model sizes are compile-time constants (src/qwen38_fw.h:17-54).

Against [strata-techniques.md](strata-techniques.md) §7. Key: **exists**; **additive** = host code or a small firmware change in one
place; **firmware** = changes across the three images and the layout.

| §7 item | tt-lab today | Class |
| --- | --- | --- |
| 1 Prefix reuse | Device-side CoW paged prefix cache: 128-token pages, recurrent snapshots (GDN fp32 state, conv, QSA tails, PLE history) kept in GDDR6 (src/qwen38_prefix_cache.h:1-46). No device-to-host snapshot, and no `RESUME` (its server is OpenAI's) | snapshots to host: additive (host reads at 1.6-1.8 GB/s a chip make 118 MB about 20 ms); RESUME: protocol work |
| 2 Verify windows | MTP-3/4 verify in the batch track; fixed sizes | variable 2-16 rows: firmware |
| 3 Host flags | the device polls L1 flags the host writes (the PLE ready flag, src/qwen38_engine_ops.h:59-90); the status the host reads carries the router's top-k (`DecStatus.moe_top_experts`, src/qwen38_dec_fw.h:225-237) | exists |
| 4 Paged KV | live QSA KV is a fixed region per batch slot (`[max_batch][blks_ch][blk_bytes]`, src/qwen38_bm_fw.h:169-171); only the prefix cache is paged | firmware |
| 5 KV over a host copy | none. A RAM and SSD session store exists as a host library (src/session.cpp, O_DIRECT SSD records), tested but not wired to serving | host side additive; device-side fills need the device pull (below) |
| 6 Batching | 8 slots (`TT_BM_MAX_BATCH`, src/qwen38_bm_fw.h:20), mixed positions, MTP-3/4 with batching, `--users`, parallel multi-user QSA (claims: B=8 457 tok/s aggregate end to end) | exists; Strata's batch dialect (BGEN …) is protocol work |
| 7 PLE rows on the host | yes: host lookup, double-buffered uploads on 4 threads (src/qwen38_engine_ops.h:22-90); *Q-L A1 (`757f4c02`)* holds the 26.82 GiB IQ4_NL table in resident anonymous RAM (`PleTableMemory`, [lab-convert.md](lab-convert.md)) | exists (resident anon RAM landed in A1) |
| 8 Expert slot tables, async fills, device pulls, expert ring | at evaluation: base + e x stride, no device pull. *Q-L updates:* B0 measured **28.65 GB/s** 4-chip pulls (`bench-hostread`, [expert-tier-lab.md](expert-tier-lab.md) §1); B1 (`a1972ae7`) landed per-layer two-generation `uint16_t[512]` slot tables across decode, batch-MTP and prefill | slot tables landed (B1); pulls verified (B0); B2 async fills and expert ring remain |
| 9 Elastic memory | one fixed layout per image, a bump allocator at start-up (src/qwen38_pf_rt.h:303-322) | firmware/layout |
| 10 Pinned arena | none at evaluation; *Q-L §1.7 (queue248)* verified read-only anonymous `MADV_HUGEPAGE` pins up to **4 x 16 GiB (64 GiB total)** above 4 GiB IOVA at **28.64 GB/s**, 0 AER ([expert-tier-lab.md](expert-tier-lab.md) §1.7) | verified to 64 GiB (anonymous memory only; private file pins still forbidden) |
| 11 Engram upload | n/a (Qwen) | DeepSeek: new |
| 12 DeepSeek KV formats | n/a | DeepSeek: new firmware |
| 13 The ds4 protocol | none | protocol work |
| 14 Runtime expert top-k, CPU-lane mailbox | top-k 10 is a compile-time constant (src/qwen38_fw.h:54). A CPU lane can hook in: decode commands take a layer range (`DecCmd.layer_start/layer_end`, src/qwen38_dec_fw.h:207-221) and return the routing; the MoE then has to add a host-written partial | top-k: firmware; CPU lane: firmware plus host (the batch-MTP image too; DDR5 contention measured in B3-0) |

- **Host data path:** tt-lab's original path was CPU MMIO only through 4 GB write-combining windows (src/tt_backend.cpp:257, :349,
  :625-634, :1167-1186), giving 5.4-5.7 GB/s a chip in writes and 1.6-1.8 in reads (measured, §2).
  - *Q-L B0 & §1.7 ([expert-tier-lab.md](expert-tier-lab.md) §1, §1.7):* tt-lab BRISC firmware (`bench-hostread`) pulls pinned
    anonymous host RAM at **7.16 GB/s** on one chip and **28.65 GB/s** across all four chips at once (28.64 GB/s over 4 x 16 GiB pins
    above 4 GiB IOVA; quarter-expert fetch 108-109 us host wall over four chips), against 6.5 GB/s of CPU reads and 21.5 GB/s of CPU
    writes over four chips.
- **T1 (one p150):** tt-lab is built for four chips. The Qwen engine is tensor-parallel over the four, with collectives on the ERISC1
  ring. A one-chip Qwen with a host expert tier is new layout and firmware work, not a configuration.

## 7. Loading Strata's packs

- **What the packs hold** ([weights.md](weights.md) and the GGUF headers):
  - Q2_0 tier: routed experts in Q2_0 (fp16 scale per 64 values). Other tensors mixed Q2_0, Q3_K-Q6_K, IQ4_XS, IQ4_NL, Q4_0, Q5_0,
    Q8_0, F16, BF16, F32.
  - IQ2_XS, IQ3_XXS and IQ3_S tiers: those i-quants.
  - Coder: IQ1_M, with experts stored like IQ3_S.
  - Shard 2 holds the n-gram (PLE) table, IQ4_NL, 28.8 GB.
  - No MTP tensors: Strata re-quantizes the MTP head from the BF16 original (ADR-013).
- **What tt-lab reads:**
  - A `.ttq` file of named records (name, format, rank, shape, offset, size; src/requant.h:55-62) under the checkpoint's own tensor
    names. Its loaders require each name (e.g. src/qwen38_bm_weights_ttq.h:14-33).
  - Format rules: experts bfp4 as fused `gate_up_proj` and `down_proj` (src/requant.cpp:147-149); 2-D dense bfp8, except embeddings,
    router, shared-expert gate and inject weights, which stay BF16 (:151-166).
  - A host-side PLE table of bfp4 rows of 160 (`pack_ple_bfp4_row160`).
  - Its converter reads safetensors (`convert-shard`, `finalize-ttq`, src/main.cpp:136-158). Its GGUF code parses headers but has no
    dequantizer for Q2_0, the K-quants or the i-quants.
- **A converter from our pack (estimate: about 2 weeks; +0.5 week for the IQ tiers):**
  - GGUF reader and the pack's dequantizers (ggml's, which our own conversion already uses), then our name map (pack to checkpoint,
    verified, [weights.md](weights.md)), including gate and up fused in the checkpoint's order.
  - Then tt-lab's own RTN packers (`pack_bfp4_section`, `pack_bfp8_section`) and its finalizer.
  - The MTP head from the BF16 checkpoint through its existing converter.
  - The PLE table re-encoded from IQ4_NL to its bfp4 rows (a second rounding), or its host lookup taught to read IQ4_NL rows. The
    lookup runs on the CPU, so that is the simpler and exact option.
- **2-bit experts:**
  - Blackhole has no 2-bit tile type. On the device, a Q2_0 expert becomes bfp4 at about twice the pack's bytes (2,764,800 B a Qwen
    expert), as in our stack.
  - Unpacking 2-bit forms on the device would halve the bytes a host tier moves. tt-lab's own SFPU assembler and BRISC-driven kernels
    make that easier to try than in tt-metal, but it is new firmware.
- **Quality:**
  - Our stack turns Q2_0 experts into bfp4_b too (relative error 7.5% on average against the pack's own values,
    [requant-error.md](requant-error.md)). It passes Ref A' (11 hard misses, 22 near ties on the records) and G7 50/50
    ([qwen-t2-results.md](qwen-t2-results.md) §3).
  - Expert weights converted for tt-lab are equally far from the pack, but they do not equal ours: tt-lab 7.80%, ours 8.85%
    (||v - x|| / ||x|| against the pack's fp32, layer 0, 16 experts), with about 85% of the values equal
    ([lab-convert.md](lab-convert.md), "The experts' values"). tt-lab's bfp4 shares an exponent over 16 input columns of a row and
    picks it by squared error; our bfp4_b tiles share one over 16 output rows with the max exponent. Its other numerics differ too:
    bfp8 dense weights at LoFi in decode
    (src/qwen38_dec_mvmul.h:5), FP8-E4M3 MoE activations in prefill (src/brisc_qwen38_prefill.cpp:398; src/qwen38_pf_sfpu.h:319), BF16
    activations in the prefill matmuls (src/qwen38_pf_mm.h:8).
  - A converted pack on tt-lab must pass our gates itself (§8); this cannot be assumed.
- **Compile-time counts:**
  - `TT_Q38_LAYERS 48`, `TT_Q38_NUM_EXPERTS 512`, `TT_Q38_TOP_K 10`, `TT_Q38_DIM`, `TT_Q38_VOCAB` (src/qwen38_fw.h:17-54).
  - The expert count is used in 38 places in 11 files: router arrays, histograms, DRAM layout. Literal 512s also stand for it, e.g.
    the router copy (src/qwen38_bm_weights_moe.h:79-83), "top-10 from 512 logits + shared gate at [512]" (src/qwen38_bm_moe_rtr.h:74)
    and the prefill router (src/qwen38_brisc_moe.h:30).
  - So the Coder (256 experts a layer) is a rebuild plus an audit of those literals and the layouts: about 1-2 weeks.
  - One build serving both 512 and 256 needs the count, and the top-k, moved into the layer descriptors: about 1-2 weeks more,
    firmware in three images.

## 8. Checking quality on tt-lab

- **Teacher-forced logits exist.** `qwen38-dec-run` with `TT_LAB_DUMP_LOGITS=<file>` and `TT_LAB_DUMP_TEACHER_TOKS=<csv>` writes FP32
  logits over the whole vocabulary for every position of a forced sequence (src/qwen38_dec_dev.cpp:110, :375-; the B=1 decode track only). That is what Ref A' compares: top-1 agreement and KL against our CPU reference on the records' tokens.
- **Limits:**
  - The CSV travels in one environment string, at most 128 KiB, so about 20K tokens a call.
  - The logits come from its decode path. Prefill-path logits come only for the last position (`qwen38-pf-run --dump-logits`,
    src/qwen38_pf_dev.cpp:486-503).
- **G7:**
  - Its batch evaluation mode reads a file of text prompts (`TT_LAB_EVAL_FILE`, src/qwen38_dec_dev.cpp:302-; src/qwen38_bm_dev.cpp:
    174-175), so it tokenizes with its own tokenizer (§4).
  - A G7 comparable to ours needs id input: a small harness of our own, or our engine protocol once an engine shell exists (§9).
- **Plan:**
  1. Its own weights, through the logit dump on our 13 records: a baseline of its numerics.
  2. A converted Q2_0 pack, the same check: is it within our Ref A' and G7 bars?
  3. The same texts as HF ids and as its tokens: the size of the tokenizer effect (§4).

## 9. Serving behind Strata's server

- **What Strata's server needs from an engine** ([protocol.md](protocol.md); fork rule, ADR-011: serve/ apps/ src/ include/ metal/
  sycl/ unchanged):
  - The server starts `[exe, "--serve", *args]` from a run-config and talks plain text lines on stdin/stdout:
    - `INFO`, then `READY <ctx> [stop]`;
    - `GEN <max_new> k=v… <ids>`, with `PP`, `RESUME <n>`, token lines and `DONE` fields back;
    - `STOP`;
    - the batch dialect (`BGEN`, `BDONE`, …) when INFO announces `batch_slots`.
  - Our engine adds the records replay at start (G5, required by the run-config) and the smoke phases (engine_smoke).
- **tt-lab has its own OpenAI HTTP/SSE server** (src/qwen38_serve.cpp, src/serve.cpp): text in, its own chat template and tokenizer, its
  own scheduler over its slots. None of that is reusable as our protocol.
- **Two ways to put it behind ours (estimate: about 2 weeks):**
  - Our Python protocol layer (tt/engine, Backend: start / plan / generate) over a small C API around tt-lab's engine object
    (`UnifiedEngine`, src/qwen38_engine.h); or
  - the line protocol written in C++ inside a tt-lab-based executable.
  - Either way: ids in from the server (no tokenizer on the engine side), greedy and sampled decoding mapped to its sampler, the
    records replay at start, and INFO keys.
  - New records are needed for every weights-and-numerics combination, as in our stack.

## 10. Effort: Qwen on the tt-lab base with Strata packs and techniques, against our stack

Estimates in weeks of the current team, for Qwen on T2; ranges, not commitments.

| Item | On the tt-lab base | On our stack | Notes |
| --- | --- | --- | --- |
| Engine shell: our protocol, records replay, smoke | 2 | 0 (exists) | §9 |
| Q2_0 pack loader (+ IQ tiers) | 2 (+0.5) | 0 (exists) | §7 |
| Coder, 256 experts | 1-2 (+1-2 for one build serving both) | 1-2 (demo and our kernels assume 512 too; not audited) | §7 |
| Quality gates on its numerics (Ref A', G7, records) | 1-2, plus 1-4 if a precision shortcut fails | 0 (passing) | §8 |
| Speed today | prompt 8.3-14.6K, output 185-250 (measured) | prompt 3.8-5.8K, output 136-157 | reaching tt-lab's speed on our stack would be the structural prefill redesign and more |
| Prefix reuse with host snapshots, RESUME | 2-3 | 2-3 | |
| Paged live KV, per-user pages | 3-5 (firmware, three images) | 3-5 (our QSA kernel is ours; the demo's cache is not paged) | |
| KV host copy (window, fills, eviction) | 3-4, plus 2-3 for the device pull | 3-4 (device pulls exist in tt-metal and were measured) | |
| Batch: Strata's batch dialect | 1-2 (8 slots and MTP batching exist) | 3-6 (our resident decode is B=1) | |
| CPU expert lane | 2-4 | 2-4 | §6 item 14 |
| **Total for Qwen T2** | **about 16-28** | **about 14-26, at the slower speed** | |

- **Qwen on T1, more:** expert slot tables, async fills, device pulls and the expert ring. On tt-lab also a one-chip layout of its
  four-chip firmware. About 8-12 weeks on tt-lab, 6-10 on ours.
- **DeepSeek V4.1-Flash on T2:** on tt-lab, a new model's firmware equivalent of the 71K lines. It reuses the device layer, the
  collectives, the primitives, the MoE patterns and serving, and needs MLA-style attention, its MoE (384 experts, a host tier of about
  two thirds), Engram, mHC and its **DSpark** drafter (3 blocks of 128 experts top-3, block size 5, window attention only; not MTP;
  [deepseek-t2-fit.md](deepseek-t2-fit.md) §1). Roughly 12-20 weeks before the host-tier techniques. On our stack, the demo branch (if
  usable) and our resident engine work: not estimated here.
- **What decides it:** on tt-lab the same features cost about the same, start from 2-2.6x the prompt rate and 1.3-1.8x the output rate
  measured here, and carry firmware we own end to end. The price is no tt-metal (profiler, traces, collectives, upstream fixes), a
  `tt-smi -r` between it and tt-metal, and PCIe peer-to-peer on this host's root ports.

## 11. Open questions (status as of 2026-12-09)

- **Converted pack Ref A' and G7 (§8) — measured (Q-L A3 PASS, queue257; [qwen-lab-precision.md](qwen-lab-precision.md)):** with
  `--lab-mtp 4 --lab-router-fmt bf16 --lab-shexp-fmt bfp8 --lab-decode-hifi2` at 1,350 MHz, Ref A' **11 hard** (<= 15), 20 near ties,
  `json` 96/96, G7 **49/50**. The tokenizer's quality effect (§4) remains open only for tt-lab's own server (Strata's server sends HF ids).
- **Served decode with resident PLE (§3) — measured (Q-L A2/A3, queue257):** through `--backend lab` with `PleTableMemory` resident in
  anonymous RAM (26.82 GiB IQ4_NL), MTP-4 greedy output is **233.2 / 268.8 / 228.9 tok/s** and prompt **8,035 / 14,139 / 12,387 tok/s**
  at 1K / 4K / 32K (2 runs each, 256 tokens, 1,350 MHz).
- **Four-chip device pulls & large pins — measured (Q-L B0 & §1.7; [expert-tier-lab.md](expert-tier-lab.md)):** **7.16 GB/s** on 1 chip
  and **28.65 GB/s** on 4 chips at once; **4 x 16 GiB (64 GiB)** read-only anonymous pins verified above 4 GiB IOVA at **28.64 GB/s**,
  0 AER. **Still open:** pulls running concurrently alongside `batch_mtp` PCIe P2P traffic ([expert-tier-lab.md](expert-tier-lab.md) §1.6).
- **Open:** warm decode at 1,150 MHz vs 1,350 MHz (§3), if the ceiling is ever kept.
- **Open:** batch throughput on our prompts (B=2-8) against the README's claims.
