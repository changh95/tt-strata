# tt-lab upstream (GitHub tenstorrent/tt-lab), December 2026: what our engine can take

Read on 2026-12-13 (owner's request). Taken so far: section "Taken" at the end.
- **A** = the public repo `tenstorrent/tt-lab`: GPT-OSS 20b/120b on Blackhole, bare metal, firmware in Rust since e03a94e.
- **B** = our vendored Qwen3.8-Flash-Next engine, `tt/lab/extra_code/qwen38_flash_next_regen`. It comes from apbernalTT's tt-lab
  derivative (RC 8669a268, which is not in A's history). Our own Q-L changes sit on top.
- The Hugging Face bundle B was vendored from (`apbernalTT/qwen3.8-flash-next-qb2-regen`) has had no code change since 719936ff; only
  a README chart was added.

**The drops read:**

| commit | date | summary |
| --- | --- | --- |
| 837f531 | 2026-12-02 | serve with tool calls, `--hf`, 64 tiles a chip |
| ea39590 | 2026-12-05 | one chip on all its tiles, faster four-chip prefill, portable MMIO fences |
| e03a94e | 2026-12-10 | firmware in Rust with a checker that reads it, faster prefill |

**A's own numbers:**
- ea39590, four-chip prefill: +30% (20b) and +21% (120b).
- e03a94e, prefill: +16% / +23% at 1K / 128K (20b) and +21% / +44% (120b).
- Decode is flat across the three drops.

## Performance

B's prefill time by stage, summed over 48 layers:

| stage | 4K | 32K |
| --- | ---: | ---: |
| all | 262 ms | 2,494 ms |
| MoE | 112 | 891 |
| QSA | 35 | 717 (flash 438) |
| GDN | 54 | 445 |
| GR | 56 | 404 |

Most of A's prefill gains B already has in its own form: 120 cores a chip, 4,096-token chunks, Ethernet all-gathers at about 70 GB/s
a chip, top-k split over chips, down-projection partials written in place. Candidates, best first:

**1. Long-context attention split over KV positions as well as tokens** (A e03a94e, `src/fw/attention.rs` spans and combine).
- B's QSA flash splits by query tokens only (`qwen38_pf_qsa_flash.h:649-700`).
- Splitting a tile's KV block list over 2-4 cores, then merging (max, sum, accumulator), could save about 3-8% of 32K prefill, more at
  128K (estimate).
- Effort M-L. The summation order changes, so the checks need a new baseline. Probe the union sizes first.

**2. More cross-chip collectives under independent compute** (A ea39590, send and finish split).
- B already hides four transfers.
- The rest (MoE gate/up and combine all-gathers, the GR all-gather, the GDN/QSA output reduce-scatter) are about 8-12% of prefill.
- B's upstream kept them synchronous because of over-current trips, which no doc of ours measures. Gain 0-5%. High risk: a trip
  resets the chip. It needs a power-telemetry probe first.

**3. Prefill matmuls read their first weight blocks before the barrier** (A e03a94e).
- B's decode does this already; B's prefill matmul does not (`qwen38_pf_mm.h:353-358`). Under 1-2%. Effort S-M.

**4. Producers write the consumer's layout.** The MoE input re-layout and route extraction are left (up to about 1.5%). Effort M.

**5. Far core-to-core writes on NoC 1.** Under 1%. Effort S.

**Decode:** nothing in these drops; A's decode numbers are flat.

## Correctness and runtime (worth taking first)

**1. Drain L1 stores before a NoC send or an unpacker reads them** (A 837f531 `FENCE_L1`: a fence, then an L1 load whose result is
used).
- B posts sequence words as store, `FENCE()`, NoC write, at:
  - `qwen38_bm_noc.h:333-335, 354-356`
  - `qwen38_dec_noc.h:246-249`
  - `erisc_qb2.cpp:256-258, 421-424`
- B's own legacy `brisc.cpp:134` says a `FENCE` alone does not drain a BRISC store.
- A stale word means a 60 s timeout; a stale payload means wrong values.
- Effort S-M (sequence posts first, then an audit). It costs one L1 load a post, so it needs a speed check before commit.

**2. Floating-point contraction** (A 295d6b3).
- `requant.cpp:59` (`error += delta * delta`) compiles to an FMA, so the BFP exponent choice in our `.ttq` files depends on GCC.
- `tt/ref/lab_emu.py` sums unfused.
- The device-arithmetic proxy `qwen38_ref.cpp` is built without `-ffp-contract=off`.
- Fix: write `std::fma` where intended, add the flag (`rules.py`, `tt/lab/convert/build_lab_convert.sh`), and check that a converted
  shard keeps its bytes. Effort S.

**3. MMIO read fences** (A 837f531 / ea39590 `mmio_fence.h`).
- B's scalar BAR read path (uncached BAR0, and BAR4 reads under 64 B, `tt_backend.cpp:382-389`) has no fence.
- The CPU lane's small DRAM polls use it. Effort S.

**4. NIU command FIFOs** (A ec2e623).
- B's serving images turn the FIFOs off.
- The legacy `brisc.cpp` still has the bug.
- ERISC1 never clears the FIFO bit on NoC 1 (`erisc.h:55-66`). Effort S.

**5. Reset and boot hygiene** (A 837f531): read back each core's reset write, and do not overwrite the ARC scratch area at L1
0x10-0x1F on upload. Effort S.

**6. SFPU tool checks** (A 837f531 / ea39590): limit Dst offsets to 0..1023, and the interlock checker. Effort S-M.

**7. Static firmware checks for C++** (A ea39590 `typestate.h` + lint): compile-time errors for undrained NoC sources, missing
fences, transaction-id misuse and L1 overlap. Effort M per firmware. A's Rust checker itself cannot read C++.

**Not applicable:**
- The Ethernet ring discovery after `tt-smi -r`: A has no Ethernet path. A bounded retry in `discover_qb2_eth_ring` is our own fix.
- A's PCIe peer-to-peer exchanges, slower than B's Ethernet.
- Its exclusive device open.
- Its MXFP4 requant packer.
- Harmony tool calls.
- The Rust firmware itself.

## Taken (Q-L U1, 2026-12-13)

Plan: `strata-data/handoff/2026-12-13/u-plan.md` (owner-approved 2026-12-13: U1 correctness items, then U2 prefill speed items). U1 accepted by the owner on
2026-12-14 with its speed cost (below).

| id | upstream | ours | commit |
| --- | --- | --- | --- |
| U1-1 | 837f531 `FENCE_L1` | `FENCE_L1()` in `src/fw.h`: upstream's fence, L1 load and use, as one shared out-of-line copy called with `jal t0`, so a site costs no more code than `FENCE()` | b18231e3 |
| U1-2 | 295d6b3 | every host object and the converter built with `-ffp-contract=off`; requant's exponent choice calls `std::fma` | 6780be5d |
| U1-3 | 837f531 / ea39590 `mmio_fence.h` | MFENCE before, and a compiler barrier after, a scalar BAR read | 48f64741 |
| U1-4 | ec2e623 | ERISC1 turns the NIU command FIFOs off on its NoC 1 and clears its request counters; the legacy `brisc.cpp` waits for the FIFOs | 8523d26d |
| U1-5 | 837f531 | BRISC images written around L1 0x10-0x1F, the ARC's scratch; resets read back before images land (`hold_all_brisc`, the legacy and bench paths; `fast_boot_image` already did) | 15db8945 |
| U1-6 | (ours) | the Ethernet ring discovery tries six times, 15 s apart | 091effdc, cf62b370 |

**U1-1: the audit.**
- A read-only pass over all 692 `FENCE()` sites in the firmware found 284 where the fence separates this core's stores from
  another agent reading them next: a NoC or multicast source, a PCIe peer write, an Ethernet TXQ send or ERISC trigger, an unpacker,
  a TRISC behind a mailbox, or the host after `done_seq`.
- The other 408 order MMIO writes, follow packer or NoC-landed data, or sit in spin-polls.
- 256 of the 284 are in the serving images and now use `FENCE_L1()`:

  | group | sites |
  | --- | ---: |
  | batch_mtp headers | 102 |
  | prefill headers | 103 |
  | decode headers | 22 |
  | prefill TRISCs | 13 |
  | the three top-level `done_seq` handoffs | 3 |
  | ERISC1 | 10 |
  | legacy `brisc.cpp` | 3 |

- `grep FENCE_L1` lists them.
- Three stores had no fence at all before their reader, and now have one:
  - the BFP4 K/V dequant before the unpacker in `qwen38_bm_qsa_par.h` (BFP4 KV only);
  - the same in `qwen38_bm_qsa_attn.h`;
  - the RMS scalar before the legacy all-gather.
- The switch stub, which has its own 2 KB budget, has an inline copy for its done flag.
- Left as they were: the Track 1, mm bench and host-read probe images (28 sites).
- Image sizes: batch_mtp +28 B (516 B to spare), decode +32 B, prefill -276 B.

**U1-2: bytes.** GCC had contracted requant's `error += delta * delta` to `vfmadd231sd`; `std::fma` keeps that. Layer 00 of the Q2_0
pack (1.50 GB) and of the Coder (0.79 GB), converted by the converter before and after: byte-identical. The serving engine (the C
API object) was already built without contraction.

**Gate (queue306, `probes/p1/ql/u1/`, b18231e3; 4-slot engine, C3 on, = serving without the RAM/SSD tiers):**

| gate | result |
| --- | --- |
| U1-E, three `tt-smi -r`, then the ring at once | 3/3. The ring came up within the first try each time, so the retry was not exercised on the device; a unit test covers it |
| U1-C, `qwen38-bm-check`, every suite | PASS |
| U1-C, `qwen38-dec-check`, every suite | 33 PASS, 1 FAIL: `dec-qsa pos=4099 async-slot3`, idx_k off by 2.55 (KV exact). The library before U1 fails it the same way, 4 of 4 runs (queue307, `ql/u1d/`), so U1 did not cause it. That path (the decode image) runs only with MTP 0 and one user, not in serving. See the known issue below |
| U1-C, 4 users, the 13 records | streams equal queue302's 13/13 (Ref A' hard 10 there), repeat identical |
| U1-C, one user | 13/13 == A4 |
| U1-C, C3 at 126,976 | largest gap 0.869 s, first token and P + 200 equal the solo read |
| U1-D, speed | one user, output 99.0 / 99.0 / 98.9% of B3-0 at 1K / 4K / 32K (bar 99%); prompt 99.6-99.7% |
| U1-F, safety | 0 AER / IOMMU lines, peak 60.7 C |

**Speed A/B (queue308, `ql/u1s/`).** Same config, two interleaved rounds:

| library | output vs. the library before U1, 1K / 4K / 32K |
| --- | --- |
| U1 (b18231e3) | 99.13 / 99.12 / 99.14% |
| U1 without U1-1 (cf62b370) | 99.98 / 100.00 / 99.99% |

- The tokens were equal in every run.
- U1-1's drain costs 0.87% of output speed; the other five items cost nothing. The decode check's QSA op shows the same cost: 101.7 to
  103.1 us (queue307).
- **Owner (2026-12-14): accept U1, cost included; correct output comes before speed.** Inlining the hottest batch_mtp sites (the
  image has 516 B to spare) is left for the U2 speed work.

**Closed 2026-12-14: the async slot-3 idx_k "failure" was a check bug (733e3f9a), present since tt-lab 719936f.**
- `qwen38-dec-check`'s `dec-qsa pos=4099 async-slot3` reported an idx_k error of 2.55 while the K/V block was exact. It did so on the
  original build 719936f (queue310, `ql/u1o/`) and on ours before and after U1 (queue306-307), 4 of 4 runs each.
- The firmware writes the pooled idx_k row as every track does, transposed (`pack_bf16_tensix_rows`: block row r, element
  kt * 16 + c at tile kt, index c * 16 + r). The check's own setup writes the strip that way too.
- The check's read-back took 16 contiguous values instead. For block 1024 (row 0), that compares element 0 and then 15 zeros.
- With the read-back fixed (queue311, `ql/u1f/`, the U1 firmware), `async-slot3` gives ik_max 0 (bit-exact) and every
  `qwen38-dec-check` suite passes, twice.
- **Serving library swapped (owner, 2026-12-14).** `probes/p1/pg-config.txt` names `...-p4-pfx-tiers-c3-u1.json` (library
  b18231e3 in `build/serve-u1-b18231e3`; previous in `pg-config.txt.pre-u1`). Smoke (queue309, `ql/u1v/`): PASS.
  - Start-up replay and server_e2e serve passed.
  - multi_e2e with 4 clients: 398.6 tok/s.
  - Both tiers were reported.
  - stall at 126,976: 0.885 s, exact.
  - 0 AER.

## U2-0: the prefill flash probe (queue313, 2026-12-14)

**Probe.** An opt-in build (`make.py --env TT_PF_FLASH_PROBE=1`, fb731ece and df032f59) records, per core and per QSA layer:
- the flash stage's busy cycles, from entry to its final barrier;
- the union of KV blocks;
- the KV DMA wait;
- the tiles.

`qwen38-pf-run --tokens-file` (e4eef5db) dumps all 4 x 120 cores after each chunk. Without the flag, the images are byte-identical
to the serving build.

**Runs (`probes/p1/ql/u20b/`).** Our Q2_0 weights at serving clocks, on the code-review speed prompts (32,055 and 128,055 tokens),
2 runs each. The runs were identical, and the probe's slowest-core sum equals the tool's own flash timer (446.6 vs 445.6 ms;
2,276 vs 2,273 ms).

| prompt | prefill (device) | flash, slowest core | flash, mean core | tail | tail / prefill | KV DMA wait |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,055 | 2,520 ms | 446.6 ms | 384.3 ms | 13.9% | **2.5%** | 1.2% |
| 128,055 | 11,673 ms | 2,276 ms | 1,931 ms | 15.2% | **3.0%** | 0.9% |

| chunk positions (128K run) | slowest core per layer, summed | mean core | w < 64 mean | w >= 64 mean | union blocks / tile |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K-32K | 396.5 ms | 348.7 ms | 356.9 ms | 339.3 ms | 1,009 |
| 32K-64K | 589.0 ms | 498.8 ms | 520.0 ms | 474.6 ms | 1,081 |
| 64K-96K | 624.3 ms | 528.7 ms | 552.0 ms | 502.0 ms | 1,144 |
| 96K-128K | 606.5 ms | 501.8 ms | 527.1 ms | 473.0 ms | 1,176 |

- **Upper bound.** A perfect balancer would save the whole tail: 2.5% of 32K prefill and 3.0% of 128K. A KV-span split can recover
  only part of it, since each extra part pays a Q read, a union build or list copy, a first slab and a merge. U2-0's bar (3% of 32K
  prefill) is above the upper bound, so **U2-1 (the KV split) is not built.**
- **Where the tail comes from.** Above 32K the w < 64 group (2 qb8 + 5 qb4 tiles) runs about 10% longer than the w >= 64 group
  (8 qb4). Neighbouring tokens share fewer blocks there, so a qb8 tile costs about two qb4 tiles. 1,024 qb4 tiles over 120 cores
  is 8.53 a core, so the granularity alone leaves about 5.5%.
- **KV DMA wait is about 1% of busy time.** The flash stage is not limited by DRAM.
- **Larger items at 128K, outside U2:** the indexer takes 1,919 ms (16.4% of prefill). Each tile's start-up (the Q read, the
  selection reads, the scalar union build) runs before its first KV wait; the analysis estimates 4-9% of flash.
