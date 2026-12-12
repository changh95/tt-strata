# tt-lab upstream (GitHub tenstorrent/tt-lab), December 2026: what our engine can take

Read on 2026-12-13 (owner's request). No code was taken yet.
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
