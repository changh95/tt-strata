# P1 prefill redesign: as built

The plan is `docs/tt/prefill-redesign-plan.md` (Option 2a, its kernels first as drop-ins inside the demo's slab). This file records what
is built and measured, and the order of the next steps.

**In serving** (make_run_config's default, `run-configs/t2-qwen-pack-resident-mtp-slabmoe-slabqsa.json`):
- RP1, the slab MoE (`tt/slab/moe.py`, `--prefill-moe slab`): `docs/tt/prefill-rp1-slab-moe.md`.
- RP3a, the union-tile QSA attention (`tt/slab/qsa.py`, `--prefill-qsa slab`): `docs/tt/prefill-rp3-qsa.md`.
- Prompt at 32K: 32,055 tokens in 9.23 s, 3,473 tok/s (the stop line: 5,692).

## The slab after RP1 and RP3a (RP0 D1 again: d1s, 2026-12-04)

`docs/tt/evidence/p1-prefill-rp0-d1s-2026-12-04.json`; `probes/p1/rp0/rp0-d1s.sh`, queue165. The method is RP0 D1's
(`tt/tools/decode_profile.py --device-profiler --block-labels --drain-each-replay`, `tt/tools/prefill_blocks.py analyze`) on
code-review-32000-r0 with the serving prefill; the decode in the profiled run is the demo's with MTP 4, as in D1 (the resident's
programs leave 2,192 B of kernel config buffer at KCB 40, and the profiler grows every kernel). All 15 slabs complete (11,713-11,779
ops). Device kernel ms per 2048-row slab:

| Block | P 0 | P 30,208 | D1 (the demo's slab) P 0 / 30K |
| --- | --- | --- | --- |
| hc (gated residual read / write, norms) | 119.2 | 119.2 | 119.6 / 119.6 |
| gdn | 93.2 | 94.0 | 92.7 / 94.0 |
| moe.slab (RP1) | 83.4 | 85.8 | moe.compute + combine 289.0 / 290.5 |
| qsa.indexer | 71.5 | 71.5 | 72.3 / 72.4 |
| qsa.slab (RP3a) + qsa.attention | 20.7 | 59.0 | 90.3 / 136.5 |
| ple | 36.0 | 37.2 | 36.0 / 37.3 |
| moe.router_shared | 28.5 | 28.6 | 28.6 / 28.6 |
| moe.reduce | 30.5 | 27.7 | 49.8 / 43.6 |
| mtp | 19.1 | 21.9 | 29.5 / 33.9 |
| qsa.proj | 20.9 | 21.2 | 20.4 / 20.4 |
| qsa.cache_write, outside | 5.9 | 5.9 | 6.0 / 5.9 |
| **Slab** | **529.0** | **572.0** | **834.1 / 882.7** |

- Every slab from P 2,048 to P 30,208 takes 535-576 ms (mean 555; D1 877). The context adds 43 ms a slab, 38 of it in our QSA kernel.
- By category near 30K: generic (our kernels) 153, collective 120, layout 113, eltwise 72, matmul 59, attention 21, reduce 18, norm 16.
- Collectives near 30K by block: hc 27.2, the indexer 27.4, moe.reduce 24.3, gdn 14.7, ple 13.1, qsa.proj 7.9, mtp 5.3.
- hc: 2,880 ops (60 a layer): all-gather 27.2, binary 25.1, matmul 14.9, slice 12.4, concat 10.6, unary 7.6, reduce 6.9, the RMS
  pre / post 9.5. gdn: matmul 17.3, slice 11.0, tilize 10.9, reduce-scatter 7.9, the chunk kernel 7.6, all-gather 6.9, copy 6.4. The
  indexer: all-gather 27.4, score 11.8, layout 15.6. PLE: 96 all-gathers, 13.1.
- Host (the serving config itself, no profiler): 540 ms per 2048 rows; the host's slab prepare (about 40 ms) overlaps the device, which
  is busy throughout, so a slab's wall time is about its kernel sum.

## The order of the next steps (2026-12-04)

The stop line at 32K (5,692 tok/s) is about 5.6 s a request against 9.23: about -240 ms a slab from 572. No single block closes it.
Estimates near 30K, each as a drop-in inside the demo's slab (RP1 / RP3a's way: our kernel behind a demo hook, records, Ref A' and G7
at each serving change):

| Step | What it removes | Estimate, ms a slab |
| --- | --- | --- |
| PLE in one pass | 16 passes of 128 rows: 96 all-gathers become 6, the per-pass ops once | -28 to -32 |
| RP2a, the gated residual (HC / norm) | the read's RMS pre / post, the branch slices and concats, the gamma multiply, the reduce / typecast / silu / sigmoid between the projections, the gate and the branch sum, the write's permute, multiply and add: 50 of about 58 ops a layer; it keeps the TP layout, its 2 all-gathers and the 2 projections per read | -45 to -55 (-55 to -62 with the projections on tuned configs) |
| The ring in serving (the owner approved it, 2026-12-05) | the demo's all-gathers (448 a slab, 91-94 ms) follow the fabric and run at about 0.55x the line's (`docs/tt/evidence/p1-fabric-ring-2026-12-04.json`); its reduce-scatters (about 28 ms) name Linear and stay on the line | about -40 |
| RP2b, GDN | the conv window, the layout ops and the chunk kernel in one kernel writing the demo's state layout; the projections and collectives stay | -42 to -50 |
| RP3b, the indexer by query rows across chips | its all-gather (one of the top-512 lists instead), its layout ops | -47 to -57 |

- PLE + RP2a + the ring + GDN: about -155 to -185 ms; with the indexer, -200 to -240, the line only with the tuned projections. The
  ring's share shrinks as RP2 removes all-gathers, so RP2a-2 (the SP residual) and the rest (router / shared expert, the MoE reduce,
  qsa.proj) are the reserve. The order: PLE first (small; its serving change shares RP2a's records round), RP2a, the ring (its own
  agent, after decode's D11), the indexer (it carries to DeepSeek), then GDN (Qwen only).
- RP2a carries to DeepSeek V4.1-Flash's mHC (4 streams of 5,120, 20 Sinkhorn iterations): the RMS statistics, their gather and the
  normalisation are the same; the read's weighted stream sum and the write's stream mix generalise ours; Sinkhorn is new. The indexer
  also carries (its top-512 compressed sparse attention). GDN does not (no linear attention there).
