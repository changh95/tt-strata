# P1 RP2a: the gated residual (hyper-connection read and write) as a slab drop-in

Part of the prefill redesign (`docs/tt/prefill-redesign-plan.md` RP2, the order in `docs/tt/prefill-redesign.md`). The d1s profile
(`docs/tt/evidence/p1-prefill-rp0-d1s-2026-12-04.json`) puts the gated residual (`hc`) at 119.2 ms of a 2048-row slab, P 0 and near
30K alike: 2,880 ops, 60 a layer. All-gather 27.2, binary ops 25.1, the two projections 14.9, slices 12.4, concats 10.6, unary 7.6,
reduces 6.9, the RMS pre / post 9.5.

## 1. The math

The demo's reference (`reference.py:42-80`, its TP4 form `tt/gr.py:209-254`), per token. B = 4 branches, H = 2560 (640 a chip at TP4),
rank 320:

- read: `inv[b] = rsqrt(sum over the chips of sum_h r[b, h]^2 / H + 1e-6)`; `n = r * inv * (1 + gamma) / 4`;
  `p = sum over the chips of flat(n) @ down_inject` (320 rank columns, 4 inject columns, 60 zero); `low = silu(p)`;
  `gate = sigmoid(low @ up)`; `block = sum_b gate * n`; `inj = 2 * sigmoid(p[320:324])`.
- write: `out[b] = r[b] + inj[b] * y` (y: the attention's or the MoE's output).

The device holds the residual branch-major, `[1, 4, rows, 640]` BF16 per chip, the 1/4 branch mean folded into `norm_scale`
(`ttnn/gr.py:202-262`). The read's two collectives: the RMS statistics' all-gather and the partial row's all-gather (fp32), each
followed by a local sum. The write is local.

## 2. The drop-in (design, 2026-12-04)

- **Hook:** `read_rows` (demo `ttnn/gr.py:766`), after its rows check (:777), for `is_slab_rows(rows)` (the slab chain is :779-1046);
  `write_rows` (:1048), after its block and residual checks (:1052-1053), before the injection's shape check (:1054-1058), so the state
  can carry our injection's layout. The callers: `layer.py:1442`, `:1473`, `:1481`, `:1490` (the backbone slab path, 48 layers x attn
  and mlp). The MTP layer's GR runs at 128 rows (`mtp_v2.py:1104-1164`) and is not touched. gr_write's per-instance `write_rows` hands
  a slab back to the class method (`ttnn/fused/gr_write/__init__.py:139-147`). A patch `tt/patches/p1-slab-gr/0001`
  (`QWEN38_SLAB_GR=module:object` with `read_rows` / `write_rows`, off by default), as RP1's and RP3a's.
- **What it takes over** (per read, today 26 ops; per write 3): K-stats (rms_norm_pre_all_gather and its reshape), K-norm
  (rms_norm_post_all_gather, 4 slices and a concat, the gamma multiply), K-mid (fast_reduce_nc, typecast, slice, silu, the sigmoid
  multiply for the injection), K-gate (sigmoid, multiply, 4 slices and a concat, fast_reduce_nc), K-write (permute, multiply, add). It
  keeps the TP layout, the 2 all-gathers and the 2 `prefill_linear` projections per read: 50 of about 58 ops a layer; 2,880 ops a slab
  become 864.
- **Programs a layer:** a read is K-stats, all-gather, K-norm, matmul, all-gather, K-mid, matmul, K-gate (8); a write K-write (1); 18 a
  layer against 58. Later: the write also emits the next read's sums of squares (16 a layer, one residual read less): attn's write
  and mlp's read are back to back (`layer.py:1473`, `:1481`).
- **Estimate near 30K:** of hc's 119.2 ms, the all-gathers (27.2) and the projections (14.9) stay; the 77 ms of the rest become about
  25-35 (about 93 MB of DRAM traffic a read and write per chip, 8.9 GB a slab, about 23 ms at 384 GB/s, plus program overhead): -42
  to -52 ms a slab; with the two projections on tuned configs (RP0 D3b: 177 TFLOPS, today about 52), -52 to -62.
- **dtype and accumulation:** the residual BF16 in and out (the demo's contract). The sums of squares in fp32 (the demo's stats tile
  is BF16), their all-gather in fp32, rsqrt in fp32. `n` in fp32, one rounding to BF16 (the demo rounds the RMS unit, then the gamma
  product). The projections are the demo's (HiFi4, fp32 accumulation, fp32 partial out); the 4-chip sum in fp32, chip order 0..3
  (as fast_reduce_nc); silu and 2 sigmoid in fp32 on the SFPU, approx off; `low` to BF16 for the up projection; the injection kept in
  fp32. The gate's sum over the branches accumulated in fp32, the block rounded once (the demo: three times). The write in fp32,
  rounded once (the demo: twice). The FPU where both operands are BF16, the SFPU for fp32 operands and the transcendentals; HiFi4,
  fp32 DEST. Not bit-equal to the demo by design; the gate is RP1's and RP3a's: per chip, ours no further from the float64 oracle than
  the demo; records, Ref A' and G7 at the serving change.
- **DeepSeek V4.1-Flash's mHC** (4 streams of 5,120, 1,280 a chip at TP4; F32 parameters; 20 Sinkhorn iterations): K-stats, the
  all-gather and K-norm carry, twice the width. The projections become H_pre (4), H_post (4) and H_res (16) a token: one small
  matmul; Qwen's rank-320 gate has no counterpart. K-mid gains Sinkhorn-Knopp on a 4 x 4 a token (new). K-gate becomes a weighted
  stream sum (a scalar H_pre a stream instead of a gate per element); K-write goes from diagonal (`r[b] + inj[b] * y`) to a mix
  (`sum_c H_res[b, c] * r[c] + H_post[b] * y`): the same data flow, 4 residual tiles read per output tile.

## 3. Step (a): the tap (before any kernel)

`tt/tools/slab_check.py gr` (`tt/slab/gr_tap.py`, `tt/slab/gr_stats.py`):
- The engine opens with the serving config's args; the tap wraps the demo's `read_rows` / `write_rows` in the process (no demo patch;
  after the engine's environment check, before the warm passes, as `prefill_blocks.install`) for the `--gr-layers` backbone layers,
  attn and mlp, and keeps device copies of the 2048-row slab's residual in, block out, injection, block written and residual out
  (about 26 MB a chip and block; refreshed by every slab replay, as the QSA tap's).
- Two requests (`qsa`'s): a 2,560-token cut (a 2048-row slab from position 0) and code-review-32000-r0 (its last 2048-row slab).
- After each, per (layer, block): the tapped tensors and, once, the layer's device GR weights (norm_scale, down_inject, up, read back
  per chip) to the host; then the float64 oracle on those inputs and weights (`gr_stats.read` / `write`, checked against the demo's
  reference in `tt/tests/test_slab_gr_tap.py`), per chip: the demo's block, injection and written residual against it; the write
  alone (the demo's injection, float64) against the demo's; and models of the demo's BF16 roundings (`gr_stats.ROUNDINGS`, each with
  its gr.py line): all of them (`demo`: it should land on the demo), the outputs only (`floor`: what any BF16 kernel has, our
  target), and each alone, to see which one makes the demo's error.
- Reporting only (verdict_contract: shapes, finite, the injection the same on every chip; the replay passes). The numbers set the
  accuracy gate for step (b), our kernels on the same tapped inputs.
