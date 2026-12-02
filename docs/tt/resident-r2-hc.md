# R2 design study: hyper-connections (GR read/write, final mixer) and PLE in the resident engine

Read-only study, 2026-12-02. No device runs, no repo edits. Paths are abbreviated:
- `demo/` = `strata-deps/tt-metal/models/demos/blackhole/qwen38_flash_next/`
- `res/` = `tt/resident/` (engine in `res/qwen36_resident/`, kernels in `res/qwen36_resident/kernels/`)
- `quant/` = `tt/quant/`; `docs/tt/evidence/` and `tt/ref/` are under ``
- Pack = `strata-data/packs/ista-qwen3.8-flash-next-gsq-rco/*-Q2_0-*.gguf`. I read its tensor table with
  `tt/tools/gguf_header.py` (`read_header`, gguf_header.py:79-105), headers only (script in the scratchpad `scripts/hdr.py`).

Numbers marked **(computed)** are my arithmetic from the cited shapes. Numbers marked **(estimate)** are not measured anywhere.

---------------------------------------------------------------------------------------------------------------------

## 0. Corrections to the brief (they change the design)

1. **At batch 1 the hub neither holds the residual nor runs RMSNorm.**
   - The hub's BRISC only moves data: it gathers the streamers' partials, line-multicasts its slot over fabric, waits for the peers and multicasts x to the streamers (mlp_hub.cpp:4-16, 565, 588, 605, 670-698).
   - The hub's compute only sums the 4 chips' slots in pairs in fp32 DEST and packs bf16 x (hub_compute.cpp:4-6, 76-98).
   - The residual is added by **chip 0's streamers**, folded into their partial (`project_to_partial`/`add_residual`, streamer_compute.cpp:556-566, 384-418).
   - The hub residual (`kHubRes`) exists only for row groups with bfp8 slots (mlp_hub.cpp:159, 181; model.py:860).
   - **Every streamer holds a replica of x and runs the RMSNorm itself** (model.py:8-9; streamer_compute.cpp:311-338, called at 621/634/650/662).
   - The norm weights are folded into the next projection's rows (model.py:16-18; weights.py:7, 49-51; streamer_common.hpp:8). The kernel's norm has no weight.
2. **The low-rank mixing is not 2560x320.**
   - `down` is [320, 10240] and `up` is [10240, 320] (tt/gr.py:112-117). They contract over all four branches at once: the flat index is branch*2560 + j (reference.py:56-59).
   - Per chip, with the demo's TP4 ownership, the slices are [2560 -> 352] (down+inject) and [320 -> 2560] (up) (ttnn/gr.py:96-101).
3. **PLE enters at 0-based layer 1.**
   - `ple_layer_ids=[2]` is 1-based (config.py:146). `ple_checkpoint_layer = ids[0] - 1` (config.py:202).
   - It is applied before layer 1's attention GR read (tt/layer.py:73-75, 106-111, 114).
4. **The pack holds no norm tensors** besides the HC/PLE ones: no `attn_norm`, `ffn_norm` or `output_norm` (header listing).
   - Flash-Next blocks get the GR's block input with no further norm (tt/gdn.py:263-281, tt/moe.py:288-294).
   - The LM head takes the final mixer's output directly (tt/model.py:359-362).

---------------------------------------------------------------------------------------------------------------------

## 1. The exact decode math (batch 1)

Constants: hidden H=2560, branches B=4 (`hc_count`), rank 320 (`hc_lowrank`), eps=1e-6, 48 layers (config.py:112-118). Residual width
4H=10240 (config.py:72-74).

### 1.1 State and initialisation
- The residual state R is [4, 2560], branch-major flat [10240] (reference.py:53-59).
- At the start of a step every branch is the token embedding: `embed(input_ids).repeat(1, 1, 4)` (tt/model.py:333).
- The embedding table is `model.language_model.embed_tokens.weight` [248320, 2560] (tt/model.py:27, 209-211). In the pack it is
  `token_embd.weight` Q3_K.

### 1.2 Zero-centred RMSNorm used everywhere
- `zcrms(x, w, eps, group)`: fp32 variance per group, then `(x_f32 * rsqrt(mean(x^2) + eps) * (1 + w_f32)).to(input dtype)` (reference.py:19-39).
- With `group_size=2560` each branch is normalised on its own (reference.py:32-36).
- The checkpoint stores w (zero-centred). The GGUF pack stores 1+w as F32, and `pack_source` subtracts 1 (pack_source.py:47-50, 96-100).

### 1.3 GR read: block input from the 4 branches (one per block: `attn` and `mlp` of every layer)
Weights, with prefix `model.language_model.layers.{l}.{attn|mlp}_hyper_connection.` (tt/gr.py:58, 103-117; pack names pack_source.py:96-100,
GGUF types from the header listing):

| field | checkpoint name | shape | pack (GGUF) | pack type |
|---|---|---|---|---|
| norm w | `hc_norm.weight` | [10240] | `blk.L.hc_{attn,ffn}_norm.weight` (stores 1+w) | F32 |
| down | `input_mix_weight_down.weight` | [320, 10240] | `blk.L.hc_{attn,ffn}_down.weight` | BF16 |
| up | `input_mix_weight_up.weight` | [10240, 320] | `blk.L.hc_{attn,ffn}_up.weight` | BF16 |
| inject | `block_inject_weight.weight` | [4, 10240] | `blk.L.hc_{attn,ffn}_inject.weight` | BF16 |

Math (reference.py:42-60 for the read, tt/gr.py:169-180 for the injection):
```
N_b   = zcrms(R_b, w_b, 1e-6)                       b = 0..3, each over its 2560     -> N [10240] (bf16 in the oracle)
D     = (N @ down^T) / 4                             [320]
L     = silu(D)                                      [320]
G     = sigmoid(L @ up^T)  viewed [4, 2560]
x_in  = mean_b (G_b * N_b)                           [2560]  = the block's input (no other norm)
a     = 2 * sigmoid((N @ inject^T) / 4)              [4]     injection coefficients
```

### 1.4 GR write: block output into the 4 branches
```
R_b <- R_b + a_b * y           y = block(x_in) [2560]     (tt/gr.py:182-188; reference.py:63-80)
```
- R here is the residual from *before* the read (the state keeps it, tt/gr.py:180).
- The write has no weights of its own: the coefficient comes from `inject` in the read.

### 1.5 Layer order (tt/layer.py:98-131)
```
if l == 1:  R <- R + PLE(R, token)                  (tt/layer.py:106-111)
x_in, a = GR_attn.read(R);  y = mixer(x_in)  (GDN or QSA);  R <- GR_attn.write(y)      (114-126)
x_in, a = GR_mlp.read(R);   y = MoE(x_in);                  R <- GR_mlp.write(y)       (128-130)
```

### 1.6 Final mixer: LM-head input
- Prefix `model.language_model.hyper_connection_mixer.` with `hc_norm.weight` [10240], `input_mix_weight_down.weight` [320, 10240] and
  `input_mix_weight_up.weight` [10240, 320] (tt/model.py:63-119).
- Pack names: `output_hc_norm.weight` (F32, stores 1+w), `output_hc_down.weight` (BF16), `output_hc_up.weight` (BF16) (pack_source.py:141-143,
  header listing).
- It is the GR read without injection: `h = gated_residual_read(R)` (tt/model.py:150-160).
- Then `logits = h @ lm_head^T` (tt/model.py:242-248, 359-362). There is no final RMSNorm (no `output_norm` in the pack).
- `lm_head.weight` is the GGUF `output.weight`, Q5_K.

### 1.7 Dtypes and precision points
**CPU oracle (`tt/`):**
- Everything is bf16 tensors: the residual is required bf16 (tt/layer.py:100-101).
- Norm statistics are computed in fp32 (reference.py:28-30).

**Demo's TTNN device path (ttnn/gr.py):**
- The residual stays bf16 (ttnn/gr.py:486).
- gamma = (1+w)/4 is kept fp32, with the /4 branch mean folded in (ttnn/gr.py:216-221). That one fold covers all three /4 in the math (D, the
  inject logits and the branch mean).
- down and inject are fused into one matmul. Its N is 384 = 320 down columns + 1 tile holding the 4 inject columns + 1 zero tile
  (ttnn/gr.py:56-63).
- The partial is **fp32 up to the TP sum, rounded once to bf16 after the all-reduce** (ttnn/gr.py:644-660).
- Then silu (671), the up matmul at HiFi4 with fp32 accumulation (437-443, 686-692), sigmoid (701), the gate multiply (703), the branch sum
  (`fast_reduce_nc`, 709) and 2*sigmoid for the injection (720-729).
- Write: multiply then add, in bf16 (744-749).

**Precedent for the order used in the design below:**
- The demo's fused `gr_recip_last` applies the rsqrt *after* the down projection: u_b = bf16(x_b * gamma_b/4), then one DEST tile per branch,
  then sum_b P_b * recip_b (ttnn/fused/gr_recip_last/__init__.py:4-9; kernels/down_streams_compute.cpp:4-12).
- The demo accepts this as component class (docs/NUMERICS.md:46-47).

**Weight format in the demo:**
- The GR mixers stay BF16 even when the other dense weights are bf8 (ttnn/decode_matmul.py:56-61).
- The final mixer's dtype is configurable; its production default is bf16 (ttnn/final_mixer.py:161, 176-178).

### 1.8 PLE: what is added, where, from what

**Host, every token** (ttnn/ple.py:1-8, 719-743, 813-829; tt/ple.py:87-102):
- The 3-gram hash of (c0, c1, token) gives 16 head ids: 8 bigram heads and 8 trigram heads.
- 16 rows of 160 bf16 each are read from the 128-part table (2,500,012 rows per part; pack_source.py:39-40). The rows are concatenated into
  e [2560] bf16, **5,120 B**.
- The host also keeps the context (c0, c1).
- In the pack the table is `per_layer_token_embd.weight` IQ4_NL [160, 320001536] (header listing; pack_source.py:39-41, 230-238).

**Device, 0-based layer 1 only** (tt/ple.py:131-167, 195-237). Prefix `model.language_model.layers.1.ple.`:

| field | name | shape | pack type |
|---|---|---|---|
| key | `key_proj.weight` | [10240, 2560] | `blk.1.ple_key` **Q2_0** |
| value | `value_proj.weight` | [2560, 2560] | `blk.1.ple_value` BF16 |
| norm_key / norm_query / norm_conv | `norm_*.weight` (zero-centred) | [10240] each | F32 (stores 1+w) |
| conv | `conv1d.weight` | [10240, 1, 4] | `blk.1.ple_conv1d` F16 |

```
K_b  = zcrms((e @ Wk^T)_b, nk_b)                    [4, 2560]   (per-branch groups)        tt/ple.py:215-217
V    = e @ Wv^T                                     [2560]                                  218
Q_b  = zcrms(R_b, nq_b)                             [4, 2560]   (R = residual before PLE)  219-221
s_b  = <K_b, Q_b> / sqrt(2560);  s_b <- sign(s_b) * sqrt(max(|s_b|, 1e-6))                 222-223
GV_b = sigmoid(s_b) * V                             [4, 2560]                               224-225
Nc_b = zcrms(GV_b, nc_b)                            [4, 2560]                               226-228
C    = silu(w0*Nc[t-9] + w1*Nc[t-6] + w2*Nc[t-3] + w3*Nc[t])   depthwise, kernel 4, dilation 3 (= ngram_size)   229-235, reference.py:172-204
R    <- R + GV + C                                  (tt/layer.py:109-110)
```
- **Conv state:** the last 9 Nc rows (the *normalised* rows), 9 x 10240 bf16 = 184,320 B. The demo holds them as 9 fixed bf16 tensors that it
  shifts every step (ttnn/ple.py:290-316, 1206-1222).
- **Demo precision:** the PLE norm weights are fp32 (ttnn/ple.py:194-210). The gate dot product runs in fp32 after typecasting key and query
  (ttnn/ple.py:1173-1186). Key and value weights are bf16.
- **A note that helps checking (not exactness):** since GV_b = sigmoid(s_b) * V exactly, mean(GV_b^2) = sigmoid(s_b)^2 * mean(V^2). The norm
  of GV therefore needs only one extra scalar, ||V||^2.

### 1.9 Equivalent forms the design uses (the algebra, checked against the formulas above)
With g_b = (1 + w_b)/4, r_b = rsqrt(mean_j R_b[j]^2 + eps) and the chip slice S_c = hidden columns [640c, 640c+640):
```
D_ref = sum_b r_b * (R_b . g_b) @ down_b^T                       (the /4 of D is inside g)
      = sum_b r_b * P_b,     P_b = sum_c (R_b[S_c] @ (g_b[S_c] * down_b[:, S_c])^T)   (gamma folded into weight rows; per-branch partial)
J_ref = the same with inject,   a = 2*sigmoid(J)
x_in  = sum_b G_b * (R_b * r_b * g_b)                              (the branch mean's /4 is inside g)
ss_b  = sum_c sum_{j in S_c} R_b[j]^2,   r_b = rsqrt(ss_b/2560 + eps)
```
- P_b and the per-chip ss partial are both linear sums over chips, so they can share **one** all-reduce.
- r_b is applied after the all-reduce. This is the `gr_recip_last` order (component class, docs/NUMERICS.md:46-47).

---------------------------------------------------------------------------------------------------------------------

## 2. Cost per token (computed)

### 2.1 HC read and write
- **Weights per GR:** 3,276,800 (down) + 3,276,800 (up) + 40,960 (inject) = 6,594,560 params, plus the 10,240 fp32 norm.
- **Per layer:** 2 GRs = 13.19 M params. **Per token:** 96 GRs + the final mixer (6.55 M) = **639.6 M params**.
- **FLOPs:** about 6.59 M MAC per GR = 13.2 MFLOP. **About 1.28 GFLOP per token** in total, 0.32 GFLOP per chip.
- **Elementwise work per GR, whole model:** about 82 K element ops (norm 3x10240, sigmoid 10240, gate multiply 10240, branch sum 7680, write
  2x10240).
  - At 1/4 per chip, this is about 20 K element ops, or 20 tiles of 1024 elements.
  - Its cost is per-tile-op overhead, not FLOPs.
- **Write:** 10,240 multiply-adds (2,560 per chip), no weights.

Weight bytes per chip per token, with TP4 by the demo's ownership:
- down+inject per chip: [2560 x 352] = 880 tiles. up per chip: [320 x 2560] = 800 tiles.
- Final mixer per chip: [2560 x 320] + [320 x 2560].

| format | per GR per chip | per token per chip (96 GR + final) | DRAM time @ 400 / 450 GB/s |
|---|---|---|---|
| bf16 (the demo's choice) | 3.44 MB | 333.6 MB | 0.83 / 0.74 ms |
| bfp8 (engine `PROJ_DT`) | 1.83 MB | **177.2 MB** | 0.44 / 0.39 ms |
| bfp4 | 0.97 MB | 93.8 MB | 0.23 / 0.21 ms |

Gamma tiles for the gate add about 10 KB per GR per chip, about 1 MB per token.

How these compare with the rest of the step:
- The R1 48-layer skeleton (GDN + shared expert + 27B-shaped attention) streams about 1.22 GB per chip **(computed)** from Dims (model.py:379-406)
  and the dtypes (model.py:67-73). It ran in 3.567 ms (docs/tt/evidence/p1-r1-gdn-2026-12-02.json "skeleton_step"), about 343 GB/s per chip.
- **HC at bfp8 adds about 14.5% to the skeleton's bytes, about 0.5 ms per token at that rate.**
- Alternatives that replicate HC weights to save fabric rounds (see §4.5):
  - up replicated on every chip: +250.7 MB per token per chip at bfp8, +93.4 MB at bfp4.
  - down and up both replicated: 701.9 MB per token per chip at bfp8.

### 2.2 PLE, once per token
- **Matmuls:** key 26,214,400 MAC + value 6,553,600 MAC = 32.77 M MAC = **65.5 MFLOP**.
- **Elementwise:** about 0.25 M ops (3 group norms of 10240, 4 dot products, the conv with 4 taps over 10240, adds).
- **Weights in the pack:** key Q2_0 = 7.37 MB, value BF16 = 13.1 MB, norms 123 KB, taps 82 KB.
- **Weights per chip on device** (TP4 by output columns, e replicated):

| format | per chip per token |
|---|---|
| bf16 | 16.4 MB |
| bfp8 | **8.7 MB** (about 20 µs) |
| bfp4 | 4.6 MB |

- **Host input:** 5,120 B per token.
- **Conv state:** 46 KB per chip. Per token, read 3 rows (taps at t-9, t-6, t-3) and write 1, about 20 KB per chip.
- **Verdict:** PLE is under 5% of HC's bytes. Its cost is latency (one extra fabric round) and the host dependency (§4.6), not bandwidth.

### 2.3 Hub, streamers, or split?
- **Matmul bytes: streamers.** 1.83 MB per chip per GR cannot go through one hub core: a single core's NOC read rate makes that hundreds of
  µs per GR.
- **Matmul bytes: stay TP-split.** Replicating them costs 0.25-0.7 GB per chip per token (table above).
- **Elementwise:** about 20 tiles per chip per GR. On one core that is a few µs **(estimate)**, on the critical path in either place.
- **A trap to avoid:** redundant work on 32 streamers takes the same latency as on the hub. Place the elementwise work by data locality and by
  code simplicity, not by parallelism.
- **The real cost is fabric rounds.** With TP-split weights a GR read needs:
  - one all-reduce, of the low-rank partial;
  - one all-gather, of the block input, because the projections need all 2560 columns on every chip (each chip's Wq is column-split by heads
    with full K: flashnext.py:54-73, weights.py:58-76).
- So each half-layer goes from 1 round to 3. §4 places the work accordingly.

---------------------------------------------------------------------------------------------------------------------

## 3. The engine today, and where HC and PLE slot in

### 3.1 Data flow of one half-layer (batch 1, no row groups)
- **x everywhere.** x is replicated on every streamer, 96 tiles of 1x32 bf16 (3072 padded, 2560 real; common.py:66-72; Ht = HIDDEN/32,
  model.py:405).
- **Norm on the streamers.** Each streamer computes `h = x * rsqrt(sum x^2 / HIDDEN_REAL + eps)` (streamer_compute.cpp:311-338; the
  1/sqrt(HIDDEN_REAL) constant is set at model.py:2017; no weight).
- **Projection.** Each streamer streams its column slice of the projection through its weight ring (model.py:5-9; matmul at
  streamer_compute.cpp:75-104).
- **Partial to the hub.** The streamer writes its `nd` columns of the partial (plus x on chip 0) into the hub slot at
  `((par*n + chip)*Ht + pout_off)*64 B` and bumps the hub's gather semaphore (streamer_writer.cpp:217-224).
- **Hub round.** The hub waits for `num_streamers*(s+1)` gathers (mlp_hub.cpp:565). It then line-multicasts its slot to the peers over 1-2
  fabric links (577-590) and waits for their slots (605). Its compute sums the 4 slots in fp32 DEST and packs bf16 x (hub_compute.cpp:47-105).
  The BRISC multicasts x to the streamers' x CB over 1 or 2 NOCs and sets the slots semaphore (mlp_hub.cpp:665-698).
- **Round count.** Rounds per step = 2*layers (+1 with fc) (model.py:2085). Vector size = HIDDEN*2*B bytes = 6 KB at batch 1 (model.py:2086).
- **Step start.** x0 (the embedding row) comes from the token state at `kTokX0` (streamer_common.hpp:131-134; streamer_reader.cpp:123-142).
  The fc mode already carries a *second* vector there (streamer_common.hpp:170). That is the slot pattern for PLE's e row.

### 3.2 L1 today
- **Hub:**
  - CB0 slots: `hub_slots(2) x n(4) x x_views(3)` pages of 2 KB = 48 KB.
  - CB2 x: 3 views = 6 KB.
  - Packet headers (model.py:1576-1596).
  - Most of the hub's 1.5 MB L1 is free.
- **Streamer:**
  - x/h: two aliased CBs of Ht 64-byte tiles, 6 KB each (model.py:1558).
  - The weight ring takes about `L1_WEIGHT_BUDGET` = 1,000,000 B minus the activation CBs (common.py:81; model.py:1095-1110).
  - **Every KB added to a streamer comes out of the ring.**
- **Binary size:** the streamer kernels already sit at the kernel config buffer's size limit (streamer_compute.cpp:46-50, 114, 307-310;
  streamer_writer.cpp:38-41, 94; streamer_reader.cpp:21).

### 3.3 What changes for Flash-Next
- **The residual has 4 branches.** With the demo's ownership each chip owns its hidden slice of all 4 branches: [4, 640] (ttnn/gr.py:4-9;
  tt/gr.py:130-141; config.py:241-243). In fp32 that is 10 KB, or 16 KB padded to one 32x32 view per branch.
  - "4x larger residual in L1" is therefore **not** an L1 problem: 16 KB per streamer, about 1.6% of the ring.
  - Replicating the full R (4x3072 fp32 = 48 KB per streamer) would be 5% of the ring, and needs more elementwise work.
- **No norm before the projections.** The projections consume x_in, so the streamer's `rmsnorm` before them goes away (streamer_compute.cpp:634,
  650) and the LM head's too (662).
- **No residual fold in the partials.** The out-proj and down partials no longer carry x on chip 0 (streamer_compute.cpp:556-566). The round
  delivers y, and the write R_b += a_b*y happens where R lives.
- **New work per GR:** a K-split matmul (down+inject), one all-reduce, a column-split matmul (up), the gate, and an all-gather of x_in.
- **PLE:** one projection entry once per step, one tiny all-reduce, a chip-slice elementwise phase, and a DRAM conv ring like the GDN conv
  history ring (streamer_common.hpp:210-218).
- **Final mixer:** a GR read without inject before the LM head.

---------------------------------------------------------------------------------------------------------------------

## 4. Recommended design for R2

### 4.1 Ownership
- **R_c on the streamers.** Each streamer of chip c keeps `R_c` = [4 branches, 640], fp32, as 4 branch views (640 real + 384 zero). All 32
  streamers of the chip run the same R_c update redundantly, so that any of them can play any HC role.
- **The hub stays a summing and routing core.** It gets one optional post-op (§4.3, step H1). Its vector grows from 3 to **4 views (8 KB)**, so
  that the per-branch partials can sit in branch-aligned views.
- **Hidden layout unchanged.** It stays 3072 padded (Ht = 96) for x_in, y and the projections. Chip c's real slice is tiles [20c, 20c+20).

### 4.2 Per-chip HC weights per GR, built by `flashnext.py` from the pack
| entry | K x N per chip | content | bfp8 |
|---|---|---|---|
| `kHcDJ` | 2560 (80 tiles: rows (b, j in S_c)) x 352 (11 tiles) | rows scaled by g_b[j] = (1+w_b[j])/4 (fold as weights.py:49-51); columns = down (320) \| inject (4) \| 0 (28) | 957 KB |
| `kHcUp` | 320 (10 tiles) x 2560 (80 tiles, ordered (hidden tile j, branch b)) | up rows (b, j in S_c), transposed | 870 KB |
| gamma | [4, 640] fp32 | g_b[j] for the gate operand (small DRAM tensor, read 512 B per up-streamer per GR) | about 10 KB |

The final mixer uses the same two entries with N=320 (no inject).

### 4.3 One half-layer, step by step (S = streamers of chip c, H = hub)
```
 (y of the previous half lands in the streamers' x CB through today's Y round; at the step start x0 instead)
 S1  write:   R_c[b] += a_b * y[S_c]      (fp32; a from the previous GR's H1; at step start R_c[b] = x0[S_c] for every b)
 S2  ss_c[b] = sum R_c[b]^2 (fp32, one streamer reports it);  in0 = bf16(R_c) (80 tiles)
 S3  11 streamers (column tile t of kHcDJ): custom_mm with K-block k accumulated into DEST tile b(k)  -> P_{b,t} (4 tiles)
     -> hub slot view b, tile t;  ss -> view 0 tile 12;  every other slot tile is written as zero (or the hub zeroes its own slot)
 H1  ROUND 1 (all-reduce, existing machinery, 4 views): sum of the 4 chips in fp32 DEST
     post-op on the hub compute: r_b = rsqrt(ss_b/2560 + eps) (SFPU, then read_tile_value as hub_compute.cpp:38-41 does);
     DJ = sum_b r_b * view_b (binop-with-scalar, as streamer_compute.cpp:216-224);  L = bf16(silu(bf16(DJ[0:320])));
     a = bf16(2*sigmoid(DJ[320:324]));  multicast [L | r | a]
 S4  20 streamers (hidden tile j of S_c): G_{b,j} = sigmoid(L @ kHcUp[:, (j,b)]) (4 DEST tiles);
     u = bf16(R_c[b,j] * r_b * gamma[b,j]);  x_in[j] = sum_b G_{b,j} * u_{b,j}  -> hub slot tile 20c + j, zeros elsewhere
 H2  ROUND 2 (the same machinery: a sum of disjoint slots is a gather): multicast x_in (96 tiles, padding stays 0)
 S5  today's mixer or MLP path with h = x_in (no rmsnorm);  partial without the chip-0 residual
 H3  ROUND 3 (today's round): y = sum of partials -> multicast  (-> S1 of the next half)
```

**Why it maps onto the engine with few hub changes:**
- All three rounds are "streamers write column pieces, the hub sums 4 slots, the hub multicasts". That is exactly the existing round.
- Only the round count changes (6 per layer instead of 2), plus the vector size (4 views), plus the H1 post-op. The post-op could instead run
  redundantly on the streamers; that leaves hub_compute.cpp untouched.

**Per-branch DEST accumulation:**
- The engine's row-group matmul already does it: `mm_groups_step` puts each group into its own DEST tile (streamer_compute.cpp:112-123).
- The demo's `down_streams_compute.cpp:4-6` is the GR precedent.

**Ring order per half-layer:** kHcDJ, kHcUp, then [kQkvz|kQkvg], kOut (or kGateUp, kDown). The reader prefetches the HC entries while the
compute waits for rounds.

### 4.4 Final mixer and LM head
- After the last layer's mlp write: S1-S4 with the output mixer (no `a`), then the gather round, then `h` goes to the existing LM-head matmul
  without rmsnorm (streamer_compute.cpp:661-666).
- Two extra rounds per step.
- The LM-head weights get no norm folded in (unlike the 27B's `lm_head`, weights.py:173-182).

### 4.5 Rounds per token, and the main alternative
**Recommended design:**
- 6 rounds per layer x 48 + 2 (final mixer) + 1 (PLE) = **291 rounds**, against 96 today.
- At about 5 µs per round, the extra 195 rounds add about 1.0 ms of latency on the critical path **(estimate)**. Part of it hides behind the
  ring's prefetch while the step is DRAM-bound.
- The round latency R has **not been measured** on our pin: `ccl_allreduce_bench` has no driver (docs/tt/evidence/p1-r0-...json "reading").

**Alternative G, if R turns out large:**
- Replicate `up` on every chip: all 80 hidden tiles, 2.5 per streamer.
- Exchange the x_in tiles inside the chip over NOC, using the MLP act-slice exchange pattern (streamer_writer.cpp:4-9). Round 2 disappears:
  2 rounds per half-layer.
- Extra cost: +93 MB per token per chip with `up` in bfp4, +251 MB in bfp8.
- Each streamer then needs R at its own hidden tiles from other chips' slices. y is replicated, so that part is easy. But **PLE's output must then
  be all-gathered too**, once per token.

Decide between the two from timelines (§5, step D0), not now.

### 4.6 PLE in the engine
**Launch split (plan principle 4: `the approved P1 stage 3 plan:31`):**
- Launch A = layer 0. Launch B = PLE + layers 1..47 + final mixer + LM head + feed. This mirrors the demo's HEAD/TAIL split with
  `GENERIC_HEAD_LAYERS = 1` (ttnn/model.py:93-97).
- The host reads the token after B(t), hashes, reads the 16 rows (`lookup_token`, ttnn/ple.py:813-829) and writes e into B's token state. A(t+1)
  runs meanwhile.
- R_c is handed from A to B through DRAM: one streamer per chip writes 10-16 KB at the end of A.
- B needs a layer-index offset, because `is_attn(l)` assumes the step starts at layer 0 (streamer_common.hpp:208).

**PLE phases at the start of B:**
- **P0:** the `kPle` entry: e (80 tiles) times [key columns (b, j in S_c) | value columns j in S_c] = 100 column tiles over 32 streamers,
  8.7 MB per chip in bfp8. The k and v tiles are exchanged inside the chip (act-exchange pattern).
- **P1:** chip-slice partials: ||Kraw_b||^2, ||R_b||^2, <Kraw_b*(1+nk_b), R_b*(1+nq_b)>, ||V||^2. That is 13 fp32 values in one slot tile.
- **Round:** all-reduce.
- **P2** (every streamer, chip slice):
  - s_b, sign*sqrt, sigmoid, GV, then Nc = GV * rsqrt(sigmoid^2 * ||V||^2/2560 + eps) * (1+nc).
  - Taps from the conv ring slots t-9, t-6, t-3 (DRAM, chip slice), C = silu(...), then R_c += GV + C.
  - Streamer 0 writes Nc into ring slot t.
- **Then** layer 1's attention GR read starts at S2.

**Inputs that land on the streamers:**
- The PLE norms and taps can stream as part of the `kPle` entry.
- The e row is a second token-state vector, as in fc mode (streamer_common.hpp:170).

### 4.7 L1 after R2 (computed)
- **Streamer (launch B):**
  - R_c fp32: 16 KB. in0 bf16: 5 KB. G/u/gate scratch: about 16 KB. x CB grows from 96 to 128 tiles: +2 KB. gamma: 0.5 KB.
  - Total about 40 KB, so the ring shrinks by about 4%. `act_bytes` (model.py:1095-1098) must count these buffers.
  - PLE adds a few tens of KB of scratch, in B only, unless the PLE norms and taps are streamed through the ring.
- **Hub:** slots grow from 48 to 64 KB, x to 8 KB, plus post-op scratch of a few KB. That is negligible next to 1.5 MB.

---------------------------------------------------------------------------------------------------------------------

## 5. Implementation plan

The plan's R2 check is "layer residual PCC ≥ 0.999 against the `tt/gr.py` oracle" (plan :52-53).

### C0. Weights (device-free)
In `res/flashnext.py`, add `hc_gr(src, l, block, d)`, `hc_final(src, d)` and `ple_weights(src, d)`:
- The pack's checkpoint-named tensors (`PackSource.get`, flashnext.py:33-45).
- Gamma g = (1+w)/4. **Note:** `pack_source.build` already subtracted 1 (pack_source.py:96-100), so add it back.
- Fold g into the kHcDJ rows. Build the (j, b)-ordered kHcUp. Round to the device formats with `quantize` (common.py:179-180), as R1 does.
- **Constraint:** the HC entries' K-block size `sb` must divide the 20 K tiles of one branch. `block_geometry` would pick 16 for Kt=80 bfp8
  (common.py:91-99), so pass a `max_block` that yields sb = 10 or 4.

### C1. Engine reference (device-free)
Change `torch_step` (model.py:516-598):
- **State.** `State` gets R ([4, 2560] fp32, chips concatenated) instead of x, and the PLE conv ring [9, 4, 2560] bf16.
- **Read.** `hc_read(R, gw)` follows §1.9 at the device's rounding points:
  - per-chip P_b rounded to bf16 in the slot, summed in fp32;
  - r applied after the sum;
  - L and a in bf16;
  - u = bf16(R*r*g);
  - x_in in bf16.
- **Write.** `hc_write(R, a, y)`: y in bf16 (the hub packs bf16), R in fp32.
- **Layer loop.**
  - Replace lines 525/586: `h = bf16(rmsnorm(x))` becomes `h, a = hc_read(R, ...)`.
  - Drop `+ (x if chip == 0 else 0)` (550, 583).
  - Replace `x = sum(parts)` (585) with `R = hc_write(R, a, sum(parts))`.
  - Insert `ple(R, e, ...)` before layer 1's read.
  - Replace the LM-head norm (595-597) with `hc_read(R, final)`.
- **Switch.** Keep all of this under `RESIDENT_MODEL=flashnext` (common.py:69-79).
- **Weight dict.** New kinds `w["hc"]` and `w["hc_out"]` with per-layer copies `l % copies`, as for `mlp`.

### C2. `res/r2_check.py cpu` against the demo's own CPU oracle (pure functions, no Qwen38Config needed)
- **(a) Algebra.** Random R (bf16, with a realistic scale), real layer-l GR weights in **bf16**:
  - `reference.gated_residual_read` / `gated_residual_write` (reference.py:42-80) against `hc_read`/`hc_write`.
  - Expect PCC ≈ 1 for x_in, a and R'. This proves the fold, the per-branch order and the slices.
  - Then with **bfp8** weights: this is the pure format error. **Decision point: bfp8 vs bf16 for the GR weights.**
- **(b) Chain.** Layers [0, 1, 2] + one empty attention layer (as r1_check, flashnext.py:95-115). The demo chain is
  `gated_residual_read -> Qwen38GDN (F.demo_gdn) -> gated_residual_write -> read -> shared expert -> write`, run for 6+ steps.
  Pass: per-layer R PCC ≥ 0.999.
- **(c) PLE.**
  - `Qwen38PLEWeights` is a plain dataclass (tt/ple.py:111-125). Build it from the pack.
  - Use `Qwen38PLE` (tt/ple.py:186-237) with a stub `embedding`:
    - it needs `.config.ple_checkpoint_layer = 1` and `.config.ngram_size = 3`, checked at tt/ple.py:190 and 209;
    - and `.lookup(ids, ctx)` that returns the pack's rows, from `pack_source.ple_rows` (pack_source.py:230-238) plus the hash from
      `reference.ngram_token_ids` (reference.py:311-343).
  - Run 12 or more steps, so that the 9-row conv state fills.
- **(d) Final mixer.** `gated_residual_read` with the `output_hc` weights.
- **(e) Optional, full depth.** The fp32 Ref A oracle (tt/ref/ref_oracle.py, ref_a.py with the pack) with `layer_observer` (tt/model.py:316-358)
  gives the residual trajectory over 48 layers.
- **(f) Per-chip intermediates for debugging.** `Qwen38GatedResidual.read_tp4` / `write_tp4` (tt/gr.py:209-254) give per-chip block shards in
  exactly this ownership. They need a `Qwen38Config.from_checkpoint` on the original config.json.

### D0. Measure the round latency (device, before any kernel change)
- Run the R1 skeleton (48 layers, random weights) with the hub and streamer timelines (`hub_ts`: model.py:1399-1400; `summarize_hub`: tests/dfl_e2.py:289-318).
- Record send / peers / sum / multicast per round.
- This gives R, and decides between the recommended design and alternative G.

### D1. Kernels, behind a named compile-time arg `hc`, Flash-Next only
- **`mlp_hub.cpp` + `model.py`:**
  - vector = 4 views;
  - rounds = 6*layers + 2 (+1 PLE);
  - remap tap and dump rounds (mlp_hub.cpp:46-52; model.py:2085-2094);
  - optionally zero its own slot after each sum.
  - **Free debugging:** taps on the D/J and gather rounds dump [P|ss], [L|r|a] and x_in to DRAM.
- **`hub_compute.cpp`:** V = 4; a per-round kind table; the H1 post-op.
  - Fallback: no post-op. The hub only sums and the streamers do H1's math.
- **`streamer_compute.cpp`:**
  - `hc_write`, `hc_ss`, `hc_dj` (per-branch DEST), `hc_gate` (all noinline);
  - skip `rmsnorm` and the chip-0 residual under `hc`;
  - LM head without norm.
- **`streamer_reader.cpp`:**
  - init R_c from x0 (4 copies) or from the A-to-B handoff;
  - the kHcDJ and kHcUp entries in consumption order;
  - gamma tiles;
  - copy the y slice into an aligned view (local L1 copy of 1,280 B).
- **`streamer_writer.cpp`:** per-round slot writes (P/ss, x_in pieces, zeros), and the slots-semaphore waits for 3 rounds per half-layer.
- **`streamer_common.hpp`:**
  - more entries (`kEntries` 6 -> 8, with CT args appended after 61);
  - CB ids for R_c, in0, P, G, gamma;
  - the 3-rounds-per-half index math;
  - a layer offset `l0` for launch B.

### D2. Device checks
- **(a)** Random-weight HC (e0-style) against `torch_step`.
- **(b)** Pack layers 0-2 + the empty attention layer, 6 steps, device R against `torch_step` and against the C2(b) demo chain. Read R back
  through an R_c dump.
  - Pass: PCC ≥ 0.999, pad max 0. The R1 device PCC was 0.99993+ (p1-r1 evidence).
- **(c)** Timelines per phase and per round.
- **(d)** The 48-layer skeleton with HC: ms per token against 3.567 ms.

### D3. PLE
- The A/B launch split, the e row in the token state, the conv ring in DRAM, phases P0-P2.
- Device against `torch_step` against `Qwen38PLE` over 12 or more steps.
- Measure the host lookup against layer 0's time. Prewarm the table first (`pack_source.prewarm`, pack_source.py:240-252).

### D4. Final mixer + LM head
- Greedy against the demo end to end once R3 (MoE) and R4 (QSA) exist (G5 json 96/96).

### D5. Performance options, in order
1. Alternative G (if R is large).
2. bfp4 `up`, gated by C2(a).
3. fp32 slots, only if C2 or D2 PCC needs them.
4. Bank rebalancing of the HC columns.
5. A CQ1 write of e during launch A, to remove the host bubble.

---------------------------------------------------------------------------------------------------------------------

## 6. Risks
1. **Fabric round count (3x).** This is the largest unknown. If R is 5-10 µs, +1-2 ms per token on the critical path. Mitigations: D0 first,
   alternative G, prefetch.
2. **Kernel binary size.** The streamer kernels are already at the kernel config buffer limit (§3.2).
   - Mitigations: Flash-Next-only builds that compile out the verify/rows/fc/DFlash paths; noinline helpers; -Os on the DM kernels
     (model.py:138).
   - Last resort: put the HC work on a separate set of free Tensix cores ("HC cores"). The grid has spare cores beyond the 32 streamers, 12 GDN
     heads, 32 attention workers and the hub (model.py:5-12).
3. **Weight format.** The demo keeps GR weights bf16 (decode_matmul.py:56-61). bfp8 is unproven for down/up, which feed silu and sigmoid
   gates. Decide device-free in C2(a). bf16 would also need 2048-byte tiles added to `TILE_BYTES` (common.py:16), and costs 333 MB per token
   per chip.
4. **Numerics: what must stay fp32.**
   - R, all 96 writes (the demo uses bf16; fp32 removes the main drift and is cheap here).
   - Per-branch sums of squares and rsqrt. Do not use the engine's HiFi2 norm fidelity for them (streamer_compute.cpp:171-175).
   - P up to the cross-chip sum: the demo keeps it fp32 (ttnn/gr.py:647). The engine's bf16 slots round each chip's partial; model this in C1.
     Fallback: an fp32 slot CB or a hi/lo bf16 split.
   - r applied to the fp32 sum (gr_recip_last order).
   - gamma (1+w) in fp32 (the pack stores it F32).
   - PLE's dot products, signed sqrt (clamp 1e-6) and norms in fp32 (ttnn/ple.py:1173-1186).
   - Divide by 2560, not by 3072 (`HIDDEN_REAL`, common.py:71).
   - HiFi4 for the HC matmuls.
5. **Hub serial compute.** The H1 post-op runs once per GR (97 per token), about 2 µs each **(estimate)**. Measure it; it can move to the
   streamers.
6. **Bank imbalance.** D/J runs on 11 streamers (87 KB each per GR) and up on 20 (43.5 KB each). Rebalance the other entries' columns
   (`bank_core_cols` with `first_extra`, common.py:102-130).
7. **PLE host dependency.** A host lookup per token, between launches A and B.
   - Demo host time: 0.11 ms for the whole step (plan :11). Layer 0 is about 2% of the step, so a bubble is possible.
   - A cold table row is a disk read (pack_source.py:241-242).
8. **Engine assumptions.** `is_attn` starts at layer 0, so launch B needs an offset. The engine needs at least one attention layer per step
   (README:25-26); R2 tests use the empty attention layer, with the real layer-3 HC weights or zeros.
9. **Pad hygiene.** x_in's padding (tiles 80-95) must stay zero. The gather writes zeros and the up columns cover only real tiles.

---------------------------------------------------------------------------------------------------------------------

## Appendix: pack tensor types relevant to R2 (headers only)
- `blk.L.hc_{attn,ffn}_{down,up,inject}.weight`: BF16, ne [10240, 320] / [320, 10240] / [10240, 4].
- `blk.L.hc_{attn,ffn}_norm.weight`: F32 [10240].
- `output_hc_down` and `output_hc_up`: BF16. `output_hc_norm`: F32.
- `blk.1.ple_key`: Q2_0 [2560, 10240]. `blk.1.ple_value`: BF16 [2560, 2560]. `blk.1.ple_conv1d`: F16 [4, 10240].
- `blk.1.ple_norm_{key,query,conv}`: F32 [10240].
- `per_layer_token_embd`: IQ4_NL [160, 320001536]. `token_embd`: Q3_K. `output`: Q5_K.
