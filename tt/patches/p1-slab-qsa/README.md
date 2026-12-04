# P1 RP3a: the slab QSA attention hook (demo patch on top of p1-slab-moe and p1-fabric-ring)

Why: the prefill redesign's RP3a (`docs/tt/prefill-rp3-qsa.md`) replaces a slab's sparse attention (the demo's `sparse_sdpa` path,
6.7 ms a layer at position 0 and 10.6 ms near 30K, RP0 D1d) by tt-strata's union-tile kernel. `sparse_sdpa` gathers each query row's
own 2,051 K/V rows (about 4.3 GB a layer near 30K); a kernel over 32-row query tiles reads each tile's union of selected tokens once. This
patch only adds the switch that lets an outside function produce those rows. It touches only `models/demos/blackhole/qwen38_flash_next`.

Base: the worktree `strata-deps/tt-metal-p1` at `7a6a2ed9711` (after `../p1-slab-moe/0001` and the fabric ring patch). Apply:

    cd strata-deps/tt-metal-p1 && git am <this dir>/0001-*.patch

Python only: no rebuild. Off by default.

| Patch | What | Switch | Default |
|---|---|---|---|
| 0001 | Every slab form's ungated local attention rows ([1, 6, rows, 256] BF16 TILE; rows 256..2048, padded or not, the MTP layer's slab pass too) from an external function `fn(attention, query, sparse_indices, state, constants)`, called in the warm passes and in the slab traces' captures (it may only enqueue device work); the result is checked (shape, BF16 TILE) and the demo's gate and head flatten follow. The demo's path moves unchanged into `_sparse_sdpa_output_rows` / `_local_tiled_from_output` / `_gated_flat_rows` (the same ops in the same order); `_sparse_attention_local_rows` gives the function the demo's rows. The chunk, verify and fused forms never take it | `QWEN38_SLAB_QSA=module:function` | off (the demo's `sparse_sdpa`) |

The function owns `query` (the demo's `_sparse_attention_local_rows` releases it, as the demo's path does); the caller releases
`sparse_indices`. Its inputs, all DRAM interleaved: `query` [1, 6, rows, 256] BF16 TILE (RoPE applied, head-sharded); `sparse_indices`
[1, 1, rows, 2080] UINT32 row-major, replicated: absolute token ids, 0xFFFFFFFF as a contiguous tail (sparse_sdpa's contract,
`ttnn/cpp/ttnn/operations/transformer/sdpa/sparse_sdpa.hpp`); `state.packed_kv_cache` [1, 1, allocated context, 512] BF16 row-major, a
token's row [V(256) | K(256)], this device's KV head, this slab's rows already written. The demo scales the logits by 256^-0.5 and runs
HiFi4 with an fp32 DEST.

Users of the switch:
- `tt/tools/slab_check.py qsa --tap-only` sets `QWEN38_SLAB_QSA=slab.qsa_tap:attention_rows`: the demo's own rows still come; the tap
  copies one layer's query, indices and rows for the check (`tt/slab/qsa_tap.py`).
- The serving drop-in (RP3a (b), later): tt-strata's kernel behind an engine switch, off by default.

No-device test: `tests/test_slab_qsa_hook_no_device.py` (6 tests: the switch; every slab form takes it and the gate follows; the chunk
and verify forms and a fused query do not; without it the demo's three stages run in order; the function can take the demo's rows; the
contract on the returned rows). The demo's QSA, chunk, slab, verify and MTP no-device tests pass with it (471, the same as without).
