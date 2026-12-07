# Strata packs as tt-lab weights (Q-L A1)

`tt/lab/convert/` turns a Strata GGUF pack into the model directory tt-lab loads:
- `model-bfp4e-bfp8d-mtp.ttq`;
- `ple-table.bin` + `ple-table.format`;
- `tokenizer.json`, `LICENSE`.

It is CPU only. It writes to `strata-data/lab-weights/<tier>-<pack identity>/` with `SHA256SUMS`, `convert.json` and
`check-records.json`.

Design note: approved 2026-12-07. Code is cited as `L/` = `tt/lab/extra_code/qwen38_flash_next_regen/src`.

## How

1. **Every text tensor in the checkpoint's names, shapes and dtypes.**
   - The pack's 1,163 tensors come from `tt/quant/pack_source.py` `build`: the pack's values, dequantized by Strata's ggml code and mapped
     to the checkpoint (`tt/tools/verify_pack_map.py`). They are rounded to nearest-even BF16, which is what our stack serves
     (`pack_source.install` serves BF16).
   - The MTP head (31 tensors) and layer 1's three I64 PLE constants come from the BF16 checkpoint (ADR-013).
   - Vision is left out (text only). tt-lab loads it only when `vision-bfp8.ttq` exists: serve uses `auto_load`
     (`L/qwen38_engine.h:79-86`), and the T5 check uses `do_vision`.
2. **Groups.** One safetensors shard per group (`global`, `layer-NN`, `mtp`), then tt-lab's own `convert-shard`, then the shard is
   deleted.
   - `lab_convert` is built by `build_lab_convert.sh` from the vendored `requant.cpp`, `json.cpp` and `unicode.cpp` with tt-lab's own
     options, without firmware. Its output is tt-lab's.
   - Finished groups are kept in `convert-state.json`, so a run stopped by the CPU guard resumes.
   - When every group is done, shards left by a stopped run are deleted, and so is the default `OUT/scratch` once empty.
   - Then `finalize-ttq`, with an empty vision placeholder that it needs and that is removed afterwards.
3. **PLE.**
   - The pack's IQ4_NL `per_layer_token_embd` bytes are copied as they are (28.8 GB, 90 B a row, row = part x 2,500,012 + r, the order
     tt-lab indexes), and `ple-table.format` = `iq4_nl` is written beside them.
   - tt-lab is patched to read them:
     - `PleRowFormat`, `unpack_ple_iq4nl_row160` and `unpack_ple_row160` (`L/requant.h`, `.cpp`) decode ggml's IQ4_NL, d x
       kvalues_iq4nl, rounded to nearest-even BF16.
     - `PleTableMemory` reads the whole table at open into one anonymous mapping, with pread in 64 MiB blocks and MADV_HUGEPAGE asked.
       It makes the mapping read-only, drops the file's page cache and closes the file.
       - It refuses first (throws, before any allocation) when MemAvailable is below the table plus 4 GiB.
       - It records the load time (`load_seconds`). `BmFastPleTable::memory()` exposes the size, load time and row format for an
         engine's INFO (prefill2's C API, Q-L A2).
       - The memory holds the file's bytes as they are: 90-byte IQ4_NL rows, 28.8 GB.
     - `HostPleTable` and `BmFastPleTable` (`L/qwen38_weights.h`, `L/qwen38_bm_dev_util.h`) take their rows only from it. Their file
       mmap, MADV_RANDOM and the per-lookup MADV_WILLNEED are gone.
   - Why memory: with the table cold in the page cache, tt-lab's 1K decode ran 151.3 tok/s, against 208.6 resident (queue240,
     `probes/p1/ql/a0b/a0b.log`).

## Checks

- **Records.** `ttq_io.plan_record` gives, from a safetensors header, the record `convert-shard` writes: the routing rules of
  `L/requant.cpp:147-166, 546-663`.
  - Built from the vendored source, tt-lab's own converter writes exactly that (`test_tt_labs_own_converter_writes_what_the_plan_says`).
  - After a run, `check-records.json` compares the model `.ttq` with the plan for all 1,197 text tensors: names, formats, ranks,
    shapes, sizes, 64-byte alignment, overlaps and the Qwen3.8 header.
- **Decoders.** `ttq_io.decode_bfp4_strips` and `decode_bfp8_qstrips` invert tt-lab's packers exactly. The test checks them against
  `lab_convert pack-strips` and a Python copy of tt-lab's section rule: the max exponent or one less, whichever has the smaller squared
  error, rounded half up (`L/requant.cpp:34-81`).
- **PLE.**
  - tt-lab's IQ4_NL decode equals ggml's, rounded to BF16, bit for bit: 4,096 synthetic rows covering every finite fp16 scale, and
    **10,000 random rows of the real table: 1,600,000 values, 0 different** from the rows our stack serves (`check_ple_rows.py`).
  - The memory copy: after load, the process has no mapping of and no fd to the table file. Rows decoded after the file was overwritten
    are still the original rows (`test_the_ple_table_lives_in_anonymous_memory`).
- **tt-lab's own host tests** (`test-core`) pass with the patch, and every host source compiles with `-Werror`.
- **tt-lab's loaders on the output** (`check_lab_dir.py`, CPU only, no chips). It passes when all three of these hold:
  - The .ttq's records are exactly the planned text names: none missing, none extra.
  - Every string literal that tt-lab's text loaders pass to `require(...)` (alone or after a layer prefix) is contained in some .ttq
    name. The vision files are left out.
  - `lab_check` passes. It is `lab_check.cpp`, built by `build_lab_check.sh` from the vendored host sources with tt-lab's options:
    - tt-lab's `TtqFile` opens the .ttq and finds every planned name;
    - `HostPleTable` and `BmFastPleTable` load `ple-table.bin` into memory, and their rows for the same 8 tokens are equal and finite;
    - tt-lab's tokenizer loads `tokenizer.json`.
  - Result on `q2_0-99f2c6a2f433` (2026-12-07): **pass**.
    - 1,197 of 1,197 names; 43 literals, all matched.
    - Each table load took 7.1 s, 28.8 GB, `iq4_nl`; the fast table's rows equal the host table's.

## The experts' values (`check_values.py`)

Measured: layer 0, 16 experts (0 to 511), gate_up and down; the pack 99f2c6a2f433, Q2_0. Each value is the relative error
||v - x|| / ||x||, the mean over the 16 experts:

| values | against the pack's fp32 |
|---|---|
| the BF16 rounding both converters start from | 0.17% |
| **tt-lab's bfp4 strips (this converter, BF16 first)** | **7.80%** (gate_up and down alike) |
| tt-lab's packer fed fp32 directly | 7.81-7.82% |
| **our stack's BF4 cache** (`bf4-experts-pack-Q2_0-99f2c6a2f433`, tiles decoded on the host) | **8.85-8.88%** |
| tt-lab's against ours | 9.1-9.6% apart; 84-85% of the values are equal |

- **Byte or value equality with our stack is not reachable.**
  - tt-lab's strips share an exponent over 16 consecutive *input* columns of one output row (`pack_bfp4_strip`, `L/requant.cpp:383-393`).
  - Our tiles come from `ttnn.from_torch(W^T, bfloat4_b)` (demo `ttnn/bf4.py:923-934`), which shares one over 16 *output* rows of an
    input column, with tt-metal's max-exponent rule.
- **The two are equally far from the pack, and tt-lab's slightly less.** Its exponent rule lowers the error by about 1 point.
- **BF16 first costs nothing measurable** against feeding fp32 (0.01-0.02 points), so it stays the default.
- **Quality equivalence rests on gate A3,** not on bytes.
- The dense bfp8 tensors of layer 0 and the head, against the pack's fp32:

  | class | error |
  |---|---|
  | GDN | 0.80-0.85% |
  | hyper-connection | 0.83-0.93% |
  | shared expert | 0.69-0.93% |
  | lm_head | 0.78% |

The full run adds layers 1, 3, 23 and 47 (`values.json`).

## Running it

`qla1-convert.sh` (from the A1 delivery):
1. builds `lab_convert`;
2. runs `convert_pack.py` under the CPU guard, resuming until it finishes;
3. runs `check_ple_rows.py` and `check_values.py`.

Layer 0 took 56 s: 9 s to build its BF16 shard and 47 s in tt-lab's packer, at 7.5 GB RSS. The whole run is about an hour of conversion,
then the PLE copy and the hashes.
