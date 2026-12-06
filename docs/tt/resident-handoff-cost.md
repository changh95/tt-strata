# The resident start after the prefill: where 76-81 ms go, and how to cut them (2026-12-06)

Status: analysis only. It uses queue210's cost run and the code at main 0bece427, plus a CPU timing of the host steps. No device time
was used. The demo paths below (`demo:`) are relative to `strata-deps/tt-metal-p1/models/demos/blackhole/qwen38_flash_next/`.

## 1. What queue210 measured

`tt/tools/decode_profile.py --time-handoff` ran on the serving config (resident-mtp, so R7), with 6 prompts
(probes/p1/costrun/cost-run.log). "After the driver" is the flow's prefill time less the driver's wall time
(engine_resident.py:287-322). The table lists the min-max over the 6 prompts (200 to 32,055 tokens), in ms:

| Step | ms | What it is |
| --- | --- | --- |
| After the driver | 75.4-80.7 | `prefill_external` beyond the driver's wall time, plus `r.start` |
| `r.start` | 60.2-61.9 | `_handoff`, then `_first_state` |
| `_handoff` | 59.3-61.1 | r7_engine.py:378-394 |
| `model._page_copy` | 1.3-1.5 | the GDN states, device to device, then a synchronize |
| `_demo_host` | 7.1-8.0 | host reads of the demo's state |
| `images_from_demo` | 16.1-16.8 | the host images |
| uploads | 2.8-3.1 | 16 `copy_host_to_device_tensor` calls (15 in `_handoff`, 1 in `_first_state`) |
| `_first_state` | 0.9 | the first step's PLE rows and token state |
| Untimed in `_handoff` | about 32 | (`_handoff` less the four timed parts) |
| Outside `r.start` | 15.1-19.3 | (after the driver less `r.start`) |

None of these grow with the prompt, except about 4 ms outside `r.start` at 32K (§2.4).

## 2. Where the time goes, from the code

### 2.1 The untimed 32 ms: one float32 conversion of a 75 MB image

- `_handoff` passes the conv-history image to `ttnn.from_torch(img["hist"], dtype=ttnn.bfloat16, mesh_mapper=per_chip)`
  (r7_engine.py:382). The image is float32 [4,608, 4,096], or 75.5 MB: `_hist_host` makes it with `torch.zeros`, which is float32
  (model.py:4231).
- `from_torch` turns it into bf16 on the host and splits it over the 4 chips. That is 37.7 MB, all of `hist_t` ([1,152, 4,096] a chip).
- Only 1,843,200 of its 18.9 M elements are real history (9.8%). The rest is zeros: the 4th pair slot, and the padding of each
  row's column blocks.
- **CPU timing** (probes/p1/hof: the verify model built on the fake mesh, the p1 tree's ttnn, nice 19, no mapper, so a lower
  bound): `from_torch` of this image takes 32-43 ms. That matches the 32 ms.
- The other untimed steps are small: the PLE ring's conversion takes 0.35 ms; the 13 raw-key rings' take 0.17 ms in all (timed
  row-major: tilizing needs a device); then `demo_mapper` and `topology_of`.

### 2.2 `images_from_demo`, 16 ms: almost all of it is the same image

The CPU timing splits it as follows:
- `_hist_host`: 12.9-15.7 ms. This includes 5-5.7 ms for the 75.5 MB `torch.zeros`, plus 36 x 5 fancy-index writes.
- The 144 history rows into the State: 0.2 ms.
- The PLE ring: 0.05-0.1 ms.
- The 13 ring selects: 0.05 ms.

### 2.3 `_demo_host`, 7-8 ms: 50 blocking reads, 91% of the bytes unused

r7_engine.py:347-360 makes three groups of reads:
- 36 reads of the GDN conv histories. Each is [1,1,32,2560] bf16 TILE a chip, and it is read whole: 23.6 MB over the 4 chips for 3
  useful rows a tile.
- The PLE history.
- 13 kept raw keys. These are replicated, so each is read from all 4 chips, and only chip 0's copy is used.

Each read is a blocking `to_torch`: a device read, a host untilize, then a concat.

### 2.4 Outside `r.start`, 15-20 ms: the demo's reset before the prefill

The time outside `r.start` is 15.1, 15.1, 15.2, 15.7, 15.7 and 19.3 ms, from 200 to 32,055 tokens. That fits 15.0 ms fixed plus
0.13 us a token.

- **The fixed 15 ms is `prefill_external`'s `self.reset()`** (demo:tools/qwen38_chat_session.py:1424). It calls
  `chain.reset_and_seed` (:2269-2283), which runs before the driver starts its clock (demo:tools/qwen38_prefill_driver.py:556).
  It issues one eager op per buffer:
  - for the 36 GDN layers, a `ttnn.copy` of zeros into the recurrent state and each of the 4 conv slots: 180 ops
    (demo:ttnn/gdn.py:702-708);
  - for the 12 QSA layers and the MTP layer, a `ttnn.fill` of the staging tile and of the raw-key ring: 26 ops
    (demo:ttnn/qsa.py:3709-3722);
  - for the PLE layer, 9 copies (demo:ttnn/ple.py:331-334).

  Then come the position and token-row writes, a synchronize, and two blocking reads (the position, and the token-row check).
  That is 215 eager ops, so about 65-70 us an op. The device work is small (about 28 MB of zero copies a chip, about 1 ms or
  less). So this is mostly host dispatch.
  - The figure of 65-70 us an op is inferred from the totals, not timed one op at a time.
  - It is 3-5 times the per-op cost that the R6 design assumed ("1-2 ms for about 110 eager ops", resident-r6-handoff.md §4.1).
    A device-side hand-off should be one generic_op program, not eager ops.
- **The 0.13 us a token** is the Python passes over the prompt:
  - the vocabulary check and the image-lane scan (demo:tools/qwen38_chat_session.py:1385-1387);
  - `ahead` (:966);
  - the driver's `int()` list before its clock starts (demo:qwen38_prefill_driver.py:545);
  - `committed.extend`.

  At 32K this is about 4 ms against a 7.5 s prefill. Leave it.

## 3. Options, with estimates

Savings are per request, and every request pays them. For scale, after the driver is 6-8% of TTFT at 1K-4K.

| | Change | Saves (ms) | Cost | Device check |
| --- | --- | --- | --- | --- |
| A1 | Host only, r7_engine.py: build the conv image as one precomputed scatter into a reused bf16 buffer, and pass bf16 to `from_torch` | about 35-40: `images_from_demo` 16 -> 3-6, the conversion 32 -> about 8 | small; one file | bit-identical `hist_t` (the CPU test below), then a serving speed run |
| A2 | A1, plus the conv history as the compact pages that `prefill/kernels/hist_scatter.cpp` scatters on the device (no kernel edit) | A1 + about 5-15 (estimate): no 37.7 MB image, conversion or upload | medium | the same, plus one `hist_t` byte compare against the A1 path |
| B | The R6 plan (§4.1) as one generic_op program: a gather kernel reads the demo's chunk-state tiles (3 history rows, 9 PLE rows, the kept raw rows) into `hist_t`, the PLE ring and the raw rings; the GDN page copy joins it | about 56: `r.start` 60 -> 3-4 | a new kernel file, a CPU mirror, tests | the bytes of all three targets against the host path, then speed |
| C1 | Trace the demo's reset: capture the 215 copies and fills once, with the demo's other captures; the position and token-row writes stay host writes | about 13 (15 -> 1.5-2) | a demo patch | the reset state compared after the replay |
| C2 | Reset after the request instead of before the prefill: the flow resets the session when the resident is done, and `prefill_external` gets a flag to skip its own reset | 15 from TTFT; the work moves between requests | a smaller demo patch, and a "clean" bit in the flow | the same first token and records |

Notes:
- **A1 is built** (r7_engine.py `hist_scatter_maps`, `RESIDENT_HIST_IMAGE=scatter` by default, `full` the old path for an A/B;
  tests/test_r7_hist_image.py). Measured on the CPU, on the verify model's attributes:
  - Four maps, one per P mod 4 (the pair slots' ring), made by a probe of `_hist_host` at build (0.2 s). Each is 1.84 M int64 pairs
    (int32 indexing costs 0.4 ms more). One bf16 buffer per phase, so a buffer only ever takes its own map and needs no clearing:
    151 MB of buffers and 118 MB of maps.
  - The image is `_hist_host`'s bit for bit at every phase, signed zeros included. It takes 1.9 ms when the phase repeats and about
    3 ms when it changes (the other buffer is out of cache); `images_from_demo` goes from 17-24 to 5-6 ms.
  - `from_torch` of the bf16 image takes about 8 ms, against about 48 ms for the float32 one (no mapper; the device run times it
    with the mapper).
- **prefill2's two ways for the untimed 32 ms** (prefill2's pointer, 2026-12-06):
  - Prebuild the host images and refill them in place: that is A1 for the conv image, where the time is. The PLE ring (0.35 ms to
    convert) and the 13 raw rings (0.17 ms row-major, a little more with the host tilize of 13 x 8 KB) leave little to gain.
  - Do the layout on the device (upload row-major, tilize there): the conv image and the PLE ring are row-major on the device
    already, so this applies only to the 13 raw rings. 13 eager tilize ops at about 65-70 us each (§2.4) cost more than the host
    tilize they replace. Not worth it; B removes those uploads instead.
- **A2's kernel already has the form R7 needs.**
  - `hist_scatter.cpp` writes rows x 32 chunks at `tile * 32 * rows` in pair slots: compile-time args `rows 2, slots 4,
    slot_elems 1024`, as the owner's verify prefill uses it (pp_prefill.py:2258-2360).
  - R7's ring starts at P, not at 0. So write all 4 slots (`written = 4`), with zeros in the unused one: 1.47 MB a chip.
  - The bytes it does not write must already be zero. They are, because the flow resets the resident after every request and
    the build's warm ends with a reset.
  - Allocate the compact tensor once at build, and upload into it.
- **B also removes the 7-8 ms of reads.** It can be queued right behind the last replay, with no host sync in between (R6 §2,
  point 3). The raw rings come out the same as the host's 0/1 matmul, except that -0.0 stays -0.0: compare values, not bits.
- **Neither "keep the state in the resident's layout" nor "build the images during the last slab" pays off.**
  - The three inputs (the conv rows, the PLE rows and the kept raw keys) are outputs of the last chunk, so nothing can be read
    before the drain. What depends only on P is under 1 ms after A1.
  - Making the demo's chunk programs write the resident's layout would change 36 layers' captured slab traces. That is more work
    than B, for about 1 ms more.
- **Outside TTFT:** the resident's own `reset()` after each request rebuilds the zero images of `state_t` and `hist_t` on the host
  (model.py:4680-4685, `_initial_of`). This is not measured. It adds to each request's wall time, not to TTFT. The same fixes
  apply: a device zero fill, as `clear_slot` does (model.py:3631-3738).

## 4. Recommended order

1. **A1** first. It is one file, the CPU proves it bit for bit, and it saves 35-40 ms. Check: a CPU test that compares the fast
   image with `_hist_host` at every P mod 4. On the device, the serving smoke's records, then the cost run.
2. **C2**, or C1 if requests arrive back to back. It saves 13-15 ms.
3. **A2**, then **B** when the hand-off is next opened. Together they bring `r.start` to about 3-4 ms.

With A1 and C2, after the driver goes from 76-81 ms to about 21-31 ms. With B and C1, it goes to about 5-6 ms.

Before any of these, the next cost run should also time the reset, using `decode_profile --time-handoff` wrappers on
`chain.reset_and_seed` and on `ttnn.from_torch` during the start. Then the 15 ms and the 32 ms are measured directly, not
inferred.

## 5. A1 measured; C2's failure semantics

**A1 on the device** (queue218, committed 30f14b47; decode_profile --time-handoff, the median over 6 prompts):
- `r.start`: 62.3 -> 17.2 ms;
- `from_torch` (18 calls): about 28 -> 1.2 ms;
- `images_from_demo`: 17-18 -> 3-4 ms;
- after the driver: 77-82 -> 33-38 ms;
- the demo's reset before the driver (`demo_reset`, measured now): about 15 ms, unchanged.

engine_speed: the prompt at 1K went from 2,417 to 2,714 tok/s (TTFT 0.414 -> 0.369 s), at 4K +5.2%. The tokens were identical, the decode
within its spread, and the L1 report identical.

**C2: the demo session's reset after the request** (`RESIDENT_RESET=after`, the default with demo patch p1-prefill-levers 0017; `before`
keeps today's order; a tree without 0017 runs before, and the INFO pair `resident_reset` says which runs).
- **The state a prefill must start from:**
  - position 0 and the seed token row;
  - every GDN, conv and PLE buffer zero;
  - the QSA staging tile and raw-key rings zero.
  Everything that ran since a reset breaks it: the prefill (its commits), the resident (it writes the demo's QSA raw-key rings and KV rows
  in place), and the demo's own decode.
- **The flag (patch 0017):** `Qwen38ChatSession.at_reset` turns True when `reset()` finishes; a reset that raises leaves it False. It turns
  False as soon as a request entry (`prefill_external`, `complete`, `teacher_force`) runs anything. `prefill_external(reuse_reset=True)`
  skips its reset only while it holds and the device position reads 0. The position check is a backstop for chain work that advances it
  outside those entries.
- **The flow (engine_resident.ResidentFlow):** every request that returns leaves the session's reset pending, after the resident's stop
  and reset. The protocol layer runs it after the request's DONE line (engine_protocol `_after_request` -> the backend's `after_request`
  -> `finish_request`), so no request's end-to-end time includes it. A run that still finds it pending (no DONE in between: the
  start-up replay, an in-process tool) runs it before its own clock starts, unless the session was reset since. A request that raises
  leaves nothing pending; a pending reset that raises is fatal (the engine ends: the device state is unknown).

| the request | the session after it | the next prefill_external |
|---|---|---|
| finished (stop, length) | reset | skips its reset |
| cancelled at a prefill event | reset (the partial prompt dropped) | skips |
| cancelled in the teacher forcing (a short prompt) | reset | skips |
| cancelled in the decode | reset | skips |
| raised (the prefill, the hand-off, a step) | as it failed, `at_reset` False; `unclean`: the backend closes without the release work | resets itself, if the session serves again (the MoE-overflow recovery resets it) |
| its pending reset raised (after its DONE) | `at_reset` False; `unclean`, the engine ends | resets itself, in a new engine |
| a sampled request on the demo's own decode in between | `complete` cleared `at_reset` | resets itself |
| the start-up replay (no DONE) | the next record's run resets first; engine_demo resets after the last | the first served request skips |

- **What the rule asks of other code:** device work on the chain outside the session's request entries must reset the session again, or
  clear `session.at_reset`, before the next flow request. That covers a tool's own replays into the demo's state, and the resident's
  steps outside the flow. The resident's build warm-up runs before the start-up replay, and the replay's resets come first.
- **The cost moves, it does not go:** the reset (about 15 ms: 215 eager ops, §2.4) runs after the request's DONE. Neither the response's
  end nor the next request's TTFT waits for it; a request that arrives while it runs waits for the rest.
- **Tests:**
  - tests/test_engine_resident_reset.py checks each row of the table on fakes that model patch 0017;
  - the demo's tests/test_prefill_external_reuse_reset_no_device.py checks the flag and the skip;
  - c2-device.sh checks the device: the serving records, then decode_profile and engine_speed with `before` against `after`.
