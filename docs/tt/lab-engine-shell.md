# The lab backend: tt-lab behind Strata's engine protocol (Q-L A2)

Milestone Q-L, item A2 (lead, 2026-12-07; CLAUDE.md "Goal"; [ttlab-eval.md](ttlab-eval.md) §8-§9). Our engine process
(`strata-tt-engine`) serves tt-lab's engine with `--backend lab`. Strata's server and protocol stay as they are: ids in, ids out.

## 1. The pieces

| Piece | Where | What |
| --- | --- | --- |
| C API | `tt/lab/capi/strata_lab.h`, `strata_lab.cpp` | One user slot of tt-lab's `UnifiedEngine` (`src/qwen38_engine.h`): open, info, reset, prefill, decode, close, abort |
| Library | `_out/libstrata_lab.so`, target in tt-lab's `rules.py` | The C API, the engine headers, tt-lab's serving firmware images and the host objects it needs, built again with `-fPIC` into `_out/pic/`; exports only `strata_lab_*` |
| tt-lab changes | `src/qwen38_engine.h`, `qwen38_engine_decode.h`, `qwen38_engine_ops.h`, `qwen38_unified_load.h`, `strata_ttq_readahead.h` (new) | Five small commits: per-slot draft counters; an abort flag in the model load's layer loop; a hook after each Track 3 chunk and three read-only accessors; the PLE table's size, load time and row format (through A1's `BmFastPleTable::memory()`); the .ttq read ahead of the uploads |
| Backend | `tt/engine/engine_lab.py` | `LabBackend` over ctypes: the `engine_backend.Backend` interface |
| Start-up replay | `tt/engine/records_replay.py` | G5 with the demo server's semantics, without importing the demo |
| Streams | `tt/tools/lab_streams.py` | Greedy streams of the records' prompts through the protocol, in `pack_records.py`'s format |
| Wiring | `tt/engine/engine_main.py`, `tt/tools/engine_smoke.py` | `--backend lab`, `--lab-lib`, `--lab-model`, `--lab-mtp`; the smoke's READY context |

## 2. What runs on the device

- **Decode:** tt-lab's batch_mtp image (Track 2/4, `brisc_qwen38_batch_mtp`) at B = 1 with MTP-4. With one user slot and
  `mtp_k` 4, `UnifiedEngine` takes `step_bm_batch` with K = min(4, 32 / 1 - 1) = 4. That is the track that
  `qwen38-pf-run --handoff t2-mtp4` measured at 231-250 tok/s ([ttlab-eval.md](ttlab-eval.md) §2). `--lab-mtp 0` runs Track 1
  (the decode image) instead.
- **Prefill:** Track 3 (the prefill image) for 64 prompt tokens or more, in 4,096-token chunks. A shorter prompt runs in-band, one
  token a step, on the batch_mtp image: a 60-token prompt at about 4 ms a step takes about 240 ms (an estimate from the step time).
- **One path for every greedy run:** requests, the start-up replay, `lab_streams.py` (the records' streams for Ref A') and engine_speed
  all go through the same prefill and decode (batch_mtp, B = 1, MTP-4), so records this engine writes replay bit for bit. INFO names
  it: `decode=bm-mtp4` (`t1` with `--lab-mtp 0`).
- **Context:** 131,072 for A2 and A3 (`--context`; INFO `lab_context` and `lab_dram_mib_per_chip`). tt-lab's own default is 262,144
  with 4 users; A4 tries 262,144 for the speed table's 262K row if the DRAM allows.
- **Clock:** the engine sets `TT_Q38_PREFILL_AICLK=0` unless the run-config sets it, so prefill runs uncapped, as our tt-metal engine
  does. tt-lab clears any ceiling itself on every switch to a decode image (`src/qwen38_unified_rt.h:314-316`).
- **The PLE table in anonymous memory:** tt-lab's lookups read a table of about 28.8 GB. Through its mmap a cold table cost about 1.8 ms a
  token (queue240: 151 against 208.6 tok/s at 1K, t1). Since Q-L A1 (757f4c02) tt-lab reads the whole file into anonymous memory at
  open (`PleTableMemory`) and serves from it. open reports it: INFO `ple_resident=anon`, `ple_format` (bfp4 for tt-lab's own table,
  iq4_nl for a Strata pack's), `ple_table_gib`, `ple_load_s`. A failed allocation or read ends the open before the chips are touched.
- **The .ttq read ahead:** tt-lab uploads the weights through a mapping of the 75 GB `.ttq`. queue241's first load after the page cache
  was emptied took 982 s (tt-lab's `qwen38-pf-run`), the later ones 48-52 s. Our fifth tt/lab patch reads the file into the page cache
  from the start of the load, alongside the PLE table's copy (`TtqReadAhead`, `src/strata_ttq_readahead.h`). Its first version used
  readahead(2), which the kernel caps at the disk's read-ahead window (1 MiB here): in queue242 it covered about 1.6% of the file in
  0.9 s. It now reads with pread into one 64 MiB block, and a CPU check reads the pages' residency afterwards (mincore).
  queue242's cold open through our backend (both files evicted first): 78.3 s to READY, tt-lab's load 69.7 s, of it the PLE copy 7.0 s.
  INFO `lab_ttq_ahead_s` is the read-ahead's time (-1 when the uploads finished first), `lab_load_s` the whole open's. The
  run-config's `engine_ready_s` allows a cold start.
- **No prefix cache:** `prefix_cache_slots` is 0. Every request starts at position 0, `plan()` is 0 and no `RESUME` is sent.
  Prefix reuse is phase C.
- **Vision off; KV in BF16** (Track 3 needs it).

## 3. A request

1. `strata_lab_prefill(ids, max_new, sampler)` admits the request (`admit_request`) and reads the prompt up to the first generated
   token. The sampler and max_new belong to the prefill because tt-lab picks its prefill path from them: greedy runs the head on the
   last Track 3 chunk, sampled stops one token short and samples in the first step. The call's time is the prompt's.
2. `strata_lab_decode(stop_ids)` sends the first token, then calls `step_active()` round by round and passes every new token of the
   slot to `on_token`, in order. A token in `stop_ids` ends the request (finish stop); it is returned as `stop_token`, not streamed.
   Tokens an MTP round made after it are dropped. tt-lab's own EOS check is off (`ignore_eos`), so the library knows which id stopped
   the request. The start-up replay passes no stop ids, as the demo's replay runs with stops off.
3. `should_stop` is polled after each Track 3 chunk and each in-band prompt step, and during decode after each round, at least every
   100 ms. A stop in the prefill drops the request (finish cancel).
4. The slot is released when decode returns. The result carries the draft counts (`drafts_offered` = K a speculative round,
   `drafts_accepted` = the verify's matched drafts), as DONE needs them.

## 4. Errors and the process

- `STRATA_LAB_EINVAL` (ids outside the vocabulary, prompt + max_new past the context, an empty prompt) becomes `ValueError`: an `ERR`
  line, and the engine serves on.
- `STRATA_LAB_EFATAL` (any exception from tt-lab's runtime, a command timeout included) becomes `LabError`: `ERR fatal ...`, and the
  engine exits. The queue resets the chips with `tt-smi -r` before the next job.
- Python exceptions never cross into C: a callback that raises asks the request to stop, and the exception is raised again when the
  call returns.
- The model load takes about 35 s. `LabBackend.start` runs it on a worker thread, so a SIGTERM during the start still interrupts the
  main thread (engine_protocol's `during_start`). It then calls `strata_lab_abort()`, which ends the load at its next layer.
- tt-lab prints log lines to stdout. The protocol layer has moved fd 1 to stderr before the backend loads (`claim_stdout`).
- **A gap: penalties.** Neutral values pass (repetition 1, presence 0, frequency 0; the server sends a penalty key only when it is not
  neutral, `serve/server.py` `sampling_keys`, and our run-configs set no sampling defaults). Other values are refused for now
  (`ValueError`, an `ERR` line): tt-lab counts repetition over the whole prompt and output, and presence and frequency over the
  output, without our `last_n` window. One server path sends one: its reasoning-loop recovery retries a request with presence 1.5
  (`serve/server.py`, issue #879), which this backend refuses. Temperature, top_k, top_p, min_p and the seed map directly.

## 5. Tests and the first device step

- CPU (`tt/tests/test_engine_lab.py`): a fake library built from the real header (`tt/tests/fake_strata_lab.c`): the structs' sizes
  against the ctypes layouts, the backend in process, the replay, the protocol through the exe shim (tokens, stop, DONE's draft
  fields, ERR for bad ids, a fatal error, SIGTERM during the open), and `lab_streams.py` through the protocol. Two C++ checks run the
  library's own code: the decode's token hand-on with MTP rounds (a stop inside a round's accepted run: the tokens before it go out,
  the stop is returned, nothing after it; `strata_lab_stream_check.cpp`) and the .ttq read-ahead (`strata_lab_readahead_check.cpp`).
- Device (`probes/p1/qla2/qla2-smoke.sh`): the library build, `tt-smi -r`, engine_smoke start, greedy (reported), bitexact, stop,
  errors and quit on tt-lab's own weights, then `tt-smi -r` and the serving config's smoke.
