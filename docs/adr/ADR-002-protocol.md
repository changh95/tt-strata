# ADR-002: Protocol derived from the pinned server, with citations

Status: Accepted

## Decision
`docs/tt/protocol.md` (M0) is written from the pinned `serve/server.py` (`dbb2d168`, engine 0.1.59), every line type
with file:line. It is never written from memory and never copied from fnx (engine 0.1.40.4). The engine reports
`INFO engine=0.1.59`-compatible fields as the pinned server expects.

## Verified in this clone (`serve/server.py`)
- Spawn: `[exe, "--serve", *args]`, stdin/stdout piped, stderr to the config's log: lines 1212-1214.
  `end_leftover_engines(exe)` runs just before it: line 1209.
- Engine selection is a run-config JSON (`exe, args, cwd, tokenizer, model_name`): `--engine strata --config`, lines
  10003-10005. The server tokenizes; the engine sees token ids only.
- Before READY any lines are allowed; `INFO k=v ...` fills `info`; `READY <ctx> [stop] [multi=N]` ends the start:
  lines 1238-1246.
- Request: `GEN <max_new>[ key=val...] <id,id,...>`: lines 2776-2787 (`GENI` carries image embeddings; not used here).
- Result: `DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> [...]`; the optional fields include the
  conversation cache and the expert tiers (`ram_blobs file_blobs file_mb`, `offloaded` = routed experts read over PCIe,
  `experts_streamed`): `_parse_done`, lines 1568-1590. A single-chip host tier can report through these fields.

## From the recon, to be verified line by line in M0
`PP`, `T`, `RESUME`, `ERR`, `STOP`/`QUIT`, `SAVE`/`RESTORE`; the 300 s silence limit and the 90 s CPU/IO stall check on the
engine pid (an idle wrapper process can be killed); `end_leftover_engines` kills orphaned processes of the same `exe`
that run `--serve`; the server picks drafting flags from the config (`drafting: auto|mtp|dflash2|off`) and only knows
cuda/hip/metal/sycl for DFlash2.

## Consequences
- The server stays unmodified (ADR-011).
- The engine must be the `exe` process itself (`exec`, no idle wrapper); the full protocol is in `docs/tt/protocol.md`. Per-instance `exe` paths
  (a symlink per instance) are the safe default, or `STRATA_KEEP_LEFTOVERS=1`: `end_leftover_engines` ends orphans of the same `exe` that run
  `--serve`. For a shebang script `p.exe()` is the interpreter, so that rule probably does not match (inferred; `protocol.md` section 1).
- Print `PP` at least every 30 s during long device steps: the server's stall watchdog can kill an engine that is silent and idle for about 90 s.
- `drafting` is set explicitly in the run-config (ADR-008).
