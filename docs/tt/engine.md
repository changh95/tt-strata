# The Tenstorrent engine process (M1)

> **Hosts after 2026-12-01 (ADR-017):** this page describes the Galaxy run of M1 (tray 2, `tt/tools/chip`, line 41-45-46-47). On T1/T2 there is no lease tool or sandbox, the demo's public profile (`tt-quietbox-2` on T2) decides the chips, and commands run directly; the T2 bring-up is in `docs/phases.md` ("T2 bring-up") and `docs/progress.md`.

Written 2026-11-11 (M1 stage A); the device results were added on 2026-11-12. ADR-015 has the decisions; `docs/tt/protocol.md` has the protocol; `docs/tt/bringup.md` has the device steps; `docs/TT_BLACKHOLE.md` is the user-facing summary. Everything in the table below has now run on the line 41-45-46-47 (see "Verified on the device").

## What exists
| Part | File | State |
| --- | --- | --- |
| Protocol layer (stdout, STOP/QUIT, PP heartbeat, DONE, fatal path) | `tt/engine/engine_protocol.py` | tested: 33 process tests + 6 against Strata's real server |
| Backend interface | `tt/engine/engine_backend.py` | |
| Fake backend (tests) | `tt/engine/engine_fake.py` | |
| Demo backend (the upstream session, in-process) | `tt/engine/engine_demo.py` | contract tested with a fake session (15 tests); `DeviceRuntime.open` follows the demo's `main()` and **runs on the line** (stage E, 2026-11-12) |
| Scoring mode (teacher-forced, quality TSV) | `tt/engine/engine_score.py`, `--score` | tested with a fake session; **ran on the device**: the quality set (4,995 positions) in 5 min 53 s including start-up (gate G6, `docs/tt/gates.md`) |
| Entry point and exe shim | `tt/engine/engine_main.py`, `tt/engine/strata-tt-engine` | `chip exec` relaunch tested with the fake backend |
| Line profiles and descriptor | `tt/engine/engine_profiles.py`, `tt/serve/line-1x4-2links.textproto` | **accepted by the demo and by tt-metal on tray 2** (validate, a 1x4 mesh with the `count: 2` descriptor, everything after) |
| Run-config, tokenizer dir, demo environment | `tt/serve/make_run_config.py`, `make_tokenizer_dir.py`, `demo_env.py` | tested; the tokenizer files equal Strata's pins byte for byte |
| Ref A | `tt/ref/ref_a.py`, `ref_oracle.py`, `strata_tsv.py` | done and run on the real checkpoint (stage C); its quality set and the demo's records are the references of the device gates |

## Run it
Without a device (fake backend), as Strata's server would start it:

    tt/engine/strata-tt-engine --serve --backend fake [--fake-ascii --fake-eos-id 257 --fake-token-ms 20 ...]

Through Strata's server (needs the repo's `serve/`, jinja2 and psutil): `tt/tests/test_engine_server.py` shows how (Popen redirected to the shim, a byte tokenizer, HTTP requests).
A run-config for the real thing: `python3 tt/serve/make_run_config.py --line tray2-41-45-46-47 --tokenizer strata-data/tokenizer-ista-q2_0 --out cfg.json`, then
`python serve/server.py --engine strata --config cfg.json`. The first start leases the four chips, so it needs the owner's word about the tray owners (R15) and a finished BF4 cache (bringup.md D5).

Scoring (the gate's engine side), under the same lease: add `--score ITEMS --score-out engine.tsv [--score-limit N --score-max-tokens M]` to the engine arguments; the TSV is read by `tools/quant_quality.py compare REF.tsv engine.tsv`.

## Protocol decisions (from `docs/tt/protocol.md`, tested)
`INFO engine=0.1.59`, then the backend's INFO, `READY <ctx> stop` (ctx = allocated context - 64 = 32,704); `RESUME n` once before the first PP when the session reuses a prefix; `PP done total ms tok/s` per chunk and a repeat at least every 20 s while the backend is alive;
one `T` per token including the stop token; one 9-token `DONE`; one `ERR` instead of a DONE for a request we refuse; `ERR fatal GPU error` and exit 3 when the session is unusable; QUIT, EOF and SIGTERM close the backend (device free) and exit 0.

## Not supported, on purpose (the request gets `ERR`, or the key is ignored with a note)
- `GENI` (images), `logit_bias`, `logprobs > 0` (an `LP` line the server awaits for 0.5 s per token would stall decoding), SAVE/RESTORE and VRAM exchanges (not enabled in the run-config), penalties with temperature 0.
- `top_k` above 32 is clamped to 32 (the demo's device sampler limit); `penalty_last_n` has no counterpart in the demo's sampler and is ignored; a request without `seed` gets a random one.
- MTP and any drafting (M4); the server must not be given `vision`, `parallel` or a drafter.

## Device recipe review (2026-11-11, read-only, before any chip was opened)
`DeviceRuntime.open` and `_close` were compared line by line with the demo's `main()` (a read-only agent; the first point was re-checked by hand). Fixed, with tests:
1. **`import ttnn` came before the environment was set.** `demo_env` imported `engine_profiles`, whose table pulled in the demo's profile class (`import ttnn`) at import time; ttnn and Metal read `TT_METAL_*` (operation timeout, cache paths, trace tracking) once, at import, so the hang guard would have been ignored. `HARDWARE_PROFILES` is now built on first access (PEP 562), `demo_environment` and `DeviceRuntime._check_env` refuse to continue when ttnn is already imported.
2. **Error path:** a failed start-up now releases the chain and the program cache unless the session is poisoned (the demo's rule); before, it always skipped the release work. Synchronize and the cache clear are one step, as in the demo.
3. **SIGTERM/SIGINT during start-up** raise at once (the demo does the same), so the open's cleanup runs; before, the quit flag was read only after `start()` returned, minutes later.
4. The inbox lock is re-entrant: a signal handler that took it while the main thread held it inside `should_stop` could have hung the engine.
5. **Cleanup errors are no longer silent:** `close()` returns them and the engine exits 1 (`cleanup errors: ...` on stderr), so `chip` records an unclean end.
6. **Post-build checks of the demo** are in: chain context equals the requested one, `prefill_mode == "chunked"` (otherwise no PP lines and a slow prefill), a device sampler exists, no MTP drafter.
7. Smaller: `--hardware-profile` and `--checkpoint` are required up front; `--cache-root` defaults the same way in the environment and in the runtime; one run directory for TMPDIR and the evidence files; `--replay-gate report` serves after a missed start-up replay (diagnosis), `require` (default) refuses to start.
Left as it is on purpose: the demo's vision warm hook is not run (`warm_hook=None`: no vision tower, so more free DRAM than the demo's own headroom numbers assume). `TT_METAL_OPERATION_TIMEOUT_SECONDS=600` is ours, not the demo's.

## Verified on the device (2026-11-12; numbers and evidence in `docs/progress.md`, `docs/tt/gates.md`, `docs/tt/evidence/`)
- The recipe (`DeviceRuntime.open`, `_close`): start-up 101-108 s with warm JIT caches (first full start 527 s), the demo accepts our profile and descriptor, every close was clean (no cleanup error, chips free at once), the post-build checks hold.
- Start-up replay without MTP: the `json` record 96/96 at every start (all 10 engine starts logged `gate_pass=True`; 2 of 12 records are identical, the others leave the CPU stream at a near-tie).
- Protocol: `READY 32704 stop`, greedy equals the CPU records, repeated requests resume their prefix, seeded sampling repeats, ERR cases, QUIT and SIGTERM exit 0; STOP 49 ms in decode and 0.205 s inside a 32,000-token prefill (`PP` lines at most 0.2 s apart; prefill 42.4 s, 756 tok/s on x1 chips, a reference only).
- Strata's real server in front of it: correct answers over HTTP, server stopped, server killed (`kill -9`, the engine ends gracefully in 1.2 s: `engine_lifeline.py`), idle unload and reload.
- Quality: G6 87.37% / KL 0.1420 against Ref A (misses the initial thresholds; reported, not optimized), GSM8K-50 49 of 50, repeated greedy runs from fresh prefills are identical.
Not verified: context above 32,704 tokens (M2), more than one request at a time (batch 1 by design), speculative decoding (M4), a line other than 41-45-46-47, a host with a different firmware or KMD.
