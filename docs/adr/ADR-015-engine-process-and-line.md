# ADR-015: The engine is one process that leases its own chips; the 4-chip line is an induced path

Status: Accepted (the owner approved the M1 plan on 2026-11-11). The first line (41-45-46-47) is confirmed at bring-up by the topology and profile checks. **The lease (`chip exec`) and the Galaxy line are superseded by ADR-017 (2026-12-01); the engine as one process, the run-config `exe` and the life line stay.**

## Context
- Strata's server starts the engine as `[exe, "--serve", *args]` and later signals only that pid (its lifeline terminates and kills the child pid; `docs/tt/protocol.md` section 1).
  A wrapper that forks the real engine would be orphaned on a kill, and `tt/tools/chip run` is such a wrapper (it forks, waits, times out and writes the log line afterwards).
- Every device process must go through the lease, CPU pinning and the namespace sandbox (ADR-012, ADR-014).
- The demo's launcher script (`run_qwen38_chat_server.sh`) accepts three profile names and numeric `--devices`, and with `p150-line` and no `--devices` it exports tray 1. We never run it (R14).
- The demo needs a 1x4 LINE of four chips. It derives the route from the cluster descriptor and accepts only a [1, 2, 2, 1] link graph (`physical_route.py`). UMD keeps every link between the visible chips,
  so four chips of tray 2 form a line only if no two non-neighbours are linked (an induced path). The 8-link "lines" 41-42-46-45 and 42-46-47-43 of `docs/tt/ethernet-r15.md` close a square and are rings.
- The demo's QuietBox descriptor asks for 4 links per pair; its fabric mode is STRICT and throws below `count`. Tray 2 has 2 links per pair.

## Decision
1. **`tt/tools/chip exec`**: lease, CPU pinning, start line in `runs.jsonl`, namespace sandbox, then `exec` in the same process (no fork, no timeout). The lock fds are inherited, so the lease ends when the process ends, even on SIGKILL.
   The engine writes the end line itself (`chiplib.record_end`). Tested: the pid is kept, the lease is held and then freed by a SIGKILL, and a parent-death signal set before the exec still kills the process through unshare and exec.
2. **`tt/engine/strata-tt-engine`** is the `exe`. For a device backend it needs `--lease-chips` and replaces itself through `chip exec` with the demo's interpreter; the second invocation (lease in the environment) serves. Without a lease the demo backend refuses to start.
3. **Protocol layer and backend are separate** (`engine_protocol.py`, `engine_backend.py`): the layer owns stdout (fd 1 is redirected to stderr before anything is imported), STOP/QUIT (read on their own thread; a STOP applies to the GEN that was current when it arrived), the PP heartbeat and the DONE line;
   a backend turns ids into ids. Backends: `fake` (tests, no device) and `demo` (the upstream session; M1 stage E). A non-ValueError exception from a backend is fatal: `ERR fatal GPU error`, close, exit 3.
4. **Heartbeat rule:** PP lines repeat during a long prefill step only while the backend keeps polling `should_stop` (at least every `TT_ENGINE_ALIVE_S`, 120 s). A hung device call is therefore not hidden from the server's silence limit and stall watchdog.
5. **Lines:** only induced paths are offered (`tt/engine/engine_profiles.py`, `tt/config/chips.yaml` groups). Fewest links to other trays: 8, reached by 41-45-46-47, 41-42-46-47, 43-42-46-45 and 43-47-46-45 (all contain the x8 chip 46); row-b (45-46-47-48) has 10, row-a 14.
   First choice **41-45-46-47**; row-b is the fallback. The profile's `visible_devices` is the sorted BDF list `chip exec` exports. One descriptor serves every line: `tt/serve/line-1x4-2links.textproto` (LINE 1x4, `count: 2`, RELAXED).
   The BF4 expert cache key hashes the mesh and physical ids, so the line is chosen before the cache is built.
6. **Requests the engine refuses with `ERR` instead of serving wrongly:** `GENI`, `logprobs > 0`, `logit_bias`, penalties with temperature 0, ids outside the vocabulary, prompt + max_new over the context. `top_k` above 32 is clamped to 32 with a note on stderr (the demo's device sampler limit).

7. **The engine's own life line (added 2026-11-12, found at stage E).** Strata's server starts the engine with `PR_SET_PDEATHSIG = SIGKILL` (`serve/lifeline.py`): a server that dies by `kill -9` or a crash kills the engine at once, and a mesh that is never closed is the worst way to end a process that holds four chips with the fabric enabled (a reset after it would be tray-wide and is not ours to run). The server is not ours to change; the engine is. `tt/engine/engine_lifeline.py` sets the parent-death signal to SIGTERM (the path that cancels the request, closes the mesh and exits), a thread watches the parent pid (a Python signal handler cannot run while the main thread sits in a device call), and a deadline (120 s, `TT_ENGINE_TERM_GRACE_S`) kills the process itself if the graceful end has not finished, so the server's guarantee that the engine never outlives it stays. `TT_ENGINE_LIFELINE=0` switches it off.

## Consequences
- The demo's own server, launcher and HTTP layer are not used; the session, chain and mesh code are (stage E).
- Each mesh open and close resets the Ethernet cores of the four chips, including the 8 links that lead to other trays (R15). Every device step on a line waited for the owner's word that the other tray owners were told (given 2026-11-12).

## Verified on the device (2026-11-12, `docs/tt/evidence/`, `docs/progress.md`)
The demo accepts our profile and the `count: 2` descriptor (validate, then a 1x4 mesh that opens in 13.9 s and closes without errors); its device tests pass except one that compares a frozen copy of an old softplus with the improved stock op; real layers match the demo's torch oracle (PCC 0.99 and above); the whole BF4 cache builds in 11 minutes.
The engine, started the way Strata's server starts it: start-up replay passes, the `json` record is reproduced 96/96, STOP in 49 ms (decode) and 0.205 s (inside a 32,000-token prefill), `PP` lines at most 0.2 s apart, a repeated request resumes its prefix, one `ERR` per refused request, QUIT and SIGTERM end it with exit code 0 and the chips are free at once.
Strata's real, unmodified server in front of it (HTTP): a chat request is answered correctly (greedy, streamed, and with the server's own sampling defaults and penalties); the server stopped by SIGTERM takes the engine with it; the server killed with `kill -9` ends the engine gracefully in 1.2 s (decision 7); `--idle-unload` frees the chips after the idle time and the next request loads the engine again (105 s).

## Verified so far (device-free)
`tt/tests/test_chip_exec.py` (8), `test_engine_protocol.py` (33, a real process with the fake backend), `test_engine_server.py` (6, Strata's real `serve/server.py` in front of our exe: handshake, a full request, the stop token, sampling keys, logprobs -> HTTP 400,
client disconnect -> STOP -> the next request works, fatal error -> 503 and exit code 3), `test_engine_profiles.py` (8), `test_make_tokenizer_dir.py` (5), `test_make_run_config.py` (4).
