# ADR-015: The engine is one process that leases its own chips; the 4-chip line is an induced path

Status: Accepted (the owner approved the M1 plan on 2026-11-11). The first line (41-45-46-47) is confirmed at bring-up by the topology and profile checks.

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

## Consequences
- The demo's own server, launcher and HTTP layer are not used; the session, chain and mesh code are (stage E).
- Whether the demo accepts our profile and descriptor on tray 2 is not known until bring-up (stage D): the fields come from reading `hardware_profiles.py` and `physical_route.py`, not from a run.
- Each mesh open and close resets the Ethernet cores of the four chips, including the 8 links that lead to other trays (R15). Every device step on a line waits for the owner's word that the other tray owners were told.

## Verified so far (device-free)
`tt/tests/test_chip_exec.py` (8), `test_engine_protocol.py` (33, a real process with the fake backend), `test_engine_server.py` (6, Strata's real `serve/server.py` in front of our exe: handshake, a full request, the stop token, sampling keys, logprobs -> HTTP 400,
client disconnect -> STOP -> the next request works, fatal error -> 503 and exit code 3), `test_engine_profiles.py` (8), `test_make_tokenizer_dir.py` (5), `test_make_run_config.py` (4).
