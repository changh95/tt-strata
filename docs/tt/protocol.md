# Strata server <-> engine line protocol (pinned `dbb2d168`, engine 0.1.59)

M0 item 7 (ADR-002). First drafted by a read-only agent from this clone; 52 key citations were then checked by script against the clone (51 literal
hits; the 52nd, `server.py:2884-2888`, sends the stop line through the variable `stop_line`, so the word is not on the line). Items marked *inferred* or
*unverified* were not confirmed. Nothing was run. `S` = `serve/server.py`, `L` = `serve/lifeline.py`, `P` = `strata_control/procs.py`,
`D` = `strata_control/drafting.py`, `G` = `src/program/generate.cpp` (the reference engine); `S:123` = line 123. All lines are those of `dbb2d168`.

## 1. Process launch
- **Entry:** `python serve/server.py --engine strata --config run.json` (`--engine` defaults to `mock`, S:10003-10004). The config is read as utf-8-sig
  (S:10108-10109); `args` elements like `"--ple-io mmap"` are split in two (S:9388-9410).
- **Spawn:** `[exe, "--serve", *args]`, `cwd=cfg.cwd`, `stdin=PIPE, stdout=PIPE, stderr=<log>, text=True, encoding="utf-8", errors="replace", bufsize=1`, `env`
  (S:1212-1214). `exe` is made absolute against `cwd` (S:10284) or resolved from a `component:` reference (S:10281-10282). **No interpreter is prefixed:** `exe`
  must itself be executable (shebang plus chmod; `serve/test_fatal_recovery.py:42-44`). stderr is appended to the config `log` (S:1181), DEVNULL without one; the
  server first writes `[strata] <time> engine started: ...` there (S:1194-1196). stdout carries protocol lines only.
- **Config keys the server reads for the engine:** `exe`, `args` (required: no `args` raises KeyError, S:10284, 3919, 3848); `cwd`, `log` (S:9572, 1181, 880);
  `tokenizer` (a dir with `vocab.json`, `merges.txt`, `token_type.json`, optional `tokenizer.json`, `chat_template.jinja`; the server exits without it, S:10182-10204,
  10325); `model_name`, `arch` (default `qwen4exp`; picks model-card sampling and stop ids, S:9781-9783, 10348, 10205); `env`, `lib_dirs` (merged into the child
  env, S:4431, 4448); `gpu`, `gpu_roles` (CUDA_/HIP_VISIBLE_DEVICES only when present, S:4423-4430); `engine_ready_s` (READY deadline, default 900 s, S:3833-3842);
  `engine_silence_s` (in-request silence limit, default 300 s, 0 = off, S:3789-3797, 10312); `drafting`, `mtp` (`off` strips `--draft*` and `--mtp*` args; the rewrite
  is active for names matching `qwen3.8-flash-next...`, D:1104, 1121, 1147, 458; S:3931); `parallel` >= 2 appends `--batch N` (S:4051, 4044); `vision` appends `--vision` and
  starts a second encoder process, so leave it absent (S:3968-3975, 10239); `slot_save_path` enables SAVE/RESTORE (S:10441-10448). Others: S:3922, 3976, 3983, 4062,
  4101, 10236, 9492, 9570, 10152; `effort_position:"end"` reads the exe bytes for `--tail-role-token` (S:3769-3786). `idle_unload_s` makes the server stop and later
  restart the engine, so stop must free the device (S:10428).
- **Environment** (the server's own env unless noted): `STRATA_ENGINE_READY_S` 900, 0 = forever, the config key wins (S:390, 341-346); `STRATA_ENGINE_STALL_S` 90, 0 = off,
  read at import, no config key (S:355); `STRATA_KEEP_LEFTOVERS=1` skips `end_leftover_engines` (S:145); `STRATA_ENGINE_NICE` (S:4186-4200, 1203-1208);
  `STRATA_START_RETRIES` 3 (S:695); `STRATA_LIFELINE=watcher` (L:35); `STRATA_REQUEST_LINES` (S:1189); `STRATA_NO_PRESET` (S:9467).
- **Lifeline:** the engine gets its own process group (L:265-270, 287-288) and `PR_SET_PDEATHSIG=SIGKILL`, set before exec from one anchor thread (L:7-9, 85-93, 289-292).
  A record (pid, start token, argv, parent) goes to `procs/<pid>.json` under `$XDG_STATE_HOME` (L:302-306; P:203-223). `atexit` terminates then kills leftover children
  (L:228-250). Terminate and kill hit only the child pid (S:3115-3118): **the engine must be the `exe` process itself**, or a wrapper's children are orphaned.
- **`end_leftover_engines`** (S:137-158; before every spawn; never raises) ends only: (a) recorded processes whose argv and start time still match and whose recorded parent is
  dead (P:269-291); (b) orphans of exactly `exe`: command line has `--serve`, `p.exe()` is the same file, the parent is not us or an ancestor, no live older parent (P:404-442). SIGTERM,
  8 s, SIGKILL, then up to 120 s. An engine whose server lives is never matched (P:283-284, 429-436). For a shebang script `p.exe()` is the interpreter, so only (a) applies (*inferred*).
- **Shutdown** (S:3099-3139): write `STOP\nQUIT\n`, close stdin, wait 20 s; on timeout or pipe error terminate, wait 5 s; then kill, wait 20 s; then EngineStuck. QUIT or stdin EOF must end
  the engine (G:15444-15446, 15512). A second Ctrl+C kills at once (S:10597).

## 2. Startup handshake
Before READY every line is read (`_ready_pump`, S:1518-1531). `INFO ` lines split on whitespace into `k=v`: an all-digit value (optional `-`) becomes int, anything else (floats, `0.1.59`)
a string, a token without `=` stores `""` (S:1238-1241). Other lines are ignored.
- `READY <ctx> [stop] [multi=N]` (matched by prefix, S:1242-1247): `ctx` int = context tokens and the request limit; `stop` sets `can_stop`; `multi=N` enables DeepSeek parallel mode.
- INFO keys the server uses: `engine` -> `info["version"]` (S:1320-1321; BUILD.json beside the exe is the fallback, S:1174-1177; shown in /v1/status and /props, S:5855, 8509);
  `batch_slots` N>0 switches on the batch dialect (S:1335); `batch_groups` (S:1344, 1354); `logit_bias=1` allows logit_bias requests (`serve/logit_bias.py:111`);
  `conversation_cache_mib`/`_slots` feed the Monitor card (S:948-961); `cvec` (S:6717); `arena_mib`, `vram_free_mib` give start-up warnings (S:10313-10314); `vram_elastic` (S:5870).
  Other keys (kv, expert_slots, expert_cache_mib, spec, pcie_frac ...) only pass through `/metrics` `engine` (S:5782-5783). `vision` and `multi` are not INFO keys.
- **Version check:** MIN_ENGINE is `(0, 1, 46)` at `setup.py:271`, compared against BUILD.json `version` when setup installs or updates a packaged engine; the server never
  compares versions (`strata launch` does: `strata_cli/launch/runner.py:905-911`).
- **Failures** (S:1227-1316): past the deadline `proc.kill()` and EngineDied; EOF before READY is EngineDied with the log tail; a death within 30 s with no log line, rc != 1, is
  retried at 2, 4, 8 s (S:698-723, 1263-1279); `restart()` tries 3 times, 15 s apart (S:1533-1559). A bare `READY` or a non-integer ctx raises an uncaught IndexError/ValueError
  (S:1243-1244); `READY 0` reports failure but leaves the process running (S:1249-1254).

## 3. Server -> engine
- **GEN** (S:2775-2791; keys S:1651-1732): `GEN <max_new>[ k=v...][ rid=N] <id,id,...>\n`; the ids come last, comma-separated, no spaces; a line can be megabytes.
  `GENI <max_new>[ keys] <embeddings-path> <ids>` is the image form (S:2776). The reference takes the first token without `=` as the ids and skips unknown keys
  (G:15846-15901). The server clamps `max_new` to `ctx - 8 - prompt` (`CTX_SLACK`, S:296, 6066-6087) and answers 400 when no room is left; the reference engine repeats the rule
  as `ERR prompt (N tokens) + max_new (M) exceeds the context (C)` and rejects ids outside the vocabulary (G:16049-16056).
- **Keys**, sent only when: `temperature` > 0 (absent = greedy, S:1654); `top_p` < 1.0; `min_p` in (0, 1]; `top_k` int >= 0 (0 or > 64 is sent as 64, S:1659-1662; reference default 20, G:15805);
  `penalty_repeat` (!= 1), `penalty_freq`, `penalty_present` (!= 0), with `penalty_last_n` (request value or 64, S:1678-1684); `seed` int > 0; `ckpt=0` (no conversation
  checkpoint for this turn, G:15818-15822); `pin=N` (first N prompt tokens are a pinned shared prefix, G:15827-15831); `logprobs=K [allowed=ids]` (K 0..20: one `LP` line after each `T`);
  `cvec=0|1`; `logit_bias=id:b,...` (refused unless INFO `logit_bias=1`, S:1732); `rid=N` only with READY `multi`; `pen_from=N` only in the batch dialect; `prefill=1` only for split
  serving (S:2781). Ignore `pcie_frac`, `spec_min_p`, `pipe`, `aux_cpus`, `img_keys`, `marks`, `tail`, `shared`. With the default `arch` a thinking request is typically
  `GEN N temperature=1.0 top_p=0.95 top_k=20 <ids>`, non-thinking `temperature=0.7 top_p=0.8 top_k=20 penalty_present=1.5 penalty_last_n=64` (S:9753-9757, 6295); a config `sampling`
  block overrides it (S:9492-9559).
- **STOP** (bare line). Sent only if READY had `stop`: `if self.can_stop:` writes `stop_line` (S:2884-2888). It is sent whenever the consumer leaves early (stop token, stop string, loop guard,
  budget wrap, disconnect); a STOP right after EOS is routine. The batch path and `close()` send it unconditionally (S:1821, 2578, 3110). **Without `stop` in READY the server never stops a
  request and the engine runs on to `max_new`.** As the reference does: read stdin on its own thread and set an atomic flag at once (G:13821-13827), test it in prefill and decode
  (G:16894, 18756), clear it when a new GEN is dequeued (a STOP between requests is stale, G:15554). After STOP still send DONE (`cancel`, G:18226; a cancelled prompt read gives
  `DONE 0 ... cancel`, `serve/test_quiet_cancel.py:60`).
- **SAVE / RESTORE `<absolute path>`** (S:3015): only from POST `/slots/0?action=save|restore` with `slot_save_path` set and no batch (S:5099-5104), and by image jobs (S:5460). Replies (S:3000-3097):
  `SESSION <done> <total>` (non-decreasing); `SWAIT <letters> <1..3600>` before a blocking step; `SAVED|RESTORED <tokens> <bytes> <ms>` (4 fields); `SERR <invalid|storage|memory|io> <0|1> <reason>`
  (trailing space needed); `FATAL <reason>`. Any other line, even a bare `ERR` or a blank one, kills the engine (S:3097); `INFO`/`WARN` are tolerated (S:3094).
- **VRAM `[mib]`:** only from POST `/v1/vram` (S:5461-5465, 5469-5499); reply `VRAM k=v ...` or `ERR <text>` (S:1611-1640).
- **Batch dialect** BGEN/BGENI, BSTOP, BYIELD, BCO out; BT, BDONE, BADM, YIELDED, BCOK back: only when INFO `batch_slots` > 0 and no `multi` (S:1335-1337, 2753-2754; S:1434-1446, 1805-1895).
- **Ordering:** one GEN at a time (`fifo`, S:4873, 6421), sent after the previous DONE/ERR was consumed. One API request can issue several GENs (budget continuation, non-finite retry): old prompt plus
  output, `max_new - n` (S:6475-6476, 6593-6687).

## 4. Engine -> server
Dispatch after READY is `generate()` (S:2837-2881). **Flush every line** (the reference is unbuffered, G:3282). Unknown lines are ignored mid-request (they reset the silence timer, S:2833), ignored
in the VRAM exchange, fatal in the session exchange, and between requests they wait for the next request (a stray `DONE` ends it). Matching is by loose prefix (`DONE*`, `ERR*`, `T `, `PP `): log to stderr.
- `RESUME <n>`, once before reading: reused = n; PP baseline; SSE prompt_progress `cache` (S:2866-2870, 7215-7231); parse errors ignored.
- `PP <done> <total> [<ms> [<fresh tok/s>]]` (G:12655): needs two digit fields, else ignored; an optional 3rd/4th field must be a float or ValueError; feeds progress, heartbeat and the silence allowance (S:2853-2865).
- `T <id>`: `int(line[2:])`, extra text raises ValueError (S:2841). Includes the EOS token, which the server counts and breaks on.
- `LP <logprob> [id:logprob ...]` right after its T (awaited 0.5 s, other lines carried over; S:2842-2851, 7145-7183).
- **Exactly one terminator per GEN.** `ERR <text>`: ValueError; HTTP 400 `invalid_request_error` (non-stream, S:8401-8406) or an SSE error event (S:8778-8782); the engine stays in use. A DONE/ERR within
  0.3 s afterwards is swallowed; a later DONE would end the next request instantly (S:2916-2931). Fatal variant: text starting `fatal GPU error` raises EngineDied (503), marks the engine ended, the next
  request restarts it; the reference exits with code 3 (S:1938-1947; G:3236-3246).
- **`DONE`** (S:1568-1588; reference G:19674-19684). "needs" = minimum number of tokens in the line, including `DONE`:

| i | field | type | needs | used for |
| ---: | --- | --- | ---: | --- |
| 1 | generated | int | 6 | decode tok/s numerator (S:6737, 6886-6897) |
| 2 | prompt_tokens | int | 6 | stored only |
| 3 | prompt_ms | float | 6 | prompt time (S:6738, 6752, 6913) |
| 4 | decode_ms | float | 6 | first-to-last-token time (S:6739, 6886-6897) |
| 5 | finish | str | 6 | `nonfinite`: one retry, then error/length (S:2874, 6593-6614); `cancel`: prompt accounting (S:6852-6860, 6907); others stored |
| 6, 7 | drafts_accepted, drafts_offered | int | 9 | totals, history, `draft_n*` (S:6744-6755, 6920) |
| 8 | reused | int | 9 | cached prompt tokens (S:6750, 6906) |
| 9, 10 | hits, lookups | int | 11 | expert hit rate (S:6719) |
| 11-13 | ram_blobs, file_blobs, file_mb | int, int, float | 14 | history only (S:6741-6742) |
| 14 | prompt_read | int | 15 | tokens really read; corrects cache_n (S:6907-6910) |
| 15 | offloaded | int | 16 | pcie_share = offloaded / (lookups + offloaded) (S:6722-6724) |
| 16+ | `chunk=`, `experts_streamed=` | int | none | stored; others ignored (S:1582-1588) |

  Reached fields must parse (`int("12.0")` fails); a threshold that is not reached drops its fields silently (7 or 8 tokens: no drafts).
- **Finish reasons:** the reference emits stop, length, cancel, nonfinite (G:18201, 18226, 18754-18756). The server computes its own: `stop` when a token is in `stop_ids` (Qwen `<|im_end|>`,
  `<|endoftext|>`, each only if one token, S:4660-4676, ids 248046/248044 at S:973) or a stop string (S:6504-6510, 6535); default `length` (S:6329); `cancel` (S:6688); `error`; `disconnect`.
  An engine that swallows EOS is reported as `length` and tool-call logic keyed on `stop` fails (S:7006, 7295). Only the engine enforces `max_new` (S:6475).
- Other lines: `BSTAT w r a ms` and `PSTAT ...` are swallowed by prefix; invalid ones are dropped (S:1413-1422, 1048-1074).

## 5. Timing and liveness
- **Silence** (300 s): before the first line `300 + min(prompt, 32768)/50` s; after PP `max(300, 3*chunk/tok_s)` with PP field 4; after a T 300 s (S:2793-2809, 2838, 2859-2862, 319). Expiry kills the
  engine without STOP: EngineSilent, a 503; the next request restarts it (S:2971-2984).
- **Stall watchdog** (S:2818-2823, 2934-2969, 379-385): after 90 s without a line, psutil samples user+system CPU and read+write bytes of `proc.pid` only (children and devices are not counted). If both moved
  <= 0.5 s and <= 1 MiB and telemetry GPU utilisation is < 10% (S:5662-5665; a Tenstorrent device is unlikely to register, *inferred*) the engine is killed. **An idle wrapper, or a Python thread blocked in a
  device call that prints no PP, dies after about 90 s.** Remedies: print PP every ~30 s, or start the server with `STRATA_ENGINE_STALL_S=0`. Without psutil nothing is ended.
- **STOP drain** (READY had `stop`): the current allowance covers it all; lines do not extend it (S:2893-2910). Without `stop` each line only has to arrive in time.
- **Disconnect or cancel:** a watcher polls the socket every 0.5 s (S:7780-7806) and sets the cancel Event; `generate` polls it every 0.5 s and on each T/PP (S:2814-2817), then STOPs and drains to DONE holding
  the turn; a write error does the same (S:8764).
- **Parallel:** `rid`, `STOP <rid>` (S:2760-2767); `T|PP|DONE|ERR <rid> ...` routed in the pump (S:1423-1433); batch drain limits 300 s, 600 s (S:1124-1125).

## 6. What the server computes from the engine's output
`/metrics` (S:5734-5792): `engine` = model, max_context, images + INFO; `live`: PP progress, `tok_s` over a 2 s window of T arrival times (S:5667-5688, 314), `prefill_tok_s_mean` = PP field 4; `requests` rows
(S:6726-6745): prompt_tokens, reused, output_tokens (the server's count), prompt_ms, decode_ms, decode_tok_s = generated / (decode_ms/1000) if generated >= 2, hit_rate, pcie_share, blob fields, drafts; `totals`
(S:4919-4921, 6747-6755). Prometheus (S:5810-5831). `timings` (S:6900-6921): cache_n = max(reused, prompt - prompt_read), prompt_per_second, predicted_per_second, draft_n, draft_n_accepted. The prompt-cache card
needs INFO `conversation_cache_mib` > 0 and stderr lines `conversation cache: (parked|skipped|restored) N tokens ...; parked=P bytes=B [evictions=E]` (S:880-883, 952-962).

## 7. Minimal engine, and what wedges the server
**First engine (M1):** accept `--serve`; `INFO engine=<version>`; `READY <ctx> stop`; GEN parsing; PP heartbeats; one T per token including EOS; one `DONE` of at least 6 fields (send 9: drafts `0 0`, reused);
`ERR <text>`; STOP through a reader thread plus a flag; exit on QUIT or EOF and free the device; log on stderr. Optional: RESUME, LP, SAVE/RESTORE, VRAM, GENI, batch.
**Crashes or wedges the server:** a bad READY; a DONE with < 6 or non-numeric fields (the exception skips `done=True`: STOP, a wait of the whole allowance up to 300 s, then a kill; S:2871-2876, 2882-2910);
a non-integer T; non-float PP ms; tokens without DONE; unflushed output; a DONE more than 0.3 s after ERR; stdout text starting `T `, `PP `, `DONE`, `ERR`; ignoring `max_new` or STOP; no EOS token; `vision`, `parallel`
or multi-GPU keys in the config; no exit within 20 s of QUIT.

## 8. Reference engines and tests
`G` entry points: `--serve` 3611; main 3277; stdin thread and STOP 13790-13831; INFO 13964; READY 14087; command loop 15440-15512; SAVE/RESTORE 15566; GEN parse 15793; RESUME 16794; PP 12655, 16949; T 18746;
DONE 19674. `tests/tuning/stub_engine.py` (52 lines): `READY 32768 stop`; each GEN gives one PP, `max_new` T lines and `DONE ... stop 0 0` (8 tokens, no drafts); ignores STOP and INFO; a blank line or QUIT exits (28-47).
`serve/test_quiet_cancel.py:23-65`: reader thread with a STOP flag cleared per GEN, `READY 4096 stop`, `DONE 0 128 1 0 cancel 0 0 0`, minimal `DONE 1 20 1 1 stop`. Fuller fakes: `serve/test_parallel.py:27`,
`serve/test_stream_ownership.py:45-93` (adds VRAM, SAVED/RESTORED).
**Testing without a device:** (1) patch Popen so `cmd[1:]` runs your script (`mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: real([sys.executable, script, *cmd[1:]], **kw))`), then
`server.StrataEngine("strata", args)`, `Service(engine, ByteTokenizer(), ChatTemplate(...))`, `server.serve(service, port=0)` (`serve/test_quiet_cancel.py:74-80`); (2) the real spawn path with a shebang script, chmod 0o700
(`serve/test_fatal_recovery.py:42-44`), with `STRATA_KEEP_LEFTOVERS=1` and a temp `XDG_STATE_HOME` because spawn writes `procs/` records; (3) the whole server through `server.main(["--engine","strata","--config",cfg])`, which needs a tokenizer dir (S:10187).

## 9. What this means for our engine
- The `exe` is a Python entry script with a shebang (or a small launcher that `exec`s Python): the engine process itself, not a wrapper, and run by `tt/tools/chip` for the device (the server starts only the `exe`).
  How the lease and the server's spawn fit together (the server spawns the exe; the exe must start its device work through the launcher) is a design question for M1.
- Print `PP` at least every 30 s during any long device step, or the stall watchdog can kill the engine after about 90 s (S:355, 2934-2969); the first prompt chunk of a long prompt is the risk. `psutil` decides whether it fires at all.
- Report `INFO engine=0.1.59`, `READY <ctx> stop`, 9-field `DONE`s; use `offloaded`, `hits/lookups`, `ram_blobs` to report the host tier (they are Strata's own measurement fields).
- Keep `drafting` explicit in the run-config (off in M1) and leave `vision` out; `parallel` only with a backend of several user slots (Q-L C1, section 10), never for the demo backend.
- Per-instance `exe` paths are the safe default; for a shebang script, orphan matching by `exe` probably does not apply (inferred above).

## 10. Several requests at once: the multi/rid dialect (Q-L C1)
Read from `S` and from upstream's DeepSeek engine `src/dsv41/ds4_main.cpp` (`DS`), the reference for this dialect; our engine speaks it with a
backend that has more than one user slot (`tt/engine/engine_protocol.py`, `--backend lab --lab-users N` or the server's `--batch N`; the fake
backend's `--batch N` for tests).
- **Switch:** `READY <ctx> stop multi=N` (DS:516-517; S:1246). The server then sets `batch = multi` (S:1336-1337): no FIFO, every request its own
  figures (`last` is thread-local, S:1128-1144). A config's `"parallel": N` reaches a non-DeepSeek engine as `--batch N` (S:4006-4050; a value above 8
  is passed on with a warning, so the engine runs at most 8). The server compares N with what it asked for and says so when it differs (S:1334-1341).
  Never send `INFO batch_slots`: that is the batch dialect's switch (S:1335).
- **Requests:** `GEN <max_new>[ keys] rid=<K> <ids>` (S:2759-2785), every request at once, no cap of the server's own (only `max_queue`, unset by
  default, S:4998-5001). rids count up from 1 and are never reused, also across engine restarts (S:1382-1384, 2761-2764). The engine queues what does not
  fit its slots (DS:1838-1841, 1879-1884 `waiting`).
- **Lines out:** every line a request causes carries its rid after the keyword: `T <rid> <id>`, `PP <rid> <done> <total> <ms> <rate>`,
  `DONE <rid> <the nine DONE fields of section 4>`, `ERR <rid> <text>`. The pump takes the rid out and hands the rest to that request
  (S:1423-1430); a line for a rid that has ended goes nowhere. `STAT ...` lines are kept as `multi_stat` and not used (S:1431-1433). Any other line
  goes to the control queue that VRAM reads (S:1447). **RESUME and LP are not routed:** the reused tokens are reported only in DONE field 8; logprobs
  above 1 token are refused by the server with parallel requests (S:8710-8718).
- **Cancel:** a request that leaves writes `STOP <rid>` (S:2765-2767, 2884-2888) and drains its own queue to `DONE`/`ERR` within its allowance. A bare
  `STOP` ends every request (DS:134-136, 185-189); the server sends one only at shutdown (`STOP\nQUIT`, S:3099-3139).
- **One terminator per rid:** a bad GEN is `ERR <rid> <text>` (DS:1094-1097) and the other requests go on (DS also writes a DONE after some of its
  ERRs, which the server swallows within 0.3 s, S:2917-2934; ours never does). A GEN without rid gets a bare `ERR` (DS:1815-1817);
  the server never sends one in this mode.
- **Silence is per request:** each request's own allowance (S:2794-2809) is reset only by its own lines. A request that waits for a slot hears nothing
  from DS. Our engine sends it `PP <rid> 0 <total> <ms> 0.0` every `TT_ENGINE_HEARTBEAT_S` while it waits and while its prompt is read (rate 0
  leaves the allowance as it is, S:2853-2862), and stops when the main thread has shown no life for `TT_ENGINE_ALIVE_S` (section 5's rule).
- **Fatal:** every request in flight gets `ERR <rid> fatal GPU error: ...` (EngineDied, 503, S:1938-1947), then one bare `ERR fatal GPU error: ...` as
  the engine's last line, which the pump keeps as `last_err` for the death note (S:1449-1451); exit code 3.
- **End:** QUIT, EOF or SIGTERM: every request (queued ones too) ends with its `DONE <rid> ... cancel`, then the backend closes; the server waits 20 s
  for the exit (S:3099-3139). DS writes no DONE for requests still waiting (DS:1879-1884 `admit_waiting` stops on quit); the server then ends them
  with EngineDied when stdout closes (S:1455-1456).
- **SAVE / RESTORE** are refused by the server whenever `batch` > 0 (501, S:5101-5104). VRAM is answered at once with a bare `ERR VRAM: ...`.
- **What the shell does** (`engine_protocol.Engine._serve_multi`): the stdin thread parses and checks each GEN and submits it to the backend's
  queue (`MultiBackend.submit`), or cancels on `STOP <rid>`; the main thread calls the backend's `step()` in a loop and writes its events
  (`admit`, `progress`, `token`, `done`) as lines, under one output lock. The DONE fields come from the backend's result: generated (the T lines
  sent, the stop token included), prompt tokens, prompt_ms (admission to the first token), decode_ms, finish, drafts, reused.

## Unverified or inferred
PDEATHSIG surviving a shebang exec; `\r` also splitting lines in text mode; multi-megabyte lines; on a Tenstorrent host (nothing run): `detect_backend()` returns None (`engine_component.py:588`), so DFlash2 is off (D:177)
and `vram_fit` is a no-op (`vram_fit.py:287`), GPU telemetry reads 0, nvidia-smi/NVML probes fail harmlessly; `end_orphans` never matching a shebang script; the HTTP status of a malformed DONE (S:8422-8431 covers only the
non-streamed case); the seed default (reference `req_seed = 0`, G:15806).
