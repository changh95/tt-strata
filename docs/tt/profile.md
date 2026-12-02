# Profiling a decode token on T2 (P1 stage 0.2)

How `tt/tools/decode_profile.py` measures where a decode token's time goes, and why. Facts are from the pinned tt-metal (`v0.83.0-dev20261107`,
`0652853d`); M = `strata-deps/tt-metal`, D = the demo directory. Nothing here changes the engine's serving path.

## The decode loop (D/tools/qwen38_chat_session.py:995-1007, 2005-2032)
Per token, on the host: read the previous token row (non-blocking), record an event, enqueue the HEAD trace (embedding and layer 0), wait for the
event (that is, for the previous TAIL to finish), take the token, look up its 16 n-gram rows and write the 5,120 B PLE row, enqueue the TAIL trace
(layers 1-47, final mixer, LM head, argmax). The device runs HEAD while the host does the PLE work, so the host's part of the critical path is
the time from the wait's return to the TAIL enqueue; if it is longer than HEAD, the device idles.

## Two measurements
1. **Host timing** (always, unprofiled build): the steps above are wrapped with a monotonic clock. Output per token: the wait, the PLE refresh,
   the wait-to-TAIL host time, and the token period. These are the numbers to trust for wall-clock.
2. **Device profiler** (`--device-profiler`): tt-metal's in-process profiler.
   - Variables: `TT_METAL_DEVICE_PROFILER=1`, `TT_METAL_PROFILER_CPP_POST_PROCESS=1`, `TT_METAL_PROFILER_MID_RUN_DUMP=1`, `TTNN_OP_PROFILER=1` (must
     be set when the traces are captured, or op names stay empty), `TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=N`,
     `TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1`, `TT_METAL_PROFILER_DIR` (M/tt_metal/llrt/rtoptions.cpp:1057-1385,
     M/tt_metal/impl/profiler/profiler_paths.hpp:21-39).
   - Reads: `ttnn.ReadDeviceProfiler(mesh)` (M/ttnn/cpp/ttnn-nanobind/device.cpp:765-781) once after start-up (drains the replay's programs) and
     once after the request; results in `<dir>/.logs/cpp_device_perf_report.csv` (columns M/tt_metal/impl/profiler/profiler_analysis.cpp:670-687).
   - The tool sums `DEVICE KERNEL DURATION` per chip by op over the HEAD and TAIL replays (`METAL TRACE ID`, `METAL TRACE REPLAY SESSION ID`),
     and marks collectives by op name.
   - Cost: kernels are rebuilt with markers, each read syncs, and DRAM is reserved per program (about 4.8 KB per program per DRAM channel;
     M/tt_metal/impl/profiler/profiler_state_manager.cpp:25, 61-92, M/tt_metal/llrt/hal/tt-1xx/blackhole/bh_hal.cpp:40-55). Overflow drops markers
     with a log line ("Profiler DRAM buffers were full"). Chips' clocks are not synchronized, so a collective's time on one chip includes waiting
     for its peers.
   - The demo server and the engine refuse these variables. Only this tool may pass them, by setting `STRATA_ENGINE_PROFILE=1`
     (`tt/engine/engine_demo.py`); a run-config never sets it.

## Running it
Demo python, cores 1-7 and 9-15, nothing else on the chips, under the thermal log:

    python3 tt/tools/thermal_log.py wait-cool --below 50
    python3 tt/tools/thermal_log.py log --out OUT/thermal.jsonl --stop-file OUT/stop &
    taskset -c 1-7,9-15 <demo python> tt/tools/decode_profile.py --out OUT --tokens 32 [--device-profiler --prompt-tokens 64] [-- ENGINE OPTIONS]
    touch OUT/stop

Results: `OUT/decode-profile.json` (request 0 warms, request 1 is reported).
