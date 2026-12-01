# Bring-up runbook for the 4-chip line (M1 stage D)

> **Hosts after 2026-12-01 (ADR-017):** this page describes the Galaxy run of M1 (tray 2, `tt/tools/chip`, line 41-45-46-47). On T1/T2 there is no lease tool or sandbox, the demo's public profile (`tt-quietbox-2` on T2) decides the chips, and commands run directly; the T2 bring-up is in `docs/phases.md` ("T2 bring-up") and `docs/progress.md`.

Written 2026-11-11 before any step ran. Every step below that opens a chip waits for the owner's word that the other tray owners were told (R15, `docs/tt/notice-tray-owners.md`).
Order: read-only checks first, then the demo's own tests from small to large, then the cache build, then the demo's acceptance run. Each step ends with a `runs.jsonl` line and a
`docs/progress.md` entry; the first run of each kind is traced with `tt/tools/strace_devices.py` (`--leased N --bdfs ...`) and must show only the leased nodes.
Line (first choice): `tray2-41-45-46-47` = `0000:41:00.0,0000:45:00.0,0000:46:00.0,0000:47:00.0` (`/dev/tenstorrent/8, 12, 13, 14`), 8 links to other trays. Fallback: `tray2-45-46-47-48`.

Command pattern (the lease, `TT_VISIBLE_DEVICES`, CPU pinning and the sandbox come from `chip`; `demo_env.py` prints the rest):

    cd /home/ttuser/experiments/strata-data/run-cwd
    CMD=$(python3 /home/ttuser/experiments/strata/tt/serve/demo_env.py --line tray2-41-45-46-47 --mode MODE [--stage-limit N] [--quant-store STORE] --mkdirs)
    /home/ttuser/experiments/strata/tt/tools/chip run --chips 0000:41:00.0,0000:45:00.0,0000:46:00.0,0000:47:00.0 --cores 8 --timeout SECONDS --note "..." -- bash -c "$CMD"

## Steps
| # | Step | Opens a chip? | Expect | Stop and ask if |
| --- | --- | --- | --- | --- |
| D0 | the demo's no-device tests with the real checkpoint (`QWEN38_CHECKPOINT=...`, through `chip run --none`): the 114 tests that skipped without it | no | all pass | a failure (note which: checkpoint layout, config pins) |
| D1 | UMD-only cluster descriptor of the 4 BDFs (`tt/tools/probe_topology.py`, read-only, as in stage B), then `--mode validate` (provenance and CPU preparation, no mesh) | UMD only | 4 chips, a [1,2,2,1] link graph with 2 links per pair, no remote chips; validate passes | the graph is not a line, a link count differs from `chips.yaml`, a digest or revision check fails |
| D1b (optional, not run: ADR-016 is shelved) | `tt/quant/check_packer.py --checkpoint ...` on the leased line (UMD only; the host BFP4 packer needs a visible chip): the packer's rounding equals `bf4_grid.round_rtn`, and values on the grid are stored without loss (ADR-016) | UMD only | all combinations pass | any difference: the quantizer premise is wrong, stop before the cache build |
| D2 | open and close a 1x4 mesh with our descriptor and profile, nothing else (first tt-metal open of a chip with outward links) | yes | the mesh opens, `physical_route` accepts the line, close is clean | a fabric or descriptor error (note which: `count`, STRICT, route), a hang |
| D3 | the demo's single-op tests: `QWEN38_FUSED_DEVICE_TEST=1 pytest .../tests/test_gr_device.py` then `test_router_tail_device`, `test_gdn_rows_device`, `test_gdn_step_device`, `test_qsa_block_device`, `test_gdn_public_device`, `test_sampling_tails_device` | yes | all pass (PCC floors in `tests/pcc_thresholds.json`) | a failure: firmware/KMD (R1) is the first suspect, then our descriptor |
| D4 | one layer against the torch oracle: `test_gdn_tp` (layers 0, 46), `test_qsa_tp`, `test_layer_tp` (layers 0, 3); `test_moe_tp` only after the BF4 cache of its layers exists | yes | PCC above the floors | below a floor |
| D5 | BF4 cache build, layer by layer: `--mode prepare --quant-store STORE --stage-limit 1`, then 2, 4, 8, ... (each run hashes the layers already built; the cache key binds to the line, so the line is final before this step). `STORE` is the quantized expert store of ADR-016 (`strata-data/quant/<id>`, all 48 layers finished, `LayerStore.verify()` clean): the demo's server then runs through `engine_quant_server` and the cache goes to `caches/bf4-experts-<id>`. Without `--quant-store` the checkpoint's own weights are packed (plain rounding, which misses the quality gate: docs/tt/gates.md G4) | yes | `caches/bf4-experts/<key>/layer-NN` appear; 1.4156 GB per layer (69.4 GB for 49 layers on an 8-bank ring, 76.5 GB on 7 banks) | `df` below 60 GB free, a hash error, a hang |
| D6 | the demo's acceptance run without MTP: `--mode acceptance --quant-store STORE` (`--acceptance --require-json-96 --acceptance-only`). The records are CPU greedy streams of the unquantized model: a quantized model can differ from them at near-ties, so the gate for it is the `json` record's 96/96 as the demo defines it plus the quality gates (G6); a miss is reported with its first divergence and compared with Ref B4/B4g's own agreement on the same record before it is called a failure | yes | the `json` record matches 96/96; the other records are reported | below 96/96 |

README says the validated command uses `--mtp 4`; we start without MTP (M1) and add it only if the acceptance run needs it.

## If something hangs
Kill our own job (never another agent's), mark the 4 chips suspect, stop every job of ours on tray 2, write `docs/incidents/<date>.md`, ask the owner. A reset is tray-wide: never run one ourselves.
`TT_METAL_OPERATION_TIMEOUT_SECONDS` (600 in `demo_env.py`) makes a stuck device operation raise instead of blocking for ever; `chip run --timeout` is the outer bound.

## Done (2026-11-12, evidence `docs/tt/evidence/m1-d1-d2-2026-11-12.json`)
- D1: the UMD probe shows the induced line 41-45-46-47 with 2 links per pair; the demo's `--mode validate` passes (route [0,1,2,3] over nodes 8, 12, 13, 14).
- D2 (`tt/tools/d2_open_close.py`, run through `chip run` under `strace`): the 1x4 mesh opens in 13.9 s with our profile and the `count: 2` descriptor, closes cleanly (0.01 s, no cleanup errors); only the leased nodes were opened. So the demo accepts our profile and descriptor, and the firmware/KMD (19.13.1.0, 2.10.0) open the line.
- Seen, not caused by us: channels 6 and 7 of chips 45, 46, 47 face other trays and became active between D1 and D2 (they were already active when D2 began; see `docs/progress.md` 2026-11-12).

- D3 (`tt/tools/run_demo_tests.sh LABEL TIMEOUT FILE...`, evidence `docs/tt/evidence/m1-d3-2026-11-12.json`): 44 tests pass on the line (gr 3, router tail 3, gdn step 2, qsa block 15, gdn public 19, sampling tails 2) and the demo's source-rounding test passes (3). **`test_gdn_rows_device` fails on this tag, in both parametrizations:** the fused kernel's softplus is the demo's frozen copy of an older stock softplus (about 1e-4 relative from exact), the chain's stock op is now accurate, and the test wants them bit-identical. The device reproduces the frozen numerics exactly, so this is not the firmware, KMD or descriptor; the test is left as it is and reported (progress.md 2026-11-12).

- D4 (evidence `docs/tt/evidence/m1-d4-d5-2026-11-12.json`): all pass, PCC far above the floors: GDN layers 0 and 46 0.99997+, QSA layers 3 and 47 0.9999, layer 3 with MoE 0.9994+, layer 0 with MoE 0.9988, 0.9940, 0.9897 (floor 0.98; injection 0.975 at worst, floor 0.95), MoE 0.986-0.989 (floor 0.98). `run_demo_tests.sh` sets `QWEN38_CACHE_ROOT`, so `test_layer_tp` and `test_moe_tp` find the BF4 cache that D5 built.
- D5: the whole BF4 expert cache is built with the demo's own builder: 49 layers (48 backbone and the MTP layer the demo builds anyway), 12.9-13.1 s and 1.4 GB per layer, 65 GiB, 11 minutes of builder time; five `prepare` runs (1, 3, 16, 16, 13 layers) through `tt/tools/run_demo_mode.sh`; the cache key binds the line.
- Gotcha found by D6's first attempt: the demo's acceptance options are `--acceptance-prompts FILE --require-json-96 --acceptance-only` (there is no `--acceptance`); `tests/test_demo_env.py` now parses every mode's arguments with the demo's own parser.

## Not known until D6 and later
The startup replay time and whether the demo's acceptance records pass without MTP (D6); the JIT cache size and the cold-start time of the full model.
