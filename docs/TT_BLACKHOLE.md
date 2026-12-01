# Strata on Tenstorrent Blackhole (experimental)

Status 2026-12-02. Strata's server, web app and APIs are unchanged; only the engine process is new (`tt/engine/`).
It serves **Qwen3.8-Flash-Next** (text only, all 512 routed experts) on a **Tenstorrent QuietBox 2**, four Blackhole chips, and it is started
from a normal Strata run-config. Every number below was measured on one QuietBox 2, and each one names its evidence file. The speed numbers are a
reference, not a result: nothing has been tuned for speed yet.

## What works
| | |
| --- | --- |
| Machine | QuietBox 2: 2x p300c cards = 4 Blackhole chips in one ring, each chip on PCIe Gen4 x4. All four chips are used, through the demo's public profile `tt-quietbox-2` (the ring opened as a 1x4 line, 2 Ethernet links per pair). `tt/engine/host_profiles.py` detects the machine from sysfs |
| Model | `Qwen/Qwen3.8-Flash-Next` at revision `f5d08274bafd` (the original BF16 weights), experts packed to bfp4_b by the demo's own converter |
| Context | up to 32,704 tokens per request (allocated 32,768); 262,144 is a later milestone |
| Requests | one at a time (batch 1). Greedy and sampled: temperature, top_p, top_k up to 32, min_p, penalties with temperature above 0, seed. No images, no `logprobs`, no `logit_bias`, no speculative decoding |
| Server | Strata's unmodified `serve/server.py`: OpenAI and Anthropic APIs, streaming, STOP, `--idle-unload` |

## Measured on the QuietBox 2 (2026-12-02)
| What | Result | Evidence (`docs/tt/evidence/`) |
| --- | --- | --- |
| The demo's start-up replay (12 CPU greedy records, no MTP) | `json` record 96/96 at every start (10 starts). 2 of 12 records are identical; the other 10 leave the CPU stream at the same token as on the Galaxy | `t2-c5-2026-12-02.json`, `t2-gates-2026-12-02.json` |
| Real layers against the demo's torch oracle | GDN and QSA layers PCC 0.99989-0.99999; layers with BF4 MoE 0.9897-0.9996; MoE 0.986-0.989. All equal to the Galaxy's values to six decimals | `t2-c3-2026-12-02.json` |
| Real server, HTTP | "Paris": greedy, repeated identically, streamed, and with the server's own sampling defaults. Server `kill -9`: the engine closes its mesh and exits in 1.2 s. `--idle-unload` frees the chips, and the next request reloads the engine (82 s) | `t2-d1-d2-2026-12-02.json` |
| Protocol | STOP ends with `cancel` in 0.05 s (0.18 s inside a 32K prefill). A bad token or an over-long request gets one `ERR` and the engine stays usable. SIGTERM: exit 0 in 1.2 s. QUIT: chips free at once | `t2-d1-d2-2026-12-02.json` |
| Repeated greedy runs from fresh prefills | identical (3 x 2 prompts, 96 tokens each) | `t2-gates-2026-12-02.json` G8 |
| GSM8K, first 50 problems (greedy, non-thinking template, up to 1,024 new tokens) | **49 of 50**. The miss was cut at the token limit, as on the Galaxy | `t2-gates-2026-12-02.json` G7 |
| Short-context quality against the float32 CPU reference (`data/quant_quality/v1`, 4,995 positions) | top-1 **87.37%**, mean KL **0.1420**, perplexity 4.084 vs 4.030. The initial thresholds (92%, 0.06) are **not met**; this is reported, not optimized | `t2-gates-2026-12-02.json` G6 |
| Time to start | 81-83 s with warm caches. 312 s the first time, which also wrote the component caches | `t2-c5-2026-12-02.json` |
| Speed, reference only (greedy, 256 tokens, MTP off) | prompt **701-704 / 792-801 / 784-804** tok/s and output **38.1 / 36.3 / 36.3** tok/s at 1K / 4K / 32K. Time to first token 1.4 s / 5.0 s / 40-41 s | `t2-d4-speed-2026-12-02.json` |

For scale only: Strata's own table (`bench/results/2026-09-29-speed-0126`) was measured on an RTX 5070 with the Q2_0 pack and speculative decoding.
It gives prompt 536 / 1,299 / 2,171 and output 87.3 / 93.0 / 81.8 tok/s at 1K / 4K / 32K. The hardware, the weights (2-bit pack vs 4-bit experts)
and the decoding (MTP on vs off) all differ.

Where the quality numbers come from: the demo rounds the original BF16 experts to 4 bits, with a shared exponent per 16 values and nothing
calibrated. Strata's own recommended 3-bit pack scores 87.9% / 0.142 against Q8_0 with the same tool (`docs/MAC.md:184`). So the result is in the
range Strata ships on other hardware, but the references differ and the comparison is for scale only.

## Run it on a QuietBox 2
The machine is single-tenant (ADR-017): every chip is the engine's, there is no lease tool, and only one process may use the chips at a time.
1. **Software.**
   - tt-metal at tag `v0.83.0-dev20261107` in `../strata-deps/tt-metal`, built with `./build_metal.sh --release`, plus the demo's Python
     environment (`create_venv.sh`, then `transformers==5.16.1`).
   - Measured with KMD 2.11.0 and firmware 19.15.0 (`PINS.md`, "Host stack, T2").
2. **Checkpoint** (360 GB, 131 shards): the demo's `tools/download_checkpoint.py` into `../strata-data/checkpoint/f5d08274bafd`. It verifies
   every shard's SHA-256.
3. **Tokenizer directory** for Strata's server, from the GGUF header of a Strata pack (the first 64 MiB of shard 1 are enough):
   `python3 tt/serve/make_tokenizer_dir.py SHARD1.gguf OUT_DIR --verify`.
4. **BF4 expert cache** (65 GiB, 49 layers, about 7 s per layer, resumable):
   `tt/tools/run_demo_mode.sh LABEL 3600 prepare`. It refuses to start with less than 60 GB of disk free.
5. **Run-config:** `python3 tt/serve/make_run_config.py --tokenizer OUT_DIR --out cfg.json`.
   - The profile is detected from sysfs; the checkpoint and cache roots default to `../strata-data`.
   - The config sets speculative decoding off, no vision, and a long READY deadline. It also sets `STRATA_ENGINE_NICE=0`, because on a host
     with integrated Radeon graphics the server would otherwise start the engine at nice +5.
6. **Serve:** `taskset -c 0 python -m serve.server --engine strata --config cfg.json --port 8080`. The engine pins itself to the other cores
   (1-7 and 9-15) and takes about 80 s to be ready. Each start replays the 12 records and checks `json` 96/96.
7. **Check it:**
   - `tt/tools/engine_smoke.py` (the protocol) and `tt/tools/server_e2e.py` (through the real server).
   - `tt/tools/engine_speed.py` (reference speed).
   - Quality: `tt/engine/strata-tt-engine ... --score set.ids.json --score-out run.tsv`, then `tools/quant_quality.py compare`.

## Things to know
- **Pinned uploads are off.** With the QuietBox 2's translating IOMMU, tt-metal pins the host memory of every upload over 32 MB. The demo's
  embedding upload borrows the checkpoint's private file mapping, and the pin of that mapping looped in the kernel for 40 minutes; only SIGKILL
  ended it. `TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0` (set by `tt/serve/demo_env.py`, forced by the engine) sends every upload through the
  command queue instead (`docs/incidents/2026-12-02.md`).
- **One process on the chips at a time.** A second process waits for UMD's per-chip lock, which looks like a hang. The bring-up scripts refuse
  to start while a `/dev/tenstorrent` node is held.
- **After a hang:** stop the job, `tt-smi -r`, then a mesh open and close to check the chips (`tt/tools/d2_open_close.py`). Never `tt-flash`.
- **The server's `kill -9` is survivable.** Strata's server sets its engine to die by SIGKILL when the server dies. The engine replaces that
  with SIGTERM plus a 120 s deadline, so that the mesh is closed first (`tt/engine/engine_lifeline.py`, ADR-015 decision 7).
- **Penalties need a temperature.** The server refuses greedy requests with a presence, frequency or repetition penalty (plain argmax). The
  server's non-thinking defaults (temperature 0.7, presence penalty 1.5) work.
- **`top_k` above 32 is clamped to 32** (the demo's device sampler limit). `penalty_last_n` is ignored: the demo's sampler penalizes over its
  own history.
- **A prefix is reused** when a request starts with the previous one (`RESUME n`). A stopped request leaves the engine usable.

## Known issues
- The quality gate G6 is missed (above). The loss beyond the 4-bit experts is not separated into its causes. Ref B4 alone scores
  90.31% / 0.0923. Bfloat16 activations, fused kernels and other ops' precision all contribute.
- The demo's own test `test_gdn_rows_device` fails at this tag.
  - Its fused kernel uses a frozen copy of an older softplus, about 1e-4 relative from exact.
  - The test wants bit equality with this tree's improved stock softplus.
  - The device reproduces the frozen numerics exactly, and the test is not edited.
- Not done yet: context above 32,704 tokens; speculative decoding (MTP); the single-chip mode (one p150, T1); the Q2_0 and IQ3_S packs; a
  comparison of GSM8K with the float32 reference's own answers.

## History: the first run, on a Galaxy (M1, 2026-11-12, tag `m1`)
M1 was first reached on four chips of a Blackhole Galaxy, used only as a fast development machine: tray 2, line `41-45-46-47`, with x1 PCIe chips.
That run used a lease tool and a namespace sandbox (`tt/tools/chip`, ADR-012 and ADR-014), which are kept at tag `m1`. It gave the same numbers
as the QuietBox 2 for layers, the replay, G6 and G7. It started in 101-108 s and took 42.4 s for a 32,000-token prompt. Its evidence files are
`docs/tt/evidence/m1-*.json`.

## Where things are
- Code:
  - `tt/engine/`: the engine. `engine_protocol.py` is the line protocol, `engine_demo.py` the upstream session, `host_profiles.py` the
    machine detection and CPUs, plus `engine_lifeline.py`.
  - `tt/serve/`: the run-config and environment helpers.
  - `tt/tools/`: the test drivers.
  - `tt/ref/`: the float32 CPU reference.
- Docs:
  - `docs/tt/`: the notes (protocol, bring-up, gates) and `evidence/`.
  - `docs/adr/`: the decisions (ADR-015 the engine process, ADR-017 single-tenant hosts).
  - `docs/progress.md`: the dated log with evidence paths.
  - `PINS.md`: the pins.
