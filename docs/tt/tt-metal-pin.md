# tt-metal pin, firmware compatibility, build recipe and demo requirements (M0 Stage C, item 9)

Static research of 2026-11-11 by a read-only agent (Compare API, UMD and tt-metal sources, `dpkg -l`); nothing was built, installed or run, and no device was touched.
Line citations are the agent's and are **re-checked in the checkout as the first step after the clone** (listed at the end). "Unverified" means exactly that.

## Decision: pin tag `v0.83.0-dev20261107` (commit `0652853d`)
- Tags, newest first: `v0.83.0-dev20261108` (`8c48b4e4`), `...1107` (`0652853d`, committed 2026-11-06 23:08Z), `...1106`, `...1105`, `v0.82.0-rc2` (`a74e6aca`), `v0.82.0-rc1`
  (`923b753b`, 2026-11-04), `v0.81.1` (2026-10-22). Main is `0de8c7f3` (2026-11-08); there is no final v0.82.0. The demo directory does not exist at `v0.81.1`.
- `v0.82.0-rc2` is a diverged stable branch with an older demo (19 files differ from main), without the fix #64184 (`aef1ff923e`) and with another UMD pin.
  `...1105` and `...1106` contain `a39c0224bb` but not `aef1ff923e`. **`...1107` is the first tag that contains both** (113 commits ahead of `aef1ff923e`).
- All 314 blobs of the demo directory are identical at `aef1ff923e`, `...1107` and main; only three commits ever touched it (`a39c0224bb`, `bafbb4a3a8`, `aef1ff923e`).
  The UMD pin (`5da9fe5a`) and `sfpi-version` (7.95.0) match main. `...1108` and main add `e75fe92bf0`, which changes `host_tensor_factory.cpp`; the demo's BF4 expert cache identity hashes that
  file (`bf4.py:109-111`), so a 69 GB cache built at `...1107` would be refused at `...1108` or main. Main is 54 commits ahead; none are needed (path-filtered queries return nothing for the demo, UMD, build scripts,
  requirements or `sfpi-version`).

## Firmware and KMD (UMD `5da9fe5a`); host: bundle 19.13.1.0 on all eight tray-2 chips, KMD 2.10.0
- Blackhole minimum bundle 18.5.0, latest tested 19.14 (`firmware_utils.cpp:37-48`; the latest-tested value is only logged). A bundle below the minimum raises `UnsupportedCMFWError` during topology discovery
  (`topology_discovery.cpp:701-722`); the default action is THROW (`topology_discovery_options.hpp:51,57`). A bundle mismatch between chips, or an ETH FW mismatch, also throws; ERISC minimum 1.4.1 (`erisc_firmware.hpp:21`).
- KMD: minimum 2.0.0 (`pci_device.cpp:419` throws below it); 2.9.0 for read-only pinning (also needs a translating IOMMU: with `iommu=pt` UMD takes the hugepage path); 2.10.0.1 only for TLB dmabuf export.
- Quiet degradation in tt-metal (`firmware_capability.cpp:27,47,62`): DRAM programmable cores need bundle >= 19.12.0.0 (ours is 19.13.1.0: fine); 2-erisc mode needs ETH FW >= 1.7.0 (else warn and fall back); PTP trace needs ETH FW >= 1.8.0.
- The demo has no firmware or KMD gate. Golden manifest v7: FW 19.17.1, KMD 2.11.0, tt-flash 4.2.0, SFPI 7.83.0, tt-metal v0.81.1 (`INSTALLING.md:31`'s floor of 19.8.1 / 2.8.0 is stale).
- **Verdict: compatible** (19.13.1.0 lies in [18.5, 19.14]; KMD 2.10.0 suffices). We are four bundles behind the tested stack; no source shows the demo running on 19.13; the ETH FW version inside bundle 19.13.1 is **unverified**.

## What the demo needs, and what is dangerous about its launcher
- **Mesh:** fixed 1x4 line, TP=4 (`ttnn/contracts.py:22-23`), FABRIC_1D; exactly four PCIe devices must be visible and the system mesh shape must equal the profile's (`qwen38_chat_session.py:1759-1768`). No 2x2, no 1x8.
  A `UBB_BLACKHOLE` cluster defaults to the 8x4 Galaxy descriptor, so we need our own `TT_MESH_GRAPH_DESC_PATH`; whether tray 2's links satisfy a 1x4 line is unverified (Stage B).
- **Device selection (hazard):** `tools/run_qwen38_chat_server.sh` exports `TT_VISIBLE_DEVICES`, `TT_MESH_GRAPH_DESC_PATH`, `TT_METAL_TRACE_ALLOC_TRACKING=1`, `TT_METAL_CACHE`, `TT_METAL_HOME` (`:169-178`) and hard-codes
  `DEVICE_ROOT=/dev/tenstorrent` (`:62,134`). Integer tokens index the BDF-sorted list of all chips (`pci_device.cpp:247-346`); its `--devices` assumes node number = index, which is wrong here, and the profile `p150-line` without
  `--devices` exports `0,1,2,3` = **the first four chips in BDF order, i.e. tray 1**. The server also checks that `TT_VISIBLE_DEVICES` equals the profile's `visible_devices` (`qwen38_chat_server.py:2336-2341`).
  **We never run the launcher.** We start `qwen38_chat_server.py` through `tt/tools/chip` with a custom hardware-profile table (`QWEN38_HARDWARE_PROFILE_TABLE`, `hardware_profiles.py:170`) that holds BDF tokens.
- **Checkpoint:** a directory with the 131 shards (360,000,192,888 B) at HF revision **`f5d08274bafd`**, pinned in the code (`checkpoint.py:24-30`); the four tokenizer files are SHA-pinned (`chat.py:35-40`). On HF `main` (`812d96e1`) `chat_template.jinja` and
  `tokenizer_config.json` differ, so the demo would refuse it: **download exactly `f5d08274...`** (the shards are identical to `812d96e1`'s). HF snapshot symlinks are accepted.
- **Caches:** `<cache-root>/caches/bf4-experts` about 69 GB, about 23 GB of other caches, and the 104 GB PLE table inside the checkpoint (README:33). **`--prepare-only` opens the mesh** (`qwen38_chat_server.py:2544`): building the BF4 cache is a device run.
  `--validate-only` and the no-device tests are device-free. Serving refuses a ttnn that does not live under the checkout, so the PyPI wheel will not do.
- **Python:** torch 2.11.0+cpu (`requirements-dev.txt:112`); that file pins transformers 5.12.1 but README:23 requires 5.16.1: upgrade after `create_venv.sh`. Also safetensors, jinja2, Pillow.
- **Device-free tests** (no markers; select by filename, from the repo root): `TT_VISIBLE_DEVICES= QWEN38_CHECKPOINT=<dir> python_env/bin/python -m pytest .../tests/*_no_device.py .../tests/*_static.py .../tests/test_config_and_checkpoint.py .../tests/test_production_*.py`.
  An empty `TT_VISIBLE_DEVICES` makes UMD enumerate no chips, so an accidental open fails. Skip `*_device.py`, `*_tp.py`, `test_ttnn_source_sfpu_rounding.py`. 1,369 tests pass without the checkpoint, 1,473 with it (PR #58690).

## Build recipe
- `./build_metal.sh --release` (`--build-ttnn-tests` optional): clang-20 with the libstdc++ toolchain (`build_metal.sh:99`) and `ld.lld-20`; the gcc-12 toolchain also exists. `cmake_minimum_required(3.25...4.2)`: our cmake 4.3.1 should work, unverified.
- All apt packages of `install_dependencies.sh:186-218` are installed per `dpkg` (missing but optional: ccache, mold, libomp-20-dev).
- **SFPI:** this revision wants 7.95.0 (host has 7.67.0). A plain build downloads it into `<repo>/runtime/sfpi` (`tt_metal/hw/CMakeLists.txt:63-137`) and JIT prefers it over `/opt` (`jit_build/build.cpp:276`). Do **not** pass `--use-system-sfpi`.
- Venv: `create_venv.sh` uses uv (installed) and `uv python install 3.10`, pip from PyPI and the PyTorch CPU index. `uv pip install -e .` only adds a `.pth` file (`setup.py:211-214`).
- Network is needed for three submodules, CPM (`.cpmcache`), the SFPI tarball, PyPI, the PyTorch index and the checkpoint. Use a full clone with tags (a shallow clone builds with a fake version).
- Throttle: ninja defaults to 66 jobs here; set `CMAKE_BUILD_PARALLEL_LEVEL=N` (`cmake --build` runs without `-j`) and use `taskset`/`nice`. Build time and disk use are unverified.

## sjettTT's out-of-tree patches against the pin
Of the 58 paths under `ttnn/cpp`, `tt_metal`, `ttnn/ttnn`, `cmake` that sjettTT changed (line-presence heuristic: "largely" = at least 80% of its added lines appear in `...1107`; not proof of equivalence): moe_compute expert_rows kernels (8 files): absent; moe_compute core (20): 5 identical,
8 largely, 5 partial, 2 absent (tilize reader/writer); selective_reduce_combine, moe_gpt, fast_reduce (11): 1 identical, 7 largely, 3 partial; ccl (7): 1 identical, 2 largely, 1 partial, 3 absent; matmul_utilities DRAM-sharded secondary readers (1): absent;
GDN nanobind and op CMake (5): 3 largely, 2 partial; `core.py` `load_tensor` on `/proc/self/fd` and the per-coordinate DRAM-bank API (3): absent; fabric router tag clear, `kernel_profiler.hpp` (2): absent; `cmake/version.cmake`: absent.
**The upstream demo needs none of them** (PR #58690: nothing outside the demo directory changed; it calls only ops that main has). What stays missing upstream: the one-call expert_rows prefill (main works in 128-token slabs), the row+x DRAM matmul placement
(author measured about 509 vs 46 GB/s), the fd-bound `load_tensor`, the fabric tag clear, the all_gather null-guard: candidates for M2/M4, not for M1.

## Hazards and blockers
- **Disk:** 323 GB free on `/` (the only usable filesystem: the other NVMes carry `ceph_bluestore`). Demo needs about 452 GB (checkpoint 360 + 69 + 23) before the build and JIT cache; see R13.
- **Untested on Galaxy:** the demo was validated only on p150 and p150b boxes. Only four of 32 chips are x8; weight loading over x1 links is unverified (reported host-to-device writes 0.30 GB/s on an x1 chip, tt-metal#64622).
- **Hugepages:** 32 x 1 GiB pages exist and all are in use (`device_N_tenstorrent` files); memlock about 70 GiB; `iommu=pt`. No sudo is needed for the build.
- The project hook blocks `python -c` code that imports ttnn outside `tt/tools/chip`; running the device-free test files is not blocked.

## Re-checked in the checkout (2026-11-11, after the clone): all of the following hold
The tag resolves to `0652853dd15c81c4f2f334618ca0bc612b82e9ac`; the UMD submodule is `5da9fe5a5f5652a204ce1c54672d6c15beb92a5c`; `sfpi-version` is 7.95.0; the Blackhole firmware minimum is 18.5.0 with 19.14 latest tested
(`firmware_utils.cpp`), and the capability thresholds are bundle 19.12.0.0 (DRAM cores), ETH FW 1.7.0 (multi erisc) and 1.8.0 (PTP trace) (`firmware_capability.cpp`); the demo pins revision
`f5d08274bafd880402bd16f5e3e6c514136ec06c` (`checkpoint.py:24-30`) and its tokenizer artifacts (`chat.py:35-40`); `TP_SIZE = 4`, mesh `(1, 4)` (`ttnn/contracts.py:22-23`); the session requires `(4, 4, 4)` devices
(`qwen38_chat_session.py:1759-1762`); the server compares `TT_VISIBLE_DEVICES` with the profile (`qwen38_chat_server.py:2336-2341`); `--prepare-only` at `:2544`; the BF4 cache identity hashes
`host_tensor_factory.cpp` (`bf4.py:109-111`); `QWEN38_HARDWARE_PROFILE_TABLE` is defined at `hardware_profiles.py:23` and read at `:170`; torch 2.11.0 at `tt_metal/python_env/requirements-dev.txt:112`; Transformers 5.16.1
at `README.md:23`; the clang-20 toolchain at `build_metal.sh:99`; the JIT prefers `runtime/sfpi` over `/opt/tenstorrent/sfpi` (`tt_metal/jit_build/build.cpp:276`). Path corrections: `checkpoint.py` and `chat.py` sit at the demo root.
**Not re-checked:** the patch inventory table, the ETH FW version inside bundle 19.13.1, build time and disk use.

Originally listed for re-check:
Tag `v0.83.0-dev20261107` resolves to `0652853d`; the demo tree and its three commits; UMD submodule `5da9fe5a`; `sfpi-version` 7.95.0; `firmware_utils.cpp:37-48`, `topology_discovery.cpp:701-722`, `firmware_capability.cpp:27,47,62`;
`checkpoint.py:24-30`, `qwen38_chat_server.py:2336-2341, 2544`, `qwen38_chat_session.py:1759-1768`, `hardware_profiles.py:170`, `run_qwen38_chat_server.sh:62,134,169-178`; `bf4.py:109-111`; `build_metal.sh:99`.

## Built and tested (2026-11-11)
- Checkout `/home/ttuser/experiments/strata-deps/tt-metal` (outside the repo; the others' v0.81.1 trees were not touched) at `v0.83.0-dev20261107` = `0652853dd15c81c4f2f334618ca0bc612b82e9ac`,
  submodules UMD `5da9fe5a`, tracy `a8a54219`, tt-cluster-descriptors `187a384d`. 5.1 GB with the build (`build_Release` 2.4 GB), Python env 3.4 GB.
- `./build_metal.sh --release` under `nice -n 10` and `taskset` on cores 16-23 plus siblings 48-55, `CMAKE_BUILD_PARALLEL_LEVEL=16`: configured with cmake 4.3.1 and Clang 20.1.8, ninja finished, `build exit: 0`
  (log kept outside the repo in `/home/ttuser/experiments/strata-data/logs/`). `libtt_metal.so`, `_ttnn.so`, `_ttnncpp.so` exist. Build host march `x86-64-v3`, warnings as errors, SFPI 7.95.0 downloaded into `runtime/sfpi`.
- `./create_venv.sh`: Python 3.10.19, torch 2.11.0+cpu, then `transformers==5.16.1` (README:23); ttnn `0.75.0rc10.dev4537+g0652853dd15` editable from the checkout.
- **`import ttnn` works with no chip visible** (`tt/tools/chip run --none`: `/dev/tenstorrent` empty inside, `TT_VISIBLE_DEVICES=''`).
- **The demo's device-free tests: 1,381 passed, 114 skipped, 0 failed in 9 min 6 s**, run through `tt/tools/chip run --none` (cores 16-19 plus siblings; `runs.jsonl`). All 114 skips need
  `QWEN38_CHECKPOINT` (the research expected 1,369 passing; actual is 12 more). The device-free test selection is the filename list above (`*_no_device.py`, `*_static.py`, `test_config_and_checkpoint.py`, `test_production_*.py`).
- Not done: any run that opens a chip; the checkpoint and BF4 cache (disk, R13).

## Decision: the engine process is Python on ttnn (item 9)
The demo is Python on ttnn with fused C++ kernels (`ttnn/fused/*/kernels` through `generic_op`), and its session API takes and returns token ids (`Qwen38ChatSession.complete`, `tools/qwen38_chat_session.py`). M1 therefore writes a Python engine
process that speaks the Strata protocol and drives that session; C++ stays in kernels (M2 host tier, M4 fusions). Revisit in M4 if per-op host overhead dominates the step time.
