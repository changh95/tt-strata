# PINS

Every external thing the engine depends on, with the exact revision. **Seen** = looked at read-only. **Pinned** =
decided (ADR-005). Change a pin only with an entry in `docs/progress.md`.

## Source pins
| What | Revision | Status | Notes |
| --- | --- | --- | --- |
| Strata (fork base) | `Niko1221/Strata` main `dbb2d168cffa8cf793d9325358809d5263c7c6b0` (2026-11-10, v0.2.13, engine 0.1.59) | Pinned (ADR-011) | the fork `changh95/Strata` was identical at clone time; do not track upstream main, move the pin on purpose |
| tt-metal | tag `v0.83.0-dev20261107` (`0652853d`), the first tag with the demo and both its commits (`a39c0224bb`, `aef1ff923e`); UMD submodule `5da9fe5a`; `sfpi-version` 7.95.0 | **Pinned; run on the device 2026-11-12** (demo validate, device tests, acceptance, our engine and Strata's server; `docs/tt/evidence/`). Built at `strata-deps/tt-metal` with its own `python_env` and `runtime/sfpi` 7.95.0 (`/opt/tenstorrent/sfpi` is 7.67.0 and is not used) | main is `0de8c7f3`; the demo's BF4 cache identity hashes `host_tensor_factory.cpp`, so the pin must not move once a cache exists (the cache of 2026-11-12, 49 layers, is under key `8e711cb2...`, built for the line 41-45-46-47); `v0.81.1` has no demo, so no wheel. The demo's `test_gdn_rows_device` fails at this tag (a frozen older softplus against the improved stock op; `docs/progress.md` 2026-11-12) |
| tt-metal, P1 build | the pin `0652853d` + `tt/patches/p1-packed-routing` (upstream `f0404f1e30d` #59945 and `834e1a17acb` packed routing) + `tt/patches/p1-prefill-levers` + `tt/patches/p1-slab-moe` (Python) + `tt/patches/p1-fabric-ring` (C++, `mesh_graph.cpp`: FABRIC_1D_RING keeps the descriptor's RING axis; `libtt_metal.so` rebuilt 2026-12-04, `7a6a2ed9711`) + `tt/patches/p1-slab-qsa` (`46f82951c8a`), `p1-slab-ple` (`f57594c105e`) and `p1-slab-gr` (Python; HEAD `d59f047c016` from 2026-12-05) + `p1-slab-moe` 0002 (`9a1fdc2abf8`, opt-in: the column layout's chunk forms) and `p1-slab-ple` 0002 (`d98dbd5621d`: the PLE chunk forms; Python; HEAD `d98dbd5621d` from 2026-12-05), branch `p1-prefill-packed-routing` in the worktree `strata-deps/tt-metal-p1`, its own build (`./build_metal.sh --release`, clang-20), `python_env` a link to the pinned tree's, `runtime/sfpi` copied | **Serving default from 2026-12-02** (run-configs set `STRATA_TT_METAL` to it when it is built; `--tt-metal pinned` for the pinned tree). Same demo, same BF4 caches (the hashed converter sources are untouched); G5 13/13 pack records identical, G8 pass; 32K prefill 2,017 tok/s (pinned 1,391). **Serving opens it as a ring from 2026-12-05** (`--fabric ring`: FABRIC_1D_RING with `tt/serve/ring-1x4-2links.textproto`, needs `p1-fabric-ring` built; `run-configs/t2-qwen-pack-resident-mtp-slabmoe-slabqsa-ring.json`, its own records required; `--fabric line` gives the earlier FABRIC_1D config). **The PLE one pass and the fused gated residual serve from 2026-12-05** (`--prefill-ple slab --prefill-gr slab`, the hooks above: `run-configs/t2-qwen-pack-resident-mtp-slabmoe-slabqsa-slabple-slabgr-ring.json`, its own records required). **Records round 2 (2026-12-05): the PLE on every form and the GR partials all-reduced serve** (`--prefill-ple every --gr-partials allreduce`: `run-configs/t2-qwen-pack-resident-mtp-slabmoe-slabqsa-everyple-slabgr-grar-ring.json`, which requires `ref/pack-q2_0-resident-mtp-slabmoe-slabqsa-everyple-slabgr-grar-ring-greedy-records.jsonl`; the `-slabple-slabgr-ring` config and records are superseded, kept on disk) | `docs/tt/evidence/p1-prefill-profile-2026-12-02.json`, `p1-speed-defaults-2026-12-02.json`, `p1-fabric-ring-2026-12-04.json` (after the ring patch: FABRIC_1D serving records 13/13 identical), `p1-fabric-ring-serving-2026-12-05.json` (the ring in serving), `p1-prefill-ple-gr-serving-2026-12-05.json` (PLE + GR in serving), `p1-prefill-round2-2026-12-05.json` (records round 2) |
| tt-umd | `519b8eb` (0.9.17) seen in the docs recon | Seen | tt-smi on this host bundles `tt_umd 0.9.3` |
| fnx | `LottoLottoLotto/Strata` branch `tt-p150` `b6326de8803f8e9c276f13dbeb88f0901f88634f` (2026-10-25) | Reference only | engine 0.1.40.4; 4,821 commits behind upstream; hard-codes `/dev/tenstorrent/0` |
| sjettTT | `sjettTT/tt-qwen-3.8-flash-next` main `79472f411fa74a26817cb7c22e9f8c782a6a4e1a`; base tt-metal `28238f903b3c35d2f6c91c99d3d249b3db843076` | Reference only | not a GitHub fork; 71 files changed outside the model dir |
| 8x P150 package | HF `changh95/qwen3.8-flash-next-p150x8` `6cd45f84d0d0e276375635f6a0f499edcceae16d` (built from fork commit `b8733f1f34fd1272610bbd55f6c750ec9bae7f38`, not on GitHub) | Reference only | weights `Qwen/Qwen3.8-Flash-Next@f5d08274bafd` |
| Checkpoint (M1) | HF `Qwen/Qwen3.8-Flash-Next` **`f5d08274bafd880402bd16f5e3e6c514136ec06c`**: the demo pins this revision in its code (`checkpoint.py:24-30`) and SHA-pins four tokenizer files (`chat.py:35-40`) | Pinned for M1 | all 131 shards are identical at `f5d08274`, `de4b8e4d` and `812d96e1` (LFS oids compared); `chat_template.jinja` and `tokenizer_config.json` differ at `main` (`812d96e1`), which the demo refuses. `budget.md` was computed at `812d96e1` (same shards) |
| Qwen pack (M1.5) | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` @ `ed59f92` (Strata's pin, `setup.py:97-105`); Q2_0 first, IQ3_S second | Proposed (ADR-013) | shard 1: 37.6 GB (Q2_0), 54.8 GB (IQ3_S); shard 2 (n-gram, IQ4_NL) 28.8 GB, shared by all tiers |
| Strata's quality yardstick | `unsloth/Qwen3.8-Flash-Next-GGUF` @ `38bb39ee` (Q8_0) | Reference only | republished as Dynamic v3.1 on 2026-11-04 |
| DeepSeek (later) | original `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `08c8657f` (Strata pins `1bae0e10`); packs `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` @ `cb02422c`, Coder `...-Coder-GGUF` @ `0b1d5da5` | Later phase (ADR-013) | 510 GB original (dense FP8, experts MXFP4); packs 72-155 GB |
| Reference model code (Ref A) | `transformers >= 5.16.0`, `modeling_qwen4_exp.py` | Proposed | config.json says 5.8.0.dev0, which is misleading; MTP is in SGLang only |
| Galaxy guide | Galaxy Blackhole Server User Guide v1.8 (2026-08-11) | Seen | its software versions look copied from the Wormhole guide: do not trust them |

## Host stack, T2 (QuietBox 2, this host; read-only check 2026-12-01, sysfs and /proc only, no chip opened)
| What | Value | Where read |
| --- | --- | --- |
| Chips | 4 Blackhole, `tt_card_type` p300c (2 cards x 2 chips), nodes `/dev/tenstorrent/0..3`; demo profile `tt-quietbox-2` (untested upstream) | `/sys/class/tenstorrent/tenstorrent!{0..3}/` |
| PCIe | each chip Gen4 x4 now (device maximum x8; the CPU root port above each chip is x4) | `current_link_speed/width`, `max_link_width` of the chips and their root ports |
| tt-kmd | 2.11.0 | `/sys/module/tenstorrent/version` |
| Firmware bundle | 19.15.0.0 on all 4 chips (UMD `5da9fe5a` lists 19.14 as latest tested; a newer bundle is only logged) | `tt_fw_bundle_ver` |
| Clocks | aiclk 800, axiclk 960 | sysfs |
| IOMMU | default domain `DMA-FQ` (translating), one group per chip | `/sys/kernel/iommu_groups/*/type` |
| Host | AMD Ryzen 7 9700X, 8 cores / 16 threads (SMT sibling = CPU + 8), 249 GB RAM, `ulimit -l` 32,678,608 KiB, THP `madvise`, `HugePages_Total` 0, one 3.6 TB NVMe (2.8 TB free) | `/proc`, `lscpu`, `df` |
| OS | Ubuntu 24.04.5, Linux 6.17.0-14-generic, `kernel.apparmor_restrict_unprivileged_userns=1` (no unprivileged namespace sandbox, ADR-017) | `sysctl`, `/etc/os-release` |
| Other | an AMD integrated GPU (Strata detects `hip` and would start engines at nice +5: run-configs set `STRATA_ENGINE_NICE=0`); tt-smi 6.7.0 in `~/.tenstorrent-venv`; another tt-metal tree (`~/tt-metal`, v0.68) belongs to other work and is not used | `serve/server.py:4186-4201` |

## Host stack (Galaxy, read-only check 2026-11-10; no longer used)
| What | Value | Where read |
| --- | --- | --- |
| tt-kmd | 2.10.0 (`tenstorrent-dkms 2.10.0`); module params `dma_address_bits=0`, `max_devices=32`, `auto_reset_timeout=10`, `reset_limit=10`, `power_policy=Y` | `/sys/module/tenstorrent/`, `dpkg -l` |
| Firmware bundle | 19.13.1.0 on all 8 tray-2 chips (`tt_m3app_fw_ver` reads 0.0.0.0) | `/sys/class/tenstorrent/tenstorrent!{8..15}/tt_fw_bundle_ver` |
| tt-smi | 4.1.2 (`tt_umd 0.9.3`, `pyluwen 0.8.5`), tt-tools 1.4.1; not run so far | `/opt/tenstorrent/tt-tools/tt-smi/.venv` |
| Kernel / boot | Linux 6.8.0-107-generic, `iommu=pt`, 111 IOMMU groups | `/proc/cmdline` |
| IOMMU | AMD EPYC 9354P, AMD-Vi, default domain Passthrough; tray-2 chips are in single-device groups 101-108, `type=identity` | `/sys/kernel/iommu_groups/{101..108}/type`, boot log |
| Host | 64 logical CPUs, 566 GiB RAM, `ulimit -l` 74,202,936 KiB, THP `madvise`, `HugePages_Total` 0 | `/proc`, `/sys` |
| Card type | `galaxy-blackhole`, aiclk 800, axiclk 960 | sysfs, tray 2 only |
| Docs' tested set | `tt-sw-manifest v7.0.0` (2026-11-06): KMD 2.11.0, FW 19.17.1, tt-smi 6.8.0, tt-flash 4.2.0, tt-metal v0.81.1 | docs recon |

The host is older than the docs' tested set (risk R1 in `docs/phases.md`). We never flash or update it. **Result of the first device runs (2026-11-12): firmware 19.13.1.0 and KMD 2.10.0 open the 1x4 line, run the demo's device tests (one test fails for a reason that is not the host) and serve the model correctly; R1 did not bite.**
