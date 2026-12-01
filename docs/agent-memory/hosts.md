# Hosts

- **Galaxy (2026-11-10 … 11-12, no longer used):** one 8-chip tray of a shared machine. Its lease tool, sandbox and tray config were removed on 2026-12-01 (ADR-017; they live at tag `m1`).
- **T2 QuietBox 2 (current host):** 4 Blackhole chips on 2 p300c cards, one ring; each chip on PCIe Gen4 x4; translating IOMMU; 8 cores / 16 threads; 249 GB RAM; Ubuntu 24.04 blocks unprivileged user namespaces. Single-tenant (ADR-017): no lease, one device process at a time (UMD's CHIP_IN_USE lock makes a second one wait). Facts with sources: `PINS.md` "Host stack, T2".
  - **Reset policy (owner, 2026-12-01):** after a hang the agent may run `tt-smi -r` on this host's chips, then writes `docs/incidents/<date>.md`. tt-flash, Galaxy resets, power control, driver unload, reboot stay forbidden.
  - **CPU (owner, 2026-12-01):** the host is dedicated; core 0 (+ its SMT sibling) for the OS and Strata's server, the rest for our jobs (`taskset -c 1-7,9-15`; the engine's default).
  - Another tt-metal tree on this host belongs to other work: never use or change it; ours is `strata-deps/tt-metal` next to the repo (`tt/tools/paths.py`).
- **T1 desktop (RTX 5090 + one p150a, PCIe Gen5 x16):** not yet brought up; check RAM, pin limits, IOMMU mode and the reset policy with the owner first.
- **x1 links are not a performance target** (owner, 2026-11-11): users have x8 / x16.
- Storage per host: checkpoint 360 GB + BF4 expert cache ~65-69 GB + other caches ~23 GB (+ packs 66 GB for Q2_0).
