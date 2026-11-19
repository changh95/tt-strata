# Hosts

- **Galaxy (2026-11-10 … 11-12, no longer used):** confined to one 8-chip tray of a shared machine whose Ethernet links reached other trays (opening a mesh resets those links — neighbours had to be told). `tt/config/chips.yaml`, `tt/engine/engine_profiles.py`, `tt/tools/chip` and the hooks in `.claude/hooks/` still encode that tray: rewrite them per host before any device is opened (keep the lease tool and guards; change only the allowed chips and lines).
- **T1 desktop (RTX 5090 + one p150a, PCIe Gen5 x16)** and **T2 QuietBox2 (confirm chip count and Ethernet topology at bring-up)** — see docs/phases.md.
- **x1 links are not a performance target** (owner, 2026-11-11): users have x8 / x16; x1 only for build and hang checks. The p150a's x16 is the reference for speed.
- Never use `tt-smi` resets or `tt-flash` from this repo (CLAUDE.md). Reset policy on new hosts: confirm with the owner once per host and record it here (no machine identifiers).
- Storage per host: checkpoint 360 GB + BF4 expert cache ~65-69 GB + other caches ~23 GB (+ packs 66 GB for Q2_0).
