# Recon facts (2026-11-10/11; full evidence in docs/recon/)

- Strata's server launches an engine as `[exe, "--serve", *args]` from a run-config JSON (`--engine strata --config cfg.json`), so the server needs no source change. Protocol: plain text lines (INFO / READY / GEN / PP / T / DONE / ERR / STOP / QUIT / SAVE / RESTORE / RESUME). Upstream pin in PINS.md.
- Upstream tt-metal has `models/demos/blackhole/qwen38_flash_next/` from v0.82.0-rc1 on; this project pins tt-metal `v0.83.0-dev20261107` (`docs/tt/tt-metal-pin.md` has the build recipe). The demo: RTN bfp4, bf16 KV, TP 4 (or 4/8).
- Host pinning: on an IOMMU identity domain the kernel driver rejects read-only page pins; use plain pins on anonymous memory. Re-check the IOMMU mode and pin limits on each new host before the tiered path.
- Speed baseline the owner compares against: the values Strata publishes (`docs/DETAILS.md` "Speed (measured)" for Qwen3.8-Flash-Next: prompt / output tok/s at 1K-262K, RTX 5070 12 GB PCIe 5.0 x16, 2-3-bit packs, MTP on).
- Verified software stack per tt-sw-manifest v7.0.0: KMD 2.11.0, FW 19.17.1, tt-metal v0.81.1 (M1 ran on older KMD / FW and worked).
