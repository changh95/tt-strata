# ADR-005: Pins

Status: Accepted

## Decision
`PINS.md` lists the revision of everything external: Strata, tt-metal, tt-umd, fnx, sjettTT, checkpoint, reference code,
and the host stack (tt-kmd, firmware, tt-smi, kernel, boot parameters). A pin changes only with an entry in
`docs/progress.md`. Upstream Strata is not tracked on `main`; the pin moves on purpose.

## Context
- The host runs tt-kmd 2.10.0, FW 19.13.1.0 and tt-smi 4.1.2, older than the docs' tested set (KMD 2.11.0, FW 19.17.1,
  tt-smi 6.8.0, tt-metal v0.81.1). We never flash or update, so the tt-metal pin must be shown to work on this stack (R1).
- The demo exists only from tt-metal `v0.82.0-rc1`; there is no wheel for it.
- The 8x package was built from a commit that is not on GitHub and a Docker image we could not read: reference only.

## Consequences
Pin tt-metal in M0, record the build flags and the exact toolchain next to it.
