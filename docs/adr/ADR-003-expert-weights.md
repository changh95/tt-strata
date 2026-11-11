# ADR-003: Expert weights

Status: Accepted (no GPU server). Item 3 is superseded by ADR-013 (2026-11-11): Strata's packs become a weight source in M1.5.
Items 1 and 2 still describe the original-checkpoint path of M1.

## Context
- The brief asks for GPTQ to bfp4_b from the ORIGINAL checkpoint, not from 1-2-bit GGUF packs.
- There is no CUDA box. The upstream demo and sjettTT both use plain round-to-nearest bfp4_b (`ttnn.from_torch(...,
  dtype=bfloat4_b)`); neither has calibration.
- fnx has GPTQ, but its pools are for the Coder variant (256 experts), its calibration set is unpublished
  (`docs/TT_P150.md:102-106`), and its reported quality (top-1 0.937, KL 0.038) sits close to our gate (0.92 / 0.06).
- Speed is compared with the values Strata publishes (`docs/DETAILS.md` "Speed (measured)"; the README lists only
  DeepSeek values). Their Qwen packs are 2-3-bit GGUF sets (Q2_0 ... IQ3_S), ours are bfp4_b, so every comparison states
  the weight precision of both sides. Our own numbers come from our own runs.

## Decision
1. **M1:** RTN bfp4_b from the original BF16 checkpoint (revision pinned in `PINS.md`). Dense weights BF8 as in the demo.
2. If RTN misses the quality gate, add GPTQ through a CPU port. We define and publish the calibration set ourselves;
   fnx pool files are never reused.
3. Never from GGUF packs.

## Consequences
- The first gate run tells us whether RTN is enough. Record top-1/KL per layer class to see where the error comes from.
- bfp4_b is 576 B per 1024-element tile; one expert (3 x 2560x640, no padding) is 2,764,800 B.
