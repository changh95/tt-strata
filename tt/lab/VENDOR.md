# tt/lab: the tt-lab engine, vendored

- **What:** tt-lab, a bare-metal C++20 engine with its own Blackhole firmware for Qwen3.8-Flash-Next on a QuietBox 2.
- **From:** `huggingface.co/apbernalTT/qwen3.8-flash-next-qb2-regen` at commit `719936ff` (`git archive`), evaluated in
  `docs/tt/ttlab-eval.md`. Adopted as the base of milestone Q-L (owner, 2026-12-07; CLAUDE.md "Goal").
- **Left out:** the prebuilt binary `bin/tt-lab` and its bundled loader and libraries `runtime/*` (Git LFS objects in the source repo,
  not source), and the `.gitattributes` that tracked them. `SHA256SUMS`, `install.sh`, `run.sh` and `README.md` still name them; they
  are kept unchanged as the record of the source. We build from source.
- **Build** (in `extra_code/qwen38_flash_next_regen/`, outputs in its `_out/`, which git ignores):
  `python3 make.py --env SFPI_PATH=<strata-deps>/tt-lab-eval/sfpi-7.76.0 -j 14 <target>` (`:build`, `:test`), with SFPI 7.76.0 from
  tenstorrent/sfpi's release. make.py runs its rules in a hermetic environment: an exported `SFPI_PATH` is not seen, and the rules
  then look for `~/sfpi-7.76.0` (rules.py:12, make.py:459-470). The release archive's checksum was checked.
- **Our changes** are ordinary commits on top of the import commit; `git log -- tt/lab` lists them. Device rules for running it:
  CLAUDE.md "Device safety" (tt-lab entry).
