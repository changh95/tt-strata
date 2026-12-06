# Owner preferences (Strata on Blackhole)

- **Language:** talk to the owner in Korean (technical terms may stay English); all code, docs, ADRs and commit messages in English.
- **Targets (owner, 2026-12-01):** QuietBox 2 (Qwen and DeepSeek) and one p150 (Qwen) are the real targets; the Galaxy was only for development speed.
- **Goal (owner, 2026-11-11):** Strata's engine running on Blackhole (protocol, serving, correct device output). NOT model-quality work: no calibration sets, quantizers, GPTQ or accuracy tuning. Use the upstream demo's own conversion (plain rounding). Judge the engine by device output == CPU reference of the same weights (protocol, STOP/QUIT, RESUME, startup replay, bit-identical repeats); report quality against Ref A as a number. A bad quality number is reported, not optimised; changing a gate is an ADR with the owner's OK.
- **Repos and push policy:** the PRIVATE tracking repo is `changh95/tt-strata`; the PUBLIC fork is `changh95/Strata`; upstream = Niko1221/Strata. Remote names differ per clone: check `git remote -v` before any push (on the T2 clone `origin` IS the private tt-strata and there is no remote for the public fork). Commit in small steps and push them to `main` of the private repo as work lands, without asking each time; **no new tags** (owner, 2026-12-02: "just keep pushing to main"; `m0` and `m1` stay). Never `--tags` (a clone of the fork carries ~80 upstream tags). **Never push to the public fork without an explicit word** (everything there is public). Before each push check the diff for secrets and large files; never push weights, tokens, keys or raw device logs.
- **Fork rule:** additions live under `tt/`, `docs/`, `.claude/`, `CLAUDE.md`, `PINS.md`; `serve/ apps/ src/ include/ metal/ sycl/` stay byte-identical to the pin; merge upstream deliberately at milestone boundaries.
- Commit author = the identity of the existing commits (`git log -1`), with the Co-Authored-By trailer.
- **P1 decisions (owner, 2026-12-03 evening):** (1) serve with MTP on (the resident MTP decode once its own records and G7 pass); if DFlash2
  proves better on this hardware, use DFlash2 instead. (2) Run the structural prefill redesign in parallel with the decode work (plan mode
  first). (3) Thermal start: correctness runs start below 53 C, speed runs below 50 C (`COOL_BELOW` in the probe runner; every run still logs
  temperature/AICLK and aborts at 85 C).
- **Other QB2 engines (owner, 2026-12-03):** keep our model and weights (Strata's packs) and our stack. From apbernalTT/qwen3.8-flash-next-qb2-regen
  ("tt-lab", bare-metal firmware, Apache-2.0) take the LESSONS only: the principles behind its speed, NOT its implementation (no porting
  of its code, firmware, layouts or mechanisms). We design our own solutions in our stack, decided by our own measurements; no A/B or
  adoption of its engine or weights. The principles must carry over to the DeepSeek V4.1-Flash Strata implementation later
  (`docs/tt/qb2-regen-lessons.md`).
- **Prefill redesign answers (owner, 2026-12-04):** a tolerance-level change of the prompt state is fine as long as the evals pass (Ref A',
  G7, records remade); the RP1 slab-MoE drop-in may go into serving early at the lead's judgment; the decode expert layout is reviewed later.
- **Owner decisions, 2026-12-05:** the ring fabric serves (approved, done). The column-split expert layout ("MoE balance": chip c holds
  intermediate tiles [5c, 5c+5) of every expert, one copy for decode and prefill) is approved: plan first (`docs/tt/moe-balance-plan.md`),
  then the change. Demo deviations we find (e.g. the demo's prefill and decode PLE scale all four branches by branch 0's gamma,
  `docs/tt/prefill-ple-onepass.md`) are recorded internally only: do NOT report them upstream or anywhere outside the private repo.
- **Form of the engine (owner, 2026-12-04):** our engine is Python code, not one binary (unlike the bare-metal engine). Host code is Python
  driving ttnn / `ttnn.generic_op`; device kernels are C++ sources that tt-metal compiles at run time; no host binary or firmware of our own.
  A binary at run time only if ever needed. Follow Strata's engine rules as closely as possible: the server starts `[exe, "--serve", *args]`
  from the run-config, the stdin/stdout line protocol, one process, start-up records (ADR-002, ADR-015).
- **Ring fabric (owner, 2026-12-04):** measuring the T2 chips as a ring (FABRIC_1D_RING, the idle 3-0 links) against today's line is
  approved; whether serving switches to a ring is decided later from the numbers (the owner expects the ring to be faster).
- **Owner decisions, 2026-12-06:**
  - P1 Qwen speed work on our tt-metal stack stops ("여기서 멈추고 DeepSeek v4.1-Flash 로 넘어가자"), after G1 (MoE column split)
    missed and output 170 needed weeks of modelled levers; the running records round finished and its full config serves.
  - Results are published in our own GitHub repo (this private repo), nothing upstream.
  - Next: an engine on the tt-lab base (apbernalTT is the owner's teammate; permission given; no separate license attribution
    needed) with Strata's system techniques (expert offloading, multi-tier KV and the like), Qwen3.8-Flash-Next first ("Qwen이
    빠를테니 그거부터"), then DeepSeek V4.1-Flash. tt-lab is run on T2 to evaluate it first (PCIe peer-to-peer allowed). This
    supersedes the 2026-12-03 "lessons only, never run" rule and, for the new engine, the 2026-12-04 "engine is Python" form.
  - Models are Strata-provided packs (including the expert-pruned Coders), not the original checkpoint.
  - Batch > 1 is in scope and CPU expert compute is allowed (CLAUDE.md "Goal" amended).
  - If tt-lab + Strata techniques work, Qwen moves to it too, and the result may go to a new GitHub or HF repo (the owner decides
    visibility and scope later; curated, without internal notes).
- **Owner decisions, 2026-12-07** (after the tt-lab evaluation, `docs/tt/ttlab-eval.md`; plan Q-L approved):
  - tt-lab is adopted as the base, with a gate: the converted Strata Q2_0 pack on tt-lab must pass G7, Ref A' and the speed bars
    (gate A3), or we stop and report ("관문 두고 채택").
  - Its code lives in this tree (`tt/lab/`) while we develop; a separate repo comes at publish time ("tt-strata 안에").
  - After the base, the expert tier comes before multi-user work ("expert 계층화 먼저"): it is the DeepSeek and T1 foundation, checked
    on Qwen against the all-resident result.
