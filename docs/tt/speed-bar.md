# Speed bar: Strata on one RTX 5090 (P1)

P1 goal: beat Strata running Qwen3.8-Flash-Next on one RTX 5090 with the same weight pack, at 1K, 4K and 32K prompt tokens,
for prompt tok/s and output (decode) tok/s. Packs: Q2_0 first, then IQ3_S (ISTA-DASLab GSQ-RCO GGUF). Stop rule (owner, 2026-12-02): once our
numbers come close to these, P1 stops and DeepSeek V4.1-Flash starts. The 1.5x columns below are the earlier, stricter target, kept for reference.

Read on 2026-12-02 from files in this repo. We measured nothing here except the "Ours" rows. Numbers are quoted as written.
`R/` is `bench/results/`. A bare `README:n` means the README of the run in that row. Cells read "prompt / output".
The laptop RTX 5090 is a different, slower GPU (24,463 MiB, 175 W limit, `L1 README:16-18`). It is kept apart and never sets the bar.

## Desktop RTX 5090 runs

Every desktop run reports a 32 GB card (32,607 MiB or "32 GB"). `L1 README:6` calls D1 "the 2026-09-30 desktop RTX 5090 report";
D3 is "a Linux desktop" (`README:4`); D9 is "one desktop GPU" (`README:5`). Power limits: D1 575 W (`README:14`), D2 600 W (`README:23`),
D3 600 W (`README:22`), D5 450 W cap (`hw.txt:4`), D6 and D7 402.50 W (`README:21`, `README:22`), D9 480 W (`README:22`).

| ID | Folder (`R/...`) | Date | CPU | PCIe | OS | Engine | Cites |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D1 | `2026-09-30-community-rtx-5090` | 2026-09-30 | Core Ultra 9 285K | Gen 5, x16 | Ubuntu 24.04.4 | 0.1.29 | README:3,15,17,21,22 |
| D2 | `2026-10-01-community-rtx-5090-5950x` | 2026-10-01 to 10-04 | Ryzen 9 5950X (AVX2 only) | Gen 4 x16 | Windows 11 | 0.1.31 to 0.1.39 | README:3,23,26,28,29 |
| D3 | `2026-10-02-community-rtx5090-1m-agent` | 2026-10-02 | Ryzen 9 7950X | Gen 5, x16 | Ubuntu 26.04.1 | 0.1.31 | README:3,23-27 |
| D4 | `2026-10-02-community-rtx-5090-iq3s` | 2026-10-02 | Ryzen 9 9950X3D | not stated | Windows 11 Home (WDDM) | 0.1.33 | README:3,10,12,13 |
| D5 | `2026-10-03-dev-5090` | 3 Oct 2026 | Ryzen 9 9950X3D | not stated | Ubuntu, native | 0.1.34, 0.1.38 | hw.txt:1,6,8; README:4-5 |
| D6 | `2026-10-04-community-rtx-5090-9700x` | 2026-10-04 | Ryzen 7 9700X | Gen4 x16 | Windows 11 26H2 | 0.1.39 | README:3,24,25,30,31 |
| D7 | `2026-10-05-community-rtx-5090-9700x-iq3s` | 2026-10-05 | Ryzen 7 9700X | Gen4 x16 | Windows 11 26H2 | 0.1.39 | README:3,24,28,34,35 |
| D8 | `2026-10-07-community-rtx5090-pro4000-helper` | 2026-10-07 | Ryzen 7 9800X3D | not stated (probe 57.8 GB/s) | Windows 11 Pro | 0.1.40.3 | README:3,7-9 |
| D9 | `2026-10-09-community-rtx5090-9800x3d-swift-1m` | 2026-10-09 | Ryzen 7 9800X3D | Gen 5 x16 | CachyOS Linux | 0.1.41 | README:3,21,24,32,34 |
| D10 | `2026-10-11-rtx-5090-callback-affinity` | not stated (folder: 2026-10-11) | Ryzen 9 9950X | not stated | Fedora Silverblue + Ubuntu 26.04 distrobox | 0.1.43 | README:5,7,8 |

| ID | Pack (experts) | MTP / speculative | Context, KV | Prompt | Greedy | Generated | Runs | Cites |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D1 | ISTA IQ2_XS; MTP draft experts Q2_0 | `--spec 4 --spec-min-p 0.5`, suffix drafting on | 131,072; INT8, 32,768 resident | synthetic code explanation | yes, reasoning off | 256 every request | 3 | README:8-9,34-37,50,54,59,63,103,121 |
| D2 | ISTA IQ3_S (also UD-Q4_K_XL, Swift IQ3_XXS) | IQ3_S `--spec 4 --spec-min-p 0.70`; setup defaults 0.5 | IQ3_S 65,536 (defaults 32,768); int8 | Strata C++ source + review/summary request | temp 0, seed 42 | 256, 256, 256 | 3 | README:52-53,61-63,71-72,77-80,175-183 |
| D3 | ISTA IQ3_S | `--spec 4 --spec-min-p 0.5`, suffix on | 1,048,576 (YaRN x4); INT8, 32,768 resident | synthetic English prose | no: thinking, temp 1.0, top_p 0.95 | cap 256 | 3 | README:17,35,54-59,86-93 |
| D4 | ISTA IQ3_S | `--spec 4`, `--spec-min-p 0.70` | 262,144; int8, 65,536 resident | repo text | yes, thinking off | cap 256 (some 238, 252) | 3 | README:17,22-24,32-34,130; runs-prefill32k.json:40,113 |
| D5 | ISTA IQ3_S | `--spec 4 --spec-min-p 0.70`; engine reports spec 6, mtp_max 4, lookup 3 | 131,072; int8, 32,768 resident; `--pcie-frac 0.00` | tasks over Strata's source tree | temp 0, reasoning none | cap 256; replies stopped after 40-256 | 3 | README:14,16; IQ3_S-1x5090-0138/data/speed-4k-1.json:37-39; .../speed-1k-1.json:11 |
| D6 | ISTA IQ3_XXS | `--spec 4 --spec-min-p 0.5` + prompt lookup (spec=6, mtp_max=4, lookup=3); `STRATA_PF_FUSED=1` | 262,144; int8, 32,768 resident | synthetic Python + explain request | temp 0, reasoning none | 256 every run | 3 | README:41,46,49-53,76-77,83-85 |
| D7 | ISTA IQ3_S | as D6, `STRATA_PF_FUSED=1` | 262,144; int8, 32,768 resident | synthetic Python + explain request | temp 0, reasoning none | 256 every run | 3 | README:41-42,47,52-56,79-81,90-92 |
| D8 | Unsloth UD-Q4_K_XL; **two GPUs** (helper cache on an RTX PRO 4000) | `--spec 4 --spec-min-p 0.5` | 262,144; int8, 32,768 resident | Strata source+docs, refactoring request | temp 0 | 256 incl. reasoning | 3 | README:3,7,14-15,21 |
| D9 | Swift 1.5 IQ3_XXS (ukisai) | MTP4, min-p 0.5, suffix/lookup on | 1,048,576 (YaRN x4); INT8, 32,768 resident | synthetic Python | greedy arm (also a sampled arm) | 512 | 2 per cell | README:40-41,54-57,63,85,91,96 |
| D10 | ISTA IQ3_S | not stated | 409,600; int8, 32,768 resident | sensor records (4K), code (100K) | temp 0 | cap 512 | 12 / 4 requests per setting | README:9-10,55-58,62-63 |

Numbers, median [range] as written; actual prompt tokens in brackets when they differ from the nominal length.

| ID, config | 1K | 4K | 32K | Other lengths | Cites |
| --- | --- | --- | --- | --- | --- |
| D1 IQ2_XS | not measured | 4,269.8 [3,510.2–4,273.3] / 179.4 [161.3–184.8] | 5,543.2 [5,527.1–5,549.6] / 175.7 [166.1–181.8] | 128,000: 5,778.7 [5,767.0–5,791.9] / 165.0 [154.8–169.3] | README:126-128 |
| D2 IQ3_S 0.1.39 `auto` | – | – | (28,883) 5,533 [5,517-5,537] / 156.5 [154.8-158.4] | 2,680: 2,373 [2,366-2,374] / 148.8 [147.5-174.5]; 14,685: 5,573 [5,567-5,583] / 175.2 [158.3-188.1] | README:175-177 |
| D2 IQ3_S 0.1.39 `auto:32768` | – | – | (28,886) 6,941 [6,929-6,950] / 159.8 [159.6-163.0] | 2,683: 2,372 [2,369-2,374] / 178.5 [165.3-182.9]; 14,688: 6,362 [6,332-6,380] / 169.2 [167.0-175.9] | README:178-180 |
| D2 IQ3_S 0.1.39 setup defaults | – | – | (28,883) 5,565 [5,541-5,565] / 170.2 [160.9-172.2] | 2,680: 2,407 [2,402-2,407] / 158.2 [147.4-165.0]; 14,685: 5,605 [5,528-5,605] / 177.9 [177.6-181.2] | README:181-183 |
| D3 IQ3_S, thinking | – | (4,013) ~2,485 / ~105 | (31,376) ~3,284 / ~102 | 125,204: ~3,398 / ~100; 500,558: ~3,019 / ~94; greedy instruct decode 71–87 | README:104-109 |
| D4 IQ3_S `auto` | 961 (876–973) / 136.2 (127.0–150.6) | 2,473 (2,319–2,480) / 141.8 (139.1–145.6) | 4,168 (4,051–4,286) / 142.2 (137.5–146.7) | 131,072: 4,450 (4,360–4,593) / 127.2 (117.9–129.0) | README:43-46 |
| D4 IQ3_S `auto:32768` | 999 / 144.4 | 2,439 / 148.6 | 5,045 / 142.2 | 131,072: 6,004 / 125.4 | README:83-86 |
| D5 IQ3_S 0.1.34 | (1081) 1699.1 / 176.5 | (4170) 4308.4 / 178.3 | (33069) 5300.7 / 160.9 | 128k (129989): 5606.5 / 143.6 | IQ3_S-1x5090/matrix.md:5-8 |
| D5 IQ3_S 0.1.38 | (1079) 1753.0 / 168.0 | (4171) 4845.8 / 192.7 | (33132) 6036.1 / 191.7 | 128k (130257): 5861.9 / 152.3 | IQ3_S-1x5090-0138/matrix.md:5-8 |
| D5 IQ3_S 0.1.38 + `STRATA_PF_FUSED=1` | (1080) 1723.4 / 190.9 | (4162) 5361.3 / 189.2 | (33130) 6324.0 / 181.3 | 128k (130268): 6092.4 / 164.9 | IQ3_S-1x5090-0138-fused/matrix.md:5-8 |
| D6 IQ3_XXS | – | 3775 (2617–3825) / 171.7 (130.2–173.9) | 6367 (6221–6382) / 181.2 (157.3–183.0) | 128000: 6080 (6037–6241) / 178.3 (174.3–193.3); 261,880: 5861 and 5739 / 127.6 and 156.0 (2 runs) | README:98-100,141-142 |
| D7 IQ3_S | – | 3072 (3056–3080) / 164.3 (116.6–178.5) | 5963 (5925–5973) / 161.3 (156.0–179.0) | 128000: 5803 (5794–5914) / 168.4 (153.2–178.9); 261880: 5535 (5522–5600) / 170.5 (166.6–173.2) | README:117-120 |
| D8 UD-Q4_K_XL, 2 GPUs | – | (5083) 1513.7 (1493.3-1523.6) / 103.3 (95.0-110.1) | (33008) 2048.0 (2043.5-2048.6) / 92.2 (87.3-98.6) | 128k (115048): 2200.6 (2132.8-2220.6) / 93.9 (90.4-95.7) | README:30-32 |
| D9 Swift IQ3_XXS, greedy `auto` | – | – | 6,686.9 [6,609.6-6,764.1] / 198.9 [196.2-201.6] | 131,072: 6,426.2 [6,318.1-6,534.3] / 190.6 [189.3-191.9]; `auto:32768` at 32,768: 7,054.6 / 183.3 | README:145-146,149 |
| D10 IQ3_S | – | "TPS" only: 142.82 normal, 207.75 early warm-up (means) | – | 100K: 232.96 / 252.19 TPS; 512-token 4K code output 180.35 vs 236.08 TPS | README:60-63,67-69 |

Notes. D2's 0.1.34 and 0.1.38 IQ3_S rows are at `README:163-174`; its UD-Q4_K_XL and Swift rows (`README:95-157,189-208`) are not our
packs. D3: client TTFT was hit by a co-tenant session; the author says the engine throughput columns are not (`README:136-143`).
D4: "the GPU also served the live agent session during the runs" (`README:5-6`). D10 does not say whether "TPS" is output speed.

## Laptop RTX 5090 runs (never the bar)

| ID | Folder (`R/...`) | Date | CPU | PCIe | OS | Engine | Pack | MTP | Context, KV | Workload | Cites |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | `2026-10-06-community-rtx-5090-laptop` | 2026-10-06 | Ryzen 9 9955HX3D | Gen 4, x8 under load | Windows 11 Home | 0.1.40 (Strata 0.1.40.1) | ISTA Q2_0 | `--spec 4 --spec-min-p 0.7`, suffix on | 131,072; INT8, 32,768 resident | D1's code prompts, greedy, reasoning off, 256 every request, 3 runs | README:3-7,16-25,33-34,38,42,47,69,79-80 |
| L2 | `2026-10-07-community-rtx-5090-laptop-ud-iq4xs` | 2026-10-06/07 | Core Ultra 9 275HX | Gen 5, x16 | Ubuntu 24.04.5 | 0.1.40 | Unsloth UD-IQ4_XS | `--spec 4`, min-p 0.5, then 0.70 | 262,144; INT8, 32,768 resident | Chinese prose, English code; reasoning high; temp 1.0 and greedy; `max_tokens` 512 | README:3-4,16-19,29,34-35,48-53 |
| L3 | `2026-10-08-community-rtx-5090-laptop-engine-0.1.40.3` | 2026-10-07/08 | Ryzen 9 9955HX3D | Gen 4 x8 | Windows 11 Home | 0.1.40.3 | ISTA Q2_0 | as L1 | as L1 | as L1 | README:3,17-21,29-32,38-40,54 |

| ID | 4K | 32K | 128,000 | Cites |
| --- | --- | --- | --- | --- |
| L1 Q2_0 0.1.40 | 1,952.5 [1,746.8–1,955.5] / 136.9 [125.0–137.4] | 2,877.8 [2,867.3–2,900.1] / 137.7 [134.2–140.0] | 2,764.1 [2,755.1–2,797.3] / 134.6 [122.1–141.9] | README:84-86 |
| L3 Q2_0 0.1.40.3 | 1,949.7 [1,805.6–1,958.6] / 138.1 [125.5–148.5] | 2,893.3 [2,888.9–2,906.8] / 144.4 [140.1–145.3] | 2,780.1 [2,752.8–2,801.1] / 131.0 [123.2–140.4] | README:58-60 |
| L3 Q2_0 0.1.40.2 | 1,960.0 / 139.3 | 2,890.0 / 141.6 | 2,764.1 / 137.2 | README:71-73 (written there as output / prompt) |

L2 has no prompt-length ladder: decode 22–33 tok/s on UD-IQ4_XS, and 53.1–59.1 tok/s for IQ3_S on the same laptop (`README:8-9,97-98`).
No laptop run measured 1K.

## Official table, for scale (RTX 5070 12 GB, not a 5090)

Ryzen 5 7600, Windows, engine 0.1.26, one code-agent prompt per length, 256 tokens, MTP on (`docs/DETAILS.md:45-47`).
At 1K / 4K / 32K: Q2_0 536 / 87.3, 1,299 / 93.0, 2,171 / 81.8 (`DETAILS.md:54,67`); IQ3_S 427 / 52.4, 913 / 53.3, 1,624 / 48.3
(`DETAILS.md:57,70`).

`R/COMMUNITY.md:19,26,29,32,50,51,94,99,117` repeats the README numbers; `R/README.md:28-155` is only a folder index. Other 5090 notes
in `docs/DETAILS.md` are one-offs, not ladders: :1437 (IQ3_S, 141 -> 158 tok/s in French), :1441 (Swift IQ3_XXS, 188-191 tok/s),
:1488 (Swift IQ3_S, 164 -> 188), :1541 (205-230 tok/s, pack not stated), :1477 (Q2_0 on a 5090, load time only).

## Bar

Rule: per pack and length, the highest median from a desktop RTX 5090 run that is one GPU, greedy, fresh prompt (0 reused) and has
no other client on the engine (D5 `README:18`). D3 (sampled, co-tenant), D4 (shared GPU), D8 (two GPUs) and D10 (no prompt
numbers, metric not defined) are left out. D6 and D9 are other packs. D2's IQ3_S lengths (2.7K, 14.7K, 28.9K) are not 1K/4K/32K.

### IQ3_S (measured on a desktop 5090)

| Length | Prompt tok/s | Output tok/s | 1.5x prompt | 1.5x output |
| --- | --- | --- | --- | --- |
| 1K | 1753.0 (D5 0.1.38, `IQ3_S-1x5090-0138/matrix.md:5`) | 190.9 (D5 0.1.38 + fused, `IQ3_S-1x5090-0138-fused/matrix.md:5`) | 2,629.5 | 286.35 |
| 4K | 5361.3 (D5 0.1.38 + fused, `...-fused/matrix.md:6`) | 192.7 (D5 0.1.38, `IQ3_S-1x5090-0138/matrix.md:6`) | 8,041.95 | 289.05 |
| 32K | 6324.0 (D5 0.1.38 + fused, `...-fused/matrix.md:7`) | 191.7 (D5 0.1.38, `IQ3_S-1x5090-0138/matrix.md:7`) | 9,486.0 | 287.55 |

The 1.5x columns are computed here. D5 replies stopped after 40-256 tokens, so its output medians come from short answers.
Without `STRATA_PF_FUSED=1`, D5 0.1.38 read 4845.8 (4K) and 6036.1 (32K) (`IQ3_S-1x5090-0138/matrix.md:6-7`); with the flag "the
answers change" (D2 `README:58-59`) because long prompts round differently (D7 `README:156-157`). Higher numbers exist that the rule leaves out: `--prefill auto:32768` read a 28,886-token
IQ3_S prompt at 6,941 (D2 `README:180`) and gave "+21%" at 32K on D4 (`README:85`); D10 (0.1.43) shows 207.75 TPS means at 4K
(`README:62`). Newer engines or that flag may raise the bar: re-check it before claiming 1.5x.

### Q2_0 (stand-in: no desktop 5090 measurement of Q2_0 at any length)

Every Q2_0 RTX 5090 run in `R/` is a laptop (L1, L3). The nearest pack on a desktop 5090 is IQ2_XS (D1, engine 0.1.29), whose speed
is "close to Q2_0" (`docs/DETAILS.md:99`): 4,269.8 / 179.4 at 4K, 5,543.2 / 175.7 at 32K (D1 `README:126-127`), nothing at 1K.
The IQ3_S bar is higher than D1 in all four of those cells, and on the official table Q2_0 beats IQ3_S at 1K, 4K and 32K for prompt
and output (`docs/DETAILS.md:54,57,67,70`). So the Q2_0 bar uses the IQ3_S numbers as the stand-in:

| Length | Prompt tok/s | Output tok/s | 1.5x prompt | 1.5x output | Basis |
| --- | --- | --- | --- | --- | --- |
| 1K | 1753.0 | 190.9 | 2,629.5 | 286.35 | **stand-in**: IQ3_S 1K (D5); no desktop Q2_0 or IQ2_XS run at 1K |
| 4K | 5361.3 | 192.7 | 8,041.95 | 289.05 | **stand-in**: IQ3_S 4K (D5); desktop IQ2_XS (D1) 4,269.8 / 179.4 |
| 32K | 6324.0 | 191.7 | 9,486.0 | 287.55 | **stand-in**: IQ3_S 32K (D5); desktop IQ2_XS (D1) 5,543.2 / 175.7 |

A desktop Q2_0 run on a current engine may be faster than this stand-in; it has not been measured. Laptop Q2_0 (L3, not the bar):
1,949.7 / 138.1 at 4K and 2,893.3 / 144.4 at 32K.

### Stop line (owner, 2026-12-02)

P1 stops when every cell below is reached: prompt and output, at 1K, 4K and 32K, with the Q2_0 pack (then IQ3_S for its own bar).
The agent proposed "about 90% of the 5090" for output with MTP on (the 5090 runs draft with `--spec 4`); the owner agreed and asked that
prompt speed come close too, so the same 90% applies to it. Values are 90% of the bar above, rounded; output is the agreed round figure.

| Length | Prompt tok/s | Output tok/s (MTP on, agreement reported per ADR-018) |
| --- | --- | --- |
| 1K | >= 1,578 | >= 170 |
| 4K | >= 4,825 | >= 170 |
| 32K | >= 5,692 | >= 170 |

### Ours, for reference (not the same weights)

QuietBox 2 (4 Blackhole chips), original BF16 checkpoint with bfp4_b experts, MTP off, greedy, 256 tokens, 2 runs per length,
strata-tt-engine 0.1.59 (`docs/tt/evidence/t2-d4-speed-2026-12-02.json:4-5`).

| Length (tokens) | Prompt tok/s | Output tok/s | Cites (same file) |
| --- | --- | --- | --- |
| 1K (1,000) | 701-704 | 38.1 | :12,85-86 |
| 4K (4,000) | 792-801 | 36.3 | :36,90-91 |
| 32K (32,055-32,056) | 784-804 | 36.3 | :60,72,95-96 |

## Method differences

- **Same formula, engine clock.** Ours: prompt tok/s = prompt tokens read / `prompt_ms`, output tok/s = generated / `decode_ms`, from the
  engine's DONE (`tt/tools/engine_speed.py:4-6,64-69`), as the server's `timings` do (`serve/server.py:6900-6921`, formula at :6911-6918).
- D1, L1, L3 compute `(prompt_tokens - reused) / prompt_ms` and `engine_generated / decode_ms` (D1 `benchmark.py:125-126`,
  D1 `README:114-115`, L1 `README:72-73`). D6 and D7 say the same (D6 `README:81-82`, D7 `README:88-89`).
- D2, D3, D4, D8, D9 read the server's `timings` (`prompt_per_second`, `predicted_per_second`, or `prompt_n/prompt_ms` and
  `predicted_n/predicted_ms`): D2 `README:73`, D3 `README:82-85`, D4 `bench.py:79`, D8 `bench_ladder.py:20-21`, D9 `README:128-129`.
- D5 parses the engine's log line ("prompt N tokens = 0 reused + N read in T ms (X tok/s), M generated in T ms (Y tok/s)",
  `strata-bench.py:144-151`, e.g. `IQ3_S-1x5090-0138/data/speed-4k-1.json:20`). Its "API" column is client-side (prompt tokens /
  client TTFT; (completion - 1) / time after the first token, `strata-bench.py:229-230`); the bar uses the engine column. D10 gives
  "TPS" with no formula (`README:60-62`). Client TTFT and wall time (e.g. D1 `README:110-115`) are not used here.
- **Not the formula, but different:**
  - MTP: every 5090 run except D10 (not stated) drafts with `--spec 4`, most also with suffix or prompt lookup, so their output tok/s counts accepted drafts.
    Ours has MTP off (`t2-d4-speed-2026-12-02.json:4`). Output speed moves with draft acceptance and the text (`docs/DETAILS.md:75-76`).
  - Output length: ours 256 every run (`finish` `length`, json:15-16); D1, D6, D7, L1, L3 also 256 every run; D5 40-256; D9, D10 512.
  - Runs: 3 per cell in most reports (D9: 2), median given; ours 2 per length, range given.
  - Prompt text: ours is a review request over this repo's C++ (json:6); D1, D6, D7, D9 synthetic Python; D2, D5, D8 Strata source;
    D3 prose; D4 repo text.
  - Prompt length: ours 1,000 / 4,000 / 32,055-32,056 tokens; D5 1,079-1,143 / 4,162-4,211 / 31,511-33,132 (`D5 */data/speed-*.json`,
    `prompt_tokens`); D4's `auto:32768` pass ranged 1,038-1,090 / 3,636-4,597 / 31,602-35,328 (`runs-prefill32k.json:21-201`).
  - Warm-up: the community runs drop one warm-up request (D1 `README:103`, D2 `README:72`, D4 `README:34`); our evidence file names none.
