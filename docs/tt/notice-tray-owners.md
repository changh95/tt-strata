# Notice to the owners of the other Galaxy trays (draft: the owner sends it; nothing is sent by us)

Written 2026-11-11, updated the same day for the M1 4-chip line (R15, `docs/tt/ethernet-r15.md`, ADR-015).

**Who we are.** The tt-strata work (a Strata engine for Qwen3.8-Flash-Next on Blackhole). We use **tray 2 only**: PCI bus `0x40`, `0000:41:00.0` to `0000:48:00.0` (`/dev/tenstorrent/8` to `15`). We never open, reset or touch another tray's chips, and every device
process of ours runs in a private mount namespace that shows only the chips it leased. We never run `tt-flash`, `tt-smi` resets, `ipmitool` power control or driver unloads.

**What we ran so far.** A read-only topology probe of the 8 chips (UMD only), pin tests through the kernel driver, and six open/close cycles of tt-metal on the x8 chip `0000:46:00.0`, which has no Ethernet link to another tray. No hang, nothing killed.

**What we want to run next.** One mesh of four tray-2 chips, because the model needs four chips (a 1x4 line):
1. The line **`0000:41:00.0`, `0000:45:00.0`, `0000:46:00.0`, `0000:47:00.0`** (`/dev/tenstorrent/8, 12, 13, 14`). Their links to other trays: 41: 4, 45: 2, 46: 0, 47: 2, **8 in total, the minimum for any 4-chip line of tray 2** (we checked all 14 possible lines).
2. Order of steps: a read-only topology check of the four chips (UMD only, as we did for all 8 on 2026-11-11), then short open / one trivial kernel / close checks, then many hours of runs (cache building and model runs) in which the mesh is opened and closed repeatedly.
   We tell you before each series starts. If a link problem shows up on your side we stop at once.
3. Fallback if that line does not work: the row `0000:45`-`48` (10 links to other trays).

**What can happen to you (from reading tt-metal's source; not confirmed by running).** The default tt-metal open of a Blackhole chip writes to, resets and reloads the active Ethernet cores of that chip, including the cores whose link goes to another tray; the multi-chip fabric
init also writes routing tables into all of them, and closing repeats the reset. We found no link retrain in the source. A link between tray 2 and your tray could therefore stall or flap for a short time while we open or close one of the chips on its tray-2 end.
Outward links per tray-2 chip: 41: 4, 42: 2, 43: 4, 44: 4, 45: 2, 46: 0, 47: 2, 48: 6 (24 in total, counted from our side).

**What we ask.**
1. Does any of your jobs send traffic over a link that ends on tray 2 (fabric, Ethernet, a ping test)? If yes, which links, and when is a short window safe?
2. If you see a link error, a stall or a retrain that starts at about the time we announce, tell us right away: we stop at once.
3. Who do we contact, and how, during a run?

We wait for the owner's confirmation that this notice was sent before any chip with outward links is opened.
