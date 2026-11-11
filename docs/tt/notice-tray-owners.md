# Notice to the owners of the other Galaxy trays (draft: the owner sends it; nothing is sent by us)

Written 2026-11-11 for functional checks on x1 chips and for later multi-chip work (R15, `docs/tt/ethernet-r15.md`).

**Who we are.** The tt-strata work (a Strata engine for Qwen3.8-Flash-Next on Blackhole). We use **tray 2 only**: PCI bus `0x40`, `0000:41:00.0` to `0000:48:00.0` (`/dev/tenstorrent/8` to `15`). We never open, reset or touch another tray's chips, and every device
process of ours runs in a private mount namespace that shows only the chips it leased. We never run `tt-flash`, `tt-smi` resets, `ipmitool` power control or driver unloads.

**What we ran so far.** A read-only topology probe of the 8 chips (UMD only), pin tests through the kernel driver, and six open/close cycles of tt-metal on the x8 chip `0000:46:00.0`, which has no Ethernet link to another tray. No hang, nothing killed.

**What we want to run next.**
1. A short functional check (open, one trivial kernel, close; no bandwidth test), a few times over about ten minutes, on **one x1 chip with outward links**: proposed `0000:45:00.0` (`/dev/tenstorrent/12`), 2 links to other trays.
2. Later, a 1x4 line of tray-2 chips (at least 8 outward links; the row with the x8 chip has 10). We will announce it before it starts.

**What can happen to you (from reading tt-metal's source; not confirmed by running).** The default tt-metal open of a Blackhole chip writes to, resets and reloads the active Ethernet cores of that chip, including the cores whose link goes to another tray; the multi-chip fabric
init also writes routing tables into all of them, and closing repeats the reset. We found no link retrain in the source. A link between tray 2 and your tray could therefore stall or flap for a short time while we open or close one of the chips on its tray-2 end.
Outward links per tray-2 chip: 41: 4, 42: 2, 43: 4, 44: 4, 45: 2, 46: 0, 47: 2, 48: 6 (24 in total, counted from our side).

**What we ask.**
1. Does any of your jobs send traffic over a link that ends on tray 2 (fabric, Ethernet, a ping test)? If yes, which links, and when is a short window safe?
2. If you see a link error, a stall or a retrain that starts at about the time we announce, tell us right away: we stop at once.
3. Who do we contact, and how, during a run?

We wait for the owner's confirmation that this notice was sent before any chip with outward links is opened.
