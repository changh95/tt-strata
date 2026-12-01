"""Which of the demo's hardware profiles this host runs, decided without ttnn (ADR-017).

The demo's public profiles (`tools/hardware_profiles.py`) describe box types, and the engine uses them unchanged. This table holds only the
facts the device-free code needs: the sysfs card type and chip count that identify the box, the `TT_VISIBLE_DEVICES` value the profile
expects (UMD indices) and the name of its mesh graph descriptor. `test_host_profiles.py` keeps it equal to the pinned demo's table when the
demo is importable.

There is no lease and no sandbox on these hosts (ADR-017): every chip of the box belongs to the engine.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

SYSFS = Path("/sys/class/tenstorrent")
CPU_SYSFS = Path("/sys/devices/system/cpu")


class HostError(RuntimeError):
    pass


@dataclass(frozen=True)
class HostProfile:
    name: str                 # the demo's profile name (`--hardware-profile`)
    card_type: str            # sysfs tt_card_type of every chip
    chips: int
    visible_devices: str      # what the demo compares TT_VISIBLE_DEVICES with
    mesh_descriptor: str      # file next to the demo's hardware_profiles.py


PROFILES: dict[str, HostProfile] = {
    # QuietBox 2: 2x p300c = 4 Blackhole dies in one ring, opened as a 1x4 line (T2). The demo marks it untested (tested=False).
    "tt-quietbox-2": HostProfile("tt-quietbox-2", "p300c", 4, "0,1,2,3", "qb2_p300_1x4_line_mesh_graph_descriptor.textproto"),
}


def get(name: str) -> HostProfile:
    try:
        return PROFILES[name]
    except KeyError:
        raise HostError(f"unknown hardware profile {name!r}; known: {', '.join(sorted(PROFILES))}") from None


def card_types(sysfs: Path = SYSFS) -> list[str]:
    """tt_card_type of every chip the driver lists, in node order (no device is opened)."""
    try:
        entries = sorted((p for p in sysfs.iterdir() if p.name.startswith("tenstorrent!")), key=lambda p: int(p.name.split("!", 1)[1]))
    except OSError:
        return []
    out = []
    for p in entries:
        try:
            out.append((p / "tt_card_type").read_text().strip())
        except OSError:
            out.append("?")
    return out


def detect(sysfs: Path = SYSFS) -> HostProfile:
    """The one profile whose card type and chip count equal this host's; HostError otherwise."""
    cards = card_types(sysfs)
    hits = [p for p in PROFILES.values() if cards == [p.card_type] * p.chips]
    if len(hits) != 1:
        raise HostError(f"no hardware profile matches this host's chips {cards or 'none'}; known: "
                        + ", ".join(f"{p.name} ({p.chips}x {p.card_type})" for p in PROFILES.values()))
    return hits[0]


def descriptor_path(profile: HostProfile, tt_metal: Path) -> Path:
    return tt_metal / "models/demos/blackhole/qwen38_flash_next/tools" / profile.mesh_descriptor


def parse_cpus(text: str) -> list[int]:
    """'1-7,9-15' -> [1, ..., 7, 9, ..., 15]."""
    out: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        a, b = int(lo), int(hi or lo)
        if a < 0 or b < a:
            raise ValueError(f"bad CPU range {part!r}")
        out.update(range(a, b + 1))
    if not out:
        raise ValueError(f"no CPUs in {text!r}")
    return sorted(out)


def default_cpus(allowed: set[int] | None = None, cpu_sysfs: Path = CPU_SYSFS) -> list[int]:
    """Every CPU this process may use except core 0 and its SMT siblings (left to the OS and Strata's server; owner, 2026-12-01)."""
    allowed = set(os.sched_getaffinity(0)) if allowed is None else set(allowed)
    try:
        core0 = set(parse_cpus((cpu_sysfs / "cpu0" / "topology" / "thread_siblings_list").read_text()))
    except (OSError, ValueError):
        core0 = {0}
    rest = sorted(allowed - core0)
    return rest or sorted(allowed)
