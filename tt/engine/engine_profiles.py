"""Hardware profiles for 4-chip lines of tray 2, in the format of the upstream demo's `hardware_profiles.py` (ADR-015).

The demo takes a profile table from the module named by the environment variable QWEN38_HARDWARE_PROFILE_TABLE (a module exposing
HARDWARE_PROFILES). Our engine sets it to this module before the demo is imported. Everything that can be decided without ttnn is plain
Python here (and tested device-free): which four chips form a line, how many links of it lead out of tray 2, the profile fields.

A line must be an INDUCED path: UMD keeps every link between visible chips, the demo derives the route from the cluster descriptor and
refuses anything but a [1, 2, 2, 1] graph (`physical_route.py`, ring check at 155-157), so two chips of the four must not be linked unless
they are neighbours in the line. Tray 2 is a 2x4 grid (`tt/config/chips.yaml`): 41-42-43-44 above 45-46-47-48, 2 links per adjacent pair.
"""
from __future__ import annotations

import itertools
import socket

# chip -> /dev/tenstorrent node (tt/config/chips.yaml; a test keeps this table and the yaml equal)
TRAY2_NODES = {f"0000:4{i}:00.0": 7 + i for i in range(1, 9)}
# adjacent pairs of the 2x4 grid, 2 links each (chips.yaml `ethernet`)
_ROWS = (("41", "42", "43", "44"), ("45", "46", "47", "48"))
GRID_EDGES = {frozenset((f"0000:{a}:00.0", f"0000:{b}:00.0")) for row in _ROWS for a, b in zip(row, row[1:])} | {
    frozenset((f"0000:{a}:00.0", f"0000:{b}:00.0")) for a, b in zip(_ROWS[0], _ROWS[1])}
LINKS_PER_PAIR = 2
# active ethernet links of each chip that lead to chips outside tray 2 (chips.yaml `outside_links`, probed in Stage B)
OUTSIDE_LINKS = {"0000:41:00.0": 4, "0000:42:00.0": 2, "0000:43:00.0": 4, "0000:44:00.0": 4, "0000:45:00.0": 2,
                 "0000:46:00.0": 0, "0000:47:00.0": 2, "0000:48:00.0": 6}


def _edges_among(chips) -> list[frozenset]:
    return [frozenset(p) for p in itertools.combinations(sorted(chips), 2) if frozenset(p) in GRID_EDGES]


def line_order(chips) -> list[str] | None:
    """The chips from one end of the line to the other, or None if they are not an induced path of 4 chips."""
    chips = sorted(set(chips))
    if len(chips) != 4:
        return None
    edges = _edges_among(chips)
    if len(edges) != 3:
        return None
    deg = {c: sum(c in e for e in edges) for c in chips}
    if sorted(deg.values()) != [1, 1, 2, 2]:
        return None
    start = min(c for c in chips if deg[c] == 1)
    order, prev = [start], None
    while len(order) < 4:
        nxt = [next(iter(e - {order[-1]})) for e in edges if order[-1] in e and next(iter(e - {order[-1]})) != prev]
        if len(nxt) != 1:
            return None
        prev = order[-1]
        order.append(nxt[0])
    return order


def outward_links(chips) -> int:
    """Links of these chips that lead to other trays: what a mesh open reconfigures on the owners' side of the link (R15)."""
    return sum(OUTSIDE_LINKS[c] for c in chips)


def candidate_lines() -> list[list[str]]:
    """All induced 4-chip paths of tray 2, fewest outward links first (ties: lowest BDFs first)."""
    seen, out = set(), []
    for combo in itertools.combinations(sorted(TRAY2_NODES), 4):
        order = line_order(combo)
        if order and tuple(sorted(combo)) not in seen:
            seen.add(tuple(sorted(combo)))
            out.append(order)
    return sorted(out, key=lambda o: (outward_links(o), sorted(o)))


def line_name(order) -> str:
    return "tray2-" + "-".join(c.split(":")[1] for c in order)


def profile_fields(order) -> dict:
    """Constructor arguments of the demo's ResidentHardwareProfile for this line (host: this machine)."""
    order = list(order)
    if line_order(order) is None:
        raise ValueError(f"{order} is not an induced path of 4 tray-2 chips")
    nodes = tuple(TRAY2_NODES[c] for c in order)
    return dict(
        host=socket.gethostname().split(".", 1)[0],
        partition=line_name(order),
        visible_devices=",".join(sorted(order)),      # equals TT_VISIBLE_DEVICES as `chip exec` sets it (sorted BDFs); the demo compares the strings
        device_nodes=nodes,
        numa_node=None,
        ethernet_graph="line",
        route=None,                                    # derived at start from the cluster descriptor and recorded
        route_nodes=None,
        system_mesh_local_shape=(1, 4),                # with our LINE [1, 4] mesh graph descriptor (tt/serve/line-1x4-2links.textproto)
        bdfs={TRAY2_NODES[c]: c for c in order},       # identity check against sysfs at start
        mesh_graph_descriptor=None,                    # the engine exports TT_MESH_GRAPH_DESC_PATH itself; no launcher script is used
        tested=False,
    )


def build_table(profile_class, max_outward: int | None = None) -> dict:
    """{name: profile} for the lines with at most `max_outward` outward links (all lines if None), plus row-b (45-46-47-48), the fallback."""
    keep = [o for o in candidate_lines() if max_outward is None or outward_links(o) <= max_outward]
    rowb = ["0000:45:00.0", "0000:46:00.0", "0000:47:00.0", "0000:48:00.0"]
    if rowb not in keep:
        keep.append(rowb)
    return {line_name(o): profile_class(**profile_fields(o)) for o in keep}


def _load():
    try:                                                # inside the demo's process only: its module imports ttnn
        from models.demos.blackhole.qwen38_flash_next.tools.hardware_profiles import ResidentHardwareProfile
    except ImportError:
        return {}
    return build_table(ResidentHardwareProfile, max_outward=outward_links(candidate_lines()[0]))      # the fewest-link lines, plus row-b


def __getattr__(name):
    """PEP 562: `HARDWARE_PROFILES` is built on first access. The demo reads it after our environment is set; importing this module (demo_env does, to print command lines) must not import ttnn,
    which reads the TT_METAL_* variables once, at its import (found in the device-recipe review, 2026-11-11)."""
    if name == "HARDWARE_PROFILES":
        value = _load()
        globals()["HARDWARE_PROFILES"] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
