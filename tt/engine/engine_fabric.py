"""The fabric the engine opens the four chips with: `--fabric line` (default) or `--fabric ring` (owner 2026-12-05: the ring in serving).
Device-free: ttnn and the demo's session module are passed in.

line: the demo's own open, FABRIC_1D over three of T2's four links and the profile's LINE descriptor (serving until the ring has its records).
ring: FABRIC_1D_RING with tt/serve/ring-1x4-2links.textproto ([LINE, RING]) on a build with tt/patches/p1-fabric-ring, so the 3-0 links
carry traffic too (docs/tt/evidence/p1-fabric-ring-2026-12-04.json: prefill-sized collectives 0.525x the line's, a decode step -1%).

What follows the fabric, and what does not:
- every ttnn.all_gather of the demo runs as a ring: its `topology` argument is deprecated and ignored (ttnn all_gather.cpp:143-160) and the
  op takes the axis topology from the fabric (all_gather_device_operation.cpp:308-322). Near 30K that is 448 of a 2,048-row slab's 548
  collectives and 93 of their 120 ms (probes/p1/d1s-dev-32k, trace 21).
- the demo's reduce_scatter and all_reduce calls name its collective_topology, Linear (tools/qwen38_chat_session.py:3678; e.g. ttnn/gdn.py:2033,
  qsa.py:4643, moe.py:1975-1984), which ttnn's get_usable_topology keeps (ccl_common.cpp:226-252): they stay on the line (~28 ms a slab near
  30K). The demo accepts only Linear in several places (gr.py:526, embedding.py:208) and hashes the topology into its component cache identity
  (builder.py:786, 814), so it is not changed.
- the resident decode's hubs route over the ring with RESIDENT_FABRIC_RING=1 (qwen36_resident/kernels/mlp_hub.cpp kRing), which
  qwen36_resident/fabric_guard.py checks against the open fabric.
Numerics: an all-gather only moves bytes, the sums left on the line keep their order, and the hubs add their slots in slot order, so the ring
is expected to give the line's tokens (phase 2a: the same tokens in every hub case). The ring config still gets records of its own.

The open (engine_demo.DeviceRuntime.open): preset() sets FABRIC_1D_RING before the demo's open_partition_b_mesh and swaps the demo's
FABRIC_CONFIG for the same dict with only the config changed. The open's own route check (resolve_route, before its set_fabric_config,
tools/qwen38_chat_session.py:1932-1942) then reads the ring's embedding against the route the engine resolved earlier (both [0, 1, 2, 3] on
T2: probes/p1/ring2), sets the same config again (allowed, tt-metal metal_env.cpp:389-399) and checks coordinate (0, k) = fabric chip k
(hardware_profiles.live_mapping). After the open, require_wrap() refuses a fabric whose graph lacks the 3-0 wrap (a build without the patch).
"""
from __future__ import annotations

from pathlib import Path

FABRICS = ("line", "ring")
CONFIG_NAMES = {"line": "FABRIC_1D", "ring": "FABRIC_1D_RING"}
RING_DESCRIPTOR = Path(__file__).resolve().parents[1] / "serve" / "ring-1x4-2links.textproto"
RING_ENV = "RESIDENT_FABRIC_RING"                       # read by qwen36_resident/model.py at import (FABRIC_RING)
RING_PATCH_MARK = "tt-strata (tt/patches/p1-fabric-ring)"
MESH_GRAPH_CPP = Path("tt_metal/fabric/mesh_graph.cpp")
LIBTT_METAL = Path("build/lib/libtt_metal.so")
RESIDENT_DIR = Path(__file__).resolve().parents[1] / "resident"


class FabricConfigError(RuntimeError):
    pass


def mode(ns) -> str:
    """The namespace's fabric: "line" when it has none (callers that build their own namespace)."""
    fabric = getattr(ns, "fabric", None) or "line"
    if fabric not in FABRICS:
        raise FabricConfigError(f"the fabric is one of {FABRICS}, got {fabric!r}")
    return fabric


def ring_built(tt_metal: Path) -> str | None:
    """None when the tree holds tt/patches/p1-fabric-ring and a libtt_metal.so built after it; else why not (device-free: file contents and
    times only)."""
    src, lib = Path(tt_metal) / MESH_GRAPH_CPP, Path(tt_metal) / LIBTT_METAL
    try:
        if RING_PATCH_MARK not in src.read_text(errors="replace"):
            return f"{src} lacks tt/patches/p1-fabric-ring"
        if lib.stat().st_mtime < src.stat().st_mtime:
            return f"{lib} was built before the patch (rebuild: tt/patches/p1-fabric-ring/README.md)"
    except OSError as e:
        return f"{type(e).__name__}: {e}"
    return None


def mesh_descriptor(fabric: str, given: str | None) -> str | None:
    """The mesh graph descriptor the engine exports: the ring's for the ring (another --mesh-descriptor is refused), else the one given
    (None: the profile's own)."""
    if fabric != "ring":
        return given
    if given and Path(given).resolve() != RING_DESCRIPTOR.resolve():
        raise FabricConfigError(f"--fabric ring opens {RING_DESCRIPTOR}; --mesh-descriptor {given} disagrees")
    return str(RING_DESCRIPTOR)


def resident_ring_env(fabric: str) -> dict[str, str]:
    """The resident decode's variable: its hubs route over the ring exactly when the fabric is one."""
    return {RING_ENV: "1" if fabric == "ring" else "0"}


def preset(ttnn, sess_mod, fabric: str):
    """ring: FABRIC_1D_RING set, and the demo's open swapped to it (its FABRIC_CONFIG with only the config changed). Returns the demo's
    own dict to restore (restore()), or None for the line (nothing set)."""
    if fabric != "ring":
        return None
    saved = sess_mod.FABRIC_CONFIG
    ring = dict(saved, config=ttnn.FabricConfig.FABRIC_1D_RING)
    ttnn.set_fabric_config(**ring)
    sess_mod.FABRIC_CONFIG = ring
    return saved


def restore(sess_mod, saved) -> None:
    if saved is not None:
        sess_mod.FABRIC_CONFIG = saved


def wrap_wired(ttnn, mesh, n: int = 4) -> bool:
    """Fabric chip n - 1 has chip 0 as a neighbour in the control plane's graph (qwen36_resident/fabric_guard.py wrap_wired)."""
    import sys
    if str(RESIDENT_DIR) not in sys.path:
        sys.path.append(str(RESIDENT_DIR))
    from qwen36_resident import fabric_guard
    return fabric_guard.wrap_wired(ttnn, mesh, n)


def require_wrap(ttnn, mesh, fabric: str, wired=None) -> None:
    """ring: the open mesh's graph must hold the 3-0 wrap, else the all-gathers would quietly stay on the line."""
    if fabric == "ring" and not (wired or wrap_wired)(ttnn, mesh):
        raise FabricConfigError("--fabric ring: chip 3 and chip 0 are not neighbours in the fabric's graph (a tt-metal build without "
                                "tt/patches/p1-fabric-ring, or a descriptor without the RING axis)")


def info(ttnn, fabric: str, environ) -> dict[str, str]:
    """INFO pairs: `fabric` (the open fabric's config, read back from ttnn where it can be) and `mesh_descriptor` (the file's name)."""
    get = getattr(ttnn, "get_fabric_config", None)
    try:
        name = str(get()).rsplit(".", 1)[-1] if get is not None else CONFIG_NAMES[fabric]
    except Exception:                                                                # noqa: BLE001  (an INFO pair, never an error)
        name = CONFIG_NAMES[fabric]
    return {"fabric": name, "mesh_descriptor": Path(environ.get("TT_MESH_GRAPH_DESC_PATH") or "profile").name}
