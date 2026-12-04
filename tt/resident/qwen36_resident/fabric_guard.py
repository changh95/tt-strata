# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt-strata: the fabric the resident hubs can use, checked before their programs are built.

The hubs' all-reduce builds 1D packet headers (kernels/mlp_hub.cpp: to_chip_multicast with a hop count). Every data-movement kernel is
compiled with the fabric's routing mode (tt-metal tt_metal/impl/host_api/tt_metal.cpp:633-637). On a 2D fabric that mode selects
HybridMeshPacketHeader, whose to_chip_unicast / to_chip_multicast do nothing (tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp:
1271-1272, 1282-1283). The hub would build and run, its packets would carry no route, and the first round would wait for ever. So a
multi-chip resident refuses any fabric but FABRIC_1D and FABRIC_1D_RING. The ring mode (RESIDENT_FABRIC_RING=1, mlp_hub.cpp kRing) also
needs FABRIC_1D_RING with the last chip and the first chip neighbours in the fabric's graph (the 3-0 wrap: tt/patches/p1-fabric-ring and a
mesh graph descriptor with a RING axis, tt/serve/ring-1x4-2links.textproto). Without the wrap, setup_fabric_connection stops at the first
wrap neighbour (tt_metal/fabric/fabric.cpp:146-151); this check says why first.

No ttnn import here: check_hub_fabric takes the config's name, wrap_wired takes the ttnn module and the mesh.
"""
from __future__ import annotations

HUB_FABRICS = ("FABRIC_1D", "FABRIC_1D_RING")
HOST_ONLY = "DISABLED"  # (no fabric: one chip, or tt/resident/fake_mesh.py's host-only mesh)


class FabricGuardError(RuntimeError):
    pass


def config_name(config) -> str:
    """'FabricConfig.FABRIC_1D' (str of ttnn.FabricConfig) or 'FABRIC_1D' -> 'FABRIC_1D'."""
    return str(config).rsplit(".", 1)[-1]


def check_hub_fabric(config, n: int, ring: bool, wrap_wired=None) -> str:
    """The fabric config's name if the hubs of an n-chip resident can use it; FabricGuardError otherwise. wrap_wired() is asked only for
    the ring mode on FABRIC_1D_RING."""
    name = config_name(config)
    if n < 2 or name == HOST_ONLY:
        return name
    if name not in HUB_FABRICS:
        raise FabricGuardError(
            f"the resident hubs build 1D packet headers (mlp_hub.cpp); the fabric is {name}, a 2D fabric routes none of them "
            f"(their round would hang). Open the mesh with one of {', '.join(HUB_FABRICS)}")
    if ring and name != "FABRIC_1D_RING":
        raise FabricGuardError(f"RESIDENT_FABRIC_RING=1 routes the hubs over the chips' ring: the mesh must be open with FABRIC_1D_RING, not {name}")
    if ring and wrap_wired is not None and not wrap_wired():
        raise FabricGuardError(
            f"RESIDENT_FABRIC_RING=1 on FABRIC_1D_RING, but chip {n - 1} and chip 0 are not neighbours in the fabric's graph: the tt-metal "
            "build lacks tt/patches/p1-fabric-ring, or TT_MESH_GRAPH_DESC_PATH does not declare the axis RING (tt/serve/ring-1x4-2links.textproto)")
    return name


def wrap_wired(ttnn, mesh, n: int) -> bool:
    """Fabric chip n - 1 has chip 0 as a neighbour in the control plane's graph (the question ttnn's is_axis_wrap_wired asks,
    ccl_common.cpp:181-201), read through ttnn._ttnn.multi_device.experimental.get_chip_neighbors (pipeline_module_nanobind.cpp:300-330)."""
    exp = ttnn._ttnn.multi_device.experimental
    last = mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, n - 1))
    first = mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, 0))
    for d in ("N", "E", "S", "W"):
        got = exp.get_chip_neighbors(last, getattr(exp.RoutingDirection, d))
        if int(first.chip_id) in [int(c) for c in got.get(int(first.mesh_id), [])]:
            return True
    return False
