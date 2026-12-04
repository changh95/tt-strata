# P1 fabric: FABRIC_1D_RING wires T2's 3-0 links (one C++ patch on the pinned tt-metal)

Why: T2's four chips are cabled as a ring, 2 Ethernet links on each of 0-1, 1-2, 2-3 and 3-0 (`docs/tt/evidence/t2-c1-2026-12-01.json`).
At the pin, `FABRIC_1D_RING` does not use the 3-0 links on this box. `get_fabric_type` gives it a plain mesh on every cluster except a
UBB Galaxy (`tt_metal/fabric/fabric_host_utils.cpp:51-62`; a QuietBox 2 is `P300_X2`, `tt_metal/llrt/tt_cluster.hpp:352-355`). The mesh
graph takes its edges from that type (`tt_metal/fabric/mesh_graph.cpp:474-487, 247-282`), so the graph has no 3-0 edge. Every Ring
collective is then demoted to Linear (`ttnn/cpp/ttnn/operations/ccl/ccl_common.cpp:181-252`). Measured: `FABRIC_1D_RING` with a
`[LINE, RING]` descriptor ran at 1.01x the line, ring not realized; `FABRIC_2D_TORUS_X` did wire the wrap and halved the prefill-sized
collectives (0.533x), but its small ops cost +14% (`docs/tt/evidence/p1-fabric-ring-2026-12-04.json`). The resident hubs speak 1D packet
headers (`tt/resident/qwen36_resident/kernels/mlp_hub.cpp`, `to_chip_multicast`), so their ring mode (`RESIDENT_FABRIC_RING`, `kRing`)
needs a 1D fabric with the wrap.

What: `0001` adds one condition in `MeshGraph::initialize_from_mgd`, right after `effective_fabric_type = get_fabric_type(...)`
(`tt_metal/fabric/mesh_graph.cpp:486`). Off a UBB Galaxy, a `FABRIC_1D_RING` mesh takes the fabric type its descriptor's `dim_types`
declare. A `[LINE, LINE]` descriptor still gives a mesh, and `FABRIC_1D` (the serving default), the 2D configs and Galaxies are unchanged.
With `tt/serve/ring-1x4-2links.textproto` (`[LINE, RING]`) the graph gets the E/W wrap, `is_axis_wrap_wired` is true, the collectives run
Ring, and a 1D `setup_fabric_connection` from chip 3 to chip 0 finds its neighbour (`tt_metal/fabric/fabric.cpp:129-151`). Kernels still
get `ROUTING_MODE` 1D | RING, which selects the same `LowLatencyPacketHeader` (`tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp:1392`).
Every router of a Ring fabric already runs deadlock avoidance (`tt_metal/fabric/fabric_context.cpp:274-276`), with or without the patch.

Base: the worktree `strata-deps/tt-metal-p1` after `../p1-slab-moe/0001-*.patch` (HEAD `a85b5fa09cb`). Apply:

    cd strata-deps/tt-metal-p1 && git am <this dir>/0001-*.patch

Rebuild (one translation unit and the link of `libtt_metal.so`): `mesh_graph.cpp` is in the `fabric` OBJECT library
(`tt_metal/fabric/CMakeLists.txt:3`, `sources.cmake:26`), which is linked into `build_Release/lib/libtt_metal.so`. No header changes, so
`_ttnn.so` and `_ttnncpp.so` are not rebuilt (they load `libtt_metal.so` at run time). The same build command `build_metal.sh` runs
(`build_metal.sh:501`), without its configure step:

    cd strata-deps/tt-metal-p1 && CMAKE_BUILD_PARALLEL_LEVEL=4 nice -n 19 taskset -c 1-7,9-15 cmake --build build_Release --target install

Run it with no device job and no speed run going on. Check: `build/lib/libtt_metal.so` is newer than `tt_metal/fabric/mesh_graph.cpp`.

What stays valid: the JIT kernel cache (its build key hashes the device config, compiler flags and compiler version, not the host library:
`tt_metal/jit_build/build_env_manager.cpp:89-112`, `build.cpp:547-563`) and the BF4 expert caches (their identity hashes only the
converter sources, `models/demos/blackhole/qwen38_flash_next/ttnn/bf4.py:106-115`). The demo records a new runtime identity (head, tree,
extension SHA-256, `tools/runtime_admission.py`); the engine pins none of them.

Validation: `strata-data/probes/p1/ring2/ring-phase2a.sh`. (1) `tt/tools/fabric_ring_probe.py`, line and ring variants: the line as before,
the ring with `ring_realized` and `wrap_edge` true. (2) The resident hub round, line against ring (`RESIDENT_FABRIC_RING=1`, the ring
descriptor through `STRATA_MESH_DESCRIPTOR`), `r2_check tpot --timeline` at 1K and 32K, 1 and 2 rows, the same tokens on both.

Revert (the patch is one commit on the branch; no other file of the tree changes):

    cd strata-deps/tt-metal-p1 && git revert --no-edit <the patch's commit>
    CMAKE_BUILD_PARALLEL_LEVEL=4 nice -n 19 taskset -c 1-7,9-15 cmake --build build_Release --target install

Until the revert is rebuilt, `libtt_metal.so` still holds the patch. With the patch built but nothing set to a ring, serving is unchanged:
it opens `FABRIC_1D` with the LINE descriptor.

| Patch | What | Switch | Default |
|---|---|---|---|
| 0001 | `FABRIC_1D_RING` keeps the RING axes the mesh graph descriptor declares, off a UBB Galaxy | `FABRIC_1D_RING` and a descriptor with a RING axis | off (serving opens `FABRIC_1D`) |
