"""A fake 1 x 4 Blackhole mesh for building ResidentModel on the host without opening a chip (R2 D1: the lead asked for the host-side
build path to be run on CPU before device time). ttnn's descriptor types stay real (CBDescriptor, KernelDescriptor, ProgramDescriptor,
RuntimeArgs, MemoryConfig, CoreRangeSet, ...: their argument checks run); only what needs a device is replaced:

  - tensors on the mesh (from_torch with a device, allocate_tensor_on_device, empty, to_device): FakeTensor with a bump allocator
    (DRAM bottom-up, L1 top-down per core) and the shapes / page counts the model reads; to_torch gives back the host data or zeros
  - global semaphores, synchronize_device, generic_op, deallocate, fabric queries (setup_fabric_connection returns zeros; the fabric
    config is FABRIC_1D, or FABRIC_1D_RING with its wrap under RESIDENT_FABRIC_RING=1)
  - cb_descriptor_from_sharded_tensor: a real CBDescriptor (no buffer) that cb_places skips, as it skips a tensor-backed CB
  - the mesh: grid, DRAM bank -> worker map (ring order [4, 0, 2, 6, 7, 3, 5, 1] as on this host, docs/tt/resident-r3-moe.md:80), the
    logical -> physical map (an approximation: placement asserts may differ from the real chip's)

Use: with fake_ttnn() as mesh: ResidentModel(mesh, ...). CPU only; import with TT_VISIBLE_DEVICES= set.
"""
from __future__ import annotations

import contextlib
import os

import torch

L1_TOP = 1536 * 1024
ALIGN = 64
# the L1 allocator's base (Blackhole: dev_mem_map.h MEM_MAP_END = 41888 B, computed from the header, + a 69 KB kernel config buffer,
# 64 B aligned: bh_hal_tensix.cpp:44,71; common.py BH_L1_UNRESERVED_BASE), N KB higher with RESIDENT_KCB_EXTRA_KB = N (the mesh
# opened with N KB less worker L1, e0_bringup.open_mesh); only differences between configs are meaningful
L1_BASE = 112576 + int(os.environ.get("RESIDENT_KCB_EXTRA_KB", "0")) * 1024

_BYTES = None


def _elem_bytes(dt) -> float:
    import ttnn
    global _BYTES
    if _BYTES is None:
        _BYTES = {ttnn.bfloat16: 2, ttnn.float32: 4, ttnn.uint32: 4, ttnn.int32: 4, ttnn.uint16: 2, ttnn.uint8: 1,
                  ttnn.bfloat8_b: 1088 / 1024, ttnn.bfloat4_b: 576 / 1024}
    return _BYTES.get(dt, 2)


class FakeTensor:
    def __init__(self, data=None, shape=None, dtype=None, layout=None, memory_config=None, device=None, per_device_shape=None,
                 address=0, page_size=0, pages=0, grid=None):
        self.data, self._shape, self.dtype, self.layout = data, tuple(shape or ()), dtype, layout
        self._mc, self.device_, self._pds = memory_config, device, tuple(per_device_shape or shape or ())
        self._addr, self._page, self._pages, self.grid = address, page_size, pages, grid

    @property
    def shape(self):
        return self._pds

    @property
    def padded_shape(self):
        return self._pds

    def buffer_address(self):
        assert self.device_ is not None, "buffer_address of a host tensor"
        return self._addr

    def buffer_num_pages(self):
        return self._pages

    def buffer_aligned_page_size(self):
        return -(-self._page // ALIGN) * ALIGN

    def memory_config(self):
        return self._mc

    def get_dtype(self):
        return self.dtype

    def storage_type(self):
        import ttnn
        return ttnn.StorageType.DEVICE if self.device_ is not None else ttnn.StorageType.HOST

    def is_allocated(self):
        return True

    def __repr__(self):
        return f"FakeTensor({self._pds}, {self.dtype}, addr={self._addr})"


class FakeSem:
    """a global semaphore: an L1 buffer (one word per core, at one address)"""

    def __init__(self, mesh):
        self.addr = mesh.alloc_l1([], 16)


class FakeMesh:
    """1 x 4 Blackhole chips: logical grid gx x 10, 8 DRAM banks (two columns of 4 workers)."""

    def __init__(self, gx: int = 11, n: int = 4):
        import ttnn
        self.n, self.gx = n, gx
        self.dram_next = 0x100000
        self.l1_next = {}
        # bank -> logical worker: left column x = 0, right column x = 7 (sorted by (y, x) descending: 4, 0, 2, 6, 7, 3, 5, 1)
        ys = {0: (0, 8), 2: (0, 6), 3: (0, 3), 1: (0, 1), 4: (7, 9), 6: (7, 5), 7: (7, 4), 5: (7, 2)}
        self.banks = [ttnn.CoreCoord(*ys[b]) for b in range(8)]

    # (MeshDevice API the model reads)
    def get_num_devices(self):
        return self.n

    def dram_grid_size(self):
        import ttnn
        return ttnn.CoreCoord(8, 1)

    def compute_with_storage_grid_size(self):
        import ttnn
        return ttnn.CoreCoord(self.gx, 10)

    def worker_core_from_logical_core(self, c):
        import ttnn
        return ttnn.CoreCoord(c.x + 1 + (1 if c.x >= 7 else 0), c.y + 2)

    def get_optimal_dram_bank_to_logical_worker_assignment(self, noc=None, coord=None):
        if coord is not None:
            return {b: c for b, c in enumerate(self.banks)}
        return list(self.banks)

    def get_fabric_node_id(self, coord):
        return ("node", coord[1] if hasattr(coord, "__getitem__") else 0)

    @property
    def shape(self):
        import ttnn
        return ttnn.MeshShape(1, self.n)

    # (the bump allocator)
    def alloc_dram(self, per_bank_bytes: int) -> int:
        a = self.dram_next
        self.dram_next += -(-max(per_bank_bytes, ALIGN) // ALIGN) * ALIGN
        return a

    def alloc_l1(self, cores: list, nbytes: int) -> int:
        """tt-metal's L1 allocator: one address space for every core (a sharded buffer takes the same address on each of its cores),
        top-down"""
        nbytes = -(-max(nbytes, 16) // ALIGN) * ALIGN
        self.l1_low = getattr(self, "l1_low", L1_TOP) - nbytes
        return self.l1_low


def _cores(grid):
    out = []
    for r in grid.ranges():
        out += [(x, y) for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1)]
    return out


def _place(mesh: FakeMesh, shape, dtype, layout, mc, n_shard: int):
    """(per-device shape, address, page size, pages, grid) of a tensor of logical shape `shape` split n_shard ways."""
    import ttnn
    pds = list(shape)
    if n_shard > 1 and pds:
        pds[0] = pds[0] // n_shard if len(pds) and pds[0] % n_shard == 0 else pds[0]
    numel = 1
    for s in pds:
        numel *= int(s)
    eb = _elem_bytes(dtype)
    tile = layout == ttnn.TILE_LAYOUT
    if tile:
        page = int(1024 * eb)
        pages = max(1, numel // 1024)
    else:
        page = int(int(pds[-1]) * eb) if pds else 4
        pages = max(1, numel // max(int(pds[-1]), 1)) if pds else 1
    mc = mc or ttnn.DRAM_MEMORY_CONFIG
    grid = None
    if mc.buffer_type == ttnn.BufferType.L1:
        spec = mc.shard_spec
        if spec is not None:
            grid = spec.grid
            sh = list(spec.shape)
            shard_bytes = int(sh[0] * sh[1] * eb)
            addr = mesh.alloc_l1(_cores(grid), shard_bytes)
        else:
            addr = mesh.alloc_l1([("all",)], int(pages * page))
    else:
        spec = mc.shard_spec
        if spec is not None:
            sh = list(spec.shape)
            per_bank = int(sh[0] * sh[1] * eb) * -(-pages * page // max(int(sh[0] * sh[1] * eb), 1) // 8 or 1)
            per_bank = max(per_bank, int(sh[0] * sh[1] * eb))
        else:
            per_bank = -(-pages // 8) * -(-page // ALIGN) * ALIGN
        addr = mesh.alloc_dram(per_bank)
    return pds, addr, page, pages, grid


_FAKE_BUFFERED = set()
_FAKE_KEEP = []


@contextlib.contextmanager
def fake_ttnn(gx: int = 11):
    """Patches ttnn (and the model's cb_places) for a host-only build; yields a FakeMesh."""
    import ttnn
    from qwen36_resident import model as model_mod
    mesh = FakeMesh(gx)
    saved = {}

    def patch(obj, name, fn):
        saved[(obj, name)] = getattr(obj, name, None)
        setattr(obj, name, fn)

    class Mapper:
        def __init__(self, kind, mesh_=None, dim=None, **kw):
            self.kind, self.dim = kind, dim

    def from_torch(t, dtype=None, layout=None, device=None, memory_config=None, mesh_mapper=None, **kw):
        t = t if isinstance(t, torch.Tensor) else torch.as_tensor(t)
        n_shard = mesh.n if isinstance(mesh_mapper, Mapper) and mesh_mapper.kind == "shard" else 1
        if device is None:  # (a host tensor: its per-chip shape after the mapper, which copy_host_to_device_tensor checks)
            pds = list(t.shape)
            if n_shard > 1:
                pds[mesh_mapper.dim % len(pds)] //= n_shard
            return FakeTensor(data=t, shape=t.shape, dtype=dtype, layout=layout, per_device_shape=pds)
        shape = list(t.shape)
        if n_shard > 1:
            d = mesh_mapper.dim % len(shape)
            shape[d] //= n_shard
            pds = shape
        else:
            pds = shape
        _, addr, page, pages, grid = _place(mesh, pds, dtype, layout, memory_config, 1)
        out = FakeTensor(data=t, shape=t.shape, dtype=dtype, layout=layout, memory_config=memory_config, device=device,
                         per_device_shape=pds, address=addr, page_size=page, pages=pages, grid=grid)
        out.replicated = n_shard == 1
        return out

    def alloc(shape, dtype, layout, device, memory_config=None, *a, **kw):
        shp = [int(s) for s in shape]
        pds, addr, page, pages, grid = _place(mesh, shp, dtype, layout, memory_config, 1)
        return FakeTensor(shape=shp, dtype=dtype, layout=layout, memory_config=memory_config, device=device, per_device_shape=pds,
                          address=addr, page_size=page, pages=pages, grid=grid)

    def to_torch(t, mesh_composer=None, **kw):
        if isinstance(t, FakeTensor):
            data = t.data.clone() if t.data is not None else torch.zeros(t._shape or (1,))
            if getattr(t, "replicated", False) and isinstance(mesh_composer, Mapper) and mesh_composer.kind == "concat":
                data = torch.cat([data] * mesh.n, dim=mesh_composer.dim)   # (a replicated tensor: every chip's copy)
            return data
        raise TypeError(f"fake to_torch: {type(t)}")

    def to_device(t, device=None, memory_config=None, **kw):
        if isinstance(t, FakeTensor):
            _, addr, page, pages, grid = _place(mesh, list(t.shape), t.dtype, t.layout, memory_config, 1)
            return FakeTensor(data=t.data, shape=t._shape, dtype=t.dtype, layout=t.layout, memory_config=memory_config, device=device,
                              per_device_shape=t.shape, address=addr, page_size=page, pages=pages, grid=grid)
        return t

    def cb_from_sharded(idx, t, *a, **kw):
        spec = t.memory_config().shard_spec
        sh = list(spec.shape)
        eb = _elem_bytes(t.dtype)
        tile = t.layout == ttnn.TILE_LAYOUT
        page = int(1024 * eb) if tile else int(sh[1] * eb)
        cb = ttnn.CBDescriptor(total_size=int(sh[0] * sh[1] * eb), core_ranges=spec.grid,
                               format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=t.dtype, page_size=page)])
        _FAKE_BUFFERED.add(id(cb))
        _FAKE_KEEP.append(cb)  # (its id stays its own while the build runs)
        return cb

    real_places = model_mod.cb_places

    def cb_places(cbs, align=64):
        return real_places([c for c in cbs if id(c) not in _FAKE_BUFFERED], align)

    patch(ttnn, "from_torch", from_torch)
    patch(ttnn, "allocate_tensor_on_device", alloc)
    patch(ttnn, "empty", lambda shape, dtype, layout, device, memory_config=None, *a, **kw: alloc(shape, dtype, layout, device, memory_config))
    patch(ttnn, "to_torch", to_torch)
    patch(ttnn, "to_device", to_device)
    patch(ttnn, "from_device", lambda t, *a, **kw: t)
    def copy_host_to_device_tensor(host, dev, *a, **kw):
        # (ttnn's own check, tensor_apis.cpp:157: the host tensor's logical shape — per chip — is the device tensor's; R7 smoke-mtp-a
        # failed on it after a fake-mesh run that did not check)
        if isinstance(host, FakeTensor) and isinstance(dev, FakeTensor) and host.shape and dev.shape:
            assert tuple(host.shape) == tuple(dev.shape), f"copy_host_to_device_tensor: host {tuple(host.shape)} != device {tuple(dev.shape)}"

    patch(ttnn, "copy_host_to_device_tensor", copy_host_to_device_tensor)
    patch(ttnn, "deallocate", lambda *a, **kw: None)
    patch(ttnn, "synchronize_device", lambda *a, **kw: None)
    patch(ttnn, "generic_op", lambda io, pd, *a, **kw: io[-1])
    patch(ttnn, "create_global_semaphore", lambda *a, **kw: FakeSem(mesh))
    patch(ttnn, "get_global_semaphore_address", lambda s: s.addr)
    patch(ttnn, "reset_global_semaphore_value", lambda *a, **kw: None)
    patch(ttnn, "get_device_tensors", lambda t: [t] * mesh.n)
    patch(ttnn, "get_forwarding_link_indices", lambda *a, **kw: [0, 1])
    def setup_fabric_connection(mesh_, src, dst, link, program, core, core_type=None):
        # (a worker's connection as tt-fabric makes it for a ProgramDescriptor, fabric.cpp:179-207: two semaphores at the core's first
        # free ids (find_available_semaphore_id, program_descriptors.cpp:24-42) appended to the program, and append_worker_to_fabric_
        # edm_sender_rt_args' three args (erisc_datamover_builder.cpp:617-628) — the program's semaphores and the hub's runtime args
        # as on the device: kernel_size.py --program sizes them)
        ct = ttnn.CoreType.WORKER if core_type is None else core_type
        sems, ids = list(program.semaphores), []
        for _ in range(2):
            used = {sm.id for sm in sems if sm.core_type == ct and sm.core_ranges.contains(core)}
            ids.append(min(set(range(16)) - used))
            sems.append(ttnn.SemaphoreDescriptor(id=ids[-1], core_type=ct, core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]),
                                                 initial_value=0))
        program.semaphores = sems
        return [0, ids[0], ids[1]]

    patch(ttnn, "setup_fabric_connection", setup_fabric_connection)
    # (the hubs' fabric check, qwen36_resident/fabric_guard.py: the 1D fabric the device would open, its ring wired)
    patch(ttnn, "get_fabric_config", lambda: ttnn.FabricConfig.FABRIC_1D_RING if model_mod.FABRIC_RING else ttnn.FabricConfig.FABRIC_1D)
    patch(model_mod.fabric_guard, "wrap_wired", lambda *a, **kw: True)
    patch(ttnn, "cb_descriptor_from_sharded_tensor", cb_from_sharded)
    patch(ttnn, "ReplicateTensorToMesh", lambda m, **kw: Mapper("rep"))
    patch(ttnn, "ShardTensorToMesh", lambda m, dim=0, **kw: Mapper("shard", dim=dim))
    patch(ttnn, "ConcatMeshToTensor", lambda m, dim=0, **kw: Mapper("concat", dim=dim))
    patch(ttnn, "ShardTensor2dMesh", lambda m, mesh_shape=None, dims=(None, 0), **kw: Mapper("shard", dim=dims[1]))
    patch(ttnn, "get_allocator_base_address", lambda *a, **kw: L1_BASE)
    patch(ttnn, "begin_trace_capture", lambda *a, **kw: 1)
    patch(ttnn, "end_trace_capture", lambda *a, **kw: None)
    patch(ttnn, "execute_trace", lambda *a, **kw: None)
    patch(ttnn, "release_trace", lambda *a, **kw: None)

    class _View:
        block_table = []
    patch(ttnn, "get_memory_view", lambda *a, **kw: _View())
    patch(model_mod, "cb_places", cb_places)

    real_mpd = ttnn.MeshProgramDescriptor

    class RecMeshPD:
        """MeshProgramDescriptor that also keeps the programs given to it (mesh.programs: the last build's, in order)"""

        def __init__(self, *a, **kw):
            self.real = real_mpd(*a, **kw)
            self.programs = []

        def __setitem__(self, k, v):
            self.programs.append(v)
            self.real[k] = v

    patch(ttnn, "MeshProgramDescriptor", RecMeshPD)

    class _Mcs:
        w0_w1 = w2 = ttnn.DRAM_MEMORY_CONFIG
    patch(ttnn.experimental, "get_weight_mem_configs", lambda *a, **kw: _Mcs())
    try:
        yield mesh
    finally:
        for (obj, name), v in saved.items():
            setattr(obj, name, v)
        _FAKE_BUFFERED.clear()
        _FAKE_KEEP.clear()
