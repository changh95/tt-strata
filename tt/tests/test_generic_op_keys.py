"""generic_op's program cache against the drop-ins' per-form programs, without a device.

generic_op keys a program (ttnn/cpp/ttnn/operations/generic/device/generic_op_device_operation.cpp:52-131) by, per kernel, its source,
core ranges, compile-time and named compile-time args, defines, the COUNT of its common runtime args and of its per-core runtime-arg lists
(RuntimeArgs' outer size) and its config; by its circular buffers (size, core ranges, formats) and semaphores; and by the mesh range. It
does not key by each core's runtime-arg count. Two programs with one key share one cached program, and the second one's runtime-arg
override fails if a core's count differs (tt_metal/impl/experimental/blaze/named_kernel_args.cpp:243, "Runtime args size mismatch":
queue195, A' at 2,048 against 1,024 rows, 65 against 33 args). So every program a drop-in builds per form must either key apart or give
every core the same count. Checked here on every serving form's descriptors (the stand-ins record what each builder passes), and the
check is shown to catch queue195's case."""
import sys
import types
from collections import defaultdict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
sys.path.insert(0, str(TT / "tests"))
from test_slab_dropin import W01, W2, dram, dropin, inputs  # noqa: E402,F401  (dropin: the fixture)
from test_slab_dropin_cs import cs, l1_sharded  # noqa: E402,F401  (cs: the fixture)


def _freeze(v):
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted((k, _freeze(x)) for k, x in v.items()))
    if isinstance(v, types.SimpleNamespace):
        return _freeze(vars(v))
    if hasattr(v, "kwargs"):                                   # the stand-in descriptors keep their constructor's kwargs
        return (type(v).__name__, _freeze(v.kwargs))
    return v


def program_key(mesh_range, program) -> tuple:
    """What generic_op hashes of one program (generic_op_device_operation.cpp:57-75 kernels, :86-104 CBs, :106-109 semaphores)."""
    kernels = tuple((k.kernel_source, _freeze(k.core_ranges), _freeze(getattr(k, "compile_time_args", ())),
                     _freeze(k.named_compile_time_args), _freeze(getattr(k, "defines", ())), len(k.common_runtime_args),
                     len(k.runtime_args), _freeze(k.config)) for k in program.kernels)
    cbs = tuple((cb.total_size, _freeze(cb.core_ranges), tuple((f.buffer_index, f.data_format, f.page_size) for f in cb.format_descriptors))
                for cb in program.cbs)
    sems = tuple((_freeze(s.kwargs.get("core_ranges")), s.kwargs.get("initial_value")) for s in getattr(program, "semaphores", []) or [])
    return (_freeze(mesh_range), kernels, cbs, sems)


def per_core_counts(program) -> tuple:
    """Each kernel's runtime-arg count per core: what an override must match."""
    return tuple(tuple(sorted((x, y, len(a)) for x, col in k.runtime_args.items() for y, a in col.items())) for k in program.kernels)


def collisions(calls) -> list:
    """The keys that more than one per-core layout maps to (each a cached program the other layout's override would fail on)."""
    seen = defaultdict(set)
    for _, pd in calls:
        for mesh_range, program in pd.items():
            seen[program_key(mesh_range, program)].add(per_core_counts(program))
    return [key for key, counts in seen.items() if len(counts) > 1]


SERVING_CS = ((2048, False), (1536, False), (1024, False), (512, False), (128, False), (32, True))


def run_cs_forms(SM, mesh, forms=SERVING_CS):
    demo_moe = types.SimpleNamespace(mesh_device=mesh)
    for rows, sharded in forms:
        x, routing = inputs(rows)
        SM.routed_partial_cs(demo_moe, l1_sharded(x) if sharded else x, routing, W01, W2)


def test_every_column_split_form_keys_apart_or_shares_its_per_core_counts(cs):
    t, mesh, SM, allocs, uploads, untilized = cs
    run_cs_forms(SM, mesh)
    assert len(t.calls) == 4 * len(SERVING_CS) and collisions(t.calls) == []
    keys = {program_key(r, p) for _, pd in t.calls for r, p in pd.items()}
    assert len(keys) < len(t.calls)                            # (forms do share programs: the padded A', B', C)


def test_every_packed_slab_form_too(dropin):
    t, mesh, SM, allocs, uploads = dropin
    demo_moe = types.SimpleNamespace(mesh_device=mesh)
    for rows in (2048, 1024, 512):
        SM.routed_partial(demo_moe, *inputs(rows), W01, W2)
    assert t.calls and collisions(t.calls) == []


def test_the_check_catches_queue195s_case(cs, monkeypatch):
    """A''s shard-core args unpadded (as queue195 ran them): the 2,048- and 1,024-row forms key alike with 65 and 33 args a core."""
    t, mesh, SM, allocs, uploads, untilized = cs
    real = SM.SlabMoeCs._shard_coords
    monkeypatch.setattr(SM.SlabMoeCs, "_shard_coords", lambda self: real(self)[: self.rows // 32])
    run_cs_forms(SM, mesh, ((2048, False), (1024, False)))
    bad = collisions(t.calls)
    assert len(bad) == 1 and any("moe_cs_a_reader" in str(k[0]) for k in bad[0][1])
