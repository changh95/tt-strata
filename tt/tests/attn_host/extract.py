"""The resident attention program the host walk runs (tt/tests/attn_walk.cpp), dumped from a fake-mesh build: chip 0's attention kernels of
r2_check's 2-row verify skeleton (16 layers: 4 attention layers, 4 KV copies; 33,280 positions), each with its compile-time and named args,
defines, per-core runtime args and RISC / NOC; every CB on the attention cores with its address (tt-metal's placement, model.py cb_places,
and the tensor-backed CBs at their tensor's address); the semaphores; the logical -> NOC map. CPU only (fake_mesh), about 40 s.
usage (from the tree root, the tt-metal python env): python3 tt/tests/attn_host/extract.py OUT.json"""
import argparse
import json
import os
import sys
from pathlib import Path

TT = Path(__file__).resolve().parents[2]
for p in ("resident", "quant", "tools", "engine"):
    sys.path.insert(0, str(TT / p))
os.environ.pop("RESIDENT_MODEL", None)
os.environ.update(RESIDENT_MODEL="flashnext", RESIDENT_QSA_INPLACE="1", RESIDENT_SIZE_OS="0", RESIDENT_GDN_TS="1", RESIDENT_QSA_DEBUG="0",
                  RESIDENT_FABRIC_RING="0", RESIDENT_KCB_EXTRA_KB="48", TT_VISIBLE_DEVICES="")
for k in [k for k in os.environ if k.startswith("RESIDENT_QSA_") and k not in ("RESIDENT_QSA_INPLACE", "RESIDENT_QSA_DEBUG")]:
    os.environ.pop(k)  # (the program of the default switches)

import fake_mesh  # noqa: E402
import r2_check as RC  # noqa: E402

N_LAYERS, MAX_POS = 16, 33280


def extract() -> dict:
    RC.cpu_quantize_everywhere()
    with fake_mesh.fake_ttnn(11) as mesh:
        import ttnn
        import qwen36_resident.model as model_mod
        mesh.dram_next = 0x40000000  # (DRAM addresses apart from the L1 range: an arg's kind is plain from its value)
        tensor_cb = {}
        real_from_sharded = ttnn.cb_descriptor_from_sharded_tensor

        def cores_of(rs):
            return frozenset((x, y) for r in rs.ranges() for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1))

        def from_sharded(idx, t, *a, **kw):  # (a tensor-backed CB: its address is the tensor's, plus the arena slot's offset)
            cb = real_from_sharded(idx, t, *a, **kw)
            addr = int(t.buffer_address()) + int(kw.get("address_offset", 0))
            tensor_cb[(int(idx), cores_of(kw.get("core_ranges", cb.core_ranges)))] = addr
            return cb

        ttnn.cb_descriptor_from_sharded_tensor = from_sharded
        ns = argparse.Namespace(n_layers=N_LAYERS, gr_copies=4, E=8, copies=2, timeline=False, start_pos=4089, max_pos=MAX_POS, loads="")
        model, _, _ = RC.timing_model(mesh, ns, True, "r1", verify=2)
        p = [pr for mpd in model.mesh_pds for pr in mpd.programs][0]
        ks = []
        for kd in p.kernels:
            src = Path(str(kd.kernel_source)).name
            if not src.startswith("attn_"):
                continue
            rt = {f"{x},{y}": [int(v) for v in kd.runtime_args[x][y]]
                  for rng in kd.core_ranges.ranges() for x in range(rng.start.x, rng.end.x + 1) for y in range(rng.start.y, rng.end.y + 1)}
            ks.append(dict(src=src, ct=[int(v) for v in kd.compile_time_args], named=[(n, int(v)) for n, v in kd.named_compile_time_args],
                           defines=[(a, str(b)) for a, b in kd.defines], common=[int(v) for v in kd.common_runtime_args], rt=rt,
                           noc=str(getattr(kd.config, "noc", ""))))
        att = {c for k in ks for c in k["rt"]}

        def key(cb):
            return (int(cb.format_descriptors[0].buffer_index), cores_of(cb.core_ranges))

        all_cbs = list(p.cbs)  # (pybind copies: one list, kept alive, so that ids stay apart)
        places = {id(cb): a for cb, _, a in model_mod.cb_places([cb for cb in all_cbs if key(cb) not in tensor_cb])}
        cbs = []
        for cb in all_cbs:
            cs = sorted(f"{x},{y}" for x, y in cores_of(cb.core_ranges) if f"{x},{y}" in att)
            if not cs:
                continue
            tensor = key(cb) in tensor_cb
            addr = tensor_cb[key(cb)] if tensor else fake_mesh.L1_BASE + places[id(cb)]
            fmts = [dict(index=int(f.buffer_index), page=int(f.page_size)) for f in cb.format_descriptors]
            cbs.append(dict(total=int(cb.total_size), formats=fmts, cores=cs, address=addr, tensor=tensor))
        sems = []
        for sm in p.semaphores:
            cs = sorted(f"{x},{y}" for x, y in cores_of(sm.core_ranges) if f"{x},{y}" in att)
            if cs:
                sems.append(dict(id=int(sm.id), init=int(sm.initial_value), cores=cs))
        gx = mesh.compute_with_storage_grid_size().x
        noc = {}
        for x in range(gx):
            for y in range(10):
                c = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                noc[f"{x},{y}"] = [int(c.x), int(c.y)]
        return dict(kernels=ks, cbs=cbs, semaphores=sems, l1_base=fake_mesh.L1_BASE, l1_top=fake_mesh.L1_TOP, dram_next=mesh.dram_next,
                    noc=noc, n_layers=N_LAYERS, max_pos=MAX_POS)


if __name__ == "__main__":
    d = extract()
    Path(sys.argv[1]).write_text(json.dumps(d, sort_keys=True, separators=(",", ":")) + "\n")
    print(len(d["kernels"]), "attention kernels,", len(d["cbs"]), "CBs (", sum(c["tensor"] for c in d["cbs"]), "tensor-backed ),",
          len(d["semaphores"]), "semaphores")
