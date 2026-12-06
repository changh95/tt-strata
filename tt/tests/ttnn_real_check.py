"""Runs in a child process with the tt-metal tree's python and its real ttnn imported (no device opened: TT_VISIBLE_DEVICES empty), for
tt/tests/ttnn_real.py. Reads one JSON request on stdin, writes one JSON answer on stdout:
    {"chains": ["multiply", "experimental.fast_reduce_nc", ...]}   -> {"missing": [the chains that do not resolve on the real ttnn]}
    {"build": "gr" | "qsa" | "indexer"}                              -> {"built": [...], "errors": [...]}: the drop-in's program
        descriptors constructed with the real ttnn classes for each slab form, on a stand-in mesh and tensors (only addresses are read)
    {"kwargs": {"all_gather": ["dim", "cluster_axis"], ...}}         -> {"kwargs_missing": {op: [names its documentation lacks]}}
    {"expansion": {"positions": [...], "seed": 0}}                   -> {"expansion": {"ids", "rows"}}: the demo's host form of a
        selection row (ttnn/qsa.py emulate_sparse_row) for random block ids at each position
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

TT = Path(__file__).resolve().parents[1]


def resolve(ttnn, chain: str) -> bool:
    obj = ttnn
    for part in chain.split("."):
        if not hasattr(obj, part):
            return False
        obj = getattr(obj, part)
    return True


class Mesh:
    """What the program builders read of a mesh: the chip count and the compute grid (Blackhole's, as the device reports it)."""
    def __init__(self, ttnn):
        self.grid = ttnn.CoreCoord(11, 10)

    def get_num_devices(self):
        return 4

    def compute_with_storage_grid_size(self):
        return self.grid


class Buf:
    """A tensor as a program builder sees it: an address and (for the QSA reader's q_dram / idx_dram) the real memory config."""
    def __init__(self, address: int, memory=None):
        self.address = address
        self.memory = memory

    def buffer_address(self):
        return self.address

    def memory_config(self):
        return self.memory


def build_gr(ttnn) -> tuple[list, list]:
    from slab import gr as GR
    built, errors = [], []
    for rows, layout in ((r, lay) for r in (512, 1024, 2048) for lay in GR.LAYOUTS):
        g = GR.SlabGr(Mesh(ttnn), rows, layout=layout)
        ins = {"norm": 3, "mid": 1, "gate": 4, "write": 3}
        outs = {"norm": 2, "mid": 2, "gate": 1, "write": 1}
        for mode in GR.MODES:
            try:
                pd = g.program(mode, [Buf(0x1000 * (i + 1)) for i in range(ins[mode])], [Buf(0x100000 * (i + 1)) for i in range(outs[mode])])
                assert type(pd).__name__ == "MeshProgramDescriptor"
                built.append(f"{mode}:{rows}:{layout}")
            except Exception:                                       # noqa: BLE001
                errors.append(f"{mode}:{rows}:{layout}: {traceback.format_exc(limit=3)}")
    return built, errors


def build_qsa(ttnn) -> tuple[list, list]:
    from slab import qsa as SQ
    built, errors = [], []
    dram, l1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
    for rows in (512, 1024, 2048):
        for where, mc in (("dram", dram), ("l1", l1)):                # the query in DRAM, or in L1 as serving hands it over (rp3k4)
            try:
                q = SQ.SlabQsa(Mesh(ttnn), SQ.QsaShape(rows=rows, allocated=131072))
                pd = q.program(Buf(0x1000, mc), Buf(0x2000, dram), Buf(0x3000, dram), Buf(0x4000, dram))
                assert type(pd).__name__ == "MeshProgramDescriptor"
                built.append(f"qsa:{rows}:{where}")
            except Exception:                                       # noqa: BLE001
                errors.append(f"qsa:{rows}:{where}: {traceback.format_exc(limit=3)}")
        try:                                                        # the blocks select: the block ids and the position (DRAM)
            q = SQ.SlabQsa(Mesh(ttnn), SQ.QsaShape(rows=rows, allocated=131072, select="blocks"))
            pd = q.program(Buf(0x1000, l1), Buf(0x2000, dram), Buf(0x3000, dram), Buf(0x4000, dram), Buf(0x5000, dram))
            assert type(pd).__name__ == "MeshProgramDescriptor"
            built.append(f"qsa:{rows}:blocks")
        except Exception:                                           # noqa: BLE001
            errors.append(f"qsa:{rows}:blocks: {traceback.format_exc(limit=3)}")
        try:                                                        # the split's three programs (tt/slab/qsa_split.py)
            from slab import qsa_split as SS
            sp = SS.SlabQsaSplit(Mesh(ttnn), SS.SplitShape(rows=rows, allocated=131072, cores=110))
            b = [Buf(0x1000 * (i + 1), dram) for i in range(8)]
            pds = [sp.mark_program(b[0], b[1], b[2]), sp.attend_program(Buf(0x9000, l1), b[1], b[2], b[3], b[4], b[5], b[6]),
                   sp.merge_program(b[2], b[5], b[6], b[4])]
            assert all(type(pd).__name__ == "MeshProgramDescriptor" for pd in pds)
            built.append(f"qsa:{rows}:split")
        except Exception:                                           # noqa: BLE001
            errors.append(f"qsa:{rows}:split: {traceback.format_exc(limit=3)}")
    return built, errors


def build_indexer(ttnn) -> tuple[list, list]:
    """tt/slab/indexer.py's step (b) programs (merge_program, expand_program) on the demo's real helper module and the real descriptor
    classes, a stand-in mesh, for every slab form and both score widths (only addresses and shapes are read)."""
    import importlib
    from slab import indexer as IX
    fp = importlib.import_module(f"{IX.PKG}.ttnn.fused.program")
    qb = importlib.import_module(f"{IX.PKG}.ttnn.fused.qsa_block")
    built, errors = [], []
    for blocks in (8192, 16384, 32768):
        for width in (blocks, blocks + 32):
            try:
                pd = IX.merge_program(ttnn, fp, qb, [0x1000, 0x2000, 0x3000, 0x4000], 0x5000, 0x6000, width, blocks, Mesh(ttnn))
                assert type(pd).__name__ == "ProgramDescriptor"
                built.append(f"merge:{blocks}:{width}")
            except Exception:                                       # noqa: BLE001
                errors.append(f"merge:{blocks}:{width}: {traceback.format_exc(limit=3)}")
    for rows in (512, 1024, 2048):
        try:
            pd = IX.expand_program(ttnn, fp, 0x1000, 0x2000, 0x3000, rows, Mesh(ttnn))
            assert type(pd).__name__ == "ProgramDescriptor"
            built.append(f"expand:{rows}")
        except Exception:                                           # noqa: BLE001
            errors.append(f"expand:{rows}: {traceback.format_exc(limit=3)}")
    return built, errors


def kwargs_missing(ttnn, wanted: dict) -> dict:
    """{op chain: [keyword names]} -> {op chain: [the names its binding's documentation never mentions]} (an op that does not resolve
    lists every name). The nanobind docstrings list each argument by name (e.g. all_gather_nanobind.cpp's "dim (int)", "cluster_axis")."""
    import re
    out = {}
    for chain, names in wanted.items():
        obj = ttnn
        for part in chain.split("."):
            obj = getattr(obj, part, None)
        doc = "" if obj is None else (getattr(obj, "__doc__", None) or "")
        gone = [n for n in names if obj is None or not re.search(rf"\b{re.escape(n)}\b", doc)]
        if gone:
            out[chain] = gone
    return out


def expansion_rows(positions: list, seed: int) -> dict:
    """The demo's own host form of a selection row (ttnn/qsa.py emulate_block_expansion and emulate_sparse_row, the chunk forms'
    reference for what the device writes) for random top-k block ids at each absolute position: {"ids": [[512]...], "rows": [[2080]...]}."""
    import torch
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as Q
    g = torch.Generator().manual_seed(seed)
    ids_out, rows_out = [], []
    for p in positions:
        ids = torch.randint(0, 1 << 16, (Q.BLOCK_TOPK,), generator=g, dtype=torch.int64)
        context = p + 1
        complete = context // Q.COMPRESS_RATIO
        selected = min(complete, Q.BLOCK_TOPK)
        expanded = Q.emulate_block_expansion(ids * Q.COMPRESS_RATIO)
        row = Q.emulate_sparse_row(expanded, complete_token_count=selected * Q.COMPRESS_RATIO, tail_start=complete * Q.COMPRESS_RATIO,
                                   context_length=context)
        ids_out.append(ids.tolist())
        rows_out.append((row & 0xFFFFFFFF).tolist())
    return {"ids": ids_out, "rows": rows_out}


def main() -> int:
    request = json.loads(sys.stdin.read())
    sys.path.insert(0, str(TT))
    import ttnn
    answer: dict = {"ttnn": str(Path(ttnn.__file__).resolve())}
    if "chains" in request:
        answer["missing"] = sorted(c for c in request["chains"] if not resolve(ttnn, c))
    if "kwargs" in request:
        answer["kwargs_missing"] = kwargs_missing(ttnn, request["kwargs"])
    if "expansion" in request:
        answer["expansion"] = expansion_rows(request["expansion"]["positions"], int(request["expansion"].get("seed", 0)))
    if "build" in request:
        built, errors = {"gr": build_gr, "qsa": build_qsa, "indexer": build_indexer}[request["build"]](ttnn)
        answer.update(built=built, errors=errors)
    sys.stdout.write("\n@@ANSWER@@" + json.dumps(answer) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
