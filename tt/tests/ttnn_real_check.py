"""Runs in a child process with the tt-metal tree's python and its real ttnn imported (no device opened: TT_VISIBLE_DEVICES empty), for
tt/tests/ttnn_real.py. Reads one JSON request on stdin, writes one JSON answer on stdout:
    {"chains": ["multiply", "experimental.fast_reduce_nc", ...]}   -> {"missing": [the chains that do not resolve on the real ttnn]}
    {"build": "gr" | "qsa"}                                          -> {"built": [...], "errors": [...]}: the drop-in's program
        descriptors constructed with the real ttnn classes for each slab form, on a stand-in mesh and tensors (only addresses are read)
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
    return built, errors


def main() -> int:
    request = json.loads(sys.stdin.read())
    sys.path.insert(0, str(TT))
    import ttnn
    answer: dict = {"ttnn": str(Path(ttnn.__file__).resolve())}
    if "chains" in request:
        answer["missing"] = sorted(c for c in request["chains"] if not resolve(ttnn, c))
    if "build" in request:
        built, errors = {"gr": build_gr, "qsa": build_qsa}[request["build"]](ttnn)
        answer.update(built=built, errors=errors)
    sys.stdout.write("\n@@ANSWER@@" + json.dumps(answer) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
