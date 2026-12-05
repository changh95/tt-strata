#!/usr/bin/env python3
"""The streamer kernels' text size against the kernel config buffer, on the CPU (no chip): ResidentModel is built on fake_mesh's mesh for
each config, chip 0's streamer reader / writer / compute are compiled and linked with the sfpi g++ the way tt-metal's JIT does
(tt_metal/jit_build/build.cpp:293-345 flags, build_env_manager.cpp:55-86 device defines, hal_1xx_common.cpp:13-85 and bh_hal.cpp:101-300
per-processor defines, includes, link objects, linker scripts; the descriptor's opt_level, else O3 compute / O2 data movement:
program.cpp:555-592), and the loadable sections are summed per processor (tt-metal's TT_FATAL counts the same text, program.cpp:3874).

    TT_VISIBLE_DEVICES= RESIDENT_MODEL=flashnext python -m kernel_size [--configs d1-identity,timing-hc-48,router-hc-48,...]
    TT_VISIBLE_DEVICES= python -m kernel_size --program fed --kcb 40 [--groups all] [--alt-kernels DIR] [--out F.json]
    TT_VISIBLE_DEVICES= python -m kernel_size --program r6 --kcb 32 | --program tpot --kcb 48 --rows 1,2 --timeline both --context 33792
    TT_VISIBLE_DEVICES= python -m kernel_size --program timing --kcb 48 --rows 2 --mlp r1 --timeline on
    ... [--fabric ring]   (the engine's --fabric ring: the hubs' ring mode, RESIDENT_FABRIC_RING=1, mlp_hub.cpp kRing, and their wrap
                           connections; tt/engine/engine_fabric.py)

--program fed (P1 R7, calibrated on the device's TT_FATAL): the engine's resident-mtp pair (r7_engine.fed_pair, the engine's environment,
engine_resident.resident_env) on the fake mesh, and every chip's program sized as tt-metal sizes it before a launch (program.cpp:3794-3874):
the unique runtime args (the largest kernel group's sum of its kernels' largest per-core counts, 16 B aligned) + the common runtime args +
the semaphores ((largest id + 1) x 16 B) + the CB configs (16 B a slot up to the largest CB index of a group) + the kernel text (the largest
group's sum of its binaries' loader sizes, each 16 B aligned: dispatch.cpp:155-360, 613-675), against the kernel config buffer at --kcb
(70,688 B + KCB KB). A binary's size is the loader's: the ELF's loadable segments rounded to words (tt_elffile.cpp:440-551,
tt_memory.cpp:62-110), not a sum of sections. Reproduces smoke-r7spl-mtp's TT_FATAL (d0c902db: 111,792 B at KCB 40).

Exact for a config whose generated chlkc_descriptors.h (the CBs' formats) a JIT-cache variant of the same kernel already has (the
cache's newest variant of the kernel is the template; the HC CBs' formats only change code size when they change). The device defines
not known on the CPU (PCIe core) only reach the data-movement firmware paths. Reproduces the cached D1 build exactly
(trisc0/1/2 23508/23172/18544, ncrisc 11104; 2026-12-02).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("RESIDENT_MODEL", "flashnext")
# (tt/tools/paths.py's defaults and overrides: STRATA_TT_METAL, STRATA_DATA)
TM = Path(os.environ.get("STRATA_TT_METAL") or HERE.parents[2] / "strata-deps" / "tt-metal")
JIT = Path(os.environ.get("STRATA_DATA") or HERE.parents[2] / "strata-data") / "tt-cache" / "jit-cache"
GPP = TM / "runtime/sfpi/compiler/bin/riscv-tt-elf-g++"
SIZE = TM / "runtime/sfpi/compiler/bin/riscv-tt-elf-size"
READELF = TM / "runtime/sfpi/compiler/bin/riscv-tt-elf-readelf"
CONFIG_BUFFER = 70688                       # Blackhole: MEM_MAP_END 41888 (dev_mem_map.h) .. + 69 KB aligned (bh_hal_tensix.cpp:44,71)
CONFIG_BUFFER += int(os.environ.get("RESIDENT_KCB_EXTRA_KB", "0")) * 1024  # (the mesh opened with N KB less worker L1: common.py)
NON_TEXT = 928 + 256 + 1024                 # the D1 TT_FATAL's runtime args, semaphores, CB configs (the streamer cores, 2026-12-02)
KCB_BASE = 70688                            # the kernel config buffer at KCB 0 (KCB 40: 111,648 B, smoke-r7spl-mtp's TT_FATAL)
# The resident's persistent L1 against the prefill's programs (docs/tt/moe-balance-plan.md §10). Main's l1_pack arena is 67,264 B
# (16,816 words) a model. Measured with a balloon of N KB more persistent L1 after the resident's build (probes/p1/l1edge-v4, queue209,
# the d20 balloon): the serving config (--prefill-ple every) starts with 32 KB and clashes at 40 KB, 832 B short in our slab QSA hook's
# program (tt/slab/qsa.py:176; the shortfall grows 1:1 with N up to 64 KB), so its edge is 40,128 B; the demo-PLE config (resident-mtp
# with the demo's prefill) clashes at 40 KB 2,112 B short in the demo's PLE gate (ple.py:1422; d17's +37.6 KB arena failed there): 38,848
# B. A change may add PERSISTENT_L1_BUDGET = the serving edge less max(8 KB, 20%); tt/tests/test_resident_l1.py fails past it, and
# --program fed / r6 print each model's arena against it.
ARENA_MAIN_BYTES = 67264
L1_EDGE_EVERY, L1_EDGE_DEMO_PLE = 40128, 38848
PERSISTENT_L1_BUDGET = L1_EDGE_EVERY - max(8192, L1_EDGE_EVERY // 5)   # 31,936


def persistent_l1(model) -> int | None:
    """a model's l1_pack arena, bytes a bank (None without the arena)"""
    t = getattr(model, "arena_t", None)
    return None if t is None else int(t.shape[-1]) * 4


def persistent_l1_line(name: str, arena: int) -> str:
    grow = arena - ARENA_MAIN_BYTES
    over = " OVER the budget (tt/tests/test_resident_l1.py)" if grow > PERSISTENT_L1_BUDGET else ""
    return (f"persistent-L1 {name}: arena {arena:,} B a bank, main's {ARENA_MAIN_BYTES:,} {grow:+,} B; budget {PERSISTENT_L1_BUDGET:,} B "
            f"(the serving edge {L1_EDGE_EVERY:,} less max(8 KB, 20%); demo-PLE edge {L1_EDGE_DEMO_PLE:,}; moe-balance-plan.md §10){over}")
L1_ALIGN = 16                               # Blackhole's L1 alignment (bh_hal.cpp:384, noc_parameters.h:375-387)

COMMON = ("-std=c++17 -ftt-nttp -ftt-constinit -ftt-consteval -ftt-no-dyninit -flto=1 -flto-partition=one -ffast-math "
          "-fno-finite-math-only -fsigned-zeros -fno-associative-math -fno-exceptions -fno-rtti -fno-use-cxa-atexit").split()
CFLAGS = ("-MMD -Wall -Werror -Wno-error=deprecated-declarations -Wno-error=multistatement-macros -Wno-error=parentheses "
          "-Wno-error=unused-but-set-variable -Wno-unused-variable -Wno-unused-function --param=min-pagesize=0").split()
DEVICE_DEFINES = ["NUM_DRAM_BANKS=8", "NUM_L1_BANKS=110", "LOG_BASE_2_OF_NUM_DRAM_BANKS=3", "IS_NOT_POW2_NUM_L1_BANKS=1",
                  "PCIE_NOC_X=19", "PCIE_NOC_Y=24", "TENSIX_FIRMWARE", "LOCAL_MEM_EN=0", "PROGRAMMABLE_CORE_TYPE=0", "ARCH_BLACKHOLE",
                  "DISPATCH_MESSAGE_ADDR=0", "KERNEL_BUILD"]
BH_INCLUDES = ["tt_metal/hw/ckernels/blackhole/metal/common", "tt_metal/hw/ckernels/blackhole/metal/llk_io", "tt_metal/hw/inc/internal/tt-1xx",
               "tt_metal/hw/inc/internal/tt-1xx/blackhole", "tt_metal/hw/inc/internal/tt-1xx/blackhole/blackhole_defines",
               "tt_metal/hw/inc/internal/tt-1xx/blackhole/noc", "tt_metal/tt-llk/tt_llk_blackhole/common/inc",
               "tt_metal/tt-llk/tt_llk_blackhole/llk_lib", "tt_metal/tt-llk/tt_llk_blackhole/llk_lib/hal"]
SECTIONS = (".text", ".data", ".rodata", ".init", ".sdata", ".srodata")


def includes(compute: bool) -> list:
    out = ["-I.", "-I..", f"-I{TM}/", f"-I{TM}/ttnn", f"-I{TM}/ttnn/cpp", f"-I{TM}/tt_metal/hw/inc", f"-I{TM}/tt_metal/tt-llk/common",
           f"-I{TM}/tt_metal/tt-llk/tools/include", f"-I{TM}/tt_metal/hostdevcommon/api", f"-I{TM}/tt_metal/api/"]
    if compute:
        out.append(f"-I{TM}/runtime/sfpi/include")
    inc = BH_INCLUDES + (["tt_metal/hw/ckernels/blackhole/metal/llk_api", "tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu"]
                         if compute else [])
    return out + [f"-I{TM}/{i}" for i in inc + ["tt_metal/hw/firmware/src/tt-1xx"]]


def build_key() -> str | None:
    """(P1 R7) the device build whose firmware and JIT cache the kernels belong to: RESIDENT_KS_BUILD_KEY, else the newest JIT cache
    (jit-cache/tt-metal-cache<key>/kernels) whose firmware the tt-metal tree holds (tt_metal/pre-compiled/<key>: the firmware a kernel
    links against, --just-symbols — its text end and globals; the R2 tool took the newest firmware of any build)"""
    key = os.environ.get("RESIDENT_KS_BUILD_KEY")
    if key:
        return key
    cands = [d for d in JIT.glob("tt-metal-cache*/kernels") if (TM / "tt_metal" / "pre-compiled" / d.parent.name[len("tt-metal-cache"):]).is_dir()]
    return max(cands, key=lambda d: d.stat().st_mtime).parent.name[len("tt-metal-cache"):] if cands else None


def firmware(proc: str) -> Path:
    key = build_key()
    fw = TM / "tt_metal" / "pre-compiled" / str(key) / proc / f"{proc}_weakened.elf"
    return fw if key and fw.exists() else newest(f"*/firmware/{proc}/{proc}_weakened.elf")


def newest(pattern: str, named: dict | None = None) -> Path:
    """the JIT cache's newest file matching pattern (the build_key's cache first); with named, of the variant whose named args agree with
    them on the most names (the main and the draft model agree on MATCH_ARGS, and their CB formats differ: P1 R7, 12 B of the main's
    math thread), newest first among equals; at least on MATCH_ARGS"""
    key = build_key()
    cands = sorted(JIT.glob(f"tt-metal-cache{key}/" + pattern.split("/", 1)[1]), key=lambda p: p.stat().st_mtime) if key else []
    cands = cands or sorted(JIT.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not cands:
        raise FileNotFoundError(f"nothing in the JIT cache matches {pattern} (run any device build of the kernel once)")
    if named:
        def args(c):
            f = c.parent / "named_args_generated.h"
            return {k: int(v) for k, v in re.findall(r"constexpr uint32_t (\w+) = (\d+);", f.read_text())} if f.exists() else {}
        want = {k: int(v) for k, v in named.items()}
        ok = [c for c in cands if all(args(c).get(k, -1) == want[k] for k in MATCH_ARGS if k in want)]
        if ok:
            return max(reversed(ok), key=lambda c: sum(args(c).get(k, -1) == v for k, v in want.items()))
    return cands[-1]


MATCH_ARGS = ("hc", "moe", "moe_shared", "moe_router", "groups", "rows_mode", "proj_fidelity", "gdn_out_sigmoid")


def text_bytes(elf: Path) -> int:
    """the sum of the loadable sections (the R2 measure; it misses the gaps between them: packed_bytes is the loader's size)"""
    out = subprocess.run([str(SIZE), "-A", str(elf)], capture_output=True, text=True, check=True).stdout
    return sum(int(f[1]) for f in (line.split() for line in out.splitlines()) if len(f) >= 2 and f[0] in SECTIONS)


def packed_bytes(elf: Path) -> int:
    """a kernel binary's size in the kernel config buffer, as tt-metal's loader packs it: every PT_LOAD segment's file bytes rounded up to
    a word (tt_elffile.cpp:440-500), less the .segments section's trims (:356-400, 541-551), concatenated (tt_memory.cpp:62-110:
    get_packed_size)"""
    import struct
    b = Path(elf).read_bytes()
    assert b[:4] == b"\x7fELF" and b[4] == 1, f"{elf}: not an ELF32"
    phoff, shoff = struct.unpack_from("<II", b, 28)
    phentsize, phnum, shentsize, shnum, shstrndx = struct.unpack_from("<HHHHH", b, 42)
    segs = []
    for i in range(phnum):
        p_type, _, vaddr, _, filesz, _, _, _ = struct.unpack_from("<8I", b, phoff + i * phentsize)
        if p_type == 1:  # PT_LOAD
            segs.append([vaddr, (filesz + 3) // 4])
    shs = [struct.unpack_from("<10I", b, shoff + i * shentsize) for i in range(shnum)]
    stro = shs[shstrndx][4]
    name = lambda off: b[stro + off: b.index(b"\0", stro + off)].decode()  # noqa: E731
    info = next((struct.unpack_from(f"<{s_[5] // 4}I", b, s_[4]) for s_ in shs if name(s_[0]) == ".segments"), ())
    for ix in range(len(info) // 3 * 3 - 3, -1, -3):  # (vma, start, limit) triples, the last segment first
        vma, start = info[ix], info[ix + 1]
        seg = next(sg for sg in reversed(segs) if sg[0] == vma)
        seg[1] -= (start - vma) // 4
        seg[0] = start
    return 4 * sum(w for _, w in segs)


def write_generated(d: Path, named: list, defines: list, compute: bool):
    named = sorted((str(k), int(v)) for k, v in named)
    (d / "named_args_generated.h").write_text("#pragma once\n#include \"experimental/blaze_rt_arg.h\"\n\nnamespace blaze_ct_args {\n" + "".join(
        f"    static constexpr uint32_t {k} = {v};\n" for k, v in named) + "}\n")
    (d / "named_ct_arg_map_generated.h").write_text("// AUTO-GENERATED -- do not edit.\n#pragma once\n\n#define KERNEL_COMPILE_TIME_ARG_MAP " +
                                                    ",".join(f'{{"{k}",{v}}}' for k, v in named) + "\n")
    if compute:
        (d / "defines_generated.h").write_text("#pragma once\n" + "".join(f"#define {k} {v}\n" for k, v in defines) + "#define NOC_MODE 0\n")


def build(kernel: dict, work: Path) -> dict:
    """kernel: src, ct, named, defines, kind ('compute' | 'brisc' | 'ncrisc'), noc, opt. Returns {processor: text bytes}."""
    src, compute = kernel["src"], kernel["kind"] == "compute"
    name = Path(src).stem
    d = work / name
    d.mkdir(parents=True, exist_ok=True)
    tmpl = newest(f"*/kernels/{name}/*/chlkc_descriptors.h", dict(kernel["named"]))
    (d / "chlkc_descriptors.h").write_text(tmpl.read_text())
    write_generated(d, kernel["named"], kernel["defines"], compute)
    cta = ["-DKERNEL_COMPILE_TIME_ARGS=" + ",".join(str(v) for v in kernel["ct"]), "-include", "named_ct_arg_map_generated.h"]
    out = {}
    procs = [("trisc0", "TRISC_UNPACK", "UCK_CHLKC_UNPACK"), ("trisc1", "TRISC_MATH", "UCK_CHLKC_MATH"),
             ("trisc2", "TRISC_PACK", "UCK_CHLKC_PACK")] if compute else [(kernel["kind"], None, None)]
    for t, (proc, thread, uck) in enumerate(procs):
        pd = d / proc
        pd.mkdir(exist_ok=True)
        if compute:
            for th, f in (("TRISC_UNPACK", "unpack"), ("TRISC_MATH", "math"), ("TRISC_PACK", "pack"), ("TRISC_ISOLATE_SFPU", "isolate_sfpu")):
                (d / f"chlkc_{f}.cpp").write_text(f'#define {th}\n#include "defines_generated.h"\n#include "named_args_generated.h"\n'
                                                  f'void kernel_main();\n#include "{src}"\n')
            defs = DEVICE_DEFINES + [f"PROCESSOR_INDEX={t + 2}", uck, f"COMPILE_FOR_TRISC={t}"]
            flags = ["-mcpu=tt-bh-tensix"]
            srcf, objs = "trisck.cc", [f"{TM}/runtime/hw/lib/blackhole/substitutes.o"]
            ld = f"kernel_trisc{t}.ld"
        else:
            (d / "kernel_includes.hpp").write_text(f'#include "named_args_generated.h"\nvoid kernel_main();\n#include "{src}"\n')
            brisc = proc == "brisc"
            defs = DEVICE_DEFINES + [f"PROCESSOR_INDEX={0 if brisc else 1}", "COMPILE_FOR_BRISC" if brisc else "COMPILE_FOR_NCRISC"]
            defs += [f"{k}={v}" for k, v in kernel["defines"]] + [f"NOC_INDEX={kernel['noc']}", "NOC_MODE=0"]
            flags = ["-mcpu=tt-bh", "-fno-tree-loop-distribute-patterns"]
            srcf = f"{proc}k.cc"
            objs = ([f"{TM}/runtime/hw/lib/blackhole/noc.o"] if brisc else []) + [f"{TM}/runtime/hw/lib/blackhole/substitutes.o"]
            ld = f"kernel_{proc}.ld"
        opt = f"-{kernel['opt']}"
        fw = firmware(proc)
        cc = [str(GPP), opt, *COMMON, *flags, *CFLAGS, *[f"-D{x}" for x in defs], *cta, *includes(compute), "-c", "-o", f"{proc}k.o",
              f"{TM}/tt_metal/hw/firmware/src/tt-1xx/{srcf}"]
        r = subprocess.run(cc, cwd=pd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"{name} {proc}: compile failed:\n" + "\n".join(r.stderr.splitlines()[-15:]))
        lk = [str(GPP), opt, *COMMON, *flags, "-Wl,-z,max-page-size=16", "-Wl,-z,common-page-size=16", "-nostartfiles",
              "-Wno-stringop-overflow", f"-T{TM}/runtime/hw/toolchain/blackhole/{ld}", "-Wl,--emit-relocs", f"-Wl,--just-symbols={fw}",
              *objs, f"{proc}k.o", "-o", f"{proc}.elf"]
        r = subprocess.run(lk, cwd=pd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"{name} {proc}: link failed:\n" + "\n".join(r.stderr.splitlines()[-15:]))
        out[proc] = packed_bytes(pd / f"{proc}.elf")
        bad = reloc_unmatched(pd / f"{proc}.elf")
        if bad:
            raise RuntimeError(f"{name} {proc}: tt-metal's loader would reject it (tt_elffile.cpp:955), unmatched relocations {bad[:4]}")
    return out


def reloc_unmatched(elf: Path) -> list:
    """tt-metal's loader's pairing of a kernel's absolute HI20 / LO12 relocations (tt_elffile.cpp:900-955: each LO12 takes the nearest
    earlier HI20 of its symbol; a HI20 left without a LO12 is an error — r72v3-s5: a hoisted lui placed after its addi): the unmatched
    ones, [(kind, offset, symbol)]"""
    import re
    out = subprocess.run([str(READELF), "-r", "-W", str(elf)], capture_output=True, text=True).stdout
    sec, his, los = None, [], []
    for line in out.splitlines():
        m = re.match(r"Relocation section '([^']+)'", line)
        if m:
            sec = m.group(1)
            continue
        f = line.split()
        if sec != ".rela.text" or len(f) < 5 or not re.match(r"^[0-9a-f]+$", f[0]):
            continue
        if f[2] == "R_RISCV_HI20":
            his.append((int(f[0], 16), f[4]))
        elif f[2] in ("R_RISCV_LO12_I", "R_RISCV_LO12_S"):
            los.append((int(f[0], 16), f[4]))
    his.sort()
    used = {h: 0 for h in his}
    bad = []
    for off, sym in los:
        cand = [h for h in his if h[0] < off and h[1] == sym]
        if cand:
            used[cand[-1]] += 1
        else:
            bad.append(("LO12", hex(off), sym))
    return bad + [("HI20", hex(o), sym) for (o, sym), n in used.items() if n == 0]


def program_kernel(kd) -> dict:
    """one KernelDescriptor of chip 0's program as build() takes it"""
    if type(kd.config).__name__ == "ComputeConfigDescriptor":
        kind = "compute"
    else:
        kind = "brisc" if "RISCV_0" in str(kd.config.processor) else "ncrisc"
    opt = kd.opt_level.name if getattr(kd, "opt_level", None) is not None else ("O3" if kind == "compute" else "O2")
    noc = 0
    if kind != "compute":
        noc = 0 if "RISCV_0" in str(kd.config.noc) else 1
    return dict(src=str(kd.kernel_source), ct=list(kd.compile_time_args), named=[tuple(x) for x in kd.named_compile_time_args],
                defines=[tuple(x) for x in kd.defines], kind=kind, noc=noc, opt=opt)


def streamer_kernels(model) -> list:
    """chip 0's streamer reader / writer / compute (the program's kernels 0, 1, 2) as build() takes them"""
    pd = model.mesh_pds[0].programs[0]
    return [program_kernel(pd.kernels[k]) for k in range(3)]


# (tt-strata P1 R4) the other core groups of the program, by kernel source and define: each core's kernels share its kernel config
# buffer (the TT_FATAL sizes the program's buffer by its largest group, program.cpp:3861-3874)
CORE_GROUPS = {
    "hub": (("mlp_hub.cpp", None), ("hub_compute.cpp", None)),
    "gdn_head": (("gdn_head_reader.cpp", None), ("gdn_head_writer.cpp", None), ("gdn_head_compute.cpp", None)),
    "gdn_chunk": (("gdn_chunk_reader.cpp", None), ("gdn_chunk_writer.cpp", None), ("gdn_chunk_compute.cpp", None)),
    "attn_chunk": (("attn_worker_reader.cpp", None), ("attn_worker_writer.cpp", None), ("attn_worker_compute.cpp", "ATTN_CHUNK_CORE")),
    "attn_tail": (("attn_worker_reader.cpp", None), ("attn_worker_writer.cpp", None), ("attn_worker_compute.cpp", "ATTN_TAIL_CORE")),
    "attn_leader": (("attn_leader_reader.cpp", None), ("attn_leader_writer.cpp", None), ("attn_leader_compute.cpp", None)),
}


def group_kernels(model, group: str) -> list:
    pd = model.mesh_pds[0].programs[0]
    out = []
    for src, define in CORE_GROUPS[group]:
        for kd in pd.kernels:
            if Path(str(kd.kernel_source)).name == src and (define is None or define in [d[0] for d in kd.defines]):
                out.append(program_kernel(kd))
                break
    return out


# ---- (P1 R7) the program's size as tt-metal checks it before a launch (program.cpp:3794-3874) ----
def _align(n: int, a: int = L1_ALIGN) -> int:
    return -(-n // a) * a


def _cores(crs) -> list:
    return [(x, y) for r in crs.ranges() for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1)]


def _rta_count(kd, x: int, y: int) -> int:
    """a kernel's runtime args on core (x, y); a core it has none for: 0 (the descriptor keeps (core, args) pairs)"""
    try:
        return len(kd.runtime_args[x][y])
    except IndexError:
        return 0


def describe(pd) -> dict:
    """what tt-metal sizes of one chip's ProgramDescriptor, as plain data (JSON): per kernel its build (program_kernel), cores, runtime
    args per core and common runtime args; per CB its indices and cores; the TENSIX semaphore ids"""
    ks = []
    for kd in pd.kernels:
        cores = _cores(kd.core_ranges)
        ks.append(dict(program_kernel(kd), cores=cores, rta=[_rta_count(kd, x, y) for x, y in cores], crta=len(kd.common_runtime_args)))
    cbs = [dict(indices=[f.buffer_index for f in cb.format_descriptors], cores=_cores(cb.core_ranges)) for cb in pd.cbs]
    sems = [sm.id for sm in pd.semaphores if "WORKER" in str(sm.core_type).upper()]
    return dict(kernels=ks, cbs=cbs, semaphores=sems)


def kernel_groups(desc: dict) -> dict:
    """tt-metal's kernel groups of a program: the cores that run the same kernels ({kernel indices: cores})"""
    on = {}
    for i, k in enumerate(desc["kernels"]):
        for c in k["cores"]:
            on.setdefault(tuple(c), []).append(i)
    out = {}
    for c, ks in on.items():
        out.setdefault(tuple(sorted(ks)), []).append(c)
    return out


def program_size(desc: dict, text_of, text_groups=None) -> dict:
    """one chip's program (describe()) as tt-metal sizes it: runtime args (each group: the sum of its kernels' largest per-core count,
    16 B aligned; the largest group: configure_rta_offsets_for_kernel_groups, dispatch.cpp:155-212) + common runtime args (each group: its
    kernels' counts, each 16 B aligned: :214-262) + semaphores ((largest TENSIX id + 1) x 16 B: :295-312) + CB configs (each group: 16 B
    a slot up to its largest local CB index: :315-342) + kernel text (each group: its binaries' loader sizes, each 16 B aligned:
    :613-675), the largest of each (program.cpp:3794-3874). text_of(kernel) -> {processor: bytes}; text_groups: the kernel sources whose
    groups are compiled (None: all; the others' text left out, `text_partial`)."""
    kernels = desc["kernels"]
    rta = crta = cbs = text = 0
    text_group = rta_group = None
    for ks, cores in kernel_groups(desc).items():
        cs = set(cores)
        g_rta = _align(sum(4 * max((n for c, n in zip(kernels[k]["cores"], kernels[k]["rta"]) if tuple(c) in cs), default=0)
                           for k in ks))
        g_crta = sum(_align(4 * kernels[k]["crta"]) for k in ks)
        idx = [i for cb in desc["cbs"] if cs & {tuple(c) for c in cb["cores"]} for i in cb["indices"]]
        g_cbs = 16 * (max(idx) + 1) if idx else 0
        names = [Path(kernels[k]["src"]).name for k in ks]
        if g_rta > rta:
            rta, rta_group = g_rta, names
        crta, cbs = max(crta, g_crta), max(cbs, g_cbs)
        if text_groups is None or any(n in text_groups for n in names):
            sizes = {}
            for k, n in zip(ks, names):
                sizes.update({f"{p}:{n}": v for p, v in text_of(kernels[k]).items()})
            g_text = sum(_align(v) for v in sizes.values())
            if g_text > text:
                text, text_group = g_text, dict(kernels=names, cores=len(cores), sizes=sizes)
    sems = 16 * (max(desc["semaphores"]) + 1) if desc["semaphores"] else 0
    total = rta + crta + sems + _align(cbs) + text
    return dict(runtime_args=rta + crta, unique_rta=rta, common_rta=crta, rta_group=rta_group, semaphores=sems, circular_buffers=cbs,
                kernel_text=text, total=total, text_group=text_group, groups=len(kernel_groups(desc)), text_partial=text_groups is not None)


def build_cached(kernel: dict, work: Path, cache: Path) -> dict:
    """build() once per (kernel, its sources, the tree, the build key): the result kept under cache"""
    import hashlib
    kernel = {k: kernel[k] for k in ("src", "ct", "named", "defines", "kind", "noc", "opt")}
    h = hashlib.sha256(json.dumps([kernel, str(TM), build_key()], sort_keys=True, default=str).encode())
    tmpl = newest(f"*/kernels/{Path(kernel['src']).stem}/*/chlkc_descriptors.h", dict(kernel["named"]))  # (build()'s template: its CB formats)
    h.update(tmpl.read_bytes())
    kdir = Path(kernel["src"]).parent
    for f in [Path(kernel["src"])] + sorted(list(kdir.glob("*.hpp")) + list(kdir.glob("*.h"))):  # (the source and the headers)
        h.update(f.name.encode() + f.read_bytes())
    f = cache / f"{h.hexdigest()[:24]}.json"
    if f.exists():
        return json.loads(f.read_text())
    out = build(kernel, work / h.hexdigest()[:12])
    cache.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    return out


def _fake_inputs(mesh, C: int, layers: int, pack: str, tier: str, log=print):
    """the engine models' inputs on the fake mesh: the pack's weights, the demo's tensors (routed experts, QSA caches of `C` rows: the
    layer ones and the MTP layer's) as zeroed fakes of their layouts"""
    import ttnn
    import flashnext as F
    import fn_moe as M
    from r3_check import router_inputs
    from r6_engine import qsa_layers
    from qwen36_resident.model import Dims
    d = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x, vocab=F.VOCAB)
    src = F.PackSource(pack, tier)
    loaded = F.load_model(src, d, layers=layers, vocab=F.VOCAB, log=log)
    moe = router_inputs(mesh, loaded["lays"], M.live_ring_order(mesh), None)  # (the engine reads the demo's BF4 tensors: this layout)
    dram = ttnn.DRAM_MEMORY_CONFIG
    qsa = lambda: (ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, C, 512]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, dram),  # noqa: E731
                   ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, C // 4 + 32, 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram),
                   ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram))
    return d, src, loaded, moe, [qsa() for _ in qsa_layers(layers)], qsa()


def fed_pair_fake(mesh, C: int, layers: int, pack: str, tier: str, log=print):
    """the engine's resident-mtp pair (r7_engine.fed_pair, as ResidentSpecDecode._build calls it) on the fake mesh, with the T_E and
    embedding tables"""
    import fn_mtp
    import r7_engine
    d, src, loaded, moe, qsa_ext, mtp_qsa = _fake_inputs(mesh, C, layers, pack, tier, log)
    fw = fn_mtp.fusion_weights(fn_mtp.MtpSource())
    te_q = fn_mtp.quarter_table(mesh, fn_mtp.te_table(src, fw, tier, log=log))
    emb_q = fn_mtp.quarter_table(mesh, fn_mtp.embed_table(src))
    main, _, draft = r7_engine.fed_pair(mesh, d, src, loaded, moe, qsa_ext, mtp_qsa, C, te_q, emb_q, lambda mw: None, layers)
    return main, draft


def r6_fake(mesh, C: int, layers: int, pack: str, tier: str, log=print):
    """the engine's R6 model (r6_engine.r6_model, as ResidentDecode._build calls it) on the fake mesh"""
    import r6_engine
    d, _, loaded, moe, qsa_ext, _ = _fake_inputs(mesh, C, layers, pack, tier, log)
    return r6_engine.r6_model(mesh, d, loaded, moe, qsa_ext, C, layers)[0]


def tpot_variants(rows: str, timeline: str) -> list:
    """--program tpot's models: [(rows, timeline)] for --rows "1,2" and --timeline off | on | both"""
    ts = {"off": (False,), "on": (True,), "both": (False, True)}[timeline]
    out = [(int(r), t) for r in str(rows).split(",") for t in ts]
    assert out and all(r in (1, 2) for r, _ in out), f"--rows {rows}: 1 and / or 2"
    return out


def tpot_fake(mesh, variants: list, layers: int, pack: str, tier: str, max_pos: int) -> dict:
    """r2_check tpot's models (r5_model: the pack's weights, the routed experts zeroed; rows 2 the verify of 2 rows) on the fake mesh, one
    per (rows, timeline) of variants, the pack loaded once: {"tpot-r<rows>[-ts]": model}"""
    import r2_check
    import flashnext as F
    out, loaded = {}, None
    start = (mesh.dram_next, getattr(mesh, "l1_low", None))
    for rows, timeline in variants:
        # (each model as its own process builds it: the fake allocators from the start — four models' routed experts would pass 4 GB of
        # a bank's addresses, which a 32-bit runtime arg cannot hold)
        mesh.dram_next = start[0]
        if start[1] is None:
            mesh.__dict__.pop("l1_low", None)
        else:
            mesh.l1_low = start[1]
        ns = argparse.Namespace(pack=pack, tier=tier, n_layers=layers, vocab=F.VOCAB, start_pos=0, max_pos=max_pos, timeline=timeline, fake=True)
        m, _, loaded = r2_check.r5_model(mesh, ns, loaded=loaded, fake_routed=True, verify=rows == 2)
        out[f"tpot-r{rows}" + ("-ts" if timeline else "")] = m
    return out


def timing_fake(mesh, variants: list, layers: int, mlp: str) -> dict:
    """r2_check timing's skeletons (timing_model: random weights, random GRs; --mlp r1 or the MoE skeleton "shared"; rows 2 the verify of
    2 rows, which needs r1) on the fake mesh, one per (rows, timeline), with r2_check timing's defaults (--gr-copies 4, --E 8, --copies 2,
    --max-pos 256): {"timing-r<rows>-<mlp>[-ts]": model}"""
    import r2_check
    out = {}
    start = (mesh.dram_next, getattr(mesh, "l1_low", None))
    for rows, timeline in variants:
        assert rows == 1 or mlp == "r1", "timing --rows 2 needs --mlp r1 (r2_check timing)"
        mesh.dram_next = start[0]
        if start[1] is None:
            mesh.__dict__.pop("l1_low", None)
        else:
            mesh.l1_low = start[1]
        ns = argparse.Namespace(n_layers=layers, gr_copies=4, E=8, copies=2, timeline=timeline, start_pos=0, max_pos=256, loads="")
        m, _, _ = r2_check.timing_model(mesh, ns, True, mlp, verify=2 if rows == 2 else 0)
        out[f"timing-r{rows}-{mlp}" + ("-ts" if timeline else "")] = m
    return out


def program_env(program: str, kcb: int, fabric: str = "line") -> dict:
    """The environment a --program model is built in (before the resident is imported: model.py reads it at import). fed / r6: the engine's
    (engine_resident.resident_env for --decode resident-mtp / resident with the engine's --fabric); tpot and timing: the lead's tpot and timing
    runs' (probes/p1/ring2/ring-phase2a.sh BASE), their hubs on the ring with --fabric ring (RESIDENT_FABRIC_RING, as e0_bringup.open_mesh opens)"""
    sys.path.insert(0, str(HERE.parent / "engine"))
    import engine_resident
    if program in ("fed", "r6"):
        env = engine_resident.resident_env(kcb, {}, mode="resident-mtp" if program == "fed" else "resident", fabric=fabric)
    else:
        env = dict(RESIDENT_MODEL="flashnext", RESIDENT_QSA_INPLACE="1", RESIDENT_SIZE_OS="0", RESIDENT_GDN_TS="1", RESIDENT_QSA_DEBUG="0",
                   RESIDENT_FABRIC_RING="1" if fabric == "ring" else "0")
    return dict(env, RESIDENT_KCB_EXTRA_KB=str(kcb))


def program_main(ns) -> int:
    """--program fed | r6 | tpot | timing: every chip's program of the engine's resident-mtp pair, of its R6 model, of r2_check tpot's
    model or of r2_check timing's skeleton (--rows, --timeline; timing: --mlp), against the kernel config buffer at --kcb"""
    import tempfile
    budget = KCB_BASE + ns.kcb * 1024
    work = Path(ns.keep or tempfile.mkdtemp(prefix="kernel-size-"))
    cache = Path(ns.cache) if ns.cache else work / "cache"
    if ns.desc:  # (the programs described by an earlier run: no model build)
        progs = json.loads(Path(ns.desc).read_text())
    else:
        os.environ.update(program_env(ns.program, ns.kcb, getattr(ns, "fabric", "line")))
        import r2_check
        import fake_mesh
        r2_check.cpu_quantize_everywhere()
        log = lambda m: print(m, flush=True)  # noqa: E731
        desc = lambda m: [describe(p) for mpd in m.mesh_pds for p in mpd.programs]  # noqa: E731
        arenas = {}  # (fed, r6: each model's l1_pack arena, the persistent L1: persistent_l1_line)
        with fake_mesh.fake_ttnn(ns.grid_x) as mesh:
            if ns.program == "fed":
                main_, draft = fed_pair_fake(mesh, ns.context, ns.layers, ns.pack, ns.tier, log=log)
                progs = {"main": desc(main_), "draft": desc(draft)}
                arenas = {"main": persistent_l1(main_), "draft": persistent_l1(draft)}
            elif ns.program == "r6":
                r6m = r6_fake(mesh, ns.context, ns.layers, ns.pack, ns.tier, log=log)
                progs = {"main": desc(r6m)}
                arenas = {"main": persistent_l1(r6m)}
            elif ns.program == "tpot":
                variants = tpot_variants(ns.rows, ns.timeline)
                progs = {k: desc(m) for k, m in tpot_fake(mesh, variants, ns.layers, ns.pack, ns.tier, ns.context).items()}
            else:
                variants = tpot_variants(ns.rows, ns.timeline)
                progs = {k: desc(m) for k, m in timing_fake(mesh, variants, ns.layers, ns.mlp).items()}
        for name, arena in arenas.items():
            if arena is not None:
                print(persistent_l1_line(name, arena), flush=True)
        work.mkdir(parents=True, exist_ok=True)
        (work / "programs.json").write_text(json.dumps(progs))
        print(f"program-size: the programs described in {work / 'programs.json'} (--desc)", flush=True)
    rows = []
    text_groups = None if ns.groups == "all" else set(ns.groups.split(","))
    for tree in [None] + [Path(a).resolve() for a in (ns.alt_kernels or [])]:
        for name, descs in progs.items():
            for chip, desc in enumerate(descs):
                if (ns.models and name not in ns.models.split(",")) or (ns.chips and str(chip) not in ns.chips.split(",")):
                    continue

                def text_of(k, tree=tree):
                    if tree is not None:  # (the same programs, another tree's kernel sources: a kernel-only variant)
                        k = dict(k, src=str(tree / Path(k["src"]).name))
                    return build_cached(k, work, cache)
                r = program_size(desc, text_of, text_groups)
                r.update(model=name, chip=chip, kernels=str(tree or Path(desc["kernels"][0]["src"]).parent), kcb=ns.kcb, budget=budget,
                         margin=budget - r["total"], fabric=getattr(ns, "fabric", "line"))
                rows.append(r)
                print("program-size " + json.dumps({k: v for k, v in r.items() if k != "text_group"}), flush=True)
                print("  text group " + json.dumps(r["text_group"]), flush=True)
    worst = max(rows, key=lambda r: r["total"])
    print(f"program-size worst: {worst['model']} chip {worst['chip']} {worst['total']} B of {budget} B (KCB {ns.kcb}), margin {worst['margin']} B",
          flush=True)
    if ns.out:
        Path(ns.out).write_text(json.dumps(rows, indent=1) + "\n")
    return 0 if all(r["margin"] >= 0 for r in rows) else 1


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--program" in argv:
        ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
        ap.add_argument("--program", choices=("fed", "r6", "tpot", "timing"), required=True,
                        help="fed: the resident-mtp pair (KCB 40 in serving); r6: the R6 model (KCB 32); tpot: r2_check tpot's model (KCB 48); "
                             "timing: r2_check timing's skeleton (KCB 48)")
        ap.add_argument("--kcb", type=int, default=40, help="the extra kernel config buffer KB (the run-config's --resident-kcb-kb)")
        ap.add_argument("--context", type=int, default=131072, help="the allocated context (the demo's QSA caches' rows; tpot: its max_pos)")
        ap.add_argument("--rows", default="1", help="tpot, timing: the rows of its models, e.g. 1,2 (2: the verify step)")
        ap.add_argument("--timeline", default="off", choices=("off", "on", "both"), help="tpot, timing: the timeline build (named arg ts)")
        ap.add_argument("--mlp", default="r1", choices=("r1", "shared"), help="timing: r2_check timing --mlp (2 rows: r1)")
        ap.add_argument("--layers", type=int, default=48)
        ap.add_argument("--pack", default="/home/ttuser/experiments/strata/strata-data/packs/ista-qwen3.8-flash-next-gsq-rco")
        ap.add_argument("--tier", default="Q2_0")
        ap.add_argument("--grid-x", type=int, default=11)
        ap.add_argument("--groups", default="all", help="all (exact), or the kernel sources whose groups are compiled (a partial text)")
        ap.add_argument("--alt-kernels", action="append", help="also size the same programs with another tree's kernel sources")
        ap.add_argument("--keep", help="build directory to keep")
        ap.add_argument("--cache", help="the builds' cache directory (default: under the build directory)")
        ap.add_argument("--desc", help="the programs.json of an earlier run (its model build skipped)")
        ap.add_argument("--models", help="only these models (main, draft; default both)")
        ap.add_argument("--chips", help="only these chips (default all)")
        ap.add_argument("--fabric", choices=("line", "ring"), default="line",
                        help="the engine's --fabric (tt/engine/engine_fabric.py): ring builds the hubs' ring mode (RESIDENT_FABRIC_RING=1, "
                             "mlp_hub.cpp kRing) and their wrap connections; with --desc the programs are the earlier run's")
        ap.add_argument("--out")
        return program_main(ap.parse_args(argv))
    import r2_check
    import fake_mesh
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--configs", default="d1-identity,timing-hc-48,timing-nohc-48,router-hc-48,router-nohc-48",
                    help="r2_check host-build's configs (d1-identity, d1-real, {timing,router,r1}-{hc,nohc}-N)")
    ap.add_argument("--pack", default=r2_check.PACK)
    ap.add_argument("--tier", default="Q2_0")
    ap.add_argument("--pack-layers", default="24")
    ap.add_argument("--grid-x", type=int, default=11)
    ap.add_argument("--keep", help="build directory to keep (default: a temporary one)")
    ap.add_argument("--groups", default="streamer", help="core groups to size: streamer, " + ", ".join(CORE_GROUPS))
    ap.add_argument("--out")
    ns = ap.parse_args(argv)
    r2_check.cpu_quantize_everywhere()
    base = argparse.Namespace(pack=ns.pack, tier=ns.tier, pack_layers=ns.pack_layers, steps=1, E=8, tap_layer=1, timeline=False,
                              grid_x=ns.grid_x, copies=2, gr_copies=4, n_layers=48)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        work_root = Path(ns.keep or tmp)
        for name in ns.configs.split(","):
            row = dict(config=name)
            try:
                with fake_mesh.fake_ttnn(ns.grid_x) as mesh:
                    sub = copy.copy(base)
                    if name[:2] in ("d1", "d2", "d3"):
                        sub.preset = "identity" if name.endswith("identity") else "real"
                        sub.lm_head = 8192 if name[:2] in ("d2", "d3") else 0
                        sub.ple = name.startswith("d3")
                        sub.qsa = "qsa" in name.split("-")
                        model = r2_check.d1_model(mesh, sub, r2_check.d1_inputs(sub))[0]
                    else:
                        parts = name.split("-")
                        nums = [p for p in parts[2:] if p.isdigit()]
                        sub.n_layers = int(nums[-1]) if nums else 48
                        kind = {"timing": "shared", "router": "router", "r1": "r1"}[parts[0]]
                        vr = [int(p[1:]) for p in parts if p[:1] == "v" and p[1:].isdigit()]  # (R7.1(a): -v2, a verify of 2 rows)
                        model = r2_check.timing_model(mesh, sub, parts[1] == "hc", kind, lm=8192 if "lm" in parts else 0,
                                                      ple="ple" in parts, verify=vr[0] if vr else 0)[0]
                    groups = {g: (streamer_kernels(model) if g == "streamer" else group_kernels(model, g)) for g in ns.groups.split(",")}
                    del model
                for g, kernels in groups.items():
                    sizes = {}
                    for k in kernels:
                        sizes.update(build(k, work_root / re.sub(r"\W", "_", name) / g))
                    total = sum(sizes.values())
                    key = "" if g == "streamer" else f"{g}_"
                    row.update({f"{key}{p}": v for p, v in sizes.items()})
                    row.update({f"{key}text": total, f"{key}margin": CONFIG_BUFFER - NON_TEXT - total})
                row.update(budget=CONFIG_BUFFER - NON_TEXT, ok=True)
            except Exception as e:  # noqa: BLE001  (report every config)
                row.update(ok=False, error=f"{type(e).__name__}: {e}"[:1500])
            rows.append(row)
            print(f"kernel-size {json.dumps(row)}", flush=True)
    if ns.out:
        Path(ns.out).write_text(json.dumps(rows, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
