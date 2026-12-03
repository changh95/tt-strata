#!/usr/bin/env python3
"""The streamer kernels' text size against the kernel config buffer, on the CPU (no chip): ResidentModel is built on fake_mesh's mesh for
each config, chip 0's streamer reader / writer / compute are compiled and linked with the sfpi g++ the way tt-metal's JIT does
(tt_metal/jit_build/build.cpp:293-345 flags, build_env_manager.cpp:55-86 device defines, hal_1xx_common.cpp:13-85 and bh_hal.cpp:101-300
per-processor defines, includes, link objects, linker scripts; the descriptor's opt_level, else O3 compute / O2 data movement:
program.cpp:555-592), and the loadable sections are summed per processor (tt-metal's TT_FATAL counts the same text, program.cpp:3874).

    TT_VISIBLE_DEVICES= RESIDENT_MODEL=flashnext python -m kernel_size [--configs d1-identity,timing-hc-48,router-hc-48,...]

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


def newest(pattern: str, named: dict | None = None) -> Path:
    """the JIT cache's newest file matching pattern; with named, preferably of a variant whose named args agree on MATCH_ARGS"""
    cands = sorted(JIT.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not cands:
        raise FileNotFoundError(f"nothing in the JIT cache matches {pattern} (run any device build of the kernel once)")
    if named:
        want = {k: int(named[k]) for k in MATCH_ARGS if k in named}
        for c in reversed(cands):
            f = c.parent / "named_args_generated.h"
            got = dict(re.findall(r"constexpr uint32_t (\w+) = (\d+);", f.read_text())) if f.exists() else {}
            if all(int(got.get(k, -1)) == v for k, v in want.items()):
                return c
    return cands[-1]


MATCH_ARGS = ("hc", "moe", "moe_shared", "moe_router", "groups", "rows_mode", "proj_fidelity", "gdn_out_sigmoid")


def text_bytes(elf: Path) -> int:
    out = subprocess.run([str(SIZE), "-A", str(elf)], capture_output=True, text=True, check=True).stdout
    return sum(int(f[1]) for f in (line.split() for line in out.splitlines()) if len(f) >= 2 and f[0] in SECTIONS)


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
        fw = newest(f"*/firmware/{proc}/{proc}_weakened.elf")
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
        out[proc] = text_bytes(pd / f"{proc}.elf")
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


def main(argv=None) -> int:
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
