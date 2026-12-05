"""Device-free: tt/resident/kernel_size.py --program's arithmetic — the loader's binary size (the ELF's loadable segments, not its
sections) and a program's size as tt-metal checks it before a launch (program.cpp:3874): the largest kernel group's runtime args,
common runtime args, semaphores, CB configs and kernel text, each part as dispatch.cpp lays it out. The calibration on the device's own
number (smoke-r7spl-mtp: 111,792 B for the d0c902db fed main at KCB 40) is in docs/tt/evidence (kernel_size_calibration)."""
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resident"))


@pytest.fixture(autouse=True)
def _keep_resident_model():
    """kernel_size sets RESIDENT_MODEL at import: the suite's other tests must not see it"""
    import os
    before = os.environ.get("RESIDENT_MODEL")
    yield
    if before is None:
        os.environ.pop("RESIDENT_MODEL", None)
    else:
        os.environ["RESIDENT_MODEL"] = before


def _elf(segments, sections=()):
    """a minimal ELF32: PT_LOAD segments [(vaddr, filesz)], sections [(name, size)] (no contents needed)"""
    ph = b"".join(struct.pack("<8I", 1, 0x1000, v, v, n, n, 5, 4) for v, n in segments)
    names = b"\0" + b"".join(n.encode() + b"\0" for n, _ in sections) + b".shstrtab\0"
    shs, off = [struct.pack("<10I", *([0] * 10))], 1
    for n, size in sections:
        shs.append(struct.pack("<10I", off, 1, 2, 0, 0x1000, size, 0, 0, 4, 0))
        off += len(n) + 1
    shoff = 52 + len(ph)
    strtab_off = shoff + 40 * (len(shs) + 1)
    shs.append(struct.pack("<10I", off, 3, 0, 0, strtab_off, len(names), 0, 0, 1, 0))
    hdr = b"\x7fELF" + bytes([1, 1, 1]) + bytes(9) + struct.pack("<HHIIIIIHHHHHH", 2, 243, 1, 0, 52, shoff, 0, 52, 32, len(segments), 40,
                                                                 len(shs), len(shs) - 1)
    return hdr + ph + b"".join(shs) + names


def test_the_loader_size_is_the_segments_rounded_to_words(tmp_path):
    import kernel_size as K
    f = tmp_path / "k.elf"
    # .text 1000 B and .rodata 22 B with an alignment gap of 2 B in one segment (1024 B of file), a .data segment of 6 B
    f.write_bytes(_elf([(0x5000, 1024), (0xFFB00000, 6)], [(".text", 1000), (".rodata", 22), (".data", 6)]))
    assert K.packed_bytes(f) == 1024 + 8                       # (the gap counted, the 6 B rounded up to a word)


def _desc():
    """two kernel groups: cores (0, 0), (0, 1) run a, b, c; core (1, 0) runs a and d"""
    k = lambda src, cores, rta, crta: dict(src=src, ct=[], named=[], defines=[], kind="brisc", noc=0, opt="O2", cores=cores,  # noqa: E731
                                           rta=rta, crta=crta)
    kernels = [k("a.cpp", [[0, 0], [0, 1], [1, 0]], [3, 5, 1], 2), k("b.cpp", [[0, 0], [0, 1]], [10, 7], 0),
               k("c.cpp", [[0, 0], [0, 1]], [0, 0], 5), k("d.cpp", [[1, 0]], [40], 1)]
    cbs = [dict(indices=[0, 3], cores=[[0, 0], [0, 1]]), dict(indices=[9], cores=[[1, 0]])]
    return dict(kernels=kernels, cbs=cbs, semaphores=[0, 4, 2])


def test_the_program_size_is_the_largest_group_of_each_part():
    import kernel_size as K
    text = {"a.cpp": 1001, "b.cpp": 2000, "c.cpp": 3004, "d.cpp": 100}
    r = K.program_size(_desc(), lambda k: {"x": text[Path(k["src"]).name]})
    # runtime args: group (a, b, c) 4 (5 + 10 + 0) = 60 -> 64; group (a, d) 4 (1 + 40) = 164 -> 176
    assert (r["unique_rta"], r["rta_group"]) == (176, ["a.cpp", "d.cpp"])
    # common runtime args: (a, b, c) 16 + 0 + 32 = 48; (a, d) 16 + 16 = 32
    assert r["common_rta"] == 48 and r["runtime_args"] == 224
    assert r["semaphores"] == 5 * 16 and r["circular_buffers"] == 10 * 16
    # text: (a, b, c) 1008 + 2000 + 3008 = 6016; (a, d) 1008 + 112
    assert r["kernel_text"] == 6016 and r["text_group"]["kernels"] == ["a.cpp", "b.cpp", "c.cpp"]
    assert r["total"] == 224 + 80 + 160 + 6016


def test_the_d0c902db_calibration_numbers_add_up():
    """smoke-r7spl-mtp's TT_FATAL: 1,696 + 256 + 1,024 + 108,816 = 111,792 B > 111,648 B (KCB 40); its text is the five binaries'
    loader sizes 16,180 / 15,836 / 27,288 / 31,948 / 17,528, each 16 B aligned (the sum unaligned is 108,780)"""
    import kernel_size as K
    sizes = [16180, 15836, 27288, 31948, 17528]
    assert sum(sizes) == 108780 and sum(K._align(s) for s in sizes) == 108816
    assert 1696 + 256 + 1024 + 108816 == 111792 and K.KCB_BASE + 40 * 1024 == 111648


@pytest.mark.parametrize("named,expect", [({"hc": 1, "moe": 1, "x": 2}, "exact"), ({"hc": 1, "moe": 1, "x": 3}, "match_args"),
                                          ({"hc": 1, "moe": 1, "x": 2, "new": 1}, "exact")])
def test_the_template_prefers_the_same_named_args(tmp_path, monkeypatch, named, expect):
    """the CB formats' template of the variant agreeing on the most named args, the newest among equals (a build with a named arg no
    cached variant has yet takes the closest one: the main model's, not the draft's)"""
    import os
    import time
    import kernel_size as K
    root = tmp_path / "jit"
    for name, args in (("exact", {"hc": 1, "moe": 1, "x": 2}), ("match_args", {"hc": 1, "moe": 1, "x": 9})):
        d = root / "tt-metal-cache1" / "kernels" / "k" / name
        d.mkdir(parents=True)
        (d / "chlkc_descriptors.h").write_text(name)
        (d / "named_args_generated.h").write_text("".join(f"    static constexpr uint32_t {k} = {v};\n" for k, v in args.items()))
    t = time.time()
    os.utime(root / "tt-metal-cache1/kernels/k/exact/chlkc_descriptors.h", (t - 10, t - 10))  # (the exact one older)
    monkeypatch.setattr(K, "JIT", root)
    monkeypatch.setenv("RESIDENT_KS_BUILD_KEY", "1")
    got = K.newest("*/kernels/k/*/chlkc_descriptors.h", named)
    assert got.read_text() == expect


def test_the_tpot_variants():
    """--program tpot --rows 1,2 --timeline both: the four models r2_check tpot builds (rows 1 / 2, with and without the timeline)"""
    import kernel_size as K
    assert K.tpot_variants("1,2", "both") == [(1, False), (1, True), (2, False), (2, True)]
    assert K.tpot_variants("2", "on") == [(2, True)] and K.tpot_variants("1", "off") == [(1, False)]
    with pytest.raises(AssertionError):
        K.tpot_variants("3", "off")


def test_the_timing_skeleton_is_r2_check_timings_own():
    """--program timing builds r2_check timing's skeleton with its own constructor (timing_model, which r2_check timing calls) and gives
    it every argument that timing_model reads for the r1 and MoE-skeleton MLPs (the router's pack arguments aside)"""
    import re
    root = Path(__file__).resolve().parents[1] / "resident"
    rc = (root / "r2_check.py").read_text()
    timing = rc.split("\ndef timing(ns)", 1)[1].split("\ndef ", 1)[0]
    assert "timing_model(mesh, ns," in timing
    tm = rc.split("\ndef timing_model(", 1)[1].split("\ndef ", 1)[0]
    reads = set(re.findall(r"\bns\.(\w+)", tm)) | set(re.findall(r"getattr\(ns, \"(\w+)\"", tm))
    ks = (root / "kernel_size.py").read_text()
    fake = ks.split("\ndef timing_fake(", 1)[1].split("\ndef ", 1)[0]
    assert "r2_check.timing_model(mesh, ns," in fake
    given = set(re.findall(r"(\w+)=", fake.split("argparse.Namespace(", 1)[1].split(")", 1)[0]))
    assert reads - {"pack", "tier", "pack_layers"} <= given, reads - given


def test_the_engines_build_their_models_through_the_sizing_helpers():
    """kernel_size --program fed / r6 builds the engine's models with the engine's own constructors (r7_engine.fed_pair,
    r6_engine.r6_model): the engines must keep calling them"""
    import re
    root = Path(__file__).resolve().parents[1] / "resident"
    build = lambda f: re.split(r"\n    def ", (root / f).read_text().split("    def _build", 1)[1], maxsplit=1)[0]  # noqa: E731 (its body)
    assert "fed_pair(" in build("r7_engine.py") and "ResidentModel(" not in build("r7_engine.py")
    assert "r6_model(" in build("r6_engine.py") and "ResidentModel(" not in build("r6_engine.py")


def test_the_programs_environment_follows_the_engines_fabric():
    """--program fed / r6 build in the engine's environment (engine_resident.resident_env) with its --fabric, tpot in the lead's tpot runs'
    one; --fabric ring turns the hubs' ring mode on (RESIDENT_FABRIC_RING=1: mlp_hub.cpp kRing and the wrap connections, model.py)"""
    import kernel_size as K
    import engine_resident as R
    fed = K.program_env("fed", 40)
    assert fed == dict(R.resident_env(40, {}, mode="resident-mtp"), RESIDENT_KCB_EXTRA_KB="40") and fed["RESIDENT_FABRIC_RING"] == "0"
    assert K.program_env("fed", 40, "ring") == dict(fed, RESIDENT_FABRIC_RING="1")
    assert K.program_env("r6", 32, "ring")["RESIDENT_FABRIC_RING"] == "1" and K.program_env("r6", 32)["RESIDENT_KCB_EXTRA_KB"] == "32"
    tpot = K.program_env("tpot", 48)
    assert tpot["RESIDENT_FABRIC_RING"] == "0" and tpot["RESIDENT_GDN_TS"] == "1" and tpot["RESIDENT_KCB_EXTRA_KB"] == "48"
    assert K.program_env("tpot", 48, "ring") == dict(tpot, RESIDENT_FABRIC_RING="1")
    assert K.program_env("timing", 48) == tpot and K.program_env("timing", 48, "ring") == dict(tpot, RESIDENT_FABRIC_RING="1")
    with pytest.raises(SystemExit):
        K.main(["--program", "fed", "--fabric", "torus"])
