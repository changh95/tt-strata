"""Device-free: the streamer kernels' timeline is a build option (P1 R7, the kernel config buffer): ResidentModel(timeline=) passes the named
arg ts to every kernel, and the streamer reader, writer and compute read their timeline address only when it is set, so a build without
the timeline (the engine's) carries none of the mark code; r2_check --timeline builds are the code they were."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "resident" / "qwen36_resident"
K = ROOT / "kernels"


def test_model_passes_the_timeline_as_a_named_arg():
    src = (ROOT / "model.py").read_text()
    assert '("ts", int(timeline)),' in src
    common = src[src.index("common_named = ["): src.index("]", src.index('("sem_moe", SEM_MOE)'))]
    assert '("ts", int(timeline))' in common


def test_the_streamer_kernels_read_the_timeline_only_with_the_option():
    assert 'constexpr bool kTs = get_named_compile_time_arg_val("ts") != 0;' in (K / "streamer_common.hpp").read_text()
    for f in ("streamer_reader.cpp", "streamer_writer.cpp", "streamer_compute.cpp"):
        s = (K / f).read_text()
        defs = re.findall(r"const uint32_t ts_addr = ([^;]+);", s)
        assert len(defs) == 1 and defs[0].startswith("kTs ? get_arg_val<uint32_t>(") and defs[0].endswith(") : 0"), (f, defs)
    c = (K / "streamer_compute.cpp").read_text()
    assert c.count("if (kTs && hc_ts_row) {") == 2 and "if (hc_ts_row) {" not in c
