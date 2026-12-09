"""tt/tools/thermal_log.py against a fake sysfs tree: chip/hwmon matching by PCI address, units, the abort rule and the window summary. Device-free."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "tools"))
import thermal_log as T  # noqa: E402


def fake_sysfs(tmp_path, temps=(43292, 44573), trips=(0, 0), aiclk=(800, 1350)):
    devices, hwmon, tt = tmp_path / "devices", tmp_path / "hwmon", tmp_path / "tenstorrent"
    for d in (devices, hwmon, tt):
        d.mkdir()
    pcis = ["0000:02:00.0", "0000:01:00.0"]                       # the hwmon numbering does not follow the chip numbering
    for i, pci in enumerate(pcis):
        (devices / pci).mkdir()
        h = hwmon / f"hwmon{i + 1}"
        h.mkdir()
        (h / "name").write_text("blackhole\n")
        os.symlink(devices / pci, h / "device")
        chip = 1 if pci == "0000:02:00.0" else 0
        (h / "temp1_input").write_text(f"{temps[chip]}\n")
        (h / "temp1_max").write_text("90000\n")
        (h / "power1_input").write_text("17000000\n")
        (h / "in0_input").write_text("715\n")
        (h / "curr1_input").write_text("24000\n")
    cpu = hwmon / "hwmon9"
    cpu.mkdir()
    (cpu / "name").write_text("k10temp\n")
    (cpu / "temp1_input").write_text("51625\n")
    for chip, pci in ((0, "0000:01:00.0"), (1, "0000:02:00.0")):
        d = tt / f"tenstorrent!{chip}"
        d.mkdir()
        os.symlink(devices / pci, d / "device")
        (d / "tt_aiclk").write_text(f"{aiclk[chip]}\n")
        (d / "tt_therm_trip_count").write_text(f"{trips[chip]}\n")
    return tt, hwmon


def test_a_sample_matches_hwmon_to_chips_by_pci_and_converts_units(tmp_path):
    tt, hw = fake_sysfs(tmp_path)
    s = T.sample(tt, hw)
    c0, c1 = s["chips"]
    assert (c0["chip"], c0["pci"], c0["temp_c"], c0["aiclk_mhz"]) == (0, "0000:01:00.0", 43.292, 800)
    assert (c1["chip"], c1["temp_c"], c1["aiclk_mhz"]) == (1, 44.573, 1350)
    assert c0["power_w"] == 17.0 and c0["current_a"] == 24.0 and c0["vcore_mv"] == 715 and c0["temp_max_c"] == 90.0
    assert s["cpu_tctl_c"] == 51.625


def test_the_run_ends_at_the_abort_temperature_or_on_a_new_thermal_trip(tmp_path):
    tt, hw = fake_sysfs(tmp_path, temps=(70000, 85100))
    s = T.sample(tt, hw)
    assert "chip 1 at 85.1" in T.hot(s, 85.0, {0: 0, 1: 0})
    assert T.hot(s, 90.0, {0: 0, 1: 0}) is None
    other = tmp_path / "trip"
    other.mkdir()
    tt2, hw2 = fake_sysfs(other, trips=(1, 0))
    assert "thermal trip" in T.hot(T.sample(tt2, hw2), 85.0, {0: 0, 1: 0})


def test_the_summary_covers_only_the_window():
    def s(t, temp, clk, trips=0):
        return {"t": t, "cpu_tctl_c": 50.0, "chips": [{"chip": 0, "temp_c": temp, "aiclk_mhz": clk, "power_w": 100.0, "therm_trips": trips}]}
    samples = [s("2026-12-02T10:00:00", 90.0, 500), s("2026-12-02T10:00:01", 60.0, 1350), s("2026-12-02T10:00:02", 70.0, 1200, 1),
               s("2026-12-02T10:00:03", 95.0, 400)]
    out = T.summarize(samples, "2026-12-02T10:00:01", "2026-12-02T10:00:02")
    c = out["chips"]["0"]
    assert out["samples"] == 2 and c["temp_max_c"] == 70.0 and c["aiclk_min_mhz"] == 1200 and c["aiclk_max_mhz"] == 1350 and c["new_trips"] == 1
    assert out["aborted"] is None


def test_only_our_engine_is_ever_signalled(monkeypatch):
    class R:
        stdout = f" {os.getpid()} 1"
    monkeypatch.setattr(T.subprocess, "run", lambda *a, **k: R())
    monkeypatch.setattr(T.Path, "glob", lambda self, pat: [Path("/dev/tenstorrent/0")] if str(self) == "/dev/tenstorrent" else [])
    assert T.our_engine_pids() == []                    # this pytest process is ours but not the engine; pid 1 is not ours
    assert any(m in "/data/build/tt-lab qwen38-bm-run --device" for m in T.ENGINE_MARKERS)
