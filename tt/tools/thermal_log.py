#!/usr/bin/env python3
"""Chip temperature, power and clock log for device runs on T2, read from sysfs only (never opens a device). Standard library only.

T2 has a broken fan (owner, 2026-12-02): speed numbers can drop with heat. Every speed run logs these samples beside it, starts only when the
chips are cool, and is ended when a chip gets too hot.

    thermal_log.py log --out samples.jsonl [--interval 1] [--abort-c 85] [--stop-file F]   sample until killed or F exists; above --abort-c (or on a
                                                                                          new thermal trip) SIGTERM our engine (the holder of /dev/tenstorrent)
    thermal_log.py wait-cool --below 50 [--timeout 900]                                   wait until every chip is below the temperature
    thermal_log.py summary samples.jsonl [--from UTC --to UTC]                             max temperature, clocks and power over a window, as JSON

Sources (KMD 2.11.0): per chip `/sys/class/hwmon/hwmonN` named `blackhole` (temp1 asic_temp in m°C with temp1_max, power1 in µW, in0 vcore in mV,
curr1 in mA), and `/sys/class/tenstorrent/tenstorrent!I/` (`tt_aiclk` MHz, `tt_therm_trip_count`); the CPU's `k10temp` Tctl. A hwmon device is
matched to its chip by PCI address.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HWMON = Path("/sys/class/hwmon")
TT_CLASS = Path("/sys/class/tenstorrent")
ENGINE_MARKERS = ("strata-tt-engine", "engine_main.py", "/tt-lab ")  # our engine / tt-lab tool command lines; nothing else is ever signalled


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _num(path: Path, scale: float = 1.0) -> float | None:
    v = _read(path)
    try:
        return None if v is None else float(v) / scale
    except ValueError:
        return None


def chips(tt_class: Path = TT_CLASS, hwmon: Path = HWMON) -> list[dict]:
    """[{index, pci, tt: Path, hwmon: Path | None}] for every /dev/tenstorrent chip, in index order."""
    by_pci = {}
    for h in sorted(hwmon.glob("hwmon*")):
        if _read(h / "name") == "blackhole":
            by_pci[Path(os.path.realpath(h / "device")).name] = h
    out = []
    for d in sorted(tt_class.glob("tenstorrent!*"), key=lambda p: int(p.name.split("!")[1])):
        pci = Path(os.path.realpath(d / "device")).name
        out.append({"index": int(d.name.split("!")[1]), "pci": pci, "tt": d, "hwmon": by_pci.get(pci)})
    return out


def cpu_tctl(hwmon: Path = HWMON) -> float | None:
    for h in sorted(hwmon.glob("hwmon*")):
        if _read(h / "name") == "k10temp":
            return _num(h / "temp1_input", 1000.0)
    return None


def sample(tt_class: Path = TT_CLASS, hwmon: Path = HWMON) -> dict:
    rows = []
    for c in chips(tt_class, hwmon):
        h = c["hwmon"]
        rows.append({"chip": c["index"], "pci": c["pci"],
                     "temp_c": None if h is None else _num(h / "temp1_input", 1000.0),
                     "temp_max_c": None if h is None else _num(h / "temp1_max", 1000.0),
                     "power_w": None if h is None else _num(h / "power1_input", 1e6),
                     "vcore_mv": None if h is None else _num(h / "in0_input"),
                     "current_a": None if h is None else _num(h / "curr1_input", 1000.0),
                     "aiclk_mhz": _num(c["tt"] / "tt_aiclk"), "therm_trips": _num(c["tt"] / "tt_therm_trip_count")})
    return {"t": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "chips": rows, "cpu_tctl_c": cpu_tctl(hwmon)}


def hot(s: dict, abort_c: float, trips0: dict[int, float]) -> str | None:
    """Why this sample must end the run, or None: a chip at or above abort_c, or a thermal trip counted since the log began."""
    for c in s["chips"]:
        if c["temp_c"] is not None and c["temp_c"] >= abort_c:
            return f"chip {c['chip']} at {c['temp_c']:.1f} C (abort at {abort_c} C)"
        if c["therm_trips"] is not None and c["therm_trips"] > trips0.get(c["chip"], c["therm_trips"]):
            return f"chip {c['chip']} thermal trip count {trips0.get(c['chip'])} -> {c['therm_trips']}"
    return None


def our_engine_pids() -> list[int]:
    """Holders of /dev/tenstorrent nodes that are our engine (same user, engine command line). Never anyone else's process."""
    nodes = [str(p) for p in Path("/dev/tenstorrent").glob("[0-9]*")]
    if not nodes:
        return []
    r = subprocess.run(["fuser", *nodes], capture_output=True, text=True)
    pids = sorted({int(x) for x in r.stdout.split() if x.strip().isdigit()})
    mine = []
    for pid in pids:
        try:
            if os.stat(f"/proc/{pid}").st_uid != os.getuid():
                continue
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if any(m in cmd for m in ENGINE_MARKERS):
            mine.append(pid)
    return mine


def cmd_log(ns) -> int:
    out = Path(ns.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    trips0: dict[int, float] = {}
    with out.open("a") as f:
        while not (ns.stop_file and Path(ns.stop_file).exists()):
            s = sample()
            if not trips0:
                trips0 = {c["chip"]: c["therm_trips"] for c in s["chips"] if c["therm_trips"] is not None}
            why = hot(s, ns.abort_c, trips0)
            if why:
                pids = our_engine_pids()
                for pid in pids:
                    os.kill(pid, signal.SIGTERM)               # the engine closes its mesh on SIGTERM (about 1.2 s, docs/TT_BLACKHOLE.md)
                s["abort"] = {"why": why, "sigterm": pids}
            f.write(json.dumps(s) + "\n")
            f.flush()
            if why:
                print(f"thermal abort: {why}; SIGTERM sent to {pids}", file=sys.stderr, flush=True)
                return 3
            time.sleep(ns.interval)
    return 0


def cmd_wait_cool(ns) -> int:
    t0 = time.monotonic()
    while True:
        s = sample()
        temps = [c["temp_c"] for c in s["chips"] if c["temp_c"] is not None]
        if temps and max(temps) < ns.below:
            print(json.dumps({"cool": True, "max_temp_c": max(temps), "waited_s": round(time.monotonic() - t0, 1)}))
            return 0
        if time.monotonic() - t0 > ns.timeout:
            print(json.dumps({"cool": False, "max_temp_c": max(temps) if temps else None, "waited_s": round(time.monotonic() - t0, 1)}))
            return 1
        time.sleep(5)


def summarize(samples: list[dict], t_from: str | None = None, t_to: str | None = None) -> dict:
    """Per chip over the window: max and mean temperature, min / median / max AICLK, mean and max power; trips counted; CPU Tctl max."""
    win = [s for s in samples if (t_from is None or s["t"] >= t_from) and (t_to is None or s["t"] <= t_to)]
    out: dict = {"samples": len(win), "from": win[0]["t"] if win else None, "to": win[-1]["t"] if win else None, "chips": {}}
    for s in win:
        for c in s["chips"]:
            d = out["chips"].setdefault(str(c["chip"]), {"temp": [], "aiclk": [], "power": [], "trips": []})
            for k, src in (("temp", "temp_c"), ("aiclk", "aiclk_mhz"), ("power", "power_w"), ("trips", "therm_trips")):
                if c.get(src) is not None:
                    d[k].append(c[src])
    for k, d in list(out["chips"].items()):
        out["chips"][k] = {
            "temp_max_c": max(d["temp"], default=None), "temp_mean_c": round(statistics.fmean(d["temp"]), 1) if d["temp"] else None,
            "aiclk_min_mhz": min(d["aiclk"], default=None), "aiclk_median_mhz": statistics.median(d["aiclk"]) if d["aiclk"] else None,
            "aiclk_max_mhz": max(d["aiclk"], default=None),
            "power_mean_w": round(statistics.fmean(d["power"]), 1) if d["power"] else None, "power_max_w": max(d["power"], default=None),
            "new_trips": (max(d["trips"]) - min(d["trips"])) if d["trips"] else None}
    cpu = [s["cpu_tctl_c"] for s in win if s.get("cpu_tctl_c") is not None]
    out["cpu_tctl_max_c"] = max(cpu, default=None)
    out["aborted"] = next((s["abort"] for s in win if "abort" in s), None)
    return out


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    lg = sub.add_parser("log")
    lg.add_argument("--out", required=True)
    lg.add_argument("--interval", type=float, default=1.0)
    lg.add_argument("--abort-c", type=float, default=85.0, help="SIGTERM our engine at this chip temperature (the sensor's high mark is 90 C)")
    lg.add_argument("--stop-file", help="stop logging when this file exists")
    wc = sub.add_parser("wait-cool")
    wc.add_argument("--below", type=float, default=50.0)
    wc.add_argument("--timeout", type=float, default=900.0)
    sm = sub.add_parser("summary")
    sm.add_argument("samples")
    sm.add_argument("--from", dest="t_from")
    sm.add_argument("--to", dest="t_to")
    ns = p.parse_args(argv)
    if ns.cmd == "log":
        return cmd_log(ns)
    if ns.cmd == "wait-cool":
        return cmd_wait_cool(ns)
    print(json.dumps(summarize(load(ns.samples), ns.t_from, ns.t_to), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
