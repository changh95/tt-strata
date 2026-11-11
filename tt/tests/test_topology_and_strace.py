"""tt/tools/topology.py and tt/tools/strace_devices.py on synthetic data. Device-free."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import strace_devices
import topology

TOOLS = Path(__file__).resolve().parents[1] / "tools"
BDFS = [f"0000:4{i}:00.0" for i in range(1, 9)]


def grid_probe(links=2, with_outside=False):
    """A 2x4 grid: chips 0..3 are the top row, 4..7 the bottom row; every link is listed from both ends, as UMD does."""
    chips = {i: BDFS[i] for i in range(8)}
    pairs = [(r * 4 + c, r * 4 + c + 1) for r in range(2) for c in range(3)] + [(c, c + 4) for c in range(4)]
    eth, chan = {i: {} for i in range(8)}, {i: 0 for i in range(8)}
    for a, b in pairs:
        for _ in range(links):
            eth[a][str(chan[a])] = [b, chan[b]]
            eth[b][str(chan[b])] = [a, chan[a]]
            chan[a] += 1
            chan[b] += 1
    if with_outside:
        eth[0][str(chan[0])] = [99, 0]           # a peer chip that is not in the visible set
    return {"chips": {str(k): v for k, v in chips.items()}, "ethernet": eth}


def test_edges_are_halved_and_outside_links_are_counted_separately():
    a = topology.analyze(grid_probe(links=2, with_outside=True))
    assert len(a["edges"]) == 10 and all(e[2] == 2 for e in a["edges"])      # 6 row links + 4 column links
    assert a["outside"] == {BDFS[0]: 1}
    assert a["components"] == [BDFS]


def test_a_link_seen_from_one_end_only_still_counts_once():
    probe = {"chips": {"0": BDFS[0], "1": BDFS[1]}, "ethernet": {"0": {"0": [1, 0]}}}
    assert topology.analyze(probe)["edges"] == [[BDFS[0], BDFS[1], 1]]


def drop_links(probe, keep):
    """Keep only the link ends for which keep(local_chip, remote_chip) is true."""
    eth = {c: {ch: v for ch, v in chans.items() if keep(int(c), int(v[0]))} for c, chans in probe["ethernet"].items()}
    return {"chips": probe["chips"], "ethernet": eth}


def test_components_split_when_the_vertical_links_are_cut():
    cut = drop_links(grid_probe(), lambda local, remote: (local < 4) == (remote < 4))   # the two rows lose their links to each other
    comps = topology.analyze(cut)["components"]
    assert comps == [BDFS[:4], BDFS[4:]]


def test_chains_of_four_are_unique_simple_paths_best_first():
    probe = grid_probe(links=2)
    a = topology.analyze(probe)
    lines = topology.chains(a["chips"], a["edges"], 4)
    assert lines and all(len(set(l["chips"])) == 4 for l in lines)
    keys = {tuple(l["chips"]) for l in lines}
    assert tuple(BDFS[:4]) in keys and tuple(reversed(BDFS[:4])) not in keys    # the top row once, not also reversed
    # make the link between chips 1 and 2 a single link (both ends): every chain through it now has min_links 1
    thin = grid_probe(links=2)
    for c, other in ((1, 2), (2, 1)):
        first = next(ch for ch, v in thin["ethernet"][c].items() if v[0] == other)
        thin["ethernet"][c].pop(first)
    t = topology.analyze(thin)
    assert [e[2] for e in t["edges"] if set(e[:2]) == {BDFS[1], BDFS[2]}] == [1]      # the thinned link is now a single link
    ranked = topology.chains(t["chips"], t["edges"], 4)
    top_row = next(l for l in ranked if l["chips"] == BDFS[:4])
    assert top_row["min_links"] == 1                     # the thin link limits the top row
    assert ranked[0]["min_links"] == 2                   # and a chain that avoids it is ranked first


def test_merge_fills_chips_yaml_fields_and_check_connected_accepts_it():
    import chiplib
    import yaml
    real = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "chips.yaml").read_text())
    merged = topology.merge_into_chips_cfg(real, topology.analyze(grid_probe()))
    assert merged["ethernet"] and "component-0" in merged["groups"] and "line4-best" in merged["groups"]
    chiplib.check_connected(BDFS[:4], merged)                                    # a connected group passes now
    with pytest.raises(chiplib.ChipError):
        chiplib.check_connected([BDFS[0], BDFS[7]] + [BDFS[3]], {**merged, "ethernet": [e for e in merged["ethernet"] if BDFS[7] not in e]})


# ---------------------------------------------------------------------------------------------- strace evidence
STRACE_OK = '''\
4242  openat(AT_FDCWD, "/dev/tenstorrent/13", O_RDWR|O_CLOEXEC) = 5</dev/tenstorrent/13>
4242  ioctl(5</dev/tenstorrent/13>, _IOC(_IOC_READ|_IOC_WRITE, 0xfa, 0x2, 0x10), 0x7ffe) = 0
[pid  4243] openat(AT_FDCWD, "/dev/hugepages-1G/device_13_tenstorrent", O_RDWR) = 6</dev/hugepages-1G/device_13_tenstorrent>
4242  openat(AT_FDCWD, "/dev/tenstorrent/12", O_RDWR|O_CLOEXEC) = -1 ENOENT (No such file or directory)
4242  openat(AT_FDCWD, "/sys/class/tenstorrent/tenstorrent!13/tt_card_type", O_RDONLY) = 7</sys/class/tenstorrent/tenstorrent!13/tt_card_type>
4242  openat(AT_FDCWD, "/sys/bus/pci/devices/0000:46:00.0/vendor", O_RDONLY) = 8</sys/bus/pci/devices/0000:46:00.0/vendor>
4242  openat(AT_FDCWD, "/etc/passwd", O_RDONLY) = 9</etc/passwd>
'''


def parse_text(text, leased, bdfs=None):
    return strace_devices.check(strace_devices.parse(text.splitlines()), leased, bdfs)


def test_a_clean_run_has_no_violations_and_failed_opens_are_only_information():
    r = parse_text(STRACE_OK, {13}, {"0000:46:00.0"})
    assert r["violations"] == [] and r["opened_nodes"] == [13] and r["opened_hugepage_files"] == [13] and r["ioctl_nodes"] == [13]
    assert r["failed_opens_of_other_nodes"] == ["/dev/tenstorrent/12"]
    assert r["sysfs_class_paths_of_other_nodes"] == [] and r["sysfs_bdf_paths_not_leased"] == []


@pytest.mark.parametrize("extra,expected", [
    ('openat(AT_FDCWD, "/dev/tenstorrent/3", O_RDWR) = 9</dev/tenstorrent/3>', [3]),
    ('openat(AT_FDCWD, "/dev/hugepages-1G/device_20_tenstorrent", O_RDWR) = 9</dev/hugepages-1G/device_20_tenstorrent>', [20]),
    ('ioctl(9</dev/tenstorrent/25>, _IOC(0, 0xfa, 0x1, 0), 0x0) = 0', [25]),
])
def test_opening_or_ioctl_on_a_node_outside_the_lease_is_a_violation(extra, expected):
    assert parse_text(STRACE_OK + extra + "\n", {13})["violations"] == expected


def test_sysfs_reads_of_other_chips_are_reported_not_judged():
    text = STRACE_OK + 'openat(AT_FDCWD, "/sys/class/tenstorrent/tenstorrent!3/tt_serial", O_RDONLY) = 9\n' \
                       'openat(AT_FDCWD, "/sys/bus/pci/devices/0000:01:00.0/device", O_RDONLY) = 9\n'
    r = parse_text(text, {13}, {"0000:46:00.0"})
    assert r["violations"] == []
    assert r["sysfs_class_paths_of_other_nodes"] == ["/sys/class/tenstorrent/tenstorrent!3"]
    assert r["sysfs_bdf_paths_not_leased"] == ["/sys/bus/pci/devices/0000:01:00.0"]


def test_cli_exit_code_follows_the_violations(tmp_path):
    ok, bad = tmp_path / "ok.log", tmp_path / "bad.log"
    ok.write_text(STRACE_OK)
    bad.write_text(STRACE_OK + 'openat(AT_FDCWD, "/dev/tenstorrent/3", O_RDWR) = 9</dev/tenstorrent/3>\n')
    run = lambda f: subprocess.run([sys.executable, str(TOOLS / "strace_devices.py"), str(f), "--leased", "13", "--json"],
                                   capture_output=True, text=True)
    assert run(ok).returncode == 0
    r = run(bad)
    assert r.returncode == 1 and json.loads(r.stdout)["violations"] == [3]


# ---------------------------------------------------------------------------------------------- real lines of the first device run (B1, 2026-11-11)
B1_LINES = """\
4242  openat(AT_FDCWD</home/ttuser/experiments/strata>, "/dev/tenstorrent/", O_RDONLY|O_CLOEXEC|O_DIRECTORY) = 6</dev/tenstorrent>
4242  openat(AT_FDCWD</home/ttuser/experiments/strata>, "/dev/tenstorrent/13", O_RDWR|O_APPEND|O_CLOEXEC) = 6</dev/tenstorrent/13>
4242  ioctl(6</dev/tenstorrent/13>, _IOC(_IOC_NONE, 0xfa, 0, 0), 0x7fff63110bc8) = 0
4242  openat(AT_FDCWD</home/ttuser/experiments/strata>, "/sys/bus/pci/slots/55/address", O_RDONLY) = 7</sys/bus/pci/slots/55/address>
"""


def test_strace_y_format_with_cwd_after_at_fdcwd_is_parsed():
    r = parse_text(B1_LINES, {13}, {"0000:46:00.0"})
    assert r["opened_nodes"] == [13] and r["ioctl_nodes"] == [13] and r["violations"] == []


def test_strace_y_format_still_catches_an_open_outside_the_lease():
    bad = B1_LINES + '4242  openat(AT_FDCWD</home/ttuser/experiments/strata>, "/dev/tenstorrent/3", O_RDWR|O_CLOEXEC) = 8</dev/tenstorrent/3>\n'
    assert parse_text(bad, {13})["violations"] == [3]
    huge = B1_LINES + '4242  openat(AT_FDCWD</x>, "/dev/hugepages-1G/device_20_tenstorrent", O_RDWR) = 8</dev/hugepages-1G/device_20_tenstorrent>\n'
    assert parse_text(huge, {13})["violations"] == [20]


def test_load_probe_skips_umd_log_lines_before_the_json():
    text = "2026-11-11 03:19:12.005 | info | UMD | Starting topology discovery. (topology_discovery.cpp:156)\n" \
           "2026-11-11 03:19:12.015 | info | UMD | Completed topology discovery. (topology_discovery.cpp:161)\n" \
           '{\n "chips": {"0": "0000:46:00.0"},\n "ethernet": {}\n}\n'
    assert topology.load_probe(text) == {"chips": {"0": "0000:46:00.0"}, "ethernet": {}}
    assert topology.load_probe('{\n "chips": {}\n}\n') == {"chips": {}}


def test_outside_links_come_from_active_channels_without_a_local_connection():
    probe = grid_probe(links=1)
    probe["active_eth_channels"] = {str(c): sorted(int(ch) for ch in chans) for c, chans in probe["ethernet"].items()}
    probe["active_eth_channels"]["3"] = probe["active_eth_channels"]["3"] + [14, 15]       # two links to peers that are not visible
    a = topology.analyze(probe)
    assert a["outside"] == {BDFS[3]: 2}
    assert len(a["edges"]) == 10 and a["components"] == [BDFS]
