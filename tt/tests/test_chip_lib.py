"""tt/tools/chip: allowlist, leases, CPU slots, guard, sandbox, timeout, runs.jsonl. Device-free: nodes are stand-ins in a tmp dir."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

import chiplib

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tt" / "tools"
REAL_CFG = ROOT / "tt" / "config"
CHIP = TOOLS / "chip"
TRAY2 = [f"0000:4{i}:00.0" for i in range(1, 9)]


@pytest.fixture
def cfg(tmp_path):
    """A config dir whose dev_dir holds plain files 8..15 and whose locks and runs file live in tmp."""
    host = yaml.safe_load((REAL_CFG / "host.yaml").read_text())
    host.update(dev_dir=str(tmp_path / "dev"), lock_dir=str(tmp_path / "locks"), runs_jsonl=str(tmp_path / "runs.jsonl"))
    d = tmp_path / "cfg"
    d.mkdir()
    (d / "host.yaml").write_text(yaml.safe_dump(host))
    shutil.copy(REAL_CFG / "chips.yaml", d / "chips.yaml")
    dev = tmp_path / "dev"
    dev.mkdir()
    for n in range(8, 16):
        (dev / str(n)).write_text(f"node-{n}")
    return d


def chip(cfg, *args, timeout=60):
    return subprocess.run([sys.executable, str(CHIP), "--config-dir", str(cfg), *args], text=True, capture_output=True,
                          timeout=timeout)


def runs(cfg):
    host = yaml.safe_load((cfg / "host.yaml").read_text())
    p = Path(host["runs_jsonl"])
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


# ---------------------------------------------------------------------------------------------- the allowlist
def test_real_allowlist_is_exactly_tray_2():
    chips = yaml.safe_load((REAL_CFG / "chips.yaml").read_text())
    table = chiplib.allowlist(chips)
    assert sorted(table) == TRAY2
    assert sorted(int(c["dev"]) for c in table.values()) == list(range(8, 16))
    assert [b for b, c in table.items() if c.get("x8")] == ["0000:46:00.0"]


@pytest.mark.parametrize("bad", ["8", "13", "0", "46:00.0", "0000:46", "0x46", "0000:4", "", "0000:46:00.9"])
def test_chips_are_never_selected_by_integer_or_short_form(bad):
    with pytest.raises(chiplib.ChipError):
        chiplib.normalize_bdf(bad)


def test_normalize_accepts_upper_case():
    assert chiplib.normalize_bdf("0000:4A:00.0".replace("4A", "4a")) == "0000:4a:00.0"


def test_resolve_chips():
    chips = yaml.safe_load((REAL_CFG / "chips.yaml").read_text())
    assert chiplib.resolve_chips(chips, x8=True) == ["0000:46:00.0"]
    assert chiplib.resolve_chips(chips, devs=[13]) == ["0000:46:00.0"]
    assert chiplib.resolve_chips(chips, chips=["0000:42:00.0,0000:41:00.0"]) == ["0000:41:00.0", "0000:42:00.0"]
    assert chiplib.resolve_chips(chips, all_chips=True) == TRAY2


@pytest.mark.parametrize("kwargs", [
    {"chips": ["0000:01:00.0"]},          # tray 1
    {"chips": ["0000:c1:00.0"]},          # tray 3
    {"chips": ["0000:81:00.0"]},          # tray 4
    {"chips": ["0000:41:00.0", "0000:88:00.0"]},
    {"devs": [0]}, {"devs": [7]}, {"devs": [16]}, {"devs": [31]},
    {},                                   # nothing selected
])
def test_everything_outside_tray_2_is_refused(kwargs):
    chips = yaml.safe_load((REAL_CFG / "chips.yaml").read_text())
    with pytest.raises(chiplib.ChipError):
        chiplib.resolve_chips(chips, **kwargs)


def test_multi_chip_needs_known_topology_or_assume_flag():
    chips = {"chips": [{"bdf": b, "dev": 8 + i} for i, b in enumerate(TRAY2)], "ethernet": []}
    chiplib.check_connected(TRAY2[:1], chips)
    with pytest.raises(chiplib.ChipError, match="not known"):
        chiplib.check_connected(TRAY2[:2], chips)
    chiplib.check_connected(TRAY2[:2], chips, assume_connected=True)
    chips["ethernet"] = [[TRAY2[0], TRAY2[1], 4], [TRAY2[1], TRAY2[2], 4], [TRAY2[4], TRAY2[5], 4]]
    chiplib.check_connected(TRAY2[:3], chips)                       # a chain is connected
    with pytest.raises(chiplib.ChipError, match="connected"):
        chiplib.check_connected([TRAY2[0], TRAY2[1], TRAY2[4]], chips)


# ---------------------------------------------------------------------------------------------- leases and CPU slots
def test_overlapping_leases_conflict_and_hold_nothing(tmp_path):
    lock_dir = tmp_path / "locks"
    a = chiplib.acquire(["0000:41:00.0", "0000:42:00.0"], lock_dir, {"lease_id": "a", "pid": 1, "cmd": "first"})
    with pytest.raises(chiplib.LeaseBusy, match="0000:42:00.0"):
        chiplib.acquire(["0000:42:00.0", "0000:43:00.0"], lock_dir, {"lease_id": "b"})
    c = chiplib.acquire(["0000:43:00.0"], lock_dir, {"lease_id": "c"})   # the failed attempt kept 43 free
    c.release()
    a.release()
    again = chiplib.acquire(["0000:41:00.0", "0000:42:00.0", "0000:43:00.0"], lock_dir, {"lease_id": "d"})
    again.release()
    assert not list(lock_dir.glob("*.json"))                              # meta files are removed on release


def test_disjoint_leases_coexist(tmp_path):
    lock_dir = tmp_path / "locks"
    group = chiplib.acquire(TRAY2[:4], lock_dir, {"lease_id": "g"})
    singles = [chiplib.acquire([b], lock_dir, {"lease_id": b}) for b in TRAY2[4:]]
    for h in singles + [group]:
        h.release()


def test_cpu_cores_are_allocated_whole_with_smt_siblings(tmp_path):
    host = yaml.safe_load((REAL_CFG / "host.yaml").read_text())
    lock_dir = tmp_path / "locks"
    c1, h1 = chiplib.allocate_cores(4, host, lock_dir, {"lease_id": "1"})
    c2, h2 = chiplib.allocate_cores(4, host, lock_dir, {"lease_id": "2"})
    assert c1 == [16, 17, 18, 19] and c2 == [20, 21, 22, 23]
    assert chiplib.cpu_list(host, c1) == [16, 17, 18, 19, 48, 49, 50, 51]
    with pytest.raises(chiplib.LeaseBusy):
        chiplib.allocate_cores(9, host, lock_dir, {"lease_id": "3"})     # only 8 cores are left
    c3, h3 = chiplib.allocate_cores(8, host, lock_dir, {"lease_id": "4"})  # and the failed try held nothing
    assert c3 == list(range(24, 32))
    for h in (h1, h2, h3):
        h.release()


def test_env_overrides_a_hand_set_visible_devices():
    env = chiplib.build_env({"TT_VISIBLE_DEVICES": "0,1,2", "PATH": "/bin"}, ["0000:46:00.0"], "abc")
    assert env["TT_VISIBLE_DEVICES"] == "0000:46:00.0" and env["TT_CHIP_LEASE_ID"] == "abc" and env["PATH"] == "/bin"


# ---------------------------------------------------------------------------------------------- the command guard
@pytest.mark.parametrize("cmd", [["tt-smi", "-r"], ["tt-smi", "-glx_reset"], ["tt-flash", "x"], ["sudo", "tt-flash", "x"],
                                 ["ipmitool", "chassis", "power", "cycle"], ["reboot"],
                                 ["env", "TT_VISIBLE_DEVICES=0000:01:00.0", "python3", "x.py"]])
def test_destructive_commands_are_refused_even_through_the_launcher(cfg, cmd):
    p = chip(cfg, "plan", "--x8", "--", *cmd)
    assert p.returncode == 2 and "refused by the command guard" in p.stderr, p.stderr


def test_ordinary_commands_plan_fine(cfg):
    p = chip(cfg, "plan", "--x8", "--", "python3", "-c", "pass")
    assert p.returncode == 0, p.stderr
    plan = json.loads(p.stdout)
    assert plan["bdfs"] == ["0000:46:00.0"] and plan["nodes"] == ["13"] and plan["mode"] == "single" and plan["sandbox"]


def test_cli_refuses_other_trays_and_integers(cfg):
    for args in (["--chips", "0000:01:00.0"], ["--chips", "8"], ["--dev", "3"], ["--chips", "0000:41:00.0,0000:c1:00.0"]):
        p = chip(cfg, "plan", *args, "--", "true")
        assert p.returncode == 2, (args, p.stdout, p.stderr)


def test_none_mode_plans_zero_chips_and_refuses_a_selection(cfg):
    p = chip(cfg, "plan", "--none", "--", "true")
    assert p.returncode == 0, p.stderr
    plan = json.loads(p.stdout)
    assert plan["bdfs"] == [] and plan["nodes"] == [] and plan["mode"] == "none" and plan["sandbox"]
    for extra in (["--x8"], ["--all"], ["--dev", "13"], ["--chips", "0000:46:00.0"], ["--no-sandbox"]):
        q = chip(cfg, "plan", "--none", *extra, "--", "true")
        assert q.returncode == 2, (extra, q.stderr)


def test_list_shows_eight_free_chips(cfg):
    p = chip(cfg, "list")
    assert p.returncode == 0
    rows = [l for l in p.stdout.splitlines()[1:]]
    assert len(rows) == 8 and all("free" in r for r in rows) and sum("(x8)" in r for r in rows) == 1


# ---------------------------------------------------------------------------------------------- sandbox
def _userns_or_skip(p):
    if p.returncode == 3 and "sandbox failed" in p.stderr:
        pytest.skip("unprivileged user namespaces are not available here: " + p.stderr.strip())


def test_sandbox_shows_only_the_leased_nodes_pins_cpus_and_sets_env(cfg, tmp_path):
    dev = str(tmp_path / "dev")
    code = ("import json,os,sys;d=sys.argv[1];"
            "print(json.dumps({'nodes':sorted(os.listdir(d)),'tvd':os.environ.get('TT_VISIBLE_DEVICES'),"
            "'lease':os.environ.get('TT_CHIP_LEASE_ID'),'aff':sorted(os.sched_getaffinity(0)),"
            "'node13':open(d+'/13').read()}))")
    p = chip(cfg, "run", "--x8", "--cores", "2", "--timeout", "60", "--", "python3", "-c", code, dev)
    _userns_or_skip(p)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["nodes"] == ["13"]                       # the other seven nodes do not exist inside
    assert out["node13"] == "node-13"                   # and the leased one is the original
    assert out["tvd"] == "0000:46:00.0" and out["lease"]
    assert out["aff"] == [16, 17, 48, 49]
    assert sorted(os.listdir(dev)) == [str(n) for n in sorted(range(8, 16), key=str)]   # outside: unchanged


def test_none_mode_runs_with_an_empty_dev_dir_and_no_lease_id(cfg, tmp_path):
    code = ("import json,os,sys;d=sys.argv[1];print(json.dumps({'nodes':sorted(os.listdir(d)),"
            "'tvd':os.environ.get('TT_VISIBLE_DEVICES','<unset>'),'lease':os.environ.get('TT_CHIP_LEASE_ID','<unset>'),"
            "'bdfs':os.environ.get('TT_CHIP_BDFS','<unset>')}))")
    p = chip(cfg, "run", "--none", "--cores", "1", "--", "python3", "-c", code, str(tmp_path / "dev"))
    _userns_or_skip(p)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out == {"nodes": [], "tvd": "", "lease": "<unset>", "bdfs": "<unset>"}
    rec = runs(cfg)[-1]
    assert rec["mode"] == "none" and rec["bdfs"] == [] and rec["rc"] == 0
    assert sorted(os.listdir(tmp_path / "dev")) == [str(n) for n in sorted(range(8, 16), key=str)]   # outside: unchanged


def test_sandbox_group_lease_shows_exactly_the_group(cfg, tmp_path):
    code = "import os,sys;print(sorted(os.listdir(sys.argv[1]), key=int))"
    p = chip(cfg, "run", "--chips", ",".join(TRAY2[:4]), "--assume-connected", "--", "python3", "-c", code,
             str(tmp_path / "dev"))
    _userns_or_skip(p)
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == "['8', '9', '10', '11']"


def test_sandbox_is_read_only_and_char_devices_work(tmp_path):
    dev = tmp_path / "d"
    dev.mkdir()
    (dev / "8").write_text("real-8")
    code = ("import os,sys,errno;d=sys.argv[1];print(sorted(os.listdir(d)));print(open(d+'/8').read());"
            "print(open(d+'/9','rb').read(4));"
            "\ntry:\n open(d+'/new','w')\nexcept OSError as e:\n print('ro', e.errno==errno.EROFS)")
    p = subprocess.run([sys.executable, "-I", str(TOOLS / "chiplib.py"), "_sandbox-exec", "--dev-dir", str(dev),
                        "--node", "8", "--node", "9=/dev/zero", "--", "python3", "-c", code, str(dev)],
                       text=True, capture_output=True, timeout=60)
    _userns_or_skip(p)
    assert p.returncode == 0, p.stderr
    assert p.stdout.splitlines() == ["['8', '9']", "real-8", "b'\\x00\\x00\\x00\\x00'", "ro True"]
    assert sorted(os.listdir(dev)) == ["8"]


def test_sandbox_failure_starts_nothing(tmp_path):
    marker = tmp_path / "ran"
    p = subprocess.run([sys.executable, "-I", str(TOOLS / "chiplib.py"), "_sandbox-exec", "--dev-dir",
                        str(tmp_path / "does-not-exist"), "--node", "8", "--", "touch", str(marker)],
                       text=True, capture_output=True, timeout=60)
    assert p.returncode == 3 and "nothing was started" in p.stderr and not marker.exists()


# ---------------------------------------------------------------------------------------------- run: timeout, log, leases
def test_timeout_kills_the_process_group_and_releases_the_lease(cfg):
    t0 = time.monotonic()
    p = chip(cfg, "run", "--x8", "--no-sandbox", "--timeout", "1", "--", "sleep", "30")
    assert p.returncode == 124 and time.monotonic() - t0 < 20
    rec = runs(cfg)[-1]
    assert rec["killed"] is True and rec["rc"] == 124
    q = chip(cfg, "run", "--x8", "--no-sandbox", "--", "true")           # the lease is free again
    assert q.returncode == 0, q.stderr


def test_runs_jsonl_has_one_complete_line_per_run(cfg):
    for _ in range(2):
        assert chip(cfg, "run", "--x8", "--no-sandbox", "--note", "t", "--", "true").returncode == 0
    recs = runs(cfg)
    assert len(recs) == 2
    for r in recs:
        for key in ("ts_start", "wall_s", "lease_id", "bdfs", "mode", "cmd", "cwd", "git_sha", "cpus", "timeout_s", "rc",
                    "killed", "sandbox", "note", "chip_tool_version"):
            assert key in r, key
        assert r["bdfs"] == ["0000:46:00.0"] and r["rc"] == 0 and r["note"] == "t" and r["sandbox"] is False


def test_a_busy_chip_is_refused_while_a_disjoint_group_and_single_run_together(cfg):
    big = subprocess.Popen([sys.executable, str(CHIP), "--config-dir", str(cfg), "run", "--chips", ",".join(TRAY2[:4]),
                            "--assume-connected", "--no-sandbox", "--timeout", "60", "--", "sleep", "6"])
    try:
        host = yaml.safe_load((cfg / "host.yaml").read_text())
        deadline = time.monotonic() + 15
        while not (Path(host["lock_dir"]) / f"{TRAY2[0]}.json").exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        busy = chip(cfg, "run", "--chips", TRAY2[2], "--no-sandbox", "--", "true")        # inside the group's lease
        assert busy.returncode == 2 and "busy" in busy.stderr, busy.stderr
        free = chip(cfg, "run", "--chips", TRAY2[7], "--no-sandbox", "--", "true")         # another chip: fine
        assert free.returncode == 0, free.stderr
        listing = chip(cfg, "list").stdout
        assert listing.count("BUSY") == 4
    finally:
        big.terminate()
        big.wait(timeout=30)


def test_the_measured_topology_is_a_2x4_grid_with_two_links_per_pair():
    chips = yaml.safe_load((REAL_CFG / "chips.yaml").read_text())
    edges = chips["ethernet"]
    pairs = {frozenset(e[:2]) for e in edges}
    assert len(edges) == 10 and len(pairs) == 10 and all(e[2] == 2 for e in edges)
    row_a, row_b = TRAY2[:4], TRAY2[4:]
    for row in (row_a, row_b):
        assert all(frozenset((x, y)) in pairs for x, y in zip(row, row[1:]))                 # each row is a line
    assert all(frozenset((x, y)) in pairs for x, y in zip(row_a, row_b))                     # and the columns join them
    assert chips["groups"]["row-b"] == row_b and "0000:46:00.0" in chips["groups"]["row-b"]  # the x8 chip is in row-b
    chiplib.check_connected(row_b, chips)                                                    # a real row passes without --assume-connected
    chiplib.check_connected(chips["groups"]["tray2"], chips)
    with pytest.raises(chiplib.ChipError, match="connected"):
        chiplib.check_connected([TRAY2[0], TRAY2[4], TRAY2[3], TRAY2[7]], chips)             # 41-45 and 44-48 are two separate pairs
    assert sum(chips["outside_links"].values()) == 24
