"""tt/engine/host_profiles.py: which demo profile this host runs, and the default CPU set (ADR-017). Device-free."""
import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "engine"))
sys.path.insert(0, str(ROOT / "tt" / "tools"))
import host_profiles as H  # noqa: E402
import paths  # noqa: E402


def fake_sysfs(tmp_path, cards):
    root = tmp_path / "tenstorrent"
    root.mkdir()
    for i, card in enumerate(cards):
        d = root / f"tenstorrent!{i}"
        d.mkdir()
        (d / "tt_card_type").write_text(card + "\n")
    return root


def test_four_p300c_chips_are_the_quietbox_2(tmp_path):
    p = H.detect(fake_sysfs(tmp_path, ["p300c"] * 4))
    assert p.name == "tt-quietbox-2" and p.visible_devices == "0,1,2,3"
    assert p.mesh_descriptor == "qb2_p300_1x4_line_mesh_graph_descriptor.textproto"


@pytest.mark.parametrize("cards", [[], ["p300c"] * 2, ["p300c", "p300c", "p300c", "p150a"], ["galaxy-blackhole"] * 8])
def test_any_other_set_of_chips_is_refused(tmp_path, cards):
    with pytest.raises(H.HostError, match="no hardware profile"):
        H.detect(fake_sysfs(tmp_path, cards))


def test_chips_are_read_in_node_order_not_name_order(tmp_path):
    root = fake_sysfs(tmp_path, ["a"] * 11)
    (root / "tenstorrent!10" / "tt_card_type").write_text("z")
    assert H.card_types(root)[-1] == "z"


def test_cpu_ranges_parse_and_bad_ones_raise():
    assert H.parse_cpus("1-3,9,11-12") == [1, 2, 3, 9, 11, 12]
    for bad in ("", "3-1", "-1", "x"):
        with pytest.raises(ValueError):
            H.parse_cpus(bad)


def test_default_cpus_leave_core_0_and_its_siblings_to_the_os(tmp_path):
    topo = tmp_path / "cpu0" / "topology"
    topo.mkdir(parents=True)
    (topo / "thread_siblings_list").write_text("0,8\n")
    assert H.default_cpus(set(range(16)), tmp_path) == [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15]
    assert H.default_cpus({0, 8}, tmp_path) == [0, 8]                 # nothing else allowed: keep what there is


def test_host_cpus_are_the_online_cpus_within_the_cgroups_cpuset(tmp_path):
    sysfs, cg = tmp_path / "cpu", tmp_path / "cgroup"
    sysfs.mkdir()
    (sysfs / "online").write_text("0-15\n")
    proc = tmp_path / "proc_cgroup"
    proc.write_text("0::/a/b.scope\n")
    assert H.host_cpus(sysfs, cg, proc) == set(range(16))                         # no cpuset in the cgroup: every online CPU
    (cg / "a" / "b.scope").mkdir(parents=True)
    (cg / "a" / "b.scope" / "cpuset.cpus.effective").write_text("0-3,8\n")
    assert H.host_cpus(sysfs, cg, proc) == {0, 1, 2, 3, 8}
    proc.write_text("12:cpuset:/x\n")                                             # cgroup v1 only: the online CPUs
    assert H.host_cpus(sysfs, cg, proc) == set(range(16))


@pytest.mark.skipif(len(H.host_cpus()) < 4, reason="needs a host with more CPUs than core 0 and its sibling")
def test_a_parent_pinned_to_core_0_does_not_leave_the_engine_core_0_alone():
    # Strata's server runs on core 0 (owner, 2026-12-01) and its engine inherits that affinity (found in T2 D1, 2026-12-02)
    code = f"import sys; sys.path.insert(0, {str(ROOT / 'tt' / 'engine')!r}); import host_profiles as H; print(H.default_cpus())"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, preexec_fn=lambda: os.sched_setaffinity(0, {0}))
    assert r.returncode == 0, r.stderr
    cpus = ast.literal_eval(r.stdout.strip())
    assert 0 not in cpus and len(cpus) >= 2


@pytest.mark.slow                                             # starts the demo's interpreter (ttnn import)
def test_the_table_equals_the_pinned_demos_public_profiles():
    """Runs where the pinned demo imports (its interpreter); elsewhere it skips."""
    if not paths.DEMO_PYTHON.exists():                       # not find_spec("ttnn"): another test may have put the checkout on sys.path
        pytest.skip("the pinned tt-metal checkout is not built here (no python_env)")
    code = ("import json; from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles as h\n"
            "print(json.dumps({k: [p.visible_devices, p.mesh_graph_descriptor] for k, p in h.HARDWARE_PROFILES.items()}))\n")
    env = dict(os.environ, PYTHONPATH=str(paths.TT_METAL), TT_METAL_HOME=str(paths.TT_METAL), TT_VISIBLE_DEVICES="")
    r = subprocess.run([str(paths.DEMO_PYTHON), "-c", code], capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, r.stderr[-800:]
    import json
    demo = json.loads(r.stdout.strip().splitlines()[-1])
    for name, p in H.PROFILES.items():
        assert demo[name] == [p.visible_devices, p.mesh_descriptor]
        assert H.descriptor_path(p, paths.TT_METAL).exists()
