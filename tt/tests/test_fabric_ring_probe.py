"""tt/tools/fabric_ring_probe.py's descriptor, variants, case lists, open discipline and report arithmetic, device-free."""
import json
import re
import sys
import types

import pytest

import fabric_ring_probe as F
import paths
import prefill_probe as PP

LINE_DESCRIPTOR = paths.DEMO_DIR / "tools" / F.LINE_DESCRIPTOR_NAME
FABRIC_NANOBIND = paths.TT_METAL / "ttnn" / "cpp" / "ttnn-nanobind" / "fabric.cpp"


def test_the_ring_descriptor_is_a_1x4_ring_on_dim_1():
    f = F.descriptor_fields(F.RING_DESCRIPTOR.read_text())
    assert f == {"arch": "BLACKHOLE", "dims": [1, 4], "dim_types": ["LINE", "RING"], "host_dims": [1, 1], "channels": 2, "policy": "RELAXED"}
    assert F.ring_axes(f) == [1]
    assert "top_level_instance { mesh { mesh_descriptor: \"M0\" mesh_id: 0 } }" in F.RING_DESCRIPTOR.read_text()


@pytest.mark.skipif(not LINE_DESCRIPTOR.exists(), reason="the pinned demo's LINE descriptor is not on this host")
def test_the_ring_descriptor_differs_from_the_demos_line_only_in_dim_types():
    line, ring = F.descriptor_fields(LINE_DESCRIPTOR.read_text()), F.descriptor_fields(F.RING_DESCRIPTOR.read_text())
    assert line["dim_types"] == ["LINE", "LINE"] and F.ring_axes(line) == []
    assert {k: v for k, v in line.items() if k != "dim_types"} == {k: v for k, v in ring.items() if k != "dim_types"}


def test_descriptor_fields_reads_missing_dim_types_as_line_and_ignores_comments():
    text = 'mesh_descriptors {\n name: "M0"\n arch: BLACKHOLE  # arch: WORMHOLE_B0\n device_topology { dims: [ 2, 2 ] }\n' \
           ' host_topology { dims: [ 1, 1 ] }\n channels { count: 4 policy: STRICT }\n}\n'
    f = F.descriptor_fields(text)
    assert f["arch"] == "BLACKHOLE" and f["dims"] == [2, 2] and f["dim_types"] == ["LINE", "LINE"] and (f["channels"], f["policy"]) == (4, "STRICT")
    assert F.ring_axes({"dims": [2, 4], "dim_types": ["RING", "RING"]}) == [1]          # a 2-long RING has no wrap edge of its own
    with pytest.raises(ValueError):
        F.descriptor_fields("top_level_instance { }")


def test_the_variants():
    assert F.VARIANTS["line"] == F.Variant("line", "FABRIC_1D", "line", "Linear", True)       # the demo's own (ttnn/contracts.py:26-30)
    assert {n: (v.fabric, v.descriptor, v.topology) for n, v in F.VARIANTS.items() if n != "line"} == {
        "ring": ("FABRIC_1D_RING", "ring", "Ring"), "torus2d": ("FABRIC_2D_TORUS_X", "ring", "Ring"), "mesh2d": ("FABRIC_2D", "line", "Linear")}
    assert [n for n, v in F.VARIANTS.items() if v.p2p] == ["line", "ring"]                    # point_to_point's 1D headers: 1D fabrics only


@pytest.mark.skipif(not FABRIC_NANOBIND.exists(), reason="the pinned tt-metal sources are not on this host")
def test_every_variant_names_a_fabric_config_of_the_pin():
    bound = set(re.findall(r'\.value\("(\w+)", tt::tt_fabric::FabricConfig::', FABRIC_NANOBIND.read_text()))
    assert {v.fabric for v in F.VARIANTS.values()} <= bound


def test_the_small_cases_are_the_decodes_sizes():
    cases = F.small_cases()
    assert [(c["op"], c["layout"], c["bytes_per_chip"]) for c in cases] == [
        ("all_gather", "tile", 2048), ("all_reduce", "tile", 2048), ("all_gather", "tile", 4096), ("all_reduce", "tile", 4096),
        ("all_gather", "row_major", 64), ("all_gather", "row_major", 1024), ("all_gather", "row_major", 4096),
        ("all_gather", "row_major", F.HUB_VECTOR_BYTES)]
    for c in cases:
        n = 1
        for d in c["in_shape"]:
            n *= d
        assert 2 * n == c["bytes_per_chip"]                         # bf16
        assert c["op"] == "all_reduce" or c["dim"] == (2 if c["layout"] == "row_major" else 3)    # a row per chip, or the tiles' width


def test_the_p2p_cases_go_one_hop_and_three_hops():
    cases = F.p2p_cases()
    assert len(cases) == len(F.SMALL_ROW_ELEMS) * len(F.P2P_PAIRS)
    assert sorted({c["bytes"] for c in cases}) == [64, 1024, 4096, 5120]
    for b in (64, 5120):
        assert [(c["sender"], c["receiver"], c["line_hops"]) for c in cases if c["bytes"] == b] == [
            (0, 1, 1), (1, 2, 1), (2, 3, 1), (0, 3, 3), (3, 0, 3)]


def test_the_prefill_cases_are_d3s():
    cases = F.prefill_cases([2048, 4096])
    assert [{k: v for k, v in c.items() if k != "kind"} for c in cases] == PP.ccl_cases([2048, 4096], ["bfloat16", "bfloat8_b"])
    assert all(c["kind"] == "prefill" for c in cases)


def test_case_keys_are_unique():
    keys = [F.case_key(c) for c in F.prefill_cases([2048, 4096]) + F.small_cases() + F.p2p_cases()]
    assert len(keys) == len(set(keys))


def test_timing_arithmetic():
    assert F.per_call([0.010, 0.012, 0.011], 8) == pytest.approx(0.011 / 8)
    # a fixed replay cost of 20 us and 3 us a call: the slope recovers the 3 us, the long trace's per-call time does not
    lo, hi = [20e-6 + 16 * 3e-6] * 3, [20e-6 + 64 * 3e-6] * 3
    assert F.slope(lo, 16, hi, 64) == pytest.approx(3e-6)
    assert F.per_call(hi, 64) > 3e-6
    assert F.case_value({"kind": "small", "us_slope": 2.5, "us_per_call": 3.0}) == 2.5
    assert F.case_value({"kind": "small", "us_slope": -0.1, "us_per_call": 3.0}) == 3.0          # a noisy slope falls back
    assert F.case_value({"kind": "prefill", "ms": 0.2}) == 0.2 and F.case_value({"kind": "prefill", "error": "x"}) is None


def _prefill(ag: float, rs: float, rows=(2048, 4096)) -> list[dict]:
    out = []
    for c in F.prefill_cases(list(rows)):
        scale = c["rows"] / 2048 * (1.0 if c["dtype"] == "bfloat8_b" else 1.5)
        ms = {"all_gather_rows": ag, "reduce_scatter_rows": rs, "all_gather_width": ag}[c["op"]] * scale
        out.append(dict(c, ms=round(ms, 4)))
    return out


def _p2p(one: float, three: float) -> list[dict]:
    return [dict(c, us_slope=one if c["line_hops"] == 1 else three, us_per_call=99.0) for c in F.p2p_cases()]


def test_slab_totals_match_prefill_probes_arithmetic():
    pre = _prefill(0.1167, 0.1858)
    s = F.slab_totals(pre, [2048, 4096])
    assert s["2048/bfloat8_b"] == PP.slab_ccl_ms(pre, 2048, "bfloat8_b") == round(49 * 2 * (0.1167 + 0.1858), 3)
    assert s["4096/bfloat8_b"] == round(49 * 2 * 2 * (0.1167 + 0.1858), 3)
    assert s["2048/bfloat8_b"] == pytest.approx(F.D3_LINE_SLAB_MS, abs=0.01)                  # D3's own per-call numbers give D3's total
    pre[1]["error"] = "RuntimeError: x"                                                          # reduce_scatter 2048 bf16 failed
    assert F.slab_totals(pre, [2048])["2048/bfloat16"] is None


def test_hop_costs_and_the_decode_estimate():
    h = F.hop_costs(_p2p(4.0, 5.2))
    assert h["5120B"] == {"one_hop_us": 4.0, "three_hop_us": 5.2, "per_hop_us": 0.6}
    d = F.decode_estimate(h)
    assert d["hops_saved_per_round"] == 1 and d["rounds_per_step"] == 288
    assert d["saved_us_per_round"] == 0.6 and d["saved_ms_per_step"] == pytest.approx(0.6 * 288 / 1000)
    assert F.decode_estimate({}) is None


def _report(variant: str, ag: float, rs: float, one: float, three: float, **extra) -> dict:
    r = {"variant": variant, "fabric_requested": F.VARIANTS[variant].fabric, "rows": [2048, 4096], "prefill": _prefill(ag, rs),
         "small": [dict(c, us_slope=10.0 if variant == "line" else 8.0) for c in F.small_cases()],
         "p2p": _p2p(one, three) if F.VARIANTS[variant].p2p else [], "close_errors": []}
    r.update(extra)
    return r


def test_compare_puts_each_variant_beside_the_line():
    line = _report("line", 0.12, 0.18, 4.0, 5.2, topology={"ring_realized": False})
    ring = _report("ring", 0.12, 0.18, 4.0, 5.2, topology={"fabric_config": "FabricConfig.FABRIC_1D_RING", "ring_realized": False})
    torus = _report("torus2d", 0.06, 0.09, 0, 0, topology={"fabric_config": "FabricConfig.FABRIC_2D_TORUS_X", "ring_realized": True,
                                                            "wrap_edge": True})
    mesh2d = {"variant": "mesh2d", "fabric_requested": "FABRIC_2D", "refused": True, "open_error": "RuntimeError: no"}
    c = F.compare([line, ring, torus, mesh2d])
    assert c["base"] == "line" and c["decode_estimate"]["per_hop_us"] == 0.6
    assert c["variants"]["ring"]["geomean_ratio"] == {"prefill": 1.0, "small": 0.8, "p2p": 1.0}
    t = c["variants"]["torus2d"]
    assert t["ring_realized"] and t["wrap_edge"] and t["geomean_ratio"]["prefill"] == 0.5 and t["geomean_ratio"]["p2p"] is None
    assert t["slab_ccl_ms"]["2048/bfloat8_b"]["ratio"] == 0.5
    assert all(row["ratio"] == 0.5 for row in t["cases"] if row["case"].startswith("prefill/"))
    assert c["variants"]["mesh2d"] == {"fabric_requested": "FABRIC_2D", "refused": True, "open_error": "RuntimeError: no"}
    with pytest.raises(ValueError):
        F.compare([ring])
    with pytest.raises(ValueError):
        F.compare([dict(line, refused=True), ring])


def test_compare_cli_writes_its_file(tmp_path, capsys):
    files = []
    for name, rep in (("line", _report("line", 0.12, 0.18, 4.0, 5.2)), ("ring", _report("ring", 0.1, 0.15, 4.0, 5.2))):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(rep))
        files.append(str(p))
    out = tmp_path / "compare.json"
    assert F.main(["compare", "--out", str(out), *files]) == F.EXIT_OK
    res = json.loads(out.read_text())
    assert res["variants"]["ring"]["slab_ccl_ms"]["2048/bfloat8_b"]["ratio"] == pytest.approx(0.833, abs=0.001)
    assert "ring" in capsys.readouterr().out
    assert F.main(["compare", "--out", str(out), files[1]]) == F.EXIT_USAGE


def test_run_arguments_are_checked_before_anything_is_imported():
    for argv in (["run", "--variant", "ring", "--out", "x.json", "--what", "prefill,bogus"], ["run", "--variant", "ring", "--out", "x.json", "--reps", "0"],
                 ["run", "--variant", "nope", "--out", "x.json"], ["compare", "--out", "x.json", "a.json", "--", "--hardware-profile", "x"]):
        with pytest.raises(SystemExit) as e:
            F.main(argv)
        assert e.value.code == 2


def test_the_wrap_edge_reads_the_neighbour_map():
    line = {"0": {"E": [1, 1]}, "1": {"E": [2, 2], "W": [0, 0]}, "2": {"E": [3, 3], "W": [1, 1]}, "3": {"W": [2, 2]}}
    ring = dict(line, **{"0": {"E": [1, 1], "W": [3, 3]}, "3": {"E": [0, 0], "W": [2, 2]}})
    assert not F.wrap_edge(line) and F.wrap_edge(ring) and not F.wrap_edge({})


def test_the_thermal_guard_stops_at_the_limit(monkeypatch):
    g = F.ThermalGuard(85.0)
    temps = iter([60.0, 70.0, 86.0, 50.0])
    monkeypatch.setattr(g.tl, "sample", lambda: {"chips": [{"chip": 0, "temp_c": next(temps), "therm_trips": 0.0}]})
    assert g.check() is None and g.check() is None
    assert "85" in g.check() and "85" in g.check()                  # once hot, it stays stopped


def _fake_demo(monkeypatch, tmp_path, fail_open: bool = False):
    """Stand-ins for ttnn and the demo's two modules: they record the fabric configs set and the one the open ran with."""
    calls = []
    line_path = tmp_path / F.LINE_DESCRIPTOR_NAME
    line_path.write_text("")
    cfgs = ("FABRIC_1D", "FABRIC_1D_RING", "FABRIC_2D", "FABRIC_2D_TORUS_X", "DISABLED")
    ttnn = types.SimpleNamespace(FabricConfig=types.SimpleNamespace(**{c: c for c in cfgs}),
                                 set_fabric_config=lambda config, **_kw: calls.append(("set", config)))
    sess = types.SimpleNamespace(FABRIC_CONFIG={"config": "FABRIC_1D", "reliability_mode": "STRICT_INIT", "fabric_tensix_config": "DISABLED"})

    def open_partition_b_mesh(_marker, _hp, command_queues):
        calls.append(("open", sess.FABRIC_CONFIG["config"], sess.FABRIC_CONFIG["reliability_mode"]))
        if fail_open:
            raise RuntimeError("route is not an ethernet path")
        return "mesh", {"canonical_logical_route": [0, 1, 2, 3]}

    sess.open_partition_b_mesh = open_partition_b_mesh
    hwp = types.SimpleNamespace(resolve_hardware_profile=lambda name: types.SimpleNamespace(visible_devices="0,1,2,3"),
                                mesh_graph_descriptor_path=lambda hp: line_path)
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setitem(sys.modules, f"{F.PKG}.tools.hardware_profiles", hwp)
    monkeypatch.setitem(sys.modules, f"{F.PKG}.tools.qwen38_chat_session", sess)
    monkeypatch.setenv("TT_VISIBLE_DEVICES", "0,1,2,3")
    return calls, sess, line_path


def test_the_line_opens_as_the_engine_does(monkeypatch, tmp_path):
    calls, sess, line_path = _fake_demo(monkeypatch, tmp_path)
    monkeypatch.setenv("TT_MESH_GRAPH_DESC_PATH", str(line_path))
    _ttnn, mesh, _info = F.open_variant(F.VARIANTS["line"], "tt-quietbox-2", lambda m: None)
    assert mesh == "mesh" and calls == [("open", "FABRIC_1D", "STRICT_INIT")]                  # no fabric call of its own


def test_a_ring_variant_swaps_only_the_fabric_config(monkeypatch, tmp_path):
    for name in ("ring", "torus2d"):
        calls, sess, _ = _fake_demo(monkeypatch, tmp_path)
        monkeypatch.setenv("TT_MESH_GRAPH_DESC_PATH", str(F.RING_DESCRIPTOR))
        F.open_variant(F.VARIANTS[name], "tt-quietbox-2", lambda m: None)
        fabric = F.VARIANTS[name].fabric
        assert calls == [("set", fabric), ("open", fabric, "STRICT_INIT")]                    # set before the route is read, the rest kept
        assert sess.FABRIC_CONFIG["config"] == "FABRIC_1D"                                     # the demo's own config is restored


def test_a_refused_open_leaves_the_fabric_disabled(monkeypatch, tmp_path):
    calls, sess, _ = _fake_demo(monkeypatch, tmp_path, fail_open=True)
    monkeypatch.setenv("TT_MESH_GRAPH_DESC_PATH", str(F.RING_DESCRIPTOR))
    with pytest.raises(RuntimeError, match="ethernet path"):
        F.open_variant(F.VARIANTS["ring"], "tt-quietbox-2", lambda m: None)
    assert calls[-1] == ("set", "DISABLED") and sess.FABRIC_CONFIG["config"] == "FABRIC_1D"


def test_the_descriptor_must_match_the_variant_before_the_fabric_is_touched(monkeypatch, tmp_path):
    calls, _sess, line_path = _fake_demo(monkeypatch, tmp_path)
    monkeypatch.setenv("TT_MESH_GRAPH_DESC_PATH", str(line_path))
    with pytest.raises(RuntimeError, match="TT_MESH_GRAPH_DESC_PATH"):
        F.open_variant(F.VARIANTS["torus2d"], "tt-quietbox-2", lambda m: None)
    monkeypatch.setenv("TT_MESH_GRAPH_DESC_PATH", str(F.RING_DESCRIPTOR))
    with pytest.raises(RuntimeError, match="TT_MESH_GRAPH_DESC_PATH"):
        F.open_variant(F.VARIANTS["mesh2d"], "tt-quietbox-2", lambda m: None)
    monkeypatch.setenv("TT_VISIBLE_DEVICES", "0,1")
    with pytest.raises(RuntimeError, match="TT_VISIBLE_DEVICES"):
        F.open_variant(F.VARIANTS["ring"], "tt-quietbox-2", lambda m: None)
    assert calls == []
