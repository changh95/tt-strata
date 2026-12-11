"""tt/serve/make_run_config.py: the run-config that makes Strata's server start our engine. Device-free."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "serve"))
import make_run_config as M  # noqa: E402


def cfg(**kw):
    return M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", **kw)


def test_the_config_has_what_the_server_reads_and_nothing_that_wedges_it():
    c = cfg()
    assert c["exe"].endswith("tt/engine/strata-tt-engine") and Path(c["exe"]).is_absolute() and Path(c["exe"]).exists()
    assert c["args"][:2] == ["--backend", "demo"] and "--lease-chips" not in c["args"]            # no lease on these hosts (ADR-017)
    assert c["drafting"] == "off" and c["mtp"] is False
    assert "vision" not in c and "parallel" not in c
    assert c["engine_ready_s"] >= 900 and c["tokenizer"] == "/tok" and c["arch"] == "qwen4exp"
    assert c["model_name"].startswith("qwen3.8-flash-next")
    assert c["env"] == {"STRATA_ENGINE_NICE": "0"}              # the server would start the engine at nice +5 on a host with built-in Radeon graphics


def test_the_demo_args_name_the_profile_checkpoint_cache_and_context():
    a = cfg()["args"]
    assert a[a.index("--hardware-profile") + 1] == "tt-quietbox-2"
    assert a[a.index("--checkpoint") + 1] == "/ckpt" and a[a.index("--cache-root") + 1] == "/cache"
    assert a[a.index("--allocated-context") + 1] == "32768"
    assert "--cpus" not in a
    a = cfg(cpus="1-7,9-15")["args"]
    assert a[a.index("--cpus") + 1] == "1-7,9-15"


def test_an_unknown_profile_or_bad_cpus_is_refused():
    with pytest.raises(SystemExit):
        M.build("tray2-41-45-46-47", "/t", "/c", "/k")          # a Galaxy line, not a profile of these hosts
    with pytest.raises(ValueError):
        cfg(cpus="7-1")


def test_cli_writes_valid_json_and_the_server_parses_it(tmp_path):
    out = tmp_path / "cfg.json"
    r = subprocess.run([sys.executable, str(ROOT / "tt/serve/make_run_config.py"), "--profile", "tt-quietbox-2", "--tokenizer", "/t", "--backend", "fake",
                        "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    c = json.loads(out.read_text())
    assert c["args"] == ["--backend", "fake"]
    sys.path.insert(0, str(ROOT))
    server = pytest.importorskip("serve.server")
    parsed = server.parse_config_text(out.read_text(), str(out))
    server.split_joined_args(parsed)
    assert parsed["exe"] == c["exe"] and parsed["args"] == c["args"]
    assert server.engine_nice(server.child_env(parsed)) == 0    # the run-config's env reaches the nice decision (serve/server.py:1203, 4431)


def test_cli_writes_absolute_paths(tmp_path):
    # the server opens `tokenizer` relative to its own cwd and the engine runs in the config's cwd: a relative path breaks one of them
    out = tmp_path / "cfg.json"
    r = subprocess.run([sys.executable, str(ROOT / "tt/serve/make_run_config.py"), "--profile", "tt-quietbox-2", "--tokenizer", "tok",
                        "--checkpoint", "ck", "--cache-root", "cache", "--log", "logs/e.log", "--out", str(out)],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    c = json.loads(out.read_text())
    assert c["tokenizer"] == str(tmp_path / "tok") and c["log"] == str(tmp_path / "logs/e.log")
    a = c["args"]
    assert a[a.index("--checkpoint") + 1] == str(tmp_path / "ck") and a[a.index("--cache-root") + 1] == str(tmp_path / "cache")


def test_the_engines_mtp_and_prefill_options_pass_through_and_the_servers_drafting_stays_off():
    cfg = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", mtp=4, prefill_slab=2048, prefill_event_rows=0)
    a = cfg["args"]
    assert a[a.index("--mtp") + 1] == "4" and a[a.index("--prefill-slab") + 1] == "2048" and a[a.index("--prefill-event-rows") + 1] == "0"
    assert cfg["mtp"] is False and cfg["drafting"] == "off"
    plain = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache")["args"]
    assert "--mtp" not in plain and plain[plain.index("--prefill-slab") + 1] == "2048"          # the slab is the default (P1 stage 1)
    assert "--prefill-slab" not in M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", prefill_slab=None)["args"]


def test_a_pack_and_the_replay_gate_pass_through():
    a = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", pack="/packs/q", pack_tier="Q2_0", replay_gate="report")["args"]
    assert a[a.index("--pack") + 1] == "/packs/q" and a[a.index("--pack-tier") + 1] == "Q2_0" and a[a.index("--replay-gate") + 1] == "report"
    assert "--pack" not in M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache")["args"]


def test_a_packs_replay_records_pass_through():
    a = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", pack="/packs/q", replay_records="/data/rec.jsonl")["args"]
    assert a[a.index("--replay-records") + 1] == "/data/rec.jsonl"
    assert "--replay-records" not in M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache")["args"]


def test_a_packs_own_records_are_found_by_tier(tmp_path):
    assert M.pack_records_default("Q2_0", tmp_path) is None
    (tmp_path / "ref").mkdir()
    (tmp_path / "ref" / "pack-q2_0-greedy-records.jsonl").write_text("{}\n")
    assert M.pack_records_default("Q2_0", tmp_path) == tmp_path / "ref" / "pack-q2_0-greedy-records.jsonl"


def test_the_cli_defaults_are_the_pack_and_mtp_4(tmp_path, monkeypatch):
    pack = tmp_path / "pack"
    pack.mkdir()
    monkeypatch.setattr(M, "DEFAULT_PACK", pack)
    monkeypatch.setattr(M, "DATA", tmp_path)
    tok = tmp_path / "tok"
    tok.mkdir()
    out = tmp_path / "cfg.json"
    base = ["--tokenizer", str(tok), "--profile", "tt-quietbox-2", "--cache-root", str(tmp_path / "c"), "--log", str(tmp_path / "l" / "e.log")]
    M.main([*base, "--out", str(out)])
    a = json.loads(out.read_text())["args"]
    assert a[a.index("--mtp") + 1] == "4" and a[a.index("--pack") + 1] == str(pack)
    M.main([*base, "--out", str(out), "--mtp", "0", "--pack", "none"])
    a = json.loads(out.read_text())["args"]
    assert "--mtp" not in a and "--pack" not in a


def test_the_patched_tree_is_used_when_built(tmp_path):
    tree = tmp_path / "tt-metal-p1"
    assert M.patched_tree_default(tree) is None
    (tree / "ttnn" / "ttnn").mkdir(parents=True)
    (tree / "ttnn" / "ttnn" / "_ttnn.so").write_bytes(b"")
    (tree / "python_env").mkdir()
    assert M.patched_tree_default(tree) == tree
    cfg = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", tt_metal=str(tree))
    assert cfg["env"]["STRATA_TT_METAL"] == str(tree) and cfg["env"]["STRATA_ENGINE_NICE"] == "0"
    assert "STRATA_TT_METAL" not in M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache")["env"]


def test_cli_defaults_131k_slab_forms_and_levers_on_the_patched_tree(tmp_path, monkeypatch):
    tree = tmp_path / "tt-metal-p1"
    (tree / "ttnn" / "ttnn").mkdir(parents=True)
    (tree / "ttnn" / "ttnn" / "_ttnn.so").write_bytes(b"")
    (tree / "python_env").mkdir()
    monkeypatch.setattr(M, "PATCHED_TT_METAL", tree)
    out = tmp_path / "cfg.json"
    base = ["--tokenizer", "/t", "--profile", "tt-quietbox-2", "--pack", "none", "--cache-root", str(tmp_path / "c"), "--log", str(tmp_path / "l" / "e.log"),
            "--out", str(out)]
    M.main(base)
    c = json.loads(out.read_text())
    a = c["args"]
    assert a[a.index("--allocated-context") + 1] == "131072"                      # owner 2026-12-03: serve at 131K like the RTX 5090 bar run
    assert a[a.index("--prefill-slab") + 1] == "2048,1024,512"
    assert c["env"]["STRATA_TT_METAL"] == str(tree) and all(c["env"][k] == v for k, v in M.DEMO_LEVERS.items())
    M.main([*base, "--demo-levers", "off", "--prefill-slab", "2048", "--allocated-context", "32768"])
    c = json.loads(out.read_text())
    a = c["args"]
    assert a[a.index("--prefill-slab") + 1] == "2048" and a[a.index("--allocated-context") + 1] == "32768"
    assert not any(k in c["env"] for k in M.DEMO_LEVERS)
    M.main([*base, "--prefill-slab", "0"])
    assert "--prefill-slab" not in json.loads(out.read_text())["args"]
    M.main([*base, "--prefill-slab", "512,2048"])
    a = json.loads(out.read_text())["args"]
    assert a[a.index("--prefill-slab") + 1] == "2048,512"


def test_cli_on_the_pinned_tree_has_no_levers_and_one_slab_form(tmp_path):
    out = tmp_path / "cfg.json"
    base = ["--tokenizer", "/t", "--profile", "tt-quietbox-2", "--pack", "none", "--tt-metal", "pinned", "--cache-root", str(tmp_path / "c"),
            "--log", str(tmp_path / "l" / "e.log"), "--out", str(out)]
    M.main(base)
    c = json.loads(out.read_text())
    a = c["args"]
    assert a[a.index("--prefill-slab") + 1] == "2048" and "STRATA_TT_METAL" not in c["env"]
    assert not any(k in c["env"] for k in M.DEMO_LEVERS)
    with pytest.raises(SystemExit):
        M.main([*base, "--demo-levers", "on"])
    with pytest.raises(SystemExit):
        M.main([*base, "--prefill-slab", "777"])


def test_the_resident_decode_requires_its_own_records_when_they_exist_and_only_reports_the_demo_paths(tmp_path, monkeypatch):
    tree = tmp_path / "tt-metal-p1"
    (tree / "ttnn" / "ttnn").mkdir(parents=True)
    (tree / "ttnn" / "ttnn" / "_ttnn.so").write_bytes(b"")
    (tree / "python_env").mkdir()
    monkeypatch.setattr(M, "PATCHED_TT_METAL", tree)
    pack = tmp_path / "pack"
    pack.mkdir()
    monkeypatch.setattr(M, "DATA", tmp_path)
    (tmp_path / "ref").mkdir()
    demo_rec = tmp_path / "ref" / "pack-q2_0-greedy-records.jsonl"
    demo_rec.write_text("{}\n")
    out = tmp_path / "cfg.json"
    base = ["--tokenizer", "/t", "--profile", "tt-quietbox-2", "--pack", str(pack), "--cache-root", str(tmp_path / "c"), "--log", str(tmp_path / "l" / "e.log"),
            "--out", str(out), "--decode", "resident"]
    M.main(base)
    a = json.loads(out.read_text())["args"]
    assert a[a.index("--replay-records") + 1] == str(demo_rec) and "--replay-gate" not in a and "--mtp" not in a      # the engine reports them
    res_rec = tmp_path / "ref" / "pack-q2_0-resident-greedy-records.jsonl"
    res_rec.write_text("{}\n")
    assert M.pack_records_default("Q2_0", tmp_path, decode="resident") == res_rec
    M.main(base)
    a = json.loads(out.read_text())["args"]
    assert a[a.index("--replay-records") + 1] == str(res_rec) and a[a.index("--replay-gate") + 1] == "require"
    M.main([*base, "--replay-gate", "report"])
    a = json.loads(out.read_text())["args"]
    assert a[a.index("--replay-gate") + 1] == "report"
    M.main([*base[:-2], "--decode", "demo"])                                              # the demo decode keeps the demo path's records
    a = json.loads(out.read_text())["args"]
    assert a[a.index("--replay-records") + 1] == str(demo_rec) and a[a.index("--mtp") + 1] == "4" and "--decode" not in a


def test_the_resident_decode_is_the_default_where_its_records_exist(tmp_path, monkeypatch):
    tree = tmp_path / "tt-metal-p1"
    (tree / "ttnn" / "ttnn").mkdir(parents=True)
    (tree / "ttnn" / "ttnn" / "_ttnn.so").write_bytes(b"")
    (tree / "python_env").mkdir()
    monkeypatch.setattr(M, "PATCHED_TT_METAL", tree)
    pack = tmp_path / "pack"
    pack.mkdir()
    monkeypatch.setattr(M, "DEFAULT_PACK", pack)
    monkeypatch.setattr(M, "DATA", tmp_path)
    (tmp_path / "ref").mkdir()
    out = tmp_path / "cfg.json"
    base = ["--tokenizer", "/t", "--profile", "tt-quietbox-2", "--pack", str(pack), "--cache-root", str(tmp_path / "c"), "--log", str(tmp_path / "l" / "e.log"),
            "--out", str(out)]
    args = lambda: json.loads(out.read_text())["args"]  # noqa: E731
    M.main(base)                                                                          # no resident records yet: the demo with MTP 4
    assert "--decode" not in args() and args()[args().index("--mtp") + 1] == "4"
    res_rec = tmp_path / "ref" / "pack-q2_0-resident-greedy-records.jsonl"
    res_rec.write_text("{}\n")
    M.main(base)                                                                          # checked: the resident decode, its records required
    a = args()
    assert a[a.index("--decode") + 1] == "resident" and "--mtp" not in a
    assert a[a.index("--replay-records") + 1] == str(res_rec) and a[a.index("--replay-gate") + 1] == "require"
    M.main([*base, "--mtp", "4"])                                                         # an MTP count of its own asks for the demo decode
    assert "--decode" not in args() and args()[args().index("--mtp") + 1] == "4"
    M.main([*base, "--resident-kcb-kb", "48"])
    assert args()[args().index("--resident-kcb-kb") + 1] == "48" and args()[args().index("--decode") + 1] == "resident"
    M.main([*base[:5], "none", *base[6:]])                                                # the original checkpoint has no resident records
    assert "--decode" not in args()
    M.main([*base, "--tt-metal", "pinned"])                                               # the pinned tree has no resident path
    assert "--decode" not in args()
    with pytest.raises(SystemExit):
        M.main([*base, "--decode", "resident", "--mtp", "4"])
    mtp_rec = tmp_path / "ref" / "pack-q2_0-resident-mtp-greedy-records.jsonl"       # the MTP decode's own records: it becomes the default
    mtp_rec.write_text("{}\n")
    M.main(base)
    a = args()
    assert a[a.index("--decode") + 1] == "resident-mtp" and "--mtp" not in a and a[a.index("--resident-kcb-kb") + 1] == "40"
    assert a[a.index("--replay-records") + 1] == str(mtp_rec) and a[a.index("--replay-gate") + 1] == "require"
    M.main([*base, "--decode", "resident"])                                               # the resident decode without MTP stays available
    a = args()
    assert a[a.index("--decode") + 1] == "resident" and a[a.index("--replay-records") + 1] == str(res_rec)
    M.main([*base, "--mtp", "4"])                                                         # and the demo decode with MTP 4
    assert "--decode" not in args() and args()[args().index("--mtp") + 1] == "4"


def test_the_column_expert_layout(tmp_path, monkeypatch):
    """--expert-layout column: the engine's switch with the slab MoE and the resident decode (refused otherwise); its records are the
    path's with -cs, required when made, else every replay only reported."""
    assert "--expert-layout" not in cfg()["args"]
    a = cfg(decode="resident-mtp", prefill_moe="slab", expert_layout="column")["args"]
    assert a[a.index("--expert-layout") + 1] == "column"
    for kw in ({"decode": "demo", "prefill_moe": "slab"}, {"decode": "resident"}, {"backend": "fake"}):
        with pytest.raises(SystemExit, match="column"):
            cfg(expert_layout="column", **kw)
    tree = tmp_path / "tt-metal-p1"
    (tree / "ttnn" / "ttnn").mkdir(parents=True)
    (tree / "ttnn" / "ttnn" / "_ttnn.so").write_bytes(b"")
    (tree / "python_env").mkdir()
    monkeypatch.setattr(M, "PATCHED_TT_METAL", tree)
    pack = tmp_path / "pack"
    pack.mkdir()
    monkeypatch.setattr(M, "DATA", tmp_path)
    (tmp_path / "ref").mkdir()
    rec = tmp_path / "ref" / "pack-q2_0-resident-mtp-slabmoe-greedy-records.jsonl"     # the packed slab path's records: required there
    rec.write_text("{}\n")
    out = tmp_path / "cfg.json"
    base = ["--tokenizer", "/t", "--profile", "tt-quietbox-2", "--pack", str(pack), "--cache-root", str(tmp_path / "c"), "--log",
            str(tmp_path / "l" / "e.log"), "--out", str(out), "--decode", "resident-mtp", "--fabric", "line", "--prefill-qsa", "demo",
            "--prefill-ple", "demo", "--prefill-gr", "demo"]
    args = lambda: json.loads(out.read_text())["args"]  # noqa: E731
    M.main(base)
    assert args()[args().index("--replay-gate") + 1] == "require" and "--expert-layout" not in args()
    M.main([*base, "--expert-layout", "column"])                                     # column: the slab MoE, every replay reported
    a = args()
    assert a[a.index("--expert-layout") + 1] == "column" and a[a.index("--prefill-moe") + 1] == "slab"
    assert a[a.index("--replay-gate") + 1] == "report"
    cs = tmp_path / "ref" / "pack-q2_0-resident-mtp-slabmoe-cs-greedy-records.jsonl"
    cs.write_text("{}\n")
    assert M.pack_records_default("Q2_0", tmp_path, decode="resident-mtp", prefill_moe="slab", expert_layout="column") == cs
    M.main([*base, "--expert-layout", "column"])                                     # its own records: required
    a = args()
    assert a[a.index("--replay-records") + 1] == str(cs) and a[a.index("--replay-gate") + 1] == "require"
    with pytest.raises(SystemExit):
        M.main([*base, "--expert-layout", "column", "--prefill-moe", "demo"])
    with pytest.raises(SystemExit):
        M.main([*base[:-10], "--decode", "demo", "--expert-layout", "column"])


def test_lab_build_schema_args_and_env():
    c = M.build("tt-quietbox-2", "/tok", "", "", backend="lab", allocated_context=131072,
                lab_lib="/b/libstrata_lab.so", lab_model="/m/q2_0", lab_mtp=4,
                lab_router_fmt="bf16", lab_shexp_fmt="bfp8", lab_decode_hifi2=True,
                replay_records="/r/rec.jsonl", replay_gate="require")
    a = c["args"]
    assert a[a.index("--backend") + 1] == "lab"
    assert a[a.index("--lab-lib") + 1] == "/b/libstrata_lab.so"
    assert a[a.index("--lab-model") + 1] == "/m/q2_0"
    assert a[a.index("--context") + 1] == "131072"
    assert a[a.index("--lab-mtp") + 1] == "4"
    assert a[a.index("--lab-router-fmt") + 1] == "bf16"
    assert a[a.index("--lab-shexp-fmt") + 1] == "bfp8"
    assert "--lab-decode-hifi2" in a
    assert a[a.index("--replay-records") + 1] == "/r/rec.jsonl" and a[a.index("--replay-gate") + 1] == "require"
    for forbidden in ("--hardware-profile", "--checkpoint", "--cache-root", "--allocated-context", "--prefill-slab"):
        assert forbidden not in a
    assert c["env"] == {"STRATA_ENGINE_NICE": "0", "TT_Q38_PREFILL_AICLK": "0"}
    assert c["drafting"] == "off" and c["mtp"] is False and c["engine_ready_s"] == 1800
    assert c["log"].endswith("engine-lab.log")

    d = M.build("tt-quietbox-2", "/tok", "", "", backend="lab", allocated_context=262144)
    assert "--lab-router-fmt" not in d["args"] and "--lab-shexp-fmt" not in d["args"] and "--lab-decode-hifi2" not in d["args"]
    assert d["args"][d["args"].index("--context") + 1] == "262144"
    for kw in ({"allocated_context": 4096}, {"allocated_context": 524288}, {"lab_mtp": 5}, {"expert_layout": "column"}):
        with pytest.raises(SystemExit):
            M.build("tt-quietbox-2", "/tok", "", "", backend="lab", **kw)


def test_lab_records_default_matches_a3_and_t1_names(tmp_path):
    (tmp_path / "ref").mkdir()
    assert M.lab_records_default("Q2_0", tmp_path, lab_mtp=4, lab_router_fmt="bf16", lab_shexp_fmt="bfp8", lab_decode_hifi2=True) is None
    r_hifi = tmp_path / "ref" / "pack-q2_0-lab-bm-mtp4-bf16rtr-bfp8sh-hifi2-greedy-records.jsonl"
    r_base = tmp_path / "ref" / "pack-q2_0-lab-bm-mtp4-greedy-records.jsonl"
    r_t1 = tmp_path / "ref" / "pack-q2_0-lab-t1-bf16rtr-bfp8sh-hifi2-greedy-records.jsonl"
    for p in (r_hifi, r_base, r_t1):
        p.write_text("{}\n")
    assert M.lab_records_default("Q2_0", tmp_path, lab_mtp=4, lab_router_fmt="bf16", lab_shexp_fmt="bfp8", lab_decode_hifi2=True) == r_hifi
    assert M.lab_records_default("Q2_0", tmp_path, lab_mtp=4) == r_base
    assert M.lab_records_default("Q2_0", tmp_path, lab_mtp=0, lab_router_fmt="bf16", lab_shexp_fmt="bfp8", lab_decode_hifi2=True) == r_t1


def test_cli_lab_auto_picks_checked_records_resolves_paths_and_server_parses_it(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "DATA", tmp_path)
    model = tmp_path / "lab-weights" / "q2_0-99f2c6a2f433"
    model.mkdir(parents=True)
    (model / "model-bfp4e-bfp8d-mtp.ttq").write_bytes(b"")
    (tmp_path / "ref").mkdir()
    rec = tmp_path / "ref" / "pack-q2_0-lab-bm-mtp4-bf16rtr-bfp8sh-hifi2-greedy-records.jsonl"
    rec.write_text("{}\n")
    out = tmp_path / "lab.json"
    monkeypatch.chdir(tmp_path)
    M.main(["--backend", "lab", "--profile", "tt-quietbox-2", "--tokenizer", "tok", "--lab-lib", "lib.so", "--out", str(out)])
    doc = json.loads(out.read_text())
    a = doc["args"]
    assert doc["tokenizer"] == str(tmp_path / "tok")
    assert a[a.index("--lab-lib") + 1] == str(tmp_path / "lib.so")
    assert a[a.index("--lab-model") + 1] == str(model)
    assert a[a.index("--lab-router-fmt") + 1] == "bf16" and a[a.index("--lab-shexp-fmt") + 1] == "bfp8" and "--lab-decode-hifi2" in a
    assert a[a.index("--replay-records") + 1] == str(rec) and a[a.index("--replay-gate") + 1] == "require"
    assert doc["env"] == {"STRATA_ENGINE_NICE": "0", "TT_Q38_PREFILL_AICLK": "0"}

    # --replay-records none opts out of auto-bound pack records; --pack none opts out of pack model and pack records
    out2 = tmp_path / "lab-norec.json"
    M.main(["--backend", "lab", "--profile", "tt-quietbox-2", "--tokenizer", "tok", "--replay-records", "none", "--out", str(out2)])
    a2 = json.loads(out2.read_text())["args"]
    assert "--replay-records" not in a2 and "--replay-gate" not in a2

    out3 = tmp_path / "lab-nopack.json"
    M.main(["--backend", "lab", "--profile", "tt-quietbox-2", "--tokenizer", "tok", "--pack", "none", "--out", str(out3)])
    a3 = json.loads(out3.read_text())["args"]
    assert "--lab-model" not in a3 and "--replay-records" not in a3 and "--replay-gate" not in a3 and "--lab-decode-hifi2" not in a3

    for bad in (["--mtp", "4"], ["--decode", "resident"], ["--expert-layout", "column"], ["--prefill-slab", "2048"], ["--tt-metal", "pinned"]):
        with pytest.raises(SystemExit):
            M.main(["--backend", "lab", "--profile", "tt-quietbox-2", "--tokenizer", "tok", "--out", str(out), *bad])

    sys.path.insert(0, str(ROOT))
    server = pytest.importorskip("serve.server")
    parsed = server.parse_config_text(out.read_text(), str(out))
    server.split_joined_args(parsed)
    assert parsed["exe"] == doc["exe"] and parsed["args"] == a
    assert server.engine_nice(server.child_env(parsed)) == 0


def test_parallel_and_the_lab_c1_switches(tmp_path):
    """Q-L C1: "parallel": N (lab and fake backends) is what the server turns into --batch N; --lab-users and --lab-prefix-slots pass
    through to the lab engine; the demo backend runs one request at a time and refuses it."""
    lab = dict(backend="lab", allocated_context=131072)
    c = M.build("tt-quietbox-2", "/tok", "", "", parallel=4, lab_prefix_slots=-1, **lab)
    assert c["parallel"] == 4 and "--batch" not in c["args"] and c["args"][c["args"].index("--lab-prefix-slots") + 1] == "-1"
    d = M.build("tt-quietbox-2", "/tok", "", "", lab_users=2, lab_prefix_slots=0, **lab)
    assert d["args"][d["args"].index("--lab-users") + 1] == "2" and "parallel" not in d and "--lab-prefix-slots" not in d["args"]
    assert "parallel" not in M.build("tt-quietbox-2", "/tok", "", "", parallel=1, **lab)
    assert "parallel" not in M.build("tt-quietbox-2", "/tok", "", "", **lab) and "--lab-users" not in M.build("tt-quietbox-2", "/tok", "", "", **lab)["args"]
    assert cfg(backend="fake", parallel=3)["parallel"] == 3
    for kw in ({"parallel": 9}, {"parallel": 0}, {"lab_users": 9}, {"lab_users": 0}, {"lab_prefix_slots": 49}, {"lab_prefix_slots": -2}):
        with pytest.raises(SystemExit):
            M.build("tt-quietbox-2", "/tok", "", "", **lab, **kw)
    for kw in ({"parallel": 2}, {"backend": "fake", "lab_users": 2}, {"backend": "fake", "lab_prefix_slots": -1}):
        with pytest.raises(SystemExit):
            cfg(**kw)

    out = tmp_path / "lab-par.json"
    M.main(["--backend", "lab", "--profile", "tt-quietbox-2", "--tokenizer", "tok", "--pack", "none", "--parallel", "4",
            "--lab-prefix-slots", "-1", "--out", str(out)])
    doc = json.loads(out.read_text())
    assert doc["parallel"] == 4 and doc["args"][doc["args"].index("--lab-prefix-slots") + 1] == "-1"
    for bad in (["--backend", "demo", "--parallel", "2"], ["--backend", "fake", "--lab-users", "2"]):
        with pytest.raises(SystemExit):
            M.main(["--profile", "tt-quietbox-2", "--tokenizer", "tok", "--out", str(tmp_path / "x.json"), *bad])

    sys.path.insert(0, str(ROOT))
    server = pytest.importorskip("serve.server")
    parsed = server.parse_config_text(out.read_text(), str(out))
    server.split_joined_args(parsed)
    assert server.parallel_args(parsed, list(parsed["args"])) == ["--batch", "4"]      # the arch is qwen4exp: --batch, not --parallel
    assert server.parallel_slots(parsed) == 4
