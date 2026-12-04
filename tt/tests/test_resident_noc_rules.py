"""Device-free: the resident decode kernels against the NOC rules of two data-movement kernels on a core (tt/resident/noc_rules.py):
(a) no plain wait on a counter the other kernel of the core raises (incident 2026-12-03 (3)); (b) no plain wait on the other NOC
without the kernel's own noc_local_state_init of it (incident 2026-12-04); one command buffer class and one set of transaction ids per
NOC and core. The cases below that break a rule on the sources' face are proven safe by the roles that run them, and pinned."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "resident"))

import noc_rules as N  # noqa: E402

KDIR = ROOT / "resident" / "qwen36_resident" / "kernels"
MODEL = ROOT / "resident" / "qwen36_resident" / "model.py"

# the decode program's core roles (model.py kernel(..., dm(processor, NOC))): each role's data-movement kernels, own NOC, and the
# NOC expressions its sources use besides noc_index
ROLES = {
    "streamer": [N.Kernel("streamer_reader.cpp", 0, {"noc": (0, 1)}), N.Kernel("streamer_writer.cpp", 1)],
    "hub": [N.Kernel("mlp_hub.cpp", 0)],
    "attn_worker": [N.Kernel("attn_worker_reader.cpp", 1, {"noc": (0, 1), "other_noc": (0,)}),
                    N.Kernel("attn_worker_writer.cpp", 0, {"wb_noc": (0, 1)})],
    "attn_leader": [N.Kernel("attn_leader_reader.cpp", 1), N.Kernel("attn_leader_writer.cpp", 0)],
    "gdn_head": [N.Kernel("gdn_head_reader.cpp", 1), N.Kernel("gdn_head_writer.cpp", 0)],
    "gdn_head_groups": [N.Kernel("gdn_head_reader.cpp", 0), N.Kernel("gdn_head_writer.cpp", 1)],
    "gdn_chunk": [N.Kernel("gdn_chunk_reader.cpp", 1), N.Kernel("gdn_chunk_writer.cpp", 0)],
}
MODEL_NOCS = {  # model.py's dm() per source: (processor, NOC expression; "a|b" a conditional's two)
    "streamer_reader.cpp": {("NCRISC", "NOC0")}, "streamer_writer.cpp": {("BRISC", "NOC1")}, "mlp_hub.cpp": {("BRISC", "NOC0")},
    "attn_worker_reader.cpp": {("NCRISC", "NOC1")}, "attn_worker_writer.cpp": {("BRISC", "NOC0")},
    "attn_leader_reader.cpp": {("NCRISC", "NOC1")}, "attn_leader_writer.cpp": {("BRISC", "NOC0")},
    "gdn_head_reader.cpp": {("NCRISC", "NOC0|NOC1")}, "gdn_head_writer.cpp": {("BRISC", "NOC1|NOC0")},
    "gdn_chunk_reader.cpp": {("NCRISC", "NOC0|NOC1")}, "gdn_chunk_writer.cpp": {("BRISC", "NOC1|NOC0")},
}
# proven safe (the roles never run both sides on one core): a chunk worker's reader (role 1) reads over NOC 0 too when two_nocs
# (dual = two_nocs && role == 1); the worker writer reads on NOC 0 only on the tail core (role >= 2), whose reader stays on NOC 1
ROLE_SPLIT = "attn_worker: the reader's NOC 0 reads run on chunk workers only (dual), the writer's on the tail core only (role >= 2)"
ALLOWED = {
    "attn_worker:attn_worker_reader.cpp:wait:0:reads:attn_worker_writer.cpp": ROLE_SPLIT,
    "attn_worker:attn_worker_writer.cpp:wait:0:reads:attn_worker_reader.cpp": ROLE_SPLIT,
    "attn_worker:cmd:0:rd": ROLE_SPLIT,
}


def _calls():
    return {k.src: N.scan(KDIR / k.src) for ks in ROLES.values() for k in ks}


def test_the_roles_noc_table_is_model_pys():
    got = N.model_nocs(MODEL)
    assert {k: got.get(k) for k in MODEL_NOCS} == MODEL_NOCS
    for role, ks in ROLES.items():
        assert len({k.own for k in ks}) == len(ks), f"{role}: two kernels on one NOC"
        for k in ks:
            (proc, expr), = MODEL_NOCS[k.src]
            assert f"NOC{k.own}" in expr.split("|"), (role, k.src, expr)


def test_no_noc_rule_is_broken_beyond_the_proven_cases():
    calls, seen = _calls(), set()
    for role, ks in ROLES.items():
        everything = N.check(role, ks, calls, {})
        seen |= {key for key, _ in everything}
        bad = [msg for key, msg in everything if key not in ALLOWED]
        assert not bad, "\n".join(bad)
    assert set(ALLOWED) <= seen, f"stale allowances: {set(ALLOWED) - seen}"


def test_every_other_noc_plain_wait_is_synced_first():
    """lesson (b): a plain wait on a NOC other than the kernel's own only after the kernel's noc_local_state_init of that NOC, and the
    init before the kernel's first transaction there (in source order)"""
    calls = _calls()
    found = 0
    for ks in ROLES.values():
        for k in ks:
            cs = calls[k.src]
            for c in cs:
                if c.name not in N.PLAIN_WAITS or c.noc in N.OWN or 1 - k.own not in N.resolve(k, c.noc):
                    continue
                found += 1
                inits = [i for i in cs if i.name == "noc_local_state_init" and i.noc == c.noc]
                assert inits, f"{k.src}:{c.line} {c.text} without noc_local_state_init({c.noc})"
                first = min(x.line for x in cs if x.noc == c.noc and x.name != "noc_local_state_init" and not x.via)
                assert max(i.line for i in inits) < first, (k.src, c.noc)
    assert found >= 3  # (the attention chunk reader, the hub's NOC 1 multicast, the tail writer's deferred write-back)


def test_the_worker_role_split_holds():
    """ROLE_SPLIT: the reader names NOC 0 only through `dual` (two_nocs and a chunk worker); the writer's reads are the tail core's"""
    rsrc = (KDIR / "attn_worker_reader.cpp").read_text()
    assert "const bool dual = two_nocs && role == 1;" in rsrc
    defs = re.findall(r"const uint8_t noc = ([^;]+);", N.strip_comments(rsrc))
    assert defs and all(d.startswith("dual && ") and d.endswith("? other_noc : noc_index") for d in defs), defs
    for c in N.scan(KDIR / "attn_worker_reader.cpp"):
        if c.noc == "other_noc":
            assert "dual" in N.guards(rsrc, c.line), f"attn_worker_reader.cpp:{c.line} {c.text} outside `if (dual)`"
    wsrc = (KDIR / "attn_worker_writer.cpp").read_text()
    assert re.search(r"const bool makes_k = role >= 2 && ", wsrc)
    reads = [c for c in N.scan(KDIR / "attn_worker_writer.cpp") if N.API[c.name][2] == "reads" or c.name == "noc_async_read_barrier"]
    assert len(reads) == 5, [c.text for c in reads]  # (the token state's two reads and their barrier; the k-row copy and its barrier)
    for c in reads:
        g = N.guards(wsrc, c.line)
        assert any("role >= 2" in x or x == "makes_k" for x in g), f"attn_worker_writer.cpp:{c.line} {c.text} not a tail-core read"


def test_transaction_ids_and_their_reset():
    """one kernel of a core uses transaction ids, and it puts the ids back to 0 on both NOCs after its waits (the attention reader after
    its sparse KV tiles, the streamer reader at its end): the core's next kernels read untagged (tt-metal checks clear tags in dynamic-NOC
    mode, brisc.cc:700)"""
    calls = _calls()
    users = {k.src for ks in ROLES.values() for k in ks if any(N.API[c.name][2] in ("trid", "trid_wait") for c in calls[k.src])}
    assert users == {"streamer_reader.cpp", "attn_worker_reader.cpp"}, users
    resets = lambda f: {c.text for c in calls[f] if c.name == "noc_async_read_set_trid" and c.text.startswith("noc_async_read_set_trid(0,")}  # noqa: E731
    assert resets("attn_worker_reader.cpp") == {"noc_async_read_set_trid(0, noc_index)", "noc_async_read_set_trid(0, other_noc)"}
    assert resets("streamer_reader.cpp") == {"noc_async_read_set_trid(0, 0)", "noc_async_read_set_trid(0, 1)"}
    tail = N.strip_comments((KDIR / "streamer_reader.cpp").read_text()).rstrip()
    assert tail.endswith("noc_async_read_set_trid(0, 0);\n    noc_async_read_set_trid(0, 1);\n}"), tail[-200:]
    for c in calls["streamer_reader.cpp"]:
        if c.name == "noc_async_read_barrier_with_trid":
            assert c.noc in ("0", "1"), c.text
        if c.name in N.PLAIN_WAITS:
            assert c.noc in N.OWN, f"streamer_reader.cpp:{c.line} {c.text}: its other NOC is waited on per transaction id only"


def test_the_scanner_finds_the_hazards():
    """the incident shapes: a writer's reads on its NOC while the reader of a two-NOC core waits there (2026-12-03 (3)); a plain wait
    on the other NOC without the sync (2026-12-04); one id on both kernels"""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "r.cpp").write_text("void kernel_main() { const uint8_t o = 1 - noc_index; noc_async_read(a, b, 64, o); "
                                 "noc_async_read_barrier(o); noc_async_read_set_trid(3, o); }")
        (d / "w.cpp").write_text("void kernel_main() { noc_async_read(a, b, 64); noc_async_read_barrier(); "
                                 "noc_async_read_set_trid(3); noc_async_write(b, a, 64); noc_async_write_barrier(); }")
        ks = [N.Kernel("r.cpp", 1, {"o": (0,)}), N.Kernel("w.cpp", 0)]
        keys = {key for key, _ in N.check("t", ks, {k.src: N.scan(d / k.src) for k in ks}, {})}
    assert keys == {"t:r.cpp:wait-other-noc:noc_async_read_barrier(o)", "t:r.cpp:wait:0:reads:w.cpp", "t:w.cpp:wait:0:reads:r.cpp",
                    "t:cmd:0:rd", "t:trid:0"}, keys
