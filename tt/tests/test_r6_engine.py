"""tt/resident/r6_engine.py (P1 R6): the resident decode the engine imports, on fake_mesh's host-only mesh with a fake view of the demo's
state (4 layers: GDN 0..2 + QSA 3; the routed experts zero tensors as fn_moe.router_inputs makes them): build (every program once), capture,
start from the demo's state and from zero, step (greedy, teacher forcing, R6.1 sampled), the hand-off images, reset, close. CPU only (TT_VISIBLE_DEVICES
empty); reads the Q2_0 pack (slow: the 4 layers, the full LM head). In a child process with the engine's environment
(RESIDENT_MODEL=flashnext, RESIDENT_QSA_INPLACE=1: the resident reads them at import, and other tests import it without)."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
for p in ("tt/resident", "tt/quant", "tt/tools"):
    sys.path.insert(0, str(ROOT / p))
PACK = Path("/home/ttuser/experiments/strata/strata-data/packs/ista-qwen3.8-flash-next-gsq-rco")
pytestmark = [pytest.mark.slow, pytest.mark.skipif(not PACK.exists(), reason="the Q2_0 pack")]


def _fake_view(mesh, C=4096, layers=4):
    import ttnn
    import fn_moe as M
    import pack_source
    rep, per = ttnn.ReplicateTensorToMesh(mesh), ttnn.ShardTensorToMesh(mesh, dim=0)
    dev = lambda t, dt, lay, m=rep: ttnn.from_torch(t, dtype=dt, layout=lay, device=mesh, mesh_mapper=m)  # noqa: E731
    from engine_resident import QsaView  # (the engine's own view type: r6-s1-idle failed on it)
    g = torch.Generator().manual_seed(0)
    qsa = []
    for L in range(3, layers, 4):
        qsa.append(QsaView(L, dev(torch.zeros(1, 1, C, 512), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
                           dev(torch.zeros(1, 1, C // 4 + 32, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT),
                           dev(torch.zeros(1, 1, 32, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT),
                           dev(torch.randn(1, 1, 32, 128, generator=g), ttnn.bfloat16, ttnn.TILE_LAYOUT)))
    gdn = [L for L in range(layers) if L % 4 != 3]
    rec = [(L, dev(torch.randn(4, 12, 128, 128, generator=g), ttnn.float32, ttnn.TILE_LAYOUT, per)) for L in gdn]
    hist = [(L, dev(torch.randn(4, 1, 32, 2560, generator=g), ttnn.bfloat16, ttnn.TILE_LAYOUT, per)) for L in gdn]
    pleh = dev(torch.randn(4, 9, 4, 640, generator=g), ttnn.bfloat16, ttnn.TILE_LAYOUT, per)
    pack = pack_source.Pack.from_dir(str(PACK), "Q2_0")
    pm = M.PackMoe(str(PACK), "Q2_0")
    import flashnext as F
    from qwen36_resident.model import Dims
    d = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x, vocab=F.VOCAB)
    lays = [pm.layer(L) for L in range(layers)]
    from r3_check import router_inputs
    zero = router_inputs(mesh, lays, M.live_ring_order(mesh), None)
    routed = [(L, zero["w01"][L], zero["w2"][L]) for L in range(layers)]
    return SimpleNamespace(mesh=mesh, allocated_context=C, qsa=qsa, gdn_recurrent=rec, gdn_history=hist, ple_history=pleh,
                           routed=routed, pack=pack, rope_rows=None, ple_lookup=None, chain=None), d


def test_the_resident_decode_runs_its_calls_on_the_fake_mesh():
    import subprocess
    env = {**os.environ, "RESIDENT_MODEL": "flashnext", "RESIDENT_QSA_INPLACE": "1", "TT_VISIBLE_DEVICES": "",
           "RESIDENT_KCB_EXTRA_KB": os.environ.get("RESIDENT_KCB_EXTRA_KB", "48"), "RESIDENT_PLE_RAM": "0", "RESIDENT_QSA_CHIPSPLIT": "1",  # (as the engine runs it: resident_env)
           "PYTHONPATH": ":".join([str(ROOT / "tt" / "tests")] + [str(ROOT / p) for p in ("tt/resident", "tt/quant", "tt/tools", "tt/engine")]
                                  + [os.environ.get("PYTHONPATH", "")])}
    r = subprocess.run([sys.executable, "-c", "import test_r6_engine as t; t._run()"], capture_output=True, text=True, env=env,
                       timeout=1800)
    assert r.returncode == 0 and "r6 fake-mesh run ok" in r.stdout, (r.stdout[-2000:], r.stderr[-4000:])


def _run():
    import ttnn
    import fake_mesh
    import r6_engine
    with fake_mesh.fake_ttnn() as mesh:
        view, _ = _fake_view(mesh)
        r = r6_engine.ResidentDecode.build(view, log=lambda m: None, layers=4)
        assert r.info["resident"] == "R6" and r.model.qsa_ext is not None
        # (l1_pack: every persistent L1 buffer but the host-read ones and the semaphores lies in ONE arena, buffers of disjoint core
        # sets sharing its range)
        m = r.model
        a = m.arena_t.buffer_address()
        size = next(b for n, _, b, _ in m.l1_report if n == "self.arena_t")
        assert {n for n, *_ in m.l1_report} <= {"self.arena_t", "self.cand_stage_t", "self.argmax_t", "global_semaphore"}
        for t in (m.qsa_sel_lead_t, m.qsa_sel_w_t, m.moe_rec_t, m.moe_lists_t, m.o_in_t, m.logits_t, m.qsa_x_t):
            assert a <= t.buffer_address() < a + size
        # (R4.3d in the arena: the hub's exchange buffer (6,400 words) after the route lists, the leader's selection buffer with the
        # exchange areas (12,544 words) and its m slots after it: the arena ends at the leader's)
        import qwen36_resident.model as model_mod
        assert model_mod.QSA_CHIPSPLIT and model_mod.QSA_X_WORDS == 6400
        lists_end = m.moe_lists_t.buffer_address() + 512 * m.moe_rows * 4
        assert lists_end <= m.qsa_x_t.buffer_address() and m.qsa_x_t.buffer_address() + 4 * 6400 <= a + size
        assert m.qsa_sel_lead_t.buffer_address() + 4 * 12544 <= a + size
        r.capture()
        # (r6-s2-handoff: a host write into a demo-owned tensor must use the demo's 2-D mapper (r6_engine.demo_mapper), or the
        # tensor's topology is re-tagged and the demo's next validate_tensor refuses it; the fake mesh has no topology, so the writes
        # into the view's tensors are recorded with their mappers)
        demo_ids = {id(x) for q in view.qsa for x in (q.packed_kv_cache, q.compressed_index_cache, q.raw_key_ring, q.kept_raw)}
        demo_ids |= {id(t) for _, t in list(view.gdn_recurrent) + list(view.gdn_history)} | {id(view.ple_history)}
        demo_ids |= {id(t) for row in view.routed for t in row[1:]}
        sentinel, writes = object(), []
        r6_engine.demo_mapper = lambda mesh: sentinel
        from_torch, copy = ttnn.from_torch, ttnn.copy_host_to_device_tensor

        def from_torch_tagged(*a, mesh_mapper=None, **kw):
            t = from_torch(*a, mesh_mapper=mesh_mapper, **kw)
            t._mapper = mesh_mapper
            return t
        ttnn.from_torch = from_torch_tagged
        ttnn.copy_host_to_device_tensor = lambda host, dev, *a, **kw: (writes.append((getattr(host, "_mapper", None), id(dev))),
                                                                       copy(host, dev, *a, **kw))[1]
        r.start(100, 1919, None, from_demo=True)
        r.reset()
        ttnn.from_torch, ttnn.copy_host_to_device_tensor = from_torch, copy
        into_demo = [m_ for m_, d_ in writes if d_ in demo_ids]
        assert len(into_demo) == 1 and all(m_ is sentinel for m_ in into_demo), (len(writes), into_demo)  # (the one QSA layer's ring)
        r.start(100, 1919, None, from_demo=True)
        t = r.step()
        assert isinstance(t, int) and r.p == 101
        r.step(force=7)
        img = r.read_images()
        assert set(img) == {"state", "hist", "ple_ring", "token"}
        demo = dict(recurrent={L: torch.zeros(4, 12, 128, 128) for L in r.gdn_l},
                    history={L: torch.zeros(4, 32, 2560, dtype=torch.bfloat16) for L in r.gdn_l},
                    ple_history=torch.zeros(4, 9, 4, 640, dtype=torch.bfloat16), ple_context=None, token=1919)
        exp = r.expected_images(demo, 100)
        assert set(exp) == set(img)
        r.reset()
        r.start(0, 1919, None, from_demo=False)
        r.step(force=5)
        r.stop()
        # (R6.1: a sampled request — the streamers' lists on, drawn on the host; greedy parameters keep the argmax records)
        assert r.samples and r.model.cand
        r.reset()
        r.start(0, 1919, None, sampling=(0.8, 20, 0.9, 7), from_demo=False)
        assert r.model.cand_on
        t = r.step()
        assert isinstance(t, int) and r.p == 1
        r.stop()
        r.reset()
        r.start(0, 1919, None, sampling=(0.0, 20, 1.0, 7), from_demo=False)
        assert not r.model.cand_on and r.sampling is None
        r.step()
        r.stop()
        r.close()
    print("r6 fake-mesh run ok", flush=True)


def test_by_layer_takes_the_engines_qsa_view_rows():
    """r6-s1-idle (2026-12-03) failed: the engine hands QsaView dataclasses, the resident indexed rows as tuples."""
    import types
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "resident" / "r6_engine.py").read_text()
    ns = {}
    exec(src[src.index("def _row(r):"): src.index("class ResidentDecode")], ns)
    Q = types.SimpleNamespace
    rows = [Q(layer=7, packed_kv_cache="kv7", compressed_index_cache="c7", raw_key_ring="r7", kept_raw="k7"),
            Q(layer=3, packed_kv_cache="kv3", compressed_index_cache="c3", raw_key_ring="r3", kept_raw="k3")]
    assert ns["_by_layer"](rows, [3, 7], "QSA caches") == [(3, "kv3", "c3", "r3", "k3"), (7, "kv7", "c7", "r7", "k7")]
    assert ns["_by_layer"]([(1, "a", "b"), (0, "c", "d")], [0, 1], "routed") == [(0, "c", "d"), (1, "a", "b")]
