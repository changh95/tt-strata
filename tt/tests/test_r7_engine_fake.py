"""tt/resident/r7_engine.py (P1 R7, resident-mtp): the speculative resident decode on fake_mesh's host-only mesh with a fake view of the demo's
state (test_r6_engine's 4 layers, plus the MTP layer's caches and zero experts): build (the tables, the main model with the feed, the draft model
on the MTP caches with the main's LM head; every program once), capture, start from the demo's state (the hand-off into the verify layouts,
the 13 raw-key rings with the demo's mapper) and from zero (a teacher-forced prompt), steps, reset, close. CPU only; reads the Q2_0 pack and the
checkpoint's MTP weights (slow). In a child process with the engine's environment for resident-mtp."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
for p in ("tt/resident", "tt/quant", "tt/tools", "tt/tests"):
    sys.path.insert(0, str(ROOT / p))
PACK = Path("/home/ttuser/experiments/strata/strata-data/packs/ista-qwen3.8-flash-next-gsq-rco")
CKPT = Path("/home/ttuser/experiments/strata/strata-data/checkpoint/f5d08274bafd")
pytestmark = [pytest.mark.slow, pytest.mark.skipif(not (PACK.exists() and CKPT.exists()), reason="the Q2_0 pack and the checkpoint")]


def test_the_speculative_resident_decode_runs_its_calls_on_the_fake_mesh():
    env = {**os.environ, "RESIDENT_MODEL": "flashnext", "RESIDENT_QSA_INPLACE": "1", "TT_VISIBLE_DEVICES": "", "RESIDENT_KCB_EXTRA_KB": "48",
           "RESIDENT_PLE_RAM": "0", "RESIDENT_QSA_CHIPSPLIT": "0",  # (as the engine runs resident-mtp: resident_env)
           "PYTHONPATH": ":".join([str(ROOT / p) for p in ("tt/tests", "tt/resident", "tt/quant", "tt/tools", "tt/engine")]
                                  + [os.environ.get("PYTHONPATH", "")])}
    r = subprocess.run([sys.executable, "-c", "import test_r7_engine_fake as t; t._run()"], capture_output=True, text=True, env=env, timeout=2400)
    assert r.returncode == 0 and "r7 fake-mesh run ok" in r.stdout, (r.stdout[-2000:], r.stderr[-4000:])


def _run():
    import ttnn
    import fake_mesh
    import fn_moe as M
    import fn_mtp
    import r7_engine
    from r3_check import router_inputs
    from test_r6_engine import _fake_view
    from engine_resident import QsaView
    with fake_mesh.fake_ttnn() as mesh:
        view, d = _fake_view(mesh)
        C = view.allocated_context
        rep = ttnn.ReplicateTensorToMesh(mesh)
        dev = lambda t, lay: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=lay, device=mesh, mesh_mapper=rep)  # noqa: E731
        view.mtp = QsaView(48, dev(torch.zeros(1, 1, C, 512), ttnn.ROW_MAJOR_LAYOUT), dev(torch.zeros(1, 1, C // 4 + 32, 128), ttnn.TILE_LAYOUT),
                           dev(torch.zeros(1, 1, 32, 128), ttnn.TILE_LAYOUT), dev(torch.randn(1, 1, 32, 128), ttnn.TILE_LAYOUT))
        lay = fn_mtp.mtp_moe(fn_mtp.MtpSource()).layer(0, "bf8")
        zero = router_inputs(mesh, [lay], M.live_ring_order(mesh), None)
        view.mtp_routed = (zero["w01"][0], zero["w2"][0])
        r7_engine.ResidentSpecDecode.check_records = False  # (the fake mesh's read-backs are zeros)
        r = r7_engine.ResidentSpecDecode.build(view, log=lambda m: None, layers=4)
        assert r.info["resident"].startswith("R7") and r.model.feed_hc and r.draft.hc_fuse is not None
        assert r.draft.w_entries[-1][0] is r.model.w_entries[-1][0]          # (the main model's LM head, no second copy)
        assert r.draft.qsa_ext is not None and r.model.qsa_ext is not None
        r.capture()
        # (the hand-off's writes into the demo's tensors: the 13 raw-key rings only, each with the demo's mapper)
        demo_ids = {id(x) for q in list(view.qsa) + [view.mtp] for x in r7_engine._row(q)[1:]}
        demo_ids |= {id(t) for _, t in list(view.gdn_recurrent) + list(view.gdn_history)} | {id(view.ple_history)}
        sentinel, writes = object(), []
        r7_engine.demo_mapper = lambda mesh: sentinel
        from_torch, copy = ttnn.from_torch, ttnn.copy_host_to_device_tensor

        def from_torch_tagged(*a, mesh_mapper=None, **kw):
            t = from_torch(*a, mesh_mapper=mesh_mapper, **kw)
            t._mapper = mesh_mapper
            return t
        ttnn.from_torch = from_torch_tagged
        ttnn.copy_host_to_device_tensor = lambda host, dev_, *a, **kw: (writes.append((getattr(host, "_mapper", None), id(dev_))),
                                                                        copy(host, dev_, *a, **kw))[1]
        r.start(100, 1919, None, from_demo=True)
        ttnn.from_torch, ttnn.copy_host_to_device_tensor = from_torch, copy
        into_demo = [m_ for m_, d_ in writes if d_ in demo_ids]
        assert len(into_demo) == 2 and all(m_ is sentinel for m_ in into_demo), (len(writes), into_demo)  # (the QSA layer's ring, the MTP's)
        out = r.step()
        assert isinstance(out, list) and 1 <= len(out) <= 2 and r.spec_counts() == (0, 0)  # (the first step's placeholder is no offer)
        out = r.step()
        assert r.spec_counts()[1] == 1
        r.stop()
        r.reset()
        r.start(0, 1919, None, from_demo=False)
        for t in (5, 6, 7, 8):
            assert r.step(force=t) == 0
        out = r.step()                                                       # (the prompt's pairs, then the loop's first step)
        assert isinstance(out, list)
        with pytest.raises(RuntimeError, match="forced token after"):
            r.step(force=3)
        r.stop()
        r.reset()
        with pytest.raises(ValueError, match="greedy only"):
            r.start(0, 1919, None, sampling=(0.8, 20, 0.9, 7), from_demo=False)
        r.close()
    print("r7 fake-mesh run ok", flush=True)
