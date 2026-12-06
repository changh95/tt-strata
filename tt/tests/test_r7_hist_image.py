"""R7's hand-off conv-history image by scatter maps (r7_engine.hist_scatter_maps, RESIDENT_HIST_IMAGE=scatter; docs/tt/resident-handoff-cost.md
A1) against the engine's own _hist_host image: bit for bit at every position mod 4, with the reused buffer refilled across phases, and the
rest of images_from_demo unchanged. On the verify model's attributes (2 rows, one group, 32 streamers, one copy per GDN layer), as
ResidentModel.__init__ computes them; no device and no model build."""
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
for p in ("resident", "tools"):
    sys.path.insert(0, str(ROOT / "tt" / p))


def _model():
    pytest.importorskip("ttnn")
    os.environ.setdefault("RESIDENT_MODEL", "flashnext")
    from qwen36_resident import common, model
    if common.MODEL != "flashnext":
        pytest.skip("qwen36_resident was imported for another model in this process")
    return model


def _verify_stub(M):
    """the attributes hist_index and _hist_host read on R7's verify model (res:model.py:1387, 1565-1575, 1839)"""
    d = M.Dims(4, 8)
    banks, per, B = d.banks, M.PER_BANK, 2
    qg_bank, qa_bank, it_bank = d.g_cols // M.TILE // banks, d.a_cols // M.TILE // banks, d.It // banks
    nqg, nqa = M.split(qg_bank, per), M.split(qa_bank, per)
    ng = M.split(it_bank, per, qg_bank % per)
    widest = max(max(c for c, _ in nqg), max(c for c, _ in nqa), max(c for c, _ in ng))
    stub = types.SimpleNamespace(d=d, _S=banks * per, _nqg_split=nqg, _qg_bank=qg_bank, _gdn_copies=36, n_gdn=36,
                                 _blk=(M.TILE // B) * -(-widest * B // M.TILE), verify=True, vrows=False, R=2, groups=1, batch=B,
                                 launch_rows=2)
    stub.hist_index = types.MethodType(M.ResidentModel.hist_index, stub)
    stub._hist_host = types.MethodType(M.ResidentModel._hist_host, stub)
    return stub


def _init(e, image):
    """e.hist_image_init(36) under RESIDENT_HIST_IMAGE=image (the variable put back as it was)"""
    before = os.environ.get("RESIDENT_HIST_IMAGE")
    os.environ["RESIDENT_HIST_IMAGE"] = image
    try:
        e.hist_image_init(36)
    finally:
        if before is None:
            del os.environ["RESIDENT_HIST_IMAGE"]
        else:
            os.environ["RESIDENT_HIST_IMAGE"] = before


def _engine(M, image):
    import r7_engine
    stub = _verify_stub(M)
    e = r7_engine.ResidentSpecDecode.__new__(r7_engine.ResidentSpecDecode)
    e.d, e.model, e.state, e.gdn_hist = stub.d, stub, M.State(stub.d, 36, 0, 40, 64, zero=True), [None] * 36
    _init(e, image)
    return e


def _demo(seed):
    g = torch.Generator().manual_seed(seed)
    hist = [[torch.randn(3, 2560, generator=g).to(torch.bfloat16) for _ in range(36)] for _ in range(4)]
    hist[1][5][0, :7] = -0.0                                          # (signed zeros keep their sign)
    return dict(history=hist, ple_history=torch.randn(4, 9, 4, 640, generator=g).to(torch.bfloat16),
                kept_raw=[torch.randn(32, 128, generator=g).to(torch.bfloat16) for _ in range(13)])


def _bits(t):
    return t.to(torch.bfloat16).contiguous().view(torch.int16)


def test_the_scatter_image_is_hist_hosts_image_at_every_phase():
    """positions in every phase, in an order that changes phase each time and comes back (each phase's buffer refilled): the
    scatter image equals _hist_host's bit for bit (the size the device tensor takes: [1152 x 4 chips, 4096]), and so do the PLE ring
    and the raw rings"""
    M = _model()
    fast, full = _engine(M, "scatter"), _engine(M, "full")
    assert fast.hist_image == "scatter" and full.hist_image == "full" and full._hist_maps is None
    for i, position in enumerate([40, 41, 42, 43, 1003, 32054, 41, 4000]):
        demo = _demo(i)
        a, b = fast.images_from_demo(demo, position), full.images_from_demo(demo, position)
        assert a["hist"].dtype == torch.bfloat16 and tuple(a["hist"].shape) == (4608, 4096) == tuple(b["hist"].shape)
        assert torch.equal(_bits(a["hist"]), _bits(b["hist"])), position
        assert torch.equal(a["ple_ring"], b["ple_ring"]) and all(torch.equal(x, y) for x, y in zip(a["raw_ring"], b["raw_ring"]))
    assert int(torch.count_nonzero(_bits(a["hist"]))) <= 1843200          # (9.8% of the image is history; the rest zero)


def test_the_maps_cover_every_history_element_and_leave_the_state_as_it_was():
    """each map writes 1,843,200 elements (36 copies x 4 chips x 80 conv tiles x 32 columns x 5 pair-slot rows), each source element 1 or 2
    times (a pair slot holds ages j and j + 1); the probe gives the State its rows back"""
    import r7_engine
    M = _model()
    stub = _verify_stub(M)
    st = M.State(stub.d, 36, 0, 40, 64, zero=True)
    before = [[t.clone() for t in row] for row in st.hist]
    maps, shape = r7_engine.hist_scatter_maps(stub, st, 36, 4)
    assert len(maps) == r7_engine.HIST_PHASES and shape == (4608, 4096)
    for dst, src in maps:
        assert dst.numel() == src.numel() == 36 * 4 * 80 * 32 * 5 and dst.dtype == src.dtype == torch.int64
        assert int(dst.unique().numel()) == dst.numel()
        hits = torch.bincount(src.long(), minlength=36 * 4 * 3 * 2560)
        assert int(hits.min()) == 1 and int(hits.max()) == 2
    assert all(torch.equal(x, y) for r0, r1 in zip(before, st.hist) for x, y in zip(r0, r1))


def test_the_maps_refuse_another_form():
    import r7_engine
    M = _model()
    stub = _verify_stub(M)
    stub.verify = False
    with pytest.raises(ValueError):
        r7_engine.hist_scatter_maps(stub, M.State(stub.d, 36, 0, 40, 64, zero=True), 36, 4)
    with pytest.raises(ValueError):
        _init(r7_engine.ResidentSpecDecode.__new__(r7_engine.ResidentSpecDecode), "fast")
