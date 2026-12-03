"""P1 R7 (b) / (c), device-free: the chip-split threshold (RESIDENT_QSA_CS_MIN_BLOCKS -> the kernels' define QSA_CS_MIN_BLOCKS, only off its
default) and the selection rounds' marks in r2_check's qsa_timeline (RESIDENT_QSA_SEL_TS builds)."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
RES = Path(__file__).resolve().parents[1] / "resident"
sys.path.insert(0, str(RES))


def test_the_threshold_define_only_off_its_default(monkeypatch):
    """the default builds get no define (their kernels compile as before); another threshold reaches every kernel as QSA_CS_MIN_BLOCKS"""
    os.environ.setdefault("RESIDENT_MODEL", "flashnext")  # (as test_fn_qsa: the resident package is imported for Flash-Next)
    import qwen36_resident.model as m
    monkeypatch.setattr(m, "QSA_CS_MIN_BLOCKS", m.QSA_CS_MIN_DEFAULT)
    assert m.qsa_cs_min_define() == []
    monkeypatch.setattr(m, "QSA_CS_MIN_BLOCKS", 2048)
    assert m.qsa_cs_min_define() == [("QSA_CS_MIN_BLOCKS", "2048")]


def test_the_header_default_is_the_python_default():
    """qsa_xchg.hpp's kCsMinBlocks comes from the define, 8,192 without it — the value model.py treats as the default"""
    os.environ.setdefault("RESIDENT_MODEL", "flashnext")
    import qwen36_resident.model as m
    src = (RES / "qwen36_resident" / "kernels" / "qsa_xchg.hpp").read_text()
    assert re.search(r"#ifndef QSA_CS_MIN_BLOCKS\n#define QSA_CS_MIN_BLOCKS (\d+)\n#endif", src).group(1) == str(m.QSA_CS_MIN_DEFAULT)
    assert "constexpr uint32_t kCsMinBlocks = QSA_CS_MIN_BLOCKS;" in src


@pytest.mark.parametrize("value,ok", [("511", False), ("512", True), ("2048", True)])
def test_the_threshold_is_at_least_top_k(value, ok):
    """below kTopK = 512 the hub would run the exchange on a dense step (no selection on the leader): refused at import"""
    env = dict(os.environ, RESIDENT_QSA_CS_MIN_BLOCKS=value, TT_VISIBLE_DEVICES="", RESIDENT_MODEL="flashnext")
    code = "import qwen36_resident.model as m; print(m.QSA_CS_MIN_BLOCKS, m.qsa_cs_min_define())"
    r = subprocess.run([sys.executable, "-c", code], cwd=RES, env=env, capture_output=True, text=True, timeout=300)
    if ok:
        assert r.returncode == 0, r.stderr[-2000:]
        assert r.stdout.split()[0] == value
    else:
        assert r.returncode != 0 and "at least kTopK" in r.stderr


class _Model:
    def __init__(self, ts):
        self.ts = ts

    def qsa_timeline(self):
        return self.ts


def test_the_selection_round_marks():
    """r2_check.qsa_timeline: words 11 .. 13 (B1 in, the slot's round-2 histogram sent, T in) after q's arrival [1]; None when the build
    has no marks"""
    os.environ.setdefault("RESIDENT_MODEL", "flashnext")
    import r2_check as RC
    n, W, L = 2, 32, 3
    ts = torch.zeros(n, W, L, 16, dtype=torch.int64)
    for a, t in {1: 1000, 5: 1010, 11: 1030, 12: 1036, 14: 1050, 13: 1090, 6: 1100, 8: 1102, 3: 1140}.items():
        ts[:, :, :, a] = t
    out = RC.qsa_timeline(_Model(ts), 0.5)
    assert out["chunk"]["scores"] == 5.0 and out["chunk"]["b1_in"] == 15.0 and out["chunk"]["r2_sent"] == 18.0
    assert out["chunk"]["t_in"] == 45.0 and out["chunk"]["selection"] == 50.0 and out["tail"]["t_in"] == 45.0
    assert out["chunk"]["sums_sent"] == 25.0  # (P1 R7 (c): word 14, the slot's bins' totals sent)
    ts[:, :, :, 11:15] = 0
    out = RC.qsa_timeline(_Model(ts), 0.5)
    assert out["chunk"]["b1_in"] is None and out["chunk"]["t_in"] is None and out["chunk"]["selection"] == 50.0
