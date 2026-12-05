"""The column-split BF4 expert cache (P1 MoE balance, docs/tt/moe-balance-plan.md §3, item a): the BF4 tile decoder and
tt/tools/expert_cs_cache.py on small caches of the demo's form (the map itself: test_slab_bf4_layout.py). Device-free."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT))
sys.path.insert(0, str(TT / "tools"))
import bfp  # noqa: E402
import expert_cs_cache as X  # noqa: E402

E = 2                                        # experts per chip in the small caches


def test_bfp4_tile_bytes_round_trip():
    rng = np.random.default_rng(5)
    x = (rng.standard_normal((3, 32, 32)) * np.exp2(rng.integers(-8, 4, (3, 32, 1)))).astype(np.float32)
    raw = bfp.pack_bfp4_tiles(x)
    assert raw.shape == (3, 576)
    assert np.array_equal(bfp.unpack_bfp4_tiles(raw), bfp.quantize(x, 3, axis=-1))
    # one face row by hand: exponent byte of face 1 (top right) row 0 is byte 16; its codes start at byte 64 + 128
    t = np.zeros((32, 32), np.float32)
    t[0, 16:32] = [1.0, -1.5, 0, 0.75] + [0] * 12
    raw = bfp.pack_bfp4_tiles(t)
    assert raw[16] == 127 and raw[0] == 0
    assert raw[64 + 128] == (4 | ((8 | 6) << 4)) and raw[64 + 129] == 3 << 4                # (1.0, -1.5), (0, 0.75): code / 4
    assert np.array_equal(bfp.unpack_bfp4_tiles(raw), t)


def demo_like_cache(root: Path, per: int, seed: int) -> Path:
    """A cache of the demo's form with per experts a chip and random bytes: <root>/bf4-experts/<id>/ with its manifest"""
    rng = np.random.default_rng(seed)
    ident = root / "bf4-experts" / "ab12"
    layers = {}
    for ns, li in (("backbone", 0), ("backbone", 1), ("mtp", 0)):
        rec = dict(namespace=ns, layer_index=li, expert_ranges=[[per * c, per * c + per] for c in range(4)], ring_size=8)
        for name, blocks in (("w0_w1", 10), ("w2", 5)):
            rel = f"{ns}/layer-{li:02d}/{name}_dtype_BFLOAT4_B_layout_TILE.tensorbin"
            p = ident / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            header = bytes(range(48))
            body = rng.integers(0, 256, 4 * 8 * per * blocks * 40 * 576, dtype=np.uint8)
            body.reshape(-1, 576)[:, :64] = rng.integers(110, 140, (body.size // 576, 64))   # (exponents of finite values)
            p.write_bytes(len(header).to_bytes(8, "little") + header + body.tobytes())
            rec[name] = dict(name=name, relative_path=rel, bytes=p.stat().st_size, sha256=X.sha256_file(p), dtype="BFLOAT4_B",
                             layout="TILE", logical_shape=[8, 1, 4 * per, blocks, 320, 128])
        layers[f"{ns}:{li}"] = rec
    man = dict(format_version=3, identity=dict(dtype="BFLOAT4_B", routed_experts=4 * per), identity_key="ab12",
               created_utc="2026-12-01T00:00:00Z", created_host="h", updated_utc="2026-12-01T00:00:00Z", layers=layers)
    (ident / "manifest.json").write_text(json.dumps(man))
    return ident


def test_the_converter_writes_a_cache_of_the_demos_form_and_its_check_passes(tmp_path):
    src = demo_like_cache(tmp_path, E, 6)
    assert X.main(["convert", "--src", str(src), "--layers", "backbone:1"]) == 0
    assert X.main(["convert", "--src", str(src)]) == 0                         # (the rest; layer 1 again, the same bytes)
    out = tmp_path / "bf4-experts-cs" / "ab12"
    sm, man = json.loads((src / "manifest.json").read_text()), json.loads((out / "manifest.json").read_text())
    assert set(man) == set(sm) and man["identity"] == sm["identity"] and man["identity_key"] == sm["identity_key"]
    for key, rec in sm["layers"].items():
        new = man["layers"][key]
        assert set(new) == set(rec)
        for name in X.NAMES:
            assert {k: v for k, v in new[name].items() if k != "sha256"} == {k: v for k, v in rec[name].items() if k != "sha256"}
            assert new[name]["sha256"] != rec[name]["sha256"]
            p = out / new[name]["relative_path"]
            assert p.read_bytes()[:56] == (src / rec[name]["relative_path"]).read_bytes()[:56]     # the demo's header
    assert X.main(["check", "--src", str(src), "--decode", "3"]) == 0


def test_the_check_catches_a_moved_tile_and_a_changed_source(tmp_path):
    src = demo_like_cache(tmp_path, E, 8)
    assert X.main(["convert", "--src", str(src), "--layers", "backbone:0"]) == 0
    out = tmp_path / "bf4-experts-cs" / "ab12"
    p = out / "backbone/layer-00/w2_dtype_BFLOAT4_B_layout_TILE.tensorbin"
    raw = bytearray(p.read_bytes())
    t0, t1 = 8 + 48 + 3 * 576, 8 + 48 + 4 * 576                                # two tiles of chip 0, position 0, expert 0
    raw[t0:t0 + 576], raw[t1:t1 + 576] = raw[t1:t1 + 576], raw[t0:t0 + 576]
    os.chmod(p, 0o644)
    p.write_bytes(bytes(raw))
    with pytest.raises(AssertionError, match="sha256"):
        X.main(["check", "--src", str(src), "--layers", "backbone:0"])
    man = json.loads((out / "manifest.json").read_text())
    man["layers"]["backbone:0"]["w2"]["sha256"] = X.sha256_file(p)              # (the hash made to match: the map must catch it)
    (out / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(AssertionError, match="down tile"):
        X.main(["check", "--src", str(src), "--layers", "backbone:0"])
    sm = json.loads((src / "manifest.json").read_text())
    sm["layers"]["backbone:0"]["w0_w1"]["sha256"] = "0" * 64
    (src / "manifest.json").write_text(json.dumps(sm))
    with pytest.raises(SystemExit, match="source cache changed"):
        X.main(["check", "--src", str(src), "--layers", "backbone:0"])
