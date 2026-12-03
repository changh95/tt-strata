"""tt/slab/bf4_layout.py (P1 RP1): the demo's own BF4 expert packer (ttnn/ttnn/_experimental/moe_compute_utils.py:589-815), run on the CPU
under a stub ttnn that holds only TILE_SIZE, puts every gate, up and down tile where the slab kernels' maps say. Device-free."""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import paths  # noqa: E402
from slab import bf4_layout as B  # noqa: E402

H, N = 2560, 640
E = 2


@pytest.fixture(scope="module")
def mcu():
    """The pinned packer, loaded from its file with a stub ttnn (the packers use only ttnn.TILE_SIZE)."""
    path = paths.TT_METAL / "ttnn" / "ttnn" / "_experimental" / "moe_compute_utils.py"
    if not path.exists():
        pytest.skip(f"no pinned tt-metal at {path}")
    saved = sys.modules.get("ttnn")
    stub = types.ModuleType("ttnn")
    stub.TILE_SIZE = 32
    sys.modules["ttnn"] = stub
    try:
        spec = importlib.util.spec_from_file_location("_slab_mcu", path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        if saved is None:
            del sys.modules["ttnn"]
        else:
            sys.modules["ttnn"] = saved
    return m


def pack(m, w0, w1, w2):
    """The demo's two packers for 2560 / 640 on the 8-bank ring, with the shard maps bf4.py builds (ring_shard_maps)."""
    w01_map = [m._shard_tiles(B.NT, c, B.RING) for c in range(B.RING)]
    gpc = -(-(-(-B.HT // B.RING)) // m.W2_TILES_PER_A2A_ITER_W)
    w2_map = []
    for c in range(B.RING):
        t = m._w2_shard_tiles(B.HT, c, B.NT, B.RING)
        w2_map.append((t - (gpc - 1) * m.W2_TILES_PER_A2A_ITER_W, gpc * m.W2_TILES_PER_A2A_ITER_W - t))
    assert w01_map == list(B.ROLE_TILES)
    p01 = m.prepare_w0_w1_tensor_for_moe_compute(w0, w1, 1, E, H, N, w01_map)
    p2 = m.prepare_w2_tensor_for_moe_compute(w2, 1, E, N, H, w2_map, w01_map)
    assert tuple(p01.shape) == (B.RING, 1, E, B.W01_BLOCKS, 320, 128)
    assert tuple(p2.shape) == (B.RING, 1, E, B.W2_BLOCKS, 320, 128)
    return p01, p2


def tagged(rows, cols, base):
    """[1, E, rows, cols] int64, tile (a, b) of expert e = base + e * 1e6 + a * 1000 + b (constant over the tile)."""
    a = torch.arange(rows // 32).repeat_interleave(32)[:, None]
    b = torch.arange(cols // 32).repeat_interleave(32)[None, :]
    one = base + a * 1000 + b
    return torch.stack([one + e * 1_000_000 for e in range(E)])[None]


def test_every_gate_up_and_down_tile_is_where_the_maps_say(mcu):
    w0, w1, w2 = tagged(H, N, 1), tagged(H, N, 500_000), tagged(N, H, 7)
    p01, p2 = pack(mcu, w0, w1, w2)
    t01, t2 = B.as_tiles(p01), B.as_tiles(p2)
    for e in range(E):
        for k in range(B.HT):
            for c in range(B.NT):
                for up, base in ((0, 1), (1, 500_000)):
                    s, blk, t = B.w01_tile_pos(c, k, up)
                    tile = t01[s, e, blk, t]
                    assert int(tile.min()) == int(tile.max()) == base + e * 1_000_000 + k * 1000 + c, (e, k, c, up)
        for n in range(B.NT):
            for h in range(B.HT):
                s, blk, t = B.w2_tile_pos(n, h)
                tile = t2[s, e, blk, t]
                assert int(tile.min()) == int(tile.max()) == 7 + e * 1_000_000 + n * 1000 + h, (e, n, h)


def test_the_strips_cover_every_block_once_and_hold_exactly_the_roles_tiles():
    used = [(s, b) for r in range(B.RING) for s, b in B.w01_strip_blocks(r)]
    assert sorted(used) == [(s, b) for s in range(B.RING) for b in range(B.W01_BLOCKS)]
    assert [len(B.w01_strip_blocks(r)) for r in range(B.RING)] == list(B.W01_STRIP_BLOCKS)
    for r in range(B.RING):
        cols = range(B.ROLE_COL0[r], B.ROLE_COL0[r] + B.ROLE_TILES[r])
        idx = sorted(B.w01_strip_index(c, k, up) for c in cols for k in range(B.HT) for up in (0, 1))
        assert idx == list(range(B.W01_STRIP_BLOCKS[r] * B.BLOCK_TILES))          # dense, no tile twice
        assert all(B.role_of_col(c) == r for c in cols)
        idx2 = sorted(B.w2_strip_index(n, h) for n in range(B.NT) for h in range(10 * r, 10 * r + 10))
        assert idx2 == list(range(B.W2_STRIP_TILES))
    assert B.w2_rot(0) == [0, 1, 2, 18, 19, 15, 16, 17, 13, 14, 10, 11, 12, 8, 9, 5, 6, 7, 3, 4]   # resident-r3-moe.md §1.4
    assert B.w2_rot(1)[:5] == [3, 4, 0, 1, 2]


def test_the_kernels_strip_formulas(mcu):
    """The arithmetic the kernels use (moe_a_compute.cpp, moe_b_compute.cpp) against the maps."""
    for r in range(B.RING):
        for local in range(B.ROLE_TILES[r]):
            c = B.ROLE_COL0[r] + local
            for k in range(B.HT):
                for up in (0, 1):
                    want = (4 * k + 2 * local + up) if local < 2 else (320 + 2 * k + up)
                    assert B.w01_strip_index(c, k, up) == want
        rot = B.w2_rot(r)
        for q, n in enumerate(rot):
            for o in range(10):
                if o < 4:
                    want = (q // 10) * 40 + 4 * (q % 10) + o
                elif o < 8:
                    want = (2 + q // 10) * 40 + 4 * (q % 10) + o - 4
                else:
                    want = 160 + 2 * q + o - 8
                assert B.w2_strip_index(n, 10 * r + o) == want


def test_unpack_expert_inverts_the_packer(mcu):
    g = torch.Generator().manual_seed(3)
    w0, w1, w2 = (torch.randn(1, E, H, N, generator=g), torch.randn(1, E, H, N, generator=g), torch.randn(1, E, N, H, generator=g))
    p01, p2 = pack(mcu, w0, w1, w2)
    t01, t2 = B.as_tiles(p01), B.as_tiles(p2)
    for e in range(E):
        gate_up, down = B.unpack_expert(t01, t2, e)
        assert torch.equal(gate_up, torch.cat([w0[0, e].T, w1[0, e].T]))
        assert torch.equal(down, w2[0, e].T)
