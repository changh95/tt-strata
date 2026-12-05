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


# ---- the column split (P1 MoE balance, docs/tt/moe-balance-plan.md §3) -------------------------------------------------------------

def tagged_global(rows, cols, base, g0):
    """tagged() for chip experts g0 .. g0 + E - 1: tile (a, b) of global expert g = base + g * 1e6 + a * 1000 + b"""
    return tagged(rows, cols, base + g0 * 1_000_000)


def packed_chips(m, make):
    """The four chips' packed tensors, concatenated on dim 2 as the demo splits them (w01 [8, 1, 4 E, 10, 320, 128], w2 [.., 5, ..]),
    and their tiles [4, 8, E, blocks, 40, 32, 32]; make(chip) -> (w0, w1, w2) of the chip's E experts"""
    p = [pack(m, *make(c)) for c in range(B.CHIPS)]
    cat01, cat2 = torch.cat([x[0] for x in p], dim=2), torch.cat([x[1] for x in p], dim=2)
    return cat01, cat2, torch.stack([B.as_tiles(x[0]) for x in p]), torch.stack([B.as_tiles(x[1]) for x in p])


def test_cs_map_is_a_bijection_on_the_packed_tiles():
    src = B.cs_sources()                                                       # (asserts every slot is filled once)
    used = sorted(v for chip in src for b in chip for v in b)
    want = sorted([(0, s, blk, t) for s in range(B.RING) for blk in range(B.W01_BLOCKS) for t in range(B.BLOCK_TILES)]
                  + [(1, s, blk, t) for s in range(B.RING) for blk in range(B.W2_BLOCKS) for t in range(B.BLOCK_TILES)])
    assert used == want
    assert B.CHIPS * B.RING * B.CS_W01_TILES == B.RING * B.W01_BLOCKS * B.BLOCK_TILES                     # 3,200
    assert B.CHIPS * B.RING * (B.CS_PIECE_TILES - B.CS_W01_TILES) == B.RING * B.W2_BLOCKS * B.BLOCK_TILES  # 1,600
    assert B.CS_W01_BYTES * B.CHIPS == B.W01_BANK_BYTES and B.CS_W2_BYTES * B.CHIPS == B.W2_BANK_BYTES


def test_cs_piece_rows_are_the_specs():
    """§3: W01 row i = K tile 10 b + i, [G c0, U c0, ..., G c4, U c4]; W2 row j = K tile 5 c + j, outputs 10 b .. 10 b + 9"""
    for c in range(B.NT):
        for k in range(B.HT):
            for up in (0, 1):
                chip, b, t = B.cs_w01_slot(c, k, up)
                assert chip == c // 5 and b == k // 10 and divmod(t, B.CS_ROW) == (k - 10 * b, 2 * (c - 5 * chip) + up)
                assert B.cs_w01_byte(7, t) == 7 * 57_600 + t * 576
    for n in range(B.NT):
        for h in range(B.HT):
            chip, b, t = B.cs_w2_slot(n, h)
            assert chip == n // 5 and b == h // 10 and divmod(t - B.CS_W01_TILES, B.CS_ROW) == (n - 5 * chip, h - 10 * b)
            assert B.cs_w2_byte(7, t) == 7 * 28_800 + (t - 100) * 576


def test_every_gate_up_and_down_tile_lands_where_the_column_split_says(mcu):
    _, _, t01, t2 = packed_chips(mcu, lambda c: (tagged_global(H, N, 1, E * c), tagged_global(H, N, 500_000, E * c),
                                                 tagged_global(N, H, 7, E * c)))
    c01, c2 = B.cs_regroup(t01, t2)
    assert tuple(c01.shape[:4]) == (B.CHIPS, B.RING, B.CHIPS * E, B.CS_W01_TILES)
    for g in range(B.CHIPS * E):
        for k in range(B.HT):
            for c in range(B.NT):
                for up, base in ((0, 1), (1, 500_000)):
                    chip, b, t = B.cs_w01_slot(c, k, up)
                    tile = c01[chip, b, g, t]
                    assert int(tile.min()) == int(tile.max()) == base + g * 1_000_000 + k * 1000 + c, (g, k, c, up)
        for n in range(B.NT):
            for h in range(B.HT):
                chip, b, t = B.cs_w2_slot(n, h)
                tile = c2[chip, b, g, t - B.CS_W01_TILES]
                assert int(tile.min()) == int(tile.max()) == 7 + g * 1_000_000 + n * 1000 + h, (g, n, h)


def test_cs_regroup_alike_on_numpy_and_torch():
    import numpy as np
    rng = np.random.default_rng(2)
    w01 = rng.integers(0, 255, (B.CHIPS, B.RING, E, B.W01_BLOCKS, B.BLOCK_TILES, 5), dtype=np.uint8)
    w2 = rng.integers(0, 255, (B.CHIPS, B.RING, E, B.W2_BLOCKS, B.BLOCK_TILES, 5), dtype=np.uint8)
    a = B.cs_regroup(w01, w2)
    b = B.cs_regroup(torch.from_numpy(w01), torch.from_numpy(w2))
    assert all(np.array_equal(x, y.numpy()) for x, y in zip(a, b))


def test_cs_tensors_hold_every_expert_whole_where_the_bytes_say(mcu):
    """cs_tensors keeps the demo's shapes; a chip's banks (cs_pieces) give every expert's quarter back (cs_unpack_expert), and a bank's
    tiles in order sit at cs_w01_byte / cs_w2_byte"""
    g = torch.Generator().manual_seed(4)
    ws = {c: (torch.randn(1, E, H, N, generator=g), torch.randn(1, E, H, N, generator=g), torch.randn(1, E, N, H, generator=g))
          for c in range(B.CHIPS)}
    w01, w2, _, _ = packed_chips(mcu, lambda c: ws[c])
    c01, c2 = B.cs_tensors(w01, w2)
    assert c01.shape == w01.shape and c2.shape == w2.shape
    pieces = [B.cs_pieces(c01[:, :, c * E:(c + 1) * E], c2[:, :, c * E:(c + 1) * E]) for c in range(B.CHIPS)]
    p01, p2 = torch.stack([p[0] for p in pieces]), torch.stack([p[1] for p in pieces])           # [4, 8, 4 E, 100 | 50, 32, 32]
    for gid in range(B.CHIPS * E):
        w0, w1, wd = (x[0, gid % E] for x in ws[gid // E])
        gate_up, down = B.cs_unpack_expert(p01, p2, gid)
        assert torch.equal(gate_up, torch.cat([w0.T, w1.T])) and torch.equal(down, wd.T), gid
    # a bank's tiles in the order the tensor holds them (as_tiles' flat order) are at the byte helpers' offsets
    flat01 = B.as_tiles(c01[:, :, :E]).reshape(B.RING, -1, 32, 32)                              # chip 0, [8, 4 E x 100, 32, 32]
    flat2 = B.as_tiles(c2[:, :, :E]).reshape(B.RING, -1, 32, 32)
    for gid, t in ((0, 0), (3, 57), (B.CHIPS * E - 1, 99)):
        assert torch.equal(flat01[2, B.cs_w01_byte(gid, t) // B.TILE_BYTES], p01[0, 2, gid, t])
    for gid, t in ((1, 100), (5, 149)):
        assert torch.equal(flat2[6, B.cs_w2_byte(gid, t) // B.TILE_BYTES], p2[0, 6, gid, t - B.CS_W01_TILES])
