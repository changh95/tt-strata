"""Where every tile of the demo's packed BF4 experts sits, for kernels that read them in place (P1 RP1, docs/tt/prefill-rp1-slab-moe.md).

The demo stores one (packed_w0_w1, packed_w2) pair per layer (bf4.py:1378-1386): bfloat4_b TILE, HEIGHT_SHARDED in DRAM, per chip
(8, 1, 128, 10, 320, 128) and (8, 1, 128, 5, 320, 128). Shard s holds, per local expert e, one contiguous run of blocks; a block is
10 tile rows x 4 tiles = 40 tiles = 23,040 B, tiles row-major (tile t = 4 i + j). Shard s lives in DRAM bank ring_order[s]
(docs/tt/resident-r3-moe.md §1.1; the demo's qualify_live_bf4_ring, bf4.py:420-463). Byte offsets inside a bank:

    w0_w1:  addr_w01 + e * 230,400 + block * 23,040 + t * 576      block 0..9
    w2:     addr_w2  + e * 115,200 + block * 23,040 + t * 576      block 0..4

This module gives, for the gate (W0 = gate^T, [2560, 640]), up (W1 = up^T) and down (W2 = down^T, [640, 2560]) tiles, the (shard, block,
tile) that holds them, and the index of that tile inside a ring role's "strip" (the role's blocks read back to back, which is how the slab
kernels hold them in L1). The maps are the demo packer's (ttnn/ttnn/_experimental/moe_compute_utils.py:589-815, 20-tile transactions
for 2560/640 on 8 banks); tt/tests/test_slab_bf4_layout.py runs that packer on tagged tensors and checks every tile.

Ring role r (= shard r) owns intermediate tiles ROLE_COLS[r] of W0/W1 ([3, 2, 3, 2, 3, 2, 3, 2] tiles) and output tiles [10 r, 10 r + 10)
of W2. Gate/up:
- even role 2m: shard 2m blocks 0-7 hold the pair (5m, 5m+1), row i of block b = [G(k, 5m), U(k, 5m), G(k, 5m+1), U(k, 5m+1)] with
  k = 10 b + i; the half column 5m+2 is 4 half blocks h (K rows 20 h .. 20 h + 19, two K rows per stored row: [G(k), U(k), G(k+1),
  U(k+1)]), h = 0, 1 in shard 2m blocks 8, 9 and h = 2, 3 in shard 2m+1 blocks 0, 1.
- odd role 2m+1: shard 2m+1 blocks 2-9 hold the pair (5m+3, 5m+4) as above.
Down, role r: blocks 0/1 = outputs 10r..10r+3 over the role's rotated K order positions 0-9 / 10-19; blocks 2/3 = outputs 10r+4..10r+7;
block 4 = outputs 10r+8, 10r+9 as a half block (stored row i = [K rot[2i]: two outputs, K rot[2i+1]: two outputs]). The rotated K order
of role r runs the intermediate chunks of roles r, r-1, ..., r-7 (mod 8) (moe_compute_utils.py:789-807).

The column split (P1 MoE balance, docs/tt/moe-balance-plan.md §3; the section "the column-split layout" below). Chip c holds intermediate
tiles [5 c, 5 c + 5) of all 512 experts; ring position b (bank ring_order[b]) holds W01's K tiles [10 b, 10 b + 10) of them and W2's
outputs [10 b, 10 b + 10). It is stored in the demo's own two tensors per layer: the same shapes, memory configs, mesh split, file
headers and manifest schema (the demo's loader loads it unchanged); only the tiles' meaning changes. In bank ring_order[b], global
expert e (0..511), piece tile t (CS_ROW = 10 tiles a row):

    w0_w1:  addr_w01 + e * 57,600 + t * 576                  t = 10 i + 2 j + up   (i: K tile 10 b + i; j: column 5 c + j)
    w2:     addr_w2  + e * 28,800 + (t - 100) * 576          t = 100 + 10 j + o    (j: K tile 5 c + j; o: output 10 b + o)

The API: cs_w01_slot / cs_w2_slot (where a gate, up or down tile goes: chip, ring position, t); cs_w01_byte / cs_w2_byte (its byte
offset from the tensor's base in that bank); cs_tensors (the demo-shaped packed host tensors -> the column split in the same shapes, to
upload with the demo's memory configs); cs_pieces (one chip's tensors -> its tiles as a bank reads them); cs_regroup (the same on tiles
of any payload, numpy or torch: the cache converter's raw bytes); cs_unpack_expert (an expert's weights back, the oracle's side).
tt/tests/test_slab_bf4_layout.py checks every tile against the demo packer on tagged tensors.
"""
from __future__ import annotations

RING = 8                       # DRAM banks = ring roles = shards
HT, NT = 80, 20                # hidden and intermediate tiles (2560 / 32, 640 / 32)
TILE_BYTES = 576               # bfloat4_b 32 x 32: 64 B of exponents + 512 B of mantissas
BLOCK_TILES = 40               # 10 tile rows x 4 tiles
BLOCK_BYTES = BLOCK_TILES * TILE_BYTES                      # 23,040
W01_BLOCKS, W2_BLOCKS = 10, 5                               # per expert per shard
W01_BANK_BYTES = W01_BLOCKS * BLOCK_BYTES                   # 230,400 per expert per bank
W2_BANK_BYTES = W2_BLOCKS * BLOCK_BYTES                     # 115,200
ROLE_TILES = (3, 2, 3, 2, 3, 2, 3, 2)                       # gate/up columns per ring role (moe_compute_utils._shard_tiles(20, r, 8))
ROLE_COL0 = tuple(sum(ROLE_TILES[:r]) for r in range(RING))  # (0, 3, 5, 8, 10, 13, 15, 18)
W2_ROLE_TILES = 10                                          # output tiles per role
W01_STRIP_BLOCKS = (12, 8, 12, 8, 12, 8, 12, 8)             # an even role reads 2 blocks of its odd neighbour's shard
W01_STRIP_TILES = max(W01_STRIP_BLOCKS) * BLOCK_TILES       # 480: the strip slot the kernels reserve per role
W2_STRIP_TILES = W2_BLOCKS * BLOCK_TILES                    # 200


def role_of_col(c: int) -> int:
    """The ring role that owns gate/up intermediate tile c."""
    for r in range(RING - 1, -1, -1):
        if c >= ROLE_COL0[r]:
            return r
    raise ValueError(c)


def w01_strip_blocks(role: int) -> list[tuple[int, int]]:
    """The (shard, block) runs of a role's gate/up strip, in strip order."""
    if role % 2 == 0:
        return [(role, b) for b in range(W01_BLOCKS)] + [(role + 1, 0), (role + 1, 1)]
    return [(role, b) for b in range(2, W01_BLOCKS)]


def w2_strip_blocks(role: int) -> list[tuple[int, int]]:
    return [(role, b) for b in range(W2_BLOCKS)]


def w01_strip_index(c: int, k: int, up: int) -> int:
    """Index of gate (up=0) / up (up=1) tile (k, c) inside its role's strip: the pair columns at 4 k + 2 local + up, an even role's
    half column at 320 + 2 k + up (the kernels' in1 index)."""
    role = role_of_col(c)
    local = c - ROLE_COL0[role]
    if local < 2:
        return 4 * k + 2 * local + up
    return 8 * BLOCK_TILES + 2 * k + up


def w01_tile_pos(c: int, k: int, up: int) -> tuple[int, int, int]:
    """(shard, block, tile) of gate/up tile (k, c)."""
    role = role_of_col(c)
    blocks = w01_strip_blocks(role)
    i = w01_strip_index(c, k, up)
    shard, block = blocks[i // BLOCK_TILES]
    return shard, block, i % BLOCK_TILES


def w2_rot(role: int) -> list[int]:
    """The intermediate (K) tiles of a role's W2 strip in stored order: the chunks of roles r, r-1, ..., r-7 (mod 8)."""
    out = []
    for j in range(RING):
        src = (role - j) % RING
        out += list(range(ROLE_COL0[src], ROLE_COL0[src] + ROLE_TILES[src]))
    return out


def w2_strip_index(n: int, h: int) -> int:
    """Index of down tile (n, h) (intermediate tile n, output tile h) inside role h // 10's strip."""
    role, o = divmod(h, W2_ROLE_TILES)
    q = w2_rot(role).index(n)
    if o < 4:
        return (q // 10) * BLOCK_TILES + 4 * (q % 10) + o
    if o < 8:
        return (2 + q // 10) * BLOCK_TILES + 4 * (q % 10) + (o - 4)
    return 4 * BLOCK_TILES + 2 * q + (o - 8)


def w2_tile_pos(n: int, h: int) -> tuple[int, int, int]:
    role = h // W2_ROLE_TILES
    i = w2_strip_index(n, h)
    return role, i // BLOCK_TILES, i % BLOCK_TILES


def w01_byte(e: int, shard_block: tuple[int, int]) -> int:
    """Byte offset (from the tensor's buffer address, inside the shard's bank) of local expert e's block."""
    return e * W01_BANK_BYTES + shard_block[1] * BLOCK_BYTES


def w2_byte(e: int, block: int) -> int:
    return e * W2_BANK_BYTES + block * BLOCK_BYTES


# ---- the column-split layout (P1 MoE balance, docs/tt/moe-balance-plan.md §3) -----------------------------------------------------
# Chip c holds intermediate tiles [5 c, 5 c + 5) of every expert: gate / up over hidden K tiles 0..79, down over those K tiles to hidden
# outputs 0..79. Within the chip, ring position b (DRAM bank ring_order[b], as the packed shards) holds per expert one piece of
# CS_PIECE_TILES tiles, 10 a row (tile t): W01 rows i = 0..9 (K tile 10 b + i), each [G c0, U c0, G c1, U c1, ..., G c4, U c4]
# (c_j = 5 c + j); then W2 rows j = 0..4 (K tile 5 c + j), each the outputs 10 b .. 10 b + 9. A chip's columns are packed roles 2 c and
# 2 c + 1's, so the conversion moves whole tiles. Stored as the demo stores the packed layout, in two tensors of the demo's own shapes,
# memory configs and mesh split (a bank holds exactly as many tiles as before: 512 x 100 = 128 x 10 x 40, 512 x 50 = 128 x 5 x 40); only
# the meaning of the tiles changed: the w0_w1 tensor holds the pieces' W01 tiles (t < 100), the w2 tensor their W2 tiles (t - 100). In
# bank ring_order[b], for global expert e: w0_w1 base + e x CS_W01_BYTES + t x 576, w2 base + e x CS_W2_BYTES + (t - 100) x 576.
CHIPS = 4
CS_COLS = NT // CHIPS                                       # 5 intermediate tiles per chip
CS_ROW = 2 * CS_COLS                                        # 10 tiles a row
CS_W01_ROWS = HT // RING                                    # 10 K tiles of W01 per bank
CS_W2_ROWS = CS_COLS                                        # 5 K tiles of W2
CS_W01_TILES = CS_W01_ROWS * CS_ROW                         # 100
CS_PIECE_ROWS = CS_W01_ROWS + CS_W2_ROWS                    # 15
CS_PIECE_TILES = CS_PIECE_ROWS * CS_ROW                     # 150
CS_PIECE_BYTES = CS_PIECE_TILES * TILE_BYTES                # 86,400 per expert per bank (= (230,400 + 115,200) / 4)
CS_W01_BYTES = CS_W01_TILES * TILE_BYTES                    # 57,600: the W01 part, in the w0_w1 tensor
CS_W2_BYTES = CS_PIECE_BYTES - CS_W01_BYTES                 # 28,800: the W2 part, in the w2 tensor


def cs_w01_slot(c: int, k: int, up: int) -> tuple[int, int, int]:
    """(chip, ring position, tile in the piece) of gate (up=0) / up (up=1) tile (k, c)."""
    chip, j = divmod(c, CS_COLS)
    b, i = divmod(k, CS_W01_ROWS)
    return chip, b, i * CS_ROW + 2 * j + up


def cs_w2_slot(n: int, h: int) -> tuple[int, int, int]:
    """(chip, ring position, tile in the piece) of down tile (n, h) (intermediate tile n, hidden output tile h)."""
    chip, j = divmod(n, CS_COLS)
    b, o = divmod(h, W2_ROLE_TILES)
    return chip, b, CS_W01_TILES + j * CS_ROW + o


def cs_w01_byte(e: int, t: int) -> int:
    """Byte offset of piece tile t (< 100) of global expert e from the w0_w1 tensor's base, in its bank"""
    assert 0 <= t < CS_W01_TILES
    return e * CS_W01_BYTES + t * TILE_BYTES


def cs_w2_byte(e: int, t: int) -> int:
    """Byte offset of piece tile t (100 .. 149) of global expert e from the w2 tensor's base, in its bank"""
    assert CS_W01_TILES <= t < CS_PIECE_TILES
    return e * CS_W2_BYTES + (t - CS_W01_TILES) * TILE_BYTES


def cs_sources() -> list:
    """For every (chip, ring position, piece tile): where the packed layout holds that tile, (which, shard, block, tile) with which 0 for
    w0_w1 and 1 for w2 — the same for every expert (expert e of the column split is packed chip e // 128's local expert e % 128). Each
    slot is filled exactly once (asserted)."""
    src = [[[None] * CS_PIECE_TILES for _ in range(RING)] for _ in range(CHIPS)]

    def put(slot, val):
        chip, b, t = slot
        assert src[chip][b][t] is None, (slot, val)
        src[chip][b][t] = val

    for k in range(HT):
        for c in range(NT):
            for up in (0, 1):
                put(cs_w01_slot(c, k, up), (0,) + w01_tile_pos(c, k, up))
    for n in range(NT):
        for h in range(HT):
            put(cs_w2_slot(n, h), (1,) + w2_tile_pos(n, h))
    assert all(v is not None for chip in src for b in chip for v in b)
    return src


_CS_INDEX = None


def cs_index():
    """The gather tables of cs_regroup: per (chip, ring position) the packed (shard, block, tile) of the piece's W01 tiles (100, all in
    w0_w1) and W2 tiles (50, all in w2), as three index lists each"""
    global _CS_INDEX
    if _CS_INDEX is None:
        src = cs_sources()
        out = []
        for c in range(CHIPS):
            row = []
            for b in range(RING):
                w01 = src[c][b][:CS_W01_TILES]
                w2 = src[c][b][CS_W01_TILES:]
                assert all(v[0] == 0 for v in w01) and all(v[0] == 1 for v in w2)
                row.append(tuple(tuple(list(z) for z in zip(*[v[1:] for v in part])) for part in (w01, w2)))
            out.append(row)
        _CS_INDEX = out
    return _CS_INDEX


def cs_regroup(w01, w2):
    """The column split from the packed layout's tiles, numpy or torch, any per-tile payload T (576 bytes, or 32 x 32 values):
    w01 [CHIPS, RING, E, 10, 40, *T], w2 [CHIPS, RING, E, 5, 40, *T] (chip d's local expert e is global expert d E + e) ->
    (cs01 [CHIPS, RING, CHIPS E, 100, *T], cs2 [CHIPS, RING, CHIPS E, 50, *T]): chip c, ring position b, global expert g, piece tile t
    (cs2: t - 100). cs01[c] holds as many tiles as w01[c] (CHIPS E x 100 = E x 10 x 40), in the order the demo's chip-c tensor holds
    its own: stored back in the packed shapes, the column split loads, places and shards as the demo's tensors do."""
    torch_in = type(w01).__module__.split(".")[0] == "torch"
    if torch_in:
        import torch as xp
        empty = lambda shape, like: xp.empty(shape, dtype=like.dtype)        # noqa: E731
        ix = lambda v: xp.tensor(v, dtype=xp.long)                            # noqa: E731
    else:
        import numpy as xp
        empty = lambda shape, like: xp.empty(shape, dtype=like.dtype)        # noqa: E731
        ix = lambda v: xp.asarray(v, dtype=xp.int64)                          # noqa: E731
    C, R, E = w01.shape[:3]
    assert (C, R) == (CHIPS, RING) and tuple(w01.shape[3:5]) == (W01_BLOCKS, BLOCK_TILES), w01.shape
    assert tuple(w2.shape[:5]) == (C, R, E, W2_BLOCKS, BLOCK_TILES) and w2.shape[5:] == w01.shape[5:], (w01.shape, w2.shape)
    T = tuple(w01.shape[5:])
    cs01 = empty((C, R, C * E, CS_W01_TILES) + T, w01)
    cs2 = empty((C, R, C * E, CS_PIECE_TILES - CS_W01_TILES) + T, w2)
    m01 = xp.moveaxis(w01, (1, 3, 4), (0, 1, 2))                              # [RING, blocks, 40, CHIPS, E, *T] (a view)
    m2 = xp.moveaxis(w2, (1, 3, 4), (0, 1, 2))
    for c, row in enumerate(cs_index()):
        for b, ((s1, b1, t1), (s2, b2, t2)) in enumerate(row):
            for m, dst, (s, blk, t) in ((m01, cs01, (s1, b1, t1)), (m2, cs2, (s2, b2, t2))):
                g = m[ix(s), ix(blk), ix(t)]                                  # [n, CHIPS, E, *T]
                dst[c, b] = g.reshape((len(s), C * E) + T).swapaxes(0, 1)
    return cs01, cs2


def cs_tensors(w01, w2):
    """The demo-shaped packed host tensors (torch, any dtype: the demo's prepare_* output with the 4 chips' experts concatenated on dim
    2, as fn_moe.pack_routed builds them), w01 [8, 1, 4 E, 10, 320, 128], w2 [8, 1, 4 E, 5, 320, 128] -> the column split in the same
    shapes: dim 2's chip slice c (ShardTensor2dMesh dims (None, 2)) holds chip c's pieces of all 4 E experts in global order (packed
    chip d's local e is d E + e; with E = 128 the global id). Uploaded with the demo's memory configs (fn_moe.upload_routed), each bank
    holds what cs_w01_byte / cs_w2_byte say."""
    import torch
    E = w01.shape[2] // CHIPS
    t01 = torch.stack([as_tiles(w01[:, :, c * E:(c + 1) * E]) for c in range(CHIPS)])          # [4, 8, E, 10, 40, 32, 32]
    t2 = torch.stack([as_tiles(w2[:, :, c * E:(c + 1) * E]) for c in range(CHIPS)])
    c01, c2 = cs_regroup(t01, t2)                                                                # [4, 8, 4 E, 100 | 50, 32, 32]
    out01 = torch.cat([from_tiles(c01[c].reshape(RING, E, W01_BLOCKS, BLOCK_TILES, 32, 32)) for c in range(CHIPS)], dim=2)
    out2 = torch.cat([from_tiles(c2[c].reshape(RING, E, W2_BLOCKS, BLOCK_TILES, 32, 32)) for c in range(CHIPS)], dim=2)
    return out01, out2


def cs_pieces(w01c, w2c):
    """One chip's column-split tensors (cs_tensors' chip slice, [8, 1, E, 10 | 5, 320, 128]) as its banks hold them: [8, 4 E, 100, 32, 32]
    and [8, 4 E, 50, 32, 32], ring position b, global expert g, piece tile t (w2: t - 100)"""
    t01, t2 = as_tiles(w01c), as_tiles(w2c)
    return (t01.reshape(RING, -1, CS_W01_TILES, 32, 32), t2.reshape(RING, -1, CS_PIECE_TILES - CS_W01_TILES, 32, 32))


def cs_unpack_expert(cs01, cs2, g: int):
    """Global expert g's (gate_up [1280, 2560], down [2560, 640]) (unpack_expert's convention) from cs_regroup's tiles of 32 x 32
    values (torch), every chip's quarter put back"""
    import torch
    gate = torch.empty(HT, NT, 32, 32, dtype=cs01.dtype)
    up = torch.empty_like(gate)
    down = torch.empty(NT, HT, 32, 32, dtype=cs2.dtype)
    for k in range(HT):
        for c in range(NT):
            for up_, dst in ((0, gate), (1, up)):
                chip, b, t = cs_w01_slot(c, k, up_)
                dst[k, c] = cs01[chip, b, g, t]
    for n in range(NT):
        for h in range(HT):
            chip, b, t = cs_w2_slot(n, h)
            down[n, h] = cs2[chip, b, g, t - CS_W01_TILES]
    full = lambda x: x.permute(0, 2, 1, 3).reshape(x.shape[0] * 32, x.shape[1] * 32)   # noqa: E731
    w0, w1, w2 = full(gate), full(up), full(down)                            # [2560, 640], [2560, 640], [640, 2560]
    return torch.cat([w0.T, w1.T], dim=0), w2.T


# ---- the packed tensors -> per-expert weights (host; slab_check's oracle on the device's own BF4 values) ----------------------------
def _index_tables():
    import torch
    g = torch.zeros(HT, NT, 3, dtype=torch.long)
    u = torch.zeros(HT, NT, 3, dtype=torch.long)
    for k in range(HT):
        for c in range(NT):
            g[k, c] = torch.tensor(w01_tile_pos(c, k, 0))
            u[k, c] = torch.tensor(w01_tile_pos(c, k, 1))
    d = torch.zeros(NT, HT, 3, dtype=torch.long)
    for n in range(NT):
        for h in range(HT):
            d[n, h] = torch.tensor(w2_tile_pos(n, h))
    return g, u, d


_TABLES = None


def as_tiles(packed):
    """A chip's packed tensor (8, 1, E, blocks, 320, 128) -> (8, E, blocks, 40, 32, 32): tile t = 4 i + j of each block."""
    s, _, e, b, rows, cols = packed.shape
    return packed[:, 0].reshape(s, e, b, rows // 32, 32, cols // 32, 32).permute(0, 1, 2, 3, 5, 4, 6).reshape(s, e, b, -1, 32, 32)


def from_tiles(tiles):
    """as_tiles' inverse: (8, E, blocks, 40, 32, 32) -> (8, 1, E, blocks, 320, 128)"""
    s, e, b = tiles.shape[:3]
    return tiles.reshape(s, e, b, 10, 4, 32, 32).permute(0, 1, 2, 3, 5, 4, 6).reshape(s, 1, e, b, 320, 128)


def unpack_expert(w01_tiles, w2_tiles, e: int):
    """Local expert e's (gate_up [1280, 2560], down [2560, 640]) in the demo oracle's convention (tt/moe.py:30-41) from as_tiles()
    of one chip's packed tensors."""
    global _TABLES
    if _TABLES is None:
        _TABLES = _index_tables()
    g, u, d = _TABLES
    t01, t2 = w01_tiles[:, e], w2_tiles[:, e]

    def gather(t, idx):                                   # idx [A, B, 3] -> [A * 32, B * 32]
        a, b = idx.shape[:2]
        x = t[idx[..., 0], idx[..., 1], idx[..., 2]]       # [A, B, 32, 32]
        return x.permute(0, 2, 1, 3).reshape(a * 32, b * 32)
    import torch
    w0, w1, w2 = gather(t01, g), gather(t01, u), gather(t2, d)   # [2560, 640], [2560, 640], [640, 2560]
    return torch.cat([w0.T, w1.T], dim=0), w2.T
