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
