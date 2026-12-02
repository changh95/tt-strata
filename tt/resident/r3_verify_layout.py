"""R3 spike (docs/tt/resident-r3-moe.md, appendix): run the demo's BF4 expert packer on tagged CPU tensors to print which gate/up and down
tiles each of the 8 ring shards holds, block by block. CPU only, no chip.

    python -I tt/resident/r3_verify_layout.py STUB_DIR MCU_PATH
STUB_DIR holds a stub `ttnn/__init__.py` with `TILE_SIZE = 32`; MCU_PATH is strata-deps/tt-metal/ttnn/ttnn/_experimental/moe_compute_utils.py.
"""
import sys, importlib.util
sys.path.insert(0, sys.argv[1])
spec = importlib.util.spec_from_file_location("mcu", sys.argv[2])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import torch
H, N, R = 2560, 640, 8
Ht, Nt = 80, 20
w01_map = [m._shard_tiles(Nt, c, R) for c in range(R)]
mt = max(-(-Ht // R), 1); gpc = -(-mt // 4)
w2_map = []
for c in range(R):
    t = m._w2_shard_tiles(Ht, c, Nt, R); w2_map.append((t - (gpc - 1) * 4, gpc * 4 - t))
print("w01_map", w01_map, "w2_map", w2_map)
# tag tiles: value = 1000*kind + 10*ktile... use tile-constant tensors: tile (k, n) of W0 = k*100+n, W1 = 10000 + k*100+n
kt = torch.arange(Ht).repeat_interleave(32)[:, None].float()
nt = torch.arange(Nt).repeat_interleave(32)[None, :].float()
W0 = (kt * 100 + nt)[None, None]
W1 = (10000 + kt * 100 + nt)[None, None]
P = m.prepare_w0_w1_tensor_for_moe_compute(W0, W1, 1, 1, H, N, w01_map)
print("w01 shape", tuple(P.shape))
def tiles(block):  # block (rows, 128) -> list of tile values row-major
    r, c = block.shape
    return [[int(block[i*32, j*32].item()) for j in range(c // 32)] for i in range(r // 32)]
def dec(v):
    w = "U" if v >= 10000 else "G"; v %= 10000; return f"{w}k{v//100}c{v%100}"
for b in range(R):
    desc = []
    for blk in range(P.shape[3]):
        t = tiles(P[b, 0, 0, blk]); desc.append(f"blk{blk}: rows0={[dec(x) for x in t[0]]} rowlast={[dec(x) for x in t[-1]]}")
    print(f"shard{b}:"); [print("   ", d) for d in desc]
# W2: (L,E,N=640,K=2560): tile (n, h) = n*100 + h
n2 = torch.arange(Nt).repeat_interleave(32)[:, None].float()
h2 = torch.arange(Ht).repeat_interleave(32)[None, :].float()
W2 = (n2 * 100 + h2)[None, None]
Q = m.prepare_w2_tensor_for_moe_compute(W2, 1, 1, N, H, w2_map, w01_map)
print("w2 shape", tuple(Q.shape))
for b in (0, 1, 7):
    print(f"w2 shard{b}:")
    for blk in range(Q.shape[3]):
        t = tiles(Q[b, 0, 0, blk])
        print("   blk", blk, "row0", [f"n{x//100}h{x%100}" for x in t[0]], "row1", [f"n{x//100}h{x%100}" for x in t[1]], "Kcol0", [t[i][0]//100 for i in range(len(t))])
