"""The column-split BF4 expert cache (P1 MoE balance, docs/tt/moe-balance-plan.md §3, item a): a one-time host conversion of the demo's
packed BF4 cache. Whole 576 B tiles move; no value is re-encoded. No device, no ttnn.

The demo's cache (strata-data/tt-cache/caches/bf4-experts[-<store>]/<identity>/, written by the demo's bf4.py): per layer (48 backbone +
the MTP layer) a w0_w1 and a w2 tensorbin, logical shapes [8, 1, 512, 10 | 5, 320, 128] bfloat4_b TILE, a 1 x 4 mesh tensor split on
dim 2: an 8-byte little-endian header size, the header, then the four chips' host buffers in chip order (chip d: its experts
[128 d, 128 d + 128), [8, 1, 128, blocks, 320, 128], tiles row-major: (shard, expert, block, tile row, tile column)). Checked on the
demo's files: each chip's ttnn.get_device_tensors buffer dumps to exactly its slice of the payload.

The output is a cache of the same form (<out>/<identity>/, the same identity key, file names, headers, byte counts and manifest schema;
the demo's loader and tt/resident's routed_from_cache load it as they load the demo's): each tensor keeps its shape, memory config and
mesh split, and only the meaning of its tiles changes. Chip c's w0_w1 buffer holds, for ring position b and global expert g, the W01
tiles of the column split's piece (bf4_layout.cs_w01_slot) at tile (b x 512 + g) x 100 + t; its w2 buffer the W2 tiles at
(b x 512 + g) x 50 + t - 100 (cs_w2_slot). Every packed tile appears once (bf4_layout.cs_sources). column-split.json records the
layout, the converter's sources and the source cache's hashes; the manifest itself has the demo's schema (bf4.py:1149-1183 accepts no
other key).

usage (host only; ~1.4 GB read and written a layer: run it at nice 19 on cores 1-7 and 9-15, never during a timing run):
  expert_cs_cache.py convert --src DEMO_IDENTITY_DIR [--out ROOT] [--layers backbone:0,1|all] [--no-verify-source]
  expert_cs_cache.py check   --src DEMO_IDENTITY_DIR [--out ROOT] [--layers ...] [--decode N] [--pack DIR [--quarters N]]
     check: every tile of every converted layer against the packed map, the headers, the files' sha256 against the manifest, the
     source hashes recorded at conversion; --decode N: N random experts a layer decoded from both caches (bf4_layout.unpack_expert /
     cs_unpack_expert), equal; --pack: also equal to the pack's own BF4 values (fn_moe.PackMoe); --quarters N (with --pack): N rows a
     layer, routed by the pack's router, through the four chips' quarters from the column split's tiles, summed, against fn_moe."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
TT = TOOLS.parent
sys.path.insert(0, str(TT))
sys.path.insert(0, str(TOOLS))
from slab import bf4_layout as B  # noqa: E402

FORMAT = "strata-bf4-experts-cs"
VERSION = 1
TB = B.TILE_BYTES
SIDECAR = "column-split.json"
NAMES = ("w0_w1", "w2")
SOURCES = (TOOLS / "expert_cs_cache.py", TT / "slab" / "bf4_layout.py")


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def default_out(src: Path) -> Path:
    """bf4-experts[-<store>]/<identity> -> bf4-experts-cs[-<store>] (next to the demo's root)"""
    root = src.parent
    if not root.name.startswith("bf4-experts"):
        raise SystemExit(f"--src {src}: not under a bf4-experts* root; give --out")
    return root.parent / root.name.replace("bf4-experts", "bf4-experts-cs", 1)


# ---- the files -------------------------------------------------------------------------------------------------------------------------
def read_tensorbin(path: Path) -> tuple[bytes, np.ndarray]:
    """(the 8-byte size and the header, the payload in memory)"""
    with open(path, "rb") as f:
        hs = int.from_bytes(f.read(8), "little")
        f.seek(0)
        head = f.read(8 + hs)
        body = np.fromfile(f, dtype=np.uint8)
    return head, body


def tiles(payload: np.ndarray, blocks: int) -> np.ndarray:
    """A payload as [CHIPS, RING, experts per chip, blocks, 40, 576] tiles (the experts per chip from its size)"""
    per = payload.size // (B.CHIPS * B.RING * blocks * B.BLOCK_TILES * TB)
    assert payload.size == B.CHIPS * B.RING * per * blocks * B.BLOCK_TILES * TB, payload.size
    return payload.reshape(B.CHIPS, B.RING, per, blocks, B.BLOCK_TILES, TB)


def write_atomic(path: Path, parts) -> str:
    """Write the parts (bytes / arrays) to path through a temporary file, read-only; returns the content's sha256"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    h = hashlib.sha256()
    with open(tmp, "wb") as f:
        for p in parts:
            mv = memoryview(p if isinstance(p, bytes) else np.ascontiguousarray(p)).cast("B")
            h.update(mv)
            f.write(mv)
    os.chmod(tmp, 0o444)
    os.replace(tmp, path)
    return h.hexdigest()


def write_json(path: Path, doc: dict) -> None:
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


# ---- one layer ---------------------------------------------------------------------------------------------------------------------------
def convert_layer(src: Path, out: Path, rec: dict, verify_source: bool) -> tuple[dict, dict]:
    """(the layer's manifest record for out, the source hashes it came from)"""
    heads, srcs = {}, {}
    for name in NAMES:
        a = rec[name]
        f = src / a["relative_path"]
        if f.stat().st_size != a["bytes"]:
            raise SystemExit(f"{f}: {f.stat().st_size} bytes, the source manifest says {a['bytes']}")
        if verify_source and sha256_file(f) != a["sha256"]:
            raise SystemExit(f"{f}: sha256 differs from the source manifest")
        heads[name], srcs[name] = read_tensorbin(f)
    cs01, cs2 = B.cs_regroup(tiles(srcs["w0_w1"], B.W01_BLOCKS), tiles(srcs["w2"], B.W2_BLOCKS))
    new = json.loads(json.dumps(rec))
    for name, arr in (("w0_w1", cs01), ("w2", cs2)):
        p = out / rec[name]["relative_path"]
        new[name]["sha256"] = write_atomic(p, [heads[name], arr])
        assert p.stat().st_size == rec[name]["bytes"], (p, p.stat().st_size)
    return new, {name: rec[name]["sha256"] for name in NAMES}


def check_layer(src: Path, out: Path, rec: dict, new: dict, decode: int, rng, pack_layer=None, quarters: int = 0) -> tuple[int, list]:
    """Every tile of the layer's two outputs against the packed map, from the packed side (bf4_layout's scalar maps), the headers, the
    sha256s; decode: experts decoded from both caches; quarters: rows through the four chips' quarters (needs pack_layer). Returns
    (the tiles compared, the quarters' relative errors)."""
    s, o = {}, {}
    for name in NAMES:
        sh, s[name] = read_tensorbin(src / rec[name]["relative_path"])
        p = out / new[name]["relative_path"]
        if p.stat().st_size != new[name]["bytes"] or sha256_file(p) != new[name]["sha256"]:
            raise AssertionError(f"{p}: bytes or sha256 differ from the manifest")
        oh, o[name] = read_tensorbin(p)
        if oh != sh:
            raise AssertionError(f"{p}: the header differs from the demo's")
    w01, w2 = tiles(s["w0_w1"], B.W01_BLOCKS), tiles(s["w2"], B.W2_BLOCKS)
    per = w01.shape[2]
    ne = B.CHIPS * per
    c01 = o["w0_w1"].reshape(B.CHIPS, B.RING, ne, B.CS_W01_TILES, TB)
    c2 = o["w2"].reshape(B.CHIPS, B.RING, ne, B.CS_PIECE_TILES - B.CS_W01_TILES, TB)
    seen = np.zeros((B.CHIPS, B.RING, B.CS_PIECE_TILES), dtype=np.int32)
    for k in range(B.HT):
        for c in range(B.NT):
            for up in (0, 1):
                shard, block, tile = B.w01_tile_pos(c, k, up)
                chip, b, t = B.cs_w01_slot(c, k, up)
                if not np.array_equal(c01[chip, b, :, t], w01[:, shard, :, block, tile].reshape(ne, TB)):
                    raise AssertionError(f"gate/up tile (k {k}, c {c}, up {up}) -> chip {chip} position {b} tile {t} differs")
                seen[chip, b, t] += 1
    for n in range(B.NT):
        for h in range(B.HT):
            shard, block, tile = B.w2_tile_pos(n, h)
            chip, b, t = B.cs_w2_slot(n, h)
            if not np.array_equal(c2[chip, b, :, t - B.CS_W01_TILES], w2[:, shard, :, block, tile].reshape(ne, TB)):
                raise AssertionError(f"down tile (n {n}, h {h}) -> chip {chip} position {b} tile {t} differs")
            seen[chip, b, t] += 1
    if not (seen == 1).all():
        raise AssertionError("a column-split slot is not filled exactly once")
    if decode:
        decode_experts(w01, w2, c01, c2, rng.choice(ne, size=decode, replace=False).tolist(), pack_layer)
    errs = [quarter_row(c01, c2, pack_layer, rng) for _ in range(quarters)] if pack_layer is not None else []
    return int(seen.sum()) * ne, errs


def quarter_row(c01, c2, lay, rng, tol: float = 2e-3) -> float:
    """One random unit-rms row routed by the pack's router (fn_moe.route): the four chips' K quarters computed from the column split's
    tiles as the decode plans (fn_moe.emulate_pieces_cs, the selected experts' pieces decoded), summed, against fn_moe's routed output
    (routed_partial over the owner chips, the pack's experts). Returns the relative error (raises above tol)."""
    import torch
    import bfp
    import fn_moe as M
    g = torch.Generator().manual_seed(int(rng.integers(1 << 31)))
    x = torch.randn(M.H, generator=g)
    h = M.bf16(x * torch.rsqrt(x.pow(2).mean()))
    r = M.route(h, lay)
    ids = r.ids.tolist()
    experts = list(enumerate(r.weights.tolist()))
    got = sum(M.emulate_pieces_cs(h, torch.from_numpy(bfp.unpack_bfp4_tiles(c01[c][:, ids])),
                                  torch.from_numpy(bfp.unpack_bfp4_tiles(c2[c][:, ids])), experts) for c in range(B.CHIPS))
    want = sum(M.routed_partial(h, lay, r, c) for c in range(B.CHIPS))
    err = float((got - want).norm() / want.norm())
    if not err < tol:
        raise AssertionError(f"the quarters of experts {ids} sum to rel {err:.3g} from fn_moe's routed output")
    return err


def decode_experts(w01, w2, c01, c2, experts: list[int], pack_layer=None) -> None:
    """The experts' weights decoded from the packed tiles (bf4_layout.unpack_expert) and from the column split's (cs_unpack_expert):
    equal, and equal to the pack's values when pack_layer (fn_moe.MoeLayer) is given"""
    import torch
    import bfp
    per = w01.shape[2]
    for g in experts:
        d, e = divmod(g, per)
        pk01 = torch.from_numpy(bfp.unpack_bfp4_tiles(w01[d, :, e]))[:, None]        # [8, 1, 10, 40, 32, 32]
        pk2 = torch.from_numpy(bfp.unpack_bfp4_tiles(w2[d, :, e]))[:, None]
        gu_p, dn_p = B.unpack_expert(pk01, pk2, 0)
        cs01 = torch.from_numpy(bfp.unpack_bfp4_tiles(c01[:, :, g:g + 1]))               # [4, 8, 1, 100, 32, 32]
        cs2 = torch.from_numpy(bfp.unpack_bfp4_tiles(c2[:, :, g:g + 1]))
        gu_c, dn_c = B.cs_unpack_expert(cs01, cs2, 0)
        if not (torch.equal(gu_p, gu_c) and torch.equal(dn_p, dn_c)):
            raise AssertionError(f"expert {g}: the column split decodes to other weights than the packed cache")
        if pack_layer is not None:
            gu, dn = pack_layer.expert(g)
            if not (torch.equal(gu_c, gu.float()) and torch.equal(dn_c, dn.float())):
                raise AssertionError(f"expert {g}: the decoded weights differ from the pack's BF4 values")


# ---- the cache -------------------------------------------------------------------------------------------------------------------------
def layer_keys(manifest: dict, spec: str) -> list[str]:
    keys = sorted(manifest["layers"], key=lambda k: (k.split(":")[0] != "backbone", k.split(":")[0], int(k.split(":")[1])))
    if spec == "all":
        return keys
    out = []
    for part in spec.split(";"):
        ns, idx = part.split(":")
        out += [f"{ns}:{int(i)}" for i in idx.split(",")]
    missing = [k for k in out if k not in manifest["layers"]]
    if missing:
        raise SystemExit(f"--layers: not in the source manifest: {missing}")
    return out


def converter_identity() -> list:
    return [[p.name, hashlib.sha256(p.read_bytes()).hexdigest()] for p in SOURCES]


def open_out(src: Path, out_root: Path, sm: dict, create: bool) -> tuple[Path, dict, dict]:
    out = out_root / sm["identity_key"]
    mp, sp = out / "manifest.json", out / SIDECAR
    if not create and not mp.exists():
        raise SystemExit(f"{out}: no column-split cache")
    out.mkdir(parents=True, exist_ok=True)
    if mp.exists():
        man, side = json.loads(mp.read_text()), json.loads(sp.read_text())
        if man["identity_key"] != sm["identity_key"] or man["identity"] != sm["identity"]:
            raise SystemExit(f"{mp}: another identity than the source's")
        return out, man, side
    now = utc()
    man = dict(format_version=sm["format_version"], identity=sm["identity"], identity_key=sm["identity_key"], created_utc=now,
               created_host=socket.gethostname(), updated_utc=now, layers={})
    side = dict(format=FORMAT, version=VERSION, layout="docs/tt/moe-balance-plan.md §3; tt/slab/bf4_layout.py cs_*",
                source=dict(dir=str(src), manifest_format_version=sm["format_version"]), converter=converter_identity(), layers={})
    return out, man, side


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("convert", "check"))
    ap.add_argument("--src", required=True, help="the demo cache's identity directory (holds manifest.json)")
    ap.add_argument("--out", help="the column-split cache's root (default: bf4-experts-cs[-<store>] next to the source's root)")
    ap.add_argument("--layers", default="all", help='"all", or e.g. "backbone:0,1;mtp:0"')
    ap.add_argument("--no-verify-source", action="store_true", help="convert: skip hashing the source files against their manifest")
    ap.add_argument("--decode", type=int, default=0, help="check: random experts a layer to decode from both caches")
    ap.add_argument("--pack", help="check --decode: also against this pack's BF4 values (fn_moe.PackMoe)")
    ap.add_argument("--quarters", type=int, default=0, help="check --pack: rows a layer through the four chips' quarters")
    ap.add_argument("--seed", type=int, default=0, help="check --decode: with the layer's key, picks the experts")
    a = ap.parse_args(argv)
    src = Path(a.src)
    sm = json.loads((src / "manifest.json").read_text())
    out, man, side = open_out(src, Path(a.out) if a.out else default_out(src), sm, a.mode == "convert")
    keys = layer_keys(sm, a.layers)
    if a.mode == "convert":
        for key in keys:
            t0 = time.time()
            rec, hashes = convert_layer(src, out, sm["layers"][key], not a.no_verify_source)
            man["layers"][key] = rec
            man["updated_utc"] = utc()
            side["layers"][key] = dict(source=hashes, converter=converter_identity(), seconds=round(time.time() - t0, 1))
            write_json(out / SIDECAR, side)
            write_json(out / "manifest.json", man)
            print(f"{key}: {side['layers'][key]['seconds']} s", flush=True)
        return 0
    pack = None
    if a.pack:
        sys.path.insert(0, str(TT / "resident"))                                   # (fn_moe: the pack's layers, the decode's emulation)
        import fn_moe
        pack = fn_moe.PackMoe(a.pack)
    total = 0
    for key in keys:
        if key not in man["layers"]:
            raise SystemExit(f"{key}: not converted")
        rec = sm["layers"][key]
        if side["layers"][key]["source"] != {name: rec[name]["sha256"] for name in NAMES}:
            raise SystemExit(f"{key}: the source cache changed since the conversion")
        lay = pack.layer(int(key.split(":")[1])) if pack is not None and key.startswith("backbone:") else None
        rng = np.random.default_rng([a.seed, zlib.crc32(key.encode())])         # (other experts in every layer, the same on a rerun)
        n, errs = check_layer(src, out, rec, man["layers"][key], a.decode, rng, lay, a.quarters)
        total += n
        print(f"{key}: {n} tiles equal" + (f", {a.decode} experts decoded equal" if a.decode else "")
              + (f", {len(errs)} rows: the quarters' sum rel max {max(errs):.2e}" if errs else ""), flush=True)
    print(f"check: {len(keys)} layers, {total} tiles equal to the packed cache's")
    return 0


if __name__ == "__main__":
    sys.exit(main())
