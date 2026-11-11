"""The quantized store of the routed experts and the `tensor_slice` wrapper that serves it (ADR-016). Torch and numpy are imported inside the functions.

Per layer a directory `ROOT/layer-NN/` holds, for the 512 experts, the signed 4-bit codes (sign bit + q in 0..7, two codes per byte, the even input column in the low nibble) and the
block exponents (int8, one per 16 output rows and input column) of both matrices, plus `meta.json` (expert token counts, hashes of the four arrays, the quantizer's parameters):

    gate_up.codes.npy uint8 [512, 1280, 1280]   gate_up.exps.npy int8 [512, 80, 2560]       (gate rows 0-639, up rows 640-1279; out x in as in the checkpoint)
    down.codes.npy    uint8 [512, 2560,  320]   down.exps.npy    int8 [512, 160,  640]

About 2.8 MB per expert, 68 GB for 48 layers. `install` replaces `Qwen38Checkpoint.tensor_slice` for the two routed-expert tensors of every layer with a read from this store (dequantized to bfloat16, or float32 for
the CPU reference); all other tensors, and every layer without a directory, still come from the checkpoint. The demo's cache builder, its start-up admission re-pack and the CPU oracle read the experts through that one
function, so all three see the same weights (ADR-016 decision 1).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

EXPERTS, INTER, HIDDEN = 512, 640, 2560
SHAPES = {"gate_up": (2 * INTER, HIDDEN), "down": (HIDDEN, INTER)}
BLOCK = 16
NAME = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up|down)_proj$")


def pack_codes(code):
    """Signed int8 codes [..., in] (-7..7) -> uint8 [..., in // 2]: sign-magnitude nibbles, the even column in the low nibble."""
    import torch
    mag = code.abs().to(torch.uint8)
    nib = mag | ((code < 0).to(torch.uint8) << 3)
    return nib[..., 0::2] | (nib[..., 1::2] << 4)


def unpack_codes(packed):
    import torch
    lo, hi = packed & 0x0F, packed >> 4
    nib = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    mag = (nib & 7).to(torch.int8)
    return torch.where((nib & 8) != 0, -mag, mag)


def dequantize(packed, expo):
    """packed [..., out, in // 2], expo [..., out // 16, in] -> float32 [..., out, in]: sign * q * 2**(E - 2)."""
    import torch
    code = unpack_codes(packed).float()
    scale = torch.exp2(expo.float() - 2).repeat_interleave(BLOCK, dim=-2)
    return code * scale


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class LayerWriter:
    """Fills one layer's directory expert by expert; `finish` writes meta.json with the hashes."""

    def __init__(self, root, layer: int, params: dict):
        import numpy as np
        self.dir, self.layer, self.params = Path(root) / f"layer-{layer:02d}", layer, params
        self.dir.mkdir(parents=True, exist_ok=True)
        self.files = {}
        for kind, (out, n) in SHAPES.items():
            self.files[f"{kind}.codes.npy"] = np.lib.format.open_memmap(self.dir / f"{kind}.codes.npy", mode="w+", dtype=np.uint8, shape=(EXPERTS, out, n // 2))
            self.files[f"{kind}.exps.npy"] = np.lib.format.open_memmap(self.dir / f"{kind}.exps.npy", mode="w+", dtype=np.int8, shape=(EXPERTS, out // BLOCK, n))
        self.written = set()

    def put(self, experts, kind: str, code, expo):
        """experts: the expert ids of the leading dimension of `code` [B, out, in] (int8, signed) and `expo` [B, out // 16, in] (int8)."""
        packed = pack_codes(code).numpy()
        e = expo.numpy()
        for j, ex in enumerate(experts):
            self.files[f"{kind}.codes.npy"][ex] = packed[j]
            self.files[f"{kind}.exps.npy"][ex] = e[j]
            self.written.add((kind, int(ex)))

    def finish(self, tokens_per_expert: list[int]) -> dict:
        missing = [(k, e) for k in SHAPES for e in range(EXPERTS) if (k, e) not in self.written]
        if missing:
            raise RuntimeError(f"layer {self.layer}: {len(missing)} expert matrices were never written, first {missing[:3]}")
        for m in self.files.values():
            m.flush()
        del self.files
        meta = {"layer": self.layer, "tokens_per_expert": tokens_per_expert, "params": self.params, "sha256": {n: _sha(self.dir / n) for n in ("gate_up.codes.npy", "gate_up.exps.npy", "down.codes.npy", "down.exps.npy")}}
        tmp = self.dir / "meta.json.tmp"
        tmp.write_text(json.dumps(meta))
        tmp.replace(self.dir / "meta.json")
        return meta


class LayerStore:
    """Read side of one layer's directory (memory-mapped)."""

    def __init__(self, root, layer: int):
        import numpy as np
        self.dir = Path(root) / f"layer-{layer:02d}"
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.arr = {n: np.load(self.dir / n, mmap_mode="r") for n in ("gate_up.codes.npy", "gate_up.exps.npy", "down.codes.npy", "down.exps.npy")}

    def verify(self) -> None:
        for n, want in self.meta["sha256"].items():
            if _sha(self.dir / n) != want:
                raise RuntimeError(f"{self.dir / n}: hash differs from meta.json")

    def slice(self, kind: str, start: int, stop: int, dtype):
        import torch
        packed = torch.from_numpy(self.arr[f"{kind}.codes.npy"][start:stop].copy())
        expo = torch.from_numpy(self.arr[f"{kind}.exps.npy"][start:stop].copy())
        return dequantize(packed, expo).to(dtype)


def has_layer(root, layer: int) -> bool:
    return (Path(root) / f"layer-{layer:02d}" / "meta.json").exists()


def install(checkpoint_class, root, dtype=None, strict: bool = False):
    """Replace `checkpoint_class.tensor_slice` for the routed-expert tensors of the layers that have a directory under `root`. `dtype` defaults to bfloat16 (what the checkpoint holds); the CPU reference passes float32.
    With `strict`, a layer without a directory is an error instead of falling back to the checkpoint: the device side (cache build, engine) always passes it, so a half-built store can never put round-to-nearest layers
    into a cache that is labelled with the quantizer's id. Returns a function that undoes it (tests). Only the selection `(slice, slice(None), slice(None))` is served; any other selection of such a tensor is refused, not silently read from the checkpoint."""
    import torch
    out_dtype = torch.bfloat16 if dtype is None else dtype
    original = checkpoint_class.tensor_slice
    stores: dict[int, LayerStore] = {}

    def tensor_slice(self, name, selection):
        m = NAME.match(name)
        if m is not None and strict and not has_layer(root, int(m.group(1))):
            raise FileNotFoundError(f"the quantized store {root} has no finished layer {int(m.group(1))}; refusing to read its experts from the checkpoint")
        if m is None or not has_layer(root, int(m.group(1))):
            return original(self, name, selection)
        layer, kind = int(m.group(1)), m.group(2)
        ok = isinstance(selection, tuple) and len(selection) == 3 and isinstance(selection[0], slice) and selection[1] == slice(None) and selection[2] == slice(None) and selection[0].step in (None, 1)
        if not ok:
            raise ValueError(f"the quantized store serves whole experts only, got selection {selection!r} of {name}")
        a, b, _ = selection[0].indices(EXPERTS)
        if layer not in stores:
            stores[layer] = LayerStore(root, layer)
        return stores[layer].slice(kind, a, b, out_dtype)

    checkpoint_class.tensor_slice = tensor_slice

    def undo():
        checkpoint_class.tensor_slice = original
    return undo
