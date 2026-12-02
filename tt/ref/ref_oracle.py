"""The upstream demo's CPU oracle with its BF16 guards lifted, for Ref A (float32; ADR-013, docs/tt/reference-plan.md).

The demo's torch oracle (`tt/model.py`, `layer.py`, `gdn.py`, `qsa.py`, `ple.py`, `gr.py` of models/demos/blackhole/qwen38_flash_next) is the
only complete, checked CPU model of Qwen3.8-Flash-Next we have, but it refuses anything but BF16 activations. Ref A must be a float32 forward of
the BF16 weights, so we run the same code with the guards turned from BF16 to FP32: the demo's files stay untouched on disk, each patch below is
an exact text replacement applied while the module is imported, and an import fails loudly if a patch no longer matches exactly once
(the pin changed). Weights are read as BF16 and converted to float32 at the three checkpoint read functions, so every tensor the oracle sees is FP32.
Nothing else is changed: the math of every layer is the demo's.

`check_patches(root)` is torch-free and device-free; `load(...)` needs torch and imports only the oracle files (no ttnn).
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
from pathlib import Path

PKG = "models.demos.blackhole.qwen38_flash_next"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tt" / "tools"))
import paths  # noqa: E402

DEFAULT_ROOT = paths.TT_METAL

_W = "            if tensor.dtype != torch.bfloat16:"
# (module under PKG, exact old text, new text). Each old text must occur exactly once in that module's source.
PATCHES: list[tuple[str, str, str]] = [
    ("tt.model", '    if dtype != torch.bfloat16:\n        raise ValueError(f"the exact checkpoint oracle requires BF16 RoPE output, got {dtype}")',
                 '    if dtype != torch.float32:\n        raise ValueError(f"Ref A requires FP32 RoPE output, got {dtype}")'),
    ("tt.model", "            if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != shape:",
                 "            if tensor.dtype != torch.float32 or tuple(tensor.shape) != shape:"),
    ("tt.gr", "            if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != shape:",
              "            if tensor.dtype != torch.float32 or tuple(tensor.shape) != shape:"),
    ("tt.ple", "        output = torch.empty((flat_ids.numel(), self.embedding_head_dim), dtype=torch.bfloat16)",
               "        output = torch.empty((flat_ids.numel(), self.embedding_head_dim), dtype=torch.float32)"),
    ("tt.ple", _W + '\n                raise ValueError(f"PLE {name} must be BF16, got {tensor.dtype}")',
               "            if tensor.dtype != torch.float32:\n" + '                raise ValueError(f"PLE {name} must be FP32 in Ref A, got {tensor.dtype}")'),
    ("tt.ple", "        if hidden_states.dtype != torch.bfloat16:\n", "        if hidden_states.dtype != torch.float32:\n"),
    ("tt.gdn", _W + '\n                raise ValueError(f"layer {layer_idx} GDN {name} must be BF16, got {tensor.dtype}")',
               "            if tensor.dtype != torch.float32:\n" + '                raise ValueError(f"layer {layer_idx} GDN {name} must be FP32 in Ref A, got {tensor.dtype}")'),
    ("tt.gdn", "        if hidden_states.dtype != torch.bfloat16:\n", "        if hidden_states.dtype != torch.float32:\n"),
    ("tt.layer", "        if hidden_states.dtype != torch.bfloat16:\n", "        if hidden_states.dtype != torch.float32:\n"),
    ("tt.qsa", _W + '\n                raise ValueError(f"layer {layer_idx} QSA {name} must be BF16, got {tensor.dtype}")',
              "            if tensor.dtype != torch.float32:\n" + '                raise ValueError(f"layer {layer_idx} QSA {name} must be FP32 in Ref A, got {tensor.dtype}")'),
    ("tt.qsa", "self.values.dtype == torch.bfloat16):", "self.values.dtype == torch.float32):"),
    ("tt.qsa", "        if hidden_states.dtype != torch.bfloat16:\n", "        if hidden_states.dtype != torch.float32:\n"),
]


def _by_module() -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, str]]] = {}
    for mod, old, new in PATCHES:
        out.setdefault(f"{PKG}.{mod}", []).append((old, new))
    return out


def module_path(root: Path, fullname: str) -> Path:
    return Path(root) / (fullname.replace(".", "/") + ".py")


def check_patches(root: Path = DEFAULT_ROOT) -> list[str]:
    """Problems with the patch list against the checkout's sources: every old text must occur exactly once. Empty list = all patches apply."""
    problems = []
    for fullname, patches in _by_module().items():
        path = module_path(root, fullname)
        if not path.exists():
            problems.append(f"{path} does not exist")
            continue
        text = path.read_text(encoding="utf-8")
        for old, _ in patches:
            n = text.count(old)
            if n != 1:
                problems.append(f"{fullname}: patch text found {n} times (needs exactly 1): {old.strip().splitlines()[0][:70]!r}")
    return problems


class _PatchedLoader(importlib.machinery.SourceFileLoader):
    def __init__(self, fullname: str, path: str, patches: list[tuple[str, str]]):
        super().__init__(fullname, path)
        self._patches = patches

    def get_code(self, fullname):                                  # never use a cached .pyc: it would hold the unpatched code
        return self.source_to_code(self.get_data(self.path), self.path)

    def source_to_code(self, data, path, *, _optimize=-1):
        text = data.decode("utf-8")
        for old, new in self._patches:
            if text.count(old) != 1:
                raise ImportError(f"Ref A patch does not apply to {path}: found {text.count(old)} times: {old.strip().splitlines()[0][:70]!r}")
            text = text.replace(old, new)
        return super().source_to_code(text.encode("utf-8"), path, _optimize=_optimize)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, by_module):
        self.by_module = by_module

    def find_spec(self, fullname, path, target=None):
        patches = self.by_module.get(fullname)
        if patches is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.origin is None:
            return None
        spec.loader = _PatchedLoader(fullname, spec.origin, patches)
        return spec


def install(root: Path = DEFAULT_ROOT) -> None:
    """Make `import models.demos.blackhole.qwen38_flash_next.tt.<m>` load the patched sources. Call before the first import of the package."""
    already = [m for m in _by_module() if m in sys.modules]
    if already:
        raise RuntimeError(f"the oracle modules were imported unpatched already: {already}")
    root = str(Path(root))
    if root not in sys.path:
        sys.path.insert(0, root)
    sys.meta_path.insert(0, _Finder(_by_module()))


def to_fp32(t):
    """Floating-point tensors (the BF16 weights) become float32; integer tensors stay as they are: the PLE hash multipliers, vocabulary sizes and offsets
    are int64 constants above 2**24, and the demo compares them exactly with its own hash algorithm (a float32 round trip changes them)."""
    return t.to(__import__("torch").float32) if t.is_floating_point() else t


def bf4_expert_rounding(kind: str = "bf4"):
    """A `prepare_layer(index, layer)` hook for `ref_a.run`: the routed experts of the layer are rounded to the BF4 values the device holds ("Ref B4").

    Same emulation as the demo's `bf4` oracle column (`tools/qwen38_reference_corpus.bfp4_round`: blocks of 16 output rows share the largest exponent, 3 mantissa bits,
    round to nearest even); the rounding is applied the first time a token needs an expert, and only the rounded copy is kept. The shared expert, the dense weights, the
    router and the activations stay float32, so the difference to Ref A is the routed-expert rounding alone: a lower bound of the device's error, not the device's error.

    kind "bf4": the demo's rounding (the packer's own exponent). kind "bf4best": the same grid, the exponent of every block chosen for the smallest squared error (`tt/quant/bf4_grid.py`)."""
    import importlib
    mods: dict = {}
    if kind not in ("bf4", "bf4best"):
        raise ValueError(f"unknown expert rounding {kind!r}")

    def prepare(layer_index: int, layer) -> None:
        if not mods:                                                                   # imported on first use: after `load` installed the patched sources
            mods["corpus"] = importlib.import_module(f"{PKG}.tools.qwen38_reference_corpus")
            mods["moe"] = importlib.import_module(f"{PKG}.tt.moe")
        corpus, moe = mods["corpus"], mods["moe"]
        if "round" not in mods:
            if kind == "bf4":
                mods["round"] = corpus.bfp4_round
            else:
                sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quant"))
                import bf4_grid
                mods["round"] = bf4_grid.round_best_exponent
        rounder = mods["round"]
        weights = layer.mlp.weights
        original, rounded = weights.expert, {}

        def expert(expert_index: int):
            got = rounded.get(expert_index)
            if got is None:
                exact = original(expert_index)
                got = moe.Qwen38ExpertWeights(rounder(exact.gate_up).float(), rounder(exact.down).float(), exact.intermediate_size)
                rounded[expert_index] = got
                weights._expert_cache.pop(expert_index, None)
            return got

        weights.expert = expert

    return prepare


def load(checkpoint_dir: str, root: Path = DEFAULT_ROOT, patch=None):
    """Return `(oracle, modules)`: a Qwen38TextModelOracle whose checkpoint reads return float32, and the demo modules it came from.
    `patch(checkpoint_module)` runs after the float32 wrapping and before the oracle reads anything (Ref A': the pack's weights, P1)."""
    problems = check_patches(root)
    if problems:
        raise RuntimeError("the pinned oracle changed, Ref A patches need review:\n" + "\n".join(problems))
    install(root)
    import torch
    import importlib
    ck = importlib.import_module(f"{PKG}.checkpoint")
    cfg = importlib.import_module(f"{PKG}.config")
    model = importlib.import_module(f"{PKG}.tt.model")
    for name in ("tensor", "tensor_slice", "tensor_rows"):
        original = getattr(ck.Qwen38Checkpoint, name)

        def wrapped(self, *a, _orig=original, **k):
            return to_fp32(_orig(self, *a, **k))

        setattr(ck.Qwen38Checkpoint, name, wrapped)
    if patch is not None:
        patch(ck)
    checkpoint = ck.Qwen38Checkpoint(checkpoint_dir)
    placement = cfg.Qwen38Placement(checkpoint.config, (1, 4), (0, 1, 2, 3))
    oracle = model.Qwen38TextModelOracle(checkpoint, placement)
    return oracle, {"model": model, "checkpoint": ck, "config": cfg}
