"""The real ttnn, for the tests' stand-ins (P1: two device runs on 2026-12-05 failed on ttnn the stand-ins had and the real module has
not: VectorUnpackToDestMode at ttnn's top level, and binary_ng's broadcast rule). The real module is imported in a child process
(tt/tests/ttnn_real_check.py) with the tt-metal tree's python (STRATA_TT_METAL, else the pinned tree; tt/tools/paths.py), no device
opened, so this process's sys.modules never holds it (tests that require ttnn not imported stay true).

    available()            the real ttnn can be imported here (False: skip; with STRATA_TT_METAL set it must be importable)
    missing(chains)        the dotted attribute chains ("multiply", "KernelDescriptor.SourceType.FILE_PATH") the real ttnn lacks
    chains_of(fake)        the dotted chains a stand-in module offers (its public names, one level into namespaces and classes)
    assert_real(fake)      every chain of a stand-in exists on the real ttnn (skips when the real one cannot be imported)
    ttnn_chains(path)      the ttnn.X.Y chains a source file uses (its `ttnn` name, a local `ttnn = ...`, or `self.ttnn`)
"""
from __future__ import annotations

import ast
import functools
import json
import os
import subprocess
import sys
import types
from pathlib import Path

TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TT / "tools"))


def tree() -> Path:
    import paths
    return Path(os.environ.get("STRATA_TT_METAL") or paths.TT_METAL)


def _python(root: Path) -> str:
    py = root / "python_env" / "bin" / "python"
    return str(py) if py.exists() else sys.executable


def ask(request: dict) -> dict:
    """One answer of tt/tests/ttnn_real_check.py, run with the tree's python and real ttnn, no device."""
    root = tree()
    env = {**os.environ, "TT_VISIBLE_DEVICES": "", "TT_METAL_HOME": str(root), "TT_METAL_RUNTIME_ROOT": str(root),
           "PYTHONPATH": os.pathsep.join([str(root / "ttnn"), str(root)])}
    p = subprocess.run([_python(root), str(Path(__file__).with_name("ttnn_real_check.py"))], input=json.dumps(request), env=env,
                       capture_output=True, text=True, timeout=600)
    marker = "@@ANSWER@@"
    if p.returncode != 0 or marker not in p.stdout:
        raise RuntimeError(f"the real-ttnn check failed (rc {p.returncode}): {(p.stdout + p.stderr)[-3000:]}")
    return json.loads(p.stdout.rsplit(marker, 1)[1])


@functools.lru_cache(maxsize=1)
def available() -> bool:
    try:
        ask({"chains": []})
        return True
    except Exception:                                               # noqa: BLE001
        if os.environ.get("STRATA_TT_METAL"):
            raise
        return False


@functools.lru_cache(maxsize=64)
def _missing(chains: tuple) -> tuple:
    return tuple(ask({"chains": list(chains)})["missing"])


def missing(chains) -> list:
    return list(_missing(tuple(sorted(set(chains)))))


def chains_of(fake) -> list:
    """The names a stand-in module offers: each public attribute, and two levels into a namespace or a class
    (KernelDescriptor.SourceType.FILE_PATH, experimental.fast_reduce_nc)."""
    out = set()

    def members(obj):
        if isinstance(obj, (types.ModuleType, types.SimpleNamespace)):
            return dict(vars(obj))
        if isinstance(obj, type):
            return {k: v for k, v in vars(obj).items() if not callable(v) or isinstance(v, (type, types.SimpleNamespace))}
        return {}

    def walk(obj, prefix, depth):
        for name, value in members(obj).items():
            if name.startswith("_"):
                continue
            out.add(prefix + name)
            if depth < 2 and isinstance(value, (types.SimpleNamespace, type)):
                walk(value, prefix + name + ".", depth + 1)
    walk(fake, "", 0)
    return sorted(out)


def assert_real(fake) -> None:
    """Every name a stand-in offers exists on the real ttnn (so a stand-in cannot accept what the real module lacks)."""
    import pytest
    if not available():
        pytest.skip("the real ttnn cannot be imported with this tree (STRATA_TT_METAL unset)")
    gone = missing(chains_of(fake))
    assert not gone, f"the stand-in offers ttnn names the real module lacks: {gone}"


def ttnn_chains(path: Path) -> list:
    """The dotted chains after `ttnn.` in a source file: attributes of a name `ttnn` (the module, or a local alias) and of `X.ttnn`."""
    tree_ = ast.parse(path.read_text())
    found = set()

    def chain(node):
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            parts.append(node.id)
        return list(reversed(parts))

    for node in ast.walk(tree_):
        if isinstance(node, ast.Attribute):
            parts = chain(node)
            if "ttnn" in parts[:-1]:
                tail = parts[len(parts) - 1 - parts[::-1].index("ttnn") + 1:]
                if tail:
                    found.add(".".join(tail))
    return sorted(found)
