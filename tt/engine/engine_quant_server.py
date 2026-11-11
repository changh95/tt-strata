"""The demo's server entry point with the quantized expert store installed (ADR-016): `python -m engine_quant_server <the demo server's arguments>`.

Used for the BF4 cache build and the demo's acceptance run, in place of `python -m models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_server`. It installs `tt/quant/bf4_store.install` (strict: every
backbone layer must be in the store) on the demo's checkpoint class, then runs the demo's module as `__main__`, so the cache builder, the start-up admission re-pack and the oracle read the quantizer's weights.
`STRATA_QUANT_STORE` names the store directory (set by `tt/serve/demo_env.py --quant-store`). The demo's own files are not edited.
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

SERVER = "models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_server"


def install_store(store_dir: str) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quant"))
    import bf4_store
    from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
    bf4_store.install(Qwen38Checkpoint, store_dir, strict=True)


def main() -> None:
    store_dir = os.environ.get("STRATA_QUANT_STORE")
    if not store_dir or not Path(store_dir).is_dir():
        raise SystemExit(f"STRATA_QUANT_STORE must name the quantized store directory, got {store_dir!r}")
    install_store(store_dir)
    runpy.run_module(SERVER, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
