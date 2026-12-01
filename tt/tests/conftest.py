"""Device-free by default: tests marked `device` run only when selected explicitly with `-m device` (ADR-017).

There is no lease on these hosts: a device test opens the chips of the host's profile directly. Selecting it by marker is the
deliberate act; a plain `pytest tt` (and the PostToolUse hook, `-m "not device and not slow"`) never opens a chip.
"""
import sys
from pathlib import Path

import pytest

# tt/tools holds paths.py and the device-free tools: importable from every test
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
# tt/engine holds the protocol layer and the backends (engine_backend.py, engine_protocol.py, engine_fake.py, ...): importable from every test
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))


def _device_selected(config) -> bool:
    expr = (config.getoption("-m") or "").replace(" ", "")
    return "device" in expr and "notdevice" not in expr


def pytest_collection_modifyitems(config, items):
    if _device_selected(config):
        return
    skip = pytest.mark.skip(reason="device test: select it with -m device (it opens the chips of this host's profile)")
    for item in items:
        if "device" in item.keywords:
            item.add_marker(skip)
