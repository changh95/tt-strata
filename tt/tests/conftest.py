"""Device-free by default: tests marked `device` are skipped unless tt/tools/chip started pytest.

tt/tools/chip leases the chips, sets TT_VISIBLE_DEVICES (BDF list of the lease) and TT_CHIP_LEASE_ID, then starts the
process. Without a lease id a device test must not run, even if someone calls `pytest` without `-m "not device"`.
"""
import os
import sys
from pathlib import Path

import pytest

# tt/tools holds chiplib.py (and later tools): importable from every test
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
# tt/engine holds the protocol layer and the backends (engine_backend.py, engine_protocol.py, engine_fake.py, ...): importable from every test
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))


def pytest_collection_modifyitems(config, items):
    if os.environ.get("TT_CHIP_LEASE_ID"):
        return
    skip = pytest.mark.skip(reason="device test: run only through tt/tools/chip (it sets TT_CHIP_LEASE_ID)")
    for item in items:
        if "device" in item.keywords:
            item.add_marker(skip)
