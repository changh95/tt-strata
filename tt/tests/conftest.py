"""Device-free by default: tests marked `device` are skipped unless tt/tools/chip started pytest.

tt/tools/chip leases the chips, sets TT_VISIBLE_DEVICES (BDF list of the lease) and TT_CHIP_LEASE_ID, then starts the
process. Without a lease id a device test must not run, even if someone calls `pytest` without `-m "not device"`.
"""
import os

import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("TT_CHIP_LEASE_ID"):
        return
    skip = pytest.mark.skip(reason="device test: run only through tt/tools/chip (it sets TT_CHIP_LEASE_ID)")
    for item in items:
        if "device" in item.keywords:
            item.add_marker(skip)
