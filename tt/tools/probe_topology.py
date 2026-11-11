#!/usr/bin/env python3
"""Stage B probe (M0 items 1 and 3): enumerate the chips that are visible, read the ethernet topology, print one JSON object.

Run ONLY through the launcher, in the pinned UMD's Python:

    tt/tools/chip run --x8 --timeout 120 -- /home/ttuser/experiments/strata-deps/venv-umd/bin/python tt/tools/probe_topology.py

What it does, on purpose and nothing more: UMD's PCIe enumeration, then `TopologyDiscovery.create_cluster_descriptor` with link-training waits switched off.
On Blackhole that reads telemetry and, per ethernet core, status words (port disabled, reset state, FW version, link trained, the peer's ASIC id from
the LOCAL core's L1); a peer that is not one of the visible chips is only named, never created or touched. It does not start the device, load
firmware, touch reset state, retrain links or send ARC power messages (see docs/tt/stage-b-plan.md for the source lines). No ttnn, no mesh, no program.
With no chip visible (`chip run --none`) it prints empty lists: that is how the script is tested without a device.
"""
from __future__ import annotations

import json
import os
import sys

import tt_umd


def to_plain(x):
    if isinstance(x, dict):
        return {str(k): to_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [to_plain(v) for v in x]
    if isinstance(x, (int, float, str, bool)) or x is None:
        return x
    return str(x)


def main() -> int:
    out = {"tt_umd": getattr(tt_umd, "__version__", "?"), "tt_visible_devices": os.environ.get("TT_VISIBLE_DEVICES"),
           "lease_id": os.environ.get("TT_CHIP_LEASE_ID")}
    infos = tt_umd.PCIDevice.enumerate_devices_info()                      # {pci device number: PciDeviceInfo}
    out["pci"] = {str(k): {"bdf": v.pci_bdf, "domain": v.pci_domain, "bus": v.pci_bus, "device": v.pci_device,
                           "function": v.pci_function, "vendor": hex(v.vendor_id), "device_id": hex(v.device_id)}
                  for k, v in infos.items()}
    opts = tt_umd.TopologyDiscoveryOptions()
    # The name is misleading: with False UMD skips the whole ethernet scan (topology_discovery.cpp:324-344) and finds no links at all (B1-B4 of
    # 2026-11-11 ran that way and returned `ethernet: {}`). On Blackhole True only reads local ethernet cores; no remote device is ever created.
    opts.discover_remote_devices = True
    opts.wait_on_ethernet_link_training = False                             # only polls; keep the probe free of waits
    desc = tt_umd.TopologyDiscovery.create_cluster_descriptor(opts)
    mmio = desc.get_chips_with_mmio()                                       # {chip id: pci device number}
    bdf_of_chip = {str(c): out["pci"][str(n)]["bdf"] for c, n in mmio.items() if str(n) in out["pci"]}
    out["chips"] = bdf_of_chip
    out["chips_all"] = [int(c) for c in desc.get_all_chips()]
    out["mmio"] = to_plain(mmio)
    out["ethernet"] = to_plain(desc.get_ethernet_connections())
    out["unique_ids"] = to_plain(desc.get_chip_unique_ids())
    out["active_eth_channels"] = {str(c): to_plain(desc.get_active_eth_channels(c)) for c in desc.get_all_chips()}
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
