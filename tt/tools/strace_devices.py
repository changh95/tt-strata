"""Evidence for the isolation test (M0 item 3): what did a run open, according to `strace -f -y -e trace=openat,open,ioctl`? Device-free.

    python3 tt/tools/strace_devices.py LOG --leased 13,14 [--json]

Fails (exit 1) when the run opened a /dev/tenstorrent node, or a UMD hugepage file /dev/hugepages-1G/device_N_tenstorrent, whose
number is not in --leased. Failed opens of other nodes (ENOENT inside the sandbox) and reads under /sys of other chips are reported
as information, not as violations (ADR-014: sysfs is not hidden).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter

# `strace -y` prints AT_FDCWD</cwd>, "path": the <cwd> part must be accepted (a first version of this regex missed every open of a run made with -y)
OPEN_RE = re.compile(r'\b(?:openat2?|open)\((?:AT_FDCWD(?:<[^>]*>)?, )?"(?P<path>[^"]+)"[^=]*=\s*(?P<ret>-?\d+)(?:<[^>]*>)?(?:\s+(?P<err>E[A-Z0-9]+))?')
IOCTL_RE = re.compile(r'\bioctl\((?P<fd>\d+)<(?P<path>[^>]*)>')
NODE_RE = re.compile(r"^/dev/tenstorrent/(\d+)$")
HUGE_RE = re.compile(r"^/dev/hugepages-1G/device_(\d+)_tenstorrent$")
SYS_RE = re.compile(r"^/sys/(?:class/tenstorrent/tenstorrent!(\d+)|bus/pci/devices/([0-9a-f:.]+))(?:/|$)")


def parse(lines) -> dict:
    opened, failed, ioctls, sysfs = Counter(), Counter(), Counter(), Counter()
    for line in lines:
        m = OPEN_RE.search(line)
        if m:
            path, ret, err = m["path"], int(m["ret"]), m["err"]
            sm = SYS_RE.match(path)
            if sm:
                sysfs[sm.group(0).rstrip("/")] += 1
            if ret >= 0:
                opened[path] += 1
            else:
                failed[(path, err or "?")] += 1
            continue
        m = IOCTL_RE.search(line)
        if m and (NODE_RE.match(m["path"]) or HUGE_RE.match(m["path"])):
            ioctls[m["path"]] += 1
    return {"opened": opened, "failed": failed, "ioctls": ioctls, "sysfs": sysfs}


def check(parsed: dict, leased: set[int], leased_bdfs: set[str] | None = None) -> dict:
    nodes = {int(NODE_RE.match(p).group(1)) for p in parsed["opened"] if NODE_RE.match(p)}
    huge = {int(HUGE_RE.match(p).group(1)) for p in parsed["opened"] if HUGE_RE.match(p)}
    ioctl_nodes = {int(NODE_RE.match(p).group(1)) for p in parsed["ioctls"] if NODE_RE.match(p)}
    sysfs_other_nodes, sysfs_by_bdf = [], []
    for p in parsed["sysfs"]:
        m = SYS_RE.match(p)
        if m.group(1) is not None and int(m.group(1)) not in leased:
            sysfs_other_nodes.append(p)
        if m.group(2) is not None and (leased_bdfs is None or m.group(2) not in leased_bdfs):
            sysfs_by_bdf.append(p)
    failed_nodes = sorted({p for (p, _e) in parsed["failed"] if NODE_RE.match(p) and int(NODE_RE.match(p).group(1)) not in leased})
    return {
        "opened_nodes": sorted(nodes), "opened_hugepage_files": sorted(huge), "ioctl_nodes": sorted(ioctl_nodes),
        "violations": sorted((nodes | huge | ioctl_nodes) - leased),
        "failed_opens_of_other_nodes": failed_nodes,
        "sysfs_class_paths_of_other_nodes": sorted(sysfs_other_nodes),
        "sysfs_bdf_paths_not_leased": sorted(sysfs_by_bdf),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log")
    p.add_argument("--leased", required=True, help="comma-separated /dev/tenstorrent numbers that were leased")
    p.add_argument("--bdfs", default="", help="comma-separated leased BDFs (to judge /sys/bus/pci/devices/<bdf> reads)")
    p.add_argument("--json", action="store_true")
    ns = p.parse_args(argv)
    leased = {int(x) for x in ns.leased.split(",") if x.strip() != ""}
    with open(ns.log, errors="replace") as f:
        res = check(parse(f), leased, {b.strip().lower() for b in ns.bdfs.split(",") if b.strip()} or None)
    print(json.dumps(res, indent=1) if ns.json else
          f"opened nodes {res['opened_nodes']}, hugepage files {res['opened_hugepage_files']}, ioctl on {res['ioctl_nodes']}; "
          f"violations {res['violations']}; failed opens of other nodes {len(res['failed_opens_of_other_nodes'])}")
    return 1 if res["violations"] else 0


if __name__ == "__main__":
    sys.exit(main())
