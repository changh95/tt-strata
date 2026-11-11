"""Turn a probe dump (probe_topology.py) into the topology fields of tt/config/chips.yaml (M0 item 1). Device-free.

A probe dump is JSON: {"chips": {chip_id: bdf}, "ethernet": {chip_id: {channel: [remote_chip_id, remote_channel]}}, ...}.
UMD lists every link from both ends, so each undirected link is counted once per end and halved. A remote chip that is not
in "chips" (a peer outside the visible set, e.g. on another tray) is not an edge: it is counted per local chip in `outside`.
"""
from __future__ import annotations

import json
import sys


def load_probe(text: str) -> dict:
    """Parse a probe dump; UMD writes its log lines to stdout before the JSON object."""
    start = text.index("\n{\n") + 1 if "\n{\n" in text else 0
    return json.loads(text[start:])


def analyze(probe: dict) -> dict:
    bdf = {int(k): v for k, v in probe["chips"].items()}
    ends: dict[tuple[str, str], int] = {}
    outside: dict[str, int] = {}
    for c, chans in probe.get("ethernet", {}).items():
        a = bdf[int(c)]
        for _chan, (rc, _rchan) in chans.items():
            b = bdf.get(int(rc))
            if b is None:
                outside[a] = outside.get(a, 0) + 1
            elif b != a:
                ends[tuple(sorted((a, b)))] = ends.get(tuple(sorted((a, b))), 0) + 1
    # a link to a peer that is not visible shows up only as an active channel without a local connection
    connected = {bdf[int(c)]: {int(ch) for ch in chans} for c, chans in probe.get("ethernet", {}).items()}
    for c, chans in probe.get("active_eth_channels", {}).items():
        a = bdf.get(int(c))
        extra = {int(ch) for ch in chans} - connected.get(a, set()) if a else set()
        if extra:
            outside[a] = outside.get(a, 0) + len(extra)
    edges = [[a, b, (n + 1) // 2] for (a, b), n in sorted(ends.items())]
    return {"chips": sorted(bdf.values()), "edges": edges, "outside": dict(sorted(outside.items())),
            "components": components(sorted(bdf.values()), edges)}


def _adj(nodes, edges):
    adj = {n: {} for n in nodes}
    for a, b, n in edges:
        adj[a][b] = n
        adj[b][a] = n
    return adj


def components(nodes: list[str], edges: list) -> list[list[str]]:
    adj, seen, out = _adj(nodes, edges), set(), []
    for n in nodes:
        if n in seen:
            continue
        comp, todo = [], [n]
        while todo:
            cur = todo.pop()
            if cur not in seen:
                seen.add(cur)
                comp.append(cur)
                todo += [x for x in adj[cur] if x not in seen]
        out.append(sorted(comp))
    return out


def chains(nodes: list[str], edges: list, k: int) -> list[dict]:
    """All simple paths of k chips (a 1xk line for a mesh), each once (not also reversed), with its weakest link count."""
    adj = _adj(nodes, edges)
    found: dict[tuple, int] = {}

    def walk(path):
        if len(path) == k:
            key = tuple(path) if path[0] < path[-1] else tuple(reversed(path))
            found[key] = min(adj[a][b] for a, b in zip(path, path[1:]))
            return
        for nxt in adj[path[-1]]:
            if nxt not in path:
                walk(path + [nxt])

    for n in nodes:
        walk([n])
    return [{"chips": list(p), "min_links": m} for p, m in sorted(found.items(), key=lambda kv: (-kv[1], kv[0]))]


def merge_into_chips_cfg(chips_cfg: dict, analysis: dict, line_len: int = 4) -> dict:
    """A copy of chips.yaml's content with `ethernet` and `groups` filled from the analysis."""
    cfg = json.loads(json.dumps(chips_cfg))
    cfg["ethernet"] = analysis["edges"]
    groups = {f"component-{i}": comp for i, comp in enumerate(analysis["components"])}
    lines = chains(analysis["chips"], analysis["edges"], line_len)
    if lines:
        groups[f"line{line_len}-best"] = lines[0]["chips"]
    cfg["groups"] = groups
    return cfg


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    probe = load_probe(open(argv[0]).read())
    a = analyze(probe)
    print(json.dumps({**a, "lines4": chains(a["chips"], a["edges"], 4)[:12]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
