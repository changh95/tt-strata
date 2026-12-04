"""The NOC rules of two data-movement kernels on one Tensix core, checked on the kernel sources (CPU, standard library only).

In dedicated-NOC mode (the resident's DataMovementConfigDescriptor default, program_descriptors.hpp:98-102) each data-movement RISC-V
has its own NOC, but both RISC-Vs of a core share that core's NOC interface (NIU) on both NOCs (pinned tt-metal, Blackhole):

- the NIU counts per NOC: read responses, non-posted write requests sent and acks, atomic responses, posted writes. A plain wait
  (noc_async_read_barrier, _write_barrier, _writes_flushed, _posted_writes_flushed, _atomic_barrier, _full_barrier) compares one of
  those counters with the RISC-V's OWN count of what it issued (noc_nonblocking_api.h:599-600, 729-751). So a plain wait on NOC n
  is right only while no other RISC-V of the core issues that kind of transaction on NOC n (incident 2026-12-03 (3), lesson (a));
- the firmware syncs a RISC-V's counts with the NIU only for its kernel's own NOC (ncrisck.cc:60-62, brisck.cc:66-68,
  noc_local_state_init: noc_nonblocking_api.h:873-886). A plain wait on the other NOC never ends once another kernel used that NOC,
  unless the kernel calls noc_local_state_init(that NOC) itself, before its first transaction there (incident 2026-12-04, lesson (b));
- both RISC-Vs use the same command buffer numbers on a NOC (reads 1, writes 0, register writes 2, atomics 3:
  noc_nonblocking_api.h:64-72), so two kernels must not issue the same kind of transaction on one NOC;
- a per-transaction-id wait (noc_async_read_barrier_with_trid) reads the NIU's outstanding count of that id on that NOC
  (noc_nonblocking_api.h:603-606), shared by the core: an id must belong to one kernel of the core;
- on Blackhole an inline write (noc_inline_dw_write to L1) is a write from a staging word, after a plain wait on that NOC's sent
  counters (noc_nonblocking_api.h:1071-1131): it is a write and a plain wait.

`scan(path)` lists every NOC call of a kernel source with the NOC it names (the API's `noc` argument, or the default noc_index); the
helpers of an included header count for the kernels that call them. `check(...)` applies the rules to the core roles; tt/tests/
test_resident_noc_rules.py runs it on the resident decode kernels with the cases proven safe.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

# the dataflow API's NOC argument position (tt_metal/hw/inc/api/dataflow/dataflow_api.h, pinned tree: the parameter `noc`, `noc_id`
# or `noc_idx`) and what the call does on that NOC: issue (cmd buffer class, counter) and / or a plain wait on counters
API = {
    # reads: command buffer 1, the read-response counter
    "noc_async_read": (3, "rd", "reads", None),                     # dataflow_api.h:547
    "noc_async_read_one_packet": (3, "rd", "reads", None),          # :515
    "noc_async_read_page": (4, "rd", "reads", None),                # :1243, 1324, 1374
    "noc_async_read_tile": (4, "rd", "reads", None),                # :1280
    "noc_async_read_one_packet_with_state_with_trid": (4, "rd", "reads", None),  # :2534
    "noc_async_read_one_packet_set_state": (3, "rd", None, None),  # :575 (the read command buffer's state)
    "noc_async_read_set_trid": (1, "rd", "trid", None),            # :2558 (the read command buffer's transaction id)
    # writes: command buffer 0 (an inline write too, on Blackhole), the non-posted write counters
    "noc_async_write": (3, "wr", "writes", None),                   # :876
    "noc_async_write_one_packet": (3, "wr", "writes", None),        # :841
    "noc_async_write_page": (5, "wr", "writes", None),              # :1418, 1474, 1583
    "noc_async_write_tile": (3, "wr", "writes", None),              # :1505
    "noc_async_write_multicast": (5, "wr", "writes", None),         # :946
    "noc_async_write_set_trid": (1, "wr", "trid", None),            # :2579
    # (Blackhole, an L1 destination: a plain wait on the sent counters, then a write from the write buffer, noc_nonblocking_api.h:1071-1131)
    "noc_inline_dw_write": (3, "wr", "writes", ("writes", "posted")),  # :2224
    # register writes (semaphores): command buffer 2, the non-posted write counters
    "noc_semaphore_set_remote": (2, "wr_reg", "writes", None),      # :1711
    "noc_semaphore_set_multicast": (4, "wr_reg", "writes", None),   # :1773
    # atomics: command buffer 3, the atomic-response counter
    "noc_semaphore_inc": (2, "at", "atomics", None),                # :2437
    # plain waits
    "noc_async_read_barrier": (0, None, None, ("reads",)),          # :1921
    "noc_async_write_barrier": (0, None, None, ("writes",)),        # :1951
    "noc_async_writes_flushed": (0, None, None, ("writes",)),       # :1980
    "noc_async_posted_writes_flushed": (0, None, None, ("posted",)),  # :2007
    "noc_async_atomic_barrier": (0, None, None, ("atomics",)),      # :2034
    "noc_async_full_barrier": (0, None, None, ("reads", "writes", "atomics", "posted")),  # :2058
    # per transaction id waits
    "noc_async_read_barrier_with_trid": (1, None, "trid_wait", None),   # :2602
    "noc_async_write_barrier_with_trid": (1, None, "trid_wait", None),  # :2752
    # the counters' sync with the NIU
    "noc_local_state_init": (0, None, "init", None),                # noc_nonblocking_api.h:873
}
PLAIN_WAITS = tuple(k for k, v in API.items() if v[3])
OWN = ("<default>", "noc_index", "NOC_INDEX")


@dataclass
class Call:
    file: str
    line: int
    name: str
    noc: str          # the NOC argument as written ("<default>": noc_index)
    text: str         # the call, whitespace collapsed (an allowlist key)
    via: str = ""     # the header helper it came from


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group(0)), src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', src)


def _args(s: str, i: int):
    """the top-level arguments of the call whose '(' is at s[i - 1]; (args, index after ')')"""
    depth, cur, out = 1, "", []
    while depth:
        c = s[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                break
        if c == "," and depth == 1:
            out.append(cur.strip())
            cur = ""
        else:
            cur += c
        i += 1
    if cur.strip():
        out.append(cur.strip())
    return out, i + 1


_CALL = re.compile(r"\b(" + "|".join(sorted(API, key=len, reverse=True)) + r")\b\s*(<[^;(){}]*?>)?\s*\(")


def calls_in(src: str, file: str):
    s = strip_comments(src)
    out = []
    for m in _CALL.finditer(s):
        name = m.group(1)
        args, end = _args(s, m.end())
        idx = API[name][0]
        noc = args[idx] if len(args) > idx else "<default>"
        text = re.sub(r"\s+", " ", s[m.start():end])
        out.append(Call(file, s.count("\n", 0, m.start()) + 1, name, noc, text))
    return out


def header_helpers(path: Path) -> dict:
    """{function name: its NOC calls} of a header's functions (a body: from `name(...) {` to its closing brace)"""
    s = strip_comments(path.read_text())
    out = {}
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:const\s*)?\{", s):
        name = m.group(1)
        if name in ("if", "for", "while", "switch", "return") or name in API:
            continue
        depth, i = 1, m.end()
        while depth and i < len(s):
            depth += {"{": 1, "}": -1}.get(s[i], 0)
            i += 1
        body = s[m.end():i]
        found = calls_in(body, path.name)
        if found:
            off = s.count("\n", 0, m.end())
            for c in found:
                c.line += off
            out.setdefault(name, []).extend(found)
    return out


def scan(path: Path, kdir: Path | None = None) -> list:
    """every NOC call of a kernel source, with those of the helpers it calls from the headers it includes (kdir: the headers' dir)"""
    path = Path(path)
    src = path.read_text()
    out = calls_in(src, path.name)
    body = strip_comments(src)
    for inc in re.findall(r'#include\s+"([\w./]+\.hpp)"', src):
        h = (kdir or path.parent) / inc
        if not h.exists():
            continue
        for fn, cs in header_helpers(h).items():
            if re.search(r"\b" + re.escape(fn) + r"\s*\(", body):
                out += [Call(c.file, c.line, c.name, c.noc, c.text, via=fn) for c in cs]
    return out


@dataclass
class Kernel:
    src: str          # file name in the kernels dir
    own: int          # its NOC (model.py: dm(processor, NOC0 / NOC1))
    nocs: dict = field(default_factory=dict)  # NOC argument expression -> the NOCs it can name: (0,), (1,), (0, 1)


def resolve(k: Kernel, expr: str):
    if expr in OWN:
        return (k.own,)
    if expr in ("0", "1"):
        return (int(expr),)
    if expr in k.nocs:
        return tuple(k.nocs[expr])
    raise KeyError(f"{k.src}: NOC argument {expr!r} not in the kernel's table (add it, with the NOCs it can name, after a review)")


def facts(k: Kernel, calls: list) -> dict:
    """per NOC: the command buffer classes issued, the counters raised, the plain waits (counter kinds), trid users, inits"""
    f = {n: dict(cmd=set(), counters=set(), waits=[], trid=[], init=[]) for n in (0, 1)}
    for c in calls:
        _, cmd, counter, waits = API[c.name]
        for n in resolve(k, c.noc):
            if cmd:
                f[n]["cmd"].add(cmd)
            if counter in ("reads", "writes", "atomics", "posted"):
                f[n]["counters"].add(counter)
            if counter in ("trid", "trid_wait"):
                f[n]["trid"].append(c)
            if counter == "init":
                f[n]["init"].append(c)
            if waits:
                f[n]["waits"].append((c, waits))
    return f


def check(role: str, kernels: list, calls: dict, allowed: dict) -> list:
    """the rules on one core role (its data-movement kernels): a list of violations, each (key, message). allowed: {key: reason}"""
    out = []
    fs = {k.src: facts(k, calls[k.src]) for k in kernels}
    for k in kernels:
        f = fs[k.src]
        other = 1 - k.own
        # (b) a plain wait on the other NOC needs this kernel's own sync of that NOC's counts
        for c, _ in f[other]["waits"]:
            if not f[other]["init"]:
                out.append((f"{role}:{k.src}:wait-other-noc:{c.text}",
                            f"{k.src}:{c.line} {c.text}: a plain wait on NOC {other} (not its own) without noc_local_state_init"))
        for j in kernels:
            if j is k:
                continue
            g = fs[j.src]
            for n in (0, 1):
                # (a) a plain wait on NOC n while the other kernel raises the counter it reads
                for c, waits in f[n]["waits"]:
                    hit = sorted(set(waits) & g[n]["counters"])
                    if hit:
                        out.append((f"{role}:{k.src}:wait:{n}:{','.join(hit)}:{j.src}",
                                    f"{k.src}:{c.line} {c.text}: a plain wait on NOC {n}'s {hit} counts, which {j.src} raises too"))
                # one command buffer class per NOC and core
                if k.src < j.src:
                    for cmd in sorted(f[n]["cmd"] & g[n]["cmd"]):
                        out.append((f"{role}:cmd:{n}:{cmd}", f"{k.src} and {j.src} both use NOC {n}'s {cmd} command buffer"))
                    if f[n]["trid"] and g[n]["trid"]:
                        out.append((f"{role}:trid:{n}", f"{k.src} and {j.src} both use transaction ids on NOC {n}"))
    return [(key, msg) for key, msg in out if key not in allowed]


def guards(src: str, line: int) -> list:
    """the conditions of the if-blocks around a source line, innermost first (`if (c) {` ... and the role tests of `cond ? a : b`
    are not followed): the text inside each enclosing `if (...)`"""
    s = strip_comments(src)
    pos = sum(len(x) + 1 for x in s.split("\n")[: line - 1])
    out, depth, i = [], 0, pos
    while i > 0:
        i -= 1
        c = s[i]
        if c == "}":
            depth += 1
        elif c == "{":
            if depth:
                depth -= 1
                continue
            head = s[max(0, i - 400): i].rstrip()
            m = re.search(r"\bif\s*(?:constexpr\s*)?\(", head)
            if m and head.endswith(")"):
                last = [x for x in re.finditer(r"\bif\s*(?:constexpr\s*)?\(", head)][-1]
                args, end = _args(head, last.end())
                if end >= len(head) - 1:
                    out.append(re.sub(r"\s+", " ", ",".join(args)))
    return out


def model_nocs(model_py: Path) -> dict:
    """model.py's data-movement kernels: {source: {NOC expressions}} from kernel("x.cpp", ..., dm(PROC, NOC)) — a literal NOC0 / NOC1,
    or the conditional's both names"""
    s = re.sub(r"#[^\n]*", "", model_py.read_text())
    out = {}
    for m in re.finditer(r"(?<!def )\bkernel\(", s):
        args, _ = _args(s, m.end())
        if not args:
            continue
        d = [re.match(r"dm\((NCRISC|BRISC),\s*(.*)\)$", a, flags=re.S) for a in args[1:]]
        d = [x for x in d if x]
        if not d:
            continue
        srcs = re.findall(r'"(\w+\.cpp)"', args[0])
        exprs = re.sub(r"\s+", " ", d[0].group(2)).strip()
        alts = re.match(r"(NOC[01]) if (.*) else (NOC[01])$", exprs)
        for src in srcs:
            out.setdefault(src, set()).add((d[0].group(1), exprs if not alts else f"{alts.group(1)}|{alts.group(3)}"))
    return out
