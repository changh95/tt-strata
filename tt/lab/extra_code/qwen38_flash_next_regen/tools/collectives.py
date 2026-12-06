#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Static check of the firmware's cross-tile protocols (Python 3.12+, standard library only).

Usage: python3 tools/collectives.py
       python3 tools/collectives.py --self-test

Replays a model of the communication in src/brisc.cpp (allgather_*, exchange_across_chips and
the check command handshake with the host) for every supported topology, and checks that:
- every wait is satisfied; a deadlock is reported as a wait-for cycle or a missing post;
- every post is consumed by a matching wait;
- every write stays within one named buffer, and every modeled read sees only bytes written
  for the current use of that buffer, so a missing, misplaced or stale send is an error;
- no two accesses to the same bytes, one of them a write, are unordered.

All synchronization is through monotonic counters (arrivals, sequence numbers, GO, sentinel),
so a wait once enabled stays enabled; control flow never depends on timing, so one execution
decides deadlock for every interleaving. Vector clocks give the happens-before order that every interleaving shares.
The model mirrors brisc.cpp function by function, using the same names, and runs the checks of
`tt-lab check` in the order and with the counts of checks[] in src/tt_backend.cpp, except that
the barrier check runs only BARRIER_ROUNDS of its rounds. It tracks only the L1 buffers another
tile or the host accesses: check inputs the host writes, results it reads, and the buffers
collectives write. A NoC write lands by the next noc_wait_outstanding_id0, and host writes are
ordered. Each buffer's use is one check, except the exchange buffers, whose use is one exchange.
DRAM, scratch a tile uses only privately, command buffer reuse, NoC ordering other than
completion, and Tensix ordering within a tile are outside the model.
Remote writes that are never read are listed, not rejected.
"""

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
TILES_PER_CHIP = 8  # TtMeshConfig
TOPOLOGIES = (1, 8, 32)
ROUNDS = 2  # --repeat
# Barrier check rounds are identical; three cover the reuse of every sequence and ready credit.
BARRIER_ROUNDS = 3


def c_expr(text):
    """A C integer expression as Python."""
    expr = re.sub(r'\b(0x[0-9A-Fa-f]+|\d+)u\b', r'\1', text)
    for name, size in (('float', 4), ('uint16_t', 2), ('uint32_t', 4), ('uint64_t', 8)):
        expr = expr.replace(f'sizeof({name})', str(size))
    return expr.replace('/', '//')


class Constants(dict):
    """constants.h macros, evaluated on use; K.X reads TT_X."""

    def __init__(self, path):
        super().__init__()
        self.exprs = {}
        text = path.read_text()
        for line in text.splitlines():
            m = re.match(r'#define (TT_\w+) (.+)', line.split('//')[0])
            if m:
                self.exprs[m[1]] = c_expr(m[2])
        body = re.search(r'struct TtPcieExchange \{(.*?)\};', text, re.S)[1]
        offset = 0
        for names in re.findall(r'uint32_t ([^;]+);', body):
            for name in names.split(','):
                m = re.fullmatch(r'\s*(\w+)(?:\[(\d+)\])?\s*', name)
                self[f'TT_PCIE_{m[1].upper()}_ADDR'] = self['TT_PCIE_EXCHANGE_ADDR'] + offset
                offset += 4 * int(m[2] or 1)

    def __missing__(self, name):
        value = eval(self.exprs[name], {'__builtins__': {}}, self)
        self[name] = value
        return value

    def __getattr__(self, name):
        return self['TT_' + name]


K = Constants(ROOT / 'src/constants.h')

# Buffers another tile or the host accesses, by first address. Every modeled access stays in one.
REGIONS = {
    'GO': (K.L1_GO_ADDR, 4),
    'CHECK': (K.L1_COMMAND_ADDR, K.L1_CHECK_COUNT_ADDR + 4 - K.L1_COMMAND_ADDR),
    'PROFILE': (K.L1_PROFILE_MARK_ADDR, 4 + K.PROFILE_STAGES * 4),
    'CHECK_REFS': (K.L1_CHECK_REFS_ADDR, K.CHECK_REFS * 8),
    'MVMUL_B': (K.MVMUL_B_L1_ADDR, K.GPT_OSS_QUERY_WIDTH * 2),
    'BF16_MVMUL_OUT': (K.BF16_MVMUL_OUT_L1_ADDR, K.BF16_MVMUL_OUT_BYTES),
    'SWIGLU_GATE': (K.SWIGLU_GATE_L1_ADDR, K.SWIGLU_EXPERT_BYTES),
    'SWIGLU_UP': (K.SWIGLU_UP_L1_ADDR, K.SWIGLU_EXPERT_BYTES),
    'SWIGLU_OUT': (K.SWIGLU_OUT_L1_ADDR, K.SWIGLU_OUTPUT_BYTES),
    'MOE_OUT': (K.MOE_OUT_L1_ADDR, K.GPT_OSS_DIM * 4),
    'MOE_RESIDUAL': (K.MOE_RESIDUAL_L1_ADDR, K.GPT_OSS_DIM * 4),
    'RMS_SCALAR': (K.RMS_SCALAR_L1_ADDR, K.MAX_SHARDS * 4),
    'PCIE_STAGE': (K.PCIE_STAGE_ADDR, K.PCIE_STAGE_BYTES),
    'PCIE_IN': (K.PCIE_IN_OFFSET_ADDR, 8),
    'PCIE_OUT': (K.PCIE_OUT_OFFSET_ADDR, 16),
}
EXCHANGE_REGIONS = ('PCIE_STAGE', 'PCIE_IN', 'PCIE_OUT')
CHECK_REGIONS = tuple(name for name in REGIONS if name not in EXCHANGE_REGIONS)

# Races the firmware accepts.
ACCEPTED = set()


def checks():
    """checks[] in src/tt_backend.cpp as (name, kind, count), in run order."""
    text = (ROOT / 'src/tt_backend.cpp').read_text()
    host = {m[1]: c_expr(m[2]) for m in re.finditer(r'constexpr uint32_t (\w+) = ([^;]+);', text)}
    counts = dict(re.findall(r'issue_check\(run, TT_CHECK_(\w+), (\w+), is_silicon\)', text))
    table = re.search(r'constexpr Check checks\[\] = \{(.*?)\n\};', text, re.S)
    if table is None:
        raise ValueError('no checks[] table in src/tt_backend.cpp')
    result = []
    for name in re.findall(r'\{"([\w-]+)", check_\w+\}', table[1]):
        kind = name.upper().replace('-', '_')
        if kind not in counts:
            raise ValueError(f'check {name}: no issue_check(run, TT_CHECK_{kind}, ...) in src/tt_backend.cpp')
        count = eval(host.get(counts[kind], counts[kind]), {'__builtins__': {}}, K)
        result.append((name, K['TT_CHECK_' + kind], count))
    return result


def hidden_block_bound(index, shard_count):
    return K.DIM_ROW_BLOCKS * index // shard_count


def residual_block_bound(index, shard_count):
    if shard_count > K.MAX_SHARDS:
        return hidden_block_bound(index, shard_count)
    return (K.DIM_ROW_BLOCKS // 4 * index // shard_count) * 4


def residual_first(shard, shard_count):
    return residual_block_bound(shard, shard_count) * K.MVMUL_TILE_DIM


def residual_elements(shard, shard_count):
    return (residual_block_bound(shard + 1, shard_count) - residual_block_bound(shard, shard_count)) * K.MVMUL_TILE_DIM


# Operations a participant yields:
#   ('read', tile, addr, bytes)                  sends back the value last written there, if any
#   ('write', tile, addr, bytes)                 a local or host store
#   ('noc_write', tile, addr, bytes, src, value) lands by the writer's next flush; src is read until then
#   ('flush',)                                   noc_wait_outstanding_id0
#   ('post', counter, src)                       counter = (kind, owner, poster); src word read until flush
#   ('wait', counter, n)                         until counter >= n
#   ('version', region)                          the participant starts a new use of the buffer


class Tile:
    def __init__(self, shard, shard_count):
        self.shard = shard
        self.shard_count = shard_count
        chips = 4 if shard_count == 4 * TILES_PER_CHIP else 1
        self.peers = shard_count // chips
        self.local = shard % TILES_PER_CHIP
        self.chip = shard // TILES_PER_CHIP
        self.target = [0] * K.MAX_SHARDS
        self.sequence = 0

    def coord(self, peer):
        return self.chip * TILES_PER_CHIP + peer

    def run(self, sequence, host):
        self.host = host
        for index, (_, kind, count) in enumerate(sequence):
            yield from self.check_command(index, kind, count)

    # One pass of brisc_main's command loop.
    def check_command(self, index, kind, count):
        for region in CHECK_REGIONS:
            yield ('version', region)
        yield ('wait', ('go', self.shard, self.host), index + 1)
        yield ('read', self.shard, K.L1_COMMAND_ADDR, REGIONS['CHECK'][1])
        yield from self.profile_begin()
        yield from self.run_check(kind, count)
        yield from self.profile_stage()
        yield ('write', self.shard, K.L1_GO_ADDR, 4)
        yield from self.allgather_barrier()
        yield from self.exchange_across_chips(0, 0, 0, 0, 1)
        yield from self.profile_stage()
        if self.shard == 0:
            yield ('post', ('sentinel', self.host, self.shard), None)

    def profile_begin(self):
        yield ('write', self.shard, K.L1_PROFILE_MARK_ADDR, REGIONS['PROFILE'][1])

    def profile_stage(self):
        yield ('write', self.shard, K.L1_PROFILE_MARK_ADDR, REGIONS['PROFILE'][1])

    def check_ref(self, count):
        yield ('read', self.shard, K.L1_CHECK_REFS_ADDR, count * 8)

    def run_check(self, kind, count):
        if kind == K.CHECK_DRAM:
            yield from self.check_ref(2)
        elif kind == K.CHECK_BARRIER:
            yield from self.check_barrier(min(count, BARRIER_ROUNDS))
        elif kind == K.CHECK_RMS:
            yield from self.check_ref(1)
            yield from self.rms_norm_to_bf16_vector(K.MOE_RESIDUAL_L1_ADDR, K.MVMUL_B_L1_ADDR)
        elif kind == K.CHECK_MATVEC_BF16:
            yield from self.check_ref(2)
            yield from self.mvmul_bf16_bias_dram(count, K.BF16_MVMUL_OUT_L1_ADDR, K.MVMUL_B_L1_ADDR)
        elif kind == K.CHECK_MATVEC_BFP8:
            yield from self.check_ref(2)
            yield from self.mvmul_bfp8_dram_range(K.MVMUL_B_L1_ADDR, K.SWIGLU_GATE_L1_ADDR, 0, count)
        elif kind == K.CHECK_SWIGLU:
            yield from self.swiglu_blocks(K.SWIGLU_OUT_L1_ADDR, 0, count)
        elif kind == K.CHECK_ADD_F32:
            yield from self.add_f32_range(K.MOE_OUT_L1_ADDR, K.MOE_RESIDUAL_L1_ADDR, count)
        else:
            raise ValueError(f'unknown check kind {kind}')

    def check_barrier(self, rounds):
        for _ in range(rounds):
            yield from self.allgather_barrier()
            yield from self.exchange_across_chips(0, 0, 0, 0, 1)

    def mvmul_bf16_bias_dram(self, row_blocks, output_base, b_base):
        yield ('write', self.shard, output_base, row_blocks * K.MVMUL_TILE_DIM * 4)
        yield ('read', self.shard, b_base, K.GPT_OSS_DIM * 2)

    def mvmul_bfp8_dram_range(self, b_base, output_base, first_block, block_count):
        end_block = first_block + block_count
        block = first_block
        # Bias and packed output have four contiguous blocks per output tile.
        while block < end_block:
            run_end = min((block // 4 + 1) * 4, end_block)
            yield ('write', self.shard, output_base + block // 4 * K.SWIGLU_TILE_BYTES + block % 4 * 32,
                   (run_end - block) * 32)
            block = run_end
        yield ('read', self.shard, b_base, K.GPT_OSS_DIM * 2)

    def swiglu_blocks(self, output_base, first_block, block_count):
        groups = range(first_block // 4, (first_block + block_count + 3) // 4)
        for base in (K.SWIGLU_GATE_L1_ADDR, K.SWIGLU_UP_L1_ADDR):
            yield ('read', self.shard, base + groups.start * K.SWIGLU_TILE_BYTES, len(groups) * K.SWIGLU_TILE_BYTES)
        yield ('write', self.shard, output_base + first_block * 32, block_count * 32)

    def add_f32_range(self, dst_addr, src_addr, elements):
        yield ('read', self.shard, src_addr, elements * 4)
        yield ('read', self.shard, dst_addr, elements * 4)
        yield ('write', self.shard, dst_addr, elements * 4)

    def allgather_arrive(self, peer):
        yield ('post', ('arrive', self.coord(peer), self.shard), None)

    def allgather_wait(self, first=0, count=None):
        count = self.peers if count is None else count
        for i in range(first, first + count):
            if i != self.local:
                self.target[i] += 1
                yield ('wait', ('arrive', self.shard, self.coord(i)), self.target[i])

    def allgather_barrier(self):
        for i in range(self.peers):
            if i != self.local:
                yield from self.allgather_arrive(i)
        yield from self.allgather_wait()

    def allgather_range(self, base, offset, size):
        for i in range(self.peers):
            if i != self.local:
                yield ('noc_write', self.coord(i), base + offset, size, base + offset, None)
        yield ('flush',)
        yield from self.allgather_barrier()

    def exchange_across_chips(self, base, offset, size, stride, pieces):
        chips = self.shard_count // self.peers
        if chips == 1:
            return
        for region in ('PCIE_STAGE', 'PCIE_IN', 'PCIE_OUT'):
            yield ('version', region)
        seq = self.sequence + 1
        self.sequence = seq
        courier = self.local + 1 < chips
        if courier:
            # Courier p sends to chip c+p+1 and receives from c-p-1.
            send = (self.chip + self.local + 1) % chips * TILES_PER_CHIP + self.local
            source = (self.chip - self.local - 1) % chips * TILES_PER_CHIP + self.local
            yield ('wait', ('ready', self.shard, send), seq - 1)
            yield ('write', self.shard, K.PCIE_OUT_OFFSET_ADDR, 8)
            if size:
                for piece in range(pieces):
                    yield ('noc_write', send, K.PCIE_STAGE_ADDR + piece * size, size, base + piece * stride + offset,
                           None)
            yield ('noc_write', send, K.PCIE_IN_OFFSET_ADDR, 8, K.PCIE_OUT_OFFSET_ADDR, (offset, size))
            yield ('flush',)
            yield ('read', send, K.PCIE_IN_OFFSET_ADDR, 4)
            yield ('write', self.shard, K.PCIE_OUT_OFFSET_ADDR, 4)
            yield ('write', self.shard, K.PCIE_OUT_SEQUENCE_ADDR, 4)
            yield ('post', ('in_sequence', send, self.shard), K.PCIE_OUT_SEQUENCE_ADDR)
            yield ('wait', ('in_sequence', self.shard, source), seq)
            in_offset, in_size = yield ('read', self.shard, K.PCIE_IN_OFFSET_ADDR, 8)
            if in_size:
                for peer in range(self.peers):
                    for piece in range(pieces):
                        yield ('noc_write', self.coord(peer), base + piece * stride + in_offset, in_size,
                               K.PCIE_STAGE_ADDR + piece * in_size, None)
            yield ('flush',)
            yield ('write', self.shard, K.PCIE_OUT_READY_ADDR, 4)
            yield ('post', ('ready', source, self.shard), K.PCIE_OUT_READY_ADDR)
        yield from self.allgather_barrier()
        if courier:
            yield ('flush',)

    def rms_norm_to_bf16_vector(self, input, output_base):
        multichip = self.shard_count > self.peers
        first = 0 if multichip else residual_first(self.local, self.peers)
        elements = K.GPT_OSS_DIM if multichip else residual_elements(self.local, self.peers)
        if multichip:
            owned_first = residual_first(self.shard, self.shard_count)
            owned_elements = residual_elements(self.shard, self.shard_count)
            chip_first = self.shard - self.local
            chip_begin = residual_first(chip_first, self.shard_count)
            chip_end = residual_first(chip_first + self.peers, self.shard_count)
            yield from self.allgather_range(input, owned_first * 4, owned_elements * 4)
            yield from self.exchange_across_chips(input, chip_begin * 4, (chip_end - chip_begin) * 4, 0, 1)
        yield ('read', self.shard, input + first * 4, elements * 4)
        if not multichip:
            yield ('write', self.shard, K.RMS_SCALAR_L1_ADDR + self.local * 4, 4)
            yield from self.allgather_range(K.RMS_SCALAR_L1_ADDR, self.local * 4, 4)
            yield ('read', self.shard, K.RMS_SCALAR_L1_ADDR, self.peers * 4)
        yield ('write', self.shard, output_base + first * 2, elements * 2)
        if not multichip:
            yield from self.allgather_range(output_base, first * 2, elements * 2)

class Host:
    def __init__(self, shard_count):
        self.shard_count = shard_count

    def run(self, sequence, host):
        self.host = host
        for index, (_, kind, count) in enumerate(sequence):
            yield from self.host_check(index, kind, count)

    # check_<name>, issue_check and issue_brisc_command in tt_backend.cpp
    def host_check(self, index, kind, count):
        for region in CHECK_REGIONS:
            yield ('version', region)
        for shard in range(self.shard_count):
            for addr, size in host_inputs(kind):
                yield ('write', shard, addr, size)
        for shard in range(self.shard_count):
            yield ('write', shard, K.L1_COMMAND_ADDR, REGIONS['CHECK'][1])
        for shard in reversed(range(self.shard_count)):
            yield ('write', shard, K.L1_GO_ADDR, 4)
            yield ('post', ('go', shard, self.host), None)
        yield ('wait', ('sentinel', self.host, 0), index + 1)
        yield ('read', 0, K.L1_PROFILE_STAGE_ADDR, K.PROFILE_STAGES * 4)
        for shard in range(self.shard_count):
            for addr, size in host_results(kind, count):
                yield ('read', shard, addr, size)


# L1 the host writes on every shard before a check, as (address, bytes); DRAM is outside the model.
def host_inputs(kind):
    one_ref, two_refs = (K.L1_CHECK_REFS_ADDR, 8), (K.L1_CHECK_REFS_ADDR, 16)
    gate_tiles = K.DIM_ROW_BLOCKS // 4 * K.SWIGLU_TILE_BYTES
    return {
        K.CHECK_DRAM: [two_refs],
        K.CHECK_BARRIER: [],
        K.CHECK_RMS: [(K.MOE_RESIDUAL_L1_ADDR, K.GPT_OSS_DIM * 4), one_ref],
        K.CHECK_MATVEC_BF16: [(K.MVMUL_B_L1_ADDR, K.GPT_OSS_DIM * 2), two_refs],
        K.CHECK_MATVEC_BFP8: [(K.MVMUL_B_L1_ADDR, K.GPT_OSS_DIM * 2), two_refs],
        K.CHECK_SWIGLU: [(K.SWIGLU_GATE_L1_ADDR, gate_tiles), (K.SWIGLU_UP_L1_ADDR, gate_tiles)],
        K.CHECK_ADD_F32: [(K.MOE_OUT_L1_ADDR, K.GPT_OSS_DIM * 4), (K.MOE_RESIDUAL_L1_ADDR, K.GPT_OSS_DIM * 4)],
    }[kind]


# L1 the host reads on every shard after a check; count is the check's count.
def host_results(kind, count):
    if kind == K.CHECK_MATVEC_BFP8:
        # tile_row_offset: four 16-value row blocks per 512-byte BF16 tile.
        return [(K.SWIGLU_GATE_L1_ADDR + block // 4 * K.SWIGLU_TILE_BYTES + block % 4 * 32, 32)
                for block in range(count)]
    return {
        K.CHECK_DRAM: [],
        K.CHECK_BARRIER: [],
        K.CHECK_RMS: [(K.MVMUL_B_L1_ADDR, K.GPT_OSS_DIM * 2)],
        K.CHECK_MATVEC_BF16: [(K.BF16_MVMUL_OUT_L1_ADDR, count * K.MVMUL_TILE_DIM * 4)],
        K.CHECK_SWIGLU: [(K.SWIGLU_OUT_L1_ADDR, K.GPT_OSS_DIM * 2)],
        K.CHECK_ADD_F32: [(K.MOE_OUT_L1_ADDR, K.GPT_OSS_DIM * 4)],
    }[kind]


REGION_STARTS = sorted((addr, name) for name, (addr, _) in REGIONS.items())


def region_of(addr, size):
    name = None
    for start, candidate in REGION_STARTS:
        if start <= addr:
            name = candidate
    if name is None or addr + size > REGIONS[name][0] + REGIONS[name][1] or size <= 0:
        return None
    return name


@dataclass(eq=False)
class Access:
    who: int
    owner: int
    region: str
    begin: int
    end: int
    write: bool
    version: int
    start: tuple
    where: str
    stop: tuple = None
    noc: bool = False
    read: bool = False


@dataclass
class Result:
    errors: list = field(default_factory=list)
    unread: Counter = field(default_factory=Counter)
    accepted: Counter = field(default_factory=Counter)
    stats: Counter = field(default_factory=Counter)


def where(gen):
    names = []
    while gen is not None:
        names.append(gen.gi_code.co_name)
        gen = gen.gi_yieldfrom
    return '>'.join(n for n in names if n not in ('run', 'rewrite'))


class Engine:
    def __init__(self, names):
        self.names = names
        self.count = len(names)
        self.clock = [[0] * self.count for _ in names]
        self.posts = {}
        self.waited = {}
        self.versions = [Counter() for _ in names]
        self.pending = [[] for _ in names]
        self.accesses = []
        self.shadow = {}
        self.values = {}
        self.result = Result()

    def error(self, message):
        self.result.errors.append(message)

    def tick(self, p):
        self.clock[p][p] += 1
        return tuple(self.clock[p])

    def access(self, p, owner, addr, size, write, gen, noc=False):
        region = region_of(addr, size)
        stamp = self.tick(p)
        if region is None:
            self.error(f'{self.names[p]} {where(gen)}: {size} bytes at {addr:#x} on {self.names[owner]} '
                       'are not within one buffer')
            return None
        access = Access(p, owner, region, addr, addr + size, write, self.versions[p][region], stamp, where(gen),
                        stop=None if noc else stamp, noc=noc)
        self.accesses.append(access)
        base, length = REGIONS[region]
        shadow = self.shadow.setdefault((owner, region), [None] * length)
        if write:
            shadow[addr - base:addr - base + size] = [access] * size
            return access
        stale = 0
        for writer in set(shadow[addr - base:addr - base + size]):
            if writer is None or writer.version != access.version:
                stale += 1
            else:
                writer.read = True
        if stale:
            self.error(f'{self.names[p]} {where(gen)}: reads {region}+{addr - base:#x}..{addr - base + size:#x} '
                       f'on {self.names[owner]}, not all written for this use')
        return access

    def step(self, p, op, gen):
        kind = op[0]
        if kind == 'read':
            _, owner, addr, size = op
            self.access(p, owner, addr, size, False, gen)
            return self.values.get((owner, addr))
        if kind == 'write':
            _, owner, addr, size = op
            self.access(p, owner, addr, size, True, gen)
        elif kind == 'noc_write':
            _, owner, addr, size, src, value = op
            self.result.stats['writes'] += 1
            source = self.access(p, p, src, size, False, gen, noc=True)
            dest = self.access(p, owner, addr, size, True, gen, noc=True)
            self.pending[p] += [a for a in (source, dest) if a]
            if value is not None:
                self.values[(owner, addr)] = value
        elif kind == 'flush':
            stamp = self.tick(p)
            for access in self.pending[p]:
                access.stop = stamp
            self.pending[p] = []
        elif kind == 'post':
            _, counter, src = op
            if counter[2] != p:
                raise ValueError(f'{self.names[p]} posts to {counter}, owned by poster {counter[2]}')
            self.result.stats['posts'] += 1
            if src is not None:
                source = self.access(p, p, src, 4, False, gen, noc=True)
                self.pending[p] += [source] if source else []
            self.posts.setdefault(counter, []).append(self.tick(p))
        elif kind == 'wait':
            _, counter, n = op
            self.waited[counter] = max(self.waited.get(counter, 0), n)
            if n > 0:
                post = self.posts[counter][n - 1]
                self.clock[p] = [max(a, b) for a, b in zip(self.clock[p], post)]
            self.tick(p)
        elif kind == 'version':
            self.versions[p][op[1]] += 1
        else:
            raise ValueError(f'unknown operation {op}')
        return None

    def run(self, gens):
        ops = [None] * self.count
        sends = [None] * self.count
        done = [False] * self.count
        progress = True
        while progress:
            progress = False
            for p, gen in enumerate(gens):
                while not done[p]:
                    if ops[p] is None:
                        try:
                            ops[p] = gen.send(sends[p])
                        except StopIteration:
                            done[p] = True
                            break
                    op = ops[p]
                    if op[0] == 'wait' and len(self.posts.get(op[1], ())) < op[2]:
                        break
                    sends[p] = self.step(p, op, gen)
                    ops[p] = None
                    progress = True
        if not all(done):
            self.deadlock(gens, ops, done)
            self.check_races()
            return
        for p, pending in enumerate(self.pending):
            if pending:
                self.error(f'{self.names[p]}: {len(pending)} NoC accesses never complete')
        for counter, stamps in self.posts.items():
            # A ready credit is consumed by the exchange after the last one.
            spare = 1 if counter[0] == 'ready' else 0
            if len(stamps) != self.waited.get(counter, 0) + spare:
                self.error(f'{self.names[counter[2]]} posts {counter[0]} to {self.names[counter[1]]} '
                           f'{len(stamps)} times; {self.waited.get(counter, 0)} are awaited')
        self.check_races()
        for a in self.accesses:
            if a.write and a.noc and a.who != a.owner and not a.read:
                self.result.unread[(a.region, a.where)] += 1

    def deadlock(self, gens, ops, done):
        blocked = {p: ops[p] for p in range(self.count) if not done[p]}
        for p, op in blocked.items():
            _, counter, n = op
            have = len(self.posts.get(counter, ()))
            self.error(f'{self.names[p]} {where(gens[p])}: waits for {counter[0]} {n} from '
                       f'{self.names[counter[2]]}, has {have}' +
                       ('; the poster has finished' if done[counter[2]] else ''))
        p = next(iter(blocked))
        seen = []
        while p in blocked and p not in seen:
            seen.append(p)
            p = blocked[p][1][2]
        if p in seen:
            cycle = seen[seen.index(p):] + [p]
            self.error('deadlock: wait-for cycle ' + ' -> '.join(self.names[q] for q in cycle))
        else:
            self.error('deadlock: no wait-for cycle; a post is missing')

    def check_races(self):
        def ordered(a, b):
            return b.start[a.who] >= a.stop[a.who]

        groups = {}
        for a in self.accesses:
            if a.stop is not None:
                groups.setdefault((a.owner, a.region), []).append(a)
        races = Counter()
        for (owner, region), accesses in groups.items():
            accesses.sort(key=lambda a: a.begin)
            for i, a in enumerate(accesses):
                for b in accesses[i + 1:]:
                    if b.begin >= a.end:
                        break
                    self.result.stats['pairs'] += 1
                    if (a.write or b.write) and not ordered(a, b) and not ordered(b, a):
                        first, second = sorted((a.where, b.where))
                        key = (region, first.split('>')[-1], second.split('>')[-1])
                        if key in ACCEPTED or (key[0], key[2], key[1]) in ACCEPTED:
                            self.result.accepted[key] += 1
                        else:
                            races[(region, first, second)] += 1
        for (region, first, second), n in races.items():
            self.error(f'race on {region}: {first} and {second} ({n} pairs)')


def check(shard_count, sequence, tile=Tile):
    names = [f'shard {i}' for i in range(shard_count)] + ['host']
    engine = Engine(names)
    host = shard_count
    gens = [tile(i, shard_count).run(sequence, host) for i in range(shard_count)]
    gens.append(Host(shard_count).run(sequence, host))
    engine.run(gens)
    return engine.result


# Every check in order, then each check alone (--only), each for ROUNDS rounds (--repeat).
def sequences():
    listed = checks()
    yield 'all checks', listed * ROUNDS
    for entry in listed:
        yield f'only {entry[0]}', [entry] * ROUNDS


def report(shard_count, label, result):
    tiles = 'tile' if shard_count == 1 else 'tiles'
    print(f'{shard_count} {tiles}, {label}: {result.stats["posts"]} posts, {result.stats["writes"]} NoC writes, '
          f'{result.stats["pairs"]} overlapping access pairs; ' + ('FAIL' if result.errors else 'ok'))
    for message in result.errors[:20]:
        print('  ' + message)
    if len(result.errors) > 20:
        print(f'  ... {len(result.errors) - 20} more')
    for (region, at), n in sorted(result.unread.items()):
        print(f'  unread: {n} writes to {region} from {at}')
    for key, n in sorted(result.accepted.items()):
        print(f'  accepted race on {key[0]}: {key[1]} and {key[2]} ({n} pairs)')


def rewrite(gen, edit):
    """Replays gen with each operation replaced by the list edit returns, which may include it."""
    value = None
    while True:
        try:
            op = gen.send(value)
        except StopIteration:
            return
        value = None
        for new in edit(op):
            result = yield new
            if new is op:
                value = result


class Tests(unittest.TestCase):
    def check(self, tile, shard_count=32):
        return check(shard_count, checks() * ROUNDS, tile=tile)

    def assertFails(self, result, pattern):
        self.assertTrue(any(re.search(pattern, e) for e in result.errors), result.errors[:5])

    def test_topologies(self):
        for shard_count in TOPOLOGIES:
            for label, sequence in sequences():
                with self.subTest(shard_count=shard_count, sequence=label):
                    result = check(shard_count, sequence)
                    self.assertEqual(result.errors, [])
                    self.assertEqual(result.unread, Counter())

    def test_constants(self):
        self.assertEqual(K.PCIE_IN_OFFSET_ADDR - K.PCIE_EXCHANGE_ADDR, 32)
        self.assertEqual(K.PCIE_OUT_READY_ADDR - K.PCIE_EXCHANGE_ADDR, 60)
        self.assertEqual(K.SWIGLU_OUTPUT_BYTES, 45 * 128)
        starts = sorted(REGIONS.values())
        for (a, size), (b, _) in zip(starts, starts[1:]):
            self.assertLessEqual(a + size, b)
        listed = checks()
        self.assertEqual(sorted(kind for _, kind, _ in listed), list(range(K.CHECK_DRAM, K.CHECK_ADD_F32 + 1)))
        self.assertGreaterEqual(dict((kind, count) for _, kind, count in listed)[K.CHECK_BARRIER], BARRIER_ROUNDS)

    def test_receive_before_send(self):
        class Tile_(Tile):
            def exchange_across_chips(self, base, offset, size, stride, pieces):
                chips = self.shard_count // self.peers
                if chips > 1 and self.local + 1 < chips:
                    source = (self.chip - self.local - 1) % chips * TILES_PER_CHIP + self.local
                    yield ('wait', ('in_sequence', self.shard, source), self.sequence + 1)
                yield from super().exchange_across_chips(base, offset, size, stride, pieces)

        result = self.check(Tile_)
        self.assertFails(result, r'deadlock: wait-for cycle shard \d+ -> shard')

    def test_skipped_barrier(self):
        class Tile_(Tile):
            def check_barrier(self, rounds):
                yield from super().check_barrier(rounds - (self.shard == 5))

        result = self.check(Tile_)
        self.assertFails(result, r'shard 4 .*: waits for arrive \d+ from shard 5')
        self.assertFails(result, r'deadlock: wait-for cycle .*shard 5 -> host')

    def test_extra_arrival(self):
        class Tile_(Tile):
            def allgather_barrier(self):
                if self.shard == 9 and self.target[0] == 0:
                    yield from self.allgather_arrive(0)
                yield from super().allgather_barrier()

        result = self.check(Tile_)
        self.assertFails(result, r'shard 9 posts arrive to shard 8 \d+ times; \d+ are awaited')

    def test_stage_reuse(self):
        class Tile_(Tile):
            def exchange_across_chips(self, base, offset, size, stride, pieces):
                yield from rewrite(super().exchange_across_chips(base, offset, size, stride, pieces),
                                   lambda op: [] if op[0] == 'wait' and op[1][0] == 'ready' else [op])

        result = self.check(Tile_)
        self.assertFails(result, r'race on PCIE_IN')

    def test_missing_send(self):
        class Tile_(Tile):
            def allgather_range(self, base, offset, size):
                yield from rewrite(super().allgather_range(base, offset, size),
                                   lambda op: [] if op[0] == 'noc_write' and self.shard == 2 and op[1] == 6 else [op])

        result = self.check(Tile_, shard_count=8)
        self.assertFails(result, r'shard 6 .*: reads RMS_SCALAR\+0x0\.\.0x20 on shard 6, not all written')
        self.assertFails(result, r'host host_check: reads MVMUL_B\+0x0\.\.0x1680 on shard 6, not all written')

    def test_stage_overflow(self):
        class Tile_(Tile):
            def exchange_across_chips(self, base, offset, size, stride, pieces):
                if size:
                    stride, pieces = 0, K.PCIE_STAGE_BYTES // size + 1
                yield from super().exchange_across_chips(base, offset, size, stride, pieces)

        result = self.check(Tile_)
        self.assertFails(result, r'bytes at 0x[0-9a-f]+ on shard \d+ are not within one buffer')

    def test_late_go_clear(self):
        class Tile_(Tile):
            def check_command(self, index, kind, count):
                clear = ('write', self.shard, K.L1_GO_ADDR, 4)
                late = []

                # Clear GO after the completion exchange instead of before the barrier.
                def edit(op):
                    if op == clear:
                        late.append(op)
                        return []
                    if late and op == ('write', self.shard, K.L1_PROFILE_MARK_ADDR, REGIONS['PROFILE'][1]):
                        return [late.pop(), op]
                    return [op]

                yield from rewrite(super().check_command(index, kind, count), edit)

        result = self.check(Tile_, shard_count=8)
        self.assertFails(result, r'race on GO: check_command and host_check')

    def test_early_sentinel(self):
        class Tile_(Tile):
            def check_command(self, index, kind, count):
                sentinel = ('post', ('sentinel', self.host, self.shard), None)

                # Report completion before the completion barrier.
                def edit(op):
                    if op == sentinel:
                        return []
                    if self.shard == 0 and op == ('write', self.shard, K.L1_GO_ADDR, 4):
                        return [op, sentinel]
                    return [op]

                yield from rewrite(super().check_command(index, kind, count), edit)

        result = self.check(Tile_, shard_count=8)
        self.assertFails(result, r'race on SWIGLU_OUT: check_command and host_check')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        tests = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
        return not unittest.TextTestRunner().run(tests).wasSuccessful()
    failed = False
    for shard_count in TOPOLOGIES:
        for label, sequence in sequences():
            result = check(shard_count, sequence)
            report(shard_count, label, result)
            failed |= bool(result.errors)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
