"""R5.3: the host's per-token PLE lookup for the resident decode, fast and exact.

A decode token's PLE row is 16 n-gram table rows (8 bigram, 8 trigram hash heads; 160 values each, 2,560 in all) of the pack's IQ4_NL
`per_layer_token_embd` (28.8 GB, quant/pack_source.py PLE_TABLE). r2_check's StubPLEEmbedding reads them one at a time through
pack_source.ple_rows -> dequant.read_range, which opens the file and dequantizes per row (~0.4-2.2 ms a token warm, 7.5 ms cold, on the
critical path between two steps: the next token is known only after the device's argmax). PLEHostLookup gives the same bits with:

- the 16 head ids in plain integer arithmetic: the demo's reference.ngram_token_ids for one token after a 2-token context (int64 products
  wrap, xor, a non-negative remainder by each head's prime, plus its offset; the EOS rule of _shift_right_ignore_eos: the trigram's
  second-previous token is EOS when the previous one is);
- the rows by one pread each on a file descriptor kept open (the table's rows are contiguous: part p's row r is global row
  p 2,500,012 + r, 90 bytes), then ONE dequantize call over the 16 joined rows (whole IQ4_NL blocks: a valid block stream) and one bf16
  rounding (torch's float32 -> bfloat16, round to nearest even, as the stub);
- prewarm(): the table asked into the page cache once (posix_fadvise WILLNEED, quant/pack_source.py prewarm), so no row read waits for the
  disk — unless the kernel has evicted those pages again (R5.2: 1.75 ms tokens at 32K with seeded random-ish tokens);
- load_ram() (P1 R6, the robust option): the whole table (28.8 GB) read once into this process's anonymous memory (several threads of
  large preads; nothing the page cache can take back), then rows() gathers the 16 rows from it with no system call.

The rows are copied out of pread buffers (never a view of a file mapping: docs/incidents/2026-12-02.md).
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quant"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import dequant  # noqa: E402
import gguf_header as gh  # noqa: E402
import pack_source as ps  # noqa: E402

_M64 = (1 << 64) - 1


def _i64(x: int) -> int:
    """x wrapped to a signed 64-bit integer (torch's int64 multiply)"""
    x &= _M64
    return x - (1 << 64) if x >> 63 else x


class PLEHostLookup:
    """lookup(input_ids [[token]], previous_context [1, 2] or None) -> (e [1, 1, 2560] bf16, next context [1, 2]): StubPLEEmbedding's
    interface and bits. spec: the demo's build_ngram_hash_spec result (ngram_size 3); eos: the EOS token id."""

    def __init__(self, pack, spec, eos: int):
        assert spec.ngram_size == 3, "bigram and trigram heads"
        self.m0, self.m1, self.m2 = (int(v) for v in spec.layer_multipliers.tolist())
        self.primes = [int(v) for v in spec.head_vocab_sizes.tolist()]
        self.offsets = [int(v) for v in spec.head_offsets.tolist()]
        self.hpn = int(spec.heads_per_ngram)
        assert len(self.primes) == 2 * self.hpn
        self.eos = int(eos)
        e = pack.entries[ps.PLE_TABLE]
        self.path = e.path
        self.base = e.header["data_offset"] + e.tensor["offset"]
        _n, blck, tsize = gh.TYPES[e.tensor["type"]]
        self.raw_row = ps.PLE_DIM // blck * tsize  # (90 B for IQ4_NL)
        self.type_name = e.tensor["type_name"]
        self.rows_total = ps.PLE_PARTS * ps.PLE_PART_ROWS
        self.fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        self._pack = pack
        self.ram = None  # (load_ram: the table's bytes, uint8)

    def prewarm(self, log=print):
        ps.prewarm(self._pack, log=log)

    def load_ram(self, threads: int = 8, chunk: int = 256 << 20, log=print) -> float:
        """the whole table into anonymous memory (rows_total x raw_row bytes; np.empty, then `threads` workers pread `chunk`-byte pieces
        straight into it — os.preadv releases the GIL); rows() reads from it afterwards. Returns the seconds it took."""
        t0 = time.time()
        n = self.rows_total * self.raw_row
        buf = np.empty(n, dtype=np.uint8)
        view = memoryview(buf)

        def piece(off):
            end = min(off + chunk, n)
            while off < end:
                got = os.preadv(self.fd, [view[off:end]], self.base + off)
                if got <= 0:
                    raise ValueError(f"truncated n-gram table at byte {off} of {n}")
                off += got

        with ThreadPoolExecutor(max_workers=threads) as ex:
            list(ex.map(piece, range(0, n, chunk)))
        self.ram = buf
        secs = time.time() - t0
        log(f"ple_host: n-gram table in RAM: {n / 1e9:.1f} GB in {secs:.1f} s ({n / 1e9 / max(secs, 1e-9):.1f} GB/s, {threads} threads)")
        return secs

    def close(self):
        self.ram = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def ids(self, tok: int, c0: int, c1: int) -> list:
        """the 16 global table rows of token tok after the context (c0, c1) (c1 the previous token): bigram heads, then trigram heads"""
        s2 = self.eos if c1 == self.eos else c0
        big = _i64(_i64(tok * self.m0) ^ _i64(c1 * self.m1))
        tri = _i64(big ^ _i64(s2 * self.m2))
        h = self.hpn
        return [big % self.primes[k] + self.offsets[k] for k in range(h)] + [
            tri % self.primes[k] + self.offsets[k] for k in range(h, 2 * h)
        ]

    def rows(self, ids: list) -> torch.Tensor:
        """[len(ids), 160] bf16: the table rows, one pread each and one dequantize call"""
        fd, rr, base = self.fd, self.raw_row, self.base
        if self.ram is not None:
            a = np.asarray(ids, dtype=np.int64)
            if a.size and not (0 <= int(a.min()) and int(a.max()) < self.rows_total):
                raise IndexError(f"n-gram row outside the table: {ids}")
            raw = self.ram[(a[:, None] * rr + np.arange(rr)).reshape(-1)].tobytes()  # (a copy, never a view of the table)
            x = dequant.dequantize(self.type_name, raw, ps.PLE_DIM * len(ids))
            return torch.from_numpy(x.reshape(len(ids), ps.PLE_DIM)).bfloat16()
        raws = []
        for i in ids:
            if not 0 <= i < self.rows_total:
                raise IndexError(f"n-gram row {i} outside the table")
            raw = os.pread(fd, rr, base + i * rr)
            if len(raw) != rr:
                raise ValueError(f"truncated n-gram row {i}")
            raws.append(raw)
        x = dequant.dequantize(self.type_name, b"".join(raws), ps.PLE_DIM * len(ids))
        return torch.from_numpy(x.reshape(len(ids), ps.PLE_DIM)).bfloat16()

    def lookup(self, input_ids, previous_context=None):
        """previous_context: None (EOS history), the stub's [1, 2] tensor, or the demo's (c0, c1) tuple (Qwen38PrefillResult.ple_context,
        ttnn/ple.py ngram_token_ids_decode_step: the same order — the next context is (c1, token))"""
        assert input_ids.numel() == 1, "one token a step"
        tok = int(input_ids.reshape(-1)[0])
        if previous_context is None:
            c0 = c1 = self.eos
        else:
            c = previous_context.reshape(-1).tolist() if hasattr(previous_context, "reshape") else list(previous_context)
            c0, c1 = (int(v) for v in c)
        e = self.rows(self.ids(tok, c0, c1)).reshape(1, 1, -1)
        return e, torch.tensor([[c1, tok]], dtype=torch.long)
