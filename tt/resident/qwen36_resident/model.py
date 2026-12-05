# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Resident Qwen3.6-27B decode on QB2: builds the one-program-per-chip decode step and its torch reference.

A decode step runs `layers` decoder layers (layer l is a full-attention layer when attn_interval > 0 and
(l + 1) % attn_interval == 0, otherwise a Gated DeltaNet layer) and optionally the lm_head, TP-sharded over
a 1 x N mesh. Per chip:
  - 32 streamer cores (4 per DRAM bank) hold a replica of x, run the rmsnorms, stream their column slices
    of every weight through the weight ring and run the projections, conv1d + silu and the MLP;
  - 12 GDN head cores (one per local value head) run the delta-rule recurrence;
  - the attention leader, the tail core and 30 chunk workers run the gated attention over the KV cache;
  - one hub core all-reduces the partials over fabric and multicasts the slots back.
Recurrent state, conv history and KV cache live in DRAM and are updated in place every step; the host
writes the token state (position, x0 = embedding, rope tables) before a step and reads x / logits after.

Weights are given per kind with `copies` distinct layers each ("gdn", "attn": mixer weights of the k-th
layer of that kind use copy k % copies; "mlp", "out": per layer l, copy l % copies). Norm weights are
folded into the following projection. The torch reference applies the same (dequantized) weights and
bf16 rounding points.
"""

import math
import os
import weakref

import numpy as np
import torch
from loguru import logger

import ttnn
from qwen36_resident import PKG_DIR
from qwen36_resident import fabric_guard  # tt-strata: the hubs' fabric, checked before their programs
from qwen36_resident.common import (
    BFP2,
    BFP2_FORMAT,
    bfp2_decode,
    bfp2_encode,
    bfp2_round,
    EPS,
    HIDDEN,
    MODEL,
    HIDDEN_REAL,
    GDN_OUT_SIGMOID,
    INTER,
    INTER_REAL,
    L1_WEIGHT_BUDGET,
    BH_L1_UNRESERVED_BASE,
    KCB_EXTRA_KB,
    PER_BANK,
    TILE,
    TILE_BYTES,
    Deferred,
    bank_core_cols,
    block_geometry,
    device_zeros,
    f32_bits,
    gate_up_core_cols,
    materialize,
    quantize,
    rect_cover,
    split,
    streamer_cores,
)

KDIR = f"{PKG_DIR}/kernels/"
# GDN
NK, NV, DK, DV, CONV_K = 16, 48, 128, 128, 4
# attention
# (tt-strata P1 R4: Flash-Next's full-attention layers are QSA with 2 KV heads, each on a chip pair: the demo's pair grouping, chips 0, 1
# KV head 0, chips 2, 3 head 1, each chip its 6 query heads; the 27B: 4 KV heads, one per chip)
NQ, NKV, HD, ROT = 24, (2 if MODEL == "flashnext" else 4), 256, 64
ROPE_THETA = 10_000_000.0
PROJ_DT, OUT_DT, GU_DT, DOWN_DT, HEAD_DT = (
    ttnn.bfloat8_b,
    ttnn.bfloat8_b,
    ttnn.bfloat4_b,
    ttnn.bfloat8_b,
    ttnn.bfloat8_b,
)
# attention workers (the last one the tail core); more workers split long contexts finer (and change the summation
# order of the partials). 40 still fits a rectangle of the P300 grid next to the streamers.
WORKERS = int(os.environ.get("RESIDENT_ATTN_WORKERS", "32"))
FANIN = 8
# chunk workers take tiles round robin over all banks (attn_common.hpp chunk_of)
ATTN_RR = os.environ.get("RESIDENT_ATTN_RR", "0") == "1"
# chunk workers read their KV tiles over both NOCs (attn_common.hpp two_nocs; the same reads and arithmetic, so
# the same numbers): 24.1 -> 20.5 ms TPOT at 262K, the KV stream is NOC-bound on one NOC
ATTN_2NOC = os.environ.get("RESIDENT_ATTN_2NOC", "1") == "1"
KV_BLOCK = 8  # KV position tiles per streamed block of an attention worker
(
    SEM_SLOTS,
    SEM_ACT,
    SEM_GATHER,
    SEM_FLAG,
    SEM_HEADS,
    SEM_ROWS,
    SEM_Q,
    SEM_m,
    SEM_M,
    SEM_PART,
    SEM_ADDR,
    SEM_LOCAL,
    SEM_GROUP,
    SEM_RADDR,  # row groups: the mixers' row buffer address, leader -> streamers
) = range(14)
HEAD_FP32_CBS = (5, 6, 7, 15, 30, 31)
# the chunked verify's head cores (gdn_chunk_compute.cpp): fp32 CBs unpacked straight to DEST, and every CB
CHUNK_FP32_CBS = (5, 6, 11, 16, 25, 28)
# (GDN of a verify of R > 2 rows in the chunked / WY form, gdn_chunk_*.cpp; 0: the rows one after another)
GDN_CHUNK = os.environ.get("RESIDENT_GDN_CHUNK", "1") == "1"
# (P1 R7.1: the 2-row verify too — its two rows in one state pass instead of row 1 after row 0's stored state; the token state then carries
# prev = a, the previous step's accepted row, instead of the GDN state slot. Default on since r7gc (2026-12-03: as accurate as the sequential
# chain, 2-row step at 1K 13.856 -> 12.942 ms); RESIDENT_GDN_CHUNK2=0: the rows one after another)
GDN_CHUNK2 = os.environ.get("RESIDENT_GDN_CHUNK2", "1") == "1"
# (attention of a verify of R > 2 rows in packed passes of several rows, attn_common.hpp; 0: a pass per row)
ATTN_PACKED = os.environ.get("RESIDENT_ATTN_PACKED", "1") == "1"
# (row groups: attention tail cores taking the active users alternately, attn_common.hpp kTails; 1 = one tail. Two
# tails halve the tail's per-user work but take a chunk worker; while the per-user loop is bound by the M round trip
# (not the tail) one tail is faster at long contexts: default 1)
ATTN_TAILS = int(os.environ.get("RESIDENT_ATTN_TAILS", "1"))
HUB_LINKS = int(os.environ.get("RESIDENT_HUB_LINKS", "2"))  # fabric links per neighbour the hubs' all-reduce uses
# (debug, row groups: the attention leader's per-iteration timeline, attn_leader_writer.cpp mark_it)
ATTN_TS = os.environ.get("RESIDENT_ATTN_TS", "0") == "1"
# (debug: the GDN head cores' per-step timeline, gdn_head_compute.cpp mark)
GDN_TS = os.environ.get("RESIDENT_GDN_TS", "0") == "1"
# row groups: size the weight ring from the L1 actually left on the streamers (up to the one-group ring) instead of
# the per-group reservation estimate (act_bytes), which overstates what a second group takes
RING_AUTO = os.environ.get("RESIDENT_RING_AUTO", "1") == "1"
RING_MARGIN = 64 * 1024  # L1 left free below the lowest L1 buffer (later small allocations, e.g. global semaphores)
RING_MIN = 96 * 1024  # a smaller weight ring is refused (row groups), not run slowly
# single-core persistent L1 scratch (the attention leader's row-max slots, the hub's candidate slots) placed inside the
# logits buffer's address range on their cores, which hold no logits (L1 buffers take the same range on every core):
# the weight rings get that L1 back (DB3 phase 2 found the shared build's ring 30 KB short of the batch build's)
L1_ALIAS = os.environ.get("RESIDENT_L1_ALIAS", "1") == "1"


class _L1Alias:
    """a persistent L1 scratch living in another L1 buffer's address range on cores that buffer leaves unused"""

    def __init__(self, host, offset=0):
        self.host, self.offset = host, offset

    def buffer_address(self):
        return self.host.buffer_address() + self.offset


HUB_MC_NOCS = int(os.environ.get("RESIDENT_HUB_MC_NOCS", "2"))  # NOCs the hub multicasts x over (mlp_hub.cpp mc_nocs)
DM_OS_KERNELS = ("streamer_reader.cpp", "streamer_writer.cpp")  # (verify rows: -Os, see kernel())
SNAP_COPY_CORES = int(os.environ.get("RESIDENT_SNAP_COPY_CORES", "8"))  # (slot snapshots: page-copy cores per chip)
SNAP_PIECE_MB = float(os.environ.get("RESIDENT_SNAP_PIECE_MB", "32"))  # (slot snapshots: KV staging a chip at a time)
TOK_PREV = 14  # token state word: the previous verify step's accepted drafts (chunked GDN; none: 0xFFFFFFFF)
TOK_X0 = 64
TOK_SLOT = 4  # token state word: the GDN state slot of row 0 (verify)
TOK_SLOT_ROWS = 15  # the same for a verify of R > 2 rows (words 1 .. R hold their positions)
TOK_ACTIVE, TOK_PRESERVE = 9, 10  # rows mode token state words (kernels/active_rows.hpp)
TOP_K = 32  # sampling::kTopK: the candidates of on-device sampling, the largest top-k it serves
# tt-strata P1 R6.1 (cand_lists): the host sampler's candidates, each streamer's top CAND_K logits (sampling.hpp SAMPLING_TOP_K on the
# streamer writer); a top_k up to CAND_K is drawn exactly
CAND_K = 64
# Strata S0 step 2 part 1 (S0-8, RESIDENT_KV_K_BFP4, default off — WORK IN PROGRESS, the kernels follow): K stored
# Hadamard-rotated in bfp4 tiles — q and k rotated by HAD after RoPE (scores unchanged: HAD is orthogonal; the rotation
# spreads K's outlier channels so 4-bit mantissas hold it: emulated NLL +0.28% at 8K, within noise at 32K)
K_BFP4 = os.environ.get("RESIDENT_KV_K_BFP4", "0") == "1"
# (the KV formats' tile bytes: common.py's block formats, and R4.1b's bf16 — apart, as common.TILE_BYTES sets the weight ring's alignment)
KV_TILE_BYTES = {**TILE_BYTES, ttnn.bfloat16: 2048}
# tt-strata P1 R4.1b (RESIDENT_QSA_INPLACE, Flash-Next only, default off): the attention KV in the demo's QSA layout, read and written in
# place (kernels/attn_common.hpp kQsa): per chip one bf16 ROW_MAJOR tensor [copies * C, 512], a row [V | K] (the demo's packed_kv_cache
# row: K normed and roped), C rows per layer copy (the allocated context); the attention KV CBs in bf16. Batch-1 decode only.
QSA_INPLACE = MODEL == "flashnext" and os.environ.get("RESIDENT_QSA_INPLACE", "0") == "1"
# (R4.1b-2: with it the indexer's upkeep — the projection row's index columns [the 4 index query heads (4 x 128) | raw key (128)] after v
# (every chip all 4 heads: R4.2 scores the blocks locally, no cross-chip sum), the raw-key ring and the compressed index cache per layer
# copy, kernels/attn_common.hpp kIt / kIqT)
QID, QRATIO, QIH = 128, 4, 4
# (R4.3d: chip-split scoring from more than 8,192 complete blocks, kernels/qsa_xchg.hpp; RESIDENT_QSA_CHIPSPLIT=1 turns it on. Off by default
# for standalone builds; the R6 engine turns it on (tt/engine/engine_resident.py resident_env) since its hang was fixed (aec2ae49) and it
# saved 0.74 / 1.41 ms a step at 131K / 262K. With l1_pack its two buffers lie in the arena: the hub's exchange buffer after the route
# lists, the leader's exchange areas in its selection buffer, +12,608 B of arena)
QSA_CHIPSPLIT = QSA_INPLACE and os.environ.get("RESIDENT_QSA_CHIPSPLIT", "0") == "1"
# (the R4.3d hang probe: every exchange wait bounded (~19 ms of the wall clock); a wait that runs out records its status words — the
# hub's at qsa_x_t word kXCnt+16.., the leader's at qsa_sel_lead_t word kSelLeadWords.. — and drops the split for the launch,
# qsa_xchg.hpp probe_wait; r2_check reads them, qsa_cs_status)
QSA_CS_PROBE = QSA_CHIPSPLIT and os.environ.get("RESIDENT_QSA_CS_PROBE", "0") == "1"
# (qsa_xchg::kCsMinBlocks: the split runs with more complete blocks than this. P1 R7 (b): RESIDENT_QSA_CS_MIN_BLOCKS moves it for the
# crossover measurement — passed to every kernel as the define QSA_CS_MIN_BLOCKS only when it is not 8192, so that the default builds stay
# byte for byte; at least kTopK = 512: a split step must be a sparse one, the hub's exchange runs only where the leader selects)
QSA_CS_MIN_DEFAULT = 8192
QSA_CS_MIN_BLOCKS = int(os.environ.get("RESIDENT_QSA_CS_MIN_BLOCKS", str(QSA_CS_MIN_DEFAULT)))
assert QSA_CS_MIN_BLOCKS >= 512, f"RESIDENT_QSA_CS_MIN_BLOCKS={QSA_CS_MIN_BLOCKS}: at least kTopK = 512 complete blocks"
QSA_XWORDS = 3 * 4 * 528 + 16  # (qsa_xchg::kXStat)
QSA_X_WORDS = 3 * 4 * 528 + 64  # (qsa_xchg::kXWords: the hub's exchange buffer, 6,400 words)
QSA_SELX = 9328  # (attn_common.hpp kSelX: the leader's receive area in its selection buffer, words)
QSA_XSTAT, QSA_LEADSTAT = 3 * 4 * 528 + 16, 12544  # (the hang probe's status words: qsa_xchg.hpp kXStat, attn_common.hpp kSelLeadWords)
QSA_HUB_STAT = ("launches_on", "phases", "rounds_done", "failed", "seen", "wanted", "cnt0", "cnt1", "cnt2", "cnt3", "cnt_lead",
                "fail_launch", "fail_it", "complete")
QSA_LEAD_STAT = ("launches_on", "rounds_done", "failed_round", "seen", "wanted", "fail_it", "fail_launch", "complete")
QTOPK = 512  # (R4.2c: the selected blocks of a sparse step)
QSCALE = float(torch.tensor(QID**-0.5).bfloat16())  # (R4.2a: the block scores' scale as the kernels hold it, bf16)
K_DT = ttnn.bfloat16 if QSA_INPLACE else (ttnn.bfloat4_b if K_BFP4 else ttnn.bfloat8_b)
# (S0-8 A/B: 0 = the decode-written K rows truncated by the packer, no writer hop — a timing probe, not for serving)
K_RTN = os.environ.get("RESIDENT_KV_K_RTN", "1") == "1"
K_PATCH = int(os.environ.get("RESIDENT_KV_K_PATCH", "1"))
# O-1c (default off until validated): row-group builds send the hub their partials as bfp8 batch x 32 tiles (half the
# all-reduce's fabric bytes; streamer_common.hpp kHubBfp8, mlp_hub.cpp slot_bytes)
HUB_BFP8 = os.environ.get("RESIDENT_HUB_BFP8", "0") == "1"  # (A/B: 0 leaves the write-back's k row truncated)
# (with HUB_BFP8: the hub adds the residual in fp32 instead of chip 0's partial carrying it through bfp8; mlp_hub.cpp
# kHubRes — RESIDENT_HUB_RES=0 for the A/B)
HUB_RES = os.environ.get("RESIDENT_HUB_RES", "1") == "1"
# O-2 (default off until validated): row-group builds overlap a layer's attention users (attn_common.hpp kAttnPipe)
ATTN_PIPE = os.environ.get("RESIDENT_ATTN_PIPE", "0") == "1"
SEM_m1, SEM_PART1 = 14, 15  # (O-2: the odd iterations' row-max / partial semaphores, attention cores only)
SEM_MOE = 15  # tt-strata P1 R3: the MoE cores' activation arrivals (streamers only; SEM_PART1 lives on the attention cores)
MOE_CB_TILES = (10 * 20, 30, 10, 10, 10)  # tt-strata P1 R3: cb_moe_act, _aslice, _out, _tmp, _zero (streamer_common.hpp), tiny tiles
MOE_SHARED_COLS = 5  # (slice 2: cb_moe_act holds the shared columns' tiles too: exactly kMoeActPages, so its FIFO wraps every layer)
SEM_ROUTE, SEM_ROUTE_HUB = 12, 11  # (slice 3: the streamers' records-in count (SEM_GROUP is the heads' only); the hub's lists-in count)
MOE_GATE_ROLE, MOE_ROUTER_RING = 5, 20 * 2048  # (slice 3: the gate unit's core is j1 of ring role 5; ring 2: a router unit's 20 bf16 tiles)
SEM_RPART, CB_MOE_RPART = 13, 58  # (slice 3, the TP router: a column owner's partner rows in (streamers; groups == 1), their fp32 pages)
# (slice 3: the record's phase 2 (weights, gate) in on the streamers — id 14 is SEM_GATHER2's only with 4 hub slots — and its token CB)
SEM_ROUTE_W, CB_MOE_RECW = 14, 59
# R3: a MoE core's expert blocks in flight beyond the retiring one (streamer_common.hpp kMoeInFlight; the static stream keeps 2), and
# slice 3's bank priority (kMoeBankPriority: the bank's other cores hold their prefetch while its MoE core streams the routed experts)
MOE_INFLIGHT = int(os.environ.get("RESIDENT_MOE_INFLIGHT", "4"))
# (P1 MoE-balance probe, timing only: each record entry an expert's quarter, streamer_common.hpp kMoeSlice; r2_check timing --loads slice:n)
MOE_SLICE = os.environ.get("RESIDENT_MOE_SLICE", "0") == "1"
# tt-strata P1 R2 (hc=, streamer_common.hpp kHc): the hyper-connections, layout A. Per chip: the DJ entry [20 K tiles, 48 unit columns:
# the DJ round's rows layout, hc_dj_units], unit u on streamer hc_unit_streamer(u); the up entry [10 K tiles (rows in hc_up_k_order), 80
# columns 4 j + b], hidden tile j on streamer HC_UP0 + j; the ss streamers (branch b on hc_ss_streamer(b)), the zero streamer (the gather
# round's zeros),
# the R dump's streamer (triage)
HC_DJ_KT, HC_UP_KT, HC_UNITS, HC_SLICE = 20, 10, 48, 20
HC_UP0, HC_ZERO_CORE = 12, 0
HC_DUMP_CORE = int(os.environ.get("RESIDENT_HC_DUMP_CORE", "0"))  # (triage: the streamer whose R views hc['dump'] dumps)
FEED_H_CORE = 1  # (P1 R7.2 (1)(B): the streamer that writes the main model's residual into the draft model's token state)
HC_CB_DJ = 60  # (the up entry streams through the DJ entry's ring CB and geometry: its columns are one block each)
# its streamer CBs (L1): R fp32 views 4 x 4096, R bf16 views + constants 7 x 2048, out 6 x 64, scratch 2 x 4096, Ea / Eb 2 x 4096,
# squares 4096, S0 / S1 2 x 4096, L 2048, gamma 4 x 64, two tokens (and ss column sums 64)
HC_L1 = 4 * 4096 + 7 * 2048 + 7 * 64 + 2 * 4096 + 2 * 4096 + 4096 + 2 * 4096 + 2048 + 4 * 64 + 32
# the streamer kernels built for size with hc (the define RESIDENT_SIZE_OS: the MoE compute functions and the data-movement kernels; the
# HC compute functions always are): their text must fit the 70688 B kernel config buffer (tt/resident/kernel_size.py measures it).
# RESIDENT_SIZE_OS=1 also without hc (to time the size build alone)
# tt-strata P1 R2 D3 (hc["ple"], streamer_common.hpp kPle; tt/resident/fn_ple.py the arithmetic): the PLE of layer PLE_LAYER in one more
# hub round. Its round's vector: V's chip slices (tiles 20 c + j), the streamers' 16 B segments (tile PLE_SEG0 + i % 8, element 8 (i // 8)
# + q: q = 0 kk, 1 kr, 2 vv), rr_b (element b of tile PLE_RR0 + b). Streamer CBs: e (Ht tiny tiles), K / V columns 4, w 4, partials 3
# (the conv rows alias cb_hc_S; the constants stream through the ring, kPleC)
PLE_LAYER, PLE_SEG0, PLE_RR0, PLE_VIEWS, PLE_RING = 1, 80, 88, 8, 9
PLE_CB_C, PLE_CB_KV, PLE_CB_W, PLE_CB_P, PLE_CB_NC, PLE_CB_E, PLE_CB_OUT = 32, 33, 34, 35, 39, 37, 38  # (R7.1(a): Nc on 39, 36 is cb_shift)
PLE_RING_VERIFY = 16  # (R7.1(a): a verify step's conv ring, position mod 16: fn_hcb.PLE_RING)


def hc_rv(nr):
    """(R7.1(a)) the 32 x 32 views a branch's 20 tiny tiles of nr rows take (streamer_common.hpp kHcRV)"""
    return -(-HC_SLICE * nr // TILE)


def hc_l1(nr, ple=False):
    """(R7.1(a)) the HC CBs' L1 of a streamer for nr rows (nr = 1: HC_L1; the CB block of ResidentModel's build)"""
    if nr == 1:
        return HC_L1
    rv, tv = hc_rv(nr), hc_t_views(nr)
    r16 = hc_r16_pages(nr)
    s_ = max(max(tv, 4) * 4096, 4 * rv * 2048 if ple else 0)
    return 4 * rv * 4096 + r16 * 2048 + 7 * 64 * nr + 2 * 4096 + 2 * 4096 + rv * 4096 + s_ + 2048 + 4 * 64 * nr + 32


def hc_r16_pages(nr):
    """(R7.1(a)) cb_hc_r16's pages (streamer_common.hpp kHcR16Pages): nr = 1 the 7 of R2; nr > 1 the branches' views, E0, the y view(s),
    the selector page, U_u, e_u, Ind, the E_i views"""
    if nr == 1:
        return 7
    rv, tv = hc_rv(nr), hc_t_views(nr)
    return 4 * rv + 1 + rv + 1 + nr + 1 + 1 + tv


def hc_t_views(nr):
    """(R7.1(a)) the DJ round's T views for nr rows (streamer_common.hpp kHcTViews; fn_hcb.t_views)"""
    halves = -(-6 // (8 // nr))
    return -(-4 * halves // 2)


def _rows_tiny(v, nr):
    """(R7.1(a)) [n_tiles x 32] values -> nr-row tiny tiles with every row the same value row (face 0 rows, then face 1's)"""
    t = v.reshape(-1, 2, 16)
    return t[:, :, None, :].expand(-1, 2, nr, 16).reshape(-1)


def ple_view_rows(v, nr):
    """(R7.1(a)) a chip slice [640] as kHcRV nr-row 32 x 32 views, every row the value (tiny tiles 20.. zero) [hc_rv(nr), 1024]"""
    rv = hc_rv(nr)
    out = torch.zeros(rv * 1024)
    out[: HC_SLICE * TILE * nr] = _rows_tiny(v, nr)
    return out.reshape(rv, 1024)
PLE_L1 = 96 * 64 + 4 * 64 + 4 * 64 + 3 * 64 + 5 * 64
PLE_DEBUG = int(os.environ.get("RESIDENT_PLE_DEBUG", "0"))  # (triage: 1 = the PLE's R update and conv-row store not stored)
# (R7.1 triage, NR > 1 builds only: streamer_common.hpp kHcProbe) RESIDENT_HC_PROBE: 0 only since P1 R7 (b) (the kernel asserts it); mode
# 1, the up streamers' post-op stage j % 6 instead of x_in, is in tt-strata cfb50b40
HC_PROBE = int(os.environ.get("RESIDENT_HC_PROBE", "0"))
SIZE_OS_KERNELS = ("streamer_reader.cpp", "streamer_writer.cpp", "streamer_compute.cpp")
SIZE_OS_ENV = os.environ.get("RESIDENT_SIZE_OS")  # ("1": also without hc; "0": not even with hc)
# (P1, KCB budget: RESIDENT_SIZE_OS may also name the streamer kernels built for size, e.g. "writer" or "reader,writer" — the others O3;
# reader / writer: the whole data-movement kernel, compute: its MoE functions — to time each part's cost against its text)
_SIZE_OS_PART = {"reader": "streamer_reader.cpp", "writer": "streamer_writer.cpp", "compute": "streamer_compute.cpp"}
SIZE_OS_ONLY = (
    tuple(_SIZE_OS_PART[p.strip()] for p in SIZE_OS_ENV.split(",") if p.strip())
    if SIZE_OS_ENV not in (None, "", "0", "1") else None
)
MOE_BANK_PRIORITY = os.environ.get("RESIDENT_MOE_BANK_PRIORITY", "1") == "1"
# O-1d (RESIDENT_HUB_SLOTS 4, with HUB_BFP8 at row groups): the hub all-reduces a round's groups through four slots,
# all sent before the first is summed (mlp_hub.cpp kSlots); bf16 slots: four do not fit L1
HUB_SLOTS = int(os.environ.get("RESIDENT_HUB_SLOTS", "2"))
SEM_GATHER2 = 14  # (O-1d: the second gather word, streamers + hub — not attention cores, which use 14 for O-2)
# O-2b (default on): the leader's q pass prep staged over the previous pass's users (attn_common.hpp kLeadStaged)
ATTN_STAGED = os.environ.get("RESIDENT_ATTN_STAGED", "1") == "1"
# O-1f (experimental, default off): the hubs route over the chips' ring (FABRIC_1D_RING, mlp_hub.cpp kRing) — the
# mesh must be opened with that fabric config (tests/e0_bringup.py open_mesh reads the same variable)
FABRIC_RING = os.environ.get("RESIDENT_FABRIC_RING", "0") == "1"
# O-1g (default on, four hub slots): the hub hands the next sub-round's slots to compute before this one's multicast
HUB_EARLY = os.environ.get("RESIDENT_HUB_EARLY", "1") == "1"
# O-1h: the streamers' row-group rmsnorm (sums of squares, scaling) at this fidelity (LoFi / HiFi2 / HiFi3 / HiFi4);
# the matmuls keep HiFi4 (streamer_compute.cpp kNormFid)
NORM_FIDELITY = os.environ.get("RESIDENT_NORM_FIDELITY", "HiFi2")
# R3 slice 3: the router's matmul (20 bf16 tiles per router unit) at this fidelity (streamer_compute.cpp kRouterFid; HiFi4 = exact
# products). HiFi2 = exact bf16 weights (SrcA) times the activation cut to 7 bits (fn_moe.router_act; on device: the same top-10 ids
# and pcc as HiFi4, 1.8x faster, r3_probe2)
ROUTER_FIDELITY = os.environ.get("RESIDENT_ROUTER_FIDELITY", "HiFi2")
# R3 follow-up: the bf8 weight entries (projections, out_proj, lm_head; the MoE shared expert's blocks with kDown's) through the
# regular matmul at this fidelity instead of custom_mm's LoFi (streamer_common.hpp kProjHiFi; batch 1, one row group). "" = off.
# r3_probe2: bf8 rel vs exact 1.34% (custom_mm) -> 0.28% (HiFi2), ~23-29 ticks per tile against custom_mm's 12-14
PROJ_FIDELITY = os.environ.get("RESIDENT_PROJ_FIDELITY", "")
# (which bf8 entries take it: RESIDENT_PROJ_ENTRIES, a comma list of gdn, attn, out, gu, down, head; default every bf8 entry. tt-strata
# P1: attn alone — the QSA projection, whose k / v / raw index key go into the caches the demo also reads: r4-demo-rows put the rows
# 1.3-2.3% from the demo's; custom_mm's 5-bit SrcA is most of it (CPU: bf8 weights at LoFi 2.0-2.2%, at 7 / 8 activation bits 0.7-1.0%)
PROJ_ENTRIES = os.environ.get("RESIDENT_PROJ_ENTRIES", "")
PROJ_ENTRY_NAMES = ("gdn", "attn", "out", "gu", "down", "head")
KV_ROW = (HD // TILE) * KV_TILE_BYTES[K_DT]  # one position tile of a K cache page (bf8; bfp4 with K_BFP4)
# Strata S0 step 1 (RESIDENT_KV_V_BFP4, default off): the V caches / pool in bfp4 tiles, K stays bf8 (V tolerates 4-bit
# mantissas: corpus NLL +0.13% at 8K, within noise at 32K; the pool holds ~34% more tokens per byte)
V_BFP4 = os.environ.get("RESIDENT_KV_V_BFP4", "0") == "1"
SPEC_SAMPLE = os.environ.get("RESIDENT_SPEC_SAMPLE", "0") == "1"
# S0-9 stage 2 (RESIDENT_KV_V_BFP2, default off; with V_ROT): the V pool in Bfp2_b tiles (raw uint32 pages through the
# host codec, common.py bfp2_*; CBs declared Bfp2_b), ~3.3M tokens; the decode writer rounds the new row to nearest
V_BFP2 = os.environ.get("RESIDENT_KV_V_BFP2", "0") == "1"
V_DT = ttnn.bfloat16 if QSA_INPLACE else (BFP2 if V_BFP2 else (ttnn.bfloat4_b if V_BFP4 else ttnn.bfloat8_b))
assert not (QSA_INPLACE and (K_BFP4 or V_BFP4 or V_BFP2)), "R4.1b: the demo's bf16 rows"
V_ROW = (HD // TILE) * KV_TILE_BYTES[V_DT]  # one position tile of a V cache page


def bf16(t):
    return t.bfloat16().float()


def hadamard(n):
    """the normalized Sylvester Hadamard matrix of order n (symmetric, orthogonal): H_n = H_2 x .. x H_2 / sqrt(n); for
    n = 256 it is H_8 x H_32 (tile index x column in tile), which the decode kernels apply as one 32 x 32 tile matmul
    per tile and three butterfly stages across the 8 tiles"""
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / h.shape[0] ** 0.5


HAD = hadamard(HD)  # (S0-8: K's rotation; q gets the same so q . k is unchanged)
# S0-9 stage 1 (RESIDENT_V_ROT, default off; with K_BFP4 — it shares S0-8's HAD tile and scratch): V Hadamard-rotated —
# HAD folded into the V projection rows (weights.py v_proj), each head's attention output rotated back before the gate
# (HAD is its own inverse): the leader's normalize_gate (attn_common.hpp kVRot) and the prefill after SDPA
V_ROT = os.environ.get("RESIDENT_V_ROT", "0") == "1"
assert not V_ROT or K_BFP4, "S0-9 V_ROT rides on S0-8 (RESIDENT_KV_K_BFP4=1): HAD tile and scratch"
assert not V_BFP2 or V_ROT, "S0-9 V in bfp2 needs the rotation (RESIDENT_V_ROT=1)"


# Live decode models, for the persistent-L1 layout check of traces captured beside them (see l1_layout)
_LIVE_MODELS = weakref.WeakSet()


def l1_layout():
    """the persistent L1 buffers of every live ResidentModel, as a sorted tuple of addresses. A trace replays the CB
    and intermediate addresses its programs got at capture, which were placed around the L1 buffers live then and
    are not checked again: a decode model built after a trace (e.g. PPPrefill's) with another L1 layout can be
    overwritten by the trace's replays (seen 2026-10-30: a B = 8 rows model built after the PP traces were captured
    beside a B = 1 model decoded garbage, and vice versa). Compare it with the layout at capture."""
    return tuple(sorted(a for m in list(_LIVE_MODELS) for a in m.l1_addrs))


def l1_low_water(mesh):
    """the lowest allocated L1 address on the device in the allocator's view (every L1 buffer, the decode models',
    drafters', samplers', ...; an offset from the allocator's base), or None when nothing is allocated"""
    lows = [
        int(b["address"]) for b in ttnn.get_memory_view(mesh, ttnn.BufferType.L1).block_table if b["allocated"] == "yes"
    ]
    return min(lows) if lows else None


def _l1_name(depth: int = 2, key=None) -> str:
    """the name an L1 buffer is assigned to at its l1() call (the caller's line, or the two lines above it), else its key or line"""
    import linecache
    import re
    import sys
    f = sys._getframe(depth)
    for k in range(3):
        m = re.search(r"([A-Za-z_][\w.]*)\s*=\s*(?:\(|slot\(|alias_into_logits\(|l1\()", linecache.getline(f.f_code.co_filename, f.f_lineno - k))
        if m:
            return m.group(1)
    return key or f"model.py:{f.f_lineno}"


def cb_bytes_on(cbs, cores):
    """the CB bytes (no backing tensor, 64 B rounded) the descriptors take on the busiest of `cores` ((x, y) pairs)"""
    want = set(cores)
    per_core = dict.fromkeys(want, 0)
    for cb in cbs:
        if cb.has_buffer():
            continue
        size = -(-cb.total_size // 64) * 64
        for r in cb.core_ranges.ranges():
            for x in range(r.start.x, r.end.x + 1):
                for y in range(r.start.y, r.end.y + 1):
                    if (x, y) in want:
                        per_core[(x, y)] += size
    return max(per_core.values(), default=0)


def cb_layout(cbs, align=64):
    """tt-metal's placement of the CBs without a backing tensor (program.cpp, ProgramImpl::allocate_circular_buffers),
    replayed: one allocator per distinct core range; a CB's address is the highest end among the allocators of exactly
    its own ranges, and an allocator of another range intersecting them is marked only when that address is not below
    its end. CBs on overlapping but unequal ranges (a split CB index, chunk_grid vs work_grid) can so land on top of
    each other — e.g. a CB on two disjoint subsets of a grid, the bigger one first, then one on the whole grid.
    Returns {core: [(lo, hi, indices)]} (bytes above the allocator's base; align: the DRAM alignment, 64 B here)."""
    per_core = {}
    for cb, rs, a in cb_places(cbs, align):
        idx = tuple(f.buffer_index for f in cb.format_descriptors)
        for r in rs:
            for x in range(r[0], r[2] + 1):
                for y in range(r[1], r[3] + 1):
                    per_core.setdefault((x, y), []).append((a, a + cb.total_size, idx))
    return per_core


def cb_places(cbs, align=64):
    """cb_layout's placement: [(descriptor, its ranges as (x0, y0, x1, y1), address)] for the CBs without a tensor"""

    def key(r):
        return (r.start.x, r.start.y, r.end.x, r.end.y)

    def meets(a, b):
        return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])

    ends = {}
    for cb in cbs:  # (allocators are made as CBs are added, every one before the placement)
        for r in cb.core_ranges.ranges():
            ends.setdefault(key(r), 0)
    out = []
    for cb in cbs:
        if cb.has_buffer():
            continue
        rs = [key(r) for r in cb.core_ranges.ranges()]
        a = max(ends[r] for r in rs)
        a = -(-a // align) * align
        for r in rs:
            for k in ends:
                if meets(k, r):
                    if k != r and a < ends[k]:
                        continue
                    assert a >= ends[k], f"CB placement: tt-metal throws (address {a} below range {k}'s end)"
                    ends[k] = a + cb.total_size
        out.append((cb, rs, a))
    return out


def dbg_define(name):
    """a kernel define set from the environment variable of the same name (debug switches)"""
    return [(name, "1")] if os.environ.get(name) == "1" else []


def qsa_cs_min_define():
    """the chip-split threshold's define (qsa_xchg.hpp kCsMinBlocks), only when it is not the default 8,192 (P1 R7 (b))"""
    return [("QSA_CS_MIN_BLOCKS", str(QSA_CS_MIN_BLOCKS))] if QSA_CS_MIN_BLOCKS != QSA_CS_MIN_DEFAULT else []


def meets_grid(r, grid):
    """whether core range r intersects any range of the CoreRangeSet grid"""
    return any(
        not (r.end.x < g.start.x or g.end.x < r.start.x or r.end.y < g.start.y or g.end.y < r.start.y)
        for g in grid.ranges()
    )


def cb_extent(cbs):
    """the static CB region the CB descriptors take on their busiest core: bytes above the L1 allocator's base, as
    tt-metal places them (cb_layout). Raises when two of a core's CBs overlap: tt-metal does not check that, and the
    kernels then silently overwrite each other's data."""
    top = 0
    layout = cb_layout(cbs)
    if os.environ.get("RESIDENT_CB_DUMP"):  # (debug: every core's CBs as placed, JSON)
        import json

        with open(os.environ["RESIDENT_CB_DUMP"], "w") as f:
            json.dump({f"{x},{y}": sorted(v) for (x, y), v in layout.items()}, f)
    for core, spans in layout.items():
        spans = sorted(spans)
        for (lo0, hi0, i0), (lo1, hi1, i1) in zip(spans, spans[1:]):
            if lo1 < hi0:
                raise RuntimeError(
                    f"CB layout: on core {core} CB {i0} [{lo0}, {hi0}) overlaps CB {i1} [{lo1}, {hi1}) (tt-metal "
                    "places a CB by the allocators of exactly its own core ranges; reorder or unify the descriptors)"
                )
        top = max(top, spans[-1][1])
    return top


class TraceL1Guard:
    """what a trace's replays rely on: the L1 its programs' CBs and intermediates got at capture still holds no buffer.
    check() raises otherwise: a buffer allocated there since is overwritten by every replay (a silent garbage decode).
    With cb_top (bytes above the allocator's base: the traced programs' static CB region, cb_extent) that region is
    the bound; without it (programs we don't describe, e.g. ttnn ops) the lowest buffer live at capture is, which is
    conservative. The allocator's view covers every L1 buffer but costs a memory-view walk, so a decode trace checks
    the decode models' registry every replay and the allocator every `every` replays."""

    def __init__(self, mesh, what, every=64, cb_top=None):
        self.mesh, self.what, self.every, self.n, self.cb_top = mesh, what, every, 0, cb_top
        if cb_top is not None:
            self.low = cb_top
            self.reg = ttnn.get_allocator_base_address(mesh, ttnn.BufferType.L1) + cb_top
        else:
            self.low = l1_low_water(mesh)
            self.reg = min(l1_layout(), default=None)

    def check(self, full=False):
        reg = min(l1_layout(), default=None)
        bad = reg is not None and (self.reg is None or reg < self.reg)
        self.n += 1
        if full or self.n % self.every == 0:
            low = l1_low_water(self.mesh)
            bad |= low is not None and (self.low is None or low < self.low)
        if bad:
            where = (
                "in its programs' CB region" if self.cb_top is not None else "below the L1 buffers live at its capture"
            )
            raise RuntimeError(
                f"{self.what} trace: an L1 buffer now lies {where}, so its replays overwrite it; capture the trace "
                "again after allocating it (model.TraceL1Guard)"
            )


def rmsnorm(x, w=None, n=None):
    """n: the width the mean divides by (tt-strata: HIDDEN_REAL for the zero-padded hidden of Flash-Next); default the last dim."""
    y = x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) / (x.shape[-1] if n is None else n) + EPS)
    return y if w is None else y * w


def is_attn(l, interval):
    return interval > 0 and (l + 1) % interval == 0


class Dims:
    def __init__(self, n, banks, vocab=0):
        self.n, self.banks = n, banks
        step = TILE * banks
        pad = lambda c: (c + step - 1) // step * step
        # GDN projection row: q | k | v (conv) | z | a | b
        self.nk, self.nv = NK // n, NV // n
        self.gq, self.gv = self.nk * DK, self.nv * DV
        self.conv_ch = 2 * self.gq + self.gv
        self.z0 = self.conv_ch
        self.a0 = self.z0 + self.gv
        self.b0 = self.a0 + self.nv
        self.g_cols = pad(self.b0 + self.nv)
        self.conv_tiles = self.conv_ch // TILE
        # attention projection row: q heads | gates | k | v
        self.h = NQ // n
        assert n % NKV == 0, "one KV head per chip (a KV head on n / NKV chips)"
        self.Dt = HD // TILE
        self.aq = self.h * HD
        self.gate0, self.k0 = self.aq, 2 * self.aq
        self.v0 = self.k0 + HD
        # (R4.1b-2, QSA in place: + the 4 index query heads and the raw index key)
        self.iq0 = self.v0 + HD
        self.ik0 = self.iq0 + QIH * QID
        self.a_cols = pad(self.v0 + HD + ((QIH + 1) * QID if QSA_INPLACE else 0))
        assert self.aq == self.gv, "the out-projections of both mixers take the same K"
        self.Ot = self.gv // TILE
        self.ic = INTER // n
        self.It = self.ic // TILE
        self.Ht = HIDDEN // TILE
        self.vocab = pad(vocab // n) if vocab else 0  # lm_head columns per chip (padded)
        self.vocab_chip = vocab // n  # of which real vocab entries


def moe_act_offset(dst, src, ring=8):
    """tt-strata P1 R3 (fn_moe.act_offset): where ring role src's activation tiles start in role dst's rotated K order (chunks dst,
    dst - 1, .., dst - 7, of 3 tiles for even roles and 2 for odd: moe_ring_common.h shard_tiles(20, r, 8))."""
    cols = [3 if r % 2 == 0 else 2 for r in range(ring)]
    off = 0
    for j in range(ring):
        c = (dst - j) % ring
        if c == src:
            return off
        off += cols[c]
    raise ValueError(src)


def rope_angles(pos):
    """[len(pos), ROT / 2] the rotary angles of positions `pos` (a list or tensor). Flash-Next (tt-strata P1 R4): the demo's per-position
    fp32 path (mrope.rope_row: fp32 inverse frequencies, the fp32 product position x frequency; tt/resident/r6_handoff.rope_rows), so the
    resident's Q / new K rows and the K rows the demo prefill wrote use one table. The 27B: fp64 angles, as before."""
    if MODEL == "flashnext":
        inv = 1.0 / (float(ROPE_THETA) ** (torch.arange(0, ROT, 2, dtype=torch.float32) / ROT))
        return torch.outer(torch.as_tensor(pos, dtype=torch.float32).reshape(-1), inv)
    inv = 1.0 / ROPE_THETA ** (torch.arange(0, ROT, 2, dtype=torch.float64) / ROT)
    return torch.as_tensor(pos, dtype=torch.float64).reshape(-1)[:, None] * inv


def rope_tables(pos):
    ang = rope_angles([pos])[0]
    return torch.cos(ang).float(), torch.sin(ang).float()


def rope(t, cos, sin):
    h = ROT // 2
    t = t.clone()
    a, b = t[..., :h].clone(), t[..., h:ROT].clone()
    t[..., :h] = a * cos - b * sin
    t[..., h:ROT] = b * cos + a * sin
    return t


def qsa_comp_row(ring, wik, start):
    """R4.1b-2: the compressed index key the demo decode writes for the open block every step (ttnn/qsa.py
    _write_compressed_index_generic): 0.25 x the ring's column sums (bf16), x rsqrt(mean x^2 + eps) (1 + w_ik) (bf16), partial rope at the
    block start (bf16); final once the block's 4 keys are in"""
    pooled = bf16(0.25 * ring.float().sum(0))
    normed = bf16(pooled * torch.rsqrt(pooled.square().mean() + EPS) * wik)
    cos, sin = rope_tables(start)
    return bf16(rope(normed, cos, sin))


def qsa_block_scores(iq, wiq, comp, pos):
    """R4.2a: (q' [4, 128], the block scores [len(comp)]) as the kernels compute them: q' = rope at pos of rms(iq) (1 + w_iq) per index
    head (bf16), per head ReLU(q' . comp_b) (bf16, as the demo's per-chip scores), the head sum x the bf16 scale QSCALE (bf16)"""
    cos, sin = rope_tables(pos)
    qi = bf16(rope(bf16(rmsnorm(iq.float(), wiq)), cos, sin))
    s_h = bf16(torch.relu(qi @ comp.float().T))
    return qi, bf16(s_h.sum(0) * QSCALE)


def quantize_rows(t, dtype=ttnn.bfloat8_b):
    """bf8 of each row on its own (bf8 shares exponents within 16 elements of a row); BFP2: the Bfp2_b grid"""
    if dtype == BFP2:
        return bfp2_round(t)
    if dtype == ttnn.bfloat16:  # (R4.1b: the QSA rows)
        return bf16(t)
    rows = t.reshape(-1, t.shape[-1])
    padded = torch.zeros((rows.shape[0] + TILE - 1) // TILE * TILE, rows.shape[1])
    padded[: rows.shape[0]] = rows
    return quantize(padded, dtype)[: rows.shape[0]].reshape(t.shape)


class State:
    """Decode state (torch): GDN recurrent states / conv histories per GDN copy, KV caches per attention
    copy (positions < pos, bf8), shared by the device model (as its initial DRAM contents) and the
    reference (updated in place by torch_step).
    kv=False: no host KV images (K, V None): the device model allocates its KV caches on device, zero-filled
    (what a served model does: at max_pos 256K the fp32 images would be ~34 GB of host memory)."""

    def __init__(self, d, gdn_copies, attn_copies, pos, max_pos, seed=1, zero=False, kv=True):
        g = torch.Generator().manual_seed(seed)
        rn = (lambda *s: torch.zeros(*s)) if zero else (lambda *s: torch.randn(*s, generator=g))
        self.pos, self.max_pos = pos, max_pos
        # [copy][chip] fp32 [nv, DK, DV]
        self.gdn = [[0.05 * rn(d.nv, DK, DV) for _ in range(d.n)] for _ in range(gdn_copies)]
        # [copy][chip] [3, conv_ch] inputs at pos - 3, pos - 2, pos - 1 (bf16)
        self.hist = [[bf16(rn(CONV_K - 1, d.conv_ch)) for _ in range(d.n)] for _ in range(gdn_copies)]
        # [copy][chip] bf8 [max_pos, HD], rows >= pos zero
        self.K, self.V = ([], []) if kv else (None, None)
        for _ in range(attn_copies if kv else 0):
            ks, vs = [], []
            for _ in range(d.n):
                k, v = quantize_rows(rn(max_pos, HD), K_DT), quantize_rows(rn(max_pos, HD), V_DT)
                k[pos:], v[pos:] = 0, 0
                ks.append(k)
                vs.append(v)
            self.K.append(ks)
            self.V.append(vs)
        # (R4.1b-2, QSA in place: per copy and chip the raw-key ring [32, 128] (rows 4 .. zero) and the compressed index cache
        # [max_pos / 4 + 32, 128], bf16, zero — the demo's layouts)
        # (kv=False: none — the device's start zeroed, R4.3's long-context timing)
        self.ring = [[torch.zeros(TILE, QID) for _ in range(d.n)] for _ in range(attn_copies)] if QSA_INPLACE and kv else None
        self.comp = (
            [[torch.zeros(max_pos // QRATIO + TILE, QID) for _ in range(d.n)] for _ in range(attn_copies)]
            if QSA_INPLACE and kv
            else None
        )
        self.qsa_last = {}  # (R4.2a: torch_step's q' and block scores per (copy, chip) of the last step)


def _real(t, rows=None, cols=None):
    """tt-strata: zero the padded rows / columns (common.py: Flash-Next's hidden and MLP width are padded)."""
    t = t.clone()
    if rows is not None and rows < t.shape[0]:
        t[rows:] = 0
    if cols is not None and cols < t.shape[1]:
        t[:, cols:] = 0
    return t


def random_weights(d, gdn_copies, attn_copies, mlp_copies, seed=0):
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g)
    ic_real = INTER_REAL // d.n
    w = dict(gdn=[], attn=[], mlp=[], out=[])
    for _ in range(gdn_copies):
        chips = []
        for _ in range(d.n):
            Wq = torch.zeros(HIDDEN, d.g_cols)
            Wq[:, : d.b0 + d.nv] = rn(HIDDEN, d.b0 + d.nv) / math.sqrt(HIDDEN)
            chips.append(
                dict(
                    Wq=quantize(_real(Wq, rows=HIDDEN_REAL), PROJ_DT),
                    taps=bf16(0.5 * rn(d.conv_ch, CONV_K)),
                    dt=0.5 * rn(d.nv),
                    neg_a=-torch.exp(torch.rand(d.nv, generator=g) * 2 - 1),
                )
            )
        w["gdn"].append(dict(chips=chips, norm_w=bf16(1 + 0.1 * rn(DV))))
    for _ in range(attn_copies):
        chips = []
        for _ in range(d.n):
            Wq = torch.zeros(HIDDEN, d.a_cols)
            Wq[:, : d.v0 + HD] = rn(HIDDEN, d.v0 + HD) / math.sqrt(HIDDEN)
            chips.append(dict(Wq=quantize(_real(Wq, rows=HIDDEN_REAL), PROJ_DT)))
        w["attn"].append(dict(chips=chips, wq=bf16(1 + 0.1 * rn(HD)), wk=bf16(1 + 0.1 * rn(HD))))
    for _ in range(mlp_copies):
        w["out"].append([quantize(_real(rn(d.gv, HIDDEN) * (0.5 / math.sqrt(d.gv)), cols=HIDDEN_REAL), OUT_DT) for _ in range(d.n)])
        w["mlp"].append(
            [
                dict(
                    G=quantize(_real(rn(HIDDEN, d.ic) / math.sqrt(HIDDEN), HIDDEN_REAL, ic_real), GU_DT),
                    U=quantize(_real(rn(HIDDEN, d.ic) / math.sqrt(HIDDEN), HIDDEN_REAL, ic_real), GU_DT),
                    D=quantize(_real(rn(d.ic, HIDDEN) * (0.5 / math.sqrt(ic_real)), ic_real, HIDDEN_REAL), DOWN_DT),
                )
                for _ in range(d.n)
            ]
        )
    if d.vocab:
        w["head"] = [quantize(_real(rn(HIDDEN, d.vocab) / math.sqrt(HIDDEN), rows=HIDDEN_REAL), HEAD_DT) for _ in range(d.n)]
    return w


def torch_step(x0, d, w, st, layers, interval, lm_head=False, attn_out=None, xs=None, mlp_fn=None, mm=None, hc=None):
    """One decode step at st.pos (fp32 reference, bf16 at the device's rounding points); updates st in place
    (states, histories, KV rows at pos) and returns x (and the per-chip logits with lm_head). xs (a list) gets
    x after every layer. mlp_fn (tt-strata P1 R3): mlp_fn(l, h, x) -> x replaces the mlp half of layer l (the routed MoE).
    mm (tt-strata P1 R3): mm(activation, weight) for the products the streamers run through custom_mm (projections, out-projection,
    mlp, lm_head), e.g. its LoFi (tt/resident/fn_moe.py lofi_mv); default the exact product.
    hc (tt-strata P1 R2, tt/resident/fn_hc.py HcRef): the hyper-connections. The residual is hc's R (4 branches, fp32); each half-layer's
    input is hc.read(l, "attn" | "mlp") instead of rmsnorm(x), its output y (no chip-0 residual fold) goes back by hc.write(a, y); the
    LM head takes hc.final(). Returns hc.residual() ([4 x 2560]) instead of x; xs gets it after every layer."""
    mm = mm or (lambda a, b: a @ b)
    pos = st.pos
    cos, sin = rope_tables(pos)
    x = x0.clone()
    if hc is not None:
        hc.start(x0)
    fold = hc is None  # (the chip-0 residual in the partials: not with hyper-connections)
    g_i = a_i = 0
    for l in range(layers):
        if hc is None:
            h = bf16(rmsnorm(x, n=HIDDEN_REAL))
        else:
            h, a_hc = hc.read(l, "attn", HIDDEN)
        parts = []
        if is_attn(l, interval):
            c = a_i % len(w["attn"])
            wa = w["attn"][c]
            for chip, cw in enumerate(wa["chips"]):
                y = bf16(mm(h, cw["Wq"]))
                q = y[: d.aq].view(d.h, HD)
                gate = y[d.gate0 : d.k0].view(d.h, HD)
                k, v = y[d.k0 : d.v0], y[d.v0 : d.v0 + HD]
                qn = rope(rmsnorm(q, wa["wq"] / math.sqrt(HD)), cos, sin)  # (R4: QSA's zero-centred q / k norms, (1 + w) folded)
                kn = bf16(rope(rmsnorm(k, wa["wk"]), cos, sin))
                if K_BFP4:  # (S0-8: both rotated after RoPE, as the kernels do: bf16 in, bf16 out)
                    qn, kn = bf16(bf16(qn) @ HAD), bf16(kn @ HAD)
                rows_sel = None
                if QSA_INPLACE:  # (R4.1b-2: the indexer's ring row and the open block's compressed row, as the demo writes them)
                    st.ring[c][chip][pos % QRATIO] = y[d.ik0 : d.ik0 + QID]
                    st.comp[c][chip][pos // QRATIO] = qsa_comp_row(st.ring[c][chip], wa.get("wik", torch.ones(QID)), pos - pos % QRATIO)
                    # (R4.2a: q' of the 4 index heads and the complete blocks' scores, as the kernels compute them — per head bf16,
                    # the head sum x the bf16 scale; the same on every chip)
                    complete = (pos + 1) // QRATIO
                    qi, sc = qsa_block_scores(y[d.iq0 : d.ik0].view(QIH, QID), wa.get("wiq", torch.ones(QID)), st.comp[c][chip][:complete], pos)
                    st.qsa_last[(c, chip)] = dict(q_idx=qi, scores=sc, complete=complete)
                    if complete > QTOPK:  # (R4.2c: the top-512 blocks, lowest index on ties, and the open rows 4 complete .. pos)
                        chosen = torch.sort(-sc.float(), stable=True).indices[:QTOPK]
                        rows_sel = torch.cat([(QRATIO * chosen[:, None] + torch.arange(QRATIO)).reshape(-1),
                                              torch.arange(QRATIO * complete, pos + 1)]).sort().values
                        st.qsa_last[(c, chip)]["chosen"] = chosen.sort().values
                K = torch.cat([st.K[c][chip][:pos], kn[None]])
                V = torch.cat([st.V[c][chip][:pos], v[None]])
                if rows_sel is not None:
                    K, V = K[rows_sel], V[rows_sel]
                p = torch.softmax(qn @ K.T, dim=-1)
                if V_ROT:  # (S0-9: V rotated; the leader rotates the normalized output back before the gate)
                    o = bf16(bf16(bf16(p @ V) @ HAD) * torch.sigmoid(gate)).flatten()
                else:
                    o = bf16((p @ V) * torch.sigmoid(gate)).flatten()
                if attn_out is not None:
                    attn_out.append((l, chip, o))
                st.K[c][chip][pos] = quantize_rows(kn[None], K_DT)[0]
                st.V[c][chip][pos] = quantize_rows(v[None], V_DT)[0]
                parts.append(mm(o, w["out"][l % len(w["out"])][chip]) + (x if chip == 0 and fold else 0))
            a_i += 1
        else:
            c = g_i % len(w["gdn"])
            wg = w["gdn"][c]
            scale = DK**-0.5
            for chip, cw in enumerate(wg["chips"]):
                y = bf16(mm(h, cw["Wq"]))
                qkv = y[: d.conv_ch]
                window = torch.cat([st.hist[c][chip], qkv[None]], 0)  # oldest first
                st.hist[c][chip] = window[1:]
                conv = bf16(torch.nn.functional.silu((window * cw["taps"].T).sum(0)))
                q, k, v = conv[: d.gq], conv[d.gq : 2 * d.gq], conv[2 * d.gq : d.conv_ch]
                z, a, b = y[d.z0 : d.a0], y[d.a0 : d.b0], y[d.b0 : d.b0 + d.nv]
                outs = []
                for hh in range(d.nv):
                    kh = hh // (d.nv // d.nk)
                    qn = q[kh * DK : (kh + 1) * DK]
                    qn = qn * torch.rsqrt(qn.pow(2).sum() + 1e-6) * scale
                    kn = k[kh * DK : (kh + 1) * DK]
                    kn = kn * torch.rsqrt(kn.pow(2).sum() + 1e-6)
                    decay = torch.exp(cw["neg_a"][hh] * torch.nn.functional.softplus(a[hh] + cw["dt"][hh]))
                    beta = torch.sigmoid(b[hh])
                    S = st.gdn[c][chip][hh]
                    delta = beta * (v[hh * DV : (hh + 1) * DV] - (decay * kn) @ S)
                    S = decay * S + torch.outer(kn, delta)
                    st.gdn[c][chip][hh] = S
                    on = rmsnorm(qn @ S, wg["norm_w"])
                    zg = z[hh * DV : (hh + 1) * DV]
                    outs.append(bf16(on * (torch.sigmoid(zg) if GDN_OUT_SIGMOID else torch.nn.functional.silu(zg))))
                o = torch.cat(outs)
                if attn_out is not None:
                    attn_out.append((l, chip, o))
                parts.append(mm(o, w["out"][l % len(w["out"])][chip]) + (x if chip == 0 and fold else 0))
            g_i += 1
        x = sum(parts)
        if hc is None:
            h = bf16(rmsnorm(x, n=HIDDEN_REAL))
        else:
            hc.write(a_hc, x)
            h, a_hc = hc.read(l, "mlp", HIDDEN)
        if mlp_fn is not None:
            if hc is None:
                x = mlp_fn(l, h, x)
            else:
                x = mlp_fn(l, h, torch.zeros_like(x))  # (its y alone: the write adds it to every branch)
                hc.write(a_hc, x)
            if xs is not None:
                xs.append(x if hc is None else hc.residual())
            continue
        m = w["mlp"][l % len(w["mlp"])]
        x = sum(
            mm(bf16(torch.nn.functional.silu(mm(h, cm["G"])) * mm(h, cm["U"])), cm["D"]) + (x if chip == 0 and fold else 0)
            for chip, cm in enumerate(m)
        )
        if hc is not None:
            hc.write(a_hc, x)
        if xs is not None:
            xs.append(x if hc is None else hc.residual())
    st.pos += 1
    out = x if hc is None else hc.residual()
    if lm_head:
        h = bf16(rmsnorm(x, n=HIDDEN_REAL)) if hc is None else hc.final(HIDDEN)
        return out, [mm(h, wh) for wh in w["head"]]
    return out


# ---- tt-strata P1 R2: the hyper-connections' device tensors (ResidentModel hc=; tt/resident/fn_hc.py gr_device) ----------------------
def hc_dj_units():
    """[(slot, b, fl, k)] of the 48 DJ units in unit order (fn_hc.dj_units): unit (b, fl, k) computes the 1 x 32 chunk k of face 2 (b % 2)
    + fl of the DJ round's 32 x 32 tile b // 2 (rows 2 k, 2 k + 1 = P_b,t for t = 2 k, 2 k + 1; row 11 empty), its slot tile 32 (b // 2)
    + 8 (2 (b % 2) + fl) + k"""
    return sorted((32 * (b // 2) + 8 * (2 * (b % 2) + fl) + k, b, fl, k) for b in range(4) for fl in range(2) for k in range(6))


def hc_unit_slot(b, fl, k, nr=1):
    """(R7.1(a), fn_hcb.unit_place) DJ unit (b, fl, k)'s tiny tile in the DJ round's vector for nr rows (nr = 1: hc_dj_units' slot)"""
    pf = 8 // nr
    halves = -(-6 // pf)
    blk = b * halves + k // pf
    v, h = divmod(blk, 2)
    return v * (TILE // nr) + (2 * h + fl) * pf + k % pf


def hc_unit_columns(fl, k):
    """the unit's 32 dj columns (-1: zero; fn_hc.unit_columns): element m < 16 row 2 k, column 16 fl + m; m >= 16 row 2 k + 1"""
    out = []
    for m in range(TILE):
        t = 2 * k + (m >= 16)
        out.append(TILE * t + 16 * fl + m % 16 if t <= 10 else -1)
    return out


def hc_up_k_order():
    """the rank index of each K row of the device's up weights (fn_hc.up_k_order): G's in0 are the L tile's 1 x 32 chunks 0..4, 8..12"""
    return [TILE * (2 * (q % 8) + (m >= 16)) + 16 * (q // 8) + m % 16 for q in (0, 1, 2, 3, 4, 8, 9, 10, 11, 12) for m in range(TILE)]


def hc_unit_streamer(u):
    """(P1 R7 speed) the streamer of DJ unit u, branch-major: branch b's 12 units (hc_dj_units order) on streamers 8 b .. 8 b + 7, two on
    the first four, one on the others — a streamer's units and its ss (hc_ss_streamer) are one branch's, so the write before its DJ pages
    is that branch's only (streamer_compute.cpp hc_read); the numbers are the same wherever a unit runs. (32 streamers)"""
    b = hc_dj_units()[u][1]
    k = [v for v in range(HC_UNITS) if hc_dj_units()[v][1] == b].index(u)
    return 8 * b + (k % 4 if k < 8 else k - 4)


def hc_ss_streamer(b):
    """the ss streamer of branch b (its sum of squares in the DJ round): 8 b + 7, one of the branch's one-unit streamers"""
    return 8 * b + 7


def hc_core_cols(S=32, banks=8):
    """Per bank and core j: the DJ entry's columns (unit u, hc_dj_units, on streamer hc_unit_streamer(u)) and the up entry's (4 j' + b on up
    streamer HC_UP0 + j', the hidden tile j' of its chip)."""
    assert S == 32
    core = lambda bk, j: bk * PER_BANK + j  # noqa: E731
    dj = [[[u for u in range(HC_UNITS) if hc_unit_streamer(u) == core(bk, j)] for j in range(PER_BANK)] for bk in range(banks)]
    up = [[([4 * (core(bk, j) - HC_UP0) + b for b in range(4)] if core(bk, j) >= HC_UP0 else []) for j in range(PER_BANK)]
          for bk in range(banks)]
    return dj, up


def _hc_slice(c):
    return slice(HC_SLICE * TILE * c, HC_SLICE * TILE * (c + 1))


def hc_dj_mat(gw, c):
    """Chip c's DJ matrix [640, 48 x 32]: column tile u holds unit u's dj columns of branch b (chip c's rows; hc_dj_units)."""
    dj = torch.cat([gw["dj"], torch.zeros(*gw["dj"].shape[:2], 1)], dim=2)  # (column 352: zeros, the empty row 11)
    cols = [col for _, b, fl, k in hc_dj_units() for col in hc_unit_columns(fl, k)]
    branch = torch.tensor([b for _, b, _, _ in hc_dj_units() for _ in range(TILE)])
    idx = torch.tensor(cols)
    idx = torch.where(idx < 0, torch.full_like(idx, dj.shape[2] - 1), idx)
    rows = dj[:, _hc_slice(c), :]  # [4, 640, 353]
    return rows[branch, :, idx].T.contiguous()  # [640, 48 x 32]


def hc_fuse_tiles(i):
    """(R7.2 (1), streamer_common.hpp kHcFuse) streamer i's fusion units: the hidden tiles i, i + 32, i + 64 (< 80), the same each round"""
    return [j for j in (i, i + 32, i + 64) if j < HIDDEN_REAL // TILE]


def hc_fuse_cols(S=32, banks=8):
    """(R7.2 (1)) per bank and core j: its fusion columns in consumption order, round b's units (column 80 b + j') before round b + 1's"""
    core = lambda bk, j: bk * PER_BANK + j  # noqa: E731
    nt = HIDDEN_REAL // TILE
    return [[[nt * b + t for b in range(4) for t in hc_fuse_tiles(core(bk, j))] for j in range(PER_BANK)] for bk in range(banks)]


def hc_fuse_mat(fw, c):
    """(R7.2 (1)) chip c's fusion matrix [640, 4 x 2560]: column 2560 b + n = row n of fc_hidden times (1 + nh_b) on chip c's input
    columns (fn_mtp.fusion: norm_4H's weight folded into fc_hidden per branch; the rsqrt scale is the device's, after the K sum)"""
    sl = _hc_slice(c)
    fh, nh = fw["fh"].float(), fw["nh"].float().reshape(4, HIDDEN_REAL)
    return torch.cat([(1.0 + nh[b, sl])[:, None] * fh[:, sl].T for b in range(4)], dim=1)


def ple_k_split():
    """(R2 D3) per streamer i (32): (branch, [hidden tiles j of the chip slice]) of its K columns, 8 streamers per branch (fn_ple.k_split)"""
    sizes = [3, 3, 3, 3, 2, 2, 2, 2]
    out = []
    for b in range(4):
        j = 0
        for n_ in sizes:
            out.append((b, list(range(j, j + n_))))
            j += n_
    return out


def ple_core_cols(S=32, banks=8):
    """Per bank and core j: the PLE entry's columns (chip column tiles: K of (b, hidden tile j') at 20 b + j', V's hidden tile j' at 80 +
    j'): streamer i's K tiles (ple_k_split), then on the up streamers V's tile i - HC_UP0."""
    ks = ple_k_split()
    core = lambda bk, j: bk * PER_BANK + j  # noqa: E731
    return [[[HC_SLICE * ks[core(bk, j)][0] + jj for jj in ks[core(bk, j)][1]]
             + ([4 * HC_SLICE + core(bk, j) - HC_UP0] if core(bk, j) >= HC_UP0 else []) for j in range(PER_BANK)] for bk in range(banks)]


def ple_mat(pd, c):
    """Chip c's PLE matrix [HIDDEN, 100 x 32]: rows e (2560, the rest zero), column tile 20 b + j = K_b's hidden tile 20 c + j (key column
    b 2560 + 640 c + 32 j ..), 80 + j = V's (value column 640 c + 32 j ..)."""
    key, value = pd["key"].float(), pd["value"].float()  # [2560, 4 x 2560], [2560, 2560]
    m = torch.zeros(HIDDEN, 5 * HC_SLICE * TILE)
    for b in range(4):
        m[:HIDDEN_REAL, HC_SLICE * TILE * b: HC_SLICE * TILE * (b + 1)] = key[:, b * HIDDEN_REAL + _hc_slice(c).start: b * HIDDEN_REAL + _hc_slice(c).stop]
    m[:HIDDEN_REAL, 4 * HC_SLICE * TILE:] = value[:, _hc_slice(c)]
    return m


def ple_sel_views():
    """the PLE round's selection matrices (bf16 32 x 32, tile memory order) [3, 1024]: in0 . M_q (in0 a segment tile: element 8 b + q
    = streamer (b, k)'s value q) -> element b: kk_b (q = 0), kr_b (1); vv (q = 2) to every element b"""
    out = torch.zeros(3, 1024)
    def put(q, r, col):
        out[q, ((r // 16) * 2 + col // 16) * 256 + (r % 16) * 16 + col % 16] = 1.0
    for b in range(4):
        put(0, 8 * b, b)
        put(1, 8 * b + 1, b)
        for col in range(4):
            put(2, 8 * b + 2, col)
    return out


def ple_view(v):
    """a chip slice [640] as a 32 x 32 view's memory (bf16: the 20 1 x 32 tiles in order, tiles 20..31 zero) [1024]"""
    out = torch.zeros(1024)
    out[: HC_SLICE * TILE] = v
    return out


def ple_host_tables(pd, n=4, ring=None, nr=1):
    """(R2 D3) the PLE's DRAM tables, chips concatenated on dim 0: w [n 32, 128] (streamer i: its K tiles' w as bf16 1 x 32 tiles), the
    constants [n 23, 1024] (views 0..2 the selection matrices, 3 + 5 b + 0 g_b, + 1 + k tap k of branch b), the conv ring [n 36, 1024] (view
    4 slot + b: the chip slice of the row in ring slot `slot`; ring [9, 4, 2560], default zeros)"""
    # (R7.1(a), nr > 1 rows: w as nr-row tiny tiles; the constants per branch b and view w of its hc_rv(nr): 3 + 5 (rv b + w) + 0..4 =
    # g_w, t0_w..t3_w in the nr-row view layout; the ring of PLE_RING_VERIFY slots (position mod 16), batch-1 views per position)
    ks = ple_k_split()
    rv, slots = hc_rv(nr), (PLE_RING if nr == 1 else PLE_RING_VERIFY)
    w = torch.zeros(n, 32, 4 * TILE * nr)
    cst = torch.zeros(n, 3 + 20 * rv, 1024)
    hr = torch.zeros(n, slots * 4, 1024)
    sel = ple_sel_views()
    view = (lambda v: ple_view(v)[None]) if nr == 1 else (lambda v: ple_view_rows(v, nr))  # noqa: E731
    for c in range(n):
        sl = _hc_slice(c)
        for i, (b, tiles) in enumerate(ks):
            for k, jj in enumerate(tiles):
                w[c, i, TILE * nr * k: TILE * nr * (k + 1)] = _rows_tiny(
                    pd["w"][b, sl.start + TILE * jj: sl.start + TILE * (jj + 1)], nr)
        cst[c, :3] = sel
        for b in range(4):
            g = view(pd["g"][b, sl])
            t = [view(pd["taps"][k, b, sl]) for k in range(4)]
            for v_ in range(rv):
                cst[c, 3 + 5 * (rv * b + v_)] = g[v_]
                for k in range(4):
                    cst[c, 3 + 5 * (rv * b + v_) + 1 + k] = t[k][v_]
            if ring is not None:
                for slot in range(min(slots, ring.shape[0])):
                    hr[c, 4 * slot + b] = ple_view(ring[slot, b, sl])
    return w.reshape(n * 32, -1), cst.reshape(n * (3 + 20 * rv), -1), hr.reshape(n * slots * 4, -1)


def hc_up_mat(gw, c):
    """Chip c's up matrix [320, 80 x 32]: column tile 4 j + b holds up[:, b, hidden tile 20 c + j], its rows in hc_up_k_order."""
    up = gw["up"][hc_up_k_order()]
    return torch.cat([up[:, b, _hc_slice(c)][:, TILE * jj: TILE * (jj + 1)] for jj in range(HC_SLICE) for b in range(4)], dim=1)


def hc_gamma_rows(grs, n=4, nr=1):
    """The gamma tensor [n x copies x 20, 128 nr] (per chip, GR copy g and hidden tile j of the chip, row g 20 + j: g_b as 4 bf16 1 x 32
    tiles, b = 0..3; bf16 as the demo's norm weights; R7.1(a): nr-row tiny tiles, every row the same)."""
    gam = torch.zeros(n, len(grs) * HC_SLICE, 4, TILE * nr)
    for g_, gw in enumerate(grs):
        for c in range(n):
            gs = gw["gamma"][:, _hc_slice(c)].float().reshape(4, HC_SLICE, TILE)  # [b, j, 32]
            gs = gs.bfloat16().float().permute(1, 0, 2)
            gam[c, g_ * HC_SLICE: (g_ + 1) * HC_SLICE] = _rows_tiny(gs.reshape(-1), nr).reshape(HC_SLICE, 4, TILE * nr)
    return gam.reshape(n * len(grs) * HC_SLICE, 4 * TILE * nr)


class BankLayout:
    """interleaved_bank_layout (bench_resident_mlp) as one gather: the tile order is computed once per
    (Kt, core_cols, sb) and applied to every weight of that shape."""

    def __init__(self, Kt, core_cols, sb):
        self.Kt, self.sb = Kt, sb
        nkb = Kt // sb
        self.width = PER_BANK * max(len(c) for cols in core_cols for c in cols)
        self.banks = len(core_cols)
        rows, cols_ = [], []
        for cols in core_cols:
            src_k = torch.full((Kt * self.width,), -1, dtype=torch.long)
            src_c = torch.full((Kt * self.width,), -1, dtype=torch.long)
            for j, cj in enumerate(cols):
                for t, col in enumerate(cj):
                    for kb in range(nkb):
                        slot = (t * nkb + kb) * PER_BANK + j
                        lin = slot * sb + torch.arange(sb)
                        src_k[lin] = kb * sb + torch.arange(sb)
                        src_c[lin] = col
            rows.append(src_k)
            cols_.append(src_c)
        self.src_k, self.src_c = torch.stack(rows), torch.stack(cols_)  # [banks, Kt * width]

    def __call__(self, w):
        """w [K, N] -> [K, banks * width] (see interleaved_bank_layout)"""
        K, N = w.shape
        Kt, Nt = K // TILE, N // TILE
        tiles = w.reshape(Kt, TILE, Nt, TILE).permute(0, 2, 1, 3)
        tiles = torch.cat([tiles, torch.zeros(Kt, 1, TILE, TILE, dtype=w.dtype)], dim=1)  # column Nt = zeros
        k = self.src_k.clamp(min=0)
        c = torch.where(self.src_c < 0, torch.full_like(self.src_c, Nt), self.src_c)
        g = tiles[k, c]  # [banks, Kt * width, 32, 32]
        g = g.reshape(self.banks, Kt, self.width, TILE, TILE).permute(1, 3, 0, 2, 4)
        return g.reshape(K, self.banks * self.width * TILE)


def worker_rect(mesh, used, count):
    """The first rectangle of `count` free cores (row-major search, widest first)."""
    g = mesh.compute_with_storage_grid_size()
    for wd in range(min(count, g.x), 0, -1):
        if count % wd:
            continue
        hgt = count // wd
        for y0 in range(g.y - hgt + 1):
            for x0 in range(g.x - wd + 1):
                cells = [(x, y) for y in range(y0, y0 + hgt) for x in range(x0, x0 + wd)]
                if not any(c in used for c in cells):
                    return [ttnn.CoreCoord(x, y) for x, y in cells]
    raise RuntimeError(f"no free rectangle of {count} cores")


def chunk_of(w, tp, banks, chunks=None):
    """Mirror of attn_common.hpp chunk_of: (bank, j, J, rows) of chunk worker w of `chunks` (default WORKERS - 1;
    round robin: (None, w, chunks, tiles))."""
    W = chunks or WORKERS - 1
    if ATTN_RR:
        return None, w, W, (tp - w + W - 1) // W if tp > w else 0
    live = min(tp, banks)
    if live == 0:
        return 0, 0, 1, 0
    b, j = w % live, w // live
    J = (W - b + live - 1) // live
    rows = (tp - b + banks - 1) // banks
    return b, j, J, ((rows - j + J - 1) // J if rows > j else 0)


def tile_bytes_rows_replicated(v):
    """bf16 32x32 tile (TILE layout bytes) whose 32 rows all equal v [32]."""
    t = torch.tensor(v, dtype=torch.float32).bfloat16().view(torch.int16).numpy().astype(np.uint16)
    face_rows = [np.tile(t[:16], (16, 1)), np.tile(t[16:], (16, 1))]
    return np.concatenate([face_rows[0], face_rows[1], face_rows[0], face_rows[1]]).reshape(-1)


def rope_compact(n):
    """[n, ROT] uint16: for positions 0..n-1 the bf16 bits of rope_tables' cos (ROT / 2) then sin (ROT / 2), the
    rope table the feeding hub expands (mlp_hub.cpp expand_rope; 128 B per position)"""
    ang = rope_angles(torch.arange(n))
    cos, sin = torch.cos(ang).float(), torch.sin(ang).float()
    return torch.cat([cos, sin], dim=1).bfloat16().view(torch.int16).numpy().astype(np.uint16)


def rope_expand(c):
    """[..., ROT] rope_compact rows -> [..., 3, 1024] uint16: the cos, sin and -sin tiles, as
    tile_bytes_rows_replicated lays them out (-sin: the sign bits flipped, as bf16(-x) == -bf16(x))"""
    h = ROT // 2
    out = []
    for v in (c[..., :h], c[..., h:], c[..., h:] ^ np.uint16(0x8000)):
        lo = np.repeat(v[..., None, :16], 16, axis=-2).reshape(*v.shape[:-1], -1)
        hi = np.repeat(v[..., None, 16:], 16, axis=-2).reshape(*v.shape[:-1], -1)
        out.append(np.concatenate([lo, hi, lo, hi], axis=-1))
    return np.stack(out, axis=-2)


def rope_words(n):
    """[n, 3, 1024] uint16: for positions 0..n-1 the cos, sin and -sin tiles of rope_tables, as
    tile_bytes_rows_replicated lays them out"""
    return rope_expand(rope_compact(n))


def tiny_order(mat):
    """[B, N] -> the elements of its batch x 32 tiles in device order (per tile: face 0 = columns 0..15 of
    every row, then face 1)"""
    B, N = mat.shape
    return mat.reshape(B, N // TILE, 2, TILE // 2).permute(1, 2, 0, 3).reshape(-1)


def tiny_unorder(flat, B):
    """inverse of tiny_order"""
    N = flat.numel() // B
    return flat.reshape(N // TILE, 2, B, TILE // 2).permute(2, 0, 1, 3).reshape(B, N)


def tiny_index(cols, u, B):
    """device-order index of column `cols` of row u in batch x 32 tiles"""
    t, e = cols // TILE, cols % TILE
    return t * TILE * B + (e // 16) * 16 * B + u * 16 + e % 16


def bf16_bits(t):
    return t.flatten().bfloat16().view(torch.int16).numpy().astype(np.uint16)


def page_jobs(copies, n, K, banks):
    """_page_copy's job table: copies [(src tensor, src page, dst tensor, dst page, pages[, page bytes])] -> (int32
    table [n, K * most, 16]: per chip c its id in word 0, then src address, src page, page bytes, dst address, dst page,
    pages in words 1-3 / 5-7; core k walks jobs k, k + K, ... in rows k * most ..; most a multiple of the DRAM banks, so
    a core's jobs are the table's 64 B pages from its own base address), most, the distinct tensors in first-use order).
    (다-2) Built with numpy: a long KV restore's 6K-16K jobs cost 60-160 ms in the former per-job Python loop."""
    index, tensors = {}, []

    def tix(t):  # (a tensor's index in first-use order)
        i = index.get(id(t))
        if i is None:
            i = index[id(t)] = len(tensors)
            tensors.append(t)
        return i

    nj = len(copies)
    most = -(-max(1, -(-nj // K)) // banks) * banks
    one = np.zeros((K * most, 16), dtype=np.int64)
    if nj:
        rows = np.array(
            [(tix(c[0]), c[1], c[5] if len(c) > 5 else 4096, tix(c[2]), c[3], c[4]) for c in copies], dtype=np.int64
        )
        addrs = np.array([t.buffer_address() for t in tensors], dtype=np.int64)
        rows[:, 0], rows[:, 3] = addrs[rows[:, 0]], addrs[rows[:, 3]]
        j = np.arange(nj)
        r = (j % K) * most + j // K
        one[r, 1], one[r, 2], one[r, 3] = rows[:, 0], rows[:, 1], rows[:, 2]
        one[r, 5], one[r, 6], one[r, 7] = rows[:, 3], rows[:, 4], rows[:, 5]
    jobs = np.repeat(one[None], n, axis=0)
    jobs[:, :, 0] = np.arange(n)[:, None]
    table = (jobs & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
    return table, most, tensors


class ResidentModel:
    def __init__(
        self,
        mesh,
        d,
        w,
        st,
        layers,
        interval,
        lm_head=False,
        timeline=False,
        packet_bytes=4096,
        embed=None,
        verify=False,
        fc=None,
        tok=None,
        feed_peer=None,
        taps=None,
        kv_pool_blocks=None,
        block_tables=None,
        kv_block_size=64,
        rows=False,
        groups=1,
        share=None,
        l1_union=None,
        moe=None,
        hc=None,
        qsa_ext=None,
        cand_lists=False,
        l1_pack=None,
        head_share=None,
        feed_out=None,
    ):
        """st: the decode state (State), or one State per user for a batch of len(st) users. More than 8 users
        run as sub-batches of 8, one launch each (the launches share the weights and buffers, each has its
        own decode state). embed (the embedding table on device, one row per page; batch 1 with the lm_head):
        each step also writes the next step's token state from its own token (step(None)), drawn on device
        with the parameters of set_sampling (greedy until set).
        verify: st is one user's State and a step runs two rows of it, at positions p and p + 1 (a token
        and its draft); see token_state for continuing from either row. fc (the MTP draft layer): per chip
        its K slice [2 HIDDEN / n, HIDDEN] of the fc that makes x0 from the token state's two vectors per row
        (see streamer_common.hpp). tok: the token state tensor (default: a new one, see tok_tensor).
        verify with embed: the hub feeds the MTP draft loop (mlp_hub.cpp kinds 1 and 2), writing the next
        token state of feed_peer's model (the draft model for the main one and back). With hc (P1 R7.2 (1)(B), Flash-Next): embed is a
        column-quarter table on device (fn_mtp.quarter_table: the main model's T_E, the draft model's (hc fuse) token embedding), each
        hub writes its chip's slice of the peer's vector (mlp_hub.cpp feed_hc); the main model's streamers write the draft's h (feed_h)
        and its PLE e row comes from the host (write_ple, ple_ext); feed_out = (tensor, byte offset): where the hub writes its out record
        (the draft model's after the main model's: one readback a step). head_share: a model whose LM head weights this one reads (the
        MTP draft model's are the backbone's).
        verify = R (an int, 4 or 8): a step runs R rows of the user at p .. p + R - 1 (DFlash2: a token and R - 1
        drafts); GDN states in R slots, the conv history a ring of single-row slots (streamer_common.hpp), the next
        step continues from row a at ring + 1 + a, slot (slot + a) % R (token_state).
        taps: [(layer, tensor)] (up to 5): after each step the tensor (bf16 TILE, [R, HIDDEN / n] per chip, rows padded
        to 32) holds this chip's columns of every row's x after decoder layer `layer` (the DFlash2 drafter's context
        taps, mlp_hub.cpp).
        kv_pool_blocks (paged KV, attn_paged.hpp): the KV caches are one pool per K / V of this many blocks of
        kv_block_size positions, shared by every user and sub-batch, instead of a contiguous max_pos cache per user;
        block_tables: per user the physical block of each logical block (default: user u takes blocks
        u * blocks_per_user ...), see set_page_table. The users' States are placed into the pool through them.
        rows (multi-user rows mode, kernels/active_rows.hpp): the rows of a launch are independent users, each run
        only when its active bit is set (token_state active=), with the conv history in canonical order; a user's
        arithmetic does not depend on its neighbours. Batch > 1, no verify. With embed, the hub of each launch feeds
        each active row its own token (mlp_hub.cpp rows mode; per-row sampling parameters, set_sampling rows=).
        groups (rows mode, kernels/active_rows.hpp): row groups of `batch` rows that one launch carries, the weights
        streamed once for all of them (custom_mm takes at most 8 rows, so more users per launch come as groups).
        groups > 1: exactly 8 * groups users (st), one launch; rows mode, paged KV and the hub feed, no fc / verify /
        taps; 1, 2 or 4. Anything else raises rather than running as more launches.
        verify rows (DB1, verify = 8 with rows and groups > 1): row group g is user g's verify of 8 rows (st: one State
        per group, block_tables one per group); per user its own positions, ring step, GDN slot and prev
        (token_state_vrows); the GDN head core g of each value head runs group g's rows (the verify chain stays on one
        core); taps allowed (group g's rows land in rows 8 g .. of the tap tiles).
        share (DB3 phase 2: two geometries in one process): another ResidentModel whose weights, KV pool and persistent
        L1 scratch this one adopts instead of allocating its own (the weight rings are L1-starved: a second set of L1
        buffers would not fit); same mesh, checkpoint, core layout and pool geometry, asserted. Its own: GDN state, conv
        history, token state, semaphores, programs, trace. Only one of the two may run at a time (sync between).
        l1_union (the model built first): sizes its shared L1 scratch for the other geometry too, a dict of
        slot_words (attention row-max slots), cand_words (hub candidates, per chip), attn_tails and attn_q_slots (O-2's
        q / M slots).
        moe (tt-strata P1 R3, Flash-Next, tt/resident/fn_moe.py): every layer's mlp half runs the routed experts read in place from
        the demo's BF4 tensors (kernels/streamer_common.hpp kMoe) instead of the SwiGLU of w["mlp"] (then empty). A dict:
        w01, w2 (per MoE weight copy the device tensors of fn_moe.upload_routed; layer l uses copy l % copies), records (fn_moe.
        records_tensor: per chip `layers` routing records), ring_order (fn_moe.live_ring_order), optionally shared (slice 2: the shared
        expert's bank streams, fn_moe.bank_streams_tensor of fn_moe.shared_bank_stream, bf8; the gate is record word 1), optionally router
        (slice 3, with shared: the router's bank streams, fn_moe.router_bank_stream, bf16; the records then come from the hub, records
        unused). Batch 1 decode."""
        self.mesh, self.d, self.layers, self.interval, self.lm_head = mesh, d, layers, interval, lm_head
        self._share, self._l1_union = share, dict(l1_union or {})
        assert share is None or (share.mesh is mesh and share.layers == layers and share.lm_head == lm_head)
        R = 0 if not verify else (2 if verify is True else int(verify))
        assert R in (0, 2, 4, 8), "verify runs 2, 4 or 8 rows"
        self.verify, self.R = bool(verify), R
        self.gdn_chunk = (R > 2 or (R == 2 and GDN_CHUNK2)) and GDN_CHUNK
        self.taps = list(taps or [])
        assert len(self.taps) <= 5
        self.rows = rows
        # verify rows (DB1): a row group per user, its 8 rows a verify of that user (see the docstring)
        self.vrows = bool(verify) and rows and groups > 1
        assert not rows or not verify or self.vrows, "rows mode: independent users (verify: row groups, vrows)"
        if groups not in (1, 2, 4):
            raise NotImplementedError(f"row groups per launch: groups={groups} (1, 2 or 4)")
        if groups > 1 and not (
            rows
            and kv_pool_blocks is not None
            and embed is not None
            and fc is None
            and ((not verify and not taps) or (self.vrows and R in (4, 8)))
        ):
            raise ValueError(
                "row groups: rows mode with paged KV and the hub feed (embed), no fc; verify (4 or 8 rows, taps) "
                "or neither verify nor taps"
            )
        if self.vrows and self.gdn_chunk:
            logger.info("verify rows: the sequential GDN chain (gdn_chunk has no row groups yet)")
            self.gdn_chunk = False
        self.groups = groups
        # (row groups: two attention tail cores, attn_common.hpp kTails; the chunk workers are the others)
        self.attn_tails = ATTN_TAILS if rows and groups > 1 and not verify else 1
        self.attn_pipe = ATTN_PIPE and rows and groups > 1 and not verify and self.attn_tails == 1
        # (O-1c accuracy: with bfp8 hub partials the hub adds the residual; not the fc draft layer, whose first round
        # has none)
        self.hub_res = HUB_BFP8 and HUB_RES and groups > 1 and fc is None
        self.hub_slots = HUB_SLOTS if HUB_BFP8 and groups > 1 else 2
        assert self.hub_slots in (2, 4), self.hub_slots
        assert self.attn_tails in (1, 2)
        # with row groups the rows' positions live past the token state's x0 / rope (active_rows.hpp tok_pos_off);
        # one group keeps them in the head's words 1 .. batch
        self.tok_pos_off = 0
        self.fc = fc is not None
        # the hub draws the fed token (sampling.hpp); verify rows only with RESIDENT_SPEC_SAMPLE (each row sampled with
        # its user's parameters at its own position: sampled speculation, a feasibility flag — default off)
        self.sample = embed is not None and (not verify or (SPEC_SAMPLE and self.vrows))
        # (verify rows: users of R rows, 8 / R per row group — 4 x 8 or 8 x 4 at four groups)
        self.vusers = groups * 8 // R if self.vrows else 0
        if self.vrows:
            assert len(st) == self.vusers, f"verify rows: one State per user ({self.vusers})"
            st = [s for s in st for _ in range(R)]  # (user k's R slots start as copies of its state)
        elif verify:
            assert isinstance(st, State)
            st = [st] * R
        sts_all = list(st) if isinstance(st, (list, tuple)) else [st]
        if groups > 1:
            assert len(sts_all) == 8 * groups, f"row groups: 8 users per group, one launch ({len(sts_all)} users)"
            n_sub = 1
        else:
            n_sub = -(-len(sts_all) // 8)
        assert len(sts_all) % n_sub == 0
        sts = sts_all[: len(sts_all) // n_sub]  # the users of one launch
        B = self.batch = len(sts) // groups  # rows per group (the tiles' rows)
        self.launch_rows = len(sts)  # users per launch: groups x batch
        self.n_sub, self.users = n_sub, len(sts_all)
        assert B in (1, 2, 4, 8), "custom_mm takes 1, 2, 4 or 8 rows"
        assert not rows or B > 1, "rows mode: a batch of users"
        assert len({s.max_pos for s in sts_all}) == 1
        n, banks = d.n, d.banks
        self.n_attn = sum(is_attn(l, interval) for l in range(layers))
        self.n_gdn = layers - self.n_attn
        gdn_copies, attn_copies = max(len(w["gdn"]), 1), max(len(w["attn"]), 1)
        mlp_copies = len(w["mlp"])
        assert len(w["out"]) == mlp_copies or (moe is not None and not w["mlp"])
        self.moe = moe
        # tt-strata P1 R2: hc = {"grs": per GR copy (GR g = 2 l + half uses copy g % len) fn_hc.gr_device's dict, "final": the final
        # mixer's (D2: with lm_head, its x_in is the LM head's input, no norm), "dump": bool (the
        # writer of streamer HC_DUMP_CORE dumps R after every half-layer's write: self.hc_r()), "taps": [(round, tensor)] (taps by hub
        # round instead of by layer)}
        self.hc = hc
        self.qsa_ext = None  # (P1 R6: the demo's QSA caches, set with QSA_INPLACE below)
        # (R2 D3: hc["ple"] = fn_ple.ple_weights_device's dict (key, value, w, g, taps): the PLE of layer PLE_LAYER, its e row in the token
        # state (token_state(ple_e=)); hc["ple_ring"]: the conv ring's start [9, 4, 2560] (the R6 hand-off's rows; default zeros))
        self.ple = hc.get("ple") if hc is not None else None
        # (P1 R7.2: hc["r0"] — the MTP draft model, streamer_common.hpp kHcR0: the step starts from a residual per branch, token_state(r0=))
        self.hc_r0 = bool(hc.get("r0")) if hc is not None else False
        assert not self.hc_r0 or (self.ple is None and verify and R == 2), "R7.2: the draft model — no PLE, a verify of 2 rows"
        # (P1 R7.2 (1): hc["fuse"] — fn_mtp.fusion_weights' dict (ne, nh, fe, fh): the input fusion on device, streamer_common.hpp kHcFuse;
        # token_state(r0=[B, 5, <= HIDDEN]): the main model's residual h_0..h_3 after its last layer and E = fc_embedding(norm_e(e)))
        self.hc_fuse = hc.get("fuse") if hc is not None else None
        assert self.hc_fuse is None or self.hc_r0, "R7.2 (1): the fusion is the draft model's (hc r0)"
        # (R7.2 (1)(B): the main model of the MTP loop takes its PLE e row from its own buffer, ple_ext)
        self.feed_hc = hc is not None and embed is not None and bool(verify) and not rows
        assert self.ple is None or (layers > PLE_LAYER and (embed is None or self.feed_hc)), \
            "R2 D3: the PLE needs layer 1, and the host's e row (no feed but the MTP loop's)"
        if hc is not None:
            assert groups == 1 and fc is None and not rows and (B == 1 or (verify and B == 2 and R == 2)), \
                "R2: batch-1 decode; R7.1(a): or a verify of 2 rows"
            assert not lm_head or hc.get("final") is not None, "R2 D2: the LM head takes the final mixer's x_in: hc['final']"
            assert d.n == 4 and HIDDEN == 3072 and d.Ht == 96 and not HUB_BFP8, "R2: Flash-Next on 4 chips"
            assert share is None and n_sub == 1, "R2 D1: one model, one launch"
            assert not taps, "hc: taps by hub round, hc['taps']"
            self.taps = list(hc.get("taps") or [])
            assert len(self.taps) <= 5
        if moe is not None:
            assert groups == 1 and not rows and fc is None and not HUB_BFP8 and (
                (B == 1 and not verify) or (verify and B == 2 and R == 2 and moe.get("router") is not None)
            ), "R3: batch 1 decode; R7.1(b): or a verify of 2 rows (the router on device)"
            assert GU_DT == ttnn.bfloat4_b, "the expert blocks unpack through the gate|up entry's bf4 CB"
            assert len(moe["w01"]) == len(moe["w2"]) >= 1 and len(moe["ring_order"]) == d.banks
            assert moe.get("shared") is None or DOWN_DT == ttnn.bfloat8_b, "the shared expert unpacks through the down entry's bf8 CB"
        self.moe_shared = moe is not None and moe.get("shared") is not None
        self.moe_router = moe is not None and moe.get("router") is not None
        assert not self.moe_router or self.moe_shared, "slice 3 rides on slice 2 (the gate)"
        assert not self.moe_router or n == 4, "slice 3, the TP router: 4 chips of 128 experts (mlp_hub.cpp kRouterCols)"
        assert not self.moe_router or self.hub_slots == 2, "slice 3: SEM_ROUTE_W shares id 14 with the 4-slot hub's SEM_GATHER2"
        # (R7.1(b): a verify of 2 rows routes each row; the MoE cores take the union of their experts — up to 10 a row on a chip — and a
        # record of 96 words: streamer_common.hpp kMoeRows, fn_moe.rec_layout)
        self.moe_rows = 2 if moe is not None and verify else 1
        self.moe_rec_words = 32 if self.moe_rows == 1 else 96
        moe_act_pages = MOE_CB_TILES[0] * self.moe_rows + (MOE_SHARED_COLS if self.moe_shared else 0)
        if verify:
            # row 1 continues each layer's state from row 0 of the same step: no state is reused within a step
            assert gdn_copies == self.n_gdn or not self.n_gdn, "verify: one GDN copy (state) per GDN layer"
            assert attn_copies == self.n_attn or not self.n_attn, "verify: one KV cache per attention layer"

        # ---- cores
        core_groups, used = streamer_cores(mesh)
        cores = [c for grp in core_groups for c in grp]
        S = len(cores)
        self.S = S
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        xs, ys = [c.x for c in cores], [c.y for c in cores]
        x0r, x1r, y0r, y1r = min(xs), max(xs), min(ys), max(ys)
        hub = next(ttnn.CoreCoord(x, y) for x in range(x0r, x1r + 1) for y in range(y0r, y1r + 1) if (x, y) not in used)
        used.add((hub.x, hub.y))
        workers = worker_rect(mesh, used, WORKERS)
        used |= {(c.x, c.y) for c in workers}
        cgrid = mesh.compute_with_storage_grid_size()
        free = [ttnn.CoreCoord(x, y) for y in range(cgrid.y) for x in range(cgrid.x) if (x, y) not in used]
        # GDN head cores: G per value head (head-major: core hh * G + g), core g of a head takes users
        # g * B / G .. (g + 1) * B / G
        # (verify rows: G = groups, core g of a head runs group g's rows, all of one user: gdn_head_reader.cpp)
        G = (
            groups
            if self.vrows
            else 1
            if verify
            else int(os.environ.get("RESIDENT_HEAD_GROUPS", "0"))
            or max(g for g in range(1, B + 1) if B % g == 0 and 1 + d.nv * g <= len(free))
        )
        assert B % G == 0 and 1 + d.nv * G <= len(free), (B, G, len(free))
        self.head_groups = G
        leader, heads = free[0], free[1 : 1 + d.nv * G]
        tail_core = workers[-1]
        tail_cores = workers[len(workers) - self.attn_tails :]  # (kTails: the second tail is the worker before)
        assert all((WORKERS - 1 - t) % FANIN for t in range(self.attn_tails)), "a tail core is a group head"
        C = lambda cs: ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])
        hub_grid, lead_grid, tail_grid, head_grid = C([hub]), C([leader]), C(tail_cores), C(heads)
        work_grid = ttnn.CoreRangeSet([ttnn.CoreRange(workers[0], workers[-1])])
        chunk_grid = work_grid.subtract(tail_grid)
        prep_grid = lead_grid.merge(tail_grid)
        attn_grid = work_grid.merge(lead_grid)
        mixer_grid = head_grid.merge(prep_grid)
        all_grid = grid.merge(hub_grid).merge(attn_grid).merge(head_grid)
        nohub_grid = grid.merge(attn_grid).merge(head_grid)
        phys = lambda c: mesh.worker_core_from_logical_core(c)
        sphys = [phys(c) for c in cores]
        hub_p, lead_p, tail_p = phys(hub), phys(leader), phys(tail_core)
        tail2_p = [phys(c) for c in tail_cores[:-1]]  # (kTails: the second tail core)
        head_p = [phys(c) for c in heads]
        wphys = [phys(c) for c in workers]

        tiny, full = ttnn.Tile([B, TILE]), ttnn.Tile([TILE, TILE])
        rep, per_chip = ttnn.ReplicateTensorToMesh(mesh), ttnn.ShardTensorToMesh(mesh, dim=0)
        dram = ttnn.DRAM_MEMORY_CONFIG
        dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})

        # Every setup tensor is synchronized before the next is created: tilize ops queued behind each other
        # while L1 buffers are still being allocated were seen to hang the device.
        def settled(t):
            ttnn.synchronize_device(mesh)
            return t

        self.l1_addrs = []  # persistent L1 buffers (see l1_layout)
        self.l1_report = []  # (name, address, bytes per bank, cores) of each (l1_report_lines)
        self._l1_by_key = {}  # key -> (tensor, grid, shard): what a model built with share=self may adopt

        def l1(t, grid_, shard, dtype=ttnn.bfloat16, tile=tiny, mapper=rep, layout=ttnn.TILE_LAYOUT, key=None):
            if key is not None and share is not None:  # (adopt the shared model's: its grid covers ours, shards fit)
                assert key in share._l1_by_key, f"share: the shared model has no L1 tensor {key!r}"
                st_, sgrid, sshard = share._l1_by_key[key]
                assert sgrid.contains(grid_) and all(
                    a >= b for a, b in zip(sshard, shard)
                ), f"share: L1 tensor {key!r} {sshard} on {sgrid} does not cover {shard} on {grid_} (l1_union)"
                self._l1_by_key[key] = (st_, sgrid, sshard)
                return st_
            out = settled(_l1(t, grid_, shard, dtype, tile, mapper, layout))
            self.l1_addrs.append(out.buffer_address())
            eb = {ttnn.bfloat16: 2, ttnn.uint32: 4, ttnn.float32: 4, ttnn.bfloat8_b: 1088 / 1024}.get(dtype, 2)
            self.l1_report.append((_l1_name(key=key), out.buffer_address(), int(shard[0] * shard[1] * eb), grid_.num_cores()))
            if key is not None:
                self._l1_by_key[key] = (out, grid_, list(shard))
            return out

        def _l1(t, grid_, shard, dtype=ttnn.bfloat16, tile=tiny, mapper=rep, layout=ttnn.TILE_LAYOUT):
            return ttnn.from_torch(
                t,
                dtype=dtype,
                layout=layout,
                device=mesh,
                tile=tile if layout == ttnn.TILE_LAYOUT else None,
                mesh_mapper=mapper,
                memory_config=ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                    ttnn.BufferType.L1,
                    ttnn.ShardSpec(grid_, shard, ttnn.ShardOrientation.ROW_MAJOR),
                ),
            )

        def dram_t(t, dtype, layout=ttnn.TILE_LAYOUT, mapper=per_chip):
            return settled(
                ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, memory_config=dram, mesh_mapper=mapper)
            )

        # ---- column assignment (the remainders of the projections and gate|up on different cores)
        qg_bank, qa_bank = d.g_cols // TILE // banks, d.a_cols // TILE // banks
        ht_bank, it_bank = d.Ht // banks, d.It // banks
        v_bank = d.vocab // TILE // banks if d.vocab else 0
        nqg_split, nqa_split = split(qg_bank, PER_BANK), split(qa_bank, PER_BANK)
        nd_split = split(ht_bank, PER_BANK)
        g_extra = qg_bank % PER_BANK
        ng_split = split(it_bank, PER_BANK, g_extra)
        nv_split = split(v_bank, PER_BANK) if v_bank else [(0, 0)] * PER_BANK
        mx = lambda sp: max(c for c, _ in sp)
        nq_max, nd_max, ng_max = max(mx(nqg_split), mx(nqa_split)), mx(nd_split), mx(ng_split)
        nv_max = max(mx(nv_split), 1)
        assert nq_max <= TILE and ng_max <= TILE
        # column block of the elementwise phases: the whole 32x32 views (32 / B tiles each) holding the most
        # projection or gate columns of a core
        blk_tiles = (TILE // B) * -(-max(nq_max, ng_max) * B // TILE)
        self._blk = blk_tiles

        # ---- DRAM weights: per entry, copies stacked along K (a fixed per-bank stride)
        # (fc: the GDN projection entry carries the fc, columns split as the out-projection's)
        entries = [
            (2 * d.Ht // n, PROJ_DT, HIDDEN) if self.fc else (d.Ht, PROJ_DT, d.g_cols),
            (d.Ht, PROJ_DT, d.a_cols),
            (d.Ot, OUT_DT, HIDDEN),
            (d.Ht, GU_DT, 2 * d.ic),
            (d.It, DOWN_DT, HIDDEN),
            (d.Ht, HEAD_DT, d.vocab),
        ]
        geo = [block_geometry(Kt, dt) for Kt, dt, _ in entries]
        cols_of = [
            bank_core_cols(d.Ht if self.fc else d.g_cols // TILE, banks),
            bank_core_cols(d.a_cols // TILE, banks),
            bank_core_cols(d.Ht, banks),
            gate_up_core_cols(d.It, banks, g_extra),
            bank_core_cols(d.Ht, banks),
            bank_core_cols(d.vocab // TILE, banks) if d.vocab else None,
        ]
        # per entry, per copy: a function giving the copy's per-chip matrices, called as the copy is placed (the
        # weights may be Deferred, read from the checkpoint only then: weights.load(lazy=True))
        mat = materialize
        gate_up = lambda cm: mat(cm["GU"]) if "GU" in cm else torch.cat([mat(cm["G"]), mat(cm["U"])], dim=1)
        per_entry_mats = [
            [lambda: list(fc)] if self.fc else [lambda wg=wg: [mat(c["Wq"]) for c in wg["chips"]] for wg in w["gdn"]],
            [lambda wa=wa: [mat(c["Wq"]) for c in wa["chips"]] for wa in w["attn"]],
            [lambda o=o: [mat(x) for x in o] for o in w["out"]],
            [lambda m=m: [gate_up(cm) for cm in m] for m in w["mlp"]],
            [lambda m=m: [mat(cm["D"]) for cm in m] for m in w["mlp"]],
            [lambda: [mat(h) for h in w["head"]]] if lm_head else [],
        ]
        # every copy of an entry in ONE DRAM tensor, stacked along K: copy k's tile rows k Kt .. of each bank's shard, so the copies sit at
        # a fixed per-bank stride (Kt x the shard's tile columns x the tile's bytes) whatever the allocator's free space looks like (R5:
        # 48 distinct real layers after other tensors came and went left holes, and copies allocated one by one landed in different
        # ones). The host image is filled copy by copy (Deferred weights read one layer at a time).
        def stacked(mats, layout, Kt, dt, mat_of=None):
            """(tensor, stride, copies) for the copies' per-chip matrices: mats a list of functions giving every chip's matrix of a
            copy (or, with mat_of, of items: mat_of(item, chip))"""
            k = len(mats)
            host = torch.zeros(n, 1, k * Kt * TILE, layout.width * TILE * banks)
            for i, m in enumerate(mats):
                per = [mat_of(m, c) for c in range(n)] if mat_of is not None else m()
                for c in range(n):
                    host[c, 0, i * Kt * TILE : (i + 1) * Kt * TILE] = layout(per[c])
                del per
            mc_ = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.DRAM,
                ttnn.ShardSpec(dram_grid, [k * Kt * TILE, layout.width * TILE], ttnn.ShardOrientation.ROW_MAJOR),
            )
            t = settled(ttnn.from_torch(host, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc_, mesh_mapper=per_chip))
            del host
            return t, Kt * layout.width * TILE_BYTES[dt], k

        self._keep = []
        self.w_entries = []  # (first copy's tensor or None, stride, copies)
        self._w_geo = [(e, g, c) for e, g, c in zip(entries, geo, cols_of)]
        if share is not None:  # (the weight layout depends on the matrix sizes only, not on rows / groups / verify)
            assert share._w_geo == self._w_geo, "share: another weight layout"
            self._keep, self.w_entries = share._keep, share.w_entries
            per_entry_mats = [[] for _ in per_entry_mats]
        for e_, ((Kt, dt, _), (sb, _, _, _), cc, mats) in enumerate(zip(entries, geo, cols_of, per_entry_mats)):
            if share is not None:
                continue
            if e_ == len(entries) - 1 and mats and head_share is not None:  # (R7.2: the backbone's LM head tensor, no second copy)
                assert head_share._w_geo[e_] == self._w_geo[e_] and head_share.w_entries[e_][0] is not None, "head_share: its LM head layout"
                self.w_entries.append(head_share.w_entries[e_])
                continue
            if not mats:
                self.w_entries.append((None, 0, 1))
                continue
            layout = BankLayout(Kt, cc, sb)
            t, stride, k = stacked(mats, layout, Kt, dt)
            self._keep.append(t)
            self.w_entries.append((t, stride if k > 1 else 0, k))
        Deferred.release()
        # tt-strata P1 R2: the HC entries (per GR copy one tensor per entry, at a fixed per-bank stride), the gamma tensor (per chip, per
        # GR copy and hidden tile j of the chip: g_b hi | lo as 8 bf16 1 x 32 tiles), the R dump
        self.hc_w, self.hc_gamma, self.hc_dump = [], None, None
        if hc is not None:
            self.hc_grs_all = list(hc["grs"]) + ([hc["final"]] if lm_head else [])
            assert S == 32 and banks == 8
            dj_cols, up_cols = self.hc_cols = hc_core_cols(S, banks)
            assert block_geometry(HC_UP_KT, PROJ_DT) == block_geometry(HC_DJ_KT, PROJ_DT) and block_geometry(HC_DJ_KT, PROJ_DT)[0] == HC_UP_KT, \
                "an up column = one block of the DJ entry's geometry (sb = K = 10 tiles)"
            for Kt, cols, mat_of in ((HC_DJ_KT, dj_cols, hc_dj_mat), (HC_UP_KT, up_cols, hc_up_mat)):
                sb_ = block_geometry(Kt, PROJ_DT)[0]
                layout = BankLayout(Kt, cols, sb_)
                t, stride, k = stacked(self.hc_grs_all, layout, Kt, PROJ_DT, mat_of=mat_of)  # (all GR copies in one tensor)
                self._keep.append(t)
                self.hc_w.append((t, stride if k > 1 else 0, k))
            gam = hc_gamma_rows(self.hc_grs_all, n, B)
            self.hc_gamma = dram_t(gam, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
            self.hc_fuse_t = None
            if self.hc_fuse is not None:  # (R7.2 (1): the fusion units' columns in the DJ entry's geometry, hc_fuse_mat / hc_fuse_cols)
                layout = BankLayout(HC_DJ_KT, hc_fuse_cols(S, banks), block_geometry(HC_DJ_KT, PROJ_DT)[0])
                self.hc_fuse_t, _, _ = stacked([self.hc_fuse], layout, HC_DJ_KT, PROJ_DT, mat_of=hc_fuse_mat)
                self._keep.append(self.hc_fuse_t)
            if hc.get("dump"):
                self.hc_dump = dram_t(torch.zeros(n * (2 * layers + 1), 4 * hc_rv(B) * 1024), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
            if self.ple is not None:  # (R2 D3: the PLE's columns in the kQkvz entry's geometry; its tables)
                (Kt0, dt0, _), (sb0, _, _, _) = entries[0], geo[0]
                assert Kt0 == d.Ht and not self.fc
                self.ple_cols = ple_core_cols(S, banks)
                layout = BankLayout(Kt0, self.ple_cols, sb0)
                mc = ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                    ttnn.BufferType.DRAM,
                    ttnn.ShardSpec(dram_grid, [Kt0 * TILE, layout.width * TILE], ttnn.ShardOrientation.ROW_MAJOR),
                )
                self.ple_wt = settled(ttnn.from_torch(torch.stack([layout(ple_mat(self.ple, c)) for c in range(n)]).unsqueeze(1),
                                                      dtype=dt0, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc,
                                                      mesh_mapper=per_chip))
                self._keep.append(self.ple_wt)
                w_tab, c_tab, r_tab = ple_host_tables(self.ple, n, hc.get("ple_ring"), B)
                self.ple_w_t = dram_t(w_tab, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
                self.ple_c_t = dram_t(c_tab, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
                self.ple_ring_t = dram_t(r_tab, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)

        lcm = math.lcm(*TILE_BYTES.values())

        # the activation buffers grow with the batch: the weight ring gives up their extra L1 (streamer CBs,
        # and the L1 tensors that take the same addresses on every core: mixer rows and output, logits)
        # (row groups: every per-row buffer once per group; the conv taps are shared, counted per group anyway)
        def act_bytes(b, gr=1):
            blk = (TILE // b) * -(-max(nq_max, ng_max) * b // TILE)
            cbs_ = 64 * b * gr * (2 * d.Ht + d.It + 2 * nd_max + 13 * blk) + (18432 if b > 1 else 0)
            return cbs_ + b * gr * 2 * (d.gv + nv_max * TILE + max(d.g_cols, d.a_cols))

        # (each further sub-batch has its own logits, an L1 tensor)
        extra = (n_sub - 1) * B * 2 * nv_max * TILE if lm_head else 0
        # verify: two more conv history outputs and the row selections (R > 2 rows: 9 row selections; verify rows: the
        # 3 shared S_j and 6 H_j,b per group, streamer_common.hpp)
        # (verify rows: per group and tap one selection per history block, 16 / R blocks: 3 + 6 G at R = 8, 3 + 12 G at 4)
        n_shift = 3 + 3 * (16 // R) * groups if self.vrows else 9
        extra += (2 * blk_tiles * 64 * B + 3 * 2048) if R == 2 else (n_shift * 2048 if verify else 0)
        if moe is not None:  # (tt-strata P1 R3: the MoE CBs, and the records' page per layer)
            extra += (sum(MOE_CB_TILES) - MOE_CB_TILES[0] + moe_act_pages + 2 * (self.moe_rows - 1)) * 64 * B + layers * 4 * self.moe_rec_words
            if self.moe_router:  # (slice 3: ring 2, the router's output tile, a column owner's 3 partner rows)
                extra += MOE_ROUTER_RING + 4096 + 3 * 4096 + 16
        if hc is not None:  # (tt-strata P1 R2: the HC CBs, whole ring units: the CB region stays at or below the no-hc build's)
            extra += -(-(hc_l1(B, self.ple is not None) + (PLE_L1 * B if self.ple is not None else 0)) // lcm) * lcm
        # (tt-strata P1 R2: a bigger kernel config buffer, common.py KCB_EXTRA_KB: the mesh's L1 starts N KB higher, the
        # ring gives them up: the ring shrinks by 0 or 1 ring unit, as the rounding below leaves room or not)
        kcb = KCB_EXTRA_KB * 1024
        if kcb:
            kcb_base = ttnn.get_allocator_base_address(mesh, ttnn.BufferType.L1)
            assert kcb_base >= BH_L1_UNRESERVED_BASE + kcb, (
                f"RESIDENT_KCB_EXTRA_KB={KCB_EXTRA_KB} but the mesh's L1 base is {kcb_base} (< {BH_L1_UNRESERVED_BASE} + {kcb}): "
                "open the mesh with e0_bringup.open_mesh (worker_l1_size) under the same variable"
            )
            extra += kcb
        ring_bytes = ((L1_WEIGHT_BUDGET - act_bytes(B, groups) + act_bytes(1) - extra) // lcm) * lcm
        # (row groups: the one-group ring, the most the L1 measurement below may grow the ring to)
        ring_one = ((L1_WEIGHT_BUDGET - act_bytes(B) + act_bytes(1) - extra) // lcm) * lcm
        self.ring_bytes = ring_bytes

        # ---- streamer tensors
        # (row groups: a shard holds every group's rows, tile row gr = group gr: o block gr at gr * o_tiles tiles)
        LR = self.launch_rows

        # P1 R6 (l1_pack): the L1 allocator reserves a buffer's range on every bank, so buffers on disjoint core sets share one range: ONE
        # arena (a single L1 allocation, the build's first) over the streamers, the attention workers, the leader, the GDN heads and the
        # hub. Its range: [0, A) the buffers of several sets (M: workers + leader, mean: leader + tails, the mixer rows: heads + leader +
        # tails), then per set its own from A — the leader's selection buffer and row-max slots, the workers' q, selection receive
        # buffer and ones tile, the streamers' o, MoE records and logits; the hub's route lists at 0. The host-read buffers (argmax_t,
        # cand_stage_t) stay apart (model.logits() / mixer_output(), debug reads, are not served with it). The constants (ones, 1 / HD) are written at their offsets on every core of the arena: where another
        # set's buffer overlaps them it is written before it is read (the leader's histogram slots). CBs over these take the slot's
        # offset, cores and format (T below). (R6: 104 -> 71 -> ~63 KB a bank of resident L1.)
        self.arena_t, arena, arena_fmt = None, {}, {}
        # (R4.2b, kernels/attn_common.hpp kTopK: the leader's selection buffer (kSelLeadWords, rounded); R4.3d: + the exchange's areas;
        # R4.3e: + the touched bins; the hang probe: + its status words, qsa_xchg.hpp kLeadStat)
        # (P1 R6: without the chip-split, no exchange areas — 9,392 words: attn_common.hpp kSelLeadWords)
        sel_lead = (12544 if QSA_CHIPSPLIT else 9392) + (16 if QSA_CS_PROBE else 0)
        if l1_pack is None:  # (RESIDENT_L1_PACK=1: wherever it applies — r2_check's R5 models; the R6 engine passes True)
            l1_pack = (os.environ.get("RESIDENT_L1_PACK", "0") == "1" and QSA_INPLACE and not QSA_CS_PROBE and share is None
                       and not self._l1_union and groups == 1 and self.moe_router and not K_BFP4)
        if l1_pack:
            assert (QSA_INPLACE and not QSA_CS_PROBE and share is None and not self._l1_union and groups == 1 and self.moe_router
                    and not K_BFP4 and not self.attn_pipe and self.attn_tails == 1), "l1_pack: the R6 model"
            w0, w1 = workers[0], workers[-1]
            xy = lambda cs: {(c.x, c.y) for c in cs}  # noqa: E731
            sets = dict(lead=xy([leader]), work={(x, y) for x in range(w0.x, w1.x + 1) for y in range(w0.y, w1.y + 1)},
                        stream=xy(cores), heads=xy(heads), hub=xy([hub]))
            names = list(sets)
            assert all(not (sets[a_] & sets[b_]) for i, a_ in enumerate(names) for b_ in names[i + 1:]), "l1_pack: disjoint core sets"
            assert xy(tail_cores) <= sets["work"]
            al = lambda b: (b + 63) // 64 * 64  # noqa: E731
            full_d, tiny_d = ttnn.TileDescriptor(TILE, TILE), ttnn.TileDescriptor(B, TILE)
            nq_ = 2 if self.attn_pipe else 1
            ag_ = max(p for p in range(1, R + 1) if R % p == 0 and p * d.h <= TILE) if R > 2 and ATTN_PACKED else 1
            sw_ = (512 if ag_ > 1 and ag_ * d.h > 16 else 128) * nq_
            qT_ = d.Dt + QID // TILE
            row_w_ = max(d.g_cols, d.a_cols)
            # (name: bytes, cores, CB format (dtype, page, tile) when a CB lies over it)
            sizes = dict(M=(TILE * nq_ * TILE * 2, attn_grid, (ttnn.bfloat16, TILE * TILE * 2, full_d)),
                         mean=(TILE * TILE * 2, prep_grid, (ttnn.bfloat16, TILE * TILE * 2, full_d)),
                         rows=(LR * row_w_ * 2, mixer_grid, None),
                         q=(TILE * nq_ * qT_ * TILE * 2, work_grid, (ttnn.bfloat16, TILE * TILE * 2, full_d)),
                         sel_w=(4 * 768, work_grid, None),
                         one=(TILE * TILE * 2, work_grid, (ttnn.bfloat16, TILE * TILE * 2, full_d)),
                         sel_lead=(4 * sel_lead, lead_grid, None),  # (attn_common.hpp kSelLeadWords)
                         m_slots=(WORKERS * sw_ * 2, lead_grid, None),
                         o_in=(LR * d.gv * 2, grid, (ttnn.bfloat16, 64 * B, tiny_d)),
                         moe_rec=(layers * self.moe_rec_words * 4, grid, (ttnn.uint32, self.moe_rec_words * 4, full_d)),
                         logits=(LR * nv_max * TILE * 2, grid, (ttnn.bfloat16, 64 * B, tiny_d)),
                         moe_lists=(512 * self.moe_rows * 4, hub_grid, None),
                         qsa_x=(4 * QSA_X_WORDS, hub_grid, None))  # (the chip-split's hub buffer, only with it)
            end = {}

            def place(name, at):
                arena[name] = (at, sizes[name][1])
                arena_fmt[name] = sizes[name]
                end[name] = al(at + sizes[name][0])
                return end[name]

            a_end = place("rows", place("mean", place("M", 0)))
            place("one", place("sel_w", place("q", a_end)))
            place("m_slots", place("sel_lead", a_end))
            place("logits", place("moe_rec", place("o_in", a_end)))
            h_end = place("moe_lists", 0)
            if QSA_CHIPSPLIT:
                # (the hub's exchange buffer after the route lists, the same offset on every chip; where the arena's constants (mean,
                # 2,048 .. 4,096) overlap it they lie in round 1's entries of chip 0, which every launch writes before it reads them, and
                # its count words are zeroed by mlp_hub.cpp at each launch)
                place("qsa_x", h_end)
            words = max(end.values()) // 4
            agrid = grid.merge(work_grid).merge(lead_grid).merge(head_grid).merge(hub_grid)
            img = torch.zeros(agrid.num_cores(), words, dtype=torch.int32)
            for name, val in (("one", 1.0), ("mean", 1.0 / HD)):
                bits = int(torch.tensor(val).bfloat16().view(torch.int16)) & 0xFFFF
                w_ = bits | (bits << 16)
                img[:, arena[name][0] // 4: (arena[name][0] + sizes[name][0]) // 4] = w_ - (1 << 32) if w_ >> 31 else w_
            self.arena_t = l1(img, agrid, [1, words], ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        slot_of = {}

        def slot(name):
            if name not in arena:
                return None
            sl = _L1Alias(self.arena_t, arena[name][0])
            slot_of[id(sl)] = name
            return sl
        # (row groups: o shares the streamers' activation CB instead, streamer_common.hpp kOinInAct)
        self.o_in_t = (slot("o_in") or l1(torch.zeros(S * LR, d.gv), grid, [LR, d.gv])) if groups == 1 else None
        o_in_addr = self.o_in_t.buffer_address() if self.o_in_t is not None else 0
        self.logits_t = (
            (slot("logits") or l1(torch.zeros(S * LR, nv_max * TILE), grid, [LR, nv_max * TILE], key="logits")) if lm_head else None
        )
        streamer_xy = {(c.x, c.y) for c in cores}
        logits_core_bytes = LR * nv_max * TILE * 2

        def alias_into_logits(core, nbytes):
            """(L1_ALIAS) a scratch of nbytes on `core` inside the logits buffer's range, when the core holds no
            logits and it fits; else None"""
            if not (L1_ALIAS and self.logits_t is not None) or (core.x, core.y) in streamer_xy or self.arena_t is not None:
                return None  # (l1_pack: the logits are an arena slot; the arena holds those scratches itself)
            return _L1Alias(self.logits_t) if nbytes <= logits_core_bytes else None

        blk = blk_tiles * TILE * B
        # conv taps per (streamer, GDN copy): [tap][32 x 1x32 tiles], only the core's q|k|v columns
        self._S, self._gdn_copies, self._attn_copies = S, gdn_copies, attn_copies
        self._nqg_split, self._qg_bank = nqg_split, qg_bank
        # (every user's row holds the same taps)
        taps = torch.zeros(n, S * gdn_copies, CONV_K * blk)
        for chip in range(n):
            for i in range(S):
                bank, j = divmod(i, PER_BANK)
                cnt, first = nqg_split[j]
                for c, wg in enumerate(w["gdn"]):
                    row = i * gdn_copies + c
                    tp_ = wg["chips"][chip]["taps"]
                    for t in range(cnt):
                        g = bank * qg_bank + first + t
                        if g >= d.conv_tiles:
                            continue
                        cols = slice(g * TILE, (g + 1) * TILE)
                        e = t * TILE + torch.arange(TILE)
                        for tap in range(CONV_K):
                            for u in range(B):
                                taps[chip, row, tap * blk + tiny_index(e, u, B)] = tp_[cols, tap]
        taps_t = dram_t(taps.reshape(n * S * gdn_copies, -1), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        # (the States are not kept: only their max_pos is read later — a build's zero States are GBs of host memory,
        # Strata (나) 2026-11-28)
        self._max_pos = sts[0].max_pos
        hist = self._hist_host(sts)
        self.hist_t = dram_t(hist, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        # host copies of the recurrent state's initial contents (reset() restores them; not the KV caches, see reset);
        # an all-zero one is kept as its shape only and made again at a reset (the served builds start from zero
        # states: ~11 GB of host copies of zeros otherwise)
        self._per_chip = per_chip
        self._initial = [self._initial_of(hist, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.hist_t)]

        # ---- mixer rows (GDN heads, attention leader and tail core)
        row_w = max(d.g_cols, d.a_cols)
        # (row groups, E4.2: a CB on the mixer cores instead, kernels/active_rows.hpp kCbRows)
        rows_t = (slot("rows") or l1(torch.zeros((len(heads) + 2) * LR, row_w), mixer_grid, [LR, row_w])) if groups == 1 else None
        rows_addr = rows_t.buffer_address() if rows_t is not None else 0

        # ---- GDN heads: state [copy][head][16] fp32 tiles (interleaved: a state's tiles spread over the
        # banks), norm weight [copy][4] row-0 tiles
        norm = torch.zeros(n, gdn_copies * 4 * TILE, TILE)
        for chip in range(n):
            for c in range(gdn_copies):
                for vt in range(4):
                    if w["gdn"]:
                        norm[chip, (c * 4 + vt) * TILE] = w["gdn"][c]["norm_w"][vt * TILE : (vt + 1) * TILE]
        state = self._state_host(sts)
        self.state_t = dram_t(state, ttnn.float32)
        self._initial.append(self._initial_of(state, ttnn.float32, ttnn.TILE_LAYOUT, self.state_t))
        norm_t = dram_t(norm.reshape(-1, TILE), ttnn.bfloat16)

        # ---- attention: q / M buffers, norm weights, KV caches (position tile t -> bank t % banks)
        Dt, heads_a = d.Dt, d.h
        # (O-2: q and M take two slots, user i in slot i & 1; l1_union attn_q_slots: allocated for the other geometry's
        # too — the CBs over them, T(0) / T(3), take this build's own slots)
        nq = 2 if self.attn_pipe else 1
        nq_alloc = max(nq, int(self._l1_union.get("attn_q_slots", 1)))
        # (R4.2a, QSA in place: q, then q' of the 4 index heads — QID / TILE tiles more, kernels/attn_common.hpp kQT)
        qT = Dt + (QID // TILE if QSA_INPLACE else 0)
        q_t = slot("q") or l1(
            torch.zeros(WORKERS * TILE * nq_alloc, qT * TILE),
            work_grid,
            [TILE * nq_alloc, qT * TILE],
            tile=full,
            key="q",
        )
        M_t = slot("M") or l1(
            torch.zeros((WORKERS + 1) * TILE * nq_alloc, TILE), attn_grid, [TILE * nq_alloc, TILE], tile=full, key="M"
        )
        self._attn_q_cb = (nq * qT * TILE * TILE * 2, nq * TILE * TILE * 2)  # (bytes: the q / M CBs over q_t / M_t)
        # attention of a verify of R > 2 rows: passes of P rows (P * heads <= 32, P dividing R; attn_common.hpp)
        self.attn_group = (
            max(p for p in range(1, R + 1) if R % p == 0 and p * d.h <= TILE) if R > 2 and ATTN_PACKED else 1
        )
        packed = self.attn_group > 1
        attn_users = B // self.attn_group
        slot_words = 512 if packed and self.attn_group * d.h > 16 else 128  # a worker's row-max slot (bf16)
        # (l1_union: the shared scratch sized for the other geometry too; the kernels index their own slot_words)
        sw_alloc = max(slot_words, int(self._l1_union.get("slot_words", 0)))
        # (O-2: two sets of slots, the odd iterations in the second)
        sw_alloc *= nq
        # (l1_pack: the arena's slots were sized before these geometries; they must hold them)
        for name_, need_ in dict(q=TILE * nq_alloc * qT * TILE * 2, M=TILE * nq_alloc * TILE * 2, m_slots=WORKERS * sw_alloc * 2,
                                 rows=LR * row_w * 2 if rows_t is not None else 0, o_in=LR * d.gv * 2).items():
            assert name_ not in arena or need_ <= arena_fmt[name_][0], ("l1_pack", name_, need_, arena_fmt[name_][0])
        m_slots_t = slot("m_slots") or alias_into_logits(leader, WORKERS * sw_alloc * 2) or l1(
            torch.zeros(1, WORKERS * sw_alloc),
            lead_grid,
            [1, WORKERS * sw_alloc],
            layout=ttnn.ROW_MAJOR_LAYOUT,
            key="m_slots",
        )
        one_t = slot("one") or l1(torch.ones(WORKERS * TILE, TILE), work_grid, [TILE, TILE], tile=full, key="one")
        # (one tile per core of prep_grid: the leader and the tail core(s); l1_union: the other geometry's tails too)
        u_tails = max(self.attn_tails, int(self._l1_union.get("attn_tails", 0)))
        mean_grid = lead_grid.merge(C(workers[len(workers) - u_tails :])) if u_tails > self.attn_tails else prep_grid
        mean_t = slot("mean") or l1(torch.full(((1 + u_tails) * TILE, TILE), 1.0 / HD), mean_grid, [TILE, TILE], tile=full, key="mean")
        # (S0-8: HAD on the leader and the tail core(s) — norm_rope rotates q and k after RoPE; +-1/16 is exact in bfp4)
        # (as H32 / 16: norm_rope applies HAD = (H8 x H32) / 16 as 8 tile matmuls + 3 butterfly stages)
        had_t = (
            l1(hadamard(TILE).repeat(1 + u_tails, 1) * (32**0.5 / 16), mean_grid, [TILE, TILE], tile=full, key="had")
            if K_BFP4
            else None
        )
        rows32 = lambda v: v[None].expand(TILE, -1)
        qw = torch.cat([rows32(wa["wq"] / math.sqrt(HD)) for wa in w["attn"]] or [torch.zeros(TILE, HD)], dim=1)
        kw = torch.cat([rows32(wa["wk"]) for wa in w["attn"]] or [torch.zeros(TILE, HD)], dim=1)
        # as [copies * Dt] tiles in order: a (TILE, copies*HD) row-major tile order is copy-major
        qw_t = dram_t(qw.reshape(TILE, -1), ttnn.bfloat16, mapper=rep)
        kw_t = dram_t(kw.reshape(TILE, -1), ttnn.bfloat16, mapper=rep)
        # (R4.1b-2: the (1 + w_ik) tiles per copy, rows replicated — as kw)
        ikw_t = (
            dram_t(torch.cat([rows32(wa.get("wik", torch.ones(QID))) for wa in w["attn"]] or [torch.ones(TILE, QID)], dim=1),
                   ttnn.bfloat16, mapper=rep)
            if QSA_INPLACE
            else None
        )
        # (R4.2a: the (1 + w_iq) tiles per copy for the leader's q')
        iqw_t = (
            dram_t(torch.cat([rows32(wa.get("wiq", torch.ones(QID))) for wa in w["attn"]] or [torch.ones(TILE, QID)], dim=1),
                   ttnn.bfloat16, mapper=rep)
            if QSA_INPLACE
            else None
        )
        max_tp = sts[0].max_pos // TILE
        rpb = (max_tp + banks - 1) // banks
        self.rpb = rpb
        kv_stride = rpb * KV_ROW

        # (the rows of a verify step of R > 2 rows share one user's KV cache: one user's, not R)
        kv_users = 1 if R > 2 else B
        self._kv_mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(dram_grid, [kv_users * attn_copies * rpb * TILE, HD], ttnn.ShardOrientation.ROW_MAJOR),
        )

        if QSA_INPLACE:
            # R4.1b: one [V | K] row tensor per chip for K and V (kernels/attn_common.hpp kQsa), layer copy c at rows c * C; the stride
            # argument is C
            # (P1 R7.1(b2): or a verify of 2 rows, unpacked — the dense path only: token_state refuses a sparse verify step)
            assert groups == 1 and not rows and n_sub == 1 and not packed and ((B == 1 and not verify) or (verify and B == 2 and R == 2)), (
                "R4.1b: batch-1 decode; R7.1(b2): or a verify of 2 rows")
            assert kv_pool_blocks is None and share is None, "R4.1b: the demo's contiguous rows, no pool"
            self.qsa_rows = max_tp * TILE
            kv_stride = self.qsa_rows

        def cache(which, sts_=sts):
            assert not V_BFP4 and not V_BFP2, "RESIDENT_KV_V_BFP4 / _BFP2: paged KV only (one K / V stride)"
            assert not K_BFP4, "RESIDENT_KV_K_BFP4: paged KV only (the contiguous caches share one K / V stride)"
            if sts_[0].K is None:
                # no host images: zero-filled on device (stale rows are only ever read masked, but must be finite)
                return device_zeros(
                    mesh, [banks * kv_users * attn_copies * rpb * TILE, HD], ttnn.bfloat8_b, self._kv_mc
                )
            return ttnn.from_torch(
                self._kv_host(sts_[:kv_users], which),
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=self._kv_mc,
                mesh_mapper=per_chip,
            )

        self.kv_paged = kv_pool_blocks is not None
        if self.kv_paged:  # the pools stand in for the caches, addressed through the page lists (no stride)
            kv_stride = 0
            if self.vrows:  # (a table per user; every row of the user reads and writes through it)
                bpu = -(-sts_all[0].max_pos // kv_block_size)
                ut = block_tables or [range(g * bpu, (g + 1) * bpu) for g in range(self.vusers)]
                assert len(ut) == self.vusers, "verify rows: one block table per user"
                self._kv_pool_setup(sts_all, kv_pool_blocks, kv_block_size, [ut[r // R] for r in range(LR)])
            else:
                self._kv_pool_setup(sts_all[:1] if verify else sts_all, kv_pool_blocks, kv_block_size, block_tables)
            if packed:  # the tail core's page list holds up to two tail tiles
                self.kv_max_n = max(self.kv_max_n, 2)
        elif QSA_INPLACE:
            # (R4.1b-2: the raw-key rings [copies * 32, 128] and compressed caches [copies * T * 32, 128] per chip, bf16 tiles; T the
            # compressed cache's tile rows per copy: max_pos / 4 + 32 rows, the demo's)
            self.qsa_T = (self.qsa_rows // QRATIO + TILE) // TILE
            self.qsa_ext = None
            if qsa_ext is not None:
                # P1 R6: the demo's QSA caches in place, one (KV rows, compressed keys, raw-key ring) per QSA layer (copy): the attention
                # workers take each copy's addresses from their common runtime args (attn_common.hpp kQsaExt), the KV copy stride 0
                assert len(qsa_ext) == attn_copies and sts[0].K is None, "R6: one demo cache set per QSA layer, no host KV images"
                for kv_, comp_, ring_ in qsa_ext:
                    assert tuple(kv_.shape)[-2:] == (self.qsa_rows, 2 * HD), (tuple(kv_.shape), self.qsa_rows)
                    assert tuple(comp_.shape)[-2:] == (self.qsa_T * TILE, QID) and tuple(ring_.shape)[-2:] == (TILE, QID)
                self.qsa_ext = list(qsa_ext)
                self.K_t = self.V_t = qsa_ext[0][0]
                self.comp_t, self.ring_t = qsa_ext[0][1], qsa_ext[0][2]
                kv_stride = 0
            elif sts[0].K is None:  # (stale rows only ever read masked, but finite: zero-filled on device)
                kv_t = device_zeros(mesh, [attn_copies * self.qsa_rows, 2 * HD], ttnn.bfloat16, dram, ttnn.ROW_MAJOR_LAYOUT)
                self.K_t = self.V_t = settled(kv_t)
            else:
                kv_t = self._qsa_kv_tensor(sts[0], device=mesh, memory_config=dram)
                self.K_t = self.V_t = settled(kv_t)
            if self.qsa_ext is None and sts[0].ring is None:  # (R4.3: no host images — zero-filled on device)
                self.ring_t = device_zeros(mesh, [attn_copies * TILE, QID], ttnn.bfloat16, dram)
                self.comp_t = device_zeros(mesh, [attn_copies * self.qsa_T * TILE, QID], ttnn.bfloat16, dram)
            elif self.qsa_ext is None:
                self.ring_t, self.comp_t = (settled(t) for t in self._qsa_index_tensors(sts[0], device=mesh, memory_config=dram))
            # (R4.2a: the block scores' debug buffer, one bf16 tile per compressed tile row of each copy, row 0 the scores; R4.3:
            # RESIDENT_QSA_DEBUG=0 leaves it and the list's out — 0 addresses, the kernels skip the writes)
            qsa_dbg = os.environ.get("RESIDENT_QSA_DEBUG", "1") == "1" and self.qsa_ext is None  # (R6: the debug readers' stacked caches)
            self.qsa_scores_t = None if not qsa_dbg else settled(
                ttnn.from_torch(
                    torch.zeros(d.n * attn_copies * self.qsa_T * TILE, TILE),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    memory_config=dram,
                    mesh_mapper=per_chip,
                )
            )
            # (R4.2b: the leader's selection buffer (sel_lead words, above), the workers' receive buffer (kSelWWords), the block
            # list's debug buffer (DRAM, a 512-word page per copy); a participant's scores: its tile rows at most — the 31 chunk
            # workers share (C / 4) / 32 rows)
            self.qsa_sel_lead_t = slot("sel_lead") or l1(  # (R4.3d: + the exchange's areas; R4.3e: + the touched bins, kSelLeadWords)
                torch.zeros(1, sel_lead, dtype=torch.int32), lead_grid, [1, sel_lead], ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
            )
            # (R4.3d: the hub's exchange buffer, qsa_xchg::kXWords words, the same address on every chip)
            self.qsa_x_t = (
                (slot("qsa_x") or l1(torch.zeros(1, QSA_X_WORDS, dtype=torch.int32), hub_grid, [1, QSA_X_WORDS], ttnn.uint32,
                                     layout=ttnn.ROW_MAJOR_LAYOUT))
                if QSA_CHIPSPLIT
                else None
            )
            self.qsa_sel_w_t = slot("sel_w") or l1(
                torch.zeros(WORKERS, 768, dtype=torch.int32), work_grid, [1, 768], ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
            )
            # (R7.1(b2)(ii): a verify's list per row, page (copy) x B + row, attn_leader_writer.cpp)
            self.qsa_list_t = None if not qsa_dbg else settled(
                ttnn.from_torch(
                    torch.zeros(d.n * attn_copies * (B if self.verify else 1), 512, dtype=torch.int32),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=mesh,
                    memory_config=dram,
                    mesh_mapper=per_chip,
                )
            )
            self.qsa_sel_rows = (self.qsa_rows // QRATIO // TILE) // (WORKERS - 1) + 2
        else:
            self.K_t, self.V_t = settled(cache("K")), settled(cache("V"))
        # a chunk worker streams its KV tiles in blocks of kv_block (L1 independent of the context length)
        nck = WORKERS - self.attn_tails
        kv_block = min(KV_BLOCK, max(chunk_of(wi, max_tp, banks, nck)[3] for wi in range(nck)) or 1)
        kv_block = max(kv_block, 2 if packed else 1)  # (the tail core scores up to two tail tiles at once)
        nodes = list(range(WORKERS))
        groups_ = [
            nodes[i : i + FANIN] for i in range(0, WORKERS, FANIN)
        ]  # (children: consecutive, attn_worker_reader)
        slots_per_node = max(FANIN - 1, len(groups_))

        # ---- token state: ring step, positions, x0, rope tables of the positions
        # (row groups: group gr's x0 at TOK_X0 + gr * Ht tiles, row r's rope at rope_off + r * 3 tiles, and the rows'
        # positions at tok_pos_off, 64 B aligned, one word per row)
        self.rope_off = TOK_X0 + (5 if self.hc_fuse is not None else 4 if self.hc_r0 else 2 if self.fc or self.ple is not None else 1) * d.Ht * 64 * LR  # (D3: e after x0)
        # (R4.1b-2, QSA in place: + the block start's rope tiles after the position's, batch 1)
        self.tok_words = (self.rope_off + 3 * 2048 * LR + (3 * 2048 * LR if QSA_INPLACE else 0)) // 4  # (R7.1(b2): per row)
        if groups > 1:
            self.tok_pos_off = -(-(self.rope_off + 3 * 2048 * LR) // 64) * 64
            self.tok_words = (self.tok_pos_off + -(-4 * LR // 64) * 64) // 4
        # verify rows: per row its user's ring step, GDN slot and prev at tok_ver_off + 128 * k (k = 0, 1, 2; a word per
        # row, active_rows.hpp)
        self.tok_ver_off = 0
        if self.vrows:
            self.tok_ver_off = self.tok_words * 4
            self.tok_words += 3 * 32
        if tok is None:
            tok = dram_t(torch.zeros(1, self.tok_words, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, rep)
        assert tok.shape[-1] == self.tok_words
        self.tok_t = tok

        # ---- hub
        # the hub's slots are a hub CB; it dumps the last layer's x here (for the host)
        # (row groups: one page per group)
        self.x_t = dram_t(torch.zeros(n * groups, B * HIDDEN), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        self.ccl_sems = [ttnn.create_global_semaphore(mesh, hub_grid, 0) for _ in range(self.hub_slots)]  # per slot
        # tt-strata: the hubs build 1D packet headers; a 2D fabric routes none of them (fabric_guard.py), and the ring mode needs the wrap
        fabric_guard.check_hub_fabric(ttnn.get_fabric_config(), n, FABRIC_RING, lambda: fabric_guard.wrap_wired(ttnn, mesh, n))
        # the hubs' all-reduce over RESIDENT_HUB_LINKS fabric links per neighbour where that many trained, else fewer
        # (a cabling or mesh descriptor with one link per neighbour takes the one-link path)
        self.hub_links = 1
        if n > 1 and HUB_LINKS > 1:
            node = lambda c: mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, c))  # noqa: E731
            trained = min(
                len(ttnn.get_forwarding_link_indices(mesh, node(c), node((c + s) % n)))  # tt-strata: mesh first on v0.83 (ttnn-nanobind/fabric.cpp:414-418)
                for c in range(n)
                for s in (1, -1)
                if 0 <= c + s < n or (FABRIC_RING and n > 2)
            )
            self.hub_links = max(1, min(HUB_LINKS, trained))
        logger.info(f"resident hub all-reduce: {self.hub_links} fabric link(s) per neighbour")
        # per streamer (order key, vocab index) of its largest logit, written by the streamer writers
        # (sample: its top-k list, sampling.hpp)
        rec_words = S * LR * (2 * TOP_K if self.sample else 4)  # (sampling: B = 1, or rows mode)
        # (P1 R6.1, cand_lists: host sampling — the streamers' top-CAND_K lists while the host has set their flag (set_candidates), else
        # the argmax records; each streamer's staging area holds its list (read there: candidates), the flag at word 2 CAND_K;
        # streamer_writer.cpp kCandStage. 576 B of L1 a bank, not S lists on the hub: the L1 allocator is lockstep over the banks)
        self.cand, self.cand_on, self.cand_stage_t, self.cand_dram_t = bool(cand_lists), False, None, None
        if self.cand:
            assert lm_head and B == 1 and groups == 1 and not self.sample and not verify and not self.rows, "R6.1: batch 1, no device feed"
            self.cand_stage_t = l1(torch.zeros(S, 2 * CAND_K + 16, dtype=torch.int32), grid, [1, 2 * CAND_K + 16], ttnn.uint32,
                                   layout=ttnn.ROW_MAJOR_LAYOUT)
            # (the lists the host reads: DRAM, one page a chip — the S streamers' 2 CAND_K-word lists in turn — one contiguous read)
            self.cand_dram_t = dram_t(torch.zeros(n, S * 2 * CAND_K, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        # (row groups: the records live in the hub's parity-0 slots instead, mlp_hub.cpp; this L1 tensor would take its
        # range on every core: 262 KB at 32 sampled rows)
        # (slice 3) the streamers' record pages (cb_moe_rec over them: the hub writes there) and the hub's route lists / staging
        self.moe_rec_t = self.moe_lists_t = None
        if self.moe_router:
            rw_ = self.moe_rec_words
            self.moe_rec_t = slot("moe_rec") or l1(torch.zeros(S * layers, rw_, dtype=torch.int32), grid, [layers, rw_], ttnn.uint32,
                                                   layout=ttnn.ROW_MAJOR_LAYOUT)
            lw_ = 512 * self.moe_rows  # (mlp_hub.cpp: the route lists, counts, exchange, flag and records; R7.1(b) rows: 1024 words)
            self.moe_lists_t = slot("moe_lists") or l1(torch.zeros(1, lw_, dtype=torch.int32), hub_grid, [1, lw_], ttnn.uint32,
                                                       layout=ttnn.ROW_MAJOR_LAYOUT)
        self.argmax_t = (
            l1(
                torch.zeros(1, rec_words, dtype=torch.int32),
                hub_grid,
                [1, rec_words],
                ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            if lm_head and groups == 1
            else None
        )
        # feed: the hubs' candidate slots, their semaphore and launch counters, the rope table (a compact page per
        # position, rope_compact; the hub expands it into the token state's tiles) and the (token, position) out
        # word
        self.feed = embed is not None
        if self.feed:
            assert (
                lm_head and (B == 1 or verify or rows) and (n_sub == 1 or rows)
            ), "the hub feeds batch 1, verify or rows"
            assert (feed_peer is not None) == (verify and not rows)  # (verify rows: the rows-mode feed)
            self.embed, self.feed_peer = embed, feed_peer
            fed_rows = LR if rows else 2 if verify else 1  # tokens per launch (mlp_hub.cpp kCandWords)
            self._cand_words = 2 * TOP_K * fed_rows if self.sample else max(4, 2 * fed_rows)  # per chip
            cand_words = max(n * self._cand_words, int(self._l1_union.get("cand_words", 0)))
            self.cand_t = alias_into_logits(hub, cand_words * 4) or l1(
                torch.zeros(1, cand_words, dtype=torch.int32),
                hub_grid,
                [1, cand_words],
                ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                key="cand",
            )
            # candidates, launches (row groups: then each parity's CCL count at the last launch's end, mlp_hub.cpp)
            # (and each parity's slot-free count of the pipelined sub-rounds)
            # (cand, launch; row groups: per slot the CCL base and the slot-free count)
            self.feed_sems = [
                ttnn.create_global_semaphore(mesh, hub_grid, 0)
                for _ in range(2 if groups == 1 else 2 + 2 * self.hub_slots)
            ]
            rope = rope_compact(sts[0].max_pos).view(np.int32)
            self.rope_t = dram_t(torch.from_numpy(rope.copy()), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, rep)
            # (rows mode: per launch, 16 B of out and 16 parameter words per row)
            out_words, par_words = (4 * LR, 16 * LR) if rows else (32 if self.feed_hc else 16, 16)  # (R7.2: + the draft's record)
            self._feed_io = lambda: (
                dram_t(torch.zeros(1, out_words, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, rep),
                dram_t(torch.zeros(1, par_words, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, rep),
            )
            self.out_t, self.params_t = self._feed_io()
        self.ple_t = None
        if self.feed_hc and self.ple is not None:  # (R7.2 (1)(B): the PLE e rows' own buffer, the host's each step: write_ple)
            self.ple_t = dram_t(torch.zeros(1, d.Ht * 64 * B // 4, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, rep)

        # ---- optional timelines
        def ts_buf(grid_, count, words):
            return ttnn.from_torch(
                torch.zeros(count, words, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                mesh_mapper=rep,
                memory_config=ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                    ttnn.BufferType.L1,
                    ttnn.ShardSpec(grid_, [1, words], ttnn.ShardOrientation.ROW_MAJOR),
                ),
            )

        self.ts_t = ts_buf(grid, S, layers * 32) if timeline else None
        ts_addr = self.ts_t.buffer_address() if timeline else 0
        # the hub's: per round (per sub-round with row groups) 8 words (mlp_hub.cpp kHubTs)
        hub_rounds = (6 * layers + (2 if lm_head else 0) + (1 if self.ple is not None else 0) + (4 if self.hc_fuse is not None else 0)
                      if hc is not None else 2 * layers + int(self.fc))
        self.hub_ts_t = ts_buf(hub_grid, 1, hub_rounds * self.groups * 8) if timeline else None
        self.l1_addrs += [ts_addr, self.hub_ts_t.buffer_address()] if timeline else []
        # (debug: the attention leader's timeline per (layer, user) iteration, row groups)
        self.attn_ts_t = ts_buf(lead_grid, 1, max(1, self.n_attn) * LR * 8) if ATTN_TS and groups > 1 else None
        # (R4.2a, QSA in place: the attention workers' per-layer words, kernels/attn_common.hpp kTsW)
        self.qsa_ts_t = ts_buf(work_grid, WORKERS, max(1, self.n_attn) * 16) if timeline and QSA_INPLACE else None  # (kTsW)
        if self.qsa_ts_t is not None:
            self.l1_addrs.append(self.qsa_ts_t.buffer_address())
        self.gdn_ts_t = ts_buf(head_grid, len(heads), 64 * 16) if GDN_TS and not self.gdn_chunk else None
        # (and the head readers' / writers' per-layer words: [0] rows in, [1] inputs pushed, [2] first o, [3] output out)
        self.gdn_io_ts_t = ts_buf(head_grid, len(heads), max(1, self.n_gdn) * 4) if self.gdn_ts_t is not None else None
        if self.gdn_ts_t is not None:
            self.l1_addrs += [self.gdn_ts_t.buffer_address(), self.gdn_io_ts_t.buffer_address()]
        if self.attn_ts_t is not None:
            self.l1_addrs.append(self.attn_ts_t.buffer_address())

        # ---- per sub-batch decode state (sub-batch 0's is above)
        subs = [
            dict(
                hist=self.hist_t,
                state=self.state_t,
                K=self.K_t,
                V=self.V_t,
                tok=self.tok_t,
                x=self.x_t,
                argmax=self.argmax_t,
                logits=self.logits_t,
                out=getattr(self, "out_t", None),
                params=getattr(self, "params_t", None),
            )
        ]
        # paged KV: a page table per launch (rows = its users), apart from the token state (set_page_table)
        pt_zeros = lambda: dram_t(
            torch.zeros(LR, self.pt_cols, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, rep
        )
        if self.kv_paged:
            subs[0]["pt"] = pt_zeros()
        for k in range(1, n_sub):
            sk = sts_all[k * B : (k + 1) * B]
            hist_k, state_k = self._hist_host(sk), self._state_host(sk)
            sub = dict(
                hist=dram_t(hist_k, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
                state=dram_t(state_k, ttnn.float32),
                K=self.K_t if self.kv_paged else settled(cache("K", sk)),
                V=self.V_t if self.kv_paged else settled(cache("V", sk)),
                pt=pt_zeros() if self.kv_paged else None,
                tok=dram_t(torch.zeros(1, self.tok_words, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, rep),
                x=dram_t(torch.zeros(n, B * HIDDEN), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
                argmax=(
                    l1(
                        torch.zeros(1, rec_words, dtype=torch.int32),
                        hub_grid,
                        [1, rec_words],
                        ttnn.uint32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                    )
                    if lm_head
                    else None
                ),
                logits=l1(torch.zeros(S * B, nv_max * TILE), grid, [B, nv_max * TILE]) if lm_head else None,
            )
            if self.feed:
                sub["out"], sub["params"] = self._feed_io()
            self._initial.append(self._initial_of(hist_k, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, sub["hist"]))
            self._initial.append(self._initial_of(state_k, ttnn.float32, ttnn.TILE_LAYOUT, sub["state"]))
            subs.append(sub)

        def build(sub):
            """the CBs and the per-chip programs of one launch over sub-batch `sub`'s decode state"""
            nonlocal ring_bytes  # (row groups: sized from the L1 left, below)
            # ---- CBs
            full_page = TILE * TILE * 2
            f32 = (ttnn.float32, 4096)
            kv_page = TILE_BYTES[ttnn.bfloat8_b]

            def cb(idx, grid_, pages, dt=ttnn.bfloat16, page=full_page, tiny_tile=False):
                if dt == BFP2:  # (S0-9: a format ttnn has no dtype for — set by its tt::DataFormat id)
                    fd = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat8_b, page_size=page)
                    fd.data_format_as_uint8 = BFP2_FORMAT
                    return ttnn.CBDescriptor(total_size=pages * page, core_ranges=grid_, format_descriptors=[fd])
                fd = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)
                if tiny_tile:
                    fd = ttnn.CBFormatDescriptor(
                        buffer_index=idx, data_format=dt, page_size=page, tile=ttnn.TileDescriptor(B, TILE)
                    )
                return ttnn.CBDescriptor(total_size=pages * page, core_ranges=grid_, format_descriptors=[fd])

            def tiny_cb(idx, pages, grid_=grid):
                return cb(idx, grid_, pages, page=64 * B, tiny_tile=True)

            def aliased(tiny_idx, full_idx, tiles):
                return ttnn.CBDescriptor(
                    total_size=tiles * 64 * B,
                    core_ranges=grid,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(
                            buffer_index=tiny_idx,
                            data_format=ttnn.bfloat16,
                            page_size=64 * B,
                            tile=ttnn.TileDescriptor(B, TILE),
                        ),
                        ttnn.CBFormatDescriptor(buffer_index=full_idx, data_format=ttnn.bfloat16, page_size=full_page),
                    ],
                )

            def aliased_n(tiny_idxs, full_idxs, tiles):
                """one memory of `tiles` batch x 32 tiles under several CB indices (tiny and full-tile views)"""
                fds = [
                    ttnn.CBFormatDescriptor(
                        buffer_index=i, data_format=ttnn.bfloat16, page_size=64 * B, tile=ttnn.TileDescriptor(B, TILE)
                    )
                    for i in tiny_idxs
                ] + [
                    ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=full_page)
                    for i in full_idxs
                ]
                return ttnn.CBDescriptor(total_size=tiles * 64 * B, core_ranges=grid, format_descriptors=fds)

            T0 = ttnn.cb_descriptor_from_sharded_tensor

            def T(idx, t, total_size=0):
                """a CB over a sharded tensor; over an arena slot (l1_pack): the arena at the slot's offset, on its cores, in its format"""
                if not (isinstance(t, _L1Alias) and id(t) in slot_of):
                    return T0(idx, t, total_size=total_size)
                name = slot_of[id(t)]
                off, cgrid = arena[name]
                size, _, fmt = arena_fmt[name]
                assert fmt is not None and total_size <= size, (name, total_size, size)
                d_ = T0(idx, self.arena_t, address_offset=off, total_size=total_size or size, core_ranges=cgrid)
                d_.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt[0], page_size=fmt[1], tile=fmt[2])]
                return d_

            def ring_cb(size):
                return ttnn.CBDescriptor(
                    total_size=size,
                    core_ranges=grid,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(buffer_index=1 + e, data_format=dt, page_size=TILE_BYTES[dt])
                        for e, (_, dt, _) in enumerate(entries)
                    ]
                    + [  # (tt-strata P1 R2: the HC entries' CBs over the ring)
                        ttnn.CBFormatDescriptor(buffer_index=i, data_format=PROJ_DT, page_size=TILE_BYTES[PROJ_DT])
                        for i in ((HC_CB_DJ,) if self.hc is not None else ())
                    ]
                    + [  # (R2 D3: the PLE constants' views over the ring, kPleC: bf16 32 x 32 tiles on 64 B pages, the ring's unit)
                        ttnn.CBFormatDescriptor(buffer_index=PLE_CB_C, data_format=ttnn.bfloat16, page_size=64)
                        for _ in ((0,) if self.ple is not None else ())
                    ],
                )

            cbs = [
                ring_cb(max(ring_bytes, lcm)),  # (row groups: resized from the L1 left below; the estimate may be < 0)
                cb(7, grid, 1, ttnn.uint32, 16),
                *(
                    [cb(8, grid, d.It, page=64 * B, tiny_tile=True)]
                    if groups == 1
                    else [  # (row groups: one memory for the activation (8) and o (21), streamer_common.hpp)
                        ttnn.CBDescriptor(
                            total_size=groups * max(d.It, d.Ot) * 64 * B,
                            core_ranges=grid,
                            format_descriptors=[
                                ttnn.CBFormatDescriptor(
                                    buffer_index=i,
                                    data_format=ttnn.bfloat16,
                                    page_size=64 * B,
                                    tile=ttnn.TileDescriptor(B, TILE),
                                )
                                for i in (8, 21)
                            ],
                        )
                    ]
                ),
                tiny_cb(9, groups * nd_max),
                tiny_cb(10, groups * nd_max),
                # (O-1c: the bfp8 partial for the hub; cb_pout stays as the writer's staging)
                # (pages of 32 + 32 B: packed from fp32 DST, a bfp8 batch x 32 tile's exponents come padded to 32 B)
                *(
                    [cb(47, grid, groups * nd_max, ttnn.bfloat8_b, page=32 + 32 * B, tiny_tile=True)]
                    if HUB_BFP8 and groups > 1
                    else []
                ),
                *(
                    [aliased(11, 12, d.Ht), aliased(13, 14, d.Ht)]
                    if groups == 1
                    # row groups (E4.1, streamer_common.hpp kHInPlace): h is written over x, one memory for both
                    else [aliased_n((11, 13), (12, 14), groups * d.Ht), tiny_cb(39, groups * nd_max)]
                ),
                aliased(15, 27, groups * blk_tiles),
                aliased(26, 28, groups * blk_tiles),
                aliased(16, 29, groups * blk_tiles),
                aliased(17, 22, groups * blk_tiles),
                aliased(18, 23, groups * blk_tiles),
                aliased(19, 24, CONV_K * blk_tiles),
                # (verify rows: a group reads 16 / R history blocks — 2 at R = 8, its whole ring of 4 at R = 4)
                aliased(20, 25, groups * max(CONV_K - 1, 16 // R if self.vrows else 0) * blk_tiles),
                *([T(21, self.o_in_t)] if groups == 1 else []),
                cb(30, grid, groups * (3 if R == 2 or (self.rows and not self.vrows) else 1) * blk_tiles * B // TILE),
            ]
            if self.moe is not None:  # tt-strata P1 R3 (streamer_common.hpp kMoe)
                rec_cb = T(51, self.moe_rec_t) if self.moe_router else cb(51, grid, layers, ttnn.uint32, 4 * self.moe_rec_words)
                cbs += [cb(0, grid, moe_act_pages, page=64 * B, tiny_tile=True), rec_cb]
                if self.moe_router:  # (slice 3: ring 2, the router unit's fp32 output tile, an owner's partner rows)
                    cbs += [cb(56, grid, MOE_ROUTER_RING // 2048, ttnn.bfloat16, 2048), cb(57, grid, 1, ttnn.float32, 4096),
                            cb(CB_MOE_RPART, grid, 3, ttnn.float32, 4096), cb(CB_MOE_RECW, grid, 1, ttnn.uint32, 16)]
                cbs += [tiny_cb(i, n_) for i, n_ in zip((52, 53, 54, 55), MOE_CB_TILES[1:4] + (MOE_CB_TILES[4] + 2 * (self.moe_rows - 1),))]
            if self.hc is not None:  # tt-strata P1 R2 (streamer_common.hpp kHc, cb_hc_*)
                # (f32: build()'s (ttnn.float32, 4096); R7.1(a): B verify rows — the state views per branch hc_rv(B), cb_hc_r16's page map
                # with the row constants (streamer_common.hpp kHcR16Pages), S's T views, every tiny CB in B-row tiles)
                rv, tv = hc_rv(B), hc_t_views(B)
                r16_pages = hc_r16_pages(B)
                s_pages = 2 if B == 1 else max(tv, 4)
                cbs += [
                    cb(40, grid, 4 * rv, *f32),
                    ttnn.CBDescriptor(
                        total_size=r16_pages * 2048,
                        core_ranges=grid,
                        format_descriptors=[
                            ttnn.CBFormatDescriptor(buffer_index=42, data_format=ttnn.bfloat16, page_size=2048),
                            ttnn.CBFormatDescriptor(buffer_index=43, data_format=ttnn.bfloat16, page_size=64 * B, tile=ttnn.TileDescriptor(B, TILE)),
                        ],
                    ),
                    cb(41, grid, 1, page=64 * B, tiny_tile=True),
                    cb(44, grid, 6, page=64 * B, tiny_tile=True),
                    cb(45, grid, 2, *f32),
                    cb(46, grid, 2, *f32),
                    cb(48, grid, rv, *f32),
                    ttnn.CBDescriptor(  # (S0 / S1: fp32 32 x 32, 61; R2 D3: the PLE's conv rows Nc_b, bf16 32 x 32, PLE_CB_NC)
                        total_size=max(s_pages * 4096, 4 * rv * 2048 if self.ple is not None else 0),
                        core_ranges=grid,
                        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=61, data_format=ttnn.float32, page_size=4096)]
                        + ([ttnn.CBFormatDescriptor(buffer_index=PLE_CB_NC, data_format=ttnn.bfloat16, page_size=2048)]
                           if self.ple is not None else []),
                    ),
                    ttnn.CBDescriptor(  # (L: one bf16 32 x 32 tile, 49, and its B x 32 view, 47)
                        total_size=2048,
                        core_ranges=grid,
                        format_descriptors=[
                            ttnn.CBFormatDescriptor(buffer_index=49, data_format=ttnn.bfloat16, page_size=2048),
                            ttnn.CBFormatDescriptor(buffer_index=47, data_format=ttnn.bfloat16, page_size=64 * B, tile=ttnn.TileDescriptor(B, TILE)),
                        ],
                    ),
                    cb(50, grid, 4, page=64 * B, tiny_tile=True),
                    cb(62, grid, 1, ttnn.uint32, 16),
                    cb(63, grid, 1, ttnn.uint32, 16),
                ]
                if self.ple is not None:  # (R2 D3: e, the K / V columns, w, the partials)
                    cbs += [tiny_cb(PLE_CB_E, d.Ht), tiny_cb(PLE_CB_KV, 4), tiny_cb(PLE_CB_W, 4), tiny_cb(PLE_CB_P, 3), tiny_cb(PLE_CB_OUT, 5)]
                if self.hc_r0:  # (R7.2: the starting residual's chip slices, kHcRV bf16 32 x 32 pages a branch, streamer_common.hpp cb_hc_r0)
                    cbs.append(cb(37, grid, (5 if self.hc_fuse is not None else 4) * rv))  # (R7.2 (1): h_0..h_3, E)
                if self.hc_fuse is not None:  # (R7.2 (1): the fusion units' pages, streamer_common.hpp cb_fuse_out / kFuseOutPages)
                    cbs.append(tiny_cb(38, 16))
            if self.verify:
                cbs.append(cb(36, grid, 3 if R == 2 else n_shift))
            # hub: slots (2 parities x chips) and their sum x (32x32 views), fabric packet headers (2 parities x
            # packets x 2 directions) and a word
            hub_headers = 2 * self.hub_slots * -(-HIDDEN * 2 * B // packet_bytes)
            x_views = HIDDEN * B // (TILE * TILE)
            # (O-1c: the slots as bfp8 32x32 views of four batch x 32 tiles, streamer_writer.cpp)
            cbs.append(
                cb(
                    0,
                    hub_grid,
                    self.hub_slots * n * x_views,
                    *((ttnn.bfloat8_b, 1088) if HUB_BFP8 and groups > 1 else ()),
                )
            )
            # (hub_res: an x entry per group, each the next round's residual; then the x0-written token: mlp_hub.cpp)
            cbs.append(cb(2, hub_grid, (groups if self.hub_res else 1) * x_views))
            if self.hub_res:
                cbs.append(cb(5, hub_grid, 1, ttnn.uint32, 16))
            # (the feed: its candidates in fabric packets, mlp_hub.cpp cand_packets)
            cand_packets = -(-4 * self._cand_words // packet_bytes) if self.feed else 0
            free_headers = 2 * self.hub_slots if groups > 1 else 0  # (row groups: the slot-free signals, mlp_hub.cpp)
            route_headers = 4 if self.moe_router else 0  # (slice 3: the exchange entry's, 2 parities x 2 directions, mlp_hub.cpp)
            qsa_headers = 2 * 3 if QSA_CHIPSPLIT else 0  # (R4.3d: the exchange entry's, 3 rounds x 2 directions, mlp_hub.cpp qx_hdr)
            cbs.append(
                cb(1, hub_grid, 1, page=(hub_headers + 2 * cand_packets + free_headers + route_headers + qsa_headers) * 160 + 16)
            )
            if groups > 1:
                # the hub compute's sub-round count; the streamers' active-group mask (reader -> compute); the mixers'
                # row buffer (E4.2, kernels/active_rows.hpp kCbRows)
                cbs += [cb(3, hub_grid, 1, ttnn.uint32, 16), cb(37, grid, 1, ttnn.uint32, 16)]
                # (not on the tail core: it reads its k / v rows from the leader's)
                cbs.append(cb(40, head_grid.merge(lead_grid), groups * (row_w // TILE), page=64 * B, tiny_tile=True))
            if B > 1 and self.hc is None:
                cbs += [cb(32, grid, 1), cb(33, grid, 1), cb(34, grid, 2, *f32), cb(35, grid, 1, *f32), cb(38, grid, 1)]
            if lm_head:
                cbs.append(T(31, sub["logits"]))
            # GDN heads (same CB set as the per-layer benchmark)
            bf, f4 = (ttnn.bfloat16, 2048), (ttnn.float32, 4096)
            head_cb_spec = {
                0: (bf, 4),
                1: (bf, 4),
                2: (bf, 4),
                3: (bf, 4),
                4: (bf, 4),
                5: (f4, 16),
                6: (f4, 1),
                7: (f4, 1),
                8: (f4, 1),
                9: (f4, 1),
                10: (f4, 4),
                11: (f4, 4),
                12: (f4, 1),
                13: (f4, 4),
                14: (f4, 4),
                15: (f4, 1),
                16: (f4, 1),
                17: (f4, 16),
                18: (f4, 4),
                19: (f4, 1),
                20: (f4, 4),
                21: (f4, 4),
                23: (f4, 16),
                24: (f4, 16),
                25: (f4, 4),
                26: (f4, 4),
                27: (f4, 4),
                28: (bf, 4),
                30: (f4, 1),
                31: (f4, 1),
            }
            if self.gdn_chunk:
                head_cb_spec = {
                    0: (bf, 4),
                    1: (bf, 4),
                    2: (bf, 4),
                    3: (bf, 4),
                    4: (bf, 4),
                    5: (f4, 16),
                    6: (f4, 5),
                    7: (f4, 5),
                    8: (f4, 2),
                    9: ((ttnn.bfloat16, 4 * 64 * B), 1),
                    11: (f4, 1),
                    12: (f4, 1),
                    13: (f4, 4),
                    14: (f4, 4),
                    15: (bf, 5),
                    16: (f4, 1),
                    17: (f4, 16),
                    18: (f4, 16),
                    19: (f4, 4),
                    20: (f4, 4),
                    21: (f4, 4),
                    22: (f4, 2),
                    23: (f4, 4),
                    24: (f4, 4),
                    25: (f4, 2),
                    26: (bf, 2),
                    27: (f4, 4),
                    28: (f4, 2),
                    # (the single tiles' FIFO: 14 pushes per layer, so a layer's tiles never wrap: the unpacker
                    # addresses a tile at an index from the read pointer without wrapping)
                    29: (f4, 14),
                    30: (bf, 4),
                    31: (f4, 10),
                }
            if groups > 1 and not self.gdn_chunk:
                # row groups: the state CBs hold two states, so the reader fetches the next user's state (DRAM read +
                # local copy) while compute works on this one
                head_cb_spec = {**head_cb_spec, 5: (f4, 32), 17: (f4, 32)}
                # and (gdn_head_compute.cpp kBatched) the batched results for the reader (decay, beta, decay * k),
                # compute's copy of the k norms, the per-user row-0 tiles (q / k norms, decay * k), the gathered o
                head_cb_spec.update(
                    {
                        32: (f4, 1),
                        33: (f4, 1),
                        34: (f4, 4),
                        35: (f4, 4),
                        36: (f4, 4),
                        37: (f4, 4),
                        38: (f4, 4),
                        39: (f4, 4),
                    }
                )
                # (the reader runs a user ahead: two users' v; the writer's write-back of a state overlaps the next
                # user's update: two states)
                head_cb_spec.update({2: (bf, 8), 24: (f4, 32)})
            for idx, ((dt, page), cnt) in head_cb_spec.items():
                cbs.append(cb(idx, head_grid, cnt, dt, page))
            if not self.gdn_chunk:
                cbs.append(cb(22, head_grid, 1, page=groups * 4 * 64 * B))  # the stage (a block per group)
            if self.rows:
                cbs.append(cb(29, head_grid, 1, ttnn.uint32, 64))  # active_rows.hpp: the core's active users
            # attention workers (chunk workers and the tail core)
            # (cb_s: a chunk worker's block of kv_block tiles; the tail core's of its one tail tile (packed: two;
            # attn_compute_common.hpp kSBlk, the compute binaries built per role), O-2 holding the pending user's behind
            # the current one)
            attn_cbs0 = len(cbs)
            cbs += [
                cb(5, chunk_grid, kv_block, *f32),
                cb(5, tail_grid, (2 if self.attn_pipe else 1) * (2 if packed else 1), *f32),
            ]
            cbs += [
                T(0, q_t, total_size=self._attn_q_cb[0]),
                T(3, M_t, total_size=self._attn_q_cb[1]),
                T(4, one_t),
                # (R4.1b: one block — compute tilizes it from cb_krm / cb_vrm, attn_compute_common.hpp qsa_tilize)
                # (R4.3b: a block of [V | K] position tiles, 2 Dt each — cb_v then unused, one page)
                cb(1, work_grid, 2 * kv_block * Dt, K_DT, KV_TILE_BYTES[K_DT]),  # (S0-8: K's format)
                cb(2, work_grid, 1 if QSA_INPLACE else 2 * kv_block * Dt, V_DT, KV_TILE_BYTES[V_DT]),  # (S0: V's format)
                # (R4.1b: two position tiles' K / V halves of the demo's rows, row-major; the tail writer's new row [V | K])
                *(
                    # (R4.3b: the chunk workers' whole rows, two position tiles; the tail's halves)
                    [cb(51, chunk_grid, 6 * Dt), cb(52, tail_grid, 2 * Dt), cb(53, tail_grid, 2 * Dt), cb(54, tail_grid, 1, page=4 * HD)]
                    # (R4.1b-2, attn_common.hpp kIt: the raw key, ring, compressed tile row, (1 + w_ik), their updates, the
                    # scalers, scratch)
                    + [cb(i, tail_grid, QID // TILE) for i in (55, 56, 58, 59, 60)]
                    # (R4.2a: the compressed tile rows on every worker, two in flight; the scalers on the workers and the
                    # leader; the 4-tile scratch on the leader and the tail; the leader's index query rows and weight; the
                    # workers' score tiles)
                    + [cb(57, work_grid, 8 * QID // TILE), cb(61, attn_grid, 4)]  # (R4.3c: 8 compressed rows, kCompRows)
                    # (R4.2c: a chunk worker's per-layer mask of its last listed tile, and its tile count)
                    + [cb(22, chunk_grid, 2)]
                    + [cb(62, prep_grid, QID // TILE), cb(63, prep_grid, QID // TILE)]
                    + [cb(34, lead_grid, QID // TILE), cb(35, lead_grid, QID // TILE)]
                    + [cb(36, work_grid, 2), cb(37, work_grid, 1)]
                    # (R4.2b: a participant's selection scratch — histogram, ids, its scores; raw L1, attn_common.hpp cb_selbuf; R4.3e:
                    # the histograms, chains, touched bins: 1,280 words, then per tile row 32 scores, 32 links (uint16), a bitmap word)
                    + [cb(39, work_grid, 1, page=4 * 1280 + 144 * self.qsa_sel_rows)]
                    if QSA_INPLACE
                    else []
                ),
                cb(6, work_grid, kv_block),
                cb(9, chunk_grid, 2 * Dt, *f32),
                cb(15, chunk_grid, 2, *f32),
                cb(24, chunk_grid, 2, *f32),
                cb(26, chunk_grid, 1, *f32),
                cb(7, work_grid, 1),
                cb(8, work_grid, Dt + 1),
                # (row groups: up to 32 users' words, the -inf rows at 256 and the positions at 512)
                # (rows mode: + the group heads' per-user child masks, attn_common.hpp kChildMaskOff)
                cb(10, work_grid, 1, ttnn.uint32, 1088 if packed or groups > 1 else (640 if self.rows else 256)),
                *(
                    [cb(23, attn_grid, slots_per_node * (Dt + 1))]
                    # (verify rows: unpipelined, kLeadPipelined off — the workers write the one set of slots)
                    if groups == 1 or self.vrows
                    # (row groups: the leader's slots hold two iterations, attn_common.hpp kLeadPipelined)
                    else [
                        # (O-2: every node's slots hold two iterations)
                        cb(23, work_grid, (2 if self.attn_pipe else 1) * slots_per_node * (Dt + 1)),
                        cb(23, lead_grid, 2 * slots_per_node * (Dt + 1)),
                    ]
                ),
                cb(25, attn_grid, Dt + 1),
                # leader and tail core
                cb(13, prep_grid, Dt),
                cb(14, prep_grid, 2),
                *([T(43, had_t), cb(44, prep_grid, Dt), cb(46, prep_grid, Dt)] if K_BFP4 else []),
                *(  # (S0-9 V_ROT: the leader's output rotation scratch, apart from the staged q prep's)
                    [cb(48, lead_grid, Dt), cb(49, lead_grid, Dt)] if V_ROT else []
                ),  # (S0-8: H32 / 16, the rotation's scratch)
                *(
                    [cb(45, tail_grid, 2 * Dt)] if K_BFP4 and K_RTN else []
                ),  # (S0-8: the tail's rotated k before the writer rounds it)
                # (S0-9 plain rows: users' encoded new v rows, reader -> writer, attn_common.hpp cb_venc)
                *([cb(47, tail_grid, 4, page=128)] if V_BFP2 and not self.vrows else []),
                # (row groups: + the tail core's per-row rope tiles, attn_common.hpp kTailBatched)
                cb(
                    17,
                    prep_grid,
                    # (verify rows: per pass its q rope, per user its tail's k rope, attn_common.hpp kRopePages)
                    # (per user its tail's k rope: users = groups at 4 x 8, 2 groups' worth at 8 x 4)
                    3 * LR + (3 * attn_users * groups + 3 * (self.vusers or groups) if packed else 0)
                    # (row groups: the leader's q-pass rope tiles / the tail core's per-row rope tiles)
                    + (max(3, 3 * -(-LR // (TILE // heads_a))) if groups > 1 and not self.vrows else 0)
                    + (3 * LR if QSA_INPLACE else 0),  # (R4.1b-2: the block start's rope tiles; R7.1(b2): per row)
                ),
                T(29, mean_t),
                # leader
                cb(2, lead_grid, 1, page=groups * heads_a * Dt * 64 * B),
                cb(9, lead_grid, (Dt if groups == 1 else 2 * Dt) + (QID // TILE if QSA_INPLACE else 0)),  # (row groups: q passes; R4.2a q')
                cb(10, lead_grid, 2 * Dt),
                cb(15, lead_grid, Dt),
                cb(24, lead_grid, 2 * Dt),
                cb(26, lead_grid, 2 * Dt),
                cb(27, lead_grid, Dt if groups == 1 else 2 * Dt),
                cb(30, lead_grid, 1),
                *([cb(7, lead_grid, 1, ttnn.uint32, 64)] if self.rows else []),  # the token state head
                *([cb(41, lead_grid, Dt)] if groups > 1 else []),  # (row groups: the staged q, attn_common.hpp)
                # (row groups: two passes' sigmoid(gate), attn_common.hpp kGatePass)
                *([cb(42, lead_grid, 2 * Dt)] if groups > 1 else []),
                # (S0-9 2d: the leader reader's per-user "normalized" tokens for the writer, attn_common.hpp cb_vdone)
                *([cb(50, lead_grid, 4, page=16)] if V_ROT and groups > 1 else []),
                # tail core
                cb(11, tail_grid, Dt),
                cb(12, tail_grid, 4 * (self.vusers or groups) if packed else 2 * LR + (4 * LR if QSA_INPLACE else 0)),
                cb(16, tail_grid, Dt),
                cb(18, tail_grid, Dt),
                # (verify rows: the tail tiles in bf8, as stored — a verify row then attends to the step's earlier rows
                # exactly as a later step reads them back from the cache: the verify decode is bit-exact to the one-token
                # decode of the same model; bf16 kept them unrounded within the step)
                *(
                    [
                        cb(19, tail_grid, 2 * Dt, K_DT, KV_TILE_BYTES[K_DT]),
                        cb(20, tail_grid, 2 * Dt, V_DT, KV_TILE_BYTES[V_DT]),
                    ]
                    if self.vrows
                    # (O-2: the next user's tail tiles behind the pending ones)
                    else [
                        cb(19, tail_grid, (2 if packed or self.attn_pipe else 1) * Dt),
                        cb(20, tail_grid, (2 if packed or self.attn_pipe else 1) * Dt),
                    ]
                ),
                cb(21, tail_grid, Dt),
                cb(22, tail_grid, 2 * attn_users * groups if packed else LR),
                # the tail's k (bf8) and v (V's format) as read (31 / 32) and as written back (28 / 33)
                # (O-2: the write-back's completion deferred to the next user's, two users' tiles, attn_worker_writer)
                cb(28, tail_grid, (2 if packed or self.attn_pipe else 1) * Dt, K_DT, KV_TILE_BYTES[K_DT]),
                cb(31, tail_grid, (2 if packed else 1) * Dt, K_DT, KV_TILE_BYTES[K_DT]),
                cb(32, tail_grid, (2 if packed else 1) * Dt, V_DT, KV_TILE_BYTES[V_DT]),
                cb(33, tail_grid, (2 if packed or self.attn_pipe else 1) * Dt, V_DT, KV_TILE_BYTES[V_DT]),
            ]
            if self.kv_paged:
                # page lists of the workers' tiles, then a page-table window (attn_paged.hpp cb_pages)
                cbs.append(cb(30, work_grid, 1, ttnn.uint32, -(-(4 * LR * self.kv_max_n + 2048 + 64) // 64) * 64))

            # the attention CBs' placement order. tt-metal places a CB at the highest end among the allocators of exactly
            # its own core ranges (cb_layout), so each core of a CB carries what lies below it on its other cores as dead
            # space — interleaved, the tail carried the chunk workers' state CBs and the leader's (and an earlier split
            # cb_s lay under cb_p). The leader starts high (the logits' CB below the block), so the tail is filled up to
            # there before the CBs it shares with the leader. Groups: on the chunk workers, tail and leader; on the
            # leader and tail (prep_grid); on the workers (work_grid); each core set's own. The order is the candidate
            # (the tail filled by the biggest work_grid or tail-only CBs, 0 .. all of them) with the lowest CB top.
            def placement(d):
                on = [any(meets_grid(r, g) for r in d.core_ranges.ranges()) for g in (chunk_grid, tail_grid, lead_grid)]
                return {(1, 1, 1): 0, (0, 1, 1): 1, (1, 1, 0): 2, (0, 1, 0): 3}.get(tuple(int(x) for x in on), 4)

            block = cbs[attn_cbs0:]
            grp = [[d for d in block if placement(d) == r] for r in range(5)]

            ids = {id(d) for d in block}

            def top(order):  # (the attention cores' CB top: their CBs are the block's, above the leader's logits)
                return max(
                    (a + d.total_size for d, _, a in cb_places(cbs[:attn_cbs0] + order) if id(d) in ids), default=0
                )

            cands = []
            for fill_g in (2, 3):
                fill = sorted(grp[fill_g], key=lambda d: -d.total_size)
                for k in range(len(fill) + 1):
                    taken = {id(d) for d in fill[:k]}
                    rest = [[d for d in grp[r] if id(d) not in taken] for r in range(5)]
                    cands.append(fill[:k] + rest[0] + rest[1] + rest[2] + rest[3] + rest[4])
            cbs[attn_cbs0:] = min(cands, key=top)
            if groups > 1 and RING_AUTO:
                # row groups: the ring takes the streamers' L1 left between their other CBs and the lowest L1 buffer
                # (every L1 buffer takes the same offset on every core), less a margin; never more than the one-group
                # ring, never less than the estimate
                room = (l1_low_water(mesh) or 0) - cb_bytes_on(cbs[1:], [(c.x, c.y) for c in cores]) - RING_MARGIN
                ring_bytes = max(ring_bytes, min(ring_one, (room // lcm) * lcm))
                if ring_bytes < RING_MIN:
                    raise RuntimeError(
                        f"row groups={groups}: the streamers' L1 leaves a {ring_bytes} B weight ring (< {RING_MIN} B)"
                    )
                cbs[0] = ring_cb(ring_bytes)
                self.ring_bytes = ring_bytes
                logger.info(f"row groups: weight ring {ring_bytes} B (L1 room {room} B, one-group ring {ring_one} B)")
            # the hub needs free semaphore ids for its fabric connections (2 per connection, 2 or 4 connections): the
            # head-group one only on the heads, and on the hub only the ones mlp_hub.cpp owns
            hub_sems = (SEM_GATHER, SEM_FLAG, SEM_ADDR)
            sems = [
                ttnn.SemaphoreDescriptor(id=i, core_ranges=all_grid if i in hub_sems else nohub_grid, initial_value=0)
                for i in range(SEM_GROUP)
            ]
            sems.append(ttnn.SemaphoreDescriptor(id=SEM_GROUP, core_ranges=head_grid, initial_value=0))
            if self.hub_slots > 2:  # (O-1d: the streamers count parities 2 / 3 in the hub's second gather word)
                sems.append(ttnn.SemaphoreDescriptor(id=SEM_GATHER2, core_ranges=grid.merge(hub_grid), initial_value=0))
            if self.moe is not None:  # (tt-strata P1 R3: the MoE cores' activation arrivals)
                sems.append(ttnn.SemaphoreDescriptor(id=SEM_MOE, core_ranges=grid, initial_value=0))
            if self.moe_router:  # (slice 3: records in on the streamers; router lists in on the hub, before the fabric's ids are taken)
                sems.append(ttnn.SemaphoreDescriptor(id=SEM_ROUTE, core_ranges=grid, initial_value=0))
                sems.append(ttnn.SemaphoreDescriptor(id=SEM_ROUTE_HUB, core_ranges=hub_grid, initial_value=0))
                sems.append(ttnn.SemaphoreDescriptor(id=SEM_RPART, core_ranges=grid, initial_value=0))
                sems.append(ttnn.SemaphoreDescriptor(id=SEM_ROUTE_W, core_ranges=grid, initial_value=0))
            if QSA_INPLACE:  # (R4.2b: the selection's rounds, the O-2 ids — not with it; R4.3d: the leader's exchange count)
                assert not self.attn_pipe and groups == 1
                sems += [
                    ttnn.SemaphoreDescriptor(id=i, core_ranges=attn_grid, initial_value=0) for i in (SEM_m1, SEM_PART1, SEM_RADDR)
                ]
            if self.attn_pipe:  # (O-2: the odd iterations' row-max / partial counts)
                sems += [
                    ttnn.SemaphoreDescriptor(id=i, core_ranges=attn_grid, initial_value=0) for i in (SEM_m1, SEM_PART1)
                ]
            if groups > 1:
                sems.append(
                    ttnn.SemaphoreDescriptor(
                        id=SEM_RADDR, core_ranges=grid.merge(prep_grid).merge(head_grid), initial_value=0
                    )
                )

            # every kernel: multi-user rows mode (active_rows.hpp)
            # (row_tiles: batch x 32 tiles per row group in the mixers' row buffer, gdn_head_reader.cpp)
            common_named = [
                ("ts", int(timeline)),  # (P1 R7: the streamer kernels' timeline marks built in, streamer_common.hpp kTs)
                ("rows_mode", int(self.rows)),
                ("gdn_layers", self.n_gdn),
                ("groups", self.groups),
                ("row_tiles", row_w // TILE),
                ("o_tiles", d.gv // TILE),  # the streamers' o_in tiles per row group (gdn_head_writer.cpp)
                ("tok_pos_off", self.tok_pos_off),  # the rows' positions with row groups (active_rows.hpp)
                ("cand_stage", int(self.cand)),  # (P1 R6.1: the host sampler's lists on request, streamer_writer.cpp kCandStage)
                ("tok_ver_off", self.tok_ver_off),  # verify rows: per-row ring / slot / prev words (active_rows.hpp)
                ("vrows_r", R if self.vrows else 0),  # verify rows: rows per user (active_rows.hpp)
                ("sem_raddr", SEM_RADDR),
                ("attn_tails", self.attn_tails),  # (attn_common.hpp kTails)
                ("kv_v_tile", KV_TILE_BYTES[V_DT]),  # (attn_common.hpp kVTile: the V cache's tile, S0)
                ("kv_v_bfp2", int(V_BFP2)),  # (attn_common.hpp kVBfp2: the tail reader rounds new v rows, S0-9)
                ("kv_k_tile", KV_TILE_BYTES[K_DT]),  # (attn_common.hpp kKvTile: the K cache's tile, S0-8)
                ("qsa", int(QSA_INPLACE)),  # (attn_common.hpp kQsa: R4.1b, the demo's [V | K] rows in place)
                ("sem_sel", SEM_m1),  # (R4.2b: the selection's semaphores — the O-2 ids, unused without it; attn_common.hpp)
                ("sem_selw", SEM_PART1),
                # (R4.3d: chip-split scoring; its leader semaphore — the row-group id, unused at one group; the hub's QSA layers)
                ("qsa_cs", int(QSA_CHIPSPLIT)),
                ("qsa_ext", int(QSA_INPLACE and self.qsa_ext is not None)),  # (P1 R6: the demo's caches, attn_common.hpp kQsaExt)
                ("sem_selx", SEM_RADDR),
                ("attn_interval", interval),
                ("hub_bfp8", int(HUB_BFP8 and self.groups > 1)),  # (O-1c: bfp8 hub partials)
                ("gdn_out_sigmoid", int(GDN_OUT_SIGMOID)),  # tt-strata: the GDN output gate, sigmoid(z) for Flash-Next (gdn_head_compute.cpp)
                ("hub_res", int(self.hub_res)),  # (O-1c accuracy: the hub adds the residual, mlp_hub.cpp kHubRes)
                ("hub_slots", self.hub_slots),  # (O-1d, mlp_hub.cpp kSlots)
                ("fabric_ring", int(FABRIC_RING)),  # (O-1f, mlp_hub.cpp kRing)
                ("qsa_cs_probe", int(QSA_CS_PROBE)),  # (the R4.3d hang probe: bounded exchange waits, qsa_xchg.hpp probe_wait)
                ("hub_early", int(HUB_EARLY)),  # (O-1g, mlp_hub.cpp kEarly)
                # (O-1h, kNormFid: plain builds only — the verify rows keep HiFi4: db_verify random's worst rel 0.097 ->
                # 0.114 at HiFi2, past its tolerance)
                ("norm_fidelity", int(getattr(ttnn.MathFidelity, "HiFi4" if verify else NORM_FIDELITY).value)),
                ("router_fidelity", int(getattr(ttnn.MathFidelity, ROUTER_FIDELITY).value)),  # (R3 slice 3, kRouterFid)
                # (kProjHiFi: the fidelity, 0 = off; the entries it applies to: the bf8 ones)
                ("proj_fidelity", int(getattr(ttnn.MathFidelity, PROJ_FIDELITY).value) if PROJ_FIDELITY else 0),
                (
                    "proj_entries",
                    sum(
                        1 << e
                        for e, (_, dt, _) in enumerate(entries)
                        if dt == ttnn.bfloat8_b and (not PROJ_ENTRIES or PROJ_ENTRY_NAMES[e] in PROJ_ENTRIES.split(","))
                    ),
                ),
                ("sem_gather2", SEM_GATHER2),
                ("tok_x0", TOK_X0),
                ("attn_pipe", int(self.attn_pipe)),  # (attn_common.hpp kAttnPipe, O-2)
                ("lead_staged", int(ATTN_STAGED)),  # (attn_common.hpp kLeadStaged, O-2b)
                ("sem_m1", SEM_m1),
                ("sem_part1", SEM_PART1),
                ("kv_k_rot", int(K_BFP4)),  # (attn_common.hpp kKRot: q / k rotated by HAD after RoPE, S0-8)
                ("v_rot", int(V_ROT)),  # (attn_common.hpp kVRot, S0-9: the output rotated back before the gate)
                ("kv_k_rtn", int(K_BFP4 and K_RTN)),  # (kKRtn: the tail writer rounds the decode-written K rows)
                ("kv_k_patch", int(K_PATCH)),  # (kKPatch: ... re-encoding the packed row at the write-back)
                ("moe", int(self.moe is not None)),  # tt-strata P1 R3 (streamer_common.hpp kMoe)
                ("hc", int(self.hc is not None)),  # tt-strata P1 R2 (streamer_common.hpp kHc, mlp_hub.cpp)
                ("ple", int(self.ple is not None)),  # (R2 D3: the PLE, streamer_common.hpp kPle, mlp_hub.cpp)
                ("ple_debug", PLE_DEBUG if self.ple is not None else 0),  # (triage, streamer_common.hpp kPleDebug)
                ("hc_probe", HC_PROBE if B > 1 else 0),  # (R7.1 triage, streamer_common.hpp kHcProbe)
                ("hc_r0", int(self.hc_r0)),  # (R7.2: the MTP draft model's starting residual, streamer_common.hpp kHcR0)
                ("hc_fuse", int(self.hc_fuse is not None)),  # (R7.2 (1): its input fusion on device, kHcFuse, mlp_hub.cpp)
                ("feed_hc", int(self.feed_hc)),  # (R7.2 (1)(B): the MTP loop's hub feed, mlp_hub.cpp feed_hc)
                ("feed_h", int(self.feed_hc and self.hc_fuse is None)),  # (its main model's h to the draft, streamer_common.hpp kFeedH)
                ("ple_ext", int(self.feed_hc and self.ple is not None)),  # (its PLE e row from the host's buffer, kPleExt)
                *[(f"hc_dj_{k}", v) for k, v in zip(("kt", "sb", "pages", "page", "block"), (HC_DJ_KT, *block_geometry(HC_DJ_KT, PROJ_DT)))],
                ("moe_shared", int(self.moe_shared)),  # (slice 2: + the shared expert, kMoeShared)
                ("moe_router", int(self.moe_router)),  # (slice 3: the router on device, kMoeRouter)
                ("moe_rows", self.moe_rows),  # (R7.1(b): a verify of 2 rows routes each row, streamer_common.hpp / mlp_hub.cpp kMoeRows)
                ("sem_route", SEM_ROUTE),
                ("sem_route_hub", SEM_ROUTE_HUB),
                ("sem_rpart", SEM_RPART),
                ("sem_route_w", SEM_ROUTE_W),
                ("moe_inflight", MOE_INFLIGHT),
                ("moe_slice", int(MOE_SLICE)),
                ("moe_bank_priority", int(MOE_BANK_PRIORITY)),
                ("sem_moe", SEM_MOE),
            ]

            def kernel(src, core_ranges, ct, rt, config, named=(), defines=(), common=()):
                # (verify rows: the streamer's data-movement kernels built for size, see streamer_common.hpp — the
                # streamer core's kernels sit at the kernel config buffer's limit)
                defines = list(defines) + ([("RESIDENT_DM_OS", "1")] if self.vrows and src in DM_OS_KERNELS else [])
                # (tt-strata P1 R2: with hc the streamer kernels built for size, SIZE_OS_KERNELS)
                size_os = (
                    src in SIZE_OS_ONLY if SIZE_OS_ONLY is not None
                    else (SIZE_OS_ENV == "1" or (self.hc is not None and SIZE_OS_ENV != "0")) and src in SIZE_OS_KERNELS
                )
                defines = list(defines) + ([("RESIDENT_SIZE_OS", "1")] if size_os else [])
                # (P1 R7 (b): the chip-split threshold, qsa_xchg.hpp — the hub and the attention kernels alike)
                defines = list(defines) + qsa_cs_min_define()
                return ttnn.KernelDescriptor(
                    kernel_source=KDIR + src,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_ranges,
                    compile_time_args=ct,
                    named_compile_time_args=list(named) + common_named,
                    defines=defines,
                    runtime_args=rt,
                    common_runtime_args=list(common),
                    config=config,
                )

            dm = lambda proc, noc: ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc)
            NCRISC, BRISC = ttnn.DataMovementProcessor.RISCV_1, ttnn.DataMovementProcessor.RISCV_0
            NOC0, NOC1 = ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default

            def compute_cfg(fidelity, fp32, full_sync, unpack=None):
                c = ttnn.ComputeConfigDescriptor()
                c.math_fidelity = fidelity
                c.fp32_dest_acc_en = fp32
                c.dst_full_sync_en = full_sync
                if unpack is not None:
                    c.unpack_to_dest_mode = unpack
                return c

            streamer_unpack = None
            if self.moe_router or self.hc is not None:
                streamer_unpack = type(ttnn.ComputeConfigDescriptor().unpack_to_dest_mode)([ttnn.UnpackToDestMode.Default] * 64)
            if self.moe_router:  # (slice 3: a column owner's partner rows are copied to DEST in fp32, streamer_compute.cpp moe_router)
                streamer_unpack[CB_MOE_RPART] = ttnn.UnpackToDestMode.UnpackToDestFp32
            if self.hc is not None:  # (R2: R's fp32 views are copied to DEST in fp32, streamer_compute.cpp hc_write)
                streamer_unpack[40] = ttnn.UnpackToDestMode.UnpackToDestFp32
            if self.hc is not None and B > 1:  # (P1 R7 lever 3: the 2-row x_in's Rs_b pages, cb_hc_s 45, streamer_compute.cpp hc_xin_pass)
                streamer_unpack[45] = ttnn.UnpackToDestMode.UnpackToDestFp32
            streamer_compute = compute_cfg(ttnn.MathFidelity.HiFi4, True, True, streamer_unpack)
            head_unpack = type(ttnn.ComputeConfigDescriptor().unpack_to_dest_mode)([ttnn.UnpackToDestMode.Default] * 64)
            for i in CHUNK_FP32_CBS if self.gdn_chunk else HEAD_FP32_CBS:
                head_unpack[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            head_compute = compute_cfg(ttnn.MathFidelity.HiFi4, True, False, head_unpack)
            attn_compute = compute_cfg(ttnn.MathFidelity.HiFi4, True, True)
            work_compute = compute_cfg(ttnn.MathFidelity.HiFi2, True, False)

            entry_rt = []
            attn_ct = [self.n_attn, attn_copies, WORKERS, S, kv_block, heads_a, Dt, ROT // TILE]
            attn_ct += [
                SEM_ROWS,
                SEM_Q,
                SEM_m,
                SEM_M,
                SEM_PART,
                SEM_HEADS,
                f32_bits(EPS),
                SEM_ADDR,
                slots_per_node,
                banks,
                SEM_LOCAL,
                B,
                int(self.verify),
                int(ATTN_RR),
                int(ATTN_2NOC),
                self.attn_group,
            ]
            # attention worker reader / writer: paged KV (attn_paged.hpp)
            pg = self.kv_paged
            kv_named = [
                ("kv_paged", int(pg)),
                ("kv_tpb", self.kv_tpb if pg else 1),
                ("kv_max_n", self.kv_max_n if pg else 1),
                ("kv_copy_pages", self.kv_copy_pages if pg else 0),
                ("kv_pt_row_bytes", 4 * self.pt_cols if pg else 64),
            ]
            group = d.nv // d.nk
            kv_addrs = [sub["K"].buffer_address(), sub["V"].buffer_address()]
            tok_addr = sub["tok"].buffer_address()
            # GDN row runs per streamer: (first tile of its block, tiles, first head core, head cores), and the
            # row writes each head core gets per layer
            regions = []  # (first tile, end tile, first head core, head cores) of the GDN projection row
            for kh in range(d.nk):
                dests = (kh * group * G, group * G)
                regions += [(kh * 4, kh * 4 + 4, *dests), (d.gq // TILE + kh * 4, d.gq // TILE + kh * 4 + 4, *dests)]
            for hh in range(d.nv):
                dests = (hh * G, G)
                regions += [(2 * d.gq // TILE + hh * 4, 2 * d.gq // TILE + hh * 4 + 4, *dests)]
                regions += [(d.z0 // TILE + hh * 4, d.z0 // TILE + hh * 4 + 4, *dests)]
            regions.append((d.a0 // TILE, (d.b0 + d.nv - 1) // TILE + 1, 0, d.nv * G))
            runs, row_writes = [], [0] * len(heads)
            for i in range(S):
                bank, j = divmod(i, PER_BANK)
                nqg, qgf = nqg_split[j]
                b0 = bank * qg_bank + qgf
                mine = []
                for r0, r1, df, dn in regions:
                    lo, hi = max(r0, b0), min(r1, b0 + nqg)
                    if lo < hi:
                        mine.append([lo - b0, hi - lo, df, dn])
                        for hc in range(df, df + dn):
                            row_writes[hc] += 1
                runs.append(mine)
            mesh_pd = ttnn.MeshProgramDescriptor()
            for chip in range(n):
                coord = ttnn.MeshCoordinate(0, chip)
                ct = [
                    layers,
                    interval,
                    n,
                    S,
                    d.Ht,
                    d.It,
                    chip,
                    ring_bytes,
                    f32_bits(EPS),
                    f32_bits(1 / math.sqrt(HIDDEN_REAL)),  # tt-strata: the real width (zero-padded hidden, common.py)
                ]
                ct += [SEM_SLOTS, SEM_ACT, SEM_GATHER, SEM_HEADS, SEM_ROWS, ng_max, nd_max, nq_max, nv_max]
                ct += [d.conv_tiles, d.Ot, d.nv * G, int(lm_head)]
                for (Kt, _, _), (sb, pages, page, block) in zip(entries, geo):
                    ct += [Kt, sb, pages, page, block]
                ct += [
                    SEM_LOCAL,
                    B,
                    SEM_ADDR,
                    d.nv,
                    blk_tiles,
                    SEM_FLAG,
                    int(self.verify),
                    int(self.fc),
                    int(self.sample),
                ]
                rr, wr, cr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                peers = [v for p in sphys for v in (p.x, p.y)]
                head_xy = [v for p in head_p for v in (p.x, p.y)]
                for i, c in enumerate(cores):
                    bank, j = divmod(i, PER_BANK)
                    nqg, qgf = nqg_split[j]
                    nqa, qaf = nqa_split[j]
                    nd, dfirst = nd_split[j]
                    ng, gfirst = ng_split[j]
                    nvv, vfirst = nv_split[j]
                    v0 = (bank * v_bank + vfirst) * TILE
                    counts = [nd if self.fc else nqg, nqa, nd, 2 * ng, nd, nvv]
                    moe_rr, moe_wr, moe_cr = [], [], []
                    if self.moe is not None:  # tt-strata P1 R3: the MoE core of each bank (j = 0) and its ring role
                        m_ = self.moe
                        role = m_["ring_order"].index(bank)
                        nxt = m_["ring_order"][role + 1] if role % 2 == 0 else bank
                        addrs = [a for t01, t2 in zip(m_["w01"], m_["w2"]) for a in (t01.buffer_address(), t2.buffer_address())]
                        if self.moe_shared:
                            addrs.append(m_["shared"].buffer_address())
                        # core codes: 1 the bank's MoE core (j 0), 2 a shared core (slice 2: j 1 of roles 0..4), 3 a router core (slice 3,
                        # the TP router, fn_moe.router_unit_of: j 2 / j 3 of every role = unit 2 role + j - 2 of this chip's column tile
                        # unit // 4, K quarter unit % 4, its owner the quarter-0 unit (role 2 t, j 2); j 1 of role MOE_GATE_ROLE: the gate's
                        # K quarter `chip`), 0 none
                        code = 1 if j == 0 else (2 if self.moe_shared and j == 1 and role < MOE_SHARED_COLS else 0)
                        r_kind, r_val, r_k0, r_owner = 0, 0, 0, (0, 0)
                        if self.moe_router and (j >= 2 or (j == 1 and role == MOE_GATE_ROLE)):
                            code = 3
                            if j >= 2:
                                t_, q_ = divmod(2 * role + j - 2, 4)
                                r_kind, r_val, r_k0 = (1, t_, 0) if q_ == 0 else (2, q_, 20 * q_)
                                o_ = sphys[m_["ring_order"][2 * t_] * PER_BANK + 2]
                                r_owner = (o_.x, o_.y)
                            else:
                                r_kind, r_k0 = 3, 20 * chip
                        recs_addr = m_["records"].buffer_address() if m_.get("records") is not None else 0
                        moe_rr = [code, role, nxt, recs_addr, len(m_["w01"])] + addrs
                        if self.moe_router:  # (the router stream's address, this core's slot in it: 0 / 1 / 2 = the gate)
                            moe_rr += [m_["router"].buffer_address(), (j - 2 if j >= 2 else 2) if code == 3 else 0]
                            # (the bank's cores j1..j3, whose sem_moe the MoE core counts on: kMoeBankPriority)
                            moe_rr += [v for jj in (1, 2, 3) for v in (sphys[bank * PER_BANK + jj].x, sphys[bank * PER_BANK + jj].y)]
                        moe_cr = [code, role, 10 * role] + ([r_k0, int(r_kind == 1)] if self.moe_router else [])
                        moe_wr = [code, role, (80 + 2 * bank) if j == 3 else 0, 10 * role]
                        for r_ in range(len(m_["ring_order"])):
                            p_ = sphys[m_["ring_order"][r_] * PER_BANK]
                            moe_wr += [p_.x, p_.y, moe_act_offset(r_, role)]
                        if self.moe_router:
                            moe_wr += [r_kind, r_val, self.moe_lists_t.buffer_address(), *r_owner]
                    hc_rr, hc_wr, hc_cr = [], [], []
                    if self.hc is not None:  # tt-strata P1 R2: the streamer's HC roles (streamer_reader/writer/compute.cpp kHc)
                        units = [u for u in range(HC_UNITS) if hc_unit_streamer(u) == i]
                        assert units == self.hc_cols[0][bank][j] and len(units) <= 2
                        slots = [hc_unit_slot(*hc_dj_units()[u][1:], B) for u in units]  # (the writer's slot tiles; compute's branch)
                        uw = sum(sl_ << (8 * k) for k, sl_ in enumerate(slots))
                        up_j = i - HC_UP0 if i >= HC_UP0 else 0xFFFFFFFF
                        ss_ = next((b + 1 for b in range(4) if hc_ss_streamer(b) == i), 0)  # (an ss streamer: its branch + 1)
                        (djt, djs, djc), (upt, ups, upc) = self.hc_w
                        dump_ = self.hc_dump.buffer_address() if self.hc_dump is not None and i == HC_DUMP_CORE else 0
                        hc_cr = [uw, len(units), ss_, up_j]
                        hc_wr = [uw, len(units), ss_, up_j, int(i == HC_ZERO_CORE), dump_]
                        hc_rr = [len(units), djt.buffer_address(), djs, djc]
                        # (the up entry's 4 one-block columns read as 2 columns of the DJ entry's 2 blocks: streamer_reader.cpp hc_stream)
                        hc_rr += [len(self.hc_cols[1][bank][j]) // 2, upt.buffer_address(), ups, upc]
                        hc_rr += [self.hc_gamma.buffer_address(), up_j]
                        hc_rr += [len(self.hc["grs"]), len(self.hc["grs"]) if lm_head else 0]  # (layer copies, the final mixer's copy)
                        if self.ple is not None:  # (R2 D3: streamer_reader / writer / compute.cpp kPle)
                            pb, pt = ple_k_split()[i]
                            assert self.ple_cols[bank][j] == [HC_SLICE * pb + t_ for t_ in pt] + ([80 + up_j] if up_j != 0xFFFFFFFF else [])
                            hc_cr += [pb | (pt[0] << 8) | (len(pt) << 16)]
                            hc_wr += [self.ple_ring_t.buffer_address(), (PLE_SEG0 + i % 8) * 64 + 16 * (i // 8)]
                            hc_rr += [len(self.ple_cols[bank][j]), self.ple_wt.buffer_address(), 0, 1]
                            hc_rr += [self.ple_w_t.buffer_address(), self.ple_c_t.buffer_address(), self.ple_ring_t.buffer_address(), i]
                        if self.ple is not None and self.feed_hc:  # (R7.2 (1)(B): the PLE e row's buffer, kPleExt)
                            hc_rr += [self.ple_t.buffer_address()]
                        if self.feed_hc and self.hc_fuse is None:  # (R7.2 (1)(B): streamer FEED_H_CORE writes h to the draft, kFeedH)
                            hc_wr += [self.feed_peer.buffer_address() if i == FEED_H_CORE else 0]
                        if self.hc_fuse is not None:  # (R7.2 (1): the fusion units, streamer_reader / writer / compute.cpp kHcFuse)
                            ft = hc_fuse_tiles(i)
                            fw_ = sum(t_ << (8 * k) for k, t_ in enumerate(ft)) | (len(ft) << 24)
                            hc_cr += [fw_]
                            hc_wr += [fw_]
                            hc_rr += [4 * len(ft), self.hc_fuse_t.buffer_address(), 0, 1]
                    ent = []
                    for cnt, (t, stride, copies) in zip(counts, self.w_entries):
                        ent += [cnt if t is not None else 0, t.buffer_address() if t is not None else 0, stride, copies]
                    rr[c.x][c.y] = (
                        [bank, i & 0x3, j, PER_BANK]
                        + ent
                        + [
                            taps_t.buffer_address(),
                            sub["hist"].buffer_address(),
                            i * gdn_copies,
                            gdn_copies,
                            tok_addr,
                            ts_addr,
                            max(0, min(nqg, d.conv_tiles - (bank * qg_bank + qgf))),
                        ]
                        + moe_rr
                        + hc_rr
                    )
                    n_conv = max(0, min(nqg, d.conv_tiles - (bank * qg_bank + qgf)))
                    wr[c.x][c.y] = (
                        [ng, bank * it_bank + gfirst, nd, bank * ht_bank + dfirst, hub_p.x, hub_p.y]
                        + [int(i == 0), 0]
                        + [nqg, bank * qg_bank + qgf, nqa, bank * qa_bank + qaf, rows_addr, n_conv]
                        + [sub["hist"].buffer_address(), i * gdn_copies, gdn_copies, tok_addr]
                        + head_xy
                        + [lead_p.x, lead_p.y, tail_p.x, tail_p.y]
                        + [v for p in tail2_p for v in (p.x, p.y)]
                        + peers
                        + [ts_addr]
                        + [(sub["argmax"].buffer_address() if groups == 1 else 1) if lm_head else 0]
                        + [max(0, min(nvv * TILE, d.vocab_chip - v0)), chip * d.vocab_chip + v0, i]
                        + [len(runs[i])]
                        + [v for r in runs[i] for v in r]
                        + moe_wr
                        + hc_wr
                    )
                    cr[c.x][c.y] = [ng, nd, bank * ht_bank + dfirst, nqg, nqa, n_conv, nvv, ts_addr] + moe_cr + hc_cr

                hub_args = [
                    sub["x"].buffer_address(),
                    *[ttnn.get_global_semaphore_address(s) for s in self.ccl_sems],
                    0,
                ] + rect_cover(mesh, cores)
                # (R2, hc: 6 rounds a layer: DJ, gather, y of the mixer, then of the MLP; the last y goes to the streamers for the final
                # write)
                rounds = (6 * layers + (2 if lm_head else 0) + (1 if self.ple is not None else 0) + (4 if self.hc_fuse is not None else 0)
                          if self.hc is not None else 2 * layers + int(self.fc))  # (R7.2 (1): + the fusion's 4)
                hub_ct = [n, chip, HIDDEN * 2 * B, packet_bytes, rounds, S, SEM_GATHER, SEM_SLOTS]
                hub_ct += [SEM_FLAG, int(lm_head or self.hc is not None), 1, 1, SEM_ADDR]
                hub_ct += [int(self.feed), sts[0].max_pos, self.tok_words * 4, self.rope_off, 3 * 2048]
                feed_kind = (2 if self.fc or self.hc_fuse is not None else 1) if self.feed and verify and not self.rows else 0
                # (the peer's rope offset: R7.2 (1)(B) the draft model's (h_0..h_3, E) after the main model's, its (x0, e) after the draft's)
                peer_vecs = (5 if feed_kind == 1 else 2) if self.feed_hc else (1 if self.fc else 2)
                hub_ct += [feed_kind, TOK_X0 + peer_vecs * d.Ht * 64 * B, HIDDEN * 2, int(self.sample)]
                # taps: the hub round holding x after the tap's decoder layer
                # (R2, hc: the taps name their hub round, 6 l + 0 .. 5: DJ_attn, x_in_attn, y_attn, DJ_mlp, x_in_mlp, y_mlp)
                rounds_of = [r if self.hc is not None else 2 * r + 1 + int(self.fc) for r, _ in self.taps]
                hub_ct += [len(self.taps)] + (rounds_of + [0xFFFFFFFF] * 5)[:5] + [d.Ht]
                hub_ct += [self.hub_links, HUB_MC_NOCS]
                if self.feed:
                    hub_args += [
                        sub["argmax"].buffer_address() if groups == 1 else 0,
                        self.cand_t.buffer_address(),
                        *[ttnn.get_global_semaphore_address(s) for s in self.feed_sems],
                        tok_addr,
                        self.embed.buffer_address(),
                        self.rope_t.buffer_address(),
                        sub["out"].buffer_address() if feed_out is None else feed_out[0].buffer_address() + feed_out[1],
                        sub["params"].buffer_address(),
                    ]
                    if feed_kind:
                        hub_args.append(self.feed_peer.buffer_address())
                hub_args += [t.buffer_address() for _, t in self.taps]
                hub_args.append(self.hub_ts_t.buffer_address() if self.hub_ts_t is not None else 0)
                if self.moe_router:  # (slice 3, mlp_hub.cpp route_phase: before the fabric's args)
                    hub_args += [self.moe_rec_t.buffer_address(), self.moe_lists_t.buffer_address()]
                if QSA_CHIPSPLIT:  # (R4.3d, mlp_hub.cpp qsa_phase: its buffer, the leader's NOC x, y, receive area, the token state)
                    hub_args += [
                        self.qsa_x_t.buffer_address(),
                        lead_p.x,
                        lead_p.y,
                        self.qsa_sel_lead_t.buffer_address() + 4 * QSA_SELX,
                        tok_addr,
                    ]
                hub_rt = ttnn.RuntimeArgs()
                hub_rt[hub.x][hub.y] = hub_args

                # GDN heads
                hr, hw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                gdn_io_ts = self.gdn_io_ts_t.buffer_address() if getattr(self, "gdn_io_ts_t", None) is not None else 0
                for hc, c in enumerate(heads):
                    hh, gi = divmod(hc, G)
                    nu = B // G
                    # (the core's rows: u0 .. u0 + nu of every group; verify rows: all of group gi, u0 = gi, nu = B)
                    u0_arg, nu_arg = (gi, B) if self.vrows else (gi * nu, nu)
                    kh = hh // group
                    a_col, b_col = d.a0 + hh, d.b0 + hh
                    gates = []
                    for wg in w["gdn"] or [None]:
                        cw = wg["chips"][chip] if wg else None
                        gates += [
                            f32_bits(float(cw["dt"][hh])) if cw else 0,
                            f32_bits(float(cw["neg_a"][hh])) if cw else 0,
                        ]
                    hr[c.x][c.y] = (
                        [
                            rows_addr,
                            sub["state"].buffer_address(),
                            norm_t.buffer_address(),
                            kh * 4,
                            d.gq // TILE + kh * 4,
                            2 * d.gq // TILE + hh * 4,
                            d.z0 // TILE + hh * 4,
                            a_col // TILE,
                            a_col % TILE,
                            b_col // TILE,
                            b_col % TILE,
                            hh,
                        ]
                        + gates
                        + [gdn_io_ts, u0_arg, nu_arg, row_writes[hc], tok_addr]
                    )
                    col = head_p[hh * G]
                    hw[c.x][c.y] = (
                        [sub["state"].buffer_address(), o_in_addr, hh]
                        + peers
                        + [gdn_io_ts, u0_arg, nu_arg, G, col.x, col.y, tok_addr]
                    )
                head_ct = [4, 4, self.n_gdn, gdn_copies, S]
                # (runtime arg 0: the debug per-step timeline, 0 = off)
                head_compute_rt = ttnn.RuntimeArgs()
                for c in heads:
                    head_compute_rt[c.x][c.y] = [self.gdn_ts_t.buffer_address() if self.gdn_ts_t is not None else 0]
                head_compute_ct = [d.nk, d.nv, 4, 4, group, f32_bits(DK**-0.5), f32_bits(1e-6), f32_bits(1e-6)]
                head_compute_ct += [f32_bits(1.0 / DV), self.n_gdn * (1 if self.gdn_chunk else B // G), R]

                # attention cores
                parent = {}
                for g_i, grp in enumerate(groups_):
                    parent[grp[0]] = (lead_p, g_i)
                    for k, w_i in enumerate(grp[1:]):
                        parent[w_i] = (wphys[grp[0]], k)
                kids = {grp[0]: grp[1:] for grp in groups_}
                ar, aw, ac = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                # (R4.2a: the attention workers' per-layer timeline, kernels/attn_common.hpp kTsW; 0 = off)
                qsa_ts = self.qsa_ts_t.buffer_address() if self.qsa_ts_t is not None else 0
                for w_i, c in enumerate(workers):
                    is_tail = w_i >= WORKERS - self.attn_tails
                    role = 2 + (WORKERS - 1 - w_i) if is_tail else 1  # (kTails: 2 the last worker, 3 the one before)
                    ch = kids.get(w_i, [])
                    pp, slot = parent[w_i]
                    ar[c.x][c.y] = (
                        [role, w_i]
                        + kv_addrs
                        + [kv_stride, len(ch), qsa_ts, tok_addr, self.rope_off]
                        + ([rows_addr, kw_t.buffer_address()] if is_tail else [])
                        + ([sub["pt"].buffer_address()] if self.kv_paged else [])
                        + (  # (R4.1b-2: args 11 ..)
                            [self.ring_t.buffer_address(), self.comp_t.buffer_address(), self.qsa_T, ikw_t.buffer_address()]
                            if is_tail and QSA_INPLACE
                            else []
                        )
                        # (R4.2a: a chunk worker's compressed cache, T at args 9, 10)
                        + ([self.comp_t.buffer_address(), self.qsa_T] if not is_tail and QSA_INPLACE else [])
                        # (R4.2c: the workers' receive buffer — the block list — a chunk worker's arg 11, the tail's 15)
                        + ([self.qsa_sel_w_t.buffer_address()] if QSA_INPLACE else [])
                        + ([chip] if QSA_CHIPSPLIT else [])  # (R4.3d: this chip — a chunk worker's arg 12, the tail's 16)
                        + ([lead_p.x, lead_p.y] if is_tail and groups > 1 else [])  # (the leader's row buffer)
                    )
                    aw[c.x][c.y] = (
                        [role, w_i, lead_p.x, lead_p.y, m_slots_t.buffer_address(), pp.x, pp.y, slot, len(ch)]
                        + [v for k in ch for v in (wphys[k].x, wphys[k].y)]
                        + [qsa_ts]
                        + (kv_addrs + [kv_stride, tok_addr] if is_tail else [])
                        + ([v for k in range(WORKERS - 1) for v in (wphys[k].x, wphys[k].y)] if is_tail else [])
                        + (  # (R4.1b-2)
                            [self.ring_t.buffer_address(), self.comp_t.buffer_address(), self.qsa_T] if is_tail and QSA_INPLACE else []
                        )
                        # (R4.2a: the block scores' debug buffer; a chunk worker's with T)
                        + ([self.qsa_scores_t.buffer_address() if self.qsa_scores_t is not None else 0] if QSA_INPLACE else [])
                        + ([self.qsa_T] if QSA_INPLACE and not is_tail else [])
                        # (R4.2b: the leader's selection buffer, the workers' receive buffer; P1 R7 (c): every slot's NOC x | y << 16,
                        # slot w = worker w — the round-2 pieces go to their slots by NOC write, attn_common.hpp kSelBufRd)
                        + (
                            [self.qsa_sel_lead_t.buffer_address(), self.qsa_sel_w_t.buffer_address()]
                            + [p.x | (p.y << 16) for p in wphys]
                            if QSA_INPLACE
                            else []
                        )
                    )
                    ac[c.x][c.y] = [role, len(ch)]
                # (P1 R6: the demo's caches — per copy its KV rows, compressed keys, raw-key ring; attn_common.hpp qsa_ext_*)
                qsa_common = (
                    [t.buffer_address() for kv_c, _, _ in self.qsa_ext for t in (kv_c,)]
                    + [comp_c.buffer_address() for _, comp_c, _ in self.qsa_ext]
                    + [ring_c.buffer_address() for _, _, ring_c in self.qsa_ext]
                    if QSA_INPLACE and self.qsa_ext is not None
                    else []
                )
                lr, lw, lc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                lr[leader.x][leader.y] = [rows_addr, len(groups_), 0, tok_addr, self.rope_off]
                lr[leader.x][leader.y].append(qw_t.buffer_address())
                if QSA_INPLACE:  # (R4.2a: the leader's (1 + w_iq), arg 6)
                    lr[leader.x][leader.y].append(iqw_t.buffer_address())
                w0p, w1p = wphys[0], wphys[-1]
                lw[leader.x][leader.y] = (
                    [q_t.buffer_address(), M_t.buffer_address(), m_slots_t.buffer_address(), WORKERS]
                    + [w0p.x, w0p.y, w1p.x, w1p.y, o_in_addr]
                    + peers
                    + [len(groups_)]
                    + [v for grp in groups_ for v in (wphys[grp[0]].x, wphys[grp[0]].y)]
                    + [self.attn_ts_t.buffer_address() if self.attn_ts_t is not None else 0, tok_addr]
                    + [v for p in tail2_p for v in (p.x, p.y)]  # (kTails: the second tail core)
                    + (  # (R4.2b: its selection buffer, the workers' receive buffer, the list's debug buffer)
                        [
                            self.qsa_sel_lead_t.buffer_address(),
                            self.qsa_sel_w_t.buffer_address(),
                            self.qsa_list_t.buffer_address() if self.qsa_list_t is not None else 0,
                        ]
                        if QSA_INPLACE
                        else []
                    )
                    # (R4.3d: this chip, its hub's NOC x, y and exchange buffer)
                    + ([chip, hub_p.x, hub_p.y, self.qsa_x_t.buffer_address()] if QSA_CHIPSPLIT else [])
                )
                lc[leader.x][leader.y] = [len(groups_)]

                kernels = [
                    kernel("streamer_reader.cpp", grid, ct, rr, dm(NCRISC, NOC0)),
                    kernel("streamer_writer.cpp", grid, ct, wr, dm(BRISC, NOC1),
                           defines=[("SAMPLING_TOP_K", str(CAND_K))] if self.cand else (),
                           common=[self.cand_stage_t.buffer_address(), self.cand_dram_t.buffer_address()] if self.cand else ()),
                    kernel("streamer_compute.cpp", grid, ct, cr, streamer_compute),
                    kernel("mlp_hub.cpp", hub_grid, hub_ct, hub_rt, dm(BRISC, NOC0)),
                    kernel(
                        "hub_compute.cpp",
                        hub_grid,
                        [n, x_views, rounds],  # (row groups: rounds x the active groups, from the hub)
                        ttnn.RuntimeArgs(),
                        streamer_compute,
                    ),
                ]
                if self.n_gdn:
                    kernels += [
                        kernel(
                            "gdn_chunk_reader.cpp" if self.gdn_chunk else "gdn_head_reader.cpp",
                            head_grid,
                            head_ct + [SEM_ROWS, d.nv, SEM_LOCAL, B, int(self.verify), SEM_ADDR],
                            hr,
                            # (row groups: the head writers' state write-backs (8 x 64 KB per core and layer at 32
                            # users) on NOC1, the readers on NOC0 — on NOC0 the write-backs ran at half the rate)
                            dm(NCRISC, NOC0 if groups > 1 and not self.gdn_chunk else NOC1),
                        ),
                        kernel(
                            "gdn_chunk_writer.cpp" if self.gdn_chunk else "gdn_head_writer.cpp",
                            head_grid,
                            head_ct + [SEM_HEADS, d.nv, SEM_LOCAL, B, SEM_GROUP, int(self.verify), SEM_ADDR],
                            hw,
                            dm(BRISC, NOC1 if groups > 1 and not self.gdn_chunk else NOC0),
                        ),
                        kernel(
                            "gdn_chunk_compute.cpp" if self.gdn_chunk else "gdn_head_compute.cpp",
                            head_grid,
                            head_compute_ct,
                            head_compute_rt,
                            head_compute,
                        ),
                    ]
                if self.n_attn:
                    kernels += [
                        kernel("attn_worker_reader.cpp", work_grid, attn_ct, ar, dm(NCRISC, NOC1), kv_named, common=qsa_common),
                        # (P1 R7 (c): RESIDENT_QSA_SEL_TS=1 adds the selection rounds' marks, words 11 .. 13 — r2_check qsa_timeline)
                        kernel("attn_worker_writer.cpp", work_grid, attn_ct, aw, dm(BRISC, NOC0), kv_named, common=qsa_common,
                               defines=dbg_define("RESIDENT_QSA_SEL_TS")),
                        # (each binary with its own role's code only: ATTN_CHUNK_CORE / ATTN_TAIL_CORE)
                        # (O-2 bisect switches: RESIDENT_DBG_CHUNK_SEQ / _TAIL_SEQ run that role's users unoverlapped)
                        kernel(
                            "attn_worker_compute.cpp",
                            chunk_grid,
                            attn_ct,
                            ac,
                            work_compute,
                            defines=[("ATTN_CHUNK_CORE", "1")] + dbg_define("RESIDENT_DBG_CHUNK_SEQ"),
                        ),
                        kernel(
                            "attn_worker_compute.cpp",
                            tail_grid,
                            attn_ct,
                            ac,
                            attn_compute,
                            defines=[("ATTN_TAIL_CORE", "1")] + dbg_define("RESIDENT_DBG_TAIL_SEQ"),
                        ),
                        kernel("attn_leader_reader.cpp", lead_grid, attn_ct, lr, dm(NCRISC, NOC1)),
                        kernel("attn_leader_writer.cpp", lead_grid, attn_ct, lw, dm(BRISC, NOC0)),
                        kernel("attn_leader_compute.cpp", lead_grid, attn_ct, lc, attn_compute),
                    ]
                program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
                self._cb_top = max(getattr(self, "_cb_top", 0), cb_extent(cbs))  # (TraceL1Guard)
                args = program.kernels[3].runtime_args[hub.x][hub.y]
                for link in range(self.hub_links):  # (mlp_hub.cpp links: a (fwd, bwd) set per link)
                    # (O-1f ring: the ends' wrap-around neighbours too)
                    for nb in ((chip + 1) % n, (chip - 1) % n) if FABRIC_RING and n > 2 else (chip + 1, chip - 1):
                        if 0 <= nb < n:
                            me = mesh.get_fabric_node_id(coord)
                            args.append(1)
                            args.extend(
                                ttnn.setup_fabric_connection(  # tt-strata: mesh first on v0.83 (ttnn-nanobind/fabric.cpp:151-178)
                                    mesh, me, mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, nb)), link, program, hub
                                )
                            )
                        else:
                            args.append(0)
                mesh_pd[ttnn.MeshCoordinateRange(coord, coord)] = program
            io = (
                [sub["x"]]
                + ([self.o_in_t] if self.o_in_t is not None else [])
                + ([rows_t] if rows_t is not None else [])
                + [q_t, M_t, m_slots_t, one_t, mean_t]
                + ([had_t] if had_t is not None else [])
            )
            io += [taps_t, sub["hist"], sub["state"], norm_t, qw_t, kw_t, sub["K"]]
            io += ([] if sub["V"] is sub["K"] else [sub["V"]]) + [sub["tok"]]  # (R4.1b: one [V | K] tensor)
            io += [self.ring_t, self.comp_t, ikw_t, iqw_t] if QSA_INPLACE else []  # (R4.1b-2, R4.2a)
            io += [t for set_ in (self.qsa_ext or []) for t in set_] if QSA_INPLACE else []  # (P1 R6: the demo's caches)
            io += [t for t in (self.qsa_scores_t, self.qsa_list_t) if t is not None] if QSA_INPLACE else []  # (R4.2a / b debug)
            io += self._keep
            if lm_head:
                io += [sub["logits"]] + ([sub["argmax"]] if sub["argmax"] is not None else [])
            if self.kv_paged:
                io.append(sub["pt"])
            if self.moe is not None:  # (tt-strata P1 R3: the experts the kernels read in place, the records)
                io += list(self.moe["w01"]) + list(self.moe["w2"])
                io += [self.moe["records"]] if self.moe.get("records") is not None else []
                io += [self.moe["shared"]] if self.moe_shared else []
                io += [self.moe["router"], self.moe_rec_t, self.moe_lists_t] if self.moe_router else []
            if self.feed:
                io += [self.cand_t, self.rope_t, sub["out"], sub["params"], self.embed]
                if self.feed_peer is not None:
                    io.append(self.feed_peer)
                if self.ple_t is not None:
                    io.append(self.ple_t)
                if feed_out is not None:  # (R7.2 (1)(B): the main model's out, this hub's record after its own)
                    io.append(feed_out[0])
            if timeline:
                io += [self.ts_t, self.hub_ts_t]
            io += [t for _, t in self.taps]
            if self.hc is not None:  # (tt-strata P1 R2: the gamma tiles, the R dump; the HC weights are in _keep)
                io += [self.hc_gamma] + ([self.hc_dump] if self.hc_dump is not None else [])
            # (an aliased scratch is the logits buffer's range: the program holds that tensor)
            io = [x.host if isinstance(x, _L1Alias) else x for x in io]
            return mesh_pd, io

        built = [build(sub) for sub in subs]
        self.subs = subs
        self.mesh_pds = [m for m, _ in built]
        self.ios = [io for _, io in built]
        self.mesh_pd, self.io = built[0]
        self.nv_split, self.v_bank = nv_split, v_bank
        if self.kv_paged:
            self.set_page_table(self.block_tables)
        sems = self.ccl_sems + (self.feed_sems if self.feed else [])
        self.l1_addrs += [ttnn.get_global_semaphore_address(g) for g in sems]
        self.l1_report += [("global_semaphore", ttnn.get_global_semaphore_address(g), 16, 0) for g in sems]
        _LIVE_MODELS.add(self)

    def ple_ring(self):
        """(R2 D3) the PLE's conv ring [9, 4, HIDDEN_REAL] (slot = position mod 9): every chip's views, the chip slices concatenated"""
        assert self.ple is not None
        t = ttnn.to_torch(self.ple_ring_t, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()
        slots = PLE_RING if self.batch == 1 else PLE_RING_VERIFY
        t = t.reshape(self.d.n, slots, 4, 1024)[..., : HC_SLICE * TILE]
        return t.permute(1, 2, 0, 3).reshape(slots, 4, self.d.n * HC_SLICE * TILE)

    def hc_r(self):
        """(tt-strata P1 R2, hc dump) R after every half-layer's write of the last step: [2 layers + 1, 4, HIDDEN_REAL] fp32 (row 0:
        the step start, R_b = x0; row h: after the write of half-layer h - 1's y). Chip c's dump page holds its 4 views of R_b[640 c :
        640 c + 640], in the views' linear order (1 x 32 tile k = its 32 hidden elements)."""
        assert self.hc_dump is not None, "hc['dump'] was off"
        t = ttnn.to_torch(self.hc_dump, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()
        B, rv = self.batch, hc_rv(self.batch)
        t = t.reshape(self.d.n, 2 * self.layers + 1, 4, rv * 1024)[..., : HC_SLICE * TILE * B]
        if B > 1:  # (R7.1(a): nr-row tiny tiles -> [row u] per chip; returned [halves, B, 4, HIDDEN_REAL])
            t = t.reshape(self.d.n, 2 * self.layers + 1, 4, HC_SLICE, 2, B, 16).permute(1, 5, 2, 0, 3, 4, 6)
            return t.reshape(2 * self.layers + 1, B, 4, self.d.n * HC_SLICE * TILE)
        return t.permute(1, 2, 0, 3).reshape(2 * self.layers + 1, 4, self.d.n * HC_SLICE * TILE)

    @staticmethod
    def tok_tensor(mesh, d, batch, fc=False, vectors=None):
        """a zero token state tensor for a model of `batch` rows (fc: the MTP draft model). vectors (P1 R7.2 (1)(B), Flash-Next's MTP
        loop): its hidden vectors — 2 the main model's (x0, the PLE's e), 5 the draft model's (h_0..h_3, E) — and with QSA in place the
        block starts' rope tiles too (the model's tok_words)"""
        if vectors is not None:
            words = (TOK_X0 + vectors * d.Ht * 64 * batch + 3 * 2048 * batch * (2 if QSA_INPLACE else 1)) // 4
        else:
            words = (TOK_X0 + (2 if fc else 1) * d.Ht * 64 * batch + 3 * 2048 * batch) // 4
        return ttnn.from_torch(
            torch.zeros(1, words, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def token_words(self, x0, pos, ring=None, slot=0, words=None, prev=None, ple_e=None, r0=None):
        """(R7.2 (1)(B)) token_state's bytes as numpy uint16 (one launch, no sub-batches): what a hub-fed step should find in the token state"""
        if self.gdn_chunk:
            words = {**(words or {}), TOK_PREV: 0xFFFFFFFF if prev is None else int(prev)}
        return self._token_words(x0, pos, ring, slot, words, None, False, ple_e, r0)

    def token_state(self, x0, pos, ring=None, slot=0, words=None, prev=None, active=None, preserve=False, ple_e=None, r0=None):
        """host tensor of the token state: x0 [HIDDEN] at pos, or per user x0 [users, HIDDEN] at positions pos
        (a list); ring is the conv ring step (default: the position, batch 1). With sub-batches, one host
        tensor per sub-batch. Verify: rows [t, draft] at [p, p + 1]; after a step at ring k and slot s the
        next one continues from row 0 at ring k + 1, slot s, or from row 1 at ring k + 2, slot s ^ 1.
        Verify of R > 2 rows: rows [t, d_1 .. d_R-1] at [p .. p + R - 1]; the next step continues from row a
        (a drafts accepted) at ring k + 1 + a, slot (s + a) % R; with the chunked GDN (gdn_chunk) it gets prev = a
        instead of a slot (None: the state is the committed one, the first step after a reset or handoff).
        Rows mode: active (per user, default all) says which users run the step (an inactive user's x0 and
        position are written as 0); preserve: the inactive users hold live state (a masked launch beside them, e.g.
        a new user's first token), see kernels/active_rows.hpp. A launch with no active user changes no slot's
        state only with preserve set (without it every row's conv history is rewritten)."""
        if self.n_sub > 1:
            x0 = x0.reshape(self.users, HIDDEN)
            B = self.batch
            act = [True] * self.users if active is None else list(active)
            return [
                self._token_state(
                    x0[k * B : (k + 1) * B],
                    pos[k * B : (k + 1) * B],
                    ring,
                    active=act[k * B : (k + 1) * B],
                    preserve=preserve,
                )
                for k in range(self.n_sub)
            ]
        if self.gdn_chunk:
            words = {**(words or {}), TOK_PREV: 0xFFFFFFFF if prev is None else int(prev)}
        return self._token_state(x0, pos, ring, slot, words, active, preserve, ple_e=ple_e, r0=r0)

    def ple_host(self, ple_e):
        """(P1 R7.2 (1)(B), ple_ext) the host tensor of the rows' PLE e rows [B, <= HIDDEN] for write_ple: the token state's second
        vector's bytes"""
        B = self.launch_rows
        e = torch.zeros(B, HIDDEN)
        pe = ple_e.float().reshape(-1, ple_e.shape[-1])
        e[: pe.shape[0], : pe.shape[1]] = pe
        words = np.zeros(HIDDEN * B, dtype=np.uint16)
        words[:] = bf16_bits(tiny_order(e))
        t = torch.from_numpy(words.view(np.int32).copy()).reshape(1, -1)
        return ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))

    def write_ple(self, host):
        """(R7.2 (1)(B)) the next step's PLE e rows (ple_host's tensor) into the model's own buffer: the MTP loop's one small write a step"""
        ttnn.copy_host_to_device_tensor(host, self.ple_t)

    def token_state_rows(self, rows, preserve=False):
        """rows mode: the host token state of one launch from its active rows, rows = {row: (x0 [HIDDEN], pos)}
        (the launch's other rows inactive); preserve: see token_state"""
        assert self.rows and len(rows) > 0
        LR = self.launch_rows
        x0, pos = torch.zeros(LR, HIDDEN), [0] * LR
        for u, (v, p) in rows.items():
            x0[u], pos[u] = v.reshape(-1).float(), int(p)
        return self._token_state(x0, pos, None, active=[u in rows for u in range(LR)], preserve=preserve)

    def token_state_vrows(self, x0, pos, ring, slot, prev=None, active=None):
        """verify rows: the host token state of a step of every user's R rows. Per user g (row group g): x0 [R, HIDDEN]
        (x0: [users, R, HIDDEN]; users = groups x 8 / R), its row 0's position pos[g] (row r at pos[g] + r), its conv ring step ring[g] and
        GDN slot slot[g] (after a step at (k, s) with a drafts accepted the next continues at k + 1 + a, (s + a) % R),
        prev[g] the previous step's accepted drafts (None: none, the committed state; the chunked GDN's word, kept
        for it), active[g] (default all): an inactive user's rows do not run."""
        assert self.vrows
        U, R, LR = self.vusers, self.R, self.launch_rows
        act = [True] * U if active is None else [bool(a) for a in active]
        prev = [None] * U if prev is None else list(prev)
        x0 = x0.reshape(LR, HIDDEN)
        rows_pos = [int(pos[g]) + r for g in range(U) for r in range(R)]
        words, base = {}, self.tok_ver_off // 4
        for row in range(LR):
            g = row // R
            words[base + row] = int(ring[g])
            words[base + 32 + row] = int(slot[g]) % R
            words[base + 64 + row] = 0xFFFFFFFF if prev[g] is None else int(prev[g])
        return self._token_state(x0, rows_pos, None, extra=words, active=[act[r // R] for r in range(LR)])

    def out_tensor(self, launch=0):
        """the device out tensor of a launch's fed tokens (rows mode: 4 words per row, see fed_token)"""
        return self.subs[launch]["out"]

    def row_order(self):
        """rows mode: the order to fill a launch's rows in. Core g of a GDN value head runs rows g B / G .. (g + 1) B / G
        one after another, so the i-th user goes to row (i % G) B / G + i // G: consecutive users on different head
        cores (G = 2: 0, 4, 1, 5, ...). A user's tokens are the same in any row; only the step time changes.
        Row groups: group 0's rows first, in that order, then group 1's (row gr * batch + r)."""
        B, G = self.batch, self.head_groups
        return [gr * B + (i % G) * (B // G) + i // G for gr in range(self.groups) for i in range(B)]

    def clear_slot(self, s):
        """rows mode: zero slot s's GDN states and its row of the conv histories (a request's state before its first
        token, what a prefill of no tokens hands off), every other slot untouched; its KV needs nothing (a step reads
        positions below its own only). On device: the prefill handoff kernel copies a zero buffer into the slot's
        state pages, hist_scatter writes zeros into its history row."""
        assert self.rows
        k, r = divmod(s, self.launch_rows)  # (row groups: row r = gr * batch + u of the launch)
        gr, u = divmod(r, self.batch)
        sub, d, mesh, n, B, LR = self.subs[k], self.d, self.mesh, self.d.n, self.batch, self.launch_rows
        pdir = f"{PKG_DIR}/prefill/kernels/"
        rows, cols, _ = self.hist_index()
        K, G = len(rows), self._gdn_copies
        core = ttnn.CoreCoord(0, 0)
        one_core = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        if not hasattr(self, "_clear"):
            dram, rep = ttnn.DRAM_MEMORY_CONFIG, ttnn.ReplicateTensorToMesh(mesh)
            self._clear = dict(
                sem=ttnn.create_global_semaphore(mesh, one_core, 0),
                state=ttnn.from_torch(
                    torch.zeros(16 * TILE, TILE),
                    dtype=ttnn.float32,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    memory_config=dram,
                    mesh_mapper=rep,
                ),
                hist=ttnn.from_torch(
                    torch.zeros(G * (CONV_K - 1) * K, TILE),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=mesh,
                    memory_config=dram,
                    mesh_mapper=rep,
                ),
            )
        zs, zh, sem = self._clear["state"], self._clear["hist"], self._clear["sem"]
        # GDN states: per (copy, head) the slot's 16 pages, chip-local kind-0 jobs (kernels/handoff.cpp)
        c, h = torch.meshgrid(torch.arange(G), torch.arange(d.nv), indexing="ij")
        jobs = torch.zeros(n, G * d.nv, 16, dtype=torch.int64)
        jobs[:, :, 1], jobs[:, :, 3], jobs[:, :, 5] = zs.buffer_address(), 4096, sub["state"].buffer_address()
        jobs[:, :, 6], jobs[:, :, 7] = (((c * d.nv + h) * LR + r) * 16).reshape(-1), 16
        jobs[:, :, 0] = torch.arange(n)[:, None]
        table = (jobs & 0xFFFFFFFF).numpy().astype(np.uint32).view(np.int32)
        jobs_t = ttnn.from_torch(
            torch.from_numpy(table.reshape(n * G * d.nv, 16).copy()),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        cb = lambda idx, total, page: ttnn.CBDescriptor(
            total_size=total,
            core_ranges=one_core,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=page)],
        )
        state_pd = ttnn.MeshProgramDescriptor()
        for chip in range(n):
            rt = ttnn.RuntimeArgs()
            # (then no fabric connections: every job is chip-local)
            rt[core.x][core.y] = [
                jobs_t.buffer_address(),
                G * d.nv,
                chip,
                ttnn.get_global_semaphore_address(sem),
                0,
            ] + [
                0,
                0,
            ]
            kern = ttnn.KernelDescriptor(
                kernel_source=pdir + "handoff.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=one_core,
                compile_time_args=[],
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default
                ),
            )
            coord = ttnn.MeshCoordinate(0, chip)
            state_pd[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
                kernels=[kern], semaphores=[], cbs=[cb(0, 8 * 4096, 4096), cb(1, 64 * 64, 64)]
            )
        ttnn.generic_op([jobs_t, zs, sub["state"]], state_pd)
        # conv history: zeros into row u of every (streamer, copy) row (prefill/kernels/hist_scatter.cpp)
        tiles = (cols[::TILE] // TILE).tolist()
        rt = ttnn.RuntimeArgs()
        # (row groups: group gr's history rows follow the S x copies rows of the groups before it)
        pairs = [v for i in range(K) for v in (int(rows[i]) + gr * self._S, tiles[i])]
        rt[core.x][core.y] = [zh.buffer_address(), sub["hist"].buffer_address(), 0, G] + pairs + [u]
        hist_kern = ttnn.KernelDescriptor(
            kernel_source=pdir + "hist_scatter.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=one_core,
            compile_time_args=[K, G, B, CONV_K - 1, self._blk * TILE * B, CONV_K - 1, 1, 0, 0],
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default
            ),
        )
        hist_pd = ttnn.MeshProgramDescriptor()
        hist_pd[
            ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, n - 1))
        ] = ttnn.ProgramDescriptor(kernels=[hist_kern], semaphores=[], cbs=[cb(0, K * 64, 64)])
        ttnn.generic_op([zh, sub["hist"]], hist_pd)
        ttnn.synchronize_device(mesh)
        ttnn.deallocate(jobs_t)

    # ---- slot snapshots (Strata S1 / S3): a slot's GDN states and conv history <-> device staging tensors
    def _page_copy(self, copies):
        """device DRAM -> DRAM page copies on every chip (prefill/kernels/handoff.cpp kind-0 jobs, chip-local):
        copies = [(src tensor, src page, dst tensor, dst page, pages[, page bytes])], pages of 4 KB (fp32 tiles) by
        default; a KV pool page (one position tile of K or V, 8 bf8 tiles) is KV_ROW B"""
        n, mesh, K = self.d.n, self.mesh, SNAP_COPY_CORES
        cores = [ttnn.CoreCoord(k, 0) for k in range(K)]
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        banks = self.d.banks
        table, most, tensors = page_jobs(copies, n, K, banks)
        jobs_t = ttnn.from_torch(
            torch.from_numpy(table.reshape(n * K * most, 16).copy()),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        cb = lambda idx, total, page: ttnn.CBDescriptor(  # noqa: E731
            total_size=total,
            core_ranges=grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=page)],
        )
        pd = ttnn.MeshProgramDescriptor()
        for chip in range(n):
            rt = ttnn.RuntimeArgs()
            for k, c in enumerate(cores):
                n_k = len(range(k, len(copies), K))
                base = jobs_t.buffer_address() + (k * most // banks) * 64
                rt[c.x][c.y] = [base, n_k, chip, self._snap_sem_addr(), 0, 0, 0]
            kern = ttnn.KernelDescriptor(
                kernel_source=f"{PKG_DIR}/prefill/kernels/handoff.cpp",
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=grid,
                compile_time_args=[],
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default
                ),
            )
            coord = ttnn.MeshCoordinate(0, chip)
            pd[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
                kernels=[kern], semaphores=[], cbs=[cb(0, 8 * 4096, 4096), cb(1, 64 * 64, 64)]
            )
        ttnn.generic_op([jobs_t] + tensors, pd)
        ttnn.synchronize_device(mesh)
        ttnn.deallocate(jobs_t)

    def _snap_sem_addr(self):
        if not hasattr(self, "_snap_sem"):
            cores = [ttnn.CoreCoord(k, 0) for k in range(SNAP_COPY_CORES)]
            grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
            self._snap_sem = ttnn.create_global_semaphore(self.mesh, grid, 0)
        return ttnn.get_global_semaphore_address(self._snap_sem)

    def _hist_row(self, s, compact, gather):
        """slot s's row of every conv history <-> the compact tensor (hist_scatter.cpp one target row; gather: history
        -> compact, else compact -> history)"""
        k, r = divmod(s, self.launch_rows)
        gr, u = divmod(r, self.batch)
        sub, n, B = self.subs[k], self.d.n, self.batch
        rows, cols, _ = self.hist_index()
        K, G = len(rows), self._gdn_copies
        core = ttnn.CoreCoord(0, 0)
        one_core = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        tiles = (cols[::TILE] // TILE).tolist()
        rt = ttnn.RuntimeArgs()
        pairs = [v for i in range(K) for v in (int(rows[i]) + gr * self._S, tiles[i])]
        rt[core.x][core.y] = [compact.buffer_address(), sub["hist"].buffer_address(), 0, G] + pairs + [u]
        kern = ttnn.KernelDescriptor(
            kernel_source=f"{PKG_DIR}/prefill/kernels/hist_scatter.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=one_core,
            compile_time_args=[K, G, B, CONV_K - 1, self._blk * TILE * B, CONV_K - 1, 1, int(gather), 0],
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default
            ),
        )
        cbd = ttnn.CBDescriptor(
            total_size=K * 64 + 64 * B,
            core_ranges=one_core,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=64)],
        )
        pd = ttnn.MeshProgramDescriptor()
        pd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, n - 1))] = ttnn.ProgramDescriptor(
            kernels=[kern], semaphores=[], cbs=[cbd]
        )
        ttnn.generic_op([compact, sub["hist"]], pd)
        ttnn.synchronize_device(self.mesh)

    def _kv_page_runs(self, table, n_tiles):
        """(pool page, tile, run length) runs of the first n_tiles position tiles through a block table (paged KV;
        a block's tiles are consecutive pages)"""
        tpb, runs = self.kv_tpb, []
        for t0 in range(0, n_tiles, tpb):
            runs.append((int(table[t0 // tpb]) * tpb, t0, min(tpb, n_tiles - t0)))
        return runs

    def _kv_piece_copies(self, table, t0, nt, staging, staging_v, save):
        """page copies between the pools' pages of position tiles t0 .. t0 + nt - 1 (every attention copy) and one piece
        of staging (page c * nt + t - t0): K's in `staging` (KV_ROW B pages), V's in `staging_v` (V_ROW B)"""
        out, C, tpb = [], self._attn_copies, self.kv_tpb
        runs, t = [], t0
        while t < t0 + nt:  # (runs inside one block: a block's tiles are consecutive pages)
            k = min(tpb - t % tpb, t0 + nt - t)
            runs.append((int(table[t // tpb]) * tpb + t % tpb, t - t0, k))
            t += k
        for pool, stg, row in ((self.K_t, staging, KV_ROW), (self.V_t, staging_v, V_ROW)):
            for c in range(C):
                for page, i, cnt in runs:
                    pp, sp = c * self.kv_copy_pages + page, c * nt + i
                    out.append((pool, pp, stg, sp, cnt, row) if save else (stg, sp, pool, pp, cnt, row))
        return out

    def _kv_piece_tiles(self):
        """position tiles per KV staging piece: at most SNAP_PIECE_MB of staging a chip at a time (a long prompt's whole
        KV staged at once needs ~1.1 GB a chip at 250K; batch-dflash2 has ~45 MB free next to its two builds)"""
        per_tile = self._attn_copies * (KV_ROW + V_ROW)
        return max(1, int(SNAP_PIECE_MB * 1e6) // per_tile)

    def _kv_copies(self, table, n_tiles, staging, staging_v, save):
        """page copies between the pools' pages of the first n_tiles tiles (every attention copy) and the staging
        tensors: K's in `staging` (page c * n_tiles + t, KV_ROW B), V's in `staging_v` (V_ROW B pages: S0's format)"""
        out, C = [], self._attn_copies
        for pool, stg, row in ((self.K_t, staging, KV_ROW), (self.V_t, staging_v, V_ROW)):
            for c in range(C):
                for page, t, cnt in self._kv_page_runs(table, n_tiles):
                    pp, sp = c * self.kv_copy_pages + page, c * n_tiles + t
                    out.append((pool, pp, stg, sp, cnt, row) if save else (stg, sp, pool, pp, cnt, row))
        return out

    def snapshot_slot(self, s, n_tokens=0, table=None, parent=None):
        """rows mode: slot s's recurrent state as device staging tensors {state: its GDN states (per chip copies x
        heads x 16 fp32 tiles), hist: its conv history row (per chip copies x 3 x K compact 64 B pages)} and, with
        n_tokens (paged KV), {kv / kvv: its K / V pages of positions < n_tokens (per chip attention copies x tiles
        pages of KV_ROW / V_ROW B)} — restore_slot puts them into any slot (a prefix cache entry / a swapped-out
        user, Strata S1 / S3). parent: a host snapshot whose KV the pool still holds below its own length (the entry the
        slot was restored from / stored at): its whole pieces from tile 0 are taken as they are (the same objects) and
        only the tiles past them read from the pool (Strata (나))"""
        assert self.rows
        d, mesh, G = self.d, self.mesh, self._gdn_copies
        k, r = divmod(s, self.launch_rows)
        K = len(self.hist_index()[0])
        # (staging allocated on device, no upload: every byte is written by the copies below; per chip its own shard)
        dram = ttnn.DRAM_MEMORY_CONFIG
        state = ttnn.empty([G * d.nv * 16 * TILE, TILE], ttnn.float32, ttnn.TILE_LAYOUT, mesh, dram)
        hist = ttnn.empty([G * (CONV_K - 1) * K, TILE], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, dram)
        LR, sub = self.launch_rows, self.subs[k]
        self._page_copy(
            [
                (sub["state"], ((c * d.nv + h) * LR + r) * 16, state, (c * d.nv + h) * 16, 16)
                for c in range(G)
                for h in range(d.nv)
            ]
        )
        self._hist_row(s, hist, gather=True)
        snap = dict(state=state, hist=hist, n_tokens=0)
        if n_tokens:
            # (the KV straight to host, piece by piece: kv_host [(first tile, tiles, K piece, V piece)] — a piece's
            # staging is allocated, filled, read and freed before the next)
            assert self.kv_paged
            tbl = self.block_tables[s] if table is None else table
            nt = -(-n_tokens // TILE)
            pieces, t_from = self._parent_pieces(parent, nt)
            snap.update(kv_host=pieces + self._kv_to_host(tbl, t_from, nt), n_tokens=n_tokens)
        return snap

    @staticmethod
    def _parent_pieces(parent, n_tiles):
        """(Strata) the KV pieces of host snapshot `parent` that hold whole tiles of its own consumed positions below
        n_tiles, contiguous from tile 0 -> (those pieces, the first tile they do not cover)"""
        if parent is None or "kv_host" not in parent:
            return [], 0
        lim = min(int(parent.get("n_tokens", 0)) // TILE, n_tiles)
        pieces, t = [], 0
        for p in sorted(parent["kv_host"], key=lambda p: p[0]):
            if p[0] != t or p[0] + p[1] > lim:
                break
            pieces.append(p)
            t += p[1]
        return pieces, t

    def snapshot_nbytes(self, n_tokens=0, parent=None):
        """(Strata (나)) the host bytes snapshot_to_host(snapshot_slot(s, n_tokens, parent=parent)) builds — entry_from
        the same — known before it is built (every chip's shard): the GDN states, the conv history row, and the K / V
        pages of the position tiles past the parent's pieces (those it takes as they are)"""
        G, K = self._gdn_copies, len(self.hist_index()[0])
        nb = G * self.d.nv * 16 * TILE * TILE * 4 + G * (CONV_K - 1) * K * TILE * 2
        if n_tokens:
            nt = -(-int(n_tokens) // TILE)
            nb += self._attn_copies * (nt - self._parent_pieces(parent, nt)[1]) * (KV_ROW + V_ROW)
        return self.mesh.get_num_devices() * nb

    def _kv_to_host(self, tbl, t_from, n_tiles):
        """the pool's K / V pages of position tiles t_from .. n_tiles - 1 through block table tbl as host pieces
        [(first tile, tiles, K piece, V piece)], SNAP_PIECE_MB of staging a chip at a time"""
        dram, mesh = ttnn.DRAM_MEMORY_CONFIG, self.mesh
        P, C, pieces = self._kv_piece_tiles(), self._attn_copies, []
        for t0 in range(t_from, n_tiles, P):
            nt = min(P, n_tiles - t0)
            kv = ttnn.empty([C * nt, KV_ROW // 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, dram)
            kvv = ttnn.empty([C * nt, V_ROW // 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, dram)
            self._page_copy(self._kv_piece_copies(tbl, t0, nt, kv, kvv, save=True))
            pieces.append((t0, nt, ttnn.from_device(kv), ttnn.from_device(kvv)))
            ttnn.deallocate(kv)
            ttnn.deallocate(kvv)
        return pieces

    def snapshot_state(self, s):
        """(Strata S4) slot s's recurrent state alone (GDN states + conv history row, no KV) as device staging tensors —
        taken while a user decodes, at a position a later entry_from() completes with the KV"""
        return self.snapshot_slot(s)

    def entry_from(self, state_host, table, n_tokens, parent=None):
        """(Strata S4) a host snapshot of n_tokens consumed tokens (restore_slot's format) from a host snapshot_state /
        vrows_snapshot taken at n_tokens and the pool's KV of positions < n_tokens through block table `table`; a
        parent host snapshot of a shorter prefix whose KV bytes the pool holds (the entry the slot was restored from /
        stored at) gives its pieces as they are, only the positions past it are read from the pool"""
        assert self.rows and self.kv_paged and n_tokens % TILE == 0
        pieces, t_from = self._parent_pieces(parent, n_tokens // TILE)
        pieces = pieces + self._kv_to_host(table, t_from, n_tokens // TILE)
        return dict(n_tokens=n_tokens, state=state_host["state"], hist=state_host["hist"], kv_host=pieces)

    def restore_slot(self, s, snap, table=None):
        """rows mode: a snapshot_slot result into slot s (its GDN states and conv history row, and the snapshot's KV
        pages into slot s's own blocks — set its block table first; other slots untouched)"""
        assert self.rows
        d, G = self.d, self._gdn_copies
        k, r = divmod(s, self.launch_rows)
        LR, sub = self.launch_rows, self.subs[k]
        self._page_copy(
            [
                (snap["state"], (c * d.nv + h) * 16, sub["state"], ((c * d.nv + h) * LR + r) * 16, 16)
                for c in range(G)
                for h in range(d.nv)
            ]
        )
        self._hist_row(s, snap["hist"], gather=False)
        if snap.get("n_tokens"):
            tbl = self.block_tables[s] if table is None else table
            if "kv_host" in snap:  # (piece by piece from host: a piece's staging uploaded, copied, freed)
                for t0, nt, hk, hv in snap["kv_host"]:
                    kv = ttnn.to_device(hk, self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    kvv = ttnn.to_device(hv, self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    self._page_copy(self._kv_piece_copies(tbl, t0, nt, kv, kvv, save=False))
                    ttnn.deallocate(kv)
                    ttnn.deallocate(kvv)
            else:
                n_tiles = -(-snap["n_tokens"] // TILE)
                self._page_copy(self._kv_copies(tbl, n_tiles, snap["kv"], snap["kvv"], save=False))

    def _hist_one(self, gr, row, hslot, compact, cslot, cstride, gather):
        """one conv-history slot of one row of every (streamer, copy) row <-> compact slot cslot of a snapshot
        (hist_scatter.cpp, one target row, remap): group gr's tile row `row`, history slot hslot (verify rows: a block
        of the ring), compact pages ((g * cstride + cslot) * K + k)"""
        sub, n, b = self.subs[0], self.d.n, self.batch
        rows, cols, _ = self.hist_index()
        K, G = len(rows), self._gdn_copies
        slots = 16 // self.R if self.vrows else CONV_K - 1
        core = ttnn.CoreCoord(0, 0)
        one_core = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        tiles = (cols[::TILE] // TILE).tolist()
        rt = ttnn.RuntimeArgs()
        pairs = [v for i in range(K) for v in (int(rows[i]) + gr * self._S, tiles[i])]
        rt[core.x][core.y] = (
            [compact.buffer_address(), sub["hist"].buffer_address(), 0, G]
            + pairs
            + [
                row,
                hslot,
                cstride,
                cslot,
            ]
        )
        kern = ttnn.KernelDescriptor(
            kernel_source=f"{PKG_DIR}/prefill/kernels/hist_scatter.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=one_core,
            compile_time_args=[K, G, b, slots, self._blk * TILE * b, 1, 1, int(gather), 1],
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default
            ),
        )
        cbd = ttnn.CBDescriptor(
            total_size=K * 64 + 64 * b,
            core_ranges=one_core,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=64)],
        )
        pd = ttnn.MeshProgramDescriptor()
        pd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, n - 1))] = ttnn.ProgramDescriptor(
            kernels=[kern], semaphores=[], cbs=[cbd]
        )
        ttnn.generic_op([compact, sub["hist"]], pd)
        ttnn.synchronize_device(self.mesh)

    def vrows_snapshot(self, u, ring, slot):
        """verify rows (DB3 phase 2): user u's committed recurrent state in snapshot_slot's format (a plain rows build's
        restore_slot takes it): its GDN states of slot `slot` (row u R + slot) and its conv history's 3 newest inputs,
        age j (0 = oldest) from ring slot (ring + j) % 16 (block // R, tile row u R % batch + slot % R). ring / slot:
        the user's next step's (after its last commit)"""
        assert self.vrows
        d, mesh, G, R = self.d, self.mesh, self._gdn_copies, self.R
        gr, base = divmod(u * R, self.batch)
        K = len(self.hist_index()[0])
        dram = ttnn.DRAM_MEMORY_CONFIG
        state = ttnn.empty([G * d.nv * 16 * TILE, TILE], ttnn.float32, ttnn.TILE_LAYOUT, mesh, dram)
        hist = ttnn.empty([G * (CONV_K - 1) * K, TILE], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, dram)
        LR, sub, r = self.launch_rows, self.subs[0], u * R + slot % R
        self._page_copy(
            [
                (sub["state"], ((c * d.nv + h) * LR + r) * 16, state, (c * d.nv + h) * 16, 16)
                for c in range(G)
                for h in range(d.nv)
            ]
        )
        for j in range(CONV_K - 1):
            s = (ring + j) % 16
            self._hist_one(gr, base + s % R, s // R, hist, j, CONV_K - 1, gather=True)
        return dict(state=state, hist=hist, n_tokens=0)

    def vrows_restore(self, u, snap):
        """verify rows (DB3 phase 2): a snapshot_slot / vrows_snapshot result into user u at ring 0, slot 0 (its next
        step: token_state_vrows with ring 0, slot 0, prev None): GDN states into row u R, history age j into ring slot
        j (block j // R, tile row u R % batch + j % R)"""
        assert self.vrows
        d, G, R = self.d, self._gdn_copies, self.R
        gr, base = divmod(u * R, self.batch)
        LR, sub, r = self.launch_rows, self.subs[0], u * R
        self._page_copy(
            [
                (snap["state"], (c * d.nv + h) * 16, sub["state"], ((c * d.nv + h) * LR + r) * 16, 16)
                for c in range(G)
                for h in range(d.nv)
            ]
        )
        for j in range(CONV_K - 1):
            self._hist_one(gr, base + j % R, j // R, snap["hist"], j, CONV_K - 1, gather=False)

    SNAP_TENSORS = ("state", "hist", "kv", "kvv")

    def snapshot_to_host(self, snap):
        """a snapshot's staging tensors to host memory (ttnn host tensors, one shard per chip), the device copies freed
        — the host tier of a prefix cache entry / a swapped-out user (Strata S1 / S3)"""
        out = {"n_tokens": snap.get("n_tokens", 0)}
        if "kv_host" in snap:  # (already on host, in pieces)
            out["kv_host"] = snap["kv_host"]
        for k in self.SNAP_TENSORS:
            if k in snap:
                out[k] = ttnn.from_device(snap[k])
                ttnn.deallocate(snap[k])
        return out

    def snapshot_from_host(self, host):
        """a snapshot_to_host result back into device staging tensors (for restore_slot)"""
        snap = {"n_tokens": host.get("n_tokens", 0)}
        if "kv_host" in host:  # (uploaded piece by piece by restore_slot)
            snap["kv_host"] = host["kv_host"]
        for k in self.SNAP_TENSORS:
            if k in host:
                snap[k] = ttnn.to_device(host[k], self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return snap

    def _token_state(self, x0, pos, ring, slot=0, extra=None, active=None, preserve=False, ple_e=None, r0=None):
        words = self._token_words(x0, pos, ring, slot, extra, active, preserve, ple_e, r0)
        t = torch.from_numpy(words.view(np.int32).copy()).reshape(1, -1)
        return ttnn.from_torch(
            t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)
        )

    def _token_words(self, x0, pos, ring, slot=0, extra=None, active=None, preserve=False, ple_e=None, r0=None):
        """the token state's bytes as bf16 / half words (numpy uint16), _token_state's (R7.2 (1)(B): the fed loop's check compares the
        hubs' writes with them)"""
        B = self.launch_rows
        x0 = x0.reshape(B, -1)
        pos = [pos] if B == 1 and not isinstance(pos, (list, tuple)) else list(pos)
        assert len(pos) == B and (ring is not None or B == 1 or self.rows)
        ring = (0 if self.rows else pos[0]) if ring is None else ring
        if self.rows:
            active = [True] * B if active is None else [bool(a) for a in active]
            assert len(active) == B
            x0 = torch.where(torch.tensor(active)[:, None], x0.float(), torch.zeros(()))
            pos = [p if a else 0 for p, a in zip(pos, active)]
            extra = dict(extra or {})
            extra[TOK_ACTIVE] = sum(1 << u for u, a in enumerate(active) if a)
            extra[TOK_PRESERVE] = int(preserve)
            ring = 0
        else:
            assert active is None and not preserve, "active / preserve: rows mode"
        words = np.zeros(self.tok_words * 2, dtype=np.uint16)
        # (row groups: the positions in their region, the head's words 1 .. batch unused)
        for i, v in enumerate([ring] + (pos if self.groups == 1 else [])):
            words[2 * i], words[2 * i + 1] = v & 0xFFFF, v >> 16
        if self.groups > 1:
            p0 = self.tok_pos_off // 2
            for i, v in enumerate(pos):
                words[p0 + 2 * i], words[p0 + 2 * i + 1] = v & 0xFFFF, v >> 16
        if self.verify:
            words[2 * (TOK_SLOT if self.R == 2 else TOK_SLOT_ROWS)] = slot
        for i, v in (extra or {}).items():  # further head words (the MTP feed's, see mlp_hub.cpp)
            words[2 * i], words[2 * i + 1] = v & 0xFFFF, v >> 16
        b = self.batch  # (row groups: x0 of group gr after group gr - 1's, each in its batch x 32 tiles)
        x0_dev = torch.cat([tiny_order(x0[g * b : (g + 1) * b]) for g in range(self.groups)])
        words[TOK_X0 // 2 : TOK_X0 // 2 + x0.numel()] = bf16_bits(x0_dev)
        if self.hc_r0:  # (R7.2, the draft model: r0 [B, 4, <= HIDDEN] the starting residual, branch b as vector b at TOK_X0 + b Ht tiles)
            # (R7.2 (1), hc fuse: r0 [B, 5, <= HIDDEN] the fusion's inputs, h_0..h_3 then E)
            assert r0 is not None, "the draft model's step starts from r0"
            nvec = 5 if self.hc_fuse is not None else 4
            r0 = r0.float().reshape(B, nvec, -1)
            for bb in range(nvec):
                v = torch.zeros(B, HIDDEN)
                v[:, : r0.shape[-1]] = r0[:, bb]
                o = (TOK_X0 + bb * self.d.Ht * 64 * B) // 2
                words[o : o + HIDDEN * B] = bf16_bits(tiny_order(v))
        if self.ple is not None:  # (R2 D3: the PLE's e row after x0, zero-padded to HIDDEN; the host looks it up for the step's token)
            e = torch.zeros(B, HIDDEN)
            if ple_e is not None:
                pe = ple_e.float().reshape(-1, ple_e.shape[-1])
                e[: pe.shape[0], : pe.shape[1]] = pe
            e0 = (TOK_X0 + self.d.Ht * 64 * B) // 2
            words[e0 : e0 + HIDDEN * B] = bf16_bits(tiny_order(e))
        r0 = self.rope_off // 2
        if not hasattr(self, "_rope"):
            # every position's compact entry, built once (expanding one costs microseconds)
            self._rope = rope_compact(self._max_pos)
        words[r0 : r0 + 3 * 1024 * B] = rope_expand(self._rope[pos]).reshape(-1)
        if QSA_INPLACE:  # (R4.1b-2: the open block's start, for its compressed key; R7.1(b2): each row's)
            if self.verify and QSA_CHIPSPLIT and (pos[-1] + 1) // QRATIO > QSA_CS_MIN_BLOCKS:
                # (R7.1(b2)(ii): the hub runs one exchange a QSA layer and takes row 0's position (mlp_hub.cpp qsa_phase); a verify
                # selects per row, from the last row's switch — the chip-split for a verify is (b2)(iii))
                raise NotImplementedError(f"R7.1(b2): a verify step with the chip-split (more than {QSA_CS_MIN_BLOCKS} complete blocks) at {pos}")
            words[r0 + 3 * 1024 * B : r0 + 3 * 1024 * 2 * B] = rope_expand(self._rope[[p - p % QRATIO for p in pos]]).reshape(-1)
        return words

    def hist_index(self):
        """(streamer row, element in the row's 32 x 32 slot, conv column of the chip's q | k | v columns) of
        every conv history element; the same on every chip (batch 1 layout)"""
        d, S = self.d, self._S
        if not hasattr(self, "_hist_map"):
            # (streamer, block tile) -> conv tile of the chip's q | k | v columns, for the conv tiles only
            rows, tiles, convs = [], [], []
            for i in range(S):
                bank, j = divmod(i, PER_BANK)
                cnt, first = self._nqg_split[j]
                for t in range(cnt):
                    g = bank * self._qg_bank + first + t
                    if g < d.conv_tiles:
                        rows.append(i)
                        tiles.append(t)
                        convs.append(g)
            e = torch.arange(TILE)
            self._hist_map = (
                torch.tensor(rows),
                (torch.tensor(tiles)[:, None] * TILE + e).reshape(-1),
                (torch.tensor(convs)[:, None] * TILE + e).reshape(-1),
            )
        return self._hist_map

    def _hist_host(self, sts, ring=None):
        """conv histories of the users' states as the hist tensor: per (streamer, GDN copy) row, 3 slots of
        32 batch x 32 tiles; the ring slot of age a (0 = oldest) at ring step s is (s * uses + a) % 3 (see
        conv_step in streamer_common.hpp; ring: by default the position at batch 1, else 0)"""
        sts = sts if isinstance(sts, (list, tuple)) else [sts]
        if self.vrows and len(sts) == self.launch_rows:
            # verify rows: group g's users' rings (each user's histories at its ring step; ring: per user or one for
            # all) after the S x copies rows of the groups before it; sts holds each user's State once per row
            b, n, R = self.batch, self.d.n, self.R
            upg = b // R
            rings = list(ring) if isinstance(ring, (list, tuple)) else [ring or 0] * self.vusers
            per = [
                self._hist_host_group(
                    [sts[(g * upg + k) * R] for k in range(upg)], rings[g * upg : (g + 1) * upg]
                ).reshape(n, self._S * self._gdn_copies, -1)
                for g in range(self.groups)
            ]
            return torch.cat(per, dim=1).reshape(n * self.groups * self._S * self._gdn_copies, -1)
        if self.R > 2:
            return self._hist_host_rows(sts[0], ring or 0)
        if self.groups > 1 and len(sts) == self.launch_rows:
            # row groups: group gr's rows (its batch x 32 tiles) after the S x copies rows of the groups before it
            b, n = self.batch, self.d.n
            per = [
                self._hist_host(sts[g * b : (g + 1) * b], ring).reshape(n, self._S * self._gdn_copies, -1)
                for g in range(self.groups)
            ]
            return torch.cat(per, dim=1).reshape(n * self.groups * self._S * self._gdn_copies, -1)
        B = len(sts)
        if ring is None:
            ring = sts[0].pos if B == 1 else 0
        d, n, S, copies, blk = self.d, self.d.n, self._S, self._gdn_copies, self._blk * TILE * B
        rows, cols, src = self.hist_index()
        hist = torch.zeros(n, S * copies, (4 if self.verify else CONV_K - 1) * blk)
        rep_rows = rows.repeat_interleave(TILE)
        if self.verify:
            # pair slots (see streamer_common.hpp): T(ring + j) = (h_j, h_j+1), row 1 of the third unused
            for c in range(min(len(sts[0].hist), copies)):
                h = torch.stack(sts[0].hist[c])  # [n, 3, conv_ch]
                for j in range(CONV_K - 1):
                    for u in range(2):
                        if j + u < CONV_K - 1:
                            at = tiny_index(cols, u, B)
                            hist[:, rep_rows * copies + c, (ring + j) % 4 * blk + at] = h[:, j + u, src]
            return hist.reshape(n * S * copies, -1)
        for u, st in enumerate(sts):
            at = tiny_index(cols, u, B)
            for c in range(min(len(st.hist), copies)):
                uses = (self.n_gdn - c + copies - 1) // copies
                h = torch.stack(st.hist[c])  # [n, 3, conv_ch]
                for age in range(CONV_K - 1):
                    slot = (ring * uses + age) % 3
                    hist[:, rep_rows * copies + c, slot * blk + at] = h[:, age, src]
        return hist.reshape(n * S * copies, -1)

    def _hist_host_group(self, users, rings):
        """verify rows: one row group's conv histories — its users (8 / R, rows k R .. of the group's batch x 32 tiles),
        each a ring of 16 single-row slots stored in 16 / R blocks (block b: user k's slots b R .. b R + R - 1 in its R
        rows; streamer_common.hpp): user k's history row j (the input at pos - 3 + j) in slot (ring_k + j) % 16"""
        n, S, copies, R, b = self.d.n, self._S, self._gdn_copies, self.R, self.batch
        blk = self._blk * TILE * b
        rows, cols, src = self.hist_index()
        hist = torch.zeros(n, S * copies, 16 // R * blk)
        rep_rows = rows.repeat_interleave(TILE)
        for k, (st, rk) in enumerate(zip(users, rings)):
            for c in range(min(len(st.hist), copies)):
                h = torch.stack(st.hist[c])  # [n, 3, conv_ch]
                for j in range(CONV_K - 1):
                    slot = (rk + j) % 16
                    at = (slot // R) * blk + tiny_index(cols, k * R + slot % R, b)
                    hist[:, rep_rows * copies + c, at] = h[:, j, src]
        return hist.reshape(n * S * copies, -1)

    def _hist_host_rows(self, st, ring):
        """verify of R > 2 rows: st's conv histories as a ring of 16 single-row slots, 16 / R blocks of R-row tiles
        (streamer_common.hpp): history row j (the input at pos - 3 + j) in slot (ring + j) % 16, row s % R of
        block s // R"""
        n, S, copies, R = self.d.n, self._S, self._gdn_copies, self.R
        blk = self._blk * TILE * R
        rows, cols, src = self.hist_index()
        hist = torch.zeros(n, S * copies, 16 // R * blk)
        rep_rows = rows.repeat_interleave(TILE)
        for c in range(min(len(st.hist), copies)):
            h = torch.stack(st.hist[c])  # [n, 3, conv_ch]
            for j in range(CONV_K - 1):
                slot = (ring + j) % 16
                hist[:, rep_rows * copies + c, (slot // R) * blk + tiny_index(cols, slot % R, R)] = h[:, j, src]
        return hist.reshape(n * S * copies, -1)

    def _state_host(self, sts):
        """GDN states of the users: per (copy, head, user) 16 fp32 tiles, interleaved over the banks"""
        sts = sts if isinstance(sts, (list, tuple)) else [sts]
        B = len(sts)
        d, n, copies = self.d, self.d.n, self._gdn_copies
        state = torch.zeros(n, copies, d.nv, B, 4, TILE, 4, TILE)
        for u, st in enumerate(sts):
            for c in range(min(len(st.gdn), copies)):
                for chip in range(n):
                    state[chip, c, :, u] = st.gdn[c][chip].reshape(d.nv, 4, TILE, 4, TILE)
        return state.permute(0, 1, 2, 3, 4, 6, 5, 7).reshape(n * copies * d.nv * B * 16 * TILE, TILE)

    def _kv_host(self, sts, which):
        """KV caches of the users: per bank users, then copies, then rows; position tile t -> bank t % banks,
        row t // banks"""
        sts = sts if isinstance(sts, (list, tuple)) else [sts]
        B = len(sts)
        n, banks, copies, rpb = self.d.n, self.d.banks, self._attn_copies, self.rpb
        t = torch.zeros(n, banks, B, copies, rpb * TILE, HD)
        for u, st in enumerate(sts):
            caches = st.K if which == "K" else st.V
            for c in range(min(len(caches), copies)):
                for chip in range(n):
                    src = caches[c][chip]
                    pts = src.shape[0] // TILE
                    tiles = src[: pts * TILE].reshape(pts, TILE, HD)
                    for b in range(banks):
                        sel = tiles[b::banks]
                        t[chip, b, u, c, : sel.shape[0] * TILE] = sel.reshape(-1, HD)
        return t.reshape(n * banks * B * copies * rpb * TILE, HD)

    # ---- R4.1b: the demo's QSA rows (kernels/attn_common.hpp kQsa)
    def _qsa_kv_host(self, st):
        """st's KV caches as every chip's [V | K] rows, [n * copies * C, 2 HD] (copy c of chip i at rows (i copies + c) C; rows past the
        State's caches zero)"""
        n, copies, C = self.d.n, self._attn_copies, self.qsa_rows
        t = torch.zeros(n, copies, C, 2 * HD)
        for c in range(min(len(st.K), copies)):
            for chip in range(n):
                m = min(C, st.K[c][chip].shape[0])
                t[chip, c, :m, :HD] = st.V[c][chip][:m]
                t[chip, c, :m, HD:] = st.K[c][chip][:m]
        return t.reshape(-1, 2 * HD)

    def _qsa_kv_tensor(self, st, **kw):
        """st's [V | K] rows as a bf16 ROW_MAJOR tensor sharded per chip (kw: device=, memory_config= for a device tensor)"""
        return ttnn.from_torch(
            self._qsa_kv_host(st),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
            **kw,
        )

    def _qsa_index_tensors(self, st, **kw):
        """R4.1b-2: st's rings and compressed caches as bf16 TILE tensors sharded per chip ([n * copies * 32, 128], [n * copies * T * 32,
        128]; zero where st has none)"""
        n, copies, T = self.d.n, self._attn_copies, self.qsa_T
        ring, comp = torch.zeros(n, copies, TILE, QID), torch.zeros(n, copies, T * TILE, QID)
        for c in range(min(len(st.ring or []), copies)):
            for chip in range(n):
                ring[chip, c] = st.ring[c][chip]
                m = min(T * TILE, st.comp[c][chip].shape[0])
                comp[chip, c, :m] = st.comp[c][chip][:m]
        per_chip = ttnn.ShardTensorToMesh(self.mesh, dim=0)
        return tuple(
            ttnn.from_torch(t.reshape(-1, QID), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=per_chip, **kw)
            for t in (ring, comp)
        )

    def qsa_index_rows(self):
        """R4.1b-2: the device's rings [n, copies, 32, 128] and compressed caches [n, copies, T * 32, 128] (bf16 as float)"""
        assert QSA_INPLACE
        cat = ttnn.ConcatMeshToTensor(self.mesh, dim=0)
        ring = ttnn.to_torch(self.ring_t, mesh_composer=cat).float().reshape(self.d.n, self._attn_copies, TILE, QID)
        comp = ttnn.to_torch(self.comp_t, mesh_composer=cat).float().reshape(self.d.n, self._attn_copies, -1, QID)
        return ring, comp

    def qsa_scores(self):
        """R4.2a: the block scores the device wrote to its debug buffer, [n, copies, T * 32] (row 0 of each tile; only the tile rows
        that were scored are meaningful, blocks < complete)"""
        assert QSA_INPLACE
        cat = ttnn.ConcatMeshToTensor(self.mesh, dim=0)
        t = ttnn.to_torch(self.qsa_scores_t, mesh_composer=cat).float().reshape(self.d.n, self._attn_copies, self.qsa_T, TILE, TILE)
        return t[:, :, :, 0, :].reshape(self.d.n, self._attn_copies, -1)

    def qsa_list(self):
        """R4.2b: the block list of the last step per copy, [n, copies, 512] (the leader's, ascending ids; when more than 512 blocks
        were complete); R7.1(b2)(ii) a verify's per row, [n, copies, B, 512]"""
        assert QSA_INPLACE
        t = ttnn.to_torch(self.qsa_list_t, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))
        return t.reshape(self.d.n, self._attn_copies, *((self.batch,) if self.verify else ()), 512).long()

    def qsa_timeline(self):
        """R4.2a: the attention workers' per-layer words [n, WORKERS, n_attn, 16] (kernels/attn_common.hpp kTsW), or None"""
        if self.qsa_ts_t is None:
            return None
        t = ttnn.to_torch(self.qsa_ts_t, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))
        return t.reshape(self.d.n, WORKERS, -1, 16)  # (R4.3f: kTsW)

    def l1_report_lines(self) -> list:
        """P1 R6: the resident's persistent L1 buffers (name, address, offset from the L1 allocator's base, bytes per bank, cores; highest
        first) and the allocator's view of the whole L1 now (every owner's buffers): allocated / free / largest free block per bank, the
        free blocks and the lowest allocated block (block table addresses as the allocator reports them)"""
        base = ttnn.get_allocator_base_address(self.mesh, ttnn.BufferType.L1)
        rows = sorted(self.l1_report, key=lambda r: -r[1])
        lo = min(r[1] for r in rows) if rows else 0
        out = [f"resident L1: {len(rows)} buffers, {sum(r[2] for r in rows)} B a bank in all; allocator base {base}; lowest {lo} "
               f"(base + {lo - base}); highest end {max((r[1] + r[2] for r in rows), default=0)}"]
        out += [f"resident L1:   {n:<24} @{a} (base + {a - base}) {b} B on {c or 'its'} cores" for n, a, b, c in rows]
        try:
            mv = ttnn.get_memory_view(self.mesh, ttnn.BufferType.L1)
            blocks = [(int(b["address"]), int(b["size"]), b["allocated"] == "yes") for b in mv.block_table]
            free = sorted(((s, a) for a, s, used in blocks if not used), reverse=True)
            used = [a for a, s, u in blocks if u]
            out.append(f"L1 allocator: {mv.total_bytes_allocated_per_bank} B allocated, {mv.total_bytes_free_per_bank} B free, largest free "
                       f"block {mv.largest_contiguous_bytes_free_per_bank} B a bank; lowest allocated block {min(used) if used else None}; "
                       f"free blocks (size @address, largest first) {free[:8]}")
        except Exception as e:  # noqa: BLE001  (a report line, never a failure)
            out.append(f"L1 allocator: no memory view ({type(e).__name__}: {e})")
        return out

    def qsa_cs_status(self):
        """The R4.3d hang probe (RESIDENT_QSA_CS_PROBE=1, kernels/qsa_xchg.hpp probe_wait): per chip the hub's and the leader's status
        words by name (QSA_HUB_STAT, QSA_LEAD_STAT), or None. hub["failed"]: 0 none, else 1 + 16 k + (0 the leader's entry of round k,
        1 + c peer c's count, 8 / 9 a forward / backward fabric slot); leader["failed_round"]: 0 none, else k + 1 (sem_selx)."""
        if not QSA_CS_PROBE:
            return None
        rd = lambda t: ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).reshape(self.d.n, -1)  # noqa: E731
        x, s = rd(self.qsa_x_t), rd(self.qsa_sel_lead_t)
        hub = [dict(zip(QSA_HUB_STAT, x[c, QSA_XSTAT: QSA_XSTAT + len(QSA_HUB_STAT)].tolist())) for c in range(self.d.n)]
        lead = [dict(zip(QSA_LEAD_STAT, s[c, QSA_LEADSTAT: QSA_LEADSTAT + len(QSA_LEAD_STAT)].tolist())) for c in range(self.d.n)]
        return dict(hub=hub, leader=lead)

    def qsa_kv_rows(self):
        """R4.1b: the device's [V | K] rows, [n, copies, C, 2 HD] (bf16 as float)"""
        assert QSA_INPLACE
        t = ttnn.to_torch(self.K_t, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()
        return t.reshape(self.d.n, self._attn_copies, self.qsa_rows, 2 * HD)

    # ---- paged KV (attn_paged.hpp)
    def _kv_pool_setup(self, sts, blocks, block_size, tables):
        """the K / V pools of `blocks` blocks of block_size positions, the page-table geometry and the users'
        block tables (sts: the users owning KV; their States' caches are placed through the tables)"""
        d, banks = self.d, self.d.banks
        assert block_size % TILE == 0
        self.kv_tpb = block_size // TILE
        self.kv_blocks, self.kv_block_size = blocks, block_size
        self.kv_copy_pages = blocks * self.kv_tpb
        self._kv_pool_rows = -(-self._attn_copies * self.kv_copy_pages // banks)  # pages per bank
        max_pos = sts[0].max_pos
        self.blocks_per_user = -(-max_pos // block_size)
        self.pt_cols = -(-self.blocks_per_user // 16) * 16  # whole 64 B DRAM reads per row
        # page list entries per user: a chunk's tiles grow with the position once every bank holds some
        max_tp = max_pos // TILE
        tps = list(range(min(max_tp, 2 * banks) + 1)) + [max_tp]
        nck = WORKERS - self.attn_tails
        self.kv_max_n = max(1, max(chunk_of(w, tp, banks, nck)[3] for w in range(nck) for tp in tps))
        if tables is None:
            bpu = self.blocks_per_user
            assert blocks >= len(sts) * bpu, (blocks, len(sts), bpu)
            tables = [range(u * bpu, (u + 1) * bpu) for u in range(len(sts))]
        self.block_tables = [[int(b) for b in t] for t in tables]
        dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
        self._pool_mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(dram_grid, [self._kv_pool_rows * TILE, HD], ttnn.ShardOrientation.ROW_MAJOR),
        )
        # (S0-9 V in bfp2: uint32 rows of V_ROW B — a bank's kv_pool_rows position tiles, as the tile pool's shards)
        self._pool_mc_v = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(dram_grid, [self._kv_pool_rows, V_ROW // 4], ttnn.ShardOrientation.ROW_MAJOR),
        )
        if self._share is not None:  # (share: the other geometry's pools; the same page geometry)
            sh = self._share
            assert sh.kv_paged and (sh.kv_blocks, sh.kv_block_size, sh._kv_pool_rows) == (
                blocks,
                block_size,
                self._kv_pool_rows,
            ), "share: another KV pool geometry"
            assert sts[0].K is None, "share: no host KV images (the pool is the shared model's)"
            assert sh.V_t.dtype == (ttnn.uint32 if V_DT == BFP2 else V_DT), "share: a V pool of another format"
            assert sh.K_t.dtype == K_DT, "share: a K pool of another format"
            self.K_t, self.V_t = sh.K_t, sh.V_t
            return
        pools = []
        for which in ("K", "V"):
            dt = V_DT if which == "V" else K_DT  # (S0: V's format; S0-8: K's)
            bfp2 = which == "V" and V_DT == BFP2
            mc = self._pool_mc_v if bfp2 else self._pool_mc
            if sts[0].K is None:  # no host images (State kv=False): zero-filled on device
                if bfp2:  # (S0-9: raw rows of a position tile's 8 Bfp2_b tiles, the tile pool's bank / offset mapping)
                    shape = [banks * self._kv_pool_rows, V_ROW // 4]
                    pools.append(device_zeros(self.mesh, shape, ttnn.uint32, mc, layout=ttnn.ROW_MAJOR_LAYOUT))
                else:
                    shape = [banks * self._kv_pool_rows * TILE, HD]
                    pools.append(device_zeros(self.mesh, shape, dt, mc))
            else:
                pools.append(
                    self._pool_host_tensor(self._kv_pool_host(sts, which), which, device=self.mesh, memory_config=mc)
                )
            ttnn.synchronize_device(self.mesh)
        # (not restored by reset(): positions at or past a step's are only read masked; stale rows are finite)
        self.K_t, self.V_t = pools

    def _kv_pool_host(self, sts, which, tables=None):
        """the pool image of the users' K or V caches: position tile t of user u's copy c at page
        c * kv_copy_pages + tables[u][t // kv_tpb] * kv_tpb + t % kv_tpb (bank page % banks, row page // banks);
        pages no user owns are zero"""
        tables = self.block_tables if tables is None else tables
        n, banks, copies, tpb = self.d.n, self.d.banks, self._attn_copies, self.kv_tpb
        img = torch.zeros(n, banks, self._kv_pool_rows, TILE, HD)
        for u, st in enumerate(sts):
            caches = st.K if which == "K" else st.V
            tbl = torch.as_tensor(tables[u], dtype=torch.long)
            for c in range(min(len(caches), copies)):
                for chip in range(n):
                    src = caches[c][chip]
                    pts = min(src.shape[0] // TILE, len(tbl) * tpb)
                    assert not src[pts * TILE :].any(), "KV rows past the user's block table"
                    t = torch.arange(pts)
                    page = c * self.kv_copy_pages + tbl[t // tpb] * tpb + t % tpb
                    img[chip, page % banks, page // banks] = src[: pts * TILE].reshape(pts, TILE, HD)
        return img.reshape(-1, HD)

    def page_table_host(self, tables):
        """host tensors (one per sub-batch) of the page tables: tables[u] lists the physical blocks of user u's
        logical blocks 0, 1, ... (blocks past a user's last position are never read; missing rows / entries 0)"""
        B, out = self.launch_rows, []
        for k in range(self.n_sub):
            pt = torch.zeros(B, self.pt_cols, dtype=torch.int32)
            for r, tbl in enumerate(tables[k * B : (k + 1) * B]):
                tbl = torch.as_tensor(list(tbl), dtype=torch.int64)
                assert len(tbl) <= self.pt_cols and bool(((tbl >= 0) & (tbl < self.kv_blocks)).all())
                pt[r, : len(tbl)] = tbl.to(torch.int32)
            out.append(
                ttnn.from_torch(
                    pt,
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                )
            )
        return out

    def set_page_table(self, tables):
        """write the launches' page tables (paged KV), and only them: a step reads them at its start"""
        assert self.kv_paged
        self.block_tables = [[int(b) for b in t] for t in tables]
        for host, sub in zip(self.page_table_host(self.block_tables), self.subs):
            ttnn.copy_host_to_device_tensor(host, sub["pt"])

    # ---- one user's state (rows mode): whole-tensor host round trips, for tests and tools
    def _slot_index(self, s):
        """(launch, row, element indices of the row in a history row, KV pages relative to copy 0) of slot s
        (row groups: the row of the launch, gr * batch + u; the elements are row u's of group gr's history rows)"""
        k, r = divmod(s, self.launch_rows)
        u = r % self.batch
        blk = self._blk * TILE
        e = torch.arange(blk)
        slots = 4 if self.verify else CONV_K - 1
        hist_el = torch.cat([j * blk * self.batch + tiny_index(e, u, self.batch) for j in range(slots)])
        tbl = torch.as_tensor(self.block_tables[s], dtype=torch.long)
        pages = (tbl[:, None] * self.kv_tpb + torch.arange(self.kv_tpb)).reshape(-1)
        return k, r, hist_el, pages

    def _pool_host_read(self, dev, which):
        """the pool tensor dev as float [n * banks * rows * TILE, HD] (host; S0-9's bfp2 V through the codec)"""
        raw = ttnn.to_torch(dev, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))
        if which == "V" and V_DT == BFP2:
            return bfp2_decode(raw.contiguous().view(torch.uint8).reshape(raw.shape[0], -1), HD)
        return raw.float()

    def _pool_host_tensor(self, x, which, **kw):
        """float [n * banks * rows * TILE, HD] -> a host (kw: device=, memory_config=) tensor of the pool's format"""
        per_chip = ttnn.ShardTensorToMesh(self.mesh, dim=0)
        if which == "V" and V_DT == BFP2:
            words = bfp2_encode(x).contiguous().view(torch.int32)
            return ttnn.from_torch(words, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=per_chip, **kw)
        dt = V_DT if which == "V" else K_DT
        return ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, mesh_mapper=per_chip, **kw)

    def _pool_rows(self, t):
        """the pool tensor t as [n, copies, pages per copy, TILE, HD] (host)"""
        d = self.d
        host = self._pool_host_read(t, "V" if t is self.V_t else "K")
        host = host.reshape(d.n, d.banks, self._kv_pool_rows, TILE, HD)
        page = torch.arange(self._attn_copies * self.kv_copy_pages)
        return host[:, page % d.banks, page // d.banks].reshape(d.n, self._attn_copies, self.kv_copy_pages, TILE, HD)

    def read_slot(self, s):
        """slot s's state as stored: GDN states [n, copies, heads, 16 * 1024] fp32, conv histories (its row's
        elements of the q|k|v tiles, the ones the conv reads; a whole-view write-back also fills the views' other
        tiles, which nothing reads), K / V [n, copies, its pages, TILE, HD] (paged pool)"""
        assert self.rows and self.kv_paged
        k, r, _, pages = self._slot_index(s)
        sub, d, B, G = self.subs[k], self.d, self.batch, self._gdn_copies
        gr, u = divmod(r, B)
        cat = lambda t: ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()
        state = cat(sub["state"]).reshape(d.n, G, d.nv, self.launch_rows, -1)[:, :, :, r]
        hrows, hcols, _ = self.hist_index()  # per conv element (streamer, element of a batch-1 slot)
        blk = self._blk * TILE * B
        el = torch.cat([j * blk + tiny_index(hcols, u, B) for j in range(CONV_K - 1)])
        rows = hrows.repeat_interleave(TILE).repeat(CONV_K - 1)
        per_chip = cat(sub["hist"]).reshape(d.n, self.groups, self._S * G, -1)[:, gr]
        hist = torch.stack([per_chip[:, rows * G + c, el] for c in range(G)], dim=1)
        return dict(
            state=state,
            hist=hist,
            K=self._pool_rows(self.K_t)[:, :, pages],
            V=self._pool_rows(self.V_t)[:, :, pages],
        )

    def write_slot(self, s, st):
        """write State st as slot s's state (GDN states, conv histories at canonical order, KV through the slot's
        block table), every other slot's left bit-identical (read-modify-write of the whole tensors)"""
        assert self.rows and self.kv_paged
        k, r, hist_el, pages = self._slot_index(s)
        sub, d, B, LR = self.subs[k], self.d, self.batch, self.launch_rows
        gr = r // B
        per_chip = ttnn.ShardTensorToMesh(self.mesh, dim=0)
        cat = lambda t: ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))
        state = cat(sub["state"]).float().reshape(d.n, self._gdn_copies, d.nv, LR, -1)
        state[:, :, :, r] = self._state_host([st]).reshape(d.n, self._gdn_copies, d.nv, 1, -1)[:, :, :, 0]
        # (row groups: group gr's history rows; hist_el are row u's elements of a group's batch x 32 tiles)
        hist = cat(sub["hist"]).float()
        rows_g = hist.reshape(d.n, self.groups, -1, hist.shape[-1])[:, gr]
        rows_g[:, :, hist_el] = self._hist_host([st] * B, ring=0).reshape(d.n, -1, hist.shape[-1])[:, :, hist_el]
        writes = [
            (
                ttnn.from_torch(
                    state.reshape(-1, TILE), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=per_chip
                ),
                sub["state"],
            ),
            (ttnn.from_torch(hist, dtype=ttnn.bfloat16, mesh_mapper=per_chip), sub["hist"]),
        ]
        n, banks = d.n, d.banks
        for which, dev in (("K", self.K_t), ("V", self.V_t)):
            pool = self._pool_host_read(dev, which).reshape(n, banks, self._kv_pool_rows, TILE, HD)
            new = self._kv_pool_host([st], which, tables=[self.block_tables[s]]).reshape(
                n, banks, self._kv_pool_rows, TILE, HD
            )
            for c in range(self._attn_copies):
                pg = c * self.kv_copy_pages + pages
                pool[:, pg % banks, pg // banks] = new[:, pg % banks, pg // banks]
            writes.append((self._pool_host_tensor(pool.reshape(-1, HD), which), dev))
        for host, dev in writes:
            ttnn.copy_host_to_device_tensor(host, dev)
        ttnn.synchronize_device(self.mesh)

    def load_hist(self, st, ring=None):
        """write st's conv histories (at st.pos; verify of R > 2 rows: at ring step `ring`) as the decode's"""
        host = ttnn.from_torch(
            self._hist_host(st, ring), dtype=ttnn.bfloat16, mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0)
        )
        ttnn.copy_host_to_device_tensor(host, self.hist_t)

    def load_state(self, st):
        """write st (GDN states, conv histories at st.pos, KV caches) as the decode state"""
        per_chip = ttnn.ShardTensorToMesh(self.mesh, dim=0)
        hosts = [
            (ttnn.from_torch(self._hist_host(st), dtype=ttnn.bfloat16, mesh_mapper=per_chip), self.hist_t),
            (
                ttnn.from_torch(
                    self._state_host(st), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=per_chip
                ),
                self.state_t,
            ),
        ]
        for which, dev in () if QSA_INPLACE else (("K", self.K_t), ("V", self.V_t)):
            # (paged: the whole pool, st's caches through user 0's block table)
            kv = self._kv_pool_host([st], which) if self.kv_paged else self._kv_host(st, which)
            hosts.append((self._pool_host_tensor(kv, which), dev))
        if QSA_INPLACE:  # (R4.1b: one [V | K] row tensor; R4.1b-2: the rings, the compressed caches)
            hosts.append((self._qsa_kv_tensor(st), self.K_t))
            hosts += list(zip(self._qsa_index_tensors(st), (self.ring_t, self.comp_t)))
        for host, dev in hosts:
            ttnn.copy_host_to_device_tensor(host, dev)
        ttnn.synchronize_device(self.mesh)

    def reset(self, state=True):
        """restore the recurrent decode state (GDN states, conv histories) to its initial contents; state=False
        only resets the feeding hubs' counters, for a caller that overwrites every state it reads.
        The KV caches are not restored: a step at position p reads the complete position tiles below p's tile
        (chunk workers, attn_common.hpp chunk_of) and p's own tile with every column past p masked to -inf
        (the tail core's cb_mask), so rows at positions >= p only ever get weight exp(-inf) = 0. Rows below the
        state's initial position are never written by a step, and a prefill handoff rewrites the prompt's. Stale
        rows must only be finite (0 * inf would poison the masked sums): device-allocated caches start zeroed and
        every later write is a computed K / V row."""
        if state:
            for host, dev in self._initial:
                if isinstance(host, tuple):  # (an all-zero initial content: made again here, dropped after)
                    shape, dtype, layout = host
                    host = ttnn.from_torch(torch.zeros(shape), dtype=dtype, layout=layout, mesh_mapper=self._per_chip)
                ttnn.copy_host_to_device_tensor(host, dev)
                del host
            ttnn.synchronize_device(self.mesh)
        if self.feed:
            # a feeding hub counts monotonically from its launch counter; zero them all while idle
            for s in self.ccl_sems + self.feed_sems:
                ttnn.reset_global_semaphore_value(s, 0)
            ttnn.synchronize_device(self.mesh)

    def _initial_of(self, t, dtype, layout, dev):
        """a reset() entry: (host copy, device tensor), or ((shape, dtype, layout), device tensor) when t is all zero"""
        if not torch.count_nonzero(t):
            return ((tuple(t.shape), dtype, layout), dev)
        return (ttnn.from_torch(t, dtype=dtype, layout=layout, mesh_mapper=self._per_chip), dev)

    def capture_trace(self):
        """record the step's launches into a trace (the device needs a trace region): step() then replays it,
        which skips the host's per-launch work (~0.5 ms); the token state is written before each replay.
        Rows mode: one trace per launch, so a step replays only the launches it runs; each launch first runs once
        eagerly (a trace records only compiled programs) on an idle token state: no row active, preserve set, which
        changes no slot's state. The launches' token states are left idle."""
        if self.rows:
            LR = self.launch_rows
            idle = self._token_state(torch.zeros(LR, HIDDEN), [0] * LR, None, active=[False] * LR, preserve=True)
            for k in range(self.n_sub):
                ttnn.copy_host_to_device_tensor(idle, self.subs[k]["tok"])
                ttnn.generic_op(self.ios[k], self.mesh_pds[k])
            ttnn.synchronize_device(self.mesh)
            if getattr(self, "feed", False):
                self.reset(state=False)  # the warm-up counted on the feeding hubs' semaphores
        groups = [[k] for k in range(self.n_sub)] if self.rows else [list(range(self.n_sub))]
        self.trace_ids = []
        for ks in groups:
            tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            for k in ks:
                ttnn.generic_op(self.ios[k], self.mesh_pds[k])
            ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
            self.trace_ids.append(tid)
        self.trace_id = self.trace_ids[0]
        ttnn.synchronize_device(self.mesh)
        self._trace_guard = TraceL1Guard(self.mesh, "decode", cb_top=self._cb_top)

    def release_trace(self):
        for tid in getattr(self, "trace_ids", None) or []:
            ttnn.release_trace(self.mesh, tid)
        self.trace_ids, self.trace_id = [], None

    def step(self, tok_host, launches=None):
        """tok_host None (feed): the token state the previous step wrote; else one host token state per launch
        (an entry None: keep that launch's). launches (rows mode): the launches to run (default all), each with
        at least one active user"""
        ks = list(range(self.n_sub)) if launches is None else list(launches)
        assert self.rows or launches is None, "a subset of the launches: rows mode"
        if tok_host is not None:
            for k, t in enumerate(tok_host if isinstance(tok_host, list) else [tok_host]):
                if t is not None:
                    ttnn.copy_host_to_device_tensor(t, self.subs[k]["tok"])
        if getattr(self, "trace_id", None) is not None:
            self._trace_guard.check()
            for tid in [self.trace_ids[k] for k in ks] if self.rows else self.trace_ids:
                ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=False)
        else:
            for k in ks:
                ttnn.generic_op(self.ios[k], self.mesh_pds[k])

    def x(self):
        """x after the step: [HIDDEN], or [users, HIDDEN]"""
        xs = []
        for sub in self.subs:
            got = ttnn.to_torch(sub["x"], mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()
            xs += [tiny_unorder(got[g], self.batch) for g in range(self.groups)]  # (chip 0's page per group)
        x = torch.cat(xs)
        return x[0] if self.users == 1 else x

    def mixer_output(self):
        """the last layer's mixer output as received by streamer 0 of each chip: [n, gv], or [n, batch, gv]
        (the last sub-batch's users: the launches share the buffer)"""
        if self.o_in_t is None:
            raise NotImplementedError("row groups: o lives in the streamers' activation CB")
        if isinstance(self.o_in_t, _L1Alias):
            raise NotImplementedError("l1_pack: o lives in the L1 arena")
        o = ttnn.to_torch(self.o_in_t, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()
        o = o.reshape(self.d.n, self.S, self.launch_rows, -1)[:, 0]
        return o[:, 0] if self.launch_rows == 1 else o

    @staticmethod
    def sampling_words(temperature=0.0, top_k=1, top_p=1.0, seed=0):
        """the hub's sampling parameter words (sampling.hpp): temperature 0 or top_k 1 is greedy, top_k <= TOP_K
        (< 1: TOP_K); seed None picks one (a request without a seed, per row in rows mode)"""
        top_k = TOP_K if top_k < 1 else min(int(top_k), TOP_K)
        words = np.zeros(16, dtype=np.uint32)
        words[0] = min(round(65536 / temperature), 2**31 - 1) if temperature > 0 else 0
        words[1] = top_k
        words[2] = min(max(round(top_p * 65536), 1), 65536)
        words[3] = (int(np.random.randint(0, 2**32, dtype=np.uint64)) if seed is None else int(seed)) & 0xFFFFFFFF
        return words

    def set_sampling(self, temperature=0.0, top_k=1, top_p=1.0, seed=None, rows=None):
        """the parameters of the fed token's draw (sample), read by every step until set again; seed None picks
        one (see sampling_words). Rows mode: rows = per user (temperature, top_k, top_p, seed) (default: the
        arguments for every user), written to every launch"""
        assert self.sample
        if seed is None:
            seed = int(np.random.randint(0, 2**32, dtype=np.uint64))
        per = rows if rows is not None else [(temperature, top_k, top_p, seed)] * (self.users if self.rows else 1)
        assert len(per) == (self.users if self.rows else 1)
        for k, sub in enumerate(self.subs if self.rows else self.subs[:1]):
            chunk = per[k * self.launch_rows : (k + 1) * self.launch_rows] if self.rows else per
            words = np.concatenate([self.sampling_words(*p) for p in chunk])
            t = ttnn.from_torch(
                torch.from_numpy(words.view(np.int32).copy()).reshape(1, -1),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
            ttnn.copy_host_to_device_tensor(t, sub["params"])

    def fed_token(self):
        """(token, position) the last step fed into the next one (feed); rows mode: per user (token, position,
        active) of its launch's last step"""
        if self.rows:
            out = []
            for sub in self.subs:
                o = ttnn.to_torch(ttnn.get_device_tensors(sub["out"])[0]).reshape(self.launch_rows, 4)
                out += [(int(r[0]), int(r[1]), bool(r[2])) for r in o]
            return out
        out = ttnn.to_torch(ttnn.get_device_tensors(self.out_t)[0]).reshape(-1)
        return int(out[0]), int(out[1])

    def argmax(self):
        """vocab index of the largest logit (the first one on ties) from the streamers' candidates; a list
        per user for batch > 1"""
        if self.groups > 1:
            raise NotImplementedError(
                "row groups: the streamers' records live in the hub's slots (use fed_token / logits)"
            )
        out = []
        for sub in self.subs:
            raw = ttnn.to_torch(sub["argmax"], mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))
            LR = self.launch_rows
            if self.cand_on:  # (R6.1: the lists in the streamers' staging areas, entry 0 each streamer's largest)
                k, i = self.candidates()
                c = torch.from_numpy(np.stack([k[:, 0], i[:, 0]], -1).astype(np.int64)).reshape(-1, self.S, 1, 2)
            elif self.sample:  # each streamer's list starts with its largest (key, index); lists [row][streamer]
                c = raw.reshape(-1, LR, self.S, 2, TOP_K)[..., 0].transpose(1, 2)
            else:
                c = raw.reshape(-1, self.S, LR, 4)[..., :2]
            c = c.to(torch.int64) & 0xFFFFFFFF
            for u in range(LR):
                cu = c[:, :, u].reshape(-1, 2)
                best = cu[:, 0].max()
                out.append(int(cu[cu[:, 0] == best, 1].min()))
        return out[0] if self.users == 1 else out

    def set_candidates(self, on: bool):
        """P1 R6.1 (cand_lists): from the next step on the streamers write their top-CAND_K lists (on) or their argmax records (off) — the
        flag word of every streamer's staging area, a host write (no program; a captured trace is unaffected)"""
        assert self.cand, "cand_lists=True"
        if bool(on) == self.cand_on:
            return
        z = torch.zeros(self.S, 2 * CAND_K + 16, dtype=torch.int32)
        z[:, 2 * CAND_K] = int(bool(on))
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(z, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)),
            self.cand_stage_t)
        self.cand_on = bool(on)

    def candidates(self):
        """P1 R6.1 (set_candidates(True)): the last step's lists — (order keys, vocab ids) [n * S, CAND_K] uint32 (numpy), each
        streamer's top CAND_K largest first (sampling.hpp key_of: bf16 bits in value order; unused entries key 0)"""
        assert self.cand_on, "set_candidates(True) before the step"
        raw = ttnn.to_torch(self.cand_dram_t, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))  # (one DRAM read a chip)
        c = raw.numpy().view(np.uint32).reshape(-1, 2 * CAND_K)  # ([n * S]: the chips' streamers in turn)
        return c[:, :CAND_K], c[:, CAND_K:]

    def logits(self, launches=None):
        """per-chip logits [n, vocab_chip] in vocab order, or [users, n, vocab_chip]; launches: only those launches'
        users ([8 * len(launches), n, vocab_chip], launch order as given)"""
        B = self.launch_rows
        if isinstance(self.logits_t, _L1Alias):
            raise NotImplementedError("l1_pack: the logits live in the L1 arena")
        if not hasattr(self, "_vocab_src"):
            # vocab column -> (streamer, column in its slice); one gather instead of a loop per streamer
            src_i = torch.full((self.d.vocab,), -1, dtype=torch.long)
            src_w = torch.zeros(self.d.vocab, dtype=torch.long)
            for i in range(self.S):
                bank, j = divmod(i, PER_BANK)
                cnt, first = self.nv_split[j]
                c0 = (bank * self.v_bank + first) * TILE
                src_i[c0 : c0 + cnt * TILE] = i
                src_w[c0 : c0 + cnt * TILE] = torch.arange(cnt * TILE)
            self._vocab_src = (src_i.clamp(min=0), src_w, src_i < 0)
        src_i, src_w, unset = self._vocab_src
        outs = []
        for sub in self.subs if launches is None else [self.subs[k] for k in launches]:
            raw = ttnn.to_torch(sub["logits"], mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()
            raw = raw.reshape(self.d.n, self.S, B, -1)
            out = raw[:, src_i, :, src_w].permute(2, 1, 0)  # [vocab, n, B] -> [B, n, vocab]
            out[:, :, unset] = 0
            outs.append(out)
        out = torch.cat(outs)
        return out[0] if self.users == 1 and launches is None else out
