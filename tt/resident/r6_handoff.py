"""P1 R6 groundwork (docs/tt/resident-r6-handoff.md): the demo prefill's end state in the resident decode's layout, CPU side only.

The device programs that move the state are not built yet. This module holds what they will be made of, as plain functions that
tt/tests/test_r6_handoff.py checks against both engines' own code:
- the GDN recurrent state as page copies (the job format of `qwen36_resident/model.py` `page_jobs`, run by
  `prefill/kernels/handoff.cpp` kind 0) and a CPU mirror of those copies;
- the GDN conv history as the compact pages that `prefill/kernels/hist_scatter.cpp` scatters, in the decode's ring order at the
  hand-off position, with the kernel's (row, tile) pairs in natural conv-tile order, and a CPU mirror of the scatter;
- the PLE ring rule decided for R2 (slot = position mod 9; the slot of t - 9 is read before t is written into it);
- the QSA rows that are real after a prefill (R4 reads the demo's caches in place), and the hand-off's ring select;
- the token state's position words and the RoPE rows by the demo's own per-position fp32 path (`mrope.rope_row`);
- the per-request sizes and a DRAM lower bound of the copy time.

No device and no ttnn here (numpy, and torch only where a function returns tensors). Hand-off position P: the number of tokens the demo
prefilled; the resident's first step runs the last prompt token at position P.
"""
from __future__ import annotations

import math

import numpy as np

# ---- model and mesh facts (Qwen3.8-Flash-Next on T2; docs/tt/resident-r6-handoff.md section 3) ------------------------------------
LAYERS = 48
QSA_EVERY = 4                                    # layers 3, 7, ..., 47 are QSA; the others are Gated DeltaNet
CHIPS = 4
BANKS = 8                                        # DRAM banks per chip: an interleaved buffer's page p sits in bank p % 8
TILE = 32
QK_HEADS, VALUE_HEADS, HEAD_DIM = 16, 48, 128
QK_HEADS_PER_CHIP, VALUE_HEADS_PER_CHIP = QK_HEADS // CHIPS, VALUE_HEADS // CHIPS        # 4, 12
KEY_WIDTH, VALUE_WIDTH = QK_HEADS * HEAD_DIM, VALUE_HEADS * HEAD_DIM                     # 2048, 6144 (global q | k | v = 10,240)
CONV_HISTORY = 3                                 # kernel 4: the three inputs before the current one
CONV_COLS = 2 * QK_HEADS_PER_CHIP * HEAD_DIM + VALUE_HEADS_PER_CHIP * HEAD_DIM           # 2,560 conv columns per chip
CONV_TILES = CONV_COLS // TILE                   # 80
GDN_TILES_PER_HEAD = (HEAD_DIM // TILE) ** 2     # 16 fp32 tiles of S[k][v]
GDN_PAGE_BYTES = TILE * TILE * 4                 # 4,096
GDN_PAGES_PER_LAYER = VALUE_HEADS_PER_CHIP * GDN_TILES_PER_HEAD                          # 192
PLE_HISTORY, PLE_BRANCHES, PLE_COLS = 9, 4, 640  # layer 1's conv rows: 4 branches x the chip's hidden slice
PLE_RING_COLS = 1024                             # the resident ring's row per chip: the 640-wide slice, then 384 zeros
PLE_DILATION = 3                                 # taps t - 9, t - 6, t - 3 and t (kernel 4, dilation 3)
QSA_KV_ROW_BYTES = 2 * 256 * 2                   # one token's [V 256 | K 256] bf16 row of a chip's KV head
QSA_INDEX_DIM, QSA_COMPRESS, QSA_WRITE_ROWS = 128, 4, 32
RESIDENT_KV_TOKEN_BYTES = 2 * 256 * 1088 // 1024  # bf8 K and V of one token in the 27B engine's tiles: 544


def is_qsa(layer: int) -> bool:
    return layer % QSA_EVERY == QSA_EVERY - 1


GDN_LAYERS = tuple(layer for layer in range(LAYERS) if not is_qsa(layer))                # 36


def gdn_copy(layer: int) -> int:
    """The resident GDN copy of demo layer `layer`: its ordinal among the GDN layers (one copy per layer, res:model.py:16-18)."""
    if not 0 <= layer < LAYERS or is_qsa(layer):
        raise ValueError(f"layer {layer} is not a GDN layer")
    return layer - layer // QSA_EVERY


def demo_conv_channels(chip: int) -> np.ndarray:
    """Global q | k | v channel ids of chip `chip`'s 2,560 conv columns, in the chip's order: its 4 q heads, its 4 k heads, its 12 v heads
    (the demo's split, tt/gdn.py device_shard; the resident's is the same, tt/resident/flashnext.py gdn_layer)."""
    q = np.arange(chip * QK_HEADS_PER_CHIP * HEAD_DIM, (chip + 1) * QK_HEADS_PER_CHIP * HEAD_DIM)
    v = np.arange(chip * VALUE_HEADS_PER_CHIP * HEAD_DIM, (chip + 1) * VALUE_HEADS_PER_CHIP * HEAD_DIM)
    return np.concatenate([q, KEY_WIDTH + q, 2 * KEY_WIDTH + v])


def demo_value_heads(chip: int) -> range:
    """The value heads (and GDN state heads) chip `chip` holds, on both sides."""
    return range(chip * VALUE_HEADS_PER_CHIP, (chip + 1) * VALUE_HEADS_PER_CHIP)


# ---- 1. GDN recurrent state: page copies ----------------------------------------------------------------------------------------------

def gdn_state_copies(demo_states, resident_state, *, users: int = 1, slot: int = 0, layers=GDN_LAYERS) -> list[tuple]:
    """The page copies of the GDN states, in `page_jobs`' input format: (src, src page, dst, dst page, pages, page bytes).

    demo_states[i]: layer layers[i]'s state tensor ([1,12,128,128] fp32 TILE per chip, page h * 16 + kt * 4 + vt). resident_state: the
    engine's `state_t` (page ((c * 12 + h) * users + u) * 16 + kt * 4 + vt for copy c, user u; res:model.py `_state_host`). One job per layer
    when users == 1 (its 192 pages are consecutive on both sides), else one per head. The same jobs serve every chip (mesh tensors share
    their address on all chips)."""
    if len(demo_states) != len(layers):
        raise ValueError(f"{len(layers)} layers need {len(layers)} demo states, got {len(demo_states)}")
    if not 0 <= slot < users:
        raise ValueError(f"slot {slot} is outside {users} users")
    copies = []
    for src, layer in zip(demo_states, layers):
        c = gdn_copy(layer)
        if users == 1:
            copies.append((src, 0, resident_state, c * GDN_PAGES_PER_LAYER, GDN_PAGES_PER_LAYER, GDN_PAGE_BYTES))
            continue
        for h in range(VALUE_HEADS_PER_CHIP):
            dst = ((c * VALUE_HEADS_PER_CHIP + h) * users + slot) * GDN_TILES_PER_HEAD
            copies.append((src, h * GDN_TILES_PER_HEAD, resident_state, dst, GDN_TILES_PER_HEAD, GDN_PAGE_BYTES))
    return copies


def apply_page_copies(pages_of: dict, copies) -> None:
    """CPU mirror of handoff.cpp kind 0 on one chip: pages_of maps id(tensor) to that tensor's pages [pages, ...] (any per-page payload);
    each job copies `pages` consecutive pages."""
    for job in copies:
        src, src_page, dst, dst_page, pages = job[:5]
        pages_of[id(dst)][dst_page:dst_page + pages] = pages_of[id(src)][src_page:src_page + pages]


def tile_blocks(matrix) -> np.ndarray:
    """[rows, cols] -> [tiles, 32, 32]: the 32 x 32 blocks in tile order (row tiles, then column tiles), i.e. the pages of a TILE tensor up
    to the face order inside a page, which is the same for every TILE tensor of a dtype."""
    a = np.asarray(matrix)
    r, c = a.shape[-2] // TILE, a.shape[-1] // TILE
    lead = a.shape[:-2]
    a = a.reshape(*lead, r, TILE, c, TILE)
    a = np.moveaxis(a, -3, -2)                                       # [..., r, c, 32, 32]
    return a.reshape(-1, TILE, TILE)


def demo_gdn_pages(recurrent_chip) -> np.ndarray:
    """A demo GDN state's pages on one chip: [12, 128, 128] fp32 (S[k][v]) -> [192, 32, 32] (page h * 16 + kt * 4 + vt)."""
    a = np.asarray(recurrent_chip, dtype=np.float32)
    if a.shape != (VALUE_HEADS_PER_CHIP, HEAD_DIM, HEAD_DIM):
        raise ValueError(f"a chip's GDN state is [12, 128, 128], got {a.shape}")
    return tile_blocks(a)


# ---- 2. GDN conv history: compact pages for hist_scatter -----------------------------------------------------------------------------

def conv_ring_slot(position: int, age: int, uses: int = 1) -> int:
    """The resident's ring slot of the input of age `age` (0 = oldest of the three) at ring step `position` (batch 1: the ring step is the
    position; res:kernels/streamer_common.hpp conv_step, res:model.py `_hist_host`)."""
    if not 0 <= age < CONV_HISTORY:
        raise ValueError(f"age {age} is outside the {CONV_HISTORY} history rows")
    return (position * uses + age) % CONV_HISTORY


def compact_history(rows3, position: int, uses: int = 1) -> np.ndarray:
    """[copies, 3, 2560] history rows (oldest first: tokens P-3, P-2, P-1, the chip's conv columns) -> [copies, 3 slots, 2560], each row in
    its ring slot at the hand-off position. Read as 64 B pages, page ((g * 3 + slot) * 80 + k) holds conv tile k of copy g's slot: the
    compact tensor of hist_scatter.cpp in natural conv-tile order (pair it with `natural_pairs`)."""
    a = np.asarray(rows3)
    if a.ndim != 3 or a.shape[1:] != (CONV_HISTORY, CONV_COLS):
        raise ValueError(f"history rows are [copies, 3, {CONV_COLS}], got {a.shape}")
    out = np.zeros_like(a)
    for age in range(CONV_HISTORY):
        out[:, conv_ring_slot(position, age, uses)] = a[:, age]
    return out


def natural_pairs(hist_index) -> list[tuple[int, int]]:
    """hist_scatter.cpp's (history row, tile) runtime pairs in natural conv-tile order, from the engine's `hist_index()` (rows, slot
    elements, conv columns of every history element, in the engine's streamer order). The owner's host path (pp_prefill.py `_ho_hist`)
    instead permutes the compact columns into hist_index order; ordering the pairs instead keeps the compact rows in the demo's column
    order, so the device needs no column gather."""
    rows, elems, convs = (np.asarray(x) for x in hist_index)
    k = len(rows)
    if k != CONV_TILES or len(elems) != k * TILE or len(convs) != k * TILE:
        raise ValueError(f"hist_index must describe {CONV_TILES} conv tiles of {TILE} elements")
    pairs = [None] * k
    for i in range(k):
        conv_tile, tile = int(convs[i * TILE]) // TILE, int(elems[i * TILE]) // TILE
        if pairs[conv_tile] is not None:
            raise ValueError(f"conv tile {conv_tile} appears twice in hist_index")
        pairs[conv_tile] = (int(rows[i]), tile)
    return pairs


def scatter_history(compact, pairs, copies: int, slot_elems: int, streamers: int) -> np.ndarray:
    """CPU mirror of hist_scatter.cpp at batch 1 (one row per tile, 3 slots, every slot written): compact page ((g * 3 + slot) * K + k) goes to
    history row pairs[k][0] * copies + g at element slot * slot_elems + pairs[k][1] * 32 (hist_scatter.cpp:4-11). Returns the history
    tensor [streamers * copies, 3 * slot_elems]; elements no page reaches stay zero."""
    a = np.asarray(compact)
    if a.shape != (copies, CONV_HISTORY, CONV_COLS):
        raise ValueError(f"compact history is [{copies}, 3, {CONV_COLS}], got {a.shape}")
    out = np.zeros((streamers * copies, CONV_HISTORY * slot_elems), dtype=a.dtype)
    for g in range(copies):
        for slot in range(CONV_HISTORY):
            for k, (row, tile) in enumerate(pairs):
                at = slot * slot_elems + tile * TILE
                out[row * copies + g, at:at + TILE] = a[g, slot, k * TILE:(k + 1) * TILE]
    return out


# ---- 3. PLE conv history: the ring of R2 -----------------------------------------------------------------------------------------------
# The resident engine's device ring (resident agent, 2026-12-03): per chip [9 slots, 4 branches, 1024] bf16 row-major, elements 0..639 of a
# row the chip's hidden slice (640 c .. 640 c + 639) and 640..1023 zero; slot = position mod 9, the slot of t - 9 read before t is written into
# it. The host builder takes the ring's start as [9 slots, 4, 2560] (the chips' slices side by side).

def ple_ring_slot(position: int, slots: int = PLE_HISTORY) -> int:
    """Slot of the PLE row of token `position` in the resident's 9-slot ring (P1 R7: a verify step's ring has 16, position mod 16)."""
    return position % slots


def ple_ring_from_history(rows9, position: int, slots: int = PLE_HISTORY) -> np.ndarray:
    """The demo's 9 PLE history rows at the hand-off (oldest first: tokens P-9 .. P-1, its shift register slots 0..8) -> the ring, row i in
    slot (P - 9 + i) mod 9 (slots: 16 for the 2-row verify model's ring, the rest of its slots zero)."""
    a = np.asarray(rows9)
    if a.shape[0] != PLE_HISTORY:
        raise ValueError(f"the PLE history has {PLE_HISTORY} rows, got {a.shape[0]}")
    ring = np.zeros((slots, *a.shape[1:]), dtype=a.dtype)
    for i in range(PLE_HISTORY):
        ring[ple_ring_slot(position - PLE_HISTORY + i, slots)] = a[i]
    return ring


def ple_ring_taps(ring, position: int) -> tuple:
    """The three history rows the PLE conv of token `position` reads: tokens t-9, t-6, t-3 (read before slot t mod 9 is written)."""
    return tuple(ring[ple_ring_slot(position - d)] for d in (9, 6, 3))


def ple_ring_start(chip_rows9, position: int, slots: int = PLE_HISTORY) -> np.ndarray:
    """The ring's start [9 slots, 4, 2560] at the hand-off from the demo's per-chip PLE history: chip_rows9[c] is chip c's [9, 4, 640]
    (oldest first, the chunk state's rows history or the generic shift register), its columns the hidden 640 c .. 640 c + 639."""
    chips = [np.asarray(rows) for rows in chip_rows9]
    if len(chips) != CHIPS or any(rows.shape != (PLE_HISTORY, PLE_BRANCHES, PLE_COLS) for rows in chips):
        raise ValueError(f"the PLE history is {CHIPS} chips of [{PLE_HISTORY}, {PLE_BRANCHES}, {PLE_COLS}]")
    return ple_ring_from_history(np.concatenate(chips, axis=-1), position, slots)


def ple_ring_device_image(start) -> np.ndarray:
    """The ring's start [9, 4, 2560] as the per-chip device rows [4 chips, 9, 4, 1024]: chip c's slice in elements 0..639, zeros after."""
    a = np.asarray(start)
    if a.ndim != 3 or a.shape[0] not in (PLE_HISTORY, 16) or a.shape[1:] != (PLE_BRANCHES, CHIPS * PLE_COLS):
        raise ValueError(f"the PLE ring start is [{PLE_HISTORY} or 16, {PLE_BRANCHES}, {CHIPS * PLE_COLS}], got {a.shape}")
    image = np.zeros((CHIPS, a.shape[0], PLE_BRANCHES, PLE_RING_COLS), dtype=a.dtype)
    for chip in range(CHIPS):
        image[chip, :, :, :PLE_COLS] = a[:, :, chip * PLE_COLS:(chip + 1) * PLE_COLS]
    return image


# ---- 4. QSA: the caches stay; what the prefill leaves real ----------------------------------------------------------------------------

def qsa_real_rows(position: int) -> dict:
    """After a prefill of `position` tokens: the K/V rows, compressed index rows and open-block raw keys that hold real data (rows past them
    are padding or stale and must stay masked: never gathered, or hidden by the indexer's mask)."""
    return dict(kv_rows=position, compressed_rows=position // QSA_COMPRESS, open_block_keys=position % QSA_COMPRESS)


def ring_select_rows(position: int) -> np.ndarray:
    """The hand-off's 0/1 select [32, 32]: row j < P % 4 picks the 32-row chunk's kept raw key (P % 32) - (P % 4) + j, the key of position
    (P & ~3) + j (mirror of the demo's chunk_handoff_ring_select_rows)."""
    if position < 0:
        raise ValueError("position must be non-negative")
    select = np.zeros((QSA_WRITE_ROWS, QSA_WRITE_ROWS), dtype=np.float32)
    first = position % QSA_WRITE_ROWS - position % QSA_COMPRESS
    for row in range(position % QSA_COMPRESS):
        select[row, first + row] = 1.0
    return select


# ---- 5. token state --------------------------------------------------------------------------------------------------------------------

def token_state_words(position: int) -> dict:
    """The token state's head words at the hand-off (batch 1): word 0 the conv ring step, word 1 row 0's position (res:model.py
    `_token_state`). Both are the position of the resident's first step, which runs the last prompt token."""
    return {0: position, 1: position}


def rope_rows(position: int, theta: float = 10_000_000.0, dim: int = 64):
    """cos, sin [dim] bf16 of `position` by the demo's per-position fp32 path (mrope.rope_row: fp32 inverse frequencies, fp32 angle,
    rotate-half layout [f | f]). The K rows the demo prefill wrote were rotated with these values, so the resident's Q and new K must use
    the same table."""
    import torch
    inverse = 1.0 / (float(theta) ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    angle = torch.outer(torch.tensor([position], dtype=torch.float32), inverse)
    embedding = torch.cat((angle, angle), dim=-1).reshape(dim)
    return embedding.cos().to(torch.bfloat16), embedding.sin().to(torch.bfloat16)


# ---- 6. sizes and a time bound -------------------------------------------------------------------------------------------------------

DRAM_BYTES_PER_S = 480e9   # per chip, if each of the 8 banks gives the ~60 GB/s plan R0 checks for (an assumption, not a measurement)


def qsa_cache_bytes(context: int) -> int:
    """One QSA layer's decode caches per chip at allocated context `context` (the demo's generic state, ttnn/qsa.py:3508-3526)."""
    kv = context * QSA_KV_ROW_BYTES
    compressed = (context // QSA_COMPRESS + QSA_WRITE_ROWS) * QSA_INDEX_DIM * 2
    return kv + compressed + QSA_WRITE_ROWS * QSA_KV_ROW_BYTES + QSA_WRITE_ROWS * QSA_INDEX_DIM * 2


def handoff_plan(position: int, context: int, *, qsa_layers: int = 13, qsa_in_place: bool = True) -> dict:
    """Bytes moved per chip at hand-off position `position` and a DRAM lower bound of the copy time (each byte read once and written once at
    DRAM_BYTES_PER_S). qsa_layers: 12 backbone + 1 MTP. qsa_in_place=False: the copy into the 27B engine's bf8 K/V tiles instead."""
    if not 0 <= position <= context:
        raise ValueError("the position must be inside the allocated context")
    gdn = len(GDN_LAYERS) * GDN_PAGES_PER_LAYER * GDN_PAGE_BYTES
    conv = len(GDN_LAYERS) * CONV_HISTORY * CONV_COLS * 2
    ple = PLE_HISTORY * PLE_BRANCHES * PLE_RING_COLS * 2               # the ring's rows as written (46,080 B of them real)
    moved = gdn + conv + ple
    plan = dict(position=position, context=context, gdn_bytes=gdn, conv_bytes=conv, ple_bytes=ple, gdn_jobs=len(GDN_LAYERS),
                qsa_resident_bytes=qsa_layers * qsa_cache_bytes(context))
    if qsa_in_place:
        plan.update(qsa_read=0, qsa_written=0, extra_cache_bytes=0)
    else:
        read = qsa_layers * position * QSA_KV_ROW_BYTES
        written = qsa_layers * position * RESIDENT_KV_TOKEN_BYTES
        plan.update(qsa_read=read, qsa_written=written, extra_cache_bytes=qsa_layers * context * RESIDENT_KV_TOKEN_BYTES)
        moved += (read + written) / 2
    plan["dram_bound_ms"] = 2 * moved / DRAM_BYTES_PER_S * 1e3
    return plan


def main() -> int:
    """Print the per-request plan (docs/tt/resident-r6-handoff.md section 4) for 1K, 4K, 32K and 262K prompts."""
    print(f"{'P':>8} {'context':>8} {'QSA':>9} {'moved MB':>9} {'extra cache GB':>15} {'DRAM bound ms':>14}")
    for position, context in ((1000, 32768), (4000, 32768), (32000, 32768), (262000, 262144)):
        for in_place in (True, False):
            p = handoff_plan(position, context, qsa_in_place=in_place)
            moved = p["gdn_bytes"] + p["conv_bytes"] + p["ple_bytes"] + p["qsa_read"] + p["qsa_written"]
            print(f"{position:>8} {context:>8} {'in place' if in_place else 'copied':>9} {moved / 1e6:>9.1f} "
                  f"{p['extra_cache_bytes'] / 1e9:>15.2f} {p['dram_bound_ms']:>14.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
