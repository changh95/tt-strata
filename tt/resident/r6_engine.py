"""P1 R6: the resident decode serving through the engine (tt/engine/engine_resident.py's ResidentFlow; docs/tt/resident-r6-handoff.md
section 8), on the demo's mesh, with the demo's tensors in place.

`ResidentDecode` is what the engine imports (`r6_engine:ResidentDecode`):

- build(view, *, log): inside the demo's warm hook (after its warm passes, before any demo trace capture). The resident's own weights from the
  pack the engine already has open (flashnext.load_model: the GDN / QSA mixers, out-projections, GRs, PLE, routers + shared experts, the full
  LM head); the routed experts are the demo MoE's BF4 tensors and the 12 QSA layers' caches (KV rows, compressed keys, raw-key ring) the
  demo's, both read and written in place (no second copy: 68 GB of experts do not fit twice). The GDN states, conv histories, PLE ring and
  token state are the resident's own. Every device program the resident will ever run runs once here (the demo forbids program-cache misses
  after the hook): the GDN state page copy (prefill/kernels/handoff.cpp) and one decode step. Everything else per request is a host read or
  write (no program).
- capture(): the decode step's trace.
- start(position, token, ple_context, *, sampling, from_demo): from_demo — the R6 hand-off of the demo's state at P (the GDN states copied
  device to device; the conv histories, the PLE history and the open block's raw keys through the host packers of r6_handoff.py / the
  model), then the token state of `token` at P; else the zero state, position 0.
- step(force=None) -> int: the fed token's step (the trace replayed), the next token — greedy: the device's argmax records; sampled (R6.1):
  drawn on the host from the streamers' top-64 lists (draw()) — then the next fed token's PLE row (ple_host, exact), embedding row and
  token state written.
- sampling (R6.1): (temperature, top_k, top_p, seed) as engine_resident.resident_sampling makes it; temperature, then top-k, then top-p
  (vLLM's order, as sampling.hpp) over the merged top CAND_K = 64 logits of the step, the random number from (seed, position): a seeded
  request repeats, nothing carries over between steps. Exact for top_k <= 64 (the engine's protocol clamps top_k to 1 .. 32); a larger
  top_k is taken as 64, so top-p then sees only the 64 largest logits (the mass beyond them is dropped before renormalizing). min_p and
  the penalties run on the demo's decode (engine_resident.needs_demo_decode).
- stop(), reset(), close(), info; read_images() / expected_images(demo, position) for the engine's hand-off check (tt/tools/r6_check.py).

Device-free here: nothing runs at import. The view (engine_resident.DemoStateView): mesh, allocated_context, qsa[12] (layer,
packed_kv_cache, compressed_index_cache, raw_key_ring, kept_raw), gdn_recurrent[36] (L, t), gdn_history[36] (L, t), ple_history, routed[48]
(L, w01, w2), ple_lookup, rope_rows(P), pack (pack_source.Pack), chain.
"""
from __future__ import annotations

import functools
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "quant", HERE.parent / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

LAYERS, INTERVAL = 48, 4
EOS = 248044


def qsa_layers(layers: int = LAYERS) -> list:
    return [L for L in range(layers) if L % INTERVAL == INTERVAL - 1]


def gdn_layers(layers: int = LAYERS) -> list:
    return [L for L in range(layers) if L % INTERVAL != INTERVAL - 1]


def ngram_spec():
    """the PLE's n-gram hash spec (the checkpoint's: r2_check.StubPLEEmbedding), from the demo's reference"""
    from models.demos.blackhole.qwen38_flash_next import reference as ref
    return ref.build_ngram_hash_spec(unigram_vocab_size=248320, ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=20_000_000,
                                     ple_layer_index=0, seed=1234, divisible_by=128)


def merge_candidates(keys, ids, k: int):
    """the top k of the streamers' lists (model.candidates: order keys and vocab ids, [lists, K]) as numpy (logits float32, ids int64),
    largest first, the smaller id first on equal logits (the argmax rule: entry 0 is the greedy token). numpy: ~10 us for 4 x 32 lists"""
    keys = np.asarray(keys).astype(np.uint64).reshape(-1)
    ids = np.asarray(ids).astype(np.uint64).reshape(-1)
    comp = (keys << np.uint64(32)) | (np.uint64(0xFFFFFFFF) - ids)  # (keys < 2^16: the order key first, then the smaller id)
    top = np.argpartition(comp, -k)[-k:]
    top = top[np.argsort(comp[top])[::-1]]
    kk = keys[top].astype(np.int64)
    bits = np.where(kk & 0x8000, kk & 0x7FFF, ~kk & 0xFFFF)  # (sampling.hpp bf16_of)
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32), ids[top].astype(np.int64)


_M64 = (1 << 64) - 1


def uniform(seed: int, position: int) -> float:
    """the draw's random number in [0, 1) of (seed, position): splitmix64 — a seeded request repeats, nothing carries over"""
    x = (int(seed) * 0x9E3779B97F4A7C15 + int(position) + 0x632BE59BD9B4E019) & _M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _M64
    return ((x ^ (x >> 31)) >> 11) / float(1 << 53)


def draw(vals, ids, sampling, position: int) -> int:
    """one token from the candidates (merge_candidates, largest first): sampling = (temperature, top_k, top_p, seed); temperature, then
    top-k (<= len(vals)), then top-p, then a draw with the random number of (seed, position) (numpy, float64)"""
    temperature, top_k, top_p, seed = sampling
    vals, ids = np.asarray(vals, dtype=np.float64), np.asarray(ids)
    k = len(vals) if top_k <= 0 else min(int(top_k), len(vals))
    if temperature <= 0.0 or k == 1:
        return int(ids[0])
    z = vals[:k] / float(temperature)
    p = np.exp(z - z.max())
    p /= p.sum()
    if top_p < 1.0:
        c = np.cumsum(p)
        p = p * ((c - p) < float(top_p))  # (the smallest prefix whose mass reaches top_p; the first always)
    u = uniform(seed, position) * p.sum()
    j = min(int(np.searchsorted(np.cumsum(p), u, side="right")), k - 1)
    return int(ids[j])


def demo_mapper(mesh):
    """the mapper of a host write into a DEMO-owned replicated tensor: the demo's own (contracts.replicate_tensor_2d_mesh_mapper,
    contracts.py:278-287: replicate over both axes of the (1, n) mesh), so the tensor keeps its (1, n) topology. A 1-D
    ReplicateTensorToMesh re-tags it (n,), and the demo's next validate_tensor (contracts.py:361) refuses the tensor: r6-s2-handoff
    poisoned the demo's reset_generic_state_inplace that way (the raw-key rings)."""
    import ttnn
    return ttnn.create_mesh_mapper(
        mesh, ttnn.MeshMapperConfig([ttnn.PlacementReplicate(), ttnn.PlacementReplicate()], ttnn.MeshShape(1, mesh.get_num_devices())))


def topology_of(t):
    """a device tensor's distribution shape (tensor_topology), or None where the tensor has none (the fake mesh)"""
    try:
        return tuple(t.tensor_topology().distribution_shape())
    except Exception:  # noqa: BLE001
        return None


def _row(r):
    """a view row as a tuple (layer, ...): the engine's QsaView (engine_resident.py) gives (layer, KV rows, compressed keys, raw-key ring,
    the chunk state's kept raw keys)"""
    if hasattr(r, "packed_kv_cache"):
        return (r.layer, r.packed_kv_cache, r.compressed_index_cache, r.raw_key_ring, r.kept_raw)
    return tuple(r)


def _by_layer(rows, layers, what):
    rows = sorted((_row(r) for r in rows), key=lambda r: r[0])
    got = [r[0] for r in rows]
    if got != list(layers):
        raise ValueError(f"the view's {what}: layers {got}, want {list(layers)}")
    return rows


def _check_routed(rows):
    """the demo's routed experts as the MoE kernels read them in place: bfloat4_b tiles in DRAM (the demo's own check, bf4.py:1295-1300,
    pins the exact ring memory config)"""
    import ttnn
    for L, w01, w2 in rows:
        for name, t in (("w01", w01), ("w2", w2)):
            mc = t.memory_config()
            if t.dtype != ttnn.bfloat4_b or t.layout != ttnn.TILE_LAYOUT or mc.buffer_type != ttnn.BufferType.DRAM:
                raise ValueError(f"routed experts of layer {L} ({name}): {t.dtype} {t.layout} {mc}, want bfloat4_b TILE in DRAM")


class ResidentDecode:
    """the resident decode of one engine process (batch 1)"""

    samples = True  # (engine_resident: sampled requests are drawn here, R6.1; min_p and penalties are not)

    def __init__(self):
        self.model, self.view, self.trace = None, None, False
        self.p, self.ctx, self._ts, self.sampling = 0, None, None, None
        self.info = {}

    # ---- build -------------------------------------------------------------------------------------------------------------------------
    @classmethod
    def build(cls, view, *, log=print, layers: int = LAYERS):
        """layers: the first N checkpoint layers only (CPU tests on the fake mesh; the engine always takes 48)"""
        r = cls()
        r._build(view, log, layers)
        return r

    def _build(self, view, log, layers=LAYERS):
        import ttnn
        import fn_moe as M
        import flashnext as F
        import pack_source
        import ple_host
        import r6_handoff as H
        import qwen36_resident.model as RM
        from qwen36_resident.model import Dims
        if os.environ.get("RESIDENT_MODEL") != "flashnext" or not RM.QSA_INPLACE:
            raise RuntimeError("R6: RESIDENT_MODEL=flashnext and RESIDENT_QSA_INPLACE=1 before the resident is imported")
        t0 = time.time()
        self.view, self.mesh, self.log, self.layers = view, view.mesh, log, layers
        self.qsa_l, self.gdn_l = qsa_layers(layers), gdn_layers(layers)
        n = self.mesh.get_num_devices()
        self.d = d = Dims(n, self.mesh.dram_grid_size().x, vocab=F.VOCAB)
        src = F.PackSource.__new__(F.PackSource)
        src._ps, src.pack = pack_source, view.pack
        self.src = src
        loaded = F.load_model(src, d, layers=layers, vocab=F.VOCAB, log=log)
        secs = dict(loaded["seconds"])
        # the routed experts: the demo MoE's BF4 tensors, in place; the shared experts' and routers' bank streams are the resident's
        routed = _by_layer(view.routed, range(layers), "routed experts")
        _check_routed(routed)
        order = M.live_ring_order(self.mesh)
        shared = [[M.shared_bank_stream(loaded["lays"], chip, order.index(b)) for b in range(M.RING)] for chip in range(M.CHIPS)]
        router = [[M.router_bank_stream(loaded["lays"], order.index(b), chip) for b in range(M.RING)] for chip in range(M.CHIPS)]
        sh, _ = M.bank_streams_tensor(self.mesh, shared, ttnn.bfloat8_b)
        rt, _ = M.bank_streams_tensor(self.mesh, router, ttnn.bfloat16)
        moe = dict(w01=[r[1] for r in routed], w2=[r[2] for r in routed], shared=sh, router=rt, ring_order=order)
        # the QSA caches: the demo's, one (KV rows, compressed keys, raw-key ring) per QSA layer, in place
        self.qsa = _by_layer(view.qsa, self.qsa_l, "QSA caches")
        self.C = int(view.allocated_context)
        t1 = time.time()
        self.model, self.state = r6_model(self.mesh, d, loaded, moe, [(q[1], q[2], q[3]) for q in self.qsa], self.C, layers)
        m = self.model
        secs["model_build"] = time.time() - t1
        # the host feed: the exact fast PLE lookup (ple_host, R5.3), the embedding rows (memoized)
        self.ple = ple_host.PLEHostLookup(view.pack, ngram_spec(), EOS)
        if os.environ.get("RESIDENT_PLE_RAM", "1") == "1":  # (the n-gram table in this process's memory: no page-cache miss per token)
            secs["ple_ram"] = self.ple.load_ram(log=log)
        else:
            self.ple.prewarm(log=log)
        self.embed = functools.lru_cache(maxsize=32768)(lambda t: F.embed(src, [t])[0])
        # the hand-off's device program: the GDN states' page copies (one job per layer; the demo's states never move)
        self.gdn_src = [t for _, t in _by_layer(view.gdn_recurrent, self.gdn_l, "GDN recurrent states")]
        self.gdn_copies = H.gdn_state_copies(self.gdn_src, m.state_t, layers=self.gdn_l)
        self.gdn_hist = [t for _, t in _by_layer(view.gdn_history, self.gdn_l, "GDN conv histories")]
        # every program once (the demo allows no program-cache miss after its warm hook): the page copy, a decode step
        t1 = time.time()
        m._page_copy(self.gdn_copies)
        m.reset()
        for lists in (True, False):  # (the sampler's lists and the argmax records: the same program, the flag a host write)
            m.set_candidates(lists)
            self._feed(0, 0, None)
            m.step(self._ts)
            ttnn.synchronize_device(self.mesh)
            m.candidates() if lists else m.argmax()
            m.reset()
        secs["warm"] = time.time() - t1
        secs["total"] = time.time() - t0
        for line in m.l1_report_lines():  # (the resident's persistent L1 and the allocator's view after the build: R6 L1 budget)
            log(line)
        self.info = {"resident": "R6", "resident_build_s": f"{secs['total']:.0f}", "resident_context": str(self.C),
                     "resident_sampler": f"host top-{RM.CAND_K} (temperature, top_k, top_p; seeded)", "resident_trace": "off",
                     "resident_ple": "ram" if self.ple.ram is not None else "page cache"}
        log(f"resident: built in {secs['total']:.0f} s ({ {k: round(v, 1) for k, v in secs.items()} })")

    def capture(self):
        """the decode step's trace (r3_check.capture_trace_safely: every begun capture ended; the step ran in build)"""
        from r3_check import capture_trace_safely
        capture_trace_safely(self.model)
        self.trace = True
        self.info["resident_trace"] = "on"

    # ---- per request ---------------------------------------------------------------------------------------------------------------------
    def _feed(self, token: int, position: int, ctx):
        """the token state of `token` at `position` (its PLE row from the n-gram context ctx), kept for the next step; the next context"""
        if position >= self.C:
            raise RuntimeError(f"position {position} is past the allocated context {self.C}")
        e, self.ctx = self.ple.lookup(torch.tensor([[int(token)]]), ctx)
        self._ts = self.model.token_state(self.embed(int(token)), position, ple_e=e[0, 0].float())
        self.p = position

    def start(self, position: int, token: int, ple_context, *, sampling=None, from_demo: bool = True):
        if sampling is not None:
            temperature, top_k, top_p, seed = sampling
            if not 0.0 < float(top_p) <= 1.0:
                raise ValueError(f"top_p {top_p} not in (0, 1]")
            if float(temperature) <= 0.0 or int(top_k) == 1:
                sampling = None  # (greedy: the argmax records)
        self.sampling = None if sampling is None else (float(sampling[0]), int(sampling[1]), float(sampling[2]), int(sampling[3]))
        self.model.set_candidates(self.sampling is not None)
        if from_demo:
            self._handoff(position)
        else:
            if position != 0:
                raise ValueError("from the zero state the first position is 0")
            self.reset()
        self._feed(token, position, ple_context)
        ttnn_copy = __import__("ttnn").copy_host_to_device_tensor
        ttnn_copy(self._ts, self.model.subs[0]["tok"])

    def step(self, force=None) -> int:
        """the fed token's step; returns the next token (the argmax, or drawn: R6.1) and feeds it, or `force` instead"""
        import qwen36_resident.model as RM
        self.model.step(self._ts)
        if self.sampling is not None:
            vals, ids = merge_candidates(*self.model.candidates(), RM.CAND_K)
            nxt = draw(vals, ids, self.sampling, self.p + 1)
        else:
            am = self.model.argmax()
            nxt = int(am[0] if isinstance(am, (list, tuple)) else am)
        self._feed(nxt if force is None else int(force), self.p + 1, self.ctx)
        return nxt

    def stop(self):
        import ttnn
        ttnn.synchronize_device(self.mesh)

    def reset(self):
        """the zero state: GDN states, conv histories (model.reset: host writes of the initial contents), the PLE ring; the QSA caches
        stay (a step reads only the rows below its position, which this request writes)"""
        import ttnn
        self.model.reset()
        rows, cols = tuple(self.model.ple_ring_t.shape)[-2:]  # (one chip's; the host tensor holds the chips' rows in turn)
        z = torch.zeros(self.d.n * rows, cols)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(z, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0)),
            self.model.ple_ring_t)
        self.p, self.ctx, self._ts = 0, None, None

    def close(self):
        if self.model is not None:
            if self.trace:
                self.model.release_trace()
            self.ple.close()
            self.model = None

    # ---- the hand-off ----------------------------------------------------------------------------------------------------------------------
    def _demo_host(self) -> dict:
        """host copies of the demo's per-request state (the small parts): conv history rows [chip][copy] [3, 2560] (oldest first), the PLE
        history [chip] [9, 4, 640], the open block's kept raw keys [qsa layer] [32, 128]"""
        import ttnn
        cat = ttnn.ConcatMeshToTensor(self.mesh, dim=0)
        n = self.d.n
        hist = [[None] * len(self.gdn_hist) for _ in range(n)]
        for g, t in enumerate(self.gdn_hist):
            a = ttnn.to_torch(t, mesh_composer=cat).reshape(n, -1, t.shape[-1])
            for c in range(n):
                hist[c][g] = a[c, :3].to(torch.bfloat16)
        ple = ttnn.to_torch(self.view.ple_history, mesh_composer=cat).reshape(n, 9, 4, -1).to(torch.bfloat16)
        kept = [ttnn.to_torch(q[4], mesh_composer=cat).reshape(n, 32, -1)[0].to(torch.bfloat16) for q in self.qsa]
        return dict(history=hist, ple_history=ple, kept_raw=kept)

    def images_from_demo(self, demo: dict, position: int) -> dict:
        """the resident's host images at the hand-off from host copies of the demo's state (the packers start() writes): hist (the conv
        history tensor), ple_ring (the PLE ring's rows), raw_ring (per QSA layer the open block's raw keys)"""
        import r6_handoff as H
        n, st = self.d.n, self.state
        st.pos = position
        for c in range(n):
            for g in range(len(self.gdn_hist)):
                st.hist[g][c] = demo["history"][c][g].float()
        hist = self.model._hist_host([st], ring=position)
        ple = np.asarray(demo["ple_history"].float().numpy())
        ring = H.ple_ring_device_image(H.ple_ring_start([ple[c] for c in range(n)], position))
        sel = torch.from_numpy(H.ring_select_rows(position))
        raw = [sel @ k.float() for k in demo["kept_raw"]]
        return dict(hist=hist, ple_ring=torch.from_numpy(ring.astype(np.float32)), raw_ring=raw)

    def _handoff(self, position: int):
        """the R6 hand-off (v2, the demo prefill ended at its drain): the GDN states copied on the device (queued behind the prefill); the
        conv histories, the PLE history and the raw-key rings through the host"""
        import ttnn
        m = self.model
        m._page_copy(self.gdn_copies)
        img = self.images_from_demo(self._demo_host(), position)
        per_chip = ttnn.ShardTensorToMesh(self.mesh, dim=0)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(img["hist"], dtype=ttnn.bfloat16, mesh_mapper=per_chip), m.hist_t)
        ring = img["ple_ring"].reshape(-1, img["ple_ring"].shape[-1])  # ([chips 9 4, 1024]: ple_host_tables' ring rows)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(ring, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=per_chip), m.ple_ring_t)
        # (the raw-key rings are the DEMO's tensors: written with the demo's mapper, their topology checked unchanged)
        rep2 = demo_mapper(self.mesh)
        for q, raw in zip(self.qsa, img["raw_ring"]):
            before = topology_of(q[3])
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(raw.reshape(tuple(q[3].shape)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep2), q[3])
            if topology_of(q[3]) != before:
                raise RuntimeError(f"R6 hand-off: the demo's raw-key ring of layer {q[0]} changed topology {before} -> {topology_of(q[3])}")

    # ---- the engine's hand-off check (tt/tools/r6_check.py) ----------------------------------------------------------------------------
    def read_images(self) -> dict:
        """host copies of the resident's state right after start(): state (GDN pages), hist, ple_ring, token-state words (per chip)"""
        import ttnn
        cat = ttnn.ConcatMeshToTensor(self.mesh, dim=0)
        m, n = self.model, self.d.n
        out = {k: ttnn.to_torch(t, mesh_composer=cat).reshape(n, -1) for k, t in
               (("state", m.state_t), ("hist", m.hist_t), ("ple_ring", m.ple_ring_t))}
        # (the token state the next step reads: the device copy, written by the last step() / start(); chip 0's — every chip's alike)
        out["token"] = ttnn.to_torch(m.subs[0]["tok"], mesh_composer=cat).reshape(n, -1)[0]
        return out

    def expected_images(self, demo: dict, position: int) -> dict:
        """the same keys built by the resident's own host packers from host copies of the demo's tensors: demo = {recurrent: {L: [4, 12,
        128, 128] fp32}, history: {L: [4, 32, cols] bf16}, ple_history: [4, 9, 4, 640] bf16, ple_context, token}"""
        import ttnn
        n, st = self.d.n, self.state
        for g, L in enumerate(self.gdn_l):
            for c in range(n):
                st.gdn[g][c] = demo["recurrent"][L][c].float()
        state = self.model._state_host([st])
        host = dict(history=[[demo["history"][L][c][:3] for L in self.gdn_l] for c in range(n)],
                    ple_history=demo["ple_history"], kept_raw=[torch.zeros(32, 128) for _ in self.qsa])
        img = self.images_from_demo(host, position)
        e, _ = self.ple.lookup(torch.tensor([[int(demo["token"])]]), demo["ple_context"])
        ts = self.model.token_state(self.embed(int(demo["token"])), position, ple_e=e[0, 0].float())
        return dict(state=torch.as_tensor(state).reshape(n, -1), hist=torch.as_tensor(img["hist"]).reshape(n, -1),
                    ple_ring=img["ple_ring"].reshape(n, -1),
                    token=ttnn.to_torch(ts, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).reshape(n, -1)[0])


def r6_model(mesh, d, loaded, moe, qsa_ext, C, layers=LAYERS):
    """the engine's R6 model (ResidentDecode._build; tt/resident/kernel_size.py --program r6 builds the same on the fake mesh to size its
    programs): the 48-layer 1-row model on the demo's QSA caches (qsa_ext, one (KV rows, compressed keys, raw-key ring) per QSA layer),
    the MoE moe, the host sampler's candidate lists, the L1 arena. Returns (model, its State), made in the order the engine always made
    them. (Below the class: test_r6_engine executes the helpers above the class on their own, without LAYERS.)"""
    from qwen36_resident.model import ResidentModel, State
    st = State(d, len(loaded["w"]["gdn"]), len(loaded["w"]["attn"]), 0, C, zero=True, kv=False)
    hc = dict(grs=loaded["grs"], final=loaded["final"], ple=loaded["ple"])
    m = ResidentModel(mesh, d, loaded["w"], st, layers, INTERVAL, moe=moe, lm_head=True, hc=hc, qsa_ext=list(qsa_ext), cand_lists=True,
                      l1_pack=True)
    return m, st
