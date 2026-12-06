"""P1 R7 (ADR-018): the resident decode with MTP speculative decoding (K = 1) through the engine — `--decode resident-mtp`
(tt/engine/engine_resident.py; R6's flow, r6_engine.py, with the two-model loop of R7.2: tt/resident/fn_mtp.py, r2_check verify3 --fed).

`ResidentSpecDecode` is what the engine imports for resident-mtp (`r7_engine:ResidentSpecDecode`), R6's ResidentDecode interface but a step
returns the tokens it commits (one or two):

- build(view, *, log): inside the demo's warm hook. The main model is the 48-layer 2-row verify model (rows t at p, the draft d at p + 1)
  with the hub feed: its hub writes the draft model's token state (kind 1: the head, positions, rope, T_E rows of its argmaxes) and its
  streamers the draft's h (the residual after the last layer); the draft model (the checkpoint's MTP layer, fn_mtp.mtp_model with the input
  fusion on device) runs on the demo's MTP-layer caches in place (the slab pass of the demo's --mtp chain fills rows < P: view.mtp) with the
  demo MoE's MTP experts (view.mtp_routed) and the main model's LM head; its hub writes the main model's next token state (kind 2: the
  accepted rows, x0 from the embedding's quarter table, rope, ring / slot / prev). The host's part of a step: one 128 B readback (the two
  records) and the next rows' PLE e rows (write_ple). The tables: T_E (fn_mtp.te_table, cached) and the embedding, column quarters.
- capture(): the step's trace (the main program, then the draft's).
- start(position, token, ple_context, *, sampling, from_demo): from_demo — the R6 hand-off into the verify model's layouts (GDN state slot 0,
  the conv history's pair ring, the PLE's 16-slot ring; the raw-key rings of the 12 QSA layers and of the MTP layer), then the first step's
  token state: rows (token, a placeholder draft = token) at (P, P + 1); else the zero state at position 0 and the prompt teacher-forced at the
  first step() without force (step(force=t) only collects it): pairs of rows both kept, the draft's E rows the forced tokens (mlp_hub.cpp
  feed_hc words 11..13).
- step(force=None) -> list[int]: the step's committed tokens: [d, a1] when the draft d was accepted, else [a0]; the next rows' PLE rows
  written. Greedy only (`samples` False: every sampled request runs on the demo's decode).
- spec_counts() -> (accepted, offered) of the request so far; stop(), reset(), close(), info.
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

from r6_engine import EOS, INTERVAL, LAYERS, _by_layer, _check_routed, _row, demo_mapper, gdn_layers, ngram_spec, qsa_layers, topology_of  # noqa: E402

PLE_RING_VERIFY = 16  # (the verify model's PLE ring: position mod 16; model.py PLE_RING_VERIFY)
HIST_PHASES = 4  # (the verify model's conv-history pair ring: _hist_host's image depends on the position only through position % 4)
FORCED, FORCED_E0, FORCED_E1 = 11, 12, 13  # (the main model's head words of a teacher-forced pair, mlp_hub.cpp feed_hc kind 1)


def ctx_of(seq, ctx0=None):
    """the PLE lookup's n-gram context after the committed tokens seq, the request's first context ctx0 before them (ple_host
    PLEHostLookup.lookup: (c1, token) a step; ctx0: None, a [1, 2] tensor or a (c0, c1) pair)"""
    if len(seq) >= 2:
        return torch.tensor([[int(seq[-2]), int(seq[-1])]], dtype=torch.long)
    if ctx0 is None:
        c0 = c1 = EOS
    else:
        c = ctx0.reshape(-1).tolist() if hasattr(ctx0, "reshape") else list(ctx0)
        c0, c1 = (int(v) for v in c)
    if not seq:
        return None if ctx0 is None else torch.tensor([[c0, c1]], dtype=torch.long)
    return torch.tensor([[c1, int(seq[-1])]], dtype=torch.long)


def hist_scatter_maps(model, state, copies: int, n: int):
    """the hand-off's conv-history image as index maps (docs/tt/resident-handoff-cost.md A1): per ring phase p (position % 4), (dst, src) with
    image.view(-1)[dst] = rows.view(-1)[src] equal to model._hist_host([state] * 2, ring=p) of the same rows, every other element zero.
    rows: [copies, n chips, 3, conv_ch], the demo's history rows. Made by a probe: each row element set to its own index + 1 (exact in
    float32) and _hist_host run once a phase. Returns (maps, the image's shape). _hist_host builds a float32 image of 75.5 MB (most of it
    zero) that ttnn.from_torch then converts: 45-60 ms a hand-off on the CPU (probes/p1/hof); the maps take 1.6-1.9 ms."""
    if not (model.verify and model.R == 2 and model.launch_rows == 2 and model.groups == 1 and not model.vrows):
        raise ValueError("the scatter maps mirror _hist_host's 2-row verify form (one row group)")
    if len(state.hist) != copies or any(len(row) != n for row in state.hist):
        raise ValueError(f"the State holds {len(state.hist)} GDN copies, the hand-off {copies}: every copy must be probed")
    saved = [list(row) for row in state.hist]
    W = int(saved[0][0].shape[-1])
    per = 3 * W
    if copies * n * per >= 1 << 24:
        raise ValueError("the probe's indices must be exact in float32")
    try:
        for g in range(copies):
            for c in range(n):
                state.hist[g][c] = (torch.arange(per, dtype=torch.float32) + float((g * n + c) * per + 1)).reshape(3, W)
        maps = []
        for p in range(HIST_PHASES):
            probe = model._hist_host([state] * model.launch_rows, ring=p)
            flat = probe.reshape(-1)
            dst = torch.nonzero(flat).reshape(-1)
            maps.append((dst, flat[dst].long() - 1))   # (int64, 2 x 14.7 MB a phase: int32 indexing costs 0.4 ms more a hand-off)
        return maps, tuple(probe.shape)
    finally:
        for g, row in enumerate(saved):
            state.hist[g] = row


def commit(accept: int, a0: int, a1: int, d: int) -> list:
    """the tokens a main step commits after its row 0's token: the draft d and a1 when a0 == d, else a0"""
    return [d, a1] if accept else [a0]


def tf_pairs(n: int) -> list:
    """the teacher-forced pairs of a prompt of n tokens whose last token starts the loop: rows (2 s, 2 s + 1) over positions 0 .. n - 2, each
    with the rows it keeps (the last pair keeps row 0 only when n - 1 is odd)"""
    P = n - 1
    out = []
    for p in range(0, P, 2):
        out.append((p, 2 if p + 1 < P else 1))
    return out


def fed_pair(mesh, d, src, loaded, moe, qsa_ext, mtp_qsa, C, te_q, emb_q, draft_moe, layers=LAYERS):
    """the engine's two models (ResidentSpecDecode._build; tt/resident/kernel_size.py program builds the same pair on the fake mesh to
    size its programs): the 48-layer 2-row verify main model fed by and feeding the 1-layer MTP draft. qsa_ext: per QSA layer the demo's
    (KV rows, compressed keys, raw-key ring); mtp_qsa: the MTP layer's; C: the allocated context; te_q / emb_q: the T_E and embedding
    quarter tables; draft_moe(mw): the draft's MoE from its weights (fn_mtp.mtp_moe_from; None: zeroed experts of the same layout).
    Returns (main, its State, draft); the objects are made in the order the engine always made them."""
    import fn_mtp
    from qwen36_resident.model import ResidentModel, State
    main_tok = ResidentModel.tok_tensor(mesh, d, 2, vectors=2)
    draft_tok = ResidentModel.tok_tensor(mesh, d, 2, vectors=5)
    st = State(d, len(loaded["w"]["gdn"]), len(loaded["w"]["attn"]), 0, C, zero=True, kv=False)
    hc = dict(grs=loaded["grs"], final=loaded["final"], ple=loaded["ple"])
    m = ResidentModel(mesh, d, loaded["w"], st, layers, INTERVAL, moe=moe, lm_head=True, hc=hc, verify=True, qsa_ext=list(qsa_ext),
                      embed=te_q, tok=main_tok, feed_peer=draft_tok, l1_pack=True)
    mw = fn_mtp.mtp_weights(d)
    dmoe = draft_moe(mw)
    # (RESIDENT_MTP_VOCAB=N: the draft's LM head over the first N token ids, its own tensor — the R7 lever; 0: the main's head)
    dd, dhead, hshare = fn_mtp.draft_head_args(src, d, int(os.environ.get("RESIDENT_MTP_VOCAB", "0")), m, loaded["w"]["head"])
    draft = fn_mtp.mtp_model(mesh, dd, mw, dhead, C, moe=dmoe, fuse=True, st=State(dd, 0, 1, 0, C, zero=True, kv=False), embed=emb_q,
                             tok=draft_tok, feed_peer=main_tok, feed_out=(m.out_t, 64), qsa_ext=[tuple(mtp_qsa)], l1_pack=True, **hshare)
    return m, st, draft


class ResidentSpecDecode:
    samples = False  # (greedy only: engine_resident.needs_demo_decode sends every sampled request to the demo's decode)
    check_records = True  # (each step's records against the host's commit; the fake mesh's test turns it off: its read-backs are zeros)

    def __init__(self):
        self.model = self.draft = None
        self.trace = None
        self.p, self.t, self.dd = 0, 0, 0
        self.seq, self.ctx0, self.pending = [], None, None
        self.ring, self.slot, self.prev = 0, 0, None
        self.first = None  # (the first step's host token state, or None: the hubs wrote it)
        self.accepted = self.offered = 0
        self.real_draft = False

    @classmethod
    def build(cls, view, *, log=print, layers: int = LAYERS):
        r = cls()
        r._build(view, log, layers)
        return r

    def _build(self, view, log, layers=LAYERS):
        import ttnn
        import fn_moe as M
        import fn_mtp
        import flashnext as F
        import pack_source
        import ple_host
        import r6_handoff as H
        import qwen36_resident.model as RM
        from qwen36_resident.model import Dims
        if os.environ.get("RESIDENT_MODEL") != "flashnext" or not RM.QSA_INPLACE:
            raise RuntimeError("R7: RESIDENT_MODEL=flashnext and RESIDENT_QSA_INPLACE=1 before the resident is imported")
        if getattr(view, "mtp", None) is None or getattr(view, "mtp_routed", None) is None:
            raise RuntimeError("R7: the view has no MTP layer (the demo chain must be opened with its MTP: --decode resident-mtp)")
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
        routed = _by_layer(view.routed, range(layers), "routed experts")
        _check_routed(routed)
        order = M.live_ring_order(self.mesh)
        shared = [[M.shared_bank_stream(loaded["lays"], chip, order.index(b)) for b in range(M.RING)] for chip in range(M.CHIPS)]
        router = [[M.router_bank_stream(loaded["lays"], order.index(b), chip) for b in range(M.RING)] for chip in range(M.CHIPS)]
        sh, _ = M.bank_streams_tensor(self.mesh, shared, ttnn.bfloat8_b)
        rt, _ = M.bank_streams_tensor(self.mesh, router, ttnn.bfloat16)
        moe = dict(w01=[r[1] for r in routed], w2=[r[2] for r in routed], shared=sh, router=rt, ring_order=order)
        self.qsa = _by_layer(view.qsa, self.qsa_l, "QSA caches")
        self.mtp_q = _row(view.mtp)  # (layer, KV rows, compressed keys, raw-key ring, kept raw keys)
        self.C = C = int(view.allocated_context)
        # the tables: T_E (the fusion's embedding half by token, the main hub's) and the embedding (the draft hub's), column quarters
        t1 = time.time()
        fw = fn_mtp.fusion_weights(fn_mtp.MtpSource())
        self.te = te = fn_mtp.te_table(src, fw, log=log)
        te_q = fn_mtp.quarter_table(self.mesh, te)
        emb_q = fn_mtp.quarter_table(self.mesh, fn_mtp.embed_table(src))
        secs["tables"] = time.time() - t1
        t1 = time.time()
        self.model, self.state, self.draft = fed_pair(
            self.mesh, d, src, loaded, moe, [(q[1], q[2], q[3]) for q in self.qsa], (self.mtp_q[1], self.mtp_q[2], self.mtp_q[3]), C,
            te_q, emb_q, lambda mw: fn_mtp.mtp_moe_from(self.mesh, mw["lay"], view.mtp_routed[0], view.mtp_routed[1]), layers)
        m = self.model
        secs["model_build"] = time.time() - t1
        self.out_v = ttnn.get_device_tensors(m.out_t)[0]
        self.ple = ple_host.PLEHostLookup(view.pack, ngram_spec(), EOS)
        if os.environ.get("RESIDENT_PLE_RAM", "1") == "1":
            secs["ple_ram"] = self.ple.load_ram(log=log)
        else:
            self.ple.prewarm(log=log)
        self.embed = functools.lru_cache(maxsize=32768)(lambda t: F.embed(src, [t])[0])
        # the hand-off's device program: the GDN states into the verify model's slot 0 (users = its 2 slots)
        self.gdn_src = [t for _, t in _by_layer(view.gdn_recurrent, self.gdn_l, "GDN recurrent states")]
        self.gdn_copies = H.gdn_state_copies(self.gdn_src, m.state_t, users=2, slot=0, layers=self.gdn_l)
        self.gdn_hist = [t for _, t in _by_layer(view.gdn_history, self.gdn_l, "GDN conv histories")]
        t1 = time.time()
        self.hist_image_init(len(self.gdn_hist))
        secs["hist_maps"] = time.time() - t1
        log(f"resident (R7): the hand-off's conv-history image: {self.hist_image} (RESIDENT_HIST_IMAGE; docs/tt/resident-handoff-cost.md A1)")
        # every program once (no program-cache miss after the demo's warm hook): the page copy; a teacher-forced pair and a fed step
        t1 = time.time()
        m._page_copy(self.gdn_copies)
        self.reset()
        self.start(0, 1, None, from_demo=False)
        for t in (2, 3, 4):
            self.step(force=t)
        self.step()
        self.step()
        ttnn.synchronize_device(self.mesh)
        self.reset()
        secs["warm"] = time.time() - t1
        secs["total"] = time.time() - t0
        for line in m.l1_report_lines():
            log(line)
        self.info = {"resident": "R7 (MTP K=1)", "resident_build_s": f"{secs['total']:.0f}", "resident_context": str(C), "resident_sampler": "greedy",
                     "resident_trace": "off", "resident_ple": "ram" if self.ple.ram is not None else "page cache",
                     "resident_hist_image": self.hist_image}
        log(f"resident (R7): built in {secs['total']:.0f} s ({ {k: round(v, 1) for k, v in secs.items()} })")

    def capture(self):
        """the step's trace: the main program, then the draft's (both ran in build)"""
        import ttnn
        from qwen36_resident.model import TraceL1Guard
        m, dm = self.model, self.draft
        tid, ok = ttnn.begin_trace_capture(self.mesh, cq_id=0), False
        try:
            ttnn.generic_op(m.ios[0], m.mesh_pds[0])
            ttnn.generic_op(dm.ios[0], dm.mesh_pds[0])
            ok = True
        finally:
            ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
            if not ok:
                ttnn.release_trace(self.mesh, tid)
        ttnn.synchronize_device(self.mesh)
        self.trace = tid
        self._guard = TraceL1Guard(self.mesh, "decode", cb_top=max(m._cb_top, dm._cb_top))
        self.info["resident_trace"] = "on"

    # ---- per request -----------------------------------------------------------------------------------------------------------------------
    def _ple_rows(self, before, t, dd):
        e0, _ = self.ple.lookup(torch.tensor([[int(t)]]), ctx_of(before, self.ctx0))
        e1, _ = self.ple.lookup(torch.tensor([[int(dd)]]), ctx_of(list(before) + [t], self.ctx0))
        return torch.stack([e0[0, 0].float(), e1[0, 0].float()])

    def _main_state(self, t, dd, p, words):
        if p + 1 >= self.C:
            raise RuntimeError(f"position {p + 1} is past the allocated context {self.C}")
        m = self.model
        return m.token_state(torch.stack([self.embed(int(t)), self.embed(int(dd))]), [p, p + 1], ring=self.ring, slot=self.slot,
                             prev=self.prev, words=words)

    def start(self, position: int, token: int, ple_context, *, sampling=None, from_demo: bool = True):
        if sampling is not None:
            temperature, top_k = float(sampling[0]), int(sampling[1])
            if temperature > 0.0 and top_k != 1:
                raise ValueError("R7: the resident's MTP decode is greedy only (a sampled request runs on the demo's decode)")
        self.accepted = self.offered = 0
        self.ctx0 = ple_context
        if from_demo:
            self._handoff(position)
            self.seq = [int(token)]
            self.ring, self.slot, self.prev = position, 0, None
            self._first_state(position)
            self.pending = None
        else:
            if position != 0:
                raise ValueError("from the zero state the first position is 0")
            self.reset()
            self.ctx0 = ple_context
            self.pending = [int(token)]

    def _first_state(self, P):
        """the loop's first main step: rows (the last committed token, a placeholder draft = it) at (P, P + 1); its PLE rows written"""
        t = self.seq[-1]
        self.p, self.t, self.dd = P, t, t
        self.real_draft = False
        self.model.write_ple(self.model.ple_host(self._ple_rows(self.seq[:-1], t, t)))
        self.first = self._main_state(t, t, P, {5: t, 6: t, 10: 0})

    def _teacher_force(self):
        """the collected prompt: pairs of rows both kept (the draft's E rows the forced tokens), the last token at P left for the loop"""
        import ttnn
        toks, m = self.pending, self.model
        self.pending = None
        self.ring, self.slot, self.prev = 0, 0, None
        for p, keep in tf_pairs(len(toks)):
            nxt = toks[p + 2] if p + 2 < len(toks) else toks[-1]
            m.write_ple(m.ple_host(self._ple_rows(toks[:p], toks[p], toks[p + 1])))
            m.step(self._main_state(toks[p], toks[p + 1], p, {FORCED: 1, FORCED_E0: toks[p + 1], FORCED_E1: nxt}))
            self.draft.step(None)
            if keep == 2:
                self.ring, self.slot, self.prev = self.ring + 2, self.slot ^ 1, 1
            else:
                self.ring, self.prev = self.ring + 1, 0
        ttnn.synchronize_device(self.mesh)
        self.seq = list(toks)
        self._first_state(len(toks) - 1)

    def step(self, force=None):
        """force: a prompt token (teacher forcing from the zero state: collected, run at the first step without force); else one step of the
        loop: the tokens it commits (1 or 2)"""
        import ttnn
        if force is not None:
            if self.pending is None:
                raise RuntimeError("R7: a forced token after the loop started")
            self.pending.append(int(force))
            return 0
        if self.pending is not None:
            self._teacher_force()
        if self.p + 1 >= self.C:
            raise RuntimeError(f"R7: the step's row 1 at {self.p + 1} is past the allocated context {self.C}")
        m = self.model
        if self.first is not None:
            m.step(self.first)
            self.draft.step(None)
            self.first = None
        elif self.trace is not None:
            self._guard.check()
            ttnn.execute_trace(self.mesh, self.trace, cq_id=0, blocking=False)
        else:
            m.step(None)
            self.draft.step(None)
        rec = ttnn.to_torch(ttnn.from_device(self.out_v, blocking=True)).reshape(-1)[:32].tolist()
        accept, a0, a1, pm = (int(v) for v in rec[:4])
        dn, tn, pn = (int(v) for v in rec[16:19])
        out = commit(accept, a0, a1, self.dd)
        if self.check_records and (pm != self.p or tn != out[-1] or pn != self.p + 1 + accept):
            raise RuntimeError(f"R7: the step's records disagree with the host's commit (p {self.p}: main {rec[:4]}, draft {rec[16:19]})")
        if self.real_draft:  # (the loop's first step offers a placeholder, not a draft)
            self.offered += 1
            self.accepted += accept
        self.real_draft = True
        self.seq += out
        self.ring, self.slot, self.prev = self.ring + 1 + accept, self.slot ^ accept, accept
        self.p, self.t, self.dd = pn, tn, dn
        m.write_ple(m.ple_host(self._ple_rows(self.seq[:-1], tn, dn)))
        return out

    def spec_counts(self):
        """(accepted, offered) drafts of the request so far"""
        return self.accepted, self.offered

    def stop(self):
        import ttnn
        ttnn.synchronize_device(self.mesh)

    def reset(self):
        """the zero state: GDN states, conv histories (model.reset), the PLE ring, both models' feed counters; the QSA caches stay"""
        import ttnn
        self.model.reset()
        self.draft.reset()
        rows, cols = tuple(self.model.ple_ring_t.shape)[-2:]
        z = torch.zeros(self.d.n * rows, cols)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(z, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0)),
            self.model.ple_ring_t)
        self.p, self.seq, self.pending, self.first = 0, [], None, None
        self.ring, self.slot, self.prev = 0, 0, None

    def close(self):
        import ttnn
        if self.model is not None:
            if self.trace is not None:
                ttnn.release_trace(self.mesh, self.trace)
                self.trace = None
            self.ple.close()
            self.model = self.draft = None

    # ---- the hand-off ----------------------------------------------------------------------------------------------------------------------
    def _demo_host(self) -> dict:
        """host copies of the demo's per-request state (r6_engine's): conv history rows, the PLE history, the kept raw keys of the 12 QSA
        layers and of the MTP layer"""
        import ttnn
        cat = ttnn.ConcatMeshToTensor(self.mesh, dim=0)
        n = self.d.n
        hist = [[None] * len(self.gdn_hist) for _ in range(n)]
        for g, t in enumerate(self.gdn_hist):
            a = ttnn.to_torch(t, mesh_composer=cat).reshape(n, -1, t.shape[-1])
            for c in range(n):
                hist[c][g] = a[c, :3].to(torch.bfloat16)
        ple = ttnn.to_torch(self.view.ple_history, mesh_composer=cat).reshape(n, 9, 4, -1).to(torch.bfloat16)
        kept = [ttnn.to_torch(q[4], mesh_composer=cat).reshape(n, 32, -1)[0].to(torch.bfloat16) for q in self.qsa + [self.mtp_q]]
        return dict(history=hist, ple_history=ple, kept_raw=kept)

    def hist_image_init(self, copies: int):
        """the hand-off's conv-history image (RESIDENT_HIST_IMAGE): "scatter" (the default) keeps hist_scatter_maps' four maps (118 MB) and
        a bf16 buffer per phase (37.7 MB each), refilled each hand-off; "full" builds the float32 image
        with _hist_host each time, as before (an A/B's base)"""
        self.hist_image = os.environ.get("RESIDENT_HIST_IMAGE", "scatter")
        if self.hist_image not in ("scatter", "full"):
            raise ValueError(f"RESIDENT_HIST_IMAGE={self.hist_image}: scatter or full")
        self._hist_maps, self._hist_bufs = None, [None] * HIST_PHASES
        if self.hist_image == "scatter":
            self._hist_maps, self._hist_shape = hist_scatter_maps(self.model, self.state, copies, self.d.n)
            self._hist_bufs = [torch.zeros(self._hist_shape, dtype=torch.bfloat16) for _ in range(HIST_PHASES)]

    def _hist_scatter(self, history, position: int):
        """the conv-history image of `history` (history[chip][copy]: the demo's [3, conv_ch] bf16 rows) at the hand-off position: the phase's
        bf16 buffer with the phase's map applied; every other element stays zero (a buffer only ever takes its own phase's map). Bit for bit
        _hist_host's image (the values are bf16 already; tests/test_r7_hist_image.py). A buffer is refilled at a later hand-off only, after
        this request's steps have synchronized, so the upload has read it by then."""
        n, copies = self.d.n, len(history[0])
        phase = position % HIST_PHASES
        dst, src = self._hist_maps[phase]
        buf = self._hist_bufs[phase].view(-1)
        rows = torch.stack([torch.stack([history[c][g] for c in range(n)]) for g in range(copies)]).reshape(-1)
        buf[dst] = rows[src].to(torch.bfloat16)
        return self._hist_bufs[phase]

    def images_from_demo(self, demo: dict, position: int) -> dict:
        """the verify model's host images at the hand-off: hist (the conv history's pair ring at ring = position: bf16 by the scatter maps,
        or float32 by _hist_host under RESIDENT_HIST_IMAGE=full; the same values), ple_ring (16 slots, position mod 16), raw_ring (the 12 QSA
        layers' open-block raw keys, then the MTP layer's)"""
        import r6_handoff as H
        n, st = self.d.n, self.state
        if self.hist_image == "scatter":
            hist = self._hist_scatter(demo["history"], position)
        else:
            st.pos = position
            for c in range(n):
                for g in range(len(self.gdn_hist)):
                    st.hist[g][c] = demo["history"][c][g].float()
            hist = self.model._hist_host([st] * self.model.launch_rows, ring=position)  # (the verify model's rows: its tiles' width; smoke-mtp-a)
        ple = np.asarray(demo["ple_history"].float().numpy())
        ring = H.ple_ring_device_image(H.ple_ring_start([ple[c] for c in range(n)], position, slots=PLE_RING_VERIFY))
        sel = torch.from_numpy(H.ring_select_rows(position))
        raw = [sel @ k.float() for k in demo["kept_raw"]]
        return dict(hist=hist, ple_ring=torch.from_numpy(ring.astype(np.float32)), raw_ring=raw)

    def _handoff(self, position: int):
        import ttnn
        m = self.model
        m._page_copy(self.gdn_copies)
        img = self.images_from_demo(self._demo_host(), position)
        per_chip = ttnn.ShardTensorToMesh(self.mesh, dim=0)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(img["hist"], dtype=ttnn.bfloat16, mesh_mapper=per_chip), m.hist_t)
        ring = img["ple_ring"].reshape(-1, img["ple_ring"].shape[-1])
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(ring, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=per_chip), m.ple_ring_t)
        rep2 = demo_mapper(self.mesh)
        for q, raw in zip(self.qsa + [self.mtp_q], img["raw_ring"]):
            before = topology_of(q[3])
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(raw.reshape(tuple(q[3].shape)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep2), q[3])
            if topology_of(q[3]) != before:
                raise RuntimeError(f"R7 hand-off: the demo's raw-key ring of layer {q[0]} changed topology {before} -> {topology_of(q[3])}")
