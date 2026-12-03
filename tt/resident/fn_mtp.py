"""P1 R7.2: Qwen3.8-Flash-Next's MTP draft layer (`mtp.*`) for the resident engine, CPU only.

- Weights: the BF16 checkpoint (the pack has no MTP, ADR-013) read under the backbone's names (MtpSource: `model.language_model.layers.0.*`
  -> `mtp.layers.0.*`, the final mixer -> `mtp.hyper_connection_mixer.*`; the MTP layer's tensors are named as a backbone QSA layer's), so
  the backbone's loaders build it as layer 0 of a one-layer model: flashnext.qsa_layer (its QSA mixer), flashnext.hc_grs / hc_final (its two
  GRs and its final mixer), fn_moe.PackMoe.layer (its router, shared expert and 512 routed experts: MtpMoe). The routed experts on device
  come from the demo's BF4 cache (`mtp/layer-00`, flashnext.routed_from_cache's layout). The LM head is the backbone's (shared).
- The input fusion (the demo's reference.mtp_input_fusion): for the token's embedding e and the backbone's residual R [4, 2560] after its
  last layer (before the final mixer), branch b of the MTP's starting residual is fc_hidden(norm_4H(R))_b + fc_embedding(norm(e)), the norms
  zero-centred RMSNorms with fp32 variance and (1 + w) — norm_4H over the 10,240 values of R, fc_hidden shared by the branches.
- The reference step (mtp_step): the fused residual as the hyper-connection state (HcRefR0), then torch_step's one layer (QSA with the MTP's
  own caches, the MoE as the TP router routes it), its final mixer and the LM head: the draft logits. The MTP row at position p takes
  (h_p, token p + 1) and drafts token p + 2 (tt/resident/mtp_ref.py).

    python fn_mtp.py check [--rows 4]   the fusion against the demo's reference.mtp_input_fusion, the step against the demo's MTP layer
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CHECKPOINT = Path("/home/ttuser/experiments/strata/strata-data/checkpoint/f5d08274bafd")
LM, MTP = "model.language_model.", "mtp."
H, B, EPS = 2560, 4, 1e-6


class MtpSource:
    """Checkpoint-named float32 tensors of the MTP from the BF16 checkpoint, under the backbone's names (layer 0, the final mixer)."""

    def __init__(self, ckpt: Path = CHECKPOINT):
        self.dir = Path(ckpt)
        self.map = json.loads((self.dir / "model.safetensors.index.json").read_text())["weight_map"]
        self._open = {}

    @staticmethod
    def name(n: str) -> str:
        if n.startswith(LM + "layers.0."):
            return MTP + "layers.0." + n[len(LM + "layers.0."):]
        if n.startswith(LM + "hyper_connection_mixer."):
            return MTP + n[len(LM):]
        return n

    def _file(self, n: str):
        from safetensors import safe_open
        shard = self.map[n]
        if shard not in self._open:
            self._open[shard] = safe_open(str(self.dir / shard), framework="pt")
        return self._open[shard]

    def get(self, name: str, lead=None) -> torch.Tensor:
        n = self.name(name)
        f = self._file(n)
        if lead is None:
            return f.get_tensor(n).float()
        return f.get_slice(n)[int(lead[0]):int(lead[1])].float()

    def layer(self, i: int, name: str) -> torch.Tensor:
        assert i == 0, "the MTP has one layer"
        return self.get(f"{LM}layers.0.{name}")


def mtp_moe(src: MtpSource):
    """fn_moe.PackMoe over the MTP's tensors: layer(0) is the MTP's MoE (router, shared expert, routed experts on the BF4 grid)"""
    import fn_moe as M

    class MtpMoe(M.PackMoe):
        def __init__(self, s):
            self.src = s

        def get(self, name: str, lead=None) -> torch.Tensor:
            return self.src.get(name, lead)

    return MtpMoe(src)


def fusion_weights(src: MtpSource) -> dict:
    return dict(ne=src.get(MTP + "pre_fc_norm_embedding.weight"), nh=src.get(MTP + "pre_fc_norm_hidden.weight"),
                fe=src.get(MTP + "fc_embedding.weight"), fh=src.get(MTP + "fc_hidden.weight"))


def zc_rms(x: torch.Tensor, w: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """reference.zero_centered_rms_norm in fp32: x rsqrt(mean x^2 + eps) (1 + w)"""
    x = x.float()
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * (1.0 + w.float())


def fusion_e(e: torch.Tensor, fw: dict, eps: float = EPS) -> torch.Tensor:
    """the fusion's embedding half fc_embedding(norm(e)) [..., 2560] in fp32: a function of the token alone (R7.2 (1): the draft model's
    token state carries it, E; the device adds fc_hidden(norm_4H(R)) to it)"""
    return zc_rms(e[..., :H], fw["ne"], eps) @ fw["fe"].float().T


def fusion(e: torch.Tensor, R: torch.Tensor, fw: dict, eps: float = EPS) -> torch.Tensor:
    """reference.mtp_input_fusion in fp32: e [..., 2560] (the token's embedding), R [..., 4, 2560] or [..., 10240] (the backbone's
    residual) -> the MTP's starting residual [..., 4, 2560]: branch b = fc_hidden(norm_4H(R))_b + fc_embedding(norm(e))"""
    emb = fusion_e(e, fw, eps)
    lead = R.shape[:-2] if R.shape[-2:] == (B, H) else R.shape[:-1]
    hid = zc_rms(R.reshape(*lead, B * H), fw["nh"], eps).reshape(*lead, B, H) @ fw["fh"].float().T
    return hid + emb.unsqueeze(-2)


TABLES = Path("/home/ttuser/experiments/strata/strata-data/tt-cache/caches")


def embed_table(src) -> torch.Tensor:
    """[VOCAB, 2560] bf16: the pack's token embedding as flashnext.embed rounds it (the main model's x0 rows; R7.2 (1)(B): the draft
    hub's table for the main model's next x0)"""
    import flashnext as F
    return src.get(F.LM + "embed_tokens.weight").bfloat16()


def te_table(src, fw: dict, tier: str = "Q2_0", root: Path = TABLES, chunk: int = 8192, log=print) -> torch.Tensor:
    """[VOCAB, 2560] bf16: fusion_e of every token's embedding row (fp32, rounded to bf16 once) — the draft model's E by token id, the
    main hub's table (R7.2 (1)(B)). Cached once under root / mtp-te-pack-<tier>-<pack identity>-<the fusion weights' hash> (te.pt and a
    manifest), like the other resident caches."""
    import hashlib
    import time
    h = hashlib.sha256()
    for k in ("ne", "fe"):
        h.update(fw[k].float().contiguous().numpy().tobytes())
    d = Path(root) / f"mtp-te-pack-{tier}-{src.pack.identity()}-{h.hexdigest()[:12]}"
    if (d / "te.pt").exists():
        return torch.load(d / "te.pt", weights_only=True)
    t0 = time.time()
    E = embed_table(src)
    out = torch.empty(E.shape[0], H, dtype=torch.bfloat16)
    for i in range(0, E.shape[0], chunk):
        out[i: i + chunk] = fusion_e(E[i: i + chunk].float(), fw).bfloat16()
    d.mkdir(parents=True, exist_ok=True)
    torch.save(out, d / "te.part")
    (d / "te.part").rename(d / "te.pt")
    (d / "manifest.json").write_text(json.dumps(dict(shape=list(out.shape), dtype="bfloat16", tier=tier, pack=src.pack.identity(),
                                                     fusion_weights=h.hexdigest(), rows="fn_mtp.fusion_e(embed_table(src).float())",
                                                     seconds=round(time.time() - t0, 1)), indent=1) + "\n")
    log(f"te_table: {out.shape[0]} rows in {time.time() - t0:.0f} s -> {d}")
    return out


def te_check(src, fw: dict, te: torch.Tensor, ids) -> dict:
    """rows ids of te against fusion_e of flashnext.embed's rows (the host fusion verify3 ran): max |diff| and bf16-exact rows"""
    import flashnext as F
    e = torch.stack([r[:H] for r in F.embed(src, list(ids))])
    want = fusion_e(e, fw)
    got = te[list(ids)].float()
    wb = want.bfloat16().float()
    return dict(max_abs=float((got - want).abs().max()), rel=_rel(got, want), rows=len(ids),
                exact_bf16_rows=int(sum(torch.equal(got[k], wb[k]) for k in range(len(ids)))),
                bf16_diff_elems=int((got != wb).sum()))  # (the table's fp32 sums in another order: a rounding flip here and there)


def quarter_table(mesh, t: torch.Tensor):
    """a [rows, 2560] bf16 table on the mesh as column quarters: chip c's DRAM tensor [rows, 640] (row-major, a 1280 B page a row) holds
    columns 640 c .. — the hub reads its chip's slice of a row by id (mlp_hub.cpp feed_hc)"""
    import ttnn
    return ttnn.from_torch(t.bfloat16().contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1))


def mtp_weights(d, src: MtpSource | None = None, exact: bool = False) -> dict:
    """The MTP as a one-layer model's weights (ResidentModel / torch_step with layers = interval = 1): w (attn: its QSA mixer, out, mlp []),
    grs [(0, attn), (0, mlp)], final, lay (its fn_moe MoeLayer: router, shared expert, experts), fw (the fusion's)"""
    import flashnext as F
    src = src or MtpSource()
    attn, out = F.qsa_layer(src, 0, d)
    q = dict(quant=lambda w_: w_.float()) if exact else {}  # (exact: the GRs unrounded, the shared expert raw — the check's)
    g = F.hc_grs(src, [0], **q)
    return dict(w=dict(gdn=[], attn=[attn], mlp=[], out=[out]), grs=[g[(0, "attn")], g[(0, "mlp")]],
                final=dict(F.hc_final(src, **q), inject=False), lay=mtp_moe(src).layer(0, "raw" if exact else "bf8"), fw=fusion_weights(src))


def hc_ref_r0(grs: list, final: dict, R0: torch.Tensor):
    """fn_hc.HcRef whose step starts from R0 [4, 2560] (the fused residual) instead of x0 on every branch"""
    import fn_hc

    class HcRefR0(fn_hc.HcRef):
        def start(self, x0: torch.Tensor):
            self.R = R0.float().clone()
            self.trace = []
            self.log = [dict(kind="start", R=self.R.clone())]

    return HcRefR0({(0, "attn"): grs[0], (0, "mlp"): grs[1]}, final=final)


def mtp_step(e: torch.Tensor, R: torch.Tensor, d, mw: dict, st, head: list, mm=None, log: list | None = None, mlp_fn=None) -> tuple:
    """One MTP row at st.pos: e the embedding of token p + 1, R the backbone's residual after its last layer at p ([4, 2560]); st the MTP's
    State (0 GDN, 1 attention layer: its KV rows and QSA caches, updated in place); head the backbone's LM head (per chip, as torch_step's
    w["head"]). Returns (the MTP's residual [4, 2560], the per-chip logits, the draft = their argmax)."""
    from qwen36_resident.common import HIDDEN
    from qwen36_resident.model import torch_step
    from r3_check import router_mlp_fn
    R0 = fusion(e, R, mw["fw"])
    hc = hc_ref_r0(mw["grs"], mw["final"], R0)
    w = dict(mw["w"], head=head)
    res, logits = torch_step(torch.zeros(HIDDEN), d, w, st, 1, 1, lm_head=True, mm=mm, hc=hc,
                             mlp_fn=mlp_fn or router_mlp_fn([mw["lay"]], log=log))
    full = torch.cat([lg[: d.vocab_chip] for lg in logits])
    return res, logits, int(full.argmax())


def mtp_moe_device(mesh, lay) -> dict:
    """ResidentModel(moe=) for the MTP: its routed experts from the demo's BF4 cache (mtp/layer-00, the backbone layers' layout, 128 a
    chip), the shared expert's and the router's bank streams of [lay] (fn_moe, as r5_model's)"""
    import ttnn
    import flashnext as F
    import fn_moe as M
    base = F.bf4_cache_dir() / "mtp" / "layer-00"
    w01 = ttnn.load_tensor(str(base / "w0_w1_dtype_BFLOAT4_B_layout_TILE.tensorbin"), device=mesh)
    w2 = ttnn.load_tensor(str(base / "w2_dtype_BFLOAT4_B_layout_TILE.tensorbin"), device=mesh)
    return mtp_moe_from(mesh, lay, w01, w2)


def mtp_moe_from(mesh, lay, w01, w2) -> dict:
    """mtp_moe_device's dict with the routed experts given (P1 R7 engine: the demo MoE's MTP pair, expert_streamer.layer(0, namespace="mtp"),
    used in place)"""
    import ttnn
    import fn_moe as M
    w01, w2 = [w01], [w2]
    order = M.live_ring_order(mesh)
    shared = [[M.shared_bank_stream([lay], chip, order.index(b)) for b in range(M.RING)] for chip in range(M.CHIPS)]
    router = [[M.router_bank_stream([lay], order.index(b), chip) for b in range(M.RING)] for chip in range(M.CHIPS)]
    sh, _ = M.bank_streams_tensor(mesh, shared, ttnn.bfloat8_b)
    rt, _ = M.bank_streams_tensor(mesh, router, ttnn.bfloat16)
    return dict(w01=w01, w2=w2, shared=sh, router=rt, ring_order=order)


def mtp_model(mesh, d, mw: dict, head: list, max_pos: int, moe: dict | None = None, timeline: bool = False, dump: bool = False,
              fuse: bool = False, st=None, **feed):
    """The draft model (R7.2, the two-model route): one layer — the MTP's QSA mixer with its own caches, its MoE (moe: mtp_moe_device;
    None: fake routed experts, zeroed), its two GRs and final mixer — and the LM head (head: the backbone's per-chip weights); a verify of 2
    rows whose step starts from the fused residual (hc r0: token_state(r0=[2, 4, 2560])). fuse (R7.2 (1)): the fusion on device, from
    token_state(r0=[2, 5, 2560]) = the backbone's residual h (4 branches) and fusion_e of the rows' tokens. feed (R7.2 (1)(B), the hub-fed
    loop): ResidentModel's embed (the embedding's quarter table), tok, feed_peer (the main model's token state), feed_out, head_share. st:
    its State (default: a fresh one at position 0; R7.2 (3) tpot --mtp: r2_check.seeded_state)"""
    import fn_moe as M
    from qwen36_resident.model import ResidentModel, State
    from r3_check import router_inputs
    if moe is None:
        moe = router_inputs(mesh, [mw["lay"]], M.live_ring_order(mesh), None)
    st = State(d, 0, 1, 0, max_pos, zero=True) if st is None else st
    return ResidentModel(mesh, d, dict(mw["w"], head=head), st, 1, 1, lm_head=True, verify=True, moe=moe, timeline=timeline,
                         hc=dict(grs=mw["grs"], final=mw["final"], r0=True, dump=dump, fuse=mw["fw"] if fuse else None), **feed)


def draft_dims(d, vocab: int):
    """(P1 R7 lever: a reduced draft vocabulary) the draft model's Dims with its LM head over the first `vocab` token ids — the tokenizer's
    low ids, its most frequent merges — so the draft's argmax index is the token id itself (the hubs need no map); a multiple of 4 x 32"""
    from qwen36_resident.model import Dims
    if vocab <= 0 or vocab % (d.n * 32) or vocab > (d.vocab_chip * d.n if d.vocab else vocab):
        raise ValueError(f"the draft vocabulary {vocab}: a positive multiple of {d.n * 32}, at most the model's")
    return Dims(d.n, d.banks, vocab=vocab)


def draft_head(src, dd) -> list:
    """the LM head's first dd.vocab_chip x n rows, per chip [HIDDEN, dd.vocab] (flashnext.load_model's layout for that vocabulary): chip c
    rows c dd.vocab_chip .., HEAD_DT"""
    import qwen36_resident.model as model_mod
    from qwen36_resident.common import HIDDEN, HIDDEN_REAL
    W = src.get("lm_head.weight")[: dd.vocab_chip * dd.n].float()
    out = []
    for c in range(dd.n):
        m = torch.zeros(HIDDEN, dd.vocab)
        m[:HIDDEN_REAL, : dd.vocab_chip] = W[c * dd.vocab_chip:(c + 1) * dd.vocab_chip].T
        out.append(model_mod.quantize(m, model_mod.HEAD_DT))
    return out


def draft_head_args(src, d, vocab: int, main, head: list):
    """(the draft's Dims, its LM head's per-chip weights, mtp_model's sharing kwargs): vocab 0 — the full vocabulary, the main model's LM
    head tensor (head_share; main None: a copy of `head`); vocab > 0 — the reduced draft vocabulary (draft_dims), a head of its own"""
    if not vocab:
        return d, head, (dict(head_share=main) if main is not None else {})
    dd = draft_dims(d, vocab)
    return dd, draft_head(src, dd), {}


def _rel(a, b) -> float:
    a, b = a.float().flatten(), b.float().flatten()
    return float((a - b).norm() / (b.norm() + 1e-30))


def check(ns) -> dict:
    """(1) fusion against the demo's reference.mtp_input_fusion (the MTP's weights, random residuals, real embedding rows); (2) with
    --step: rows of the MTP layer at positions 0 .. rows - 1 (one sequence) through mtp_step with the weights unrounded (the device's
    rounding points kept) against the demo's own MTP layer (tt/resident/mtp_ref.py mtp_head, float32) — the residual, the logits over
    --vocab rows of the LM head (the checkpoint's) and their argmax"""
    import importlib
    torch.manual_seed(7)
    src = MtpSource()
    fw = fusion_weights(src)
    ref = importlib.import_module("models.demos.blackhole.qwen38_flash_next.reference")
    toks = [int(t) for t in torch.randint(0, 248320, (ns.rows,))]
    E = torch.stack([src.get(LM + "embed_tokens.weight", lead=(t, t + 1))[0] for t in toks])
    R = torch.randn(ns.rows, B, H) * ns.r_scale
    got = fusion(E, R, fw)
    want = ref.mtp_input_fusion(E, R.reshape(ns.rows, B * H), fw["ne"], fw["nh"], fw["fe"], fw["fh"], B, H, EPS).reshape(ns.rows, B, H)
    res = dict(fusion_rel=_rel(got, want), fusion_max_abs=float((got - want).abs().max()))
    print(f"fn_mtp check: {json.dumps(res)}", flush=True)
    if not ns.step:
        return res
    import flashnext as F
    import qwen36_resident.common as common
    import qwen36_resident.model as model_mod
    from qwen36_resident.model import Dims, State
    common.quantize = model_mod.quantize = F.quantize = lambda w_, dtype: w_.float()  # (the weights unrounded: r2_check --exact-blocks)
    mlp_fn = None
    if ns.exact:  # (and the MoE's: experts not on the BF4 grid, the shared expert raw, the router's fp32 logits from h exact)
        import fn_moe as M
        M.bf4 = lambda w_: w_.float()

        def mlp_fn(l, h, x):
            r = M.route(h, mw["lay"], math="exact")
            y = sum(M.routed_partial(h, mw["lay"], r, c) + M.shared_partial(h, mw["lay"], r.gate, c) for c in range(M.CHIPS))
            out = x.clone()
            out[:M.H] += y
            return out
    d = Dims(4, 8, vocab=ns.vocab)
    mw = mtp_weights(d, src, exact=ns.exact)
    W = src.get("lm_head.weight", lead=(0, ns.vocab))
    head = []
    for c in range(d.n):
        m = torch.zeros(common.HIDDEN, d.vocab)
        m[:H, : d.vocab_chip] = W[c * d.vocab_chip:(c + 1) * d.vocab_chip].T
        head.append(m)
    st = State(d, 0, 1, 0, max(64, ns.rows + 8), zero=True)
    import mtp_ref
    oracle, mods = mtp_ref.load(mtp_ref.PACK, "Q2_0")
    fuse, dec, final = mtp_ref.mtp_head(oracle, mods)
    rope = mods["model"].text_rope(oracle.config, batch=1, length=ns.rows, dtype=torch.float32)
    with torch.inference_mode():
        xin = fuse(E[None], R.reshape(1, ns.rows, B * H))
        out, _, _ = dec.forward(xin, input_ids=torch.tensor([toks]), position_embeddings=rope, attention_mask=mtp_ref.masks(0, ns.rows, ns.rows),
                                state=None)
        want_lg = final(out)[0] @ W.T  # [rows, vocab]
    rows = []
    for p in range(ns.rows):
        r_, lg, am = mtp_step(E[p], R[p], d, mw, st, head, mlp_fn=mlp_fn)
        g = torch.cat([x[: d.vocab_chip] for x in lg])
        rows.append(dict(p=p, residual_rel=_rel(r_.reshape(B, H), out[0, p].reshape(B, H)), logits_rel=_rel(g, want_lg[p]),
                         argmax=[am, int(want_lg[p].argmax())]))
        print(f"fn_mtp step {json.dumps(rows[-1])}", flush=True)
    res["step"] = rows
    return res


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("check",))
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--r-scale", type=float, default=1.0, help="check: the random residuals' scale")
    ap.add_argument("--step", action="store_true", help="check: also the MTP layer against the demo's (loads its MoE and LM head)")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--exact", action="store_true", help="check --step: every device rounding of the weights off (GRs, experts, shared, router)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out")
    ns = ap.parse_args(argv)
    torch.set_num_threads(ns.threads)
    res = check(ns)
    if ns.out:
        Path(ns.out).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
