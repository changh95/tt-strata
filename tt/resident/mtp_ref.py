"""R7.0b: the MTP head's greedy draft acceptance on a served stream, on the CPU (Ref A' backbone, the checkpoint's MTP layer; no device).

The Ref A' items (strata-data/ref/prefill-ab/items.jsonl: a speed prompt and the demo's 256 greedy tokens; ref.tsv: Ref A''s own argmax per
position) are run through the demo's CPU oracle (tt/ref/ref_oracle.py: float32 math, every backbone weight and the n-gram rows from the Q2_0
pack) for the layer-47 residual h_p (the 4 x 2560 hyper-connection state before the final mixer). The MTP head then runs as the demo builds it
(reference.mtp_input_fusion: fc_embedding(norm(embed(t))) + fc_hidden(norm(h)) per branch; one QSA decoder layer with its hyper-connections
and its 512-expert MoE, `mtp.layers.0.*`; its final mixer `mtp.hyper_connection_mixer`; the shared lm_head), all from the checkpoint (the
pack has no MTP, ADR-013):

- teacher-forced, row p = (h_p, token p + 1) at position p, causal over the MTP's own rows: d1(p) = its argmax, the draft of token p + 2;
- chained from row p: row p + 1 = (the MTP row p's output residual, d1(p)) -> d2(p), row p + 2 = (row p + 1's residual, d2(p)) -> d3(p),
  each a decode step on the MTP state of rows 0 .. p (the demo's draft chain, ttnn/mtp_v2.py forward_draft).

Greedy acceptance against the verifier (Ref A''s argmax a(q) at position q, the backbone's next token after the true prefix): draft j of row
p is accepted when drafts 1 .. j all equal a(p + 1), a(p + 2), ...; counted on the generated positions where the stream is the verifier's own
(ids[q + 1] == a(q) over the window). Reports per-depth acceptance and the expected tokens per verify pass for K = 1, 2, 3 drafts.

Run (CPU only; ~4-8 GB, minutes; leave the engine's cores alone with nice and few threads):
  TT_VISIBLE_DEVICES= nice -n 19 python mtp_ref.py --item s5-code-review-1000-r0 --threads 4 --out mtp-acc.json
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ref"))
sys.path.insert(0, str(HERE.parent / "quant"))

REF_AB = Path("/home/ttuser/experiments/strata/strata-data/ref/prefill-ab")
CHECKPOINT = "/home/ttuser/experiments/strata/strata-data/checkpoint/f5d08274bafd"
PACK = "/home/ttuser/experiments/strata/strata-data/packs/ista-qwen3.8-flash-next-gsq-rco"


def load(pack: str, tier: str):
    """the patched CPU oracle with the pack's backbone (ref_a.run's Ref A' setup): (oracle, modules)"""
    import torch
    import pack_source
    import ref_oracle
    the_pack = pack_source.Pack.from_dir(pack, tier)

    def patch(ck):
        pack_source.install(ck.Qwen38Checkpoint, None, the_pack, torch.float32)
    return ref_oracle.load(CHECKPOINT, ref_oracle.DEFAULT_ROOT, patch=patch)


def mtp_head(oracle, mods):
    """the MTP head from the checkpoint: (fuse(embedding [., 2560], hidden [., 10240]) -> [., 10240], decoder layer, final mixer)"""
    PKG = "models.demos.blackhole.qwen38_flash_next"
    qsa, gr, moe, layer, model = (importlib.import_module(f"{PKG}.tt.{m}") for m in ("qsa", "gr", "moe", "layer", "model"))
    ref = importlib.import_module(f"{PKG}.reference")
    ck, cfg, pl = oracle.checkpoint, oracle.config, oracle.placement
    dims = qsa.Qwen38QSADimensions(
        hidden_size=cfg.hidden_size, query_heads=cfg.qsa_query_heads, kv_heads=cfg.qsa_kv_heads, head_dim=cfg.qsa_head_dim,
        rope_dim=cfg.qsa_rope_dim, index_query_heads=cfg.index_query_heads, index_kv_heads=cfg.index_kv_heads,
        index_head_dim=cfg.index_head_dim, token_budget=cfg.index_budget, compress_ratio=cfg.index_compress_ratio)
    names = {"qg": "q_proj.weight", "k": "k_proj.weight", "v": "v_proj.weight", "out": "o_proj.weight", "q_norm": "q_norm.weight",
             "k_norm": "k_norm.weight", "index_qk": "indexer.index_qk_proj.weight", "index_q_norm": "indexer.q_layernorm.weight",
             "index_k_norm": "indexer.k_layernorm.weight"}
    w = {f: ck.tensor("mtp.layers.0.self_attn." + n) for f, n in names.items()}
    attn = qsa.Qwen38QSA(qsa.Qwen38QSAWeights(layer_idx=cfg.num_hidden_layers, dimensions=dims, rms_norm_eps=cfg.rms_norm_eps, **w))
    dec = layer.Qwen38DecoderLayer(
        layer_index=cfg.num_hidden_layers, attention=attn,
        attention_gr=gr.Qwen38GatedResidual(gr.Qwen38GatedResidualWeights.from_mtp_checkpoint(ck, pl, block="attn")),
        mlp=moe.Qwen38MoE(moe.Qwen38MoEWeights(ck, pl, mtp_layer_index=0)),
        mlp_gr=gr.Qwen38GatedResidual(gr.Qwen38GatedResidualWeights.from_mtp_checkpoint(ck, pl, block="mlp")),
        ple=None)
    final = model.Qwen38FinalMixer(model.Qwen38FinalMixerWeights.from_mtp_checkpoint(ck, pl))
    ne, nh = ck.tensor("mtp.pre_fc_norm_embedding.weight"), ck.tensor("mtp.pre_fc_norm_hidden.weight")
    fe, fh = ck.tensor("mtp.fc_embedding.weight"), ck.tensor("mtp.fc_hidden.weight")

    def fuse(e, h):
        return ref.mtp_input_fusion(e, h, ne, nh, fe, fh, cfg.residual_branches, cfg.hidden_size, cfg.rms_norm_eps)
    return fuse, dec, final


def masks(T0: int, n: int, total: int):
    """the causal additive mask of rows T0 .. T0 + n - 1 over keys 0 .. total - 1, [1, 1, n, total] (tt/model.py forward's)"""
    import torch
    q = torch.arange(T0, T0 + n).view(n, 1)
    k = torch.arange(total).view(1, total)
    return torch.where(k <= q, torch.tensor(0.0), torch.tensor(torch.finfo(torch.float32).min)).view(1, 1, n, total)


def truncate(state, n: int):
    """the MTP layer's QSA state of its first n rows (the CPU state is append-only per position)"""
    import dataclasses
    a = state.attention
    return dataclasses.replace(state, attention=dataclasses.replace(
        a, raw_index_keys=a.raw_index_keys[:, :n].clone(), keys=a.keys[:, :, :n].clone(), values=a.values[:, :, :n].clone()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--item", default="s5-code-review-1000-r0")
    ap.add_argument("--pack", default=PACK)
    ap.add_argument("--tier", default="Q2_0")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--depth", type=int, default=3, help="drafts chained per row (K)")
    ap.add_argument("--rows", type=int, default=0, help="the generated rows to chain from (0: all)")
    ap.add_argument("--hidden-cache", help="a .pt for the layer-47 residuals (written once, read after)")
    ap.add_argument("--out")
    ns = ap.parse_args(argv)
    import torch
    torch.set_num_threads(ns.threads)
    t_start = time.monotonic()
    items = {json.loads(l)["name"]: json.loads(l)["ids"] for l in open(REF_AB / "items.jsonl")}
    meta = json.loads((REF_AB / "meta.json").read_text())
    seg = {s["name"]: s for s in json.loads((REF_AB / "ref.tsv.seg.json").read_text())["segments"]}
    ids, plen = items[ns.item], meta[ns.item]["prompt_len"]
    lines = (REF_AB / "ref.tsv").read_text().splitlines()[seg[ns.item]["first_line"]:seg[ns.item]["end_line"]]
    a = [int(x.split("\t")[3]) for x in lines]  # (Ref A''s argmax at position q: the verifier's next token)
    T = len(ids)
    oracle, mods = load(ns.pack, ns.tier)
    cfg = oracle.config
    x = torch.tensor([ids], dtype=torch.long)
    rope = mods["model"].text_rope(cfg, batch=1, length=T + ns.depth, dtype=torch.float32)
    with torch.inference_mode():
        # the backbone's layer-47 residual of every position (or the cache)
        if ns.hidden_cache and Path(ns.hidden_cache).exists():
            hid = torch.load(ns.hidden_cache)
            assert hid["item"] == ns.item and hid["h"].shape[1] == T
            h47 = hid["h"]
        else:
            h47 = oracle.model_io.embed(x).repeat(1, 1, cfg.residual_branches)
            mask = masks(0, T, T)
            for i in range(cfg.num_hidden_layers):
                t0 = time.monotonic()
                lay = oracle.layer(i)
                h47, st, aux = lay.forward(h47, input_ids=x, position_embeddings=tuple(r[:, :T] for r in rope), attention_mask=mask,
                                           state=None)
                del st, aux
                oracle._layers.pop(i, None)
                del lay
                gc.collect()
                print(f"backbone layer {i + 1}/{cfg.num_hidden_layers}: {time.monotonic() - t0:.1f} s", flush=True)
            if ns.hidden_cache:
                torch.save({"item": ns.item, "h": h47}, ns.hidden_cache)
        fuse, dec, final = mtp_head(oracle, mods)
        lm = torch.cat([oracle.model_io.lm_head_weight_shard(d) for d in range(4)], dim=0)  # [248320, 2560]
        emb = lambda t: oracle.model_io.embed(torch.tensor([t], dtype=torch.long))  # noqa: E731  ([1, n, 2560])
        argmax = lambda r: [int(v) for v in (final(r)[0] @ lm.T).argmax(-1).tolist()]  # noqa: E731  (residual rows -> tokens)
        # teacher-forced MTP rows 0 .. T - 2: (h_p, token p + 1)
        t0 = time.monotonic()
        xin = fuse(emb(ids[1:]), h47[:, : T - 1])
        out, mstate, _ = dec.forward(xin, input_ids=x[:, 1:], position_embeddings=tuple(r[:, : T - 1] for r in rope),
                                     attention_mask=masks(0, T - 1, T - 1), state=None)
        print(f"MTP teacher-forced rows: {time.monotonic() - t0:.1f} s", flush=True)
        rows = [p for p in range(plen - 1, T - 1 - ns.depth)]  # (rows whose draft lands in the generated tokens)
        if ns.rows:
            rows = rows[: ns.rows]
        d1 = []
        for k in range(0, len(rows), 64):
            d1 += argmax(out[:, rows[k: k + 64]])
        chains = []
        t0 = time.monotonic()
        for p, first in zip(rows, d1):
            ch, res, tok = [first], out[:, p: p + 1], first
            if ns.depth > 1 and first == a[p + 1]:  # (a deeper draft matters only after an accepted one)
                st = truncate(mstate, p + 1)
                for j in range(1, ns.depth):
                    q = p + j  # (the chained row's position)
                    xr = fuse(emb([tok]), res)
                    res, st, _ = dec.forward(xr, input_ids=torch.tensor([[tok]]), position_embeddings=tuple(r[:, : q + 1] for r in rope),
                                             attention_mask=masks(q, 1, q + 1), state=st)
                    tok = argmax(res)[0]
                    ch.append(tok)
                    if tok != a[p + 1 + j]:
                        break
            chains.append(ch)
        print(f"MTP chains from {len(rows)} rows: {time.monotonic() - t0:.1f} s", flush=True)
    # acceptance: draft j of row p against a(p + j) (the verifier after the true prefix), on rows where the stream is the verifier's own
    acc = [[0, 0] for _ in range(ns.depth)]
    accepted = []
    for p, ch in zip(rows, chains):
        if any(ids[q + 1] != a[q] for q in range(p + 1, p + 1 + ns.depth) if q + 1 < T):
            continue  # (the stream leaves the verifier's greedy path inside the window)
        n = 0
        for j in range(ns.depth):
            if j > 0 and n < j:
                break
            acc[j][1] += 1
            if j < len(ch) and ch[j] == a[p + 1 + j]:
                acc[j][0] += 1
                n += 1
        accepted.append(n)
    res = dict(item=ns.item, prompt_len=plen, rows=len(rows), rows_on_greedy_path=len(accepted), depth=ns.depth,
               acceptance_by_depth=[dict(depth=j + 1, accepted=acc[j][0], tried=acc[j][1], rate=round(acc[j][0] / acc[j][1], 4) if acc[j][1] else None)
                                    for j in range(ns.depth)],
               tokens_per_pass={K: round(1 + sum(min(n, K) for n in accepted) / max(len(accepted), 1), 3) for K in range(1, ns.depth + 1)},
               mean_accepted=round(sum(accepted) / max(len(accepted), 1), 3), wall_s=round(time.monotonic() - t_start, 1),
               weights=dict(backbone=f"pack {ns.tier} (Ref A')", mtp="checkpoint BF16 (float32 math)"))
    print(json.dumps(res, indent=1), flush=True)
    if ns.out:
        Path(ns.out).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
