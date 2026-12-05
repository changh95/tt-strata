"""P1 R3: Flash-Next's routed MoE in the resident engine (docs/tt/resident-r3-moe.md). Run with RESIDENT_MODEL=flashnext; device modes
through tt/tools/resident_bench.py (the demo's environment, tt/resident on PYTHONPATH).

    python -m r3_check cpu    --pack DIR [--layers 0,1] [--rows 3]   real layers: the engine's reference (fn_moe) against the demo's CPU
                                                                      oracle, and the planned kernels' block arithmetic (fn_moe.emulate_*)
                                                                      on the experts packed exactly as the demo packs them
    python -m r3_check shared-dtype --pack DIR [--layers 0,24] [--rows 4]  CPU (ttnn host conversion): the MoE output against the demo
                                                                      oracle for the shared expert in bf4 / bf4+bf8 / bf8
    python -m r3_check precision --pack DIR [--layers 0,24,47] [--rows 32]  CPU, LoFi emulated: router variants, shared expert grids,
                                                                      the MoE half as the device computes it, against exact / the oracle
    python -m r3_check router-real --pack DIR [--layers 2,3,4,12,24,36,47]   CPU: router variants on Ref A''s real MoE inputs against
                                                                      its routing (top-10 set agreement)
    python -m r3_check lofi-study [--n-layers 4] [--steps 4]        CPU: the fixed mode's model through torch_step exact / with LoFi
    python -m r3_check upload [--E 8]                                 device, no kernels: the host builders' tensors on the mesh (the demo's
                                                                      memory config for the experts; the engine's bank streams), read back
    python -m r3_check fixed  [--n-layers 4] [--E 8] [--steps 4] [--time-steps 50] [--timeline] [--shared] [--loads ...]
                                                                      kernel slice 1 (fixed expert ids, no router, no shared expert):
                                                                      random mixers + the routed experts of fixed records, device x
                                                                      after every step against torch_step with fn_moe as the mlp half
    python -m r3_check router [--n-layers 4] [--pack-layers 24] [--steps 4] [--time-steps 50] [--timeline] [--zero-mixers]
                                                                      slice 3: the router on device with real pack MoE layers; x and
                                                                      the hub's records against the references
    python -m r3_check timing [--n-layers 48] [--E 8] [--time-steps 50] [--timeline] [--shared | --router | --baseline]
                                                                      the 48-layer skeleton's traced step with the MoE mlp half, or
                                                                      (--baseline, its own process) with R1's padded SwiGLU
Later steps add the router and real pack layers.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import threading
import time
import traceback

import torch

import fn_moe as M


# ---- device sessions: nothing may leave the process blocked ----------------------------------------------------------------------

def _watchdog(seconds: float, code: int = 3):
    """Hard-exit the process if it is still alive after `seconds` (cleanup after a failure must not block the device queue)."""
    def fire():
        print(f"watchdog: cleanup did not finish in {seconds:.0f} s, exiting with {code}", flush=True)
        os._exit(code)
    t = threading.Timer(seconds, fire)
    t.daemon = True
    t.start()
    return t


@contextlib.contextmanager
def device_session():
    """The mesh (e0_bringup.open_mesh: the engine's fabric config and trace region), closed at the end. On any exception: the traceback,
    a 120 s watchdog, an attempt to close the mesh, then exit code 2 (never an exception unwinding through ttnn teardown)."""
    from qwen36_resident.tests.e0_bringup import close_mesh, open_mesh
    mesh = open_mesh()
    try:
        yield mesh
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        _watchdog(120)
        try:
            close_mesh(mesh)
        except BaseException:
            traceback.print_exc()
        os._exit(2)
    close_mesh(mesh)


def capture_trace_safely(model):
    """model.capture_trace for a batch-1 model (one launch group), with every begun capture ended in a finally (an exception inside a
    capture, e.g. a program not yet in the program cache, otherwise leaves the device in capture mode and the process blocked) and
    released if the capture failed. The model's programs must have run once (warm-up) before."""
    import ttnn
    from qwen36_resident.model import TraceL1Guard
    assert not model.rows, "batch-1 models (one trace)"
    tid, ok = ttnn.begin_trace_capture(model.mesh, cq_id=0), False
    try:
        for k in range(model.n_sub):
            ttnn.generic_op(model.ios[k], model.mesh_pds[k])
        ok = True
    finally:
        ttnn.end_trace_capture(model.mesh, tid, cq_id=0)
        if not ok:
            ttnn.release_trace(model.mesh, tid)
    model.trace_ids, model.trace_id = [tid], tid
    ttnn.synchronize_device(model.mesh)
    model._trace_guard = TraceL1Guard(model.mesh, "decode", cb_top=model._cb_top)


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-30))


def unit_h(seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(M.H, generator=g) * 3.0
    return M.bf16(x * torch.rsqrt(x.pow(2).mean() + 1e-6))


def cpu(ns) -> dict:
    from types import SimpleNamespace
    sys.path.insert(0, str(M.paths.TT_METAL))
    from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38MoE, Qwen38MoERouting
    src = M.PackMoe(ns.pack, ns.tier)
    m = M.mcu()
    rows = []
    for li in [int(x) for x in ns.layers.split(",")]:
        lay = src.layer(li)
        cfg = SimpleNamespace(hidden_size=M.H, num_experts=M.NE, top_k=M.TOPK, norm_topk_prob=True, expert_intermediate_size=M.I,
                              shared_expert_intermediate_size=M.I)
        s = lay.shared
        oracle = Qwen38MoE(SimpleNamespace(config=cfg, router_weight=lay.router, shared_gate_proj=s["gate"], shared_up_proj=s["up"],
                                           shared_down_proj=s["down"], shared_scalar_gate=lay.shared_gate[None],
                                           owner=lambda e: e // M.PER_CHIP,
                                           expert=lambda e, lay=lay: SimpleNamespace(gate_up=lay.expert(e)[0], down=lay.expert(e)[1])))
        hs = [unit_h(100 * li + k) for k in range(ns.rows)]
        routs = [M.route(h, lay) for h in hs]
        fill = {c: sorted({e for r in routs for e, _ in r.local(c)}) for c in range(M.CHIPS)}
        t0 = time.time()
        w01, w2 = M.pack_routed(lay, M.PER_CHIP, fill, m)
        t_pack = time.time() - t0
        for k, (h, r) in enumerate(zip(hs, routs)):
            out, parts, _ = M.moe_forward(h, lay, r)
            theirs = oracle._routed(h[None], Qwen38MoERouting(r.logits[None], r.weights[None], r.ids[None]))[0] + oracle._shared(h[None])[0]
            emu = sum(M.emulate_chip(h, M.chip_slice(w01, c, M.PER_CHIP).float(), M.chip_slice(w2, c, M.PER_CHIP).float(), r.local(c))
                      + M.emulate_shared(h, M.shared_tiles(lay, c), r.gate) for c in range(M.CHIPS))
            full, fr = oracle(h[None])
            row = dict(layer=li, row=k, ids=r.ids.tolist(), per_chip=[len(r.local(c)) for c in range(M.CHIPS)],
                       pcc_oracle=round(pcc(out, theirs), 6), rel_oracle=round(rel(out, theirs), 5),
                       pcc_emulated=round(pcc(emu, out), 7), rel_emulated=round(rel(emu, out), 6),
                       same_set_fp32_oracle=sorted(fr.indices[0].tolist()) == sorted(r.ids.tolist()))
            rows.append(row)
            print(json.dumps(row), flush=True)
        print(f"layer {li}: packed {sum(len(v) for v in fill.values())} experts in {t_pack:.1f} s", flush=True)
    return dict(mode="cpu", rows=rows)


def shared_dtype(ns) -> dict:
    """The MoE output against the demo's oracle with the pack's shared expert unrounded, for the shared expert on the BF4 grid, gate|up
    BF4 + down bf8, or bf8 (routed experts BF4 on both sides, the same routing): rel / PCC of the whole output and of the shared part."""
    from types import SimpleNamespace
    sys.path.insert(0, str(M.paths.TT_METAL))
    from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38MoE, Qwen38MoERouting
    src = M.PackMoe(ns.pack, ns.tier)
    cfg = SimpleNamespace(hidden_size=M.H, num_experts=M.NE, top_k=M.TOPK, norm_topk_prob=True, expert_intermediate_size=M.I,
                          shared_expert_intermediate_size=M.I)
    rows = []
    for li in [int(x) for x in ns.layers.split(",")]:
        raw = src.layer(li, "raw")
        s = raw.shared
        oracle = Qwen38MoE(SimpleNamespace(config=cfg, router_weight=raw.router, shared_gate_proj=s["gate"], shared_up_proj=s["up"],
                                           shared_down_proj=s["down"], shared_scalar_gate=raw.shared_gate[None],
                                           owner=lambda e: e // M.PER_CHIP,
                                           expert=lambda e, lay=raw: SimpleNamespace(gate_up=lay.expert(e)[0], down=lay.expert(e)[1])))
        variants = {k: M.MoeLayer(raw.router, raw.shared_gate, dict(zip(("gate", "up", "down"), (
            M.SHARED_DTYPES[k][0](s["gate"]), M.SHARED_DTYPES[k][0](s["up"]), M.SHARED_DTYPES[k][1](s["down"])))), raw.make_expert, raw._cache)
            for k in ("bf4", "bf4/bf8", "bf8")}
        for k in range(ns.rows):
            h = unit_h(100 * li + k)
            r = M.route(h, raw)
            routing = Qwen38MoERouting(r.logits[None], r.weights[None], r.ids[None])
            shared_ref = oracle._shared(h[None])[0]
            theirs = oracle._routed(h[None], routing)[0] + shared_ref
            row = dict(layer=li, row=k)
            for name, lay in variants.items():
                out, parts, _ = M.moe_forward(h, lay, r)
                sh = sum(M.shared_partial(h, lay, r.gate, c) for c in range(M.CHIPS))
                row[name] = dict(rel=round(rel(out, theirs), 5), pcc=round(pcc(out, theirs), 7), shared_rel=round(rel(sh, shared_ref), 5))
            rows.append(row)
            print(json.dumps(row), flush=True)
    summary = {name: dict(rel_mean=round(sum(r_[name]["rel"] for r_ in rows) / len(rows), 5),
                          shared_rel_mean=round(sum(r_[name]["shared_rel"] for r_ in rows) / len(rows), 5)) for name in ("bf4", "bf4/bf8", "bf8")}
    print(json.dumps(dict(summary=summary)), flush=True)
    return dict(mode="shared-dtype", rows=rows, summary=summary)


def precision(ns) -> dict:
    """CPU, with custom_mm's LoFi emulated (fn_moe.LOFI_A / LOFI_B): (1) the router: the top-10 set and the MoE output against the
    exact router (fp32 sums of the bf16 products), for custom_mm on the bf16 weights (lofi), on a 5-bit hi / lo split of them (split),
    on bf8 weights (bf8); (2) the shared expert at LoFi on its bf4 / bf8 grids against the demo's oracle with the pack's shared expert
    unrounded; (3) the whole MoE half as the device would compute it (LoFi, split router, bf8 shared). Rows: random unit-rms h, half
    of them with 8 outlier channels at 20x (hidden states have such channels; real residuals were not available)."""
    from types import SimpleNamespace
    sys.path.insert(0, str(M.paths.TT_METAL))
    from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38MoE, Qwen38MoERouting
    src = M.PackMoe(ns.pack, ns.tier)
    cfg = SimpleNamespace(hidden_size=M.H, num_experts=M.NE, top_k=M.TOPK, norm_topk_prob=True, expert_intermediate_size=M.I,
                          shared_expert_intermediate_size=M.I)
    maths = ("lofi", "split", "bf8")
    stats = {k: dict(set_same=0, rel=[]) for k in maths}
    shared_stats = {k: [] for k in ("bf4_lofi", "bf8_exact", "bf8_lofi")}
    whole = []
    n = 0
    for li in [int(x) for x in ns.layers.split(",")]:
        raw = src.layer(li, "raw")
        s = raw.shared
        oracle = Qwen38MoE(SimpleNamespace(config=cfg, router_weight=raw.router, shared_gate_proj=s["gate"], shared_up_proj=s["up"],
                                           shared_down_proj=s["down"], shared_scalar_gate=raw.shared_gate[None],
                                           owner=lambda e: e // M.PER_CHIP,
                                           expert=lambda e, lay=raw: SimpleNamespace(gate_up=lay.expert(e)[0], down=lay.expert(e)[1])))
        lay4 = M.MoeLayer(raw.router, raw.shared_gate, {k: M.bf4(v) for k, v in s.items()}, raw.make_expert, raw._cache)
        lay8 = M.MoeLayer(raw.router, raw.shared_gate, {k: M.bf8(v) for k, v in s.items()}, raw.make_expert, raw._cache)
        g = torch.Generator().manual_seed(1000 + li)
        for k in range(ns.rows):
            x = torch.randn(M.H, generator=g)
            if k % 2:
                x[torch.randperm(M.H, generator=g)[:8]] *= 20
            h = M.bf16(x * torch.rsqrt(x.pow(2).mean() + 1e-6))
            n += 1
            r = M.route(h, lay8)
            ref, _, _ = M.moe_forward(h, lay8, r)
            for m in maths:
                rm = M.route(h, lay8, math=m)
                stats[m]["set_same"] += int(sorted(rm.ids.tolist()) == sorted(r.ids.tolist()))
                out, _, _ = M.moe_forward(h, lay8, rm)
                stats[m]["rel"].append(rel(out, ref))
            routing = Qwen38MoERouting(r.logits[None], r.weights[None], r.ids[None])
            sh_ref = oracle._shared(h[None])[0]
            for name, lay, lofi in (("bf4_lofi", lay4, True), ("bf8_exact", lay8, False), ("bf8_lofi", lay8, True)):
                sh = sum(M.shared_partial(h, lay, r.gate, c, lofi) for c in range(M.CHIPS))
                shared_stats[name].append(rel(sh, sh_ref))
            theirs = oracle._routed(h[None], routing)[0] + sh_ref
            dev, _, rd = M.moe_forward(h, lay8, lofi=True, router_math="split", q16_weights=True)
            whole.append(dict(rel=rel(dev, theirs), same_set=sorted(rd.ids.tolist()) == sorted(r.ids.tolist())))
        print(f"layer {li} done ({ns.rows} rows)", flush=True)
    mean = lambda v: round(sum(v) / max(len(v), 1), 5)  # noqa: E731
    res = dict(rows=n,
               router={m: dict(same_set=f"{stats[m]['set_same']}/{n}", out_rel_mean=mean(stats[m]["rel"]), out_rel_max=round(max(stats[m]["rel"]), 5))
                       for m in maths},
               shared_rel_mean={k: mean(v) for k, v in shared_stats.items()},
               device_emulated=dict(rel_mean=mean([w_["rel"] for w_ in whole]), rel_max=round(max(w_["rel"] for w_ in whole), 5),
                                    same_set=f"{sum(w_['same_set'] for w_ in whole)}/{n}"))
    print(json.dumps(res, indent=1), flush=True)
    return dict(mode="precision", **res)


class _Captured(Exception):
    pass


def capture_moe_inputs(pack_dir: str, tier: str, dump: str, layers: list):
    """Yield (L, item, X [tokens, 2560] float32, Ref A' top-10 ids [tokens, 10]) for the dumped layers (not 1: its PLE needs the token
    ids): the residual entering layer L (dump/residuals.pt) runs its attention half and its mlp hyper-connection read in the demo's
    oracle with Strata's pack (as tt/ref/ref_a.py does); X is the block input the MoE gets, captured there."""
    import torch as T
    sys.path.insert(0, str(M.HERE.parent / "ref"))
    sys.path.insert(0, str(M.HERE.parent / "quant"))
    import pack_source
    import ref_oracle
    import ref_a
    res_d = T.load(f"{dump}/residuals.pt", map_location="cpu", weights_only=False)
    rout = T.load(f"{dump}/routing.pt", map_location="cpu", weights_only=False)
    meta = json.loads(open(f"{dump}/ref.tsv.meta.json").read())
    the_pack = pack_source.Pack.from_dir(pack_dir, tier)
    oracle, mods = ref_oracle.load(meta["checkpoint"], patch=lambda ck: pack_source.install(ck.Qwen38Checkpoint, None, the_pack, T.float32))
    cfg, model = oracle.config, mods["model"]
    with T.inference_mode():
        for L in layers:
            if L == 1 or L not in res_d["layers"]:
                continue
            layer = oracle.layer(L)
            for k, R in enumerate(res_d["layers"][L]):
                cap = []
                mlp = layer.mlp

                def grab(x, cap=cap):
                    cap.append(x.detach().float().reshape(-1, M.H).clone())
                    raise _Captured()
                object.__setattr__(layer, "mlp", grab)
                n_tok = R.shape[0]
                try:
                    layer.forward(R[None].float(), input_ids=None, position_embeddings=model.text_rope(cfg, batch=1, length=n_tok, dtype=T.float32),
                                  attention_mask=ref_a.causal_mask(n_tok), state=None)
                except _Captured:
                    pass
                finally:
                    object.__setattr__(layer, "mlp", mlp)
                yield L, k, cap[0], rout["indices"][k][L].long()
            oracle._layers.pop(L, None)


def router_real(ns) -> dict:
    """CPU: the router variants on the real MoE inputs of Ref A' (Q2_0 pack, float32; capture_moe_inputs), each variant's top-10 against
    Ref A''s routing (routing.pt; fp32 logits of the fp32 input)."""
    import torch as T
    src = M.PackMoe(ns.pack, ns.tier)
    maths = ("exact", "lofi", "split", "bf8_hifi", "bf8_lofi")
    variants = ("ref_fp32",) + tuple(f"{m}/{lg}" for m in maths for lg in ("bf16", "fp32"))
    agg = {v: dict(same=0, overlap=0, n=0) for v in variants}
    per_layer = {}
    layers = [int(x) for x in ns.layers.split(",")]
    cur, w = None, None
    for L, k, X, want in capture_moe_inputs(ns.pack, ns.tier, ns.dump, layers):
        if L != cur:
            cur = L
            w = src.layer(L).router                            # bf16 values
            w8 = M.bf8(w)
            hi = M.keep_bits(w, M.LOFI_A)
            per_layer[L] = {v: dict(same=0, n=0) for v in variants}
        Xb = M.bf16(X)
        Xl = M.keep_bits(Xb, M.LOFI_B)
        raw = {                                                # fp32 logits of each math (fp64 sums of the exact operand products)
            "exact": (Xb.double() @ w.double().T).float(),
            "lofi": (Xl.double() @ hi.double().T).float(),
            "split": (Xl.double() @ w.double().T).float(),
            "bf8_hifi": (Xb.double() @ w8.double().T).float(),
            "bf8_lofi": (Xl.double() @ M.keep_bits(w8, M.LOFI_A).double().T).float(),
        }
        logits = {"ref_fp32": (X.double() @ w.double().T).float()}
        for m_, lg_ in raw.items():
            logits[f"{m_}/bf16"], logits[f"{m_}/fp32"] = M.bf16(lg_), lg_
        for v, lg in logits.items():
            for t in range(X.shape[0]):
                got = set(T.argsort(-lg[t], stable=True)[:M.TOPK].tolist())
                ref = set(want[t].tolist())
                agg[v]["same"] += got == ref
                agg[v]["overlap"] += len(got & ref)
                agg[v]["n"] += 1
                per_layer[L][v]["same"] += got == ref
                per_layer[L][v]["n"] += 1
        if k == 1:
            print(f"layer {L}: same top-10 set as Ref A' " + json.dumps({v: f"{a['same']}/{a['n']}" for v, a in per_layer[L].items()}), flush=True)
    summary = {v: dict(same_set=f"{a['same']}/{a['n']}", same_frac=round(a["same"] / max(a["n"], 1), 4),
                       mean_overlap=round(a["overlap"] / max(a["n"], 1), 3)) for v, a in agg.items()}
    print(json.dumps(dict(summary=summary), indent=1), flush=True)
    return dict(mode="router-real", per_layer=per_layer, summary=summary)


def upload(ns) -> dict:
    import ttnn
    lay = M.random_layer(3)
    E = ns.E
    w01, w2 = M.pack_routed(lay, E)
    res = {}
    with device_session() as mesh:
        order = M.live_ring_order(mesh)
        t01, t2 = M.upload_routed(mesh, w01, w2, E)
        comp = ttnn.ConcatMeshToTensor(mesh, dim=2)
        back01, back2 = (ttnn.to_torch(t, mesh_composer=comp) for t in (t01, t2))
        res = dict(ring_order=list(order), w01_addr=t01.buffer_address(), w2_addr=t2.buffer_address(),
                   w01_equal=bool(torch.equal(back01.bfloat16(), w01)), w2_equal=bool(torch.equal(back2.bfloat16(), w2)),
                   w01_shape=list(back01.shape), w2_shape=list(back2.shape))
        print(json.dumps(res), flush=True)
        # the engine's own bank streams: shared-expert blocks (bf8: also checks fn_moe.bf8 against ttnn's converter, exact on its grid)
        # and the router (bf16), per chip and bank
        n = mesh.get_num_devices()
        st = [M.shared_tiles(lay, c) for c in range(n)]
        streams = [[[t for b in st[c]["down"][r] for t in b] for r in range(M.RING)] for c in range(n)]
        sh, per_bank = M.bank_streams_tensor(mesh, streams, ttnn.bfloat8_b)
        back = ttnn.to_torch(sh, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()
        rows = per_bank // 4 * 32
        ok = True
        for c in range(n):
            for b in range(M.RING):
                want = M.tile_stream(streams[c][b])
                got = back[c * M.RING * rows + b * rows: c * M.RING * rows + b * rows + want.shape[0]]
                ok &= bool(torch.equal(got.bfloat16().float(), want.bfloat16().float()))
        router = M.router_matrix(lay)
        rs = [[[router[32 * k: 32 * k + 32, 32 * t: 32 * t + 32] for t in range(2 * b, 2 * b + 2) for k in range(M.HT)]
               for b in range(M.RING)] for _ in range(n)]
        rt, _ = M.bank_streams_tensor(mesh, rs, ttnn.bfloat16)
        rback = ttnn.to_torch(rt, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()
        rows_r = M.HT * 2 // 4 * 32
        rok = all(torch.equal(rback[b * rows_r: (b + 1) * rows_r], M.tile_stream(rs[0][b]).bfloat16().float()) for b in range(M.RING))
        recs = [[M.record(M.fixed_routing([M.PER_CHIP * c + 1, M.PER_CHIP * c], [0.6, 0.4]), c) for _ in range(3)] for c in range(n)]
        rec_t = M.records_tensor(mesh, recs)
        rec_back = ttnn.to_torch(rec_t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).to(torch.int64) & 0xFFFFFFFF
        res.update(shared_streams_equal=ok, shared_addr=sh.buffer_address(), router_streams_equal=rok,
                   records_equal=rec_back.tolist() == [[w for r_ in chip for w in r_] for chip in recs])
        print(json.dumps(res), flush=True)
    return dict(mode="upload", **res)


# ---- kernel slice 1: fixed expert ids (no router), no shared expert ----------------------------------------------------------------

def preset_loads(name: str, layers: int):
    """Triage presets for the fixed records: zero (no expert anywhere: the hub's pad, zero and residual plumbing only), one (a single
    expert, on chip 0, every layer), last (experts only in the last layer: its MoE half's per-role errors stay apart in the final
    x), default (None: fixed_routes' rotating mix)."""
    if name == "zero":
        return [[0, 0, 0, 0]] * layers
    if name == "one":
        return [[1, 0, 0, 0]] * layers
    if name == "last":
        return [[0, 0, 0, 0]] * (layers - 1) + [[4, 2, 1, 3]]
    return None


def fixed_routes(layers: int, E: int, seed: int, loads=None) -> list:
    """Per layer a Routing of 10 experts over the 4 chips (local indices < E), weights random and normalized. loads: per layer the
    experts per chip (default: a rotating mix with a 0 and a 5 on some chip, the uniform busiest ~4)."""
    g = torch.Generator().manual_seed(seed)
    gg = torch.Generator().manual_seed(seed + 7919)       # (the gates apart: the expert ids are those of slice 1's runs)
    pats = [[4, 2, 1, 3], [0, 5, 3, 2], [2, 2, 4, 2], [3, 3, 0, 4], [1, 4, 2, 3], [5, 1, 2, 2]]
    out = []
    for l in range(layers):
        load = loads[l] if loads is not None else pats[l % len(pats)][l % 4:] + pats[l % len(pats)][:l % 4]
        # (P1 MoE-balance probe, r2_check --loads slice:n: every chip n entries, the step's slices — more than 10 in all)
        assert (sum(load) <= M.TOPK or len(set(load)) == 1) and max(load) <= min(E, M.MOE_MAX)
        ids = []
        for c, k in enumerate(load):
            ids += [M.PER_CHIP * c + int(e) for e in torch.randperm(E, generator=g)[:k]]
        perm = torch.randperm(len(ids), generator=g)
        w = torch.rand(len(ids), generator=g) + 0.05
        gate = float(0.2 + 0.7 * torch.rand(1, generator=gg))
        out.append(M.fixed_routing([ids[int(i)] for i in perm], (w / w.sum()).tolist(), gate=gate))
    return out


def moe_inputs(mesh, copies: int, E: int, routes: list, seed: int = 21, shared: bool = False):
    """The MoE layers (random, one per copy), their routed experts packed and uploaded as the demo does, the per-chip records; shared
    (slice 2): the shared expert's bank streams (bf8, bank b holds ring role ring_order.index(b)'s)."""
    lays = [M.random_layer(seed + c) for c in range(copies)]
    order = M.live_ring_order(mesh)
    w01, w2 = [], []
    for c, lay in enumerate(lays):
        fill = {chip: sorted({e for l, r in enumerate(routes) if l % copies == c for e, _ in r.local(chip)}) for chip in range(M.CHIPS)}
        t01, t2 = M.upload_routed(mesh, *M.pack_routed(lay, E, fill), E)
        w01.append(t01)
        w2.append(t2)
    recs = M.records_tensor(mesh, [[M.record(r, chip) for r in routes] for chip in range(M.CHIPS)])
    out = dict(w01=w01, w2=w2, records=recs, ring_order=order)
    if shared:
        import ttnn
        streams = [[M.shared_bank_stream(lays, chip, order.index(b)) for b in range(M.RING)] for chip in range(M.CHIPS)]
        out["shared"], _ = M.bank_streams_tensor(mesh, streams, ttnn.bfloat8_b)
    return lays, out


def moe_mlp_fn(lays: list, routes: list, shared: bool = False, lofi: bool = False):
    """torch_step's mlp half for the MoE layers (fn_moe's reference; layer l: weights copy l % copies, routing routes[l]; lofi: the
    custom_mm products at LoFi)."""
    def fn(l, h, x):
        lay, r = lays[l % len(lays)], routes[l]
        y = sum(M.routed_partial(h, lay, r, c, lofi) + (M.shared_partial(h, lay, r.gate, c, lofi) if shared else 0) for c in range(M.CHIPS))
        out = x.clone()
        out[:M.H] += y
        return out
    return fn


def x_seq(steps, hidden, seed=5):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(steps):
        x = torch.zeros(hidden)
        x[:M.H] = torch.randn(M.H, generator=g)
        out.append(x)
    return out


def moe_timeline(model, layers: int, step_ms: float) -> dict:
    """Per MoE core (j = 0 of each bank) and layer: compute's W0/W1 and W2 ticks (streamer_compute.cpp marks 6 -> 7 -> 8), the
    reader's MoE stream end, its ring stalls; ticks to us by the step's measured time over the reader's span of the step."""
    import ttnn
    ts = ttnn.to_torch(model.ts_t, mesh_composer=ttnn.ConcatMeshToTensor(model.mesh, dim=0)).to(torch.int64) & 0xFFFFFFFF
    S, PB = model.S, 4
    spans, cores = [], []
    for chip in range(model.d.n):
        for i in range(0, S, PB):
            t = ts[chip * S + i].reshape(layers, 32)
            spans.append(int((t[-1, 3] - t[0, 3]) % 2**32))
            c = t[:, 16:26]
            cores.append(dict(chip=chip, bank=i // PB, w01=((c[:, 7] - c[:, 6]) % 2**32).tolist(), w2=((c[:, 8] - c[:, 7]) % 2**32).tolist(),
                              half=((c[:, 9] - c[:, 5]) % 2**32).tolist(), stall_moe=t[:, 7].tolist()))
    span = sorted(spans)[len(spans) // 2]
    tick_us = step_ms * 1e3 * (layers - 1) / layers / max(span, 1)
    return dict(tick_us=tick_us, cores=cores)


def fixed(ns) -> dict:
    """Mode (i): random GDN / attention / out weights (the engine's random_weights), the mlp half the routed experts of fixed records;
    the device's x after every step against torch_step with fn_moe's reference as the mlp half."""
    import copy
    import ttnn
    from qwen36_resident.model import Dims, ResidentModel, State, is_attn, random_weights, torch_step
    from qwen36_resident.common import HIDDEN, HIDDEN_REAL
    layers, interval = ns.n_layers, 4
    n_attn = sum(is_attn(l, interval) for l in range(layers))
    n_gdn = layers - n_attn
    rows = []
    with device_session() as mesh:
        d = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x)
        w = random_weights(d, n_gdn, n_attn, layers)
        w["mlp"] = []
        if ns.zero_mixers:  # (the mixers' out-projections zero: every layer is x + MoE(x), the MoE path alone against the references)
            w["out"] = [[torch.zeros_like(o) for o in out] for out in w["out"]]
        routes = fixed_routes(layers, ns.E, seed=3, loads=preset_loads(ns.loads, layers))
        lays, moe = moe_inputs(mesh, ns.copies, ns.E, routes, shared=ns.shared)
        st = State(d, n_gdn, n_attn, 37, 256, seed=11)
        ref = copy.deepcopy(st)
        ref_lofi = copy.deepcopy(st)
        t0 = time.time()
        model = ResidentModel(mesh, d, w, st, layers, interval, moe=moe, timeline=ns.timeline)
        print(f"built in {time.time() - t0:.1f} s, ring order {moe['ring_order']}, loads {[[len(r.local(c)) for c in range(4)] for r in routes]}",
              flush=True)
        fn = moe_mlp_fn(lays, routes, shared=ns.shared)
        fn_lofi = moe_mlp_fn(lays, routes, shared=ns.shared, lofi=True)
        xs = x_seq(ns.steps, HIDDEN)
        for s, x0 in enumerate(xs):
            tok = model.token_state(x0, ref.pos)
            model.step(tok)
            ttnn.synchronize_device(mesh)
            got = model.x().reshape(-1)
            want = torch_step(x0, d, w, ref, layers, interval, mlp_fn=fn)
            want_lofi = torch_step(x0, d, w, ref_lofi, layers, interval, mlp_fn=fn_lofi, mm=M.lofi_mm)
            pad = float(got[HIDDEN_REAL:].abs().max()) if HIDDEN > HIDDEN_REAL else 0.0
            g_, w_, wl_ = got[:HIDDEN_REAL], want[:HIDDEN_REAL], want_lofi[:HIDDEN_REAL]
            row = dict(step=s, pcc=round(pcc(g_, w_), 6), rel=round(rel(g_, w_), 5), pad_max=pad,
                       role_rel=[round(rel(got[320 * r_: 320 * r_ + 320], want[320 * r_: 320 * r_ + 320]), 4) for r_ in range(8)],
                       pcc_lofi=round(pcc(g_, wl_), 6), rel_lofi=round(rel(g_, wl_), 5), lofi_vs_exact=round(rel(wl_, w_), 5))
            rows.append(row)
            print(f"fixed step {s}: device vs torch_step PCC {row['pcc']} rel {row['rel']} pad {pad} per role {row['role_rel']}; "
                  f"vs the LoFi torch_step PCC {row['pcc_lofi']} rel {row['rel_lofi']} (LoFi vs exact reference: rel {row['lofi_vs_exact']})", flush=True)
        res = dict(mode="fixed", rows=rows)
        if ns.time_steps:
            res.update(time_model(mesh, model, xs, ref, layers, ns))
        del model
    return res


def routing_breakdown(model, layers: int, tick_us: float) -> dict:
    """Slice 3 (the TP router): where a layer's routing time goes, from the timelines (per chip and layer >= 1, medians over them; us after
    the hub's multicast of the MoE half's x, hub mark 4 of round 2 l, signed: earlier events negative; `_last` = the max over the cores).
    Router units (fn_moe.router_unit_of): reader's unit in ring 2 (word 30), compute rmsnorm end (mark 6) and router end (mark 7, after
    tensix_sync: the owners' include their SFPU sum), writer: tile seen (27), sent (28: partners' row to the owner, owners' list / gate's
    partial to the hub, acked), the owners' partner rows in (31), gather sent (29); the owner whose list is last (bank, j, role). Hub:
    the local slots in and merged (round 2 l word 6), its entry sent (2 l + 1 word 6), the other chips' entries in and merged (2 l + 1
    word 7), phase 1 of the record issued (2 l word 7). MoE cores: record seen (word 26: phase 1, the ids), its weights seen (writer,
    word 27: phase 2), their readers' expert blocks all in (reader mark 3; `_last` the latest core), W0/W1 end (compute mark 7).
    Readers' ring stalls (words 4..7: cycles waiting for ring room in the phases ending
    at reader marks 0..3, as us) per core kind: where a full ring idles the bank."""
    import ttnn
    comp = ttnn.ConcatMeshToTensor(model.mesh, dim=0)
    ts = (ttnn.to_torch(model.ts_t, mesh_composer=comp).to(torch.int64) & 0xFFFFFFFF)
    hub = (ttnn.to_torch(model.hub_ts_t, mesh_composer=comp).to(torch.int64) & 0xFFFFFFFF)
    S, n = model.S, model.d.n
    ts = ts.reshape(n, S, layers, 32)
    hub = hub.reshape(n, -1, 8)
    order = model.moe["ring_order"]
    # (tt-strata P1 R2 D4, hc: the MoE half's x is the MLP GR's gather round, 6 l + 4, the routing phase's marks in it and 6 l + 5;
    # with the PLE (D3) layers 1.. one round later: mlp_hub.cpp route_phase, streamer_common.hpp hc_r0)
    if getattr(model, "hc", None) is not None:
        sh = lambda l: 6 * l + (1 if getattr(model, "ple", None) is not None and l >= 1 else 0)  # noqa: E731
        r_x, r_e = (lambda l: sh(l) + 4), (lambda l: sh(l) + 5)
    else:
        r_x, r_e = (lambda l: 2 * l), (lambda l: 2 * l + 1)
    owners, partners, gate, moe = [], [], [], []
    for i in range(S):
        bank, j = divmod(i, 4)
        u = M.router_unit_of(order.index(bank), j)
        if u is not None:
            {"owner": owners, "partner": partners, "gate": gate}[u[0]].append(i)
        elif j == 0:
            moe.append(i)
    units = owners + partners + gate
    keys = ("unit_ring2_pushed_last", "unit_rmsnorm_end", "unit_matmul_end", "partner_matmul_end_last", "partner_sent_last",
            "owner_rows_in", "owner_rows_in_last", "owner_sum_end", "owner_sum_end_last", "owner_tile_seen_last", "owner_list_done",
            "owner_list_done_last", "gate_done_last", "gather_sent_last", "hub_local_in", "hub_entry_sent", "hub_entries_in",
            "hub_record_out", "moe_record_seen", "moe_weights_seen", "moe_experts_in", "moe_experts_in_last", "moe_w01_end",
            "moe_w01_after_record", "moe_experts_read_us")
    rows = {k: [] for k in keys}
    slowest = {}
    med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
    for c in range(n):
        for l in range(1, layers):
            x_mc = int(hub[c, r_x(l), 4])
            rel_ = lambda t: ((((int(t) - x_mc) + 2**31) % 2**32) - 2**31) * tick_us  # noqa: E731
            w = lambda cores, word: [rel_(ts[c, i, l, word]) for i in cores]  # noqa: E731
            rows["unit_ring2_pushed_last"].append(max(w(units, 30)))
            rows["unit_rmsnorm_end"].append(med(w(units, 16 + 6)))
            rows["unit_matmul_end"].append(med(w(partners + gate, 16 + 7)))
            rows["partner_matmul_end_last"].append(max(w(partners, 16 + 7)))
            rows["partner_sent_last"].append(max(w(partners, 28)))
            rows["owner_rows_in"].append(med(w(owners, 31)))
            rows["owner_rows_in_last"].append(max(w(owners, 31)))
            rows["owner_sum_end"].append(med(w(owners, 16 + 7)))
            rows["owner_sum_end_last"].append(max(w(owners, 16 + 7)))
            rows["owner_tile_seen_last"].append(max(w(owners, 27)))
            done = w(owners, 28)
            rows["owner_list_done"].append(med(done))
            rows["owner_list_done_last"].append(max(done))
            rows["gate_done_last"].append(max(w(gate, 28)))
            rows["gather_sent_last"].append(max(w(units, 29)))
            k = owners[max(range(len(owners)), key=lambda q: done[q])]
            bank, j = divmod(k, 4)
            key = f"bank {bank} j {j} role {order.index(bank)}"
            slowest[key] = slowest.get(key, 0) + 1
            rows["hub_local_in"].append(rel_(hub[c, r_x(l), 6]))
            rows["hub_entry_sent"].append(rel_(hub[c, r_e(l), 6]))
            rows["hub_entries_in"].append(rel_(hub[c, r_e(l), 7]))
            rows["hub_record_out"].append(rel_(hub[c, r_x(l), 7]))
            seen, moe7 = w(moe, 26), w(moe, 16 + 7)
            rows["moe_record_seen"].append(med(seen))
            rows["moe_weights_seen"].append(med(w(moe, 27)))
            ein = w(moe, 3)
            rows["moe_experts_in"].append(med(ein))
            rows["moe_experts_in_last"].append(max(ein))
            rows["moe_experts_read_us"].append(med([a - b for a, b in zip(ein, seen)]))
            rows["moe_w01_end"].append(med(moe7))
            rows["moe_w01_after_record"].append(med(moe7) - med(seen))
    out = {k: round(med(v), 2) for k, v in rows.items() if v}
    out["slowest_owner_list"] = dict(sorted(slowest.items(), key=lambda kv: -kv[1])[:3])
    kinds = {"j0_moe": moe, "j1": [i for i in range(S) if i % 4 == 1], "j2_j3": [i for i in range(S) if i % 4 >= 2]}
    out["reader_ring_stall_us"] = {
        name: [round(med([float(ts[c, i, l, 4 + e]) * tick_us for c in range(n) for l in range(1, layers) for i in cores]), 2)
               for e in range(4)] for name, cores in kinds.items()}
    return out


def time_model(mesh, model, xs, ref, layers, ns, token=None) -> dict:
    """Traced step time: two eager steps first (every program compiled and in the program cache: a trace records only cached
    programs), then the capture (capture_trace_safely), replays, and the trace released in a finally. token(x): the host token
    state of x (default: model.token_state(x, ref.pos); r2_check timing --rows 2 builds a 2-row one)."""
    import ttnn
    toks = [token(x) if token is not None else model.token_state(x, ref.pos) for x in xs[:4]]
    for t in toks[:2]:                             # warm-up
        model.step(t)
    ttnn.synchronize_device(mesh)
    capture_trace_safely(model)
    try:
        for t in toks:
            model.step(t)
        ttnn.synchronize_device(mesh)
        t0 = time.time()
        for k in range(ns.time_steps):
            model.step(toks[k % len(toks)])
        ttnn.synchronize_device(mesh)
        step_ms = (time.time() - t0) / ns.time_steps * 1e3
    finally:
        model.release_trace()
    out = dict(step_ms=round(step_ms, 4))
    print(f"traced step {step_ms:.3f} ms ({layers} layers)", flush=True)
    if ns.timeline and getattr(model, "moe", None) is not None:
        model.step(toks[0])
        ttnn.synchronize_device(mesh)
        tl = moe_timeline(model, layers, step_ms)
        out["timeline"] = tl
        us = tl["tick_us"]
        per = []
        for c in tl["cores"]:
            for l in range(1, layers):
                if c["w01"][l] and c["w01"][l] < 2**31:
                    per.append((c["w01"][l] * us, c["w2"][l] * us, c["half"][l] * us))
        if per:
            med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
            print(f"MoE cores, median over layers: W0/W1 {med([p[0] for p in per]):.2f} us, W2 {med([p[1] for p in per]):.2f} us, "
                  f"mlp half {med([p[2] for p in per]):.2f} us (tick {us * 1e3:.3f} ns)", flush=True)
        if getattr(model, "moe_router", False):
            rb = routing_breakdown(model, layers, us)
            out["routing"] = rb
            print(f"routing (us after the MoE half's x multicast, medians): {json.dumps(rb)}", flush=True)
    return out


# ---- slice 3: the router on device (real pack MoE layers) ---------------------------------------------------------------------------

def router_math() -> str:
    """route()'s math for the device router's fidelity (model.py ROUTER_FIDELITY): HiFi2 = 'split' (exact weights, h at 7 bits)."""
    from qwen36_resident.model import ROUTER_FIDELITY
    return {"HiFi2": "split", "HiFi4": "exact"}[ROUTER_FIDELITY]


def router_mlp_fn(lays: list, lofi: bool = False, log: list | None = None):
    """torch_step's mlp half with the routing computed from h (fn_moe.route, fp32 logits, the hub's Q16 weights / gate) and the shared
    expert; log gets (layer, Routing)."""
    def fn(l, h, x):
        lay = lays[l % len(lays)]
        r = M.route(h, lay, q16_weights=True, math=router_math())
        if log is not None:
            log.append((l, r))
        y = sum(M.routed_partial(h, lay, r, c, lofi) + M.shared_partial(h, lay, r.gate, c, lofi) for c in range(M.CHIPS))
        out = x.clone()
        out[:M.H] += y
        return out
    return fn


def router_inputs(mesh, lays: list, order, fill: dict | None):
    """The device MoE inputs of slice 3: the routed experts (E = 128, the whole local index range the hub may address; fill: per copy
    and chip the local experts to fill, the rest zero; None: no host image, zeroed on device), the shared expert's and the router's
    bank streams (bank b holds ring role order.index(b)'s)."""
    import ttnn
    from qwen36_resident.common import zero_dram
    E = M.PER_CHIP
    w01, w2 = [], []
    for c, lay in enumerate(lays):
        if fill is None:
            mc = ttnn.experimental.get_weight_mem_configs(mesh, num_layers=1, experts_per_device=E, hidden_size=M.H, intermediate_size=M.I,
                                                          has_bias=False)
            t01 = ttnn.allocate_tensor_on_device(ttnn.Shape([M.RING, 1, E, M.W01_BLOCKS, 320, 128]), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, mesh, mc.w0_w1)
            t2 = ttnn.allocate_tensor_on_device(ttnn.Shape([M.RING, 1, E, M.W2_BLOCKS, 320, 128]), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, mesh, mc.w2)
            zero_dram(mesh, [t01, t2])
        else:
            t01, t2 = M.upload_routed(mesh, *M.pack_routed(lay, E, fill[c]), E)
        w01.append(t01)
        w2.append(t2)
    shared = [[M.shared_bank_stream(lays, chip, order.index(b)) for b in range(M.RING)] for chip in range(M.CHIPS)]
    router = [[M.router_bank_stream(lays, order.index(b), chip) for b in range(M.RING)] for chip in range(M.CHIPS)]
    sh, _ = M.bank_streams_tensor(mesh, shared, ttnn.bfloat8_b)
    rt, _ = M.bank_streams_tensor(mesh, router, ttnn.bfloat16)
    return dict(w01=w01, w2=w2, shared=sh, router=rt, ring_order=order)


def router_check(ns) -> dict:
    """Slice 3 on device: random mixers (as fixed; --zero-mixers: none), real MoE layers of the pack (router, shared expert, routed
    experts; layer l uses ns.pack_layers[l % copies]). A CPU pre-pass (torch_step exact and with LoFi) finds the experts the routing
    reaches; only those are packed. Per step: the device's x against both references, and the hub's records (read back from the
    streamers' record pages) against record(route(h)) of the LoFi reference: the ids exactly (order included), the weights and the gate
    within tolerance (the device's h is not the reference's bit for bit)."""
    import copy
    import ttnn
    from qwen36_resident.model import Dims, ResidentModel, State, is_attn, random_weights, torch_step
    from qwen36_resident.common import HIDDEN, HIDDEN_REAL
    layers, interval = ns.n_layers, 4
    n_attn = sum(is_attn(l, interval) for l in range(layers))
    n_gdn = layers - n_attn
    src = M.PackMoe(ns.pack, ns.tier)
    lays = [src.layer(int(L)) for L in ns.pack_layers.split(",")]
    xs = x_seq(ns.steps, HIDDEN)
    rows = []
    with device_session() as mesh:
        d = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x)
        w = random_weights(d, n_gdn, n_attn, layers)
        w["mlp"] = []
        if ns.zero_mixers:
            w["out"] = [[torch.zeros_like(o) for o in out] for out in w["out"]]
        st = State(d, n_gdn, n_attn, 37, 256, seed=11)
        # the CPU pre-pass: which experts each copy's routing reaches (exact and LoFi references)
        fill = [{c: set() for c in range(M.CHIPS)} for _ in lays]
        t0 = time.time()
        for lofi in (False, True):
            s_ = copy.deepcopy(st)
            log = []
            for x0 in xs:
                torch_step(x0, d, w, s_, layers, interval, mlp_fn=router_mlp_fn(lays, lofi, log), mm=M.lofi_mm if lofi else None)
            for l, r in log:
                for c in range(M.CHIPS):
                    fill[l % len(lays)][c] |= {e for e, _ in r.local(c)}
        fill = [{c: sorted(v) for c, v in f.items()} for f in fill]
        print(f"pre-pass {time.time() - t0:.0f} s: experts per copy and chip {[[len(f[c]) for c in range(M.CHIPS)] for f in fill]}", flush=True)
        order = M.live_ring_order(mesh)
        moe = router_inputs(mesh, lays, order, fill)
        ref, ref_lofi = copy.deepcopy(st), copy.deepcopy(st)
        model = ResidentModel(mesh, d, w, st, layers, interval, moe=moe, timeline=ns.timeline)
        S = model.S
        for s, x0 in enumerate(xs):
            tok = model.token_state(x0, ref.pos)
            model.step(tok)
            ttnn.synchronize_device(mesh)
            got = model.x().reshape(-1)
            log = []
            want = torch_step(x0, d, w, ref, layers, interval, mlp_fn=router_mlp_fn(lays))
            want_lofi = torch_step(x0, d, w, ref_lofi, layers, interval, mlp_fn=router_mlp_fn(lays, True, log), mm=M.lofi_mm)
            recs = (ttnn.to_torch(model.moe_rec_t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).to(torch.int64) & 0xFFFFFFFF)
            recs = recs.reshape(M.CHIPS, S, layers, 32)
            # (the device's h differs from the reference's by the LoFi residual: ids compared exactly, weights and gate within tolerance)
            same_ids, w_diff, g_diff, diffs = 0, 0.0, 0.0, []
            for l, r in log:
                for c in range(M.CHIPS):
                    dev = recs[c, 0, l].tolist()
                    want_rec = M.record(r, c)
                    ok = dev[0] == want_rec[0] and dev[22:22 + dev[0]] == want_rec[22:22 + want_rec[0]]
                    same_ids += ok
                    g_diff = max(g_diff, abs(M.bits_f32(dev[1]) - M.bits_f32(want_rec[1])))
                    if ok:
                        w_diff = max(w_diff, max((abs(M.bits_f32(a) - M.bits_f32(b)) for a, b in zip(dev[12:12 + dev[0]], want_rec[12:12 + dev[0]])),
                                                 default=0.0))
                    elif len(diffs) < 4:
                        diffs.append(dict(layer=l, chip=c, dev_ids=dev[22:22 + dev[0]], want_ids=want_rec[22:22 + want_rec[0]]))
            agree = bool(all(torch.equal(recs[c, 0], recs[c, i]) for c in range(M.CHIPS) for i in range(1, S)))
            g_, w_, wl_ = got[:HIDDEN_REAL], want[:HIDDEN_REAL], want_lofi[:HIDDEN_REAL]
            row = dict(step=s, pcc=round(pcc(g_, w_), 6), rel=round(rel(g_, w_), 5), rel_lofi=round(rel(g_, wl_), 5),
                       record_ids_equal=f"{same_ids}/{layers * M.CHIPS}", max_weight_diff=float(f"{w_diff:.3g}"),
                       max_gate_diff=float(f"{g_diff:.3g}"),
                       records_same_on_every_streamer=agree, pad_max=float(got[HIDDEN_REAL:].abs().max()), diffs=diffs)
            rows.append(row)
            print(f"router step {s}: {json.dumps(row)}", flush=True)
        res = dict(mode="router", rows=rows)
        if ns.time_steps:
            res.update(time_model(mesh, model, xs, ref, layers, ns))
        del model
    return res


def lofi_study(ns) -> dict:
    """CPU: the fixed mode's model (the same seeds, weights on the device's grids by fn_moe.cpu_quantize) through torch_step exact and
    with custom_mm's LoFi emulated, everywhere or in parts: how much of the device's distance to the exact torch_step LoFi explains."""
    import copy
    import qwen36_resident.common as common
    import qwen36_resident.model as model_mod
    common.quantize = model_mod.quantize = M.cpu_quantize
    from qwen36_resident.model import Dims, State, is_attn, random_weights, torch_step
    from qwen36_resident.common import HIDDEN, HIDDEN_REAL
    layers, interval = ns.n_layers, 4
    n_attn = sum(is_attn(l, interval) for l in range(layers))
    n_gdn = layers - n_attn
    d = Dims(4, 8)
    w = random_weights(d, n_gdn, n_attn, layers)
    w["mlp"] = []
    routes = fixed_routes(layers, ns.E, seed=3, loads=preset_loads(ns.loads, layers))
    lays = [M.random_layer(21 + c) for c in range(ns.copies)]
    st = State(d, n_gdn, n_attn, 37, 256, seed=11)
    variants = {                                   # (mm for the mixers' custom_mm products, MoE at LoFi)
        "exact": (None, False),
        "lofi_all": (M.lofi_mm, True),
        "lofi_mixers_only": (M.lofi_mm, False),
        "lofi_moe_only": (None, True),
        "lofi_weights_only": (M.lofi_weights_mm, False),
    }
    states = {k: copy.deepcopy(st) for k in variants}
    fns = {k: moe_mlp_fn(lays, routes, shared=ns.shared, lofi=v[1]) for k, v in variants.items()}
    rows = []
    for s, x0 in enumerate(x_seq(ns.steps, HIDDEN)):
        outs = {k: torch_step(x0, d, w, states[k], layers, interval, mlp_fn=fns[k], mm=v[0]) for k, v in variants.items()}
        ex = outs["exact"][:HIDDEN_REAL]
        row = dict(step=s, **{f"{k}_rel_vs_exact": round(rel(o[:HIDDEN_REAL], ex), 5) for k, o in outs.items() if k != "exact"},
                   lofi_all_pcc=round(pcc(outs["lofi_all"][:HIDDEN_REAL], ex), 6))
        rows.append(row)
        print(json.dumps(row), flush=True)
    return dict(mode="lofi-study", rows=rows)


def timing(ns) -> dict:
    """The 48-layer skeleton (interval 4, random weights, few copies): traced step time with the MoE mlp half of fixed records
    (loads rotating, the busiest chip 4-5 experts), or with --baseline instead the same skeleton with R1's padded SwiGLU mlp half.
    One model per process (run the two kinds as two processes)."""
    import copy
    from qwen36_resident.model import Dims, ResidentModel, State, is_attn, random_weights
    from qwen36_resident.common import HIDDEN
    layers, interval = ns.n_layers, 4
    kind = "r1" if ns.baseline else ("moe_router" if ns.router else ("moe_shared" if ns.shared else "moe"))
    res = dict(mode="timing", layers=layers, kind=kind)
    with device_session() as mesh:
        d = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x)
        gc, ac, mc = 3, 2, 4
        w = random_weights(d, gc, ac, mc)
        xs = x_seq(4, HIDDEN)
        st = State(d, gc, ac, 37, 256, seed=11)
        ref = copy.deepcopy(st)
        if kind == "r1":
            model = ResidentModel(mesh, d, w, st, layers, interval, timeline=ns.timeline)
        elif ns.router:  # (slice 3: the real router of the pack layers, the shared expert, routed experts zero on device)
            src = M.PackMoe(ns.pack, ns.tier)
            lays = [src.layer(int(L)) for L in ns.pack_layers.split(",")]
            moe = router_inputs(mesh, lays, M.live_ring_order(mesh), None)
            model = ResidentModel(mesh, d, dict(w, mlp=[]), st, layers, interval, moe=moe, timeline=ns.timeline)
        else:
            routes = fixed_routes(layers, ns.E, seed=4)
            _, moe = moe_inputs(mesh, ns.copies, ns.E, routes, shared=ns.shared)
            model = ResidentModel(mesh, d, dict(w, mlp=[]), st, layers, interval, moe=moe, timeline=ns.timeline)
        out = time_model(mesh, model, xs, ref, layers, ns)
        res.update(out)
        print(f"{kind}: traced step {out['step_ms']:.3f} ms ({layers} layers)", flush=True)
        del model
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("cpu", "shared-dtype", "precision", "router-real", "lofi-study", "upload", "fixed", "router", "timing"))
    ap.add_argument("--pack", default="/home/ttuser/experiments/strata/strata-data/packs/ista-qwen3.8-flash-next-gsq-rco")
    ap.add_argument("--tier", default="Q2_0")
    ap.add_argument("--layers", default="0,1")
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--E", type=int, default=8, help="local experts per chip in the uploaded test tensors (>= 5 for fixed / timing)")
    ap.add_argument("--n-layers", type=int, default=4, help="fixed / timing: decoder layers (interval 4: the last of every 4 attention)")
    ap.add_argument("--copies", type=int, default=2, help="fixed / timing: distinct MoE layers (layer l uses copy l %% copies)")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--time-steps", type=int, default=0, help="fixed / timing: traced steps to time (0: none)")
    ap.add_argument("--timeline", action="store_true", help="fixed / timing: the MoE cores' per-layer timeline after the timing")
    ap.add_argument("--baseline", action="store_true", help="timing: the skeleton with R1's padded SwiGLU mlp half instead (its own process)")
    ap.add_argument("--loads", default="default", choices=("default", "zero", "one", "last"), help="fixed: records preset (triage)")
    ap.add_argument("--shared", action="store_true", help="fixed / timing: slice 2, + the shared expert (bf8, the gate from the records)")
    ap.add_argument("--zero-mixers", action="store_true", help="fixed / router: the mixers' out-projections zero (the MoE path alone)")
    ap.add_argument("--router", action="store_true", help="timing: slice 3 (the pack layers' router on device, routed experts zero)")
    ap.add_argument("--pack-layers", default="24", help="router / timing --router: the pack layers of the MoE copies (layer l: l %% copies)")
    ap.add_argument("--dump", default="/home/ttuser/experiments/strata/strata-data/ref/dump-q2_0", help="router-real: the residual / routing dump")
    ap.add_argument("--out")
    ns = ap.parse_args(argv)
    res = {"cpu": cpu, "shared-dtype": shared_dtype, "precision": precision, "router-real": router_real, "lofi-study": lofi_study,
           "upload": upload, "fixed": fixed, "router": router_check, "timing": timing}[ns.mode](ns)
    if ns.out:
        open(ns.out, "w").write(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
