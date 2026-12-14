#!/usr/bin/env python3
"""ds_ref: a whole prefill of prompt + stream against prefill(prompt) then one-token decode steps, layer by layer (Q-D D2-b).

    ds_pfdec.py STREAMS.jsonl NAME --act-quant model|explicit|off [--steps 3] [ds_ref options: --pack, --engram, --orig, ...]

Prints, for each of the first --steps stream tokens, both argmaxes and the largest log-prob difference, then the relative difference
of the residual stream entering each layer (key -1 = the embedding). With `off` the two agree to about 1e-6 (the forward is
consistent); with `model` model.py's FP8 activation rounding amplifies the float32 summation-order difference (docs/tt/deepseek-lab.md
"D2-b"). Run like ds_ref (the tt-metal Python, no chips, the job cores, behind cpu.sh).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ds_ref  # noqa: E402
import torch  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("streams")
    p.add_argument("name")
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--pack", default=str(ds_ref.PACK_DIR))
    p.add_argument("--engram")
    p.add_argument("--orig", default=str(ds_ref.ORIG_DIR))
    p.add_argument("--act-quant", default="model", choices=ds_ref.ACT_QUANT_MODES)
    p.add_argument("--experts", default="pack", choices=ds_ref.EXPERT_FORMS)
    p.add_argument("--expert-cache-gb", type=float, default=30.0)
    p.add_argument("--threads", type=int)
    ns = p.parse_args(argv)
    ns.layers = None
    if ns.engram is None and (Path(ns.pack) / ds_ref.ENGRAM_FILE).exists():
        ns.engram = str(Path(ns.pack) / ds_ref.ENGRAM_FILE)
    row = next(r for r in (json.loads(x) for x in Path(ns.streams).read_text().splitlines() if x.strip()) if r["name"] == ns.name)
    prompt, stream = row["prompt_ids"], row["ids"][: ns.steps]
    model, _pack = ds_ref.open_model(ns, lambda m: None)
    full, n = prompt + stream, len(stream)

    cap_a: dict[int, torch.Tensor] = {}

    def hook_a(li, h, segs):
        cap_a[li] = h[len(prompt) - 1: len(full) - 1].clone()                  # the positions that predict the stream tokens

    x, _ = model.forward([(full, 0, model.new_state())], after_layer=hook_a)
    lg_a = model.logits(x[len(prompt) - 1: len(full) - 1])

    cap_b: dict[int, dict[int, torch.Tensor]] = {}

    def hook_for(j):
        def hook_b(li, h, segs):
            cap_b.setdefault(li, {})[j] = h[-1].clone()
        return hook_b

    st = model.new_state()
    x, _ = model.forward([(prompt, 0, st)], after_layer=hook_for(0))
    lg_b = [model.logits(x[-1:])[0]]
    for j, t in enumerate(stream[:-1], start=1):
        x, _ = model.forward([([t], st.pos, st)], after_layer=hook_for(j))
        lg_b.append(model.logits(x)[0])
    print(f"{ns.name}: act_quant {model.act_quant}, experts {ns.experts}, prompt {len(prompt)} tokens, {n} steps")
    for j in range(n):
        a, b = torch.log_softmax(lg_a[j], -1), torch.log_softmax(lg_b[j], -1)
        print(f"  step {j}: argmax prefill {int(a.argmax())}, decode {int(b.argmax())}, stream {stream[j]}; "
              f"max |logp diff| {float((a - b).abs().max()):.4f}")
    for li in sorted(cap_a):
        rel = [float((cap_a[li][j] - cap_b[li][j]).norm() / cap_a[li][j].norm()) for j in range(n)]
        print(f"  layer {li:3d}: relative difference " + " ".join(f"{r:.2e}" for r in rel))
    return 0


if __name__ == "__main__":
    sys.exit(main())
