"""Writer for the quality TSV that `tools/quant_quality.py compare` reads (docs/tt/reference-plan.md). Standard library only.

One row per scored position, tab separated: `pos`, `target id` (the token at pos + 1), `logp(target)`, `argmax id`, `logp(argmax)`,
`argmax == target` (0/1), `logp(<|im_end|>)`, `logp(target)` again (Strata's column "target without im_end"; compare does not read it),
then the 64 most likely tokens as `id:logp` (natural log, most likely first). A side file `<tsv>.seg.json` holds the segments
(`name`, `first_line`, `end_line`: a half-open line range). `compare` reads fields 0-3 and the 64 pairs; the other columns are
written for humans and for Strata's own engine format. Ref A (tt/ref/ref_a.py) and our engine's scoring mode write the same file, so the
gate is Strata's own tool, unchanged.
"""
from __future__ import annotations

import json
import os
from typing import Iterable, Sequence

TOPK = 64
IM_END = 248046                      # <|im_end|> of the Qwen3.8 tokenizer (docs/tt/protocol.md section 4)


class Row:
    __slots__ = ("pos", "target", "target_logp", "top", "im_end_logp")

    def __init__(self, pos: int, target: int, target_logp: float, top: Sequence[tuple[int, float]], im_end_logp: float):
        if len(top) != TOPK:
            raise ValueError(f"a row needs {TOPK} top tokens, got {len(top)}")
        self.pos, self.target, self.target_logp, self.top, self.im_end_logp = pos, target, target_logp, list(top), im_end_logp

    def line(self) -> str:
        a_id, a_lp = self.top[0]
        f = [str(self.pos), str(self.target), f"{self.target_logp:.6f}", str(a_id), f"{a_lp:.6f}", "1" if a_id == self.target else "0",
             f"{self.im_end_logp:.6f}", f"{self.target_logp:.6f}"]
        f += [f"{i}:{lp:.6f}" for i, lp in self.top]
        return "\t".join(f)


def write(path: str, segments: Iterable[tuple[str, Iterable[Row]]]) -> dict:
    """Write the TSV and its .seg.json atomically. Returns {segment: rows}."""
    lines: list[str] = []
    segs, counts = [], {}
    for name, rows in segments:
        first = len(lines)
        n = 0
        for r in rows:
            lines.append(r.line())
            n += 1
        segs.append({"name": name, "first_line": first, "end_line": len(lines)})
        counts[name] = n
    tmp, tmp_seg = path + ".tmp", path + ".seg.json.tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    with open(tmp_seg, "w") as f:
        json.dump({"segments": segs}, f)
    os.replace(tmp, path)
    os.replace(tmp_seg, path + ".seg.json")
    return counts
