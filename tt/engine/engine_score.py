"""Teacher-forced scoring on the device (the engine side of the quality gate, docs/tt/reference-plan.md): the same quality TSV as Ref A.

`session.teacher_force(ids, positions=..., full_logits=True)` returns, for every wanted position p, the full-vocabulary float32 logits of the step that consumed tokens
0..p; they predict token p + 1 (qwen38_chat_session.py:1598-1683, `Qwen38TeacherForcedRows.full_logits`). The top-64 log-probabilities, the target's and `<|im_end|>`'s come
from those logits on the host. Standard library plus numpy; the session is passed in (no device library is imported here), so it is tested with a fake session.

One call scores one item from position 0 and holds 2 MB of logits per scored position; items of about 1,000 tokens are the use case (the quality set).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ref"))
import strata_tsv  # noqa: E402


def logits_row(logits, target: int, pos: int) -> "strata_tsv.Row":
    x = np.asarray(logits.float().numpy() if hasattr(logits, "float") else logits, dtype=np.float32).reshape(-1)
    m = float(x.max())
    lse = m + float(np.log(np.exp(x - m, dtype=np.float32).sum(dtype=np.float64)))
    k = strata_tsv.TOPK
    idx = np.argpartition(x, -k)[-k:]
    idx = idx[np.argsort(-x[idx], kind="stable")]
    top = [(int(i), float(x[i]) - lse) for i in idx]
    return strata_tsv.Row(pos, int(target), float(x[target]) - lse, top, float(x[strata_tsv.IM_END]) - lse)


def score_items(session, items: Iterable, log: Callable[[str], None]) -> list[tuple[str, list]]:
    """[(name, rows)] for items with `.name` and `.ids`; position p is scored on the token at p + 1."""
    out = []
    for it in items:
        ids = list(it.ids)
        if len(ids) < 2:
            raise ValueError(f"item {it.name} has fewer than 2 tokens")
        if len(ids) > session.context_limit:
            raise ValueError(f"item {it.name} has {len(ids)} tokens, above the context limit {session.context_limit}")
        positions = list(range(len(ids) - 1))
        res = session.teacher_force(ids, positions=positions, full_logits=True)
        rows = [logits_row(res.full_logits[p], ids[p + 1], p) for p in positions]
        log(f"scored {it.name}: {len(rows)} positions in {res.seconds:.1f} s (+{res.full_logits_seconds:.1f} s for the logits)")
        out.append((it.name, rows))
    return out
