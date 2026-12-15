"""convert_ds41.py on the tiny DeepSeek pack of test_ds_ref: the TTQ it writes decodes to ds_ref's `--weights device` values (its own
`check`), its packer is tt-lab's (`lab_convert pack-strips` bytes), and a rerun resumes. Needs torch (the tt-metal Python) and g++."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

TT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(TT / "lab" / "convert"))
sys.path.insert(0, str(TT / "tools"))
pytest.importorskip("torch")
if shutil.which("g++") is None:
    pytest.skip("no g++", allow_module_level=True)
import convert_ds41  # noqa: E402
import ds41_plan  # noqa: E402
import test_ds_ref as T  # noqa: E402
import ttq_io  # noqa: E402


def tiny_pack(tmp_path):
    cfg = T.tiny_cfg()
    w = T.make_weights(cfg)
    pack = tmp_path / "pack"
    pack.mkdir()
    T.gguf_of(cfg, w, pack, types={"blk.0.attn_q_a.weight": 8, "blk.2.attn_output_b.weight": 8, "blk.3.attn_output_a.weight": 8,
                                   "output.weight": 8, "blk.1.ffn_gate_inp.weight": 30, "blk.1.ffn_down_shexp.weight": 8})
    prof = np.arange(cfg.n_layers * cfg.n_experts, dtype="<u4")[::-1].copy()
    prof.tofile(tmp_path / "prof.bin")
    plan = tmp_path / "plan.json"
    assert ds41_plan.main(["--profile", str(tmp_path / "prof.bin"), "--n", "20", "--layers", str(cfg.n_layers), "--experts",
                           str(cfg.n_experts), "--out", str(plan)]) == 0
    return cfg, w, pack, plan


def test_convert_then_check_against_the_device_judge(tmp_path):
    cfg, w, pack, plan = tiny_pack(tmp_path)
    out = tmp_path / "out"
    assert convert_ds41.main(["convert", "--pack", str(pack), "--plan", str(plan), "--out", str(out), "--threads", "2"]) == 0
    head, recs = ttq_io.read(out / convert_ds41.TTQ_FILE)
    assert (head["model"], head["layers"], head["experts"], head["dim"], head["vocab"], head["top_k"]) == \
        (41, cfg.n_layers, cfg.n_experts, cfg.dim, cfg.vocab, cfg.topk)
    by = {r.name: r for r in recs}
    assert by["blk.0.attn_q_a.weight"].format == ttq_io.FORMAT_BFP8_QSTRIP and by["blk.0.attn_kv.weight"].format == ttq_io.FORMAT_F32
    assert by["blk.1.ffn_gate_inp.weight"].format == ttq_io.FORMAT_BF16 and by["blk.3.attn_output_a.weight"].shape == (2, 16, 64)
    p = ds41_plan.read_plan(plan)
    assert by["blk.0.ffn_gate_exps.weight"].shape == (len(p["layers"][0]), cfg.moe_inter, cfg.dim)
    assert by["blk.0.ffn_down_exps.weight"].shape == (len(p["layers"][0]), cfg.dim, cfg.moe_inter)
    assert "token_embd.weight" not in by and "blk.1.engram_q.weight" not in by and "blk.1.engram_qk.weight" in by
    assert all(r.offset % 64 == 0 for r in recs) and min(r.offset for r in recs) == 1 << 20
    man = json.loads((out / "convert.json").read_text())
    assert man["records"] == len(recs) and man["resident_experts"] == 20 and not (out / "convert.json.partial").exists()
    res = tmp_path / "check.json"
    assert convert_ds41.main(["check", "--pack", str(pack), "--plan", str(plan), "--out", str(out), "--experts", "3",
                              "--threads", "2", "--json", str(res)]) == 0
    r = json.loads(res.read_text())
    assert r["pass"] and r["checked"] > 40 and all(c["equal"] for c in r["checks"])
    assert any(c["name"].startswith("blk.0.ffn_gate_exps.weight[") for c in r["checks"])
    # a damaged expert byte fails the check
    rec = by["blk.0.ffn_up_exps.weight"]
    with open(out / convert_ds41.TTQ_FILE, "r+b") as f:
        f.seek(rec.offset + 40)
        b = f.read(1)
        f.seek(rec.offset + 40)
        f.write(bytes([b[0] ^ 0x11]))
    assert convert_ds41.main(["check", "--pack", str(pack), "--plan", str(plan), "--out", str(out), "--experts", "8",
                              "--threads", "2"]) == 1


def test_a_rerun_resumes_and_writes_the_same_bytes(tmp_path):
    cfg, w, pack, plan = tiny_pack(tmp_path)
    a, b = tmp_path / "a", tmp_path / "b"
    assert convert_ds41.main(["convert", "--pack", str(pack), "--plan", str(plan), "--out", str(a), "--threads", "2"]) == 0
    items = convert_ds41.plan_records(__import__("ds_ref").GgufPack(pack), cfg, ds41_plan.read_plan(plan))
    b.mkdir()
    done = [it.name for it in items[: len(items) // 2]]
    state = {"plan_sha256": __import__("hashlib").sha256(plan.read_bytes()).hexdigest(),
             "bytes": convert_ds41.layout(items)[-1] + items[-1].size, "done": done}
    (b / "convert.json.partial").write_text(json.dumps(state))
    shutil.copy(a / convert_ds41.TTQ_FILE, b / convert_ds41.TTQ_FILE)                 # the first half "already written"
    with open(b / convert_ds41.TTQ_FILE, "r+b") as f:                                  # damage the second half and the header
        f.seek(convert_ds41.layout(items)[len(items) // 2])
        f.write(b"\xff" * 64)
        f.seek(0)
        f.write(b"\0" * 56)
    assert convert_ds41.main(["convert", "--pack", str(pack), "--plan", str(plan), "--out", str(b), "--threads", "2"]) == 0
    assert (a / convert_ds41.TTQ_FILE).read_bytes() == (b / convert_ds41.TTQ_FILE).read_bytes()


def test_the_packer_is_lab_converts(tmp_path):
    exe = tmp_path / "lab-convert"
    subprocess.run([str(TT / "lab" / "convert" / "build_lab_convert.sh"), str(exe)], check=True)
    rows, cols = 48, 2304 + 16
    x = (np.random.default_rng(3).standard_normal((rows, cols)) * np.exp2(np.random.default_rng(4).integers(-6, 6, (rows, 1)))).astype(np.float32)
    x[5, 32:48] = 0.0
    x[7, 64] = -1e-30
    (tmp_path / "x.f32").write_bytes(x.tobytes())
    for fmt, code in (("bfp4", ttq_io.FORMAT_BFP4_STRIP), ("bfp8q", ttq_io.FORMAT_BFP8_QSTRIP)):
        subprocess.run([str(exe), "pack-strips", str(tmp_path / "x.f32"), str(rows), str(cols), fmt, str(tmp_path / "p.bin")], check=True)
        assert convert_ds41.pack(x, code) == (tmp_path / "p.bin").read_bytes(), fmt
    with pytest.raises(ValueError):
        convert_ds41.pack(np.zeros((8, 32), np.float32), ttq_io.FORMAT_BFP4_STRIP)
