"""The resident attention's dataflow walked on the host (P1 2b; tt/tests/attn_walk.cpp, attn_host/). The real attn_worker_reader /
attn_worker_writer / attn_leader_reader / attn_leader_writer compile on the host against attn_host/'s dataflow stand-in and run with the
program of r2_check's 2-row verify skeleton (attn_host/program.json: 33 cores, 4 attention layers), one process per core with its L1 at the
device addresses; the compute kernels are a replay of their CB protocol with data stamps; the streamers a stand-in. NOC transfers land at a
random time between their issue and their barrier. Over launches that cross the dense -> sparse switch, 4,095 -> 4,096 and 32,767 ->
32,768: nothing hangs, every CB ends at its resident count, each sparse row's list is the top-512 model's, every KV / ring / compressed
row read is the last write before the reading row (the stale-row check), M is the slots' max, the partials cover every worker once, the
outputs reach every streamer (attn_walk.cpp's header). The negative controls prove the walk sees such failures. Device-free.
Slow: the full case set, the controls, and program.json against a new dump (extract.py, about 40 s on the fake mesh)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "attn_host"))
import walk_lib as W  # noqa: E402


@pytest.fixture(scope="module")
def walk_build(tmp_path_factory):
    if shutil.which(os.environ.get("CXX", "g++")) is None:
        pytest.skip("no g++ on this host")
    out = tmp_path_factory.mktemp("attn_walk")
    W.gen(W.PROGRAM, out)
    W.build(W.KERNELS, out)
    return out


def walk(build_dir, name, args):
    r = W.run(build_dir, args)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), f"{name}:\n{r.stdout[-4000:]}\n{r.stderr[-2000:]}"
    return W.checks(r.stdout)


def test_walk_quick(walk_build):
    for name, args in W.QUICK.items():
        c = walk(walk_build, name, args)
        # (the checks ran: KV rows, q / M / partials / outputs every launch; the indexer's rows; the lists and masks in sparse launches)
        assert all(c[k] > 0 for k in ("kv rows", "ring rows", "compressed rows", "q / q'", "row max M", "partials", "projection rows",
                                      "outputs")), (name, c)
        if name != "dense":
            assert c["list rows"] > 0 and c["tail masks"] > 0 and c["score inputs"] > 0, (name, c)


@pytest.mark.slow
def test_walk_cases(walk_build):
    for name, args in W.FULL.items():
        walk(walk_build, name, args)


@pytest.mark.slow
@pytest.mark.parametrize("name", list(W.CONTROLS))
def test_negative_control(walk_build, tmp_path, name):
    kd = W.mutate(W.KERNELS, tmp_path, name)
    for g in ("ct.h", "walk.cfg"):
        shutil.copy(walk_build / g, tmp_path / g)
    W.build(kd, tmp_path)
    r = W.run(tmp_path, W.control_args(kd, name))
    want = W.CONTROLS[name][4]
    assert r.returncode != 0 and "FAILED" in r.stdout and (want is None or want in r.stdout), f"{name} not caught:\n{r.stdout[-3000:]}"


@pytest.mark.slow
def test_program_is_current(tmp_path):
    """program.json is the program the tree builds today
    (regenerate: python3 tt/tests/attn_host/extract.py tt/tests/attn_host/program.json, in the tt-metal python env)"""
    pytest.importorskip("ttnn")
    out = tmp_path / "program.json"
    r = subprocess.run([sys.executable, str(HERE / "attn_host" / "extract.py"), str(out)], capture_output=True, text=True, timeout=900,
                       env={k: v for k, v in os.environ.items() if not k.startswith("RESIDENT_")})
    assert r.returncode == 0, r.stderr[-3000:]
    assert json.loads(out.read_text()) == json.loads(W.PROGRAM.read_text()), \
        "the attention program changed: regenerate tt/tests/attn_host/program.json (extract.py) and rerun the walk"
