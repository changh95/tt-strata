"""The drop-ins (tt/slab/*.py) against the real ttnn, no device opened (tt/tests/ttnn_real.py: a child process with the tree's python;
TT_VISIBLE_DEVICES empty). After two device runs on 2026-12-05 failed on ttnn that the stand-ins had and the real module has not (RP2a-1:
ttnn.VectorUnpackToDestMode, which the bindings do not export at ttnn's top level; the PLE pass: binary_ng's broadcast rule):
- every ttnn.X.Y chain each drop-in's source uses resolves on the real module (classes, enums and their values, ops, sub-modules);
- the GR and QSA drop-ins build their program descriptors for every slab form with the real classes (ComputeConfigDescriptor and its
  unpack_to_dest_mode vector, KernelDescriptor, CBDescriptor, RuntimeArgs, MeshProgramDescriptor ...), on a stand-in mesh and tensors;
- the tests' stand-in modules offer only names the real ttnn has (each stand-in's own test calls ttnn_real.assert_real).
Skipped where the real ttnn cannot be imported (another python), unless STRATA_TT_METAL names a tree: then it must import."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ttnn_real as R  # noqa: E402

SLAB = Path(__file__).resolve().parents[1] / "slab"
DROP_INS = sorted(p for p in SLAB.glob("*.py") if p.name in ("gr.py", "ple.py", "qsa.py", "qsa_split.py", "moe.py", "indexer.py",
                                                                "indexer_tap.py"))
# the keyword arguments tt/slab/indexer.py and indexer_tap.py pass to each ttnn op (P1 RP3b step (a): ttnn ops only, no descriptor of ours)
INDEXER_KWARGS = {
    "all_gather": ["dim", "cluster_axis", "memory_config"],
    "mesh_partition": ["dim", "cluster_axis", "memory_config"],
    "experimental.indexer_score_dsa": ["chunk_start_idx", "compute_kernel_config", "seq_shard_axes", "weights"],
    "experimental.topk_large_indices": ["k"],
    "concat": ["dim", "memory_config"],
    "slice": ["memory_config"],
    "repeat_interleave": ["repeats", "dim", "memory_config"],
    "add": ["memory_config", "fast_and_approximate_mode"],
    "clone": ["memory_config"],
}
# sources outside DROP_INS that run on the device: the GDN drop-in (P1 RP2b), its tap and slab_check gdn
CHECKS = [SLAB / "gdn.py", SLAB / "gdn_tap.py", SLAB.parent / "tools" / "slab_check_gdn.py"]


@pytest.fixture(scope="module")
def real():
    if not R.available():
        pytest.skip("the real ttnn cannot be imported with this python (STRATA_TT_METAL unset)")
    return True


@pytest.mark.parametrize("path", DROP_INS, ids=[p.name for p in DROP_INS])
def test_every_ttnn_name_a_drop_in_uses_exists(real, path):
    chains = R.ttnn_chains(path)
    assert chains, path
    assert R.missing(chains) == [], f"{path.name} uses ttnn names the real module lacks"


@pytest.mark.parametrize("path", CHECKS, ids=[p.name for p in CHECKS])
def test_every_ttnn_name_a_check_tool_uses_exists(real, path):
    chains = R.ttnn_chains(path)
    assert chains, path
    assert R.missing(chains) == [], f"{path.name} uses ttnn names the real module lacks"


def test_the_name_scan_sees_what_failed_on_the_device(real, tmp_path):
    src = tmp_path / "old_gr.py"
    src.write_text("import ttnn\ncc = ttnn.ComputeConfigDescriptor()\ncc.unpack_to_dest_mode = ttnn.VectorUnpackToDestMode([])\n"
                   "def f(self):\n    return self.ttnn.experimental.fast_reduce_nc\n")
    assert R.ttnn_chains(src) == ["ComputeConfigDescriptor", "VectorUnpackToDestMode", "experimental", "experimental.fast_reduce_nc"]
    assert R.missing(R.ttnn_chains(src)) == ["VectorUnpackToDestMode"]


# the tests' stand-in ttnn modules: (the module, how to build its stand-in, the names that are test state, not ttnn)
STAND_INS = {"test_slab_gr": (lambda m: m.fake_ttnn(set(), []), set()),
             "test_slab_gr_tap": (lambda m: m.fake_ttnn(), {"calls", "capture", "tracing"}),
             "test_slab_qsa_tap": (lambda m: m.fake_ttnn([]), set()),
             "test_slab_ple": (lambda m: m.fake_ttnn([]), set()),
             "test_prefill_blocks": (lambda m: m.fake_ttnn([]), set()),
             "test_slab_gdn_tap": (lambda m: m.fake_ttnn([]), {"tracing", "capture"})}


@pytest.mark.parametrize("name", sorted(STAND_INS))
def test_the_stand_ins_offer_only_real_ttnn_names(real, name):
    import importlib
    try:
        mod = importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name == name:
            pytest.skip(f"{name} is not in this tree")
        raise
    build, state = STAND_INS[name]
    fake = build(mod)
    chains = [c for c in R.chains_of(fake) if c.split(".")[0] not in state]
    assert chains and R.missing(chains) == [], f"{name}'s stand-in offers ttnn names the real module lacks"


@pytest.mark.parametrize("drop_in, count", [("gr", 36), ("qsa", 12), ("indexer", 9)])
def test_the_programs_build_with_the_real_descriptors(real, drop_in, count):
    answer = R.ask({"build": drop_in})
    assert answer["errors"] == [] and len(answer["built"]) == count, answer


def test_the_indexer_passes_only_keywords_the_real_ops_document(real):
    """tt/slab/indexer.py (RP3b step (a)) is ttnn ops only: every keyword it passes is a documented argument of the real op (the
    bindings' docstrings name each one), so a misspelt or retired keyword fails here, not on the device."""
    assert R.ask({"kwargs": INDEXER_KWARGS})["kwargs_missing"] == {}


def test_the_kwarg_scan_sees_a_wrong_keyword(real):
    assert R.ask({"kwargs": {"all_gather": ["dim", "clustr_axis"], "no_such_op": ["x"]}})["kwargs_missing"] == {
        "all_gather": ["clustr_axis"], "no_such_op": ["x"]}


def test_the_expansion_model_is_the_demos_own_host_form(real):
    """tt/slab/indexer_stats.py's model of the demo's expansion chain (and the closed form step (b)'s kernel computes) against the demo's
    own host form of a selection row (ttnn/qsa.py emulate_block_expansion / emulate_sparse_row), at positions across the context: the
    first blocks (the causal prefix: complete < 512), the 512-block turn, and deep rows, each position's 4 phases."""
    import torch
    sys.path.insert(0, str(SLAB.parent))
    from slab import indexer_stats as XS
    positions = sorted({*range(0, 12), *range(2040, 2056), *range(4093, 4101), 30208, 30209, 30210, 30211, 131071, 262143})
    got = R.ask({"expansion": {"positions": positions, "seed": 5}})["expansion"]
    ids = torch.tensor(got["ids"], dtype=torch.int64)
    demo = torch.tensor(got["rows"], dtype=torch.int64)
    pos = torch.tensor(positions, dtype=torch.int64)
    assert torch.equal(XS.chain_model(ids, pos), demo)
    assert torch.equal(XS.closed_form(ids, pos), demo)
