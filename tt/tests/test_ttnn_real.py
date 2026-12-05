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
DROP_INS = sorted(p for p in SLAB.glob("*.py") if p.name in ("gr.py", "ple.py", "qsa.py", "moe.py"))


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
             "test_prefill_blocks": (lambda m: m.fake_ttnn([]), set())}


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


@pytest.mark.parametrize("drop_in, count", [("gr", 24), ("qsa", 6)])
def test_the_programs_build_with_the_real_descriptors(real, drop_in, count):
    answer = R.ask({"build": drop_in})
    assert answer["errors"] == [] and len(answer["built"]) == count, answer
