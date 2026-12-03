"""P1 R7 (`--decode resident-mtp`, ADR-018), device-free: the engine side — the chain opened with its MTP for the slab pass, the view of the
MTP layer's caches and experts, the flow over steps that commit one or two tokens (stop and max_new per token, the draft counts), the switches
(CHIPSPLIT off, N 48, R7's entry), the run config; and tt/resident/r7_engine.py's host rules (the PLE contexts, the commit, the teacher-forced
pairs) and the verify model's 16-slot PLE ring at the hand-off (r6_handoff)."""
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import engine_demo as D
import engine_resident as R

ROOT = Path(__file__).resolve().parents[2]
EOS = D.EOS_IDS[0]
sys.path.insert(0, str(ROOT / "tt" / "tests"))
from test_engine_resident import FakeSession, Hk, PROMPT, fake_chain  # noqa: E402


# ---- switches -----------------------------------------------------------------------------------------------------------------------------
def test_resident_mtp_opens_the_chain_with_its_mtp_and_takes_no_mtp_flag():
    opts = D.chain_options(SimpleNamespace(decode="resident-mtp", prefill_slab=(2048, 1024, 512)))
    assert opts["chain"]["mtp"] == R.MTP_CHAIN_DRAFTS and opts["command_queues"] == 2 and opts["chain"]["mtp_sampled"] is True
    with pytest.raises(D.DemoStartupError, match="no --mtp"):
        D.chain_options(SimpleNamespace(decode="resident-mtp", mtp=4))
    assert D.replay_gate_mode(SimpleNamespace(decode="resident-mtp")) == "report"
    assert R.builds_resident("resident-mtp") and R.decodes_resident("resident-mtp") and not R.decodes_resident("resident-idle")


def test_resident_mtp_turns_the_chip_split_off_and_defaults_to_48(monkeypatch):
    env = R.resident_env(48, {}, mode="resident-mtp")
    assert env["RESIDENT_QSA_CHIPSPLIT"] == "0" and env["RESIDENT_KCB_EXTRA_KB"] == "48"
    assert R.resident_env(32, {})["RESIDENT_QSA_CHIPSPLIT"] == "1"
    assert R.default_kcb_kb("resident-mtp") == 48 and R.default_kcb_kb("resident") == R.DEFAULT_KCB_KB
    import engine_main as M
    ns = M.build_parser().parse_args(["--serve", "--decode", "resident-mtp"])
    assert ns.decode == "resident-mtp" and ns.resident_kcb_kb is None


def test_the_entry_of_resident_mtp_is_r7s(monkeypatch):
    monkeypatch.delenv(R.RESIDENT_ENTRY_ENV, raising=False)
    seen = []
    monkeypatch.setattr(R.importlib, "import_module", lambda m: seen.append(m) or SimpleNamespace(ResidentSpecDecode="R7", ResidentDecode="R6"))
    assert R.load_resident_class(mode="resident-mtp") == "R7" and R.load_resident_class() == "R6" and seen == ["r7_engine", "r6_engine"]


def test_engine_main_refuses_mtp_with_resident_mtp(capsys):
    import engine_main as M
    base = ["--serve", "--hardware-profile", "tt-quietbox-2", "--checkpoint", "/nonexistent", "--decode", "resident-mtp"]
    assert M.entry([*base, "--mtp", "4"]) == 2 and "--mtp" in capsys.readouterr().err


def test_make_run_config_passes_resident_mtp_without_an_mtp_flag(tmp_path):
    sys.path.insert(0, str(ROOT / "tt" / "serve"))
    import make_run_config as M
    a = M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", decode="resident-mtp", resident_kcb_kb=48)["args"]
    assert a[a.index("--decode") + 1] == "resident-mtp" and a[a.index("--resident-kcb-kb") + 1] == "48" and "--mtp" not in a
    with pytest.raises(SystemExit):
        M.build("tt-quietbox-2", "/tok", "/ckpt", "/cache", decode="resident-mtp", mtp=4)
    assert M.pack_records_default("Q2_0", tmp_path, decode="resident-mtp") is None
    (tmp_path / "ref").mkdir()
    (tmp_path / "ref" / "pack-q2_0-resident-mtp-greedy-records.jsonl").write_text("")
    assert M.pack_records_default("Q2_0", tmp_path, decode="resident-mtp").name == "pack-q2_0-resident-mtp-greedy-records.jsonl"


# ---- the view -----------------------------------------------------------------------------------------------------------------------------------
class MtpStreamer:
    def __init__(self):
        self.borrowed = []

    @contextmanager
    def layer(self, layer_index, *, namespace="backbone"):
        self.borrowed.append((layer_index, namespace))
        yield (f"w01-{namespace}-{layer_index}", f"w2-{namespace}-{layer_index}")


def mtp_chain():
    att = SimpleNamespace(packed_kv_cache="kv-mtp", compressed_index_cache="ci-mtp", raw_key_ring="ring-mtp")
    mtp = SimpleNamespace(alignment=SimpleNamespace(generic_state=SimpleNamespace(attention=att)),
                          chunk_extension=SimpleNamespace(layer_chunk_state=SimpleNamespace(attention=SimpleNamespace(kept_raw="kept-mtp"))))
    c = fake_chain(mtp=mtp)
    c.construction.builder.expert_streamer = MtpStreamer()
    return c


def test_the_view_takes_the_mtp_layers_caches_and_experts():
    c = mtp_chain()
    v = R.DemoStateView.from_chain(c, pack="PACK", mtp=True)
    assert v.mtp == R.QsaView(48, "kv-mtp", "ci-mtp", "ring-mtp", "kept-mtp")
    assert v.mtp_routed == ("w01-mtp-0", "w2-mtp-0") and (0, "mtp") in c.construction.builder.expert_streamer.borrowed
    assert len(v.qsa) == 12 and len(v.routed) == 48
    with pytest.raises(R.ResidentConfigError, match="without MTP"):
        R.DemoStateView.from_chain(c)                                   # (R6 still refuses an MTP chain)
    with pytest.raises(R.ResidentConfigError, match="opened with its MTP"):
        R.DemoStateView.from_chain(fake_chain(), mtp=True)


# ---- one request -------------------------------------------------------------------------------------------------------------------------
class SpecResident:
    """a resident whose steps commit lists of tokens (r7_engine.ResidentSpecDecode's interface)"""

    def __init__(self, events, script):
        self.events, self.script, self.counts = events, list(script), (0, 0)
        self.samples = False

    def start(self, position, token, ple_context, *, sampling, from_demo):
        self.events.append(("resident.start", position, token, from_demo))

    def step(self, force=None):
        if force is not None:
            self.events.append(("resident.step", "force", force))
            return 0
        out = self.script.pop(0)
        a, o = self.counts
        self.counts = (a + (len(out) == 2), o + 1)
        self.events.append(("resident.step", tuple(out)))
        return out

    def spec_counts(self):
        return self.counts

    def stop(self):
        self.events.append(("resident.stop",))

    def reset(self):
        self.events.append(("resident.reset",))


def spec_flow(script, **kw):
    ev = []
    return R.ResidentFlow(FakeSession(ev, **kw), SpecResident(ev, script), vocab=D.VOCAB), ev


def run(f, ids, max_new=8):
    h = Hk()
    return f.run(ids, max_new, stop_ids=D.EOS_IDS, on_token=h.on_token, should_stop=h.should_stop), h


def test_a_step_commits_one_or_two_tokens_and_the_draft_counts_come_back():
    f, ev = spec_flow([[5, 6], [7], [8, EOS], [9]])
    r, h = run(f, PROMPT)
    assert r.token_ids == [5, 6, 7, 8, EOS] and r.finish == "stop" and r.stop_token == EOS and h.tokens == [5, 6, 7, 8]
    assert r.drafts == (2, 3)                                              # (accepted, offered) of the 3 steps run
    assert [e for e in ev if e[0] == "resident.step"] == [("resident.step", (5, 6)), ("resident.step", (7,)), ("resident.step", (8, EOS))]


def test_a_stop_token_first_in_a_pair_drops_the_second_and_max_new_cuts_a_pair():
    r, h = run(spec_flow([[5, 6], [EOS, 9]])[0], PROMPT)
    assert r.token_ids == [5, 6, EOS] and r.finish == "stop" and h.tokens == [5, 6]
    r, h = run(spec_flow([[5, 6], [7, 8]])[0], PROMPT, max_new=3)
    assert r.token_ids == [5, 6, 7] and r.finish == "length" and h.tokens == [5, 6, 7]


def test_the_backend_reports_the_resident_drafts():
    flow_, _ev = spec_flow([[5, 6], [EOS]])
    be = D.DemoBackend.__new__(D.DemoBackend)
    be.flow, be.session = flow_, flow_.session
    req = SimpleNamespace(ids=PROMPT, max_new=8, sampling=None)
    hooks = SimpleNamespace(on_token=lambda t: None, should_stop=lambda: None, on_progress=None)
    g = be._generate_resident(req, hooks)
    assert g.finish == "stop" and g.drafts_accepted == 1 and g.drafts_offered == 2


# ---- r7_engine's host rules and the hand-off's ring ------------------------------------------------------------------------------------------
def test_r7_host_rules():
    torch = pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "tt" / "resident"))
    try:
        import r7_engine as E
    except ImportError as e:                                               # (r6_engine's imports)
        pytest.skip(f"r7_engine: {e}")
    assert E.commit(1, 4, 5, 4) == [4, 5] and E.commit(0, 3, 5, 4) == [3]
    assert E.tf_pairs(1) == [] and E.tf_pairs(4) == [(0, 2), (2, 1)] and E.tf_pairs(5) == [(0, 2), (2, 2)]
    assert E.ctx_of([], None) is None and E.ctx_of([7], None).tolist() == [[E.EOS, 7]]   # (the n-gram padding token, r6_engine.EOS)
    assert E.ctx_of([7], (3, 4)).tolist() == [[4, 7]] and E.ctx_of([], (3, 4)).tolist() == [[3, 4]] and E.ctx_of([1, 2, 3]).tolist() == [[2, 3]]
    assert E.ctx_of([7], torch.tensor([[3, 4]])).tolist() == [[4, 7]]


def test_the_verify_models_ple_ring_takes_the_demos_rows_at_position_mod_16():
    sys.path.insert(0, str(ROOT / "tt" / "resident"))
    import r6_handoff as H
    rows = np.arange(9, dtype=np.float32)[:, None, None] * np.ones((9, 4, 2560), dtype=np.float32) + 1
    P = 21
    ring = H.ple_ring_from_history(rows, P, slots=16)
    assert ring.shape == (16, 4, 2560)
    for i in range(9):
        assert (ring[(P - 9 + i) % 16] == i + 1).all()
    assert sum(int((ring[s] == 0).all()) for s in range(16)) == 7
    assert np.array_equal(H.ple_ring_from_history(rows, P), H.ple_ring_from_history(rows, P, slots=9))     # (R6's 9 slots unchanged)
    img = H.ple_ring_device_image(H.ple_ring_start([rows[:, :, 640 * c: 640 * (c + 1)] for c in range(4)], P, slots=16))
    assert img.shape == (4, 16, 4, 1024)
