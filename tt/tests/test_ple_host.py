"""tt/resident/ple_host.py (P1 R5.3): the fast host PLE lookup gives the demo's n-gram ids and StubPLEEmbedding's rows, bit for bit (CPU only;
the row test reads the Q2_0 pack's n-gram table and is skipped without it)."""
import json
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt" / "resident"))
r2 = pytest.importorskip("r2_check")

PACK = Path(r2.PACK)
ITEMS = r2.REF_AB / "items.jsonl"


def _spec(D):
    return D.ref.build_ngram_hash_spec(unigram_vocab_size=r2.VOCAB, ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=20_000_000,
                                       ple_layer_index=0, seed=1234, divisible_by=128)


@pytest.fixture(scope="module")
def demo():
    try:
        return r2.demo()
    except Exception as e:  # (the pinned demo is not importable here)
        pytest.skip(f"demo reference: {e}")


def test_the_ids_are_the_demos_token_by_token_with_eos(demo):
    """ple_host's integer ids for one token after a 2-token context = reference.ngram_token_ids on the whole sequence, including EOS
    tokens (the trigram's second-previous token is EOS right after one) and the first two positions (EOS context)"""
    import ple_host
    spec = _spec(demo)
    look = ple_host.PLEHostLookup.__new__(ple_host.PLEHostLookup)  # (the id arithmetic only: no pack)
    look.m0, look.m1, look.m2 = (int(v) for v in spec.layer_multipliers.tolist())
    look.primes, look.offsets = [int(v) for v in spec.head_vocab_sizes.tolist()], [int(v) for v in spec.head_offsets.tolist()]
    look.hpn, look.eos = 8, r2.EOS
    g = torch.Generator().manual_seed(0)
    for trial in range(30):
        seq = torch.randint(0, r2.VOCAB, (200,), generator=g)
        seq[torch.randint(0, 200, (6,), generator=g)] = r2.EOS
        if trial % 3 == 0:
            seq[:2] = r2.EOS
        want, _ = demo.ref.ngram_token_ids(seq.view(1, -1), None, r2.EOS, spec)
        ctx, c0, c1 = None, r2.EOS, r2.EOS
        for p, t in enumerate(seq.tolist()):
            got = look.ids(t, c0, c1)
            assert got == want[0, p].tolist(), (trial, p)
            one, ctx = demo.ref.ngram_token_ids(torch.tensor([[t]]), ctx, r2.EOS, spec)  # (the stub's per-token call)
            assert got == one[0, 0].tolist()
            c0, c1 = c1, t


@pytest.mark.skipif(not PACK.exists() or not ITEMS.exists(), reason="the Q2_0 pack or the Ref A' items")
def test_the_rows_are_the_stubs_bit_for_bit_on_a_served_stream(demo):
    """the e rows of 300 tokens of a Ref A' stream (and the same stream with EOS tokens in it): PLEHostLookup = StubPLEEmbedding exactly,
    the context carried the same; prints both per-token times (warm)"""
    import flashnext as F
    import ple_host
    src = F.PackSource(str(PACK), "Q2_0")
    stub = r2.StubPLEEmbedding(src, demo)
    fast = ple_host.PLEHostLookup(src.pack, stub.spec, r2.EOS)
    ids = json.loads(ITEMS.read_text().splitlines()[0])["ids"][:300]
    for stream in (ids, [r2.EOS if k % 37 == 5 else t for k, t in enumerate(ids)]):
        cs = cf = None
        ts = tf = 0.0
        for t in stream:
            a = time.perf_counter()
            es, cs = stub.lookup(torch.tensor([[t]]), cs)
            b = time.perf_counter()
            ef, cf = fast.lookup(torch.tensor([[t]]), cf)
            c = time.perf_counter()
            ts, tf = ts + b - a, tf + c - b
            assert es.dtype == ef.dtype == torch.bfloat16 and es.shape == ef.shape == (1, 1, 2560)
            assert torch.equal(es.view(torch.int16), ef.view(torch.int16))
            assert torch.equal(cs, cf)
        print(f"per token: stub {ts / len(stream) * 1e3:.3f} ms, fast {tf / len(stream) * 1e3:.3f} ms")
    fast.close()
