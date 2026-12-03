"""P1 R7.2 (tt/resident/fn_mtp.py), CPU only: the MTP's names under the backbone's, and the input fusion against a direct transcription of
the demo's reference.mtp_input_fusion (zero-centred RMSNorms with fp32 variance and (1 + w); fc_hidden shared by the 4 branches over the
one 4H norm; the projected embedding added to every branch), on random weights (no checkpoint)."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resident"))
import fn_mtp  # noqa: E402


def test_the_mtp_tensors_are_read_under_the_backbone_layer_0_names():
    assert fn_mtp.MtpSource.name("model.language_model.layers.0.self_attn.q_proj.weight") == "mtp.layers.0.self_attn.q_proj.weight"
    assert fn_mtp.MtpSource.name("model.language_model.layers.0.mlp.experts.gate_up_proj") == "mtp.layers.0.mlp.experts.gate_up_proj"
    assert (fn_mtp.MtpSource.name("model.language_model.hyper_connection_mixer.hc_norm.weight")
            == "mtp.hyper_connection_mixer.hc_norm.weight")
    assert fn_mtp.MtpSource.name("lm_head.weight") == "lm_head.weight"  # (the LM head and the embedding: the backbone's)
    assert fn_mtp.MtpSource.name("model.language_model.embed_tokens.weight") == "model.language_model.embed_tokens.weight"


def _ref_fusion(e, R, ne, nh, fe, fh, eps=1e-6):
    def zc(x, w):
        x = x.double()
        return x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps) * (1.0 + w.double())
    emb = zc(e, ne) @ fe.double().T
    hid = zc(R.reshape(R.shape[0], -1), nh).reshape(R.shape[0], 4, -1) @ fh.double().T
    return hid + emb[:, None, :]


def test_the_fusion_is_the_references_per_branch():
    H = fn_mtp.H
    g = torch.Generator().manual_seed(3)
    fw = dict(ne=0.1 * torch.randn(H, generator=g), nh=0.1 * torch.randn(4 * H, generator=g),
              fe=0.02 * torch.randn(H, H, generator=g), fh=0.02 * torch.randn(H, H, generator=g))
    e, R = torch.randn(2, H, generator=g), 3.0 * torch.randn(2, 4, H, generator=g)
    got = fn_mtp.fusion(e, R, fw)
    want = _ref_fusion(e, R, fw["ne"], fw["nh"], fw["fe"], fw["fh"])
    assert got.shape == (2, 4, H)
    assert float((got.double() - want).norm() / want.norm()) < 1e-5
    # (the 4H-wide residual given flat is the same)
    assert torch.equal(fn_mtp.fusion(e, R.reshape(2, 4 * H), fw), got)
    # (one norm over the 10,240 values, not per branch: scaling one branch changes the others' rows)
    R2 = R.clone()
    R2[:, 1] *= 2
    assert not torch.allclose(fn_mtp.fusion(e, R2, fw)[:, 0], got[:, 0])
