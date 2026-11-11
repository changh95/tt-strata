"""The BF4 (bfp4_b) value grid of the device and quantizers that put weights on it (ADR-016).

Format (the demo's `bfp4_round`, which mirrors `bf4_host_packer.cpp`): in a linear weight [out, in], 16 consecutive output rows of ONE input column share an exponent; every element keeps a sign
and 3 mantissa bits: value = sign * q * 2**(E - 2) with q in 0..7 and E the shared exponent. The packer takes E = floor(log2(max |x| of the block)).

Any value that is already on this grid is packed back to itself by the packer (if the block's largest q is 4 or more it picks the same E; if all q are below 4 the lower E it picks holds the same
values exactly), so a quantizer may choose E and q freely and hand the result to the demo's cache builder as a bfloat16 tensor: the device then holds exactly what the quantizer chose.
Torch is imported inside the functions (the repo's own interpreter has none; run with the demo's interpreter through `chip run --none`).
"""
from __future__ import annotations

BLOCK = 16
QMAX = 7


def _blocks(weight):
    out = weight.shape[0]
    if out % BLOCK:
        raise ValueError(f"BF4 blocks need {BLOCK} | out_features, got {out}")
    return weight.detach().float().reshape(out // BLOCK, BLOCK, -1)


def _peak_exponent(magnitude):
    """E = floor(log2(block max)) per (block, column); 0 where the block is all zero (any finite scale gives q = 0 there; the demo's `bfp4_round` uses -200, whose scale underflows to 0 in float32 and
    turns a zero block into NaN: the checkpoint has no such block in the experts we touched, so the demo never meets it)."""
    import torch
    peak = magnitude.amax(dim=1, keepdim=True)
    _, e = torch.frexp(peak)
    return torch.where(peak > 0, e - 1, torch.zeros_like(e))


def round_rtn(weight):
    """Round to nearest (ties to even) on the grid with the packer's exponent: what the device holds when the checkpoint weights are packed as they are."""
    import torch
    x = _blocks(weight)
    mag = x.abs()
    scale = torch.exp2((_peak_exponent(mag) - 2).float())
    q = torch.round(mag / scale).clamp_(max=float(QMAX))
    return (torch.sign(x) * q * scale).reshape(weight.shape).to(torch.bfloat16)


def round_best_exponent(weight, shifts=(0, -1, -2), importance=None):
    """For every block pick the exponent E + shift (shift 0 is the packer's own, negative shifts give a finer grid and clip the block's largest values at q = 7) that minimizes the squared error.

    `importance` [in] (optional) weights the error of each input column (for example the mean square of the layer inputs); the default treats all columns alike. A block that is all zero stays zero."""
    import torch
    x = _blocks(weight)
    mag = x.abs()
    base = _peak_exponent(mag)
    w = torch.ones(1, 1, x.shape[2]) if importance is None else importance.float().reshape(1, 1, -1)
    best_err, best_val = None, None
    for s in shifts:
        scale = torch.exp2((base + s - 2).float())
        q = torch.round(mag / scale).clamp_(max=float(QMAX))
        val = q * scale
        err = (((val - mag) ** 2) * w).sum(dim=1, keepdim=True)
        if best_err is None:
            best_err, best_val = err, val
        else:
            take = err < best_err
            best_err = torch.where(take, err, best_err)
            best_val = torch.where(take, val, best_val)
    return (torch.sign(x) * best_val).reshape(weight.shape).to(torch.bfloat16)


def on_grid(weight) -> bool:
    """True when every block of `weight` can be written as q * 2**(E - 2) with q in 0..7 for one E per (block, column): what the packer stores without loss."""
    import torch
    x = _blocks(weight)
    mag = x.abs()
    peak_e = _peak_exponent(mag)
    for s in (0, -1, -2, -3):
        scale = torch.exp2((peak_e + s - 2).float())
        r = mag / scale
        ok = ((r - r.round()).abs() < 1e-6) & (r.round() <= QMAX)
        if s == 0:
            good = ok.all(dim=1, keepdim=True)
        else:
            good = good | ok.all(dim=1, keepdim=True)
    return bool(good.all())
