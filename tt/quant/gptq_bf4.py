"""GPTQ on the device's BF4 grid (ADR-016). Batched over experts; CPU, float32; torch is imported inside the functions (run with the demo's interpreter through `chip run --none`).

A weight W [out, in] is quantized column by column over the input dimension (Frantar et al., GPTQ): the error of every column is spread over the columns still to come with the
inverse of the damped Hessian H = X^T X of the layer's inputs, so the layer output, not the weight, stays close. The grid is the device's (`bf4_grid.py`): 16 consecutive output rows
of one input column share an exponent E, a value is sign * q * 2**(E - 2), q in 0..7. Because the groups lie along the OUTPUT dimension, the exponent of a group is chosen inside the
column step, from the current error-corrected column: E = floor(log2(group peak)) + shift, the shift (from `shifts`) with the smallest error of this column; shift 0 is the packer's own exponent.

Returned: the dequantized weights (float32), the signed integer codes (int8, sign * q) and the exponents (int8, one per group and column): everything `bf4_store.py` keeps.
"""
from __future__ import annotations

BLOCK = 16
QMAX = 7


def _quantize_column(w, shifts):
    """w [B, out] -> (dequantized [B, out], signed q [B, out] int8, exponent [B, out // 16] int8) on the BF4 grid, group exponent chosen among peak exponent + shifts."""
    import torch
    b, out = w.shape
    g = w.reshape(b, out // BLOCK, BLOCK)
    mag = g.abs()
    peak = mag.amax(dim=2, keepdim=True)
    _, e = torch.frexp(peak)
    base = torch.where(peak > 0, e - 1, torch.zeros_like(e))                   # floor(log2(peak)); 0 for an all-zero group (any finite scale gives q = 0)
    best_err = best_val = best_q = best_e = None
    for s in shifts:
        ex = base + s
        scale = torch.exp2((ex - 2).float())
        q = torch.round(mag / scale).clamp_(max=float(QMAX))
        val = q * scale
        err = ((val - mag) ** 2).sum(dim=2, keepdim=True)
        if best_err is None:
            best_err, best_val, best_q, best_e = err, val, q, ex
        else:
            take = err < best_err
            best_err = torch.where(take, err, best_err)
            best_val = torch.where(take, val, best_val)
            best_q = torch.where(take, q, best_q)
            best_e = torch.where(take, ex, best_e)
    sign = torch.sign(g)
    deq = (sign * best_val).reshape(b, out)
    code = (sign * best_q).reshape(b, out).to(torch.int8)
    return deq, code, best_e.reshape(b, out // BLOCK).to(torch.int8)


def gptq(weight, hessian, *, damp: float = 0.01, block: int = 128, shifts=(0, -1)):
    """GPTQ of weight [B, out, in] (or [out, in]) against hessian [B, in, in] (or [in, in]). See the module text.

    `damp` is the share of the mean diagonal added to the diagonal (the usual 0.01). A column whose Hessian diagonal is zero (no calibration token ever excited it) is rounded alone, without error feedback."""
    import torch
    squeeze = weight.dim() == 2
    W = (weight[None] if squeeze else weight).detach().float().clone()
    H = (hessian[None] if squeeze else hessian).detach().float().clone()
    b, out, n = W.shape
    if out % BLOCK:
        raise ValueError(f"BF4 groups need {BLOCK} | out_features, got {out}")
    idx = torch.arange(n)
    diag = H[:, idx, idx]
    dead = diag <= 0
    H[:, idx, idx] = torch.where(dead, torch.ones_like(diag), diag)
    mean_diag = H[:, idx, idx].mean(dim=1)
    H[:, idx, idx] += (damp * mean_diag)[:, None]
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    U = torch.linalg.cholesky(Hinv, upper=True)                                 # Hinv = U^T U
    del H, L, Hinv
    deq = torch.zeros_like(W)
    code = torch.zeros((b, out, n), dtype=torch.int8)
    expo = torch.zeros((b, out // BLOCK, n), dtype=torch.int8)
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        W1 = W[:, :, i1:i2].clone()
        Err = torch.zeros_like(W1)
        U1 = U[:, i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, :, i]
            d = U1[:, i, i]
            dq, cd, ex = _quantize_column(w, shifts)
            deq[:, :, i1 + i], code[:, :, i1 + i], expo[:, :, i1 + i] = dq, cd, ex
            err = (w - dq) / d[:, None]
            err = torch.where(dead[:, i1 + i, None], torch.zeros_like(err), err)   # a dead column carries no feedback
            if i + 1 < i2 - i1:
                W1[:, :, i + 1:] -= err[:, :, None] * U1[:, i, i + 1:][:, None, :]
            Err[:, :, i] = err
        if i2 < n:
            W[:, :, i2:] -= torch.bmm(Err, U[:, i1:i2, i2:])
    if squeeze:
        return deq[0], code[0], expo[0]
    return deq, code, expo


def dequantize(code, expo):
    """Signed codes [B, out, in] (or [out, in]) and exponents [B, out // 16, in] back to float32 values of the grid: sign * q * 2**(E - 2)."""
    import torch
    squeeze = code.dim() == 2
    c = code[None] if squeeze else code
    e = expo[None] if squeeze else expo
    b, out, n = c.shape
    scale = torch.exp2((e.float() - 2)).repeat_interleave(BLOCK, dim=1)           # [B, out, in]
    v = c.float() * scale
    return v[0] if squeeze else v


def weighted_error(weight, quantized, hessian):
    """tr((W - Q) H (W - Q)^T) per batch item: the squared output error on the calibration inputs (summed over the tokens)."""
    import torch
    d = (weight.float() - quantized.float())
    if d.dim() == 2:
        return float(torch.einsum("oi,ij,oj->", d, hessian.float(), d))
    return torch.einsum("boi,bij,boj->b", d, hessian.float(), d)
