"""gptq_core.py - GPTQ (Frantar et al., ICLR 2023, Algorithm 1) and round-to-nearest (RTN).

Faithful re-implementation of the authors' reference code, IST-DASLab/gptq at commit
2d65066eeb06a5c9ff5184d8cebdf33662c67faf (files quant.py and gptq.py), restricted to the
settings this project uses:
  * uniform, asymmetric, min-max grid per row (optionally per group of columns);
    no MSE grid search, no symmetric grid, no trits;
  * Hessian accumulated exactly as GPTQ.add_batch: running average of 2 x x^T, in float32;
  * dead inputs (diag(H) == 0), 1% damping, upper Cholesky factor of H^-1, lazy blocks of 128.

Column order (what the paper says vs what came later):
  * "fixed"  - left to right. This is the paper's Algorithm 1.
  * "act"    - descending diag(H). A LATER addition to the authors' repository (act-order).
  * "random" - a random permutation. Our control; not in the authors' code.
  * a LongTensor permutation - any explicit order (used by the unit tests).

All functions return DEQUANTIZED weights s * (q - z) in float32: the model still runs in FP16
("simulated quantization"). This measures accuracy exactly; it saves no memory and no time.
"""
import math

import torch

REFERENCE_COMMIT = "2d65066eeb06a5c9ff5184d8cebdf33662c67faf"


# ---------------------------------------------------------------- the grid (quant.py)
def find_params(W, bits):
    """Per-row asymmetric min-max grid, as Quantizer.find_params(perchannel=True, sym=False, mse=False).

    W: (rows, cols) float tensor. Returns scale (rows, 1), zero (rows, 1), maxq.
    The range is widened to include 0, so 0 is always exactly representable.
    """
    maxq = 2 ** bits - 1
    zeros = torch.zeros(W.shape[0], device=W.device, dtype=W.dtype)
    xmin = torch.minimum(W.min(dim=1).values, zeros)
    xmax = torch.maximum(W.max(dim=1).values, zeros)
    both_zero = (xmin == 0) & (xmax == 0)
    xmin[both_zero] = -1
    xmax[both_zero] = +1
    # Divide by a TENSOR, as the reference does (its maxq is a tensor). On CUDA, dividing by a plain
    # Python number is computed as x * (1/maxq), which can differ in the last bit and flip roundings.
    scale = (xmax - xmin) / torch.tensor(maxq, device=W.device)
    zero = torch.round(-xmin / scale)
    return scale.unsqueeze(1), zero.unsqueeze(1), maxq


def quantize(x, scale, zero, maxq):
    """Round to the nearest grid level and return its real value s * (q - z) (quant.quantize)."""
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return scale * (q - zero)


def grid_codes(Q, scale, zero):
    """Integer codes q = Q / s + z of dequantized weights (used to check that Q lies on the grid)."""
    return Q / scale + zero


# ---------------------------------------------------------------- RTN baseline
def rtn_quantize_weight(W, bits, groupsize=-1):
    """Round-to-nearest on exactly the grid GPTQ uses (computed in float32, like GPTQ's grid)."""
    W = W.float()
    if groupsize == -1:
        scale, zero, maxq = find_params(W, bits)
        return quantize(W, scale, zero, maxq)
    Q = torch.empty_like(W)
    for c in range(0, W.shape[1], groupsize):
        scale, zero, maxq = find_params(W[:, c:c + groupsize], bits)
        Q[:, c:c + groupsize] = quantize(W[:, c:c + groupsize], scale, zero, maxq)
    return Q


# ---------------------------------------------------------------- Hessian (gptq.GPTQ.add_batch)
class HessianAccumulator:
    """H = (2 / n) * sum over calibration sequences of X_seq X_seq^T, accumulated like GPTQ.add_batch.

    n counts sequences (batch entries), not tokens. The overall scale of H does not change GPTQ's
    result (damping is relative), but it is kept identical to the reference for exact comparison.
    """

    def __init__(self, ncols, device):
        self.H = torch.zeros((ncols, ncols), device=device, dtype=torch.float32)
        self.nsamples = 0

    def add_batch(self, inp):
        if inp.dim() == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if inp.dim() == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        inp = inp.t()
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())


# ---------------------------------------------------------------- column order
def column_order(order, H, seed=0):
    """Return a permutation of the columns, or None for the paper's fixed left-to-right order."""
    ncols = H.shape[0]
    if isinstance(order, torch.Tensor):
        return order.to(H.device)
    if order == "fixed":
        return None
    if order == "act":                      # later repository addition (act-order)
        return torch.argsort(torch.diag(H), descending=True)
    if order == "random":                   # our control
        g = torch.Generator().manual_seed(int(seed))
        return torch.randperm(ncols, generator=g).to(H.device)
    raise ValueError(f"unknown order {order!r}")


# ---------------------------------------------------------------- GPTQ (gptq.GPTQ.fasterquant)
def gptq_quantize_weight(W, H, bits, groupsize=-1, blocksize=128, percdamp=0.01,
                         order="fixed", seed=0, static_groups=False):
    """GPTQ for one linear layer.

    W: (d_row, d_col) weights. H: (d_col, d_col) Hessian from HessianAccumulator.
    Returns (Q, stats): Q (d_row, d_col) float32 dequantized weights in the ORIGINAL column order;
    stats holds GPTQ's own error estimate (sum of the reference code's `Losses`) and the order used.
    """
    W = W.clone().float()
    H = H.clone().float()
    ncols = W.shape[1]

    if groupsize == -1:
        # one grid per row, fixed from the original row before any column is changed
        scale, zero, maxq = find_params(W, bits)

    dead = torch.diag(H) == 0               # inputs that were always zero on the calibration data
    H[dead, dead] = 1
    W[:, dead] = 0

    if groupsize != -1 and static_groups:   # later repository addition (--static-groups)
        groups = [find_params(W[:, i:i + groupsize], bits) for i in range(0, ncols, groupsize)]

    perm = column_order(order, H, seed)
    if perm is not None:
        W = W[:, perm]
        H = H[perm][:, perm]

    # Insight 3: damping, then the upper Cholesky factor of H^-1, computed once
    damp = percdamp * torch.mean(torch.diag(H))
    diag = torch.arange(ncols, device=W.device)
    H[diag, diag] += damp
    H = torch.linalg.cholesky(H)
    H = torch.cholesky_inverse(H)
    Hinv = torch.linalg.cholesky(H, upper=True)

    Q = torch.zeros_like(W)
    Losses = torch.zeros_like(W)
    for i1 in range(0, ncols, blocksize):  # Insight 2: lazy batches of `blocksize` columns
        i2 = min(i1 + blocksize, ncols)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Losses1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i]
            if groupsize != -1:
                if not static_groups:
                    if (i1 + i) % groupsize == 0:   # new group: grid from the current weights
                        scale, zero, maxq = find_params(W[:, (i1 + i):(i1 + i + groupsize)], bits)
                else:
                    idx = i1 + i
                    if perm is not None:
                        idx = perm[idx]
                    scale, zero, maxq = groups[int(idx) // groupsize]
            q = quantize(w.unsqueeze(1), scale, zero, maxq).flatten()   # Q[:,j] <- quant(W[:,j])
            Q1[:, i] = q
            Losses1[:, i] = (w - q) ** 2 / d ** 2
            err1 = (w - q) / d                                          # E[:,j-i]
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))  # update inside block
            Err1[:, i] = err1
        Q[:, i1:i2] = Q1
        Losses[:, i1:i2] = Losses1 / 2
        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])                    # one lazy update for the rest

    if perm is not None:
        Q = Q[:, torch.argsort(perm)]
    stats = {"gptq_loss_estimate": float(torch.sum(Losses).item()),
             "order": order if isinstance(order, str) else "explicit"}
    return Q, stats


# ---------------------------------------------------------------- measurements
@torch.no_grad()
def reconstruction_errors(W, Wq, X):
    """Relative weight error ||W - Wq||^2 / ||W||^2 and relative layer-output error
    ||(W - Wq) X||^2 / ||W X||^2 (Frobenius norms). X: (d_col, n_tokens) held-out inputs."""
    W = W.float()
    Wq = Wq.float()
    X = X.float()
    dW = W - Wq
    return {"weight_rel_err": float((dW.pow(2).sum() / W.pow(2).sum()).item()),
            "output_rel_err": float(((dW @ X).pow(2).sum() / (W @ X).pow(2).sum()).item())}


def storage_estimate(model, quantized_names, bits, groupsize=-1, scale_bits=16, zero_bits=None):
    """Estimated storage if the quantized weights were packed (nothing is packed in this project).

    Each quantized weight costs `bits`; each row (or row-group) adds one scale (scale_bits) and one
    zero-point (zero_bits, default = bits). Every other parameter (embeddings, positional
    embeddings, LayerNorms, biases, the tied output layer counted once) stays FP16 = 16 bits.
    """
    zero_bits = bits if zero_bits is None else zero_bits
    modules = dict(model.named_modules())
    q_params, q_bits = 0, 0.0
    quantized_ids = set()
    for name in quantized_names:
        Wt = modules[name].weight
        quantized_ids.add(id(Wt))
        d_row, d_col = Wt.shape
        ngroups = 1 if groupsize == -1 else math.ceil(d_col / groupsize)
        q_params += d_row * d_col
        q_bits += d_row * d_col * bits + d_row * ngroups * (scale_bits + zero_bits)
    other = sum(p.numel() for p in model.parameters() if id(p) not in quantized_ids)
    total = q_params + other
    return {"quantized_params": q_params, "fp16_params": other, "total_params": total,
            "bits_per_quantized_weight": q_bits / q_params if q_params else float("nan"),
            "bits_per_param_whole_model": (q_bits + 16 * other) / total,
            "estimated_size_MB": (q_bits + 16 * other) / 8 / 1e6,
            "fp16_size_MB": 16 * total / 8 / 1e6}
