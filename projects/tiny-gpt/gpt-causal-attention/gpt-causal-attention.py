import math
import torch


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple:
    """
    Returns (output, weights) where each position attends only to itself and earlier positions.
    """
    T, d_k = k.shape[-2], k.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)
    mask = torch.triu(torch.ones(T, T), diagonal=1)
    scores = scores.masked_fill(mask.bool(), -torch.inf)
    weights = scores.softmax(dim=-1)
    return weights @ v, weights
    pass
