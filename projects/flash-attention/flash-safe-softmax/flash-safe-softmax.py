import math
import torch


def safe_softmax(scores: torch.Tensor) -> torch.Tensor:
    """
    Returns the softmax of each row of scores without overflowing.
    """
    m = scores.max(dim=-1, keepdim=True).values
    m = torch.where(torch.isinf(m), torch.zeros_like(m), m)  # a fully masked row has max -inf
    e = torch.exp(scores - m)
    total = e.sum(dim=-1, keepdim=True)
    return torch.where(total > 0, e / total.clamp(min=1e-300), torch.zeros_like(e))
    pass
