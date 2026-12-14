import torch
import torch.nn.functional as F
def rmsnorm(x: torch.Tensor, g: torch.Tensor, epsilon: float) -> torch.Tensor:
    """
    Returns the RMS-normalized tensor with the same shape and dtype as x.
    """
    normalized = F.rms_norm(x.float(), (x.shape[-1],), weight=g.float(), eps=float(epsilon))
    return normalized.to(x.dtype)
    pass
