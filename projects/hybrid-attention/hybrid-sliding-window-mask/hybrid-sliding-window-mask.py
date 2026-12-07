import math
import torch


def sliding_window_mask(seq_len: int, window: int) -> torch.Tensor:
    """
    Returns a seq_len by seq_len boolean mask: True where query i may see key j.
    """
    i = torch.arange(seq_len)[:, None]  # query positions, as a column
    j = torch.arange(seq_len)[None, :]  # key positions, as a row
    return (j <= i) & (i - j < window)
    pass
