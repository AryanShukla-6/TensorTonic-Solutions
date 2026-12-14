import numpy as np

def softmax(x: list) -> np.ndarray:
    """
    Returns stable softmax probabilities as a NumPy array matching the shape of x.
    """
    # Write code here
    x = np.asarray(x)
    m = np.max(x, axis=-1, keepdims=True)
    denom = np.sum(np.exp(x-m), axis=-1, keepdims=True)
    return np.exp(x-m) / denom
    pass