# time-series windowing 

import numpy as np

def create_sliding_windows(series, window_size=7):
    """
    Converts a 1D time series into sliding window samples.

    Args:
        series (array-like): Time series values
        window_size (int): Number of past days to use

    Returns:
        X (np.ndarray): Shape (samples, window_size)
        y (np.ndarray): Shape (samples,)
    """
    X, y = [], []

    for i in range(len(series) - window_size):
        X.append(series[i : i + window_size])
        y.append(series[i + window_size])

    return np.array(X), np.array(y)
