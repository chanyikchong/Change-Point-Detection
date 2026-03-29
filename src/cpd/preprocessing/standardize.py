"""Data standardization utilities."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from cpd._typing import FloatArray


def zscore(X: ArrayLike, mean: ArrayLike | None = None, std: ArrayLike | None = None) -> FloatArray:
    """Z-score standardization: (X - mean) / std.

    Args:
        X: Data array, shape (n,) or (n, d).
        mean: Pre-computed mean. If None, computed from X.
        std: Pre-computed std. If None, computed from X.

    Returns:
        Standardized array of same shape.
    """
    X = np.asarray(X, dtype=np.float64)
    if mean is None:
        mean = np.mean(X, axis=0)
    if std is None:
        std = np.std(X, axis=0, ddof=1)
    std = np.where(std == 0, 1.0, std)
    return (X - mean) / std


def robust_scale(
    X: ArrayLike, center: ArrayLike | None = None, scale: ArrayLike | None = None
) -> FloatArray:
    """Robust scaling using median and MAD.

    Args:
        X: Data array, shape (n,) or (n, d).
        center: Pre-computed median. If None, computed from X.
        scale: Pre-computed MAD. If None, computed from X.

    Returns:
        Scaled array.
    """
    X = np.asarray(X, dtype=np.float64)
    if center is None:
        center = np.median(X, axis=0)
    if scale is None:
        scale = mad_scale(X)
    scale = np.where(scale == 0, 1.0, scale)
    return (X - center) / scale


def mad_scale(X: ArrayLike) -> FloatArray:
    """Median Absolute Deviation, scaled to be consistent with std for normal data.

    Args:
        X: Data array, shape (n,) or (n, d).

    Returns:
        MAD * 1.4826.
    """
    X = np.asarray(X, dtype=np.float64)
    med = np.median(X, axis=0)
    return 1.4826 * np.median(np.abs(X - med), axis=0)
