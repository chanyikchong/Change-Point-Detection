"""Synthetic data generators for change point detection experiments."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from cpd._typing import FloatArray


def make_mean_shift(
    n: int = 1000,
    changepoints: list[int] | None = None,
    shifts: list[float] | None = None,
    noise_std: float = 1.0,
    baseline_mean: float = 0.0,
    random_state: int | None = None,
) -> tuple[FloatArray, list[int]]:
    """Generate univariate time series with mean shifts.

    Args:
        n: Total length of the series.
        changepoints: Positions of change points. Default: [n//2].
        shifts: Mean shift magnitudes at each change point. Default: [2.0].
        noise_std: Standard deviation of noise.
        baseline_mean: Mean before first change.
        random_state: Random seed for reproducibility.

    Returns:
        (X, changepoints): Data array of shape (n,) and list of change point positions.
    """
    rng = np.random.default_rng(random_state)

    if changepoints is None:
        changepoints = [n // 2]
    if shifts is None:
        shifts = [2.0] * len(changepoints)

    if len(shifts) != len(changepoints):
        raise ValueError("shifts and changepoints must have same length")

    boundaries = [0] + sorted(changepoints) + [n]
    X = np.empty(n, dtype=np.float64)

    current_mean = baseline_mean
    for i in range(len(boundaries) - 1):
        start, end = boundaries[i], boundaries[i + 1]
        X[start:end] = rng.normal(current_mean, noise_std, size=end - start)
        if i < len(shifts):
            current_mean += shifts[i]

    return X, sorted(changepoints)


def make_variance_shift(
    n: int = 1000,
    changepoints: list[int] | None = None,
    scale_factors: list[float] | None = None,
    baseline_std: float = 1.0,
    random_state: int | None = None,
) -> tuple[FloatArray, list[int]]:
    """Generate univariate time series with variance shifts.

    Args:
        n: Total length.
        changepoints: Positions of change points. Default: [n//2].
        scale_factors: Multiplicative factors for std at each change. Default: [3.0].
        baseline_std: Standard deviation before first change.
        random_state: Random seed.

    Returns:
        (X, changepoints)
    """
    rng = np.random.default_rng(random_state)

    if changepoints is None:
        changepoints = [n // 2]
    if scale_factors is None:
        scale_factors = [3.0] * len(changepoints)

    boundaries = [0] + sorted(changepoints) + [n]
    X = np.empty(n, dtype=np.float64)

    current_std = baseline_std
    for i in range(len(boundaries) - 1):
        start, end = boundaries[i], boundaries[i + 1]
        X[start:end] = rng.normal(0, current_std, size=end - start)
        if i < len(scale_factors):
            current_std *= scale_factors[i]

    return X, sorted(changepoints)


def make_multivariate_shift(
    n: int = 1000,
    n_features: int = 3,
    changepoints: list[int] | None = None,
    shift_vectors: list[ArrayLike] | None = None,
    cov: ArrayLike | None = None,
    random_state: int | None = None,
) -> tuple[FloatArray, list[int]]:
    """Generate multivariate time series with mean shifts.

    Args:
        n: Total length.
        n_features: Number of dimensions.
        changepoints: Change point positions. Default: [n//2].
        shift_vectors: Mean shift vectors at each change. Default: shift of 2.0 in first dim.
        cov: Covariance matrix. Default: identity.
        random_state: Random seed.

    Returns:
        (X, changepoints): X has shape (n, n_features).
    """
    rng = np.random.default_rng(random_state)

    if changepoints is None:
        changepoints = [n // 2]
    if shift_vectors is None:
        default_shift = np.zeros(n_features)
        default_shift[0] = 2.0
        shift_vectors = [default_shift] * len(changepoints)
    if cov is None:
        cov = np.eye(n_features)

    shift_vectors = [np.asarray(s, dtype=np.float64) for s in shift_vectors]
    cov = np.asarray(cov, dtype=np.float64)
    boundaries = [0] + sorted(changepoints) + [n]
    X = np.empty((n, n_features), dtype=np.float64)

    current_mean = np.zeros(n_features)
    for i in range(len(boundaries) - 1):
        start, end = boundaries[i], boundaries[i + 1]
        X[start:end] = rng.multivariate_normal(current_mean, cov, size=end - start)
        if i < len(shift_vectors):
            current_mean = current_mean + shift_vectors[i]

    return X, sorted(changepoints)
