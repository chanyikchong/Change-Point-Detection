"""Shared statistical utilities used across multiple algorithms."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats as sp_stats

from cpd._typing import FloatArray


def compute_ranks(X: ArrayLike) -> FloatArray:
    """Compute ranks of observations (1-based, averaged ties).

    Args:
        X: 1D array of observations.

    Returns:
        Array of ranks, same shape as X.
    """
    X = np.asarray(X, dtype=np.float64)
    return sp_stats.rankdata(X, method="average")


def mann_whitney_u(X1: ArrayLike, X2: ArrayLike) -> tuple[float, float, float]:
    """Compute standardized Mann-Whitney U statistic for two samples.

    Tests for location shift between X1 and X2.

    Args:
        X1: First sample (pre-change).
        X2: Second sample (post-change).

    Returns:
        (U_standardized, U_raw, p_value)
    """
    X1 = np.asarray(X1, dtype=np.float64)
    X2 = np.asarray(X2, dtype=np.float64)
    n, m = len(X1), len(X2)

    combined = np.concatenate([X1, X2])
    ranks = compute_ranks(combined)
    R1 = np.sum(ranks[:n])

    U1 = n * m + n * (n + 1) / 2 - R1
    U2 = n * m - U1

    mu_U = n * m / 2
    sigma_U = np.sqrt(n * m * (n + m + 1) / 12)

    if sigma_U == 0:
        return 0.0, min(U1, U2), 1.0

    U_std = abs(min(U1, U2) - mu_U) / sigma_U
    p_value = 2 * (1 - sp_stats.norm.cdf(U_std))
    return float(U_std), float(min(U1, U2)), float(p_value)


def mood_statistic(X1: ArrayLike, X2: ArrayLike) -> tuple[float, float]:
    """Compute standardized Mood statistic for scale shift detection.

    Args:
        X1: First sample (pre-change).
        X2: Second sample (post-change).

    Returns:
        (M_standardized, M_raw)
    """
    X1 = np.asarray(X1, dtype=np.float64)
    X2 = np.asarray(X2, dtype=np.float64)
    n, m = len(X1), len(X2)
    N = n + m

    combined = np.concatenate([X1, X2])
    ranks = compute_ranks(combined)
    ranks_X1 = ranks[:n]

    M_prime = np.sum((ranks_X1 - (N + 1) / 2) ** 2)

    mu_M = n * (N**2 - 1) / 12
    sigma_M = np.sqrt(n * m * (N + 1) * (N**2 - 4) / 180)

    if sigma_M == 0:
        return 0.0, float(M_prime)

    M_std = abs(M_prime - mu_M) / sigma_M
    return float(M_std), float(M_prime)


def hodges_lehmann(X: ArrayLike) -> float:
    """Hodges-Lehmann estimator: median of all pairwise Walsh averages.

    Args:
        X: 1D array of observations.

    Returns:
        Hodges-Lehmann estimate of location.
    """
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    # Walsh averages: (X[i] + X[j]) / 2 for i <= j
    idx_i, idx_j = np.triu_indices(n)
    walsh = (X[idx_i] + X[idx_j]) / 2
    return float(np.median(walsh))


def trimean(X: ArrayLike) -> float:
    """Trimean estimator: (Q1 + 2*Q2 + Q3) / 4.

    Args:
        X: 1D array of observations.

    Returns:
        Trimean estimate of location.
    """
    X = np.asarray(X, dtype=np.float64)
    q1, q2, q3 = np.percentile(X, [25, 50, 75])
    return float((q1 + 2 * q2 + q3) / 4)


def spatial_sign(x: ArrayLike) -> FloatArray:
    """Spatial sign: x / ||x|| for multivariate observations.

    Args:
        x: Observation vector, shape (d,).

    Returns:
        Unit direction vector, or zero vector if x is zero.
    """
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x)
    if norm == 0:
        return np.zeros_like(x)
    return x / norm


def spatial_depth(x: ArrayLike, reference: ArrayLike) -> float:
    """Compute spatial depth of x with respect to reference sample.

    SPD(x) = 1 - ||mean of spatial signs from x to reference||.

    Args:
        x: Point to evaluate, shape (d,).
        reference: Reference sample, shape (m, d).

    Returns:
        Spatial depth value in [0, 1].
    """
    x = np.asarray(x, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)

    diffs = x - reference  # (m, d)
    norms = np.linalg.norm(diffs, axis=1, keepdims=True)
    # Avoid division by zero for exact matches
    norms = np.where(norms == 0, 1.0, norms)
    signs = diffs / norms
    mean_sign = np.mean(signs, axis=0)
    return float(1.0 - np.linalg.norm(mean_sign))
