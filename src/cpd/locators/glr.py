"""Generalized Likelihood Ratio change point location estimator (Hawkins 2003).

Supports both univariate (two-sample t-test) and multivariate
(Hotelling T² test) data.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats as sp_stats

from cpd.base import ChangePointLocator, ChangePointResult


class GLRLocator(ChangePointLocator):
    """Locate a change point using the Generalized Likelihood Ratio test.

    **Univariate**: two-sample t-statistic with Bonferroni correction.
    **Multivariate**: Hotelling's T² with F-distribution p-value.

    The threshold can be set via ``alpha`` or ``arl``
    (``alpha = 1 / arl``).  If both are provided, ``arl`` takes precedence.

    Parameters
    ----------
    alpha : float
        Significance level (default 0.05).  Ignored when ``arl`` is set.
    min_segment : int
        Minimum segment size (default 10).
    arl : int or None
        Target average run length (default None).
    """

    def __init__(
        self, alpha: float = 0.05, min_segment: int = 10, arl: int | None = None,
    ) -> None:
        self.alpha = alpha
        self.min_segment = min_segment
        self.arl = arl

    def estimate(self, X: ArrayLike) -> ChangePointResult:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            return self._estimate_univariate(X)
        return self._estimate_multivariate(X)

    def _estimate_univariate(self, X: np.ndarray) -> ChangePointResult:
        n = len(X)
        lo, hi = self.min_segment, n - self.min_segment

        if lo >= hi:
            return ChangePointResult(
                changepoints=[], statistics=np.array([]), rejected=False,
                metadata={"message": "Series too short for given min_segment"},
            )

        cum_sum = np.cumsum(X)
        cum_sq = np.cumsum(X**2)
        stats = np.full(n, np.nan)

        for k in range(lo, hi + 1):
            n1, n2 = k, n - k
            sum1 = cum_sum[k - 1]
            sum2 = cum_sum[n - 1] - sum1
            mean1, mean2 = sum1 / n1, sum2 / n2

            ss1 = cum_sq[k - 1] - n1 * mean1**2
            ss2 = (cum_sq[n - 1] - cum_sq[k - 1]) - n2 * mean2**2

            dof = n - 2
            if dof <= 0:
                stats[k] = 0.0
                continue
            s_pooled_sq = (ss1 + ss2) / dof
            if s_pooled_sq <= 0:
                stats[k] = 0.0
                continue

            T = np.sqrt(n1 * n2 / n) * (mean1 - mean2) / np.sqrt(s_pooled_sq)
            stats[k] = abs(T)

        if not np.any(~np.isnan(stats)):
            return ChangePointResult(changepoints=[], statistics=stats, rejected=False)

        k_star = int(np.nanargmax(stats))
        max_stat = stats[k_star]

        effective_alpha = self._resolve_alpha(n)
        n_candidates = hi - lo + 1
        p_value = min(float(2 * n_candidates * sp_stats.t.sf(max_stat, df=n - 2)), 1.0)
        rejected = bool(p_value < effective_alpha)

        return ChangePointResult(
            changepoints=[k_star] if rejected else [],
            statistics=stats, rejected=rejected,
            metadata={"max_statistic": float(max_stat), "p_value": p_value,
                       "n_candidates": n_candidates},
        )

    def _estimate_multivariate(self, X: np.ndarray) -> ChangePointResult:
        n, d = X.shape
        lo = max(self.min_segment, d + 2)
        hi = n - lo

        if lo >= hi:
            return ChangePointResult(
                changepoints=[], statistics=np.array([]), rejected=False,
                metadata={"message": "Series too short for given min_segment and dimensionality"},
            )

        cum_sum = np.cumsum(X, axis=0)
        stats = np.full(n, np.nan)

        for k in range(lo, hi + 1):
            n1, n2 = k, n - k
            sum1 = cum_sum[k - 1]
            sum2 = cum_sum[n - 1] - sum1
            mean1, mean2 = sum1 / n1, sum2 / n2

            X1_centered = X[:k] - mean1
            X2_centered = X[k:] - mean2
            S_pooled = (X1_centered.T @ X1_centered + X2_centered.T @ X2_centered) / (n - 2)

            try:
                S_inv = np.linalg.inv(S_pooled)
            except np.linalg.LinAlgError:
                stats[k] = 0.0
                continue

            diff = mean1 - mean2
            stats[k] = (n1 * n2 / n) * diff @ S_inv @ diff

        if not np.any(~np.isnan(stats)):
            return ChangePointResult(changepoints=[], statistics=stats, rejected=False)

        k_star = int(np.nanargmax(stats))
        max_stat = stats[k_star]

        dof1, dof2 = d, n - d - 1
        if dof2 <= 0:
            p_value = 1.0
        else:
            F_stat = max_stat * dof2 / (d * (n - 2))
            n_candidates = hi - lo + 1
            p_value = min(float(n_candidates * sp_stats.f.sf(F_stat, dof1, dof2)), 1.0)

        effective_alpha = self._resolve_alpha(n)
        rejected = bool(p_value < effective_alpha)

        return ChangePointResult(
            changepoints=[k_star] if rejected else [],
            statistics=stats, rejected=rejected,
            metadata={"max_statistic": float(max_stat), "p_value": p_value,
                       "n_candidates": hi - lo + 1, "method": "hotelling_t2"},
        )
