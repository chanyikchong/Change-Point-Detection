"""Lepage change point location estimator (location + scale).

Supports both univariate and multivariate data.  For multivariate input,
the LP statistic is computed independently per dimension and summed.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats as sp_stats

from cpd.base import ChangePointLocator, ChangePointResult
from cpd.preprocessing.stats import compute_ranks


class LepageLocator(ChangePointLocator):
    """Locate a change point using the Lepage statistic.

    The Lepage statistic combines the Mann-Whitney U (location) and Mood
    (scale) statistics: ``LP_k = U_k^2 + M_k^2``.

    The test computes LP_k at every candidate split k, takes the maximum,
    and rejects if it exceeds ``chi2.ppf(1 - alpha, df=2*n_dim)``.

    **Univariate**: LP per split ~ chi-squared(2).
    **Multivariate**: LP is summed across dimensions, LP per split ~ chi-squared(2d).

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
        self,
        alpha: float | None = None,
        min_segment: int = 10,
        arl: int | None = None,
    ) -> None:
        self.alpha = alpha
        self.min_segment = min_segment
        self.arl = arl

    def estimate(self, X: ArrayLike) -> ChangePointResult:
        X = np.asarray(X, dtype=np.float64)

        if X.ndim == 1:
            n_dim = 1
            stats = self._lepage_stats_1d(X)
        else:
            n_dim = X.shape[1]
            stats = self._lepage_stats_nd(X)

        if not np.any(~np.isnan(stats)):
            return ChangePointResult(
                changepoints=[], statistics=stats, rejected=False,
                metadata={"message": "Series too short for given min_segment"},
            )

        k_star = int(np.nanargmax(stats))
        max_stat = stats[k_star]

        effective_alpha = self._resolve_alpha(len(X))
        threshold = float(sp_stats.chi2.ppf(1 - effective_alpha, df=2 * n_dim))
        rejected = bool(max_stat > threshold)

        return ChangePointResult(
            changepoints=[k_star] if rejected else [],
            statistics=stats, rejected=rejected,
            metadata={
                "max_statistic": float(max_stat),
                "threshold": threshold,
                "n_dim": n_dim,
            },
        )

    def _lepage_stats_1d(self, x_1d: np.ndarray) -> np.ndarray:
        """Compute LP statistic at every split point for a 1D series."""
        n = len(x_1d)
        lo, hi = self.min_segment, n - self.min_segment

        stats = np.full(n, np.nan)
        if lo >= hi:
            return stats

        ranks = compute_ranks(x_1d)

        for k in range(lo, hi + 1):
            n1, n2 = k, n - k
            ranks_seg1 = ranks[:k]
            R1 = np.sum(ranks_seg1)

            # Mann-Whitney U (standardized)
            U1 = n1 * n2 + n1 * (n1 + 1) / 2 - R1
            U2 = n1 * n2 - U1
            mu_U = n1 * n2 / 2
            sigma_U = np.sqrt(n1 * n2 * (n + 1) / 12)
            U_std = (min(U1, U2) - mu_U) / sigma_U if sigma_U > 0 else 0.0

            # Mood (standardized)
            M_prime = np.sum((ranks_seg1 - (n + 1) / 2) ** 2)
            mu_M = n1 * (n**2 - 1) / 12
            sigma_M = np.sqrt(n1 * n2 * (n + 1) * (n**2 - 4) / 180)
            M_std = (M_prime - mu_M) / sigma_M if sigma_M > 0 else 0.0

            stats[k] = U_std**2 + M_std**2

        return stats

    def _lepage_stats_nd(self, X: np.ndarray) -> np.ndarray:
        """Compute combined LP statistic for multivariate data."""
        n, d = X.shape
        per_dim = np.zeros((d, n))
        for dim in range(d):
            per_dim[dim] = self._lepage_stats_1d(X[:, dim])

        combined = np.nansum(per_dim, axis=0)
        any_nan = np.any(np.isnan(per_dim), axis=0)
        combined[any_nan] = np.nan
        return combined
