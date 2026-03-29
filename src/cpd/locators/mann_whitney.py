"""Mann-Whitney U change point location estimator."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats as sp_stats

from cpd.base import ChangePointLocator, ChangePointResult
from cpd.preprocessing.stats import compute_ranks


class MannWhitneyLocator(ChangePointLocator):
    """Locate a change point using the Mann-Whitney U statistic.

    For each candidate split point *k*, the data is divided into two segments
    and the standardized Mann-Whitney U statistic is computed.  The candidate
    with the largest statistic is selected as the change point estimate, and
    the null hypothesis of no change is rejected when that maximum exceeds
    a critical value.

    The threshold can be set via ``alpha`` (significance level) or ``arl``
    (average run length, converted to ``alpha = 1 / arl``).  If both are
    provided, ``arl`` takes precedence.

    Parameters
    ----------
    alpha : float
        Significance level (default 0.05).  Ignored when ``arl`` is set.
    min_segment : int
        Minimum number of observations in each segment (default 10).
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
        n = len(X)
        lo, hi = self.min_segment, n - self.min_segment

        if lo >= hi:
            return ChangePointResult(
                changepoints=[], statistics=np.array([]), rejected=False,
                metadata={"message": "Series too short for given min_segment"},
            )

        ranks = compute_ranks(X)
        stats = np.full(n, np.nan)

        for k in range(lo, hi + 1):
            n1, n2 = k, n - k
            R1 = np.sum(ranks[:k])
            U1 = n1 * n2 + n1 * (n1 + 1) / 2 - R1
            U2 = n1 * n2 - U1
            mu_U = n1 * n2 / 2
            sigma_U = np.sqrt(n1 * n2 * (n + 1) / 12)
            stats[k] = abs(min(U1, U2) - mu_U) / sigma_U if sigma_U > 0 else 0.0

        if not np.any(~np.isnan(stats)):
            return ChangePointResult(changepoints=[], statistics=stats, rejected=False)

        k_star = int(np.nanargmax(stats))
        max_stat = stats[k_star]

        effective_alpha = self._resolve_alpha(n)
        threshold = sp_stats.norm.ppf(1 - effective_alpha / 2)
        rejected = bool(max_stat > threshold)

        return ChangePointResult(
            changepoints=[k_star] if rejected else [],
            statistics=stats, rejected=rejected,
            metadata={"max_statistic": float(max_stat), "threshold": threshold},
        )
