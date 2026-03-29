"""Multivariate Nonparametric Change Point Detection and Localization (MNP).

Detects and localizes multiple change points in multivariate data using
kernel density estimation and a CUSUM-type scan statistic over random
intervals, with recursive binary segmentation.

The method is distribution-free and achieves optimal localization rates.
It detects changes in any aspect of the distribution (mean, variance,
shape) without parametric assumptions.

Reference:
    Padilla et al. (2021), "Optimal Nonparametric Multivariate Change Point
    Detection and Localization"

Algorithm:
    1. Generate R random intervals [s_r, e_r] over the time series.
    2. For each interval, compute the kernel-based CUSUM statistic at every
       candidate split t: the maximum difference between full-interval and
       partial-interval kernel density estimates, normalized by segment lengths.
    3. Select the interval and split with the largest CUSUM statistic.
    4. If it exceeds threshold tau, add as a change point and recurse on both sides.
    5. Optionally validate candidates via Kolmogorov-Smirnov p-values.
"""

from __future__ import annotations


import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp

from cpd.base import ChangePointResult, OfflineDetector


class MNPDetector(OfflineDetector):
    """Multivariate Nonparametric change point detector.

    Uses kernel density CUSUM statistics over random intervals with
    recursive segmentation to detect multiple change points in
    multivariate data. Detects any distributional change (mean,
    variance, shape) without parametric assumptions.

    Parameters
    ----------
    n_intervals : int
        Number of random intervals R to draw. Default 50.
    bandwidth : float or None
        Kernel bandwidth h. If None, estimated from data using
        Silverman's rule scaled for change detection. Default None.
    threshold : float or None
        Detection threshold tau. If None, uses a data-driven rule
        based on KS test p-values. Default None.
    min_segment : int
        Minimum segment length. Default 15.
    alpha : float
        Significance level for KS-based validation. Default 0.005.
    max_changepoints : int
        Maximum number of change points to detect. Default 20.
    random_state : int or None
        Random seed. Default None.
    """

    def __init__(
        self,
        n_intervals: int = 50,
        bandwidth: float | None = None,
        threshold: float | None = None,
        min_segment: int = 15,
        alpha: float = 0.005,
        max_changepoints: int = 20,
        random_state: int | None = None,
    ) -> None:
        self.n_intervals = n_intervals
        self.bandwidth = bandwidth
        self.threshold = threshold
        self.min_segment = min_segment
        self.alpha = alpha
        self.max_changepoints = max_changepoints
        self.random_state = random_state

    def detect(self, X: ArrayLike) -> ChangePointResult:
        """Detect all change points in the data.

        Parameters
        ----------
        X : array-like, shape (T,) or (T, p)
            Full time series.

        Returns
        -------
        ChangePointResult
            Detected change point locations (sorted).
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        T, p = X.shape
        rng = np.random.default_rng(self.random_state)

        # Bandwidth selection
        if self.bandwidth is not None:
            h = self.bandwidth
        else:
            h = self._select_bandwidth(X)

        # Generate random intervals
        intervals = self._generate_intervals(T, rng)

        # Precompute pairwise kernel matrix for efficiency
        K_matrix = self._kernel_matrix(X, h)

        # Recursive segmentation
        candidates: list[tuple[int, float]] = []
        self._recursive_detect(X, K_matrix, intervals, 0, T, h, candidates, rng)

        if not candidates:
            return ChangePointResult(changepoints=[], rejected=False)

        # Sort by statistic (descending)
        candidates.sort(key=lambda x: -x[1])

        if self.threshold is not None:
            # Use fixed threshold
            cps = [cp for cp, stat in candidates if stat > self.threshold]
        else:
            # Use KS-based validation
            cps = self._validate_ks(X, candidates)

        cps = sorted(set(cps))

        # Compute statistics at detected CPs
        stats = np.array([s for _, s in candidates[:len(cps)]]) if cps else np.array([])

        return ChangePointResult(
            changepoints=cps,
            statistics=stats,
            rejected=len(cps) > 0,
            metadata={
                "n_candidates": len(candidates),
                "bandwidth": h,
            },
        )

    def _select_bandwidth(self, X: np.ndarray) -> float:
        """Select bandwidth using Silverman's rule adapted for CPD."""
        T, p = X.shape
        sigma = np.std(X, axis=0).mean()
        if sigma <= 0:
            sigma = 1.0
        # Silverman's rule: h = sigma * (4/(p+2))^{1/(p+4)} * T^{-1/(p+4)}
        h = sigma * (4.0 / (p + 2)) ** (1.0 / (p + 4)) * T ** (-1.0 / (p + 4))
        return max(h, 1e-6)

    def _generate_intervals(self, T: int, rng: np.random.Generator) -> list[tuple[int, int]]:
        """Generate R random intervals [s, e] with minimum length."""
        intervals = [(0, T)]  # always include full range
        min_len = max(2 * self.min_segment, 3)
        if T <= min_len:
            return intervals
        for _ in range(self.n_intervals - 1):
            s = rng.integers(0, max(1, T - min_len))
            e_lo = s + min_len
            if e_lo > T:
                continue
            e = rng.integers(e_lo, T + 1)
            intervals.append((s, e))
        return intervals

    def _kernel_matrix(self, X: np.ndarray, h: float) -> np.ndarray:
        """Compute Gaussian kernel matrix K[i,j] = exp(-||X_i - X_j||^2 / (2h^2))."""
        sq_dists = cdist(X, X, metric="sqeuclidean")
        return np.exp(-sq_dists / (2 * h * h))

    def _cusum_statistic(
        self, K_matrix: np.ndarray, s: int, e: int, t: int
    ) -> float:
        """Compute kernel CUSUM statistic at split t in interval [s, e).

        Uses the Maximum Mean Discrepancy (MMD) between segments [s,t) and [t,e)
        as a kernel-based proxy for the density difference, with the variance
        normalization factor sqrt((t-s)(e-t)/(e-s)).

        This is equivalent to the paper's CUSUM in the kernel embedding space.
        """
        n1 = t - s
        n2 = e - t

        if n1 < 2 or n2 < 2:
            return 0.0

        # MMD^2 estimate between [s,t) and [t,e)
        K_11 = K_matrix[s:t, s:t]
        K_22 = K_matrix[t:e, t:e]
        K_12 = K_matrix[s:t, t:e]

        mmd2 = (
            (K_11.sum() - np.trace(K_11)) / (n1 * (n1 - 1))
            + (K_22.sum() - np.trace(K_22)) / (n2 * (n2 - 1))
            - 2.0 * K_12.sum() / (n1 * n2)
        )

        # CUSUM normalization: sqrt(n1 * n2 / (n1 + n2))
        norm_factor = np.sqrt(n1 * n2 / (n1 + n2))

        return norm_factor * max(mmd2, 0.0)

    def _scan_interval(
        self, K_matrix: np.ndarray, s: int, e: int
    ) -> tuple[int, float]:
        """Scan interval [s, e) for the best split point.

        Returns (best_t, best_statistic).
        """
        best_t = s + self.min_segment
        best_stat = -1.0

        lo = s + self.min_segment
        hi = e - self.min_segment

        if lo >= hi:
            return best_t, -1.0

        for t in range(lo, hi + 1):
            stat = self._cusum_statistic(K_matrix, s, e, t)
            if stat > best_stat:
                best_stat = stat
                best_t = t

        return best_t, best_stat

    def _recursive_detect(
        self,
        X: np.ndarray,
        K_matrix: np.ndarray,
        intervals: list[tuple[int, int]],
        global_s: int,
        global_e: int,
        h: float,
        candidates: list[tuple[int, float]],
        rng: np.random.Generator,
    ) -> None:
        """Recursively detect change points (Algorithm 1)."""
        if len(candidates) >= self.max_changepoints:
            return
        if global_e - global_s < 2 * self.min_segment:
            return

        # Scan all intervals that overlap with [global_s, global_e)
        best_t = -1
        best_stat = -1.0

        for s_r, e_r in intervals:
            # Clip interval to current segment
            s = max(s_r, global_s)
            e = min(e_r, global_e)

            if e - s < 2 * self.min_segment:
                continue

            t, stat = self._scan_interval(K_matrix, s, e)
            if stat > best_stat:
                best_stat = stat
                best_t = t

        if best_t < 0 or best_stat <= 0:
            return

        # Check threshold (if using fixed threshold)
        if self.threshold is not None and best_stat <= self.threshold:
            return

        candidates.append((best_t, best_stat))

        # Recurse on both sides
        self._recursive_detect(X, K_matrix, intervals, global_s, best_t, h, candidates, rng)
        self._recursive_detect(X, K_matrix, intervals, best_t, global_e, h, candidates, rng)

    def _validate_ks(
        self, X: np.ndarray, candidates: list[tuple[int, float]]
    ) -> list[int]:
        """Validate candidates using Kolmogorov-Smirnov test p-values.

        Uses a step-down procedure: sort candidates by statistic, then
        sequentially validate using KS tests on the segments they create.
        """
        if not candidates:
            return []

        T = len(X)
        # Sort by statistic descending
        sorted_cps = [cp for cp, _ in sorted(candidates, key=lambda x: -x[1])]

        validated = []
        for cp in sorted_cps[:self.max_changepoints]:
            # Find adjacent boundaries
            boundaries = sorted([0] + validated + [T])
            # Find which segment this CP falls in
            seg_start = max(b for b in boundaries if b <= cp)
            seg_end = min(b for b in boundaries if b > cp)

            if cp - seg_start < self.min_segment or seg_end - cp < self.min_segment:
                continue

            # KS test on each dimension, combine p-values
            seg1 = X[seg_start:cp]
            seg2 = X[cp:seg_end]

            p_min = 1.0
            for d in range(X.shape[1]):
                _, p = ks_2samp(seg1[:, d], seg2[:, d])
                p_min = min(p_min, p)

            # Bonferroni correction for dimensions
            p_corrected = min(p_min * X.shape[1], 1.0)

            if p_corrected < self.alpha:
                validated.append(cp)

        return validated
