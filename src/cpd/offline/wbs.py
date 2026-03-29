"""Wild Binary Segmentation for mean change point detection.

Reference:
    Korkas & Fryzlewicz (2017). Wild Binary Segmentation.
"""

from __future__ import annotations


import numpy as np
from numpy.typing import ArrayLike

from cpd.base import ChangePointResult, OfflineDetector


class WildBinarySegmentation(OfflineDetector):
    """Wild Binary Segmentation (WBS) for detecting mean changes.

    Draws random intervals and computes CUSUM statistics to recursively
    locate change points in a piecewise-constant signal.

    Parameters
    ----------
    n_intervals : int
        Number of random intervals to draw (M).  More intervals improve
        detection power at the cost of computation.
    threshold : float or None
        Decision threshold applied to |CUSUM| / sigma.  When *None* the
        BIC-like penalty ``C * sqrt(2 * log(T))`` is used with ``C = 1.3``.
    min_segment : int
        Minimum distance between consecutive change points and from the
        boundaries of each interval.  Must be >= 2.
    random_state : int or None
        Seed for the random interval generator (for reproducibility).
    """

    def __init__(
        self,
        n_intervals: int = 100,
        threshold: float | None = None,
        min_segment: int = 5,
        random_state: int | None = None,
    ) -> None:
        self.n_intervals = n_intervals
        self.threshold = threshold
        self.min_segment = max(min_segment, 2)
        self.random_state = random_state

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, X: ArrayLike) -> ChangePointResult:
        """Detect all change points in *X*.

        Parameters
        ----------
        X : array-like, shape (T,)
            Univariate time series.

        Returns
        -------
        ChangePointResult
            ``changepoints`` is a sorted list of detected change-point indices
            (each index is the first sample of the new segment).
        """
        X = np.asarray(X, dtype=np.float64).ravel()
        T = len(X)

        if T < 2 * self.min_segment:
            return ChangePointResult(changepoints=[], statistics=None)

        # Estimate noise level (MAD-based, robust to jumps)
        sigma = self._estimate_sigma(X)
        if sigma == 0.0:
            sigma = 1.0  # constant signal – threshold will dominate

        # Default threshold: BIC-like penalty
        thresh = self.threshold if self.threshold is not None else 1.3 * np.sqrt(2.0 * np.log(T))

        # Draw random intervals once
        rng = np.random.default_rng(self.random_state)
        intervals = self._draw_intervals(T, rng)

        # Prefix sums for O(1) range-sum queries
        prefix = np.zeros(T + 1, dtype=np.float64)
        prefix[1:] = np.cumsum(X)

        # Recursive segmentation
        changepoints: list[int] = []
        self._segment(prefix, 0, T, intervals, sigma, thresh, changepoints)

        changepoints.sort()
        return ChangePointResult(changepoints=changepoints, statistics=None)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _draw_intervals(
        self, T: int, rng: np.random.Generator
    ) -> list[tuple[int, int]]:
        """Return *n_intervals* random [s, e) pairs with e - s >= min_segment."""
        intervals: list[tuple[int, int]] = []
        attempts = 0
        max_attempts = self.n_intervals * 20
        while len(intervals) < self.n_intervals and attempts < max_attempts:
            s, e = sorted(rng.integers(0, T, size=2))
            if e - s >= self.min_segment:
                intervals.append((int(s), int(e)))
            attempts += 1
        # Always include the full span so that at least one interval exists.
        if not intervals or (0, T) not in intervals:
            intervals.append((0, T))
        return intervals

    @staticmethod
    def _estimate_sigma(X: np.ndarray) -> float:
        """Robust noise-level estimate via median absolute deviation of diffs."""
        diffs = np.diff(X)
        mad = np.median(np.abs(diffs - np.median(diffs)))
        # MAD of Gaussian diffs -> sigma_diff = sigma*sqrt(2)
        # MAD -> sigma conversion: sigma = MAD / 0.6745
        # Combine: sigma_X = (MAD / 0.6745) / sqrt(2)
        return float(mad / (0.6745 * np.sqrt(2.0)))

    def _cusum_max(
        self,
        prefix: np.ndarray,
        s: int,
        e: int,
    ) -> tuple[int, float]:
        """Return (argmax, max |CUSUM|) over candidate points in [s+1, e-1].

        Uses the normalised CUSUM statistic:
            C_b = sqrt((e-b)/(n*(b-s))) * S(s,b) - sqrt((b-s)/(n*(e-b))) * S(b,e)
        where S(a,b) = sum(X[a:b]) and n = e - s.
        """
        n = e - s
        if n < 2 * self.min_segment:
            return s, 0.0

        lo = s + self.min_segment
        hi = e - self.min_segment + 1  # exclusive upper bound for b
        if lo >= hi:
            return s, 0.0

        bs = np.arange(lo, hi)
        left_len = bs - s          # (b - s) for each b
        right_len = e - bs         # (e - b) for each b
        sum_left = prefix[bs] - prefix[s]     # S(s, b)
        sum_right = prefix[e] - prefix[bs]    # S(b, e)

        cusum = (
            np.sqrt(right_len / (n * left_len)) * sum_left
            - np.sqrt(left_len / (n * right_len)) * sum_right
        )
        abs_cusum = np.abs(cusum)
        idx = int(np.argmax(abs_cusum))
        return int(bs[idx]), float(abs_cusum[idx])

    def _segment(
        self,
        prefix: np.ndarray,
        s: int,
        e: int,
        intervals: list[tuple[int, int]],
        sigma: float,
        threshold: float,
        changepoints: list[int],
    ) -> None:
        """Recursively find change points within [s, e)."""
        if e - s < 2 * self.min_segment:
            return

        best_b: int = -1
        best_stat: float = 0.0

        for sm, em in intervals:
            # Clip interval to current segment
            sm_c = max(sm, s)
            em_c = min(em, e)
            if em_c - sm_c < 2 * self.min_segment:
                continue
            b, stat = self._cusum_max(prefix, sm_c, em_c)
            if stat > best_stat:
                best_stat = stat
                best_b = b

        if best_b < 0 or best_stat / sigma <= threshold:
            return

        changepoints.append(best_b)
        # Recurse on left and right sub-segments
        self._segment(prefix, s, best_b, intervals, sigma, threshold, changepoints)
        self._segment(prefix, best_b, e, intervals, sigma, threshold, changepoints)
