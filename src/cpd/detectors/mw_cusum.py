"""Mann-Whitney CUSUM detector for nonparametric online change detection.

Based on Wang et al. (2017), this detector applies a CUSUM scheme to the
standardized Mann-Whitney U statistic computed between a fixed reference
sample and the growing monitoring buffer.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from cpd.base import DetectionResult, OnlineDetector
from cpd.preprocessing.stats import compute_ranks


class MWCUSUM(OnlineDetector):
    """Two-sided CUSUM detector based on the Mann-Whitney U statistic.

    At each update the Mann-Whitney U statistic is computed between the
    fixed reference (in-control) sample of size *m* and all monitored
    observations collected so far (size *n*).  The raw U is standardised
    under the null (no shift) and fed into a two-sided CUSUM:

        S_j^+ = max(0, S_{j-1}^+ + SMW_j - k)
        S_j^- = max(0, S_{j-1}^- - SMW_j - k)

    A change is signalled when ``max(S^+, S^-) > h``.

    Because only the single split between reference and monitored data is
    evaluated, each ``update`` call is O(m + n) via rank computation.

    Parameters
    ----------
    h : float
        Detection threshold for the CUSUM statistic.
    k : float, optional
        Reference (allowance) value for the CUSUM, by default 0.5.
    """

    def __init__(self, h: float, k: float = 0.5, store_history: bool = False) -> None:
        super().__init__(store_history=store_history)
        self.h = h
        self.k = k

        # Fitted reference data
        self._reference: np.ndarray | None = None
        self._m: int = 0

        # Detection state
        self._buffer: list[float] = []
        self._s_pos: float = 0.0
        self._s_neg: float = 0.0
        self._t: int = 0

    # ------------------------------------------------------------------
    # OnlineDetector interface
    # ------------------------------------------------------------------

    def fit(self, X: ArrayLike) -> "MWCUSUM":
        """Store reference (in-control) observations.

        Parameters
        ----------
        X : array-like, shape (m,)
            Reference sample drawn from the in-control distribution.

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=np.float64).ravel()
        if len(X) < 2:
            raise ValueError("Reference sample must have at least 2 observations.")
        self._reference = X
        self._m = len(X)
        self.reset()
        return self

    def update(self, x: ArrayLike) -> DetectionResult:
        """Process one new observation.

        The observation is appended to the monitoring buffer.  The
        Mann-Whitney U statistic is computed between the reference sample
        and the full buffer, standardised, and fed into the CUSUM.

        Parameters
        ----------
        x : float or array-like
            Single scalar observation.

        Returns
        -------
        DetectionResult
        """
        if self._reference is None:
            raise RuntimeError("Detector has not been fitted. Call fit() first.")

        x_val = float(np.asarray(x).ravel()[0])
        self._buffer.append(x_val)
        self._t += 1

        n = len(self._buffer)
        m = self._m

        # Combine reference + monitored and rank in one pass -- O(m + n).
        combined = np.concatenate([self._reference, np.array(self._buffer)])
        ranks = compute_ranks(combined)

        # Sum of ranks for the monitored (second) sample.
        R2 = np.sum(ranks[m:])

        # U statistic: number of (ref, mon) pairs where mon > ref.
        U = R2 - n * (n + 1) / 2

        # Null expectation and standard deviation.
        mu_U = m * n / 2.0
        sigma_U = np.sqrt(m * n * (m + n + 1) / 12.0)

        if sigma_U == 0:
            smw = 0.0
        else:
            # Signed standardised statistic (positive when monitored tends
            # to be larger than reference).
            smw = (U - mu_U) / sigma_U

        # Two-sided CUSUM update.
        self._s_pos = max(0.0, self._s_pos + smw - self.k)
        self._s_neg = max(0.0, self._s_neg - smw - self.k)

        g = max(self._s_pos, self._s_neg)
        is_cp = g > self.h

        result = DetectionResult(
            is_changepoint=is_cp,
            statistic=g,
            time=self._t,
            threshold=self.h,
            metadata={
                "s_pos": self._s_pos,
                "s_neg": self._s_neg,
                "smw": smw,
                "U": float(U),
            },
        )
        self._record(result)
        return result

    def reset(self) -> None:
        """Reset detection state while keeping the fitted reference data."""
        self._buffer = []
        self._s_pos = 0.0
        self._s_neg = 0.0
        self._t = 0
        self._clear_history()
