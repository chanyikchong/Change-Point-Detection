"""Standard univariate non-parametric CUSUM change detector."""

from __future__ import annotations


import numpy as np
from numpy.typing import ArrayLike

from cpd.base import DetectionResult, OnlineDetector


class CUSUM(OnlineDetector):
    """Two-sided CUSUM detector for mean shifts in univariate data.

    Maintains upper and lower cumulative sums:

        S_t^+ = max(0, S_{t-1}^+ + (x_t - mu_0) - v)
        S_t^- = max(0, S_{t-1}^- - (x_t - mu_0) - v)

    An alarm is raised when g_t = max(S_t^+, S_t^-) > h.

    Parameters
    ----------
    h : float
        Detection threshold.
    v : float, optional
        Allowance parameter (expected shift magnitude), by default 0.5.
    """

    def __init__(self, h: float, v: float = 0.5, store_history: bool = False) -> None:
        super().__init__(store_history=store_history)
        self.h = h
        self.v = v

        # Fitted parameters
        self._mu0: float | None = None

        # Detection state
        self._s_pos: float = 0.0
        self._s_neg: float = 0.0
        self._t: int = 0

    def fit(self, X: ArrayLike) -> "CUSUM":
        """Estimate in-control mean from reference data.

        Parameters
        ----------
        X : array-like, shape (n_samples,)
            Reference (in-control) data.

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=np.float64).ravel()
        self._mu0 = float(np.mean(X))
        self.reset()
        return self

    def update(self, x: ArrayLike) -> DetectionResult:
        """Process one new observation.

        Parameters
        ----------
        x : float or array-like
            Single scalar observation.

        Returns
        -------
        DetectionResult
        """
        if self._mu0 is None:
            raise RuntimeError("Detector has not been fitted. Call fit() first.")

        x_val = float(np.asarray(x).ravel()[0])
        self._t += 1

        deviation = x_val - self._mu0
        self._s_pos = max(0.0, self._s_pos + deviation - self.v)
        self._s_neg = max(0.0, self._s_neg - deviation - self.v)

        g = max(self._s_pos, self._s_neg)
        is_cp = g > self.h

        result = DetectionResult(
            is_changepoint=is_cp,
            statistic=g,
            time=self._t,
            threshold=self.h,
            metadata={"s_pos": self._s_pos, "s_neg": self._s_neg},
        )
        self._record(result)
        return result

    def reset(self) -> None:
        """Reset detection state while keeping fitted parameters."""
        self._s_pos = 0.0
        self._s_neg = 0.0
        self._t = 0
        self._clear_history()
