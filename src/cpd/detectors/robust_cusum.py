"""Robust CUSUM detector using robust location estimators."""

from __future__ import annotations


import numpy as np
from numpy.typing import ArrayLike

from cpd.base import DetectionResult, OnlineDetector
from cpd.preprocessing.stats import hodges_lehmann, trimean


_ESTIMATORS = {"mean", "median", "hodges_lehmann", "trimean"}


class RobustCUSUM(OnlineDetector):
    """Two-sided CUSUM detector with a robust location estimator.

    The CUSUM recursion is the same as the standard CUSUM:

        S_t^+ = max(0, S_{t-1}^+ + (x_t - mu_0) / sigma_0 - v)
        S_t^- = max(0, S_{t-1}^- - (x_t - mu_0) / sigma_0 - v)
        g_t   = max(S_t^+, S_t^-) > h  triggers alarm

    but ``mu_0`` is computed with a robust location estimator and
    ``sigma_0`` is estimated via the MAD (median absolute deviation)
    scaled to be consistent with the standard deviation under normality.

    Parameters
    ----------
    h : float
        Detection threshold.
    v : float, optional
        Allowance parameter, by default 0.5.
    estimator : str, optional
        Location estimator to use for ``mu_0``.
        One of ``"mean"``, ``"median"``, ``"hodges_lehmann"``, ``"trimean"``.
        Default is ``"hodges_lehmann"``.
    """

    def __init__(
        self,
        h: float,
        v: float = 0.5,
        estimator: str = "hodges_lehmann",
        store_history: bool = False,
    ) -> None:
        super().__init__(store_history=store_history)
        if estimator not in _ESTIMATORS:
            raise ValueError(
                f"Unknown estimator '{estimator}'. Choose from {sorted(_ESTIMATORS)}."
            )
        self.h = h
        self.v = v
        self.estimator = estimator

        # Fitted parameters
        self._mu0: float | None = None
        self._sigma0: float | None = None

        # Detection state
        self._s_pos: float = 0.0
        self._s_neg: float = 0.0
        self._t: int = 0

    # -- internal helpers ---------------------------------------------------

    @staticmethod
    def _location(X: np.ndarray, estimator: str) -> float:
        if estimator == "mean":
            return float(np.mean(X))
        if estimator == "median":
            return float(np.median(X))
        if estimator == "hodges_lehmann":
            return hodges_lehmann(X)
        if estimator == "trimean":
            return trimean(X)
        raise ValueError(f"Unknown estimator: {estimator}")  # pragma: no cover

    @staticmethod
    def _robust_scale(X: np.ndarray) -> float:
        """MAD-based scale estimate consistent with std under normality."""
        mad = float(np.median(np.abs(X - np.median(X))))
        # 1.4826 is the consistency constant for normal distribution
        return mad * 1.4826

    # -- OnlineDetector interface -------------------------------------------

    def fit(self, X: ArrayLike) -> "RobustCUSUM":
        """Estimate in-control location and scale from reference data.

        Parameters
        ----------
        X : array-like, shape (n_samples,)
            Reference (in-control) data.

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=np.float64).ravel()
        self._mu0 = self._location(X, self.estimator)
        self._sigma0 = self._robust_scale(X)
        if self._sigma0 == 0.0:
            self._sigma0 = 1.0  # degenerate guard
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
        if self._mu0 is None or self._sigma0 is None:
            raise RuntimeError("Detector has not been fitted. Call fit() first.")

        x_val = float(np.asarray(x).ravel()[0])
        self._t += 1

        z = (x_val - self._mu0) / self._sigma0
        self._s_pos = max(0.0, self._s_pos + z - self.v)
        self._s_neg = max(0.0, self._s_neg - z - self.v)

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
