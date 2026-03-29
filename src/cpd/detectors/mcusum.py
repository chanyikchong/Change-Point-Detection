"""Multivariate CUSUM (MCUSUM) detector using Crosier's (1988) algorithm."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from cpd.base import DetectionResult, OnlineDetector


class MCUSUM(OnlineDetector):
    """Crosier (1988) Multivariate CUSUM detector.

    The algorithm monitors a multivariate stream for a shift in the mean vector.
    At each time step *t* the recursion is:

        C_t = [(S_{t-1} + x_t - mu_0)' Sigma_0^{-1} (S_{t-1} + x_t - mu_0)]^{1/2}
        S_t = 0                                          if C_t <= k
              (S_{t-1} + x_t - mu_0)(1 - k / C_t)       otherwise
        g_t = (S_t' Sigma_0^{-1} S_t)^{1/2}

    An alarm is raised when g_t > h.

    Parameters
    ----------
    h : float
        Detection threshold.
    k : float, optional
        Slack (reference value) parameter. Default is 0.5.
    """

    def __init__(self, h: float, k: float = 0.5, store_history: bool = False) -> None:
        super().__init__(store_history=store_history)
        self.h = h
        self.k = k

        # Fitted parameters
        self._mu0: np.ndarray | None = None
        self._Sigma0_inv: np.ndarray | None = None
        self._d: int | None = None

        # Runtime state
        self._S: np.ndarray | None = None
        self._t: int = 0

    # ------------------------------------------------------------------
    # OnlineDetector interface
    # ------------------------------------------------------------------

    def fit(self, X: ArrayLike) -> "MCUSUM":
        """Estimate in-control mean and covariance from reference data.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Reference (in-control) data.

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2:
            raise ValueError("X must be 2-dimensional (n_samples, n_features).")

        self._d = X.shape[1]
        self._mu0 = X.mean(axis=0)
        Sigma0 = np.cov(X, rowvar=False, ddof=1)
        # Ensure Sigma0 is 2-d even for d == 1
        Sigma0 = np.atleast_2d(Sigma0)
        self._Sigma0_inv = np.linalg.inv(Sigma0)
        self.reset()
        return self

    def update(self, x: ArrayLike) -> DetectionResult:
        """Process one new observation.

        Parameters
        ----------
        x : array-like, shape (n_features,)
            A single multivariate observation.

        Returns
        -------
        DetectionResult
        """
        if self._mu0 is None:
            raise RuntimeError("Detector has not been fitted. Call fit() first.")

        x = np.asarray(x, dtype=float).ravel()
        if x.shape[0] != self._d:
            raise ValueError(
                f"Expected observation of dimension {self._d}, got {x.shape[0]}."
            )

        self._t += 1

        # Crosier recursion
        z = self._S + x - self._mu0  # S_{t-1} + x_t - mu_0
        C_t: float = float(np.sqrt(z @ self._Sigma0_inv @ z))

        if C_t <= self.k:
            self._S = np.zeros(self._d)
        else:
            self._S = z * (1.0 - self.k / C_t)

        g_t: float = float(np.sqrt(self._S @ self._Sigma0_inv @ self._S))
        is_changepoint = g_t > self.h

        result = DetectionResult(
            is_changepoint=is_changepoint,
            statistic=g_t,
            time=self._t,
            threshold=self.h,
        )
        self._record(result)
        return result

    def reset(self) -> None:
        """Reset detection state while keeping fitted parameters."""
        if self._d is not None:
            self._S = np.zeros(self._d)
        self._t = 0
        self._clear_history()
