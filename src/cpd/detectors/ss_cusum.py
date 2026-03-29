"""Spatial Sign CUSUM detector for multivariate location shift.

Reference:
    Li, J., Zhang, X., & Jeske, D. R. (2013).
    Nonparametric multivariate CUSUM control charts for location and scale changes.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from cpd.base import DetectionResult, OnlineDetector
from cpd.preprocessing.stats import spatial_sign


class SSCUSUM(OnlineDetector):
    """Spatial Sign CUSUM detector for multivariate location shifts.

    Uses the spatial sign transformation to build an affine-invariant
    CUSUM chart that monitors for changes in the location of a
    multivariate data stream.

    Parameters
    ----------
    h : float
        Decision threshold. An alarm is triggered when the CUSUM
        statistic ``L_n = ||S_n||`` exceeds *h*.
    k : float, default 0.5
        Slack (allowance) parameter that controls sensitivity.

    Attributes
    ----------
    theta_ : np.ndarray
        Estimated location (sample mean) from reference data.
    A_ : np.ndarray
        Affine transformation matrix (Cholesky factor of the inverse
        covariance matrix) estimated from reference data.
    """

    def __init__(self, h: float, k: float = 0.5, store_history: bool = False) -> None:
        super().__init__(store_history=store_history)
        self.h = h
        self.k = k

        # Internal state
        self._S: np.ndarray | None = None
        self._n: int = 0
        self._fitted: bool = False

    # ------------------------------------------------------------------ #
    # OnlineDetector interface
    # ------------------------------------------------------------------ #

    def fit(self, X: ArrayLike) -> SSCUSUM:
        """Estimate in-control parameters from reference data.

        Computes the sample mean ``theta_`` and affine transformation
        ``A_`` (Cholesky factor of the inverse sample covariance) so
        that subsequent observations can be standardised before the
        spatial sign is taken.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Reference (in-control) data.

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        self.theta_: np.ndarray = np.mean(X, axis=0)

        cov = np.cov(X, rowvar=False, ddof=1)
        # Handle 1-d edge case where np.cov returns a scalar
        cov = np.atleast_2d(cov)

        # A = cholesky(cov^{-1}), so A @ (x - theta) whitens the data.
        cov_inv = np.linalg.inv(cov)
        self.A_: np.ndarray = np.linalg.cholesky(cov_inv)

        self._d = X.shape[1]
        self.reset()
        self._fitted = True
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
            Contains the detection decision and the CUSUM statistic.

        Raises
        ------
        RuntimeError
            If the detector has not been fitted.
        """
        if not self._fitted:
            raise RuntimeError("Detector has not been fitted. Call fit() first.")

        x = np.asarray(x, dtype=np.float64).ravel()
        self._n += 1

        # Affine-invariant transformation
        x_prime = self.A_ @ (x - self.theta_)

        # Spatial sign of transformed observation
        U = spatial_sign(x_prime)

        # CUSUM recursion
        C_n = np.linalg.norm(self._S + U)
        if C_n <= self.k:
            self._S = np.zeros(self._d)
        else:
            self._S = (self._S + U) * (1.0 - self.k / C_n)

        L_n = float(np.linalg.norm(self._S))
        is_cp = L_n > self.h

        result = DetectionResult(
            is_changepoint=is_cp,
            statistic=L_n,
            time=self._n,
            threshold=self.h,
        )
        self._record(result)
        return result

    def reset(self) -> None:
        """Reset detection state while keeping fitted parameters."""
        if hasattr(self, "_d"):
            self._S = np.zeros(self._d)
        self._n = 0
        self._clear_history()
