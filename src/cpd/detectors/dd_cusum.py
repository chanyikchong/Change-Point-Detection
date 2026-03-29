"""Data Depth CUSUM detector for multivariate scale change.

Reference:
    Li, J., Zhang, X., & Jeske, D. R. (2013).
    Nonparametric multivariate CUSUM control charts for location and scale changes.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from cpd.base import DetectionResult, OnlineDetector
from cpd.preprocessing.stats import spatial_depth


class DDCUSUM(OnlineDetector):
    """Data Depth CUSUM detector for multivariate scale shifts.

    Uses the spatial depth function to build a CUSUM chart that
    monitors for changes in the scale (dispersion) of a multivariate
    data stream.

    Parameters
    ----------
    h : float
        Decision threshold.  An alarm is triggered when the CUSUM
        statistic ``S_n`` exceeds *h*.
    k : float, default 0.1
        Slack (allowance) parameter that controls sensitivity.

    Attributes
    ----------
    theta_ : np.ndarray
        Estimated location (sample mean) from reference data.
    A_ : np.ndarray
        Affine transformation matrix (Cholesky factor of the inverse
        covariance matrix) estimated from reference data.
    ref_transformed_ : np.ndarray
        Transformed reference data used for depth computation.
    ref_depths_ : np.ndarray
        Spatial depths of the transformed reference points with
        respect to themselves.
    """

    def __init__(self, h: float, k: float = 0.1, store_history: bool = False) -> None:
        super().__init__(store_history=store_history)
        self.h = h
        self.k = k

        # Internal state
        self._S: float = 0.0
        self._n: int = 0
        self._fitted: bool = False

    # ------------------------------------------------------------------ #
    # OnlineDetector interface
    # ------------------------------------------------------------------ #

    def fit(self, X: ArrayLike) -> DDCUSUM:
        """Estimate in-control parameters and store reference depths.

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
        cov = np.atleast_2d(cov)
        cov_inv = np.linalg.inv(cov)
        self.A_: np.ndarray = np.linalg.cholesky(cov_inv)

        # Transform reference data
        self.ref_transformed_: np.ndarray = (X - self.theta_) @ self.A_.T

        # Pre-compute depths of every reference point
        m = len(self.ref_transformed_)
        self.ref_depths_: np.ndarray = np.array(
            [spatial_depth(self.ref_transformed_[i], self.ref_transformed_) for i in range(m)]
        )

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

        # Transform observation
        x_prime = self.A_ @ (x - self.theta_)

        # Spatial depth of the new observation w.r.t. transformed reference
        depth_x = spatial_depth(x_prime, self.ref_transformed_)

        # Empirical depth rank: fraction of reference points with depth <= depth(x)
        R = float(np.mean(self.ref_depths_ <= depth_x))

        # CUSUM recursion (one-sided, detecting scale increase / depth decrease)
        self._S = max(0.0, self._S + (0.5 - R) - self.k)

        is_cp = self._S > self.h

        result = DetectionResult(
            is_changepoint=is_cp,
            statistic=self._S,
            time=self._n,
            threshold=self.h,
        )
        self._record(result)
        return result

    def reset(self) -> None:
        """Reset detection state while keeping fitted parameters."""
        self._S = 0.0
        self._n = 0
        self._clear_history()
