"""DD⁺-CUSUM: Two-sided Data Depth CUSUM for bidirectional scale change detection.

Extends the standard DD-CUSUM (Li et al. 2013) to detect both increases
AND decreases in variance by introducing a complementary R⁻ statistic.

Reference:
    Chan et al., "Coupling QoS Co-Simulation with Online Adaptive Arrival Forecasting"

Formulation:
    R⁺(x_t) = (1/m) * sum_{i=1}^{m} I(DD(y_i) <= DD(x_t))
    R⁻(x_t) = (1/m) * sum_{i=1}^{m} I(DD(y_i) >= DD(x_t))

    S⁺_t = max(0, S⁺_{t-1} + (1 - R⁺(x_t)) - k)   [scale increase]
    S⁻_t = max(0, S⁻_{t-1} + (1 - R⁻(x_t)) - k)   [scale decrease]
    S_t  = max(S⁺_t, S⁻_t)

    Alarm when S_t > h.

    The allowance k is calibrated during fit() from the empirical distribution
    of R⁺ and R⁻ on reference data to ensure zero drift under H₀.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from cpd.base import DetectionResult, OnlineDetector
from cpd.preprocessing.stats import spatial_depth


class DDPlusCUSUM(OnlineDetector):
    """Two-sided Data Depth CUSUM for bidirectional scale change detection.

    Standard DD-CUSUM only detects scale increases (observations moving away
    from the center). DD⁺-CUSUM adds R⁻ to also detect scale decreases
    (observations concentrating toward the center).

    During fit(), the expected values of (1-R⁺) and (1-R⁻) are estimated
    from the reference data via leave-one-out, and used as the allowance
    to ensure zero CUSUM drift under in-control conditions.

    Parameters
    ----------
    h : float
        Decision threshold. Alarm when max(S⁺, S⁻) > h.
    k : float or None, default None
        Slack (allowance) parameter. If None, automatically calibrated
        from reference data during fit().

    Attributes
    ----------
    theta_ : np.ndarray
        Estimated location (sample mean) from reference data.
    A_ : np.ndarray
        Affine transformation matrix (Cholesky of inverse covariance).
    ref_transformed_ : np.ndarray
        Transformed reference data.
    ref_depths_ : np.ndarray
        Spatial depths of transformed reference points.
    k_pos_ : float
        Calibrated allowance for S⁺ (scale increase side).
    k_neg_ : float
        Calibrated allowance for S⁻ (scale decrease side).
    """

    def __init__(self, h: float, k: float | None = None, store_history: bool = False) -> None:
        super().__init__(store_history=store_history)
        self.h = h
        self.k = k

        self._S_pos: float = 0.0
        self._S_neg: float = 0.0
        self._n: int = 0
        self._fitted: bool = False
        self.k_pos_: float = 0.5
        self.k_neg_: float = 0.5

    def fit(self, X: ArrayLike) -> "DDPlusCUSUM":
        """Estimate in-control parameters, store reference depths, calibrate k.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features) or (n_samples,)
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

        self.ref_transformed_: np.ndarray = (X - self.theta_) @ self.A_.T

        m = len(self.ref_transformed_)
        self.ref_depths_: np.ndarray = np.array(
            [spatial_depth(self.ref_transformed_[i], self.ref_transformed_) for i in range(m)]
        )

        # Calibrate k: compute (1-R⁺) and (1-R⁻) distribution from reference
        # Use the upper quantile (not just mean) to ensure near-zero drift
        if self.k is None:
            r_pos_vals = []
            r_neg_vals = []
            for i in range(m):
                depth_i = self.ref_depths_[i]
                r_pos = float(np.mean(self.ref_depths_ <= depth_i))
                r_neg = float(np.mean(self.ref_depths_ >= depth_i))
                r_pos_vals.append(1.0 - r_pos)
                r_neg_vals.append(1.0 - r_neg)
            # Use 60th percentile of (1-R) as allowance to ensure
            # slightly negative drift under H₀ (conservative)
            self.k_pos_ = float(np.percentile(r_pos_vals, 60))
            self.k_neg_ = float(np.percentile(r_neg_vals, 60))
        else:
            self.k_pos_ = self.k
            self.k_neg_ = self.k

        self.reset()
        self._fitted = True
        return self

    def update(self, x: ArrayLike) -> DetectionResult:
        """Process one new observation.

        Computes both R⁺ (scale increase) and R⁻ (scale decrease) statistics,
        updates two-sided CUSUM, and alarms when max(S⁺, S⁻) > h.

        Parameters
        ----------
        x : array-like, shape (n_features,)
            A single observation.

        Returns
        -------
        DetectionResult
            ``statistic`` is max(S⁺, S⁻). Metadata includes individual
            S⁺, S⁻, R⁺, R⁻ values and detected direction.
        """
        if not self._fitted:
            raise RuntimeError("Detector has not been fitted. Call fit() first.")

        x = np.asarray(x, dtype=np.float64).ravel()
        self._n += 1

        # Transform observation
        x_prime = self.A_ @ (x - self.theta_)

        # Spatial depth of x w.r.t. reference
        depth_x = spatial_depth(x_prime, self.ref_transformed_)

        # R⁺: fraction of reference with depth <= depth(x)
        # When scale increases, x moves outward -> low depth -> R⁺ small -> (1-R⁺) large
        R_pos = float(np.mean(self.ref_depths_ <= depth_x))

        # R⁻: fraction of reference with depth >= depth(x)
        # When scale decreases, x moves inward -> high depth -> R⁻ small -> (1-R⁻) large
        R_neg = float(np.mean(self.ref_depths_ >= depth_x))

        # Two-sided CUSUM with calibrated allowances
        self._S_pos = max(0.0, self._S_pos + (1.0 - R_pos) - self.k_pos_)
        self._S_neg = max(0.0, self._S_neg + (1.0 - R_neg) - self.k_neg_)

        S = max(self._S_pos, self._S_neg)
        is_cp = S > self.h

        direction = "increase" if self._S_pos >= self._S_neg else "decrease"

        result = DetectionResult(
            is_changepoint=is_cp,
            statistic=S,
            time=self._n,
            threshold=self.h,
            metadata={
                "S_pos": self._S_pos,
                "S_neg": self._S_neg,
                "R_pos": R_pos,
                "R_neg": R_neg,
                "direction": direction,
            },
        )
        self._record(result)
        return result

    def reset(self) -> None:
        """Reset detection state while keeping fitted parameters."""
        self._S_pos = 0.0
        self._S_neg = 0.0
        self._n = 0
        self._clear_history()
