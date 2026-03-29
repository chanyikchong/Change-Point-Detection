"""SSA Change Point Detector for seasonal time series.

Detects change points in seasonal data using Singular Spectrum Analysis (SSA)
to model the expected behavior, then applies exchangeability martingales on
the prediction residuals. Based on the approach in Microsoft's
nimbusml.timeseries.SsaChangePointDetector.

Algorithm:
    1. Decompose the time series using SSA (via trajectory matrix + SVD).
    2. Predict the next expected value from the SSA model.
    3. Compute the residual (observation - prediction).
    4. Compute a p-value of the residual under a KDE of historical residuals.
    5. Apply martingale scoring on the p-value sliding window.
    6. If the score exceeds a threshold, declare a change point.

This handles seasonality by removing the predictable component before
testing for distributional changes in the residuals.

Reference:
    Golyandina et al. (2001), "Analysis of Time Series Structure: SSA
    and Related Techniques"
"""

from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import gaussian_kde

from cpd.base import DetectionResult, OnlineDetector


class SsaChangePointDetector(OnlineDetector):
    """Detect change points in seasonal time series using SSA + martingale.

    Parameters
    ----------
    training_window_size : int
        Number of initial observations to train the SSA model. Default 100.
    seasonal_window_size : int
        Window (embedding dimension) for SSA, should be > largest seasonality.
        Must satisfy 2 < L < N/2. Default 10.
    confidence : float
        Confidence level in [0, 100]. Default 95.
    change_history_length : int
        Sliding window length for p-value martingale. Default 20.
    error_function : str
        How to compute residual: 'signed_difference', 'absolute_difference',
        'squared_difference'. Default 'signed_difference'.
    martingale : str
        Betting function: 'power' or 'mixture'. Default 'power'.
    power_martingale_epsilon : float
        Epsilon for Power martingale. Default 0.1.
    """

    def __init__(
        self,
        training_window_size: int = 100,
        seasonal_window_size: int = 10,
        confidence: float = 95.0,
        change_history_length: int = 20,
        error_function: str = "signed_difference",
        martingale: str = "power",
        power_martingale_epsilon: float = 0.1,
    ) -> None:
        self.training_window_size = training_window_size
        self.seasonal_window_size = seasonal_window_size
        self.confidence = confidence
        self.change_history_length = change_history_length
        self.error_function = error_function
        self.martingale = martingale
        self.power_martingale_epsilon = power_martingale_epsilon

        self._U: np.ndarray | None = None  # SSA basis vectors
        self._history: deque = deque()
        self._residuals: list[float] = []
        self._residual_kde = None
        self._p_values: deque = deque(maxlen=change_history_length)
        self._t: int = 0
        self._threshold: float = 0.0

    def fit(self, X: ArrayLike) -> "SsaChangePointDetector":
        """Train the SSA model on reference data.

        Parameters
        ----------
        X : array-like, shape (n,)
            Reference data. At least training_window_size observations.

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=np.float64).ravel()
        n = len(X)
        L = self.seasonal_window_size

        if n < self.training_window_size:
            self.training_window_size = n
        if L >= n // 2:
            L = max(3, n // 3)
            self.seasonal_window_size = L

        # Build trajectory matrix and compute SVD
        K = n - L + 1
        traj = np.column_stack([X[i:i + L] for i in range(K)])  # (L, K)
        U, s, Vt = np.linalg.svd(traj, full_matrices=False)

        # Keep components that explain significant variance
        total_var = np.sum(s**2)
        cumvar = np.cumsum(s**2) / total_var
        n_components = max(1, int(np.searchsorted(cumvar, 0.95) + 1))
        self._U = U[:, :n_components]

        # Store recent history for prediction
        self._history = deque(X[-L:], maxlen=L)

        # Compute residuals on training data to build residual KDE
        self._residuals = []
        history = deque(X[:L], maxlen=L)
        for i in range(L, n):
            pred = self._predict_next(np.array(history))
            actual = X[i]
            residual = self._compute_residual(actual, pred)
            self._residuals.append(residual)
            history.append(actual)

        if len(self._residuals) >= 5:
            self._residual_kde = gaussian_kde(self._residuals)
        else:
            self._residual_kde = None

        self._threshold = 100.0 / max(100.0 - self.confidence, 0.01)
        self.reset()

        # Restore history for online prediction
        self._history = deque(X[-L:], maxlen=L)
        return self

    def update(self, x: ArrayLike) -> DetectionResult:
        """Process one new observation.

        Parameters
        ----------
        x : float
            Single scalar observation.

        Returns
        -------
        DetectionResult
        """
        if self._U is None:
            raise RuntimeError("Detector has not been fitted. Call fit() first.")

        x_val = float(np.asarray(x).ravel()[0])
        self._t += 1

        # Predict and compute residual
        pred = self._predict_next(np.array(self._history))
        residual = self._compute_residual(x_val, pred)

        # Update history
        self._history.append(x_val)

        # Update residual KDE incrementally
        self._residuals.append(residual)
        # Rebuild KDE periodically (every 50 steps) for efficiency
        if self._residual_kde is None or self._t % 50 == 0:
            recent = self._residuals[-min(500, len(self._residuals)):]
            if len(recent) >= 5:
                self._residual_kde = gaussian_kde(recent)

        if self._residual_kde is None:
            return DetectionResult(
                is_changepoint=False, statistic=0.0, time=self._t,
            )

        # Compute p-value of residual
        p_value = float(self._residual_kde.integrate_box_1d(-np.inf, residual))
        p_value = 2.0 * min(p_value, 1.0 - p_value)
        p_value = max(p_value, 1e-8)

        self._p_values.append(p_value)

        # Martingale score
        score = self._compute_martingale()
        is_cp = score > self._threshold

        if is_cp:
            self._p_values.clear()
            self._residuals = self._residuals[-self.seasonal_window_size:]

        return DetectionResult(
            is_changepoint=is_cp,
            statistic=score,
            time=self._t,
            threshold=self._threshold,
            metadata={"p_value": p_value, "prediction": pred, "residual": residual},
        )

    def reset(self) -> None:
        """Reset detection state (keep SSA model)."""
        self._p_values = deque(maxlen=self.change_history_length)
        self._t = 0

    def _predict_next(self, window: np.ndarray) -> float:
        """Predict next value using SSA basis vectors."""
        L = self.seasonal_window_size
        if len(window) < L or self._U is None:
            return float(np.mean(window)) if len(window) > 0 else 0.0

        # Project the last L values onto SSA subspace and extrapolate
        segment = window[-L:]
        coeffs = self._U.T @ segment  # project onto SSA basis
        reconstructed = self._U @ coeffs

        # Linear recurrence: predict using last row of U
        # The SSA recurrence formula: x_{n+1} = sum(a_i * x_{n-i+1})
        # where a = U[:-1, :] @ U[-1, :] / (1 - ||U[-1, :]||^2)
        last_row = self._U[-1, :]  # shape (r,)
        nu_sq = np.dot(last_row, last_row)

        if nu_sq >= 1.0:
            return float(reconstructed[-1])

        # a has shape (L-1,): recurrence coefficients
        a = self._U[:-1, :] @ last_row / (1.0 - nu_sq)  # (L-1, r) @ (r,) = (L-1,)
        prediction = float(np.dot(a, segment[-(L - 1):][::-1]))
        return prediction

    def _compute_residual(self, actual: float, predicted: float) -> float:
        """Compute error between actual and predicted."""
        if self.error_function == "signed_difference":
            return actual - predicted
        elif self.error_function == "absolute_difference":
            return abs(actual - predicted)
        elif self.error_function == "squared_difference":
            return (actual - predicted) ** 2
        else:
            return actual - predicted

    def _compute_martingale(self) -> float:
        """Compute martingale score from p-value window."""
        if len(self._p_values) == 0:
            return 0.0

        p_vals = np.array(self._p_values)

        if self.martingale == "power":
            eps = self.power_martingale_epsilon
            log_score = np.sum(np.log(eps) + (eps - 1) * np.log(p_vals))
            return float(np.exp(min(log_score, 500)))
        elif self.martingale == "mixture":
            log_terms = np.where(p_vals < 1.0, -np.log(-np.log(p_vals + 1e-15)), 0.0)
            log_score = np.sum(log_terms)
            return float(np.exp(min(log_score, 500)))
        else:
            raise ValueError(f"Unknown martingale: {self.martingale}")
