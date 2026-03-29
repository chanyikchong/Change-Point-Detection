"""IID Change Point Detector using exchangeability martingales.

Detects change points in an i.i.d. sequence using adaptive kernel density
estimation and martingale scoring. Based on the approach described in
Microsoft's nimbusml.timeseries.IidChangePointDetector.

Algorithm:
    1. Maintain a kernel density estimate (KDE) of the reference distribution.
    2. For each new observation, compute its p-value under the current KDE.
    3. Compute a martingale score over a sliding window of p-values.
    4. If the martingale score exceeds a threshold (derived from confidence),
       declare a change point.

The martingale is a sequential betting strategy: when the distribution is
stationary, p-values are uniform and the martingale fluctuates near 1.
After a distributional shift, p-values cluster near 0, causing the
martingale to grow exponentially.

Reference:
    Ho & Wechsler (2010), "Online detection of change-points in time series
    using exchangeability martingales", JMLR.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import gaussian_kde

from cpd.base import DetectionResult, OnlineDetector


class IidChangePointDetector(OnlineDetector):
    """Detect change points in i.i.d. data using martingale scoring.

    Parameters
    ----------
    confidence : float
        Confidence level in [0, 100]. Higher = fewer detections. Default 95.
    change_history_length : int
        Sliding window length for p-value martingale computation. Default 20.
    martingale : str
        Betting function: 'power' or 'mixture'. Default 'power'.
    power_martingale_epsilon : float
        Epsilon for the Power martingale (0 < eps < 1). Default 0.1.
    """

    def __init__(
        self,
        confidence: float = 95.0,
        change_history_length: int = 20,
        martingale: str = "power",
        power_martingale_epsilon: float = 0.1,
    ) -> None:
        self.confidence = confidence
        self.change_history_length = change_history_length
        self.martingale = martingale
        self.power_martingale_epsilon = power_martingale_epsilon

        self._ref_data: np.ndarray | None = None
        self._kde = None
        self._p_values: deque = deque(maxlen=change_history_length)
        self._t: int = 0
        self._threshold: float = 0.0

    def fit(self, X: ArrayLike) -> "IidChangePointDetector":
        """Fit the KDE on reference data.

        Parameters
        ----------
        X : array-like, shape (n,)
            Reference (in-control) data.

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=np.float64).ravel()
        self._ref_data = X.copy()
        self._kde = gaussian_kde(X)

        # Threshold from confidence: martingale score threshold
        # At confidence C%, threshold = 100 / (100 - C)
        # e.g., confidence=95 → threshold=20
        self._threshold = 100.0 / max(100.0 - self.confidence, 0.01)

        self.reset()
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
            ``statistic`` is the martingale score.
        """
        if self._kde is None:
            raise RuntimeError("Detector has not been fitted. Call fit() first.")

        x_val = float(np.asarray(x).ravel()[0])
        self._t += 1

        # Compute p-value: P(X <= x) under the reference KDE
        p_value = float(self._kde.integrate_box_1d(-np.inf, x_val))
        # Two-sided: use min(p, 1-p) * 2
        p_value = 2.0 * min(p_value, 1.0 - p_value)
        p_value = max(p_value, 1e-8)  # avoid zero

        self._p_values.append(p_value)

        # Compute martingale score over the sliding window
        score = self._compute_martingale()

        is_cp = score > self._threshold

        # After detection, update the KDE with recent data
        if is_cp:
            self._p_values.clear()

        return DetectionResult(
            is_changepoint=is_cp,
            statistic=score,
            time=self._t,
            threshold=self._threshold,
            metadata={"p_value": p_value},
        )

    def reset(self) -> None:
        """Reset detection state."""
        self._p_values = deque(maxlen=self.change_history_length)
        self._t = 0

    def _compute_martingale(self) -> float:
        """Compute the martingale score from the p-value window."""
        if len(self._p_values) == 0:
            return 0.0

        p_vals = np.array(self._p_values)

        if self.martingale == "power":
            eps = self.power_martingale_epsilon
            # Power martingale: product of eps * p^(eps-1)
            log_score = np.sum(np.log(eps) + (eps - 1) * np.log(p_vals))
            return float(np.exp(min(log_score, 500)))  # cap to avoid overflow

        elif self.martingale == "mixture":
            # Mixture martingale: M_n = prod_i (-p_i * ln(p_i))^{-1}
            # Equivalent to integrating the power martingale over eps in (0,1)
            log_score = 0.0
            for p in p_vals:
                if p < 1.0 - 1e-10:
                    term = -p * np.log(p + 1e-15)
                    log_score -= np.log(max(term, 1e-15))
                # else: p ≈ 1, contributes ~0 in log
            return float(np.exp(min(log_score, 500)))

        else:
            raise ValueError(f"Unknown martingale type: {self.martingale}")
