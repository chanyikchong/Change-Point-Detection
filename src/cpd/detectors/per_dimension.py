"""Per-dimension detector: applies a univariate detector to each feature independently.

Bridges univariate detectors to multivariate data by monitoring each
dimension with a separate detector instance and triggering when any fires.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from cpd.base import DetectionResult, OnlineDetector


class PerDimensionDetector(OnlineDetector):
    """Monitors each dimension with an independent univariate detector.

    Creates one copy of the base detector per feature. An alarm is
    raised when ANY dimension's detector triggers.

    Parameters
    ----------
    base_detector : OnlineDetector
        A univariate OnlineDetector to replicate per dimension.

    Example
    -------
    >>> from cpd.detectors.cusum import CUSUM
    >>> pd_det = PerDimensionDetector(CUSUM(h=5.0, v=0.5))
    >>> pd_det.fit(multivariate_reference)  # auto-detects n_features
    >>> result = pd_det.update(new_3d_observation)
    """

    def __init__(self, base_detector: OnlineDetector, store_history: bool = False) -> None:
        super().__init__(store_history=store_history)
        self.base_detector = base_detector
        self._detectors: list[OnlineDetector] = []
        self._n_features: int = 0
        self._t: int = 0

    def fit(self, X: ArrayLike) -> "PerDimensionDetector":
        """Fit one detector per dimension.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Reference data. If 1D, treated as single feature.

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        self._n_features = X.shape[1]
        self._detectors = []

        for d in range(self._n_features):
            det = copy.deepcopy(self.base_detector)
            det.fit(X[:, d])
            self._detectors.append(det)

        self._t = 0
        return self

    def update(self, x: ArrayLike) -> DetectionResult:
        """Update all per-dimension detectors.

        Parameters
        ----------
        x : array-like, shape (n_features,)
            Single observation.

        Returns
        -------
        DetectionResult
            Triggers if any dimension detects a change.
            Metadata includes which dimensions triggered.
        """
        if not self._detectors:
            raise RuntimeError("Detector has not been fitted. Call fit() first.")

        x = np.asarray(x, dtype=np.float64).ravel()
        self._t += 1

        results = []
        for d, det in enumerate(self._detectors):
            results.append(det.update(x[d]))

        any_triggered = any(r.is_changepoint for r in results)
        max_stat = max(r.statistic for r in results)

        triggered_dims = [d for d, r in enumerate(results) if r.is_changepoint]
        per_dim = {f"dim_{d}": {"statistic": r.statistic, "alarm": r.is_changepoint}
                   for d, r in enumerate(results)}

        result = DetectionResult(
            is_changepoint=any_triggered,
            statistic=max_stat,
            time=self._t,
            threshold=None,
            metadata={
                "triggered_dims": triggered_dims,
                "per_dimension": per_dim,
            },
        )
        self._record(result)
        return result

    def reset(self) -> None:
        """Reset all per-dimension detectors."""
        for det in self._detectors:
            det.reset()
        self._t = 0
        self._clear_history()

    def get_params(self) -> dict[str, Any]:
        return {"base_detector": self.base_detector}
