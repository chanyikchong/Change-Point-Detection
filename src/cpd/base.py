"""Abstract base classes and result types for CPD algorithms."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


@dataclass
class DetectionResult:
    """Result from a single online detection step."""

    is_changepoint: bool
    statistic: float
    time: int | None = None
    threshold: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChangePointResult:
    """Result from change point location estimation or offline detection."""

    changepoints: list[int]
    statistics: np.ndarray | None = None
    rejected: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class OnlineDetector(ABC):
    """Base class for online (streaming) change detectors.

    Lifecycle: fit(reference_data) -> update(x) repeatedly.
    After a confirmed change, call reset() to restart detection state
    while keeping fitted parameters, or call fit() with new reference data.

    Set ``store_history=True`` to record every ``DetectionResult`` for
    later plotting via :func:`cpd.plotting.plot_detector`.  When disabled
    (the default), no history is stored and there is zero overhead.
    """

    def __init__(self, store_history: bool = False) -> None:
        self.store_history = store_history
        self._history: list[DetectionResult] | None = [] if store_history else None

    def _record(self, result: DetectionResult) -> None:
        """Append result to history.  No-op when ``store_history`` is False."""
        if self._history is not None:
            self._history.append(result)

    def _clear_history(self) -> None:
        """Reset stored history."""
        self._history = [] if self.store_history else None

    def get_history(self) -> list[DetectionResult]:
        """Return stored detection history.

        Raises ``ValueError`` if ``store_history`` was not enabled.
        """
        if self._history is None:
            raise ValueError(
                "No history available. Create the detector with store_history=True."
            )
        return list(self._history)

    @abstractmethod
    def fit(self, X: ArrayLike) -> "OnlineDetector":
        """Estimate in-control parameters from reference data.

        Args:
            X: Reference (in-control) data, shape (n_samples,) or (n_samples, n_features).

        Returns:
            self
        """
        ...

    @abstractmethod
    def update(self, x: ArrayLike) -> DetectionResult:
        """Process one new observation.

        Args:
            x: Single observation, scalar or shape (n_features,).

        Returns:
            DetectionResult with detection decision and statistic value.
        """
        ...

    @abstractmethod
    def reset(self) -> None:
        """Reset internal detection state while keeping fitted parameters."""
        ...

    def detect_all(self, X: ArrayLike) -> list[DetectionResult]:
        """Run the detector on an entire sequence, returning results for each step.

        Args:
            X: Data sequence, shape (n_samples,) or (n_samples, n_features).

        Returns:
            List of DetectionResult, one per observation.
        """
        X = np.asarray(X)
        results = []
        for i in range(len(X)):
            results.append(self.update(X[i]))
        return results

    def get_params(self) -> dict[str, Any]:
        """Return algorithm hyperparameters as a dict."""
        sig = inspect.signature(self.__class__.__init__)
        params = {}
        for name, param in sig.parameters.items():
            if name == "self":
                continue
            if hasattr(self, name):
                params[name] = getattr(self, name)
        return params

    def set_params(self, **params: Any) -> "OnlineDetector":
        """Set hyperparameters."""
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter '{key}' for {self.__class__.__name__}")
            setattr(self, key, value)
        return self


class ChangePointLocator(ABC):
    """Base class for change point location estimation methods.

    These methods estimate WHERE a change occurred within a given data window,
    typically using hypothesis testing.

    The test threshold can be controlled via ``alpha`` (significance level)
    or ``arl`` (average run length).  When ``arl`` is set and a threshold
    model is attached (via ``preset_locator``), ``_resolve_alpha(n)``
    predicts the adjusted alpha for the given window length, accounting
    for the max-over-splits multiple testing effect.  Without a model,
    it falls back to ``1 / arl``.
    """

    # Set by preset_locator() with regression model coefficients
    _threshold_model: dict | None = None

    def _resolve_alpha(self, n: int) -> float:
        """Return the effective significance level for the hypothesis test.

        If ``arl`` is set and a threshold model is available, predicts the
        adjusted alpha from ``(arl, n)`` via the regression model.
        If ``arl`` is set but no model, returns ``1 / arl``.
        Otherwise returns ``self.alpha``.
        """
        arl = getattr(self, "arl", None)
        if arl is None:
            alpha = getattr(self, "alpha", None)
            if alpha is None:
                return 0.05
            return alpha

        if self._threshold_model is not None:
            return self._predict_alpha(n, arl)

        # Fallback: simple approximation
        return 1.0 / arl

    def _predict_alpha(self, n: int, arl: int) -> float:
        """Predict adjusted alpha from the regression model."""
        model = self._threshold_model
        arl_key = str(arl)
        arls = model.get("arls", {})

        if arl_key in arls:
            coeffs = arls[arl_key]
        else:
            # Interpolate: find nearest available ARL
            available = sorted(int(k) for k in arls)
            if not available:
                return 1.0 / arl
            nearest = min(available, key=lambda a: abs(a - arl))
            coeffs = arls[str(nearest)]

        log_alpha = coeffs["a"] + coeffs["b"] * np.log(float(n))
        return float(np.clip(np.exp(log_alpha), 1e-10, 0.5))

    @abstractmethod
    def estimate(self, X: ArrayLike) -> ChangePointResult:
        """Estimate change point location(s) in the data.

        Args:
            X: Data window, shape (n_samples,) or (n_samples, n_features).

        Returns:
            ChangePointResult with estimated change point locations.
        """
        ...

    def get_params(self) -> dict[str, Any]:
        sig = inspect.signature(self.__class__.__init__)
        params = {}
        for name in sig.parameters:
            if name == "self":
                continue
            if hasattr(self, name):
                params[name] = getattr(self, name)
        return params

    def set_params(self, **params: Any) -> "ChangePointLocator":
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter '{key}' for {self.__class__.__name__}")
            setattr(self, key, value)
        return self


class OfflineDetector(ABC):
    """Base class for offline (batch) change point detection.

    Processes the entire time series at once and returns all detected change points.
    """

    @abstractmethod
    def detect(self, X: ArrayLike) -> ChangePointResult:
        """Detect all change points in the data.

        Args:
            X: Full time series, shape (n_samples,) or (n_samples, n_features).

        Returns:
            ChangePointResult with all detected change point locations.
        """
        ...

    def get_params(self) -> dict[str, Any]:
        sig = inspect.signature(self.__class__.__init__)
        params = {}
        for name in sig.parameters:
            if name == "self":
                continue
            if hasattr(self, name):
                params[name] = getattr(self, name)
        return params

    def set_params(self, **params: Any) -> "OfflineDetector":
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter '{key}' for {self.__class__.__name__}")
            setattr(self, key, value)
        return self
