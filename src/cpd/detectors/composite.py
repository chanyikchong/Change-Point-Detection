"""Composite detector: combines multiple online detectors.

Triggers when ANY of the wrapped detectors fires. This enables
combining location-shift detectors (e.g., MCUSUM) with scale-shift
detectors (e.g., DD⁺-CUSUM) in a single monitoring pipeline.
"""

from __future__ import annotations

from typing import Any

from numpy.typing import ArrayLike

from cpd.base import DetectionResult, OnlineDetector


class CompositeDetector(OnlineDetector):
    """Combines multiple OnlineDetectors; alarms when any sub-detector triggers.

    Each sub-detector is fitted on the same reference data and updated
    with the same observations. An alarm is raised when ANY sub-detector
    signals a change point.

    Parameters
    ----------
    detectors : list[OnlineDetector]
        List of online detectors to combine.

    Example
    -------
    >>> from cpd.detectors.mcusum import MCUSUM
    >>> from cpd.detectors.dd_plus_cusum import DDPlusCUSUM
    >>> composite = CompositeDetector([
    ...     MCUSUM(h=8.0, k=0.5),        # location shift
    ...     DDPlusCUSUM(h=2.0),            # scale shift (both directions)
    ... ])
    >>> composite.fit(reference_data)
    >>> result = composite.update(new_observation)
    """

    def __init__(self, detectors: list[OnlineDetector], store_history: bool = False) -> None:
        super().__init__(store_history=store_history)
        if not detectors:
            raise ValueError("Must provide at least one detector")
        self.detectors = detectors
        self._t: int = 0

    def fit(self, X: ArrayLike) -> "CompositeDetector":
        """Fit all sub-detectors on the same reference data.

        Parameters
        ----------
        X : array-like
            Reference (in-control) data.

        Returns
        -------
        self
        """
        for det in self.detectors:
            det.fit(X)
        self._t = 0
        return self

    def update(self, x: ArrayLike) -> DetectionResult:
        """Update all sub-detectors and alarm if any triggers.

        Parameters
        ----------
        x : array-like
            Single observation.

        Returns
        -------
        DetectionResult
            ``is_changepoint`` is True if any sub-detector fires.
            ``statistic`` is the max statistic across sub-detectors.
            ``metadata`` includes per-detector results.
        """
        self._t += 1

        results = []
        for det in self.detectors:
            results.append(det.update(x))

        any_triggered = any(r.is_changepoint for r in results)
        max_stat = max(r.statistic for r in results)

        # Identify which detector(s) triggered
        triggered_names = []
        per_detector = {}
        for det, r in zip(self.detectors, results):
            name = det.__class__.__name__
            per_detector[name] = {
                "is_changepoint": r.is_changepoint,
                "statistic": r.statistic,
            }
            if r.metadata:
                per_detector[name].update(r.metadata)
            if r.is_changepoint:
                triggered_names.append(name)

        result = DetectionResult(
            is_changepoint=any_triggered,
            statistic=max_stat,
            time=self._t,
            threshold=None,
            metadata={
                "triggered_by": triggered_names,
                "per_detector": per_detector,
            },
        )
        self._record(result)
        return result

    def reset(self) -> None:
        """Reset all sub-detectors."""
        for det in self.detectors:
            det.reset()
        self._t = 0
        self._clear_history()

    def get_params(self) -> dict[str, Any]:
        return {"detectors": self.detectors}
