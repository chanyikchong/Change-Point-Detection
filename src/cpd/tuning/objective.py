"""Objective functions wrapping metrics for hyperparameter tuning."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from cpd.base import OfflineDetector, OnlineDetector
from cpd.metrics.covering import covering_metric
from cpd.metrics.detection import detection_delay, precision_recall_f1


def evaluate_detector(
    detector_cls: type[OnlineDetector] | type[OfflineDetector],
    params: dict[str, Any],
    X: ArrayLike,
    true_cps: list[int],
    reference: ArrayLike | None = None,
    tolerance: int = 5,
) -> dict[str, float]:
    """Evaluate a detector with given parameters on data.

    Args:
        detector_cls: Detector class.
        params: Hyperparameters to pass to constructor.
        X: Data array.
        true_cps: True change points.
        reference: Reference data for online detectors.
        tolerance: Tolerance for metrics.

    Returns:
        Dict with metric scores.
    """
    X = np.asarray(X, dtype=np.float64)
    detector = detector_cls(**params)

    if isinstance(detector, OnlineDetector):
        detected_cps = _run_online(detector, X, reference)
    elif isinstance(detector, OfflineDetector):
        result = detector.detect(X)
        detected_cps = result.changepoints
    else:
        raise TypeError(f"Unknown detector type: {type(detector)}")

    scores = precision_recall_f1(true_cps, detected_cps, tolerance=tolerance)
    delay = detection_delay(true_cps, detected_cps)
    scores["mean_delay"] = delay["mean_delay"]
    scores["n_missed"] = delay["n_missed"]
    scores["n_detected"] = len(detected_cps)

    n = len(X)
    scores["covering"] = covering_metric(true_cps, detected_cps, n)

    return scores


def _run_online(
    detector: OnlineDetector,
    X: np.ndarray,
    reference: ArrayLike | None,
) -> list[int]:
    """Run an online detector and collect detected change points."""
    if reference is not None:
        detector.fit(np.asarray(reference, dtype=np.float64))
    else:
        # Use first 20% as reference
        split = max(10, len(X) // 5)
        detector.fit(X[:split])
        X = X[split:]

    detected = []
    for t, x in enumerate(X):
        result = detector.update(x)
        if result.is_changepoint:
            detected.append(t)

    return detected
