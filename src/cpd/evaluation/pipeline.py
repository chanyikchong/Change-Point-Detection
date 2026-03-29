"""Evaluation pipeline for benchmarking CPD algorithms."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from cpd.base import OfflineDetector, OnlineDetector
from cpd.metrics.covering import covering_metric
from cpd.metrics.detection import detection_delay, precision_recall_f1
from cpd.metrics.hausdorff import hausdorff_distance

# Minimum observations after a detection before the detector can refit.
# Depth-based detectors (DD-CUSUM, DD+-CUSUM) need larger reference samples
# because the depth rank statistic has resolution 1/m — with small m the
# discrete rank increments cause systematic positive drift and false alarms.
_MIN_REFIT_SIZE = 10
_MIN_REFIT_SIZE_DEPTH = 50


def _needs_large_refit(detector: OnlineDetector) -> bool:
    """Check if detector (or any sub-detector) uses depth-based statistics."""
    from cpd.detectors.dd_cusum import DDCUSUM
    from cpd.detectors.dd_plus_cusum import DDPlusCUSUM
    from cpd.detectors.composite import CompositeDetector

    if isinstance(detector, (DDCUSUM, DDPlusCUSUM)):
        return True
    if isinstance(detector, CompositeDetector):
        return any(_needs_large_refit(d) for d in detector.detectors)
    return False


def _run_online_with_reinit(
    detector: OnlineDetector,
    X: np.ndarray,
    offset: int = 0,
) -> list[int]:
    """Run an online detector with reinitialization after each detection.

    After a change is detected:
      1. Record the detection time.
      2. Collect a cooldown window of post-change observations.
      3. Refit the detector using post-change data as new reference.
      4. Continue monitoring.

    This mimics how online detectors are used in practice and avoids
    repeated alarms on the same shift.

    For HCDT, the framework already handles reinitialization internally,
    so we simply forward each detection without additional refit.

    Depth-based detectors (DDCUSUM, DD⁺-CUSUM) use a larger refit window
    (50 observations) to maintain sufficient rank resolution.
    """
    from cpd.frameworks.hcdt import HCDT

    is_hcdt = isinstance(detector, HCDT)
    refit_size = _MIN_REFIT_SIZE_DEPTH if _needs_large_refit(detector) else _MIN_REFIT_SIZE
    detected_cps = []
    n = len(X)
    t = 0

    while t < n:
        result = detector.update(X[t])
        if result.is_changepoint:
            detected_cps.append(t + offset)

            if is_hcdt:
                # HCDT already refits internally; just advance
                t += 1
                continue

            # For raw detectors: collect post-change data and refit
            cp_time = t + 1
            refit_end = min(cp_time + refit_size, n)

            if refit_end - cp_time >= 2:
                new_ref = X[cp_time:refit_end]
                detector.fit(new_ref)
                t = refit_end
            else:
                # Not enough data to refit; just reset and continue
                detector.reset()
                t = cp_time
            continue

        t += 1

    return detected_cps


def evaluate_online(
    detector: OnlineDetector,
    X: ArrayLike,
    true_cps: list[int],
    reference: ArrayLike | None = None,
    tolerance: int = 5,
) -> dict[str, Any]:
    """Run an online detector on data and compute all metrics.

    After each detection, the detector is reinitialized with post-change
    data as the new reference. This prevents repeated alarms on the same
    shift and produces meaningful precision scores.

    Args:
        detector: A fitted or unfitted OnlineDetector.
        X: Full data sequence.
        true_cps: True change point positions.
        reference: Reference data. If None, first 20% of X is used.
        tolerance: Tolerance window for matching.

    Returns:
        Dict with all computed metrics and detected change points.
    """
    X = np.asarray(X, dtype=np.float64)

    if reference is not None:
        reference = np.asarray(reference, dtype=np.float64)
        detector.fit(reference)
        offset = 0
    else:
        split = max(10, len(X) // 5)
        detector.fit(X[:split])
        X = X[split:]
        offset = split

    detected_cps = _run_online_with_reinit(detector, X, offset=offset)

    scores = precision_recall_f1(true_cps, detected_cps, tolerance=tolerance)
    delay = detection_delay(true_cps, detected_cps)
    scores.update(delay)
    scores["covering"] = covering_metric(
        true_cps, detected_cps, n=len(X) + offset
    )
    scores["hausdorff"] = hausdorff_distance(true_cps, detected_cps)
    scores["detected_cps"] = detected_cps
    scores["n_detected"] = len(detected_cps)

    return scores


def evaluate_offline(
    detector: OfflineDetector,
    X: ArrayLike,
    true_cps: list[int],
    tolerance: int = 5,
) -> dict[str, Any]:
    """Run an offline detector and compute all metrics.

    Args:
        detector: An OfflineDetector.
        X: Full data sequence.
        true_cps: True change point positions.
        tolerance: Tolerance window.

    Returns:
        Dict with all computed metrics and detected change points.
    """
    X = np.asarray(X, dtype=np.float64)
    result = detector.detect(X)
    detected_cps = result.changepoints

    scores = precision_recall_f1(true_cps, detected_cps, tolerance=tolerance)
    delay = detection_delay(true_cps, detected_cps)
    scores.update(delay)
    scores["covering"] = covering_metric(true_cps, detected_cps, n=len(X))
    scores["hausdorff"] = hausdorff_distance(true_cps, detected_cps)
    scores["detected_cps"] = detected_cps
    scores["n_detected"] = len(detected_cps)

    return scores


def benchmark(
    detectors: dict[str, OnlineDetector | OfflineDetector],
    datasets: dict[str, tuple[ArrayLike, list[int]]],
    tolerance: int = 5,
    reference_fraction: float = 0.2,
) -> pd.DataFrame:
    """Run all detectors on all datasets and return comparison table.

    Args:
        detectors: Dict mapping detector names to instances.
        datasets: Dict mapping dataset names to (data, true_cps) tuples.
        tolerance: Tolerance window for matching.
        reference_fraction: Fraction of data to use as reference for online detectors.

    Returns:
        DataFrame with one row per (detector, dataset) combination.
    """
    rows = []

    for det_name, detector in detectors.items():
        for ds_name, (X, true_cps) in datasets.items():
            X = np.asarray(X, dtype=np.float64)

            try:
                if isinstance(detector, OnlineDetector):
                    scores = evaluate_online(
                        detector, X, true_cps, tolerance=tolerance
                    )
                elif isinstance(detector, OfflineDetector):
                    scores = evaluate_offline(
                        detector, X, true_cps, tolerance=tolerance
                    )
                else:
                    continue

                # Remove non-scalar values for the DataFrame
                scalar_scores = {
                    k: v for k, v in scores.items() if not isinstance(v, list)
                }
                rows.append({
                    "detector": det_name,
                    "dataset": ds_name,
                    **scalar_scores,
                })
            except Exception as e:
                rows.append({
                    "detector": det_name,
                    "dataset": ds_name,
                    "error": str(e),
                })

    return pd.DataFrame(rows)
