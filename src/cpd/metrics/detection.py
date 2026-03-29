"""Detection metrics: precision, recall, F1, and delay."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def precision_recall_f1(
    true_cps: ArrayLike,
    detected_cps: ArrayLike,
    tolerance: int = 5,
) -> dict[str, float]:
    """Precision, recall, and F1-score with tolerance window.

    A detected change point is a true positive if it falls within
    `tolerance` time steps of any true change point.

    Args:
        true_cps: True change point positions.
        detected_cps: Detected change point positions.
        tolerance: Allowed distance for matching.

    Returns:
        Dict with 'precision', 'recall', 'f1'.
    """
    true_cps = np.asarray(true_cps, dtype=int)
    detected_cps = np.asarray(detected_cps, dtype=int)

    if len(detected_cps) == 0 and len(true_cps) == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if len(detected_cps) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    if len(true_cps) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    # True positives for precision: detected CPs near any true CP
    tp_precision = 0
    for d in detected_cps:
        if np.any(np.abs(true_cps - d) <= tolerance):
            tp_precision += 1

    # True positives for recall: true CPs near any detected CP
    tp_recall = 0
    for t in true_cps:
        if np.any(np.abs(detected_cps - t) <= tolerance):
            tp_recall += 1

    precision = tp_precision / len(detected_cps) if len(detected_cps) > 0 else 0.0
    recall = tp_recall / len(true_cps) if len(true_cps) > 0 else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {"precision": precision, "recall": recall, "f1": f1}


def detection_delay(
    true_cps: ArrayLike,
    detected_cps: ArrayLike,
) -> dict[str, float]:
    """Mean detection delay: average time from true CP to first detection after it.

    Args:
        true_cps: True change point positions.
        detected_cps: Detected change point positions.

    Returns:
        Dict with 'mean_delay', 'max_delay', 'n_missed'.
    """
    true_cps = np.sort(np.asarray(true_cps, dtype=int))
    detected_cps = np.sort(np.asarray(detected_cps, dtype=int))

    delays = []
    n_missed = 0

    for tcp in true_cps:
        # Find first detection at or after the true CP
        candidates = detected_cps[detected_cps >= tcp]
        if len(candidates) > 0:
            delays.append(int(candidates[0] - tcp))
        else:
            n_missed += 1

    mean_delay = float(np.mean(delays)) if delays else float("inf")
    max_delay = float(np.max(delays)) if delays else float("inf")

    return {"mean_delay": mean_delay, "max_delay": max_delay, "n_missed": n_missed}
