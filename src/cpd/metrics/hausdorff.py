"""Hausdorff-like distance between change point sets."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def hausdorff_distance(
    true_cps: ArrayLike,
    detected_cps: ArrayLike,
) -> float:
    """Hausdorff distance between two change point sets.

    max(max_t min_d |t - d|, max_d min_t |t - d|)

    Args:
        true_cps: True change point positions.
        detected_cps: Detected change point positions.

    Returns:
        Hausdorff distance. Lower is better. Returns inf if either set is empty.
    """
    true_cps = np.asarray(true_cps, dtype=float)
    detected_cps = np.asarray(detected_cps, dtype=float)

    if len(true_cps) == 0 or len(detected_cps) == 0:
        return float("inf")

    # Directed Hausdorff: max over true of min distance to detected
    d_true_to_det = np.max([np.min(np.abs(detected_cps - t)) for t in true_cps])
    d_det_to_true = np.max([np.min(np.abs(true_cps - d)) for d in detected_cps])

    return float(max(d_true_to_det, d_det_to_true))
