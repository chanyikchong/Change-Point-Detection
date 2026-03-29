"""Covering metric from Burg & Williams (2022)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _segments_from_cps(changepoints: ArrayLike, n: int) -> list[tuple[int, int]]:
    """Convert change points to list of (start, end) segments."""
    cps = sorted(np.asarray(changepoints, dtype=int))
    boundaries = [0] + cps + [n]
    return [(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)]


def _jaccard(seg1: tuple[int, int], seg2: tuple[int, int]) -> float:
    """Jaccard index between two segments [a,b) and [c,d)."""
    start = max(seg1[0], seg2[0])
    end = min(seg1[1], seg2[1])
    intersection = max(0, end - start)
    union = (seg1[1] - seg1[0]) + (seg2[1] - seg2[0]) - intersection
    if union == 0:
        return 0.0
    return intersection / union


def covering_metric(
    true_cps: ArrayLike,
    detected_cps: ArrayLike,
    n: int,
) -> float:
    """Covering metric: weighted Jaccard similarity between segmentations.

    C(G, G') = (1/T) * sum_{A in G} |A| * max_{A' in G'} J(A, A')

    Args:
        true_cps: True change point positions.
        detected_cps: Detected change point positions.
        n: Total length of time series.

    Returns:
        Covering score in [0, 1]. Higher is better.
    """
    true_segments = _segments_from_cps(true_cps, n)
    detected_segments = _segments_from_cps(detected_cps, n)

    if not detected_segments:
        detected_segments = [(0, n)]

    score = 0.0
    for seg_true in true_segments:
        seg_len = seg_true[1] - seg_true[0]
        best_jaccard = max(_jaccard(seg_true, seg_det) for seg_det in detected_segments)
        score += seg_len * best_jaccard

    return score / n
