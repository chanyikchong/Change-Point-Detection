"""Average Run Length computation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from cpd.base import OnlineDetector


def average_run_length(
    detector: OnlineDetector,
    data_generator: callable,
    n_simulations: int = 1000,
    max_length: int = 5000,
) -> dict[str, float]:
    """Estimate Average Run Length (ARL) via simulation.

    Runs the detector repeatedly on generated data and measures
    how many observations until a detection occurs.

    Args:
        detector: A fitted OnlineDetector.
        data_generator: Callable that returns a 1D or 2D array of observations.
        n_simulations: Number of simulation runs.
        max_length: Maximum run length before truncating.

    Returns:
        Dict with 'arl' (mean), 'sdrl' (std dev), 'median_rl'.
    """
    run_lengths = []

    for _ in range(n_simulations):
        data = data_generator()
        detector.reset()
        rl = max_length

        for t, x in enumerate(data):
            result = detector.update(x)
            if result.is_changepoint:
                rl = t + 1
                break

        run_lengths.append(rl)

    run_lengths = np.array(run_lengths)
    return {
        "arl": float(np.mean(run_lengths)),
        "sdrl": float(np.std(run_lengths, ddof=1)),
        "median_rl": float(np.median(run_lengths)),
    }
