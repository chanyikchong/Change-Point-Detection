"""Hyperparameter search utilities."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from cpd.base import OfflineDetector, OnlineDetector
from cpd.tuning.objective import evaluate_detector


def grid_search(
    detector_cls: type[OnlineDetector] | type[OfflineDetector],
    param_grid: dict[str, list[Any]],
    X: ArrayLike,
    true_cps: list[int],
    reference: ArrayLike | None = None,
    metric: str = "f1",
    tolerance: int = 5,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Exhaustive grid search over hyperparameter combinations.

    Args:
        detector_cls: Detector class to instantiate.
        param_grid: Dict mapping param names to lists of values.
        X: Data to evaluate on.
        true_cps: True change point positions.
        reference: Reference data for online detectors (used for fit()).
        metric: Metric to optimize ('f1', 'precision', 'recall', 'delay', 'covering').
        tolerance: Tolerance window for metrics.

    Returns:
        (best_params, results_df): Best parameter dict and full results table.
    """
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combinations = list(itertools.product(*values))

    results = []
    best_score = -float("inf") if metric != "delay" else float("inf")
    best_params: dict[str, Any] = {}

    for combo in combinations:
        params = dict(zip(keys, combo))
        try:
            scores = evaluate_detector(
                detector_cls=detector_cls,
                params=params,
                X=X,
                true_cps=true_cps,
                reference=reference,
                tolerance=tolerance,
            )
            score = scores.get(metric, float("-inf"))
            row = {**params, **scores}
            results.append(row)

            is_better = (
                score > best_score if metric != "delay" else score < best_score
            )
            if is_better:
                best_score = score
                best_params = params
        except Exception as e:
            row = {**params, "error": str(e)}
            results.append(row)

    df = pd.DataFrame(results)
    return best_params, df


def random_search(
    detector_cls: type[OnlineDetector] | type[OfflineDetector],
    param_distributions: dict[str, Any],
    n_iter: int = 50,
    X: ArrayLike = None,
    true_cps: list[int] | None = None,
    reference: ArrayLike | None = None,
    metric: str = "f1",
    tolerance: int = 5,
    random_state: int | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Random search over parameter distributions.

    Args:
        detector_cls: Detector class to instantiate.
        param_distributions: Dict mapping param names to lists (uniform choice)
            or scipy distributions (with .rvs() method).
        n_iter: Number of random samples.
        X: Data to evaluate on.
        true_cps: True change point positions.
        reference: Reference data for online detectors.
        metric: Metric to optimize.
        tolerance: Tolerance window for metrics.
        random_state: Random seed.

    Returns:
        (best_params, results_df)
    """
    rng = np.random.default_rng(random_state)
    results = []
    best_score = -float("inf") if metric != "delay" else float("inf")
    best_params: dict[str, Any] = {}

    for _ in range(n_iter):
        params = {}
        for name, dist in param_distributions.items():
            if isinstance(dist, (list, tuple)):
                params[name] = dist[rng.integers(len(dist))]
            elif hasattr(dist, "rvs"):
                params[name] = dist.rvs(random_state=rng)
            else:
                params[name] = dist

        try:
            scores = evaluate_detector(
                detector_cls=detector_cls,
                params=params,
                X=X,
                true_cps=true_cps,
                reference=reference,
                tolerance=tolerance,
            )
            score = scores.get(metric, float("-inf"))
            row = {**params, **scores}
            results.append(row)

            is_better = (
                score > best_score if metric != "delay" else score < best_score
            )
            if is_better:
                best_score = score
                best_params = params
        except Exception as e:
            row = {**params, "error": str(e)}
            results.append(row)

    df = pd.DataFrame(results)
    return best_params, df
