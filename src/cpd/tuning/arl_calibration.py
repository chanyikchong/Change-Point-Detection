"""ARL-based threshold calibration for online detectors and change point locators.

Finds the detection threshold that achieves a user-specified
in-control Average Run Length (ARL₀) via binary search and simulation.

For online detectors, ARL₀ is the average number of observations until
a false alarm on in-control data.

For change point locators, ARL₀ is the average number of successive
hypothesis tests on in-control windows before a false rejection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from cpd.base import ChangePointLocator, OnlineDetector


@dataclass
class ARLCalibrationResult:
    """Result of ARL-based threshold calibration."""

    threshold: float
    achieved_arl: float
    achieved_sdrl: float
    target_arl: float
    threshold_param: str
    n_iterations: int
    search_history: list[dict[str, float]]


def estimate_arl(
    detector: OnlineDetector,
    reference: ArrayLike,
    n_simulations: int = 1000,
    max_run_length: int = 10000,
    random_state: int | None = None,
) -> dict[str, float]:
    """Estimate in-control ARL by simulation.

    Generates in-control data from a fitted normal model (matching
    reference data mean/std), runs the detector, and records run lengths.

    Args:
        detector: A fitted OnlineDetector.
        reference: Reference data used to generate in-control simulations.
        n_simulations: Number of simulation runs.
        max_run_length: Maximum observations per simulation before truncating.
        random_state: Random seed for reproducibility.

    Returns:
        Dict with 'arl', 'sdrl', 'median_rl'.
    """
    reference = np.asarray(reference, dtype=np.float64)
    rng = np.random.default_rng(random_state)

    # Estimate in-control distribution from reference
    if reference.ndim == 1:
        mu = np.mean(reference)
        sigma = np.std(reference, ddof=1)
        if sigma <= 0:
            sigma = 1.0

        def generate():
            return rng.normal(mu, sigma, max_run_length)
    else:
        mu = np.mean(reference, axis=0)
        cov = np.cov(reference, rowvar=False)
        if np.any(np.diag(cov) <= 0):
            cov = np.eye(reference.shape[1])

        def generate():
            return rng.multivariate_normal(mu, cov, max_run_length)

    run_lengths = np.empty(n_simulations)

    for i in range(n_simulations):
        data = generate()
        detector.reset()
        rl = max_run_length

        for t in range(len(data)):
            result = detector.update(data[t])
            if result.is_changepoint:
                rl = t + 1
                break

        run_lengths[i] = rl

    return {
        "arl": float(np.mean(run_lengths)),
        "sdrl": float(np.std(run_lengths, ddof=1)),
        "median_rl": float(np.median(run_lengths)),
    }


def calibrate_threshold(
    detector_cls: type[OnlineDetector],
    reference: ArrayLike,
    target_arl: float,
    detector_params: dict[str, Any] | None = None,
    threshold_param: str = "h",
    search_range: tuple[float, float] = (0.1, 100.0),
    n_simulations: int = 1000,
    max_run_length: int | None = None,
    tolerance: float = 0.05,
    max_iterations: int = 30,
    random_state: int | None = None,
) -> ARLCalibrationResult:
    """Find threshold that achieves a target in-control ARL via binary search.

    Uses simulation to estimate the ARL at each candidate threshold,
    and binary search to converge on the target.

    Args:
        detector_cls: OnlineDetector class (e.g., CUSUM, MCUSUM).
        reference: In-control reference data for fitting the detector.
        target_arl: Desired in-control ARL (e.g., 200, 370, 500).
        detector_params: Additional constructor params (excluding the threshold).
        threshold_param: Name of the threshold parameter ('h' for CUSUM family,
            'threshold' for BOCPD).
        search_range: (low, high) range for binary search over the threshold.
        n_simulations: Simulations per ARL estimate.
        max_run_length: Max run length per simulation. Defaults to 5 * target_arl.
        tolerance: Relative tolerance for convergence (|arl - target| / target < tol).
        max_iterations: Maximum binary search iterations.
        random_state: Random seed for reproducibility.

    Returns:
        ARLCalibrationResult with the calibrated threshold and diagnostics.

    Example:
        >>> from cpd.detectors.cusum import CUSUM
        >>> result = calibrate_threshold(
        ...     CUSUM, reference_data, target_arl=200,
        ...     detector_params={"v": 0.5},
        ... )
        >>> detector = CUSUM(h=result.threshold, v=0.5)
    """
    reference = np.asarray(reference, dtype=np.float64)
    if detector_params is None:
        detector_params = {}
    if max_run_length is None:
        max_run_length = int(5 * target_arl)

    lo, hi = search_range
    history: list[dict[str, float]] = []

    # Verify search range is valid: low threshold -> low ARL, high threshold -> high ARL
    # First check that direction is correct
    det_lo = detector_cls(**{threshold_param: lo, **detector_params})
    det_lo.fit(reference)
    arl_lo = estimate_arl(det_lo, reference, n_simulations=min(200, n_simulations),
                          max_run_length=max_run_length, random_state=random_state)["arl"]

    det_hi = detector_cls(**{threshold_param: hi, **detector_params})
    det_hi.fit(reference)
    arl_hi = estimate_arl(det_hi, reference, n_simulations=min(200, n_simulations),
                          max_run_length=max_run_length, random_state=random_state)["arl"]

    # For most detectors, higher threshold -> higher ARL (fewer false alarms)
    increasing = arl_hi >= arl_lo

    # Auto-expand range if target is outside
    for _ in range(5):
        if increasing and arl_hi < target_arl:
            hi *= 2
            det_hi = detector_cls(**{threshold_param: hi, **detector_params})
            det_hi.fit(reference)
            arl_hi = estimate_arl(det_hi, reference, n_simulations=min(200, n_simulations),
                                  max_run_length=max_run_length, random_state=random_state)["arl"]
        elif increasing and arl_lo > target_arl:
            lo /= 2
            det_lo = detector_cls(**{threshold_param: lo, **detector_params})
            det_lo.fit(reference)
            arl_lo = estimate_arl(det_lo, reference, n_simulations=min(200, n_simulations),
                                  max_run_length=max_run_length, random_state=random_state)["arl"]
        else:
            break

    best_h = (lo + hi) / 2
    best_arl = 0.0
    best_sdrl = 0.0

    for iteration in range(max_iterations):
        mid = (lo + hi) / 2
        det = detector_cls(**{threshold_param: mid, **detector_params})
        det.fit(reference)

        stats = estimate_arl(
            det, reference,
            n_simulations=n_simulations,
            max_run_length=max_run_length,
            random_state=random_state,
        )
        current_arl = stats["arl"]
        current_sdrl = stats["sdrl"]

        history.append({"threshold": mid, "arl": current_arl, "sdrl": current_sdrl})
        best_h = mid
        best_arl = current_arl
        best_sdrl = current_sdrl

        rel_error = abs(current_arl - target_arl) / target_arl
        if rel_error < tolerance:
            break

        # Update search bounds
        if increasing:
            if current_arl < target_arl:
                lo = mid  # need higher threshold
            else:
                hi = mid  # need lower threshold
        else:
            if current_arl < target_arl:
                hi = mid
            else:
                lo = mid

    return ARLCalibrationResult(
        threshold=best_h,
        achieved_arl=best_arl,
        achieved_sdrl=best_sdrl,
        target_arl=target_arl,
        threshold_param=threshold_param,
        n_iterations=len(history),
        search_history=history,
    )


def calibrate_detector(
    detector_cls: type[OnlineDetector],
    reference: ArrayLike,
    target_arl: float,
    detector_params: dict[str, Any] | None = None,
    threshold_param: str = "h",
    **calibration_kwargs: Any,
) -> OnlineDetector:
    """Convenience function: calibrate and return a ready-to-use detector.

    Args:
        detector_cls: Detector class.
        reference: In-control reference data.
        target_arl: Target in-control ARL.
        detector_params: Additional constructor params.
        threshold_param: Name of threshold parameter.
        **calibration_kwargs: Passed to calibrate_threshold().

    Returns:
        Fitted OnlineDetector with calibrated threshold.

    Example:
        >>> detector = calibrate_detector(CUSUM, ref_data, target_arl=370, detector_params={"v": 0.5})
        >>> result = detector.update(new_observation)
    """
    reference = np.asarray(reference, dtype=np.float64)
    if detector_params is None:
        detector_params = {}

    cal = calibrate_threshold(
        detector_cls=detector_cls,
        reference=reference,
        target_arl=target_arl,
        detector_params=detector_params,
        threshold_param=threshold_param,
        **calibration_kwargs,
    )

    det = detector_cls(**{threshold_param: cal.threshold, **detector_params})
    det.fit(reference)
    return det


# ---------------------------------------------------------------------------
# Change Point Locator ARL calibration
# ---------------------------------------------------------------------------


def estimate_locator_arl(
    locator: ChangePointLocator,
    window_size: int,
    n_simulations: int = 1000,
    n_dim: int = 1,
    random_state: int | None = None,
) -> dict[str, float]:
    """Estimate in-control ARL of a locator by simulation.

    ARL for a locator = average number of in-control windows tested
    before a false rejection (false positive).

    Args:
        locator: A ChangePointLocator instance.
        window_size: Size of each in-control data window.
        n_simulations: Number of independent windows to test.
        n_dim: Dimensionality of data (1 for univariate).
        random_state: Random seed.

    Returns:
        Dict with 'arl' (1/false_positive_rate), 'false_positive_rate', 'n_rejections'.
    """
    rng = np.random.default_rng(random_state)
    n_rejections = 0

    for _ in range(n_simulations):
        if n_dim == 1:
            window = rng.normal(0, 1, window_size)
        else:
            window = rng.multivariate_normal(np.zeros(n_dim), np.eye(n_dim), window_size)

        result = locator.estimate(window)
        if result.rejected:
            n_rejections += 1

    fpr = n_rejections / n_simulations
    arl = 1.0 / fpr if fpr > 0 else float("inf")

    return {
        "arl": arl,
        "false_positive_rate": fpr,
        "n_rejections": n_rejections,
        "n_simulations": n_simulations,
    }


def calibrate_locator(
    locator_cls: type[ChangePointLocator],
    target_arl: float,
    window_size: int = 100,
    locator_params: dict[str, Any] | None = None,
    threshold_param: str = "alpha",
    search_range: tuple[float, float] = (1e-6, 0.5),
    n_simulations: int = 2000,
    n_dim: int = 1,
    tolerance: float = 0.10,
    max_iterations: int = 25,
    random_state: int | None = None,
) -> ARLCalibrationResult:
    """Calibrate locator significance level to achieve target ARL.

    For locators, ARL = 1 / false_positive_rate. A target ARL of 200
    means on average 200 windows of in-control data are tested before
    a false rejection.

    The relationship is: lower alpha -> fewer false positives -> higher ARL.
    Binary search over alpha to find the value giving the desired ARL.

    Args:
        locator_cls: ChangePointLocator class (e.g., LepageLocator, GLRLocator).
        target_arl: Desired ARL (e.g., 100, 200, 500).
        window_size: Size of each in-control data window for simulation.
        locator_params: Additional constructor params (excluding alpha).
        threshold_param: Name of the significance level parameter.
        search_range: (low, high) range for binary search over alpha.
        n_simulations: Number of windows per ARL estimate.
        n_dim: Dimensionality of data.
        tolerance: Relative tolerance for convergence.
        max_iterations: Maximum binary search iterations.
        random_state: Random seed.

    Returns:
        ARLCalibrationResult with the calibrated alpha and diagnostics.

    Example:
        >>> from cpd.locators.lepage import LepageLocator
        >>> result = calibrate_locator(LepageLocator, target_arl=200, window_size=100)
        >>> locator = LepageLocator(alpha=result.threshold)
    """
    if locator_params is None:
        locator_params = {}

    lo, hi = search_range
    history: list[dict[str, float]] = []

    # For locators: lower alpha -> higher ARL (fewer false positives)
    # So ARL is DECREASING in alpha. Binary search accordingly.
    best_alpha = (lo + hi) / 2
    best_arl = 0.0

    for iteration in range(max_iterations):
        mid = (lo + hi) / 2
        locator = locator_cls(**{threshold_param: mid, **locator_params})

        stats = estimate_locator_arl(
            locator, window_size,
            n_simulations=n_simulations,
            n_dim=n_dim,
            random_state=random_state,
        )
        current_arl = stats["arl"]
        fpr = stats["false_positive_rate"]

        history.append({
            "threshold": mid, "arl": current_arl,
            "fpr": fpr, "n_rejections": stats["n_rejections"],
        })
        best_alpha = mid
        best_arl = current_arl

        # Check convergence
        if current_arl < float("inf"):
            rel_error = abs(current_arl - target_arl) / target_arl
            if rel_error < tolerance:
                break

        # Update bounds: lower alpha -> higher ARL
        if current_arl < target_arl:
            hi = mid  # ARL too low, need lower alpha (fewer FP)
        else:
            lo = mid  # ARL too high, need higher alpha (more FP)

    return ARLCalibrationResult(
        threshold=best_alpha,
        achieved_arl=best_arl,
        achieved_sdrl=0.0,  # not directly applicable for locators
        target_arl=target_arl,
        threshold_param=threshold_param,
        n_iterations=len(history),
        search_history=history,
    )
