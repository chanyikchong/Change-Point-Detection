"""ARL-based threshold calibration example.

Instead of manually choosing threshold h, calibrate it to achieve
a desired in-control Average Run Length (ARL₀).
"""

import numpy as np

from cpd.detectors.cusum import CUSUM
from cpd.detectors.mcusum import MCUSUM
from cpd.detectors.robust_cusum import RobustCUSUM
from cpd.tuning.arl_calibration import calibrate_threshold, calibrate_detector, estimate_arl

# Generate reference (in-control) data
rng = np.random.default_rng(42)
reference = rng.normal(0, 1, 500)

# ---- Example 1: Calibrate CUSUM for ARL₀ = 200 ----
print("=" * 60)
print("Example 1: CUSUM calibrated for ARL₀ = 200")
print("=" * 60)

result = calibrate_threshold(
    CUSUM, reference,
    target_arl=200,
    detector_params={"v": 0.5},
    n_simulations=500,
    random_state=42,
)

print(f"  Calibrated h = {result.threshold:.3f}")
print(f"  Achieved ARL = {result.achieved_arl:.1f} (target: {result.target_arl})")
print(f"  SDRL = {result.achieved_sdrl:.1f}")
print(f"  Iterations = {result.n_iterations}")

# ---- Example 2: Calibrate CUSUM for ARL₀ = 500 ----
print(f"\n{'=' * 60}")
print("Example 2: CUSUM calibrated for ARL₀ = 500")
print("=" * 60)

result2 = calibrate_threshold(
    CUSUM, reference,
    target_arl=500,
    detector_params={"v": 0.5},
    n_simulations=500,
    random_state=42,
)

print(f"  Calibrated h = {result2.threshold:.3f}")
print(f"  Achieved ARL = {result2.achieved_arl:.1f} (target: {result2.target_arl})")

# ---- Example 3: Calibrate RobustCUSUM (Hodges-Lehmann) for ARL₀ = 370 ----
print(f"\n{'=' * 60}")
print("Example 3: RobustCUSUM(HL) calibrated for ARL₀ = 370")
print("=" * 60)

result3 = calibrate_threshold(
    RobustCUSUM, reference,
    target_arl=370,
    detector_params={"v": 0.5, "estimator": "hodges_lehmann"},
    n_simulations=500,
    random_state=42,
)

print(f"  Calibrated h = {result3.threshold:.3f}")
print(f"  Achieved ARL = {result3.achieved_arl:.1f}")

# ---- Example 4: One-liner with calibrate_detector ----
print(f"\n{'=' * 60}")
print("Example 4: One-liner calibrate_detector()")
print("=" * 60)

detector = calibrate_detector(
    CUSUM, reference, target_arl=200,
    detector_params={"v": 0.5},
    n_simulations=500, random_state=42,
)
print(f"  Ready detector: CUSUM(h={detector.h:.3f}, v={detector.v})")

# Use it on shifted data
shifted = rng.normal(3.0, 1, 100)
for t, x in enumerate(shifted):
    r = detector.update(x)
    if r.is_changepoint:
        print(f"  Change detected at t={t+1} (stat={r.statistic:.2f})")
        break

# ---- Example 5: Multivariate MCUSUM ----
print(f"\n{'=' * 60}")
print("Example 5: MCUSUM (3D) calibrated for ARL₀ = 200")
print("=" * 60)

mv_ref = rng.multivariate_normal([0, 0, 0], np.eye(3), 500)

result5 = calibrate_threshold(
    MCUSUM, mv_ref,
    target_arl=200,
    detector_params={"k": 0.5},
    n_simulations=500,
    random_state=42,
)

print(f"  Calibrated h = {result5.threshold:.3f}")
print(f"  Achieved ARL = {result5.achieved_arl:.1f}")
