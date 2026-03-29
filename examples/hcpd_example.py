"""HCPD: Hierarchical Change Point Detection example.

Combines MCUSUM + DDPlusCUSUM detectors (OR logic) with a Lepage locator
to detect and locate change points in multivariate data.
"""
from tqdm import tqdm
import numpy as np

import cpd
from cpd import preset_detector, preset_locator
from cpd.datasets import make_multivariate_shift
from cpd.metrics import precision_recall_f1, detection_delay

# Generate 3D data with two change points
X, true_cps = make_multivariate_shift(
    n=1500,
    n_features=3,
    changepoints=[500, 1000],
    shift_vectors=[np.array([3.0, 0.0, 0.0]), np.array([0.0, -2.0, 0.0])],
    random_state=42,
)
ref, mon = X[:200], X[200:]


# Build HCPD: MCUSUM + DDPlusCUSUM trigger, Lepage confirms and locates
hcpd = cpd.HCPD(
    detectors=[
        preset_detector("MCUSUM", arl=500),
        preset_detector("DDPlusCUSUM", arl=500)
    ],
    locator=preset_locator("LepageLocator", arl=500),
)
hcpd.fit(ref)

print("Running HCPD on 3D data with change points at t=500 and t=1000...")
detected_cps = []
for t, x in enumerate(tqdm(mon)):
    result = hcpd.update(x)
    if result.is_changepoint:
        est = result.metadata.get("estimated_changepoint", "?")
        detected_cps.append(t + 200)
        print(f"  Confirmed change at monitoring t={t}, estimated CP position={est}")

scores = precision_recall_f1(true_cps, detected_cps, tolerance=30)
delay = detection_delay(true_cps, detected_cps)

print(f"\nTrue CPs: {true_cps}")
print(f"Detected CPs: {detected_cps}")
print(f"F1={scores['f1']:.3f}, Delay={delay['mean_delay']:.0f}")
