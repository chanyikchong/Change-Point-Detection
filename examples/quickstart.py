"""Quickstart example: detect a mean shift using CUSUM."""

import cpd
from cpd.datasets import make_mean_shift
from cpd.metrics import precision_recall_f1, detection_delay
from cpd.plotting import plot_detector

# Generate synthetic data with a mean shift at t=500
X, true_cps = make_mean_shift(n=1000, changepoints=[500], shifts=[1.0], random_state=42)

# Split: first 200 as reference (in-control), rest for monitoring
reference = X[:200]
monitoring = X[200:]

# Create and fit detector
detector = cpd.CUSUM(h=4.78, v=1, store_history=True)
detector.fit(reference)

# Run detection — report first detection only (CUSUM stays elevated after change)
detected_cps = []
first_detected = False
for t, x in enumerate(monitoring):
    result = detector.update(x)
    if result.is_changepoint and not first_detected:
        detected_cps.append(t + 200)  # adjust for offset
        first_detected = True
        print(f"  First change detected at t={t + 200}, statistic={result.statistic:.2f}")
        break  # In practice, you'd reset or use HCDT for continuous monitoring

# Evaluate
scores = precision_recall_f1(true_cps, detected_cps, tolerance=20)
delay = detection_delay(true_cps, detected_cps)

print(f"\nTrue change points: {true_cps}")
print(f"Detected change points: {detected_cps}")
print(f"Precision: {scores['precision']:.3f}")
print(f"Recall: {scores['recall']:.3f}")
print(f"F1: {scores['f1']:.3f}")
print(f"Mean delay: {delay['mean_delay']:.1f}")

ax = plot_detector(detector)
fig = ax.get_figure()
fig.show()