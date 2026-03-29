"""Benchmark multiple detectors across datasets."""

import cpd
from cpd.datasets import make_mean_shift, make_variance_shift
from cpd.evaluation.pipeline import benchmark
from cpd.evaluation.report import print_summary

# Datasets
datasets = {
    "mean_shift_2": make_mean_shift(n=1000, shifts=[2.0], random_state=42),
    "mean_shift_5": make_mean_shift(n=1000, shifts=[5.0], random_state=42),
    "var_shift_3x": make_variance_shift(n=1000, scale_factors=[3.0], random_state=42),
}

# Detectors
detectors = {
    "CUSUM(h=5)": cpd.CUSUM(h=5.0, v=0.5),
    "CUSUM(h=8)": cpd.CUSUM(h=8.0, v=0.5),
    "RobustCUSUM(HL)": cpd.RobustCUSUM(h=5.0, v=0.5, estimator="hodges_lehmann"),
}

# Run benchmark
results = benchmark(detectors, datasets, tolerance=20)
print("Benchmark Results")
print("=" * 80)
print(print_summary(results))
