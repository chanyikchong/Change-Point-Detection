# Metrics

[< Back to API index](api.md)

```python
from cpd.metrics import (
    precision_recall_f1,
    detection_delay,
    average_run_length,
    covering_metric,
    hausdorff_distance,
)
```

---

## precision_recall_f1

`cpd.metrics.precision_recall_f1(true_cps, detected_cps, tolerance=5)`

Compute tolerance-based precision, recall, and F1 score.

A detected change point is a *true positive* if it falls within ``tolerance`` of any true change point. Each true change point can be matched at most once.

**Args:**

- **true_cps** (*array-like*) -- True change point indices.
- **detected_cps** (*array-like*) -- Detected change point indices.
- **tolerance** (*int*) -- Matching window (number of time steps). Default: ``5``

**Returns:** ``dict`` with keys ``"precision"``, ``"recall"``, ``"f1"``.

**Example:**

```python
>>> precision_recall_f1([100, 500], [98, 503, 800], tolerance=5)
{'precision': 0.667, 'recall': 1.0, 'f1': 0.8}
```

---

## detection_delay

`cpd.metrics.detection_delay(true_cps, detected_cps)`

Compute detection delay statistics.

For each true change point, the delay is the distance to the nearest subsequent detection. Unmatched true change points are counted as missed.

**Args:**

- **true_cps** (*array-like*) -- True change point indices.
- **detected_cps** (*array-like*) -- Detected change point indices.

**Returns:** ``dict`` with keys ``"mean_delay"``, ``"max_delay"``, ``"n_missed"``.

**Example:**

```python
>>> detection_delay([100, 500], [105, 510])
{'mean_delay': 7.5, 'max_delay': 10, 'n_missed': 0}
```

---

## average_run_length

`cpd.metrics.average_run_length(detector, data_generator, n_simulations=1000, max_length=5000)`

Estimate the in-control Average Run Length (ARL) via Monte Carlo simulation.

Repeatedly generates in-control data, runs the detector, and records how many observations until the first false alarm.

**Args:**

- **detector** (*OnlineDetector*) -- A fitted detector instance.
- **data_generator** (*callable*) -- Function that returns an in-control data array when called.
- **n_simulations** (*int*) -- Number of simulation runs. Default: ``1000``
- **max_length** (*int*) -- Maximum run length per simulation (truncation). Default: ``5000``

**Returns:** ``dict`` with keys ``"arl"``, ``"sdrl"``, ``"median_rl"``.

---

## covering_metric

`cpd.metrics.covering_metric(true_cps, detected_cps, n)`

Weighted Jaccard similarity between the segmentations induced by the true and detected change points.

Values range from 0 (no overlap) to 1 (perfect match). Segments are weighted by their length.

**Args:**

- **true_cps** (*array-like*) -- True change point indices.
- **detected_cps** (*array-like*) -- Detected change point indices.
- **n** (*int*) -- Total length of the time series.

**Returns:** ``float``

---

## hausdorff_distance

`cpd.metrics.hausdorff_distance(true_cps, detected_cps)`

Bidirectional Hausdorff distance between two change point sets.

    H = max( max_{t in T} min_{d in D} |t - d|,  max_{d in D} min_{t in T} |d - t| )

Smaller values indicate better agreement between the two sets.

**Args:**

- **true_cps** (*array-like*) -- True change point indices.
- **detected_cps** (*array-like*) -- Detected change point indices.

**Returns:** ``float``
