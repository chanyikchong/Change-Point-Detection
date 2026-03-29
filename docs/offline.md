# Offline Detectors

[< Back to API index](api.md)

All offline detectors inherit from [`OfflineDetector`](base.md#offlinedetector) and implement ``detect(X)``. They process the entire time series at once and return all detected change points.

---

## WildBinarySegmentation

`class cpd.WildBinarySegmentation(n_intervals=100, threshold=None, min_segment=5, random_state=None)`

Detect multiple mean change points via recursive binary segmentation with random interval sampling.

At each recursion level, CUSUM statistics are computed over ``n_intervals`` random sub-intervals. The interval with the highest statistic is selected, and if it exceeds ``threshold``, the corresponding change point is accepted and the data is split for further recursion.

**Args:**

- **n_intervals** (*int*) -- Number of random intervals to draw at each recursion. Default: ``100``
- **threshold** (*float or None*) -- CUSUM threshold. If ``None``, uses a BIC-like penalty ``1.3 * sqrt(2 * log(T))`` where T is the series length. Default: ``None``
- **min_segment** (*int*) -- Minimum segment length (recursion stops when segments are shorter). Default: ``5``
- **random_state** (*int or None*) -- Random seed for reproducibility. Default: ``None``

**Example:**

```python
>>> wbs = cpd.WildBinarySegmentation(n_intervals=200, random_state=42)
>>> result = wbs.detect(X)
>>> result.changepoints
[247, 501, 753]
```

**Reference:** Korkas, K. & Fryzlewicz, P. (2017). *Multiple Change-Point Detection for Non-Stationary Time Series Using Wild Binary Segmentation.*

---

## MNPDetector

`class cpd.MNPDetector(n_intervals=50, bandwidth=None, threshold=None, min_segment=15, alpha=0.005, max_changepoints=20, random_state=None)`

Multivariate Nonparametric change point detector using kernel density CUSUM (MMD-based) over random intervals with recursive segmentation.

Detects any distributional change (mean, variance, shape) without parametric assumptions. Suitable for multivariate data of arbitrary dimension.

**Args:**

- **n_intervals** (*int*) -- Number of random intervals. Default: ``50``
- **bandwidth** (*float or None*) -- Kernel bandwidth. If ``None``, selected via the median heuristic. Default: ``None``
- **threshold** (*float or None*) -- Detection threshold. If ``None``, auto-calibrated from the data. Default: ``None``
- **min_segment** (*int*) -- Minimum segment length. Default: ``15``
- **alpha** (*float*) -- Significance level for threshold calibration. Default: ``0.005``
- **max_changepoints** (*int*) -- Maximum number of change points to return. Default: ``20``
- **random_state** (*int or None*) -- Random seed. Default: ``None``

**Example:**

```python
>>> mnp = cpd.MNPDetector(random_state=42)
>>> result = mnp.detect(X_multivariate)
>>> result.changepoints
[500]
```

**Reference:** Padilla, O. H. M. et al. (2021). *Optimal Nonparametric Multivariate Change Point Detection and Localization.*
