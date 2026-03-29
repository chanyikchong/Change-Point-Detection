# Base Classes and Result Types

[< Back to API index](api.md)

---

## DetectionResult

`class cpd.DetectionResult(is_changepoint, statistic, time=None, threshold=None, metadata=None)`

Result from a single online detection step, returned by [`OnlineDetector.update()`](#onlinedetector).

**Args:**

- **is_changepoint** (*bool*) -- Whether a change was detected at this step.
- **statistic** (*float*) -- Current value of the detection statistic.
- **time** (*int, optional*) -- Time index (number of observations processed since fit/reset). Default: ``None``
- **threshold** (*float, optional*) -- Detection threshold used. Default: ``None``
- **metadata** (*dict, optional*) -- Algorithm-specific extra information (e.g. intermediate statistics, support vector counts). Default: ``{}``

**Example:**

```python
>>> result = detector.update(x)
>>> result.is_changepoint
False
>>> result.statistic
2.31
>>> result.time
42
```

---

## ChangePointResult

`class cpd.ChangePointResult(changepoints, statistics=None, rejected=False, metadata=None)`

Result from change point location estimation or offline detection, returned by [`ChangePointLocator.estimate()`](#changepointlocator) and [`OfflineDetector.detect()`](#offlinedetector).

**Args:**

- **changepoints** (*list[int]*) -- Estimated change point indices (sorted).
- **statistics** (*ndarray, optional*) -- Statistic values at each candidate location. Default: ``None``
- **rejected** (*bool*) -- Whether the null hypothesis of no change was rejected. Default: ``False``
- **metadata** (*dict, optional*) -- Algorithm-specific extra information. Default: ``{}``

**Example:**

```python
>>> result = wbs.detect(X)
>>> result.changepoints
[247, 501, 753]
>>> result.rejected
True
```

---

## OnlineDetector

`class cpd.OnlineDetector`

Abstract base class for online (streaming) change detectors.

Lifecycle: ``fit(reference_data)`` → ``update(x)`` repeatedly → ``reset()`` after a confirmed change.

All online detectors inherit from this class and implement the methods below. Constructor parameters are accessible via ``get_params()`` / ``set_params()`` (scikit-learn convention).

### fit

`fit(X) -> self`

Estimate in-control parameters from reference data.

**Args:**

- **X** (*array-like*) -- Reference (in-control) data, shape ``(n_samples,)`` or ``(n_samples, n_features)``.

**Returns:** ``self``

### update

`update(x) -> DetectionResult`

Process one new observation.

**Args:**

- **x** (*float or array-like*) -- Single observation, scalar or shape ``(n_features,)``.

**Returns:** [`DetectionResult`](#detectionresult)

### reset

`reset() -> None`

Reset internal detection state (cumulative sums, counters, buffers) while keeping fitted parameters. Call this after a confirmed change to restart monitoring.

### detect_all

`detect_all(X) -> list[DetectionResult]`

Convenience method: call ``update()`` on every row of ``X`` and collect results.

**Args:**

- **X** (*array-like*) -- Data sequence, shape ``(n_samples,)`` or ``(n_samples, n_features)``.

**Returns:** List of [`DetectionResult`](#detectionresult), one per observation.

### get_params

`get_params() -> dict[str, Any]`

Return constructor hyperparameters as a dict.

### set_params

`set_params(**params) -> self`

Set hyperparameters by name. Raises ``ValueError`` for unknown parameter names.

---

## ChangePointLocator

`class cpd.ChangePointLocator`

Abstract base class for change point location estimation. These methods estimate *where* a change occurred within a given data window, typically via hypothesis testing. Used as the second layer in hierarchical frameworks ([HCDT](frameworks.md#hcdt), [HCPD](frameworks.md#hcpd)).

### estimate

`estimate(X) -> ChangePointResult`

Estimate change point location(s) in the data.

**Args:**

- **X** (*array-like*) -- Data window, shape ``(n_samples,)`` or ``(n_samples, n_features)``.

**Returns:** [`ChangePointResult`](#changepointresult)

### get_params / set_params

Same interface as [`OnlineDetector`](#onlinedetector).

---

## OfflineDetector

`class cpd.OfflineDetector`

Abstract base class for offline (batch) change point detection. Processes the entire time series at once and returns all detected change points.

### detect

`detect(X) -> ChangePointResult`

Detect all change points in the full time series.

**Args:**

- **X** (*array-like*) -- Full time series, shape ``(n_samples,)`` or ``(n_samples, n_features)``.

**Returns:** [`ChangePointResult`](#changepointresult)

### get_params / set_params

Same interface as [`OnlineDetector`](#onlinedetector).
