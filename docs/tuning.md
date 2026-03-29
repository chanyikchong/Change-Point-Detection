# Tuning, Calibration, and Presets

[< Back to API index](api.md)

---

## ARL Calibration

Tools for finding detection thresholds that achieve a target in-control Average Run Length.

```python
from cpd.tuning import calibrate_threshold, calibrate_detector, estimate_arl
```

### calibrate_threshold

`cpd.tuning.calibrate_threshold(detector_cls, reference, target_arl, detector_params=None, threshold_param="h", search_range=(0.1, 100.0), n_simulations=1000, max_run_length=None, tolerance=0.05, max_iterations=30, random_state=None)`

Find the threshold value that achieves a target in-control ARL via binary search and Monte Carlo simulation.

**Args:**

- **detector_cls** (*type*) -- Detector class (e.g. ``cpd.CUSUM``).
- **reference** (*array-like*) -- In-control reference data for simulation.
- **target_arl** (*float*) -- Desired average run length.
- **detector_params** (*dict or None*) -- Fixed constructor parameters (excluding the threshold). Default: ``None``
- **threshold_param** (*str*) -- Name of the threshold parameter in the constructor. Default: ``"h"``
- **search_range** (*tuple[float, float]*) -- Initial bracket for binary search. Default: ``(0.1, 100.0)``
- **n_simulations** (*int*) -- Number of Monte Carlo runs per candidate threshold. Default: ``1000``
- **max_run_length** (*int or None*) -- Truncation length per simulation. Default: ``None`` (uses ``10 * target_arl``)
- **tolerance** (*float*) -- Relative tolerance for convergence. Default: ``0.05``
- **max_iterations** (*int*) -- Maximum binary search iterations. Default: ``30``
- **random_state** (*int or None*) -- Random seed. Default: ``None``

**Returns:** ``ARLCalibrationResult`` with fields:

- ``threshold`` (*float*) -- Calibrated threshold value.
- ``achieved_arl`` (*float*) -- ARL achieved at the calibrated threshold.
- ``achieved_sdrl`` (*float*) -- Standard deviation of run lengths.
- ``target_arl`` (*float*) -- The requested target.
- ``threshold_param`` (*str*) -- Name of the tuned parameter.
- ``n_iterations`` (*int*) -- Number of binary search steps.
- ``search_history`` (*list[dict]*) -- History of each search step.

**Example:**

```python
>>> from cpd.tuning import calibrate_threshold
>>> result = calibrate_threshold(
...     cpd.CUSUM, reference_data, target_arl=500,
...     detector_params={"v": 0.5}, threshold_param="h",
... )
>>> result.threshold
8.42
>>> result.achieved_arl
498.7
```

---

### calibrate_detector

`cpd.tuning.calibrate_detector(detector_cls, reference, target_arl, detector_params=None, threshold_param="h", **calibration_kwargs)`

Convenience wrapper: calibrate the threshold and return a ready-to-use detector instance.

**Args:**

Same as [`calibrate_threshold`](#calibrate_threshold).

**Returns:** A fitted ``OnlineDetector`` instance with the calibrated threshold.

**Example:**

```python
>>> detector = calibrate_detector(cpd.CUSUM, ref, target_arl=500, detector_params={"v": 0.5})
>>> detector.get_params()
{'h': 8.42, 'v': 0.5}
```

---

### estimate_arl

`cpd.tuning.estimate_arl(detector, reference, n_simulations=1000, max_run_length=10000, random_state=None)`

Estimate the in-control ARL of a fitted detector by Monte Carlo simulation.

**Args:**

- **detector** (*OnlineDetector*) -- Detector instance (will be fitted on ``reference``).
- **reference** (*array-like*) -- In-control data.
- **n_simulations** (*int*) -- Number of runs. Default: ``1000``
- **max_run_length** (*int*) -- Truncation length. Default: ``10000``
- **random_state** (*int or None*) -- Random seed. Default: ``None``

**Returns:** ``dict`` with keys ``"arl"``, ``"sdrl"``, ``"median_rl"``.

---

## Hyperparameter Search

```python
from cpd.tuning import grid_search, random_search
```

### grid_search

`cpd.tuning.grid_search(detector_cls, param_grid, X, true_cps, reference=None, metric="f1", tolerance=5)`

Exhaustive search over all combinations in ``param_grid``.

**Args:**

- **detector_cls** (*type*) -- Detector class.
- **param_grid** (*dict[str, list]*) -- Parameter name → list of candidate values.
- **X** (*array-like*) -- Evaluation data (with known change points).
- **true_cps** (*list[int]*) -- True change point indices.
- **reference** (*array-like or None*) -- Reference data for ``fit()``. If ``None``, uses the first segment of ``X``.
- **metric** (*str*) -- Optimisation target: ``"f1"``, ``"precision"``, ``"recall"``, ``"delay"``. Default: ``"f1"``
- **tolerance** (*int*) -- Matching tolerance for metrics. Default: ``5``

**Returns:** ``(best_params, results)`` -- Best parameter dict and a ``DataFrame`` with all results.

**Example:**

```python
>>> best, df = grid_search(
...     cpd.CUSUM,
...     param_grid={"h": [3, 5, 8, 12], "v": [0.25, 0.5, 1.0]},
...     X=data, true_cps=[500], reference=data[:200],
... )
>>> best
{'h': 5, 'v': 0.5}
```

---

### random_search

`cpd.tuning.random_search(detector_cls, param_distributions, n_iter=50, X=None, true_cps=None, reference=None, metric="f1", tolerance=5, random_state=None)`

Random search over parameter distributions.

**Args:**

- **detector_cls** (*type*) -- Detector class.
- **param_distributions** (*dict*) -- Parameter name → distribution or list to sample from.
- **n_iter** (*int*) -- Number of random samples. Default: ``50``
- **X** (*array-like*) -- Evaluation data.
- **true_cps** (*list[int]*) -- True change point indices.
- **reference** (*array-like or None*) -- Reference data. Default: ``None``
- **metric** (*str*) -- Optimisation target. Default: ``"f1"``
- **tolerance** (*int*) -- Matching tolerance. Default: ``5``
- **random_state** (*int or None*) -- Random seed. Default: ``None``

**Returns:** ``(best_params, results)``

---

## Presets

Pre-calibrated detectors for standard ARL targets.

```python
from cpd import preset
from cpd.presets import list_presets, available_arls, get_preset_params
```

### preset

`cpd.preset_detector(detector_name, arl, **extra_params)`

Create a detector instance with a pre-calibrated threshold for the given ARL target.

Available ARL targets: 50, 100, 200, 300, 500, 800, 1000.

**Args:**

- **detector_name** (*str*) -- Detector name (e.g. ``"CUSUM"``, ``"MCUSUM"``).
- **arl** (*int*) -- Target average run length.
- **\*\*extra_params** -- Additional constructor parameters to override defaults.

**Returns:** A fitted-ready ``OnlineDetector`` instance.

**Example:**

```python
>>> detector = cpd.preset_detector("CUSUM", arl=500)
>>> detector.get_params()
{'h': 8.42, 'v': 0.5}
>>>
>>> detector = cpd.preset_detector("MCUSUM", arl=200, k=0.5)
```

---

### list_presets

`cpd.presets.list_presets()`

List all detector names with available pre-calibrated presets.

**Returns:** ``list[str]``

---

### available_arls

`cpd.presets.available_arls(detector_name)`

List available ARL targets for a given detector.

**Args:**

- **detector_name** (*str*) -- Detector name.

**Returns:** ``list[int]``

**Example:**

```python
>>> available_arls("CUSUM")
[50, 100, 200, 300, 500, 800, 1000]
```

---

### get_preset_params

`cpd.presets.get_preset_params(detector_name, arl)`

Get the calibrated parameter dict without instantiating the detector.

**Args:**

- **detector_name** (*str*) -- Detector name.
- **arl** (*int*) -- Target ARL.

**Returns:** ``dict[str, Any]``
