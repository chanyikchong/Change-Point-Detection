# Datasets

[< Back to API index](api.md)

```python
from cpd.datasets import (
    make_mean_shift,
    make_variance_shift,
    make_multivariate_shift,
    load_tcpd,
    load_coal_mining,
    load_well_log,
    list_bundled_datasets,
    list_tcpd_datasets,
    load_tcpd_multiple,
)
```

---

## Synthetic Generators

### make_mean_shift

`cpd.datasets.make_mean_shift(n=1000, changepoints=None, shifts=None, noise_std=1.0, baseline_mean=0.0, random_state=None)`

Generate a univariate piecewise-constant signal with additive Gaussian noise.

**Args:**

- **n** (*int*) -- Total number of observations. Default: ``1000``
- **changepoints** (*list[int] or None*) -- Indices where mean shifts occur. Default: ``None`` (single change at ``n // 2``)
- **shifts** (*list[float] or None*) -- Magnitude of each mean shift. Default: ``None`` (shift of ``3.0``)
- **noise_std** (*float*) -- Standard deviation of the additive noise. Default: ``1.0``
- **baseline_mean** (*float*) -- Mean of the first segment. Default: ``0.0``
- **random_state** (*int or None*) -- Random seed. Default: ``None``

**Returns:** ``(X, changepoints)`` -- Array of shape ``(n,)`` and list of change point indices.

**Example:**

```python
>>> X, cps = make_mean_shift(n=1000, changepoints=[300, 700], shifts=[2.0, -1.5])
>>> X.shape
(1000,)
>>> cps
[300, 700]
```

---

### make_variance_shift

`cpd.datasets.make_variance_shift(n=1000, changepoints=None, scale_factors=None, baseline_std=1.0, random_state=None)`

Generate a univariate signal with piecewise-constant variance.

**Args:**

- **n** (*int*) -- Total number of observations. Default: ``1000``
- **changepoints** (*list[int] or None*) -- Indices where variance shifts occur. Default: ``None``
- **scale_factors** (*list[float] or None*) -- Multiplicative scale factor for each segment after a change. Default: ``None``
- **baseline_std** (*float*) -- Standard deviation of the first segment. Default: ``1.0``
- **random_state** (*int or None*) -- Random seed. Default: ``None``

**Returns:** ``(X, changepoints)``

---

### make_multivariate_shift

`cpd.datasets.make_multivariate_shift(n=1000, n_features=3, changepoints=None, shift_vectors=None, cov=None, random_state=None)`

Generate a multivariate signal with mean-shift change points.

**Args:**

- **n** (*int*) -- Total number of observations. Default: ``1000``
- **n_features** (*int*) -- Number of dimensions. Default: ``3``
- **changepoints** (*list[int] or None*) -- Change point indices. Default: ``None``
- **shift_vectors** (*list[array-like] or None*) -- Mean shift vector for each change. Default: ``None``
- **cov** (*array-like or None*) -- Covariance matrix. If ``None``, uses the identity. Default: ``None``
- **random_state** (*int or None*) -- Random seed. Default: ``None``

**Returns:** ``(X, changepoints)`` -- Array of shape ``(n, n_features)`` and list of change point indices.

---

## Real-World Datasets

32 datasets from the Turing Change Point Dataset (TCPD) benchmark are bundled locally. No network access is required.

### load_tcpd

`cpd.datasets.load_tcpd(name)`

Load a single TCPD dataset by name.

**Args:**

- **name** (*str*) -- Dataset name (e.g. ``"nile"``, ``"well_log"``, ``"brent_spot"``).

**Returns:** A dict with keys:

- ``"name"`` -- Dataset name.
- ``"X"`` -- Data array.
- ``"time"`` -- Time index.
- ``"annotations"`` -- Raw annotation data.
- ``"changepoints"`` -- List of annotated change point indices.
- ``"n_obs"`` -- Number of observations.
- ``"n_dim"`` -- Number of dimensions.

**Example:**

```python
>>> data = load_tcpd("nile")
>>> data["X"].shape
(663,)
>>> data["changepoints"]
[28]
```

---

### load_coal_mining

`cpd.datasets.load_coal_mining()`

Load the UK coal mining disasters dataset (1851--1962, 112 annual observations). Known change point at index 40 (~1891).

**Returns:** A dict with keys ``"X"``, ``"years"``, ``"changepoints"``, ``"n_obs"``, ``"description"``.

**Example:**

```python
>>> data = load_coal_mining()
>>> data["changepoints"]
[40]
```

---

### load_well_log

`cpd.datasets.load_well_log()`

Load the well-log NMR dataset (675 observations with multiple change points).

**Returns:** Same format as [`load_tcpd`](#load_tcpd).

---

### list_bundled_datasets

`cpd.datasets.list_bundled_datasets()`

List all 32 locally bundled TCPD dataset names.

**Returns:** ``list[str]``

**Example:**

```python
>>> list_bundled_datasets()
['apple', 'bee_waggle_6', 'bitcoin', 'brent_spot', ...]
```

---

### list_tcpd_datasets

`cpd.datasets.list_tcpd_datasets()`

List all known TCPD dataset names (including those not bundled locally).

**Returns:** ``list[str]``

---

### load_tcpd_multiple

`cpd.datasets.load_tcpd_multiple(names=None)`

Load multiple TCPD datasets at once.

**Args:**

- **names** (*list[str] or None*) -- Dataset names to load. If ``None``, loads all bundled datasets.

**Returns:** ``dict[str, dict]`` -- Mapping from dataset name to data dict.
