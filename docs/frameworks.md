# Frameworks

[< Back to API index](api.md)

Hierarchical architectures that compose an online detector (Layer 1) with a locator (Layer 2). Both inherit from [`OnlineDetector`](base.md#onlinedetector) so they can be used anywhere a detector is expected.

---

## HCDT

`class cpd.HCDT(detector, locator, min_window=20)`

Hierarchical Change Detection Test.

Two-layer architecture:

1. **Layer 1** -- An [`OnlineDetector`](base.md#onlinedetector) monitors the stream continuously.
2. **Layer 2** -- When the detector triggers, a [`ChangePointLocator`](base.md#changepointlocator) performs a hypothesis test on the recent data window to confirm and locate the change point.

After a confirmed change, the detector resets and refits on post-change data, avoiding sequential testing issues.

**Args:**

- **detector** (*OnlineDetector*) -- Layer 1 online detector (e.g. ``CUSUM``, ``MCUSUM``).
- **locator** (*ChangePointLocator*) -- Layer 2 hypothesis test locator (e.g. ``LepageLocator``).
- **min_window** (*int*) -- Minimum number of observations before the locator is invoked after a detector trigger. Default: ``20``

**Example:**

```python
>>> hcdt = cpd.HCDT(
...     detector=cpd.CUSUM(h=5.0, v=0.5),
...     locator=cpd.LepageLocator(alpha=0.05),
... )
>>> hcdt.fit(reference_data)
>>>
>>> for x in stream:
...     result = hcdt.update(x)
...     if result.is_changepoint:
...         print(f"Confirmed change at t={result.time}")
```

**Reference:** Alippi, C. et al. (2017). *Hierarchical Change-Detection Tests.* IEEE Trans. Neural Networks and Learning Systems.

---

## HCPD

`class cpd.HCPD(detectors, locator, preprocess="auto", buffer_size=500, min_buffer=30, ar_max_order=10)`

Hierarchical Change Point Detection with automatic preprocessing.

Extends the two-layer HCDT architecture with multiple detectors (OR logic), a circular buffer, and an online preprocessing step that transforms raw observations into approximately i.i.d. residuals. The preprocessing mode is auto-selected from the warm-up data or can be set manually.

See [HCPD Explained](HCPD_explain.md) for a detailed description of the preprocessing modes and auto-selection logic.

**Args:**

- **detectors** (*list[OnlineDetector]*) -- Layer 1 detectors (OR logic).
- **locator** (*ChangePointLocator*) -- Layer 2 locator for confirmation.
- **preprocess** (*str*) -- Preprocessing mode: ``"auto"``, ``"zscore"``, ``"ar"``, ``"detrend"``, ``"ma"``, ``"diff"``, or ``"none"``. Default: ``"auto"``
- **buffer_size** (*int*) -- Circular buffer capacity. Default: ``500``
- **min_buffer** (*int*) -- Minimum observations for warm-up (used to fit the preprocessing model). Default: ``30``
- **ar_max_order** (*int*) -- Maximum AR order when ``preprocess="ar"``. Default: ``10``

**Example:**

```python
>>> hcpd = cpd.HCPD(
...     detectors=[cpd.preset_detector("MCUSUM", arl=500, k=0.5)],
...     locator=cpd.preset_locator("LepageLocator", arl=500),
... )
>>> hcpd.fit(reference_data)
>>> for x in stream:
...     result = hcpd.update(x)
```

---

## NHCPD

`class cpd.NHCPD(detectors, locator, buffer_size=500, min_buffer=30)`

Plain Hierarchical Change Point Detection (no preprocessing).

Same two-layer architecture as HCPD but without any preprocessing. Raw observations are passed directly to the detectors and buffer. Use this when the data is already standardised or when preprocessing is handled externally.

**Args:**

- **detectors** (*list[OnlineDetector]*) -- Layer 1 detectors (OR logic).
- **locator** (*ChangePointLocator*) -- Layer 2 locator for confirmation.
- **buffer_size** (*int*) -- Circular buffer capacity. Default: ``500``
- **min_buffer** (*int*) -- Minimum buffer fill before the locator can be invoked. Default: ``30``

**Example:**

```python
>>> nhcpd = cpd.NHCPD(
...     detectors=[cpd.MCUSUM(h=5.0), cpd.DDPlusCUSUM(h=5.0)],
...     locator=cpd.LepageLocator(alpha=0.05),
... )
>>> nhcpd.fit(reference_data)
```
