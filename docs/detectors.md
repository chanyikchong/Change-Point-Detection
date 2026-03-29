# Online Detectors

[< Back to API index](api.md)

All online detectors inherit from [`OnlineDetector`](base.md#onlinedetector) and implement ``fit()``, ``update()``, and ``reset()``.

---

## CUSUM

`class cpd.CUSUM(h, v=0.5)`

Two-sided non-parametric CUSUM detector for mean shifts in univariate data.

Maintains upper and lower cumulative sums:

    S_t_pos = max(0, S_{t-1}_pos + (x_t - mu_0) - v)
    S_t_neg = max(0, S_{t-1}_neg - (x_t - mu_0) - v)

An alarm is raised when ``g_t = max(S_t_pos, S_t_neg) > h``.

**Args:**

- **h** (*float*) -- Detection threshold.
- **v** (*float*) -- Allowance parameter (expected shift magnitude). Default: ``0.5``

**Attributes:**

- **statistic** -- ``max(S_pos, S_neg)`` at the current time step.

**Note:** ``fit()`` estimates the in-control mean ``mu_0`` from the reference data.

**Example:**

```python
>>> import cpd
>>> detector = cpd.CUSUM(h=5.0, v=0.5)
>>> detector.fit(reference_data)
>>> result = detector.update(3.5)
>>> result.is_changepoint
False
>>> result.statistic
1.23
>>> result.metadata
{'s_pos': 1.23, 's_neg': 0.0}
```

---

## RobustCUSUM

`class cpd.RobustCUSUM(h, v=0.5, estimator="hodges_lehmann")`

Two-sided CUSUM with a robust location estimator, more resistant to outliers than the standard sample mean.

Same detection logic as [`CUSUM`](#cusum), but the in-control location is estimated using a robust method chosen via ``estimator``.

**Args:**

- **h** (*float*) -- Detection threshold.
- **v** (*float*) -- Allowance parameter. Default: ``0.5``
- **estimator** (*str*) -- Location estimator for fitting. One of ``"mean"``, ``"median"``, ``"hodges_lehmann"``, ``"trimean"``. Default: ``"hodges_lehmann"``

**Example:**

```python
>>> detector = cpd.RobustCUSUM(h=5.0, estimator="median")
>>> detector.fit(reference_data)
```

---

## MCUSUM

`class cpd.MCUSUM(h, k=0.5)`

Crosier's (1988) multivariate CUSUM for detecting mean shifts in multivariate streams.

Projects the multivariate CUSUM vector onto the direction of the current deviation and shrinks it by the allowance ``k``. An alarm is raised when the norm of the accumulated vector exceeds ``h``.

**Args:**

- **h** (*float*) -- Detection threshold.
- **k** (*float*) -- Allowance parameter. Default: ``0.5``

**Note:** ``fit()`` estimates the in-control mean vector and covariance matrix.

**Example:**

```python
>>> detector = cpd.MCUSUM(h=5.0, k=0.5)
>>> detector.fit(multivariate_reference)  # shape (n_samples, n_features)
>>> result = detector.update(np.array([1.0, 2.0, 3.0]))
```

**Reference:** Crosier, R. B. (1988). *Multivariate Generalizations of Cumulative Sum Quality-Control Schemes.* Technometrics 30(3).

---

## SSCUSUM

`class cpd.SSCUSUM(h, k=0.5)`

Spatial Sign CUSUM for affine-invariant multivariate location shift detection.

Uses the spatial sign transformation to achieve robustness against heavy-tailed distributions and affine invariance. Monitors the norm of the accumulated spatial sign vectors.

**Args:**

- **h** (*float*) -- Detection threshold.
- **k** (*float*) -- Allowance parameter. Default: ``0.5``

**Note:** ``fit()`` estimates the in-control spatial median and covariance structure.

**Example:**

```python
>>> detector = cpd.SSCUSUM(h=5.0, k=0.5)
>>> detector.fit(multivariate_reference)
```

**Reference:** Li, Z., Zhang, J. & Jeske, D. R. (2013). *Nonparametric multivariate CUSUM control charts.* Journal of Nonparametric Statistics.

---

## DDCUSUM

`class cpd.DDCUSUM(h, k=0.1)`

Data Depth CUSUM for multivariate scale (dispersion) change detection.

Monitors changes in the data depth profile, which is sensitive to changes in the spread or shape of the distribution. The depth values are tracked via a one-sided CUSUM.

**Args:**

- **h** (*float*) -- Detection threshold.
- **k** (*float*) -- Allowance parameter. Default: ``0.1``

**Example:**

```python
>>> detector = cpd.DDCUSUM(h=5.0, k=0.1)
>>> detector.fit(multivariate_reference)
```

**Reference:** Li, Zhang & Jeske (2013).

---

## DDPlusCUSUM

`class cpd.DDPlusCUSUM(h, k=None)`

Two-sided Data Depth CUSUM for bidirectional scale changes (both increases and decreases in dispersion).

Extends [`DDCUSUM`](#ddcusum) with a second accumulator for the opposite direction.

**Args:**

- **h** (*float*) -- Detection threshold.
- **k** (*float or None*) -- Allowance parameter. If ``None``, automatically calibrated from reference data during ``fit()``. Default: ``None``

**Example:**

```python
>>> detector = cpd.DDPlusCUSUM(h=5.0)
>>> detector.fit(multivariate_reference)  # k is auto-calibrated
```

---

## MWCUSUM

`class cpd.MWCUSUM(h, k=0.5)`

Two-sided CUSUM based on the Mann-Whitney U statistic for univariate nonparametric distribution shift detection.

At each step, the Mann-Whitney U statistic is computed between the reference sample and the monitoring buffer, then tracked via upper and lower CUSUM accumulators.

**Args:**

- **h** (*float*) -- Detection threshold.
- **k** (*float*) -- Allowance parameter. Default: ``0.5``

**Attributes:**

- **statistic** -- ``max(S_pos, S_neg)`` of the MW-CUSUM accumulators.

**Example:**

```python
>>> detector = cpd.MWCUSUM(h=5.0, k=0.5)
>>> detector.fit(reference_data)
>>> result = detector.update(10.0)
>>> result.metadata
{'s_pos': ..., 's_neg': ..., 'smw': ..., 'U': ...}
```

**Reference:** Wang, D. et al. (2017). *Nonparametric CUSUM control chart based on the Mann-Whitney statistic.*

---

## BOCPD

`class cpd.BOCPD(hazard_lambda=250, mu_prior=0.0, kappa_prior=1.0, alpha_prior=1.0, beta_prior=1.0, threshold=0.5, truncation=1e-4)`

Bayesian Online Changepoint Detection with a conjugate Normal-Inverse-Gamma observation model and geometric hazard prior.

Maintains a posterior distribution over the current run length (time since last change). A change is detected when the posterior probability of a run length drop exceeds ``threshold``.

**Args:**

- **hazard_lambda** (*float*) -- Expected run length between changes (1 / hazard rate). Default: ``250``
- **mu_prior** (*float*) -- Prior mean. Default: ``0.0``
- **kappa_prior** (*float*) -- Prior precision scaling. Default: ``1.0``
- **alpha_prior** (*float*) -- Inverse-Gamma shape parameter. Default: ``1.0``
- **beta_prior** (*float*) -- Inverse-Gamma scale parameter. Default: ``1.0``
- **threshold** (*float*) -- Posterior probability threshold for change detection. Default: ``0.5``
- **truncation** (*float*) -- Truncation threshold for the run-length posterior (controls memory usage). Default: ``1e-4``

**Note:** ``fit()`` sets prior hyperparameters from the reference data.

**Example:**

```python
>>> detector = cpd.BOCPD(hazard_lambda=200, threshold=0.3)
>>> detector.fit(reference_data)
>>> result = detector.update(x)
>>> result.metadata['map_run_length']
47
>>> result.metadata['p_changepoint']
0.02
```

**Reference:** Adams, R. P. & MacKay, D. J. C. (2007). *Bayesian Online Changepoint Detection.* arXiv:0710.3742.

---

## KCD

`class cpd.KCD(m1=20, m2=20, nu=0.2, sigma=1.0, eta=0.5, epsilon=1e-8)`

Kernel Change Detection using one-class nu-SVM density support estimation on sliding windows.

At each time step, two independent one-class nu-SVMs are trained on the immediate past (``m1`` samples) and immediate future (``m2`` samples) windows. A dissimilarity measure D_H based on arc distances between the density support estimates in the kernel feature space is computed. An alarm is raised when ``D_H >= eta``.

    D_H = arc(c_1, c_2) / (arc(c_1, p_1) + arc(c_2, p_2))

where ``c_i`` are the support region centres and ``p_i`` are boundary points in feature space.

Works on both univariate and multivariate data without parametric assumptions.

**Args:**

- **m1** (*int*) -- Past window size. Default: ``20``
- **m2** (*int*) -- Future window size. Default: ``20``
- **nu** (*float*) -- Nu parameter for the one-class SVM, controlling the fraction of allowed outliers. Must be in (0, 1]. Default: ``0.2``
- **sigma** (*float*) -- Spread parameter of the Gaussian kernel ``k(x, x') = exp(-||x - x'||^2 / (2 sigma^2))``. Rule of thumb: set to ~1/10 of the average pairwise distance. Default: ``1.0``
- **eta** (*float*) -- Detection threshold for D_H. Default: ``0.5``
- **epsilon** (*float*) -- Small constant for numerical stability in the D_H denominator. Default: ``1e-8``

**Note:** The first ``m2`` updates after ``fit()`` (or ``reset()``) are a warmup phase during which the future window is not yet full; the statistic is reported as ``0.0``.

**Example:**

```python
>>> detector = cpd.KCD(m1=15, m2=15, nu=0.2, sigma=1.0, eta=0.5)
>>> detector.fit(reference_data)
>>> result = detector.update(x)
>>> result.metadata
{'arc_inter': 0.31, 'arc_past': 0.52, 'arc_future': 0.48,
 'rho_past': 0.87, 'rho_future': 0.85, 'n_sv_past': 8, 'n_sv_future': 7}
```

**Reference:** Desobry, F., Davy, M. & Doncarli, C. (2005). *An Online Kernel Change Detection Algorithm.* IEEE Trans. Signal Processing 53(8), pp. 2961-2974.

---

## SsaChangePointDetector

`class cpd.SsaChangePointDetector(training_window_size=100, seasonal_window_size=10, confidence=95.0, change_history_length=20, error_function="signed_difference", martingale="power", power_martingale_epsilon=0.1)`

Detect change points in seasonal time series using Singular Spectrum Analysis combined with exchangeability martingales on prediction residuals.

The SSA model is fitted on a sliding window and used to predict the next value. Prediction errors are converted to p-values and accumulated via a martingale; a change is detected when the martingale value exceeds the confidence threshold.

**Args:**

- **training_window_size** (*int*) -- Number of past samples for the SSA model. Default: ``100``
- **seasonal_window_size** (*int*) -- SSA embedding dimension (should capture the seasonal period). Default: ``10``
- **confidence** (*float*) -- Detection confidence level in percent. Default: ``95.0``
- **change_history_length** (*int*) -- Window length for martingale accumulation. Default: ``20``
- **error_function** (*str*) -- Residual computation method. Default: ``"signed_difference"``
- **martingale** (*str*) -- Martingale type. Default: ``"power"``
- **power_martingale_epsilon** (*float*) -- Power martingale parameter. Default: ``0.1``

**Reference:** Golyandina, N. et al. (2001). *Analysis of Time Series Structure: SSA and Related Techniques.*

---

## MSSAChangePointDetector

`class cpd.MSSAChangePointDetector(lag=None, rank=None, h=50.0, c=None)`

Online change point detection via multivariate Singular Spectrum Analysis.

Fits a low-rank subspace model on the reference data and monitors incoming observations by projecting them onto the learned subspace. Departures are tracked via a CUSUM on the projection scores.

**Args:**

- **lag** (*int or None*) -- SSA embedding lag. Auto-selected from reference data if ``None``. Default: ``None``
- **rank** (*int or None*) -- Subspace rank. Auto-selected if ``None``. Default: ``None``
- **h** (*float*) -- CUSUM detection threshold. Default: ``50.0``
- **c** (*float or None*) -- CUSUM allowance. Auto-calibrated from reference data if ``None``. Default: ``None``

**Reference:** Tsay, R. & Kannan, R. (2021). *Change Point Detection via Multivariate Singular Spectrum Analysis.* NeurIPS.

---

## IidChangePointDetector

`class cpd.IidChangePointDetector(confidence=95.0, change_history_length=20, martingale="power", power_martingale_epsilon=0.1)`

Detect distributional changes in i.i.d. sequences using adaptive kernel density estimation and exchangeability martingales.

Computes p-values from a KDE fitted on the reference, then accumulates them via a martingale test for exchangeability.

**Args:**

- **confidence** (*float*) -- Detection confidence level in percent. Default: ``95.0``
- **change_history_length** (*int*) -- Window length for martingale accumulation. Default: ``20``
- **martingale** (*str*) -- Martingale type. Default: ``"power"``
- **power_martingale_epsilon** (*float*) -- Power martingale parameter. Default: ``0.1``

**Reference:** Ho, S. & Wechsler, H. (2010). *Online detection with exchangeability martingales.* JMLR.

---

## CompositeDetector

`class cpd.CompositeDetector(detectors)`

Combine multiple [`OnlineDetector`](base.md#onlinedetector) instances with OR logic. An alarm is raised when *any* sub-detector triggers.

**Args:**

- **detectors** (*list[OnlineDetector]*) -- List of detectors to compose.

**Note:** ``fit()`` and ``reset()`` are forwarded to all sub-detectors. The returned statistic is the maximum across sub-detectors.

**Example:**

```python
>>> composite = cpd.CompositeDetector([
...     cpd.MCUSUM(h=5.0),
...     cpd.DDPlusCUSUM(h=5.0),
... ])
>>> composite.fit(multivariate_reference)
>>> result = composite.update(x)
```

---

## PerDimensionDetector

`class cpd.PerDimensionDetector(base_detector)`

Apply a univariate detector independently to each dimension of multivariate data. An alarm is raised when *any* dimension triggers.

The ``base_detector`` is cloned once per dimension during ``fit()``.

**Args:**

- **base_detector** (*OnlineDetector*) -- A univariate detector to replicate per dimension.

**Example:**

```python
>>> per_dim = cpd.PerDimensionDetector(cpd.CUSUM(h=5.0))
>>> per_dim.fit(multivariate_reference)  # shape (n, 3) -> 3 CUSUMs
>>> result = per_dim.update(np.array([1.0, 2.0, 3.0]))
```
