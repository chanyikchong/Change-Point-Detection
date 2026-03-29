# Change Point Locators

[< Back to API index](api.md)

All locators inherit from [`ChangePointLocator`](base.md#changepointlocator) and implement ``estimate(X)``.

Locators are hypothesis test-based methods that estimate *where* a change occurred within a given data window. They are typically used as the second layer in hierarchical frameworks ([HCDT](frameworks.md#hcdt), [HCPD](frameworks.md#hcpd)).

All locators support both univariate and multivariate input. For multivariate data, per-dimension statistics are combined (summed or averaged depending on the method).

---

## MannWhitneyLocator

`class cpd.MannWhitneyLocator(alpha=0.05, min_segment=10)`

Locate a change point using the Mann-Whitney U statistic, a nonparametric test for location (median) shift.

For each candidate split point, the U statistic is computed between the left and right segments. The split maximising U is selected, and a change is reported if U exceeds the critical value at significance level ``alpha``.

**Args:**

- **alpha** (*float*) -- Significance level. Default: ``0.05``
- **min_segment** (*int*) -- Minimum number of observations on each side of a candidate split. Default: ``10``

**Example:**

```python
>>> locator = cpd.MannWhitneyLocator(alpha=0.05)
>>> result = locator.estimate(data_window)
>>> result.rejected
True
>>> result.changepoints
[47]
```

---

## MoodLocator

`class cpd.MoodLocator(alpha=0.05, min_segment=10)`

Locate a change point using the Mood test statistic, a nonparametric test for scale (dispersion) shift.

The Mood statistic measures deviations of ranks from their expected values under the null hypothesis of equal scale.

**Args:**

- **alpha** (*float*) -- Significance level. Default: ``0.05``
- **min_segment** (*int*) -- Minimum segment size. Default: ``10``

**Example:**

```python
>>> locator = cpd.MoodLocator(alpha=0.05)
>>> result = locator.estimate(data_window)
```

---

## LepageLocator

`class cpd.LepageLocator(alpha=0.05, min_segment=10, n_calibration=1000)`

Locate a change point using the Lepage statistic, which combines the Mann-Whitney U and Mood tests:

    LP = U^2 + M^2

This makes it sensitive to both location and scale shifts simultaneously. The critical value is calibrated via Monte Carlo simulation of the null distribution.

**Args:**

- **alpha** (*float*) -- Significance level. Default: ``0.05``
- **min_segment** (*int*) -- Minimum segment size. Default: ``10``
- **n_calibration** (*int*) -- Number of Monte Carlo samples for null distribution calibration. Default: ``1000``

**Example:**

```python
>>> locator = cpd.LepageLocator(alpha=0.05)
>>> result = locator.estimate(data_window)
>>> result.rejected
True
>>> result.changepoints
[103]
```

---

## GLRLocator

`class cpd.GLRLocator(alpha=0.05, min_segment=10)`

Locate a change point using the Generalized Likelihood Ratio test.

For univariate data, this is a two-sample t-test. For multivariate data, it uses Hotelling's T-squared test. The candidate split maximising the likelihood ratio is selected.

**Args:**

- **alpha** (*float*) -- Significance level. Default: ``0.05``
- **min_segment** (*int*) -- Minimum segment size. Default: ``10``

**Example:**

```python
>>> locator = cpd.GLRLocator(alpha=0.05)
>>> result = locator.estimate(data_window)
```

**Reference:** Hawkins, D. M. et al. (2003). *The Changepoint Model for Statistical Process Control.*
