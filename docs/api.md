# CPD Documentation

For installation and quick start, see the [README](../README.md).

`cpd` is a modular Python library for change point detection. All algorithms share a unified scikit-learn-style interface built on three base classes.

## Base Classes

| Class | Description |
|-------|-------------|
| [`OnlineDetector`](base.md#onlinedetector) | Streaming change detectors: `fit()` → `update()` → `reset()` |
| [`ChangePointLocator`](base.md#changepointlocator) | Estimate *where* a change occurred within a window |
| [`OfflineDetector`](base.md#offlinedetector) | Batch detection over an entire time series |

## Result Types

| Class | Description |
|-------|-------------|
| [`DetectionResult`](base.md#detectionresult) | Returned by `OnlineDetector.update()` |
| [`ChangePointResult`](base.md#changepointresult) | Returned by `ChangePointLocator.estimate()` and `OfflineDetector.detect()` |

## Online Detectors

CUSUM-family detectors for sequential monitoring:

| Class | Description |
|-------|-------------|
| [`CUSUM`](detectors.md#cusum) | Two-sided non-parametric CUSUM |
| [`RobustCUSUM`](detectors.md#robustcusum) | CUSUM with robust location estimators |
| [`MCUSUM`](detectors.md#mcusum) | Crosier's multivariate CUSUM |
| [`SSCUSUM`](detectors.md#sscusum) | Spatial Sign CUSUM for multivariate location |
| [`DDCUSUM`](detectors.md#ddcusum) | Data Depth CUSUM for multivariate scale |
| [`DDPlusCUSUM`](detectors.md#ddpluscusum) | Two-sided Data Depth CUSUM |
| [`MWCUSUM`](detectors.md#mwcusum) | Mann-Whitney CUSUM |

Kernel and Bayesian detectors:

| Class | Description |
|-------|-------------|
| [`BOCPD`](detectors.md#bocpd) | Bayesian Online Changepoint Detection |
| [`KCD`](detectors.md#kcd) | Kernel Change Detection via one-class nu-SVM |

Spectrum and martingale-based detectors:

| Class | Description |
|-------|-------------|
| [`SsaChangePointDetector`](detectors.md#ssachangepointdetector) | Singular Spectrum Analysis with martingale |
| [`MSSAChangePointDetector`](detectors.md#mssachangepointdetector) | Multivariate SSA with CUSUM on subspace projections |
| [`IidChangePointDetector`](detectors.md#iidchangepointdetector) | Kernel density + martingale betting |

Meta-detectors for composition:

| Class | Description |
|-------|-------------|
| [`CompositeDetector`](detectors.md#compositedetector) | Combine multiple detectors (OR logic) |
| [`PerDimensionDetector`](detectors.md#perdimensiondetector) | Apply a univariate detector to each dimension |

## Change Point Locators

| Class | Description |
|-------|-------------|
| [`MannWhitneyLocator`](locators.md#mannwhitneylocator) | Location shift via Mann-Whitney U test |
| [`MoodLocator`](locators.md#moodlocator) | Scale shift via Mood test |
| [`LepageLocator`](locators.md#lepagelocator) | Location + scale via Lepage test |
| [`GLRLocator`](locators.md#glrlocator) | Mean shift via Generalized Likelihood Ratio |

## Frameworks

| Class | Description |
|-------|-------------|
| [`HCDT`](frameworks.md#hcdt) | Hierarchical Change Detection Test |
| [`HCPD`](frameworks.md#hcpd) | Hierarchical Change Point Detection (with preprocessing) |
| [`NHCPD`](frameworks.md#nhcpd) | Plain HCPD (no preprocessing) |

## Offline Detectors

| Class | Description |
|-------|-------------|
| [`WildBinarySegmentation`](offline.md#wildbinarysegmentation) | Wild Binary Segmentation for multiple change points |
| [`MNPDetector`](offline.md#mnpdetector) | Multivariate Nonparametric detector |

## Datasets

| Function | Description |
|----------|-------------|
| [`make_mean_shift`](datasets.md#make_mean_shift) | Generate univariate mean-shift signal |
| [`make_variance_shift`](datasets.md#make_variance_shift) | Generate univariate variance-shift signal |
| [`make_multivariate_shift`](datasets.md#make_multivariate_shift) | Generate multivariate mean-shift signal |
| [`load_tcpd`](datasets.md#load_tcpd) | Load a bundled TCPD dataset |
| [`load_coal_mining`](datasets.md#load_coal_mining) | Load coal mining disasters dataset |
| [`load_well_log`](datasets.md#load_well_log) | Load well-log NMR dataset |
| [`list_bundled_datasets`](datasets.md#list_bundled_datasets) | List all 32 bundled TCPD datasets |

## Metrics

| Function | Description |
|----------|-------------|
| [`precision_recall_f1`](metrics.md#precision_recall_f1) | Tolerance-based precision, recall, F1 |
| [`detection_delay`](metrics.md#detection_delay) | Mean and max detection delay |
| [`average_run_length`](metrics.md#average_run_length) | In-control ARL via simulation |
| [`covering_metric`](metrics.md#covering_metric) | Weighted Jaccard segmentation overlap |
| [`hausdorff_distance`](metrics.md#hausdorff_distance) | Hausdorff distance between change point sets |

## Tuning and Calibration

| Function / Class | Description |
|------------------|-------------|
| [`calibrate_threshold`](tuning.md#calibrate_threshold) | Find threshold for a target ARL via binary search |
| [`calibrate_detector`](tuning.md#calibrate_detector) | Calibrate and return a ready-to-use detector |
| [`estimate_arl`](tuning.md#estimate_arl) | Estimate in-control ARL by simulation |
| [`grid_search`](tuning.md#grid_search) | Exhaustive hyperparameter search |
| [`random_search`](tuning.md#random_search) | Randomized hyperparameter search |
| [`preset`](tuning.md#preset) | Create detector with pre-calibrated threshold |

## Evaluation

| Function | Description |
|----------|-------------|
| [`benchmark`](evaluation.md#benchmark) | Run detectors on multiple datasets |
| [`print_summary`](evaluation.md#print_summary) | Print formatted benchmark results |
| [`save_results`](evaluation.md#save_results) | Export results to CSV or JSON |
