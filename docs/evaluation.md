# Evaluation

[< Back to API index](api.md)

Utilities for benchmarking detectors across multiple datasets.

```python
from cpd.evaluation import benchmark, print_summary, save_results
```

---

## benchmark

`cpd.evaluation.benchmark(detectors, datasets, tolerance=5)`

Run multiple detectors on multiple datasets and collect evaluation metrics (precision, recall, F1, detection delay, covering metric, Hausdorff distance).

Each detector is automatically fitted on a reference segment and evaluated on the remainder. After each detection, the detector resets and refits on post-change data.

**Args:**

- **detectors** (*list*) -- Detector instances to evaluate.
- **datasets** (*list*) -- Datasets, each a dict with keys ``"X"`` and ``"changepoints"`` (as returned by the [dataset loaders](datasets.md)).
- **tolerance** (*int*) -- Matching tolerance for precision/recall/F1. Default: ``5``

**Returns:** ``list[dict]`` -- One result dict per (detector, dataset) pair, containing metric scores.

**Example:**

```python
>>> from cpd.datasets import load_tcpd
>>> datasets = [load_tcpd("nile"), load_tcpd("well_log")]
>>> detectors = [cpd.CUSUM(h=5.0), cpd.BOCPD(threshold=0.3)]
>>> results = benchmark(detectors, datasets)
>>> print_summary(results)
```

---

## print_summary

`cpd.evaluation.print_summary(results)`

Print a formatted text summary of benchmark results to stdout.

**Args:**

- **results** (*list[dict]*) -- Output from [`benchmark()`](#benchmark).

---

## save_results

`cpd.evaluation.save_results(results, output_path, fmt="csv")`

Export benchmark results to a file.

**Args:**

- **results** (*list[dict]*) -- Output from [`benchmark()`](#benchmark).
- **output_path** (*str*) -- File path to write.
- **fmt** (*str*) -- Format: ``"csv"`` or ``"json"``. Default: ``"csv"``
