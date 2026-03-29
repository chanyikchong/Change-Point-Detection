"""Turing Change Point Dataset (TCPD) loader.

Loads time series from the bundled data/tcpd/ directory (32 datasets included),
with fallback to downloading from GitHub for any missing datasets.

Reference:
    Van den Burg & Williams (2022), "An Evaluation of Change Point Detection Algorithms"
    https://github.com/alan-turing-institute/TCPD
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np


_BASE_URL = "https://raw.githubusercontent.com/alan-turing-institute/TCPD/master"
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_DATA_DIR = _PACKAGE_ROOT / "data" / "tcpd"

# Datasets bundled locally in data/tcpd/
BUNDLED_DATASETS = [
    "bank", "brent_spot", "businv", "centralia", "children_per_woman",
    "co2_canada", "construction", "debt_ireland", "gdp_argentina",
    "gdp_croatia", "gdp_iran", "gdp_japan", "global_co2", "homeruns",
    "jfk_passengers", "lga_passengers", "nile", "ozone",
    "quality_control_1", "quality_control_2", "quality_control_3",
    "quality_control_4", "quality_control_5",
    "rail_lines", "run_log", "seatbelts", "shanghai_license",
    "uk_coal_employ", "unemployment_nl", "us_population", "usd_isk",
    "well_log",
]

# All known datasets (some require external fetching, not bundled)
AVAILABLE_DATASETS = BUNDLED_DATASETS + [
    "apple", "bee_waggle_6", "bitcoin", "iceland_tourism", "measles",
    "occupancy", "ratner_stock", "robocalls", "scanline_126007", "scanline_42049",
]


def _load_local_json(path: Path) -> dict | None:
    """Load JSON from local file, return None if not found."""
    if path.exists():
        return json.loads(path.read_text())
    return None


def _download_json(url: str) -> dict:
    """Download JSON from URL."""
    with urlopen(url, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _load_annotations() -> dict:
    """Load annotations from local bundled file."""
    local = _DATA_DIR / "annotations.json"
    data = _load_local_json(local)
    if data is not None:
        return data
    # Fallback to download
    return _download_json(f"{_BASE_URL}/annotations.json")


def load_tcpd(
    name: str,
) -> dict[str, Any]:
    """Load a single dataset from the Turing Change Point Dataset.

    Loads from bundled data/tcpd/ directory first. If not found locally,
    attempts to download from GitHub.

    Args:
        name: Dataset name (e.g., "nile", "well_log", "brent_spot").
            Use list_tcpd_datasets() or list_bundled_datasets() to see options.

    Returns:
        Dict with keys:
            - "name": dataset name
            - "X": numpy array of observations, shape (n_obs,) or (n_obs, n_dim)
            - "time": list of time labels (strings or indices)
            - "annotations": dict mapping annotator_id -> list of change point indices
            - "changepoints": list of all unique change points across annotators (sorted)
            - "n_obs": number of observations
            - "n_dim": number of dimensions

    Raises:
        ValueError: If dataset name is not recognized.
        RuntimeError: If dataset cannot be loaded locally or downloaded.
    """
    if name not in AVAILABLE_DATASETS:
        raise ValueError(
            f"Unknown dataset '{name}'. Use list_tcpd_datasets() to see available names."
        )

    # Try local first
    ds = _load_local_json(_DATA_DIR / f"{name}.json")

    # Fallback to download
    if ds is None:
        try:
            ds = _download_json(f"{_BASE_URL}/datasets/{name}/{name}.json")
        except Exception as e:
            raise RuntimeError(
                f"Dataset '{name}' is not bundled locally and could not be downloaded. "
                f"Use list_bundled_datasets() to see locally available datasets. "
                f"Error: {e}"
            ) from e

    # Load annotations
    annotations = _load_annotations()

    # Parse time series
    series_data = ds.get("series", [])
    if len(series_data) == 1:
        X = np.array(series_data[0]["raw"], dtype=np.float64)
    else:
        X = np.column_stack([np.array(s["raw"], dtype=np.float64) for s in series_data])

    # Parse time
    time_info = ds.get("time", {})
    time_labels = time_info.get("raw", time_info.get("index", list(range(len(X)))))

    # Parse annotations for this dataset
    ds_annotations = annotations.get(name, {})
    all_cps: set[int] = set()
    for annotator_id, cps in ds_annotations.items():
        all_cps.update(cps)

    return {
        "name": name,
        "X": X,
        "time": time_labels,
        "annotations": ds_annotations,
        "changepoints": sorted(all_cps),
        "n_obs": int(ds.get("n_obs", len(X))),
        "n_dim": int(ds.get("n_dim", 1 if X.ndim == 1 else X.shape[1])),
    }


def load_tcpd_multiple(
    names: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load multiple TCPD datasets.

    Args:
        names: List of dataset names. If None, loads all bundled datasets.

    Returns:
        Dict mapping dataset name to dataset dict (same format as load_tcpd).
    """
    if names is None:
        names = BUNDLED_DATASETS

    datasets = {}
    for name in names:
        try:
            datasets[name] = load_tcpd(name)
        except Exception as e:
            print(f"Warning: Failed to load '{name}': {e}")

    return datasets


def list_tcpd_datasets() -> list[str]:
    """Return list of all known TCPD dataset names (bundled + remote)."""
    return list(AVAILABLE_DATASETS)


def list_bundled_datasets() -> list[str]:
    """Return list of locally bundled TCPD dataset names (no download needed)."""
    return list(BUNDLED_DATASETS)
