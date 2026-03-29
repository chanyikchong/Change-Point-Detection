"""Pre-calibrated detector and locator presets for common ARL targets.

Provides a simple API to create detectors and locators with thresholds
pre-calibrated to achieve standard ARL₀ values, without requiring the
user to run time-consuming calibration themselves.

Usage:
    from cpd import preset_detector, preset_locator

    detector = preset_detector("CUSUM", arl=500)
    detector = preset_detector("MCUSUM", arl=200, k=0.5)
    detector = preset_detector("BOCPD", arl=500)

    locator = preset_locator("LepageLocator", arl=200)

    # List available presets
    from cpd.presets import list_presets, list_locator_presets, available_arls
    print(list_presets())
    print(list_locator_presets())
    print(available_arls("CUSUM"))
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cpd.base import ChangePointLocator, OnlineDetector

_PRESET_FILE = Path(__file__).parent.parent.parent / "data" / "calibration" / "arl_presets.json"
_PRESETS: dict | None = None


def _load_presets() -> dict:
    """Load preset calibration data from JSON."""
    global _PRESETS
    if _PRESETS is not None:
        return _PRESETS

    if not _PRESET_FILE.exists():
        raise FileNotFoundError(
            f"Preset file not found: {_PRESET_FILE}. "
            "Run 'uv run python scripts/calibrate_presets.py' to generate it."
        )

    with open(_PRESET_FILE) as f:
        _PRESETS = json.load(f)
    return _PRESETS


def list_presets() -> list[str]:
    """List all detector names with pre-calibrated ARL presets."""
    data = _load_presets()
    return list(data.get("detectors", {}).keys())


def available_arls(detector_name: str) -> list[int]:
    """List available pre-calibrated ARL values for a detector."""
    data = _load_presets()
    det_data = data.get("detectors", {}).get(detector_name)
    if det_data is None:
        raise ValueError(
            f"No presets for '{detector_name}'. Available: {list_presets()}"
        )

    # CUSUM-type with allowance_values: use the first allowance for the ARL list
    if "allowance_values" in det_data:
        first_allow = next(iter(det_data["allowance_values"].values()))
        return sorted(int(k) for k in first_allow.get("arls", {}))

    return sorted(int(k) for k in det_data.get("arls", {}))


def _resolve_cusum_preset(
    det_data: dict, arl: int, extra_params: dict,
) -> tuple[str, float, dict]:
    """Resolve threshold for a CUSUM-type detector with allowance sweep.

    Returns (threshold_param, threshold_value, default_params).
    """
    allow_param = det_data["allowance_param"]  # "v" or "k"
    allow_values = det_data["allowance_values"]

    # User can specify the allowance via extra_params
    allow_val = extra_params.pop(allow_param, None)
    if allow_val is None:
        # Default to first available
        allow_val = float(next(iter(allow_values)))

    allow_key = str(float(allow_val))
    if allow_key not in allow_values:
        avail = sorted(float(k) for k in allow_values)
        raise ValueError(
            f"{allow_param}={allow_val} not calibrated. Available: {avail}"
        )

    arls = allow_values[allow_key]["arls"]
    arl_key = str(arl)
    if arl_key not in arls:
        avail = sorted(int(k) for k in arls)
        raise ValueError(
            f"ARL={arl} not calibrated for {allow_param}={allow_val}. "
            f"Available: {avail}"
        )

    cal = arls[arl_key]
    default_params = {allow_param: allow_val, **cal.get("default_params", {})}
    return cal["threshold_param"], cal["threshold_value"], default_params


def preset_detector(detector_name: str, arl: int, **extra_params: Any) -> OnlineDetector:
    """Create a detector with pre-calibrated threshold for a target ARL.

    For CUSUM-type detectors, the allowance parameter (``v`` or ``k``)
    can be specified to select a calibration tuned for that shift size.

    Args:
        detector_name: Name of the detector (e.g., "CUSUM", "MCUSUM").
        arl: Target ARL value (e.g., 50, 100, 200, 300, 500, 800, 1000).
        **extra_params: Override default parameters.  For CUSUM-type
            detectors, pass ``v=`` or ``k=`` to select the allowance
            (available: 0.1, 0.5, 1.0, 2.0).

    Returns:
        An OnlineDetector instance with the calibrated threshold.

    Example:
        >>> det = preset_detector("CUSUM", arl=500)           # default v
        >>> det = preset_detector("CUSUM", arl=500, v=1.0)    # v=1.0
        >>> det = preset_detector("MCUSUM", arl=200, k=0.5)   # k=0.5
    """
    import cpd

    data = _load_presets()
    det_data = data.get("detectors", {}).get(detector_name)
    if det_data is None:
        raise ValueError(
            f"No presets for '{detector_name}'. Available: {list_presets()}"
        )

    cls_name = det_data.get("class", detector_name)
    cls = getattr(cpd, cls_name, None)
    if cls is None:
        raise ValueError(f"Unknown detector class: {cls_name}")

    # Dispatch based on preset structure
    if "allowance_values" in det_data:
        threshold_param, threshold_value, default_params = _resolve_cusum_preset(
            det_data, arl, extra_params,
        )
    else:
        arl_key = str(arl)
        arls = det_data.get("arls", {})
        if arl_key not in arls:
            avail = sorted(int(k) for k in arls)
            raise ValueError(
                f"ARL={arl} not calibrated for '{detector_name}'. Available: {avail}"
            )
        cal = arls[arl_key]
        threshold_param = cal["threshold_param"]
        threshold_value = cal["threshold_value"]
        default_params = cal.get("default_params", {})

    params = {**default_params, threshold_param: threshold_value, **extra_params}
    return cls(**params)


# ------------------------------------------------------------------ #
#  Locator presets                                                    #
# ------------------------------------------------------------------ #

_REGRESSION_FILE = Path(__file__).parent.parent.parent / "data" / "calibration" / "locator_regression_models.json"
_REGRESSION_MODELS: dict | None = None


def _load_regression_models() -> dict | None:
    """Load regression models.  Returns None if file is missing."""
    global _REGRESSION_MODELS
    if _REGRESSION_MODELS is not None:
        return _REGRESSION_MODELS
    if not _REGRESSION_FILE.exists():
        return None
    with open(_REGRESSION_FILE) as f:
        _REGRESSION_MODELS = json.load(f)
    return _REGRESSION_MODELS


_LOCATOR_NAMES = [
    "MannWhitneyLocator",
    "MoodLocator",
    "LepageLocator",
    "GLRLocator",
]


def list_locator_presets() -> list[str]:
    """List all locator names that support ARL-based presets."""
    return list(_LOCATOR_NAMES)


def preset_locator(
    locator_name: str,
    arl: int,
    **extra_params: Any,
) -> ChangePointLocator:
    """Create a locator with a target ARL and attached threshold model.

    The locator stores ``arl``.  When ``estimate(X)`` is called,
    ``_resolve_alpha(len(X))`` predicts the adjusted alpha that achieves
    the target ARL for that specific window length, accounting for the
    max-over-splits multiple testing effect.

    If the regression model file is not available, falls back to the
    simple approximation ``alpha = 1 / arl``.

    Args:
        locator_name: Name of the locator (e.g., "LepageLocator").
        arl: Target average run length.
        **extra_params: Override default parameters (e.g., min_segment=15).

    Returns:
        A ChangePointLocator instance with threshold model attached.

    Example:
        >>> loc = preset_locator("LepageLocator", arl=200)
        >>> result = loc.estimate(data_window)
    """
    import cpd

    cls = getattr(cpd, locator_name, None)
    if cls is None:
        raise ValueError(f"Unknown locator class: {locator_name}")

    locator = cls(arl=arl, **extra_params)

    # Attach regression model if available
    models = _load_regression_models()
    if models is not None:
        loc_model = models.get("models", {}).get(locator_name)
        if loc_model is not None:
            locator._threshold_model = loc_model

    return locator
