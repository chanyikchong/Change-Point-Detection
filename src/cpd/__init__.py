"""CPD - Change Point Detection library.

A modular, extensible Python package for online and offline change point detection.
"""

__version__ = "0.1.0"

from cpd.base import (
    ChangePointLocator,
    ChangePointResult,
    DetectionResult,
    OfflineDetector,
    OnlineDetector,
)

from cpd.plotting import plot_detector, plot_run_length_posterior
from cpd.presets import preset_detector, preset_locator

__all__ = [
    "OnlineDetector",
    "ChangePointLocator",
    "OfflineDetector",
    "DetectionResult",
    "ChangePointResult",
    "plot_detector",
    "plot_run_length_posterior",
    "preset_detector",
    "preset_locator",
]


def _register_algorithms() -> None:
    """Lazy import of all algorithm classes into package namespace."""
    _imports = {
        "BOCPD": ("cpd.detectors.bocpd", "BOCPD"),
        "CompositeDetector": ("cpd.detectors.composite", "CompositeDetector"),
        "PerDimensionDetector": ("cpd.detectors.per_dimension", "PerDimensionDetector"),
        "CUSUM": ("cpd.detectors.cusum", "CUSUM"),
        "DDCUSUM": ("cpd.detectors.dd_cusum", "DDCUSUM"),
        "DDPlusCUSUM": ("cpd.detectors.dd_plus_cusum", "DDPlusCUSUM"),
        "IidChangePointDetector": ("cpd.detectors.iid_cpd", "IidChangePointDetector"),
        "KCD": ("cpd.detectors.kcd", "KCD"),
        "MSSAChangePointDetector": ("cpd.detectors.mssa_cpd", "MSSAChangePointDetector"),
        "SsaChangePointDetector": ("cpd.detectors.ssa_cpd", "SsaChangePointDetector"),
        "MCUSUM": ("cpd.detectors.mcusum", "MCUSUM"),
        "MWCUSUM": ("cpd.detectors.mw_cusum", "MWCUSUM"),
        "RobustCUSUM": ("cpd.detectors.robust_cusum", "RobustCUSUM"),
        "SSCUSUM": ("cpd.detectors.ss_cusum", "SSCUSUM"),
        "HCDT": ("cpd.frameworks.hcdt", "HCDT"),
        "HCPD": ("cpd.frameworks.hcpd", "HCPD"),
        "NHCPD": ("cpd.frameworks.nhcpd", "NHCPD"),
        "GLRLocator": ("cpd.locators.glr", "GLRLocator"),
        "LepageLocator": ("cpd.locators.lepage", "LepageLocator"),
        "MannWhitneyLocator": ("cpd.locators.mann_whitney", "MannWhitneyLocator"),
        "MoodLocator": ("cpd.locators.mood", "MoodLocator"),
        "MNPDetector": ("cpd.offline.mnp", "MNPDetector"),
        "WildBinarySegmentation": ("cpd.offline.wbs", "WildBinarySegmentation"),
    }
    import importlib as _il
    for _name, (_mod, _attr) in _imports.items():
        try:
            _m = _il.import_module(_mod)
            globals()[_name] = getattr(_m, _attr)
        except (ImportError, AttributeError):
            pass


_register_algorithms()
