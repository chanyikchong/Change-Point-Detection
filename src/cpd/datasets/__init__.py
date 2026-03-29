"""Dataset loading and synthetic data generation."""

from cpd.datasets.coal_mining import load_coal_mining
from cpd.datasets.synthetic import (
    make_mean_shift,
    make_multivariate_shift,
    make_variance_shift,
)
from cpd.datasets.tcpdbench import (
    list_bundled_datasets,
    list_tcpd_datasets,
    load_tcpd,
    load_tcpd_multiple,
)
from cpd.datasets.well_log import load_well_log

__all__ = [
    "make_mean_shift",
    "make_variance_shift",
    "make_multivariate_shift",
    "load_tcpd",
    "load_tcpd_multiple",
    "list_tcpd_datasets",
    "list_bundled_datasets",
    "load_well_log",
    "load_coal_mining",
]
