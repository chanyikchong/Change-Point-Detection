"""Well-log dataset loader.

The well-log dataset consists of 675 nuclear magnetic resonance measurements
taken during the drilling of a well. Bundled in data/tcpd/well_log.json.

Reference:
    O'Ruanaidh & Fitzgerald (1996), "Numerical Bayesian Methods Applied to Signal Processing"
"""

from __future__ import annotations

from typing import Any


def load_well_log() -> dict[str, Any]:
    """Load the well-log dataset from bundled TCPD data.

    Returns:
        Dict with keys:
            - "X": numpy array of shape (675,)
            - "changepoints": annotated change points (union across annotators)
            - "n_obs": number of observations
            - "description": dataset description
    """
    from cpd.datasets.tcpdbench import load_tcpd

    data = load_tcpd("well_log")
    return {
        "X": data["X"],
        "changepoints": data["changepoints"],
        "n_obs": data["n_obs"],
        "description": "Well-log NMR measurements (TCPD, 675 observations)",
    }
