"""UK Coal Mining Disasters dataset.

Annual counts of coal mining disasters in the UK from 1851 to 1962.
A classic dataset for Bayesian changepoint detection, with a known
change around 1890 due to the Coal Mines Regulation Act of 1887.

Reference:
    Jarrett (1979), "A note on the intervals between coal-mining disasters"
    Carlin, Gelfand & Smith (1992), "Hierarchical Bayesian analysis of changepoint problems"
"""

from __future__ import annotations

from typing import Any

import numpy as np


# Source: Jarrett (1979), years 1851-1962
_YEARS = list(range(1851, 1963))
_COUNTS = [
    4, 5, 4, 1, 0, 4, 3, 4, 0, 6,  # 1851-1860
    3, 3, 4, 0, 2, 6, 3, 3, 5, 4,  # 1861-1870
    5, 3, 1, 4, 4, 1, 5, 5, 3, 4,  # 1871-1880
    2, 5, 2, 2, 3, 4, 2, 1, 3, 2,  # 1881-1890
    2, 1, 1, 1, 1, 3, 0, 0, 1, 0,  # 1891-1900
    1, 1, 3, 1, 0, 3, 2, 2, 0, 1,  # 1901-1910
    1, 1, 0, 1, 3, 1, 0, 1, 2, 0,  # 1911-1920
    0, 0, 1, 0, 0, 3, 1, 0, 0, 0,  # 1921-1930
    1, 0, 0, 3, 1, 1, 0, 1, 0, 1,  # 1931-1940
    0, 0, 1, 1, 0, 3, 0, 0, 0, 1,  # 1941-1950
    0, 0, 0, 1, 0, 0, 0, 0, 0, 1,  # 1951-1960
    0, 1,                            # 1961-1962
]


def load_coal_mining() -> dict[str, Any]:
    """Load the UK coal mining disasters dataset.

    Returns:
        Dict with keys:
            - "X": numpy array of annual disaster counts, shape (112,)
            - "years": list of years (1851-1962)
            - "changepoints": list with approximate change point [40] (year ~1891)
            - "n_obs": 112
            - "description": dataset description
    """
    X = np.array(_COUNTS, dtype=np.float64)

    return {
        "X": X,
        "years": _YEARS,
        "changepoints": [40],  # ~1891, after Coal Mines Regulation Act 1887
        "n_obs": len(X),
        "description": (
            "UK coal mining disasters per year (1851-1962). "
            "Known change around 1890 due to Coal Mines Regulation Act of 1887."
        ),
    }
