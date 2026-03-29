"""Shared type aliases for the CPD package."""

from __future__ import annotations

from typing import Union

import numpy as np
from numpy.typing import NDArray

# Common array types
FloatArray = NDArray[np.floating]
IntArray = NDArray[np.signedinteger]
NumberArray = Union[FloatArray, IntArray]
