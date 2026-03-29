"""Windowing utilities for online detection."""

from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import ArrayLike

from cpd._typing import FloatArray


class SlidingWindow:
    """Fixed-size sliding window buffer for streaming data.

    Maintains the most recent `max_size` observations.
    """

    def __init__(self, max_size: int) -> None:
        self.max_size = max_size
        self._buffer: deque[np.ndarray] = deque(maxlen=max_size)

    def append(self, x: ArrayLike) -> None:
        self._buffer.append(np.asarray(x, dtype=np.float64))

    def clear(self) -> None:
        self._buffer.clear()

    @property
    def data(self) -> FloatArray:
        if len(self._buffer) == 0:
            return np.array([], dtype=np.float64)
        return np.array(list(self._buffer))

    @property
    def is_full(self) -> bool:
        return len(self._buffer) == self.max_size

    def __len__(self) -> int:
        return len(self._buffer)


class GrowingWindow:
    """Growable buffer that accumulates all observations."""

    def __init__(self) -> None:
        self._data: list[np.ndarray] = []

    def append(self, x: ArrayLike) -> None:
        self._data.append(np.asarray(x, dtype=np.float64))

    def clear(self) -> None:
        self._data.clear()

    def reset_from(self, index: int) -> None:
        """Keep only data from index onwards."""
        self._data = self._data[index:]

    @property
    def data(self) -> FloatArray:
        if len(self._data) == 0:
            return np.array([], dtype=np.float64)
        return np.array(self._data)

    def __len__(self) -> int:
        return len(self._data)
