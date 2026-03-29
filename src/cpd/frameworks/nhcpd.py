"""Hierarchical Change Point Detection (HCPD) framework.

Extends HCDT (Alippi et al. 2017) with:
  1. Composite detection: MCUSUM (location) + DD⁺-CUSUM (scale) with OR logic
  2. Change point estimation: Lepage test scanning ALL splits for argmax
  3. Fixed-size circular buffer with prefix for efficient online operation
  4. Post-change buffer trimming and detector reinitialization

Reference:
    Chan et al., "Coupling QoS Co-Simulation with Online Adaptive
    Arrival Forecasting"

Algorithm:
    Layer 1 (Detection):  MCUSUM and DD⁺-CUSUM run simultaneously.
                          Either triggering activates Layer 2.
    Layer 2 (Validation): Lepage test on all possible splits of the buffer.
                          If max LP statistic exceeds threshold, the change
                          is confirmed and the split with max LP is the
                          estimated change point T̂.
    After confirmation:   Buffer is trimmed to B[T̂:t], detectors are
                          refitted on post-change data.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from cpd.base import (
    ChangePointLocator,
    DetectionResult,
    OnlineDetector,
)


class NHCPD(OnlineDetector):
    """Hierarchical Change Point Detection.

    Two-layer framework combining fast CUSUM-type detectors (Layer 1)
    with a hypothesis-test-based locator (Layer 2) for confirmed
    change point detection and estimation.

    Layer 1 uses OR logic: a detection alarm is raised when ANY of the
    sub-detectors triggers. Layer 2 then scans the buffer for the most
    likely change point location using the locator's test statistic.

    Parameters
    ----------
    detectors : list[OnlineDetector]
        Online detectors for Layer 1 (e.g., [MCUSUM(...), DDPlusCUSUM(...)]).
    locator : ChangePointLocator
        Change point locator for Layer 2 (e.g., LepageLocator).
    buffer_size : int
        Maximum buffer (prefix) length. The buffer stores the most recent
        observations for validation. Default 500.
    min_buffer : int
        Minimum observations in buffer before allowing detection. Default 30.
    """

    def __init__(
        self,
        detectors: list[OnlineDetector],
        locator: ChangePointLocator,
        buffer_size: int = 500,
        min_buffer: int = 30,
    ) -> None:
        super().__init__(store_history=False)
        if not detectors:
            raise ValueError("Must provide at least one detector")
        self.detectors = detectors
        self.locator = locator
        self.buffer_size = buffer_size
        self.min_buffer = min_buffer

        self._buffer: deque = deque(maxlen=buffer_size)
        self._t: int = 0
        self._fitted: bool = False

    def fit(self, X: ArrayLike) -> "NHCPD":
        """Initialize with reference data.

        Fits all sub-detectors and fills the buffer with reference data.

        Parameters
        ----------
        X : array-like
            Reference (in-control) data.

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=np.float64)
        for det in self.detectors:
            det.fit(X)

        self._buffer = deque(maxlen=self.buffer_size)
        for row in X:
            self._buffer.append(np.asarray(row, dtype=np.float64))

        self._t = 0
        self._fitted = True
        return self

    def update(self, x: ArrayLike) -> DetectionResult:
        """Process one new observation through the HCPD framework.

        1. Append x to the circular buffer.
        2. Feed x to all Layer 1 detectors.
        3. If any detector triggers (OR logic):
           a. Run the locator on the full buffer contents.
           b. If locator confirms a change at estimated position T̂:
              - Trim buffer to B[T̂:]
              - Refit all detectors on post-change data
              - Return confirmed detection with T̂
           c. If locator does not confirm: return no detection.
        4. If no detector triggers: return no detection.

        Parameters
        ----------
        x : array-like
            Single observation.

        Returns
        -------
        DetectionResult
        """
        if not self._fitted:
            raise RuntimeError("Must call fit() before update()")

        x = np.asarray(x, dtype=np.float64)
        self._buffer.append(x)
        self._t += 1

        # --- Layer 1: Detection (OR logic) ---
        any_triggered = False
        triggered_by: list[str] = []
        max_stat = 0.0

        for det in self.detectors:
            result = det.update(x)
            if result.statistic > max_stat:
                max_stat = result.statistic
            if result.is_changepoint:
                any_triggered = True
                triggered_by.append(det.__class__.__name__)

        if not any_triggered:
            return DetectionResult(
                is_changepoint=False,
                statistic=max_stat,
                time=self._t,
            )

        # --- Layer 2: Validation and change point estimation ---
        buffer_data = np.array(list(self._buffer))

        if len(buffer_data) < self.min_buffer:
            return DetectionResult(
                is_changepoint=False,
                statistic=max_stat,
                time=self._t,
                metadata={"triggered_by": triggered_by, "buffer_too_small": True},
            )

        # Run locator: scans all splits, finds argmax of test statistic
        cp_result = self.locator.estimate(buffer_data)

        if not cp_result.rejected or len(cp_result.changepoints) == 0:
            # Layer 2 does not confirm → false alarm suppressed
            return DetectionResult(
                is_changepoint=False,
                statistic=max_stat,
                time=self._t,
                metadata={"triggered_by": triggered_by, "locator_confirmed": False},
            )

        # --- Confirmed change: trim buffer and refit ---
        t_hat = cp_result.changepoints[-1]  # estimated change point in buffer

        # Trim buffer to post-change data: B ← B[T̂:]
        post_change = buffer_data[t_hat:]

        self._buffer = deque(maxlen=self.buffer_size)
        for row in post_change:
            self._buffer.append(row)

        # Refit all detectors on post-change data
        if len(post_change) >= 2:
            for det in self.detectors:
                det.fit(post_change)

        return DetectionResult(
            is_changepoint=True,
            statistic=max_stat,
            time=self._t,
            metadata={
                "triggered_by": triggered_by,
                "locator_confirmed": True,
                "estimated_changepoint": int(t_hat),
                "buffer_size_at_detection": len(buffer_data),
                "post_change_size": len(post_change),
                "locator_statistic": float(cp_result.metadata.get("max_statistic", 0)),
            },
        )

    def reset(self) -> None:
        """Reset all detectors and clear buffer."""
        for det in self.detectors:
            det.reset()
        self._buffer = deque(maxlen=self.buffer_size)
        self._t = 0

    def get_params(self) -> dict[str, Any]:
        return {
            "detectors": self.detectors,
            "locator": self.locator,
            "buffer_size": self.buffer_size,
            "min_buffer": self.min_buffer,
        }
