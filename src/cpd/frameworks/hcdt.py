"""Hierarchical Change Detection Test (HCDT) framework.

Combines an online CUSUM-type detector with a change point locator.
The detector monitors the stream; when it triggers, the locator performs
a hypothesis test to confirm and locate the change point.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from cpd.base import (
    ChangePointLocator,
    DetectionResult,
    OnlineDetector,
)
from cpd.preprocessing.windowing import GrowingWindow


class HCDT(OnlineDetector):
    """Hierarchical Change Detection Test.

    Composes an OnlineDetector (first layer) with a ChangePointLocator (second layer).
    The detector monitors the stream continuously. When it signals a potential change,
    the locator performs a hypothesis test on the accumulated data to confirm the change
    and estimate its location. If confirmed, the detector is reconfigured with post-change
    data as the new reference.

    Reference:
        Alippi et al. (2017), "Hierarchical Change-Detection Tests"

    Args:
        detector: An online change detector (e.g., CUSUM, MCUSUM).
        locator: A change point locator (e.g., LepageLocator, GLRLocator).
        min_window: Minimum observations before allowing detection.
    """

    def __init__(
        self,
        detector: OnlineDetector,
        locator: ChangePointLocator,
        min_window: int = 20,
    ) -> None:
        super().__init__(store_history=False)
        self.detector = detector
        self.locator = locator
        self.min_window = min_window

        self._window = GrowingWindow()
        self._time: int = 0
        self._fitted: bool = False
        self._reference_size: int = 0

    def fit(self, X: ArrayLike) -> "HCDT":
        """Initialize with reference data.

        Fits the underlying detector and stores reference data in the window.

        Args:
            X: Reference (in-control) data.

        Returns:
            self
        """
        X = np.asarray(X, dtype=np.float64)
        self.detector.fit(X)
        self._window = GrowingWindow()
        for row in X:
            self._window.append(row)
        self._reference_size = len(X)
        self._time = 0
        self._fitted = True
        return self

    def update(self, x: ArrayLike) -> DetectionResult:
        """Process one new observation through the hierarchical framework.

        1. Feed observation to the detector.
        2. If detector triggers, invoke the locator on the accumulated window.
        3. If locator confirms a change at position t_hat:
           - Reset window to post-change data
           - Refit detector with new reference
           - Return confirmed detection
        4. Otherwise, return no detection.

        Args:
            x: Single observation.

        Returns:
            DetectionResult with confirmed change point info.
        """
        if not self._fitted:
            raise RuntimeError("Must call fit() before update()")

        x = np.asarray(x, dtype=np.float64)
        self._window.append(x)
        self._time += 1

        # Layer 1: detector check
        det_result = self.detector.update(x)

        if not det_result.is_changepoint:
            return DetectionResult(
                is_changepoint=False,
                statistic=det_result.statistic,
                time=self._time,
                threshold=det_result.threshold,
            )

        # Layer 2: locator confirmation
        window_data = self._window.data
        if len(window_data) < self.min_window:
            return DetectionResult(
                is_changepoint=False,
                statistic=det_result.statistic,
                time=self._time,
                threshold=det_result.threshold,
                metadata={"detector_triggered": True, "window_too_small": True},
            )

        cp_result = self.locator.estimate(window_data)

        if cp_result.rejected and len(cp_result.changepoints) > 0:
            # Confirmed change: take the last detected change point
            t_hat = cp_result.changepoints[-1]

            # Reconfigure: use post-change data as new reference
            new_reference = window_data[t_hat:]
            if len(new_reference) >= 2:
                self._window = GrowingWindow()
                for row in new_reference:
                    self._window.append(row)
                self._reference_size = len(new_reference)
                self.detector.fit(new_reference)
            else:
                self.detector.reset()

            return DetectionResult(
                is_changepoint=True,
                statistic=det_result.statistic,
                time=self._time,
                threshold=det_result.threshold,
                metadata={
                    "estimated_changepoint": t_hat,
                    "locator_statistics": cp_result.statistics,
                    "window_size": len(window_data),
                },
            )

        # Detector triggered but locator did not confirm
        return DetectionResult(
            is_changepoint=False,
            statistic=det_result.statistic,
            time=self._time,
            threshold=det_result.threshold,
            metadata={"detector_triggered": True, "locator_rejected": True},
        )

    def reset(self) -> None:
        """Reset both detector and window state."""
        self.detector.reset()
        self._window = GrowingWindow()
        self._time = 0

    def get_params(self) -> dict[str, Any]:
        return {
            "detector": self.detector,
            "locator": self.locator,
            "min_window": self.min_window,
        }
