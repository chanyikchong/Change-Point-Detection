"""Normalized Hierarchical Change Point Detection (NHCPD).

Extends HCPD with online preprocessing that transforms raw observations
into approximately i.i.d. residuals before feeding them to the detectors.

Available preprocessing modes (``preprocess`` parameter):

  ``"zscore"``
      Z-score normalization.  Subtracts the mean and divides by the
      standard deviation estimated from the warm-up data.  Effective
      when the data is i.i.d. but at an unknown scale.

  ``"ar"``
      Autoregressive residuals.  Fits an AR(p) model on the warm-up
      data (order selected by BIC), then feeds the one-step-ahead
      prediction residuals to the detectors.  Effective for data
      with trend, autocorrelation, or seasonality.

  ``"ma"``
      Moving average subtraction.  Subtracts a rolling mean with window
      size auto-detected from the dominant ACF period (or ``min_buffer``
      if no periodicity is found), then normalizes by residual std.
      Effective for slow trends.

  ``"diff"``
      Seasonal differencing.  Computes ``x_t - x_{t-p}`` where p is the
      dominant period auto-detected from the ACF of the warm-up data.
      Falls back to first-order differencing (p=1) if no periodicity
      is found.  Normalized by the residual std.  Effective for data
      with fixed-period seasonality.

  ``"detrend"``
      Linear detrend.  Fits ``x = a + b*t`` on the warm-up data and
      feeds residuals normalized by their std.  Effective for data
      with a linear trend but no seasonality.  Unlike AR, a linear
      model cannot absorb a sudden level shift, so shifts remain
      visible in the residuals.

  ``"auto"``
      Automatically selects the best mode from the warm-up data:
      periodic ACF peaks → ``"ar"``, slow ACF decay without peaks →
      ``"detrend"``, non-standard scale → ``"zscore"``,
      otherwise ``"none"``.

  ``"none"``
      No preprocessing.  Raw observations are passed directly to the
      detectors (same behaviour as plain HCPD).

After a confirmed change, the preprocessing model is refitted on the
post-change segment of the buffer.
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

_VALID_PREPROCESS = ("auto", "zscore", "ar", "ma", "diff", "detrend", "none")


class HCPD(OnlineDetector):
    """Hierarchical Change Point Detection with preprocessing.

    Parameters
    ----------
    detectors : list[OnlineDetector]
        Online detectors for Layer 1.
    locator : ChangePointLocator
        Change point locator for Layer 2.
    preprocess : str
        Preprocessing mode: ``"auto"``, ``"zscore"``, ``"ar"``, ``"ma"``,
        ``"diff"``, ``"detrend"``, or ``"none"``. Default ``"auto"``.
    buffer_size : int
        Maximum buffer length. Default 500.
    min_buffer : int
        Minimum observations before detection begins and minimum data
        required to fit the preprocessor. Default 30.
    ar_max_order : int
        Maximum AR order when ``preprocess="ar"``. Default 10.
    store_history : bool
        Store detection results for plotting. Default False.
    """

    def __init__(
        self,
        detectors: list[OnlineDetector],
        locator: ChangePointLocator,
        preprocess: str = "auto",
        buffer_size: int = 500,
        min_buffer: int = 50,
        ar_max_order: int = 10,
        store_history: bool = False,
    ) -> None:
        super().__init__(store_history=store_history)
        if not detectors:
            raise ValueError("Must provide at least one detector")
        if preprocess not in _VALID_PREPROCESS:
            raise ValueError(
                f"preprocess must be one of {_VALID_PREPROCESS}, got '{preprocess}'"
            )
        self.detectors = detectors
        self.locator = locator
        self.preprocess = preprocess
        self.buffer_size = buffer_size
        self.min_buffer = min_buffer
        self.ar_max_order = ar_max_order

        # Processed buffer (fed to locator)
        self._buffer: deque = deque(maxlen=buffer_size)
        # Raw buffer (parallel, for reconfiguration without inverse transform)
        self._raw_buffer: deque = deque(maxlen=buffer_size)
        self._t: int = 0
        self._fitted: bool = False

        # Preprocessing state
        self._prep: _Preprocessor | None = None
        self._warmup: bool = True
        self._warmup_data: list[np.ndarray] = []

    # ------------------------------------------------------------------ #
    #  OnlineDetector interface                                           #
    # ------------------------------------------------------------------ #

    def fit(self, X: ArrayLike) -> "HCPD":
        """Initialize with reference data.

        If ``len(X) >= min_buffer``, fits the preprocessor and detectors.
        Otherwise enters warm-up to collect more data.
        """
        X = np.asarray(X, dtype=np.float64)

        self._buffer = deque(maxlen=self.buffer_size)
        self._raw_buffer = deque(maxlen=self.buffer_size)
        self._t = 0
        self._warmup_data = []
        self._clear_history()

        if len(X) >= self.min_buffer:
            self._activate(X)
            self._warmup = False
        else:
            self._prep = None
            self._warmup = True
            for row in X:
                self._warmup_data.append(np.asarray(row, dtype=np.float64))

        self._fitted = True
        return self

    def update(self, x: ArrayLike) -> DetectionResult:
        """Process one new observation."""
        if not self._fitted:
            raise RuntimeError("Must call fit() before update()")

        x = np.asarray(x, dtype=np.float64)
        self._t += 1

        # --- Warm-up / re-warmup phase ---
        if self._warmup:
            self._warmup_data.append(x.copy())
            if len(self._warmup_data) >= self.min_buffer:
                self._finish_warmup()

            result = DetectionResult(
                is_changepoint=False, statistic=0.0, time=self._t,
                metadata={"warming_up": True},
            )
            self._record(result)
            return result

        # --- Normal: preprocess and detect ---
        x_proc = self._prep.transform_single(x)
        x_proc = np.atleast_1d(x_proc)
        self._buffer.append(x_proc)
        self._raw_buffer.append(x.copy())

        # Layer 1
        any_triggered = False
        triggered_by: list[str] = []
        max_stat = 0.0

        for det in self.detectors:
            det_result = det.update(x_proc)
            if det_result.statistic > max_stat:
                max_stat = det_result.statistic
            if det_result.is_changepoint:
                any_triggered = True
                triggered_by.append(det.__class__.__name__)

        if not any_triggered:
            result = DetectionResult(
                is_changepoint=False, statistic=max_stat, time=self._t,
            )
            self._record(result)
            return result

        # Layer 2
        buffer_data = np.array(list(self._buffer))

        if len(buffer_data) < self.min_buffer:
            result = DetectionResult(
                is_changepoint=False, statistic=max_stat, time=self._t,
                metadata={"triggered_by": triggered_by, "buffer_too_small": True},
            )
            self._record(result)
            return result

        cp_result = self.locator.estimate(buffer_data)

        if not cp_result.rejected or not cp_result.changepoints:
            result = DetectionResult(
                is_changepoint=False, statistic=max_stat, time=self._t,
                metadata={"triggered_by": triggered_by, "locator_confirmed": False},
            )
            self._record(result)
            return result

        # --- Confirmed change: reconfigure ---
        t_hat = cp_result.changepoints[-1]

        # Get post-change RAW data directly (no inverse transform needed)
        raw_list = list(self._raw_buffer)
        post_raw = np.array(raw_list[t_hat:])
        post_change_size = len(post_raw)

        if post_change_size >= self.min_buffer:
            # Enough data: refit immediately
            self._activate(post_raw)
        else:
            # Not enough: enter re-warmup, collect more raw data
            self._warmup = True
            self._warmup_data = [row.copy() for row in post_raw]
            self._buffer = deque(maxlen=self.buffer_size)
            self._raw_buffer = deque(maxlen=self.buffer_size)
            for det in self.detectors:
                det.reset()

        result = DetectionResult(
            is_changepoint=True, statistic=max_stat, time=self._t,
            metadata={
                "triggered_by": triggered_by,
                "locator_confirmed": True,
                "estimated_changepoint": int(t_hat),
                "buffer_size_at_detection": len(buffer_data),
                "post_change_size": post_change_size,
                "re_warmup": post_change_size < self.min_buffer,
                "preprocess": self.preprocess,
                "preprocess_params": self._prep.describe() if self._prep else {},
                "locator_statistic": float(
                    cp_result.metadata.get("max_statistic", 0)
                ),
            },
        )
        self._record(result)
        return result

    def reset(self) -> None:
        for det in self.detectors:
            det.reset()
        self._buffer = deque(maxlen=self.buffer_size)
        self._raw_buffer = deque(maxlen=self.buffer_size)
        self._t = 0
        self._prep = None
        self._warmup = True
        self._warmup_data = []
        self._clear_history()

    def get_params(self) -> dict[str, Any]:
        return {
            "detectors": self.detectors,
            "locator": self.locator,
            "preprocess": self.preprocess,
            "buffer_size": self.buffer_size,
            "min_buffer": self.min_buffer,
            "ar_max_order": self.ar_max_order,
            "store_history": self.store_history,
        }

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                   #
    # ------------------------------------------------------------------ #

    def _fit_preprocessor(self, X: np.ndarray) -> None:
        mode = self.preprocess
        if mode == "auto":
            mode = _select_auto_mode(X, self.ar_max_order)
        if mode == "zscore":
            self._prep = _ZScorePreprocessor()
        elif mode == "ar":
            self._prep = _ARPreprocessor(max_order=self.ar_max_order)
        elif mode == "ma":
            self._prep = _MAPreprocessor()
        elif mode == "diff":
            self._prep = _DiffPreprocessor()
        elif mode == "detrend":
            self._prep = _DetrendPreprocessor()
        else:
            self._prep = _NoopPreprocessor()
        self._prep.fit(X)

    def _activate(self, X_raw: np.ndarray) -> None:
        """Fit preprocessor and detectors on raw data, fill both buffers."""
        self._fit_preprocessor(X_raw)
        X_proc = self._prep.transform_batch(X_raw)

        if X_proc.ndim == 1:
            X_proc = X_proc.reshape(-1, 1)
        if X_raw.ndim == 1:
            X_raw = X_raw.reshape(-1, 1)

        for det in self.detectors:
            det.fit(X_proc)

        self._buffer = deque(maxlen=self.buffer_size)
        self._raw_buffer = deque(maxlen=self.buffer_size)
        for proc_row, raw_row in zip(X_proc, X_raw):
            self._buffer.append(proc_row)
            self._raw_buffer.append(raw_row)

    def _finish_warmup(self) -> None:
        warmup_arr = np.array(self._warmup_data)
        self._activate(warmup_arr)
        self._warmup = False
        self._warmup_data = []


# ====================================================================== #
#  Preprocessor implementations                                          #
# ====================================================================== #


class _Preprocessor:
    """Base interface for preprocessing strategies."""

    def fit(self, X: np.ndarray) -> None:
        raise NotImplementedError

    def transform_single(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def transform_batch(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def inverse_single(self, x_proc: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def inverse_batch(self, X_proc: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def describe(self) -> dict:
        raise NotImplementedError


class _NoopPreprocessor(_Preprocessor):
    """Pass-through (no preprocessing)."""

    def fit(self, X: np.ndarray) -> None:
        pass

    def transform_single(self, x: np.ndarray) -> np.ndarray:
        return x

    def transform_batch(self, X: np.ndarray) -> np.ndarray:
        return X.copy()

    def inverse_single(self, x_proc: np.ndarray) -> np.ndarray:
        return x_proc

    def inverse_batch(self, X_proc: np.ndarray) -> np.ndarray:
        return X_proc.copy()

    def describe(self) -> dict:
        return {"type": "none"}


class _ZScorePreprocessor(_Preprocessor):
    """Z-score normalization: (x - mu) / sigma."""

    def __init__(self) -> None:
        self._mu: np.ndarray | None = None
        self._sigma: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> None:
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self._mu = np.mean(X, axis=0)
        self._sigma = np.std(X, axis=0, ddof=1)
        self._sigma = np.where(self._sigma < 1e-10, 1.0, self._sigma)

    def transform_single(self, x: np.ndarray) -> np.ndarray:
        mu = self._mu.item() if self._mu.size == 1 else self._mu.ravel()
        sig = self._sigma.item() if self._sigma.size == 1 else self._sigma.ravel()
        return (x - mu) / sig

    def transform_batch(self, X: np.ndarray) -> np.ndarray:
        if X.ndim == 1:
            return (X - self._mu.ravel()) / self._sigma.ravel()
        return (X - self._mu) / self._sigma

    def inverse_single(self, x_proc: np.ndarray) -> np.ndarray:
        mu = self._mu.item() if self._mu.size == 1 else self._mu.ravel()
        sig = self._sigma.item() if self._sigma.size == 1 else self._sigma.ravel()
        return x_proc * sig + mu

    def inverse_batch(self, X_proc: np.ndarray) -> np.ndarray:
        if X_proc.ndim == 1:
            return X_proc * self._sigma.ravel() + self._mu.ravel()
        return X_proc * self._sigma + self._mu

    def describe(self) -> dict:
        return {
            "type": "zscore",
            "mu": self._mu.tolist(),
            "sigma": self._sigma.tolist(),
        }


class _DetrendPreprocessor(_Preprocessor):
    """Linear detrend: fit x = a + b*t, feed normalized residuals.

    Unlike AR, a linear model cannot absorb a sudden level shift,
    so shifts remain visible as sustained offsets in the residuals.
    """

    def __init__(self) -> None:
        self._ndim: int = 1
        self._slopes: list[float] = []
        self._intercepts: list[float] = []
        self._sigmas: list[float] = []
        self._counters: list[int] = []  # current t for each dimension

    def fit(self, X: np.ndarray) -> None:
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self._ndim = X.shape[1]
        n = len(X)
        t = np.arange(n, dtype=float)
        self._slopes = []
        self._intercepts = []
        self._sigmas = []
        self._counters = []

        for d in range(self._ndim):
            col = X[:, d]
            # Fit linear: col = intercept + slope * t
            coeffs = np.polyfit(t, col, 1)
            slope, intercept = float(coeffs[0]), float(coeffs[1])
            residuals = col - (intercept + slope * t)
            sigma = float(np.std(residuals, ddof=2)) if n > 2 else 1.0
            if sigma < 1e-10:
                sigma = 1.0
            self._slopes.append(slope)
            self._intercepts.append(intercept)
            self._sigmas.append(sigma)
            self._counters.append(n)  # next observation is at t=n

    def transform_single(self, x: np.ndarray) -> np.ndarray:
        x_flat = np.atleast_1d(x)
        out = np.empty(self._ndim)
        for d in range(self._ndim):
            val = float(x_flat[d] if self._ndim > 1 else x_flat[0])
            t = self._counters[d]
            predicted = self._intercepts[d] + self._slopes[d] * t
            out[d] = (val - predicted) / self._sigmas[d]
            self._counters[d] = t + 1
        if self._ndim == 1:
            return out[0]
        return out

    def transform_batch(self, X: np.ndarray) -> np.ndarray:
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        out = np.empty_like(X)
        for d in range(self._ndim):
            for i in range(len(X)):
                t = i  # batch starts at t=0
                predicted = self._intercepts[d] + self._slopes[d] * t
                out[i, d] = (X[i, d] - predicted) / self._sigmas[d]
            self._counters[d] = len(X)
        if self._ndim == 1:
            return out.ravel()
        return out

    def inverse_single(self, x_proc: np.ndarray) -> np.ndarray:
        x_flat = np.atleast_1d(x_proc)
        out = np.empty(self._ndim)
        for d in range(self._ndim):
            val = float(x_flat[d] if self._ndim > 1 else x_flat[0])
            # Use the counter BEFORE increment (the transform incremented it)
            t = self._counters[d] - 1
            predicted = self._intercepts[d] + self._slopes[d] * t
            out[d] = val * self._sigmas[d] + predicted
        if self._ndim == 1:
            return out[0]
        return out

    def inverse_batch(self, X_proc: np.ndarray) -> np.ndarray:
        if X_proc.ndim == 1:
            X_proc = X_proc.reshape(-1, 1)
        out = np.empty_like(X_proc)
        for d in range(self._ndim):
            for i in range(len(X_proc)):
                predicted = self._intercepts[d] + self._slopes[d] * i
                out[i, d] = X_proc[i, d] * self._sigmas[d] + predicted
            self._counters[d] = len(X_proc)
        if self._ndim == 1:
            return out.ravel()
        return out

    def describe(self) -> dict:
        return {
            "type": "detrend",
            "slopes": self._slopes,
            "intercepts": self._intercepts,
            "sigmas": self._sigmas,
        }


class _ARPreprocessor(_Preprocessor):
    """AR(p) model residuals with BIC order selection.

    Fits an autoregressive model on the training data, then outputs
    one-step-ahead prediction residuals, normalized by the residual std.

    For multivariate data, a separate AR model is fitted per dimension.
    """

    def __init__(self, max_order: int = 10) -> None:
        self.max_order = max_order
        self._models: list[_ARModel] = []
        self._ndim: int = 1

    def fit(self, X: np.ndarray) -> None:
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self._ndim = X.shape[1]
        self._models = []
        for d in range(self._ndim):
            m = _ARModel(max_order=self.max_order)
            m.fit(X[:, d])
            self._models.append(m)

    def transform_single(self, x: np.ndarray) -> np.ndarray:
        x_flat = np.atleast_1d(x)
        residuals = np.empty(self._ndim)
        for d in range(self._ndim):
            val = x_flat[d] if self._ndim > 1 else x_flat[0]
            residuals[d] = self._models[d].residual(val)
        if self._ndim == 1:
            return residuals[0]
        return residuals

    def transform_batch(self, X: np.ndarray) -> np.ndarray:
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        out = np.empty_like(X)
        for d in range(self._ndim):
            m = self._models[d]
            m.reset_history()
            for i in range(len(X)):
                if len(m._history) < m.order:
                    # Not enough history yet — residual is just (x - intercept) / std
                    m._history.append(X[i, d])
                    out[i, d] = (X[i, d] - m.intercept) / m.residual_std
                else:
                    out[i, d] = m.residual(X[i, d])
        if self._ndim == 1:
            return out.ravel()
        return out

    def inverse_single(self, x_proc: np.ndarray) -> np.ndarray:
        # AR residual inversion is approximate (we lost the prediction)
        # Use stored prediction from last transform_single call
        x_flat = np.atleast_1d(x_proc)
        raw = np.empty(self._ndim)
        for d in range(self._ndim):
            val = x_flat[d] if self._ndim > 1 else x_flat[0]
            raw[d] = self._models[d].inverse_residual(val)
        if self._ndim == 1:
            return raw[0]
        return raw

    def inverse_batch(self, X_proc: np.ndarray) -> np.ndarray:
        if X_proc.ndim == 1:
            X_proc = X_proc.reshape(-1, 1)
        out = np.empty_like(X_proc)
        for d in range(self._ndim):
            m = self._models[d]
            m.reset_history()
            for i in range(len(X_proc)):
                if len(m._history) < m.order:
                    # Approximate inverse for initial values
                    raw = X_proc[i, d] * m.residual_std + m.intercept
                    m._history.append(raw)
                    out[i, d] = raw
                else:
                    out[i, d] = m.inverse_residual(X_proc[i, d])
        if self._ndim == 1:
            return out.ravel()
        return out

    def describe(self) -> dict:
        return {
            "type": "ar",
            "orders": [m.order for m in self._models],
            "residual_stds": [m.residual_std for m in self._models],
        }


class _ARModel:
    """Univariate AR(p) model with BIC order selection."""

    def __init__(self, max_order: int = 10) -> None:
        self.max_order = max_order
        self.order: int = 0
        self.coeffs: np.ndarray = np.array([])
        self.intercept: float = 0.0
        self.residual_std: float = 1.0
        self._history: list[float] = []
        self._last_pred: float = 0.0

    def fit(self, x: np.ndarray) -> None:
        """Fit AR model, selecting order by BIC."""
        n = len(x)
        max_p = min(self.max_order, n // 3)

        best_bic = np.inf
        best_order = 0
        best_coeffs = np.array([])
        best_intercept = float(np.mean(x))
        best_res_std = float(np.std(x, ddof=1)) or 1.0

        for p in range(1, max_p + 1):
            # Build design matrix
            X_des = np.column_stack([x[p - i - 1: n - i - 1] for i in range(p)])
            y = x[p:]

            # Solve least squares with intercept
            X_aug = np.column_stack([np.ones(len(y)), X_des])
            try:
                beta, res, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)
            except np.linalg.LinAlgError:
                continue

            y_pred = X_aug @ beta
            residuals = y - y_pred
            sse = float(np.sum(residuals ** 2))
            n_eff = len(y)
            if n_eff <= p + 1:
                continue

            sigma2 = sse / n_eff
            if sigma2 <= 0:
                continue

            bic = n_eff * np.log(sigma2) + (p + 1) * np.log(n_eff)

            if bic < best_bic:
                best_bic = bic
                best_order = p
                best_intercept = beta[0]
                best_coeffs = beta[1:]
                best_res_std = float(np.sqrt(sigma2)) or 1.0

        self.order = best_order
        self.coeffs = best_coeffs
        self.intercept = best_intercept
        self.residual_std = best_res_std
        self._history = list(x[-(best_order + 1):]) if best_order > 0 else [x[-1]]

    def predict(self) -> float:
        """One-step-ahead prediction from recent history."""
        if self.order == 0:
            return self.intercept
        recent = self._history[-self.order:]
        return self.intercept + float(np.dot(self.coeffs, recent[::-1]))

    def residual(self, x_new: float) -> float:
        """Compute normalized residual for a new observation and update history."""
        pred = self.predict()
        self._last_pred = pred
        self._history.append(x_new)
        # Keep history bounded
        if len(self._history) > self.order + 10:
            self._history = self._history[-(self.order + 1):]
        return (x_new - pred) / self.residual_std

    def inverse_residual(self, r: float) -> float:
        """Reconstruct raw value from a normalized residual."""
        pred = self.predict()
        x_raw = r * self.residual_std + pred
        self._history.append(x_raw)
        if len(self._history) > self.order + 10:
            self._history = self._history[-(self.order + 1):]
        return x_raw

    def reset_history(self) -> None:
        """Clear history (used before batch transform)."""
        self._history = []


# ---------------------------------------------------------------------- #
#  Shared helper: auto-detect dominant period from ACF                   #
# ---------------------------------------------------------------------- #


def _has_autocorrelation(x: np.ndarray, threshold: float = 0.3) -> bool:
    """Check if any ACF value at lags 1..n//3 exceeds the threshold."""
    n = len(x)
    max_lag = min(n // 3, 100)
    if max_lag < 2:
        return False

    x_c = x - np.mean(x)
    var = np.dot(x_c, x_c)
    if var < 1e-15:
        return False

    acf = np.correlate(x_c, x_c, mode="full")
    acf = acf[n - 1: n - 1 + max_lag + 1] / var  # lags 0..max_lag

    return bool(np.any(np.abs(acf[1:]) > threshold))


def _needs_scaling(X: np.ndarray) -> bool:
    """Check if the data has non-standard scale (mean far from 0 or std far from 1)."""
    if X.ndim == 1:
        mu, sigma = np.mean(X), np.std(X, ddof=1)
        return abs(mu) > 0.5 or abs(sigma - 1.0) > 0.3
    # Multivariate: check each dimension
    for d in range(X.shape[1]):
        mu, sigma = np.mean(X[:, d]), np.std(X[:, d], ddof=1)
        if abs(mu) > 0.5 or abs(sigma - 1.0) > 0.3:
            return True
    return False


def _has_periodicity(x: np.ndarray) -> bool:
    """Check if the ACF shows periodic structure (not just slow monotonic decay).

    Detects periodicity by looking for the ACF crossing below zero and then
    rising — a signature of oscillatory behaviour, even if the full period
    is beyond the max lag.
    """
    n = len(x)
    max_lag = min(n // 2, 200)
    if max_lag < 4:
        return False

    x_c = x - np.mean(x)
    var = np.dot(x_c, x_c)
    if var < 1e-15:
        return False

    acf = np.correlate(x_c, x_c, mode="full")
    acf = acf[n - 1: n - 1 + max_lag + 1] / var

    # Periodic signal: ACF crosses below zero then rises back
    crossed_zero = False
    for lag in range(1, len(acf) - 1):
        if acf[lag] < 0:
            crossed_zero = True
        if crossed_zero and acf[lag] > acf[lag - 1] and acf[lag] > 0.2:
            return True
    return False


def _select_auto_mode(X: np.ndarray, ar_max_order: int) -> str:
    """Select preprocessing mode based on data properties.

    - Periodic ACF peaks → ``"ar"`` (handles seasonality)
    - Autocorrelation without periodicity → ``"detrend"`` (handles trend)
    - No autocorrelation, non-standard scale → ``"zscore"``
    - No autocorrelation, standard scale → ``"none"``
    """
    if X.ndim == 1:
        has_ac = _has_autocorrelation(X)
        has_per = _has_periodicity(X) if has_ac else False
    else:
        has_ac = any(_has_autocorrelation(X[:, d]) for d in range(X.shape[1]))
        has_per = any(_has_periodicity(X[:, d]) for d in range(X.shape[1])) if has_ac else False

    if has_ac:
        return "ar" if has_per else "detrend"
    if _needs_scaling(X):
        return "zscore"
    return "none"


def _detect_period(x: np.ndarray, max_lag: int | None = None) -> int:
    """Estimate the dominant period from the autocorrelation function.

    Returns the lag of the first ACF peak after lag 0.
    Returns 1 (first-order differencing) if no clear periodicity is found.
    """
    n = len(x)
    if max_lag is None:
        max_lag = min(n // 2, 200)
    if max_lag < 3:
        return 1

    x_centered = x - np.mean(x)
    var = np.dot(x_centered, x_centered)
    if var < 1e-15:
        return 1

    acf = np.correlate(x_centered, x_centered, mode="full")
    acf = acf[n - 1:n - 1 + max_lag + 1] / var  # lags 0..max_lag

    # Find first peak after lag 1: where acf goes from increasing to decreasing
    for lag in range(2, len(acf) - 1):
        if acf[lag] > acf[lag - 1] and acf[lag] > acf[lag + 1] and acf[lag] > 0.1:
            return lag

    return 1  # no periodicity found


# ---------------------------------------------------------------------- #
#  Moving Average preprocessor                                           #
# ---------------------------------------------------------------------- #


class _MAPreprocessor(_Preprocessor):
    """Moving average subtraction: x'_t = (x_t - MA_t) / sigma.

    The MA window is set to the dominant ACF period of the training data.
    """

    def __init__(self) -> None:
        self._window: int = 1
        self._sigma: float = 1.0
        self._mu: float = 0.0
        self._history: list[float] = []
        self._ndim: int = 1
        # Per-dimension state for multivariate
        self._windows: list[int] = []
        self._sigmas: list[float] = []
        self._mus: list[float] = []
        self._histories: list[list[float]] = []

    def fit(self, X: np.ndarray) -> None:
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self._ndim = X.shape[1]
        self._windows = []
        self._sigmas = []
        self._mus = []
        self._histories = []

        for d in range(self._ndim):
            col = X[:, d]
            w = _detect_period(col)
            if w < 2:
                w = min(len(col), 20)  # default window if no period found
            mu = float(np.mean(col))
            # Compute MA residuals
            residuals = []
            for i in range(len(col)):
                start = max(0, i - w)
                ma = np.mean(col[start:i]) if i > 0 else mu
                residuals.append(col[i] - ma)
            sigma = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 1.0
            if sigma < 1e-10:
                sigma = 1.0

            self._windows.append(w)
            self._sigmas.append(sigma)
            self._mus.append(mu)
            self._histories.append(list(col[-w:]))

    def transform_single(self, x: np.ndarray) -> np.ndarray:
        x_flat = np.atleast_1d(x)
        out = np.empty(self._ndim)
        for d in range(self._ndim):
            val = float(x_flat[d] if self._ndim > 1 else x_flat[0])
            hist = self._histories[d]
            ma = np.mean(hist[-self._windows[d]:]) if hist else self._mus[d]
            out[d] = (val - ma) / self._sigmas[d]
            hist.append(val)
            if len(hist) > self._windows[d] + 10:
                self._histories[d] = hist[-self._windows[d]:]
        if self._ndim == 1:
            return out[0]
        return out

    def transform_batch(self, X: np.ndarray) -> np.ndarray:
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        out = np.empty_like(X)
        for d in range(self._ndim):
            hist: list[float] = []
            w = self._windows[d]
            for i in range(len(X)):
                val = float(X[i, d])
                ma = np.mean(hist[-w:]) if hist else self._mus[d]
                out[i, d] = (val - ma) / self._sigmas[d]
                hist.append(val)
            self._histories[d] = hist[-w:]
        if self._ndim == 1:
            return out.ravel()
        return out

    def inverse_single(self, x_proc: np.ndarray) -> np.ndarray:
        x_flat = np.atleast_1d(x_proc)
        out = np.empty(self._ndim)
        for d in range(self._ndim):
            val = float(x_flat[d] if self._ndim > 1 else x_flat[0])
            hist = self._histories[d]
            ma = np.mean(hist[-self._windows[d]:]) if hist else self._mus[d]
            raw = val * self._sigmas[d] + ma
            out[d] = raw
            hist.append(raw)
            if len(hist) > self._windows[d] + 10:
                self._histories[d] = hist[-self._windows[d]:]
        if self._ndim == 1:
            return out[0]
        return out

    def inverse_batch(self, X_proc: np.ndarray) -> np.ndarray:
        if X_proc.ndim == 1:
            X_proc = X_proc.reshape(-1, 1)
        out = np.empty_like(X_proc)
        for d in range(self._ndim):
            hist: list[float] = []
            w = self._windows[d]
            for i in range(len(X_proc)):
                val = float(X_proc[i, d])
                ma = np.mean(hist[-w:]) if hist else self._mus[d]
                raw = val * self._sigmas[d] + ma
                out[i, d] = raw
                hist.append(raw)
            self._histories[d] = hist[-w:]
        if self._ndim == 1:
            return out.ravel()
        return out

    def describe(self) -> dict:
        return {
            "type": "ma",
            "windows": self._windows,
            "sigmas": self._sigmas,
        }


# ---------------------------------------------------------------------- #
#  Seasonal differencing preprocessor                                    #
# ---------------------------------------------------------------------- #


class _DiffPreprocessor(_Preprocessor):
    """Seasonal differencing: x'_t = (x_t - x_{t-p}) / sigma.

    The period p is auto-detected from the ACF.  Falls back to p=1
    (first-order differencing) if no periodicity is found.
    """

    def __init__(self) -> None:
        self._ndim: int = 1
        self._periods: list[int] = []
        self._sigmas: list[float] = []
        self._histories: list[list[float]] = []

    def fit(self, X: np.ndarray) -> None:
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self._ndim = X.shape[1]
        self._periods = []
        self._sigmas = []
        self._histories = []

        for d in range(self._ndim):
            col = X[:, d]
            p = _detect_period(col)
            # Compute differenced series
            diffs = col[p:] - col[:-p]
            sigma = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 1.0
            if sigma < 1e-10:
                sigma = 1.0
            self._periods.append(p)
            self._sigmas.append(sigma)
            self._histories.append(list(col[-p:]))

    def transform_single(self, x: np.ndarray) -> np.ndarray:
        x_flat = np.atleast_1d(x)
        out = np.empty(self._ndim)
        for d in range(self._ndim):
            val = float(x_flat[d] if self._ndim > 1 else x_flat[0])
            p = self._periods[d]
            hist = self._histories[d]
            lagged = hist[-p] if len(hist) >= p else val
            out[d] = (val - lagged) / self._sigmas[d]
            hist.append(val)
            if len(hist) > p + 10:
                self._histories[d] = hist[-p:]
        if self._ndim == 1:
            return out[0]
        return out

    def transform_batch(self, X: np.ndarray) -> np.ndarray:
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        out = np.empty_like(X)
        for d in range(self._ndim):
            p = self._periods[d]
            hist: list[float] = []
            for i in range(len(X)):
                val = float(X[i, d])
                lagged = hist[-p] if len(hist) >= p else val
                out[i, d] = (val - lagged) / self._sigmas[d]
                hist.append(val)
            self._histories[d] = hist[-p:]
        if self._ndim == 1:
            return out.ravel()
        return out

    def inverse_single(self, x_proc: np.ndarray) -> np.ndarray:
        x_flat = np.atleast_1d(x_proc)
        out = np.empty(self._ndim)
        for d in range(self._ndim):
            val = float(x_flat[d] if self._ndim > 1 else x_flat[0])
            p = self._periods[d]
            hist = self._histories[d]
            lagged = hist[-p] if len(hist) >= p else 0.0
            raw = val * self._sigmas[d] + lagged
            out[d] = raw
            hist.append(raw)
            if len(hist) > p + 10:
                self._histories[d] = hist[-p:]
        if self._ndim == 1:
            return out[0]
        return out

    def inverse_batch(self, X_proc: np.ndarray) -> np.ndarray:
        if X_proc.ndim == 1:
            X_proc = X_proc.reshape(-1, 1)
        out = np.empty_like(X_proc)
        for d in range(self._ndim):
            p = self._periods[d]
            hist: list[float] = []
            for i in range(len(X_proc)):
                val = float(X_proc[i, d])
                lagged = hist[-p] if len(hist) >= p else 0.0
                raw = val * self._sigmas[d] + lagged
                out[i, d] = raw
                hist.append(raw)
            self._histories[d] = hist[-p:]
        if self._ndim == 1:
            return out.ravel()
        return out

    def describe(self) -> dict:
        return {
            "type": "diff",
            "periods": self._periods,
            "sigmas": self._sigmas,
        }
