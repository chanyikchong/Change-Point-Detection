"""Multivariate Singular Spectrum Analysis Change Point Detector (mSSA-CPD).

Detects change points by monitoring departures from the pre-change
subspace estimated via multivariate SSA. Uses CUSUM on the subspace
detection score for sequential testing.

Algorithm:
    Step 1: Construct stacked Page matrix from reference data.
    Step 2: SVD to estimate pre-change subspace U_0 and its complement U_perp.
    Step 3: For each new observation, compute detection score:
            D(t) = ||U_perp^T X(t-L+1:t)||_F^2 - c
    Step 4: CUSUM test: y(t) = max(y(t-1) + D(t), 0); alarm when y(t) >= h.

Reference:
    Tsay & Kannan (2021), "Change Point Detection via Multivariate Singular
    Spectrum Analysis", NeurIPS 2021.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import ArrayLike

from cpd.base import DetectionResult, OnlineDetector


class MSSAChangePointDetector(OnlineDetector):
    """Online change point detection via multivariate SSA.

    Estimates a low-rank subspace from reference data using SVD of the
    stacked Page matrix, then monitors the projection of new L-lagged
    observation matrices onto the orthogonal complement. A CUSUM
    statistic accumulates deviations to detect distributional shifts.

    Supports both univariate (N=1) and multivariate (N>1) time series.

    Parameters
    ----------
    lag : int or None
        Lag parameter L for Page matrix construction. If None, set to
        sqrt(T0) during fit. Must satisfy 2 < L < T0/2. Default None.
    rank : int or None
        Number of signal singular vectors k to retain. If None,
        estimated from data using explained variance >= 90%. Default None.
    h : float
        CUSUM threshold. Alarm when y(t) >= h. Default 50.0.
    c : float or None
        Shift-down constant for detection score. If None, calibrated from
        reference data so that E[D(t)|H0] < 0. Default None.
    """

    def __init__(
        self,
        lag: int | None = None,
        rank: int | None = None,
        h: float = 50.0,
        c: float | None = None,
    ) -> None:
        self.lag = lag
        self.rank = rank
        self.h = h
        self.c = c

        # Internal state
        self._U_perp: np.ndarray | None = None  # (L, L-k) orthogonal complement basis
        self._L: int = 0
        self._k: int = 0
        self._c: float = 0.0
        self._n_features: int = 1
        self._history: deque = deque()
        self._cusum: float = 0.0
        self._t: int = 0
        self._fitted: bool = False

    def fit(self, X: ArrayLike) -> "MSSAChangePointDetector":
        """Estimate pre-change subspace from reference data.

        Constructs the stacked Page matrix, computes SVD, and determines
        signal subspace U_0 and orthogonal complement U_perp.

        Parameters
        ----------
        X : array-like, shape (T0,) or (T0, N)
            Reference data. T0 observations, N channels.

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        T0, N = X.shape
        self._n_features = N

        # Determine lag L
        if self.lag is not None:
            L = self.lag
        else:
            L = max(3, min(int(np.sqrt(T0)), T0 // 3))
        self._L = L

        # Construct stacked Page matrix: Z_X = [Z^(1) | Z^(2) | ... | Z^(N)]
        # Z^(n) ∈ R^{L × (T0 - L + 1)}, Page matrix for channel n
        M = T0 - L + 1
        page_matrices = []
        for n in range(N):
            Z_n = np.column_stack([X[i:i + L, n] for i in range(M)])  # (L, M)
            page_matrices.append(Z_n)

        Z_X = np.hstack(page_matrices)  # (L, N*M)

        # SVD
        U, s, Vt = np.linalg.svd(Z_X, full_matrices=True)

        # Determine rank k
        if self.rank is not None:
            k = min(self.rank, L - 1)
        else:
            total_var = np.sum(s ** 2)
            cumvar = np.cumsum(s ** 2) / total_var
            k = max(1, int(np.searchsorted(cumvar, 0.90) + 1))
            k = min(k, L - 1)
        self._k = k

        # Partition: U_0 = U[:, :k], U_perp = U[:, k:]
        self._U_perp = U[:, k:]  # (L, L-k)

        # Initialize history buffer with last L observations
        self._history = deque(maxlen=L)
        for i in range(max(0, T0 - L), T0):
            self._history.append(X[i])

        # Calibrate c if not provided
        if self.c is not None:
            self._c = self.c
        else:
            # Estimate E[D(t)|H0] from reference data and set c slightly above
            scores = []
            for t in range(L, T0):
                X_lag = X[t - L:t]  # (L, N)
                proj = self._U_perp.T @ X_lag  # (L-k, N)
                score = np.sum(proj ** 2)  # ||U_perp^T X||_F^2
                scores.append(score)
            if scores:
                # c = mean + 0.5*std so E[D(t)|H0] ≈ -0.5*std < 0
                self._c = float(np.mean(scores) + 0.5 * np.std(scores))
            else:
                self._c = float(N * (L - k))

        self._cusum = 0.0
        self._t = 0
        self._fitted = True
        return self

    def update(self, x: ArrayLike) -> DetectionResult:
        """Process one new observation (scalar or N-dim vector).

        Parameters
        ----------
        x : array-like, shape () or (N,)
            Single observation.

        Returns
        -------
        DetectionResult
            ``statistic`` is the CUSUM value y(t).
        """
        if not self._fitted:
            raise RuntimeError("Detector has not been fitted. Call fit() first.")

        x = np.asarray(x, dtype=np.float64).ravel()
        if len(x) == 1 and self._n_features == 1:
            x = x.reshape(1)
        self._history.append(x)
        self._t += 1

        if len(self._history) < self._L:
            return DetectionResult(
                is_changepoint=False, statistic=0.0, time=self._t,
            )

        # Construct L-lagged observation matrix: X(t-L+1:t) ∈ R^{L × N}
        X_lag = np.array(list(self._history))  # (L, N)

        # Detection score: D(t) = ||U_perp^T X_lag||_F^2 - c
        proj = self._U_perp.T @ X_lag  # (L-k, N)
        d_t = float(np.sum(proj ** 2)) - self._c

        # CUSUM: y(t) = max(y(t-1) + D(t), 0)
        self._cusum = max(self._cusum + d_t, 0.0)

        is_cp = self._cusum >= self.h

        # After detection, reset CUSUM
        if is_cp:
            self._cusum = 0.0

        return DetectionResult(
            is_changepoint=is_cp,
            statistic=self._cusum if not is_cp else self.h,
            time=self._t,
            threshold=self.h,
            metadata={
                "detection_score": d_t,
                "cusum": self._cusum,
                "projection_norm": float(np.sum(proj ** 2)),
                "c": self._c,
            },
        )

    def reset(self) -> None:
        """Reset CUSUM and history while keeping the estimated subspace."""
        self._cusum = 0.0
        self._history = deque(maxlen=self._L)
        self._t = 0
