"""Kernel Change Detection (KCD) online detector.

Implements the algorithm from:
    F. Desobry, M. Davy, and C. Doncarli, "An Online Kernel Change Detection
    Algorithm," IEEE Trans. Signal Processing, vol. 53, no. 8, pp. 2961-2974, 2005.

Two sliding windows (immediate past and immediate future) are compared using a
dissimilarity measure D_H built on one-class nu-SVM density support estimation
and arc distances in the kernel feature space.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize as sp_minimize

from cpd.base import DetectionResult, OnlineDetector


class KCD(OnlineDetector):
    """Kernel Change Detection online detector.

    At each time step, two independent one-class nu-SVMs are trained on the
    immediate past (m1 samples) and immediate future (m2 samples) windows.
    A dissimilarity measure D_H based on arc distances between the density
    support estimates in the kernel feature space is computed.  An alarm is
    raised when D_H >= eta.

    Parameters
    ----------
    m1 : int
        Size of the immediate past window (default 20).
    m2 : int
        Size of the immediate future window (default 20).
    nu : float
        Nu parameter for the one-class SVM, controlling the fraction of
        allowed outliers.  Must be in (0, 1] (default 0.2).
    sigma : float
        Spread parameter of the Gaussian kernel
        k(x, x') = exp(-||x - x'||^2 / (2 sigma^2)) (default 1.0).
        A rule of thumb is to set sigma about one order of magnitude smaller
        than the average pairwise distance in the data.
    eta : float
        Detection threshold for D_H (default 0.5).
    epsilon : float
        Small constant for numerical stability in the D_H denominator
        (default 1e-8).

    References
    ----------
    F. Desobry, M. Davy, and C. Doncarli, "An Online Kernel Change Detection
    Algorithm," IEEE Trans. Signal Processing, vol. 53, no. 8, 2005.
    """

    def __init__(
        self,
        m1: int = 20,
        m2: int = 20,
        nu: float = 0.2,
        sigma: float = 1.0,
        eta: float = 0.5,
        epsilon: float = 1e-8,
        store_history: bool = False,
    ) -> None:
        super().__init__(store_history=store_history)
        self.m1 = m1
        self.m2 = m2
        self.nu = nu
        self.sigma = sigma
        self.eta = eta
        self.epsilon = epsilon

        # Fitted state
        self._reference: np.ndarray | None = None

        # Detection state
        self._buffer: deque[np.ndarray] = deque(maxlen=m1 + m2)
        self._t: int = 0

    # ------------------------------------------------------------------ #
    #  OnlineDetector interface                                           #
    # ------------------------------------------------------------------ #

    def fit(self, X: ArrayLike) -> "KCD":
        """Store reference data and initialise the sliding-window buffer.

        Parameters
        ----------
        X : array-like, shape (n_samples,) or (n_samples, n_features)
            Reference (in-control) data.  The last min(len(X), m1 + m2)
            observations seed the internal buffer so that detection can
            begin as soon as m1 + m2 total observations are available.

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self._reference = X.copy()
        self.reset()
        return self

    def update(self, x: ArrayLike) -> DetectionResult:
        """Process one new observation.

        Parameters
        ----------
        x : float or array-like
            Single observation (scalar or vector of length n_features).

        Returns
        -------
        DetectionResult
        """
        if self._reference is None:
            raise RuntimeError("Detector has not been fitted. Call fit() first.")

        x_val = np.asarray(x, dtype=np.float64).ravel()
        self._buffer.append(x_val)
        self._t += 1

        total_needed = self.m1 + self.m2
        if len(self._buffer) < total_needed:
            result = DetectionResult(
                is_changepoint=False,
                statistic=0.0,
                time=self._t,
                threshold=self.eta,
                metadata={"warming_up": True},
            )
            self._record(result)
            return result

        buf = list(self._buffer)
        past = np.array(buf[: self.m1])
        future = np.array(buf[self.m1 :])

        d_h, meta = self._compute_dissimilarity(past, future)
        is_cp = d_h >= self.eta

        result = DetectionResult(
            is_changepoint=is_cp,
            statistic=d_h,
            time=self._t,
            threshold=self.eta,
            metadata=meta,
        )
        self._record(result)
        return result

    def reset(self) -> None:
        """Reset detection state while keeping fitted parameters."""
        cap = self.m1 + self.m2
        self._buffer = deque(maxlen=cap)
        if self._reference is not None:
            for row in self._reference[-cap:]:
                self._buffer.append(row.copy())
        self._t = 0
        self._clear_history()

    # ------------------------------------------------------------------ #
    #  Kernel helpers                                                     #
    # ------------------------------------------------------------------ #

    def _gaussian_kernel_matrix(
        self, X1: np.ndarray, X2: np.ndarray
    ) -> np.ndarray:
        """Gaussian kernel matrix: K_ij = exp(-||x1_i - x2_j||^2 / (2 sigma^2))."""
        sq1 = np.sum(X1**2, axis=1)
        sq2 = np.sum(X2**2, axis=1)
        dist_sq = sq1[:, None] + sq2[None, :] - 2.0 * (X1 @ X2.T)
        np.maximum(dist_sq, 0.0, out=dist_sq)
        return np.exp(-dist_sq / (2.0 * self.sigma**2))

    # ------------------------------------------------------------------ #
    #  One-class nu-SVM solver  (Eq. 6 in the paper)                     #
    # ------------------------------------------------------------------ #

    def _solve_one_class_svm(
        self, K: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Solve the one-class nu-SVM QP on a precomputed kernel matrix.

        Minimise  (1/2) alpha^T K alpha
        s.t.      0 <= alpha_i <= 1/(nu * m),   sum alpha_i = 1.

        Returns
        -------
        alpha : ndarray, shape (m,)
            Dual coefficients.
        rho : float
            Offset (decision threshold in feature space).
        """
        m = K.shape[0]
        C = 1.0 / (self.nu * m)

        # Regularise for numerical stability
        K_reg = K + 1e-10 * np.eye(m)

        def objective(a: np.ndarray) -> float:
            return 0.5 * float(a @ K_reg @ a)

        def gradient(a: np.ndarray) -> np.ndarray:
            return K_reg @ a

        alpha0 = np.full(m, 1.0 / m)
        constraints = {
            "type": "eq",
            "fun": lambda a: float(np.sum(a) - 1.0),
            "jac": lambda _a: np.ones(m),
        }
        bounds = [(0.0, C)] * m

        result = sp_minimize(
            objective,
            alpha0,
            jac=gradient,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 500, "ftol": 1e-12},
        )
        alpha = np.maximum(result.x, 0.0)

        # ρ from KKT: for margin SVs (0 < alpha_i < C), rho = (K alpha)_i
        Ka = K @ alpha
        tol = 1e-8 * C
        margin = (alpha > tol) & (alpha < C - tol)
        if np.any(margin):
            rho = float(np.mean(Ka[margin]))
        else:
            # Fall back to support vectors
            sv = alpha > tol
            rho = float(np.min(Ka[sv])) if np.any(sv) else 0.0

        return alpha, rho

    # ------------------------------------------------------------------ #
    #  Dissimilarity measure  (Eq. 10, 14-16)                            #
    # ------------------------------------------------------------------ #

    def _compute_dissimilarity(
        self, X1: np.ndarray, X2: np.ndarray
    ) -> tuple[float, dict]:
        """Compute the D_H dissimilarity between two descriptor sets.

        Returns (d_h, metadata_dict).
        """
        K11 = self._gaussian_kernel_matrix(X1, X1)
        K22 = self._gaussian_kernel_matrix(X2, X2)
        K12 = self._gaussian_kernel_matrix(X1, X2)

        alpha1, rho1 = self._solve_one_class_svm(K11)
        alpha2, rho2 = self._solve_one_class_svm(K22)

        # ||w_i||^2 = alpha_i^T K_{ii} alpha_i
        w1_sq = float(alpha1 @ K11 @ alpha1)
        w2_sq = float(alpha2 @ K22 @ alpha2)

        w1_norm = np.sqrt(max(w1_sq, 1e-16))
        w2_norm = np.sqrt(max(w2_sq, 1e-16))

        # <w_1, w_2> = alpha_1^T K_{12} alpha_2   (Eq. 15)
        w1w2 = float(alpha1 @ K12 @ alpha2)

        # arc(c_{t,1}, c_{t,2})   (Eq. 14)
        cos_12 = np.clip(w1w2 / (w1_norm * w2_norm), -1.0, 1.0)
        arc_12 = float(np.arccos(cos_12))

        # arc(c_{t,i}, p_{t,i})   (Eq. 16)
        cos_1 = np.clip(rho1 / w1_norm, -1.0, 1.0)
        cos_2 = np.clip(rho2 / w2_norm, -1.0, 1.0)
        arc_1 = float(np.arccos(cos_1))
        arc_2 = float(np.arccos(cos_2))

        denom = arc_1 + arc_2
        d_h = arc_12 / denom if denom > self.epsilon else 0.0

        n_sv1 = int(np.sum(alpha1 > 1e-8))
        n_sv2 = int(np.sum(alpha2 > 1e-8))

        meta = {
            "arc_inter": arc_12,
            "arc_past": arc_1,
            "arc_future": arc_2,
            "rho_past": rho1,
            "rho_future": rho2,
            "n_sv_past": n_sv1,
            "n_sv_future": n_sv2,
        }
        return d_h, meta
