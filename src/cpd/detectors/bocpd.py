"""Bayesian Online Changepoint Detection (BOCPD).

Implements the algorithm of Adams & MacKay (2007) with a conjugate
Normal-Inverse-Gamma observation model and a constant hazard function
(geometric prior on run length).

Reference
---------
Ryan P. Adams and David J.C. MacKay,
"Bayesian Online Changepoint Detection", arXiv:0710.3742, 2007.
"""

from __future__ import annotations


import numpy as np
from numpy.typing import ArrayLike

from cpd.base import DetectionResult, OnlineDetector


class BOCPD(OnlineDetector):
    """Bayesian Online Changepoint Detection with a Gaussian observation model.

    Maintains a posterior distribution over the current *run length* r_t
    (number of observations since the last changepoint).  At each step the
    algorithm computes predictive probabilities under a conjugate
    Normal-Inverse-Gamma model and updates the run-length posterior via the
    message-passing recursion of Adams & MacKay (2007).

    A changepoint is signalled when the posterior probability concentrated on
    short run lengths indicates a recent regime change.  Specifically, the
    detection statistic is the cumulative posterior probability
    ``P(r_t <= run_length_threshold)``, where ``run_length_threshold`` is
    derived from the hazard rate.  When this exceeds ``threshold`` *and* the
    MAP run length has dropped from its previous value, a changepoint is
    declared.

    Parameters
    ----------
    hazard_lambda : float
        Expected run length under the geometric hazard prior.
        The constant hazard rate is ``H = 1 / hazard_lambda``.
    mu_prior : float
        Prior mean of the Normal-Inverse-Gamma distribution.
    kappa_prior : float
        Prior pseudo-count scaling the mean precision.
    alpha_prior : float
        Prior shape of the Inverse-Gamma on the variance.
    beta_prior : float
        Prior rate (inverse scale) of the Inverse-Gamma on the variance.
    threshold : float
        Posterior probability threshold on short run lengths above which a
        changepoint is declared.
    truncation : float
        Run lengths whose posterior probability falls below this value are
        pruned for efficiency.
    """

    def __init__(
        self,
        hazard_lambda: float = 250,
        mu_prior: float = 0.0,
        kappa_prior: float = 1.0,
        alpha_prior: float = 1.0,
        beta_prior: float = 1.0,
        threshold: float = 0.5,
        truncation: float = 1e-4,
        store_history: bool = False,
    ) -> None:
        super().__init__(store_history=store_history)
        self.hazard_lambda = hazard_lambda
        self.mu_prior = mu_prior
        self.kappa_prior = kappa_prior
        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior
        self.threshold = threshold
        self.truncation = truncation

        # Internal state (initialised in reset)
        self._t: int = 0
        self._log_joint: np.ndarray = np.zeros(0)
        self._mu: np.ndarray = np.zeros(0)
        self._kappa: np.ndarray = np.zeros(0)
        self._alpha: np.ndarray = np.zeros(0)
        self._beta: np.ndarray = np.zeros(0)
        self._prev_map_rl: int = 0

        self.reset()

    # ------------------------------------------------------------------
    # OnlineDetector interface
    # ------------------------------------------------------------------

    def fit(self, X: ArrayLike) -> "BOCPD":
        """Set prior hyper-parameters from reference data.

        The empirical mean and variance of *X* are used to initialise the
        Normal-Inverse-Gamma prior so that the model is centred on the
        reference distribution.  ``kappa_prior`` and ``alpha_prior`` are kept
        as supplied by the user.

        Parameters
        ----------
        X : array-like, shape (n_samples,)
            Reference (in-control) data.

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=np.float64).ravel()
        if len(X) < 2:
            raise ValueError("fit() requires at least 2 observations.")

        self.mu_prior = float(np.mean(X))
        var = float(np.var(X, ddof=1))
        if var <= 0:
            var = 1.0
        # Set beta so predictive scale^2 = beta*(kappa+1)/(alpha*kappa) ~ var
        self.beta_prior = var * self.alpha_prior * self.kappa_prior / (self.kappa_prior + 1.0)
        if self.beta_prior <= 0:
            self.beta_prior = 1.0

        self.reset()
        return self

    def update(self, x: ArrayLike) -> DetectionResult:
        """Process one new observation and return a detection result.

        Parameters
        ----------
        x : float or array-like
            Single scalar observation.

        Returns
        -------
        DetectionResult
            ``is_changepoint`` is ``True`` when the MAP run length drops and
            the cumulative short-run-length probability exceeds threshold.
            ``statistic`` contains the cumulative posterior on short run
            lengths.
        """
        x_val = float(np.asarray(x).ravel()[0])
        self._t += 1

        # -- predictive probabilities for each existing run length ----------
        # Student-t parameters derived from NIG sufficient statistics:
        #   df   = 2 * alpha
        #   loc  = mu
        #   scale = beta * (kappa + 1) / (alpha * kappa)
        pred_log_prob = self._student_t_log_pdf(
            x_val, self._mu, self._kappa, self._alpha, self._beta
        )

        # -- hazard ----------------------------------------------------------
        log_H = -np.log(self.hazard_lambda)  # log(1/lambda)
        log_1mH = np.log1p(-1.0 / self.hazard_lambda)

        # -- growth and changepoint probabilities (in log space) -------------
        log_growth = self._log_joint + pred_log_prob + log_1mH
        log_cp = _logsumexp(self._log_joint + pred_log_prob + log_H)

        # -- assemble new joint log-probabilities ----------------------------
        new_log_joint = np.empty(len(log_growth) + 1, dtype=np.float64)
        new_log_joint[0] = log_cp
        new_log_joint[1:] = log_growth

        # -- normalise to get posterior --------------------------------------
        log_evidence = _logsumexp(new_log_joint)
        new_log_joint -= log_evidence

        # -- update NIG sufficient statistics for each run length ------------
        new_mu = np.empty(len(self._mu) + 1, dtype=np.float64)
        new_kappa = np.empty_like(new_mu)
        new_alpha = np.empty_like(new_mu)
        new_beta = np.empty_like(new_mu)

        # run-length 0: reset to prior
        new_mu[0] = self.mu_prior
        new_kappa[0] = self.kappa_prior
        new_alpha[0] = self.alpha_prior
        new_beta[0] = self.beta_prior

        # run-length r+1: Bayesian update of existing stats
        kappa_new = self._kappa + 1.0
        new_mu[1:] = (self._kappa * self._mu + x_val) / kappa_new
        new_kappa[1:] = kappa_new
        new_alpha[1:] = self._alpha + 0.5
        new_beta[1:] = (
            self._beta
            + 0.5 * self._kappa * (x_val - self._mu) ** 2 / kappa_new
        )

        # -- truncation for efficiency ---------------------------------------
        posterior = np.exp(new_log_joint)
        keep = posterior >= self.truncation
        # Always keep run-length 0
        keep[0] = True

        self._log_joint = new_log_joint[keep]
        self._mu = new_mu[keep]
        self._kappa = new_kappa[keep]
        self._alpha = new_alpha[keep]
        self._beta = new_beta[keep]

        # Re-normalise after truncation
        log_evidence_trunc = _logsumexp(self._log_joint)
        self._log_joint -= log_evidence_trunc

        # -- detection decision ----------------------------------------------
        # The MAP run length normally grows by 1 each step.  A changepoint
        # is detected when the MAP drops substantially (to less than half its
        # previous peak), indicating the posterior has shifted to a short
        # run-length explanation.
        #
        # The reported statistic is the cumulative posterior on run lengths
        # up to (and including) the current MAP, which gives a confidence
        # measure for the current regime assignment.
        posterior = np.exp(self._log_joint)
        map_rl = int(np.argmax(self._log_joint))

        # Cumulative probability of run lengths up to the MAP.
        rl_cutoff = min(map_rl + 1, len(posterior))
        p_short = float(np.sum(posterior[:rl_cutoff]))

        # Detect when MAP drops to less than half its peak (significant
        # regime restart) and the short-run-length mass exceeds threshold.
        map_dropped = (
            self._prev_map_rl > 0
            and map_rl < self._prev_map_rl // 2
        )
        is_cp = map_dropped and p_short > self.threshold

        self._prev_map_rl = max(map_rl, self._prev_map_rl)
        # After a detection, reset the peak tracker so we can detect
        # subsequent changepoints.
        if is_cp:
            self._prev_map_rl = map_rl

        meta: dict = {
            "posterior": posterior.copy(),
            "map_run_length": map_rl,
            "n_active_run_lengths": len(self._log_joint),
            "p_changepoint": float(posterior[0]),
        }

        # Compute marginal predictive mean and std (weighted by posterior)
        # for plotting.  Only when store_history is on to avoid overhead.
        if self.store_history:
            # Per-run-length predictive mean = mu_r
            # Per-run-length predictive variance = beta_r*(kappa_r+1)/(alpha_r*kappa_r)
            pred_var = self._beta * (self._kappa + 1.0) / (self._alpha * self._kappa)
            pred_mean_marginal = float(np.sum(posterior * self._mu))
            pred_var_marginal = float(
                np.sum(posterior * (pred_var + self._mu**2)) - pred_mean_marginal**2
            )
            pred_std_marginal = float(np.sqrt(max(pred_var_marginal, 0.0)))
            meta["predictive_mean"] = pred_mean_marginal
            meta["predictive_std"] = pred_std_marginal

        result = DetectionResult(
            is_changepoint=is_cp,
            statistic=p_short,
            time=self._t,
            threshold=self.threshold,
            metadata=meta,
        )
        self._record(result)
        return result

    def reset(self) -> None:
        """Reset run-length posterior while keeping hyper-parameters."""
        self._t = 0
        self._prev_map_rl = 0
        # Start with a single run-length 0 with probability 1
        self._log_joint = np.array([0.0])  # log(1)
        self._mu = np.array([self.mu_prior])
        self._kappa = np.array([self.kappa_prior])
        self._alpha = np.array([self.alpha_prior])
        self._beta = np.array([self.beta_prior])
        self._clear_history()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _student_t_log_pdf(
        x: float,
        mu: np.ndarray,
        kappa: np.ndarray,
        alpha: np.ndarray,
        beta: np.ndarray,
    ) -> np.ndarray:
        """Log-pdf of the predictive Student-t for each run length.

        The predictive distribution of the next observation under the
        Normal-Inverse-Gamma posterior with parameters (mu, kappa, alpha, beta)
        is Student-t with:

            df    = 2 * alpha
            loc   = mu
            scale = sqrt(beta * (kappa + 1) / (alpha * kappa))
        """
        df = 2.0 * alpha
        var = beta * (kappa + 1.0) / (alpha * kappa)

        # log pdf of Student-t: logGamma((df+1)/2) - logGamma(df/2)
        #   - 0.5*log(df*pi*var) - (df+1)/2 * log(1 + (x-mu)^2/(df*var))
        from scipy.special import gammaln  # lazy import for optional dep

        log_pdf = (
            gammaln(0.5 * (df + 1.0))
            - gammaln(0.5 * df)
            - 0.5 * np.log(df * np.pi * var)
            - 0.5 * (df + 1.0) * np.log1p((x - mu) ** 2 / (df * var))
        )
        return log_pdf


def _logsumexp(a: np.ndarray) -> float:
    """Numerically stable log-sum-exp of a 1-D array."""
    a_max = np.max(a)
    if not np.isfinite(a_max):
        return float(a_max)
    return float(a_max + np.log(np.sum(np.exp(a - a_max))))
