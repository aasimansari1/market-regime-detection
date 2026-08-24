"""A Gaussian Hidden Markov Model in numpy — fit by Baum-Welch (EM).

Written from scratch instead of pulling in ``hmmlearn``, which ships no wheel for
Python 3.14 and needs a C toolchain to build. It also makes the mechanics
visible: the E-step is a scaled forward-backward pass, the M-step is weighted
means/covariances plus normalized transition counts.

Attribute names deliberately mirror hmmlearn's (``means_``, ``covars_``,
``startprob_``, ``transmat_``) so the project is portable to it later.

Performance note: the walk-forward protocol refits ~150 times, so the transition
accumulator is fully vectorized and ``fit(..., init_from=prev)`` warm-starts from
the previous fit. Warm starting uses only past parameters, so it introduces no
lookahead — and it happens to stabilize state identity across refits.
"""

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.cluster import KMeans

_LOG2PI = np.log(2.0 * np.pi)
_MIN = 1e-300


def _lse(a: np.ndarray, axis: int) -> np.ndarray:
    """log-sum-exp. Inlined rather than scipy's — this runs millions of times."""
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True)), axis=axis)


def _log_gaussian(X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """log N(x | mean, cov) for each row of X, via Cholesky (stable and fast)."""
    d = X - mean
    L = np.linalg.cholesky(cov)
    sol = solve_triangular(L, d.T, lower=True)
    maha = np.einsum("dt,dt->t", sol, sol)
    logdet = 2.0 * np.log(np.diag(L)).sum()
    return -0.5 * (X.shape[1] * _LOG2PI + logdet + maha)


class GaussianHMM:
    def __init__(self, n_components=3, covariance_type="full", n_iter=200,
                 tol=1e-4, reg_covar=1e-6, random_state=0):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state

    # ---------- emissions ----------

    def _log_emissions(self, X: np.ndarray) -> np.ndarray:
        out = np.empty((len(X), self.n_components))
        for k in range(self.n_components):
            out[:, k] = _log_gaussian(X, self.means_[k], self.covars_[k])
        return out

    # ---------- initialization ----------

    def _init(self, X: np.ndarray, init_from: "GaussianHMM | None"):
        K, D = self.n_components, X.shape[1]

        if init_from is not None and init_from.means_.shape == (K, D):
            self.means_ = init_from.means_.copy()
            self.covars_ = init_from.covars_.copy()
            self.startprob_ = init_from.startprob_.copy()
            self.transmat_ = init_from.transmat_.copy()
            return

        km = KMeans(n_clusters=K, n_init=10, random_state=self.random_state).fit(X)
        self.means_ = km.cluster_centers_.copy()

        self.covars_ = np.empty((K, D, D))
        base = np.cov(X.T) + self.reg_covar * np.eye(D)
        for k in range(K):
            pts = X[km.labels_ == k]
            self.covars_[k] = (np.cov(pts.T) + self.reg_covar * np.eye(D)
                               if len(pts) > D else base)

        self.startprob_ = np.full(K, 1.0 / K)
        # Sticky init: regimes are meant to persist, and this keeps EM away from
        # the degenerate "flip every day" solution.
        self.transmat_ = np.full((K, K), 0.05 / max(K - 1, 1))
        np.fill_diagonal(self.transmat_, 0.95)

    # ---------- forward / backward ----------

    def _forward(self, log_b: np.ndarray, logA: np.ndarray) -> np.ndarray:
        T = len(log_b)
        la = np.empty_like(log_b)
        la[0] = np.log(np.maximum(self.startprob_, _MIN)) + log_b[0]
        for t in range(1, T):
            la[t] = log_b[t] + _lse(la[t - 1][:, None] + logA, axis=0)
        return la

    def _backward(self, log_b: np.ndarray, logA: np.ndarray) -> np.ndarray:
        T = len(log_b)
        lb = np.zeros_like(log_b)
        for t in range(T - 2, -1, -1):
            lb[t] = _lse(logA + (log_b[t + 1] + lb[t + 1])[None, :], axis=1)
        return lb

    def _e_step(self, log_b: np.ndarray):
        logA = np.log(np.maximum(self.transmat_, _MIN))
        la = self._forward(log_b, logA)
        lb = self._backward(log_b, logA)

        loglik = _lse(la[-1], axis=0)
        gamma = np.exp(la + lb - loglik)

        # xi summed over t, vectorized: (T-1, K, K) is tiny for K=3.
        c = log_b[1:] + lb[1:] - loglik
        xi = np.exp(la[:-1, :, None] + logA[None] + c[:, None, :]).sum(axis=0)

        return gamma, xi, loglik

    # ---------- fit ----------

    def fit(self, X: np.ndarray, init_from: "GaussianHMM | None" = None):
        X = np.asarray(X, dtype=float)
        self._init(X, init_from)
        D = X.shape[1]
        prev = -np.inf
        self.n_iter_ = 0

        for i in range(self.n_iter):
            gamma, xi, loglik = self._e_step(self._log_emissions(X))
            self.n_iter_ = i + 1

            self.startprob_ = gamma[0] / gamma[0].sum()
            self.transmat_ = xi / np.maximum(xi.sum(axis=1, keepdims=True), _MIN)

            w = np.maximum(gamma.sum(axis=0), 1e-10)
            self.means_ = (gamma.T @ X) / w[:, None]
            for k in range(self.n_components):
                d = X - self.means_[k]
                cov = (d * gamma[:, k][:, None]).T @ d / w[k]
                if self.covariance_type == "diag":
                    cov = np.diag(np.diag(cov))
                self.covars_[k] = cov + self.reg_covar * np.eye(D)

            if abs(loglik - prev) < self.tol:
                prev = loglik
                break
            prev = loglik

        self.loglik_ = prev
        return self

    # ---------- inference ----------

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """SMOOTHED posteriors p(state_t | x_1..x_T) — uses the whole sequence."""
        gamma, _, _ = self._e_step(self._log_emissions(np.asarray(X, float)))
        return gamma

    def filter_proba(self, X: np.ndarray) -> np.ndarray:
        """FILTERED posteriors p(state_t | x_1..x_t) — forward pass only.

        This is the only one you may use for anything resembling a decision:
        normalizing the forward variable at each t gives exactly p(state_t | x_1..t).
        """
        log_b = self._log_emissions(np.asarray(X, float))
        la = self._forward(log_b, np.log(np.maximum(self.transmat_, _MIN)))
        return np.exp(la - _lse(la, axis=1)[:, None])
