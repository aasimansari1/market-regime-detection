"""Sanity checks for the from-scratch HMM, on synthetic data with known truth.

    .venv\\Scripts\\python.exe tests/test_ghmm.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ghmm import GaussianHMM  # noqa: E402


def simulate(n=3000, seed=0):
    """Two-state process: calm (low vol) and stressed (high vol, negative drift)."""
    rng = np.random.default_rng(seed)
    A = np.array([[0.98, 0.02], [0.06, 0.94]])
    mu = np.array([[0.0006, 0.008], [-0.0010, 0.025]])   # (ret, vol proxy)
    sd = np.array([[0.006, 0.002], [0.020, 0.006]])

    states = np.empty(n, dtype=int)
    states[0] = 0
    for t in range(1, n):
        states[t] = rng.choice(2, p=A[states[t - 1]])

    X = rng.normal(mu[states], sd[states])
    return X, states


def main():
    X, truth = simulate()
    model = GaussianHMM(n_components=2, n_iter=200, random_state=0).fit(X)

    # Align learned states to truth by volatility (column 1), same trick as the
    # walk-forward code uses to defeat label switching.
    order = np.argsort(model.means_[:, 1])
    remap = {int(s): r for r, s in enumerate(order)}

    smoothed = np.array([remap[s] for s in model.predict_proba(X).argmax(1)])
    filtered = np.array([remap[s] for s in model.filter_proba(X).argmax(1)])

    acc_s = (smoothed == truth).mean()
    acc_f = (filtered == truth).mean()
    persistence = np.diag(model.transmat_)

    print(f"smoothed accuracy : {acc_s:.3f}")
    print(f"filtered accuracy : {acc_f:.3f}   (expected: lower — no hindsight)")
    print(f"transmat diagonal : {np.round(persistence, 4)}")
    print(f"state means       :\n{np.round(model.means_[order], 5)}")

    assert acc_s > 0.85, f"smoothed accuracy too low: {acc_s:.3f}"
    assert acc_f > 0.80, f"filtered accuracy too low: {acc_f:.3f}"
    assert acc_f <= acc_s + 1e-9, "filtered beat smoothed — forward pass is leaking"
    assert (persistence > 0.85).all(), "states are not persistent; EM found noise"

    probs = model.filter_proba(X)
    assert np.allclose(probs.sum(1), 1.0), "filtered probabilities do not normalize"

    print("\nall checks passed")


if __name__ == "__main__":
    main()
