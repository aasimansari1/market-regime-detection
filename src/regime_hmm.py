"""Walk-forward regime estimation with a Gaussian HMM.

Two details here are what separate this from a plot that lies to you:

1. FILTERED, not smoothed, state probabilities.
   The usual ``predict``/``predict_proba`` of any HMM library runs the
   forward-BACKWARD pass, so the state assigned to day t is informed by days
   t+1 ... T. That is the single most common way regime charts get faked -- the
   labels look crisp because they were computed with hindsight. We call
   ``filter_proba`` (forward recursion only), so the state at day t uses data up
   to day t and nothing after it.

2. LABEL SWITCHING across refits.
   An HMM's state indices are arbitrary and change every time you refit. State 0
   in January is not state 0 in February. We re-key states by realized-volatility
   rank after each fit so the labels mean the same thing through time.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config
from src.ghmm import GaussianHMM


def _fit(X_train: np.ndarray, init_from: GaussianHMM | None = None) -> GaussianHMM:
    return GaussianHMM(
        n_components=config.N_STATES,
        covariance_type=config.COVARIANCE_TYPE,
        n_iter=config.HMM_N_ITER,
        random_state=config.HMM_SEED,
    ).fit(X_train, init_from=init_from)


def _vol_rank_map(model: GaussianHMM, vol_col: int) -> dict[int, int]:
    """Map raw state index -> volatility rank (0 = calmest). Kills label switching."""
    order = np.argsort(model.means_[:, vol_col])
    return {int(state): rank for rank, state in enumerate(order)}


def walk_forward(features: pd.DataFrame) -> pd.DataFrame:
    """Refit periodically on an expanding window; emit out-of-sample filtered states.

    Returns a frame indexed by date with:
      regime      -- volatility rank, 0 = calmest
      p0..pK-1    -- filtered probability of each vol-ranked regime
      is_oos      -- always True; rows before the burn-in are simply not emitted
    """
    vol_col = features.columns.get_loc("rvol_21")
    X_all = features.to_numpy()
    n = len(features)

    if n <= config.BURN_IN_DAYS + config.REFIT_EVERY:
        raise ValueError(
            f"Only {n} usable rows; need more than "
            f"{config.BURN_IN_DAYS + config.REFIT_EVERY}. Lower BURN_IN_DAYS in config."
        )

    rows, n_fits, prev_model = [], 0, None
    for t0 in range(config.BURN_IN_DAYS, n, config.REFIT_EVERY):
        block_end = min(t0 + config.REFIT_EVERY, n)

        # Fit on everything strictly before t0. Warm-starting from the previous
        # refit only ever uses older parameters, so it adds no lookahead.
        scaler = StandardScaler().fit(X_all[:t0])
        model = _fit(scaler.transform(X_all[:t0]), init_from=prev_model)
        rank_of = _vol_rank_map(model, vol_col)
        prev_model, n_fits = model, n_fits + 1

        # Forward pass through block_end. Parameters saw only < t0; the recursion
        # at day t sees only <= t. Both halves are clean.
        probs = model.filter_proba(scaler.transform(X_all[:block_end]))

        ranked = np.zeros_like(probs)
        for state, rank in rank_of.items():
            ranked[:, rank] = probs[:, state]

        for i in range(t0, block_end):
            p = ranked[i]
            rows.append(
                {"date": features.index[i], "regime": int(np.argmax(p)),
                 **{f"p{k}": p[k] for k in range(config.N_STATES)}}
            )

    out = pd.DataFrame(rows).set_index("date")
    out["is_oos"] = True
    print(f"  walk-forward: {n_fits} refits, {len(out)} out-of-sample days "
          f"({out.index.min().date()} -> {out.index.max().date()})")
    return out


def in_sample_smoothed(features: pd.DataFrame) -> pd.DataFrame:
    """Deliberately cheating baseline: fit once on ALL history, use smoothed states.

    This is what most regime-detection blog posts publish. Backtest it alongside
    the honest version and quantify the gap -- that comparison is the single most
    valuable chart in this project.
    """
    vol_col = features.columns.get_loc("rvol_21")
    scaler = StandardScaler().fit(features.to_numpy())
    X = scaler.transform(features.to_numpy())

    model = _fit(X)
    probs = model.predict_proba(X)          # forward-backward: uses the future
    rank_of = _vol_rank_map(model, vol_col)

    ranked = np.zeros_like(probs)
    for state, rank in rank_of.items():
        ranked[:, rank] = probs[:, state]

    out = pd.DataFrame(
        {f"p{k}": ranked[:, k] for k in range(config.N_STATES)}, index=features.index
    )
    out["regime"] = ranked.argmax(axis=1)
    out["is_oos"] = False
    return out


def describe_regimes(features: pd.DataFrame, regimes: pd.DataFrame,
                     returns: pd.Series) -> pd.DataFrame:
    """Sanity table: what does each regime actually look like?"""
    df = pd.DataFrame({
        "regime": regimes["regime"],
        "ret": returns.reindex(regimes.index),
        "rvol_21": features["rvol_21"].reindex(regimes.index),
    }).dropna()

    g = df.groupby("regime")
    summary = pd.DataFrame({
        "days": g.size(),
        "share": g.size() / len(df),
        "ann_return": g["ret"].mean() * config.TRADING_DAYS,
        "ann_vol": g["ret"].std() * np.sqrt(config.TRADING_DAYS),
        "mean_rvol_21": g["rvol_21"].mean(),
    })

    # Average uninterrupted run length -- a real regime persists, noise does not.
    runs = (df["regime"] != df["regime"].shift()).cumsum()
    summary["avg_run_days"] = df.groupby([df["regime"], runs]).size().groupby(level=0).mean()
    return summary
