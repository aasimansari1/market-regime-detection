"""Regime-conditioned exposure vs. buy-and-hold, with transaction costs.

Timing convention, which is the whole ballgame:
  exposure decided on day t  ->  earns the return of day t+1.
Anything else silently trades on information you did not have.
"""

import numpy as np
import pandas as pd

import config


def run(regimes: pd.DataFrame, returns: pd.Series) -> pd.DataFrame:
    exposure = regimes["regime"].map(config.EXPOSURE_BY_VOL_RANK).astype(float)

    df = pd.DataFrame({"exposure": exposure})
    df["mkt_ret"] = returns.reindex(df.index)
    df = df.dropna()

    # Yesterday's decision earns today's return.
    lagged = df["exposure"].shift(1).fillna(0.0)
    df["turnover"] = lagged.diff().abs().fillna(lagged.abs())
    df["cost"] = df["turnover"] * config.COST_PER_TURN
    df["strategy_ret"] = lagged * df["mkt_ret"] - df["cost"]

    df["equity_strategy"] = (1 + df["strategy_ret"]).cumprod()
    df["equity_market"] = (1 + df["mkt_ret"]).cumprod()
    return df


def _drawdown(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1.0


def metrics(returns: pd.Series, equity: pd.Series) -> dict:
    years = len(returns) / config.TRADING_DAYS
    cagr = equity.iloc[-1] ** (1 / years) - 1
    vol = returns.std() * np.sqrt(config.TRADING_DAYS)
    return {
        "CAGR": cagr,
        "ann_vol": vol,
        "Sharpe": (returns.mean() * config.TRADING_DAYS) / vol if vol else np.nan,
        "max_drawdown": _drawdown(equity).min(),
        "Calmar": cagr / abs(_drawdown(equity).min()) if _drawdown(equity).min() else np.nan,
    }


def summary(bt: pd.DataFrame) -> pd.DataFrame:
    strat = metrics(bt["strategy_ret"], bt["equity_strategy"])
    mkt = metrics(bt["mkt_ret"], bt["equity_market"])

    years = len(bt) / config.TRADING_DAYS
    strat["turnover_pa"] = bt["turnover"].sum() / years
    strat["cost_drag_pa"] = bt["cost"].sum() / years
    strat["avg_exposure"] = bt["exposure"].mean()
    mkt["turnover_pa"] = 0.0
    mkt["cost_drag_pa"] = 0.0
    mkt["avg_exposure"] = 1.0

    return pd.DataFrame({"regime_strategy": strat, "buy_and_hold": mkt})
