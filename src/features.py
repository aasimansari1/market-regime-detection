"""Feature engineering.

Every feature is computed from a trailing window only. Nothing here may look
forward, because the whole point of the project is an honest out-of-sample test.
"""

import numpy as np
import pandas as pd

import config


def build(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    f = pd.DataFrame(index=df.index)

    f["ret_1d"] = np.log(close).diff()

    ann = np.sqrt(config.TRADING_DAYS)
    f["rvol_5"] = f["ret_1d"].rolling(5).std() * ann
    f["rvol_21"] = f["ret_1d"].rolling(21).std() * ann

    # How unstable is volatility itself -- rises sharply at regime turning points.
    f["vol_of_vol"] = f["rvol_21"].rolling(21).std()

    f["skew_21"] = f["ret_1d"].rolling(21).skew()
    f["kurt_21"] = f["ret_1d"].rolling(21).kurt()

    # Distance below the trailing 1-year high.
    f["drawdown_252"] = close / close.rolling(252, min_periods=60).max() - 1.0

    cols = list(config.FEATURES)
    if "vix" in df.columns and df["vix"].notna().sum() > 500:
        f["vix_level"] = df["vix"]
        f["vix_chg_5"] = df["vix"].pct_change(5)
        cols += config.VIX_FEATURES

    f = f[cols].replace([np.inf, -np.inf], np.nan).dropna()
    print(f"  features: {f.shape[0]} rows x {f.shape[1]} cols -> {list(f.columns)}")
    return f
