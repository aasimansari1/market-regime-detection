"""End-to-end pipeline: data -> features -> walk-forward HMM -> backtest -> charts.

    python main.py            # uses cached data if present
    python main.py --refresh  # re-download from yfinance
"""

import argparse

import pandas as pd

import config
from src import backtest, data, features, plots, regime_hmm

pd.set_option("display.width", 120)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")


def main(refresh: bool = False):
    print("\n[1/5] data")
    raw = data.load(refresh=refresh)
    simple_ret = raw["close"].pct_change()

    print("\n[2/5] features")
    feats = features.build(raw)

    print("\n[3/5] walk-forward HMM (filtered states, monthly refits)")
    regimes = regime_hmm.walk_forward(feats)
    regimes.to_csv(config.PROCESSED / "regimes_oos.csv")

    print("\n  regime character (out-of-sample):")
    print(regime_hmm.describe_regimes(feats, regimes, simple_ret).to_string())

    print("\n[4/5] backtest")
    bt = backtest.run(regimes, simple_ret)
    bt.to_csv(config.PROCESSED / "backtest.csv")
    print(backtest.summary(bt).to_string())

    # The comparison that makes the project worth writing up.
    print("\n  same strategy, but with lookahead (fit-on-everything + smoothed states):")
    cheat = regime_hmm.in_sample_smoothed(feats).reindex(regimes.index).dropna()
    cheat["regime"] = cheat["regime"].astype(int)
    bt_cheat = backtest.run(cheat, simple_ret)
    print(backtest.summary(bt_cheat)[["regime_strategy"]]
          .rename(columns={"regime_strategy": "LOOKAHEAD (not real)"}).to_string())

    agree = (cheat["regime"] == regimes["regime"].reindex(cheat.index)).mean()
    print(f"\n  honest vs. lookahead labels agree on {agree:.1%} of days")

    print("\n[5/5] charts")
    print(" ", plots.regime_chart(raw["close"], regimes))
    print(" ", plots.equity_chart(bt))
    print("\ndone.\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download source data")
    main(**vars(ap.parse_args()))
