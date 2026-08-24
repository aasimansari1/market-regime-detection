"""Charts. The regime-shaded price plot is the money shot for a portfolio."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config

REGIME_COLORS = ["#2E7D32", "#F9A825", "#C62828"]   # calm, choppy, stressed
REGIME_LABELS = ["calm", "transitional", "stressed"]


def _shade(ax, regimes: pd.Series):
    """Shade contiguous runs of the same regime."""
    runs = (regimes != regimes.shift()).cumsum()
    for _, block in regimes.groupby(runs):
        r = int(block.iloc[0])
        ax.axvspan(
            block.index[0], block.index[-1],
            color=REGIME_COLORS[r % len(REGIME_COLORS)], alpha=0.18, linewidth=0,
        )


def regime_chart(close: pd.Series, regimes: pd.DataFrame, path=None):
    path = path or config.OUTPUTS / "regimes.png"
    px = close.reindex(regimes.index)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})

    axes[0].plot(px.index, px.values, color="#111", linewidth=1.1)
    _shade(axes[0], regimes["regime"])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Nifty 50 (log scale)")
    axes[0].set_title("Out-of-sample regimes — filtered HMM states, walk-forward refits")

    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.35) for c in REGIME_COLORS]
    axes[0].legend(handles[:config.N_STATES], REGIME_LABELS[:config.N_STATES],
                   loc="upper left", frameon=False)

    for k in range(config.N_STATES):
        axes[1].plot(regimes.index, regimes[f"p{k}"],
                     color=REGIME_COLORS[k % len(REGIME_COLORS)], linewidth=0.9)
    axes[1].set_ylabel("filtered P(state)")
    axes[1].set_ylim(0, 1)

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def equity_chart(bt: pd.DataFrame, path=None):
    path = path or config.OUTPUTS / "equity.png"
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.4, 1]})

    axes[0].plot(bt.index, bt["equity_market"], label="buy & hold",
                 color="#888", linewidth=1.2)
    axes[0].plot(bt.index, bt["equity_strategy"], label="regime strategy",
                 color="#1565C0", linewidth=1.4)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("growth of 1")
    axes[0].legend(frameon=False)
    axes[0].set_title("Regime-conditioned exposure vs. buy & hold (after costs)")

    for col, lbl, c in [("equity_market", "buy & hold", "#888"),
                        ("equity_strategy", "regime strategy", "#1565C0")]:
        dd = bt[col] / bt[col].cummax() - 1
        axes[1].fill_between(bt.index, dd, 0, color=c, alpha=0.35, label=lbl)
    axes[1].set_ylabel("drawdown")
    axes[1].legend(frameon=False)

    axes[2].plot(bt.index, bt["exposure"], color="#111", linewidth=0.8)
    axes[2].set_ylabel("exposure")
    axes[2].set_ylim(-0.05, 1.05)

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
