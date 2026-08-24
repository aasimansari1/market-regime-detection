# Market Regime Detection — Nifty 50

Markets do not behave like one process. A model calibrated on 2021's melt-up is
useless in March 2020. This project asks two questions:

1. Can you **detect** which volatility regime the market is in, using only data
   available at the time?
2. Does knowing it **help**, once you charge realistic transaction costs?

A Gaussian Hidden Markov Model labels each day as one of *k* latent states.
Everything is walk-forward, and the answer to (2) is allowed to be "not much" —
that result is honest and reportable, which is the point.

**Short answer: it detects regimes well and still loses to buy-and-hold**, because
the stressed regime carries the *highest* returns in this market. Details below.

📄 **[Read the full write-up](https://USERNAME.github.io/market-regime-detection/)**
· *(replace `USERNAME` after enabling GitHub Pages)*

![Regime-conditioned exposure versus buy and hold](outputs/equity.png)

![Nifty 50 shaded by out-of-sample regime](outputs/regimes.png)

---

## The three rules this project exists to enforce

Most published regime-detection charts break at least one of these. Breaking any
of them makes the output look far better than it is.

**1. Filtered states, not smoothed.**
`predict_proba` on any HMM library runs forward–backward, so day *t*'s label is
informed by days *t+1 … T*. Beautiful charts, pure hindsight. We run the forward
recursion only (`ghmm.filter_proba`): day *t* uses data up to day *t*.

**2. Walk-forward refits, not one fit on all history.**
The model is refit every `REFIT_EVERY` (21) trading days on an expanding window,
and only applied forward. Parameters at day *t* saw data strictly before the
refit point.

**3. Regime labels re-keyed by volatility rank.**
HMM state indices are arbitrary and reshuffle on every refit — state 0 in January
is not state 0 in February. After each fit, states are sorted by their mean
`rvol_21` so `regime=0` always means "calmest". Without this the strategy is
noise.

`main.py` also runs the **deliberately cheating** version — one fit on all
history, smoothed states — and prints both. The gap between them is the most
instructive output in the project.

---

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py
```

Data is cached to `data/raw/` on first run. Use `--refresh` to re-download.

`hmmlearn` is intentionally **not** a dependency — it has no Python 3.14 wheel
and needs MSVC build tools. [src/ghmm.py](src/ghmm.py) implements the Gaussian
HMM (Baum-Welch, scaled forward–backward) in ~90 lines of numpy, with
hmmlearn-compatible attribute names if you ever want to swap it back.

---

## Layout

| Path | Role |
|---|---|
| [config.py](config.py) | Every tunable: tickers, features, states, costs, exposure map |
| [src/data.py](src/data.py) | yfinance download + CSV cache. India VIX is optional |
| [src/features.py](src/features.py) | Trailing-window features only — nothing looks forward |
| [src/ghmm.py](src/ghmm.py) | Gaussian HMM from scratch: EM fit, smoothed + filtered inference |
| [src/regime_hmm.py](src/regime_hmm.py) | Walk-forward protocol, label re-keying, regime summary table |
| [src/backtest.py](src/backtest.py) | Exposure → returns with costs, performance metrics |
| [src/plots.py](src/plots.py) | Regime-shaded price chart, equity + drawdown |
| [main.py](main.py) | The pipeline |

## Features

Log returns; 5- and 21-day realized volatility; volatility-of-volatility;
21-day skew and kurtosis; drawdown from the trailing 252-day high. India VIX
level and 5-day change are added when the download succeeds — it is the single
most informative extra column, so check the log line for it.

## Backtest convention

Exposure decided on day *t* earns the return of day *t+1*. Turnover is charged
at `COST_PER_TURN` (5 bps) per unit of exposure traded. Exposure by regime lives
in `EXPOSURE_BY_VOL_RANK` — currently 100% / 60% / 20% from calmest to most
stressed.

---

## Baseline result

First full run — Nifty 50, 2010-01-04 to 2026-08-24, 3 states, 157 refits,
3,278 out-of-sample days (2013-04-22 onward), India VIX included.

**Regime character (out-of-sample)**

| regime | days | share | ann. return | ann. vol | mean `rvol_21` | avg run (days) |
|---|---|---|---|---|---|---|
| 0 calm | 1258 | 38% | +15.7% | 11.0% | 0.106 | 28.6 |
| 1 transitional | 1420 | 43% | +2.7% | 15.0% | 0.143 | 24.9 |
| 2 stressed | 600 | 18% | +28.0% | 25.5% | 0.223 | 18.8 |

**Strategy vs. benchmark**

| | regime strategy | buy & hold |
|---|---|---|
| CAGR | 6.1% | **11.6%** |
| ann. vol | **9.7%** | 16.2% |
| Sharpe | 0.66 | **0.76** |
| max drawdown | **−19.0%** | −38.4% |
| Calmar | **0.32** | 0.30 |
| turnover p.a. | 4.7× | 0 |
| avg exposure | 0.68 | 1.00 |

### Reading this honestly

**The strategy loses.** It halves the drawdown — the March 2020 hole is −38% for
buy-and-hold and −19% here, clearly visible in `equity.png` — but it gives up
5.5 points of CAGR and *underperforms on Sharpe*. Risk-adjusted, holding the
index was better. Calmar is a hair better, which only says the drawdown
reduction was real; it does not rescue the strategy.

**Why it fails, and it's the interesting part.** Look at the regime table: the
*stressed* regime has the **highest** annualized return (+28%), not the lowest.
In this sample, high-volatility periods in the Nifty are dominated by violent
*recoveries* — most of all Apr–Dec 2020 — and realized volatility stays elevated
right through them. So an exposure rule that de-risks when vol is high
systematically sits out the best rallies. The premise "high vol ⇒ reduce
exposure" is imported from US equity intuition and does not transfer cleanly
here. Testing that premise and finding it false is a better result than a
tuned-up equity curve.

**Honest vs. lookahead labels agree on only 51.2% of days**, and the cheating
version posts Sharpe 0.75 vs. 0.66 and half the turnover. Half the labels change
when you remove hindsight. This one number is the strongest argument in the
project for why the filtered/walk-forward machinery is not optional.

**Caveat on regime stability.** `avg_run_days` of 19–29 looks healthy, but
`regimes.png` shows the average is propped up by a few long runs — there are
many one-to-three-day flickers, which is where the 4.7× turnover comes from.
Worth fixing before drawing stronger conclusions (see extension 3).

### Where to take it from here

The finding above sets up the obvious next experiment: **invert or flatten the
exposure map.** If stressed regimes carry positive returns, the interesting
question is whether regime information is useful for *sizing* at all in this
market, or only for drawdown control by an investor who explicitly wants it.
Edit `EXPOSURE_BY_VOL_RANK` in [config.py](config.py) and re-run — but note that
searching over exposure maps on the same data is exactly the overfitting the
walk-forward design was built to avoid, so treat any winner with suspicion and
confirm it with extension 4.

## Extensions, roughly by value

1. **Cross-sectional dispersion** of Nifty 50 constituent returns as a feature —
   high dispersion marks stock-picker's markets and often leads index vol.
2. **Sensitivity analysis.** Sweep `N_STATES` ∈ {2,3,4} and `REFIT_EVERY` ∈
   {5,21,63}, and report a grid. If results only work at one setting, they do
   not work.
3. **Regime-conditioned volatility targeting** instead of discrete exposure
   buckets — usually smoother and lower turnover.
4. **Statistical significance.** Block-bootstrap the return series and ask how
   often the strategy beats buy-and-hold by chance. Most single-backtest edges
   fail this.
5. Swap the Gaussian emissions for **Student-t** — equity returns have fat tails
   that a Gaussian HMM absorbs by inventing an extra "crisis" state.

## Honest limitations

Single market, single asset — nothing here is validated out-of-market. The
exposure map is chosen, not optimized, and optimizing it on the same data would
reintroduce the overfitting the walk-forward design removes. Costs are modeled
as a flat spread with no market-impact term. Regime labels lag turning points
by construction; an HMM detects that a state changed, it does not predict it.
