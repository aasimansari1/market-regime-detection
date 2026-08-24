"""Data acquisition. Downloads once, caches to data/raw, reads from cache after."""

import pandas as pd
import yfinance as yf

import config


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    """yfinance returns a MultiIndex column frame for some versions/tickers."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.droplevel(1, axis=1)
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
    return df


def _download(ticker: str, name: str, refresh: bool = False) -> pd.DataFrame | None:
    cache = config.RAW / f"{name}.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    df = yf.download(
        ticker,
        start=config.START,
        end=config.END,
        auto_adjust=False,
        progress=False,
    )
    if df is None or df.empty:
        print(f"  [warn] no data returned for {ticker}")
        return None

    df = _flatten(df).dropna(how="all")
    df.index.name = "date"
    df.to_csv(cache)
    return df


def load(refresh: bool = False) -> pd.DataFrame:
    """Return a daily frame with the index OHLCV and, if available, a vix column.

    India VIX is treated as optional on purpose: the yfinance ticker is flaky,
    and the pipeline must still run without it.
    """
    idx = _download(config.INDEX_TICKER, "index", refresh)
    if idx is None:
        raise RuntimeError(
            f"Could not download {config.INDEX_TICKER}. Check network, or drop a CSV "
            f"with date/open/high/low/close/volume at {config.RAW / 'index.csv'}."
        )
    print(f"  index: {len(idx)} rows, {idx.index.min().date()} -> {idx.index.max().date()}")

    out = idx[["open", "high", "low", "close", "volume"]].copy()

    vix = _download(config.VIX_TICKER, "vix", refresh)
    if vix is not None and "close" in vix:
        out["vix"] = vix["close"].reindex(out.index).ffill(limit=3)
        print(f"  vix:   {out['vix'].notna().sum()} usable rows")
    else:
        print("  vix:   unavailable, continuing without VIX features")

    return out.dropna(subset=["close"])
