"""Historical price data and fundamentals from yfinance, shared across scoring,
optimisation and the backtest page."""

import time

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

CASH_ANNUAL_RETURN = 0.042
CASH_DAILY_VOL = 0.0001

# An asset with fewer trading days than this doesn't have enough history for
# a meaningful Sharpe ratio, covariance estimate, or backtest — it's dropped
# from the universe rather than risking a noisy or NaN-poisoned calculation.
MIN_PRICE_ROWS = 60

_RETRY_WAIT_SECONDS = 2


def _download(tickers, period):
    return yf.download(
        tickers, period=period, interval="1d", auto_adjust=True,
        progress=False, group_by="ticker", threads=True,
    )


def _download_with_retry(tickers, period):
    """yfinance batch downloads occasionally come back empty on a transient
    hiccup. One retry after a short wait clears most of these; if it's still
    empty the caller treats it exactly like a normal failed fetch."""
    raw = _download(tickers, period)
    if raw is None or raw.empty:
        time.sleep(_RETRY_WAIT_SECONDS)
        raw = _download(tickers, period)
    return raw


@st.cache_data(ttl=21600, show_spinner="Fetching historical price data...")
def get_price_history(tickers: tuple, period: str = "3y") -> pd.DataFrame:
    """Daily close prices for a tuple of tickers. Tickers that fail to fetch,
    or that come back with fewer than MIN_PRICE_ROWS rows of data, are
    silently absent from the returned columns."""
    tickers = [t for t in tickers if t]
    if not tickers:
        return pd.DataFrame()

    raw = _download_with_retry(tickers, period)
    if raw is None or raw.empty:
        return pd.DataFrame()

    closes = {}
    for t in tickers:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                s = raw[t]["Close"]
            elif len(tickers) == 1:
                s = raw["Close"]
            else:
                continue
            s = s.dropna()
            if len(s) >= MIN_PRICE_ROWS:
                closes[t] = s
        except Exception:
            continue

    if not closes:
        return pd.DataFrame()
    return pd.DataFrame(closes)


@st.cache_data(ttl=21600, show_spinner=False)
def get_fundamentals(ticker: str) -> dict:
    try:
        info = yf.Ticker(ticker).info
        return {
            "returnOnEquity": info.get("returnOnEquity"),
            "revenueGrowth": info.get("revenueGrowth"),
            "debtToEquity": info.get("debtToEquity"),
        }
    except Exception:
        return {}


def synthetic_cash_returns(n_days: int, seed: int = 42) -> pd.Series:
    """Deterministic synthetic daily return series for the Cash 'asset':
    mean 4.2%/252 annualised, volatility 0.0001 daily."""
    rng = np.random.default_rng(seed)
    daily_mean = CASH_ANNUAL_RETURN / 252
    values = rng.normal(daily_mean, CASH_DAILY_VOL, max(n_days, 1))
    return pd.Series(values)


def daily_returns(price_df: pd.DataFrame) -> pd.DataFrame:
    return price_df.pct_change().dropna(how="all")


def build_returns_frame(selected_assets: list, period: str = "3y", price_df: pd.DataFrame = None) -> pd.DataFrame:
    """Aligned daily returns for every selected asset (columns keyed by
    ticker, or 'Cash' for the synthetic asset), in the same order as
    selected_assets. Assets whose price data could not be fetched at all
    are simply absent from the result — callers should re-check membership.

    If `price_df` (e.g. already fetched for the whole universe) is given, it
    is sliced to the needed tickers instead of triggering a fresh fetch."""
    non_cash = [a for a in selected_assets if a["type"] != "cash"]
    tickers = tuple(a["ticker"] for a in non_cash)

    if price_df is not None:
        available = [t for t in tickers if t in price_df.columns]
        price_df = price_df[available].copy() if available else pd.DataFrame()
    else:
        price_df = get_price_history(tickers, period=period)

    if not price_df.empty:
        price_df = price_df.ffill().dropna(how="any")
        asset_returns = price_df.pct_change().dropna(how="all")
    else:
        asset_returns = pd.DataFrame()

    n = len(asset_returns) if not asset_returns.empty else 756

    columns = {}
    for asset in selected_assets:
        if asset["type"] == "cash":
            cash_series = synthetic_cash_returns(n)
            if not asset_returns.empty:
                cash_series.index = asset_returns.index
            columns["Cash"] = cash_series
        elif asset["ticker"] in asset_returns.columns:
            columns[asset["ticker"]] = asset_returns[asset["ticker"]]

    if not columns:
        return pd.DataFrame()
    return pd.DataFrame(columns)
