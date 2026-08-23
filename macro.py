"""Live macro data layer — FRED, Bank of England, and yfinance indicators, plus a simple regime classifier."""

import io
from datetime import date, timedelta

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
BOE_IADB_URL = "https://www.bankofengland.co.uk/boeapps/database/fromshowcolumns.asp"

_REQUEST_TIMEOUT = 10


def _fetch_fred_series(series_id: str) -> "pd.Series | None":
    try:
        resp = requests.get(FRED_CSV_URL, params={"id": series_id}, timeout=_REQUEST_TIMEOUT)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        df.columns = ["DATE", "VALUE"]
        df["VALUE"] = pd.to_numeric(df["VALUE"], errors="coerce")
        df = df.dropna(subset=["VALUE"])
        if df.empty:
            return None
        return pd.Series(df["VALUE"].values, index=pd.to_datetime(df["DATE"]))
    except Exception:
        return None


def fetch_fred_latest(series_id: str) -> "float | None":
    s = _fetch_fred_series(series_id)
    if s is None or s.empty:
        return None
    return float(s.iloc[-1])


def fetch_fred_cpi_yoy() -> "float | None":
    s = _fetch_fred_series("CPIAUCSL")
    if s is None or len(s) < 13:
        return None
    latest = float(s.iloc[-1])
    year_ago = float(s.iloc[-13])
    if year_ago == 0:
        return None
    return (latest / year_ago - 1) * 100


def fetch_boe_series(series_code: str) -> "float | None":
    try:
        params = {
            "Travel": "NIxAZxSUx",
            "FromSeries": "1",
            "ToSeries": "50",
            "DAT": "RNG",
            "FD": "1",
            "FM": "Jan",
            "FY": "2015",
            "TD": "31",
            "TM": "Dec",
            "TY": str(date.today().year),
            "CSVF": "TT",
            "UsingCodes": "Y",
            "VPD": "Y",
            "Filter": "N",
            "SeriesCodes": series_code,
        }
        resp = requests.get(BOE_IADB_URL, params=params, timeout=_REQUEST_TIMEOUT)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        df.columns = ["DATE", "VALUE"]
        df["VALUE"] = pd.to_numeric(df["VALUE"], errors="coerce")
        df = df.dropna(subset=["VALUE"])
        if df.empty:
            return None
        return float(df["VALUE"].iloc[-1])
    except Exception:
        return None


def fetch_yf_trailing_return(ticker: str) -> "float | None":
    try:
        end = date.today()
        start = end - timedelta(days=370)
        raw = yf.download(ticker, start=start.isoformat(), end=end.isoformat(), auto_adjust=True, progress=False)
        if raw is None or raw.empty:
            return None
        closes = raw["Close"].squeeze().dropna()
        if len(closes) < 2:
            return None
        return float(closes.iloc[-1] / closes.iloc[0] - 1) * 100
    except Exception:
        return None


def fetch_yf_last(ticker: str) -> "float | None":
    try:
        end = date.today()
        start = end - timedelta(days=30)
        raw = yf.download(ticker, start=start.isoformat(), end=end.isoformat(), auto_adjust=True, progress=False)
        if raw is None or raw.empty:
            return None
        closes = raw["Close"].squeeze().dropna()
        if closes.empty:
            return None
        return float(closes.iloc[-1])
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=3600)
def get_macro_context() -> dict:
    """Pulls every macro indicator independently, silently dropping any that fail."""
    context: dict = {}

    fred_map = {
        "us_10y_yield": "IRLTLT01USM156N",
        "us_gdp_growth": "A191RL1Q225SBEA",
        "yield_curve_spread": "T10Y2Y",
        "global_pmi_proxy": "MANEMP",
    }
    for key, series_id in fred_map.items():
        val = fetch_fred_latest(series_id)
        if val is not None:
            context[key] = val

    cpi_yoy = fetch_fred_cpi_yoy()
    if cpi_yoy is not None:
        context["us_cpi_yoy"] = cpi_yoy

    boe_map = {
        "uk_base_rate": "IUMABEDR",
        "uk_cpi": "CZBH",
    }
    for key, series_code in boe_map.items():
        val = fetch_boe_series(series_code)
        if val is not None:
            context[key] = val

    yf_return_map = {
        "ftse_12m_return": "^FTSE",
        "sp500_12m_return": "^GSPC",
    }
    for key, ticker in yf_return_map.items():
        val = fetch_yf_trailing_return(ticker)
        if val is not None:
            context[key] = val

    vix = fetch_yf_last("^VIX")
    if vix is not None:
        context["vix"] = vix

    return context


def classify_regime(macro: dict) -> dict:
    """Rule-based read of the current macro environment from whichever indicators are available."""
    spread = macro.get("yield_curve_spread")
    cpi = macro.get("us_cpi_yoy")
    vix = macro.get("vix")

    yield_curve_signal = None
    if spread is not None:
        if spread < 0:
            yield_curve_signal = "inverted — historically precedes recession within 12-18 months"
        elif spread <= 0.5:
            yield_curve_signal = "flat — late cycle, growth slowing"
        else:
            yield_curve_signal = "positive — mid cycle, growth supported"

    inflation_signal = None
    if cpi is not None:
        if cpi > 4:
            inflation_signal = "elevated — real returns under pressure, inflation hedges favoured"
        elif cpi >= 2:
            inflation_signal = "moderating — approaching target, rate cuts possible"
        else:
            inflation_signal = "below target — deflationary pressure, growth assets favoured"

    risk_signal = None
    if vix is not None:
        if vix > 25:
            risk_signal = "elevated risk aversion — defensive positioning favoured"
        elif vix >= 15:
            risk_signal = "normal volatility — balanced positioning appropriate"
        else:
            risk_signal = "low volatility — risk appetite high, growth assets favoured"

    yc_inverted = spread is not None and spread < 0
    yc_flat = spread is not None and 0 <= spread <= 0.5
    yc_positive = spread is not None and spread > 0.5
    cpi_high = cpi is not None and cpi > 4
    cpi_moderate = cpi is not None and 2 <= cpi <= 4
    cpi_falling = cpi is not None and cpi < 4
    vix_low = vix is not None and vix < 15
    vix_high = vix is not None and vix > 25

    if vix_high:
        regime = "Risk-off"
    elif cpi_high and (yc_inverted or yc_flat):
        regime = "Stagflation"
    elif (yc_flat or yc_inverted) and cpi_moderate:
        regime = "Late cycle"
    elif yc_inverted and vix_low:
        regime = "Slowdown"
    elif yc_positive and cpi_falling and vix_low:
        regime = "Recovery"
    elif yc_positive and cpi_moderate and not vix_low and not vix_high:
        regime = "Expansion"
    else:
        regime = "Mixed / transitional"

    return {
        "yield_curve_signal": yield_curve_signal,
        "inflation_signal": inflation_signal,
        "risk_signal": risk_signal,
        "regime": regime,
    }


def regime_summary_sentence(regime_info: dict) -> str:
    regime = regime_info.get("regime", "Mixed / transitional")
    parts = [p for p in (regime_info.get("yield_curve_signal"), regime_info.get("inflation_signal")) if p]
    if parts:
        short = " and ".join(p.split(" — ")[0] for p in parts)
        return f"The current environment is best described as **{regime}**, with {short} conditions."
    return f"The current environment is best described as **{regime}**."
