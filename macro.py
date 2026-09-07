"""Live macro data fetching and regime classification."""

import os

import certifi

# On some macOS Python installs, requests' default system cert lookup hangs
# instead of failing fast. Pointing it at certifi's bundle avoids that. This
# must happen before `requests` (or anything importing it) is imported.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

import datetime as dt
import io
import re
import time

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

_RETRY_WAIT_SECONDS = 2

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"

# The old IUMABEDR IADB query endpoints (fromshowcolumns.asp with csv=yes /
# json=true) are dead — bankofengland.co.uk's Akamai-fronted redesign now
# serves an HTML/JS shell for those URLs instead of raw CSV/JSON, regardless
# of headers. These two endpoints are BoE's actual current, live sources for
# Bank Rate: a published rate-history table, and the "Current Bank Rate"
# stat on the monetary policy page, kept as an independent cross-check.
BOE_PRIMARY_URL = "https://www.bankofengland.co.uk/boeapps/database/Bank-Rate.asp"
BOE_SECONDARY_URL = "https://www.bankofengland.co.uk/monetary-policy/the-interest-rate-bank-rate"

# FRED's edge (Akamai) treats an unsupported browser-spoofing User-Agent as
# more suspicious than an honest one and silently stalls the connection —
# so FRED requests are sent with no custom User-Agent at all (requests'
# default is fine). Bank of England's site 403s with no User-Agent at all,
# so it gets a real browser one.
BOE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}

BOE_ERROR_MESSAGE = (
    "Unable to fetch the current UK base rate from the Bank of England. "
    "Please check your internet connection and refresh the page. The app "
    "requires live data to generate an accurate recommendation."
)


class BoEFetchError(Exception):
    """Raised when both Bank of England endpoints fail. No fallback is used."""


# ---------------------------------------------------------------------------
# FRED
# ---------------------------------------------------------------------------

# Some FRED series (e.g. discontinued mirrors) still return HTTP 200 with a
# long history but haven't actually been updated in months or years. Treating
# a stale "latest" point as current data would be actively misleading, so
# anything older than this is treated the same as a failed fetch.
STALE_THRESHOLD_DAYS = 400


def _fetch_fred_raw(series_id: str, timeout: int = 15) -> pd.Series:
    url = FRED_URL.format(series_id)
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), na_values=".")
    df.columns = ["date", series_id]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    df = df.dropna(subset=["date", series_id]).sort_values("date")
    return df.set_index("date")[series_id]


def _is_stale(latest_date) -> bool:
    age_days = (pd.Timestamp.now() - latest_date).days
    return age_days > STALE_THRESHOLD_DAYS


def fred_latest(series_id: str):
    try:
        s = _fetch_fred_raw(series_id)
        if s.empty or _is_stale(s.index[-1]):
            return None
        return float(s.iloc[-1])
    except Exception:
        return None


def fred_yoy(series_id: str, periods: int = 12):
    """Year-on-year % change using the last `periods` months of data.
    `len(s) <= periods` (12 by default) requires strictly more than 12 data
    points to proceed, i.e. at least 13 months — the series is excluded
    rather than computing a YoY change from less history than that."""
    try:
        s = _fetch_fred_raw(series_id)
        if len(s) <= periods or _is_stale(s.index[-1]):
            return None
        latest = s.iloc[-1]
        prior = s.iloc[-(periods + 1)]
        if prior == 0 or pd.isna(prior) or pd.isna(latest):
            return None
        return float((latest / prior - 1) * 100)
    except Exception:
        return None


def fred_qoq(series_id: str):
    """Quarter-on-quarter % change for a level series (e.g. UK GDP index)."""
    return fred_yoy(series_id, periods=1)


# ---------------------------------------------------------------------------
# yfinance
# ---------------------------------------------------------------------------

def _yf_close(ticker: str, period: str = "2y") -> pd.Series:
    hist = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True)
    if hist is None or hist.empty:
        time.sleep(_RETRY_WAIT_SECONDS)
        hist = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True)
    if hist is None or hist.empty:
        return pd.Series(dtype=float)
    return hist["Close"].dropna()


def yf_latest_close(ticker: str, period: str = "5d"):
    try:
        close = _yf_close(ticker, period=period)
        if close.empty:
            return None
        return float(close.iloc[-1])
    except Exception:
        return None


def yf_returns(ticker: str, horizons_days: dict, period: str = "2y") -> dict:
    try:
        close = _yf_close(ticker, period=period)
        out = {}
        for label, days in horizons_days.items():
            if len(close) > days:
                out[label] = float((close.iloc[-1] / close.iloc[-days - 1] - 1) * 100)
            else:
                out[label] = None
        return out
    except Exception:
        return {label: None for label in horizons_days}


# ---------------------------------------------------------------------------
# Bank of England — no fallback permitted
# ---------------------------------------------------------------------------

def _parse_boe_primary(text: str) -> float:
    """Bank-Rate.asp publishes the full 'Official Bank Rate history' table
    (Date Changed, Rate), most recent change first."""
    tables = pd.read_html(io.StringIO(text))
    for table in tables:
        cols = [str(c).strip().lower() for c in table.columns]
        if not any("date" in c for c in cols) or not any("rate" in c for c in cols):
            continue
        date_col = table.columns[[i for i, c in enumerate(cols) if "date" in c][0]]
        rate_col = table.columns[[i for i, c in enumerate(cols) if "rate" in c][0]]

        parsed = table[[date_col, rate_col]].copy()
        parsed[date_col] = pd.to_datetime(parsed[date_col], format="%d %b %y", errors="coerce")
        parsed[rate_col] = pd.to_numeric(parsed[rate_col], errors="coerce")
        parsed = parsed.dropna(subset=[rate_col])
        if parsed.empty:
            continue
        if parsed[date_col].notna().any():
            parsed = parsed.sort_values(date_col)
        return float(parsed.iloc[-1][rate_col])

    raise BoEFetchError("No Bank Rate history table found in BoE primary response")


def _parse_boe_secondary(text: str) -> float:
    """The monetary policy page renders a 'Current Bank Rate' stat widget
    (<h2 class="stat-intro">Current Bank Rate<span class="stat-figure">X%</span>)
    independent of the Bank-Rate.asp history table above."""
    match = re.search(
        r"Current Bank Rate\s*<span[^>]*class=\"stat-figure\"[^>]*>\s*([\d.]+)\s*%",
        text, re.IGNORECASE,
    )
    if not match:
        raise BoEFetchError("Could not find the Current Bank Rate stat on the BoE monetary policy page")
    return float(match.group(1))


def fetch_boe_base_rate() -> float:
    try:
        resp = requests.get(BOE_PRIMARY_URL, headers=BOE_HEADERS, timeout=15)
        resp.raise_for_status()
        return _parse_boe_primary(resp.text)
    except Exception:
        pass

    try:
        resp = requests.get(BOE_SECONDARY_URL, headers=BOE_HEADERS, timeout=15)
        resp.raise_for_status()
        return _parse_boe_secondary(resp.text)
    except Exception as exc:
        raise BoEFetchError(BOE_ERROR_MESSAGE) from exc


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

@st.cache_data(ttl=21600, show_spinner="Fetching live macro data...")
def get_macro_data() -> dict:
    data = {}

    # Bank of England — must succeed, no fallback. Raises BoEFetchError on failure.
    data["uk_base_rate"] = fetch_boe_base_rate()

    # FRED — yields and rates
    data["t10y2y"] = fred_latest("T10Y2Y")
    data["dgs10"] = fred_latest("DGS10")
    data["uk_10y_gilt"] = fred_latest("IRLTLT01GBM156N")
    data["fed_funds_rate"] = fred_latest("FEDFUNDS")

    # FRED — inflation
    data["us_cpi_yoy"] = fred_yoy("CPIAUCSL")
    data["uk_cpi_yoy"] = fred_yoy("GBRCPIALLMINMEI")
    data["us_core_pce_yoy"] = fred_yoy("PCEPI")

    # FRED — growth
    data["us_gdp_growth"] = fred_latest("A191RL1Q225SBEA")
    data["uk_gdp_growth"] = fred_qoq("CLVMNACSCAB1GQUK")
    data["us_unemployment"] = fred_latest("UNRATE")

    # FRED — credit and liquidity
    data["us_hy_credit_spread"] = fred_latest("BAMLH0A0HYM2")
    data["us_dollar_index"] = fred_latest("DTWEXBGS")

    # yfinance
    data["vix"] = yf_latest_close("^VIX")

    ftse = yf_returns("^FTSE", {"1m": 21, "3m": 63, "12m": 252})
    data["ftse_1m"], data["ftse_3m"], data["ftse_12m"] = ftse["1m"], ftse["3m"], ftse["12m"]

    spx = yf_returns("^GSPC", {"1m": 21, "3m": 63, "12m": 252})
    data["spx_1m"], data["spx_3m"], data["spx_12m"] = spx["1m"], spx["3m"], spx["12m"]

    data["gold_3m"] = yf_returns("GLD", {"3m": 63})["3m"]
    data["tlt_3m"] = yf_returns("TLT", {"3m": 63})["3m"]

    # Format matches the spec exactly: "14:32 on 25 Aug 2026" — displayed by
    # the app as "Data as of {this}." so a user can tell at a glance if
    # they're looking at a stale cached fetch.
    data["_fetched_at"] = dt.datetime.now().strftime("%H:%M on %d %b %Y")

    return data


# ---------------------------------------------------------------------------
# Regime classification
# ---------------------------------------------------------------------------

def yield_curve_signal(spread):
    if spread is None:
        return None
    if spread < -0.2:
        return "inverted"
    if spread <= 0.3:
        return "flat"
    return "positive"


def inflation_signal(cpi_yoy):
    if cpi_yoy is None:
        return None
    if cpi_yoy > 4:
        return "high"
    if cpi_yoy >= 2:
        return "moderate"
    return "low"


def risk_signal(vix):
    if vix is None:
        return None
    if vix > 25:
        return "risk-off"
    if vix >= 15:
        return "neutral"
    return "risk-on"


def determine_regime(macro_data: dict):
    spread = macro_data.get("t10y2y")
    cpi = macro_data.get("us_cpi_yoy")
    vix = macro_data.get("vix")

    yc = yield_curve_signal(spread)
    inf = inflation_signal(cpi)
    risk = risk_signal(vix)

    if risk == "risk-off":
        regime = "Risk-off"
    elif inf == "high" and yc == "inverted":
        regime = "Stagflation"
    elif yc in ("flat", "inverted") and inf in ("moderate", "high") and risk in ("neutral", "risk-off"):
        regime = "Late cycle"
    elif yc == "positive" and inf in ("low", "moderate") and risk == "risk-on":
        regime = "Recovery"
    elif yc == "positive" and inf == "moderate" and risk == "neutral":
        regime = "Expansion"
    elif yc == "positive":
        regime = "Expansion"
    elif inf == "high":
        regime = "Stagflation"
    elif yc in ("flat", "inverted"):
        regime = "Late cycle"
    else:
        regime = "Recovery"

    return {
        "regime": regime,
        "yield_curve_signal": yc,
        "inflation_signal": inf,
        "risk_signal": risk,
    }
