"""Fundamental quality screen — scores each auto-selected stock on basic quality metrics
from yfinance and translates the score into a cap multiplier for the (unchanged) dynamic
constraint formula."""

import pandas as pd
import streamlit as st
import yfinance as yf

SECTOR_MEDIAN_PE = {
    "Technology": 28,
    "Healthcare": 22,
    "Financials": 12,
    "Consumer Staples": 20,
    "Energy": 11,
    "Industrials": 18,
    "Consumer Discretionary": 24,
    "Materials": 15,
    "Real Estate": 35,
    "Utilities": 16,
    "Communications": 18,
    "Telecom": 18,
}

METRIC_KEYS = ("trailingPE", "returnOnEquity", "revenueGrowth", "debtToEquity", "trailingEps")


@st.cache_data(show_spinner=False)
def get_quality_metrics_batch(tickers: tuple) -> dict:
    out = {}
    for t in tickers:
        try:
            info = yf.Ticker(t).info or {}
            out[t] = {k: info.get(k) for k in METRIC_KEYS}
        except Exception:
            out[t] = {k: None for k in METRIC_KEYS}
    return out


def quality_score(metrics: dict, sector: str) -> int:
    score = 0

    roe = metrics.get("returnOnEquity")
    if roe is not None and roe > 0.15:
        score += 2

    rev_growth = metrics.get("revenueGrowth")
    if rev_growth is not None and rev_growth > 0.05:
        score += 1

    debt_to_equity = metrics.get("debtToEquity")
    if debt_to_equity is not None and debt_to_equity < 1.0:
        score += 1

    eps = metrics.get("trailingEps")
    if eps is not None and eps > 0:
        score += 1

    pe = metrics.get("trailingPE")
    median_pe = SECTOR_MEDIAN_PE.get(sector)
    if pe is not None and median_pe is not None and pe < median_pe:
        score += 1

    return score


def quality_label(score: int) -> str:
    if score <= 1:
        tier = "Weak"
    elif score <= 3:
        tier = "Adequate"
    else:
        tier = "Strong"
    return f"Quality score: {score}/5 — {tier} fundamentals"


def weight_multiplier(score: int) -> float:
    if score <= 1:
        return 0.5
    if score <= 3:
        return 1.0
    return 1.2


def build_quality_multipliers(tickers: list, sector_map: dict) -> "pd.Series":
    metrics_batch = get_quality_metrics_batch(tuple(sorted(tickers)))
    scores = {t: quality_score(metrics_batch.get(t, {}), sector_map.get(t, "")) for t in tickers}
    multipliers = {t: weight_multiplier(s) for t, s in scores.items()}
    return pd.Series(scores, dtype=int), pd.Series(multipliers, dtype=float)
