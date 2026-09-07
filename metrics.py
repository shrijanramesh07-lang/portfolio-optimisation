"""Portfolio performance metrics derived from historical daily returns."""

import numpy as np
import pandas as pd


def portfolio_daily_returns(returns_df: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    if returns_df is None or returns_df.empty or weights is None or len(weights) == 0:
        return pd.Series(dtype=float)
    return returns_df.fillna(0).dot(weights)


def annualised_return(daily: pd.Series) -> float:
    if daily is None or daily.empty or daily.isna().all():
        return 0.0
    mean_daily = daily.mean()
    if pd.isna(mean_daily):
        return 0.0
    return float(((1 + mean_daily) ** 252 - 1) * 100)


def annualised_volatility(daily: pd.Series) -> float:
    if daily is None or daily.empty or len(daily) < 2:
        return 0.0
    vol = daily.std()
    return float(vol * np.sqrt(252) * 100) if not pd.isna(vol) else 0.0


def max_drawdown(daily: pd.Series) -> float:
    if daily is None or daily.empty:
        return 0.0
    cumulative = (1 + daily.fillna(0)).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative / running_max - 1) * 100
    result = drawdown.min()
    return float(result) if not pd.isna(result) else 0.0


def cumulative_growth(daily: pd.Series) -> pd.Series:
    if daily is None or daily.empty:
        return pd.Series(dtype=float)
    return (1 + daily.fillna(0)).cumprod()


def portfolio_character(selected_assets: list, weights: np.ndarray, user_risk: float) -> str:
    if not selected_assets or weights is None or len(weights) == 0:
        return "Balanced"
    defensive_sectors = {"Bonds", "Cash", "Consumer Staples", "Utilities", "Gold"}
    defensive_weight = sum(
        w for a, w in zip(selected_assets, weights) if a["sector"] in defensive_sectors
    )
    if defensive_weight >= 0.5 or user_risk <= 0.33:
        return "Defensive"
    if defensive_weight <= 0.25 and user_risk >= 0.67:
        return "Growth"
    return "Balanced"
