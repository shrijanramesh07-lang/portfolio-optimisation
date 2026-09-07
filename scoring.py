"""Asset scoring and selection (Step 5)."""

import numpy as np

from market_data import get_fundamentals, synthetic_cash_returns
from universe import ASSET_UNIVERSE, SECTOR_TILTS


def _compute_sharpe(asset: dict, price_history) -> float | None:
    if asset["type"] == "cash":
        n = len(price_history) if not price_history.empty else 756
        r = synthetic_cash_returns(n)
    else:
        ticker = asset["ticker"]
        if ticker not in price_history.columns:
            return None
        r = price_history[ticker].pct_change().dropna()
        if r.empty:
            return None

    std = r.std()
    if std == 0 or np.isnan(std):
        return None
    return float((r.mean() / std) * np.sqrt(252))


def score_assets(regime: str, price_history) -> list[dict]:
    tilts = SECTOR_TILTS.get(regime, {})
    scored = []

    for asset in ASSET_UNIVERSE:
        base_score = tilts.get(asset["sector"], 0)
        fundamentals_bonus = 0.0

        if asset["type"] == "equity":
            info = get_fundamentals(asset["ticker"])
            roe = info.get("returnOnEquity")
            rev_growth = info.get("revenueGrowth")
            d2e = info.get("debtToEquity")
            if roe is not None and roe > 0.15:
                fundamentals_bonus += 0.5
            if rev_growth is not None and rev_growth > 0.05:
                fundamentals_bonus += 0.5
            if d2e is not None and d2e < 1.0:
                fundamentals_bonus += 0.5

        sharpe = _compute_sharpe(asset, price_history)
        sharpe_bonus = 0.0
        if sharpe is not None:
            if sharpe > 0.8:
                sharpe_bonus += 1.0
            elif sharpe > 0.5:
                sharpe_bonus += 0.5

        final_score = base_score + fundamentals_bonus + sharpe_bonus

        scored.append({
            **asset,
            "base_score": base_score,
            "fundamentals_bonus": fundamentals_bonus,
            "sharpe": sharpe,
            "sharpe_bonus": sharpe_bonus,
            "final_score": final_score,
        })

    return scored


def select_assets(scored_assets: list[dict], min_positive: int = 8) -> list[dict]:
    positive = [a for a in scored_assets if a["final_score"] > 0]
    if len(positive) >= min_positive:
        return sorted(positive, key=lambda a: a["final_score"], reverse=True)
    return sorted(scored_assets, key=lambda a: a["final_score"], reverse=True)[:min_positive]
