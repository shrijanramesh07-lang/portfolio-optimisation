"""Walk-forward rolling-window backtest.

For each window, Risk Parity weights are re-optimised on a training period
and then evaluated out-of-sample on the following test period — the test
window starts the trading day immediately after the training window ends,
so the two never share a boundary date. The equal-weight benchmark is
computed over exactly the same test-period rows and exactly the same asset
columns as the optimised portfolio, so the two are always a fair comparison.
"""

import numpy as np
import pandas as pd

import optimizer

TRAIN_WINDOW_DAYS = 252
TEST_WINDOW_DAYS = 63
MIN_TEST_WINDOW_DAYS = 20


def generate_windows(n_rows: int, train_size: int = TRAIN_WINDOW_DAYS, test_size: int = TEST_WINDOW_DAYS):
    """Positional (train_start, train_end, test_start, test_end) index
    tuples, all half-open [start, end). test_start always equals train_end,
    so the test window begins the very next row after training ends — the
    two ranges never overlap and never share a boundary date."""
    windows = []
    start = 0
    while True:
        train_start = start
        train_end = train_start + train_size
        if train_end >= n_rows:
            break
        test_start = train_end
        test_end = min(test_start + test_size, n_rows)
        windows.append((train_start, train_end, test_start, test_end))
        start += test_size
    return windows


def run_rolling_backtest(returns_df: pd.DataFrame, user_risk: float):
    """Returns a dict with the concatenated out-of-sample portfolio and
    equal-weight daily return series, the number of windows actually used,
    and the covered date range — or None if there wasn't enough data for
    even one valid window."""
    if returns_df is None or returns_df.empty:
        return None

    n_rows = len(returns_df)
    n_assets = returns_df.shape[1]
    windows = generate_windows(n_rows)

    portfolio_parts = []
    equal_weight_parts = []
    used_windows = 0

    for train_start, train_end, test_start, test_end in windows:
        # Skip windows with too little out-of-sample data to be meaningful.
        if test_end - test_start < MIN_TEST_WINDOW_DAYS:
            continue

        train_returns = returns_df.iloc[train_start:train_end]
        test_returns = returns_df.iloc[test_start:test_end]

        if train_returns.empty or test_returns.empty:
            continue

        weights, _ = optimizer.risk_parity_weights(train_returns, user_risk)
        equal_weights = np.ones(n_assets) / n_assets

        # Both benchmarks are computed from the identical test_returns slice
        # — same date range, same asset columns — by construction.
        portfolio_parts.append(test_returns.fillna(0).dot(weights))
        equal_weight_parts.append(test_returns.fillna(0).dot(equal_weights))
        used_windows += 1

    if used_windows == 0:
        return None

    portfolio_daily = pd.concat(portfolio_parts).sort_index()
    equal_weight_daily = pd.concat(equal_weight_parts).sort_index()

    return {
        "portfolio_daily": portfolio_daily,
        "equal_weight_daily": equal_weight_daily,
        "n_windows": used_windows,
        "start_date": portfolio_daily.index[0],
        "end_date": portfolio_daily.index[-1],
    }
