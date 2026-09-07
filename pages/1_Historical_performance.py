import os

import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backtest
import market_data
import metrics
import styling

st.set_page_config(page_title="Historical performance", layout="wide", initial_sidebar_state="expanded")
styling.inject_css()

# Session state defaults, mirroring app.py — this page can be reached
# directly (e.g. a bookmarked URL) without app.py having run first in this
# session, so every key it reads must have a safe default.
if "calculated" not in st.session_state:
    st.session_state["calculated"] = False
if "selected_assets" not in st.session_state:
    st.session_state["selected_assets"] = []
if "weights" not in st.session_state:
    st.session_state["weights"] = np.array([])
if "returns_df" not in st.session_state:
    st.session_state["returns_df"] = pd.DataFrame()
if "user_risk" not in st.session_state:
    st.session_state["user_risk"] = 0.5

st.title("Historical performance")

selected_assets = st.session_state["selected_assets"]
weights = st.session_state["weights"]
returns_df = st.session_state["returns_df"]
user_risk = st.session_state["user_risk"]

if (
    not st.session_state.get("calculated")
    or not selected_assets
    or weights is None or len(weights) == 0
    or returns_df is None or returns_df.empty
):
    st.write("Calculate your portfolio on the main page first to see historical performance.")
    st.stop()

# ---------------------------------------------------------------------------
# Walk-forward rolling-window backtest
# ---------------------------------------------------------------------------

result = backtest.run_rolling_backtest(returns_df, user_risk)

if result is None:
    st.write(
        "There isn't enough historical data for the selected assets to run a "
        "meaningful backtest yet — try again once more price history has "
        "been fetched."
    )
    st.stop()

portfolio_daily = result["portfolio_daily"]
equal_weight_daily = result["equal_weight_daily"]

ftse_price = market_data.get_price_history(("^FTSE",), period="3y")
if not ftse_price.empty:
    ftse_aligned = ftse_price["^FTSE"].reindex(portfolio_daily.index, method="ffill")
    ftse_daily = ftse_aligned.pct_change().reindex(portfolio_daily.index).fillna(0)
else:
    ftse_daily = pd.Series(0.0, index=portfolio_daily.index)

series = {
    "Your portfolio": portfolio_daily,
    "FTSE 100": ftse_daily,
    "Equal weight": equal_weight_daily,
}

styling.secondary_text(
    f"Backtest ran across {result['n_windows']} test windows covering "
    f"{result['start_date'].strftime('%d %b %Y')} to {result['end_date'].strftime('%d %b %Y')}."
)

# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------

styling.section_heading("Growth of your portfolio vs the market")
styling.secondary_text(
    "Each test period shows how weights re-optimised on the prior year would "
    "have performed out of sample — not a guarantee of future returns."
)

colors = {
    "Your portfolio": styling.ACCENT,
    "FTSE 100": styling.SECONDARY_TEXT,
    "Equal weight": styling.POSITIVE,
}

fig = go.Figure()
for label, daily in series.items():
    growth = metrics.cumulative_growth(daily)
    fig.add_trace(go.Scatter(
        x=growth.index, y=(growth - 1) * 100,
        mode="lines", name=label,
        line=dict(color=colors[label], width=2.2),
    ))

fig.update_layout(
    paper_bgcolor=styling.CARD_BG,
    plot_bgcolor=styling.CARD_BG,
    font=dict(color=styling.TEXT),
    legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.02),
    xaxis=dict(gridcolor=styling.DIVIDER, title=None),
    yaxis=dict(gridcolor=styling.DIVIDER, title="Cumulative return (%)", ticksuffix="%", tickformat=".1f"),
    margin=dict(l=10, r=10, t=10, b=10),
    height=460,
)
st.plotly_chart(fig, width='stretch')

styling.divider()

# ---------------------------------------------------------------------------
# Metrics table
# ---------------------------------------------------------------------------

styling.section_heading("The numbers behind the chart")

rows = []
stats = {}
for label, daily in series.items():
    ann_return = metrics.annualised_return(daily)
    ann_vol = metrics.annualised_volatility(daily)
    max_dd = metrics.max_drawdown(daily)
    stats[label] = {"return": ann_return, "vol": ann_vol, "dd": max_dd}
    rows.append({
        "": label,
        "Annual return": f"{ann_return:.1f}%",
        "Volatility": f"{ann_vol:.1f}%",
        "Max drawdown": f"{max_dd:.1f}%",
    })

st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')

styling.divider()

# ---------------------------------------------------------------------------
# Plain English summary
# ---------------------------------------------------------------------------

styling.section_heading("What this backtest shows")

p, f, e = stats["Your portfolio"], stats["FTSE 100"], stats["Equal weight"]

return_vs_ftse = "ahead of" if p["return"] > f["return"] else "behind"
vol_vs_ftse = "calmer than" if p["vol"] < f["vol"] else "choppier than"
dd_vs_ftse = "a smaller worst-case fall than" if p["dd"] > f["dd"] else "a larger worst-case fall than"
vol_vs_equal = "less volatile than" if p["vol"] < e["vol"] else "more volatile than"

summary = (
    f"Across {result['n_windows']} out-of-sample test windows, your recommended approach "
    f"would have returned {p['return']:.1f}% a year on average, {return_vs_ftse} the FTSE 100's "
    f"{f['return']:.1f}%. It was also {vol_vs_ftse} the FTSE 100 day to day, with a typical annual "
    f"swing of {p['vol']:.1f}% against the index's {f['vol']:.1f}%, and would have seen "
    f"{dd_vs_ftse} the FTSE 100 at its worst point, {p['dd']:.1f}% versus {f['dd']:.1f}%. "
    f"Against simply splitting the same assets equally over the same windows, the Risk Parity "
    f"approach was {vol_vs_equal} an equal-weight mix ({p['vol']:.1f}% versus {e['vol']:.1f}%), "
    f"which is the point of sizing positions by risk rather than by headcount — it trades some "
    f"upside for a smoother ride. Each window re-optimises on the year before it and is then "
    f"tested only on the period that follows, so this reflects what the strategy would have done "
    f"with no lookahead — it still does not guarantee what happens next."
)

st.write(summary)
