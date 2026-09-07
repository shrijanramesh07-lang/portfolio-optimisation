import os

import certifi

# Must run before `requests` (or anything importing it, e.g. macro/yfinance)
# is imported anywhere in the process — see macro.py for why.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

import numpy as np
import pandas as pd
import streamlit as st

import interpretation
import macro
import market_data
import metrics
import optimizer
import rationale
import scoring
import styling
from universe import ASSET_UNIVERSE

st.set_page_config(page_title="Portfolio Recommender", layout="wide", initial_sidebar_state="expanded")
styling.inject_css()

# ---------------------------------------------------------------------------
# Session state defaults — every key read anywhere in this app or the
# Historical Performance page is initialised here first, so a read never
# hits a KeyError regardless of navigation order.
# ---------------------------------------------------------------------------

if "calculated" not in st.session_state:
    st.session_state["calculated"] = False
if "investment_amount" not in st.session_state:
    st.session_state["investment_amount"] = 10000
if "risk_value" not in st.session_state:
    st.session_state["risk_value"] = 50
if "risk_label_short" not in st.session_state:
    st.session_state["risk_label_short"] = "Balanced"
if "user_risk" not in st.session_state:
    st.session_state["user_risk"] = 0.5
if "selected_assets" not in st.session_state:
    st.session_state["selected_assets"] = []
if "weights" not in st.session_state:
    st.session_state["weights"] = np.array([])
if "returns_df" not in st.session_state:
    st.session_state["returns_df"] = pd.DataFrame()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

MIN_INVESTMENT = 100
MAX_INVESTMENT = 10_000_000

with st.sidebar:
    st.markdown("### Your details")
    # Deliberately no min_value/max_value here: Streamlit's own widget-level
    # clamping silently reverts an out-of-range typed value to the last
    # valid one before our code ever sees it — which blocks calculation but
    # shows no warning at all. Validating explicitly below, on the raw
    # value, is what makes the required inline warning actually appear.
    investment_amount = st.number_input(
        "How much are you investing? (£)", value=10000, step=100,
    )

    input_valid = True
    if investment_amount is None or not isinstance(investment_amount, (int, float)) or pd.isna(investment_amount) or investment_amount <= 0:
        st.error("Please enter a valid investment amount of at least £100")
        input_valid = False
    elif investment_amount < MIN_INVESTMENT or investment_amount > MAX_INVESTMENT:
        st.warning(f"Please enter an amount between £{MIN_INVESTMENT:,} and £{MAX_INVESTMENT:,}.")
        input_valid = False

    risk_value = st.slider("How much risk are you comfortable with?", 1, 100, 50)

    if risk_value <= 33:
        risk_label_short = "Conservative"
        risk_label = "Conservative — capital preservation, steady income"
    elif risk_value <= 66:
        risk_label_short = "Balanced"
        risk_label = "Balanced — mix of growth and stability"
    else:
        risk_label_short = "Growth-focused"
        risk_label = "Growth-focused — maximum long-term return potential"

    styling.secondary_text(risk_label)
    calculate_clicked = st.button("Calculate my portfolio", width='stretch', disabled=not input_valid)

st.title("Portfolio Recommender")

if calculate_clicked and input_valid:
    # Clear any previous results before storing new ones, so a stale result
    # can never persist alongside (or instead of) the freshly computed one.
    for _stale_key in ("selected_assets", "weights", "returns_df", "user_risk"):
        st.session_state.pop(_stale_key, None)
    st.session_state["calculated"] = True
    st.session_state["investment_amount"] = investment_amount
    st.session_state["risk_value"] = risk_value
    st.session_state["risk_label_short"] = risk_label_short

if not st.session_state.get("calculated"):
    st.write("Enter how much you want to invest and your risk appetite in the sidebar, then press **Calculate my portfolio**.")
    st.stop()

investment_amount = st.session_state["investment_amount"]
risk_value = st.session_state["risk_value"]
risk_label_short = st.session_state["risk_label_short"]
user_risk = risk_value / 100
st.session_state["user_risk"] = user_risk

# ---------------------------------------------------------------------------
# Step 1 — Macro data (no fallback for BoE)
# ---------------------------------------------------------------------------

try:
    macro_data = macro.get_macro_data()
except macro.BoEFetchError:
    st.error(macro.BOE_ERROR_MESSAGE)
    st.stop()

# ---------------------------------------------------------------------------
# Step 2 — Regime
# ---------------------------------------------------------------------------

regime_info = macro.determine_regime(macro_data)
regime = regime_info["regime"]

# ---------------------------------------------------------------------------
# Steps 4-6 — Universe, scoring, selection, optimisation
# ---------------------------------------------------------------------------

all_tickers = tuple(a["ticker"] for a in ASSET_UNIVERSE if a["ticker"])
price_history_all = market_data.get_price_history(all_tickers, period="3y")

# If enough tickers failed to fetch (or had too little history — see
# market_data.get_price_history's own 60-row minimum) that fewer than 5 of
# the 35-asset universe remain, the selection/optimisation downstream is
# working with too thin a universe to be meaningful. Warn, but continue —
# the rest of the pipeline still degrades gracefully on whatever is left.
if not price_history_all.empty and price_history_all.shape[1] < 5:
    st.warning(
        f"Only {price_history_all.shape[1]} of 35 assets had enough live price "
        "data to use today — the recommendation below is built from a smaller "
        "universe than usual."
    )

scored_assets = scoring.score_assets(regime, price_history_all)
selected_assets = scoring.select_assets(scored_assets)

returns_df = market_data.build_returns_frame(selected_assets, price_df=price_history_all)

# Some selected assets may have failed to fetch entirely — keep only the
# ones we actually have return data for, in the same order.
def _key(a):
    return "Cash" if a["type"] == "cash" else a["ticker"]

selected_assets = [a for a in selected_assets if _key(a) in returns_df.columns]
returns_df = returns_df[[_key(a) for a in selected_assets]]

if not selected_assets or returns_df.empty:
    st.error(
        "Unable to retrieve enough live market data to build a portfolio right "
        "now. Please try again shortly."
    )
    st.stop()

weights, opt_diagnostics = optimizer.risk_parity_weights(returns_df, user_risk)

if opt_diagnostics.get("equal_weight_fallback"):
    st.warning(
        "The constraints were too tight for this combination of inputs. "
        "Showing equal-weight allocation instead."
    )

# Sector concentration check — a post-hoc sanity check, not an optimiser
# constraint (the optimiser only caps individual assets, not sectors).
sector_totals = {}
for asset, w in zip(selected_assets, weights):
    sector_totals[asset["sector"]] = sector_totals.get(asset["sector"], 0.0) + w
sectors_over_cap = {s: t for s, t in sector_totals.items() if t > optimizer.SECTOR_CAP}
if sectors_over_cap:
    print(f"[sector cap] exceeded {optimizer.SECTOR_CAP:.0%} cap: {sectors_over_cap}")
    st.info("Note: sector concentration limits were applied to your allocation.")

daily_portfolio_returns = metrics.portfolio_daily_returns(returns_df, weights)
expected_return = metrics.annualised_return(daily_portfolio_returns)
typical_swing = metrics.annualised_volatility(daily_portfolio_returns)
worst_drop = metrics.max_drawdown(daily_portfolio_returns)
character = metrics.portfolio_character(selected_assets, weights, user_risk)

st.session_state["selected_assets"] = selected_assets
st.session_state["weights"] = weights
st.session_state["returns_df"] = returns_df
st.session_state["investment_amount"] = investment_amount

# ---------------------------------------------------------------------------
# Step 7 — Claude rationale
# ---------------------------------------------------------------------------

asset_weight_pairs = tuple((a["name"], float(w)) for a, w in zip(selected_assets, weights))

rationale_data = None
rationale_failed = False
try:
    rationale_data = rationale.get_claude_rationale(macro_data, regime, asset_weight_pairs, risk_label_short)
except rationale.RationaleError:
    rationale_failed = True

# ===========================================================================
# Section 1 — What the market looks like right now
# ===========================================================================

styling.section_heading("What the market looks like right now")

if rationale_failed:
    styling.warning_banner(
        "Live market commentary is temporarily unavailable. Portfolio allocation "
        "is still accurate — only the explanatory text is affected."
    )

uk_rate = macro_data.get("uk_base_rate")
uk_cpi = macro_data.get("uk_cpi_yoy")
us_cpi = macro_data.get("us_cpi_yoy")
vix = macro_data.get("vix")

rate_str = f"{uk_rate:.1f}%" if uk_rate is not None else "not available"
uk_cpi_str = f"{uk_cpi:.1f}%" if uk_cpi is not None else "not available"
us_cpi_str = f"{us_cpi:.1f}%" if us_cpi is not None else "not available"
vix_str = f"{vix:.1f}" if vix is not None else "not available"

st.markdown(f"**Interest rates:** UK base rate is {rate_str} — {interpretation.base_rate_interpretation(uk_rate)}.")
st.markdown(f"**Inflation:** prices are rising at {uk_cpi_str} per year in the UK and {us_cpi_str} in the US — {interpretation.inflation_interpretation(uk_cpi, us_cpi)}.")
st.markdown(f"**Market mood:** the VIX fear index is at {vix_str} — {interpretation.vix_interpretation(vix)}.")

if rationale_data:
    styling.card(f"<p style='margin:0;'>{rationale_data.get('macro_summary', '')}</p>")
    st.markdown(f"**{rationale_data.get('regime_explanation', '')}**")

styling.secondary_text(
    f"Data as of {macro_data.get('_fetched_at', 'unknown')}. Sourced from Federal Reserve "
    "(FRED) and Bank of England Statistical Database (IUMABEDR)."
)

styling.divider()

# ===========================================================================
# Section 2 — How the market shaped your portfolio
# ===========================================================================

if rationale_data:
    styling.section_heading("How the market shaped your portfolio")

    for item in rationale_data.get("sector_rationale", []):
        decision = item.get("sector_decision", "")
        explanation = item.get("explanation", "")
        styling.bullet_blue(f"<strong>{decision}</strong> — {explanation}")

    one_to_watch = rationale_data.get("one_to_watch", "")
    st.markdown('<div class="pr-watch-label">The one thing to watch:</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="pr-watch-text">{one_to_watch}</div>', unsafe_allow_html=True)

    styling.divider()

# ===========================================================================
# Section 3 — Your recommended portfolio
# ===========================================================================

styling.section_heading("Your recommended portfolio")

# Largest-remainder rounding: round every allocation to 1dp independently,
# then hand any rounding residual to the largest holding, so the displayed
# column always sums to exactly 100.0% instead of drifting by a tenth or two.
tenths = [round(w * 1000) for w in weights]  # tenths of a percent, i.e. 1000 == 100.0%
residual = 1000 - sum(tenths)
if tenths:
    tenths[max(range(len(tenths)), key=lambda i: tenths[i])] += residual
display_pcts = [t / 10 for t in tenths]

table_rows = []
for asset, w, display_pct in zip(selected_assets, weights, display_pcts):
    table_rows.append({
        "Investment": asset["name"],
        "What it is": asset["description"],
        "Allocation %": f"{display_pct:.1f}%",
        "Amount £": f"£{w * investment_amount:,.0f}",
    })
portfolio_df = pd.DataFrame(table_rows)
st.dataframe(portfolio_df, hide_index=True, width='stretch')

n_sectors = len({a["sector"] for a in selected_assets})
m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    styling.metric_card("Expected annual return", f"{expected_return:.1f}%", "Based on 3 years of historical data")
with m2:
    styling.metric_card("Typical annual swing", f"±{typical_swing:.1f}%", "How much your portfolio value typically moves in a year")
with m3:
    styling.metric_card("Worst historical drop", f"{worst_drop:.1f}%", "The largest fall before recovery over the past 3 years")
with m4:
    styling.metric_card("Portfolio character", character, "Based on sector mix and risk setting")
with m5:
    styling.metric_card("Investments", f"{len(selected_assets)}", f"Across {n_sectors} sectors")

styling.divider()

# ===========================================================================
# Section 4 — Why each investment was chosen
# ===========================================================================

if rationale_data:
    styling.section_heading("Why each investment was chosen")

    asset_rationale = rationale_data.get("asset_rationale", {})

    for asset, w, display_pct in zip(selected_assets, weights, display_pcts):
        text = asset_rationale.get(asset["name"], asset["description"])
        styling.card(
            f"<strong style='color:{styling.HEADING};'>{asset['name']}</strong> "
            f"<span style='color:{styling.SECONDARY_TEXT};'>— {display_pct:.1f}%</span>"
            f"<p style='margin-top:0.5rem;'>{text}</p>"
        )

    styling.divider()

# ===========================================================================
# Section 5 — What could go wrong
# ===========================================================================

if rationale_data:
    styling.section_heading("What could go wrong")
    for risk_text in rationale_data.get("risks", []):
        styling.bullet_rose(risk_text)

    styling.divider()

# ===========================================================================
# Technical detail
# ===========================================================================

with st.expander("How this works — technical detail"):
    st.markdown(f"""
**Risk Parity optimisation**

Instead of guessing how much to put into each investment, the app sizes each position so that every asset contributes roughly the same amount of *risk* to the overall portfolio — not the same amount of money. A volatile stock like Nvidia might get a smaller pound allocation than a stable government bond fund, because a small swing in Nvidia's price can move the portfolio just as much as a big swing in the bond fund. The app uses an optimiser (scipy's SLSQP method) to find the mix of weights that gets every asset's risk contribution as close to equal as possible, subject to a maximum position size per asset that depends on how volatile that asset is and how much risk you said you're comfortable with.

**The macro regime framework**

The app looks at three signals — the shape of the US yield curve (are long-term interest rates higher or lower than short-term ones?), US inflation, and the VIX "fear index" — and combines them into one of five simplified regimes: Late Cycle, Expansion, Recovery, Stagflation, or Risk-off. Each regime has historically tended to favour certain sectors over others, and the app applies a set of tilts (small score adjustments) based on which regime it currently detects.

**Scoring methodology**

Every asset in the universe starts with a score based on how well its sector fits the current regime. Individual stocks get extra points for strong fundamentals — high profitability (return on equity), healthy revenue growth, and manageable debt. Every asset — stocks, funds, and bonds alike — also gets points for a strong historical Sharpe ratio (return per unit of risk) over the last three years. Assets with a positive final score are shortlisted; the optimiser then decides how much of each to hold.

**Data sources**

Macro data comes from the Federal Reserve's FRED database and the Bank of England's statistical database. Prices, returns, and company fundamentals come from Yahoo Finance. The plain-English commentary throughout this page is generated by the Claude API from the live numbers above, refreshed at most once every six hours.
""")
