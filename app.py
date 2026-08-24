import io
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from scipy.optimize import minimize

# ── Visual styling ─────────────────────────────────────────────────────────────
BG          = "#161822"
CARD        = "#1E2130"
ACCENT      = "#4A6FA5"
POSITIVE    = "#52796F"
NEGATIVE    = "#9B6B6B"
BODY_TEXT   = "#E8E9F0"
HEADING     = "#F0F0F5"
SECONDARY   = "#8B8FA8"
DIVIDER     = "#2A2D3E"

CSS = f"""
<style>
.stApp {{ background-color: {BG}; }}
[data-testid="stSidebar"] {{ background-color: {CARD}; }}
[data-testid="stSidebar"] section[data-testid="stSidebarContent"] {{ background-color: {CARD}; }}
button[kind="primary"] {{
    background-color: {ACCENT} !important;
    border-color: {ACCENT} !important;
    color: #ffffff !important;
    font-weight: 500 !important;
}}
button[kind="primary"]:hover {{ background-color: #3D5E8F !important; border-color: #3D5E8F !important; }}
hr {{ border: none !important; border-top: 1px solid {DIVIDER} !important; margin: 24px 0 !important; }}
[data-testid="stMetricLabel"] {{ color: {SECONDARY} !important; }}
[data-testid="stMetricValue"] {{ color: {HEADING} !important; }}
[data-testid="stExpander"] {{ border-color: {DIVIDER} !important; background-color: {CARD} !important; }}
[data-testid="stCaptionContainer"] p {{ color: {SECONDARY} !important; }}
[data-testid="stRadio"] label p {{ color: {BODY_TEXT} !important; }}
p, li {{ color: {BODY_TEXT}; }}
</style>
"""


def _h(level: int, text: str) -> str:
    weight = "400" if level == 1 else "500"
    size = {1: "1.9rem", 2: "1.35rem", 3: "1.05rem"}.get(level, "1rem")
    return f'<h{level} style="font-weight:{weight};color:{HEADING};font-size:{size};margin-bottom:0.3rem;">{text}</h{level}>'


def _sub(text: str) -> str:
    return f'<p style="color:{SECONDARY};margin-top:2px;margin-bottom:1rem;font-size:0.9rem;">{text}</p>'


def _divider() -> None:
    st.markdown(f'<hr style="border:none;border-top:1px solid {DIVIDER};margin:24px 0;">', unsafe_allow_html=True)


def fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def fmt_gbp(x: float) -> str:
    return f"£{x:,.0f}"


# ── Constants ────────────────────────────────────────────────────────────────
RISK_FREE_RATE = 0.045
TRADING_DAYS = 252
YEARS_DATA = 3

DYNAMIC_BASE_CAP = 0.25
DYNAMIC_ALPHA = 0.5
DYNAMIC_BETA = 0.4

MIN_SELECTED = 8

# ── Asset universe ─────────────────────────────────────────────────────────────
# ticker -> (name, sector, description, is_fund, country)
ASSET_UNIVERSE = {
    # UK Equities
    "AZN.L":     ("AstraZeneca", "Healthcare", "Prescription medicines and cancer treatments", False, "UK"),
    "GSK.L":     ("GSK", "Healthcare", "Vaccines and specialty medicines", False, "UK"),
    "ULVR.L":    ("Unilever", "Consumer Staples", "Everyday brands — Dove, Marmite, Ben and Jerry's", False, "UK"),
    "DGE.L":     ("Diageo", "Consumer Staples", "Johnnie Walker, Guinness, and premium spirits", False, "UK"),
    "SHEL.L":    ("Shell", "Energy", "Oil, gas, and growing renewables business", False, "UK"),
    "BP.L":      ("BP", "Energy", "Oil, gas, and renewable energy", False, "UK"),
    "HSBA.L":    ("HSBC", "Financials", "Global banking across 60 countries", False, "UK"),
    "BARC.L":    ("Barclays", "Financials", "UK retail and investment banking", False, "UK"),
    "BA.L":      ("BAE Systems", "Industrials", "Defence equipment for governments worldwide", False, "UK"),
    "RR.L":      ("Rolls-Royce", "Industrials", "Jet engines and power systems", False, "UK"),
    "NG.L":      ("National Grid", "Utilities", "Electricity and gas infrastructure across UK and US", False, "UK"),
    "RMV.L":     ("Rightmove", "Technology", "The UK's dominant property search platform", False, "UK"),
    "REL.L":     ("Relx", "Technology", "Data analytics and professional information services", False, "UK"),
    # US Equities
    "AAPL":      ("Apple", "Technology", "iPhones, Macs, and the App Store", False, "US"),
    "MSFT":      ("Microsoft", "Technology", "Windows, Office, and Azure cloud computing", False, "US"),
    "NVDA":      ("Nvidia", "Technology", "Chips that power artificial intelligence", False, "US"),
    "GOOGL":     ("Alphabet", "Technology", "Google Search, YouTube, and Google Cloud", False, "US"),
    "JNJ":       ("Johnson and Johnson", "Healthcare", "Medical devices, pharmaceuticals, and consumer health", False, "US"),
    "JPM":       ("JPMorgan Chase", "Financials", "America's largest bank", False, "US"),
    "PG":        ("Procter and Gamble", "Consumer Staples", "Tide, Pampers, Gillette — everyday household brands", False, "US"),
    "XOM":       ("Exxon Mobil", "Energy", "America's largest oil and gas company", False, "US"),
    "CAT":       ("Caterpillar", "Industrials", "Construction and mining equipment worldwide", False, "US"),
    # European Equities
    "NOVO-B.CO": ("Novo Nordisk", "Healthcare", "Ozempic and insulin — the company behind the weight loss drug boom", False, "Denmark"),
    "ASML.AS":   ("ASML", "Technology", "The only company that makes machines to manufacture advanced chips", False, "Netherlands"),
    "MC.PA":     ("LVMH", "Consumer Discretionary", "Louis Vuitton, Dior, and the world's largest luxury group", False, "France"),
    "NESN.SW":   ("Nestle", "Consumer Staples", "KitKat, Nespresso, and the world's largest food company", False, "Switzerland"),
    # Funds and Investment Trusts
    "SMT.L":     ("Scottish Mortgage Trust", "Technology", "Long-term bets on transformative global companies including SpaceX and Nvidia", True, "UK"),
    "CTY.L":     ("City of London Investment Trust", "Financials", "UK income fund paying consistent dividends for over 50 years", True, "UK"),
    "PCT.L":     ("Polar Capital Technology Trust", "Technology", "Concentrated portfolio of global technology leaders", True, "UK"),
    # Real Assets
    "IUKP.L":    ("UK Property REIT ETF", "Real Assets", "A basket of UK property companies — real estate without buying directly", True, "UK"),
    "SGLN.L":    ("iShares Physical Gold", "Gold", "Physical gold — holds value during crises and inflation", True, "UK"),
    # Bonds
    "IGLT.L":    ("UK Gilts ETF", "Bonds", "UK government bonds — lower risk, tends to rise when stocks fall", True, "UK"),
    "IBTM.L":    ("US Treasury ETF", "Bonds", "US government bonds — the world's safest asset", True, "UK"),
    "CORP.L":    ("Global Corporate Bond ETF", "Bonds", "Loans to large companies worldwide paying higher interest than government bonds", True, "UK"),
    # Cash
    "CASH":      ("Cash", "Cash", "Equivalent to a savings account — earns a steady return with no market exposure", True, "UK"),
}
CASH_TICKER = "CASH"
YF_TICKERS = tuple(sorted(t for t in ASSET_UNIVERSE if t != CASH_TICKER))

# ── Sector tilts by regime ──────────────────────────────────────────────────────
SECTOR_TILTS = {
    "Late cycle": {
        "Healthcare": 2, "Consumer Staples": 2, "Utilities": 1, "Financials": -1,
        "Consumer Discretionary": -2, "Technology": -1, "Energy": 1, "Real Assets": 1,
        "Bonds": 2, "Gold": 1,
    },
    "Stagflation": {
        "Energy": 2, "Gold": 2, "Real Assets": 1, "Consumer Staples": 1, "Technology": -2,
        "Consumer Discretionary": -2, "Bonds": -1, "Healthcare": 1, "Financials": -1, "Utilities": 1,
    },
    "Recovery": {
        "Technology": 2, "Consumer Discretionary": 2, "Financials": 1, "Industrials": 1,
        "Healthcare": 0, "Consumer Staples": -1, "Utilities": -1, "Bonds": -1, "Gold": -1,
        "Real Assets": 1,
    },
    "Expansion": {
        "Technology": 1, "Financials": 1, "Consumer Discretionary": 1, "Industrials": 1,
        "Healthcare": 0, "Consumer Staples": 0, "Energy": 0, "Bonds": 0, "Gold": -1,
        "Real Assets": 0,
    },
    "Risk-off": {
        "Gold": 2, "Bonds": 2, "Consumer Staples": 2, "Healthcare": 1, "Utilities": 1,
        "Technology": -1, "Consumer Discretionary": -2, "Financials": -1, "Energy": -1,
        "Real Assets": 0,
    },
}

REGIME_MEANING = {
    "Late cycle": "the economy is likely slowing after a period of growth, so this portfolio favours durable, defensive earnings over racier growth bets.",
    "Stagflation": "growth is weak while prices keep rising — a difficult combination that calls for real assets and inflation hedges rather than growth stocks.",
    "Recovery": "the economy is turning a corner and investors are gaining confidence, favouring cyclical and growth-oriented sectors.",
    "Expansion": "the economy is growing steadily without major stress, supporting a broad, balanced mix across sectors.",
    "Risk-off": "investors are nervous and prioritising capital preservation over returns, favouring defensive and safe-haven assets.",
}

REGIME_RISKS = {
    "Late cycle": [
        "If inflation reaccelerates unexpectedly, defensive sectors may not fully protect the portfolio from further interest rate rises.",
        "A sharper-than-expected slowdown could hit even defensive sectors harder than history suggests.",
        "Bonds carry interest rate risk — if rates rise further rather than fall, bond prices could fall too.",
    ],
    "Stagflation": [
        "If inflation falls faster than expected, the inflation-hedge assets in this portfolio could underperform.",
        "Energy and commodity prices are volatile and can fall sharply if global demand weakens.",
        "Stagflation is a difficult environment for most assets — even these tilts may not fully offset broad market weakness.",
    ],
    "Recovery": [
        "If the recovery stalls or reverses, growth-tilted sectors like Technology could fall further than the broader market.",
        "This portfolio has less exposure to defensive assets, so it may be more volatile if sentiment sours quickly.",
        "A surprise resurgence in inflation could force interest rates higher and hurt growth-sensitive holdings.",
    ],
    "Expansion": [
        "A sudden shock — geopolitical, financial, or economic — could turn sentiment quickly, and this portfolio carries less defensive ballast.",
        "If growth slows more than expected, cyclical sectors like Financials and Industrials could underperform.",
        "Valuations in growth-sensitive sectors can be stretched during expansions, leaving less room for error.",
    ],
    "Risk-off": [
        "If market sentiment recovers quickly, this defensively positioned portfolio may lag a rebound in risk assets.",
        "Gold and bonds can still fall in extreme liquidity crises, even though they usually hold up well.",
        "Staying defensive for too long can mean missing out on the early stages of a recovery.",
    ],
}

POS_REASON = {
    "Healthcare": "demand for medicine doesn't disappear when the economy slows, so earnings tend to hold up better than most sectors",
    "Consumer Staples": "people keep buying everyday essentials regardless of the economic backdrop, making this sector reliably defensive",
    "Utilities": "regulated, essential services keep generating steady income even when growth slows",
    "Energy": "energy companies benefit directly when inflation and commodity prices rise",
    "Real Assets": "property and hard assets tend to hold their value better than paper assets when inflation is elevated",
    "Bonds": "government bonds tend to rise in value when growth slows or markets get nervous, cushioning the rest of the portfolio",
    "Gold": "gold has historically held its value during high inflation and market stress, acting as a hedge when other assets struggle",
    "Technology": "growth companies benefit most when the economy is accelerating and borrowing is cheap",
    "Consumer Discretionary": "spending on non-essentials picks up when consumers feel confident about the economy",
    "Financials": "banks tend to benefit from a strengthening economy and a normal interest rate environment",
    "Industrials": "industrial companies benefit directly from rising business investment as the economy expands",
}
NEG_REASON = {
    "Healthcare": "defensive sectors like this can lag when the economy is clearly accelerating and investors chase growth instead",
    "Consumer Staples": "defensive, low-growth businesses tend to be overlooked when the economy is expanding and investors want growth",
    "Utilities": "this slow-growth, rate-sensitive sector tends to underperform when the economy is accelerating",
    "Energy": "energy names tend to lag when inflation pressures are easing and commodity prices are stable",
    "Real Assets": "hard assets tend to offer less upside once inflation pressures have already eased",
    "Bonds": "bond prices tend to fall as growth accelerates and interest rate expectations shift higher",
    "Gold": "gold tends to underperform once growth is strong and investors don't need a safe haven",
    "Technology": "growth and technology names are especially sensitive to a weakening economy or tighter financial conditions",
    "Consumer Discretionary": "spending on non-essentials is usually the first thing consumers cut back when conditions get tougher",
    "Financials": "banks tend to struggle when growth slows or the yield curve works against their lending margins",
    "Industrials": "industrial and cyclical businesses tend to slow down first when economic conditions deteriorate",
}

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
BOE_URL = (
    "https://www.bankofengland.co.uk/boeapps/database/fromshowcolumns.asp"
    "?Travel=NIxRSxSUx&FromSeries=1&ToSeries=50&DAT=RNG&FD=1&FM=Jan&FY=2024"
    "&TD=1&TM=Jan&TY=2025&VFD=Y&html.x=66&html.y=26&C=BZQ&Filter=N"
)
_REQUEST_TIMEOUT = 10


# ── Step 1: macro data ─────────────────────────────────────────────────────────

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


def _fetch_yield_curve_spread(fallback: float = 0.3) -> float:
    s = _fetch_fred_series("T10Y2Y")
    if s is None or s.empty:
        return fallback
    return float(s.iloc[-1])


def _fetch_cpi_yoy(fallback: float = 3.0) -> float:
    s = _fetch_fred_series("CPIAUCSL")
    if s is None or len(s) < 13:
        return fallback
    latest = float(s.iloc[-1])
    year_ago = float(s.iloc[-13])
    if year_ago == 0:
        return fallback
    return (latest / year_ago - 1) * 100


def _fetch_gdp_growth(fallback: float = 2.0) -> float:
    s = _fetch_fred_series("A191RL1Q225SBEA")
    if s is None or s.empty:
        return fallback
    return float(s.iloc[-1])


def _fetch_uk_base_rate(fallback: float = 5.25) -> float:
    try:
        resp = requests.get(BOE_URL, timeout=_REQUEST_TIMEOUT)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        if df.empty or df.shape[1] < 2:
            return fallback
        last_col = df.columns[-1]
        vals = pd.to_numeric(df[last_col], errors="coerce").dropna()
        if vals.empty:
            return fallback
        return float(vals.iloc[-1])
    except Exception:
        return fallback


def _fetch_vix(fallback: float = 18.0) -> float:
    try:
        end = date.today()
        start = end - timedelta(days=30)
        raw = yf.download("^VIX", start=start.isoformat(), end=end.isoformat(), auto_adjust=True, progress=False)
        if raw is None or raw.empty:
            return fallback
        closes = raw["Close"].squeeze().dropna()
        if closes.empty:
            return fallback
        return float(closes.iloc[-1])
    except Exception:
        return fallback


def _fetch_trailing_return(ticker: str, fallback: float) -> float:
    try:
        end = date.today()
        start = end - timedelta(days=370)
        raw = yf.download(ticker, start=start.isoformat(), end=end.isoformat(), auto_adjust=True, progress=False)
        if raw is None or raw.empty:
            return fallback
        closes = raw["Close"].squeeze().dropna()
        if len(closes) < 2:
            return fallback
        return float(closes.iloc[-1] / closes.iloc[0] - 1)
    except Exception:
        return fallback


@st.cache_data(show_spinner=False, ttl=86400)
def get_macro_data() -> dict:
    return {
        "yield_curve_spread": _fetch_yield_curve_spread(),
        "us_cpi_yoy": _fetch_cpi_yoy(),
        "us_gdp_growth": _fetch_gdp_growth(),
        "vix": _fetch_vix(),
        "ftse_return": _fetch_trailing_return("^FTSE", 0.08),
        "sp500_return": _fetch_trailing_return("^GSPC", 0.10),
        "uk_base_rate": _fetch_uk_base_rate(),
    }


# ── Step 2: regime classification ───────────────────────────────────────────────

def classify_regime(macro: dict) -> dict:
    spread = macro["yield_curve_spread"]
    cpi = macro["us_cpi_yoy"]
    vix = macro["vix"]

    if spread < -0.2:
        yield_curve_signal = "inverted"
    elif spread <= 0.3:
        yield_curve_signal = "flat"
    else:
        yield_curve_signal = "positive"

    if cpi > 4:
        inflation_signal = "high"
    elif cpi >= 2:
        inflation_signal = "moderate"
    else:
        inflation_signal = "low"

    if vix > 25:
        risk_signal = "risk-off"
    elif vix >= 15:
        risk_signal = "neutral"
    else:
        risk_signal = "risk-on"

    if risk_signal == "risk-off":
        regime = "Risk-off"
    elif inflation_signal == "high" and yield_curve_signal == "inverted":
        regime = "Stagflation"
    elif yield_curve_signal in ("flat", "inverted") and inflation_signal in ("moderate", "high") and risk_signal in ("neutral", "risk-off"):
        regime = "Late cycle"
    elif yield_curve_signal == "positive" and inflation_signal in ("low", "moderate") and risk_signal == "risk-on":
        regime = "Recovery"
    elif yield_curve_signal == "positive" and inflation_signal == "moderate" and risk_signal == "neutral":
        regime = "Expansion"
    else:
        # No listed combination matches — default to the most neutral regime.
        regime = "Expansion"

    return {
        "yield_curve_signal": yield_curve_signal,
        "inflation_signal": inflation_signal,
        "risk_signal": risk_signal,
        "regime": regime,
    }


# ── Step 4: price data ──────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def download_universe_prices(tickers: tuple, years: int) -> pd.DataFrame:
    end = date.today()
    start = end - timedelta(days=years * 365 + 30)
    try:
        raw = yf.download(list(tickers), start=start.isoformat(), end=end.isoformat(), auto_adjust=True, progress=False)
    except Exception:
        return pd.DataFrame()
    if raw is None or raw.empty:
        return pd.DataFrame()
    prices = raw["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])
    return prices.dropna(how="all").dropna(axis=1, how="all")


def build_universe_returns() -> "pd.DataFrame | None":
    prices = download_universe_prices(YF_TICKERS, YEARS_DATA)
    if prices.empty:
        return None
    prices = prices.ffill()
    returns = prices.pct_change().dropna()

    rng = np.random.default_rng(42)
    cash_mean = (4.2 / 100) / TRADING_DAYS
    cash_vol = 0.0001
    cash_returns = pd.Series(rng.normal(cash_mean, cash_vol, len(returns)), index=returns.index, name=CASH_TICKER)
    returns[CASH_TICKER] = cash_returns
    return returns


# ── Step 5: scoring and selection ───────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def get_fundamentals(ticker: str) -> dict:
    try:
        info = yf.Ticker(ticker).info or {}
        return {
            "returnOnEquity": info.get("returnOnEquity"),
            "revenueGrowth": info.get("revenueGrowth"),
            "debtToEquity": info.get("debtToEquity"),
        }
    except Exception:
        return {"returnOnEquity": None, "revenueGrowth": None, "debtToEquity": None}


def score_assets(returns: pd.DataFrame, regime_tilts: dict) -> pd.DataFrame:
    """Returns a DataFrame indexed by ticker with columns: base, fundamentals, sharpe, total."""
    rows = {}
    for ticker, (name, sector, desc, is_fund, country) in ASSET_UNIVERSE.items():
        if ticker not in returns.columns:
            continue
        base = float(regime_tilts.get(sector, 0))
        fundamentals = 0.0

        if not is_fund and ticker != CASH_TICKER:
            f = get_fundamentals(ticker)
            roe = f.get("returnOnEquity")
            if roe is not None and roe > 0.15:
                fundamentals += 0.5
            rev_growth = f.get("revenueGrowth")
            if rev_growth is not None and rev_growth > 0.05:
                fundamentals += 0.5
            d2e = f.get("debtToEquity")
            if d2e is not None and d2e < 1.0:
                fundamentals += 0.5

        sharpe_pts = 0.0
        r = returns[ticker].dropna()
        if len(r) > 30:
            ann_ret = float(r.mean() * TRADING_DAYS)
            ann_vol = float(r.std() * np.sqrt(TRADING_DAYS))
            sharpe = (ann_ret - RISK_FREE_RATE) / ann_vol if ann_vol > 0 else 0.0
            if sharpe > 0.8:
                sharpe_pts = 1.0
            elif sharpe > 0.5:
                sharpe_pts = 0.5

        rows[ticker] = {
            "base": base,
            "fundamentals": fundamentals,
            "sharpe": sharpe_pts,
            "total": base + fundamentals + sharpe_pts,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def select_assets(scores: pd.DataFrame) -> list:
    positive = scores[scores["total"] > 0]
    if len(positive) >= MIN_SELECTED:
        return list(positive.sort_values("total", ascending=False).index)
    return list(scores.sort_values("total", ascending=False).index[:MIN_SELECTED])


# ── Step 6: Risk Parity optimisation ────────────────────────────────────────────

def calculate_risk_scores(returns: pd.DataFrame, tickers: list) -> pd.Series:
    vol = returns[tickers].std() * np.sqrt(TRADING_DAYS)
    max_vol = float(vol.max())
    if max_vol <= 0:
        return pd.Series(0.0, index=tickers)
    return (vol / max_vol).clip(lower=0.0, upper=1.0)


def _dynamic_bounds(tickers: list, risk_scores: pd.Series, user_risk: float) -> list:
    bounds = []
    for t in tickers:
        rs = float(risk_scores.get(t, 0.5))
        max_w = max(0.0, DYNAMIC_BASE_CAP * (1 - DYNAMIC_ALPHA * rs) * (1 + DYNAMIC_BETA * user_risk))
        bounds.append((0.0, max_w))
    return bounds


def _risk_parity_objective(w: np.ndarray, cov: np.ndarray) -> float:
    port_var = float(w @ cov @ w)
    if port_var <= 1e-12:
        return 1e6
    marginal_contrib = cov @ w
    risk_contrib = w * marginal_contrib
    target = port_var / len(w)
    return float(np.sum((risk_contrib - target) ** 2))


def run_risk_parity(cov_matrix: pd.DataFrame, tickers: list, user_risk: float, risk_scores: pd.Series) -> pd.Series:
    cov = cov_matrix.values
    bounds = _dynamic_bounds(tickers, risk_scores, user_risk)
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    result = minimize(
        lambda w: _risk_parity_objective(w, cov),
        x0=np.ones(len(tickers)) / len(tickers),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-9},
    )
    raw = np.clip(result.x, 0.0, None)
    total = raw.sum()
    if total <= 0:
        return pd.Series(np.ones(len(tickers)) / len(tickers), index=tickers)
    return pd.Series(raw / total, index=tickers)


def performance_metrics(daily_returns: pd.Series) -> dict:
    ann_ret = float(daily_returns.mean() * TRADING_DAYS)
    ann_vol = float(daily_returns.std() * np.sqrt(TRADING_DAYS))
    cum = (1 + daily_returns).cumprod()
    max_dd = float(((cum - cum.cummax()) / cum.cummax()).min())
    return {"Annual Return": ann_ret, "Annual Volatility": ann_vol, "Max Drawdown": max_dd}


# ── Section 4: rationale templates ──────────────────────────────────────────────

def classify_rationale(ticker: str, base_score: float, fundamentals_score: float, is_fund: bool) -> str:
    if base_score >= 1:
        return "macro"
    if not is_fund and fundamentals_score >= 1.0:
        return "quality"
    return "diversification"


def generate_rationale_sentence(ticker: str, regime: str, sector: str, base_score: float,
                                 fundamentals_score: float, is_fund: bool) -> str:
    name = ASSET_UNIVERSE[ticker][0]
    kind = classify_rationale(ticker, base_score, fundamentals_score, is_fund)
    if kind == "macro":
        reason = POS_REASON.get(sector, "it fits the current market environment")
        return f"{name} is included because the current {regime} environment favours {sector} — {reason}."
    if kind == "quality":
        return (
            f"{name} earns its place through consistent profitability and revenue growth — it scores well "
            "on the fundamentals that matter in the current environment."
        )
    return (
        f"{name} is included because it tends to move independently of the other investments here — when "
        "markets fall, it often holds steady or rises, reducing your worst-case loss."
    )


# ── Sidebar + pipeline ───────────────────────────────────────────────────────────

def render_sidebar_and_pipeline() -> "dict | None":
    with st.sidebar:
        st.markdown(_h(2, "Your investment"), unsafe_allow_html=True)
        portfolio_size = st.number_input(
            "How much are you investing? (£)",
            min_value=100, max_value=10_000_000, value=10_000, step=500,
            key="portfolio_size",
        )
        risk_level = st.slider(
            "How much risk are you comfortable with?",
            min_value=1, max_value=100, value=50,
            key="risk_level",
        )
        if risk_level <= 33:
            st.caption("Conservative")
        elif risk_level <= 66:
            st.caption("Balanced")
        else:
            st.caption("Growth-focused")
        run_clicked = st.button("Calculate my portfolio", type="primary", use_container_width=True, key="calc_button")

    if not run_clicked:
        return st.session_state.get("result")

    with st.spinner("Reading the macro environment…"):
        macro = get_macro_data()
        regime_info = classify_regime(macro)
        regime = regime_info["regime"]
        tilts = SECTOR_TILTS[regime]

    with st.spinner("Downloading market data for the asset universe…"):
        returns = build_universe_returns()

    if returns is None or returns.empty:
        st.error("Couldn't download enough market data to build a portfolio. Please try again later.")
        return st.session_state.get("result")

    with st.spinner("Scoring assets against the current environment…"):
        scores = score_assets(returns, tilts)

    if scores.empty:
        st.error("Couldn't score any assets — market data may be unavailable. Please try again later.")
        return st.session_state.get("result")

    selected = select_assets(scores)
    selected = [t for t in selected if t in returns.columns]
    if len(selected) < 2:
        st.error("Couldn't select enough assets to build a portfolio. Please try again later.")
        return st.session_state.get("result")

    sel_returns = returns[selected].dropna()
    cov_matrix = sel_returns.cov() * TRADING_DAYS
    risk_scores = calculate_risk_scores(sel_returns, selected)
    user_risk = risk_level / 100.0

    with st.spinner("Running the Risk Parity optimisation…"):
        try:
            weights = run_risk_parity(cov_matrix, selected, user_risk, risk_scores)
        except Exception as e:
            st.error(f"Optimisation failed: {e}")
            return st.session_state.get("result")

    port_returns = sel_returns @ weights.reindex(selected).fillna(0).values
    metrics = performance_metrics(port_returns)

    held = [t for t in selected if float(weights.get(t, 0)) > 0.005]
    sectors_held = {ASSET_UNIVERSE[t][1] for t in held}
    countries_held = {ASSET_UNIVERSE[t][4] for t in held}

    risk_band_score = -1 if risk_level <= 33 else (0 if risk_level <= 66 else 1)
    regime_score = -1 if regime in ("Late cycle", "Stagflation", "Risk-off") else 1
    lean_score = risk_band_score + regime_score
    if lean_score <= -1:
        lean = "Defensive"
    elif lean_score >= 1:
        lean = "Growth"
    else:
        lean = "Balanced"

    result = {
        "portfolio_size": portfolio_size,
        "risk_level": risk_level,
        "macro": macro,
        "regime_info": regime_info,
        "tilts": tilts,
        "returns": returns,
        "scores": scores,
        "selected": selected,
        "sel_returns": sel_returns,
        "risk_scores": risk_scores,
        "weights": weights,
        "metrics": metrics,
        "held": held,
        "sectors_held": sectors_held,
        "countries_held": countries_held,
        "lean": lean,
    }
    st.session_state["result"] = result
    return result


# ── Rendering ────────────────────────────────────────────────────────────────────

def render_market_snapshot(macro: dict, regime_info: dict) -> None:
    st.markdown(_h(2, "What the market looks like right now"), unsafe_allow_html=True)

    base_rate = macro["uk_base_rate"]
    if base_rate > 4.5:
        rate_desc = "high, borrowing is expensive and savers are rewarded"
    elif base_rate > 2.0:
        rate_desc = "falling, cheaper to borrow and cash loses its appeal"
    else:
        rate_desc = "low, cash earns almost nothing"

    inflation_signal = regime_info["inflation_signal"]
    if inflation_signal == "high":
        inflation_desc = "still above target, eroding the value of cash"
    elif inflation_signal == "moderate":
        inflation_desc = "coming back under control"
    else:
        inflation_desc = "below target, not a concern right now"

    risk_signal = regime_info["risk_signal"]
    if risk_signal == "risk-off":
        mood_desc = "high, investors are nervous"
    elif risk_signal == "neutral":
        mood_desc = "normal"
    else:
        mood_desc = "low, investors are calm and willing to take risk"

    lines = [
        f"Interest rates: UK base rate is {base_rate:.2f}% — {rate_desc}",
        f"Inflation: prices are rising at {macro['us_cpi_yoy']:.1f}% per year — {inflation_desc}",
        f"Market mood: volatility is {mood_desc} — VIX is {macro['vix']:.1f}",
    ]
    for line in lines:
        st.markdown(f'<p style="color:{BODY_TEXT};margin:4px 0;">{line}</p>', unsafe_allow_html=True)

    regime = regime_info["regime"]
    meaning = REGIME_MEANING.get(regime, "")
    st.markdown(
        f'<p style="color:{HEADING};font-weight:600;margin-top:14px;">'
        f'Based on this, we are in a {regime} environment. This means {meaning}</p>',
        unsafe_allow_html=True,
    )


def render_tilt_bullets(regime: str, tilts: dict) -> None:
    st.markdown(_h(2, "How the market climate shaped your portfolio"), unsafe_allow_html=True)

    sorted_tilts = sorted(tilts.items(), key=lambda x: x[1], reverse=True)
    positive = [(s, v) for s, v in sorted_tilts if v > 0][:2]
    negative = [(s, v) for s, v in sorted_tilts if v < 0][-1:]
    if not negative and len(sorted_tilts) > 0:
        negative = [sorted_tilts[-1]]

    bullets = []
    for sector, _ in positive:
        bullets.append(f"We increased exposure to {sector} because {POS_REASON.get(sector, 'it fits the current environment')}.")
    for sector, _ in negative:
        bullets.append(f"We reduced exposure to {sector} because {NEG_REASON.get(sector, 'it is less favoured in the current environment')}.")

    for b in bullets[:3]:
        st.markdown(f"- {b}")


def render_portfolio_table_and_metrics(result: dict) -> None:
    st.markdown(_h(2, "Your recommended portfolio"), unsafe_allow_html=True)

    weights = result["weights"]
    portfolio_size = result["portfolio_size"]
    rows = []
    for t in sorted(result["held"], key=lambda x: float(weights[x]), reverse=True):
        name, sector, desc, is_fund, country = ASSET_UNIVERSE[t]
        w = float(weights[t])
        rows.append({
            "Investment": name,
            "What it is": desc,
            "Your allocation %": fmt_pct(w),
            "Amount £": fmt_gbp(w * portfolio_size),
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    m = result["metrics"]
    ann_ret = m["Annual Return"]
    ann_vol = abs(m["Annual Volatility"])
    max_dd = abs(m["Max Drawdown"])

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        (c1, "Expected annual return", fmt_pct(ann_ret), "based on historical performance of your selected investments"),
        (c2, "Typical annual swing", f"±{ann_vol*100:.1f}%", "in most years your portfolio will move within this range"),
        (c3, "Worst historical drop", f"-{max_dd*100:.1f}%", "the biggest fall your portfolio would have seen before recovering"),
        (c4, "Your portfolio leans toward", result["lean"], "based on your risk setting and current market conditions"),
        (c5, "Number of investments", str(len(result["held"])),
         f"across {len(result['sectors_held'])} sectors and {len(result['countries_held'])} countries"),
    ]
    for col, label, value, sub in cards:
        col.markdown(
            f'<div style="border:1px solid {DIVIDER};border-radius:10px;padding:16px 14px;background:{CARD};height:100%;">'
            f'<p style="margin:0 0 8px 0;font-size:0.8rem;color:{SECONDARY};">{label}</p>'
            f'<p style="margin:0 0 6px 0;font-size:1.25rem;font-weight:700;color:{ACCENT};">{value}</p>'
            f'<p style="margin:0;font-size:0.72rem;color:{SECONDARY};line-height:1.4;">{sub}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_why_chosen(result: dict) -> None:
    st.markdown(_h(2, "Why each investment was chosen"), unsafe_allow_html=True)
    regime = result["regime_info"]["regime"]
    tilts = result["tilts"]
    scores = result["scores"]

    for t in sorted(result["selected"], key=lambda x: float(result["weights"].get(x, 0)), reverse=True):
        name, sector, desc, is_fund, country = ASSET_UNIVERSE[t]
        base = float(scores.loc[t, "base"])
        fundamentals_score = float(scores.loc[t, "fundamentals"])
        sentence = generate_rationale_sentence(t, regime, sector, base, fundamentals_score, is_fund)
        st.markdown(f"- {sentence}")


def render_risks(regime: str) -> None:
    st.markdown(_h(2, "What could go wrong"), unsafe_allow_html=True)
    for r in REGIME_RISKS.get(regime, REGIME_RISKS["Expansion"]):
        st.markdown(f"- {r}")


def render_technical_expander() -> None:
    with st.expander("How this works — technical detail"):
        st.markdown(
            "**Risk Parity optimisation.** Rather than trying to predict which investment will earn the most "
            "(which is unreliable), Risk Parity sizes each position so it contributes an equal share of the "
            "portfolio's overall price swings. In practice this means volatile investments get smaller positions "
            "and steadier investments get larger ones, so no single holding can dominate how bumpy the ride is."
        )
        st.markdown(
            "**The macro regime framework.** We look at three signals — the shape of the US bond market (the "
            "yield curve), inflation, and how nervous investors currently are (the VIX) — and combine them into "
            "one of five environments: Late Cycle, Stagflation, Recovery, Expansion, or Risk-off. Each environment "
            "has historically favoured different sectors, and we tilt the portfolio toward the sectors that tend "
            "to do better in the environment we're currently in."
        )
        st.markdown(
            "**Scoring methodology.** Every asset in our universe of 35 starts with a score based on its sector's "
            "tilt in the current regime. Individual stocks then get extra points for strong profitability, revenue "
            "growth, and a manageable debt load, plus more points if they've historically delivered strong returns "
            "for the risk taken. We select the highest-scoring assets — at least 8 — and size their positions using "
            "Risk Parity, with a maximum position size that tightens for riskier assets and loosens as you increase "
            "your risk setting."
        )


def main():
    st.set_page_config(page_title="Portfolio Recommender", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)

    result = render_sidebar_and_pipeline()

    st.markdown(_h(1, "Portfolio Recommender"), unsafe_allow_html=True)
    st.markdown(_sub("Enter how much you're investing and your risk appetite, then click Calculate my portfolio."), unsafe_allow_html=True)
    _divider()

    if result is None:
        st.markdown(
            f'<p style="color:{SECONDARY};">Set your investment details in the sidebar, then click '
            f'<strong style="color:{HEADING};">Calculate my portfolio</strong>.</p>',
            unsafe_allow_html=True,
        )
        return

    render_market_snapshot(result["macro"], result["regime_info"])
    _divider()

    render_tilt_bullets(result["regime_info"]["regime"], result["tilts"])
    _divider()

    render_portfolio_table_and_metrics(result)
    _divider()

    render_why_chosen(result)
    _divider()

    render_risks(result["regime_info"]["regime"])
    _divider()

    render_technical_expander()


if __name__ == "__main__":
    main()
