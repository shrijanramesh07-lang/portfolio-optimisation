import streamlit as st

import core
import macro
import commentary
from core import (
    _CSS, _h, _sub, _divider, _card, _render_investment_table,
    _BG_BOX, _BORDER, _TEXT, _DIMTEXT, _GREY, _SLATE,
    fmt_pct, STOCK_DESCRIPTIONS,
)


def render_market_environment() -> dict:
    st.markdown(_h(2, "Market environment"), unsafe_allow_html=True)
    macro_context = macro.get_macro_context()
    regime_info = macro.classify_regime(macro_context)
    text = commentary.get_market_commentary(macro_context, regime_info["regime"])

    st.markdown(
        f'<div style="background:{_BG_BOX};border-radius:10px;padding:24px 28px;margin:8px 0 20px 0;">'
        f'<p style="color:{_DIMTEXT};font-size:0.92rem;line-height:1.7;margin:0;">{text}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )
    return regime_info


def render_investment_mandate(regime_label: str) -> None:
    st.markdown(_h(2, "Your investment mandate"), unsafe_allow_html=True)
    goal = st.session_state.get("investing_goal", "Long-term wealth building (10+ years)")
    risk_level = st.session_state.get("risk_level", 50)
    portfolio_size = st.session_state.get("portfolio_size", 10_000)

    if risk_level <= 33:
        risk_band = "Conservative"
    elif risk_level <= 66:
        risk_band = "Balanced"
    else:
        risk_band = "Growth-focused"

    st.markdown(
        f'<p style="color:{_DIMTEXT};font-size:0.92rem;line-height:1.7;">'
        f'Mandate: <strong style="color:{_TEXT};">{goal}</strong>, risk level '
        f'<strong style="color:{_TEXT};">{risk_level}/100 ({risk_band})</strong>, '
        f'investing <strong style="color:{_TEXT};">£{portfolio_size:,}</strong>. '
        f'Current market regime: <strong style="color:{_TEXT};">{regime_label}</strong>.</p>',
        unsafe_allow_html=True,
    )
    st.markdown(_sub("Adjust your goal, investment amount, and risk level in the sidebar, then click Calculate my portfolio."), unsafe_allow_html=True)


def render_recommended_portfolio(result: dict) -> None:
    st.markdown(_h(2, "Recommended portfolio"), unsafe_allow_html=True)
    st.markdown(_sub("This is how to split your money. Investments are sorted from largest to smallest allocation."), unsafe_allow_html=True)

    weights = result["weights"]
    all_keys = result["all_keys"]
    display_names = result["display_names"]
    portfolio_size = result["portfolio_size"]

    rows = []
    for t in all_keys:
        w = float(weights.get(t, 0))
        if w > 0.01:
            rows.append({
                "Investment":      display_names.get(t, t),
                "What it is":      STOCK_DESCRIPTIONS.get(t, ""),
                "Type":            "Stock",
                "Your allocation": fmt_pct(w),
                "Amount":          f"£{w * portfolio_size:,.0f}",
            })
    rows.sort(key=lambda r: float(r["Your allocation"].rstrip("%")), reverse=True)
    _render_investment_table(rows)

    st.markdown(
        f'<p style="color:{_GREY};font-size:0.78rem;margin:10px 0 0 0;">'
        "Non-UK stocks are priced in their local currency. Returns are calculated in local currency terms — "
        "exchange rate movements are not accounted for in this model.</p>",
        unsafe_allow_html=True,
    )

    m = result["m"]
    final_value = portfolio_size * (1 + m["Annual Return"]) ** 5
    vol_pct = abs(m["Annual Volatility"]) * 100
    dd_pct  = abs(m["Max Drawdown"]) * 100

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(_h(3, "What to expect"), unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    _card(
        c1,
        headline = f"Based on historical returns, £{portfolio_size:,} could grow to £{final_value:,.0f} over 5 years",
        number   = fmt_pct(m["Annual Return"]) + " average return per year",
        sub      = "Historical only — past performance does not guarantee future results",
    )
    _card(
        c2,
        headline = f"In a typical year, expect your portfolio's price volatility to be around ±{vol_pct:.0f}%",
        number   = f"±{vol_pct:.0f}% typical annual movement",
        sub      = "Some years will be much better, some much worse — this is the average size of the swings",
    )
    _card(
        c3,
        headline = f"Worst historical drop before recovery: {dd_pct:.0f}%",
        number   = f"−{dd_pct:.0f}% at worst",
        sub      = "If you had invested at the worst possible moment, this is how far down you would have been before recovering",
    )


def main():
    st.set_page_config(
        page_title="Portfolio Optimiser",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_CSS, unsafe_allow_html=True)

    result = core.render_sidebar_and_pipeline()

    st.markdown(_h(1, "Your portfolio report"), unsafe_allow_html=True)
    st.markdown(
        _sub("An asset-management-style read on the current environment, your mandate, and the "
             "portfolio we'd recommend against it."),
        unsafe_allow_html=True,
    )
    _divider()

    regime_info = render_market_environment()
    st.markdown("<br>", unsafe_allow_html=True)
    render_investment_mandate(regime_info["regime"])
    _divider()

    if result is None:
        st.markdown(
            f'<p style="color:{_GREY};">Set your investment details in the sidebar, then click '
            f'<strong style="color:{_TEXT};">Calculate my portfolio</strong>.</p>'
            f'<p style="color:{_GREY};">We\'ll screen the global market for you, work out exactly how to split your '
            "money, show you what it would have returned historically, and explain every decision in plain English.</p>",
            unsafe_allow_html=True,
        )
        return

    render_recommended_portfolio(result)
    _divider()

    st.markdown(_h(2, "Portfolio characteristics"), unsafe_allow_html=True)
    st.markdown(_sub("A quick read on the style and diversification of the recommended portfolio."), unsafe_allow_html=True)
    core.render_portfolio_characteristics(result["portfolio_characteristics"], regime_info["regime"])
    _divider()

    st.markdown(_h(2, "Our investment process"), unsafe_allow_html=True)
    paragraphs = core.generate_investment_process_paragraphs(
        regime_info=result["regime_info"],
        n_universe=len(core.FULL_STOCK_UNIVERSE),
        n_quality_passed=result["n_quality_passed"],
        n_selected=len(result["selected_stocks"]),
        winner=result["winner"],
        driver_sentence=result["driver_sentence"],
        years_data=core.YEARS_DATA,
    )
    for p in paragraphs:
        st.markdown(p)
        st.markdown("<br>", unsafe_allow_html=True)

    _divider()
    st.markdown(
        f'<div style="text-align:center;padding:20px 0 8px;">'
        f'<p style="color:{_GREY};font-size:0.85rem;margin:0 0 10px 0;">'
        "Built something useful? We'd love to hear what you think.</p>"
        f'<a href="https://forms.gle/SSHiMbwoH78n4cyU8" target="_blank" rel="noopener" '
        f'style="display:inline-block;color:{_TEXT};font-size:0.85rem;font-weight:500;'
        f'text-decoration:none;padding:9px 22px;border:1px solid {_SLATE};'
        f'border-radius:6px;letter-spacing:0.03em;">'
        "Share feedback</a></div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
