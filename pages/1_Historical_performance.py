from datetime import date, timedelta

import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

import app
from app import (
    CSS, _h, _sub, _divider, ACCENT, POSITIVE, SECONDARY, HEADING, DIVIDER,
    fmt_pct, YEARS_DATA,
)


@st.cache_data(show_spinner=False)
def _download_ftse(years: int):
    end = date.today()
    start = end - timedelta(days=years * 365 + 30)
    try:
        raw = yf.download("^FTSE", start=start.isoformat(), end=end.isoformat(), auto_adjust=True, progress=False)
    except Exception:
        return None
    if raw is None or raw.empty:
        return None
    return raw["Close"].squeeze().dropna()


def main():
    st.set_page_config(page_title="Historical performance — Portfolio Recommender", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)

    result = app.render_sidebar_and_pipeline()

    st.markdown(_h(1, "Historical performance"), unsafe_allow_html=True)
    st.markdown(
        _sub("How your recommended portfolio would have performed over the last 3 years, "
             "compared to the UK stock market and a simple equal split."),
        unsafe_allow_html=True,
    )
    _divider()

    if result is None:
        st.markdown(
            f'<p style="color:{SECONDARY};">Set your investment details in the sidebar and click '
            f'<strong style="color:{HEADING};">Calculate my portfolio</strong> first.</p>',
            unsafe_allow_html=True,
        )
        return

    sel_returns = result["sel_returns"]
    weights = result["weights"]
    selected = result["selected"]

    port_returns = sel_returns[selected] @ weights.reindex(selected).fillna(0).values
    port_cum = (1 + port_returns).cumprod()

    eq_returns = sel_returns[selected].mean(axis=1)
    eq_cum = (1 + eq_returns).cumprod()

    ftse_prices = _download_ftse(YEARS_DATA)
    ftse_cum = None
    if ftse_prices is not None and not ftse_prices.empty:
        ftse_returns = ftse_prices.pct_change().dropna()
        common = port_cum.index.intersection(ftse_returns.index)
        if len(common) > 0:
            ftse_cum = (1 + ftse_returns.loc[common]).cumprod()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=port_cum.index, y=port_cum.values, name="Your recommended portfolio", line=dict(color=ACCENT, width=2.5)))
    fig.add_trace(go.Scatter(x=eq_cum.index, y=eq_cum.values, name="Equal split of the same investments", line=dict(color="#C4A882", width=2)))
    if ftse_cum is not None:
        fig.add_trace(go.Scatter(x=ftse_cum.index, y=ftse_cum.values, name="FTSE 100", line=dict(color=POSITIVE, width=2, dash="dash")))
    fig.update_layout(
        title="What £1 would have become over the last 3 years",
        yaxis_title="Value of £1 invested",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=440,
        margin=dict(l=0, r=0, t=55, b=0),
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=SECONDARY),
        title_font=dict(color=HEADING),
        xaxis=dict(gridcolor="#262A3A", linecolor=DIVIDER, zerolinecolor=DIVIDER),
        yaxis=dict(gridcolor="#262A3A", linecolor=DIVIDER, zerolinecolor=DIVIDER),
    )
    st.plotly_chart(fig, use_container_width=True)

    port_total_return = float(port_cum.iloc[-1] - 1)
    eq_total_return = float(eq_cum.iloc[-1] - 1)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.metric("Your portfolio, 3-year return", fmt_pct(port_total_return))
    c2.metric("Equal split, 3-year return", fmt_pct(eq_total_return))
    if ftse_cum is not None:
        ftse_total_return = float(ftse_cum.iloc[-1] - 1)
        st.metric("FTSE 100, 3-year return", fmt_pct(ftse_total_return))

    st.markdown("<br>", unsafe_allow_html=True)
    beat_eq = port_total_return > eq_total_return
    st.markdown(
        f"Weighting each investment by Risk Parity rather than splitting equally "
        f"{'added' if beat_eq else 'gave up'} value over this period — the recommended portfolio "
        f"{'returned more than' if beat_eq else 'returned less than'} a simple equal split of the same investments. "
        "As always, this is a look backwards, not a promise about what happens next."
    )


if __name__ == "__main__":
    main()
