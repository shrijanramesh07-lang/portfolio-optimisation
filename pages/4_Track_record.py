import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core
from core import (
    _CSS, _h, _sub, _divider, _GREY, _TEXT, _SLATE, _SAGE, _BORDER,
    fmt_pct, fmt_2dp, _label, TEST_DAYS,
    generate_backtest_intro, _trust_section, generate_backtest_verdict,
    _render_comparison, generate_method_explanation,
)


def main():
    st.set_page_config(page_title="Track record — Portfolio Optimiser", layout="wide", initial_sidebar_state="expanded")
    st.markdown(_CSS, unsafe_allow_html=True)

    result = core.render_sidebar_and_pipeline()

    st.markdown(_h(1, "Track record against benchmarks"), unsafe_allow_html=True)
    _divider()

    if result is None:
        st.markdown(
            f'<p style="color:{_GREY};">Set your investment details in the sidebar and click '
            f'<strong style="color:{_TEXT};">Calculate my portfolio</strong> on the Home page first.</p>',
            unsafe_allow_html=True,
        )
        return

    display_cum   = result["display_cum"]
    eq_cum        = result["eq_cum"]
    bench_cum     = result["bench_cum"]
    balanced_cum  = result["balanced_cum"]
    portfolio_size = result["portfolio_size"]
    investing_goal = result["investing_goal"]

    # om/em/bm/balm are derived here from the stored cumulative series
    from core import performance_metrics
    def _bm(cum):
        return performance_metrics(cum.pct_change().dropna()) if not cum.empty else {
            "Sharpe Ratio": 0.0, "Annual Return": 0.0, "Annual Volatility": 0.0,
            "Max Drawdown": 0.0, "Sortino Ratio": 0.0,
        }
    om, em, bm = _bm(display_cum), _bm(eq_cum), _bm(bench_cum)
    balm = result["balanced_m"]

    st.markdown(generate_backtest_intro(om, em, bm, investing_goal))

    n_test_periods = max(1, len(eq_cum) // TEST_DAYS)
    st.markdown(
        _trust_section(
            om, em, bm, n_test_periods, portfolio_size, display_cum, eq_cum, bench_cum,
            balanced_m=balm, portfolio_characteristics=result["portfolio_characteristics"],
        ),
        unsafe_allow_html=True,
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=display_cum.index, y=display_cum.values, name="Recommended Portfolio",
        line=dict(color=_SLATE, width=2.5),
    ))
    fig.add_trace(go.Scatter(
        x=eq_cum.index, y=eq_cum.values, name="Naive equal split",
        line=dict(color="#C4A882", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=bench_cum.index, y=bench_cum.values, name="UK Market",
        line=dict(color=_SAGE, width=2, dash="dash"),
    ))
    if not balanced_cum.empty:
        fig.add_trace(go.Scatter(
            x=balanced_cum.index, y=balanced_cum.values, name="Balanced benchmark",
            line=dict(color="#7A6B8A", width=2, dash="dot"),
        ))
    fig.update_layout(
        title         = "What £1 would have become (tested on data the model had never seen)",
        yaxis_title   = "Portfolio value (£1 start)",
        legend        = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height        = 420,
        margin        = dict(l=0, r=0, t=55, b=0),
        hovermode     = "x unified",
        paper_bgcolor = "rgba(0,0,0,0)",
        plot_bgcolor  = "rgba(0,0,0,0)",
        font          = dict(color=_GREY),
        title_font    = dict(color=_TEXT),
        xaxis         = dict(gridcolor="#1E2130", linecolor=_BORDER, zerolinecolor=_BORDER),
        yaxis         = dict(gridcolor="#1E2130", linecolor=_BORDER, zerolinecolor=_BORDER),
    )
    st.plotly_chart(fig, use_container_width=True)

    for line in generate_backtest_verdict(om, em, bm):
        st.markdown(line)

    with st.expander("Show me the numbers"):
        labels = ["Annual Return", "Annual Volatility", "Sharpe Ratio", "Sortino Ratio", "Max Drawdown"]
        fmts   = [fmt_pct, fmt_pct, fmt_2dp, fmt_2dp, fmt_pct]
        data = {
            "Metric":                [_label(l) for l in labels],
            "Recommended Portfolio": [f(om[l]) for l, f in zip(labels, fmts)],
            "Naive equal split":     [f(em[l]) for l, f in zip(labels, fmts)],
            "UK Market":             [f(bm[l]) for l, f in zip(labels, fmts)],
        }
        if balm is not None:
            data["Balanced benchmark"] = [f(balm.get(l, 0.0)) for l, f in zip(labels, fmts)]
        compare_df = pd.DataFrame(data)
        st.dataframe(compare_df, use_container_width=True, hide_index=True)

    _divider()

    with st.expander("Technical methodology — for reference"):
        st.markdown(_h(3, "How the portfolio was constructed"), unsafe_allow_html=True)
        st.markdown(
            "To find your optimal allocation, we tested three different portfolio construction approaches on "
            "your screened stocks. The first looks purely at how each stock has performed historically and finds "
            "the combination that would have worked best. The second ignores recent history and instead starts "
            "from what the market collectively expects each stock to return. The third sizes each position so it "
            "contributes equally to overall portfolio risk, rather than targeting a specific return."
        )
        exp_parts = generate_method_explanation(
            result["winner"], result["mvo_bt_m"], result["bl_bt_m"], result["rp_bt_m"], result["comb_bt_m"],
            result["mvo_weights"], result["bl_weights"], result["rp_weights"], result["combined_w"],
            result["display_names"],
        )
        for p in exp_parts:
            if p:
                st.markdown(p)

        st.markdown("<br>", unsafe_allow_html=True)
        m = result["m"]
        tc1, tc2, tc3, tc4 = st.columns(4)
        tc1.metric(_label("Annual Return"),     fmt_pct(m["Annual Return"]),
                   help="Average yearly gain this allocation would historically have produced.")
        tc2.metric(_label("Annual Volatility"), fmt_pct(m["Annual Volatility"]),
                   help="How much the portfolio's value has historically moved up and down per year.")
        tc3.metric(_label("Sharpe Ratio"),      fmt_2dp(m["Sharpe Ratio"]),
                   help=f"Return above the UK gilt rate (~{core.RISK_FREE_RATE*100:.1f}%) per unit of risk. Higher is better.")
        tc4.metric(_label("Sortino Ratio"),     fmt_2dp(m["Sortino Ratio"]),
                   help="Like return-per-unit-of-risk but only counts bad days as risk.")

        if not result["mvo_opt_cum"].empty and not result["bl_opt_cum"].empty and not result["rp_opt_cum"].empty:
            _render_comparison(
                mvo_weights=result["mvo_weights"],
                bl_weights=result["bl_weights"],
                rp_weights=result["rp_weights"],
                combined_w=result["combined_w"],
                names=result["display_names"],
                mvo_cum=result["mvo_opt_cum"],
                bl_cum=result["bl_opt_cum"],
                rp_cum=result["rp_opt_cum"],
                comb_cum=result["comb_opt_cum"],
                bench_cum=result["bench_cum"],
                winner=result["winner"],
            )


if __name__ == "__main__":
    main()
