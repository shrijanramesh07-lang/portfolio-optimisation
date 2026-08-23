import streamlit as st

import core
from core import (
    _CSS, _h, _sub, _divider, _GREY, _TEXT,
    _render_risk_score_chart, _render_risk_cap_table,
    generate_risk_score_summary_sentence, generate_role_explanations,
    generate_allocation_explanations, calculate_universe_sharpes,
)


def main():
    st.set_page_config(page_title="Why these assets — Portfolio Optimiser", layout="wide", initial_sidebar_state="expanded")
    st.markdown(_CSS, unsafe_allow_html=True)

    result = core.render_sidebar_and_pipeline()

    st.markdown(_h(1, "Why these assets, and why these amounts?"), unsafe_allow_html=True)
    _divider()

    if result is None:
        st.markdown(
            f'<p style="color:{_GREY};">Set your investment details in the sidebar and click '
            f'<strong style="color:{_TEXT};">Calculate my portfolio</strong> on the Home page first.</p>',
            unsafe_allow_html=True,
        )
        return

    held_items = result["held_items"]
    risk_level = result["risk_level"]
    quality_scores = result["quality_scores"]
    quality_multipliers = result["quality_multipliers"]

    st.markdown(_h(3, "How we scored each investment"), unsafe_allow_html=True)
    _render_risk_score_chart([(k, n, s) for k, n, s, w in held_items])
    avg_score = (sum(s for _, _, s, _ in held_items) / len(held_items)) if held_items else 0.0
    st.markdown(generate_risk_score_summary_sentence(avg_score))

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(_h(3, "How your risk setting shaped the limits"), unsafe_allow_html=True)
    st.markdown(
        f"You set your risk level to {risk_level}%. This is how it affected the maximum we were willing to invest "
        "in each asset — riskier assets get tighter limits, but your risk setting loosens them as you move toward growth. "
        "Fundamental quality further nudges the cap up or down for each stock (see the Stock universe page)."
    )
    _render_risk_cap_table([(k, n, s) for k, n, s, w in held_items], risk_level, quality_multipliers)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(_h(3, "Why the optimiser picked these investments"), unsafe_allow_html=True)
    _seen_terms = set()
    mean_returns = result["mean_returns"]
    cov_matrix = result["cov_matrix"]
    all_keys = result["all_keys"]
    combined = result["combined"]
    universe_sharpes = calculate_universe_sharpes(mean_returns, cov_matrix, all_keys)
    universe_avg_sharpe = float(universe_sharpes.mean())
    sharpe_threshold = float(universe_sharpes.quantile(0.75))
    for block in generate_role_explanations(
        held_items, universe_sharpes, universe_avg_sharpe, sharpe_threshold,
        combined[all_keys], set(), _seen_terms, quality_scores, quality_multipliers,
    ):
        st.markdown(block)

    _divider()

    st.markdown(_h(2, "Why is the money split this way?"), unsafe_allow_html=True)
    st.markdown(
        _sub("The model considered every combination of ways to divide your money across your screened stocks — "
             "the range of possible portfolios — and settled on these weights because they give you the best "
             "combination of growth and stability for the risk level you chose, based on 5 years of historical data."),
        unsafe_allow_html=True,
    )

    selected_stocks = result["selected_stocks"]
    names = result["names"]
    weights = result["weights"]
    stock_weights_for_explain = weights.reindex(selected_stocks).fillna(0)
    for block in generate_allocation_explanations(
        stock_weights_for_explain,
        mean_returns.reindex(selected_stocks),
        cov_matrix.loc[selected_stocks, selected_stocks],
        combined[selected_stocks],
        names,
    ):
        st.markdown(block)
        _divider()


if __name__ == "__main__":
    main()
