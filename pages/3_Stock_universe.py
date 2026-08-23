import numpy as np
import streamlit as st

import core
from core import (
    _CSS, _h, _sub, _divider, _GREY, _TEXT, TRADING_DAYS,
    generate_selection_rationale_paragraph, _render_stock_screening_expander,
    generate_left_out_explanations,
)


def main():
    st.set_page_config(page_title="Stock universe — Portfolio Optimiser", layout="wide", initial_sidebar_state="expanded")
    st.markdown(_CSS, unsafe_allow_html=True)

    result = core.render_sidebar_and_pipeline()

    st.markdown(_h(1, "Stock universe"), unsafe_allow_html=True)
    st.markdown(_sub("Which stocks were screened, why the final selection was made, and what was left out."), unsafe_allow_html=True)
    _divider()

    if result is None:
        st.markdown(
            f'<p style="color:{_GREY};">Set your investment details in the sidebar and click '
            f'<strong style="color:{_TEXT};">Calculate my portfolio</strong> on the Home page first.</p>',
            unsafe_allow_html=True,
        )
        return

    selected_stocks = result["selected_stocks"]
    sector_map = result["sector_map"]
    weights = result["weights"]
    names = result["names"]
    all_sharpes = result["all_sharpes"]
    quality_scores = result["quality_scores"]

    st.markdown(_h(3, "Why these investments were chosen"), unsafe_allow_html=True)
    st.markdown(
        generate_selection_rationale_paragraph(
            selected_stocks, sector_map, weights, len(core.FULL_STOCK_UNIVERSE)
        )
    )

    st.markdown("<br>", unsafe_allow_html=True)
    _render_stock_screening_expander(selected_stocks, all_sharpes, weights, names, quality_scores)

    _divider()

    st.markdown(_h(3, "What we left out and why"), unsafe_allow_html=True)
    all_keys = result["all_keys"]
    combined = result["combined"]
    returns_all = result["returns_all"]
    risk_scores = result["risk_scores"]
    max_vol = float((combined[all_keys].std() * np.sqrt(TRADING_DAYS)).max())
    _seen_terms = set()
    display_names = result["display_names"]
    for block in generate_left_out_explanations(
        all_sharpes, selected_stocks, weights, all_keys,
        display_names, combined[all_keys], returns_all, risk_scores, max_vol, _seen_terms,
    ):
        st.markdown(block)


if __name__ == "__main__":
    main()
