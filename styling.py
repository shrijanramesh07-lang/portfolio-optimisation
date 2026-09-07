"""Dark theme CSS and small styled-component helpers."""

import streamlit as st

BG = "#161822"
CARD_BG = "#1E2130"
ACCENT = "#4A6FA5"
POSITIVE = "#52796F"
NEGATIVE = "#9B6B6B"
TEXT = "#E8E9F0"
HEADING = "#F0F0F5"
SECONDARY_TEXT = "#8B8FA8"
DIVIDER = "#2A2D3E"


def inject_css():
    st.markdown(f"""
    <style>
        .stApp {{
            background-color: {BG};
            color: {TEXT};
        }}

        [data-testid="stSidebar"] {{
            background-color: {CARD_BG};
            border-right: 1px solid {DIVIDER};
        }}
        [data-testid="stSidebar"] * {{
            color: {TEXT};
        }}

        h1, h2, h3, h4 {{
            color: {HEADING} !important;
            font-weight: 600;
        }}

        p, li, span, label, div {{
            color: {TEXT};
        }}

        [data-testid="stCaptionContainer"], .pr-secondary {{
            color: {SECONDARY_TEXT} !important;
        }}

        hr, [data-testid="stDivider"] {{
            border-color: {DIVIDER} !important;
            background-color: {DIVIDER} !important;
        }}

        .stButton > button {{
            background-color: {ACCENT};
            color: {HEADING};
            border: none;
            border-radius: 6px;
            font-weight: 600;
            padding: 0.6rem 1.2rem;
        }}
        .stButton > button:hover {{
            background-color: #5A80B8;
            color: {HEADING};
        }}

        [data-testid="stMetric"] {{
            background-color: {CARD_BG};
            border: 1px solid {DIVIDER};
            border-radius: 8px;
            padding: 1rem 1rem 0.6rem 1rem;
        }}
        [data-testid="stMetricLabel"] {{
            color: {SECONDARY_TEXT} !important;
        }}
        [data-testid="stMetricValue"] {{
            color: {HEADING} !important;
        }}

        [data-testid="stTable"], .stDataFrame {{
            background-color: {CARD_BG};
        }}

        thead tr th {{
            background-color: {CARD_BG} !important;
            color: {SECONDARY_TEXT} !important;
            border-bottom: 1px solid {DIVIDER} !important;
        }}
        tbody tr td {{
            background-color: {CARD_BG} !important;
            color: {TEXT} !important;
            border-bottom: 1px solid {DIVIDER} !important;
        }}

        .pr-card {{
            background-color: {CARD_BG};
            border: 1px solid {DIVIDER};
            border-radius: 10px;
            padding: 1.1rem 1.3rem;
            margin-bottom: 0.9rem;
        }}

        .pr-bullet-blue {{
            background-color: {CARD_BG};
            border-left: 4px solid {ACCENT};
            border-radius: 4px;
            padding: 0.7rem 1rem;
            margin-bottom: 0.7rem;
        }}

        .pr-bullet-rose {{
            background-color: {CARD_BG};
            border-left: 4px solid {NEGATIVE};
            border-radius: 4px;
            padding: 0.7rem 1rem;
            margin-bottom: 0.7rem;
        }}

        .pr-positive {{ color: {POSITIVE} !important; font-weight: 600; }}
        .pr-negative {{ color: {NEGATIVE} !important; font-weight: 600; }}

        .pr-section-heading {{
            color: {HEADING};
            font-size: 1.5rem;
            font-weight: 700;
            margin-top: 1.6rem;
            margin-bottom: 0.8rem;
        }}

        .pr-watch-label {{
            color: {SECONDARY_TEXT};
            font-weight: 600;
            margin-bottom: 0.2rem;
        }}
        .pr-watch-text {{
            font-style: italic;
            color: {TEXT};
        }}

        .pr-warning-banner {{
            background-color: {CARD_BG};
            border: 1px solid {NEGATIVE};
            border-left: 4px solid {NEGATIVE};
            border-radius: 8px;
            padding: 0.9rem 1.2rem;
            margin-bottom: 1rem;
            color: {TEXT};
        }}
    </style>
    """, unsafe_allow_html=True)


def section_heading(text: str):
    st.markdown(f'<div class="pr-section-heading">{text}</div>', unsafe_allow_html=True)


def divider():
    st.markdown(f'<hr style="border: none; border-top: 1px solid {DIVIDER}; margin: 1.6rem 0;">',
                unsafe_allow_html=True)


def card(content_html: str):
    st.markdown(f'<div class="pr-card">{content_html}</div>', unsafe_allow_html=True)


def bullet_blue(text: str):
    st.markdown(f'<div class="pr-bullet-blue">{text}</div>', unsafe_allow_html=True)


def bullet_rose(text: str):
    st.markdown(f'<div class="pr-bullet-rose">{text}</div>', unsafe_allow_html=True)


def secondary_text(text: str):
    st.markdown(f'<p class="pr-secondary">{text}</p>', unsafe_allow_html=True)


def warning_banner(text: str):
    st.markdown(f'<div class="pr-warning-banner">{text}</div>', unsafe_allow_html=True)


def metric_card(label: str, value: str, caption: str):
    st.markdown(f"""
    <div class="pr-card" style="text-align:left; padding:0.9rem 1.1rem;">
        <div style="color:{SECONDARY_TEXT}; font-size:0.82rem; margin-bottom:0.3rem;">{label}</div>
        <div style="color:{HEADING}; font-size:1.5rem; font-weight:700; line-height:1.2;">{value}</div>
        <div style="color:{SECONDARY_TEXT}; font-size:0.78rem; margin-top:0.35rem;">{caption}</div>
    </div>
    """, unsafe_allow_html=True)


def signed_pct(value: float) -> str:
    if value is None:
        return "n/a"
    css_class = "pr-positive" if value >= 0 else "pr-negative"
    sign = "+" if value >= 0 else ""
    return f'<span class="{css_class}">{sign}{value:.1f}%</span>'
