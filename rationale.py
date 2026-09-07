"""Step 7 — single Claude API call that generates all explanatory text."""

import json
import os

import streamlit as st
from anthropic import Anthropic

CLAUDE_MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = (
    "You are a senior asset manager writing a client portfolio report. Write in "
    "plain English throughout — intelligent but accessible, as if explaining to a "
    "smart person with no finance background. No jargon without an immediate "
    "plain English explanation. Be specific — reference actual numbers from the "
    "macro data provided. Maximum total output 600 words across all sections."
)


class RationaleError(Exception):
    pass


def _get_api_key():
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:
        return None


def _fmt(value, decimals=2):
    return f"{value:.{decimals}f}" if value is not None else "not available"


def _build_user_prompt(macro_data: dict, regime: str, asset_weights: list, risk_label: str) -> str:
    asset_lines = ", ".join(f"{name} {weight * 100:.1f}%" for name, weight in asset_weights)

    return f"""Generate investment rationale for a portfolio recommendation app. The current macro data is: UK base rate {_fmt(macro_data.get('uk_base_rate'))}%, US CPI {_fmt(macro_data.get('us_cpi_yoy'))}% year on year, UK CPI {_fmt(macro_data.get('uk_cpi_yoy'))}% year on year, yield curve spread {_fmt(macro_data.get('t10y2y'))}%, VIX {_fmt(macro_data.get('vix'))}, FTSE 100 12 month return {_fmt(macro_data.get('ftse_12m'))}%, S&P 500 12 month return {_fmt(macro_data.get('spx_12m'))}%, US GDP growth {_fmt(macro_data.get('us_gdp_growth'))}%, UK GDP growth {_fmt(macro_data.get('uk_gdp_growth'))}%, US unemployment {_fmt(macro_data.get('us_unemployment'))}%, gold 3 month return {_fmt(macro_data.get('gold_3m'))}%, US high yield credit spread {_fmt(macro_data.get('us_hy_credit_spread'))}%. Current regime: {regime}. Selected portfolio assets and weights: {asset_lines}. User risk setting: {risk_label}.

Return a JSON object with exactly these keys:

macro_summary: two sentences describing the current market environment using the actual numbers provided. Be specific and analytical, not generic.

regime_explanation: one sentence explaining what this regime means for investors in plain English, referencing the most compelling data point.

sector_rationale: an array of exactly three objects, each with keys sector_decision (string naming the sector tilt) and explanation (one sentence explaining why, tied to a specific macro number). Pick the three most interesting tilts — the ones with the clearest macro logic.

one_to_watch: one sentence identifying the single most important indicator to monitor right now and why.

asset_rationale: an object where each key is an asset name from the portfolio and the value is a two sentence explanation — first sentence on why it fits the current macro environment with a specific data reference, second sentence on its quality or diversification contribution.

risks: an array of exactly three strings, each a one sentence plain English risk to the current allocation."""


def _parse_json_response(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    return json.loads(text)


@st.cache_data(ttl=21600, show_spinner="Generating investment rationale...")
def get_claude_rationale(macro_data: dict, regime: str, asset_weights: tuple, risk_label: str) -> dict:
    """asset_weights: tuple of (name, weight) pairs, so this stays hashable
    for st.cache_data."""
    api_key = _get_api_key()
    if not api_key:
        raise RationaleError("No ANTHROPIC_API_KEY configured")

    client = Anthropic(api_key=api_key)
    prompt = _build_user_prompt(macro_data, regime, list(asset_weights), risk_label)

    try:
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=2500,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        text = response.content[0].text
        return _parse_json_response(text)
    except Exception as exc:
        raise RationaleError(str(exc)) from exc
