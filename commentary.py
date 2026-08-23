"""Claude-generated market commentary for the 'Market environment' section, cached 24h."""

import os

import streamlit as st

_SYSTEM_PROMPT = (
    "You are a senior asset manager writing a brief market commentary for a client portfolio "
    "report. Write in clear, professional but accessible English. No jargon without explanation. "
    "Maximum 200 words."
)

_MODEL = "claude-sonnet-4-6"


def _get_api_key() -> "str | None":
    try:
        key = st.secrets.get("ANTHROPIC_API_KEY")
        if key:
            return key
    except Exception:
        pass
    return os.environ.get("ANTHROPIC_API_KEY")


def _fallback_commentary(macro: dict, regime: str) -> str:
    bits = []
    if "us_10y_yield" in macro:
        bits.append(f"the US 10-year yield sits at {macro['us_10y_yield']:.1f}%")
    if "us_cpi_yoy" in macro:
        bits.append(f"US inflation is running at {macro['us_cpi_yoy']:.1f}% year on year")
    if "vix" in macro:
        bits.append(f"the VIX is at {macro['vix']:.0f}")
    data_txt = "; ".join(bits) if bits else "current data"
    return (
        f"The current investment environment is best characterised as **{regime}**, based on {data_txt}. "
        "In this environment, portfolio positioning should reflect the balance between growth and defensive "
        "sectors implied by the prevailing rate and inflation backdrop, while keeping an eye on volatility "
        "as the key signal for risk appetite. Key risk to monitor: a sharp shift in either inflation "
        "expectations or the interest rate outlook could quickly change the sector leadership described above."
    )


@st.cache_data(show_spinner=False, ttl=86400)
def get_market_commentary(macro: dict, regime: str) -> str:
    api_key = _get_api_key()
    if not api_key:
        return _fallback_commentary(macro, regime)

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)

        user_prompt = (
            "Write a macro commentary explaining the current investment environment and what it means "
            "for equity portfolio positioning. Use these current data points: "
            f"US 10yr yield: {macro.get('us_10y_yield', 'n/a')}%, "
            f"UK base rate: {macro.get('uk_base_rate', 'n/a')}%, "
            f"US CPI: {macro.get('us_cpi_yoy', 'n/a')}% year on year, "
            f"Yield curve spread: {macro.get('yield_curve_spread', 'n/a')}%, "
            f"VIX: {macro.get('vix', 'n/a')}, "
            f"FTSE 100 12m return: {macro.get('ftse_12m_return', 'n/a')}%, "
            f"Current regime: {regime}. "
            "Explain what this means for sector positioning — which sectors benefit from this environment "
            "and which face headwinds. End with one sentence on the key risk to monitor."
        )

        response = client.messages.create(
            model=_MODEL,
            max_tokens=600,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = next((b.text for b in response.content if b.type == "text"), "")
        return text.strip() if text.strip() else _fallback_commentary(macro, regime)
    except Exception:
        return _fallback_commentary(macro, regime)
