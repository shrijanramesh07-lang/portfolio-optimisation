# Portfolio Recommender

**Live app: [portfolio-optimisation-nyy5h4ahxqbp25wkbkptuc.streamlit.app](https://portfolio-optimisation-nyy5h4ahxqbp25wkbkptuc.streamlit.app)**

A portfolio recommendation tool that looks at the current macro environment and tells you exactly what to invest in and how much, explained in plain English. Built in Python and deployed publicly via Streamlit.

---

## What it does

Enter how much you want to invest and your risk appetite. The app assesses the current macroeconomic environment — interest rates, inflation, market volatility — determines which sectors and assets make sense right now, and recommends a single portfolio with plain English explanations for every decision.

---

## How it works

**Step 1 — Macro assessment**
Pulls live data from FRED, the Bank of England, and Yahoo Finance: yield curve spread, CPI, GDP growth, VIX, UK base rate. Uses this to classify the current market regime — Late Cycle, Expansion, Recovery, Stagflation, or Risk-Off.

**Step 2 — Sector tilts**
Based on the regime, applies sector tilts informed by historical relationships between macro conditions and sector performance. In a Late Cycle environment, defensive sectors (Healthcare, Consumer Staples, Bonds) are favoured. In Recovery, growth sectors (Technology, Consumer Discretionary) are preferred.

**Step 3 — Asset scoring and selection**
Scores 35 assets — UK, US, and European equities, investment trusts, REITs, bonds, and gold — based on sector tilt, fundamental quality (profitability, revenue growth, debt levels), and historical risk-adjusted return. Selects the highest-scoring assets for the portfolio.

**Step 4 — Risk Parity optimisation**
Sizes positions using Risk Parity — every investment contributes equally to the overall risk of the portfolio. This produces balanced, diversified allocations without relying on noisy return forecasts. Position sizes scale with the user's risk setting.

---

## Asset universe

35 assets across six categories:

- UK large cap equities (AstraZeneca, Shell, Unilever, BAE Systems, and others)
- US large cap equities (Apple, Microsoft, Nvidia, JPMorgan, and others)
- European equities (ASML, Novo Nordisk, LVMH, Nestle)
- Investment trusts (Scottish Mortgage, City of London, Polar Capital Technology)
- Real assets (UK Property REIT, Physical Gold)
- Fixed income (UK Gilts, US Treasuries, Global Corporate Bonds)

## Tech stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| yfinance | Historical price data and fundamentals |
| pandas / numpy | Data manipulation and matrix operations |
| scipy | Risk Parity optimisation (SLSQP) |
| plotly | Interactive charts |
| streamlit | Web app and deployment |
| requests | Live macro data from FRED and Bank of England |

## Limitations

- All return and risk estimates are historical — past performance does not guarantee future results
- Returns for non-UK stocks are in local currency — exchange rate movements are not accounted for
- This tool is for educational purposes only and does not constitute financial advice. Capital is at risk.

## Built by

Shrijan Ramesh — Economics student, University of Cambridge
