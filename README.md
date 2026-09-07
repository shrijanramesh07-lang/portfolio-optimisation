Portfolio Recommender
Live app: https://portfolio-optimisation-nyy5h4ahxqbp25wkbkptuc.streamlit.app

A portfolio recommendation tool that pulls live macro data and tells you exactly what to invest in and how much, with every decision explained in plain English by an AI analyst working from real market data. Built in Python, deployed publicly via Streamlit.

What it does
Enter how much you want to invest and your risk appetite. The app pulls live economic data from the Federal Reserve and Bank of England, assesses the current market environment, selects the assets that fit that environment, and returns a single recommended portfolio with a plain English explanation for every decision — what the market is doing, why each asset was chosen, and what could go wrong.

How it works
Step 1 — Live macro assessment
Pulls current data from FRED (Federal Reserve), Bank of England Statistical Database, and Yahoo Finance: yield curve spread, US and UK CPI, GDP growth, unemployment, VIX, credit spreads, and market returns. Classifies the current environment into one of five regimes: Late Cycle, Expansion, Recovery, Stagflation, or Risk-Off.

Step 2 — Sector tilts
Applies sector tilts based on the identified regime, informed by historical relationships between macro conditions and sector performance. In a Late Cycle environment, defensive sectors (Healthcare, Consumer Staples, Bonds) are favoured. In Recovery, growth sectors (Technology, Consumer Discretionary) are preferred.

Step 3 — Asset scoring and selection
Scores 35 assets — UK, US, and European equities, investment trusts, REITs, bonds, and gold — on sector fit, fundamental quality (profitability, revenue growth, debt levels), and historical risk-adjusted return. Selects the highest-scoring assets.

Step 4 — Risk Parity optimisation
Sizes positions so every asset contributes equally to total portfolio risk. More volatile assets receive smaller allocations, scaling with the user's risk setting. Uses scipy SLSQP optimisation with dynamic volatility-based position caps.

Step 5 — AI-generated rationale
Calls the Claude API with the actual macro data and portfolio output to generate a fresh, specific investment rationale — what the market environment means, why each asset was chosen, and what risks to watch. Not a template — generated from real data every time.

Asset universe
35 assets across six categories:

UK large cap equities (AstraZeneca, Shell, Unilever, BAE Systems, and others)
US large cap equities (Apple, Microsoft, Nvidia, JPMorgan, and others)
European equities (ASML, Novo Nordisk, LVMH, Nestle)
Investment trusts (Scottish Mortgage, City of London, Polar Capital Technology)
Real assets (UK Property REIT, Physical Gold)
Fixed income (UK Gilts, US Treasuries, Global Corporate Bonds)
Data sources
Federal Reserve Economic Data (FRED) — yield curve, CPI, GDP, unemployment, credit spreads
Bank of England Statistical Database (IUMABEDR) — UK base rate
Yahoo Finance — VIX, market returns, individual stock data and fundamentals
Anthropic Claude API — investment rationale generation
Tech stack
Tool	Purpose
Python	Core language
yfinance	Price data and fundamentals
pandas / numpy	Data manipulation and matrix operations
scipy	Risk Parity optimisation (SLSQP)
plotly	Interactive charts
streamlit	Web app and deployment
requests	Live macro data from FRED and Bank of England
anthropic	AI-generated investment rationale
Limitations
All return and risk estimates are historical — past performance does not guarantee future results
Returns for non-UK stocks are in local currency — exchange rate movements are not accounted for
The macro regime framework is a simplification — real market environments are more complex and contested
This tool is for educational purposes only and does not constitute financial advice. Capital is at risk
Built by
Shrijan Ramesh — Economics student, University of Cambridge
