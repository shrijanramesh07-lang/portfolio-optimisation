"""Static definition of the investable asset universe."""

ASSET_UNIVERSE = [
    # UK Equities
    {"name": "AstraZeneca", "ticker": "AZN.L", "sector": "Healthcare",
     "description": "Prescription medicines and cancer treatments", "type": "equity"},
    {"name": "GSK", "ticker": "GSK.L", "sector": "Healthcare",
     "description": "Vaccines and specialty medicines", "type": "equity"},
    {"name": "Unilever", "ticker": "ULVR.L", "sector": "Consumer Staples",
     "description": "Everyday brands — Dove, Marmite, Ben and Jerry's", "type": "equity"},
    {"name": "Diageo", "ticker": "DGE.L", "sector": "Consumer Staples",
     "description": "Johnnie Walker, Guinness, and premium spirits", "type": "equity"},
    {"name": "Shell", "ticker": "SHEL.L", "sector": "Energy",
     "description": "Oil, gas, and growing renewables business", "type": "equity"},
    {"name": "BP", "ticker": "BP.L", "sector": "Energy",
     "description": "Oil, gas, and renewable energy", "type": "equity"},
    {"name": "HSBC", "ticker": "HSBA.L", "sector": "Financials",
     "description": "Global banking across 60 countries", "type": "equity"},
    {"name": "Barclays", "ticker": "BARC.L", "sector": "Financials",
     "description": "UK retail and investment banking", "type": "equity"},
    {"name": "BAE Systems", "ticker": "BA.L", "sector": "Industrials",
     "description": "Defence equipment for governments worldwide", "type": "equity"},
    {"name": "Rolls-Royce", "ticker": "RR.L", "sector": "Industrials",
     "description": "Jet engines and power systems", "type": "equity"},
    {"name": "National Grid", "ticker": "NG.L", "sector": "Utilities",
     "description": "Electricity and gas infrastructure across UK and US", "type": "equity"},
    {"name": "Rightmove", "ticker": "RMV.L", "sector": "Technology",
     "description": "The UK's dominant property search platform", "type": "equity"},
    {"name": "Relx", "ticker": "REL.L", "sector": "Technology",
     "description": "Data analytics and professional information services", "type": "equity"},

    # US Equities
    {"name": "Apple", "ticker": "AAPL", "sector": "Technology",
     "description": "iPhones, Macs, and the App Store", "type": "equity"},
    {"name": "Microsoft", "ticker": "MSFT", "sector": "Technology",
     "description": "Windows, Office, and Azure cloud computing", "type": "equity"},
    {"name": "Nvidia", "ticker": "NVDA", "sector": "Technology",
     "description": "Chips that power artificial intelligence", "type": "equity"},
    {"name": "Alphabet", "ticker": "GOOGL", "sector": "Technology",
     "description": "Google Search, YouTube, and Google Cloud", "type": "equity"},
    {"name": "Johnson and Johnson", "ticker": "JNJ", "sector": "Healthcare",
     "description": "Medical devices, pharmaceuticals, and consumer health", "type": "equity"},
    {"name": "JPMorgan Chase", "ticker": "JPM", "sector": "Financials",
     "description": "America's largest bank", "type": "equity"},
    {"name": "Procter and Gamble", "ticker": "PG", "sector": "Consumer Staples",
     "description": "Tide, Pampers, Gillette — everyday household brands", "type": "equity"},
    {"name": "Exxon Mobil", "ticker": "XOM", "sector": "Energy",
     "description": "America's largest oil and gas company", "type": "equity"},
    {"name": "Caterpillar", "ticker": "CAT", "sector": "Industrials",
     "description": "Construction and mining equipment worldwide", "type": "equity"},

    # European Equities
    {"name": "Novo Nordisk", "ticker": "NOVO-B.CO", "sector": "Healthcare",
     "description": "Ozempic and insulin — the company behind the weight loss drug boom", "type": "equity"},
    {"name": "ASML", "ticker": "ASML.AS", "sector": "Technology",
     "description": "The only company that makes machines to manufacture advanced chips", "type": "equity"},
    {"name": "LVMH", "ticker": "MC.PA", "sector": "Consumer Discretionary",
     "description": "Louis Vuitton, Dior, and the world's largest luxury group", "type": "equity"},
    {"name": "Nestle", "ticker": "NESN.SW", "sector": "Consumer Staples",
     "description": "KitKat, Nespresso, and the world's largest food company", "type": "equity"},

    # Funds and Investment Trusts
    {"name": "Scottish Mortgage Trust", "ticker": "SMT.L", "sector": "Technology",
     "description": "Long-term bets on transformative global companies including SpaceX and Nvidia", "type": "fund"},
    {"name": "City of London Investment Trust", "ticker": "CTY.L", "sector": "Financials",
     "description": "UK income fund paying consistent dividends for over 50 years", "type": "fund"},
    {"name": "Polar Capital Technology Trust", "ticker": "PCT.L", "sector": "Technology",
     "description": "Concentrated portfolio of global technology leaders", "type": "fund"},

    # Real Assets
    {"name": "UK Property REIT ETF", "ticker": "IUKP.L", "sector": "Real Assets",
     "description": "A basket of UK property companies — real estate without buying directly", "type": "fund"},
    {"name": "iShares Physical Gold", "ticker": "SGLN.L", "sector": "Gold",
     "description": "Physical gold — holds value during crises and inflation", "type": "fund"},

    # Bonds
    {"name": "UK Gilts ETF", "ticker": "IGLT.L", "sector": "Bonds",
     "description": "UK government bonds — lower risk, tends to rise when stocks fall", "type": "fund"},
    {"name": "US Treasury ETF", "ticker": "IBTM.L", "sector": "Bonds",
     "description": "US government bonds — the world's safest asset", "type": "fund"},
    {"name": "Global Corporate Bond ETF", "ticker": "CORP.L", "sector": "Bonds",
     "description": "Loans to large companies worldwide paying higher interest than government bonds", "type": "fund"},

    # Cash
    {"name": "Cash", "ticker": None, "sector": "Cash",
     "description": "Equivalent to a savings account — earns a steady return with no market exposure",
     "type": "cash"},
]

SECTOR_TILTS = {
    "Late cycle": {
        "Healthcare": 2, "Consumer Staples": 2, "Utilities": 1, "Financials": -1,
        "Consumer Discretionary": -2, "Technology": -1, "Energy": 1, "Real Assets": 1,
        "Bonds": 2, "Gold": 1,
    },
    "Stagflation": {
        "Energy": 2, "Gold": 2, "Real Assets": 1, "Consumer Staples": 1,
        "Technology": -2, "Consumer Discretionary": -2, "Bonds": -1, "Healthcare": 1,
        "Financials": -1, "Utilities": 1,
    },
    "Recovery": {
        "Technology": 2, "Consumer Discretionary": 2, "Financials": 1, "Industrials": 1,
        "Healthcare": 0, "Consumer Staples": -1, "Utilities": -1, "Bonds": -1,
        "Gold": -1, "Real Assets": 1,
    },
    "Expansion": {
        "Technology": 1, "Financials": 1, "Consumer Discretionary": 1, "Industrials": 1,
        "Healthcare": 0, "Consumer Staples": 0, "Energy": 0, "Bonds": 0,
        "Gold": -1, "Real Assets": 0,
    },
    "Risk-off": {
        "Gold": 2, "Bonds": 2, "Consumer Staples": 2, "Healthcare": 1, "Utilities": 1,
        "Technology": -1, "Consumer Discretionary": -2, "Financials": -1, "Energy": -1,
        "Real Assets": 0,
    },
}
