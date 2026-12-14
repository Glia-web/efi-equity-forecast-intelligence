"""Curated, liquid US and European equity universe and benchmark mapping."""

UNIVERSE = {
    "United States": [
        "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "BRK-B", "JPM", "LLY", "AVGO",
        "COST", "XOM", "V", "WMT", "ORCL", "MA", "NFLX", "AMD", "CRM", "BAC", "ABBV",
        "KO", "PEP", "GE", "CAT", "GS", "MS", "UNH", "HD", "LOW", "CVX", "MRK",
        "JNJ", "PG", "ADBE", "CSCO", "QCOM", "TXN", "AMAT", "INTU", "IBM", "NOW",
        "UBER", "DIS", "TMO", "ISRG", "BKNG", "LIN", "PM", "RTX", "HON", "PLTR",
        "PANW", "MU", "INTC", "DE", "SPGI", "AXP", "BLK", "SCHW", "UPS"
    ],
    "Europe": [
        "ASML.AS", "SAP.DE", "SIE.DE", "MC.PA", "OR.PA", "AIR.PA", "AZN.L", "SHEL.L",
        "HSBA.L", "NESN.SW", "NOVO-B.CO", "SAN.MC", "RACE.MI", "SU.PA", "DTE.DE", "ALV.DE",
        "BAS.DE", "BMW.DE", "MBG.DE", "IFX.DE", "ADS.DE", "BAYN.DE", "BNP.PA", "CS.PA",
        "TTE.PA", "RMS.PA", "KER.PA", "DG.PA", "SAF.PA", "ENEL.MI", "ISP.MI", "UCG.MI",
        "IBE.MC", "ITX.MC", "BBVA.MC", "REP.MC", "BARC.L", "RIO.L", "BP.L", "ULVR.L",
        "GSK.L", "REL.L", "DGE.L", "PRU.L", "AAL.L", "ROG.SW", "UBSG.SW", "ABBN.SW",
        "NOVN.SW", "CFR.SW", "ADYEN.AS", "PHIA.AS", "INGA.AS", "HEIA.AS", "ABI.BR", "KNEBV.HE",
        "NOKIA.HE", "VOLV-B.ST", "ERIC-B.ST", "EQNR.OL", "DNB.OL", "MAERSK-B.CO"
    ]
}

BENCHMARKS = {
    "United States": "^GSPC",       # S&P 500
    "Europe": "^STOXX50E"          # EURO STOXX 50 (large-cap proxy)
}

TICKER_REGION = {ticker: region for region, tickers in UNIVERSE.items() for ticker in tickers}
