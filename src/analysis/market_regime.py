import pandas as pd


def classify_market_regime(
    df: pd.DataFrame,
    lookback_bars: int = 24,
    bull_thr: float = 0.02,
    bear_thr: float = -0.02,
) -> pd.DataFrame:
    x = df.copy()

    if "Close" not in x.columns:
        raise ValueError("classify_market_regime expected 'Close' column")

    x["market_ret_lb"] = x["Close"].pct_change(lookback_bars)
    x["market_regime"] = "sideways"
    x.loc[x["market_ret_lb"] >= bull_thr, "market_regime"] = "bull"
    x.loc[x["market_ret_lb"] <= bear_thr, "market_regime"] = "bear"
    x.loc[x["market_ret_lb"].isna(), "market_regime"] = "unknown"

    return x
