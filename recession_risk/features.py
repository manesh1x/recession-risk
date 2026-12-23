"""Turn raw series into signals, and define what the model predicts."""

import numpy as np
import pandas as pd

HORIZON = 4  # quarters ahead


def build_features(macro: pd.DataFrame) -> pd.DataFrame:
    """Each row uses only that quarter and earlier ones."""
    inflation = 100 * np.log(macro["cpi"]).diff(4)
    spending = 100 * np.log(macro["consumption"])
    jobless = macro["unemployment"]
    return pd.DataFrame(
        {
            "inflation": inflation,
            "inflation_change": inflation.diff(4),
            "unemployment_gap": jobless - jobless.rolling(20).mean(),
            "unemployment_rise": jobless - jobless.rolling(4).min(),
            "spending_growth": spending.diff(4),
            "spending_slowdown": spending.diff(2) * 2 - spending.diff(4),
        }
    ).dropna()


def build_target(recession: pd.Series, horizon: int = HORIZON) -> pd.Series:
    """1 if any of the next `horizon` quarters is in recession. NaN where the future is unknown."""
    ahead = pd.concat([recession.shift(-k) for k in range(1, horizon + 1)], axis=1)
    return ahead.max(axis=1).where(ahead.notna().all(axis=1)).rename("target")
