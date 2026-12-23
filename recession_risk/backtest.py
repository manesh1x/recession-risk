"""Walk-forward testing: at every quarter, train only on what was already settled."""

import numpy as np
import pandas as pd

from .features import HORIZON
from .model import LogisticRegression


def walk_forward(X: pd.DataFrame, y: pd.Series, min_train: int = 60, horizon: int = HORIZON, penalty: float = 1.0):
    """Predict each quarter with a model fitted on earlier quarters.

    The label for quarter t needs quarters t+1..t+horizon, so at quarter t the newest
    usable training row is t-horizon. Skipping that gap would leak the future.
    Also returns the base rate known at the time, which is the forecast to beat.
    """
    y = y.reindex(X.index)
    rows = []
    for t in range(min_train + horizon, len(X)):
        known = slice(0, t - horizon + 1)
        labels = y.iloc[known]
        model = LogisticRegression(penalty).fit(X.iloc[known], labels)
        rows.append((X.index[t], model.predict_proba(X.iloc[[t]])[0], labels.mean(), y.iloc[t]))
    return pd.DataFrame(rows, columns=["quarter", "risk", "base_rate", "actual"]).set_index("quarter")


def auc(actual, score) -> float:
    """Chance that a random pre-recession quarter scores above a random calm one."""
    actual, score = np.asarray(actual), np.asarray(score)
    pos, neg = score[actual == 1], score[actual == 0]
    wins = (pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()
    return wins / (len(pos) * len(neg))


def brier(actual, probability) -> float:
    """Mean squared error of the probabilities. Lower is better."""
    return float(np.mean((np.asarray(probability) - np.asarray(actual)) ** 2))


def summary(results: pd.DataFrame, threshold: float = 0.5) -> dict:
    scored = results.dropna(subset=["actual"])
    alarm, actual = scored["risk"] >= threshold, scored["actual"] == 1
    return {
        "quarters": len(scored),
        "auc": auc(scored["actual"], scored["risk"]),
        "brier": brier(scored["actual"], scored["risk"]),
        "brier_base_rate": brier(scored["actual"], scored["base_rate"]),
        "precision": (alarm & actual).sum() / max(1, alarm.sum()),
        "recall": (alarm & actual).sum() / max(1, actual.sum()),
    }


def warnings_before(results: pd.DataFrame, recession: pd.Series, horizon: int = HORIZON) -> pd.DataFrame:
    """Highest risk reading in the quarters just before each recession started."""
    starts = recession.index[(recession == 1) & (recession.shift(1) == 0)]
    rows = []
    for start in starts:
        window = results.loc[(results.index < start) & (results.index >= start - horizon), "risk"]
        if len(window) == horizon:
            rows.append((str(start), window.max(), str(window.idxmax())))
    return pd.DataFrame(rows, columns=["recession_start", "peak_risk_before", "in_quarter"])
