import numpy as np
import pandas as pd
import pytest

from recession_risk import data
from recession_risk.backtest import auc, brier, walk_forward
from recession_risk.features import build_features, build_target
from recession_risk.model import LogisticRegression


@pytest.fixture(scope="module")
def macro():
    return data.load()


def test_recession_flags_follow_nber_dates():
    q = pd.period_range("2007Q1", "2010Q1", freq="Q")
    flags = data.recession_quarters(q)
    assert flags["2007Q4"] == 0  # December 2007 was the peak, so the slump starts in January
    assert flags["2008Q1"] == 1
    assert flags["2009Q2"] == 1
    assert flags["2009Q3"] == 0


def test_target_looks_ahead_and_leaves_the_unknown_blank():
    q = pd.period_range("2000Q1", periods=8, freq="Q")
    y = build_target(pd.Series([0, 0, 0, 0, 0, 1, 0, 0], index=q), horizon=2)
    assert y.iloc[:6].tolist() == [0, 0, 0, 1, 1, 0]
    assert y.iloc[6:].isna().all()


def test_features_never_use_the_future(macro):
    changed = macro.copy()
    changed.iloc[150:] *= 2
    before = build_features(macro)
    after = build_features(changed)
    cutoff = macro.index[149]
    pd.testing.assert_frame_equal(before.loc[:cutoff], after.loc[:cutoff])


def test_forecasts_never_use_the_future(macro):
    X = build_features(macro)
    y = build_target(data.recession_quarters(macro.index))
    t = 100
    flipped = y.copy()
    flipped.loc[X.index[t - 3] :] = 1 - flipped.loc[X.index[t - 3] :]
    a, b = walk_forward(X, y)["risk"], walk_forward(X, flipped)["risk"]
    assert a.loc[: X.index[t]].equals(b.loc[: X.index[t]])
    assert not a.equals(b)


def test_model_matches_scikit_learn():
    linear = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = (X @ [1.0, -2.0, 0.5, 0.0] + rng.logistic(size=300) > 0).astype(int)
    ours = LogisticRegression(penalty=1.0).fit(X, y)
    Z = (X - X.mean(0)) / X.std(0)
    theirs = linear.LogisticRegression(C=1.0, tol=1e-10, max_iter=5000).fit(Z, y)
    np.testing.assert_allclose(ours.weights_[1:], theirs.coef_[0], atol=1e-4)
    np.testing.assert_allclose(ours.weights_[0], theirs.intercept_[0], atol=1e-4)


def test_scores():
    assert auc([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]) == 1
    assert auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert brier([1, 0], [1, 0]) == 0


def test_fred_download_format_and_incomplete_quarters():
    monthly = "observation_date,UNRATE\n2024-01-01,3.7\n2024-02-01,3.9\n2024-03-01,3.8\n2024-04-01,3.9\n2024-05-01,.\n"
    jobs = data.parse_fred(monthly)
    assert len(jobs) == 4
    cpi = pd.Series([1.0, 2.0, 3.0, 4.0], index=jobs.index)
    spend = pd.Series([10.0, 11.0], index=pd.PeriodIndex(["2024-01", "2024-04"], freq="M"))
    frame = data.to_quarterly(cpi=cpi, unemployment=jobs, consumption=spend)
    assert [str(q) for q in frame.index] == ["2024Q1"]
    assert frame.iloc[0].tolist() == [3.0, 3.8, 10.0]
