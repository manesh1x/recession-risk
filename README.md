![recession-risk](docs/header.png)

[![tests](https://github.com/manesh1x/recession-risk/actions/workflows/test.yml/badge.svg)](https://github.com/manesh1x/recession-risk/actions/workflows/test.yml)

Estimates the chance of a US recession within a year from three things: inflation, unemployment and consumer spending.

![Forecast against actual recessions](docs/backtest.png)

## Results

Tested one quarter at a time from 1979 to 2009. Each forecast is trained only on quarters whose outcome was already known.

| | Model | Baseline |
|---|---|---|
| AUC (1.0 is perfect) | 0.72 | 0.50, a coin flip |
| Brier score (lower is better) | 0.171 | 0.207, always guessing the average |
| Alarms that were right, at a 50% cutoff | 80% | |
| Quarters before or during a recession that it caught, at a 50% cutoff | 26% | |

**It is better at confirming a recession than at warning of one.** Risk was only 26% just before 1990 and 32% just before 2008, then jumped once each slump began. It missed 2001 completely, at 12%. That recession came from a drop in business investment after the dot-com boom, and none of the three inputs measure investment.

## Run it

```bash
pip install -e ".[dev]"
python -m recession_risk backtest --plot docs/backtest.png
python -m recession_risk refresh     # download current data from FRED
python -m recession_risk now         # latest reading and what drives it
pytest
```

The results above use a fixed data file that ends in 2009, so anyone can reproduce them. `refresh` saves current data separately, and `now` uses it. A GitHub Action is set to refresh it every month.

## How it works

```mermaid
flowchart LR
    D[Inflation, unemployment,<br/>spending] --> F[Six signals]
    F --> T[Train on settled<br/>quarters only]
    T --> P[Forecast one quarter] --> N[Move forward<br/>and repeat] --> T
```

1. `data.py` loads quarterly data and marks recessions using the official NBER dates.
2. `features.py` builds six signals, such as how far unemployment has risen from its one-year low.
3. `model.py` is logistic regression written from scratch with Newton's method. A test checks that its weights match scikit-learn's.
4. `backtest.py` walks forward through time.

The easy mistake here is leaking the future. The label for a quarter depends on the next four quarters, so the newest four rows have to be left out of training. One test rewrites future data and checks that past forecasts do not change.

## Limits

- It uses today's revised figures. Forecasters at the time saw rougher first estimates.
- NBER announces recessions months late, so a live forecaster would know each label later than this test assumes.
- There are only a few recessions to learn from, so treat every number here as rough.

Data: BLS and BEA series from FRED, by way of the [statsmodels macrodata set](https://www.statsmodels.org/stable/datasets/generated/macrodata.html). For learning, not investment advice. Built with Claude as a coding assistant.
