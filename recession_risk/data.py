"""Load the macro data, refresh it from FRED, and label recessions."""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import pandas as pd

FOLDER = Path(__file__).resolve().parent.parent / "data"
DATA = FOLDER / "macro.csv"  # fixed, so the published results can be reproduced
LATEST = FOLDER / "latest.csv"  # written by refresh
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
SERIES = {"cpi": "CPIAUCSL", "unemployment": "UNRATE", "consumption": "PCECC96"}

# NBER business cycle dates: (peak month, trough month).
NBER = [
    ("1960-04", "1961-02"),
    ("1969-12", "1970-11"),
    ("1973-11", "1975-03"),
    ("1980-01", "1980-07"),
    ("1981-07", "1982-11"),
    ("1990-07", "1991-03"),
    ("2001-03", "2001-11"),
    ("2007-12", "2009-06"),
    ("2020-02", "2020-04"),
]


def load(path: Path = DATA) -> pd.DataFrame:
    """Quarterly CPI, unemployment and real consumption, indexed by quarter."""
    frame = pd.read_csv(path)
    frame.index = pd.PeriodIndex(frame.pop("quarter"), freq="Q", name="quarter")
    return frame


def recession_quarters(index: pd.PeriodIndex) -> pd.Series:
    """1 for quarters with a month in recession (the month after the peak through the trough)."""
    flags = pd.Series(0, index=index, name="recession")
    for peak, trough in NBER:
        first = (pd.Period(peak, "M") + 1).asfreq("Q")
        last = pd.Period(trough, "M").asfreq("Q")
        flags[(index >= first) & (index <= last)] = 1
    return flags


def parse_fred(text: str) -> pd.Series:
    """Parse one FRED CSV download. The first column is the date, the second the value."""
    frame = pd.read_csv(io.StringIO(text), na_values=".")
    dates = pd.PeriodIndex(pd.to_datetime(frame.iloc[:, 0]), freq="M")
    return pd.Series(frame.iloc[:, 1].to_numpy(dtype=float), index=dates).dropna()


def to_quarterly(cpi: pd.Series, unemployment: pd.Series, consumption: pd.Series) -> pd.DataFrame:
    """Combine series into complete quarters: last CPI, mean unemployment, quarterly spending."""

    def quarters(s: pd.Series):
        return s.groupby(s.index.asfreq("Q"))

    full = quarters(unemployment).size() == 3
    frame = pd.DataFrame(
        {
            "cpi": quarters(cpi).last(),
            "unemployment": quarters(unemployment).mean()[full].round(2),
            "consumption": quarters(consumption).last(),
        }
    ).dropna()
    frame.index.name = "quarter"
    return frame[frame.index >= pd.Period("1959Q1")]


def refresh(path: Path = LATEST) -> pd.DataFrame:
    """Download the latest data from FRED and save it next to the fixed copy."""
    raw = {}
    for name, series in SERIES.items():
        with urllib.request.urlopen(FRED.format(series), timeout=30) as response:
            raw[name] = parse_fred(response.read().decode())
    frame = to_quarterly(**raw)
    frame.to_csv(path)
    return frame
