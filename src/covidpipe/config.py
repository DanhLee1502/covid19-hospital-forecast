"""Project-wide constants and file locations."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_BASE_URL = "https://storage.googleapis.com/covid19-open-data/v3/location/"

# U.S. Census regions (50 states + DC).
REGIONS: dict[str, list[str]] = {
    "Northeast": ["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"],
    "Midwest": ["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE", "ND", "SD"],
    "South": ["DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV", "AL", "KY", "MS", "TN",
              "AR", "LA", "OK", "TX"],
    "West": ["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "AK", "CA", "HI", "OR", "WA"],
}
STATE_REGION = {s: r for r, states in REGIONS.items() for s in states}
STATES: list[str] = sorted(STATE_REGION)

# Analysis window chosen in the original study: before 03/2020 almost every day reports 0 cases,
# and from 09/2022 the source stops updating (last day 17/09/2022).
ANALYSIS_START = pd.Timestamp("2020-03-01")
ANALYSIS_END = pd.Timestamp("2022-08-31")
VAX_START = pd.Timestamp("2021-01-13")  # first day with vaccination figures

WAVE_BINS = [pd.Timestamp("2019-12-31"), pd.Timestamp("2021-06-30"),
             pd.Timestamp("2021-12-19"), pd.Timestamp("2022-12-31")]
WAVES = ["Pre-Delta", "Delta", "Omicron"]


@dataclass(frozen=True)
class Paths:
    """All file locations, rooted at one folder so tests can use a temporary directory."""

    root: Path = PROJECT_ROOT

    @property
    def raw_csv(self) -> Path:
        return self.root / "data" / "raw" / "csv"

    @property
    def manifest(self) -> Path:
        return self.root / "data" / "raw" / "manifest.json"

    @property
    def bronze(self) -> Path:
        return self.root / "data" / "bronze" / "states.parquet"

    @property
    def silver(self) -> Path:
        return self.root / "data" / "silver" / "covid_daily_clean.parquet"

    @property
    def warehouse(self) -> Path:
        return self.root / "data" / "warehouse" / "covid.duckdb"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def figures(self) -> Path:
        return self.root / "reports" / "figures"

    @property
    def legacy_reference(self) -> Path:
        return self.root / "legacy" / "reference"

    @property
    def sql(self) -> Path:
        return PROJECT_ROOT / "sql"
