"""Data quality gate between cleaning and loading.

Checks marked ``error`` stop the pipeline; ``warn`` checks are reported only.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .config import ANALYSIS_END, ANALYSIS_START, STATES

log = logging.getLogger(__name__)


class DataQualityError(RuntimeError):
    pass


@dataclass
class Check:
    name: str
    severity: str  # "error" or "warn"
    passed: bool
    detail: str


def run_checks(df: pd.DataFrame, expected_states: list[str] = STATES) -> list[Check]:
    checks: list[Check] = []

    def add(name, severity, passed, detail=""):
        checks.append(Check(name, severity, bool(passed), detail))

    states = set(df["subregion1_code"].unique())
    add("all expected states present", "error", states == set(expected_states),
        f"{len(states)} states; missing {sorted(set(expected_states) - states)}")

    dup = int(df.duplicated(["location_key", "date"]).sum())
    add("(state, date) is unique", "error", dup == 0, f"{dup} duplicates")

    new_cols = [c for c in df.columns if c.startswith("new_") and not c.endswith(("_7d", "_per100k"))]
    neg = int((df[new_cols] < 0).sum().sum())
    add("no negative daily counts", "error", neg == 0, f"{neg} negative values")

    pct = df[["pct_vaccinated", "pct_fully_vaccinated"]].stack()
    add("% vaccinated within [0, 100]", "error", pct.between(0, 100).all(),
        f"min {pct.min():.2f}, max {pct.max():.2f}")

    cum = ["cumulative_persons_vaccinated", "cumulative_persons_fully_vaccinated"]
    drops = int((df.sort_values("date").groupby("location_key")[cum].diff() < 0).sum().sum())
    add("cumulative vaccination never decreases", "error", drops == 0, f"{drops} decreases")

    p = df[df["in_analysis_period"]]
    n_days = (ANALYSIS_END - ANALYSIS_START).days + 1
    days = p.groupby("location_key")["date"].nunique()
    add("complete daily calendar in analysis window", "error", (days == n_days).all(),
        f"expected {n_days} days per state; min {days.min()}, max {days.max()}")
    add("analysis rows = states x days", "error", len(p) == len(expected_states) * n_days,
        f"{len(p):,} rows")

    pos = df["test_positivity_7d"].dropna()
    add("test positivity within [0, 100]", "error", pos.between(0, 100).all(),
        f"max {pos.max():.1f}" if len(pos) else "no values")

    target = p["current_hospitalized_patients"]
    from_date = p["date"] >= "2020-08-01"
    miss = target[from_date].isna().mean()
    add("hospital occupancy missing < 2% from 08/2020", "warn", miss < 0.02, f"{miss:.2%} missing")

    spike = p["flag_spike"].mean()
    # Weekly reporting from 2022 makes backlog days common, so the bar is loose.
    add("backlog spikes < 5% of rows", "warn", spike < 0.05, f"{spike:.2%} flagged")

    over = (df["flag_pct_vaccinated_over100"] | df["flag_pct_fully_vaccinated_over100"]).sum()
    add("% vaccinated capped at 100 in few rows", "warn", over < 0.01 * len(df), f"{int(over)} rows capped")
    return checks


def write_report(checks: list[Check], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "data_quality.json").write_text(
        json.dumps([asdict(c) for c in checks], indent=2), encoding="utf-8")
    lines = ["# Data quality report", "", "| Check | Severity | Result | Detail |", "|---|---|---|---|"]
    for c in checks:
        lines.append(f"| {c.name} | {c.severity} | {'pass' if c.passed else 'FAIL'} | {c.detail} |")
    (folder / "data_quality.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def assert_ok(checks: list[Check]) -> None:
    failed = [c for c in checks if c.severity == "error" and not c.passed]
    for c in checks:
        if not c.passed:
            log.warning("quality %s: %s (%s)", c.severity, c.name, c.detail)
    if failed:
        raise DataQualityError("; ".join(f"{c.name}: {c.detail}" for c in failed))
