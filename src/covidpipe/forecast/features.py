"""Forecast target and features.

Target: the 7-day mean of hospital occupancy per 100k residents, per state, modelled on the
log scale z = log(1 + y). For a forecast made on day t for day t + h the models predict the change
z(t+h) - z(t), using only values known on day t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import REGIONS

HORIZONS = (7, 14, 21)
FEATURES = ["h", "z0", "z_lag7", "z_lag14", "z_lag28", "dz7", "dz14", "log_cases", "dlog_cases7",
            "log_deaths", "icu_share", "positivity", "pct_vax", "stringency", "mobility_work",
            "region_code"]
CATEGORICAL = ["region_code"]


def _roll7(g, col):
    return g[col].transform(lambda s: s.rolling(7, min_periods=4).mean())


def build_panel(silver: pd.DataFrame) -> pd.DataFrame:
    """One row per (state, day) in the analysis window with the target and its features.

    Relies on the quality gate's guarantee that every state has a complete daily calendar,
    so a shift by k rows is a shift by k days."""
    d = silver[silver["in_analysis_period"]].sort_values(["location_key", "date"]).copy()
    g = d.groupby("location_key", sort=False)
    d["y"] = _roll7(g, "current_hospitalized_patients_per100k")
    d["z"] = np.log1p(d["y"])
    d["log_cases"] = np.log1p(d["new_confirmed_7d_per100k"])
    d["mobility_work"] = _roll7(g, "mobility_workplaces")
    g = d.groupby("location_key", sort=False)
    for k in (7, 14, 28):
        d[f"z_lag{k}"] = g["z"].shift(k)
    d["dz7"] = d["z"] - d["z_lag7"]
    d["dz14"] = d["z"] - d["z_lag14"]
    d["dlog_cases7"] = d["log_cases"] - g["log_cases"].shift(7)
    d["log_deaths"] = np.log1p(d["new_deceased_7d_per100k"])
    hosp = d["current_hospitalized_patients_per100k"]
    d["icu_share"] = (d["current_intensive_care_patients_per100k"] / hosp.where(hosp > 0))
    d["positivity"] = d["test_positivity_7d"]
    d["pct_vax"] = d["pct_fully_vaccinated"]
    d["stringency"] = d["stringency_index"]
    d["region_code"] = d["region"].astype(str).map({r: i for i, r in enumerate(REGIONS)}).astype(int)
    keep = ["location_key", "subregion1_code", "date", "y", "z"] + [f for f in FEATURES if f not in ("h", "z0")]
    return d[keep].rename(columns={"subregion1_code": "state"}).reset_index(drop=True)


def make_supervised(panel: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """Stack one copy of the panel per horizon and attach the value h days ahead.

    ``target_date`` is the day the outcome becomes known; training on a row is allowed only
    once its target_date is on or before the forecast origin."""
    fut = panel[["location_key", "date", "z", "y"]].rename(
        columns={"date": "target_date", "z": "z_target", "y": "y_true"})
    parts = []
    for h in horizons:
        t = panel.copy()
        t["h"] = h
        t["target_date"] = t["date"] + pd.Timedelta(days=h)
        parts.append(t.merge(fut, on=["location_key", "target_date"], how="left"))
    s = pd.concat(parts, ignore_index=True)
    s["z0"] = s["z"]
    s["target"] = s["z_target"] - s["z0"]
    return s[s["z0"].notna()].reset_index(drop=True)
