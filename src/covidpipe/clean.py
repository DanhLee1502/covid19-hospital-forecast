"""Stage 2 (silver): cleaning rules ported from the original notebook ``02_lam_sach_du_lieu``.

Each rule is a small function so it can be unit tested. ``clean`` applies them in the same
order as the notebook and returns a log of what every rule changed.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import (ANALYSIS_END, ANALYSIS_START, REGIONS, STATE_REGION, VAX_START, WAVE_BINS,
                     WAVES)

log = logging.getLogger(__name__)

POLICY_COLS = ["school_closing", "workplace_closing", "cancel_public_events",
               "restrictions_on_gatherings", "stay_at_home_requirements", "facial_coverings",
               "vaccination_policy"]
ROLL_COLS = ["new_confirmed", "new_deceased", "new_tested", "new_hospitalized_patients",
             "new_persons_fully_vaccinated"]
KEY = ["location_key", "date"]


def new_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("new_")]


def set_types(df: pd.DataFrame) -> pd.DataFrame:
    """Dates as datetime, policy levels as nullable ordinal integers, rows sorted by state and day."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    for c in POLICY_COLS:
        df[c] = df[c].round().astype("Int64")
    return df.sort_values(KEY).reset_index(drop=True)


def null_negative_counts(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Daily ``new_*`` counts cannot be negative. Negatives are state revisions: set them to NaN
    and flag the row. Cumulative columns stay as reported."""
    df = df.copy()
    cols = new_cols(df)
    neg = df[cols] < 0
    df["flag_negative"] = neg.any(axis=1)
    df[cols] = df[cols].mask(neg)
    return df, int(neg.sum().sum())


def _spike(s: pd.Series, min_value: float) -> pd.Series:
    med = s.rolling(15, center=True, min_periods=5).median()
    return (s > 5 * med.clip(lower=1)) & (s > min_value)


def flag_spikes(df: pd.DataFrame) -> pd.DataFrame:
    """Flag backlog dumps: a day above 5x the centred 15-day median (and large enough).
    Values are kept so totals stay correct."""
    df = df.copy()
    g = df.groupby("location_key")
    df["flag_spike"] = (g["new_confirmed"].transform(_spike, min_value=1000)
                        | g["new_deceased"].transform(_spike, min_value=50))
    return df


def fill_vaccination(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Before vaccines existed, missing vaccination values are structural zeros. Cumulative counts
    are forward-filled within a state and made non-decreasing (some days drop back to 0)."""
    df = df.copy()
    vax_cols = [c for c in df.columns if "vaccin" in c and not c.startswith("flag_")]
    vax_cum = [c for c in vax_cols if c.startswith("cumulative_")]
    before = df["date"] < VAX_START
    df.loc[before, vax_cols] = df.loc[before, vax_cols].fillna(0)
    df[vax_cum] = df.groupby("location_key")[vax_cum].ffill()
    drops = int((df.groupby("location_key")[vax_cum].diff() < 0).sum().sum())
    df[vax_cum] = df.groupby("location_key")[vax_cum].cummax()
    return df, drops


def interpolate_short_gaps(df: pd.DataFrame, limit: int = 3) -> tuple[pd.DataFrame, int]:
    """Fill gaps of at most ``limit`` days inside a series (hospital, ICU, mobility)."""
    df = df.copy()
    cols = (["new_hospitalized_patients", "current_hospitalized_patients",
             "current_intensive_care_patients"] + [c for c in df.columns if c.startswith("mobility_")])
    before = int(df[cols].isna().sum().sum())
    df[cols] = df.groupby("location_key")[cols].transform(
        lambda s: s.interpolate(limit=limit, limit_area="inside"))
    return df, before - int(df[cols].isna().sum().sum())


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Region, wave, calendar keys, 7-day means, per-100k rates, % vaccinated, test positivity."""
    df = df.copy()
    df["in_analysis_period"] = df["date"].between(ANALYSIS_START, ANALYSIS_END)
    df["region"] = pd.Categorical(df["subregion1_code"].map(STATE_REGION), categories=list(REGIONS))
    if df["region"].isna().any():
        bad = sorted(df.loc[df["region"].isna(), "subregion1_code"].unique())
        raise ValueError(f"states without a Census region: {bad}")
    df["wave"] = pd.cut(df["date"], bins=WAVE_BINS, labels=WAVES, ordered=True)
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    df["week"] = df["date"].dt.to_period("W-SUN").dt.start_time
    df["density_per_km2"] = df["population"] / df["area_sq_km"]

    g = df.groupby("location_key")
    for c in ROLL_COLS:  # 7-day mean removes the weekly reporting pattern
        df[f"{c}_7d"] = g[c].transform(lambda s: s.rolling(7, min_periods=4).mean())

    def per100k(s: pd.Series) -> pd.Series:
        return s / df["population"] * 1e5

    for c in ["new_confirmed_7d", "new_deceased_7d", "new_hospitalized_patients_7d",
              "current_hospitalized_patients", "current_intensive_care_patients",
              "cumulative_confirmed", "cumulative_deceased"]:
        df[f"{c}_per100k"] = per100k(df[c])

    for c, name in [("cumulative_persons_vaccinated", "pct_vaccinated"),
                    ("cumulative_persons_fully_vaccinated", "pct_fully_vaccinated")]:
        pct = df[c] / df["population"] * 100  # some states count out-of-state residents
        df[f"flag_{name}_over100"] = pct > 100
        df[name] = pct.clip(upper=100)

    pos = (df["new_confirmed_7d"] / df["new_tested_7d"] * 100).where(df["new_tested_7d"] > 0)
    df["test_positivity_7d"] = pos.where(pos <= 100)
    return df


def clean(bronze: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = set_types(bronze)
    dup = int(df.duplicated(KEY).sum())
    df = df.drop_duplicates(KEY, keep="last")
    df, n_neg = null_negative_counts(df)
    df = flag_spikes(df)
    df, n_vax_drops = fill_vaccination(df)
    df, n_interp = interpolate_short_gaps(df)
    df = add_derived(df)
    stats = {
        "rows": len(df), "columns": len(df.columns),
        "duplicate_rows_dropped": dup,
        "negative_values_set_to_null": n_neg,
        "rows_flagged_negative": int(df["flag_negative"].sum()),
        "rows_flagged_spike": int(df["flag_spike"].sum()),
        "cumulative_vaccination_drops_fixed": n_vax_drops,
        "short_gaps_interpolated": n_interp,
        "analysis_rows": int(df["in_analysis_period"].sum()),
    }
    log.info("clean: %s", stats)
    return df, stats
