"""Synthetic data shaped like the source files, so the tests run without downloading anything."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from covidpipe.clean import clean
from covidpipe.ingest import SOURCE_COLUMNS

TEST_STATES = ["CA", "NY", "TX"]
_POP = {"CA": 39_500_000, "NY": 20_200_000, "TX": 29_100_000}


def make_bronze(states=TEST_STATES, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", "2022-09-17", freq="D")
    t = np.arange(len(dates))
    frames = []
    for i, st in enumerate(states):
        pop = _POP.get(st, 5_000_000)
        wave = 1.2 + np.sin(2 * np.pi * t / 180 + i)
        cases = rng.poisson(pop * 1e-4 * wave).astype(float)
        hosp = pop * 2e-4 * wave * (1 + rng.normal(0, 0.03, len(t)))
        hosp[dates < "2020-07-15"] = np.nan
        vax_started = dates >= "2021-01-13"
        cum_vax = np.where(vax_started, np.minimum(np.cumsum(vax_started) * pop * 0.004, pop * 0.7), np.nan)
        d = pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"), "location_key": f"US_{st}",
            "subregion1_code": st, "subregion1_name": f"State {st}",
            "new_confirmed": cases, "new_deceased": np.round(cases * 0.01),
            # testing volume varies so test positivity is not constant (a constant feature would hide leaks)
            "new_tested": np.round(cases * (10 + 3 * np.sin(t / 20))),
            "new_hospitalized_patients": np.round(cases * 0.05),
            "current_hospitalized_patients": hosp, "current_intensive_care_patients": hosp * 0.25,
            "cumulative_persons_vaccinated": cum_vax * 1.1,
            "cumulative_persons_fully_vaccinated": cum_vax,
            "cumulative_vaccine_doses_administered": cum_vax * 2,
            "stringency_index": 50 + 20 * np.sin(t / 50), "school_closing": 2.0,
            "workplace_closing": 1.0, "cancel_public_events": 1.0, "restrictions_on_gatherings": 2.0,
            "stay_at_home_requirements": 0.0, "facial_coverings": 2.0, "vaccination_policy": 3.0,
            "population": pop, "area_sq_km": 400_000.0, "life_expectancy": 78.0,
            "latitude": 35.0, "longitude": -100.0,
            "average_temperature_celsius": 15 + 10 * np.sin(2 * np.pi * t / 365),
            "relative_humidity": 60.0,
        })
        for c in ["cumulative_confirmed", "cumulative_deceased", "cumulative_tested"]:
            d[c] = d[c.replace("cumulative", "new")].cumsum()
        for c in ["new_persons_vaccinated", "new_persons_fully_vaccinated", "new_vaccine_doses_administered"]:
            d[c] = d[c.replace("new", "cumulative")].diff()
        for c in [c for c in SOURCE_COLUMNS if c.startswith("mobility_")]:
            d[c] = -20 + 5 * np.sin(t / 30)
        frames.append(d[SOURCE_COLUMNS])
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    return out


@pytest.fixture(scope="session")
def bronze() -> pd.DataFrame:
    return make_bronze()


@pytest.fixture(scope="session")
def silver(bronze) -> pd.DataFrame:
    return clean(bronze)[0]
