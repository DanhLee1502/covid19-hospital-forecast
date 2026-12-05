import numpy as np
import pandas as pd

from covidpipe import clean as C


def _one_state(values: dict, n: int = 30, start: str = "2021-03-01") -> pd.DataFrame:
    d = pd.DataFrame({"location_key": "US_CA", "date": pd.date_range(start, periods=n)})
    for k, v in values.items():
        d[k] = v
    return d


def test_negative_counts_become_null_and_flagged():
    d = _one_state({"new_confirmed": [5.0, -3.0, 7.0], "new_deceased": [1.0, 1.0, -1.0],
                    "cumulative_confirmed": [10.0, 7.0, 14.0]}, n=3)
    out, n = C.null_negative_counts(d)
    assert n == 2
    assert out["new_confirmed"].isna().tolist() == [False, True, False]
    assert out["flag_negative"].tolist() == [False, True, True]
    assert out["cumulative_confirmed"].tolist() == [10.0, 7.0, 14.0]  # cumulative left as reported


def test_backlog_spike_flagged_but_kept():
    cases = np.full(30, 1000.0)
    cases[15] = 20000.0
    d = _one_state({"new_confirmed": cases, "new_deceased": np.full(30, 10.0)})
    out = C.flag_spikes(d)
    assert out["flag_spike"].sum() == 1 and out.loc[15, "flag_spike"]
    assert out.loc[15, "new_confirmed"] == 20000.0


def test_small_spike_below_threshold_not_flagged():
    cases = np.full(30, 10.0)
    cases[15] = 500.0  # 50x the median but below the 1000-case floor
    d = _one_state({"new_confirmed": cases, "new_deceased": np.zeros(30)})
    assert not C.flag_spikes(d)["flag_spike"].any()


def test_vaccination_zero_before_start_then_ffill_and_non_decreasing():
    d = _one_state({"cumulative_persons_vaccinated": [np.nan, np.nan, 100.0, np.nan, 50.0, 120.0],
                    "new_persons_vaccinated": [np.nan] * 6}, n=6, start="2021-01-11")
    out, drops = C.fill_vaccination(d)
    assert out["cumulative_persons_vaccinated"].tolist() == [0.0, 0.0, 100.0, 100.0, 100.0, 120.0]
    assert drops == 1
    assert out.loc[:1, "new_persons_vaccinated"].eq(0).all()      # before 13/01/2021
    assert out.loc[2:, "new_persons_vaccinated"].isna().all()     # after: unknown stays unknown


def test_interpolation_fills_gaps_up_to_three_days_only():
    short = [1.0, np.nan, np.nan, np.nan, 5.0]
    long = [1.0, np.nan, np.nan, np.nan, np.nan, 6.0]
    s = short + long + [np.nan]  # trailing gap is outside the series: never filled
    d = _one_state({"current_hospitalized_patients": s, "new_hospitalized_patients": 1.0,
                    "current_intensive_care_patients": 1.0}, n=len(s))
    out, n = C.interpolate_short_gaps(d)
    v = out["current_hospitalized_patients"]
    assert v[:5].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    # pandas fills the first `limit` days of a longer gap; the rest stays missing
    assert v[5:11].isna().sum() >= 1
    assert np.isnan(v.iloc[-1])
    assert n == 3 + (4 - v[5:11].isna().sum())


def test_clean_end_to_end(bronze):
    dirty = pd.concat([bronze, bronze.iloc[[100]]], ignore_index=True)  # one duplicate row
    dirty.loc[200, "new_confirmed"] = -50
    out, stats = C.clean(dirty)
    assert stats["duplicate_rows_dropped"] == 1
    assert stats["negative_values_set_to_null"] >= 1
    assert not out.duplicated(["location_key", "date"]).any()
    assert out["pct_fully_vaccinated"].between(0, 100).all()
    assert out["test_positivity_7d"].dropna().le(100).all()
    assert set(out["region"].astype(str)) == {"West", "Northeast", "South"}
    assert set(out["wave"].dropna().astype(str)) == {"Pre-Delta", "Delta", "Omicron"}
