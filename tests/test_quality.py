import pandas as pd
import pytest

from conftest import TEST_STATES
from covidpipe import quality as Q


def _failed(df, states=TEST_STATES):
    return {c.name for c in Q.run_checks(df, states) if c.severity == "error" and not c.passed}


def test_clean_synthetic_data_passes(silver):
    assert _failed(silver) == set()
    Q.assert_ok(Q.run_checks(silver, TEST_STATES))


def test_duplicate_rows_fail(silver):
    bad = silver.copy()
    bad = pd.concat([bad, bad.iloc[[500]]], ignore_index=True)
    assert "(state, date) is unique" in _failed(bad)


def test_negative_count_fails(silver):
    bad = silver.copy()
    bad.loc[10, "new_deceased"] = -1
    assert "no negative daily counts" in _failed(bad)


def test_missing_day_fails(silver):
    bad = silver.drop(index=silver.index[silver["in_analysis_period"]][50])
    failed = _failed(bad)
    assert "complete daily calendar in analysis window" in failed
    assert "analysis rows = states x days" in failed


def test_missing_state_fails(silver):
    bad = silver[silver["subregion1_code"] != "NY"]
    assert "all expected states present" in _failed(bad)


def test_assert_ok_raises_on_error(silver, tmp_path):
    bad = silver.copy()
    bad.loc[0, "pct_fully_vaccinated"] = 140
    checks = Q.run_checks(bad, TEST_STATES)
    Q.write_report(checks, tmp_path)
    assert (tmp_path / "data_quality.md").exists()
    with pytest.raises(Q.DataQualityError):
        Q.assert_ok(checks)
