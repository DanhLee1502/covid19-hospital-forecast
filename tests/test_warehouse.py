import duckdb
import pytest

from covidpipe import warehouse


@pytest.fixture(scope="module")
def db(silver, tmp_path_factory):
    path = tmp_path_factory.mktemp("wh") / "covid.duckdb"
    counts = warehouse.build(silver, path)
    return path, counts


def test_row_counts(db, silver):
    _, counts = db
    assert counts == {"dim_state": 3, "dim_date": silver["date"].nunique(), "fact_state_daily": len(silver)}


def test_primary_key_rejects_duplicates(db):
    path, _ = db
    con = duckdb.connect(str(path))
    try:
        with pytest.raises(duckdb.ConstraintException):
            con.execute("INSERT INTO fact_state_daily SELECT * FROM fact_state_daily LIMIT 1")
    finally:
        con.close()


def test_check_constraint_rejects_negative_counts(db):
    path, _ = db
    con = duckdb.connect(str(path))
    try:
        with pytest.raises(duckdb.ConstraintException):
            con.execute("UPDATE fact_state_daily SET new_confirmed = -1 WHERE state_key = 1")
    finally:
        con.close()


def test_state_summary_matches_pandas(db, silver):
    path, _ = db
    con = duckdb.connect(str(path), read_only=True)
    try:
        v = con.execute("SELECT state_code, total_confirmed, total_deceased FROM v_state_summary").df()
    finally:
        con.close()
    p = silver[silver["in_analysis_period"]].groupby("subregion1_code")[["new_confirmed", "new_deceased"]].sum()
    v = v.set_index("state_code").sort_index()
    assert (v["total_confirmed"] == p["new_confirmed"]).all()
    assert (v["total_deceased"] == p["new_deceased"]).all()


def test_failed_build_keeps_previous_warehouse(db, silver, monkeypatch):
    path, _ = db
    before = path.stat().st_mtime_ns
    monkeypatch.setattr(warehouse, "_dim_date", lambda df: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        warehouse.build(silver, path)
    assert path.stat().st_mtime_ns == before
