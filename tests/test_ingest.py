import json

import pytest

from conftest import TEST_STATES, make_bronze
from covidpipe import ingest
from covidpipe.config import Paths


@pytest.fixture
def source_dir(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    b = make_bronze()
    for st, g in b.groupby("subregion1_code"):
        g = g.assign(extra_unused_column=1)  # the real files carry ~600 columns we drop
        g.to_csv(src / f"US_{st}.csv", index=False)
    return src


def test_ingest_is_idempotent(tmp_path, source_dir):
    paths = Paths(tmp_path / "proj")
    first = ingest.run(paths, source="local", local_dir=source_dir, states=TEST_STATES)
    m1 = json.loads(paths.manifest.read_text())
    assert {f["action"] for f in m1["files"]} == {"copied"}
    assert list(first.columns) == ingest.SOURCE_COLUMNS

    second = ingest.run(paths, source="local", local_dir=source_dir, states=TEST_STATES)
    m2 = json.loads(paths.manifest.read_text())
    assert {f["action"] for f in m2["files"]} == {"cached"}
    assert [f["sha256"] for f in m1["files"]] == [f["sha256"] for f in m2["files"]]
    assert first.equals(second)


def test_missing_required_column_fails(tmp_path, source_dir):
    f = source_dir / "US_NY.csv"
    import pandas as pd
    pd.read_csv(f).drop(columns=["current_hospitalized_patients"]).to_csv(f, index=False)
    with pytest.raises(ingest.SchemaError, match="current_hospitalized_patients"):
        ingest.run(Paths(tmp_path / "proj"), local_dir=source_dir, states=TEST_STATES)


def test_missing_optional_column_is_recorded(tmp_path, source_dir):
    f = source_dir / "US_TX.csv"
    import pandas as pd
    pd.read_csv(f).drop(columns=["life_expectancy"]).to_csv(f, index=False)
    paths = Paths(tmp_path / "proj")
    df = ingest.run(paths, local_dir=source_dir, states=TEST_STATES)
    assert df.loc[df["subregion1_code"] == "TX", "life_expectancy"].isna().all()
    assert json.loads(paths.manifest.read_text())["optional_columns_absent"] == {"TX": ["life_expectancy"]}


def test_missing_file_without_source_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        ingest.collect_files(Paths(tmp_path), source="local", local_dir=None, states=["CA"])
