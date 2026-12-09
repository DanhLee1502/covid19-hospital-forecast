# COVID-19 hospital occupancy: data pipeline and forecast backtest

This started as my own exploratory analysis of U.S. COVID-19 data: 4 Jupyter notebooks and a report, kept in
`legacy/`. This repository rebuilds that analysis in two parts. The first is a data pipeline (ingest,
cleaning, a data-quality gate and a DuckDB star schema) with a check that its SQL output matches what the
notebooks produced. The second is a rolling-origin backtest of 7, 14 and 21-day forecasts of hospital
occupancy in all 50 states plus DC. It measures the error of each forecast and how often its 80% and 95%
intervals contain the outcome.

```
 51 state CSVs (Google COVID-19 Open Data, ~600 columns each)
        |  ingest: cache or download, SHA-256 manifest, schema check, keep 40 columns
        v
 bronze  data/bronze/states.parquet                         50,541 rows
        |  clean: negatives -> null, backlog spikes flagged, vaccination filled,
        |         gaps <= 3 days interpolated, 7-day means, per-100k rates
        v
 silver  data/silver/covid_daily_clean.parquet              66 columns
        |  quality gate: 8 blocking checks, 3 warnings  -> reports/data_quality.md
        v
 gold    data/warehouse/covid.duckdb
           dim_state, dim_date, fact_state_daily (PK, FK and CHECK constraints)
           v_state_summary, v_national_daily, v_hospital_load_weekly
           fact_backtest_forecast
        |  reconciliation: views vs. notebook outputs     -> reports/reconciliation.md
        v
 backtest  21 origins x 51 states x 3 horizons x 4 models -> reports/backtest_summary.md
```

## Run it

```bash
pip install -e ".[dev]"
python -m covidpipe run --source remote     # downloads 51 files (114 MB) on the first run
pytest -q                                   # 30 tests on synthetic data, no download needed
```

Each stage also runs on its own: `python -m covidpipe ingest | clean | check | load | backtest`.
`--quick` uses fewer origins and trees. Each run writes `reports/pipeline_run.json` with each stage's status and
duration. A full run takes about 4 minutes on a laptop, almost all of it in the backtest.

## Data engineering

| Stage | What it does | Result on the real data |
|---|---|---|
| Ingest | Reuses cached files unless `--force`. Downloads to a `.part` file, then renames it. Records a SHA-256 for each file. Fails if a required column is missing. Optional columns that are absent are filled with nulls and listed in the manifest. | 51 files. DC has no mobility or life-expectancy data, and the manifest records this. |
| Clean | Ports the notebook's rules as small, tested functions | 845 negative values set to null; 1,534 backlog-spike rows flagged (values kept); 412 drops in cumulative vaccination fixed; 354 short gaps filled |
| Quality gate | Blocking checks: every state present, (state, date) unique, no negative counts, % vaccinated in [0, 100], cumulative vaccination never decreasing, a complete 914-day calendar per state. | All pass. Hospital data is 0% missing from 08/2020. 3.2% of rows are spike-flagged because many states moved to weekly reporting in 2022. |
| Warehouse | A star schema in DuckDB. It is built in a temporary file and swapped in only on success. | 51 states, 991 days, 50,541 fact rows |
| Reconciliation | Compares 20 columns of `v_state_summary` and `v_national_daily` with the CSVs the notebooks wrote | All match: largest relative difference 4.6e-13, no null mismatches |

The cleaning port was also compared with the notebook's cleaned table: all 66 columns are identical on all
50,541 rows.

## Power BI dashboard

The report tracks U.S. COVID-19 hospital occupancy and reported case fatality rates across 50 states and D.C.
Three KPI cards summarize confirmed cases, reported deaths, and reported case fatality rate. A ranked bar chart
shows the 10 reporting areas with the highest ratios of reported deaths to confirmed cases.

![Power BI dashboard with three KPI cards, a hospital occupancy trend, a case fatality ranking, and a reporting coverage chart](powerbi/dashboard.png)

The daily occupancy rate divides the number of hospitalized patients by the population of areas reporting
occupancy that day, then scales the result to 100,000 residents. The occupancy chart starts on April 21, 2020,
when 40 states and D.C. reported data. The coverage chart shows how many areas supplied occupancy data each day.

[Download the Power BI report](powerbi/covid19_hospital_dashboard.pbix).

## Forecasting

### Target

For each state, the target is the 7-day mean of patients in hospital with COVID-19 per 100k residents. The
models work on the log scale and predict the change from the forecast day.

### Backtest

There are 21 forecast origins, one every 28 days from 27/01/2021 to 10/08/2022. At each origin every model is
refit using only rows whose outcome was known by that day, and it forecasts 7, 14 and 21 days ahead for all
51 states. That gives 3,213 forecasts per model.

The backtest asserts that no training row has an outcome dated after the origin. Two tests look for leaks that
this assertion cannot see. Both take the cleaned data and replace every numeric value after an origin with
7x + 3. One test checks that the features for days up to the origin come out identical, and the other checks
that the forecasts made at the origin do not move. To check the tests themselves, I planted leaks in the code
one at a time: five features that read a value 7 days ahead, and a training filter that admits outcomes up to
7 days past the origin (once with the assertion, once without). Each of the seven runs made a test fail. The
tests start from cleaned data, so they do not cover the look-ahead in cleaning listed under Limitations.

### Models

| Model | What it is |
|---|---|
| Naive | No change. Its intervals come from the spread of h-day changes across all states over the last 180 days. |
| ETS | Damped-trend exponential smoothing, fitted per state on the last 120 days |
| LightGBM | One global quantile model for each of 5 quantiles. Features: occupancy lags and trend, cases, deaths, ICU share, test positivity, % vaccinated, policy stringency, workplace mobility, region. |
| LightGBM + conformal | The same model trained without the last 28 days. Those 28 days then calibrate its intervals by conformalized quantile regression (Romano et al., 2019), separately for each horizon. |

### Results

All horizons pooled. Per-horizon and per-wave tables are in `reports/backtest_summary.md`. A lower interval
score is better.

| Model | MAE (per 100k) | WAPE | 80% interval coverage | 95% interval coverage | 95% interval score | MAE vs. naive |
|---|---|---|---|---|---|---|
| Naive | 4.12 | 29.9% | 72.5% | 88.4% | 33.9 | |
| ETS | 2.57 | 18.7% | 73.0% | 88.8% | 20.2 | -38% |
| LightGBM | 2.38 | 17.3% | 62.8% | 81.8% | 23.0 | -42% |
| LightGBM + conformal | 2.70 | 19.6% | 72.2% | 90.1% | 19.7 | -34% |

![Forecast error by horizon](reports/figures/wape_by_horizon.png)
![Interval coverage](reports/figures/interval_coverage.png)
![Florida forecasts](reports/figures/fan_chart_FL.png)

ETS and LightGBM both cut the naive error by about 40%. LightGBM has the lowest error overall and at 21 days
(WAPE 27% against 32% for ETS), while ETS is best at 7 days (WAPE 6.6% against 7.7%).

LightGBM's raw quantile intervals are too narrow: its "95%" interval contains the outcome only 82% of the
time. Conformal calibration raises that to 90% and gives the lowest 95% interval score of the four models.
The cost is a slightly worse median, because the calibrated model trains on 28 fewer days.

Pooled over horizons, no model reaches the nominal 95%. The misses cluster at the start of the Delta and
Omicron surges, when the last 28 days say little about the next 21. For the conformal model, 95% coverage
falls to 69% at the 14/07/2021 origin and 41% at 29/12/2021, against 81–100% at the other 19 origins.
Conformal calibration assumes the calibration and test periods behave alike, and a surge breaks that
assumption.

## Limitations

- The data is the final, revised version of each series, not what was known on each day. Real-time
  forecasts would have seen noisier, later-revised values, so these errors are optimistic.
- Two cleaning steps look slightly ahead: interpolation can use a value up to 3 days after the origin, and
  the spike flag uses a centred window. The forecast features do not use the spike flag.
- The target is a 7-day mean, which is smoother and easier to forecast than daily counts.
- Intervals are calibrated per horizon, not per state. Coverage for an individual state can be well off the
  pooled figure.

## Repository layout

```
src/covidpipe/          ingest.py, clean.py, quality.py, warehouse.py, pipeline.py, __main__.py
src/covidpipe/forecast/ features.py, models.py, backtest.py, metrics.py, plots.py
sql/                    schema.sql (star schema), views.sql (analysis views)
tests/                  30 pytest tests on synthetic data
reports/                quality, reconciliation and backtest reports; figures
legacy/                 the original notebooks, figures and their summary CSVs (used for reconciliation)
```

## Data and credits

Data: [Google COVID-19 Open Data](https://github.com/GoogleCloudPlatform/covid-19-open-data), licensed CC BY 4.0,
which aggregates sources including the U.S. CDC, the Oxford COVID-19 Government Response Tracker and Google
Community Mobility Reports. The source stopped updating in 09/2022; the analysis window is 03/2020 to 08/2022.

