-- Analysis views. v_state_summary and v_national_daily rebuild, in SQL, the two summary
-- tables the original notebook produced in pandas; the pipeline checks they agree.

-- One row per state over the analysis window (03/2020 - 08/2022).
CREATE OR REPLACE VIEW v_state_summary AS
WITH p AS (
    SELECT f.*, d.wave, d.year
    FROM fact_state_daily f
    JOIN dim_date d USING (date_key)
    WHERE d.in_analysis_period
),
agg AS (
    SELECT
        state_key,
        SUM(new_confirmed)                              AS total_confirmed,
        SUM(new_deceased)                               AS total_deceased,
        MAX(current_hospitalized_patients_per100k)      AS peak_hospitalized_per100k,
        AVG(mobility_workplaces)                        AS mean_mobility_workplaces,
        AVG(stringency_index) FILTER (WHERE year = 2020) AS mean_stringency_2020,
        SUM(new_deceased) FILTER (WHERE wave = 'Pre-Delta') AS deceased_pre_delta,
        SUM(new_deceased) FILTER (WHERE wave = 'Delta')     AS deceased_delta,
        SUM(new_deceased) FILTER (WHERE wave = 'Omicron')   AS deceased_omicron,
        arg_max(pct_fully_vaccinated, date_key)         AS pct_fully_vaccinated
    FROM p
    GROUP BY state_key
)
SELECT
    s.location_key, s.state_code, s.state_name, s.region, s.population, s.density_per_km2,
    s.life_expectancy, s.latitude, s.longitude,
    a.total_confirmed, a.total_deceased, a.peak_hospitalized_per100k, a.mean_mobility_workplaces,
    a.total_confirmed / s.population * 1e5                 AS confirmed_per100k,
    a.total_deceased  / s.population * 1e5                 AS deceased_per100k,
    a.total_deceased  / NULLIF(a.total_confirmed, 0) * 100 AS case_fatality_pct,
    a.pct_fully_vaccinated,
    a.mean_stringency_2020,
    a.deceased_pre_delta / s.population * 1e5              AS deceased_per100k_pre_delta,
    a.deceased_delta     / s.population * 1e5              AS deceased_per100k_delta,
    a.deceased_omicron   / s.population * 1e5              AS deceased_per100k_omicron
FROM agg a
JOIN dim_state s USING (state_key);

-- National daily totals with 7-day means (at least 4 of the 7 days reported).
CREATE OR REPLACE VIEW v_national_daily AS
WITH n AS (
    SELECT
        f.date_key,
        SUM(new_confirmed)                         AS new_confirmed,
        SUM(new_deceased)                          AS new_deceased,
        SUM(new_hospitalized_patients)             AS new_hospitalized_patients,
        SUM(current_hospitalized_patients)         AS current_hospitalized_patients,
        SUM(current_intensive_care_patients)       AS current_intensive_care_patients,
        SUM(new_persons_fully_vaccinated)          AS new_persons_fully_vaccinated,
        SUM(cumulative_persons_fully_vaccinated)   AS cumulative_persons_fully_vaccinated,
        SUM(s.population)                          AS population
    FROM fact_state_daily f
    JOIN dim_state s USING (state_key)
    GROUP BY f.date_key
),
w AS (
    SELECT *,
        AVG(new_confirmed)  OVER r AS c_avg, COUNT(new_confirmed)  OVER r AS c_n,
        AVG(new_deceased)   OVER r AS d_avg, COUNT(new_deceased)   OVER r AS d_n,
        AVG(new_hospitalized_patients) OVER r AS h_avg, COUNT(new_hospitalized_patients) OVER r AS h_n
    FROM n
    WINDOW r AS (ORDER BY date_key ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)
)
SELECT
    w.date_key AS date,
    new_confirmed, new_deceased, new_hospitalized_patients, current_hospitalized_patients,
    current_intensive_care_patients, new_persons_fully_vaccinated,
    cumulative_persons_fully_vaccinated, population,
    CASE WHEN c_n >= 4 THEN c_avg END AS new_confirmed_7d,
    CASE WHEN d_n >= 4 THEN d_avg END AS new_deceased_7d,
    CASE WHEN h_n >= 4 THEN h_avg END AS new_hospitalized_patients_7d,
    CASE WHEN c_n >= 4 THEN c_avg END / population * 1e5 AS new_confirmed_7d_per100k,
    CASE WHEN d_n >= 4 THEN d_avg END / population * 1e5 AS new_deceased_7d_per100k,
    CASE WHEN h_n >= 4 THEN h_avg END / population * 1e5 AS new_hospitalized_patients_7d_per100k,
    cumulative_persons_fully_vaccinated / population * 100 AS pct_fully_vaccinated,
    d.in_analysis_period
FROM w
JOIN dim_date d ON d.date_key = w.date_key;

-- Weekly hospital load per state, the input of the operations dashboard.
CREATE OR REPLACE VIEW v_hospital_load_weekly AS
SELECT
    s.state_code, s.region, d.week_start,
    AVG(f.current_hospitalized_patients_per100k)   AS hospitalized_per100k,
    AVG(f.current_intensive_care_patients_per100k) AS icu_per100k,
    AVG(f.new_confirmed_7d_per100k)                AS cases_7d_per100k,
    MAX(f.flag_spike::INTEGER)::BOOLEAN            AS any_spike_flag
FROM fact_state_daily f
JOIN dim_state s USING (state_key)
JOIN dim_date d USING (date_key)
WHERE d.in_analysis_period
GROUP BY ALL;
