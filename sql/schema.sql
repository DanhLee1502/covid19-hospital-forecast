-- Star schema for daily state-level COVID-19 data.
-- One row per state in dim_state, one row per calendar day in dim_date,
-- one row per (state, day) in fact_state_daily.

CREATE OR REPLACE TABLE dim_state (
    state_key        INTEGER PRIMARY KEY,
    location_key     VARCHAR NOT NULL UNIQUE,   -- e.g. US_FL
    state_code       VARCHAR NOT NULL UNIQUE,   -- e.g. FL
    state_name       VARCHAR NOT NULL,
    region           VARCHAR NOT NULL,          -- U.S. Census region
    population       BIGINT  NOT NULL CHECK (population > 0),
    area_sq_km       DOUBLE,
    density_per_km2  DOUBLE,
    life_expectancy  DOUBLE,
    latitude         DOUBLE,
    longitude        DOUBLE
);

CREATE OR REPLACE TABLE dim_date (
    date_key            DATE PRIMARY KEY,
    year                INTEGER NOT NULL,
    month_start         DATE NOT NULL,
    week_start          DATE NOT NULL,          -- Monday
    iso_weekday         INTEGER NOT NULL,       -- 1 = Monday
    wave                VARCHAR,                -- Pre-Delta, Delta, Omicron
    in_analysis_period  BOOLEAN NOT NULL
);

CREATE OR REPLACE TABLE fact_state_daily (
    state_key                               INTEGER NOT NULL REFERENCES dim_state (state_key),
    date_key                                DATE    NOT NULL REFERENCES dim_date (date_key),
    -- daily counts (NULL where the source revised a value below zero)
    new_confirmed                           DOUBLE CHECK (new_confirmed >= 0),
    new_deceased                            DOUBLE CHECK (new_deceased >= 0),
    new_tested                              DOUBLE CHECK (new_tested >= 0),
    new_hospitalized_patients               DOUBLE,
    new_persons_vaccinated                  DOUBLE,
    new_persons_fully_vaccinated            DOUBLE,
    new_vaccine_doses_administered          DOUBLE,
    -- stocks and cumulative counts
    cumulative_confirmed                    DOUBLE,
    cumulative_deceased                     DOUBLE,
    cumulative_tested                       DOUBLE,
    current_hospitalized_patients           DOUBLE,
    current_intensive_care_patients         DOUBLE,
    cumulative_persons_vaccinated           DOUBLE,
    cumulative_persons_fully_vaccinated     DOUBLE,
    cumulative_vaccine_doses_administered   DOUBLE,
    -- policy levels (ordinal) and index
    stringency_index                        DOUBLE,
    school_closing                          INTEGER,
    workplace_closing                       INTEGER,
    cancel_public_events                    INTEGER,
    restrictions_on_gatherings              INTEGER,
    stay_at_home_requirements               INTEGER,
    facial_coverings                        INTEGER,
    vaccination_policy                      INTEGER,
    -- mobility (% change from baseline) and weather
    mobility_retail_and_recreation          DOUBLE,
    mobility_grocery_and_pharmacy           DOUBLE,
    mobility_parks                          DOUBLE,
    mobility_transit_stations               DOUBLE,
    mobility_workplaces                     DOUBLE,
    mobility_residential                    DOUBLE,
    average_temperature_celsius             DOUBLE,
    relative_humidity                       DOUBLE,
    -- derived measures
    new_confirmed_7d                        DOUBLE,
    new_deceased_7d                         DOUBLE,
    new_tested_7d                           DOUBLE,
    new_hospitalized_patients_7d            DOUBLE,
    new_persons_fully_vaccinated_7d         DOUBLE,
    new_confirmed_7d_per100k                DOUBLE,
    new_deceased_7d_per100k                 DOUBLE,
    new_hospitalized_patients_7d_per100k    DOUBLE,
    current_hospitalized_patients_per100k   DOUBLE,
    current_intensive_care_patients_per100k DOUBLE,
    cumulative_confirmed_per100k            DOUBLE,
    cumulative_deceased_per100k             DOUBLE,
    pct_vaccinated                          DOUBLE CHECK (pct_vaccinated BETWEEN 0 AND 100),
    pct_fully_vaccinated                    DOUBLE CHECK (pct_fully_vaccinated BETWEEN 0 AND 100),
    test_positivity_7d                      DOUBLE CHECK (test_positivity_7d BETWEEN 0 AND 100),
    -- data quality flags
    flag_negative                           BOOLEAN NOT NULL,
    flag_spike                              BOOLEAN NOT NULL,
    flag_pct_vaccinated_over100             BOOLEAN NOT NULL,
    flag_pct_fully_vaccinated_over100       BOOLEAN NOT NULL,
    PRIMARY KEY (state_key, date_key)
);
