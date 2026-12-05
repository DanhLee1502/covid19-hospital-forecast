# Reconciliation: SQL views vs. original notebook outputs

Tolerance: relative difference <= 1e-09. Result: **match**

| View | Column | Rows | Null mismatches | Max relative difference |
|---|---|---|---|---|
| v_state_summary | total_confirmed | 51 | 0 | 0.00e+00 |
| v_state_summary | total_deceased | 51 | 0 | 0.00e+00 |
| v_state_summary | confirmed_per100k | 51 | 0 | 1.91e-16 |
| v_state_summary | deceased_per100k | 51 | 0 | 1.58e-16 |
| v_state_summary | case_fatality_pct | 51 | 0 | 2.15e-16 |
| v_state_summary | pct_fully_vaccinated | 51 | 0 | 1.33e-16 |
| v_state_summary | peak_hospitalized_per100k | 51 | 0 | 1.41e-16 |
| v_state_summary | mean_mobility_workplaces | 51 | 0 | 1.71e-16 |
| v_state_summary | mean_stringency_2020 | 51 | 0 | 7.20e-15 |
| v_state_summary | deceased_per100k_pre_delta | 51 | 0 | 2.51e-16 |
| v_state_summary | deceased_per100k_delta | 51 | 0 | 1.67e-16 |
| v_state_summary | deceased_per100k_omicron | 51 | 0 | 1.84e-16 |
| v_national_daily | new_confirmed | 991 | 0 | 0.00e+00 |
| v_national_daily | new_deceased | 991 | 0 | 0.00e+00 |
| v_national_daily | current_hospitalized_patients | 991 | 0 | 1.96e-16 |
| v_national_daily | new_confirmed_7d | 991 | 0 | 3.89e-16 |
| v_national_daily | new_deceased_7d | 991 | 0 | 2.39e-16 |
| v_national_daily | new_confirmed_7d_per100k | 991 | 0 | 4.62e-13 |
| v_national_daily | new_deceased_7d_per100k | 991 | 0 | 4.62e-13 |
| v_national_daily | pct_fully_vaccinated | 991 | 0 | 2.47e-16 |
