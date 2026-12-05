# Data quality report

| Check | Severity | Result | Detail |
|---|---|---|---|
| all expected states present | error | pass | 51 states; missing [] |
| (state, date) is unique | error | pass | 0 duplicates |
| no negative daily counts | error | pass | 0 negative values |
| % vaccinated within [0, 100] | error | pass | min 0.00, max 100.00 |
| cumulative vaccination never decreases | error | pass | 0 decreases |
| complete daily calendar in analysis window | error | pass | expected 914 days per state; min 914, max 914 |
| analysis rows = states x days | error | pass | 46,614 rows |
| test positivity within [0, 100] | error | pass | max 100.0 |
| hospital occupancy missing < 2% from 08/2020 | warn | pass | 0.00% missing |
| backlog spikes < 5% of rows | warn | pass | 3.16% flagged |
| % vaccinated capped at 100 in few rows | warn | pass | 397 rows capped |
