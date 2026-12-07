# Site-level tables rebuilt from raw records

The `swmp` tables are rebuilt from the CDMO records (see the top-level README).

`_work/build_tables.py` builds these tables from the raw records downloaded into `_repro/data`. The panel rules are those of `sustainability_replay.py`:
- independent coastal reserves need ≥3 sites; Maryland ≥8; Narragansett ≥6;
- ≥75 eligible days per site;
- a valid day has ≥87/96 bins and readings at all five candidate hours.

## readings_{md,ri,swmp}.csv.gz
One row per network × threshold × year × station × day on the eligible panel.

| Column | Meaning |
|---|---|
| network, threshold, year, interval | panel identifiers; interval = recording grid in minutes |
| day | date |
| station | station code |
| low_8 … low_16 | reading at that fixed local-standard hour is below threshold |
| oxygen_8 … oxygen_16 | reading in mg/L |
| sustained | the day contains ≥45 min of consecutive below-threshold readings |
| low_bins | below-threshold bins that day |
| valid_bins | valid bins that day |
| risk | low_bins / valid_bins |

## scores_{md,ri,swmp}.csv.gz
One row per schedule × cadence × hour × station. A schedule is (network, threshold, year, weekday 0–4, phase 0–3). The station panel is the four-week panel of `build_schedule`, held fixed across cadences 4 / 2 / 1 weeks, which are nested.

| Column | Meaning |
|---|---|
| stations, capacity | panel size and follow-up slots: round(0.2 × stations), minimum 1 |
| visits | realised station-visits at that cadence |
| low_count | visits below threshold at that hour |
| min_oxygen, mean_oxygen | minimum and mean of the visit readings |
| sustained_visit_days | visits falling on sustained station-days |
| detected_sustained_days | those visits read below threshold at that hour |
| offvisit_low_hours | low-oxygen station-hours on days that are not the schedule's weekday (the off-visit-day reference; ≥45 such days per site) |
| fullseason_low_hours | low-oxygen station-hours over all panel days |
| cutoff_positive | the off-visit reference shortlist cutoff has positive exposure; the archived design tables keep only these schedules |
