"""Replay fixed-budget sampling and audit its effect on station prioritization."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
HOURS = [8, 10, 12, 14, 16]
WEEKDAYS = range(5)
DAYS_REQUIRED = 75
MIN_POINTS = 87
CADENCES = {1: 8, 2: 4, 4: 2}


def daily_observations(path, threshold, min_points=MIN_POINTS, negative_as_zero=False,
                       candidate_hours=HOURS, include_concentrations=False,
                       months=(6, 9), fixed_layer=None, minimum_sustained_samples=4):
    raw = pd.read_csv(path, usecols=['DateTime', 'Station', 'Layer', 'DO_mg/L'], dtype=str)
    frame = pd.DataFrame({
        'time': pd.to_datetime(raw['DateTime'], format='%m/%d/%Y %H:%M', errors='coerce'),
        'oxygen': pd.to_numeric(raw['DO_mg/L'], errors='coerce'),
        'layer': raw['Layer'].str.strip(),
    })
    station, year = path.stem.split('.')
    report = dict(station=station, year=int(year), records=len(frame),
                  invalid_times=int(frame.time.isna().sum()),
                  absent_oxygen=int(frame.oxygen.isna().sum()),
                  negative_readings=int(frame.oxygen.lt(0).sum()),
                  high_readings=int(frame.oxygen.gt(30).sum()))
    report['waterbody'] = str(raw.Station.dropna().iloc[0]).split(' - ', 1)[0].strip() if len(raw.Station.dropna()) else ''
    frame = frame.dropna(subset=['time', 'layer', 'oxygen'])
    if negative_as_zero:
        frame = frame.loc[frame.oxygen.between(-0.2, 30)].copy()
        frame['oxygen'] = frame.oxygen.clip(lower=0)
    else:
        frame = frame.loc[frame.oxygen.between(0, 30)].copy()
    frame = frame.loc[frame.time.dt.month.between(*months) &
                      frame.time.dt.year.eq(int(year)) &
                      frame.time.dt.minute.mod(15).eq(0)]
    if fixed_layer is not None:
        frame = frame.loc[frame.layer.eq(fixed_layer)]
    counts = frame.groupby('layer').size()
    if counts.empty:
        return pd.DataFrame(), report
    layer = counts.idxmax()
    report['layer'] = layer
    frame = frame.loc[frame.layer.eq(layer), ['time', 'oxygen']]
    observations = frame.groupby('time').oxygen.agg(['min', 'max', 'first', 'size'])
    report['duplicate_readings'] = int(observations['size'].sub(1).sum())
    report['conflicting_timestamps'] = int(observations['min'].ne(observations['max']).sum())
    clean = observations.loc[observations['min'].eq(observations['max']), 'first']
    report['valid_quarter_hours'] = len(clean)
    if clean.empty:
        return pd.DataFrame(), report
    slots = clean.index.hour * 4 + clean.index.minute // 15
    daily = pd.DataFrame(dict(day=clean.index.normalize(), slot=slots, oxygen=clean.to_numpy()))
    matrix = daily.pivot(index='day', columns='slot', values='oxygen').reindex(columns=range(96))
    hours = [int(hour * 4) for hour in candidate_hours]
    eligible = matrix.notna().sum(axis=1).ge(min_points) & matrix[hours].notna().all(axis=1)
    values = matrix.loc[eligible].to_numpy()
    low = values < threshold
    # The primary four adjacent low readings span 45 minutes.
    sustained = np.lib.stride_tricks.sliding_window_view(
        low, minimum_sustained_samples, axis=1).all(axis=2).any(axis=1)
    output = pd.DataFrame(low[:, hours], index=matrix.index[eligible], columns=candidate_hours)
    output['risk'] = low.sum(axis=1) / np.isfinite(values).sum(axis=1)
    output['low_bins'] = low.sum(axis=1)
    output['sustained'] = sustained
    output['valid_bins'] = np.isfinite(values).sum(axis=1)
    output['station'] = station
    output['layer'] = layer
    output['waterbody'] = report['waterbody']
    if include_concentrations:
        for hour, slot in zip(candidate_hours, hours):
            output[f'oxygen_{hour}'] = values[:, slot]
    return output, report


def top_weights(scores, k):
    cutoff = np.sort(scores)[-k]
    high = scores > cutoff
    tied = scores == cutoff
    return high.astype(float) + tied * ((k - high.sum()) / tied.sum())


def replay(records, season_start=None):
    site_stats, schedules = [], []
    month, day = season_start or (6, 1)
    years = records.index.year
    if season_start:
        before_start = (records.index.month * 100 + records.index.day) < month * 100 + day
        years = years - before_start.astype(int)
    for (station, year), days in records.groupby(['station', years]):
        if len(days) < DAYS_REQUIRED:
            continue
        name, layer = days['waterbody'].iloc[0], days['layer'].iloc[0]
        ref = dict(station=station, year=year, waterbody=name, layer=layer,
                   eligible_days=len(days), valid_bins=int(days.valid_bins.sum()),
                   risk=days.risk.mean(), sustained_days=int(days.sustained.sum()))
        site_stats.append(ref)
        # A shared season origin anchors the visit phases at all sites.
        weeks = (days.index - pd.Timestamp(year=year, month=month, day=day)).days // 7
        for cadence, min_visits in CADENCES.items():
            for offset in WEEKDAYS:
                for start in range(cadence):
                    chosen = (days.index.dayofweek == offset) & (weeks % cadence == start)
                    dates = days.loc[chosen]
                    if len(dates) < min_visits:
                        continue
                    visit_index = (np.asarray(weeks[chosen]) - start) // cadence
                    observations = dates[HOURS].to_numpy()
                    strategies = {str(hour): observations[:, i] for i, hour in enumerate(HOURS)}
                    # Equal weight for each starting hour of a rotating schedule.
                    for phase in range(len(HOURS)):
                        strategies[f'rotate_{phase}'] = observations[
                            np.arange(len(dates)), (visit_index + phase) % len(HOURS)]
                    positive = dates.sustained.to_numpy()
                    for strategy, observed in strategies.items():
                        schedules.append(dict(**ref, cadence_weeks=cadence, weekday=offset,
                                              start_week=start, strategy=strategy,
                                              visits=len(dates), low_count=int(observed.sum()),
                                              sustained_visit_days=int(positive.sum()),
                                              detected_sustained_days=int((observed & positive).sum()),
                                              detected=int(observed.sum()) / len(dates)))
    return pd.DataFrame(site_stats), pd.DataFrame(schedules)


def compare(schedules, min_stations=8, priority_fraction=0.20):
    grids = []
    keys = ['year', 'cadence_weeks', 'weekday', 'start_week', 'strategy']
    for (year, cadence, weekday, start_week, strategy), rows in schedules.groupby(keys):
        if len(rows) < min_stations:
            continue
        truth, estimate = rows.risk.to_numpy(), rows.detected.to_numpy()
        k = max(1, round(len(rows) * priority_fraction))
        ideal, actual = top_weights(truth, k), top_weights(estimate, k)
        if ideal @ truth <= 0 or np.sort(truth)[-k] <= 0:
            continue
        grids.append(dict(year=year, cadence_weeks=cadence, weekday=weekday, start_week=start_week,
                          strategy=strategy, stations=len(rows), k=k,
                          overlap=ideal @ actual / k,
                          regret=(ideal @ truth - actual @ truth) / (ideal @ truth),
                          visits=int(rows.visits.sum()), zero_scores=int((estimate == 0).sum()),
                          reference_burden=float(ideal @ truth), selected_burden=float(actual @ truth)))
    return pd.DataFrame(grids)


def summarize(sites, schedules, grids):
    visits = schedules.groupby(['cadence_weeks', 'strategy']).agg(
        scheduled_positive_days=('sustained_visit_days', 'sum'),
        detected_positive_days=('detected_sustained_days', 'sum'),
    )
    visits['sensitivity'] = visits.detected_positive_days / visits.scheduled_positive_days
    yearly = grids.groupby(['year', 'cadence_weeks', 'strategy'])[['overlap', 'regret']].mean()
    stats = yearly.groupby(['cadence_weeks', 'strategy']).agg(['mean', 'min', 'max'])
    print(f'{sites.station.nunique()} stations, {sites.waterbody.nunique()} waterbody labels, '
          f'{len(sites)} station-years, {sites.eligible_days.sum()} reference days, '
          f'{sites.valid_bins.sum()} reference readings, {sites.sustained_days.sum()} sustained days')
    print('Exposure ranking per-year mean and range across years, and pooled scheduled-day sensitivity')
    print(stats.round(4).to_string())
    print(visits.round(4).to_string())
    return visits, yearly


def compare_objectives(schedules, grids):
    keys = ['year', 'cadence_weeks', 'weekday', 'start_week']
    # Count detections on the same scheduled site-days for each candidate hour.
    fixed = schedules.loc[schedules.strategy.isin(map(str, HOURS))]
    counts = fixed.groupby(keys + ['strategy']).detected_sustained_days.sum().rename('detections')
    comparisons = grids.join(counts, on=keys + ['strategy']).dropna(subset=['detections'])
    rows = []
    for key, group in comparisons.groupby(keys):
        best_detection = group.loc[group.detections.eq(group.detections.max())]
        best_overlap = group.overlap.max()
        best_overlap_among_detection_maximizers = best_detection.overlap.max()
        rows.append(dict(zip(keys, key)) | dict(
            highest_recovery=best_overlap,
            highest_recovery_among_detection_maximizers=best_overlap_among_detection_maximizers,
            objectives_disagree=best_overlap - best_overlap_among_detection_maximizers > 1e-9,
            hours_maximizing_detections=','.join(best_detection.strategy),
        ))
    return pd.DataFrame(rows)


def main():
    RESULTS.mkdir(exist_ok=True)
    paths = sorted((ROOT / 'data' / 'raw').glob('*.[0-9][0-9][0-9][0-9].csv'))
    print(f'Analyzing {len(paths)} source exports', flush=True)
    specifications = (
        ('primary', 2, MIN_POINTS, False),
        ('threshold_3', 3, MIN_POINTS, False),
        ('threshold_3.2', 3.2, MIN_POINTS, False),
        ('complete_day', 2, 96, False),
        ('near_zero', 2, MIN_POINTS, True),
    )
    for scenario, threshold, points, zero_clip in specifications:
        daily, audit = zip(*(daily_observations(path, threshold, points, zero_clip) for path in paths))
        all_days = pd.concat([frame for frame in daily if not frame.empty])
        site_stats, schedules = replay(all_days)
        grids = compare(schedules)
        print(f'\n{scenario}: <{threshold} mg/L; {points} bins/day', flush=True)
        visits, yearly = summarize(site_stats, schedules, grids)
        pd.DataFrame(audit).to_csv(RESULTS / f'{scenario}_audit.csv', index=False)
        site_stats.to_csv(RESULTS / f'{scenario}_station_year.csv', index=False)
        schedules.to_csv(RESULTS / f'{scenario}_schedule.csv', index=False)
        grids.to_csv(RESULTS / f'{scenario}_priority.csv', index=False)
        compare_objectives(schedules, grids).to_csv(RESULTS / f'{scenario}_objectives.csv', index=False)
        visits.to_csv(RESULTS / f'{scenario}_sensitivity.csv')
        yearly.to_csv(RESULTS / f'{scenario}_yearly.csv')


if __name__ == '__main__':
    main()
