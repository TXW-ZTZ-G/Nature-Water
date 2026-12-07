"""Evaluate a fixed sampling design on an independent, quality-screened network.

The input CSV contains station, time (naive local standard time) and oxygen
(mg/L). A source-specific script defines the inventory, sensor layer, native
grid, timestamps and quality masks before this outcome analysis.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import DAYS_REQUIRED, HOURS, RESULTS, compare, replay, top_weights
from ridem_network_replay import calendar_metrics, common_panel


THRESHOLDS = (2., 3.2)


def matrices(observations, step):
    stamp = observations.time
    clean = observations.loc[
        observations.oxygen.between(0, 30) & stamp.eq(stamp.dt.floor(f'{step}min'))
    ].copy()
    if clean.empty:
        return {}
    unique = clean.groupby(['station', 'time']).oxygen.agg(['min', 'max']).reset_index()
    unique = unique.loc[unique['min'].eq(unique['max'])]
    return {
        name: frame.pivot(index='day', columns='slot', values='min').reindex(columns=range(1440 // step))
        for name, frame in unique.assign(day=unique.time.dt.normalize(),
                                         slot=(unique.time.dt.hour * 60 + unique.time.dt.minute) // step)
        .groupby('station')
    }


def daily_records(matrices_by_site, threshold, step, layer, network):
    eligible_day = math.ceil(87 / 96 * (1440 // step))
    samples_for_event = math.ceil(45 / step) + 1
    visits = [h * 60 // step for h in HOURS]
    records = []
    for station, matrix in matrices_by_site.items():
        matrix = matrix.loc[matrix.notna().sum(axis=1).ge(eligible_day) & matrix[visits].notna().all(axis=1)]
        if matrix.empty:
            continue
        oxygen = matrix.to_numpy()
        low = oxygen < threshold
        counts = np.isfinite(oxygen).sum(axis=1)
        flags = np.lib.stride_tricks.sliding_window_view(low, samples_for_event, axis=1)
        days = pd.DataFrame(low[:, visits], columns=HOURS, index=matrix.index)
        records.append(days.assign(risk=low.sum(axis=1) / counts, low_bins=low.sum(axis=1),
                                   sustained=flags.all(axis=2).any(axis=1), valid_bins=counts,
                                   station=station, layer=layer, waterbody=network))
    return pd.concat(records) if records else pd.DataFrame(columns=['station', 'risk', 'sustained', 'valid_bins'])


def calendar_results(panel, season_start, capacity, step=None):
    _, schedules = replay(panel, season_start=season_start)
    stations = panel.station.nunique()
    schedules = schedules.loc[schedules.cadence_weeks.eq(4)]
    supported = schedules.loc[schedules.strategy.eq(str(HOURS[0]))].groupby(['weekday', 'start_week']).size()
    grids = compare(schedules, min_stations=stations, priority_fraction=capacity / stations)
    if grids.empty:
        return int(supported.eq(stations).sum()), pd.DataFrame()
    cells = calendar_metrics(schedules, grids)
    cells['overlap_gap'] = cells.highest_recovery - cells.highest_recovery_among_detection_maximizers
    cells['burden_gap'] = cells.minimum_regret_at_best_detection - cells.minimum_regret
    if step is not None:
        keys = ['year', 'cadence_weeks', 'weekday', 'start_week']
        hours_by_site = panel.groupby('station').low_bins.sum().mul(step / 60)
        by_hour = []
        for key, samples in schedules.loc[schedules.strategy.isin(map(str, HOURS))].groupby(keys + ['strategy']):
            weights = top_weights(samples.detected.to_numpy(), capacity)
            hours = hours_by_site.reindex(samples.station).to_numpy()
            by_hour.append(dict(zip(keys + ['strategy'], key), captured_hours=float(weights @ hours),
                                detections=int(samples.detected_sustained_days.sum())))
        grouped = pd.DataFrame(by_hour)
        best_detection = grouped.detections.eq(grouped.groupby(keys).detections.transform('max'))
        all_hours = grouped.groupby(keys).captured_hours.max()
        best_detecting_hours = grouped.loc[best_detection].groupby(keys).captured_hours.max()
        gap = all_hours.sub(best_detecting_hours).rename('additional_uncovered_station_hours')
        cells = cells.join(gap, on=keys)
    return int(supported.eq(stations).sum()), cells


def summarize(cells):
    if cells.empty:
        return dict(calendars=0, event_calendars=0, detectable_calendars=0, overlap_conflicts=0,
                    burden_conflicts=0, median_overlap_gap=np.nan, median_burden_gap=np.nan)
    overlap = cells.overlap_gap.gt(1e-9)
    burden = cells.burden_gap.gt(1e-9)
    return dict(calendars=len(cells), event_calendars=int(cells.sustained_visit_days.gt(0).sum()),
                detectable_calendars=int(cells.maximum_detections.gt(0).sum()),
                overlap_conflicts=int(overlap.sum()), burden_conflicts=int(burden.sum()),
                median_overlap_gap=cells.loc[overlap, 'overlap_gap'].median(),
                median_burden_gap=cells.loc[burden, 'burden_gap'].median())


def evaluate(accepted, network, layer, years, season_start=(6, 1), season_end=(10, 1), step=15,
             fixed_capacity=None):
    """Return calendar, coverage and original-capacity site-omission results."""
    coverage, cells, omissions, daily_support = [], [], [], []
    for year in years:
        start = pd.Timestamp(year=year, month=season_start[0], day=season_start[1])
        end_year = year + int(season_end <= season_start)
        end = pd.Timestamp(year=end_year, month=season_end[0], day=season_end[1])
        season = accepted.loc[accepted.time.ge(start) & accepted.time.lt(end)]
        by_site = matrices(season, step)
        for threshold in THRESHOLDS:
            days = daily_records(by_site, threshold, step, layer, network)
            panel, station_codes = common_panel(days, minimum_locations=2)
            stations = len(station_codes)
            metadata = dict(network=network, layer=layer, year=year, threshold=threshold, step_minutes=step,
                            season_start=start.date(), season_end_exclusive=end.date(), stations=stations,
                            station_codes=';'.join(station_codes))
            for site, count in days.groupby('station').size().items():
                daily_support.append(dict(network=network, layer=layer, year=year, threshold=threshold,
                                          station=site, eligible_days=int(count), matched=site in station_codes))
            metrics, supported, capacity = pd.DataFrame(), 0, 0
            if stations >= max(2, fixed_capacity or 0):
                capacity = fixed_capacity or max(1, round(stations * .2))
                supported, metrics = calendar_results(panel, season_start, capacity, step)
                if not metrics.empty:
                    cells.append(metrics.assign(**{k: v for k, v in metadata.items() if k != 'year'},
                                                capacity=capacity))
                if stations >= 3:
                    for code in station_codes:
                        _, omitted = calendar_results(panel.loc[panel.station.ne(code)], season_start, capacity)
                        omissions.append(dict(metadata, omitted=code, capacity=capacity, **summarize(omitted)))
            coverage.append(dict(metadata, capacity=capacity, input_stations=season.station.nunique(),
                                 individually_eligible=int(days.groupby('station').size().ge(DAYS_REQUIRED).sum()),
                                 shared_days=panel.index.nunique() if stations else 0,
                                 valid_bins=int(panel.valid_bins.sum()), sustained_days=int(panel.sustained.sum()),
                                 planned_calendars=5 * 4, supported_calendars=supported, **summarize(metrics)))
    tables = dict(coverage=pd.DataFrame(coverage), site_support=pd.DataFrame(daily_support),
                  calendars=pd.concat(cells, ignore_index=True) if cells else pd.DataFrame(),
                  omission=pd.DataFrame(omissions))
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('accepted', type=Path)
    parser.add_argument('--network', required=True)
    parser.add_argument('--layer', required=True)
    parser.add_argument('--prefix', required=True)
    parser.add_argument('--years', type=int, nargs='+', required=True)
    parser.add_argument('--step', type=int, choices=(10, 15, 30), default=15)
    parser.add_argument('--start', default='06-01')
    parser.add_argument('--end', default='10-01')
    args = parser.parse_args()
    accepted = pd.read_csv(args.accepted, parse_dates=['time'], dtype={'station': str},
                           float_precision='round_trip')
    if not pd.api.types.is_datetime64_dtype(accepted.time):
        raise ValueError('time must contain naive local-standard timestamps')
    parsed = [tuple(map(int, value.split('-'))) for value in (args.start, args.end)]
    tables = evaluate(accepted, args.network, args.layer, sorted(set(args.years)), *parsed, step=args.step)
    for name, table in tables.items():
        table.to_csv(RESULTS / f'{args.prefix}_{name}.csv', index=False)
    print(tables['coverage'].to_string(index=False))


if __name__ == '__main__':
    main()
