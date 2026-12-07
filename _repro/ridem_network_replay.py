"""Replay matched summer visits over the independent Narragansett Bay network."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from itertools import combinations
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

from analyze import (
    DAYS_REQUIRED, HOURS, RESULTS, ROOT, compare, compare_objectives, daily_observations, replay, top_weights,
)


YEARS = tuple(range(2008, 2012))
THRESHOLDS = (2., 3.2)
MINIMUM_LOCATIONS = 5
PREFIX = 'ridem_network_'
URL = 'https://datadem.ri.gov/documents/bart/nbfsmn{suffix:02d}.zip'
METADATA = 'https://dem.ri.gov/media/31096/download'
REGIONS = {
    'B2': ('Upper Bay', 'North Prudence'), 'B3': ('Upper Bay', 'Conimicut Point'),
    'B3W': ('Upper Bay', 'Upper Bay winter site'), 'B4': ('Providence River', "Bullock's Reach"),
    'B6': ('West Passage', 'Mount View'), 'B7': ('West Passage', 'Quonset Point'),
    'B12': ('Mount Hope Bay', 'Mount Hope Bay'), 'B13': ('East Passage', 'Poppasquash Point'),
    'B14': ('Greenwich Bay', 'Sally Rock'), 'F3': ('East Passage', 'T Wharf'),
    'F4': ('Seekonk River', 'Phillipsdale'), 'F5': ('Greenwich Bay', 'Greenwich Bay Marina'),
    'F7': ('West Passage', 'GSO Dock'), 'FT': ('Wickford Harbor', 'Wickford Cove'),
}


def download(year, folder):
    name = f'nbfsmn{year % 100:02d}.zip'
    path = folder / name
    if not path.exists():
        path = folder / f'greenwich_{name}'
    if not path.exists():
        path = folder / name
        partial = path.with_suffix('.partial')
        with requests.get(URL.format(suffix=year % 100), timeout=120, stream=True) as response:
            response.raise_for_status()
            with partial.open('wb') as out:
                for data in response.iter_content(1024 * 1024):
                    out.write(data)
        with ZipFile(partial) as content:
            assert content.namelist()
        partial.replace(path)
    return path


def location(member):
    label = re.sub('[^a-z]', '', Path(member).name.lower())
    if 'twharf' in label:
        return 'F3'
    if 'gsodock' in label:
        return 'F7'
    match = re.match(r'([BF]\d+W?|FT)[ ._-]', Path(member).name, re.I)
    return match[1].upper() if match else None


def bottom_fields(sheet):
    rows = [sheet.row_values(i) for i in range(min(sheet.nrows, 12))]
    for r, labels in enumerate(rows[:-2]):
        bottom = next((c for c, label in enumerate(labels)
                       if 'bottom sonde' in str(label).lower()), None)
        if bottom is None:
            continue
        headings = [str(v).strip().lower().replace(' ', '') for v in rows[r + 1]]
        units = [str(v).strip().lower().replace(' ', '') for v in rows[r + 2]]
        oxygen = next((c for c, unit in enumerate(units) if c >= bottom and unit == 'mg/l'
                       and headings[c].startswith('do')), None)
        if oxygen is None:
            continue
        time = max((c for c in range(oxygen) if 'date&time' in headings[c] or 'date&time' in units[c]), default=-1)
        depth = next((c for c in range(oxygen + 1, min(oxygen + 5, len(headings)))
                      if headings[c] == 'depth' and units[c] in ('m', 'meter', 'meters')), None)
        if time >= max(0, bottom - 7) and depth is not None:
            return r + 3, time, oxygen, depth
    return None


def read_workbook(payload, year):
    import xlrd

    book = xlrd.open_workbook(file_contents=payload, formatting_info=True, on_demand=True)
    sheet = book.sheet_by_index(0)
    columns = bottom_fields(sheet)
    if columns is None:
        return {}, None
    start, time_col, oxygen_col, depth_col = columns
    suspect_words = []
    note_name = next((name for name in book.sheet_names() if name.strip().lower() == 'notes'), None)
    if note_name:
        notes = book.sheet_by_name(note_name)
        suspect_words = [' '.join(map(str, notes.row_values(i))).lower() for i in range(min(25, notes.nrows))]
    nine_is_sentinel = any(re.search(r'\b9\.0\s+indicates deleted data', line) for line in suspect_words)
    rows = []
    for row in range(start, sheet.nrows):
        raw_time = sheet.cell_value(row, time_col)
        if not isinstance(raw_time, float) or not 39000 < raw_time < 42000:
            continue
        time = xlrd.xldate_as_datetime(raw_time, book.datemode)
        if time.year != year or not 6 <= time.month <= 9:
            continue
        value = sheet.cell_value(row, oxygen_col)
        depth = sheet.cell_value(row, depth_col)
        style = book.xf_list[sheet.cell_xf_index(row, oxygen_col)]
        marked = bool(book.font_list[style.font_index].bold or style.background.fill_pattern)
        rows.append((time, value, depth, marked))
    frame = pd.DataFrame(rows, columns=['timestamp_est', 'oxygen', 'depth_m', 'marked'])
    if frame.empty:
        return {}, None
    time, oxygen = frame.timestamp_est, pd.to_numeric(frame.oxygen, errors='coerce')
    depth = pd.to_numeric(frame.depth_m, errors='coerce')
    clock = time.eq(time.dt.floor('15min'))
    valid = oxygen.between(0, 30) & ~(oxygen.eq(9.) & nine_is_sentinel)
    eligible = frame.loc[clock & valid & ~frame.marked].assign(oxygen=oxygen, depth_m=depth)
    distinct = eligible.groupby('timestamp_est').oxygen.nunique()
    accepted = eligible.loc[~eligible.timestamp_est.isin(distinct[distinct.gt(1)].index)]
    accepted = accepted.drop_duplicates('timestamp_est').sort_values('timestamp_est')
    depths = accepted.depth_m.where(accepted.depth_m.gt(0))
    audit = dict(summer_rows=len(frame), numeric_oxygen=int(oxygen.notna().sum()),
                 off_grid=int((valid & ~clock).sum()), invalid_range_or_sentinel=int((oxygen.notna() & ~valid).sum()),
                 marked_do=int((valid & frame.marked).sum()), conflicting_timestamps=int(distinct.gt(1).sum()),
                 eligible_bins=len(accepted), first_accepted_timestamp_est=accepted.timestamp_est.min(),
                 last_accepted_timestamp_est=accepted.timestamp_est.max(), valid_depth_rows=int(depths.notna().sum()),
                 median_sensor_depth_m=depths.median(),
                 includes_nine_sentinel_rule=nine_is_sentinel)
    return audit, accepted[['timestamp_est', 'oxygen', 'depth_m']]


def corrected_workbooks(bundle):
    matches = []
    for path in bundle.namelist():
        if not re.search(r'(?i)correct(?:ed)?[^/]*\.(xls|zip)$', Path(path).name):
            continue
        if path.lower().endswith('.xls'):
            matches.append((path, bundle.read(path)))
        else:
            with ZipFile(BytesIO(bundle.read(path))) as inner:
                matches.extend((f'{path}!{member}', data) for member, data in corrected_workbooks(inner))
    return matches


def read_year(job):
    import xlrd

    year, folder = job
    annual = download(year, folder)
    url = URL.format(suffix=year % 100)
    annual_hash = sha256(annual.read_bytes()).hexdigest()
    stations, audit = [], []
    with ZipFile(annual) as archive:
        for member in archive.namelist():
            station = location(member)
            if station is None or not member.lower().endswith('.zip'):
                continue
            record = dict(year=year, station=station, url=url, archive_sha256=annual_hash,
                          site_member=member, metadata_url=METADATA)
            record['region'], record['site_name'] = REGIONS[station]
            with ZipFile(BytesIO(archive.read(member))) as bundle:
                matches = corrected_workbooks(bundle)
            if len(matches) != 1:
                audit.append(dict(record, status='no unique corrected workbook',
                                  workbook=';'.join(name for name, _ in matches)))
                continue
            workbook, payload = matches[0]
            record.update(workbook=workbook, workbook_sha256=sha256(payload).hexdigest())
            try:
                quality, rows = read_workbook(payload, year)
            except (xlrd.XLRDError, xlrd.compdoc.CompDocError) as error:
                audit.append(dict(record, status=f'unreadable source: {error}'))
                continue
            if rows is None or rows.empty:
                audit.append(dict(record, **quality, status='no accepted summer bottom data'))
                continue
            stations.append(rows.assign(station=station, year=year))
            audit.append(dict(record, **quality, status='accepted'))
    return pd.concat(stations, ignore_index=True), pd.DataFrame(audit)


def common_panel(days, minimum=DAYS_REQUIRED, minimum_locations=MINIMUM_LOCATIONS):
    usable = {name: obs for name, obs in days.groupby('station') if len(obs) >= minimum}
    dates = {station: set(obs.index) for station, obs in usable.items()}
    # Highest station count, then most common dates, then sorted station code.
    # The date masks contain no oxygen outcome or reference risk information.
    for size in range(len(usable), minimum_locations - 1, -1):
        best, shared = (), set()
        for panel in combinations(sorted(usable), size):
            candidate_dates = set.intersection(*(dates[station] for station in panel))
            if len(candidate_dates) >= minimum and len(candidate_dates) > len(shared):
                best, shared = panel, candidate_dates
        if best:
            return pd.concat([usable[station].loc[usable[station].index.isin(shared)] for station in best]), best
    return days.iloc[:0], ()


def calendar_metrics(schedules, grids):
    identifiers = ['year', 'cadence_weeks', 'weekday', 'start_week']
    fixed = schedules.loc[schedules.strategy.isin(map(str, HOURS))]
    counts = fixed.groupby(identifiers + ['strategy'])[
        ['detected_sustained_days', 'sustained_visit_days']].sum()
    methods = grids.join(counts, on=identifiers + ['strategy']).dropna(subset=['detected_sustained_days'])
    metrics = []
    for key, hours in methods.groupby(identifiers):
        detections = hours.detected_sustained_days
        best_detection = detections.eq(detections.max())
        best_overlap = hours.overlap.ge(hours.overlap.max() - 1e-9)
        best_burden_regret = hours.regret.min()
        metrics.append(dict(zip(identifiers, key),
                            sustained_visit_days=int(hours.sustained_visit_days.iloc[0]),
                            maximum_detections=int(detections.max()),
                            maximum_detections_at_best_overlap=int(detections.loc[best_overlap].max()),
                            minimum_regret=best_burden_regret,
                            minimum_regret_at_best_detection=hours.regret.loc[best_detection].min(),
                            minimum_regret_at_best_overlap=hours.regret.loc[best_overlap].min(),
                            optimal_burden_hours=','.join(hours.strategy[hours.regret.le(best_burden_regret + 1e-9)])))
    objectives = compare_objectives(schedules, grids)
    return objectives.merge(pd.DataFrame(metrics), on=identifiers)


def strategy_calendar_values(panel, schedules, grids):
    keys = ['year', 'cadence_weeks', 'weekday', 'start_week', 'strategy']
    site_hours = panel.groupby('station').low_bins.sum() / 4
    indicators = []
    for key, rows in schedules.groupby(keys):
        capacity = max(1, round(0.20 * len(rows)))
        weights = top_weights(rows.detected.to_numpy(), capacity)
        hours = site_hours.reindex(rows.station).to_numpy()
        indicators.append(dict(zip(keys, key),
                               detected_sustained_days=int(rows.detected_sustained_days.sum()),
                               sustained_visit_days=int(rows.sustained_visit_days.sum()),
                               observed_hours_captured=float(weights @ hours),
                               observed_hours_all_stations=float(hours.sum())))
    return grids.merge(pd.DataFrame(indicators), on=keys)


def fixed_panel_checks(panel, included, threshold, year):
    exclusions = [('station', code, {code}) for code in included]
    groups = {REGIONS[code][0] for code in included}
    exclusions.extend(('region', group, {code for code in included if REGIONS[code][0] == group})
                      for group in sorted(groups))
    exclusions.append(('region', 'Upper Bay including Providence and Seekonk Rivers',
                       {'B2', 'B3', 'B3W', 'B4', 'F4'}))
    exclusions.append(('field_and_adjacent', 'Greenwich Bay + Mount Hope Bay', {'B12', 'B14', 'F5'}))
    primary_capacity = max(1, round(0.20 * len(included)))
    for kind, name, removed in exclusions:
        remaining = panel.loc[~panel.station.isin(removed)]
        _, schedules = replay(remaining)
        stations = remaining.station.nunique()
        for capacity_choice, capacity in [('original_capacity', primary_capacity),
                                          ('20_percent_remaining', max(1, round(0.20 * stations)))]:
            if stations < 3 or stations < capacity:
                continue
            grids = compare(schedules, min_stations=stations, priority_fraction=capacity / stations)
            if grids.empty:
                continue
            dates = calendar_metrics(schedules, grids)
            for cadence, sample in dates.groupby('cadence_weeks'):
                yield dict(threshold=threshold, year=year, cadence_weeks=cadence, exclusion=kind,
                           omitted=name, station_codes=';'.join(sorted(set(included) - removed)),
                           stations=stations, shared_days=remaining.index.nunique(),
                           capacity_choice=capacity_choice, capacity=capacity, calendars=len(sample),
                           detectable_calendars=int(sample.maximum_detections.gt(0).sum()),
                           conflicts=int(sample.objectives_disagree.sum()),
                           burden_conflicts=int((sample.minimum_regret_at_best_detection -
                                                 sample.minimum_regret).gt(1e-9).sum()))


def run_replay(accepted):
    series = []
    with TemporaryDirectory(prefix='ridem-daily-') as tmp:
        for (station, year), source in accepted.groupby(['station', 'year']):
            path = Path(tmp) / f'{station}.{year}.csv'
            pd.DataFrame({'DateTime': source.timestamp_est.dt.strftime('%m/%d/%Y %H:%M'),
                          'Station': 'Narragansett Bay - ' + station, 'Layer': 'near-bottom',
                          'DO_mg/L': source.oxygen}).to_csv(path, index=False)
            for threshold in THRESHOLDS:
                days, _ = daily_observations(path, threshold)
                if not days.empty:
                    series.append(days.assign(threshold=threshold))
    daily = pd.concat(series)
    support, station_years, calendars, sensitivities, choices = [], [], [], [], []
    for (threshold, year), days in daily.groupby([daily.threshold, daily.index.year]):
        eligible = [g for _, g in days.groupby('station') if len(g) >= DAYS_REQUIRED]
        all_days = set.intersection(*(set(g.index) for g in eligible)) if eligible else set()
        panel, included = common_panel(days)
        for station, g in days.groupby('station'):
            station_years.append(dict(threshold=threshold, year=year, station=station, matched_hour_days=len(g),
                                      included=station in included))
        status = dict(threshold=threshold, year=year, individually_eligible=len(eligible),
                      shared_days_all_individually_eligible=len(all_days), stations=len(included),
                      station_codes=';'.join(included), shared_panel_days=panel.index.nunique(),
                      valid_bins=int(panel.valid_bins.sum()), sustained_days=int(panel.sustained.sum()))
        support.append(status)
        if panel.empty:
            continue
        _, schedules = replay(panel)
        grids = compare(schedules, min_stations=MINIMUM_LOCATIONS)
        if not grids.empty:
            differences = calendar_metrics(schedules, grids)
            calendars.append(differences.assign(threshold=threshold, stations=len(included),
                                                station_codes=';'.join(included)))
            choices.append(strategy_calendar_values(panel, schedules, grids).assign(threshold=threshold))
        sensitivities.extend(fixed_panel_checks(panel, included, threshold, year))
    return dict(support=pd.DataFrame(support), station_years=pd.DataFrame(station_years),
                calendars=pd.concat(calendars, ignore_index=True), omission=pd.DataFrame(sensitivities),
                strategies=pd.concat(choices, ignore_index=True))


def historical_holds(strategies):
    cells = strategies.loc[strategies.cadence_weeks.eq(4)].copy()
    cells['strategy'] = cells.strategy.where(cells.strategy.isin(map(str, HOURS)), 'rotating')
    calendar = cells.groupby(['threshold', 'year', 'weekday', 'start_week', 'strategy'], as_index=False)[[
        'detected_sustained_days', 'sustained_visit_days', 'overlap', 'regret',
        'observed_hours_captured', 'observed_hours_all_stations', 'stations', 'k',
    ]].mean()
    annual = calendar.groupby(['threshold', 'year', 'strategy']).agg(
        calendars=('weekday', 'size'), stations=('stations', 'first'), capacity=('k', 'first'),
        detected=('detected_sustained_days', 'sum'), positives=('sustained_visit_days', 'sum'),
        overlap=('overlap', 'mean'), regret=('regret', 'mean'),
        observed_hours_captured=('observed_hours_captured', 'mean'),
        observed_hours_all_stations=('observed_hours_all_stations', 'first'),
    ).reset_index()
    annual['sensitivity'] = annual.detected / annual.positives
    rows = []
    for threshold, group in annual.groupby('threshold'):
        early = group.loc[group.year.le(2009) & group.strategy.ne('rotating')]
        training = early.groupby('strategy', as_index=False)[['sensitivity', 'overlap', 'regret']].mean()
        choices = {
            'maximum_detection': training.sort_values(['sensitivity', 'strategy'], ascending=[False, True]).iloc[0],
            'maximum_overlap': training.sort_values(['overlap', 'regret', 'strategy'],
                                                    ascending=[False, True, True]).iloc[0],
        }
        for objective, choice in choices.items():
            outcomes = group.loc[group.year.gt(2009) & group.strategy.eq(choice.strategy)]
            rows.append(outcomes.assign(objective=objective, training_through=2009,
                                        training_sensitivity=choice.sensitivity, training_overlap=choice.overlap))
        for method, hour in [('fixed_08', '8'), ('fixed_12', '12'), ('rotating', 'rotating')]:
            rows.append(group.loc[group.year.gt(2009) & group.strategy.eq(hour)].assign(objective=method))
    return pd.concat(rows, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, default=ROOT / 'data' / 'ridem_annual')
    parser.add_argument('--accepted', type=Path, help='Replay an existing quality-screened observation snapshot')
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.accepted:
        accepted = pd.read_csv(args.accepted, parse_dates=['timestamp_est'], float_precision='round_trip')
    else:
        args.archives.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=len(YEARS)) as pool:
            annual = list(pool.map(read_year, [(year, args.archives) for year in YEARS]))
        accepted = pd.concat([rows for rows, _ in annual], ignore_index=True)
        archive_audit = pd.concat([rows for _, rows in annual], ignore_index=True)
        archive_audit.to_csv(RESULTS / f'{PREFIX}audit.csv', index=False)
        accepted.to_csv(ROOT / 'data' / f'{PREFIX}bottom_2008_2011.csv.gz', index=False,
                        compression={'method': 'gzip', 'mtime': 0})
    products = run_replay(accepted)
    products['holdout'] = historical_holds(products['strategies'])
    for name, frame in products.items():
        frame.to_csv(RESULTS / f'{PREFIX}{name}.csv', index=False)
    print(products['support'].to_string(index=False))
    print(products['calendars'].groupby(['threshold', 'year', 'cadence_weeks']).objectives_disagree.agg(['sum', 'size']))


if __name__ == '__main__':
    main()
