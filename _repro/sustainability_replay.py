"""Matched station-visit benchmarks and out-of-visit-day mechanism tests."""

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analyze import CADENCES, DAYS_REQUIRED, HOURS, RESULTS, ROOT, daily_observations, top_weights
from ridem_network_replay import common_panel
from validation_transfer import THRESHOLDS, daily_records, matrices

KEYS = ['network', 'threshold', 'year', 'weekday', 'phase']
TARGET_TOLERANCE = 1e-9
CONCENTRATIONS = [f'oxygen_{hour}' for hour in HOURS]


def source_panels(extra, additional_only=False, location_table=None, scope=None):
    data = ROOT / 'data'
    sources = [
        ('Narragansett Bay', data / 'ridem_network_bottom_2008_2011.csv.gz', 15, 6, 'timestamp_est'),
        ('Weeks Bay', data / 'validation_nep/Weeks_Bay-accepted.csv.gz', 15, 3, 'time'),
        ('Grand Bay', data / 'validation_nep/Grand_Bay-accepted.csv.gz', 15, 3, 'time'),
        ('Tidal Elbe', data / 'validation_europe/elbe_summer.csv.gz', 10, 5, 'time'),
    ]
    seen = set()
    paths = sorted((data / 'raw').glob('*.[0-9][0-9][0-9][0-9].csv'))
    if not additional_only:
        for threshold in THRESHOLDS:
            tables = [daily_observations(path, threshold, include_concentrations=True)[0]
                      for path in paths if int(path.stem.split('.')[1]) <= 2024]
            by_site = pd.concat([table for table in tables if len(table)])
            for year, season in by_site.groupby(by_site.index.year):
                yield 'Maryland', threshold, year, 15, 8, season
        for network, path, interval, minimum, time_column in sources:
            frame = pd.read_csv(path, parse_dates=[time_column]).rename(columns={time_column: 'time'})
            if network == 'Tidal Elbe':
                frame = frame.loc[frame.layer.eq('surface')]
            for item in archive_panels(network, frame, interval, minimum):
                seen.add((item[0], item[2]))
                yield item
    if extra:
        lookup = pd.read_csv(location_table).set_index('station_code') if location_table else None
        if lookup is not None:
            lookup = lookup.loc[lookup.isswmp.eq('p') & lookup.retained_location]
            if scope:
                lookup = lookup.loc[lookup.scope.eq(scope)]
        for path in sorted(extra.glob('*.csv.gz')):
            if '.' in path.name.removesuffix('.csv.gz'):
                continue
            frame = pd.read_csv(path, parse_dates=['time'])
            if lookup is not None:
                frame = frame.loc[frame.station.isin(lookup.index)]
            if frame.empty:
                continue
            code = path.name.removesuffix('.csv.gz')
            name = frame.network.iat[0] if 'network' in frame else code
            network = str(lookup.loc[frame.station.iat[0], 'network']) if lookup is not None else str(name).title()
            network = {'wkb': 'Weeks Bay', 'gnd': 'Grand Bay'}.get(code, network)
            for item in archive_panels(network, frame, 15, 3):
                if (item[0], item[2]) not in seen:
                    yield item


def archive_panels(network, frame, interval, minimum):
    frame = frame.loc[frame.time.dt.month.between(6, 9)]
    for year, season in frame.groupby(frame.time.dt.year):
        site_matrices = matrices(season, interval)
        if not site_matrices:
            continue
        concentrations = []
        for station, matrix in site_matrices.items():
            selected = matrix[[h * 60 // interval for h in HOURS]].copy()
            selected.columns = CONCENTRATIONS
            selected.index.name = 'day'
            concentrations.append(selected.assign(station=station).reset_index())
        concentrations = pd.concat(concentrations).set_index(['day','station'])
        for threshold in THRESHOLDS:
            days = daily_records(site_matrices, threshold, interval, 'observed depth', network)
            panel, stations = common_panel(days, minimum_locations=minimum)
            if len(stations) >= minimum:
                panel = panel.rename_axis('day').reset_index().join(concentrations, on=['day','station']).set_index('day')
                yield network, threshold, year, interval, minimum, panel


def tie_bounds(scores, exposure, capacity):
    cutoff = np.sort(scores)[-capacity]
    certain = scores > cutoff
    tied = np.sort(exposure[scores == cutoff])
    slots = capacity - certain.sum()
    guaranteed = exposure[certain].sum()
    return guaranteed + tied[:slots].sum(), guaranteed + tied[-slots:].sum()


def build_schedule(network, threshold, year, interval, minimum, panel, common_reference=False):
    origin = pd.Timestamp(year=year, month=6, day=1)
    panel = panel.loc[panel.groupby('station').station.transform('size').ge(DAYS_REQUIRED)].copy()
    panel['week'] = (panel.index - origin).days // 7
    design, mechanism = [], []
    for weekday in range(5):
        sampled = panel.loc[panel.index.dayofweek == weekday]
        offdays = panel.loc[panel.index.dayofweek != weekday]
        for phase in range(4):
            sparse = sampled.loc[sampled.week.mod(4).eq(phase)]
            eligible = sparse.groupby('station').size()
            names = eligible.index[eligible.ge(CADENCES[4])]
            reference = offdays.loc[offdays.station.isin(names)]
            holdout = reference.groupby('station')
            # One common station and reference-day set for every effort and timing choice.
            names = names.intersection(holdout.size().index[holdout.size().ge(45)])
            if len(names) < minimum:
                continue
            if common_reference:
                reference = reference.loc[reference.station.isin(names)]
                shared_days = reference.groupby(level=0).station.nunique()
                shared_days = shared_days.index[shared_days.eq(len(names))]
                if len(shared_days) < 45:
                    continue
                holdout = reference.loc[reference.index.isin(shared_days)].groupby('station')
            capacity = max(1, round(.2 * len(names)))
            held = holdout.low_bins.sum().reindex(names).to_numpy() * interval / 60
            if np.sort(held)[-capacity] <= 0:
                continue
            site_total = held.sum()
            frequencies = holdout[HOURS].mean().reindex(names).to_numpy()
            best = np.argsort(-held, kind='stable')
            primary, rest = best[:capacity], best[capacity:]
            exposure_gap = (held[primary[-1]] - held[rest[0]]) / site_total
            # A positive margin means an off-visit-day clock hour favoured at
            # least one site outside the reference shortlist over one inside.
            lever = frequencies[rest].max(axis=0) - frequencies[primary].min(axis=0)
            clock_range = np.ptp(frequencies, axis=1)
            meta = dict(zip(KEYS, (network, threshold, year, weekday, phase)),
                        stations=len(names), capacity=capacity, total_hours=site_total)
            for cadence in CADENCES:
                date_subset = sampled.loc[sampled.station.isin(names) & sampled.week.mod(cadence).eq(phase % cadence)]
                blobs = [frame.sort_index() for _, frame in date_subset.groupby('station')]
                assert [frame.station.iat[0] for frame in blobs] == list(names)
                assert all(len(frame) >= CADENCES[4] for frame in blobs)
                clock_votes = [block[HOURS].to_numpy(dtype=bool) for block in blobs]
                clock_values = [block[CONCENTRATIONS].to_numpy() for block in blobs]
                sustained = [block.sustained.to_numpy(dtype=bool) for block in blobs]
                weeks = [block.week.to_numpy() for block in blobs]
                visits = sum(map(len, blobs))
                def score(clock_choices):
                    by_site = [votes[np.arange(len(votes)), j] for votes, j in zip(clock_votes, clock_choices)]
                    detected = sum(np.count_nonzero(observed & eligible_days)
                                   for observed, eligible_days in zip(by_site, sustained))
                    rates = np.array([obs.mean() for obs in by_site])
                    minimums = np.array([values[np.arange(len(values)), j].min()
                                         for values, j in zip(clock_values, clock_choices)])
                    _, ranked = np.unique(np.column_stack([rates, -minimums]), axis=0, return_inverse=True)
                    concentration_ties = top_weights(ranked, capacity) @ held
                    captured = top_weights(rates, capacity) @ held
                    return np.array([detected, captured, *tie_bounds(rates, held, capacity), concentration_ties])
                scores = [score([j] * len(names)) for j in range(len(HOURS))]
                alternate = [score([2 * (((w - phase % cadence) // cadence + offset) % 2) for w in weeks])
                             for offset in (0, 1)]
                for hour, (detected, captured, lower, upper, tiebreak) in zip(HOURS, scores):
                    design.append(meta | dict(cadence=cadence, hour=str(hour), visits=visits,
                                              detections=detected, event_days=sum(s.sum() for s in sustained),
                                              covered_hours=captured, covered_fraction=captured / site_total,
                                              min_covered_hours=lower, max_covered_hours=upper,
                                              concentration_tiebreak_hours=tiebreak))
                detected, captured, lower, upper, tiebreak = np.mean(alternate, axis=0)
                design.append(meta | dict(cadence=cadence, hour='alternate_08_12', visits=visits,
                                          detections=detected, event_days=sum(s.sum() for s in sustained),
                                          covered_hours=captured, covered_fraction=captured / site_total,
                                          min_covered_hours=lower, max_covered_hours=upper,
                                          concentration_tiebreak_hours=tiebreak))
                if cadence == 4:
                    detection, covered, pessimistic, optimistic, tiebreak = np.array(scores).T
                    gap = covered.max() - covered[detection == detection.max()].max()
                    strict_gap = pessimistic.max() - optimistic[detection == detection.max()].max()
                    # Among optimal detection hours use the best coverage, and
                    # among optimal coverage hours use the most detections.
                    detect_best = np.argmax(np.where(detection == detection.max(), covered, -np.inf))
                    cover_best = np.argmax(np.where(np.isclose(covered, covered.max(), atol=1e-9, rtol=0),
                                                    detection, -np.inf))
                    added = np.array([np.count_nonzero(votes[:, detect_best] & positive)
                                      - np.count_nonzero(votes[:, cover_best] & positive)
                                      for votes, positive in zip(clock_votes, sustained)]).clip(min=0)
                    ideal = top_weights(held, capacity)
                    mechanism.append(meta | dict(exposure_gap=exposure_gap, cutoff_tied=exposure_gap <= 0,
                                                 leverage=lever.max(), reverses_margin=lever.min() < 0 < lever.max(),
                                                 amplitude_heterogeneity=clock_range.std(),
                                                 concentration=held[primary].sum() / site_total,
                                                 conflict=gap > TARGET_TOLERANCE, gap_hours=gap,
                                                 robust_to_ties=strict_gap > TARGET_TOLERANCE,
                                                 strict_gap_hours=max(0., strict_gap),
                                                 concentration_tiebreak_conflict=tiebreak.max() -
                                                 tiebreak[detection == detection.max()].max() > TARGET_TOLERANCE,
                                                 station_detection_increases=added.sum(),
                                                 increases_outside_reference=added @ (1 - ideal),
                                                 any_detections=detection.max() > 0))
    return design, mechanism


def compare_effort(design):
    rows = []
    for (network, threshold), source in design.groupby(['network', 'threshold']):
        sparse = source.loc[source.cadence.eq(4) & source.hour.ne('alternate_08_12')]
        annual = sparse.groupby(['year', 'hour'])[['detections', 'covered_fraction', 'event_days']].mean().reset_index()
        for year, season in source.groupby('year'):
            past = annual.loc[annual.year.lt(year)]
            informative = past.loc[past.event_days.gt(0), 'year'].nunique()
            choices = {}
            if informative >= 2:
                historical = past.groupby('hour')[['detections', 'covered_fraction']].mean().reset_index()
                historical['clock'] = historical.hour.astype(int)
                for name, target in [('historical_detection', 'detections'), ('historical_coverage', 'covered_fraction')]:
                    choices[name] = historical.sort_values([target, 'clock'], ascending=[False, True]).hour.iloc[0]
            outcome = season.set_index(['weekday', 'phase', 'cadence', 'hour']).sort_index()
            for (weekday, phase), dates in outcome.groupby(level=['weekday', 'phase']):
                group = dates.droplevel(['weekday', 'phase'])
                candidates = group.loc[4].drop(index='alternate_08_12')
                # This benchmark uses the evaluation season itself and quantifies
                # an upper bound for choosing one hour on each realised calendar.
                best = candidates.assign(clock=candidates.index.astype(int)).sort_values(
                    ['covered_fraction', 'clock'], ascending=[False, True]).index[0]
                alternatives = {'fixed_morning': '8', 'rotating': 'alternate_08_12',
                                'oracle': best, **choices}
                if choices:
                    alternatives['historical_coverage_vs_detection'] = choices['historical_coverage']
                for comparison, hour in alternatives.items():
                    a = group.loc[(4, hour)]
                    benchmark = choices['historical_detection'] if comparison.endswith('_vs_detection') else '12'
                    noon = [group.loc[(cadence, benchmark)] for cadence in (4, 2, 1)]
                    gain = a.covered_fraction - noon[0].covered_fraction
                    match = next((c for c, r in zip((4, 2, 1), noon)
                                  if r.covered_fraction >= a.covered_fraction - TARGET_TOLERANCE), np.nan)
                    equivalent = group.loc[(match, benchmark)].visits if np.isfinite(match) else np.nan
                    optimistic_match = next((c for c, r in zip((4, 2, 1), noon)
                                             if r.max_covered_hours >= a.min_covered_hours - TARGET_TOLERANCE),
                                            np.nan)
                    tiebreak_match = next((c for c, r in zip((4, 2, 1), noon)
                                           if r.concentration_tiebreak_hours >= a.concentration_tiebreak_hours -
                                           TARGET_TOLERANCE), np.nan)
                    rows.append(dict(zip(KEYS,(network, threshold, year, weekday, phase)), policy=comparison,
                                     hour=hour, benchmark_hour=benchmark, visits=a.visits,
                                     equivalent_visits=equivalent, match_cadence=match,
                                     optimistic_match=optimistic_match,
                                     tiebreak_match=tiebreak_match,
                                     tiebreak_gain_hours=a.concentration_tiebreak_hours - noon[0].concentration_tiebreak_hours,
                                     gain_pp=100 * gain, gain_hours=a.covered_hours - noon[0].covered_hours,
                                     **{f'coverage_{c}': r.covered_fraction for c, r in zip((4, 2, 1), noon)},
                                     **{f'visits_{c}': r.visits for c, r in zip((4, 2, 1), noon)}))
    return pd.DataFrame(rows)


def mechanism_transfer(rows):
    base = ['stations', 'concentration', 'exposure_gap']
    extended = [*base, 'leverage', 'amplitude_heterogeneity', 'reverses_margin']
    rows = rows.loc[~rows.cutoff_tied & rows.any_detections].copy()
    for threshold, table in rows.groupby('threshold'):
        for name, predictors in [('structural', base), ('clock_and_structural', extended)]:
            predicted = []
            for network, test in table.groupby('network'):
                train = table.loc[table.network.ne(network)]
                if train.conflict.nunique() != 2:
                    continue
                weights = 1 / train.groupby(['network', 'year']).conflict.transform('size').to_numpy()
                weights *= len(weights) / weights.sum()
                model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
                model.fit(train[predictors], train.conflict, logisticregression__sample_weight=weights)
                predicted.append(test.assign(probability=model.predict_proba(test[predictors])[:, 1],
                                             training_prevalence=np.average(train.conflict, weights=weights),
                                             model=name))
            if predicted:
                out = pd.concat(predicted, ignore_index=True)
                weights = 1 / out.groupby(['network', 'year']).conflict.transform('size')
                roc = roc_auc_score(out.conflict, out.probability, sample_weight=weights) if out.conflict.nunique() == 2 else np.nan
                print(threshold, name, len(out), 'conflicts', out.conflict.sum(),
                      'weighted Brier', round(brier_score_loss(out.conflict, out.probability, sample_weight=weights), 4),
                      'base Brier', round(brier_score_loss(out.conflict, out.training_prevalence, sample_weight=weights), 4),
                      'AUROC', round(roc, 3),
                      'average precision', round(average_precision_score(out.conflict, out.probability, sample_weight=weights), 3))
                yield out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--additional', type=lambda name: ROOT / name)
    parser.add_argument('--additional-only', action='store_true')
    parser.add_argument('--locations', type=lambda name: ROOT / name)
    parser.add_argument('--scope')
    parser.add_argument('--common-reference', action='store_true')
    parser.add_argument('--prefix', default='sustainability')
    opts = parser.parse_args()
    schedules, mechanisms = [], []
    for source in source_panels(opts.additional, opts.additional_only, opts.locations, opts.scope):
        schedule, mechanism = build_schedule(*source, common_reference=opts.common_reference)
        schedules.extend(schedule)
        mechanisms.extend(mechanism)
    design = pd.DataFrame(schedules)
    mechanism = pd.DataFrame(mechanisms)
    assert not design.duplicated(KEYS + ['cadence', 'hour']).any()
    effort = compare_effort(design)
    predictions = list(mechanism_transfer(mechanism))
    transfer = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
    for label, table in [('design', design), ('effort', effort), ('mechanism', mechanism), ('transfer', transfer)]:
        table.to_csv(RESULTS / f'{opts.prefix}_{label}.csv', index=False)
    block = ['network', 'threshold', 'year', 'policy']
    yearly = effort.assign(positive=effort.gain_pp.gt(TARGET_TOLERANCE),
                           unattained=effort.match_cadence.isna()).groupby(block, as_index=False).agg(
        gain_pp=('gain_pp','mean'), gain_hours=('gain_hours','mean'),
        improved=('positive','sum'), unattained=('unattained','sum'), calendars=('positive','size'))
    yearly.to_csv(RESULTS / f'{opts.prefix}_yearly.csv', index=False)
    print(yearly.groupby(['threshold','policy'])[['gain_pp','gain_hours','improved','unattained','calendars']].mean().round(3))


if __name__ == '__main__':
    main()
