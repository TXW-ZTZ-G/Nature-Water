"""Build site-level tables from raw records for Maryland, Narragansett Bay and independent coastal SWMP reserves.

Outputs (in _work/tables/):
  readings_<cohort>.csv.gz : one row per network x threshold x year x station x day on the eligible panel.
      low_<h> (bool, reading < threshold at hour h), oxygen_<h> (mg/L), sustained (bool), low_bins, valid_bins, risk
  scores_<cohort>.csv.gz   : one row per schedule (network, threshold, year, weekday, phase) x cadence x hour x station,
      on the four-week station panel used by sustainability_replay.build_schedule:
      visits, low_count, low_frac, min_oxygen, mean_oxygen, sustained_visit_days, detected_sustained_days,
      offvisit_low_hours (held), fullseason_low_hours, capacity, stations, cutoff_positive (oracle > 0 on off-visit days)
Panel construction, eligibility, nesting and off-visit rules are copied from sustainability_replay.py.
A self-check recomputes covered_hours and detections per schedule x cadence x hour and compares with
the archived sustainability_design / sustainability_swmp_design tables.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

REPRO = Path(__file__).resolve().parents[1] / '_repro'
sys.path.insert(0, str(REPRO))
import sustainability_replay as sr                      # noqa: E402
sr.THRESHOLDS = (4.0, 5.0)   # A4: threshold value change only (validation_transfer default is (2.0, 3.2))
from analyze import CADENCES, DAYS_REQUIRED, HOURS, top_weights  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / '_work/tables'; OUT.mkdir(exist_ok=True)
ORIG = Path(__file__).resolve().parents[1] / '_work/orig/results'
CONC = [f'oxygen_{h}' for h in HOURS]


def panels(cohort):
    if cohort == 'swmp':
        gen = sr.source_panels(REPRO / 'data/validation_nerrs/accepted', True,
                               REPRO / 'data/validation_nerrs/station_locations.csv', 'independent coastal')
    else:
        gen = sr.source_panels(None, False)
    want = {'md': 'Maryland', 'ri': 'Narragansett Bay'}.get(cohort)
    while True:
        try:
            item = next(gen)
        except StopIteration:
            return
        except FileNotFoundError as e:   # regional sources after Narragansett (NEP, Elbe) are not downloaded
            print('  stopping source scan:', e, flush=True)
            return
        if want and item[0] != want:
            if want == 'Maryland' and item[0] != 'Maryland':
                return  # Maryland panels come first; nothing more needed
            continue
        yield item


def site_tables(network, threshold, year, interval, minimum, panel):
    origin = pd.Timestamp(year=year, month=6, day=1)
    panel = panel.loc[panel.groupby('station').station.transform('size').ge(DAYS_REQUIRED)].copy()
    panel['week'] = (panel.index - origin).days // 7
    read = panel.rename_axis('day').reset_index()
    read = read.rename(columns={h: f'low_{h}' for h in HOURS})
    keep = ['day', 'station', *[f'low_{h}' for h in HOURS], *CONC, 'sustained', 'low_bins', 'valid_bins', 'risk']
    read = read[keep].assign(network=network, threshold=threshold, year=year, interval=interval)
    full_hours = panel.groupby('station').low_bins.sum() * interval / 60
    rows = []
    for weekday in range(5):
        sampled = panel.loc[panel.index.dayofweek == weekday]
        offdays = panel.loc[panel.index.dayofweek != weekday]
        for phase in range(4):
            sparse = sampled.loc[sampled.week.mod(4).eq(phase)]
            eligible = sparse.groupby('station').size()
            names = eligible.index[eligible.ge(CADENCES[4])]
            holdout = offdays.loc[offdays.station.isin(names)].groupby('station')
            names = names.intersection(holdout.size().index[holdout.size().ge(45)])
            if len(names) < minimum:
                continue
            capacity = max(1, round(.2 * len(names)))
            held = holdout.low_bins.sum().reindex(names) * interval / 60
            cutoff_positive = bool(np.sort(held.to_numpy())[-capacity] > 0)
            for cadence in CADENCES:
                sub = sampled.loc[sampled.station.isin(names) & sampled.week.mod(cadence).eq(phase % cadence)]
                g = sub.groupby('station')
                for h in HOURS:
                    low = g[h].agg(['size', 'sum'])
                    det = (sub[h].astype(bool) & sub.sustained.astype(bool)).groupby(sub.station).sum()
                    rows.append(pd.DataFrame(dict(
                        network=network, threshold=threshold, year=year, weekday=weekday, phase=phase,
                        cadence=cadence, hour=h, station=names, stations=len(names), capacity=capacity,
                        visits=low['size'].reindex(names).to_numpy(),
                        low_count=low['sum'].reindex(names).to_numpy(),
                        min_oxygen=g[f'oxygen_{h}'].min().reindex(names).to_numpy(),
                        mean_oxygen=g[f'oxygen_{h}'].mean().reindex(names).to_numpy(),
                        sustained_visit_days=g.sustained.sum().reindex(names).to_numpy(),
                        detected_sustained_days=det.reindex(names).fillna(0).to_numpy(),
                        offvisit_low_hours=held.to_numpy(),
                        fullseason_low_hours=full_hours.reindex(names).to_numpy(),
                        cutoff_positive=cutoff_positive)))
    return read, (pd.concat(rows, ignore_index=True) if rows else None)


def self_check(scores, swmp):
    """Recompute uniform-tie covered hours and detections; compare with archived design tables."""
    s = scores.loc[scores.cutoff_positive].copy()
    s['low_frac'] = s.low_count / s.visits
    rec = []
    for key, g in s.groupby(['network', 'threshold', 'year', 'weekday', 'phase', 'cadence', 'hour'], sort=False):
        w = top_weights(g.low_frac.to_numpy(), int(g.capacity.iat[0]))
        rec.append((*key, w @ g.offvisit_low_hours.to_numpy(), g.detected_sustained_days.sum(), g.visits.sum()))
    mine = pd.DataFrame(rec, columns=['network', 'threshold', 'year', 'weekday', 'phase', 'cadence', 'hour',
                                      'cov', 'det', 'visits'])
    ref = pd.read_csv(ORIG / ('sustainability_swmp_design.csv' if swmp else 'sustainability_design.csv'),
                      dtype={'hour': str})
    ref = ref.loc[ref.hour.ne('alternate_08_12')].astype({'hour': int})
    ref = ref.loc[ref.network.isin(mine.network.unique())]
    m = ref.merge(mine, on=['network', 'threshold', 'year', 'weekday', 'phase', 'cadence', 'hour'], how='outer',
                  indicator=True)
    both = m.loc[m._merge.eq('both')]
    ok = (np.isclose(both.covered_hours, both['cov'], atol=1e-6) & np.isclose(both.detections, both.det)
          & both.visits_x.eq(both.visits_y))
    print('  self-check rows', m._merge.value_counts().to_dict(), 'mismatching values', int((~ok).sum()), flush=True)


if __name__ == '__main__':
    for cohort in sys.argv[1:] or ['md', 'ri', 'swmp']:
        reads, scores = [], []
        for item in panels(cohort):
            r, s = site_tables(*item)
            reads.append(r)
            if s is not None:
                scores.append(s)
        R = pd.concat(reads, ignore_index=True); S = pd.concat(scores, ignore_index=True)
        R.to_csv(OUT / f'readings_{cohort}_A4.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
        S.to_csv(OUT / f'scores_{cohort}_A4.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
        print(cohort, 'readings', R.shape, 'scores', S.shape, flush=True)
        # self_check skipped for A4: no archived 4.0/5.0 design tables exist
