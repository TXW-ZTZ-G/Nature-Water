"""Section E input: site x day table from raw records, with readings at 06,08,10,12,14,16 and all-quarter-hour truth.

Day eligibility (same rule as the replay, extended to the 06:00 arm): >= 87 of 96 valid quarter-hours, and a
reading at all six candidate hours. Season June-September. Site-summer kept if >= 75 eligible days.
Cohorts: Maryland 2020-2024 (station-year layer = most frequent layer, as analyze.daily_observations);
Narragansett Bay 2008-2011 (quality-screened near-bottom snapshot rebuilt from the agency workbooks);
independent coastal SWMP reserves 2021-2024 (primary, retained-location stations).
Output: _work/tables/E_siteday_{md,ri,swmp}.csv.gz
"""
from pathlib import Path
import numpy as np, pandas as pd

REPRO = Path(__file__).resolve().parents[1] / '_repro'
OUT = Path(__file__).resolve().parents[1] / '_work/tables'
HOURS6 = [6, 8, 10, 12, 14, 16]
THRESHOLDS = (2.0, 3.2, 5.0)
DAY_SLOTS = range(24, 72)          # 06:00 to 17:45 local standard time


def to_days(series_by_station, network):
    """series_by_station: dict station -> Series of oxygen indexed by quarter-hour timestamps (deduplicated)."""
    out = []
    for station, s in series_by_station.items():
        s = s.loc[s.index.month.isin([6, 7, 8, 9])]
        if s.empty:
            continue
        d = pd.DataFrame(dict(day=s.index.normalize(), slot=s.index.hour * 4 + s.index.minute // 15, ox=s.to_numpy()))
        m = d.pivot(index='day', columns='slot', values='ox').reindex(columns=range(96))
        v = m.to_numpy()
        hs = [h * 4 for h in HOURS6]
        valid = np.isfinite(v).sum(1)
        ok = (valid >= 87) & np.isfinite(v[:, hs]).all(1)
        if not ok.any():
            continue
        v, days = v[ok], m.index[ok]
        rec = dict(network=network, station=station, day=days, year=days.year, valid_bins=valid[ok],
                   valid_daytime=np.isfinite(v[:, list(DAY_SLOTS)]).sum(1))
        for h, slot in zip(HOURS6, hs):
            rec[f'oxygen_{h}'] = v[:, slot]
        for t in THRESHOLDS:
            low = v < t
            rec[f'low_bins_{t:g}'] = low.sum(1)
            rec[f'low_daytime_{t:g}'] = low[:, list(DAY_SLOTS)].sum(1)
        out.append(pd.DataFrame(rec))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def dedup(frame, time_col='time'):
    g = frame.groupby(['station', time_col]).oxygen.agg(['min', 'max'])
    g = g.loc[g['min'].eq(g['max']), 'min']
    return {st: s.droplevel(0) for st, s in g.groupby(level=0)}


def maryland():
    parts = []
    for path in sorted((REPRO / 'data/raw').glob('*.[0-9][0-9][0-9][0-9].csv')):
        station, year = path.stem.split('.')
        if int(year) > 2024:
            continue
        raw = pd.read_csv(path, usecols=['DateTime', 'Layer', 'DO_mg/L'], dtype=str)
        f = pd.DataFrame(dict(time=pd.to_datetime(raw['DateTime'], format='%m/%d/%Y %H:%M', errors='coerce'),
                              oxygen=pd.to_numeric(raw['DO_mg/L'], errors='coerce'), layer=raw['Layer'].str.strip()))
        f = f.dropna(subset=['time', 'layer', 'oxygen'])
        f = f.loc[f.oxygen.between(0, 30) & f.time.dt.month.between(6, 9) & f.time.dt.year.eq(int(year))
                  & f.time.dt.minute.mod(15).eq(0)]
        if f.empty:
            continue
        f = f.loc[f.layer.eq(f.groupby('layer').size().idxmax())].assign(station=station)
        parts.append(f[['station', 'time', 'oxygen']])
    return to_days(dedup(pd.concat(parts)), 'Maryland')


def narragansett():
    f = pd.read_csv(REPRO / 'data/ridem_network_bottom_2008_2011.csv.gz', parse_dates=['timestamp_est'])
    f = f.rename(columns={'timestamp_est': 'time'})
    f = f.loc[f.oxygen.between(0, 30) & f.time.dt.minute.mod(15).eq(0) & f.time.dt.second.eq(0)]
    return to_days(dedup(f), 'Narragansett Bay')


def reserves():
    loc = pd.read_csv(REPRO / 'data/validation_nerrs/station_locations.csv')
    keep = loc.loc[loc.isswmp.eq('p') & loc.retained_location & loc.scope.eq('independent coastal')]
    names = keep.set_index('station_code').network
    out = []
    for path in sorted((REPRO / 'data/validation_nerrs/accepted').glob('*.csv.gz')):
        if '.' in path.name.removesuffix('.csv.gz'):
            continue
        f = pd.read_csv(path, parse_dates=['time'])
        f = f.loc[f.station.isin(names.index) & f.oxygen.between(0, 30) & f.time.dt.minute.mod(15).eq(0)]
        if f.empty:
            continue
        net = names.loc[f.station.iat[0]]
        out.append(to_days(dedup(f), net))
    return pd.concat([o for o in out if len(o)], ignore_index=True)


if __name__ == '__main__':
    for code, fn in (('md', maryland), ('ri', narragansett), ('swmp', reserves)):
        d = fn()
        n = d.groupby(['station', 'year']).day.transform('size')
        d = d.loc[n.ge(75)]
        d.to_csv(OUT / f'E_siteday_{code}.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
        print(code, 'site-days', len(d), 'site-summers', d.groupby(['station', 'year']).ngroups,
              'sites', d.station.nunique(), 'networks', d.network.nunique(), flush=True)
