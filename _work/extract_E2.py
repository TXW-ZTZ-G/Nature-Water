"""Section E (plan version) input: full quarter-hour day matrices from raw records.

For each cohort, every June-September site-day with >= 87 of 96 valid quarter-hours is stored as a 96-slot row
(local standard time; NaN where missing). Day eligibility for hour arms is decided later in section_E_plan.py.
SWMP frame: primary, retained-location sites of the 20 independent coastal reserves of Fig. 2 (reserves with a
>= 3-site panel in validation_nerrs_coverage), 2021-2024. Maryland 2020-2024; Narragansett Bay 2008-2011.
Output: _work/tables/E2_days_{md,ri,swmp}.npz  (values float32 [days x 96]; meta arrays)
"""
from pathlib import Path
import numpy as np, pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '_work'))
from extract_E import dedup  # noqa: E402

REPRO = Path(__file__).resolve().parents[1] / '_repro'
OUT = Path(__file__).resolve().parents[1] / '_work/tables'


def matrix_rows(series_by_station, network):
    vals, meta = [], []
    for station, s in series_by_station.items():
        s = s.loc[s.index.month.isin([6, 7, 8, 9])]
        if s.empty:
            continue
        d = pd.DataFrame(dict(day=s.index.normalize(), slot=s.index.hour * 4 + s.index.minute // 15, ox=s.to_numpy()))
        m = d.pivot(index='day', columns='slot', values='ox').reindex(columns=range(96))
        ok = m.notna().sum(1).ge(87)
        m = m.loc[ok]
        vals.append(m.to_numpy(np.float32))
        meta.append(pd.DataFrame(dict(network=network, station=station, day=m.index)))
    return vals, meta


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
    return [matrix_rows(dedup(pd.concat(parts)), 'Maryland')]


def narragansett():
    f = pd.read_csv(REPRO / 'data/ridem_network_bottom_2008_2011.csv.gz', parse_dates=['timestamp_est'])
    f = f.rename(columns={'timestamp_est': 'time'})
    f = f.loc[f.oxygen.between(0, 30) & f.time.dt.minute.mod(15).eq(0) & f.time.dt.second.eq(0)]
    return [matrix_rows(dedup(f), 'Narragansett Bay')]


def reserves():
    cov = pd.read_csv(REPRO / 'results/validation_nerrs_coverage.csv')
    frame = sorted(cov.loc[cov.scope.eq('independent coastal') & cov.stations.ge(3), 'reserve'].unique())
    assert len(frame) == 20, frame
    loc = pd.read_csv(REPRO / 'data/validation_nerrs/station_locations.csv')
    keep = loc.loc[loc.isswmp.eq('p') & loc.retained_location & loc.nerr_site_id.isin(frame)]
    names = keep.set_index('station_code').network
    out = []
    for code in frame:
        f = pd.read_csv(REPRO / f'data/validation_nerrs/accepted/{code}.csv.gz', parse_dates=['time'])
        f = f.loc[f.station.isin(names.index) & f.oxygen.between(0, 30) & f.time.dt.minute.mod(15).eq(0)]
        if len(f):
            out.append(matrix_rows(dedup(f), names.loc[f.station.iat[0]]))
    return out


if __name__ == '__main__':
    for code, fn in (('md', maryland), ('ri', narragansett), ('swmp', reserves)):
        vals, meta = [], []
        for v, m in fn():
            vals += v; meta += m
        V = np.concatenate(vals); M = pd.concat(meta, ignore_index=True)
        np.savez_compressed(OUT / f'E2_days_{code}.npz', values=V, network=M.network.to_numpy(str),
                            station=M.station.to_numpy(str), day=M.day.dt.strftime('%Y-%m-%d').to_numpy(str))
        print(code, 'site-days (>=87 bins)', len(M), 'sites', M.station.nunique(), 'networks', M.network.nunique(),
              flush=True)
